"""Human-in-the-loop Morpheus pane with adaptive context memory."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
import tkinter as tk
from tkinter import messagebox

import numpy as np

from impactful_object_finder import impactful_object_finder

from ..autorun.layout_search import LayoutSearchEngine, MODE_MORPHEUS_FULL, SearchConfig
from ..config import BG, HAS_SINR, HP_SINR_FREQ, HP_SINR_TX, HP_SINR_VOXSZ, PANEL_BG, VoxelSINRMapper
from ..data import ObjectManager, RelationManager, SessionManager, ZoneManager, reconstruct_3d_tensor
from ..evaluation_exports import (
    append_session_stats,
    build_churn_rows,
    build_location_affinity_rows,
    compute_zone_displacement,
    export_sinr_bundle,
    std_to_rgb_array,
    write_csv,
    write_relation_matrix_csv,
)
from ..rendering import save_rem_artifacts, sinr_to_rgb_array, zone_to_rgb_array
from ..runtime_logging import get_runtime_logger
from ..scoring import compute_final_score
from ..sinr_metrics import normalize_sinr_tensor, summarize_sinr_tensor
from ..ui import StatusPane, VoxelMapCanvas
from ..utils import auto_cell, cluster_centroid, euclidean_dist, obj_color


_ADAPTIVE_ZONE_PAD = 2
_CONTEXT_DECAY = 0.82
_NEAR_THRESHOLD_FRAC = 0.14
_FAR_THRESHOLD_FRAC = 0.34
_CONTEXT_SWITCH_THRESHOLD = 2.75


class MorpheusFullPane(tk.Frame):
    """Interactive Morpheus workflow with user adjustments between regenerations."""

    def __init__(self, parent, simulator, *, title: str, accent: str):
        super().__init__(parent, bg=BG)
        self._simulator = simulator
        self._title = title
        self._accent = accent
        self._runtime_logger = get_runtime_logger(self)

        self._engine = None
        self._thread = None
        self._running = False
        self._cycle_job = None
        self._run_started_at = None

        self._proposals = []
        self._proposal_index = 0
        self._current_proposal = None
        self._session_dir = None

        self._preview_canvas = None
        self._preview_canvas_host = None

        self._working_obj_mgr = None
        self._working_rel_mgr = None
        self._working_zone_mgr = None
        self._manual_zone_mgr = None
        self._context_memory: dict[tuple[int, int], dict] = {}
        self._context_updates: list[dict] = []
        self._carry_forward_rows: list[dict] = []
        self._feedback_churn_rows: list[dict] = []
        self._manual_dirty = False
        self._preview_eval: dict | None = None
        self._preview_sinr_started_at = None

        self._sel_oid = None
        self._drag_cell = None
        self._is_dragging = False
        self._moved_oids: set[int] = set()

        self._build_ui()

    def _build_ui(self):
        top = tk.Frame(self, bg=BG, pady=6)
        top.pack(fill="x")
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat", padx=10, pady=5, cursor="hand2", activebackground="#dbeafe")

        tk.Label(top, text=self._title, bg=BG, fg=self._accent, font=("Courier New", 13, "bold")).pack(side="left", padx=10)

        self._attempts_var = tk.IntVar(value=2)
        self._beam_var = tk.IntVar(value=3)
        self._samples_var = tk.IntVar(value=8)
        self._topk_var = tk.IntVar(value=3)

        for label, var, width in [
            ("Attempts", self._attempts_var, 4),
            ("Beam", self._beam_var, 4),
            ("Samples/OID", self._samples_var, 4),
            ("Top K", self._topk_var, 4),
        ]:
            tk.Label(top, text=label, bg=BG, fg="#475569", font=("Consolas", 9, "bold")).pack(side="left", padx=(6, 2))
            tk.Entry(top, textvariable=var, width=width).pack(side="left")

        self._start_btn = tk.Button(top, text="START", command=self._start, bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e", **bkw)
        self._start_btn.pack(side="left", padx=(10, 3))
        self._regen_btn = tk.Button(top, text="REGENERATE", command=self._regenerate, bg="#dbeafe", fg=self._accent, activeforeground=self._accent, **bkw)
        self._regen_btn.pack(side="left", padx=3)
        self._stop_btn = tk.Button(top, text="STOP", command=self._stop, bg="#fee2e2", fg="#ff5555", activeforeground="#ff5555", **bkw)
        self._stop_btn.pack(side="left", padx=3)
        self._rot_l_btn = tk.Button(top, text="ROT ⟲", command=lambda: self._rotate_selected(clockwise=False), bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **bkw)
        self._rot_l_btn.pack(side="left", padx=(10, 3))
        self._rot_r_btn = tk.Button(top, text="ROT ⟳", command=lambda: self._rotate_selected(clockwise=True), bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **bkw)
        self._rot_r_btn.pack(side="left", padx=3)
        self._prev_btn = tk.Button(top, text="◀ PREV", command=self._show_prev, bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **bkw)
        self._prev_btn.pack(side="left", padx=(12, 3))
        self._next_btn = tk.Button(top, text="NEXT ▶", command=self._show_next, bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **bkw)
        self._next_btn.pack(side="left", padx=3)
        self._cycle_btn = tk.Button(top, text="CYCLE", command=self._toggle_cycle, bg="#dbeafe", fg=self._accent, activeforeground=self._accent, **bkw)
        self._cycle_btn.pack(side="left", padx=3)

        self._status_var = tk.StringVar(value="Run Morpheus Full to generate layouts, then drag unlocked objects and regenerate.")
        self._proposal_var = tk.StringVar(value="No proposals yet.")
        self._session_var = tk.StringVar(value="Session: —")
        self._context_var = tk.StringVar(value="Context: 0 tracked pairs | 0 adaptive updates")

        info = tk.Frame(self, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        tk.Label(info, textvariable=self._status_var, bg=PANEL_BG, fg="#334155", font=("Courier New", 9), anchor="w").pack(side="left", padx=12)

        meta = tk.Frame(self, bg=BG, pady=3)
        meta.pack(fill="x")
        tk.Label(meta, textvariable=self._proposal_var, bg=BG, fg=self._accent, font=("Courier New", 10, "bold"), anchor="w").pack(side="left", padx=12)
        tk.Label(meta, textvariable=self._session_var, bg=BG, fg="#64748b", font=("Courier New", 8), anchor="e").pack(side="right", padx=12)

        ctx_bar = tk.Frame(self, bg=BG, pady=1)
        ctx_bar.pack(fill="x")
        tk.Label(ctx_bar, textvariable=self._context_var, bg=BG, fg="#0f3b82", font=("Courier New", 9, "bold"), anchor="w").pack(side="left", padx=12)
        tk.Label(ctx_bar, text="Left-drag unlocked clusters. Quasi-static clusters remain fixed.", bg=BG, fg="#64748b", font=("Courier New", 8)).pack(side="right", padx=12)

        overlay_row = tk.Frame(self, bg=BG, pady=2)
        overlay_row.pack(fill="x")
        self._view_mode = tk.StringVar(value="sinr")
        tk.Radiobutton(
            overlay_row,
            text="SINR VIEW",
            variable=self._view_mode,
            value="sinr",
            command=self._render_preview_canvas,
            bg="#e2e8f0",
            fg="#0f766e",
            selectcolor="#dbeafe",
            font=("Courier New", 9, "bold"),
        ).pack(side="left", padx=(12, 0))
        tk.Radiobutton(
            overlay_row,
            text="ZONE VIEW",
            variable=self._view_mode,
            value="zone",
            command=self._render_preview_canvas,
            bg="#e2e8f0",
            fg="#047857",
            selectcolor="#dbeafe",
            font=("Courier New", 9, "bold"),
        ).pack(side="left", padx=(8, 16))
        self._overlay_mode = tk.StringVar(value="median")
        for text, value, color in [
            ("MEDIAN SINR", "median", "#0f766e"),
            ("MAX SINR", "max", "#0f3b82"),
            ("STD MAP", "std", "#f72585"),
        ]:
            tk.Radiobutton(
                overlay_row,
                text=text,
                variable=self._overlay_mode,
                value=value,
                command=self._render_preview_canvas,
                bg="#e2e8f0",
                fg=color,
                selectcolor="#dbeafe",
                font=("Courier New", 9, "bold"),
            ).pack(side="left", padx=(12, 0))
        tk.Button(
            overlay_row,
            text="💾 SAVE REM",
            command=self._save_current_rem,
            bg="#dbeafe",
            fg="#0369a1",
            activeforeground="#0369a1",
            **bkw,
        ).pack(side="right", padx=12)

        body = tk.PanedWindow(self, orient="vertical", sashwidth=6, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=8)

        preview_outer = tk.Frame(body, bg=BG)
        preview_body = tk.PanedWindow(preview_outer, orient="horizontal", sashwidth=6, bg=BG)
        preview_body.pack(fill="both", expand=True)
        canvas_outer = tk.Frame(preview_body, bg="#e5e7eb", padx=2, pady=2)
        self._preview_canvas_host = tk.Frame(canvas_outer, bg=BG)
        self._preview_canvas_host.pack(fill="both", expand=True)
        self._preview_status = StatusPane(preview_body, show_action_button=True, show_lives=False, action_uses_life=False)
        self._preview_status.set_score_callback(self._run_preview_sinr_async)
        preview_body.add(canvas_outer, stretch="always")
        preview_body.add(self._preview_status, minsize=500)

        log_frame = tk.Frame(body, bg=BG)
        tk.Label(log_frame, text="LOGS", bg=BG, fg=self._accent, font=("Courier New", 10, "bold")).pack(anchor="w", padx=4, pady=(0, 4))
        self._log_box = tk.Text(log_frame, height=14, bg="#ffffff", fg="#0f172a", insertbackground="#0f172a")
        self._log_box.pack(fill="both", expand=True)

        body.add(preview_outer, stretch="always")
        body.add(log_frame, minsize=220)

    def _append_log(self, msg: str):
        self._log_box.insert("end", msg + "\n")
        self._log_box.see("end")

    def _log(self, msg: str):
        self.after(0, lambda m=msg: self._append_log(m))

    def _log_line(self, msg: str):
        self._log(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _session_export_context(self) -> tuple[str, str]:
        top = self.winfo_toplevel()
        session_mgr = getattr(top, "session_mgr", None)
        username = getattr(session_mgr, "username", None) or getattr(top, "user_name", None) or "default_user"
        base_dir = getattr(session_mgr, "base_dir", "sessions") or "sessions"
        return username, base_dir

    def _bound_session_mgr(self) -> SessionManager | None:
        if not self._session_dir:
            return None
        mgr = SessionManager()
        mgr.bind_existing_session(self._session_dir)
        return mgr

    def _best_attempt_from_session_stats(self, session_stats_path: str) -> int:
        if not os.path.exists(session_stats_path):
            return 0
        best_num = 0
        best_thr = float("-inf")
        with open(session_stats_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    thr = float(row.get("THROUGHPUT", "") or 0.0)
                    num = int(row.get("ATTEMPT NUMBER", "") or 0)
                except Exception:
                    continue
                if thr > best_thr:
                    best_thr = thr
                    best_num = num
        return best_num

    def _export_preview_attempt(self, evaluation: dict, *, runtime_ms: float):
        session_mgr = self._bound_session_mgr()
        if session_mgr is None or self._working_obj_mgr is None or self._working_rel_mgr is None or self._working_zone_mgr is None:
            return
        attempt_dir = session_mgr.new_attempt_dir()
        current_map = self._working_obj_mgr.build_current_map()
        np.save(os.path.join(attempt_dir, "label_map.npy"), current_map)
        if self._simulator._original_tensor is not None:
            tensor = reconstruct_3d_tensor(self._working_obj_mgr, self._simulator._original_tensor)
            np.save(os.path.join(attempt_dir, "voxel_tensor.npy"), tensor)
        write_relation_matrix_csv(os.path.join(attempt_dir, "Object relations matrix.csv"), self._working_rel_mgr)
        write_csv(
            os.path.join(attempt_dir, "Churn.csv"),
            ["CLUSTER ID", "CHURN FROM SESSION START"],
            build_churn_rows(self._working_obj_mgr),
        )
        write_csv(
            os.path.join(attempt_dir, "Location affinity.csv"),
            [
                "CLUSTER ID",
                "TOTAL VOXELS",
                "TOTAL VOXELS IN FRIEND ZONE",
                "TOTAL VOXELS IN ENEMY ZONE",
                "TOTAL VOXELS IN NEUTRAL ZONE",
            ],
            build_location_affinity_rows(self._working_obj_mgr, self._working_zone_mgr),
        )
        export_sinr_bundle(attempt_dir, evaluation, self._working_obj_mgr.rows, self._working_obj_mgr.cols)
        if self._carry_forward_rows:
            write_csv(
                os.path.join(attempt_dir, "Friendship Enmity Changes.csv"),
                list(dict.fromkeys(key for row in self._carry_forward_rows for key in row.keys())),
                self._carry_forward_rows,
            )
        score_breakdown = compute_final_score(
            float(evaluation.get("throughput_db", 0.0)),
            self._working_obj_mgr,
            self._working_rel_mgr,
            int(self._working_obj_mgr.rows),
            int(self._working_obj_mgr.cols),
            zone_mgr=self._working_zone_mgr,
        )
        write_csv(
            os.path.join(attempt_dir, "timings.csv"),
            ["scope", "reference", "stage", "runtime_ms", "details"],
            [
                {
                    "scope": "attempt",
                    "reference": f"attempt_{session_mgr.attempt_counter}",
                    "stage": "calculate_sinr",
                    "runtime_ms": f"{float(runtime_ms):.6f}",
                    "details": f"tx_count={len(self._simulator._tx_cells)} manual_dirty={int(self._manual_dirty)}",
                }
            ],
        )
        session_stats_path = os.path.join(session_mgr.session_dir, "session stats.csv")
        append_session_stats(
            session_stats_path,
            {
                "ATTEMPT NUMBER": session_mgr.attempt_counter,
                "CHURN SCORE": f"{float(score_breakdown.get('Churn_norm', 0.0)):.6f}",
                "OBJECT ZONE SCORE": f"{float(score_breakdown.get('Zone_norm', 0.0)):.6f}",
                "OBJECT RELATIONSHIP SCORE": f"{float(score_breakdown.get('C_norm', 0.0)):.6f}",
                "THROUGHPUT": f"{float(evaluation.get('throughput_db', 0.0)):.6f}",
                "CHURN RAW": f"{float(score_breakdown.get('churn_raw', 0.0)):.6f}",
                "MAX THROUGHPUT": f"{float(evaluation.get('max_throughput_db', 0.0)):.6f}",
                "FINAL SCORE": f"{float(score_breakdown.get('score', 0.0)):.6f}",
                "displacement": f"{float(compute_zone_displacement(self._working_obj_mgr, self._working_zone_mgr)):.6f}",
                "ATTEMPT FOLDER": attempt_dir,
            },
        )
        best_attempt = self._best_attempt_from_session_stats(session_stats_path)
        if best_attempt > 0:
            session_mgr.mark_best_throughput_attempt(best_attempt)
        session_mgr.backfill_readmes(session_mgr.session_dir)

    def _set_running(self, running: bool):
        self._running = running
        self._start_btn.config(state="disabled" if running else "normal")
        self._regen_btn.config(state="disabled" if running else "normal")

    def _validate_context(self):
        if self._simulator.obj_mgr is None or self._simulator.label_map is None:
            messagebox.showinfo("No map", "Load a map in the SIMULATE subtab first.")
            return None
        if self._simulator._original_tensor is None:
            messagebox.showwarning("No 3-D tensor", "Load the map via MAP VIEWER using the tensor first.")
            return None
        if not self._simulator._tx_cells:
            messagebox.showinfo("No TX", "Place at least one TX marker in the SIMULATE subtab first.")
            return None
        if not self._simulator._rx_zone:
            messagebox.showinfo("No RX zone", "Paint an RX zone in the SIMULATE subtab first.")
            return None
        if self._simulator._rel_mgr is None:
            messagebox.showinfo("No relations", "Assign friend/enemy relations before running Morpheus Full.")
            return None
        if not self._simulator._zone_mgr.zone_maps:
            messagebox.showinfo("No zones", "Paint friend/enemy zones before running Morpheus Full.")
            return None
        return {
            "label_map": self._simulator.obj_mgr.build_current_map(),
            "original_tensor": self._simulator._original_tensor,
            "rel_mgr": self._simulator._rel_mgr.clone(),
            "zone_mgr": self._simulator._zone_mgr.clone(),
            "tx_cells": list(self._simulator._tx_cells),
            "rx_zone": set(self._simulator._rx_zone),
            "locked_oids": set(self._simulator._locked_oids),
        }

    def _context_key(self, oid_a: int, oid_b: int) -> tuple[int, int]:
        return tuple(sorted((int(oid_a), int(oid_b))))

    def _pair_relation(self, rel_mgr: RelationManager, oid_a: int, oid_b: int) -> int:
        rel_ab = int(rel_mgr.get_relation(oid_a, oid_b))
        rel_ba = int(rel_mgr.get_relation(oid_b, oid_a))
        if rel_ab == 1 or rel_ba == 1:
            return 1
        if rel_ab == -1 or rel_ba == -1:
            return -1
        return 0

    def _relation_label(self, val: int) -> str:
        return "friend" if val == 1 else "enemy" if val == -1 else "neutral"

    def _update_context_summary(self):
        self._context_var.set(
            f"Context: {len(self._context_memory)} tracked pairs | {len(self._context_updates)} adaptive updates"
        )

    def _reset_context(self, ctx: dict):
        self._working_rel_mgr = ctx["rel_mgr"]
        self._manual_zone_mgr = ctx["zone_mgr"]
        self._working_zone_mgr = self._manual_zone_mgr.clone()
        self._context_memory = {}
        self._context_updates = []
        self._feedback_churn_rows = []
        self._update_context_summary()

    def _std_to_rgb(self, std_map: np.ndarray, rows: int, cols: int) -> np.ndarray:
        return std_to_rgb_array(std_map, rows, cols)

    def _current_rem_artifact(self) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
        if self._view_mode.get() != "sinr":
            return None, None, None
        evaluation = self._preview_eval
        if evaluation is None or self._working_obj_mgr is None:
            return None, None, None
        rows, cols = self._working_obj_mgr.rows, self._working_obj_mgr.cols
        mode = self._overlay_mode.get()
        if mode == "max":
            return sinr_to_rgb_array(evaluation["agg_max_linear"], rows, cols), evaluation["agg_max_linear"], "max"
        if mode == "std":
            return self._std_to_rgb(evaluation["agg_std_db"], rows, cols), evaluation["agg_std_db"], "std"
        return sinr_to_rgb_array(evaluation["agg_median_linear"], rows, cols), evaluation["agg_median_linear"], "median"

    def _save_current_rem(self):
        overlay, raw_map, mode = self._current_rem_artifact()
        if overlay is None or raw_map is None:
            messagebox.showinfo("No REM", "No radio map is currently visible to save.")
            return
        try:
            with self._runtime_logger.timed(
                tab="morpheus_full",
                tool="save_rem",
                stage="save",
                details=f"proposal={self._proposal_index + 1} mode={mode}",
            ):
                saved = save_rem_artifacts(
                    overlay,
                    raw_map,
                    prefix="morpheus_full_rem",
                    label=f"p{self._proposal_index + 1:02d}_{mode}",
                )
        except Exception as exc:
            messagebox.showerror("Save REM failed", str(exc))
            return
        self._status_var.set(f"Saved REM → screenshots/{os.path.basename(saved['folder_path'])}")

    def _ensure_preview_canvas(self, rows: int, cols: int):
        if self._preview_canvas is not None and self._preview_canvas.rows == rows and self._preview_canvas.cols == cols:
            return
        for widget in self._preview_canvas_host.winfo_children():
            widget.destroy()
        cell = auto_cell(rows, cols)
        self._preview_canvas = VoxelMapCanvas(self._preview_canvas_host, rows, cols, cell)
        self._preview_canvas.pack(fill="both", expand=True)
        self._preview_canvas.bind_event("<Button-1>", self._on_click)
        self._preview_canvas.bind_event("<B1-Motion>", self._on_drag)
        self._preview_canvas.bind_event("<ButtonRelease-1>", self._on_release)

    def _overlay_relation_zone(self, zone_mgr: ZoneManager, src_oid: int, dst_oid: int, relation: int):
        zm = zone_mgr.get_map(src_oid)
        if zm is None:
            zm = np.zeros((zone_mgr.rows, zone_mgr.cols), dtype=np.int8)
        else:
            zm = np.array(zm, copy=True)
        for r, c in self._working_obj_mgr.cells_at(dst_oid):
            r0 = max(0, r - _ADAPTIVE_ZONE_PAD)
            r1 = min(zone_mgr.rows, r + _ADAPTIVE_ZONE_PAD + 1)
            c0 = max(0, c - _ADAPTIVE_ZONE_PAD)
            c1 = min(zone_mgr.cols, c + _ADAPTIVE_ZONE_PAD + 1)
            zm[r0:r1, c0:c1] = relation
        zone_mgr.set_map(src_oid, zm)

    def _rebuild_working_zones(self):
        if self._manual_zone_mgr is None or self._working_obj_mgr is None:
            return
        zone_mgr = self._manual_zone_mgr.clone()
        rows, cols = self._working_obj_mgr.rows, self._working_obj_mgr.cols
        for oid in self._working_obj_mgr.oids:
            if zone_mgr.get_map(oid) is None:
                zone_mgr.set_map(oid, np.zeros((rows, cols), dtype=np.int8))
        for idx, oid_a in enumerate(self._working_obj_mgr.oids):
            for oid_b in self._working_obj_mgr.oids[idx + 1:]:
                relation = self._pair_relation(self._working_rel_mgr, oid_a, oid_b)
                if relation == 0:
                    continue
                self._overlay_relation_zone(zone_mgr, oid_a, oid_b, relation)
                self._overlay_relation_zone(zone_mgr, oid_b, oid_a, relation)
        self._working_zone_mgr = zone_mgr

    def _render_preview_canvas(self):
        if self._working_obj_mgr is None:
            return
        rows, cols = self._working_obj_mgr.rows, self._working_obj_mgr.cols
        self._ensure_preview_canvas(rows, cols)
        if self._view_mode.get() == "zone":
            zm = self._working_zone_mgr.get_map(self._sel_oid) if self._working_zone_mgr is not None and self._sel_oid is not None else None
            if zm is not None:
                self._preview_canvas.set_zone_overlay(zone_to_rgb_array(zm))
                self._preview_canvas.clear_sinr_overlay()
                self._preview_canvas.render(
                    obj_mgr=self._working_obj_mgr,
                    selected_oid=self._sel_oid,
                    rel_mgr=self._working_rel_mgr,
                    force_zone=True,
                )
                return
            self._preview_canvas.clear_zone_overlay()
            self._preview_canvas.clear_sinr_overlay()
        overlay = self._current_rem_artifact()[0]
        if overlay is not None:
            self._preview_canvas.set_sinr_overlay(overlay)
        else:
            self._preview_canvas.clear_sinr_overlay()
        self._preview_canvas.clear_zone_overlay()
        self._preview_canvas.render(
            obj_mgr=self._working_obj_mgr,
            selected_oid=self._sel_oid,
            rel_mgr=self._working_rel_mgr,
        )

    def _refresh_preview_status(self, *, rebuild_matrix: bool = False):
        if self._working_obj_mgr is None:
            return
        rows, cols = self._working_obj_mgr.rows, self._working_obj_mgr.cols
        if rebuild_matrix:
            self._preview_status.update_matrix(self._working_obj_mgr)
        self._preview_status.reset_scores()
        self._preview_status.set_sim_refs(self._working_obj_mgr, self._working_rel_mgr, self._working_zone_mgr, rows, cols)
        self._preview_status.refresh_cost_matrix(self._working_obj_mgr, self._working_rel_mgr)
        if self._preview_eval is not None:
            self._preview_status.update_throughput(self._preview_eval["throughput_db"])

    def _refresh_preview(self, *, rebuild_matrix: bool = False, refresh_status: bool = True):
        self._render_preview_canvas()
        if refresh_status:
            self._refresh_preview_status(rebuild_matrix=rebuild_matrix)

    def _run_preview_sinr_async(self):
        if self._working_obj_mgr is None:
            return
        if not HAS_SINR:
            messagebox.showerror(
                "Module missing",
                "voxelmap_to_sinr.py not found. Place it next to this project.",
            )
            self._preview_status.clear_spinner()
            return
        if self._simulator._original_tensor is None:
            messagebox.showwarning(
                "No 3-D tensor",
                "Load via MAP VIEWER using Load Tensor first.",
            )
            self._preview_status.clear_spinner()
            return
        if not self._simulator._tx_cells:
            messagebox.showinfo("No TX", "Place at least one TX marker in the SIMULATE subtab first.")
            self._preview_status.clear_spinner()
            return
        if not self._simulator._rx_zone:
            messagebox.showinfo("No RX zone", "Paint an RX zone in the SIMULATE subtab first.")
            self._preview_status.clear_spinner()
            return

        tx_cells_arg = list(self._simulator._tx_cells)
        n = len(tx_cells_arg)
        rows, cols = self._working_obj_mgr.rows, self._working_obj_mgr.cols
        fixed_h = float(HP_SINR_TX[2]) if HP_SINR_TX else None
        self._preview_sinr_started_at = time.perf_counter()
        self._preview_status.set_spinner(f"Computing SINR for {n} TX…")
        self._status_var.set(f"Computing preview SINR for the current Morpheus Full layout ({n} TX)…")
        self._runtime_logger.log(
            tab="morpheus_full",
            tool="preview_sinr",
            stage="start",
            runtime_ms=0.0,
            details=f"num_tx={n} manual_dirty={int(self._manual_dirty)}",
        )

        def _worker():
            try:
                tensor = reconstruct_3d_tensor(self._working_obj_mgr, self._simulator._original_tensor)
                mapper = VoxelSINRMapper(
                    voxel_file=None,
                    voxel_data=tensor,
                    frequency=HP_SINR_FREQ,
                    voxel_size=HP_SINR_VOXSZ,
                    tx_cells=tx_cells_arg,
                    fixed_height=fixed_h,
                )
                sinr_tensor = mapper.compute_sinr_map()
                sinr_tensor = normalize_sinr_tensor(sinr_tensor)
                evaluation = summarize_sinr_tensor(
                    sinr_tensor,
                    (rows, cols),
                    self._simulator._rx_zone,
                    mask_aggregate_maps_to_rx=False,
                )
                evaluation["sinr_linear"] = np.array(sinr_tensor, dtype=np.float32, copy=True)
                self.after(0, lambda ev=evaluation: self._on_preview_sinr_done(ev))
            except Exception as exc:
                self.after(0, lambda err=str(exc): self._on_preview_sinr_error(err))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_preview_sinr_done(self, evaluation: dict):
        self._preview_eval = evaluation
        self._view_mode.set("sinr")
        self._render_preview_canvas()
        self._refresh_preview_status(rebuild_matrix=False)
        self._preview_status.clear_spinner()
        self._status_var.set(
            "Preview SINR updated for the current Morpheus Full layout "
            f"(RX median {evaluation['throughput_db']:.2f} dB, RX max {evaluation['max_throughput_db']:.2f} dB, RX std {evaluation['agg_std_mean_db']:.2f} dB)."
        )
        runtime_ms = 0.0
        if self._preview_sinr_started_at is not None:
            runtime_ms = (time.perf_counter() - self._preview_sinr_started_at) * 1000.0
            self._preview_sinr_started_at = None
        self._runtime_logger.log(
            tab="morpheus_full",
            tool="preview_sinr",
            stage="complete",
            runtime_ms=runtime_ms,
            details=(
                f"median_db={evaluation['throughput_db']:.3f} "
                f"max_db={evaluation['max_throughput_db']:.3f} "
                f"std_mean_db={evaluation['agg_std_mean_db']:.3f}"
            ),
        )
        self._export_preview_attempt(evaluation, runtime_ms=runtime_ms)

    def _on_preview_sinr_error(self, err: str):
        self._preview_status.clear_spinner()
        runtime_ms = 0.0
        if self._preview_sinr_started_at is not None:
            runtime_ms = (time.perf_counter() - self._preview_sinr_started_at) * 1000.0
            self._preview_sinr_started_at = None
        self._status_var.set("Preview SINR failed. See logs for details.")
        self._runtime_logger.log(
            tab="morpheus_full",
            tool="preview_sinr",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=err,
        )
        messagebox.showerror("Preview SINR failed", err)

    def _edited_objects_summary(self) -> list[str]:
        if self._working_obj_mgr is None or self._current_proposal is None:
            return []
        base_mgr = ObjectManager(self._current_proposal.label_map)
        rows: list[str] = []
        for oid in self._working_obj_mgr.oids:
            before = base_mgr.cells_at(oid)
            after = self._working_obj_mgr.cells_at(oid)
            if before == after:
                continue
            before_cent = cluster_centroid(before)
            after_cent = cluster_centroid(after)
            rows.append(
                f"OID {oid}: centroid ({before_cent[0]:.1f},{before_cent[1]:.1f}) -> ({after_cent[0]:.1f},{after_cent[1]:.1f})"
            )
        return rows

    def _relation_change_rows(self, prev_rel_mgr: RelationManager | None, next_rel_mgr: RelationManager | None) -> list[str]:
        if prev_rel_mgr is None or next_rel_mgr is None:
            return []
        rows: list[str] = []
        oids = sorted(set(prev_rel_mgr.oids).union(next_rel_mgr.oids))
        for idx, oid_a in enumerate(oids):
            for oid_b in oids[idx + 1:]:
                old_rel = self._pair_relation(prev_rel_mgr, oid_a, oid_b)
                new_rel = self._pair_relation(next_rel_mgr, oid_a, oid_b)
                if old_rel == new_rel:
                    continue
                rows.append(
                    f"{oid_a}<->{oid_b}: {self._relation_label(old_rel)} -> {self._relation_label(new_rel)}"
                )
        return rows

    def _zone_change_rows(self, prev_zone_mgr: ZoneManager | None, next_zone_mgr: ZoneManager | None) -> list[str]:
        if prev_zone_mgr is None or next_zone_mgr is None:
            return []
        rows: list[str] = []
        oids = sorted(set(prev_zone_mgr.zone_maps).union(next_zone_mgr.zone_maps))
        for oid in oids:
            prev = prev_zone_mgr.get_map(oid)
            nxt = next_zone_mgr.get_map(oid)
            if prev is None:
                prev = np.zeros((next_zone_mgr.rows, next_zone_mgr.cols), dtype=np.int8)
            if nxt is None:
                nxt = np.zeros((prev_zone_mgr.rows, prev_zone_mgr.cols), dtype=np.int8)
            if prev.shape != nxt.shape:
                continue
            if np.array_equal(prev, nxt):
                continue
            rows.append(
                f"OID {oid}: changed={int(np.count_nonzero(prev != nxt))} "
                f"friend +{int(np.count_nonzero((prev != 1) & (nxt == 1)))} "
                f"friend -{int(np.count_nonzero((prev == 1) & (nxt != 1)))} "
                f"enemy +{int(np.count_nonzero((prev != -1) & (nxt == -1)))} "
                f"enemy -{int(np.count_nonzero((prev == -1) & (nxt != -1)))}"
            )
        return rows

    def _log_regeneration_context(self, *, object_rows: list[str], relation_rows: list[str], zone_rows: list[str]):
        if object_rows:
            self._log_line("Regenerate will carry forward object edits:")
            for row in object_rows:
                self._log_line(f"  {row}")
        else:
            self._log_line("Regenerate will carry forward no object-position changes.")
        if relation_rows:
            self._log_line("Regenerate will carry forward relation changes:")
            for row in relation_rows:
                self._log_line(f"  {row}")
        else:
            self._log_line("Regenerate will carry forward no relation changes.")
        if zone_rows:
            self._log_line("Regenerate will carry forward zone-map changes:")
            for row in zone_rows:
                self._log_line(f"  {row}")
        else:
            self._log_line("Regenerate will carry forward no zone-map changes.")

    def _build_carry_forward_rows(
        self,
        *,
        object_rows: list[str],
        relation_rows: list[str],
        zone_rows: list[str],
    ) -> list[dict]:
        rows: list[dict] = []
        for summary in object_rows:
            rows.append({"change_type": "object", "summary": summary})
        for summary in relation_rows:
            rows.append({"change_type": "relation", "summary": summary})
        for summary in zone_rows:
            rows.append({"change_type": "zone", "summary": summary})
        rows.extend(dict(row) for row in self._context_updates)
        return rows

    def _record_feedback_churn(self, *, changed_object_count: int):
        if self._working_obj_mgr is None or self._current_proposal is None:
            return None
        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "regenerate_cycle": len(self._feedback_churn_rows) + 1,
            "proposal_attempt": int(getattr(self._current_proposal, "attempt", 0)),
            "proposal_rank": int(getattr(self._current_proposal, "rank", 0)),
            "proposal_index": int(self._proposal_index + 1),
            "proposal_map_hash": str(getattr(self._current_proposal, "map_hash", "") or ""),
            "proposal_save_dir": str(getattr(self._current_proposal, "save_dir", "") or ""),
            "changed_object_count": int(changed_object_count),
            "feedback_churn_raw": f"{float(self._working_obj_mgr.compute_displacement_cost()):.6f}",
        }
        self._feedback_churn_rows.append(row)
        return row

    def _export_context_state(self):
        if not self._session_dir:
            return
        ctx_dir = os.path.join(self._session_dir, "human_loop")
        os.makedirs(ctx_dir, exist_ok=True)

        with open(os.path.join(ctx_dir, "context_memory.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "oid_a",
                    "oid_b",
                    "near_memory",
                    "far_memory",
                    "observations",
                    "last_distance",
                    "current_relation",
                ],
            )
            writer.writeheader()
            for (oid_a, oid_b), entry in sorted(self._context_memory.items()):
                writer.writerow(
                    {
                        "oid_a": oid_a,
                        "oid_b": oid_b,
                        "near_memory": f"{entry.get('near', 0.0):.6f}",
                        "far_memory": f"{entry.get('far', 0.0):.6f}",
                        "observations": int(entry.get("observations", 0)),
                        "last_distance": f"{entry.get('last_distance', 0.0):.6f}",
                        "current_relation": self._pair_relation(self._working_rel_mgr, oid_a, oid_b),
                    }
                )

        with open(os.path.join(ctx_dir, "context_updates.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "timestamp",
                    "trigger",
                    "oid_a",
                    "oid_b",
                    "old_relation",
                    "new_relation",
                    "distance",
                    "near_memory",
                    "far_memory",
                    "rationale",
                ],
            )
            writer.writeheader()
            for row in self._context_updates:
                writer.writerow(row)

        with open(os.path.join(ctx_dir, "feedback_churn.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "timestamp",
                    "regenerate_cycle",
                    "proposal_attempt",
                    "proposal_rank",
                    "proposal_index",
                    "proposal_map_hash",
                    "proposal_save_dir",
                    "changed_object_count",
                    "feedback_churn_raw",
                ],
            )
            writer.writeheader()
            for row in self._feedback_churn_rows:
                writer.writerow(row)

        if self._working_obj_mgr is not None:
            np.save(os.path.join(ctx_dir, "current_label_map.npy"), self._working_obj_mgr.build_current_map())
        if self._working_zone_mgr is not None:
            np.save(os.path.join(ctx_dir, "working_zone_maps.npy"), self._working_zone_mgr.zone_maps)
        if self._working_rel_mgr is not None:
            rel_path = os.path.join(ctx_dir, "working_relations.json")
            rel_rows = []
            for oid in self._working_rel_mgr.oids:
                for other in self._working_rel_mgr.oids:
                    if oid == other:
                        continue
                    rel_rows.append({"oid_a": oid, "oid_b": other, "relation": int(self._working_rel_mgr.get_relation(oid, other))})
            with open(rel_path, "w", encoding="utf-8") as fh:
                json.dump(rel_rows, fh, indent=2)

    def _observe_context(self, *, trigger: str, focus_oids: set[int] | None = None):
        if self._working_obj_mgr is None or self._working_rel_mgr is None:
            return []
        focus = set(focus_oids or self._working_obj_mgr.oids)
        with self._runtime_logger.timed(
            tab="morpheus_full",
            tool="context_buffer",
            stage=trigger,
            details=f"focus={sorted(focus)}",
        ):
            for entry in self._context_memory.values():
                entry["near"] *= _CONTEXT_DECAY
                entry["far"] *= _CONTEXT_DECAY

            rows, cols = self._working_obj_mgr.rows, self._working_obj_mgr.cols
            diag = max(float(np.hypot(rows, cols)), 1.0)
            near_threshold = max(2.0, _NEAR_THRESHOLD_FRAC * diag)
            far_threshold = max(6.0, _FAR_THRESHOLD_FRAC * diag)
            changes = []

            oids = self._working_obj_mgr.oids
            cents = {oid: cluster_centroid(self._working_obj_mgr.cells_at(oid)) for oid in oids}
            for idx, oid_a in enumerate(oids):
                for oid_b in oids[idx + 1:]:
                    if oid_a not in focus and oid_b not in focus:
                        continue
                    key = self._context_key(oid_a, oid_b)
                    entry = self._context_memory.setdefault(key, {"near": 0.0, "far": 0.0, "observations": 0, "last_distance": 0.0})
                    dist = euclidean_dist(cents[oid_a], cents[oid_b])
                    entry["last_distance"] = float(dist)
                    entry["observations"] += 1
                    if dist <= near_threshold:
                        entry["near"] += 1.0
                    elif dist >= far_threshold:
                        entry["far"] += 1.0

                    old_rel = self._pair_relation(self._working_rel_mgr, oid_a, oid_b)
                    new_rel = old_rel
                    rationale = ""
                    if old_rel == -1 and entry["near"] >= _CONTEXT_SWITCH_THRESHOLD:
                        new_rel = 0
                        rationale = (
                            f"Enemy pair stayed very close repeatedly ({dist:.2f} cells, near memory {entry['near']:.2f}),"
                            " so it softened to neutral."
                        )
                    elif old_rel == 0 and entry["near"] >= _CONTEXT_SWITCH_THRESHOLD:
                        new_rel = 1
                        rationale = (
                            f"Neutral pair stayed very close repeatedly ({dist:.2f} cells, near memory {entry['near']:.2f}),"
                            " so it promoted to friend."
                        )
                    elif old_rel == 0 and entry["far"] >= _CONTEXT_SWITCH_THRESHOLD:
                        new_rel = -1
                        rationale = (
                            f"Neutral pair stayed far apart repeatedly ({dist:.2f} cells, far memory {entry['far']:.2f}),"
                            " so it shifted to enemy."
                        )
                    elif old_rel == 1 and entry["far"] >= _CONTEXT_SWITCH_THRESHOLD:
                        new_rel = 0
                        rationale = (
                            f"Friend pair stayed far apart repeatedly ({dist:.2f} cells, far memory {entry['far']:.2f}),"
                            " so it relaxed to neutral."
                        )

                    if new_rel != old_rel:
                        self._working_rel_mgr.set_relation_pair(oid_a, oid_b, new_rel)
                        change_row = {
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "trigger": trigger,
                            "oid_a": oid_a,
                            "oid_b": oid_b,
                            "old_relation": self._relation_label(old_rel),
                            "new_relation": self._relation_label(new_rel),
                            "distance": f"{dist:.6f}",
                            "near_memory": f"{entry['near']:.6f}",
                            "far_memory": f"{entry['far']:.6f}",
                            "rationale": rationale,
                        }
                        self._context_updates.append(change_row)
                        self._log_line(f"Context update {oid_a}<->{oid_b}: {change_row['old_relation']} -> {change_row['new_relation']} | {rationale}")
                        changes.append(change_row)

            if changes:
                self._rebuild_working_zones()
                self._refresh_preview(refresh_status=True)
                self._export_context_state()
            self._update_context_summary()
            return changes

    def _prepare_engine(self, label_map: np.ndarray, ctx: dict):
        session_username, session_base_dir = self._session_export_context()
        return LayoutSearchEngine(
            label_map=label_map,
            original_tensor=ctx["original_tensor"],
            rel_mgr=self._working_rel_mgr.clone(),
            zone_mgr=self._working_zone_mgr.clone(),
            tx_cells=ctx["tx_cells"],
            rx_zone=ctx["rx_zone"],
            locked_oids=ctx["locked_oids"],
            mode=MODE_MORPHEUS_FULL,
            config=SearchConfig(
                attempts=max(1, int(self._attempts_var.get())),
                beam_width=max(1, int(self._beam_var.get())),
                top_k=max(1, int(self._topk_var.get())),
                samples_per_object=max(1, int(self._samples_var.get())),
            ),
            impactful_finder=impactful_object_finder,
            ui_callback=self._log,
            runtime_logger=self._runtime_logger,
            session_username=session_username,
            session_base_dir=session_base_dir,
            adaptive_change_rows=self._carry_forward_rows,
        )

    def _launch_search(self, *, label_map: np.ndarray, ctx: dict, status: str):
        if self._running:
            return
        self._stop_cycle()
        self._set_running(True)
        self._status_var.set(status)
        self._proposal_var.set("Search in progress…")
        self._engine = self._prepare_engine(label_map, ctx)
        self._run_started_at = time.perf_counter()

        def _worker():
            try:
                result = self._engine.run()
                self.after(0, lambda r=result: self._on_done(r))
            except Exception as exc:
                self.after(0, lambda err=str(exc): self._on_error(err))

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def _start(self):
        ctx = self._validate_context()
        if ctx is None:
            return
        self._runtime_logger.log(tab="morpheus_full", tool="generate", stage="start", runtime_ms=0.0, details="initial")
        self._reset_context(ctx)
        self._carry_forward_rows = []
        self._launch_search(label_map=ctx["label_map"], ctx=ctx, status="Generating Morpheus Full layouts…")

    def _regenerate(self):
        if self._working_obj_mgr is None:
            self._start()
            return
        ctx = self._validate_context()
        if ctx is None:
            return
        prev_rel_mgr = self._working_rel_mgr.clone() if self._working_rel_mgr is not None else None
        prev_zone_mgr = self._working_zone_mgr.clone() if self._working_zone_mgr is not None else None
        object_rows = self._edited_objects_summary()
        self._observe_context(trigger="regenerate", focus_oids=set(self._working_obj_mgr.oids) - set(ctx["locked_oids"]))
        self._rebuild_working_zones()
        zone_rows = self._zone_change_rows(prev_zone_mgr, self._working_zone_mgr)
        relation_rows = self._relation_change_rows(prev_rel_mgr, self._working_rel_mgr)
        self._carry_forward_rows = self._build_carry_forward_rows(
            object_rows=object_rows,
            relation_rows=relation_rows,
            zone_rows=zone_rows,
        )
        feedback_churn_row = self._record_feedback_churn(changed_object_count=len(object_rows))
        if feedback_churn_row is not None:
            self._log_line(
                "Feedback churn recorded for regenerate "
                f"cycle {feedback_churn_row['regenerate_cycle']}: "
                f"{feedback_churn_row['feedback_churn_raw']} cells total displacement."
            )
            self._export_context_state()
        self._log_regeneration_context(
            object_rows=object_rows,
            relation_rows=relation_rows,
            zone_rows=zone_rows,
        )
        self._runtime_logger.log(tab="morpheus_full", tool="generate", stage="regenerate", runtime_ms=0.0, details="manual_loop")
        self._launch_search(
            label_map=self._working_obj_mgr.build_current_map(),
            ctx=ctx,
            status="Regenerating from the edited Morpheus Full layout…",
        )

    def _on_done(self, result: dict):
        self._set_running(False)
        self._engine = None
        runtime_ms = 0.0
        if self._run_started_at is not None:
            runtime_ms = (time.perf_counter() - self._run_started_at) * 1000.0
            self._run_started_at = None
        self._proposals = list(result.get("top_proposals", []))
        self._proposal_index = 0
        self._session_dir = result.get("session_dir")
        self._session_var.set(f"Session: {self._session_dir or '—'}")
        self._simulator._impactful_oids = set(result.get("impactful_oids", []))
        self._simulator._render()
        self._runtime_logger.log(
            tab="morpheus_full",
            tool="generate",
            stage="complete",
            runtime_ms=runtime_ms,
            details=f"proposals={len(self._proposals)} session={self._session_dir or ''}",
        )
        if self._proposals:
            self._status_var.set(f"Morpheus Full generated {len(self._proposals)} proposal(s). Edit and regenerate as needed.")
            self._show_proposal(0)
        else:
            self._status_var.set("Search completed, but no proposals were produced.")
            self._proposal_var.set("No proposals.")
        self._export_context_state()

    def _on_error(self, err: str):
        self._set_running(False)
        self._engine = None
        runtime_ms = 0.0
        if self._run_started_at is not None:
            runtime_ms = (time.perf_counter() - self._run_started_at) * 1000.0
            self._run_started_at = None
        self._status_var.set("Morpheus Full failed. See logs for details.")
        self._runtime_logger.log(
            tab="morpheus_full",
            tool="generate",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=err,
        )
        messagebox.showerror("Morpheus Full failed", err)

    def _stop(self):
        if self._engine is not None:
            self._engine.stop()
            self._runtime_logger.log(
                tab="morpheus_full",
                tool="generate",
                stage="stop_requested",
                runtime_ms=0.0,
            )
        self._stop_cycle()
        self._status_var.set("Stopping Morpheus Full…")

    def _show_proposal(self, index: int):
        if not self._proposals:
            return
        self._proposal_index = index % len(self._proposals)
        self._current_proposal = self._proposals[self._proposal_index]
        self._working_obj_mgr = ObjectManager(self._current_proposal.label_map)
        self._manual_dirty = False
        self._preview_eval = self._current_proposal.evaluation
        self._sel_oid = None
        self._drag_cell = None
        self._is_dragging = False
        self._moved_oids.clear()
        self._rebuild_working_zones()
        self._refresh_preview(rebuild_matrix=True, refresh_status=True)
        heuristic = self._current_proposal.evaluation.get("heuristic_breakdown", {}).get("score", 0.0)
        self._proposal_var.set(
            f"Proposal {self._proposal_index + 1}/{len(self._proposals)}"
            f"  |  attempt {self._current_proposal.attempt}"
            f"  |  heuristic: {heuristic:.2f}"
            f"  |  RX median: {self._current_proposal.evaluation['throughput_db']:.2f} dB"
            f"  |  RX max: {self._current_proposal.evaluation['max_throughput_db']:.2f} dB"
            f"  |  RX std: {self._current_proposal.evaluation['agg_std_mean_db']:.2f} dB"
        )
        if self._current_proposal.save_dir:
            self._status_var.set(f"Showing {self._current_proposal.save_dir}. Manual edits clear the SINR overlay until regenerate.")
        self._export_context_state()

    def _show_prev(self):
        if self._proposals:
            self._show_proposal(self._proposal_index - 1)

    def _show_next(self):
        if self._proposals:
            self._show_proposal(self._proposal_index + 1)

    def _cycle_once(self):
        self._show_next()
        self._cycle_job = self.after(1500, self._cycle_once)

    def _stop_cycle(self):
        if self._cycle_job is not None:
            self.after_cancel(self._cycle_job)
            self._cycle_job = None
            self._cycle_btn.config(relief="flat")

    def _toggle_cycle(self):
        if self._cycle_job is not None:
            self._stop_cycle()
            return
        if not self._proposals:
            return
        self._cycle_btn.config(relief="sunken")
        self._cycle_once()

    def _select_oid(self, oid: int):
        if oid in self._simulator._locked_oids:
            self._status_var.set(f"Cluster {oid} is quasi-static and cannot be moved here.")
            return False
        self._sel_oid = oid
        return True

    def _on_click(self, event):
        if self._working_obj_mgr is None or self._preview_canvas is None:
            return
        r, c = self._preview_canvas.pixel_to_grid(event.x, event.y)
        if r is None:
            self._sel_oid = None
            self._drag_cell = None
            self._render_preview_canvas()
            return
        oid = self._working_obj_mgr.object_at(r, c)
        if oid is None:
            self._sel_oid = None
            self._drag_cell = None
            self._render_preview_canvas()
            return
        if not self._select_oid(oid):
            self._render_preview_canvas()
            return
        self._drag_cell = (r, c)
        self._is_dragging = True
        self._render_preview_canvas()

    def _on_drag(self, event):
        if not self._is_dragging or self._sel_oid is None or self._working_obj_mgr is None or self._preview_canvas is None:
            return
        r, c = self._preview_canvas.pixel_to_grid_clamped(event.x, event.y)
        lr, lc = self._drag_cell
        ddr, ddc = r - lr, c - lc
        if ddr == 0 and ddc == 0:
            return
        cur_dr, cur_dc = self._working_obj_mgr.get_offset(self._sel_oid)
        if self._working_obj_mgr.try_move(self._sel_oid, cur_dr + ddr, cur_dc + ddc):
            self._drag_cell = (r, c)
            self._manual_dirty = True
            self._preview_eval = None
            self._moved_oids.add(self._sel_oid)
            self._render_preview_canvas()

    def _on_release(self, event):
        if self._is_dragging and self._moved_oids:
            self._rebuild_working_zones()
            self._refresh_preview(refresh_status=True)
            self._status_var.set(
                "Manual layout edited. Context will update on REGENERATE if this pattern persists."
            )
            self._runtime_logger.log(
                tab="morpheus_full",
                tool="manual_edit",
                stage="move_release",
                runtime_ms=0.0,
                details=f"oids={sorted(self._moved_oids)}",
            )
        self._is_dragging = False
        self._moved_oids.clear()

    def _rotate_selected(self, clockwise: bool):
        if self._working_obj_mgr is None or self._sel_oid is None:
            return
        if self._sel_oid in self._simulator._locked_oids:
            self._status_var.set(f"Cluster {self._sel_oid} is quasi-static and cannot be rotated here.")
            return
        with self._runtime_logger.timed(
            tab="morpheus_full",
            tool="manual_edit",
            stage="rotate",
            details=f"oid={self._sel_oid} clockwise={clockwise}",
        ):
            if self._working_obj_mgr.try_rotate(self._sel_oid, clockwise=clockwise):
                self._manual_dirty = True
                self._preview_eval = None
                self._rebuild_working_zones()
                self._status_var.set(
                    "Manual rotation applied. Context will update on REGENERATE if this pattern persists."
                )
                self._refresh_preview(refresh_status=True)

    def reset_results(self, reason: str | None = None):
        self._stop_cycle()
        self._proposals = []
        self._proposal_index = 0
        self._current_proposal = None
        self._working_obj_mgr = None
        self._working_zone_mgr = None
        self._working_rel_mgr = None
        self._manual_zone_mgr = None
        self._manual_dirty = False
        self._preview_eval = None
        self._sel_oid = None
        self._drag_cell = None
        self._is_dragging = False
        self._moved_oids.clear()
        self._engine = None
        self._thread = None
        self._session_dir = None
        self._proposal_var.set("No proposals yet.")
        self._session_var.set("Session: —")
        self._context_memory = {}
        self._context_updates = []
        self._carry_forward_rows = []
        self._feedback_churn_rows = []
        self._update_context_summary()
        if reason:
            self._status_var.set(reason)
        if self._preview_canvas_host is not None:
            for widget in self._preview_canvas_host.winfo_children():
                widget.destroy()
        self._preview_canvas = None
        self._preview_status.update_matrix(None)
        self._preview_status.reset_scores()
