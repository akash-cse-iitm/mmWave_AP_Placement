"""Reusable simulator subtab for blackbox/Morpheus automated search."""

from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from tkinter import messagebox

import numpy as np

from impactful_object_finder import impactful_object_finder

from ..autorun.layout_search import LayoutSearchEngine, MODE_BLACKBOX, MODE_MORPHEUS, SearchConfig
from ..config import BG, PANEL_BG
from ..data import ObjectManager
from ..evaluation_exports import std_to_rgb_array
from ..rendering import save_rem_artifacts, sinr_to_rgb_array
from ..runtime_logging import get_runtime_logger
from ..ui import StatusPane, VoxelMapCanvas
from ..utils import auto_cell


class AutoSearchPane(tk.Frame):
    """Shared UI for the simulator's blackbox and Morpheus search tabs."""

    def __init__(self, parent, simulator, *, mode: str, title: str, accent: str):
        super().__init__(parent, bg=BG)
        self._simulator = simulator
        self._mode = mode
        self._title = title
        self._accent = accent
        self._runtime_logger = get_runtime_logger(self)

        self._engine = None
        self._thread = None
        self._cycle_job = None
        self._running = False
        self._run_started_at = None
        self._proposals = []
        self._proposal_index = 0
        self._preview_canvas = None
        self._preview_canvas_host = None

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
        self._stop_btn = tk.Button(top, text="STOP", command=self._stop, bg="#fee2e2", fg="#ff5555", activeforeground="#ff5555", **bkw)
        self._stop_btn.pack(side="left", padx=3)
        self._prev_btn = tk.Button(top, text="◀ PREV", command=self._show_prev, bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **bkw)
        self._prev_btn.pack(side="left", padx=(12, 3))
        self._next_btn = tk.Button(top, text="NEXT ▶", command=self._show_next, bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **bkw)
        self._next_btn.pack(side="left", padx=3)
        self._cycle_btn = tk.Button(top, text="CYCLE", command=self._toggle_cycle, bg="#dbeafe", fg=self._accent, activeforeground=self._accent, **bkw)
        self._cycle_btn.pack(side="left", padx=3)

        self._status_var = tk.StringVar(value="Load a map in SIMULATE, place TX, paint RX, then run.")
        self._proposal_var = tk.StringVar(value="No proposals yet.")
        self._session_var = tk.StringVar(value="Session: —")
        self._lives_var = tk.StringVar(value=f"Lives: {self._simulator_lives()}")

        info = tk.Frame(self, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        tk.Label(info, textvariable=self._status_var, bg=PANEL_BG, fg="#334155", font=("Courier New", 9), anchor="w").pack(side="left", padx=12)
        tk.Label(info, textvariable=self._lives_var, bg=PANEL_BG, fg="#0f3b82", font=("Courier New", 10, "bold")).pack(side="right", padx=12)

        proposal_bar = tk.Frame(self, bg=BG, pady=3)
        proposal_bar.pack(fill="x")
        tk.Label(proposal_bar, textvariable=self._proposal_var, bg=BG, fg=self._accent, font=("Courier New", 10, "bold"), anchor="w").pack(side="left", padx=12)
        tk.Label(proposal_bar, textvariable=self._session_var, bg=BG, fg="#64748b", font=("Courier New", 8), anchor="e").pack(side="right", padx=12)

        overlay_row = tk.Frame(self, bg=BG, pady=2)
        overlay_row.pack(fill="x")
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
                command=self._refresh_preview,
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
        self._preview_status = StatusPane(preview_body, show_action_button=False, show_lives=False)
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

    def _set_running(self, running: bool):
        self._running = running
        self._start_btn.config(state="disabled" if running else "normal")

    def _refresh_lives_label(self):
        self._lives_var.set(f"Lives: {self._simulator_lives()}")

    def _simulator_lives(self) -> int:
        status_pane = getattr(self._simulator, "_status_pane", None)
        if status_pane is None:
            return 0
        return status_pane.get_lives()

    def _validate_context(self):
        if self._simulator.obj_mgr is None or self._simulator.label_map is None:
            messagebox.showinfo("No map", "Load a map in the SIMULATE subtab first.")
            return None
        if self._simulator._original_tensor is None:
            messagebox.showwarning("No 3-D tensor", "Load the map via MAP VIEWER using the tensor first.")
            return None
        if not self._simulator._rx_zone:
            messagebox.showinfo("No RX zone", "Paint an RX zone in the SIMULATE subtab first.")
            return None
        if self._mode in {MODE_BLACKBOX, MODE_MORPHEUS} and not self._simulator._tx_cells:
            messagebox.showinfo("No TX", "Place at least one TX marker in the SIMULATE subtab first.")
            return None
        if self._mode == MODE_MORPHEUS and self._simulator._rel_mgr is None:
            messagebox.showinfo("No relations", "Assign friend/enemy relations before running Morpheus.")
            return None
        if self._mode == MODE_MORPHEUS and not self._simulator._zone_mgr.zone_maps:
            messagebox.showinfo("No zones", "Paint friend/enemy zones before running Morpheus.")
            return None
        return {
            "label_map": self._simulator.obj_mgr.build_current_map(),
            "original_tensor": self._simulator._original_tensor,
            "rel_mgr": self._simulator._rel_mgr,
            "zone_mgr": self._simulator._zone_mgr,
            "tx_cells": list(self._simulator._tx_cells),
            "rx_zone": set(self._simulator._rx_zone),
            "locked_oids": set(self._simulator._locked_oids),
        }

    def _session_export_context(self) -> tuple[str, str]:
        top = self.winfo_toplevel()
        session_mgr = getattr(top, "session_mgr", None)
        username = getattr(session_mgr, "username", None) or getattr(top, "user_name", None) or "default_user"
        base_dir = getattr(session_mgr, "base_dir", "sessions") or "sessions"
        return username, base_dir

    def _start(self):
        if self._running:
            return
        ctx = self._validate_context()
        if ctx is None:
            return

        requested_attempts = max(1, int(self._attempts_var.get()))
        available_lives = self._simulator_lives()
        actual_attempts = min(requested_attempts, available_lives)
        if actual_attempts <= 0:
            messagebox.showwarning("No Lives Left", "No lives remaining for automated search.")
            return
        if requested_attempts > available_lives:
            self._log(f"Requested {requested_attempts} attempts but only {available_lives} lives remain; reducing to {actual_attempts}.")
        if not self._simulator._status_pane.consume_life(count=actual_attempts):
            return
        self._refresh_lives_label()

        self._stop_cycle()
        self._set_running(True)
        self._status_var.set("Running automated search… logs are streaming below.")
        self._proposal_var.set("Search in progress…")

        config = SearchConfig(
            attempts=actual_attempts,
            beam_width=max(1, int(self._beam_var.get())),
            top_k=max(1, int(self._topk_var.get())),
            samples_per_object=max(1, int(self._samples_var.get())),
        )
        session_username, session_base_dir = self._session_export_context()
        self._engine = LayoutSearchEngine(
            label_map=ctx["label_map"],
            original_tensor=ctx["original_tensor"],
            rel_mgr=ctx["rel_mgr"],
            zone_mgr=ctx["zone_mgr"],
            tx_cells=ctx["tx_cells"],
            rx_zone=ctx["rx_zone"],
            locked_oids=ctx["locked_oids"],
            mode=self._mode,
            config=config,
            impactful_finder=impactful_object_finder,
            ui_callback=self._log,
            runtime_logger=self._runtime_logger,
            session_username=session_username,
            session_base_dir=session_base_dir,
        )
        self._run_started_at = time.perf_counter()
        self._runtime_logger.log(
            tab=self._mode,
            tool="generate",
            stage="start",
            runtime_ms=0.0,
            details=(
                f"attempts={actual_attempts} beam={config.beam_width} "
                f"samples={config.samples_per_object} top_k={config.top_k}"
            ),
        )

        def _worker():
            try:
                result = self._engine.run()
                self.after(0, lambda r=result: self._on_done(r))
            except Exception as exc:
                self.after(0, lambda err=str(exc): self._on_error(err))

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def _stop(self):
        if self._engine is not None:
            self._engine.stop()
            self._runtime_logger.log(
                tab=self._mode,
                tool="generate",
                stage="stop_requested",
                runtime_ms=0.0,
            )
        self._stop_cycle()
        self._status_var.set("Stopping automated search…")

    def _on_done(self, result: dict):
        self._set_running(False)
        self._engine = None
        runtime_ms = 0.0
        if self._run_started_at is not None:
            runtime_ms = (time.perf_counter() - self._run_started_at) * 1000.0
            self._run_started_at = None
        self._proposals = list(result.get("top_proposals", []))
        self._proposal_index = 0
        self._session_var.set(f"Session: {result.get('session_dir', '—')}")
        self._simulator._impactful_oids = set(result.get("impactful_oids", []))
        self._simulator._render()
        self._refresh_lives_label()
        self._runtime_logger.log(
            tab=self._mode,
            tool="generate",
            stage="complete",
            runtime_ms=runtime_ms,
            details=f"proposals={len(self._proposals)} session={result.get('session_dir', '')}",
        )
        if self._proposals:
            self._status_var.set(f"Search complete. {len(self._proposals)} proposal(s) ready.")
            self._show_proposal(0)
        else:
            self._status_var.set("Search complete, but no proposals were produced.")
            self._proposal_var.set("No proposals.")

    def _on_error(self, err: str):
        self._set_running(False)
        self._engine = None
        runtime_ms = 0.0
        if self._run_started_at is not None:
            runtime_ms = (time.perf_counter() - self._run_started_at) * 1000.0
            self._run_started_at = None
        self._refresh_lives_label()
        self._status_var.set("Automated search failed. See logs for details.")
        self._runtime_logger.log(
            tab=self._mode,
            tool="generate",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=err,
        )
        messagebox.showerror("Automated search failed", err)

    def _ensure_preview_canvas(self, rows: int, cols: int):
        if self._preview_canvas is not None and self._preview_canvas.rows == rows and self._preview_canvas.cols == cols:
            return
        for widget in self._preview_canvas_host.winfo_children():
            widget.destroy()
        cell = auto_cell(rows, cols)
        self._preview_canvas = VoxelMapCanvas(self._preview_canvas_host, rows, cols, cell)
        self._preview_canvas.pack(fill="both", expand=True)

    def _std_to_rgb(self, std_map: np.ndarray, rows: int, cols: int) -> np.ndarray:
        return std_to_rgb_array(std_map, rows, cols)

    def _current_rem_artifact(self, proposal) -> tuple[np.ndarray, np.ndarray, str]:
        rows, cols = proposal.label_map.shape
        mode = self._overlay_mode.get()
        if mode == "max":
            return sinr_to_rgb_array(proposal.evaluation["agg_max_linear"], rows, cols), proposal.evaluation["agg_max_linear"], "max"
        if mode == "std":
            return self._std_to_rgb(proposal.evaluation["agg_std_db"], rows, cols), proposal.evaluation["agg_std_db"], "std"
        return sinr_to_rgb_array(proposal.evaluation["agg_median_linear"], rows, cols), proposal.evaluation["agg_median_linear"], "median"

    def _save_current_rem(self):
        if not self._proposals:
            messagebox.showinfo("No REM", "Generate or load a proposal first.")
            return
        proposal = self._proposals[self._proposal_index]
        overlay, raw_map, mode = self._current_rem_artifact(proposal)
        try:
            with self._runtime_logger.timed(
                tab=self._mode,
                tool="save_rem",
                stage="save",
                details=f"proposal={self._proposal_index + 1} mode={mode}",
            ):
                saved = save_rem_artifacts(
                    overlay,
                    raw_map,
                    prefix=f"{self._mode}_rem",
                    label=f"p{self._proposal_index + 1:02d}_{mode}",
                )
        except Exception as exc:
            messagebox.showerror("Save REM failed", str(exc))
            return
        self._status_var.set(f"Saved REM → screenshots/{os.path.basename(saved['folder_path'])}")

    def _show_proposal(self, index: int):
        if not self._proposals:
            return
        self._proposal_index = index % len(self._proposals)
        proposal = self._proposals[self._proposal_index]
        rows, cols = proposal.label_map.shape
        self._ensure_preview_canvas(rows, cols)

        obj_mgr = ObjectManager(proposal.label_map)
        overlay, _, _ = self._current_rem_artifact(proposal)
        self._preview_canvas.set_sinr_overlay(overlay)
        self._preview_canvas.clear_zone_overlay()
        self._preview_canvas.render(obj_mgr=obj_mgr, rel_mgr=self._simulator._rel_mgr)

        self._preview_status.update_matrix(obj_mgr)
        self._preview_status.reset_scores()
        self._preview_status.set_sim_refs(obj_mgr, self._simulator._rel_mgr, self._simulator._zone_mgr, rows, cols)
        self._preview_status.refresh_cost_matrix(obj_mgr, self._simulator._rel_mgr)
        self._preview_status.update_throughput(proposal.evaluation["throughput_db"])

        if self._mode == MODE_MORPHEUS:
            heuristic = proposal.evaluation.get("heuristic_breakdown", {}).get("score", 0.0)
            self._proposal_var.set(
                f"Proposal {self._proposal_index + 1}/{len(self._proposals)}"
                f"  |  attempt {proposal.attempt}"
                f"  |  heuristic: {heuristic:.2f}"
                f"  |  RX median: {proposal.evaluation['throughput_db']:.2f} dB"
                f"  |  RX max: {proposal.evaluation['max_throughput_db']:.2f} dB"
                f"  |  RX std: {proposal.evaluation['agg_std_mean_db']:.2f} dB"
            )
        else:
            self._proposal_var.set(
                f"Proposal {self._proposal_index + 1}/{len(self._proposals)}"
                f"  |  attempt {proposal.attempt}"
                f"  |  RX Median Throughput: {proposal.evaluation['throughput_db']:.2f} dB"
                f"  |  RX max: {proposal.evaluation['max_throughput_db']:.2f} dB"
                f"  |  RX std: {proposal.evaluation['agg_std_mean_db']:.2f} dB"
            )
        if proposal.save_dir:
            self._status_var.set(f"Showing {proposal.save_dir}")

    def _refresh_preview(self):
        if self._proposals:
            self._show_proposal(self._proposal_index)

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

    def reset_results(self, reason: str | None = None):
        self._stop_cycle()
        self._proposals = []
        self._proposal_index = 0
        self._engine = None
        self._thread = None
        self._proposal_var.set("No proposals yet.")
        self._session_var.set("Session: —")
        if reason:
            self._status_var.set(reason)
        if self._preview_canvas_host is not None:
            for widget in self._preview_canvas_host.winfo_children():
                widget.destroy()
        self._preview_canvas = None
        self._preview_status.update_matrix(None)
        self._preview_status.reset_scores()
