"""Tk tabs for map viewing, relation editing, zone editing, and simulation."""

from __future__ import annotations

import math
import os
import tempfile
import threading
import time
import tkinter as tk
import csv
from tkinter import filedialog, messagebox

import numpy as np

from ..ap_incremental import (
    IncrementalAPSearchResult,
    IncrementalAPSearchCache,
    build_coarse_tx_candidates,
    candidate_refinement_cells,
    tensor_layout_hash,
)
from ..config import BG, HAS_PD, HAS_SINR, HP_RX_SEARCH_RADIUS_VOXELS, HP_SINR_FREQ, HP_SINR_TX, HP_SINR_VOXSZ, PANEL_BG, RX_MARKER_COLOR, RX_MARKER_LABEL, RX_MARKER_OUTLINE, TX_MARKER_COLOR, TX_MARKER_LABEL, TX_MARKER_OUTLINE, VoxelSINRMapper
from ..data import ObjectManager, Projection2D, RelationManager, reconstruct_3d_tensor
from ..evaluation_exports import std_to_rgb_array
from ..rendering import save_rem_artifacts, sinr_to_rgb_array, zone_to_rgb_array
from ..runtime_logging import get_runtime_logger
from ..scoring import score_zone_norm
from ..sinr_metrics import normalize_sinr_tensor, summarize_sinr_tensor
from ..throughput_model import DEFAULT_THROUGHPUT_MODEL, format_mbps
from ..ui import RelationVoxelCanvas, StatusPane, VoxelMapCanvas
from ..utils import auto_cell, obj_color
import json  # needed by SimulatorTab._save_txrx_json
from impactful_object_finder import impactful_object_finder

# ── SimulatorTab constants ───────────────────────────────────────────────────
_RX_ZONE_FILL  = "#E8E8E8"   # fill colour for painted RX zone cells
_RX_ZONE_ALPHA = 0.35
_TX_MARKER_RADIUS_PX = 5
_TX_REMOVE_TAG = "tx_remove"


class MapViewerTab(tk.Frame):
    """Load and preview voxel tensors, CSVs, and 2D label maps."""

    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._runtime_logger = get_runtime_logger(self)
        self.label_map = None
        self._proj = Projection2D()
        self._canvas_host = None
        self._mc = None
        self._build_ui()

    def _build_ui(self):
        tb = tk.Frame(self, bg=BG, pady=6)
        tb.pack(fill="x")
        bkw = dict(bg="#e2e8f0", fg="#0f766e", font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2", activebackground="#dbeafe", activeforeground="#0f766e")
        tk.Label(tb, text="MAP VIEWER", bg=BG, fg="#0f766e", font=("Courier New", 13, "bold")).pack(side="left", padx=10)
        tk.Button(tb, text="📦 Load Tensor (.npy)", command=self._load_tensor, **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="📄 Load CSV", command=self._load_csv, **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="🗺  Load 2D Map (.npy)", command=self._load_2d, **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save 2D Map", command=self._save_2d, bg="#dbeafe", fg="#047857", font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2", activebackground="#bfdbfe", activeforeground="#047857").pack(side="left", padx=3)
        self._status = tk.Label(tb, text="Load a voxel_tensor.npy, voxel_clusters.csv, or label_map_2d.npy", bg=BG, fg="#475569", font=("Courier New", 9))
        self._status.pack(side="right", padx=10)
        self._info = tk.Label(self, text="", bg=PANEL_BG, fg="#475569", font=("Courier New", 9), pady=5, anchor="w")
        self._info.pack(fill="x", padx=14)

    def _load_tensor(self):
        p = filedialog.askopenfilename(title="Select voxel_tensor.npy", filetypes=[("NumPy", "*.npy")])
        if not p:
            return
        try:
            with self._runtime_logger.timed(
                tab="map_viewer",
                tool="load_tensor",
                stage="project",
                details=os.path.basename(p),
            ):
                self._proj.load_tensor(p).project()
                self._show(self._proj.get(), f"Tensor {os.path.basename(p)}")
        except Exception as ex:
            messagebox.showerror("Load error", str(ex))

    def _load_csv(self):
        p = filedialog.askopenfilename(title="Select voxel_clusters.csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            with self._runtime_logger.timed(
                tab="map_viewer",
                tool="load_csv",
                stage="rasterize",
                details=os.path.basename(p),
            ):
                self._proj.load_csv(p)
                self._show(self._proj.get(), f"CSV {os.path.basename(p)}")
        except Exception as ex:
            messagebox.showerror("Load error", str(ex))

    def _load_2d(self):
        p = filedialog.askopenfilename(title="Select label_map_2d.npy", filetypes=[("NumPy", "*.npy")])
        if not p:
            return
        try:
            with self._runtime_logger.timed(
                tab="map_viewer",
                tool="load_2d_map",
                stage="display",
                details=os.path.basename(p),
            ):
                self._proj.load_npy(p)
                self._show(self._proj.get(), f"2D map {os.path.basename(p)}")
        except Exception as ex:
            messagebox.showerror("Load error", str(ex))

    def _save_2d(self):
        """Save the currently displayed 2D label map."""
        if self.label_map is None:
            messagebox.showinfo("Nothing to save", "Load a map first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".npy", filetypes=[("NumPy", "*.npy")], initialfile="label_map_2d.npy")
        if p:
            with self._runtime_logger.timed(
                tab="map_viewer",
                tool="save_2d_map",
                stage="save",
                details=os.path.basename(p),
            ):
                np.save(p, self.label_map)
            self._status.config(text=f"Saved → {os.path.basename(p)}")

    def _show(self, label_map, source):
        self.label_map = label_map
        rows, cols = label_map.shape
        n = int(label_map.max())
        occ = int(np.count_nonzero(label_map))
        self._info.config(text=f"  Shape: {rows}×{cols}   Clusters: {n}   Occupied: {occ}   Coverage: {occ / (rows * cols) * 100:.1f}%")
        if self._canvas_host:
            self._canvas_host.destroy()
        self._canvas_host = tk.Frame(self, bg=BG)
        self._canvas_host.pack(fill="both", expand=True, padx=10, pady=6)
        cell = auto_cell(rows, cols)
        self._mc = VoxelMapCanvas(self._canvas_host, rows, cols, cell)
        self._mc.pack(fill="both", expand=True)
        self._mc.render(label_map=label_map)
        self._status.config(text=f"Loaded: {source}   ({rows}×{cols}, cell={cell}px)")

    def get_label_map(self):
        """Return the currently displayed label map."""
        return self.label_map.copy() if self.label_map is not None else None


class RelationTab(tk.Frame):
    """Assign friend and enemy relations between clusters."""

    def __init__(self, parent, zone_mgr):
        super().__init__(parent, bg=BG)
        self._runtime_logger = get_runtime_logger(self)
        self.label_map = None
        self.obj_mgr = None
        self.rel_mgr = None
        self._zone_mgr = zone_mgr
        self._subject_oid = None
        self._mode = None
        self._mc = None
        self._canvas_host = None
        self._cluster_btns = {}
        self._build_ui()

    def _build_ui(self):
        tb = tk.Frame(self, bg=BG, pady=6)
        tb.pack(fill="x")
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2")
        tk.Label(tb, text="ASSIGN RELATIONS", bg=BG, fg="#047857", font=("Courier New", 13, "bold")).pack(side="left", padx=10)
        tk.Button(tb, text="📂 Load Map", command=self._load_map_dialog, bg="#e2e8f0", fg="#0f766e", activebackground="#dbeafe", activeforeground="#0f766e", **bkw).pack(side="left", padx=3)
        self._friend_btn = tk.Button(tb, text="💚 FRIEND", command=lambda: self._set_mode("friend"), bg="#dcfce7", fg="#047857", activebackground="#bbf7d0", activeforeground="#047857", **bkw)
        self._friend_btn.pack(side="left", padx=3)
        self._enemy_btn = tk.Button(tb, text="❤️ ENEMY", command=lambda: self._set_mode("enemy"), bg="#fee2e2", fg="#e63946", activebackground="#fecaca", activeforeground="#ff5555", **bkw)
        self._enemy_btn.pack(side="left", padx=3)
        tk.Button(tb, text="📂 Load Relations", command=self._load, bg="#e2e8f0", fg="#0369a1", activebackground="#dbeafe", activeforeground="#0369a1", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save Relations", command=self._save, bg="#dbeafe", fg="#047857", activebackground="#bfdbfe", activeforeground="#047857", **bkw).pack(side="left", padx=3)
        self._status = tk.Label(tb, text="Load a map. Left-click a cluster to select it as subject.", bg=BG, fg="#475569", font=("Courier New", 9))
        self._status.pack(side="right", padx=10)
        info = tk.Frame(self, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        self._subject_lbl = tk.Label(info, text="Subject: none", bg=PANEL_BG, fg="#0f3b82", font=("Courier New", 11, "bold"))
        self._subject_lbl.pack(side="left", padx=14)
        self._mode_lbl = tk.Label(info, text="Mode: —", bg=PANEL_BG, fg="#475569", font=("Courier New", 11, "bold"))
        self._mode_lbl.pack(side="left", padx=20)
        tk.Label(info, text="Left-click = select subject  │  💚/❤️ = mode  │  Click other = assign  │  Right-click = reset  │  ESC = deselect", bg=PANEL_BG, fg="#64748b", font=("Courier New", 8)).pack(side="right", padx=10)
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=10, pady=6)
        self._canvas_host = tk.Frame(main, bg=BG)
        self._canvas_host.pack(side="left", fill="both", expand=True)
        self._build_cluster_sidebar(main)
        self.after(200, self._bind_keys)

    def _build_cluster_sidebar(self, parent):
        right = tk.Frame(parent, bg=PANEL_BG, width=180)
        right.pack(side="right", fill="y", padx=(6, 0))
        right.pack_propagate(False)
        tk.Label(right, text="CLUSTERS", bg=PANEL_BG, fg="#0f766e", font=("Courier New", 9, "bold")).pack(pady=(8, 0))
        tk.Label(right, text="click to select  │  ✔ = done", bg=PANEL_BG, fg="#64748b", font=("Courier New", 7)).pack()
        lc = tk.Canvas(right, bg=PANEL_BG, highlightthickness=0)
        lsb = tk.Scrollbar(right, orient="vertical", command=lc.yview)
        lc.configure(yscrollcommand=lsb.set)
        lsb.pack(side="right", fill="y")
        lc.pack(side="left", fill="both", expand=True)
        self._cluster_list_frame = tk.Frame(lc, bg=PANEL_BG)
        lc.create_window((0, 0), window=self._cluster_list_frame, anchor="nw")
        self._cluster_list_frame.bind("<Configure>", lambda e: lc.configure(scrollregion=lc.bbox("all")))

    def _bind_keys(self):
        self.winfo_toplevel().bind("<Escape>", lambda e: self._deselect())

    def _load(self):
        p = filedialog.askdirectory(title="Select relations directory")
        if not p or self.rel_mgr is None:
            return
        try:
            with self._runtime_logger.timed(
                tab="relations",
                tool="load_relations",
                stage="load",
                details=os.path.basename(p.rstrip(os.sep)) or p,
            ):
                for oid in self.rel_mgr.oids:
                    f = os.path.join(p, f"cluster_{oid:02d}_relations.npy")
                    if not os.path.exists(f):
                        continue
                    arr = np.load(f)
                    for other in range(len(arr)):
                        if other != oid:
                            self.rel_mgr.set_relation(oid, other, int(arr[other]))
            self._status.config(text="Relations loaded.")
            self._render()
            self._refresh_cluster_list()
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def _load_map_dialog(self):
        p = filedialog.askopenfilename(title="Load 2D label map (.npy)", filetypes=[("NumPy", "*.npy")])
        if p:
            self.load_label_map(np.load(p).astype(np.int32))

    def load_label_map(self, label_map):
        """Initialize the relation editor from a 2D label map."""
        with self._runtime_logger.timed(
            tab="relations",
            tool="load_map",
            stage="initialize",
            details=f"shape={label_map.shape}",
        ):
            if label_map.ndim == 3:
                proj = Projection2D()
                proj.tensor = label_map
                label_map = proj.project().get()
            if label_map.ndim != 2:
                raise ValueError(f"Expected 2D label_map, got shape {label_map.shape}")
            self.label_map = label_map.copy()
            self.obj_mgr = ObjectManager(label_map)
            self.rel_mgr = RelationManager(self.obj_mgr.oids)
            self._subject_oid = None
            self._mode = None
            self._cluster_btns.clear()
            self._rebuild_canvas()
            self._rebuild_cluster_list()
            rows, cols = label_map.shape
            self._status.config(text=f"Loaded {rows}×{cols}, {len(self.obj_mgr.oids)} clusters.")
            self._update_indicator()

    def _rebuild_canvas(self):
        for w in self._canvas_host.winfo_children():
            w.destroy()
        rows, cols = self.label_map.shape
        cell = auto_cell(rows, cols)
        self._mc = RelationVoxelCanvas(self._canvas_host, rows, cols, cell)
        self._mc.pack(fill="both", expand=True)
        self._mc.bind_event("<Button-1>", self._on_left_click)
        self._mc.bind_event("<Button-3>", self._on_right_click)
        self._render()

    def _render(self):
        if self._mc is None or self.label_map is None:
            return
        zm = self._zone_mgr.current() if self._zone_mgr is not None else None
        if zm is None:
            self._mc.clear_zone_overlay()
            self._mc.render(obj_mgr=self.obj_mgr, selected_oid=self._subject_oid, rel_mgr=self.rel_mgr)
        else:
            self._mc.set_zone_overlay(zone_to_rgb_array(zm))
            self._mc.render(obj_mgr=self.obj_mgr, selected_oid=self._subject_oid, rel_mgr=self.rel_mgr, force_zone=True)

    def _rebuild_cluster_list(self):
        for w in self._cluster_list_frame.winfo_children():
            w.destroy()
        self._cluster_btns.clear()
        if self.obj_mgr is None:
            return
        for oid in self.obj_mgr.oids:
            col = obj_color(oid)
            btn = tk.Button(self._cluster_list_frame, text=f"  Cluster {oid}", anchor="w", bg=PANEL_BG, fg=col, font=("Courier New", 9), relief="flat", cursor="hand2", activebackground="#e2e8f0", activeforeground=col, command=lambda o=oid: self._select_subject(o))
            btn.pack(fill="x", pady=1)
            self._cluster_btns[oid] = btn

    def _refresh_cluster_list(self):
        if self.rel_mgr is None:
            return
        for oid, btn in self._cluster_btns.items():
            done = self.rel_mgr.is_cluster_done(oid)
            is_sub = oid == self._subject_oid
            prefix = "✔ " if done else "  "
            fg = "#047857" if done else obj_color(oid)
            btn.config(text=f"{prefix}Cluster {oid}", fg=fg, relief="sunken" if is_sub else "flat")

    def _set_mode(self, mode):
        if self.rel_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        if self._subject_oid is None:
            self._status.config(text="Select a subject cluster first.")
            return
        self._mode = mode
        self._update_indicator()

    def _update_indicator(self):
        if self._subject_oid is not None:
            self._subject_lbl.config(text=f"Subject: cluster {self._subject_oid}", fg=obj_color(self._subject_oid))
        else:
            self._subject_lbl.config(text="Subject: none", fg="#0f3b82")
        if self._mode == "friend":
            self._friend_btn.config(bg="#bbf7d0", relief="sunken")
            self._enemy_btn.config(bg="#fee2e2", relief="flat")
            self._mode_lbl.config(text="Mode: 💚 FRIEND", fg="#047857")
        elif self._mode == "enemy":
            self._friend_btn.config(bg="#dcfce7", relief="flat")
            self._enemy_btn.config(bg="#fecaca", relief="sunken")
            self._mode_lbl.config(text="Mode: ❤️ ENEMY", fg="#e63946")
        else:
            self._friend_btn.config(bg="#dcfce7", relief="flat")
            self._enemy_btn.config(bg="#fee2e2", relief="flat")
            self._mode_lbl.config(text="Mode: —", fg="#475569")
        self._refresh_cluster_list()

    def _select_subject(self, oid):
        self._subject_oid = oid
        self._mode = None
        self._update_indicator()
        self._render()

    def _on_left_click(self, event):
        if self.obj_mgr is None:
            return
        r, c = self._mc.pixel_to_grid(event.x, event.y)
        if r is None:
            self._deselect()
            return
        oid = self.obj_mgr.object_at(r, c)
        if oid is None:
            self._deselect()
            return
        if self._subject_oid is None:
            self._select_subject(oid)
            return
        if oid == self._subject_oid:
            self._deselect()
            return
        if self._mode is None:
            self._status.config(text="Choose 💚 FRIEND or ❤️ ENEMY first.")
            return
        self.rel_mgr.set_relation(self._subject_oid, oid, 1 if self._mode == "friend" else -1)
        self._runtime_logger.log(
            tab="relations",
            tool="assign_relation",
            stage=self._mode,
            runtime_ms=0.0,
            details=f"subject={self._subject_oid} target={oid}",
        )
        self._update_indicator()
        self._render()

    def _on_right_click(self, event):
        if self.obj_mgr is None or self.rel_mgr is None or self._subject_oid is None:
            return
        r, c = self._mc.pixel_to_grid(event.x, event.y)
        if r is None:
            return
        oid = self.obj_mgr.object_at(r, c)
        if oid is None or oid == self._subject_oid:
            return
        self.rel_mgr.set_relation(self._subject_oid, oid, 0)
        self._runtime_logger.log(
            tab="relations",
            tool="assign_relation",
            stage="reset",
            runtime_ms=0.0,
            details=f"subject={self._subject_oid} target={oid}",
        )
        self._update_indicator()
        self._render()

    def _deselect(self):
        self._subject_oid = None
        self._mode = None
        self._update_indicator()
        self._render()

    def _save(self):
        if self.rel_mgr is None:
            messagebox.showinfo("Nothing to save", "Load a map first.")
            return
        out_dir = filedialog.askdirectory(title="Choose output directory")
        if not out_dir:
            return
        with self._runtime_logger.timed(
            tab="relations",
            tool="save_relations",
            stage="save",
            details=os.path.basename(out_dir.rstrip(os.sep)) or out_dir,
        ):
            saved_to = self.rel_mgr.save(out_dir)
        messagebox.showinfo("Relations saved", f"Saved {len(self.rel_mgr.oids)} relation files to:\n{saved_to}")


class ZoneTab(tk.Frame):
    """Paint per-cluster friend and danger zones."""

    def __init__(self, parent, zone_mgr_ref):
        super().__init__(parent, bg=BG)
        self._runtime_logger = get_runtime_logger(self)
        self._zone_mgr = zone_mgr_ref
        self.label_map = None
        self.obj_mgr = None
        self._mc = None
        self._canvas_host = None
        self._cluster_btns = {}
        self._paint_mode = None
        self._brush_size = tk.IntVar(value=1)
        self._is_painting = False
        self._paint_started_at = None
        self._build_ui()

    def _build_ui(self):
        tb = tk.Frame(self, bg=BG, pady=6)
        tb.pack(fill="x")
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2")
        tk.Label(tb, text="ASSIGN ZONES", bg=BG, fg="#047857", font=("Courier New", 13, "bold")).pack(side="left", padx=10)
        tk.Button(tb, text="📂 Load Map", command=self._load_map_dialog, bg="#e2e8f0", fg="#0f766e", activebackground="#dbeafe", activeforeground="#0f766e", **bkw).pack(side="left", padx=3)
        self._friend_btn = tk.Button(tb, text="🟢 FRIEND ZONE", command=lambda: self._set_paint_mode("friend"), bg="#dcfce7", fg="#047857", activebackground="#bbf7d0", activeforeground="#047857", **bkw)
        self._friend_btn.pack(side="left", padx=3)
        self._danger_btn = tk.Button(tb, text="🔴 DANGER ZONE", command=lambda: self._set_paint_mode("danger"), bg="#fee2e2", fg="#e63946", activebackground="#fecaca", activeforeground="#ff5555", **bkw)
        self._danger_btn.pack(side="left", padx=3)
        self._erase_btn = tk.Button(tb, text="⬜ ERASE", command=lambda: self._set_paint_mode("erase"), bg="#e2e8f0", fg="#475569", activebackground="#dbeafe", activeforeground="#0f172a", **bkw)
        self._erase_btn.pack(side="left", padx=3)
        tk.Button(tb, text="🗑 Clear All", command=self._clear_all, bg="#e2e8f0", fg="#0f3b82", activebackground="#dbeafe", activeforeground="#0f3b82", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save Zones", command=self._save_zones, bg="#dbeafe", fg="#047857", activebackground="#bfdbfe", activeforeground="#047857", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="📂 Load Zones", command=self._load_zones, bg="#e2e8f0", fg="#0369a1", activebackground="#dbeafe", activeforeground="#0369a1", **bkw).pack(side="left", padx=3)
        self._status = tk.Label(tb, text="Load a map, select a zone mode, then paint on the grid.", bg=BG, fg="#475569", font=("Courier New", 9))
        self._status.pack(side="right", padx=10)

        info = tk.Frame(self, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        self._mode_lbl = tk.Label(info, text="Mode: —", bg=PANEL_BG, fg="#0f3b82", font=("Courier New", 11, "bold"))
        self._mode_lbl.pack(side="left", padx=14)
        tk.Label(info, text="Brush:", bg=PANEL_BG, fg="#475569", font=("Courier New", 10)).pack(side="left", padx=(20, 4))
        self._brush_slider = tk.Scale(info, from_=0, to=10, orient="horizontal", variable=self._brush_size, bg=PANEL_BG, fg="#0f766e", troughcolor="#e2e8f0", highlightthickness=0, length=120, showvalue=True, font=("Courier New", 8))
        self._brush_slider.pack(side="left")
        tk.Label(info, text="Left-drag = paint  │  Ctrl+Z = undo stroke  │  Clusters shown as overlay", bg=PANEL_BG, fg="#64748b", font=("Courier New", 8)).pack(side="right", padx=10)

        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=10, pady=6)
        self._canvas_host = tk.Frame(main, bg=BG)
        self._canvas_host.pack(side="left", fill="both", expand=True)
        right = tk.Frame(main, bg=PANEL_BG, width=180)
        right.pack(side="right", fill="y", padx=(6, 0))
        right.pack_propagate(False)
        tk.Label(right, text="CLUSTERS", bg=PANEL_BG, fg="#0f766e", font=("Courier New", 9, "bold")).pack(pady=(8, 0))
        tk.Label(right, text="(shown as overlay)", bg=PANEL_BG, fg="#64748b", font=("Courier New", 7)).pack()
        stats_frame = tk.LabelFrame(right, text=" ZONE STATS ", bg=PANEL_BG, fg="#0369a1", font=("Courier New", 8, "bold"), bd=1, relief="solid")
        stats_frame.pack(fill="x", padx=6, pady=8)
        self._friend_count_var = tk.StringVar(value="Friend: 0")
        self._danger_count_var = tk.StringVar(value="Danger: 0")
        tk.Label(stats_frame, textvariable=self._friend_count_var, bg=PANEL_BG, fg="#047857", font=("Consolas", 9)).pack(anchor="w", padx=4)
        tk.Label(stats_frame, textvariable=self._danger_count_var, bg=PANEL_BG, fg="#e63946", font=("Consolas", 9)).pack(anchor="w", padx=4)
        lc = tk.Canvas(right, bg=PANEL_BG, highlightthickness=0)
        lsb = tk.Scrollbar(right, orient="vertical", command=lc.yview)
        lc.configure(yscrollcommand=lsb.set)
        lsb.pack(side="right", fill="y")
        lc.pack(side="left", fill="both", expand=True)
        self._cluster_list_frame = tk.Frame(lc, bg=PANEL_BG)
        lc.create_window((0, 0), window=self._cluster_list_frame, anchor="nw")
        self._cluster_list_frame.bind("<Configure>", lambda e: lc.configure(scrollregion=lc.bbox("all")))
        self.after(200, self._bind_keys)

    def _bind_keys(self):
        root = self.winfo_toplevel()
        root.bind("<Control-z>", lambda e: self._undo())
        root.bind("<Control-Z>", lambda e: self._undo())

    def _load_map_dialog(self):
        p = filedialog.askopenfilename(title="Load 2D label map (.npy)", filetypes=[("NumPy", "*.npy")])
        if p:
            self.load_label_map(np.load(p).astype(np.int32))

    def load_label_map(self, label_map: np.ndarray):
        """Initialize the zone editor from a 2D label map."""
        with self._runtime_logger.timed(
            tab="zones",
            tool="load_map",
            stage="initialize",
            details=f"shape={label_map.shape}",
        ):
            self.label_map = label_map.copy()
            self.obj_mgr = ObjectManager(label_map)
            rows, cols = label_map.shape
            self._zone_mgr.resize(rows, cols)
            self._rebuild_canvas()
            self._rebuild_cluster_list()
            self._update_stats()
            self._status.config(text=f"Loaded {rows}×{cols} map with {len(self.obj_mgr.oids)} clusters.")

    def _rebuild_canvas(self):
        for w in self._canvas_host.winfo_children():
            w.destroy()
        rows, cols = self.label_map.shape
        cell = auto_cell(rows, cols)
        self._mc = VoxelMapCanvas(self._canvas_host, rows, cols, cell)
        self._mc.pack(fill="both", expand=True)
        self._mc.bind_event("<Button-1>", self._on_paint_start)
        self._mc.bind_event("<B1-Motion>", self._on_paint_drag)
        self._mc.bind_event("<ButtonRelease-1>", self._on_paint_end)
        self._render()

    def _render(self):
        if self._mc is None or self.label_map is None:
            return
        zm = self._zone_mgr.current()
        if zm is None:
            self._mc.clear_zone_overlay()
            self._mc.render(obj_mgr=self.obj_mgr)
            self._update_stats()
            return
        self._mc.set_zone_overlay(zone_to_rgb_array(zm))
        self._mc.render(obj_mgr=self.obj_mgr, selected_oid=self._zone_mgr._active_oid, force_zone=True)
        self._update_stats()

    def _rebuild_cluster_list(self):
        for w in self._cluster_list_frame.winfo_children():
            w.destroy()
        self._cluster_btns.clear()
        if self.obj_mgr is None:
            return
        for oid in self.obj_mgr.oids:
            col = obj_color(oid)
            btn = tk.Button(self._cluster_list_frame, text=f"  Cluster {oid}", anchor="w", bg=PANEL_BG, fg=col, font=("Courier New", 9), relief="flat", cursor="hand2", command=lambda o=oid: self._select_cluster(o))
            btn.pack(fill="x", pady=1)
            self._cluster_btns[oid] = btn

    def _select_cluster(self, oid):
        self._zone_mgr.set_active(oid)
        for o, btn in self._cluster_btns.items():
            btn.config(relief="sunken" if o == oid else "flat")
        self._status.config(text=f"Editing zonal affinity for Cluster {oid}")
        self._render()

    def _update_stats(self):
        zm = self._zone_mgr.current()
        if zm is None:
            self._friend_count_var.set("Friend: 0")
            self._danger_count_var.set("Danger: 0")
            return
        self._friend_count_var.set(f"Friend: {int((zm == 1).sum())} cells")
        self._danger_count_var.set(f"Danger: {int((zm == -1).sum())} cells")

    def _set_paint_mode(self, mode: str):
        self._paint_mode = mode
        colors = {"friend": "#bbf7d0", "danger": "#fecaca", "erase": "#e5e7eb"}
        self._friend_btn.config(bg=colors["friend"] if mode == "friend" else "#dcfce7", relief="sunken" if mode == "friend" else "flat")
        self._danger_btn.config(bg=colors["danger"] if mode == "danger" else "#fee2e2", relief="sunken" if mode == "danger" else "flat")
        self._erase_btn.config(bg=colors["erase"] if mode == "erase" else "#e2e8f0", relief="sunken" if mode == "erase" else "flat")
        labels = {"friend": "Mode: 🟢 FRIEND ZONE", "danger": "Mode: 🔴 DANGER ZONE", "erase": "Mode: ⬜ ERASE"}
        fg = {"friend": "#047857", "danger": "#e63946", "erase": "#475569"}
        self._mode_lbl.config(text=labels[mode], fg=fg[mode])

    def _brush_value(self) -> int:
        return {"friend": 1, "danger": -1, "erase": 0}.get(self._paint_mode, 0)

    def _on_paint_start(self, event):
        if self._paint_mode is None or self._mc is None:
            return
        self._zone_mgr.begin_stroke()
        self._is_painting = True
        self._paint_started_at = time.perf_counter()
        r, c = self._mc.pixel_to_grid_clamped(event.x, event.y)
        self._zone_mgr.paint(r, c, self._brush_value(), self._brush_size.get())
        self._render()

    def _on_paint_drag(self, event):
        if not self._is_painting or self._paint_mode is None or self._mc is None:
            return
        r, c = self._mc.pixel_to_grid_clamped(event.x, event.y)
        self._zone_mgr.paint(r, c, self._brush_value(), self._brush_size.get())
        self._render()

    def _on_paint_end(self, event):
        self._zone_mgr.end_stroke()
        self._is_painting = False
        if self._paint_started_at is not None:
            self._runtime_logger.log(
                tab="zones",
                tool="paint",
                stage=self._paint_mode or "paint",
                runtime_ms=(time.perf_counter() - self._paint_started_at) * 1000.0,
                details=f"active_oid={getattr(self._zone_mgr, '_active_oid', None)} brush={self._brush_size.get()}",
            )
            self._paint_started_at = None

    def _undo(self):
        with self._runtime_logger.timed(
            tab="zones",
            tool="paint",
            stage="undo",
        ):
            undone = self._zone_mgr.undo()
        if undone:
            self._render()
            self._status.config(text="Undo — last stroke removed.")
        else:
            self._status.config(text="Nothing to undo.")

    def _clear_all(self):
        with self._runtime_logger.timed(
            tab="zones",
            tool="paint",
            stage="clear_all",
        ):
            self._zone_mgr.clear()
        self._render()
        self._status.config(text="All zones cleared.")

    def _save_zones(self):
        p = filedialog.asksaveasfilename(defaultextension=".npy", filetypes=[("NumPy", "*.npy")], initialfile="zone_maps.npy")
        if p:
            with self._runtime_logger.timed(
                tab="zones",
                tool="save_zones",
                stage="save",
                details=os.path.basename(p),
            ):
                self._zone_mgr.save(p)
            self._status.config(text=f"Zones saved → {os.path.basename(p)}")

    def _load_zones(self):
        if self.label_map is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        p = filedialog.askopenfilename(title="Load zone_maps.npy", filetypes=[("NumPy", "*.npy")])
        if p:
            with self._runtime_logger.timed(
                tab="zones",
                tool="load_zones",
                stage="load",
                details=os.path.basename(p),
            ):
                loaded = self._zone_mgr.load(p)
            if loaded:
                self._render()
                self._status.config(text=f"Zones loaded from {os.path.basename(p)}")


_QS_HATCH_COLOR  = "#ffffff"   # stipple colour for locked clusters in simulator
_QS_LOCK_FILL    = "#ede9fe"   # sidebar badge background for locked
_QS_PAD          = 2           # cell padding around footprint → friend zone


class QuasiStaticTab(tk.Frame):
    """Click clusters to lock them as quasi-static (unmovable).

    Locking a cluster:
      • Immediately writes that cluster's zone map in ZoneManager:
          footprint + PAD cells  →  friend (1)
          everything else        →  enemy  (-1)
      • Propagates the locked set to SimulatorTab so it draws white
        hatching and refuses move/rotate on those clusters.

    Unlocking clears the auto-written zone map for that cluster.
    """

    def __init__(self, parent, zone_mgr_ref):
        super().__init__(parent, bg=BG)
        self._runtime_logger = get_runtime_logger(self)
        self._zone_mgr   = zone_mgr_ref
        self.label_map   = None
        self.obj_mgr     = None
        self._mc         = None
        self._canvas_host = None
        self._locked: set[int] = set()          # OIDs currently locked
        self._hatch_ids: dict[int, list[int]] = {}  # oid → canvas item ids
        self._cluster_btns: dict[int, tk.Button] = {}
        self._sim_tab_ref = None                # set by app after construction
        self._build_ui()

    # ── public API ──────────────────────────────────────────────────────────

    def set_sim_tab(self, sim_tab):
        """Called by app shell to give us a reference to the simulator tab."""
        self._sim_tab_ref = sim_tab

    def get_locked_oids(self) -> set[int]:
        return set(self._locked)

    def load_label_map(self, label_map: np.ndarray):
        with self._runtime_logger.timed(
            tab="quasi_static",
            tool="load_map",
            stage="initialize",
            details=f"shape={label_map.shape}",
        ):
            self.label_map = label_map.copy()
            self.obj_mgr   = ObjectManager(label_map)
            self._locked.clear()
            self._hatch_ids.clear()
            self._rebuild_canvas()
            self._rebuild_sidebar()
            rows, cols = label_map.shape
            self._status.config(
                text=f"Loaded {rows}×{cols} — click clusters to lock/unlock.")
            self._propagate()

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        tb = tk.Frame(self, bg=BG, pady=6)
        tb.pack(fill="x")
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat",
                   padx=11, pady=5, cursor="hand2", activebackground="#dbeafe")
        tk.Label(tb, text="QUASI-STATIC", bg=BG, fg="#b5179e",
                 font=("Courier New", 13, "bold")).pack(side="left", padx=10)
        tk.Button(tb, text="📂 Load Map", command=self._load_map_dialog,
                  bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e",
                  **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="🔓 Unlock All", command=self._unlock_all,
                  bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82",
                  **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save Locked", command=self._save,
                  bg="#dbeafe", fg="#047857", activeforeground="#047857",
                  **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="📂 Load Locked", command=self._load,
                  bg="#e2e8f0", fg="#0369a1", activeforeground="#0369a1",
                  **bkw).pack(side="left", padx=3)
        self._status = tk.Label(
            tb, text="Load a map. Click a cluster to lock it as quasi-static.",
            bg=BG, fg="#475569", font=("Courier New", 9))
        self._status.pack(side="right", padx=10)

        info = tk.Frame(self, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        self._lock_count_lbl = tk.Label(
            info, text="Locked: 0", bg=PANEL_BG, fg="#b5179e",
            font=("Courier New", 11, "bold"))
        self._lock_count_lbl.pack(side="left", padx=14)
        tk.Label(
            info,
            text=f"Click = toggle lock  │  Locked clusters → friend zone (footprint+{_QS_PAD}px pad), rest enemy  │  Simulator: hatched + immovable",
            bg=PANEL_BG, fg="#64748b", font=("Courier New", 8)
        ).pack(side="right", padx=10)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)
        self._canvas_host = tk.Frame(body, bg=BG)
        self._canvas_host.pack(side="left", fill="both", expand=True,
                               padx=10, pady=6)
        # sidebar
        right = tk.Frame(body, bg=PANEL_BG, width=180)
        right.pack(side="right", fill="y", padx=(4, 0))
        right.pack_propagate(False)
        tk.Label(right, text="CLUSTERS", bg=PANEL_BG, fg="#b5179e",
                 font=("Courier New", 9, "bold")).pack(pady=(8, 2))
        tk.Label(right, text="🔒 = locked  🔓 = free", bg=PANEL_BG, fg="#475569",
                 font=("Courier New", 7)).pack()
        lc = tk.Canvas(right, bg=PANEL_BG, highlightthickness=0)
        lsb = tk.Scrollbar(right, orient="vertical", command=lc.yview)
        lc.configure(yscrollcommand=lsb.set)
        lsb.pack(side="right", fill="y")
        lc.pack(side="left", fill="both", expand=True)
        self._sidebar_frame = tk.Frame(lc, bg=PANEL_BG)
        lc.create_window((0, 0), window=self._sidebar_frame, anchor="nw")
        self._sidebar_frame.bind(
            "<Configure>", lambda e: lc.configure(scrollregion=lc.bbox("all")))

    # ── canvas ───────────────────────────────────────────────────────────────

    def _rebuild_canvas(self):
        for w in self._canvas_host.winfo_children():
            w.destroy()
        self._hatch_ids.clear()
        if self.label_map is None:
            return
        rows, cols = self.label_map.shape
        cell = auto_cell(rows, cols)
        self._mc = VoxelMapCanvas(self._canvas_host, rows, cols, cell)
        self._mc.pack(fill="both", expand=True)
        self._mc.bind_event("<Button-1>", self._on_click)
        self._render()

    def _render(self):
        if self._mc is None or self.obj_mgr is None:
            return
        self._mc.render(obj_mgr=self.obj_mgr)
        self._redraw_hatching()

    def _redraw_hatching(self):
        """Draw white stipple rectangles over every locked cluster's cells."""
        if self._mc is None:
            return
        cv   = self._mc._cv
        cell = self._mc.cell
        # clear old hatch items
        for ids in self._hatch_ids.values():
            for mid in ids:
                try: cv.delete(mid)
                except Exception: pass
        self._hatch_ids.clear()
        for oid in self._locked:
            if self.obj_mgr is None:
                continue
            ids = []
            for (r, c) in self.obj_mgr.cells_at(oid):
                ids.append(cv.create_rectangle(
                    c * cell, r * cell,
                    c * cell + cell, r * cell + cell,
                    fill=_QS_HATCH_COLOR, outline="",
                    stipple="gray25"))
            # lock icon at centroid
            cells = list(self.obj_mgr.cells_at(oid))
            cr = sum(r for r, _ in cells) / len(cells)
            cc = sum(c for _, c in cells) / len(cells)
            ids.append(cv.create_text(
                cc * cell + cell / 2, cr * cell + cell / 2,
                text="🔒", font=("TkDefaultFont", max(8, cell // 2))))
            self._hatch_ids[oid] = ids

    # ── sidebar ──────────────────────────────────────────────────────────────

    def _rebuild_sidebar(self):
        for w in self._sidebar_frame.winfo_children():
            w.destroy()
        self._cluster_btns.clear()
        if self.obj_mgr is None:
            return
        for oid in self.obj_mgr.oids:
            self._make_sidebar_btn(oid)
        self._refresh_sidebar()

    def _make_sidebar_btn(self, oid: int):
        col = obj_color(oid)
        btn = tk.Button(
            self._sidebar_frame,
            text=f"🔓 Cluster {oid}", anchor="w",
            bg=PANEL_BG, fg=col,
            font=("Courier New", 9), relief="flat", cursor="hand2",
            command=lambda o=oid: self._toggle(o))
        btn.pack(fill="x", pady=1)
        self._cluster_btns[oid] = btn

    def _refresh_sidebar(self):
        for oid, btn in self._cluster_btns.items():
            locked = oid in self._locked
            btn.config(
                text=f"🔒 Cluster {oid}" if locked else f"🔓 Cluster {oid}",
                bg=_QS_LOCK_FILL if locked else PANEL_BG,
                relief="sunken" if locked else "flat")
        self._lock_count_lbl.config(text=f"Locked: {len(self._locked)}")

    # ── toggle logic ─────────────────────────────────────────────────────────

    def _on_click(self, event):
        if self.obj_mgr is None or self._mc is None:
            return
        r, c = self._mc.pixel_to_grid(event.x, event.y)
        if r is None:
            return
        oid = self.obj_mgr.object_at(r, c)
        if oid is None:
            return
        self._toggle(oid)

    def _toggle(self, oid: int):
        if oid in self._locked:
            self._unlock(oid)
        else:
            self._lock(oid)
        self._refresh_sidebar()
        self._render()
        self._propagate()

    def _lock(self, oid: int):
        self._locked.add(oid)
        self._write_zone(oid, locked=True)
        self._runtime_logger.log(
            tab="quasi_static",
            tool="toggle_lock",
            stage="lock",
            runtime_ms=0.0,
            details=f"oid={oid}",
        )
        self._status.config(text=f"🔒 Cluster {oid} locked — zone map updated.")

    def _unlock(self, oid: int):
        self._locked.discard(oid)
        self._write_zone(oid, locked=False)
        self._runtime_logger.log(
            tab="quasi_static",
            tool="toggle_lock",
            stage="unlock",
            runtime_ms=0.0,
            details=f"oid={oid}",
        )
        self._status.config(text=f"🔓 Cluster {oid} unlocked — zone map cleared.")

    def _unlock_all(self):
        with self._runtime_logger.timed(
            tab="quasi_static",
            tool="toggle_lock",
            stage="unlock_all",
            details=f"count={len(self._locked)}",
        ):
            for oid in list(self._locked):
                self._unlock(oid)
        self._refresh_sidebar()
        self._render()
        self._propagate()

    # ── zone map writing ─────────────────────────────────────────────────────

    def _write_zone(self, oid: int, locked: bool):
        """Write or clear the auto zone map for this OID in zone_mgr."""
        if self.label_map is None or self.obj_mgr is None:
            return
        rows, cols = self.label_map.shape
        self._zone_mgr.set_active(oid)

        if not locked:
            # clear — write all-zero map
            if hasattr(self._zone_mgr, "zone_maps") and \
               oid in self._zone_mgr.zone_maps:
                self._zone_mgr.zone_maps[oid][:] = 0
            return

        # Build zone: start all enemy
        zm = np.full((rows, cols), -1, dtype=np.int8)

        # footprint + padding → friend
        for (r, c) in self.obj_mgr.cells_at(oid):
            r0 = max(0, r - _QS_PAD)
            r1 = min(rows, r + _QS_PAD + 1)
            c0 = max(0, c - _QS_PAD)
            c1 = min(cols, c + _QS_PAD + 1)
            zm[r0:r1, c0:c1] = 1

        # Write directly into zone_mgr's internal map dict
        if hasattr(self._zone_mgr, "zone_maps"):
            self._zone_mgr.zone_maps[oid] = zm
        else:
            # fallback: paint cell-by-cell via public API
            self._zone_mgr.clear()
            for r in range(rows):
                for c in range(cols):
                    if zm[r, c] != 0:
                        self._zone_mgr.paint(r, c, int(zm[r, c]), 0)

    # ── propagation to simulator ─────────────────────────────────────────────

    def _propagate(self):
        if self._sim_tab_ref is not None:
            self._sim_tab_ref.set_locked_oids(set(self._locked))

    # ── save / load ──────────────────────────────────────────────────────────

    def _load_map_dialog(self):
        p = filedialog.askopenfilename(
            title="Load 2D label map (.npy)", filetypes=[("NumPy", "*.npy")])
        if p:
            self.load_label_map(np.load(p).astype(np.int32))

    def _save(self):
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialfile="quasi_static.json")
        if not p:
            return
        data = {"locked_oids": sorted(self._locked)}
        with self._runtime_logger.timed(
            tab="quasi_static",
            tool="save_locked",
            stage="save",
            details=os.path.basename(p),
        ):
            with open(p, "w") as fh:
                json.dump(data, fh, indent=2)
        self._status.config(
            text=f"Saved {len(self._locked)} locked clusters → {os.path.basename(p)}")

    def _load(self):
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        p = filedialog.askopenfilename(
            title="Load quasi_static.json", filetypes=[("JSON", "*.json")])
        if not p:
            return
        try:
            with self._runtime_logger.timed(
                tab="quasi_static",
                tool="load_locked",
                stage="load",
                details=os.path.basename(p),
            ):
                with open(p) as fh:
                    data = json.load(fh)
                oids = set(int(o) for o in data.get("locked_oids", []))
                # unlock everything first, then lock specified
                for oid in list(self._locked):
                    self._unlock(oid)
                for oid in oids:
                    if oid in self.obj_mgr.oids:
                        self._lock(oid)
            self._refresh_sidebar()
            self._render()
            self._propagate()
            self._status.config(
                text=f"Loaded — {len(self._locked)} clusters locked.")
        except Exception as e:
            messagebox.showerror("Load error", str(e))


class SimulatorTab(tk.Frame):
    """Move clusters, rotate them, paint TX/RX zones, and compute SINR results.

    Internally hosts a two-page sub-notebook:
      • SIMULATE   — the existing simulator canvas + controls
      • QUASI-STATIC — click to lock clusters as immovable; zone map auto-written
    """

    def __init__(self, parent, zone_mgr_ref):
        super().__init__(parent, bg=BG)
        self._runtime_logger = get_runtime_logger(self)
        self._zone_mgr      = zone_mgr_ref

        # ── shared state (both sub-tabs need these) ──────────────────────────
        self.label_map      = None
        self.obj_mgr        = None
        self._rel_mgr       = None
        self._original_tensor = None

        # ── simulator-specific state ─────────────────────────────────────────
        self._sel_oid       = None
        self._drag_cell     = None
        self._is_dragging   = False
        self._rot_oid       = None
        self._rot_base_cells = None
        self._rot_cx_px     = 0.0
        self._rot_cy_px     = 0.0
        self._rot_start_ang = 0.0
        self._mc            = None
        self._canvas_host   = None
        self._canvas_cell_override: int | None = None
        self.sinr_frequency  = HP_SINR_FREQ
        self.sinr_voxel_size = HP_SINR_VOXSZ
        self.sinr_tx_pos     = HP_SINR_TX

        # ── multi-TX state ───────────────────────────────────────────────────
        self._tx_cells: list[tuple[int, int]] = []
        self._tx_canvas_ids: list[list[int]]  = []

        # ── RX paint zone ────────────────────────────────────────────────────
        self._rx_zone: set[tuple[int, int]]   = set()
        self._rx_zones: list[set[tuple[int, int]]] = []
        self._active_rx_zone_idx: int | None  = None
        self._rx_canvas_ids: list[int]        = []
        self._rx_painting                     = False

        # ── SINR cache ───────────────────────────────────────────────────────
        self._sinr_cache: list[np.ndarray | None] = []
        self._sinr_linear_maps: list[np.ndarray | None] = []
        self._sinr_median: list[float | None]      = []
        self._sinr_max:    list[float | None]      = []
        self._current_tx_view: int                 = 0
        self._agg_median_linear: np.ndarray | None = None
        self._agg_max_linear: np.ndarray | None    = None
        self._agg_std_db: np.ndarray | None        = None
        self._agg_median_rgb: np.ndarray | None    = None
        self._agg_max_rgb:    np.ndarray | None    = None
        self._agg_std_rgb:    np.ndarray | None    = None
        self._agg_std_mean_db: float | None        = None
        self._rx_zone_throughputs: list[dict]       = []

        # ── place mode ───────────────────────────────────────────────────────
        self._place_mode: str | None = None

        # ── quasi-static state ───────────────────────────────────────────────
        self._locked_oids: set[int]               = set()
        self._qs_hatch_ids: list[int]             = []
        self._qs_mc           = None
        self._qs_canvas_host  = None
        self._qs_hatch_canvas_ids: dict[int, list[int]] = {}
        self._qs_cluster_btns: dict[int, tk.Button]     = {}
        self._qs_sidebar_frame = None
        self._qs_status        = None
        self._qs_lock_count_lbl = None

        # ── impactful objects state ──────────────────────────────────────────
        self._impactful_oids: set[int]    = set()
        self._impact_hatch_ids: list[int] = []
        self._impact_ray_paths: list[list[tuple[int, int]]] = []
        self._impact_voxel_hits: set[tuple[int, int]] = set()
        self._impact_trace_ids: list[int] = []

        # ── SINR dirty tracking ──────────────────────────────────────────────
        self._sinr_tmp_path: str | None   = None
        self._sinr_tensor_dirty: bool     = True
        self._sinr_started_at: float | None = None
        self._impact_started_at: float | None = None

        # ── app.py compatibility ─────────────────────────────────────────────
        self._initial_relations = None
        self._initial_zones     = None

        self._build_ui()


    # ════════════════════════════════════════════════════════════════════════
    # UI construction
    # ════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        from tkinter import ttk as _ttk

        # ── internal sub-notebook (transparent to app.py) ────────────────────
        style = _ttk.Style(self)
        style.configure("Sim.TNotebook",      background=BG, borderwidth=0)
        style.configure("Sim.TNotebook.Tab",  background="#e2e8f0", foreground="#64748b",
                        font=("Courier New", 10, "bold"), padding=[14, 6])
        style.map("Sim.TNotebook.Tab",
                  background=[("selected", "#dbeafe")],
                  foreground=[("selected", "#0f766e")])

        self._sub_nb = _ttk.Notebook(self, style="Sim.TNotebook")
        self._sub_nb.pack(fill="both", expand=True)

        self._sim_page = tk.Frame(self._sub_nb, bg=BG)
        self._qs_page  = tk.Frame(self._sub_nb, bg=BG)
        self._sub_nb.add(self._sim_page, text="  🎬  SIMULATE  ")
        self._sub_nb.add(self._qs_page,  text="  🔒  QUASI-STATIC  ")
        self._sub_nb.bind("<<NotebookTabChanged>>", self._on_subtab_change)

        self._build_sim_page()
        self._build_qs_page()
    def _on_subtab_change(self, event):
        idx = self._sub_nb.index("current")
        if idx == 1 and self.label_map is not None and self._qs_mc is None:
            self._qs_rebuild_canvas()

    def _build_sim_page(self):
        """Build the full simulator UI into self._sim_page."""
        page = self._sim_page
        # ── top toolbar ──────────────────────────────────────────────────────
        tb = tk.Frame(page, bg=BG, pady=6)
        tb.pack(fill="x")
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat",
                   padx=11, pady=5, cursor="hand2", activebackground="#dbeafe")

        tk.Label(tb, text="SIMULATOR", bg=BG, fg="#f72585",
                 font=("Courier New", 13, "bold")).pack(side="left", padx=10)
        tk.Button(tb, text="📂 Load Map", command=self._load_map_dialog,
                  bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="↩ Reset All", command=self._reset_all,
                  bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="↩ Reset Selected  (R)", command=self._reset_selected,
                  bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save Results", command=self._save,
                  bg="#dbeafe", fg="#047857", activeforeground="#047857", **bkw).pack(side="left", padx=3)

        # ── TX / RX buttons ─────────────────────────────────────────────────
        self._tx_btn = tk.Button(
            tb, text="📡 Add TX",
            command=lambda: self._set_place_mode("tx"),
            bg="#e2e8f0", fg=TX_MARKER_COLOR,
            activebackground="#dbeafe", activeforeground="#ff4444",
            font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2")
        self._tx_btn.pack(side="left", padx=3)

        self._rx_btn = tk.Button(
            tb, text="📶 Paint RX Zone",
            command=lambda: self._set_place_mode("rx_paint"),
            bg="#e2e8f0", fg=RX_MARKER_COLOR,
            activebackground="#dbeafe", activeforeground="#059669",
            font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2")
        self._rx_btn.pack(side="left", padx=3)

        tk.Button(tb, text="🗑 Clear TX", command=self._clear_tx,
                  bg="#e2e8f0", fg="#ff6666", activeforeground="#ff6666", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="🗑 Clear RX Zone", command=self._clear_rx,
                  bg="#e2e8f0", fg="#059669", activeforeground="#059669", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save TX/RX JSON", command=self._save_txrx_json,
                  bg="#dbeafe", fg="#0369a1", activeforeground="#0369a1", **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="📂 Load TX/RX JSON", command=self._load_txrx_json,
                  bg="#e2e8f0", fg="#0369a1", activeforeground="#0369a1", **bkw).pack(side="left", padx=3)
        self._impact_btn = tk.Button(
            tb, text="🔍 Find Impactful Objects",
            command=self._find_impactful_objects,
            bg="#e2e8f0", fg="#0f3b82",
            activebackground="#dbeafe", activeforeground="#0f3b82",
            font=("Courier New", 10, "bold"), relief="flat",
            padx=11, pady=5, cursor="hand2")
        self._impact_btn.pack(side="left", padx=3)

        self._status_lbl = tk.Label(
            tb, text="Load a 2D label map. Click a cluster to select, then drag.",
            bg=BG, fg="#475569", font=("Courier New", 9))
        self._status_lbl.pack(side="right", padx=10)

        # ── SINR / zone radio row ────────────────────────────────────────────
        radio_row = tk.Frame(page, bg=BG, pady=3)
        radio_row.pack(fill="x", padx=12)
        self._view_mode = tk.StringVar(value="sinr")
        tk.Button(radio_row, text="💾 Save REM", command=self._save_current_rem,
                  bg="#dbeafe", fg="#0369a1", activeforeground="#0369a1", **bkw).pack(side="left", padx=(0, 10))

        # Navigator (hidden until ≥2 TX)
        self._nav_frame = tk.Frame(radio_row, bg=BG)
        self._nav_frame.pack(side="left")

        _nbkw = dict(font=("Courier New", 9, "bold"), relief="flat",
                     padx=8, pady=3, cursor="hand2", activebackground="#dbeafe")

        self._btn_prev = tk.Button(
            self._nav_frame, text="◀ PREV", command=self._nav_prev,
            bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **_nbkw)
        self._btn_prev.pack(side="left")

        self._nav_lbl = tk.Label(
            self._nav_frame, text="1 / 1", bg="#e5e7eb", fg="#0f172a",
            font=("Courier New", 10, "bold"), padx=10, pady=3)
        self._nav_lbl.pack(side="left")

        self._btn_next = tk.Button(
            self._nav_frame, text="NEXT ▶", command=self._nav_next,
            bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **_nbkw)
        self._btn_next.pack(side="left")

        # separator
        tk.Label(self._nav_frame, text="│", bg=BG, fg="#64748b",
                 font=("Courier New", 11)).pack(side="left", padx=4)

        # ── aggregate view buttons (computed once after SINR run) ────────────
        # Each shows a per-cell map derived from the full [n_tx, H, W] tensor.
        # MEDIAN: median across TX  — robust coverage estimate
        # MAX:    max across TX     — best-case / which TX dominates
        # STD:    std-dev across TX — spread/uncertainty of coverage
        self._agg_view = tk.StringVar(value="none")  # "median"|"max"|"std"|"none"

        self._btn_agg_median = tk.Button(
            self._nav_frame, text="MEDIAN",
            command=lambda: self._set_agg_view("median"),
            bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e", **_nbkw)
        self._btn_agg_median.pack(side="left", padx=2)

        self._btn_agg_max = tk.Button(
            self._nav_frame, text="MAX",
            command=lambda: self._set_agg_view("max"),
            bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **_nbkw)
        self._btn_agg_max.pack(side="left", padx=2)

        self._btn_agg_std = tk.Button(
            self._nav_frame, text="STD",
            command=lambda: self._set_agg_view("std"),
            bg="#e2e8f0", fg="#f72585", activeforeground="#f72585", **_nbkw)
        self._btn_agg_std.pack(side="left", padx=2)

        # scalar readout for the current TX's median and the aggregate std
        self._nav_stat_lbl = tk.Label(
            self._nav_frame, text="", bg=BG, fg="#64748b",
            font=("Courier New", 8), padx=8)
        self._nav_stat_lbl.pack(side="left")

        self._nav_frame.pack_forget()   # hidden initially

        # ── info bar ─────────────────────────────────────────────────────────
        info = tk.Frame(page, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        self._sel_lbl = tk.Label(info, text="Selected: none",
                                 bg=PANEL_BG, fg="#0f3b82",
                                 font=("Courier New", 10, "bold"))
        self._sel_lbl.pack(side="left", padx=14)
        self._txrx_lbl = tk.Label(info, text="TX: 0 placed  │  RX zone: 0 cells",
                                  bg=PANEL_BG, fg="#64748b", font=("Courier New", 9))
        self._txrx_lbl.pack(side="left", padx=20)
        tk.Label(info,
                 text="Left-click = select/place  │  Left-drag = move/paint  │  Right-hold+drag = rotate  │  ← → = 90° rotate  │  R = reset  │  ESC = deselect",
                 bg=PANEL_BG, fg="#64748b",
                 font=("Courier New", 8)).pack(side="right", padx=10)

        control_row = tk.Frame(page, bg=BG, pady=4)
        control_row.pack(fill="x", padx=12)
        self._status_pane = StatusPane(control_row, compact=True)
        self._status_pane.pack(fill="x")
        self._status_pane.set_score_callback(self._run_sinr_async)

        # ── main body ────────────────────────────────────────────────────────
        body = tk.Frame(page, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        play_outer = tk.Frame(body, bg="#e5e7eb", padx=2, pady=2)
        play_outer.pack(fill="both", expand=True)
        self._canvas_host = tk.Frame(play_outer, bg=BG)
        self._canvas_host.pack(fill="both", expand=True)
        self.after(200, self._bind_keys)

    # ════════════════════════════════════════════════════════════════════════
    # Quasi-static sub-tab page
    # ════════════════════════════════════════════════════════════════════════

    def _build_qs_page(self):
        """Build the quasi-static lock UI into self._qs_page."""
        page = self._qs_page
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat",
                   padx=11, pady=5, cursor="hand2", activebackground="#dbeafe")

        tb = tk.Frame(page, bg=BG, pady=6)
        tb.pack(fill="x")
        tk.Label(tb, text="QUASI-STATIC", bg=BG, fg="#b5179e",
                 font=("Courier New", 13, "bold")).pack(side="left", padx=10)
        tk.Button(tb, text="📂 Load Map", command=self._load_map_dialog,
                  bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e",
                  **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="🔓 Unlock All", command=self._qs_unlock_all,
                  bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82",
                  **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="💾 Save Locked", command=self._qs_save,
                  bg="#dbeafe", fg="#047857", activeforeground="#047857",
                  **bkw).pack(side="left", padx=3)
        tk.Button(tb, text="📂 Load Locked", command=self._qs_load,
                  bg="#e2e8f0", fg="#0369a1", activeforeground="#0369a1",
                  **bkw).pack(side="left", padx=3)
        self._qs_status = tk.Label(
            tb, text="Load a map, then click clusters to lock them.",
            bg=BG, fg="#475569", font=("Courier New", 9))
        self._qs_status.pack(side="right", padx=10)

        info = tk.Frame(page, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        self._qs_lock_count_lbl = tk.Label(
            info, text="Locked: 0", bg=PANEL_BG, fg="#b5179e",
            font=("Courier New", 11, "bold"))
        self._qs_lock_count_lbl.pack(side="left", padx=14)
        tk.Label(info,
                 text=f"Click = toggle lock  │  Footprint+{_QS_PAD}px pad → friend zone, rest → enemy  │  Simulator: hatched + immovable",
                 bg=PANEL_BG, fg="#64748b",
                 font=("Courier New", 8)).pack(side="right", padx=10)

        body = tk.Frame(page, bg=BG)
        body.pack(fill="both", expand=True)

        self._qs_canvas_host = tk.Frame(body, bg=BG)
        self._qs_canvas_host.pack(side="left", fill="both", expand=True,
                                  padx=10, pady=6)

        right = tk.Frame(body, bg=PANEL_BG, width=180)
        right.pack(side="right", fill="y", padx=(4, 0))
        right.pack_propagate(False)
        tk.Label(right, text="CLUSTERS", bg=PANEL_BG, fg="#b5179e",
                 font=("Courier New", 9, "bold")).pack(pady=(8, 2))
        tk.Label(right, text="🔒 = locked  🔓 = free", bg=PANEL_BG, fg="#475569",
                 font=("Courier New", 7)).pack()
        lc = tk.Canvas(right, bg=PANEL_BG, highlightthickness=0)
        lsb = tk.Scrollbar(right, orient="vertical", command=lc.yview)
        lc.configure(yscrollcommand=lsb.set)
        lsb.pack(side="right", fill="y")
        lc.pack(side="left", fill="both", expand=True)
        self._qs_sidebar_frame = tk.Frame(lc, bg=PANEL_BG)
        lc.create_window((0, 0), window=self._qs_sidebar_frame, anchor="nw")
        self._qs_sidebar_frame.bind(
            "<Configure>", lambda e: lc.configure(scrollregion=lc.bbox("all")))

    def _qs_rebuild_canvas(self):
        for w in self._qs_canvas_host.winfo_children():
            w.destroy()
        self._qs_hatch_canvas_ids.clear()
        if self.label_map is None:
            return
        rows, cols = self.label_map.shape
        cell = auto_cell(rows, cols)
        self._qs_mc = VoxelMapCanvas(self._qs_canvas_host, rows, cols, cell)
        self._qs_mc.pack(fill="both", expand=True)
        self._qs_mc.bind_event("<Button-1>", self._qs_on_click)
        self._qs_render()

    def _qs_render(self):
        if self._qs_mc is None or self.obj_mgr is None:
            return
        self._qs_mc.render(obj_mgr=self.obj_mgr)
        self._qs_redraw_hatching()

    def _qs_redraw_hatching(self):
        if self._qs_mc is None:
            return
        cv   = self._qs_mc._cv
        cell = self._qs_mc.cell
        for ids in self._qs_hatch_canvas_ids.values():
            for mid in ids:
                try: cv.delete(mid)
                except Exception: pass
        self._qs_hatch_canvas_ids.clear()
        for oid in self._locked_oids:
            if self.obj_mgr is None:
                continue
            ids = []
            cells = list(self.obj_mgr.cells_at(oid))
            for (r, c) in cells:
                ids.append(cv.create_rectangle(
                    c * cell, r * cell,
                    c * cell + cell, r * cell + cell,
                    fill=_QS_HATCH_COLOR, outline="", stipple="gray25"))
            if cells:
                cr = sum(r for r, _ in cells) / len(cells)
                cc = sum(c for _, c in cells) / len(cells)
                ids.append(cv.create_text(
                    cc * cell + cell / 2, cr * cell + cell / 2,
                    text="🔒", font=("TkDefaultFont", max(8, cell // 2))))
            self._qs_hatch_canvas_ids[oid] = ids

    def _qs_rebuild_sidebar(self):
        if self._qs_sidebar_frame is None:
            return
        for w in self._qs_sidebar_frame.winfo_children():
            w.destroy()
        self._qs_cluster_btns.clear()
        if self.obj_mgr is None:
            return
        for oid in self.obj_mgr.oids:
            col = obj_color(oid)
            btn = tk.Button(
                self._qs_sidebar_frame,
                text=f"🔓 Cluster {oid}", anchor="w",
                bg=PANEL_BG, fg=col,
                font=("Courier New", 9), relief="flat", cursor="hand2",
                command=lambda o=oid: self._qs_toggle(o))
            btn.pack(fill="x", pady=1)
            self._qs_cluster_btns[oid] = btn
        self._qs_refresh_sidebar()

    def _qs_refresh_sidebar(self):
        for oid, btn in self._qs_cluster_btns.items():
            locked = oid in self._locked_oids
            btn.config(
                text=f"🔒 Cluster {oid}" if locked else f"🔓 Cluster {oid}",
                bg=_QS_LOCK_FILL if locked else PANEL_BG,
                relief="sunken" if locked else "flat")
        if self._qs_lock_count_lbl:
            self._qs_lock_count_lbl.config(text=f"Locked: {len(self._locked_oids)}")

    def _qs_on_click(self, event):
        if self.obj_mgr is None or self._qs_mc is None:
            return
        r, c = self._qs_mc.pixel_to_grid(event.x, event.y)
        if r is None:
            return
        oid = self.obj_mgr.object_at(r, c)
        if oid is None:
            return
        self._qs_toggle(oid)

    def _qs_toggle(self, oid: int):
        if oid in self._locked_oids:
            self._qs_unlock(oid)
        else:
            self._qs_lock(oid)
        self._qs_refresh_sidebar()
        self._qs_render()
        # also redraw hatching on simulator canvas
        self._draw_qs_hatching()
        self._invalidate_auto_search_results("Locked objects changed.")

    def _qs_lock(self, oid: int):
        self._locked_oids.add(oid)
        self._qs_write_zone(oid, locked=True)
        if self._qs_status:
            self._qs_status.config(
                text=f"🔒 Cluster {oid} locked — zone map updated.")

    def _qs_unlock(self, oid: int):
        self._locked_oids.discard(oid)
        self._qs_write_zone(oid, locked=False)
        if self._qs_status:
            self._qs_status.config(
                text=f"🔓 Cluster {oid} unlocked — zone map cleared.")

    def _qs_unlock_all(self):
        for oid in list(self._locked_oids):
            self._qs_unlock(oid)
        self._qs_refresh_sidebar()
        self._qs_render()
        self._draw_qs_hatching()
        self._invalidate_auto_search_results("Locked objects changed.")

    def _qs_write_zone(self, oid: int, locked: bool):
        """Write or zero-out the auto zone map for this OID in zone_mgr."""
        if self.label_map is None or self.obj_mgr is None:
            return
        rows, cols = self.label_map.shape
        self._zone_mgr.set_active(oid)   # ensures zone_maps[oid] exists
        if not locked:
            self._zone_mgr.zone_maps[oid][:] = 0
            return
        zm = np.full((rows, cols), -1, dtype=np.int8)
        for (r, c) in self.obj_mgr.cells_at(oid):
            r0 = max(0, r - _QS_PAD);  r1 = min(rows, r + _QS_PAD + 1)
            c0 = max(0, c - _QS_PAD);  c1 = min(cols, c + _QS_PAD + 1)
            zm[r0:r1, c0:c1] = 1
        self._zone_mgr.zone_maps[oid] = zm

    def _qs_save(self):
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON", "*.json")],
            initialfile="quasi_static.json")
        if not p:
            return
        with open(p, "w") as fh:
            json.dump({"locked_oids": sorted(self._locked_oids)}, fh, indent=2)
        if self._qs_status:
            self._qs_status.config(
                text=f"Saved {len(self._locked_oids)} locked → {os.path.basename(p)}")

    def _qs_load(self):
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        p = filedialog.askopenfilename(
            title="Load quasi_static.json", filetypes=[("JSON", "*.json")])
        if not p:
            return
        try:
            with open(p) as fh:
                data = json.load(fh)
            oids = set(int(o) for o in data.get("locked_oids", []))
            for oid in list(self._locked_oids):
                self._qs_unlock(oid)
            for oid in oids:
                if oid in self.obj_mgr.oids:
                    self._qs_lock(oid)
            self._qs_refresh_sidebar()
            self._qs_render()
            self._draw_qs_hatching()
            if self._qs_status:
                self._qs_status.config(
                    text=f"Loaded — {len(self._locked_oids)} clusters locked.")
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    # ════════════════════════════════════════════════════════════════════════
    # Key / mode helpers
    # ════════════════════════════════════════════════════════════════════════

    def _bind_keys(self):
        root = self.winfo_toplevel()
        root.bind("<Escape>",  lambda e: self._deselect())
        root.bind("<space>",   lambda e: self._deselect())
        root.bind("<r>",       lambda e: self._reset_selected())
        root.bind("<R>",       lambda e: self._reset_selected())
        root.bind("<Left>",    lambda e: self._rotate_selected(clockwise=False))
        root.bind("<Right>",   lambda e: self._rotate_selected(clockwise=True))

    def _set_place_mode(self, mode: str | None):
        # toggle: clicking the active mode cancels it
        if self._place_mode == mode:
            mode = None
        self._place_mode = mode
        msgs = {
            "tx":       "Click map to place TX  (click \'Add TX\' again or ESC to cancel).",
            "rx_paint": "Press-drag-release to paint one RX zone; each new stroke becomes RX1, RX2, ...",
            None:       "Left-click = select  │  drag = move",
        }
        self._status_lbl.config(text=msgs.get(mode, ""))
        tx_bg     = "#fee2e2" if mode == "tx"       else "#e2e8f0"
        rx_bg     = "#dcfce7" if mode == "rx_paint" else "#e2e8f0"
        tx_relief = "sunken"  if mode == "tx"       else "flat"
        rx_relief = "sunken"  if mode == "rx_paint" else "flat"
        self._tx_btn.config(relief=tx_relief, bg=tx_bg)
        self._rx_btn.config(relief=rx_relief, bg=rx_bg)

    # ════════════════════════════════════════════════════════════════════════
    # Map loading
    # ════════════════════════════════════════════════════════════════════════

    def _load_map_dialog(self):
        p = filedialog.askopenfilename(
            title="Load 2D label map (.npy)", filetypes=[("NumPy", "*.npy")])
        if p:
            self.load_label_map(np.load(p).astype(np.int32))

    def _invalidate_auto_search_results(self, reason="Search results cleared because the simulator state changed."):
        for pane in (
            getattr(self, "_blackbox_page", None),
            getattr(self, "_morpheus_page", None),
            getattr(self, "_morpheus_full_page", None),
        ):
            if pane is not None:
                pane.reset_results(reason)

    def load_label_map(self, label_map, tensor_path=None):
        with self._runtime_logger.timed(
            tab="simulator",
            tool="load_map",
            stage="initialize",
            details=f"shape={label_map.shape}",
        ):
            self.label_map  = label_map.copy()
            self.obj_mgr    = ObjectManager(label_map)
            self._sel_oid   = None
            self._drag_cell = None
            self._is_dragging = False
            self._sinr_cache  = []
            self._sinr_linear_maps = []
            self._sinr_median = []
            self._sinr_max    = []
            self._sinr_tensor_dirty = True
            self._agg_median_linear = None
            self._agg_max_linear = None
            self._agg_std_db = None
            self._agg_median_rgb  = None
            self._agg_max_rgb     = None
            self._agg_std_rgb     = None
            self._agg_std_mean_db = None
            self._current_tx_view = 0
            if tensor_path:
                self._original_tensor = np.load(tensor_path).astype(np.int32)
            else:
                self._original_tensor = None
            self._rebuild_canvas()
            rows, cols = label_map.shape
            self._status_pane.update_matrix(self.obj_mgr)
            self._status_pane.reset_scores()
            self._status_pane.set_sim_refs(
                self.obj_mgr, self._rel_mgr, self._zone_mgr, rows, cols)
            self._status_lbl.config(
                text=f"Loaded {rows}×{cols} with {len(self.obj_mgr.oids)} cluster(s).")
            self._sel_lbl.config(text="Selected: none", fg="#0f3b82")
            # ── feed QS sub-tab ─────────────────────────────────────────────────
            self._qs_mc = None              # force canvas rebuild on next QS visit
            self._locked_oids.clear()       # new map clears all locks
            self._qs_hatch_canvas_ids.clear()
            self._impactful_oids.clear()    # new map clears impactful set
            self._impact_hatch_ids = []
            self._impact_ray_paths = []
            self._impact_voxel_hits = set()
            self._impact_trace_ids = []
            self._qs_rebuild_sidebar()
            self._invalidate_auto_search_results("Loaded a new simulator map.")
            if getattr(self, "_sub_nb", None) is not None and self._sub_nb.index("current") == 1:
                self._qs_rebuild_canvas()
            self._render()

    def set_relation_manager(self, rel_mgr):
        self._rel_mgr = rel_mgr
        self._runtime_logger.log(
            tab="simulator",
            tool="relations",
            stage="sync",
            runtime_ms=0.0,
            details=f"present={rel_mgr is not None}",
        )
        if self.label_map is not None:
            rows, cols = self.label_map.shape
            self._status_pane.set_sim_refs(
                self.obj_mgr, rel_mgr, self._zone_mgr, rows, cols)
            self._invalidate_auto_search_results("Relations changed.")
        self._render()

    # ════════════════════════════════════════════════════════════════════════
    # Canvas
    # ════════════════════════════════════════════════════════════════════════

    def _rebuild_canvas(self):
        for w in self._canvas_host.winfo_children():
            w.destroy()
        rows, cols = self.label_map.shape
        cell = int(self._canvas_cell_override or auto_cell(rows, cols))
        self._mc = VoxelMapCanvas(self._canvas_host, rows, cols, cell)
        self._mc.pack(fill="both", expand=True)
        self._bind_main_canvas_events()
        self._tx_canvas_ids = []
        self._rx_canvas_ids = []
        self._tx_cells      = []
        self._rx_zone       = set()
        self._rx_zones      = []
        self._active_rx_zone_idx = None
        self._rx_zone_throughputs = []
        self._qs_hatch_ids  = []
        self._impact_hatch_ids = []
        self._impact_trace_ids = []

    def _bind_main_canvas_events(self):
        if self._mc is None:
            return
        self._mc.bind_event("<Button-1>",        self._on_click)
        self._mc.bind_event("<B1-Motion>",       self._on_drag)
        self._mc.bind_event("<ButtonRelease-1>", self._on_release)
        self._mc.bind_event("<Button-3>",        self._on_right_press)
        self._mc.bind_event("<B3-Motion>",       self._on_right_drag)
        self._mc.bind_event("<ButtonRelease-3>", self._on_right_release)

    def _resize_main_canvas_preserving_state(self, cell: int):
        if self._canvas_host is None or self.label_map is None:
            return
        for w in self._canvas_host.winfo_children():
            w.destroy()
        rows, cols = self.label_map.shape
        self._mc = VoxelMapCanvas(self._canvas_host, rows, cols, int(cell))
        self._mc.pack(fill="both", expand=True)
        self._bind_main_canvas_events()
        self._tx_canvas_ids = []
        self._rx_canvas_ids = []
        self._qs_hatch_ids = []
        self._impact_hatch_ids = []
        self._impact_trace_ids = []
        self._render()

    def _push_zone_overlay(self):
        if self._mc is not None:
            self._mc.clear_zone_overlay()

    def _render_canvas_only(self):
        if self._mc and self.obj_mgr:
            if self._view_mode.get() == "zone":
                zm = self._zone_mgr.get_map(self._sel_oid) if self._sel_oid else None
                if zm is not None:
                    self._mc.set_zone_overlay(zone_to_rgb_array(zm))
                    self._mc.clear_sinr_overlay()
                    self._mc.render(obj_mgr=self.obj_mgr,
                                    selected_oid=self._sel_oid,
                                    rel_mgr=self._rel_mgr, force_zone=True)
                else:
                    self._mc.clear_zone_overlay()
                    self._mc.render(obj_mgr=self.obj_mgr,
                                    selected_oid=self._sel_oid,
                                    rel_mgr=self._rel_mgr)
            else:
                # SINR view — pick overlay based on agg_view state
                agg = self._agg_view.get() if hasattr(self, "_agg_view") else "none"
                if agg == "median" and self._agg_median_rgb is not None:
                    overlay = self._agg_median_rgb
                elif agg == "max" and self._agg_max_rgb is not None:
                    overlay = self._agg_max_rgb
                elif agg == "std" and self._agg_std_rgb is not None:
                    overlay = self._agg_std_rgb
                else:
                    # per-TX view
                    overlay = self._sinr_cache[self._current_tx_view] \
                        if self._sinr_cache and \
                           self._current_tx_view < len(self._sinr_cache) else None
                if overlay is not None:
                    self._mc.set_sinr_overlay(overlay)
                else:
                    self._mc.clear_sinr_overlay()
                self._mc.clear_zone_overlay()
                self._mc.render(obj_mgr=self.obj_mgr,
                                selected_oid=self._sel_oid,
                                rel_mgr=self._rel_mgr)

    def _render(self):
        self._render_canvas_only()
        if self.obj_mgr and self._rel_mgr:
            rows, cols = self.label_map.shape
            self._status_pane.set_sim_refs(
                self.obj_mgr, self._rel_mgr, self._zone_mgr, rows, cols)
            self._status_pane.refresh_cost_matrix(self.obj_mgr, self._rel_mgr)
        self._draw_all_markers()
        self._update_txrx_label()
        self._refresh_nav()
        self._draw_qs_hatching()
        self._draw_impact_hatching()
        self._draw_impact_traces()

    def _current_rem_artifact(self):
        """Return the visible REM overlay, raw map, and mode label for saving."""
        if self._view_mode.get() != "sinr":
            return None, None, None
        agg = self._agg_view.get() if hasattr(self, "_agg_view") else "none"
        if agg == "median" and self._agg_median_rgb is not None and self._agg_median_linear is not None:
            return self._agg_median_rgb, self._agg_median_linear, "median"
        if agg == "max" and self._agg_max_rgb is not None and self._agg_max_linear is not None:
            return self._agg_max_rgb, self._agg_max_linear, "max"
        if agg == "std" and self._agg_std_rgb is not None and self._agg_std_db is not None:
            return self._agg_std_rgb, self._agg_std_db, "std"
        if self._sinr_cache and 0 <= self._current_tx_view < len(self._sinr_cache):
            overlay = self._sinr_cache[self._current_tx_view]
            raw_map = self._sinr_linear_maps[self._current_tx_view] if self._current_tx_view < len(self._sinr_linear_maps) else None
            if overlay is not None and raw_map is not None:
                return overlay, raw_map, f"tx{self._current_tx_view + 1:02d}"
        return None, None, None

    def _save_current_rem(self):
        """Save the currently visible REM as both PNG and NPY."""
        overlay, raw_map, mode_label = self._current_rem_artifact()
        if overlay is None or raw_map is None:
            messagebox.showinfo("No REM", "No radio map is currently visible to save.")
            return
        try:
            with self._runtime_logger.timed(
                tab="simulator",
                tool="save_rem",
                stage="save",
                details=f"mode={mode_label or 'current'}",
            ):
                saved = save_rem_artifacts(
                    overlay,
                    raw_map,
                    prefix="simulator_rem",
                    label=mode_label or "current",
                )
        except Exception as exc:
            messagebox.showerror("Save REM failed", str(exc))
            return
        self._status_lbl.config(text=f"REM saved → screenshots/{os.path.basename(saved['folder_path'])}")

    # ════════════════════════════════════════════════════════════════════════
    # TX management
    # ════════════════════════════════════════════════════════════════════════

    def _add_tx(self, row: int, col: int):
        self._tx_cells.append((row, col))
        # extend SINR cache slots
        self._sinr_cache.append(None)
        self._sinr_linear_maps.append(None)
        self._sinr_median.append(None)
        self._sinr_max.append(None)
        # aggregate maps are now stale
        self._agg_median_linear = None
        self._agg_max_linear    = None
        self._agg_std_db        = None
        self._agg_median_rgb = None
        self._agg_max_rgb    = None
        self._agg_std_rgb    = None
        self._agg_std_mean_db = None
        self._draw_all_markers()
        self._refresh_nav()
        self._runtime_logger.log(
            tab="simulator",
            tool="tx_markers",
            stage="add_tx",
            runtime_ms=0.0,
            details=f"row={row} col={col} total={len(self._tx_cells)}",
        )
        self._invalidate_auto_search_results("TX markers changed.")

    def _remove_tx_at_pixel(self, ex: int, ey: int):
        """Remove the TX whose marker contains the click pixel."""
        if self._mc is None:
            return
        r, c = self._mc.pixel_to_grid(ex, ey)
        if r is None:
            return
        for i, (tr, tc) in enumerate(self._tx_cells):
            if tr == r and tc == c:
                self._tx_cells.pop(i)
                self._sinr_cache.pop(i)
                self._sinr_linear_maps.pop(i)
                self._sinr_median.pop(i)
                self._sinr_max.pop(i)
                self._agg_median_linear = None
                self._agg_max_linear    = None
                self._agg_std_db        = None
                self._agg_median_rgb = None
                self._agg_max_rgb    = None
                self._agg_std_rgb    = None
                self._agg_std_mean_db = None
                if self._current_tx_view >= len(self._tx_cells):
                    self._current_tx_view = max(0, len(self._tx_cells) - 1)
                self._draw_all_markers()
                self._refresh_nav()
                self._update_txrx_label()
                self._runtime_logger.log(
                    tab="simulator",
                    tool="tx_markers",
                    stage="remove_tx",
                    runtime_ms=0.0,
                    details=f"row={r} col={c} remaining={len(self._tx_cells)}",
                )
                self._invalidate_auto_search_results("TX markers changed.")
                return

    def _clear_tx(self):
        self._tx_cells     = []
        self._sinr_cache   = []
        self._sinr_linear_maps = []
        self._sinr_median  = []
        self._sinr_max     = []
        self._agg_median_linear = None
        self._agg_max_linear    = None
        self._agg_std_db        = None
        self._agg_median_rgb  = None
        self._agg_max_rgb     = None
        self._agg_std_rgb     = None
        self._agg_std_mean_db = None
        self._agg_view.set("none")
        self._current_tx_view = 0
        if self._mc:
            self._mc.clear_sinr_overlay()
        self._draw_all_markers()
        self._refresh_nav()
        self._update_txrx_label()
        self._runtime_logger.log(
            tab="simulator",
            tool="tx_markers",
            stage="clear_tx",
            runtime_ms=0.0,
        )
        self._invalidate_auto_search_results("TX markers changed.")

    # ════════════════════════════════════════════════════════════════════════
    # RX zone management
    # ════════════════════════════════════════════════════════════════════════

    def _clear_rx(self):
        self._rx_zone = set()
        self._rx_zones = []
        self._active_rx_zone_idx = None
        self._rx_painting = False
        self._rx_zone_throughputs = []
        self._draw_all_markers()
        self._update_txrx_label()
        self._runtime_logger.log(
            tab="simulator",
            tool="rx_zone",
            stage="clear_rx",
            runtime_ms=0.0,
        )
        self._invalidate_auto_search_results("RX zone changed.")

    def _sync_rx_zone_union(self):
        self._rx_zone = set().union(*self._rx_zones) if self._rx_zones else set()

    @staticmethod
    def _is_rx_cell(value) -> bool:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return False
        return all(isinstance(v, (int, np.integer)) for v in value)

    def _rx_zone_components(self, rx_zones=None) -> list[set[tuple[int, int]]]:
        """Return user-painted RX strokes in creation order."""
        if rx_zones is None:
            if self._rx_zones:
                return [set(zone) for zone in self._rx_zones if zone]
            return [set(self._rx_zone)] if self._rx_zone else []
        if isinstance(rx_zones, (list, tuple)) and rx_zones and not self._is_rx_cell(rx_zones[0]):
            groups = []
            for zone in rx_zones:
                cells = {(int(r), int(c)) for (r, c) in zone}
                if cells:
                    groups.append(cells)
            return groups
        cells = {(int(r), int(c)) for (r, c) in rx_zones}
        return [cells] if cells else []

    def _rx_zone_snapshot(self) -> list[set[tuple[int, int]]]:
        return [set(zone) for zone in self._rx_zone_components()]

    def _begin_rx_zone(self, row: int, col: int):
        self._rx_zones.append(set())
        self._active_rx_zone_idx = len(self._rx_zones) - 1
        self._paint_rx_cell(row, col)
        self._rx_painting = True

    def _paint_rx_cell(self, row: int, col: int):
        if self._active_rx_zone_idx is None:
            self._begin_rx_zone(row, col)
            return
        self._rx_zones[self._active_rx_zone_idx].add((row, col))
        self._sync_rx_zone_union()
        self._rx_zone_throughputs = []

    def _finish_rx_zone(self):
        if self._active_rx_zone_idx is not None and not self._rx_zones[self._active_rx_zone_idx]:
            self._rx_zones.pop(self._active_rx_zone_idx)
        self._active_rx_zone_idx = None
        self._rx_painting = False
        self._sync_rx_zone_union()
        self._rx_zone_throughputs = []
        if getattr(self, "_status_pane", None) is not None:
            self._status_pane.reset_scores()
        self._invalidate_auto_search_results("RX zone changed.")

    def _add_rx_zone_throughputs(self, summary: dict, sinr_tensor, grid_shape, rx_zones) -> dict:
        zone_throughputs = []
        for idx, comp in enumerate(self._rx_zone_components(rx_zones), start=1):
            comp_summary = summarize_sinr_tensor(
                sinr_tensor,
                grid_shape,
                comp,
                mask_aggregate_maps_to_rx=False,
            )
            zone_throughputs.append({
                "label": f"{RX_MARKER_LABEL}{idx}",
                "cells": len(comp),
                "throughput_db": float(comp_summary["throughput_db"]),
                "max_throughput_db": float(comp_summary["max_throughput_db"]),
            })
        summary["rx_zone_throughputs"] = zone_throughputs
        return summary

    def _rx_zone_throughput_text(self) -> str:
        if len(self._rx_zone_throughputs) <= 1:
            return ""
        return " │ ".join(
            f"{zone['label']} {format_mbps(DEFAULT_THROUGHPUT_MODEL.calibrated_mbps(zone['throughput_db']))}"
            for zone in self._rx_zone_throughputs
        )

    # ════════════════════════════════════════════════════════════════════════
    # Canvas marker drawing
    # ════════════════════════════════════════════════════════════════════════

    def _rem_overlay_visible(self) -> bool:
        """Return True when a REM/SINR overlay is currently being shown."""
        if getattr(self, "_view_mode", None) is None or self._view_mode.get() != "sinr":
            return False
        agg = self._agg_view.get() if hasattr(self, "_agg_view") else "none"
        if agg == "median" and self._agg_median_rgb is not None:
            return True
        if agg == "max" and self._agg_max_rgb is not None:
            return True
        if agg == "std" and self._agg_std_rgb is not None:
            return True
        return (
            bool(self._sinr_cache)
            and 0 <= self._current_tx_view < len(self._sinr_cache)
            and self._sinr_cache[self._current_tx_view] is not None
        )

    def _draw_all_markers(self):
        if self._mc is None:
            return
        cv   = self._mc._cv
        cell = self._mc.cell

        # delete old
        for group in self._tx_canvas_ids:
            for mid in group:
                try: cv.delete(mid)
                except Exception: pass
        for mid in self._rx_canvas_ids:
            try: cv.delete(mid)
            except Exception: pass
        self._tx_canvas_ids = []
        self._rx_canvas_ids = []
        rem_visible = self._rem_overlay_visible()
        rx_zone_fill = "#ffffff" if rem_visible else _RX_ZONE_FILL
        rx_zone_outline = "#ffffff" if rem_visible else RX_MARKER_OUTLINE
        rx_zone_stipple = "" if rem_visible else "gray50"

        # ── draw TX markers ──────────────────────────────────────────────────
        for i, (row, col) in enumerate(self._tx_cells):
            ids: list[int] = []
            radius = _TX_MARKER_RADIUS_PX
            cx_px  = col * cell + cell / 2
            cy_px  = row * cell + cell / 2
            if i == self._current_tx_view and len(self._tx_cells) > 1:
                ring_radius = radius + 4
                ids.append(cv.create_oval(
                    cx_px - ring_radius, cy_px - ring_radius,
                    cx_px + ring_radius, cy_px + ring_radius,
                    fill="", outline=TX_MARKER_OUTLINE, width=1))
            ids.append(cv.create_oval(
                cx_px - radius, cy_px - radius,
                cx_px + radius, cy_px + radius,
                fill=TX_MARKER_COLOR, outline=TX_MARKER_OUTLINE, width=1))
            tx_label = TX_MARKER_LABEL if len(self._tx_cells) == 1 else f"{TX_MARKER_LABEL}{i + 1}"
            ids.append(cv.create_text(
                cx_px, cy_px + radius + max(9, cell // 2),
                text=tx_label,
                fill=TX_MARKER_COLOR, font=("Courier New", max(8, cell // 2), "bold")))
            self._tx_canvas_ids.append(ids)

        # ── draw RX zone ─────────────────────────────────────────────────────
        for (row, col) in self._rx_zone:
            cx_px = col * cell + cell / 2
            cy_px = row * cell + cell / 2
            r_ids = []
            r_ids.append(cv.create_rectangle(
                col * cell + 1, row * cell + 1,
                col * cell + cell - 1, row * cell + cell - 1,
                fill=rx_zone_fill, outline=rx_zone_outline,
                stipple=rx_zone_stipple, width=1))
            self._rx_canvas_ids.extend(r_ids)

        # Label each completed paint stroke as RX1, RX2, ...
        rx_components = self._rx_zone_components()
        for idx, comp in enumerate(rx_components, start=1):
            rows_list = [r for r, _ in comp]
            cols_list = [c for _, c in comp]
            mr = int(sum(rows_list) / len(rows_list))
            mc_ = int(sum(cols_list) / len(cols_list))
            cx_px = mc_ * cell + cell / 2
            cy_px = mr  * cell + cell / 2
            rx_label = RX_MARKER_LABEL if len(rx_components) == 1 else f"{RX_MARKER_LABEL}{idx}"
            self._rx_canvas_ids.append(cv.create_text(
                cx_px, cy_px, text=rx_label,
                fill="#00ffff", font=("Courier New", max(8, (cell * 2) // 3), "bold")))

    # ════════════════════════════════════════════════════════════════════════
    # Navigator (multi-TX)
    # ════════════════════════════════════════════════════════════════════════

    def _refresh_nav(self):
        n = len(self._tx_cells)
        if n >= 2:
            self._nav_frame.pack(side="left")
            # update TX counter
            agg = self._agg_view.get()
            if agg == "none":
                self._nav_lbl.config(text=f"{self._current_tx_view + 1} / {n}",
                                     fg="#0f172a")
            else:
                # show which aggregate is active in the counter area
                label_map = {"median": "MEDIAN", "max": "MAX", "std": "STD"}
                self._nav_lbl.config(text=f"[{label_map[agg]}]  {n} TX",
                                     fg="#0f3b82")
            # button sunken highlight
            self._btn_agg_median.config(
                relief="sunken" if agg == "median" else "flat",
                bg="#ccfbf1" if agg == "median" else "#e2e8f0")
            self._btn_agg_max.config(
                relief="sunken" if agg == "max" else "flat",
                bg="#fef3c7" if agg == "max" else "#e2e8f0")
            self._btn_agg_std.config(
                relief="sunken" if agg == "std" else "flat",
                bg="#fce7f3" if agg == "std" else "#e2e8f0")
            # scalar stat readout
            if agg == "none":
                med = self._sinr_median[self._current_tx_view] \
                    if self._sinr_median and \
                       self._current_tx_view < len(self._sinr_median) else None
                self._nav_stat_lbl.config(
                    text=f"RX med={med:.1f}dB" if med is not None else "")
            elif agg == "std" and self._agg_std_mean_db is not None:
                self._nav_stat_lbl.config(
                    text=f"mean RX σ={self._agg_std_mean_db:.1f}dB")
            else:
                self._nav_stat_lbl.config(text="")
        else:
            self._nav_frame.pack_forget()

    def _set_agg_view(self, mode: str):
        """Toggle between individual TX view and an aggregate overlay."""
        if self._agg_view.get() == mode:
            # clicking the active button reverts to per-TX view
            self._agg_view.set("none")
        else:
            self._agg_view.set(mode)
        self._render()

    def _nav_prev(self):
        if not self._tx_cells:
            return
        self._current_tx_view = (self._current_tx_view - 1) % len(self._tx_cells)
        self._render()

    def _nav_next(self):
        if not self._tx_cells:
            return
        self._current_tx_view = (self._current_tx_view + 1) % len(self._tx_cells)
        self._render()

    # ════════════════════════════════════════════════════════════════════════
    # Info labels
    # ════════════════════════════════════════════════════════════════════════

    def _update_txrx_label(self):
        tx_txt = f"TX: {len(self._tx_cells)} placed"
        rx_count = len(self._rx_zone_components()) if self._rx_zone else 0
        if rx_count == 1:
            rx_txt = f"RX zone: {len(self._rx_zone)} cells"
        else:
            rx_txt = f"RX zones: {rx_count}  ({len(self._rx_zone)} cells)"
        self._txrx_lbl.config(text=f"{tx_txt}  │  {rx_txt}")

    # ════════════════════════════════════════════════════════════════════════
    # Mouse events
    # ════════════════════════════════════════════════════════════════════════

    def _on_click(self, event):
        if self.obj_mgr is None:
            return
        r, c = self._mc.pixel_to_grid(event.x, event.y)
        if r is None:
            self._deselect()
            return

        # ── place TX ─────────────────────────────────────────────────────────
        if self._place_mode == "tx":
            self._add_tx(r, c)
            self._update_txrx_label()
            self._set_place_mode(None)   # auto-cancel — back to normal mode
            return

        # ── start RX paint ───────────────────────────────────────────────────
        if self._place_mode == "rx_paint":
            self._begin_rx_zone(r, c)
            self._draw_all_markers()
            self._update_txrx_label()
            return

        # ── normal select / drag ─────────────────────────────────────────────
        oid = self.obj_mgr.object_at(r, c)
        if oid is None:
            self._deselect()
            return
        if oid in self._locked_oids:
            self._sel_lbl.config(text=f"🔒 Cluster {oid} is locked (quasi-static)",
                                 fg="#b5179e")
            return
        self._sel_oid   = oid
        self._drag_cell = (r, c)
        self._is_dragging = True
        self._sel_lbl.config(text=f"Selected: cluster {oid}", fg=obj_color(oid))
        self._render_canvas_only()

    def _on_drag(self, event):
        # ── RX painting drag ─────────────────────────────────────────────────
        if self._rx_painting and self._place_mode == "rx_paint":
            r, c = self._mc.pixel_to_grid_clamped(event.x, event.y)
            self._paint_rx_cell(r, c)
            self._draw_all_markers()
            self._update_txrx_label()
            return

        # ── cluster drag ─────────────────────────────────────────────────────
        if not self._is_dragging or self._sel_oid is None or self.obj_mgr is None:
            return
        r, c   = self._mc.pixel_to_grid_clamped(event.x, event.y)
        lr, lc = self._drag_cell
        ddr, ddc = r - lr, c - lc
        if ddr == 0 and ddc == 0:
            return
        cur_dr, cur_dc = self.obj_mgr.get_offset(self._sel_oid)
        if self.obj_mgr.try_move(self._sel_oid, cur_dr + ddr, cur_dc + ddc):
            self._drag_cell = (r, c)
            self._clear_impact_visuals()
            self._render_canvas_only()

    def _on_release(self, event):
        if self._is_dragging:
            self._mark_layout_dirty()
            if self._sel_oid is not None:
                self._runtime_logger.log(
                    tab="simulator",
                    tool="manual_edit",
                    stage="move_release",
                    runtime_ms=0.0,
                    details=f"oid={self._sel_oid}",
                )
        self._is_dragging = False
        if self._rx_painting:
            self._finish_rx_zone()
            self._draw_all_markers()
            self._update_txrx_label()

    def _on_right_press(self, event):
        if self.obj_mgr is None:
            return
        # ── remove TX if right-clicking on one ──────────────────────────────
        r, c = self._mc.pixel_to_grid(event.x, event.y)
        if r is not None:
            for i, (tr, tc) in enumerate(self._tx_cells):
                if tr == r and tc == c:
                    self._remove_tx_at_pixel(event.x, event.y)
                    return

        # ── rotation ─────────────────────────────────────────────────────────
        if r is None:
            return
        oid = self.obj_mgr.object_at(r, c)
        if oid is None:
            return
        if oid in self._locked_oids:
            self._sel_lbl.config(text=f"🔒 Cluster {oid} is locked (quasi-static)",
                                 fg="#b5179e")
            return
        self._sel_oid = oid
        self._sel_lbl.config(text=f"Selected: cluster {oid}", fg=obj_color(oid))
        self._rot_oid        = oid
        self._rot_base_cells = frozenset(self.obj_mgr.cells_at(oid))
        cell = self._mc.cell
        base = list(self._rot_base_cells)
        cr_g = sum(rv for rv, _ in base) / len(base)
        cc_g = sum(cv for _, cv in base) / len(base)
        self._rot_cx_px  = cc_g * cell + cell / 2
        self._rot_cy_px  = cr_g * cell + cell / 2
        mx = self._mc._cv.canvasx(event.x)
        my = self._mc._cv.canvasy(event.y)
        self._rot_start_ang = math.atan2(my - self._rot_cy_px, mx - self._rot_cx_px)

    def _on_right_drag(self, event):
        if self._rot_oid is None or self.obj_mgr is None:
            return
        mx = self._mc._cv.canvasx(event.x)
        my = self._mc._cv.canvasy(event.y)
        cur_ang   = math.atan2(my - self._rot_cy_px, mx - self._rot_cx_px)
        delta_rad = (cur_ang - self._rot_start_ang + math.pi) % (2 * math.pi) - math.pi
        angle_deg = math.degrees(delta_rad)
        if self.obj_mgr.try_rotate_angle(self._rot_oid, angle_deg, self._rot_base_cells):
            self._clear_impact_visuals()
            self._render_canvas_only()

    def _on_right_release(self, event):
        if self._rot_oid is not None and self.obj_mgr is not None:
            self.obj_mgr.commit_rotation_waypoint(self._rot_oid)
            self._mark_layout_dirty()
            self._runtime_logger.log(
                tab="simulator",
                tool="manual_edit",
                stage="rotate_release",
                runtime_ms=0.0,
                details=f"oid={self._rot_oid}",
            )
        self._rot_oid        = None
        self._rot_base_cells = None
        self._render()

    # ════════════════════════════════════════════════════════════════════════
    # Cluster interaction
    # ════════════════════════════════════════════════════════════════════════

    def _rotate_selected(self, clockwise):
        if self._sel_oid is None or self.obj_mgr is None:
            return
        if self._sel_oid in self._locked_oids:
            return
        with self._runtime_logger.timed(
            tab="simulator",
            tool="manual_edit",
            stage="rotate_button",
            details=f"oid={self._sel_oid} clockwise={clockwise}",
        ):
            self.obj_mgr.try_rotate(self._sel_oid, clockwise=clockwise)
        self._mark_layout_dirty()
        self._render()

    def _deselect(self):
        # also cancel any active place mode
        if self._place_mode is not None:
            self._set_place_mode(None)
        self._sel_oid     = None
        self._is_dragging = False
        self._drag_cell   = None
        self._rx_painting = False
        self._sel_lbl.config(text="Selected: none", fg="#0f3b82")
        self._render()

    def _reset_selected(self):
        if self._sel_oid is None or self.obj_mgr is None:
            return
        if self._sel_oid in self._locked_oids:
            return
        with self._runtime_logger.timed(
            tab="simulator",
            tool="manual_edit",
            stage="reset_selected",
            details=f"oid={self._sel_oid}",
        ):
            self.obj_mgr.try_move(self._sel_oid, 0, 0)
        self._mark_layout_dirty()
        self._render()

    def _reset_all(self):
        if self.obj_mgr is None:
            return
        with self._runtime_logger.timed(
            tab="simulator",
            tool="manual_edit",
            stage="reset_all",
        ):
            self.obj_mgr      = ObjectManager(self.label_map)
            self._sel_oid     = None
            self._drag_cell   = None
            self._is_dragging = False
            self._sinr_cache  = [None] * len(self._tx_cells)
            self._sinr_linear_maps = [None] * len(self._tx_cells)
            self._sinr_median = [None] * len(self._tx_cells)
            self._sinr_max    = [None] * len(self._tx_cells)
            self._agg_median_linear = None
            self._agg_max_linear = None
            self._agg_std_db = None
        self._mark_layout_dirty()
        if self._mc:
            self._mc.clear_sinr_overlay()
        self._status_pane.update_matrix(self.obj_mgr)
        self._status_pane.reset_scores()
        self._sel_lbl.config(text="Selected: none", fg="#0f3b82")
        self._invalidate_auto_search_results("Simulator layout reset.")
        self._render()

    # ════════════════════════════════════════════════════════════════════════
    # World coordinate helper
    # ════════════════════════════════════════════════════════════════════════

    def _mark_layout_dirty(self):
        """Call whenever clusters move/rotate so SINR knows to rebuild the tensor."""
        self._sinr_tensor_dirty = True
        self._invalidate_auto_search_results("Layout changed.")

    def _clear_impact_visuals(self):
        self._impactful_oids.clear()
        self._impact_ray_paths = []
        self._impact_voxel_hits = set()
        if self._mc is None:
            self._impact_hatch_ids = []
            self._impact_trace_ids = []
            return
        for mid in self._impact_hatch_ids:
            try:
                self._mc._cv.delete(mid)
            except Exception:
                pass
        for mid in self._impact_trace_ids:
            try:
                self._mc._cv.delete(mid)
            except Exception:
                pass
        self._impact_hatch_ids = []
        self._impact_trace_ids = []

    def set_locked_oids(self, oids: set[int]):
        """Called by QuasiStaticTab whenever the locked set changes."""
        self._locked_oids = set(oids)
        self._draw_qs_hatching()

    def _draw_qs_hatching(self):
        """Overlay white stipple + 🔒 on every locked cluster cell."""
        if self._mc is None:
            return
        cv   = self._mc._cv
        cell = self._mc.cell
        # clear old
        for mid in self._qs_hatch_ids:
            try: cv.delete(mid)
            except Exception: pass
        self._qs_hatch_ids = []
        if self.obj_mgr is None:
            return
        for oid in self._locked_oids:
            cells = list(self.obj_mgr.cells_at(oid))
            if not cells:
                continue
            for (r, c) in cells:
                self._qs_hatch_ids.append(cv.create_rectangle(
                    c * cell, r * cell,
                    c * cell + cell, r * cell + cell,
                    fill=_QS_HATCH_COLOR, outline="",
                    stipple="gray25"))
            # lock icon at centroid
            cr = sum(r for r, _ in cells) / len(cells)
            cc = sum(c for _, c in cells) / len(cells)
            self._qs_hatch_ids.append(cv.create_text(
                cc * cell + cell / 2, cr * cell + cell / 2,
                text="🔒", font=("TkDefaultFont", max(8, cell // 2))))

    # ════════════════════════════════════════════════════════════════════════
    # SINR computation — uses new multi-TX VoxelSINRMapper API
    # ════════════════════════════════════════════════════════════════════════

    def _run_sinr_async(self):
        if not HAS_SINR:
            messagebox.showerror(
                "Module missing",
                "voxelmap_to_sinr.py not found. Place it next to this project.")
            self._status_pane.clear_spinner()
            return
        if self._original_tensor is None:
            messagebox.showwarning(
                "No 3-D tensor",
                "Load via MAP VIEWER using Load Tensor first.")
            self._status_pane.clear_spinner()
            return

        tx_cells_arg = self._tx_cells_for_sinr()
        rx_zone_snapshot = set(self._rx_zone)
        rx_zones_snapshot = self._rx_zone_snapshot()

        n = len(tx_cells_arg)
        need_rebuild = self._sinr_tensor_dirty
        self._sinr_started_at = time.perf_counter()
        self._runtime_logger.log(
            tab="simulator",
            tool="sinr",
            stage="start",
            runtime_ms=0.0,
            details=f"num_tx={n} dirty={need_rebuild}",
        )
        self._status_pane.set_spinner(f"Computing SINR for {n} TX…")
        self._status_lbl.config(text=f"Ray-tracing {n} TX simultaneously — please wait…")

        # Reset per-TX caches to correct length
        self._sinr_cache  = [None] * n
        self._sinr_linear_maps = [None] * n
        self._sinr_median = [None] * n
        self._sinr_max    = [None] * n

        # fixed_height: use the Z from the legacy sinr_tx_pos if set, else None
        # (None tells the mapper to auto-detect height from voxel column)
        fixed_h = float(self.sinr_tx_pos[2]) if self.sinr_tx_pos else None

        def _worker():
            try:
                tx_maps, summary = self._compute_sinr_summary(
                    tx_cells_arg,
                    fixed_h=fixed_h,
                    rx_zone=rx_zone_snapshot,
                    rx_zones=rx_zones_snapshot,
                )
                self.after(
                    0,
                    lambda cells=list(tx_cells_arg),
                           maps=[np.array(m, dtype=np.float32, copy=True) for m in tx_maps],
                           bundle=self._clone_summary_bundle(summary):
                        self._apply_sinr_solution(cells, maps, bundle),
                )

            except Exception as e:
                self.after(0, lambda err=str(e): self._on_sinr_error(err))

        threading.Thread(target=_worker, daemon=True).start()

    def _tx_cells_for_sinr(self) -> list[tuple[int, int]]:
        """Return TX cells used by SINR; default to one centre TX when empty."""
        if self._tx_cells:
            return list(self._tx_cells)
        if self.label_map is not None:
            return [(self.label_map.shape[0] // 2, self.label_map.shape[1] // 2)]
        return [(0, 0)]

    def _ensure_current_tensor_path(self) -> str:
        """Persist the current voxel tensor if needed and return its temp path."""
        if self._original_tensor is None:
            raise ValueError("No 3-D tensor loaded.")
        if self._sinr_tensor_dirty or self._sinr_tmp_path is None:
            new_tensor = reconstruct_3d_tensor(self.obj_mgr, self._original_tensor)
            if self._sinr_tmp_path and os.path.exists(self._sinr_tmp_path):
                tmp_path = self._sinr_tmp_path
            else:
                tf = tempfile.NamedTemporaryFile(suffix=".npy", delete=False)
                tmp_path = tf.name
                tf.close()
            np.save(tmp_path, new_tensor)
            self._sinr_tmp_path = tmp_path
            self._sinr_tensor_dirty = False
        return self._sinr_tmp_path

    def _compute_sinr_summary(
        self,
        tx_cells_arg,
        *,
        fixed_h=None,
        radio_metric="sinr",
        include_rx_zone_throughputs=True,
        rx_zone=None,
        rx_zones=None,
    ):
        """Run the mapper for the given TX cells and return per-TX maps plus summary."""
        tmp_path = self._ensure_current_tensor_path()
        mapper = VoxelSINRMapper(
            voxel_file=tmp_path,
            frequency=self.sinr_frequency,
            voxel_size=self.sinr_voxel_size,
            tx_cells=tx_cells_arg,
            fixed_height=fixed_h,
            radio_metric=radio_metric,
        )
        sinr_tensor = normalize_sinr_tensor(mapper.compute_sinr_map())
        g_rows, g_cols = self.label_map.shape
        rx_zone_snapshot = set(self._rx_zone if rx_zone is None else rx_zone)
        rx_zones_snapshot = self._rx_zone_snapshot() if rx_zones is None else rx_zones
        summary = summarize_sinr_tensor(
            sinr_tensor,
            (g_rows, g_cols),
            rx_zone_snapshot,
        )
        if include_rx_zone_throughputs:
            summary = self._add_rx_zone_throughputs(
                summary,
                sinr_tensor,
                (g_rows, g_cols),
                rx_zones_snapshot,
            )
        tx_maps = [np.array(sinr_tensor[idx], dtype=np.float32, copy=True) for idx in range(len(tx_cells_arg))]
        return tx_maps, summary

    def _clone_summary_bundle(self, summary: dict) -> dict:
        """Copy the summary arrays so they are safe to pass back to the UI thread."""
        return {
            "tx_median_db": list(summary["tx_median_db"]),
            "tx_max_db": list(summary["tx_max_db"]),
            "throughput_db": float(summary["throughput_db"]),
            "max_throughput_db": float(summary["max_throughput_db"]),
            "agg_std_mean_db": float(summary["agg_std_mean_db"]),
            "agg_median_linear": np.array(summary["agg_median_linear"], dtype=np.float32, copy=True),
            "agg_max_linear": np.array(summary["agg_max_linear"], dtype=np.float32, copy=True),
            "agg_std_db": np.array(summary["agg_std_db"], dtype=np.float32, copy=True),
            "rx_zone_throughputs": [
                {
                    "label": str(zone.get("label", "RX")),
                    "cells": int(zone.get("cells", 0)),
                    "throughput_db": float(zone.get("throughput_db", 0.0)),
                    "max_throughput_db": float(zone.get("max_throughput_db", 0.0)),
                }
                for zone in summary.get("rx_zone_throughputs", [])
            ],
        }

    def _apply_sinr_solution(self, tx_cells_arg, tx_maps, summary: dict, *, update_tx_cells: bool = False):
        """Apply a completed SINR run into the current UI state."""
        if update_tx_cells:
            self._tx_cells = list(tx_cells_arg)
            self._draw_all_markers()
            self._update_txrx_label()
            self._refresh_nav()

        g_rows, g_cols = self.label_map.shape
        self._sinr_cache = []
        self._sinr_linear_maps = []
        self._sinr_median = list(summary["tx_median_db"])
        self._sinr_max = list(summary["tx_max_db"])
        self._rx_zone_throughputs = list(summary.get("rx_zone_throughputs", []))

        for sinr_map in tx_maps:
            self._sinr_linear_maps.append(np.array(sinr_map, dtype=np.float32, copy=True))
            self._sinr_cache.append(sinr_to_rgb_array(sinr_map, g_rows, g_cols))

        agg_median_lin = np.array(summary["agg_median_linear"], dtype=np.float32, copy=True)
        agg_max_lin = np.array(summary["agg_max_linear"], dtype=np.float32, copy=True)
        agg_std_db = np.array(summary["agg_std_db"], dtype=np.float32, copy=True)
        rgb_std = std_to_rgb_array(agg_std_db, g_rows, g_cols)
        rgb_median = sinr_to_rgb_array(agg_median_lin, g_rows, g_cols)
        rgb_max = sinr_to_rgb_array(agg_max_lin, g_rows, g_cols)
        last_med = self._sinr_median[-1] if self._sinr_median else 0.0
        self._on_sinr_done(last_med, agg_median_lin, agg_max_lin, agg_std_db, rgb_median, rgb_max, rgb_std, float(summary["agg_std_mean_db"]))

    # ════════════════════════════════════════════════════════════════════════
    # Impactful object finder
    # ════════════════════════════════════════════════════════════════════════

    def _find_impactful_objects(self):
        """Run impactful_object_finder in a background thread and hatch blockers."""
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        if not self._tx_cells:
            messagebox.showinfo("No TX", "Place at least one TX marker first.")
            return
        if not self._rx_zone:
            messagebox.showinfo("No RX zone", "Paint an RX zone first.")
            return
        if self._original_tensor is None:
            messagebox.showwarning(
                "No 3-D tensor",
                "Load via MAP VIEWER using Load Tensor first.")
            return

        def _worker():
            try:
                # ── ensure tensor file is up-to-date ────────────────────────
                if self._sinr_tensor_dirty or self._sinr_tmp_path is None:
                    new_tensor = reconstruct_3d_tensor(
                        self.obj_mgr, self._original_tensor)
                    if self._sinr_tmp_path and os.path.exists(self._sinr_tmp_path):
                        tmp_path = self._sinr_tmp_path
                    else:
                        tf = tempfile.NamedTemporaryFile(suffix=".npy", delete=False)
                        tmp_path = tf.name
                        tf.close()
                    np.save(tmp_path, new_tensor)
                    self.after(0, lambda p=tmp_path: self._on_tensor_saved(p))
                else:
                    tmp_path = self._sinr_tmp_path

                # ── write a temporary txrx JSON ──────────────────────────────
                txrx_data = {
                    "tx":      [{"row": r, "col": c} for r, c in self._tx_cells],
                    "rx_zone": [{"row": r, "col": c}
                                 for r, c in sorted(self._rx_zone)],
                }
                tf2 = tempfile.NamedTemporaryFile(
                    suffix=".json", delete=False, mode="w")
                json.dump(txrx_data, tf2)
                tf2.close()
                txrx_tmp = tf2.name

                try:
                    impact_data = impactful_object_finder(
                        voxel_file=tmp_path,
                        txrx_json=txrx_tmp,
                        return_debug=True,
                    )
                finally:
                    try:
                        os.unlink(txrx_tmp)
                    except Exception:
                        pass

                counts = impact_data.get("counts", {})
                ray_paths = impact_data.get("ray_paths", [])
                voxel_hits = {
                    tuple(cell) for cell in impact_data.get("voxel_hits", [])
                }

                # Filter: only non-locked clusters that appear in counts
                impactful = {
                    oid for oid in counts
                    if counts[oid] > 0 and oid not in self._locked_oids
                }
                self.after(0, lambda imp=impactful, rays=ray_paths, hits=voxel_hits: self._on_impactful_done(imp, rays, hits))

            except Exception as e:
                self.after(0, lambda err=str(e): self._on_impactful_error(err))

        self._status_lbl.config(text="Finding impactful objects… please wait.")
        self._impact_btn.config(state="disabled", relief="sunken")
        self._impact_started_at = time.perf_counter()
        self._runtime_logger.log(
            tab="simulator",
            tool="impactful_finder",
            stage="start",
            runtime_ms=0.0,
            details=f"tx={len(self._tx_cells)} rx={len(self._rx_zone)}",
        )
        threading.Thread(target=_worker, daemon=True).start()

    def _on_impactful_done(self, impactful_oids: set[int], ray_paths=None, voxel_hits=None):
        self._impactful_oids = impactful_oids
        self._impact_ray_paths = list(ray_paths or [])
        self._impact_voxel_hits = set(voxel_hits or set())
        self._impact_btn.config(state="normal", relief="flat")
        runtime_ms = 0.0
        if self._impact_started_at is not None:
            runtime_ms = (time.perf_counter() - self._impact_started_at) * 1000.0
            self._impact_started_at = None
        self._runtime_logger.log(
            tab="simulator",
            tool="impactful_finder",
            stage="complete",
            runtime_ms=runtime_ms,
            details=f"count={len(impactful_oids)}",
        )
        n = len(impactful_oids)
        self._status_lbl.config(
            text=f"Found {n} impactful movable cluster(s): {sorted(impactful_oids)}")
        self._render()

    def _on_impactful_error(self, msg: str):
        self._impact_btn.config(state="normal", relief="flat")
        self._impact_ray_paths = []
        self._impact_voxel_hits = set()
        runtime_ms = 0.0
        if self._impact_started_at is not None:
            runtime_ms = (time.perf_counter() - self._impact_started_at) * 1000.0
            self._impact_started_at = None
        self._runtime_logger.log(
            tab="simulator",
            tool="impactful_finder",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=msg,
        )
        self._status_lbl.config(text="Impactful finder error — see console")
        messagebox.showerror("Impactful Object Finder failed", msg)

    def _draw_impact_hatching(self):
        """Draw an orange hatch + warning icon over each impactful movable cluster."""
        if self._mc is None:
            return
        cv   = self._mc._cv
        cell = self._mc.cell
        # clear old
        for mid in self._impact_hatch_ids:
            try:
                cv.delete(mid)
            except Exception:
                pass
        self._impact_hatch_ids = []
        if self.obj_mgr is None:
            return
        for oid in self._impactful_oids:
            cells = list(self.obj_mgr.cells_at(oid))
            if not cells:
                continue
            for (r, c) in cells:
                x0, y0 = c * cell, r * cell
                x1, y1 = x0 + cell, y0 + cell
                self._impact_hatch_ids.append(
                    cv.create_rectangle(
                        x0, y0, x1, y1,
                        fill="#ff8c00", outline="#ff6000",
                        stipple="gray50", width=1))
            # warning icon at centroid
            cr = sum(r for r, _ in cells) / len(cells)
            cc = sum(c for _, c in cells) / len(cells)
            self._impact_hatch_ids.append(
                cv.create_text(
                    cc * cell + cell / 2, cr * cell + cell / 2,
                    text="⚠", font=("TkDefaultFont", max(8, cell // 2)),
                    fill="#ff6000"))

    def _draw_impact_traces(self):
        """Draw traced rays in red and the occupied ray-hit cells in green."""
        if self._mc is None:
            return
        cv   = self._mc._cv
        cell = self._mc.cell
        rows, cols = self.label_map.shape if self.label_map is not None else (0, 0)

        for mid in self._impact_trace_ids:
            try:
                cv.delete(mid)
            except Exception:
                pass
        self._impact_trace_ids = []

        for (r, c) in self._impact_voxel_hits:
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            self._impact_trace_ids.append(
                cv.create_rectangle(
                    c * cell + 1, r * cell + 1,
                    c * cell + cell - 1, r * cell + cell - 1,
                    fill="#00ff66", outline="#00aa44",
                    stipple="gray50", width=1))

        line_width = max(1, cell // 6)
        for path in self._impact_ray_paths:
            coords = []
            for r, c in path:
                if not (0 <= r < rows and 0 <= c < cols):
                    continue
                coords.extend([c * cell + cell / 2, r * cell + cell / 2])
            if len(coords) >= 4:
                self._impact_trace_ids.append(
                    cv.create_line(
                        *coords,
                        fill="#ff3b30",
                        width=line_width,
                    ))

    def _on_tensor_saved(self, path: str):
        """Called from main thread once the worker has written the tensor file."""
        self._sinr_tmp_path     = path
        self._sinr_tensor_dirty = False

    def _on_sinr_done(self, median_db: float,
                      agg_median_linear: np.ndarray,
                      agg_max_linear: np.ndarray,
                      agg_std_db: np.ndarray,
                      rgb_median: np.ndarray, rgb_max: np.ndarray,
                      rgb_std: np.ndarray, std_mean_db: float):
        self._agg_median_linear = agg_median_linear
        self._agg_max_linear = agg_max_linear
        self._agg_std_db = agg_std_db
        self._agg_median_rgb  = rgb_median
        self._agg_max_rgb     = rgb_max
        self._agg_std_rgb     = rgb_std
        self._agg_std_mean_db = std_mean_db
        self._current_tx_view = min(self._current_tx_view,
                                    max(0, len(self._sinr_cache) - 1))
        self._render()
        overall_median_db = float(np.median(self._sinr_median)) if self._sinr_median else float(median_db)
        zone_throughputs = self._rx_zone_throughputs if len(self._rx_zone_throughputs) > 1 else None
        self._status_pane.update_throughput(overall_median_db, zone_throughputs)
        self._status_pane.clear_spinner()
        n   = len(self._sinr_cache)
        med = self._sinr_median[self._current_tx_view] \
            if self._sinr_median else median_db
        overall_mbps = format_mbps(DEFAULT_THROUGHPUT_MODEL.calibrated_mbps(overall_median_db))
        med_mbps = format_mbps(DEFAULT_THROUGHPUT_MODEL.calibrated_mbps(med))
        zone_txt = self._rx_zone_throughput_text()
        zone_suffix = f" │ {zone_txt}" if zone_txt else ""
        self._status_lbl.config(
            text=f"SINR done — {n} TX │ overall RX={overall_mbps} │ TX{self._current_tx_view+1} RX={med_mbps} "
                 f"│ mean RX σ={std_mean_db:.1f}dB (STD view){zone_suffix}")
        runtime_ms = 0.0
        if self._sinr_started_at is not None:
            runtime_ms = (time.perf_counter() - self._sinr_started_at) * 1000.0
            self._sinr_started_at = None
        self._runtime_logger.log(
            tab="simulator",
            tool="sinr",
            stage="complete",
            runtime_ms=runtime_ms,
            details=f"num_tx={n} median_db={overall_median_db:.3f} std_mean_db={std_mean_db:.3f}",
        )
    def _on_sinr_error(self, msg: str):
        self._status_pane.clear_spinner()
        self._status_lbl.config(text="SINR error — see console")
        runtime_ms = 0.0
        if self._sinr_started_at is not None:
            runtime_ms = (time.perf_counter() - self._sinr_started_at) * 1000.0
            self._sinr_started_at = None
        self._runtime_logger.log(
            tab="simulator",
            tool="sinr",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=msg,
        )
        messagebox.showerror("SINR computation failed", msg)

    def _cleanup_tmp(self):
        if self._sinr_tmp_path and os.path.exists(self._sinr_tmp_path):
            try:
                os.unlink(self._sinr_tmp_path)
            except Exception:
                pass
            self._sinr_tmp_path = None

    def __del__(self):
        self._cleanup_tmp()

    # ════════════════════════════════════════════════════════════════════════
    # Save helpers
    # ════════════════════════════════════════════════════════════════════════

    def _save_txrx_json(self):
        """Save TX positions and RX zone cells as a single JSON file."""
        p = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialfile="txrx_config.json")
        if not p:
            return
        data = {
            "tx": [{"row": r, "col": c} for (r, c) in self._tx_cells],
            "rx_zone": [{"row": r, "col": c} for (r, c) in sorted(self._rx_zone)],
            "rx_zones": [
                [{"row": r, "col": c} for (r, c) in sorted(zone)]
                for zone in self._rx_zone_components()
            ],
        }
        with self._runtime_logger.timed(
            tab="simulator",
            tool="save_txrx",
            stage="save",
            details=os.path.basename(p),
        ):
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
        self._status_lbl.config(text=f"TX/RX saved → {os.path.basename(p)}")
        messagebox.showinfo(
            "Saved",
            f"Saved {len(self._tx_cells)} TX and "
            f"{len(self._rx_zone)} RX zone cells to:\n{p}")

    def _load_txrx_json(self):
        """Load TX positions and RX zone cells from a JSON file."""
        if self.label_map is None or self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map before loading TX/RX JSON.")
            return
        p = filedialog.askopenfilename(
            title="Load TX/RX JSON",
            filetypes=[("JSON", "*.json")],
        )
        if not p:
            return
        rows, cols = self.label_map.shape
        try:
            with self._runtime_logger.timed(
                tab="simulator",
                tool="load_txrx",
                stage="load",
                details=os.path.basename(p),
            ):
                with open(p, "r", encoding="utf-8") as fh:
                    data = json.load(fh)

                tx_cells = []
                seen_tx = set()
                for idx, item in enumerate(data.get("tx", []), start=1):
                    row = int(item["row"])
                    col = int(item["col"])
                    if not (0 <= row < rows and 0 <= col < cols):
                        raise ValueError(f"TX #{idx} cell ({row}, {col}) is outside the {rows}x{cols} map.")
                    cell = (row, col)
                    if cell not in seen_tx:
                        seen_tx.add(cell)
                        tx_cells.append(cell)

                rx_zones = []
                if "rx_zones" in data:
                    for zone_idx, zone_items in enumerate(data.get("rx_zones", []), start=1):
                        zone_cells = set()
                        for idx, item in enumerate(zone_items, start=1):
                            row = int(item["row"])
                            col = int(item["col"])
                            if not (0 <= row < rows and 0 <= col < cols):
                                raise ValueError(f"RX zone #{zone_idx} cell #{idx} ({row}, {col}) is outside the {rows}x{cols} map.")
                            zone_cells.add((row, col))
                        if zone_cells:
                            rx_zones.append(zone_cells)
                else:
                    rx_zone = set()
                    for idx, item in enumerate(data.get("rx_zone", []), start=1):
                        row = int(item["row"])
                        col = int(item["col"])
                        if not (0 <= row < rows and 0 <= col < cols):
                            raise ValueError(f"RX cell #{idx} ({row}, {col}) is outside the {rows}x{cols} map.")
                        rx_zone.add((row, col))
                    if rx_zone:
                        rx_zones.append(rx_zone)

            self._tx_cells = tx_cells
            self._rx_zones = rx_zones
            self._active_rx_zone_idx = None
            self._rx_painting = False
            self._sync_rx_zone_union()
            self._rx_zone_throughputs = []
            self._sinr_cache = [None] * len(self._tx_cells)
            self._sinr_linear_maps = [None] * len(self._tx_cells)
            self._sinr_median = [None] * len(self._tx_cells)
            self._sinr_max = [None] * len(self._tx_cells)
            self._agg_median_linear = None
            self._agg_max_linear = None
            self._agg_std_db = None
            self._agg_median_rgb = None
            self._agg_max_rgb = None
            self._agg_std_rgb = None
            self._agg_std_mean_db = None
            self._agg_view.set("none")
            self._current_tx_view = 0
            self._impactful_oids.clear()
            self._impact_ray_paths = []
            self._impact_voxel_hits = set()
            if self._mc is not None:
                self._mc.clear_sinr_overlay()
            self._status_pane.reset_scores()
            self._draw_all_markers()
            self._update_txrx_label()
            self._refresh_nav()
            self._invalidate_auto_search_results("TX/RX configuration changed.")
            self._render()
            self._status_lbl.config(text=f"TX/RX loaded → {os.path.basename(p)}")
            messagebox.showinfo(
                "Loaded",
                f"Loaded {len(self._tx_cells)} TX and {len(self._rx_zone)} RX zone cells from:\n{p}",
            )
        except Exception as exc:
            messagebox.showerror("Load TX/RX failed", str(exc))

    def _save(self):
        if self.obj_mgr is None:
            messagebox.showinfo("Nothing to save", "Load a map first.")
            return
        out_dir = filedialog.askdirectory(title="Choose output directory")
        if not out_dir:
            return
        with self._runtime_logger.timed(
            tab="simulator",
            tool="save_results",
            stage="save",
            details=os.path.basename(out_dir.rstrip(os.sep)) or out_dir,
        ):
            np.save(os.path.join(out_dir, "final_label_map.npy"),
                    self.obj_mgr.build_current_map())
            np.save(os.path.join(out_dir, "final_positions.npy"),
                    self.obj_mgr.final_positions())
            np.save(os.path.join(out_dir, "zone_maps.npy"),
                    self._zone_mgr.zone_maps)
            if self._original_tensor is not None:
                t3d = reconstruct_3d_tensor(self.obj_mgr, self._original_tensor)
                np.save(os.path.join(out_dir, "modified_voxel_tensor.npy"), t3d)
        messagebox.showinfo("Saved", f"Results saved to:\n{out_dir}")
        self._status_lbl.config(text=f"Saved → {out_dir}")


class APPlacementTab(SimulatorTab):
    """Single-AP placement workflow that searches wall-side TX candidates."""

    def __init__(self, parent, zone_mgr_ref):
        self._ap_search_running = False
        self._ap_cache_build_running = False
        self._find_tx_btn = None
        self._coarse_rx_var = tk.DoubleVar(master=parent, value=1.0)
        self._split_ratio_var = tk.DoubleVar(master=parent, value=0.5)
        self._ap_incremental_cache: IncrementalAPSearchCache | None = None
        self._ap_cache_dirty = False
        self._ap_cache_btn = None
        self._ap_cache_lbl = None
        self._map_maximized = False
        self._map_max_btn = None
        self._map_resize_after = None
        super().__init__(parent, zone_mgr_ref)

    def _build_ui(self):
        self._sub_nb = None
        self._ap_page = tk.Frame(self, bg=BG)
        self._ap_page.pack(fill="both", expand=True)
        self._build_ap_page()

    def _build_ap_page(self):
        page = self._ap_page
        tb = tk.Frame(page, bg=BG, pady=6)
        tb.pack(fill="x")
        bkw = dict(font=("Courier New", 10, "bold"), relief="flat", padx=11, pady=5, cursor="hand2", activebackground="#dbeafe")

        tk.Button(tb, text="📂 Load Map", command=self._load_map_dialog, bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e", **bkw).pack(side="left", padx=(0, 3))
        tk.Button(tb, text="Reset Layout", command=self._reset_all, bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **bkw).pack(side="left", padx=3)

        self._rx_btn = tk.Button(
            tb,
            text="📶 Paint RX Zone",
            command=lambda: self._set_place_mode("rx_paint"),
            bg="#e2e8f0",
            fg=RX_MARKER_COLOR,
            activebackground="#dbeafe",
            activeforeground="#059669",
            font=("Courier New", 10, "bold"),
            relief="flat",
            padx=11,
            pady=5,
            cursor="hand2",
        )
        self._rx_btn.pack(side="left", padx=3)

        tk.Button(tb, text="🗑 Clear RX Zone", command=self._clear_rx, bg="#e2e8f0", fg="#059669", activeforeground="#059669", **bkw).pack(side="left", padx=3)

        cache_row = tk.Frame(page, bg=BG, pady=2)
        cache_row.pack(fill="x")

        self._ap_cache_btn = tk.Button(
            cache_row,
            text="🧱 Build Cache",
            command=self._build_ap_scene_cache,
            bg="#e2e8f0",
            fg="#0369a1",
            activebackground="#dbeafe",
            activeforeground="#0369a1",
            font=("Courier New", 10, "bold"),
            relief="flat",
            padx=11,
            pady=5,
            cursor="hand2",
        )
        self._ap_cache_btn.pack(side="left", padx=(0, 3))

        tk.Label(cache_row, text="Coarse Grid m", bg=BG, fg="#475569", font=("Consolas", 9, "bold")).pack(side="left", padx=(8, 2))
        tk.Entry(cache_row, textvariable=self._coarse_rx_var, width=5).pack(side="left")
        tk.Label(cache_row, text="Split", bg=BG, fg="#475569", font=("Consolas", 9, "bold")).pack(side="left", padx=(8, 2))
        tk.Entry(cache_row, textvariable=self._split_ratio_var, width=5).pack(side="left")

        radio_row = tk.Frame(page, bg=BG, pady=3)
        radio_row.pack(fill="x", padx=12)
        self._view_mode = tk.StringVar(value="sinr")

        self._nav_frame = tk.Frame(radio_row, bg=BG)
        self._nav_frame.pack(side="left")
        _nbkw = dict(font=("Courier New", 9, "bold"), relief="flat", padx=8, pady=3, cursor="hand2", activebackground="#dbeafe")
        self._btn_prev = tk.Button(self._nav_frame, text="◀ PREV", command=self._nav_prev, bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **_nbkw)
        self._btn_prev.pack(side="left")
        self._nav_lbl = tk.Label(self._nav_frame, text="1 / 1", bg="#e5e7eb", fg="#0f172a", font=("Courier New", 10, "bold"), padx=10, pady=3)
        self._nav_lbl.pack(side="left")
        self._btn_next = tk.Button(self._nav_frame, text="NEXT ▶", command=self._nav_next, bg="#e2e8f0", fg="#475569", activeforeground="#0f172a", **_nbkw)
        self._btn_next.pack(side="left")
        tk.Label(self._nav_frame, text="│", bg=BG, fg="#64748b", font=("Courier New", 11)).pack(side="left", padx=4)

        self._agg_view = tk.StringVar(value="none")
        self._btn_agg_median = tk.Button(self._nav_frame, text="MEDIAN", command=lambda: self._set_agg_view("median"), bg="#e2e8f0", fg="#0f766e", activeforeground="#0f766e", **_nbkw)
        self._btn_agg_median.pack(side="left", padx=2)
        self._btn_agg_max = tk.Button(self._nav_frame, text="MAX", command=lambda: self._set_agg_view("max"), bg="#e2e8f0", fg="#0f3b82", activeforeground="#0f3b82", **_nbkw)
        self._btn_agg_max.pack(side="left", padx=2)
        self._btn_agg_std = tk.Button(self._nav_frame, text="STD", command=lambda: self._set_agg_view("std"), bg="#e2e8f0", fg="#f72585", activeforeground="#f72585", **_nbkw)
        self._btn_agg_std.pack(side="left", padx=2)
        self._nav_stat_lbl = tk.Label(self._nav_frame, text="", bg=BG, fg="#64748b", font=("Courier New", 8), padx=8)
        self._nav_stat_lbl.pack(side="left")
        self._nav_frame.pack_forget()

        info = tk.Frame(page, bg=PANEL_BG, pady=5)
        info.pack(fill="x")
        self._sel_lbl = tk.Label(info, text="Selected: none", bg=PANEL_BG, fg="#0f3b82", font=("Courier New", 10, "bold"))
        self._sel_lbl.pack(side="left", padx=14)
        self._txrx_lbl = tk.Label(info, text="TX: 0 placed  │  RX zone: 0 cells", bg=PANEL_BG, fg="#64748b", font=("Courier New", 9))
        self._txrx_lbl.pack(side="left", padx=20)
        self._ap_cache_lbl = tk.Label(info, text="Cache: none", bg=PANEL_BG, fg="#0369a1", font=("Courier New", 9, "bold"))
        self._ap_cache_lbl.pack(side="left", padx=20)
        tk.Label(info, text="Left-click = select  │  Left-drag = move/paint RX  │  Right-hold+drag = rotate  │  R = reset  │  ESC = deselect", bg=PANEL_BG, fg="#64748b", font=("Courier New", 8)).pack(side="right", padx=10)

        control_row = tk.Frame(page, bg=BG, pady=4)
        control_row.pack(fill="x", padx=12)
        self._status_pane = StatusPane(
            control_row,
            compact=True,
            action_text="🎯  FIND TX POSITION",
            action_fg="#0f3b82",
            compact_action_font=("Consolas", 10, "bold"),
            compact_action_padx=8,
            compact_action_pady=5,
            spinner_below=True,
        )
        self._status_pane.pack(fill="x")
        if getattr(self._status_pane, "_calc_btn", None) is not None:
            self._find_tx_btn = self._status_pane._calc_btn
        self._status_lbl = self._status_pane._spinner_lbl
        self._status_lbl.config(text="Load a tensor-backed map, build or load the coarse disk cache, paint the RX zone, then find the best wall-side TX.")
        self._status_pane.set_score_callback(self._find_best_tx_position)
        self._status_pane.pack_forget()
        self._map_max_btn = tk.Button(
            control_row,
            text="Maximize",
            command=self._toggle_map_maximize,
            bg="#e2e8f0",
            fg="#0f172a",
            activebackground="#dbeafe",
            activeforeground="#0f172a",
            font=("Consolas", 10, "bold"),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self._map_max_btn.pack(side="right", padx=(8, 0), pady=(8, 0), anchor="n")
        self._status_pane.pack(side="left", fill="x", expand=True)

        body = tk.Frame(page, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        play_outer = tk.Frame(body, bg="#e5e7eb", padx=2, pady=2)
        play_outer.pack(fill="both", expand=True)
        self._canvas_host = tk.Frame(play_outer, bg=BG)
        self._canvas_host.pack(fill="both", expand=True)
        self._canvas_host.bind("<Configure>", self._on_map_host_configure)
        self.after(200, self._bind_keys)

    def _fit_cell_for_current_window(self) -> int | None:
        if self.label_map is None:
            return None
        self.update_idletasks()
        rows, cols = self.label_map.shape
        base_cell = auto_cell(rows, cols)
        if self._mc is not None:
            width = self._mc._cv.winfo_width()
            height = self._mc._cv.winfo_height()
        elif self._canvas_host is not None:
            width = self._canvas_host.winfo_width()
            height = self._canvas_host.winfo_height()
        else:
            return base_cell
        if width <= 1 or height <= 1:
            return base_cell
        fit_cell = min(max(1, (width - 4) // max(1, cols)),
                       max(1, (height - 4) // max(1, rows)))
        return max(base_cell, int(fit_cell))

    def _toggle_map_maximize(self):
        if self.label_map is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        if self._map_maximized:
            rows, cols = self.label_map.shape
            cell = auto_cell(rows, cols)
            self._canvas_cell_override = None
            self._map_maximized = False
            if self._map_max_btn is not None:
                self._map_max_btn.config(text="Maximize")
            self._resize_main_canvas_preserving_state(cell)
            return

        cell = self._fit_cell_for_current_window()
        if cell is None:
            return
        self._canvas_cell_override = cell
        self._map_maximized = True
        if self._map_max_btn is not None:
            self._map_max_btn.config(text="Minimize")
        self._resize_main_canvas_preserving_state(cell)

    def _on_map_host_configure(self, _event):
        if not self._map_maximized:
            return
        if self._map_resize_after is not None:
            try:
                self.after_cancel(self._map_resize_after)
            except Exception:
                pass
        self._map_resize_after = self.after(120, self._refit_maximized_canvas)

    def _refit_maximized_canvas(self):
        self._map_resize_after = None
        if not self._map_maximized:
            return
        cell = self._fit_cell_for_current_window()
        if cell is None or cell == self._canvas_cell_override:
            return
        self._canvas_cell_override = cell
        self._resize_main_canvas_preserving_state(cell)

    def _set_place_mode(self, mode: str | None):
        if self._place_mode == mode:
            mode = None
        self._place_mode = mode
        msgs = {
            "rx_paint": "Press-drag-release to paint one RX zone; each new stroke becomes RX1, RX2, ...",
            None: "Left-click = select  │  drag = move",
        }
        self._status_lbl.config(text=msgs.get(mode, ""))
        rx_bg = "#dcfce7" if mode == "rx_paint" else "#e2e8f0"
        rx_relief = "sunken" if mode == "rx_paint" else "flat"
        self._rx_btn.config(relief=rx_relief, bg=rx_bg)

    def _tx_cells_for_sinr(self) -> list[tuple[int, int]]:
        if not self._tx_cells:
            raise ValueError("No TX position available. Use 'Find TX Position' first.")
        return [self._tx_cells[0]]

    def _run_sinr_async(self):
        if not self._tx_cells:
            messagebox.showinfo("No TX", "Run 'Find TX Position' or load a TX/RX JSON first.")
            self._status_pane.clear_spinner()
            return
        self._tx_cells = [self._tx_cells[0]]
        super()._run_sinr_async()

    def _load_txrx_json(self):
        super()._load_txrx_json()
        if len(self._tx_cells) > 1:
            self._tx_cells = [self._tx_cells[0]]
            self._status_lbl.config(text="Loaded TX/RX JSON — AP Placement keeps only the first TX.")
            self._draw_all_markers()
            self._update_txrx_label()
            self._refresh_nav()

    def _load_map_dialog(self):
        p = filedialog.askopenfilename(
            title="Load map, tensor, or clustered CSV",
            filetypes=[
                ("Supported map files", "*.npy *.csv"),
                ("NumPy", "*.npy"),
                ("CSV", "*.csv"),
            ],
        )
        if not p:
            return
        try:
            ext = os.path.splitext(p)[1].lower()
            if ext == ".csv":
                proj = Projection2D().load_csv(p)
                self.load_label_map(proj.get())
                self._status_lbl.config(
                    text=f"Loaded CSV map {os.path.basename(p)}. Load a tensor-backed .npy for SINR/AP optimization."
                )
                return

            arr = np.load(p)
            if arr.ndim == 3:
                proj = Projection2D().load_tensor(p).project()
                self.load_label_map(proj.get(), tensor_path=p)
                self._status_lbl.config(text=f"Loaded tensor-backed map {os.path.basename(p)}.")
                return
            if arr.ndim == 2:
                self.load_label_map(arr.astype(np.int32))
                self._status_lbl.config(
                    text=f"Loaded 2D map {os.path.basename(p)}. Load a tensor-backed .npy for SINR/AP optimization."
                )
                return
            raise ValueError(f"Expected a 2D label map or 3D voxel tensor, got shape {arr.shape}.")
        except Exception as exc:
            messagebox.showerror("Load map failed", str(exc))

    def _generate_wall_side_candidates(self) -> list[tuple[int, int]]:
        if self.label_map is None:
            return []
        rows, cols = self.label_map.shape
        occupied = np.asarray(self.obj_mgr.build_current_map() > 0, dtype=bool)
        candidates: list[tuple[int, int]] = []
        seen = set()

        def add(cell):
            if cell not in seen:
                seen.add(cell)
                candidates.append(cell)

        for col in range(cols):
            for row in range(rows):
                if not occupied[row, col]:
                    add((row, col))
                    break
            for row in range(rows - 1, -1, -1):
                if not occupied[row, col]:
                    add((row, col))
                    break
        for row in range(rows):
            for col in range(cols):
                if not occupied[row, col]:
                    add((row, col))
                    break
            for col in range(cols - 1, -1, -1):
                if not occupied[row, col]:
                    add((row, col))
                    break
        return candidates

    def _find_best_tx_position(self):
        if self._ap_search_running or self._ap_cache_build_running:
            return
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        if not self._rx_zone:
            messagebox.showinfo("No RX zone", "Paint an RX zone first.")
            return
        if self._original_tensor is None:
            messagebox.showwarning("No 3-D tensor", "Use Load Map to load a 3-D voxel tensor .npy first so AP placement can be evaluated.")
            return

        candidates = self._generate_wall_side_candidates()
        if not candidates:
            messagebox.showwarning("No candidates", "No free wall-side candidate cells were found.")
            return

        coarse_rx_grid_size_m = self._validated_coarse_rx_spacing()
        if coarse_rx_grid_size_m is None:
            return
        split_ratio = self._validated_split_ratio()
        if split_ratio is None:
            return
        rx_zone_snapshot = set(self._rx_zone)
        rx_zones_snapshot = self._rx_zone_snapshot()
        expected_coarse_candidates, _ = build_coarse_tx_candidates(
            candidates,
            coarse_rx_grid_size_m,
            self.sinr_voxel_size,
        )
        current_tensor = reconstruct_3d_tensor(self.obj_mgr, self._original_tensor)
        current_hash = tensor_layout_hash(current_tensor)
        existing_cache = self._ap_incremental_cache
        cache_needs_build = existing_cache is None or not existing_cache.has_scene_cache()
        if not cache_needs_build and abs(existing_cache.coarse_grid_size_m - coarse_rx_grid_size_m) > 1e-9:
            cache_needs_build = True
        if not cache_needs_build and tuple(expected_coarse_candidates) != tuple(getattr(existing_cache, "_coarse_tx_cells", ())):
            cache_needs_build = True
        if not cache_needs_build and not getattr(existing_cache, "_coarse_tx_cells", ()):
            cache_needs_build = True
        occupied_mask = np.asarray(self.obj_mgr.build_current_map() > 0, dtype=bool) if cache_needs_build else None

        self._ap_search_running = True
        self._find_tx_btn.config(state="disabled", relief="sunken")
        self._status_pane.set_spinner("Preparing coarse AP cache and optimizing TX position…")
        if cache_needs_build:
            self._status_lbl.config(text=f"Building coarse SNR cache on a {coarse_rx_grid_size_m:.2f} m TX/RX lattice, then optimizing…")
        else:
            self._status_lbl.config(text=f"Optimizing TX from the cached {coarse_rx_grid_size_m:.2f} m radio cache…")
        self._runtime_logger.log(
            tab="ap_placement",
            tool="find_tx_position",
            stage="start",
            runtime_ms=0.0,
            details=f"candidates={len(candidates)} rx={len(rx_zone_snapshot)} coarse_rx_m={coarse_rx_grid_size_m:.3f} split_ratio={split_ratio:.3f}",
        )
        started_at = time.perf_counter()
        fixed_h = float(self.sinr_tx_pos[2]) if self.sinr_tx_pos else None

        def _worker():
            try:
                motion_result = None
                if cache_needs_build:
                    fixed_height = float(self.sinr_tx_pos[2]) if self.sinr_tx_pos else None
                    loaded_cache = IncrementalAPSearchCache.load_persistent(
                        layout_hash=current_hash,
                        coarse_grid_size_m=coarse_rx_grid_size_m,
                        expected_frequency=self.sinr_frequency,
                        expected_voxel_size=self.sinr_voxel_size,
                        expected_fixed_height=fixed_height,
                        expected_coarse_tx_cells=expected_coarse_candidates,
                    )
                    if loaded_cache is not None:
                        self._ap_incremental_cache = loaded_cache
                        motion_result = IncrementalAPSearchResult(
                            ranked_candidates=[],
                            layout_hash=loaded_cache.layout_hash or current_hash,
                            pseudo_rx_count=len(getattr(loaded_cache, "_coarse_rx_cells", ())),
                            coarse_tx_count=len(getattr(loaded_cache, "_coarse_tx_cells", ())),
                            changed_voxel_count=0,
                            perturbed_pair_count=0,
                            offending_tx_count=0,
                            full_rebuild=False,
                            loaded_from_disk=True,
                        )
                    else:
                        self._ap_incremental_cache = IncrementalAPSearchCache(
                            frequency=self.sinr_frequency,
                            voxel_size=self.sinr_voxel_size,
                            coarse_grid_size_m=coarse_rx_grid_size_m,
                            fixed_height=fixed_height,
                        )
                        motion_result = self._ap_incremental_cache.build_scene_cache(
                            voxel_tensor=current_tensor,
                            candidate_cells=candidates,
                            occupied_mask=occupied_mask,
                            geometry_cache_key=self._ap_geometry_cache_key(current_hash),
                            build_ray_cache=False,
                        )
                    self._ap_cache_dirty = False
                elif self._ap_cache_dirty or self._ap_incremental_cache.layout_hash != current_hash:
                    motion_result = self._ap_incremental_cache.update_for_motion(
                        voxel_tensor=current_tensor,
                        geometry_cache_key=self._ap_geometry_cache_key(current_hash),
                    )
                    self._ap_cache_dirty = False

                coarse_result = self._ap_incremental_cache.optimize_tx_positions(
                    rx_zone=rx_zone_snapshot,
                    split_ratio=split_ratio,
                )
                ranked = coarse_result.ranked_candidates
                if not ranked:
                    raise RuntimeError("The current RX zone did not map onto the cached receiver grid.")

                best_rank = ranked[0]
                coarse_best_cell = tuple(best_rank["tx_cell"])
                refine_cells = candidate_refinement_cells(
                    candidates,
                    coarse_best_cell,
                    coarse_rx_grid_size_m,
                    self.sinr_voxel_size,
                )
                print(
                    "[APCache] REFINE START "
                    f"coarse_best={coarse_best_cell} refine_candidates={len(refine_cells)}"
                )
                print(
                    "[APCache] REFINE BATCH "
                    f"candidates={len(refine_cells)}"
                )
                refine_maps, _ = self._compute_sinr_summary(
                    refine_cells,
                    fixed_h=fixed_h,
                    radio_metric="snr",
                    include_rx_zone_throughputs=False,
                    rx_zone=rx_zone_snapshot,
                    rx_zones=rx_zones_snapshot,
                )
                best_idx = None
                best_key = None
                for idx, cell in enumerate(refine_cells):
                    tx_map = np.array(refine_maps[idx], dtype=np.float32, copy=True)
                    summary = summarize_sinr_tensor(
                        tx_map[np.newaxis, ...],
                        self.label_map.shape,
                        rx_zone_snapshot,
                    )
                    key = (
                        float(summary["tx_median_db"][0]),
                        float(summary["tx_max_db"][0]),
                        -float(summary["agg_std_mean_db"]),
                    )
                    if best_key is None or key > best_key:
                        best_key = key
                        best_idx = int(idx)
                if best_idx is None:
                    raise RuntimeError("Local refinement around the best coarse TX failed.")
                best_cell = tuple(refine_cells[best_idx])
                best_maps = [np.array(refine_maps[best_idx], dtype=np.float32, copy=True)]
                best_summary_raw = summarize_sinr_tensor(
                    best_maps[0][np.newaxis, ...],
                    self.label_map.shape,
                    rx_zone_snapshot,
                )
                best_summary = self._clone_summary_bundle(
                    self._add_rx_zone_throughputs(
                        best_summary_raw,
                        best_maps[0][np.newaxis, ...],
                        self.label_map.shape,
                        rx_zones_snapshot,
                    )
                )
                print(
                    "[APCache] REFINE DONE "
                    f"best_tx={best_cell} throughput_db={float(best_summary['throughput_db']):.3f}"
                )

                runtime_ms = (time.perf_counter() - started_at) * 1000.0
                self.after(
                    0,
                    lambda cell=best_cell,
                           maps=best_maps,
                           bundle=best_summary,
                           runtime=runtime_ms,
                           total=len(candidates),
                           coarse=coarse_result,
                           motion=motion_result,
                           coarse_tx=coarse_best_cell,
                           refine_count=len(refine_cells):
                        self._on_ap_search_done(
                            cell,
                            maps,
                            bundle,
                            runtime_ms=runtime,
                            candidate_count=total,
                            coarse_result=coarse,
                            motion_result=motion,
                            coarse_best_cell=coarse_tx,
                            refine_count=refine_count,
                        ),
                )
            except Exception as exc:
                runtime_ms = (time.perf_counter() - started_at) * 1000.0
                self.after(0, lambda err=str(exc), runtime=runtime_ms: self._on_ap_search_error(err, runtime_ms=runtime))

        threading.Thread(target=_worker, daemon=True).start()

    def _build_ap_scene_cache(self):
        if self._ap_search_running or self._ap_cache_build_running:
            return
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        if self._original_tensor is None:
            messagebox.showwarning("No 3-D tensor", "Use Load Map to load a 3-D voxel tensor .npy first so the cache can be built.")
            return
        candidates = self._generate_wall_side_candidates()
        if not candidates:
            messagebox.showwarning("No candidates", "No free wall-side candidate cells were found.")
            return
        coarse_rx_grid_size_m = self._validated_coarse_rx_spacing()
        if coarse_rx_grid_size_m is None:
            return
        self._ap_cache_build_running = True
        self._find_tx_btn.config(state="disabled")
        if self._ap_cache_btn is not None:
            self._ap_cache_btn.config(state="disabled", relief="sunken")
        self._status_pane.set_spinner(f"Building scene-wide coarse SINR cache for {len(candidates)} TX candidates…")
        self._status_lbl.config(text=f"Building scene-wide cache on a {coarse_rx_grid_size_m:.2f} m coarse TX/RX lattice…")
        started_at = time.perf_counter()

        def _worker():
            try:
                current_tensor = reconstruct_3d_tensor(self.obj_mgr, self._original_tensor)
                current_hash = tensor_layout_hash(current_tensor)
                occupied_mask = np.asarray(self.obj_mgr.build_current_map() > 0, dtype=bool)
                coarse_candidates, _ = build_coarse_tx_candidates(
                    candidates,
                    coarse_rx_grid_size_m,
                    self.sinr_voxel_size,
                )
                fixed_h = float(self.sinr_tx_pos[2]) if self.sinr_tx_pos else None
                loaded_cache = IncrementalAPSearchCache.load_persistent(
                    layout_hash=current_hash,
                    coarse_grid_size_m=coarse_rx_grid_size_m,
                    expected_frequency=self.sinr_frequency,
                    expected_voxel_size=self.sinr_voxel_size,
                    expected_fixed_height=fixed_h,
                    expected_coarse_tx_cells=coarse_candidates,
                )
                if loaded_cache is not None:
                    self._ap_incremental_cache = loaded_cache
                    result = IncrementalAPSearchResult(
                        ranked_candidates=[],
                        layout_hash=loaded_cache.layout_hash or current_hash,
                        pseudo_rx_count=len(getattr(loaded_cache, "_coarse_rx_cells", ())),
                        coarse_tx_count=len(getattr(loaded_cache, "_coarse_tx_cells", ())),
                        changed_voxel_count=0,
                        perturbed_pair_count=0,
                        offending_tx_count=0,
                        full_rebuild=False,
                        loaded_from_disk=True,
                    )
                else:
                    self._ap_incremental_cache = IncrementalAPSearchCache(
                        frequency=self.sinr_frequency,
                        voxel_size=self.sinr_voxel_size,
                        coarse_grid_size_m=coarse_rx_grid_size_m,
                        fixed_height=fixed_h,
                    )
                    result = self._ap_incremental_cache.build_scene_cache(
                        voxel_tensor=current_tensor,
                        candidate_cells=candidates,
                        occupied_mask=occupied_mask,
                        geometry_cache_key=self._ap_geometry_cache_key(current_hash),
                    )
                runtime_ms = (time.perf_counter() - started_at) * 1000.0
                self.after(0, lambda res=result, runtime=runtime_ms: self._on_ap_cache_built(res, runtime_ms=runtime))
            except Exception as exc:
                runtime_ms = (time.perf_counter() - started_at) * 1000.0
                self.after(0, lambda err=str(exc), runtime=runtime_ms: self._on_ap_cache_error(err, runtime_ms=runtime))

        threading.Thread(target=_worker, daemon=True).start()

    def _validated_coarse_rx_spacing(self) -> float | None:
        try:
            value = float(self._coarse_rx_var.get())
        except Exception:
            messagebox.showerror("Invalid coarse grid spacing", "Enter a numeric coarse TX/RX grid spacing in meters.")
            return None
        if not np.isfinite(value) or value <= 0.0:
            messagebox.showerror("Invalid coarse grid spacing", "Coarse TX/RX grid spacing must be a positive number.")
            return None
        if value < float(self.sinr_voxel_size):
            messagebox.showwarning(
                "Coarse grid spacing adjusted",
                f"Requested coarse TX/RX spacing {value:.3f} m is smaller than the voxel size {float(self.sinr_voxel_size):.3f} m. Using the voxel size instead.",
            )
            value = float(self.sinr_voxel_size)
            self._coarse_rx_var.set(value)
        return value

    def _validated_split_ratio(self) -> float | None:
        try:
            value = float(self._split_ratio_var.get())
        except Exception:
            messagebox.showerror("Invalid split ratio", "Enter a numeric split ratio between 0 and 1.")
            return None
        if not np.isfinite(value):
            messagebox.showerror("Invalid split ratio", "Split ratio must be a finite number between 0 and 1.")
            return None
        value = float(np.clip(value, 0.0, 1.0))
        self._split_ratio_var.set(value)
        return value

    def _ap_geometry_cache_key(self, layout_hash: str) -> str:
        return f"ap_scene_{layout_hash}_vs{float(self.sinr_voxel_size):.6f}"

    def _update_ap_cache_label(self):
        if self._ap_cache_lbl is None:
            return
        if self._ap_incremental_cache is None or not self._ap_incremental_cache.has_scene_cache():
            self._ap_cache_lbl.config(text="Cache: none", fg="#0369a1")
            return
        dirty = "dirty" if self._ap_cache_dirty else "ready"
        self._ap_cache_lbl.config(
            text=(
                f"Cache: {dirty}  "
                f"coarse-TX={len(getattr(self._ap_incremental_cache, '_coarse_tx_cells', ())) }"
            ),
            fg="#0f3b82" if self._ap_cache_dirty else "#0369a1",
        )

    def _clear_ap_scene_cache(self):
        self._ap_incremental_cache = None
        self._ap_cache_dirty = False
        self._update_ap_cache_label()

    def _on_ap_cache_built(self, result, *, runtime_ms: float):
        self._ap_cache_build_running = False
        self._ap_cache_dirty = False
        self._find_tx_btn.config(state="normal")
        if self._ap_cache_btn is not None:
            self._ap_cache_btn.config(state="normal", relief="flat")
        self._status_pane.clear_spinner()
        self._update_ap_cache_label()
        self._status_lbl.config(
            text=(
                f"Scene cache {'loaded' if getattr(result, 'loaded_from_disk', False) else 'built'} "
                f"with {result.coarse_tx_count} coarse TXs."
            )
        )
        self._runtime_logger.log(
            tab="ap_placement",
            tool="build_cache",
            stage="complete",
            runtime_ms=runtime_ms,
            details=(
                f"layout_hash={result.layout_hash} coarse_tx={result.coarse_tx_count} "
                f"loaded_from_disk={getattr(result, 'loaded_from_disk', False)}"
            ),
        )

    def _on_ap_cache_error(self, msg: str, *, runtime_ms: float):
        self._ap_cache_build_running = False
        self._find_tx_btn.config(state="normal")
        if self._ap_cache_btn is not None:
            self._ap_cache_btn.config(state="normal", relief="flat")
        self._status_pane.clear_spinner()
        self._runtime_logger.log(
            tab="ap_placement",
            tool="build_cache",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=msg,
        )
        self._status_lbl.config(text="Scene cache build failed — see message")
        messagebox.showerror("Cache build failed", msg)

    def _on_ap_search_done(
        self,
        best_cell,
        tx_maps,
        summary,
        *,
        runtime_ms: float,
        candidate_count: int,
        coarse_result,
        motion_result,
        coarse_best_cell,
        refine_count: int,
    ):
        self._ap_search_running = False
        self._find_tx_btn.config(state="normal", relief="flat")
        self._status_pane.clear_spinner()
        self._update_ap_cache_label()
        self._apply_sinr_solution([best_cell], tx_maps, summary, update_tx_cells=True)
        motion_pairs = 0 if motion_result is None else int(motion_result.perturbed_pair_count)
        motion_voxels = 0 if motion_result is None else int(motion_result.changed_voxel_count)
        zone_txt = self._rx_zone_throughput_text()
        throughput_mbps = format_mbps(DEFAULT_THROUGHPUT_MODEL.calibrated_mbps(summary["throughput_db"]))
        throughput_txt = zone_txt if zone_txt else f"RX throughput {throughput_mbps}"
        self._status_lbl.config(
            text=(
                f"Best TX row={best_cell[0]}, col={best_cell[1]} "
                f"│ tested {candidate_count} candidates │ {throughput_txt}"
            )
        )
        self._runtime_logger.log(
            tab="ap_placement",
            tool="find_tx_position",
            stage="complete",
            runtime_ms=runtime_ms,
            details=(
                f"row={best_cell[0]} col={best_cell[1]} "
                f"coarse_row={coarse_best_cell[0]} coarse_col={coarse_best_cell[1]} "
                f"refine_count={refine_count} "
                f"throughput_db={float(summary['throughput_db']):.3f} "
                f"layout_hash={coarse_result.layout_hash} "
                f"coarse_tx={coarse_result.coarse_tx_count} "
                f"changed_voxels={motion_voxels} "
                f"perturbed_pairs={motion_pairs} "
                f"offending_txs={0 if motion_result is None else motion_result.offending_tx_count}"
            ),
        )
    def _on_ap_search_error(self, msg: str, *, runtime_ms: float):
        self._ap_search_running = False
        self._find_tx_btn.config(state="normal", relief="flat")
        self._status_pane.clear_spinner()
        self._status_lbl.config(text="AP placement search failed — see message")
        self._runtime_logger.log(
            tab="ap_placement",
            tool="find_tx_position",
            stage="error",
            runtime_ms=runtime_ms,
            status="error",
            details=msg,
        )
        messagebox.showerror("AP placement failed", msg)

    def _mark_layout_dirty(self):
        super()._mark_layout_dirty()
        self._ap_cache_dirty = self._ap_incremental_cache is not None and self._ap_incremental_cache.has_scene_cache()
        self._update_ap_cache_label()
        self._status_lbl.config(text="Layout changed. Paint RX if needed, then find a new TX position.")

    def _clear_rx(self):
        super()._clear_rx()
        self._status_lbl.config(text="RX zone cleared. Paint a new RX zone, then find the TX position again.")

    def load_label_map(self, label_map, tensor_path=None):
        self._clear_ap_scene_cache()
        if self._map_resize_after is not None:
            try:
                self.after_cancel(self._map_resize_after)
            except Exception:
                pass
            self._map_resize_after = None
        self._map_maximized = False
        self._canvas_cell_override = None
        if self._map_max_btn is not None:
            self._map_max_btn.config(text="Maximize")
        super().load_label_map(label_map, tensor_path=tensor_path)
        self._status_lbl.config(text="Load a tensor-backed map, build or load the coarse disk cache, paint the RX zone, then find the best wall-side TX.")
