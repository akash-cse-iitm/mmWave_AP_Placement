"""Standalone coverage/REM explorer for manual TX baseline evaluation.

Run:
    python find_coverage.py
    python find_coverage.py voxel_tensor.npy

This keeps the existing simulator workflow, but focuses it on coverage
comparison: manually place TX markers, paint RX zones, and press REM to compute
the radio environment map and per-zone throughput.
"""

from __future__ import annotations

import os
import sys
import tkinter as tk
from tkinter import messagebox

import numpy as np

from lib.config import BG, HAS_PIL
from lib.config import VoxelSINRMapper
from lib.data import Projection2D, ZoneManager
from lib.sinr_metrics import normalize_sinr_tensor, summarize_sinr_tensor
from lib.tabs import SimulatorTab
from lib.ui import VoxelMapCanvas
from lib.utils import obj_color


class CoverageTab(SimulatorTab):
    """Manual TX/RX coverage tab for baseline REM experiments."""

    @staticmethod
    def _coverage_cluster_color(oid: int) -> str:
        """Use the same per-cluster palette as the main app."""
        return obj_color(int(oid))

    def _build_sim_page(self):
        super()._build_sim_page()
        self._configure_coverage_ui()

    def _configure_coverage_ui(self):
        self._sub_nb.tab(self._sim_page, text="  REM COVERAGE  ")
        self._sub_nb.tab(self._qs_page, text="  LOCKED OBJECTS  ")

        toolbar = self._sim_page.winfo_children()[0]
        for child in toolbar.winfo_children():
            if isinstance(child, tk.Label) and child.cget("text") == "SIMULATOR":
                child.destroy()
                break

        bkw = dict(
            font=("Courier New", 10, "bold"),
            relief="flat",
            padx=11,
            pady=5,
            cursor="hand2",
            activebackground="#dbeafe",
        )
        tk.Button(
            toolbar,
            text="TX Center",
            command=self._place_center_tx,
            bg="#e2e8f0",
            fg="#0f3b82",
            activeforeground="#0f3b82",
            **bkw,
        ).pack(side="left", padx=3)
        tk.Button(
            toolbar,
            text="TX Corners",
            command=self._place_corner_txs,
            bg="#e2e8f0",
            fg="#0f3b82",
            activeforeground="#0f3b82",
            **bkw,
        ).pack(side="left", padx=3)

        if getattr(self._status_pane, "_calc_btn", None) is not None:
            self._status_pane._calc_btn.config(
                text="REM",
                fg="#0369a1",
                activeforeground="#0369a1",
            )
        self._status_lbl.config(
            text=(
                "Load a tensor-backed map, add TX manually or choose a baseline, "
                "paint RX zones, then press REM."
            )
        )

    def _load_map_dialog(self):
        from tkinter import filedialog

        p = filedialog.askopenfilename(
            title="Load map, tensor, or clustered CSV",
            filetypes=[
                ("Supported map files", "*.npy *.csv"),
                ("NumPy", "*.npy"),
                ("CSV", "*.csv"),
            ],
        )
        if p:
            self.load_map_file(p)

    def load_map_file(self, path: str):
        """Load a 3D voxel tensor, 2D label map, or cluster CSV."""
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                proj = Projection2D().load_csv(path)
                self.load_label_map(proj.get())
                self._status_lbl.config(
                    text=(
                        f"Loaded CSV map {os.path.basename(path)}. "
                        "Load a 3D voxel tensor for REM computation."
                    )
                )
                return

            arr = np.load(path)
            if arr.ndim == 3:
                proj = Projection2D().load_tensor(path).project()
                self.load_label_map(proj.get(), tensor_path=path)
                self._status_lbl.config(
                    text=(
                        f"Loaded tensor-backed map {os.path.basename(path)}. "
                        "Add TX, paint RX zones, then press REM."
                    )
                )
                return

            if arr.ndim == 2:
                self.load_label_map(arr.astype(np.int32))
                self._status_lbl.config(
                    text=(
                        f"Loaded 2D map {os.path.basename(path)}. "
                        "Load a 3D voxel tensor for REM computation."
                    )
                )
                return

            raise ValueError(f"Expected a 2D label map or 3D voxel tensor, got shape {arr.shape}.")
        except Exception as exc:
            messagebox.showerror("Load map failed", str(exc))

    def _rebuild_canvas(self):
        super()._rebuild_canvas()
        if self._mc is not None:
            self._mc._object_color_fn = self._coverage_cluster_color

    def _resize_main_canvas_preserving_state(self, cell: int):
        if self._canvas_host is None or self.label_map is None:
            return
        for widget in self._canvas_host.winfo_children():
            widget.destroy()
        rows, cols = self.label_map.shape
        self._mc = VoxelMapCanvas(
            self._canvas_host,
            rows,
            cols,
            int(cell),
            object_color_fn=self._coverage_cluster_color,
        )
        self._mc.pack(fill="both", expand=True)
        self._bind_main_canvas_events()
        self._tx_canvas_ids = []
        self._rx_canvas_ids = []
        self._qs_hatch_ids = []
        self._impact_hatch_ids = []
        self._impact_trace_ids = []
        self._render()

    def _rx_look_at_position(self, fallback_z: float) -> list[float] | None:
        """Return world coordinates for the centroid of the painted RX cells."""
        if not self._rx_zone:
            return None
        rows = [row for row, _ in self._rx_zone]
        cols = [col for _, col in self._rx_zone]
        row = float(sum(rows) / len(rows))
        col = float(sum(cols) / len(cols))
        return [
            float((col + 0.5) * self.sinr_voxel_size),
            float((row + 0.5) * self.sinr_voxel_size),
            float(fallback_z),
        ]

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
        """Compute REM while steering each mmWave TX toward the painted RX zone."""
        tmp_path = self._ensure_current_tensor_path()
        tx_height = (
            float(fixed_h)
            if fixed_h is not None
            else float(self.sinr_tx_pos[2] if self.sinr_tx_pos else 0.1)
        )
        look_at = self._rx_look_at_position(tx_height)
        look_at_positions = [look_at for _ in tx_cells_arg] if look_at is not None else None
        mapper = VoxelSINRMapper(
            voxel_file=tmp_path,
            frequency=self.sinr_frequency,
            voxel_size=self.sinr_voxel_size,
            tx_cells=tx_cells_arg,
            tx_look_at_positions=look_at_positions,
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
        tx_maps = [
            np.array(sinr_tensor[idx], dtype=np.float32, copy=True)
            for idx in range(len(tx_cells_arg))
        ]
        return tx_maps, summary

    def _run_sinr_async(self):
        if not self._tx_cells:
            messagebox.showinfo("No TX", "Place a TX manually or choose TX Center / TX Corners first.")
            self._status_pane.clear_spinner()
            return
        if not self._rx_zone:
            messagebox.showinfo("No RX zone", "Paint at least one RX zone before generating REM.")
            self._status_pane.clear_spinner()
            return
        super()._run_sinr_async()

    def _current_free_cells(self) -> np.ndarray:
        if self.obj_mgr is None:
            return np.empty((0, 2), dtype=np.int32)
        occupied = np.asarray(self.obj_mgr.build_current_map() > 0, dtype=bool)
        return np.argwhere(~occupied).astype(np.int32)

    def _nearest_free_cell(self, row: int, col: int) -> tuple[int, int] | None:
        free_cells = self._current_free_cells()
        if free_cells.size == 0:
            return None
        dr = free_cells[:, 0] - int(row)
        dc = free_cells[:, 1] - int(col)
        idx = int(np.argmin(dr * dr + dc * dc))
        r, c = free_cells[idx]
        return int(r), int(c)

    def _replace_tx_cells(self, cells: list[tuple[int, int]], status: str):
        if self.obj_mgr is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        unique_cells: list[tuple[int, int]] = []
        seen = set()
        for cell in cells:
            if cell is not None and cell not in seen:
                seen.add(cell)
                unique_cells.append(cell)
        if not unique_cells:
            messagebox.showwarning("No free TX cell", "No free cells were available for this baseline.")
            return
        self._clear_tx()
        for row, col in unique_cells:
            self._add_tx(row, col)
        self._current_tx_view = 0
        self._render()
        self._status_lbl.config(text=status)

    def _place_center_tx(self):
        if self.label_map is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        rows, cols = self.label_map.shape
        cell = self._nearest_free_cell(rows // 2, cols // 2)
        self._replace_tx_cells(
            [cell],
            "Placed center baseline TX. Paint RX zones, then press REM.",
        )

    def _place_corner_txs(self):
        if self.label_map is None:
            messagebox.showinfo("No map", "Load a map first.")
            return
        rows, cols = self.label_map.shape
        targets = [
            (0, 0),
            (0, cols - 1),
            (rows - 1, 0),
            (rows - 1, cols - 1),
        ]
        cells = [self._nearest_free_cell(r, c) for r, c in targets]
        self._replace_tx_cells(
            cells,
            "Placed corner baseline TXs. Use PREV/NEXT to inspect each REM, or aggregate views.",
        )


class CoverageApp(tk.Tk):
    """Top-level app for standalone coverage experiments."""

    def __init__(self, initial_map: str | None = None):
        super().__init__()
        self.title("REM Coverage Baselines")
        self.configure(bg=BG)
        self.resizable(True, True)

        if not HAS_PIL:
            messagebox.showwarning("Pillow required", "Install Pillow:\n\n    pip install Pillow")

        self._zone_mgr = ZoneManager(rows=1, cols=1)
        self.coverage_tab = CoverageTab(self, self._zone_mgr)
        self.coverage_tab.pack(fill="both", expand=True, padx=4, pady=4)

        if initial_map:
            self.after(100, lambda: self.coverage_tab.load_map_file(initial_map))


def cli(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    initial_map = args[0] if args else None
    CoverageApp(initial_map=initial_map).mainloop()


if __name__ == "__main__":
    cli()
