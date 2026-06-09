"""Application entrypoint and CLI helpers for AP placement."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import messagebox

from .config import BG, HAS_PIL
from .data import Projection2D, ZoneManager


class VoxelMotionApp(tk.Tk):
    """Top-level Tk application for AP placement."""

    def __init__(self):
        from .tabs import APPlacementTab

        super().__init__()
        self.user_name = "default_user"
        self.title("AP Placement")
        self.configure(bg=BG)
        self.resizable(True, True)

        if not HAS_PIL:
            messagebox.showwarning("Pillow required", "Install Pillow:\n\n    pip install Pillow")

        self._zone_mgr = ZoneManager(rows=1, cols=1)
        self.ap_tab = APPlacementTab(self, self._zone_mgr)
        self.ap_tab.pack(fill="both", expand=True, padx=4, pady=4)


def cli(argv=None):
    """Run the GUI by default, or provide map-projection CLI helpers."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        VoxelMotionApp().mainloop()
        return
    if args[0] == "--project":
        tp = args[1] if len(args) > 1 else "voxel_tensor.npy"
        op = args[2] if len(args) > 2 else "label_map_2d.npy"
        Projection2D().load_tensor(tp).project().save(op)
    elif args[0] == "--project-csv":
        cp = args[1] if len(args) > 1 else "voxel_clusters.csv"
        op = args[2] if len(args) > 2 else "label_map_2d.npy"
        Projection2D().load_csv(cp).save(op)
    else:
        print(__doc__)
