import threading
import tkinter as tk

from ..config import BG, PANEL_BG
from ..autorun.engine import AutoRunEngine


class AutoRunTab(tk.Frame):

    def __init__(self, parent):
        super().__init__(parent, bg=BG)

        self.engine = None
        self.thread = None

        self.label_map = None
        self.tensor = None

        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", pady=6)

        tk.Label(top, text="AUTORUN BASELINE", bg=BG, fg="#0f766e",
                 font=("Courier New", 13, "bold")).pack(side="left", padx=10)

        self.runs_var = tk.IntVar(value=1)
        self.k_var = tk.IntVar(value=5)

        tk.Label(top, text="Runs:", bg=BG, fg="#475569").pack(side="left")
        tk.Entry(top, textvariable=self.runs_var, width=5).pack(side="left")

        tk.Label(top, text="K:", bg=BG, fg="#475569").pack(side="left")
        tk.Entry(top, textvariable=self.k_var, width=5).pack(side="left")

        tk.Button(top, text="START", command=self._start,
                  bg="#e2e8f0", fg="#0f766e").pack(side="left", padx=5)

        tk.Button(top, text="STOP", command=self._stop,
                  bg="#fee2e2", fg="#ff5555").pack(side="left", padx=5)

        self.log_box = tk.Text(self, height=25, bg="#ffffff", fg="#047857")
        self.log_box.pack(fill="both", expand=True, padx=10, pady=10)

    def set_data(self, label_map, tensor):
        self.label_map = label_map
        self.tensor = tensor

    def _log(self, msg):
        self.after(0, lambda: self._append(msg))

    def _append(self, msg):
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")

    def _start(self):
        if self.label_map is None or self.tensor is None:
            self._append("Load map + tensor first (via simulator).")
            return

        self.engine = AutoRunEngine(
            self.label_map,
            self.tensor,
            ui_callback=self._log
        )

        self.thread = threading.Thread(
            target=self.engine.run,
            args=(self.runs_var.get(), self.k_var.get()),
            daemon=True
        )
        self.thread.start()

    def _stop(self):
        if self.engine:
            self.engine.stop()
            self._append("Stopping...")