"""Shared runtime logging helpers for GUI tools and search stages."""

from __future__ import annotations

import csv
import os
import threading
import time
from contextlib import contextmanager


class RuntimeLogger:
    """Append timing events into a session-local timing CSV file."""

    _FIELDS = [
        "timestamp",
        "tab",
        "tool",
        "stage",
        "status",
        "runtime_ms",
        "details",
    ]

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._FIELDS)
                writer.writeheader()

    def log(
        self,
        *,
        tab: str,
        tool: str,
        stage: str,
        runtime_ms: float,
        status: str = "ok",
        details: str = "",
    ):
        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tab": tab,
            "tool": tool,
            "stage": stage,
            "status": status,
            "runtime_ms": f"{runtime_ms:.3f}",
            "details": details,
        }
        with self._lock:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._FIELDS)
                writer.writerow(row)

    @contextmanager
    def timed(self, *, tab: str, tool: str, stage: str, details: str = ""):
        start = time.perf_counter()
        status = "ok"
        extra = details
        try:
            yield
        except Exception as exc:
            status = "error"
            extra = f"{details} | {exc}" if details else str(exc)
            raise
        finally:
            self.log(
                tab=tab,
                tool=tool,
                stage=stage,
                status=status,
                runtime_ms=(time.perf_counter() - start) * 1000.0,
                details=extra,
            )


class NoopRuntimeLogger:
    """Fallback logger used when no app-level runtime logger is available."""

    def log(self, **kwargs):
        return None

    @contextmanager
    def timed(self, **kwargs):
        yield


def get_runtime_logger(obj) -> RuntimeLogger | NoopRuntimeLogger:
    """Return the top-level runtime logger when available."""
    if obj is None:
        return NoopRuntimeLogger()
    logger = getattr(obj, "runtime_logger", None)
    if logger is not None:
        return logger
    top = None
    if hasattr(obj, "winfo_toplevel"):
        try:
            top = obj.winfo_toplevel()
        except Exception:
            top = None
    if top is not None:
        logger = getattr(top, "runtime_logger", None)
        if logger is not None:
            return logger
    return NoopRuntimeLogger()
