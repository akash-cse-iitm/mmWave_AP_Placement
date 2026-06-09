"""Low-level geometry and color helpers used across the simulator."""

from __future__ import annotations

import math

from .config import HP_ALPHA, HP_BETA, HP_EPS, MAX_CANVAS_H, MAX_CANVAS_W, PALETTE


def obj_color(oid: int) -> str:
    """Return a stable display color for a cluster id."""
    return PALETTE[(oid - 1) % len(PALETTE)]


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    """Convert a hex color like '#ffffff' into an RGB tuple."""
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def auto_cell(rows: int, cols: int) -> int:
    """Choose a grid cell size that keeps the map readable on screen."""
    cs = min(MAX_CANVAS_W // max(cols, 1), MAX_CANVAS_H // max(rows, 1))
    return max(2, min(cs, 24))


def cluster_centroid(cells) -> tuple[float, float]:
    """Return the centroid of a cluster represented as (row, col) cells."""
    if not cells:
        return (0.0, 0.0)
    lst = list(cells)
    return (sum(r for r, _ in lst) / len(lst), sum(c for _, c in lst) / len(lst))


def euclidean_dist(c1: tuple[float, float], c2: tuple[float, float]) -> float:
    """Return the Euclidean distance between two 2D points."""
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)


def pairwise_directed_cost(oid_a, oid_b, cents, rel_mgr):
    """Compute the directed intent cost between two clusters."""
    rel = rel_mgr.get_relation(oid_a, oid_b)
    if rel == 0:
        return 0.0, "neutral"
    d = euclidean_dist(cents[oid_a], cents[oid_b])
    if rel == 1:
        return HP_ALPHA * d, "friend"
    return HP_BETA / (d + HP_EPS), "enemy"
