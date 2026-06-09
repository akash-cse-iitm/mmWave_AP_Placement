"""Central scoring functions for throughput, churn, intent, and zone affinity."""

from __future__ import annotations

import math

import numpy as np

from .config import HP_ALPHA, HP_BETA, HP_CHURN_REF, HP_EPS, HP_K_SIGMOID, HP_K_ZONE, HP_T_MAX_DB, HP_T_MIN_DB, HP_W_CHURN, HP_W_INTENT, HP_W_THROUGHPUT, HP_W_ZONE
from .utils import cluster_centroid, euclidean_dist


def _sigmoid(x: float) -> float:
    x = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def score_throughput_norm(t_median_db: float) -> float:
    """Normalize throughput from dB space into the 0..1 score range."""
    span = HP_T_MAX_DB - HP_T_MIN_DB
    return float(np.clip((t_median_db - HP_T_MIN_DB) / span, 0.0, 1.0))


def score_churn_norm(obj_mgr, rows: int, cols: int) -> float:
    """Normalize total movement churn relative to the full grid travel budget."""
    diag = math.sqrt(rows ** 2 + cols ** 2)
    if diag == 0 or not obj_mgr.oids:
        return 0.0
    total_churn = obj_mgr.compute_displacement_cost()
    travel_budget = len(obj_mgr.oids) * HP_CHURN_REF * diag + HP_EPS
    return min(total_churn / travel_budget, 1.0)


def _normalized_intent_cost(obj_mgr, rel_mgr) -> float:
    if obj_mgr is None or rel_mgr is None:
        return 0.0
    oids = obj_mgr.oids
    n = len(oids)
    if n < 2:
        return 0.0
    m = n * (n - 1) // 2
    cents = {o: cluster_centroid(obj_mgr.cells_at(o)) for o in oids}
    total = 0.0
    for i, oid_i in enumerate(oids):
        for oid_j in oids[i + 1:]:
            d = euclidean_dist(cents[oid_i], cents[oid_j])
            rel_ij = rel_mgr.get_relation(oid_i, oid_j)
            rel_ji = rel_mgr.get_relation(oid_j, oid_i)
            f = 1 if (rel_ij == 1 or rel_ji == 1) else 0
            e = 1 if (rel_ij == -1 or rel_ji == -1) else 0
            total += HP_ALPHA * f * d - (HP_ALPHA * e * d)
    return total / m


def score_intent_norm(obj_mgr, rel_mgr, running_max: float = 1.0) -> float:
    """Normalize the pairwise intent cost using the running observed maximum."""
    c = _normalized_intent_cost(obj_mgr, rel_mgr)
    return min(c / max(running_max, HP_EPS), 1.0)


def score_zone_norm(obj_mgr, zone_mgr) -> float:
    """Score how often cluster centroids land in friend or danger zones."""
    if obj_mgr is None or not obj_mgr.oids:
        return 0.0
    n = len(obj_mgr.oids)
    total = 0.0
    for oid in obj_mgr.oids:
        zm = zone_mgr.get_map(oid)
        if zm is None:
            continue
        rows, cols = zm.shape
        cr, cc = cluster_centroid(obj_mgr.cells_at(oid))
        r = max(0, min(rows - 1, int(round(cr))))
        c = max(0, min(cols - 1, int(round(cc))))
        z = int(zm[r, c])
        if z == 1:
            total += HP_K_ZONE
        elif z == -1:
            total -= HP_K_ZONE
    return total / (n * HP_K_ZONE + HP_EPS)


def compute_final_score(t_median_db: float, obj_mgr, rel_mgr, rows: int, cols: int, zone_mgr=None, running_max_intent: float = 1.0) -> dict:
    """Return the full score breakdown used by the status pane and exports."""
    t_n = score_throughput_norm(t_median_db)
    ch_n = score_churn_norm(obj_mgr, rows, cols)
    c_n = score_intent_norm(obj_mgr, rel_mgr, running_max_intent)
    z_n = score_zone_norm(obj_mgr, zone_mgr)
    val = HP_W_THROUGHPUT * t_n - HP_W_CHURN * ch_n - HP_W_INTENT * c_n + HP_W_ZONE * z_n
    score = 100.0 * _sigmoid(HP_K_SIGMOID * val)
    return {
        "T_norm": t_n,
        "Churn_norm": ch_n,
        "C_norm": c_n,
        "Zone_norm": z_n,
        "val": val,
        "score": score,
        "churn_raw": obj_mgr.compute_displacement_cost() if obj_mgr else 0.0,
        "intent_raw": _normalized_intent_cost(obj_mgr, rel_mgr),
    }
