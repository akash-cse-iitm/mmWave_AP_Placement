"""Shared export helpers for evaluation sessions, attempts, and recommendations."""

from __future__ import annotations

import csv
import os
from typing import Iterable

import numpy as np

from .config import EMPTY_COLOR, HAS_PIL, Image
from .rendering import sinr_to_rgb_array
from .utils import cluster_centroid, hex_to_rgb


_MODE_TO_SESSION_TYPE = {
    "simulation": "simulation",
    "blackbox": "blackbox",
    "morpheus_no_learn": "morpheus_no_learn",
    "morpheus_full": "morpheus_learn",
}


def session_type_for_mode(mode: str) -> str:
    """Map internal mode strings to user-facing session folder prefixes."""
    value = str(mode or "").strip().lower().replace(" ", "_")
    return _MODE_TO_SESSION_TYPE.get(value, value or "simulation")


def write_csv(path: str, fieldnames: list[str], rows: Iterable[dict]):
    """Write rows to a CSV, keeping only the requested fields."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def std_to_rgb_array(std_map: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Colorize a dB-std map without reinterpreting it as linear SINR."""
    valid = std_map[np.isfinite(std_map)]
    std_min = float(valid.min()) if valid.size else 0.0
    std_max = float(valid.max()) if valid.size and float(valid.max()) > std_min else std_min + 1.0
    norm = np.clip((std_map - std_min) / (std_max - std_min), 0.0, 1.0)
    sm_r, sm_c = norm.shape
    row_idx = (np.arange(rows) * sm_r / max(rows, 1)).astype(int).clip(0, sm_r - 1)
    col_idx = (np.arange(cols) * sm_c / max(cols, 1)).astype(int).clip(0, sm_c - 1)
    norm_rs = norm[np.ix_(row_idx, col_idx)]
    finite_mask = np.isfinite(norm_rs)
    rgb = np.full((rows, cols, 3), hex_to_rgb(EMPTY_COLOR), dtype=np.uint8)
    if not np.any(finite_mask):
        return rgb
    r_ch = np.clip(2.0 * norm_rs, 0.0, 1.0)
    g_ch = np.clip(1.0 - 2.0 * np.abs(norm_rs - 0.5), 0.0, 1.0)
    b_ch = np.clip(1.0 - 2.0 * norm_rs, 0.0, 1.0)
    colors = (np.stack([r_ch, g_ch, b_ch], axis=-1) * 255).astype(np.uint8)
    rgb[finite_mask] = colors[finite_mask]
    return rgb


def _save_png(path: str, rgb: np.ndarray):
    if not HAS_PIL or Image is None:
        return
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").save(path)


def export_sinr_bundle(base_dir: str, evaluation: dict, rows: int, cols: int):
    """Export per-TX and aggregate SINR maps as NPY and PNG files."""
    sinr_dir = os.path.join(base_dir, "SINR MAP")
    os.makedirs(sinr_dir, exist_ok=True)

    sinr_tensor = evaluation.get("sinr_linear")
    if sinr_tensor is not None:
        sinr_tensor = np.asarray(sinr_tensor, dtype=np.float32)
        if sinr_tensor.ndim == 2:
            sinr_tensor = sinr_tensor[np.newaxis, ...]
        for idx in range(sinr_tensor.shape[0]):
            sinr_map = np.asarray(sinr_tensor[idx], dtype=np.float32)
            stem = f"tx_{idx + 1:02d}"
            np.save(os.path.join(sinr_dir, f"{stem}.npy"), sinr_map)
            _save_png(os.path.join(sinr_dir, f"{stem}.png"), sinr_to_rgb_array(sinr_map, rows, cols))

    agg_median = evaluation.get("agg_median_linear")
    if agg_median is not None:
        agg_median = np.asarray(agg_median, dtype=np.float32)
        np.save(os.path.join(sinr_dir, "median.npy"), agg_median)
        _save_png(os.path.join(sinr_dir, "median.png"), sinr_to_rgb_array(agg_median, rows, cols))

    agg_max = evaluation.get("agg_max_linear")
    if agg_max is not None:
        agg_max = np.asarray(agg_max, dtype=np.float32)
        np.save(os.path.join(sinr_dir, "max.npy"), agg_max)
        _save_png(os.path.join(sinr_dir, "max.png"), sinr_to_rgb_array(agg_max, rows, cols))

    agg_std = evaluation.get("agg_std_db")
    if agg_std is not None:
        agg_std = np.asarray(agg_std, dtype=np.float32)
        np.save(os.path.join(sinr_dir, "std.npy"), agg_std)
        _save_png(os.path.join(sinr_dir, "std.png"), std_to_rgb_array(agg_std, rows, cols))


def build_churn_rows(obj_mgr) -> list[dict]:
    """Return per-cluster churn rows from the session-start layout."""
    churn = obj_mgr.per_cluster_churn() if obj_mgr is not None else {}
    return [
        {
            "CLUSTER ID": int(oid),
            "CHURN FROM SESSION START": f"{float(churn.get(oid, 0.0)):.6f}",
        }
        for oid in sorted(churn)
    ]


def build_location_affinity_rows(obj_mgr, zone_mgr) -> list[dict]:
    """Count how much of each object's footprint lies in friend/enemy space."""
    rows: list[dict] = []
    if obj_mgr is None:
        return rows
    for oid in obj_mgr.oids:
        cells = list(obj_mgr.cells_at(oid))
        total = len(cells)
        friend = 0
        enemy = 0
        zm = zone_mgr.get_map(oid) if zone_mgr is not None else None
        if zm is not None:
            for r, c in cells:
                if not (0 <= r < zm.shape[0] and 0 <= c < zm.shape[1]):
                    continue
                val = int(zm[r, c])
                if val == 1:
                    friend += 1
                elif val == -1:
                    enemy += 1
        rows.append(
            {
                "CLUSTER ID": int(oid),
                "TOTAL VOXELS": int(total),
                "TOTAL VOXELS IN FRIEND ZONE": int(friend),
                "TOTAL VOXELS IN ENEMY ZONE": int(enemy),
                "TOTAL VOXELS IN NEUTRAL ZONE": int(max(total - friend - enemy, 0)),
            }
        )
    return rows


def compute_zone_displacement(obj_mgr, zone_mgr) -> float:
    """Sum centroid-to-friend-zone distances across all clusters."""
    if obj_mgr is None or zone_mgr is None:
        return 0.0

    total = 0.0
    for oid in obj_mgr.oids:
        zm = zone_mgr.get_map(oid)
        if zm is None:
            continue

        friend_pixels = np.argwhere(np.asarray(zm) == 1)
        if friend_pixels.size == 0:
            continue

        cells = list(obj_mgr.cells_at(oid))
        if not cells:
            continue

        centroid = np.asarray(cluster_centroid(cells), dtype=np.float32)
        friend_pixels = friend_pixels.astype(np.float32, copy=False)
        deltas = friend_pixels - centroid
        min_dist_sq = float(np.min(np.sum(deltas * deltas, axis=1)))
        total += float(np.sqrt(min_dist_sq))

    return total


def relation_matrix_rows(rel_mgr) -> tuple[list[int], list[list[int]]]:
    """Build a dense relation matrix suitable for CSV export."""
    if rel_mgr is None:
        return [], []
    oids = [int(oid) for oid in rel_mgr.oids]
    rows = []
    for oid_a in oids:
        rows.append([int(rel_mgr.get_relation(oid_a, oid_b)) if oid_a != oid_b else 0 for oid_b in oids])
    return oids, rows


def write_relation_matrix_csv(path: str, rel_mgr):
    """Write the final object-to-object relation matrix."""
    oids, matrix_rows = relation_matrix_rows(rel_mgr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["CLUSTER ID"] + [str(oid) for oid in oids])
        for oid, row in zip(oids, matrix_rows):
            writer.writerow([oid] + row)


def append_session_stats(path: str, row: dict):
    """Append one row to the session-stats CSV, creating it when needed."""
    fieldnames = [
        "ATTEMPT NUMBER",
        "CHURN SCORE",
        "OBJECT ZONE SCORE",
        "OBJECT RELATIONSHIP SCORE",
        "THROUGHPUT",
        "CHURN RAW",
        "MAX THROUGHPUT",
        "FINAL SCORE",
        "displacement",
        "ATTEMPT FOLDER",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    normalized_row = {name: row.get(name, "") for name in fieldnames}
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(normalized_row)
        return

    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        existing_fieldnames = list(reader.fieldnames or [])
        existing_rows = list(reader)

    if existing_fieldnames == fieldnames:
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writerow(normalized_row)
        return

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for existing in existing_rows:
            writer.writerow({name: existing.get(name, "") for name in fieldnames})
        writer.writerow(normalized_row)
