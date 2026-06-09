"""Shared RX-zone-aware SINR summaries for UI previews, exports, and search."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def normalize_sinr_tensor(sinr_tensor) -> np.ndarray:
    """Return SINR data as a float32 tensor with shape [num_tx, H, W]."""
    if hasattr(sinr_tensor, "numpy"):
        sinr_tensor = sinr_tensor.numpy()
    arr = np.array(sinr_tensor, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected SINR tensor with 2 or 3 dims, got shape {arr.shape}.")
    return arr


def rx_zone_indices(
    rx_zone: Iterable[tuple[int, int]] | None,
    grid_shape: tuple[int, int],
    sinr_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map painted RX cells from the layout grid onto the SINR grid."""
    rows, cols = (int(grid_shape[0]), int(grid_shape[1]))
    sm_rows, sm_cols = (int(sinr_shape[0]), int(sinr_shape[1]))
    empty_idx = np.empty((0,), dtype=np.int32)
    empty_mask = np.zeros((sm_rows, sm_cols), dtype=bool)
    if not rx_zone or rows <= 0 or cols <= 0 or sm_rows <= 0 or sm_cols <= 0:
        return empty_idx, empty_idx, empty_mask

    rx_cells = [
        (int(r), int(c))
        for (r, c) in rx_zone
        if 0 <= int(r) < rows and 0 <= int(c) < cols
    ]
    if not rx_cells:
        return empty_idx, empty_idx, empty_mask

    rr_arr = np.array(
        [int(r * sm_rows / max(rows, 1)) for (r, _) in rx_cells],
        dtype=np.int32,
    )
    rc_arr = np.array(
        [int(c * sm_cols / max(cols, 1)) for (_, c) in rx_cells],
        dtype=np.int32,
    )
    rr_arr = np.clip(rr_arr, 0, sm_rows - 1)
    rc_arr = np.clip(rc_arr, 0, sm_cols - 1)

    rx_mask = np.zeros((sm_rows, sm_cols), dtype=bool)
    rx_mask[rr_arr, rc_arr] = True
    return rr_arr, rc_arr, rx_mask


def mask_map_to_rx_positions(
    sinr_map: np.ndarray,
    rx_mask: np.ndarray,
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Hide cells outside the RX zone without changing the values inside it."""
    arr = np.array(sinr_map, dtype=np.float32, copy=True)
    if rx_mask.shape != arr.shape or not np.any(rx_mask):
        return arr
    arr[~rx_mask] = fill_value
    return arr


def summarize_sinr_tensor(
    sinr_tensor,
    grid_shape: tuple[int, int],
    rx_zone: Iterable[tuple[int, int]] | None = None,
    *,
    mask_aggregate_maps_to_rx: bool = True,
) -> dict:
    """Compute RX-zone-aware SINR summaries from a mapper tensor."""
    tensor = normalize_sinr_tensor(sinr_tensor)
    _, sm_rows, sm_cols = tensor.shape
    rr_arr, rc_arr, rx_mask = rx_zone_indices(rx_zone, grid_shape, (sm_rows, sm_cols))
    use_rx_zone = bool(rx_mask.any())

    tx_median_db: list[float] = []
    tx_max_db: list[float] = []
    for idx in range(tensor.shape[0]):
        sinr_map = tensor[idx]
        sample_vals = sinr_map[rr_arr, rc_arr] if use_rx_zone else sinr_map.reshape(-1)
        sample_vals = np.asarray(sample_vals, dtype=np.float32).reshape(-1)
        sample_vals = sample_vals[np.isfinite(sample_vals) & (sample_vals > 0)]
        if sample_vals.size:
            tx_median_db.append(float(10.0 * np.log10(float(np.median(sample_vals)))))
            tx_max_db.append(float(10.0 * np.log10(float(np.max(sample_vals)))))
        else:
            tx_median_db.append(0.0)
            tx_max_db.append(0.0)

    throughput_db = float(np.median(tx_median_db)) if tx_median_db else 0.0
    max_throughput_db = float(np.max(tx_max_db)) if tx_max_db else 0.0

    agg_median_linear = np.median(tensor, axis=0).astype(np.float32, copy=False)
    agg_max_linear = np.max(tensor, axis=0).astype(np.float32, copy=False)
    sinr_db_stack = 10.0 * np.log10(np.maximum(tensor, 1e-12))
    agg_std_db = np.std(sinr_db_stack, axis=0).astype(np.float32, copy=False)

    valid_mask = np.all(np.isfinite(tensor) & (tensor > 0), axis=0)
    if use_rx_zone:
        valid_mask &= rx_mask
        if mask_aggregate_maps_to_rx:
            agg_median_linear = mask_map_to_rx_positions(agg_median_linear, rx_mask)
            agg_max_linear = mask_map_to_rx_positions(agg_max_linear, rx_mask)
            agg_std_db = mask_map_to_rx_positions(agg_std_db, rx_mask)

    agg_std_mean_db = float(agg_std_db[valid_mask].mean()) if np.any(valid_mask) else 0.0
    return {
        "tx_median_db": tx_median_db,
        "tx_max_db": tx_max_db,
        "throughput_db": throughput_db,
        "max_throughput_db": max_throughput_db,
        "agg_median_linear": np.array(agg_median_linear, dtype=np.float32, copy=True),
        "agg_max_linear": np.array(agg_max_linear, dtype=np.float32, copy=True),
        "agg_std_db": np.array(agg_std_db, dtype=np.float32, copy=True),
        "agg_std_mean_db": agg_std_mean_db,
    }
