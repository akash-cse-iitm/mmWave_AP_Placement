"""Scene-wide coarse TX/coarse RX SINR cache for single-AP placement."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
import threading

import numpy as np

from impactful_object_finder import impactful_object_finder
from voxelmap_to_sinr import VoxelSINRMapper


_EPS = 1e-12
_AP_CACHE_VERSION = 2
_AP_CACHE_RADIO_METRIC = "snr"
_CACHE_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ap_cache_store")


def tensor_layout_hash(voxel_tensor: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(voxel_tensor))
    return hashlib.sha1(memoryview(arr.view(np.uint8))).hexdigest()[:16]


def _coarse_scale(coarse_grid_size_m: float, voxel_size: float) -> int:
    return max(1, int(round(float(coarse_grid_size_m) / max(float(voxel_size), _EPS))))


def _normalize_pair_mapping(raw: dict | None, *, caster) -> dict[tuple[int, int], object]:
    out: dict[tuple[int, int], object] = {}
    for pair_key, value in (raw or {}).items():
        norm_key = (int(pair_key[0]), int(pair_key[1]))
        out[norm_key] = caster(value)
    return out


def _normalize_pair_inputs(raw: dict | None) -> dict[tuple[int, int], dict[str, tuple[int, int]]]:
    out: dict[tuple[int, int], dict[str, tuple[int, int]]] = {}
    for pair_key, info in (raw or {}).items():
        norm_key = (int(pair_key[0]), int(pair_key[1]))
        out[norm_key] = {
            "tx_cell": tuple(int(v) for v in info.get("tx_cell", (0, 0))),
            "rx_cell": tuple(int(v) for v in info.get("rx_cell", (0, 0))),
        }
    return out


def build_scene_pseudo_receivers(
    occupied_mask: np.ndarray,
    coarse_grid_size_m: float,
    voxel_size: float,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]:
    rows, cols = occupied_mask.shape
    scale = _coarse_scale(coarse_grid_size_m, voxel_size)
    pseudo_rx_cells: list[tuple[int, int]] = []
    bucket_to_rep: dict[tuple[int, int], tuple[int, int]] = {}

    for row in range(rows):
        for col in range(cols):
            if bool(occupied_mask[row, col]):
                continue
            bucket = (int(row // scale), int(col // scale))
            if bucket not in bucket_to_rep:
                rep = (int(row), int(col))
                bucket_to_rep[bucket] = rep
                pseudo_rx_cells.append(rep)
    return pseudo_rx_cells, bucket_to_rep


def build_coarse_tx_candidates(
    candidate_cells: list[tuple[int, int]],
    coarse_grid_size_m: float,
    voxel_size: float,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]:
    scale = _coarse_scale(coarse_grid_size_m, voxel_size)
    bucket_best: dict[tuple[int, int], tuple[tuple[int, int], float]] = {}
    bucket_to_rep: dict[tuple[int, int], tuple[int, int]] = {}
    for row, col in sorted({(int(r), int(c)) for (r, c) in candidate_cells}):
        bucket = (int(row // scale), int(col // scale))
        center_r = bucket[0] * scale + 0.5 * scale
        center_c = bucket[1] * scale + 0.5 * scale
        dist = float((row - center_r) ** 2 + (col - center_c) ** 2)
        current = bucket_best.get(bucket)
        if current is None or dist < current[1]:
            bucket_best[bucket] = ((int(row), int(col)), dist)
            bucket_to_rep[bucket] = (int(row), int(col))
    coarse_cells = [cell for cell, _ in bucket_best.values()]
    coarse_cells.sort()
    return coarse_cells, bucket_to_rep


def map_rx_zone_to_pseudo_receivers(
    rx_zone: set[tuple[int, int]] | list[tuple[int, int]],
    bucket_to_rep: dict[tuple[int, int], tuple[int, int]],
    coarse_grid_size_m: float,
    voxel_size: float,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]:
    scale = _coarse_scale(coarse_grid_size_m, voxel_size)
    reps: list[tuple[int, int]] = []
    rep_to_bucket: dict[tuple[int, int], tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for row, col in sorted({(int(r), int(c)) for (r, c) in rx_zone}):
        bucket = (int(row // scale), int(col // scale))
        rep = bucket_to_rep.get(bucket)
        if rep is None or rep in seen:
            continue
        seen.add(rep)
        reps.append(rep)
        rep_to_bucket[rep] = bucket
    return reps, rep_to_bucket


def coarse_candidate_buckets(
    candidate_cells: list[tuple[int, int]],
    coarse_grid_size_m: float,
    voxel_size: float,
) -> dict[tuple[int, int], tuple[int, int]]:
    scale = _coarse_scale(coarse_grid_size_m, voxel_size)
    return {
        (int(row), int(col)): (int(row // scale), int(col // scale))
        for row, col in candidate_cells
    }


def candidate_refinement_cells(
    full_candidate_cells: list[tuple[int, int]],
    coarse_tx_cell: tuple[int, int],
    coarse_grid_size_m: float,
    voxel_size: float,
) -> list[tuple[int, int]]:
    bucket_map = coarse_candidate_buckets(full_candidate_cells, coarse_grid_size_m, voxel_size)
    coarse_bucket = bucket_map.get(tuple(map(int, coarse_tx_cell)))
    if coarse_bucket is None:
        return [tuple(map(int, coarse_tx_cell))]
    neigh = {
        (coarse_bucket[0] + dr, coarse_bucket[1] + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
    }
    refined = [cell for cell, bucket in bucket_map.items() if bucket in neigh]
    refined.sort()
    return refined or [tuple(map(int, coarse_tx_cell))]


def _connected_components(
    pseudo_rx_cells: list[tuple[int, int]],
    rep_to_bucket: dict[tuple[int, int], tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    bucket_to_rep = {bucket: rep for rep, bucket in rep_to_bucket.items()}
    visited: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    for rep in pseudo_rx_cells:
        if rep in visited:
            continue
        queue = deque([rep])
        visited.add(rep)
        component: list[tuple[int, int]] = []
        while queue:
            cur = queue.popleft()
            component.append(cur)
            br, bc = rep_to_bucket[cur]
            for nb in ((br + 1, bc), (br - 1, bc), (br, bc + 1), (br, bc - 1)):
                next_rep = bucket_to_rep.get(nb)
                if next_rep is None or next_rep in visited:
                    continue
                visited.add(next_rep)
                queue.append(next_rep)
        components.append(component)
    return components


def _weighted_quantile_db(values_linear: np.ndarray, weights: np.ndarray, q: float = 0.5) -> float:
    if values_linear.size == 0:
        return float(-120.0)
    vals = 10.0 * np.log10(np.maximum(values_linear, _EPS))
    order = np.argsort(vals)
    vals = vals[order]
    wts = np.asarray(weights[order], dtype=np.float64)
    total = float(np.sum(wts))
    if total <= 0.0:
        return float(np.median(vals))
    cutoff = float(np.clip(q, 0.0, 1.0)) * total
    idx = int(np.searchsorted(np.cumsum(wts), cutoff, side="left"))
    idx = max(0, min(idx, vals.size - 1))
    return float(vals[idx])


def _map_cell_to_sinr_index(cell: tuple[int, int], grid_shape: tuple[int, int], sinr_shape: tuple[int, int]) -> tuple[int, int]:
    rows, cols = grid_shape
    sm_rows, sm_cols = sinr_shape
    rr = int(int(cell[0]) * sm_rows / max(rows, 1))
    cc = int(int(cell[1]) * sm_cols / max(cols, 1))
    rr = max(0, min(rr, sm_rows - 1))
    cc = max(0, min(cc, sm_cols - 1))
    return rr, cc


@dataclass
class IncrementalAPSearchResult:
    ranked_candidates: list[dict]
    layout_hash: str
    pseudo_rx_count: int
    coarse_tx_count: int
    changed_voxel_count: int
    perturbed_pair_count: int
    offending_tx_count: int
    full_rebuild: bool
    loaded_from_disk: bool = False


class IncrementalAPSearchCache:
    """Scene-wide coarse TX/coarse RX SINR cache with selective motion updates."""

    def __init__(
        self,
        *,
        frequency: float,
        voxel_size: float,
        coarse_grid_size_m: float,
        fixed_height: float | None = None,
    ):
        self.frequency = float(frequency)
        self.voxel_size = float(voxel_size)
        self.coarse_grid_size_m = float(coarse_grid_size_m)
        self.fixed_height = None if fixed_height is None else float(fixed_height)

        self.layout_hash: str | None = None
        self._prev_tensor: np.ndarray | None = None
        self._grid_shape: tuple[int, int] | None = None
        self._coarse_tx_cells: tuple[tuple[int, int], ...] = ()
        self._coarse_rx_cells: tuple[tuple[int, int], ...] = ()
        self._rx_bucket_to_rep: dict[tuple[int, int], tuple[int, int]] = {}
        self._pair_voxels: dict[tuple[int, int], frozenset[tuple[int, int, int]]] = {}
        self._pair_inputs: dict[tuple[int, int], dict[str, tuple[int, int]]] = {}
        self._tx_sinr_maps: dict[int, np.ndarray] = {}
        self._sinr_shape: tuple[int, int] | None = None
        self._prev_perturbed_pairs: set[tuple[int, int]] = set()
        self._ray_cache_lock = threading.Lock()
        self._ray_refresh_thread: threading.Thread | None = None
        self._ray_refresh_generation = 0
        self._pending_ray_refresh: dict | None = None

    def has_scene_cache(self) -> bool:
        return self._prev_tensor is not None and bool(self._coarse_tx_cells) and bool(self._coarse_rx_cells) and bool(self._tx_sinr_maps)

    def _tx_batch_size(self, coarse_rx_count: int) -> int:
        coarse_rx_count = max(int(coarse_rx_count), 1)
        max_pairs_per_batch = 256
        return max(1, min(16, max_pairs_per_batch // coarse_rx_count))

    def _tx_sinr_batch_size(self, tx_count: int) -> int:
        tx_count = max(int(tx_count), 1)
        raw = os.environ.get("AP_CACHE_TX_BATCH_SIZE")
        if raw:
            if raw.strip().lower() == "all":
                return tx_count
            try:
                requested = int(raw)
            except ValueError:
                requested = min(8, tx_count)
        else:
            requested = min(8, tx_count)
        return max(1, min(tx_count, requested))

    def _ray_trace_batch_size(self, tx_count: int) -> int:
        tx_count = max(int(tx_count), 1)
        raw = os.environ.get("AP_CACHE_RAY_BATCH_SIZE")
        if raw:
            if raw.strip().lower() == "all":
                return tx_count
            try:
                requested = int(raw)
            except ValueError:
                requested = min(4, tx_count)
        else:
            requested = min(4, tx_count)
        return max(1, min(tx_count, requested))

    def _ray_trace_workers(self, batch_count: int) -> int:
        batch_count = max(int(batch_count), 1)
        raw = os.environ.get("AP_CACHE_RAY_WORKERS")
        if raw:
            try:
                requested = int(raw)
            except ValueError:
                requested = 1
        else:
            requested = min(2, batch_count)
        return max(1, min(batch_count, requested))

    @classmethod
    def _cache_dir(cls) -> str:
        os.makedirs(_CACHE_ROOT, exist_ok=True)
        return _CACHE_ROOT

    @classmethod
    def cache_key(cls, *, layout_hash: str, coarse_grid_size_m: float) -> str:
        coarse_tag = f"{float(coarse_grid_size_m):.3f}".replace(".", "p")
        return f"layout_{layout_hash}_cg_{coarse_tag}"

    @classmethod
    def cache_paths(cls, *, layout_hash: str, coarse_grid_size_m: float) -> tuple[str, str]:
        key = cls.cache_key(layout_hash=layout_hash, coarse_grid_size_m=coarse_grid_size_m)
        cache_dir = cls._cache_dir()
        return (
            os.path.join(cache_dir, f"{key}.npz"),
            os.path.join(cache_dir, f"{key}.json"),
        )

    def _serialize_json_payload(self) -> dict:
        return {
            "cache_version": _AP_CACHE_VERSION,
            "radio_metric": _AP_CACHE_RADIO_METRIC,
            "layout_hash": self.layout_hash,
            "frequency": self.frequency,
            "voxel_size": self.voxel_size,
            "coarse_grid_size_m": self.coarse_grid_size_m,
            "fixed_height": self.fixed_height,
            "grid_shape": list(self._grid_shape or (0, 0)),
            "coarse_tx_cells": [list(cell) for cell in self._coarse_tx_cells],
            "coarse_rx_cells": [list(cell) for cell in self._coarse_rx_cells],
            "rx_bucket_to_rep": [
                {"bucket": [int(bucket[0]), int(bucket[1])], "rep": [int(rep[0]), int(rep[1])]}
                for bucket, rep in sorted(self._rx_bucket_to_rep.items())
            ],
            "pair_inputs": [
                {
                    "tx_index": int(pair_key[0]),
                    "rx_index": int(pair_key[1]),
                    "tx_cell": [int(v) for v in info["tx_cell"]],
                    "rx_cell": [int(v) for v in info["rx_cell"]],
                }
                for pair_key, info in sorted(self._pair_inputs.items())
            ],
            "pair_voxels": [
                {
                    "tx_index": int(pair_key[0]),
                    "rx_index": int(pair_key[1]),
                    "voxels": [[int(v) for v in voxel] for voxel in sorted(voxels)],
                }
                for pair_key, voxels in sorted(self._pair_voxels.items())
            ],
            "prev_perturbed_pairs": [[int(pair[0]), int(pair[1])] for pair in sorted(self._prev_perturbed_pairs)],
        }

    def save_persistent(self):
        if not self.has_scene_cache():
            raise ValueError("Cannot persist an empty AP cache.")
        npz_path, json_path = self.cache_paths(
            layout_hash=self.layout_hash or "",
            coarse_grid_size_m=self.coarse_grid_size_m,
        )
        print(f"[APCache] SAVE START npz={os.path.basename(npz_path)}")
        tx_indices = sorted(self._tx_sinr_maps)
        tx_sinr_stack = np.stack([self._tx_sinr_maps[idx] for idx in tx_indices], axis=0).astype(np.float32, copy=False)
        np.savez_compressed(
            npz_path,
            prev_tensor=np.asarray(self._prev_tensor, dtype=np.int32),
            tx_indices=np.asarray(tx_indices, dtype=np.int32),
            tx_sinr_stack=tx_sinr_stack,
        )
        with open(json_path, "w", encoding="utf-8") as fh:
            with self._ray_cache_lock:
                payload = self._serialize_json_payload()
            json.dump(payload, fh, indent=2)
        print(f"[APCache] SAVE DONE json={os.path.basename(json_path)}")

    @classmethod
    def load_persistent(
        cls,
        *,
        layout_hash: str,
        coarse_grid_size_m: float,
        expected_frequency: float | None = None,
        expected_voxel_size: float | None = None,
        expected_fixed_height: float | None = None,
        expected_coarse_tx_cells: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
    ) -> "IncrementalAPSearchCache | None":
        npz_path, json_path = cls.cache_paths(
            layout_hash=layout_hash,
            coarse_grid_size_m=coarse_grid_size_m,
        )
        if not (os.path.exists(npz_path) and os.path.exists(json_path)):
            return None
        print(f"[APCache] LOAD START npz={os.path.basename(npz_path)}")
        with open(json_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if int(meta.get("cache_version", 0)) != _AP_CACHE_VERSION:
            print(
                "[APCache] LOAD SKIP "
                f"cache_version mismatch persisted={meta.get('cache_version')} current={_AP_CACHE_VERSION}"
            )
            return None
        if str(meta.get("radio_metric", "")).lower() != _AP_CACHE_RADIO_METRIC:
            print(
                "[APCache] LOAD SKIP "
                f"radio_metric mismatch persisted={meta.get('radio_metric')} current={_AP_CACHE_RADIO_METRIC}"
            )
            return None
        meta_frequency = float(meta["frequency"])
        meta_voxel_size = float(meta["voxel_size"])
        meta_fixed_height_raw = meta.get("fixed_height")
        meta_fixed_height = None if meta_fixed_height_raw is None else float(meta_fixed_height_raw)
        meta_coarse_tx_cells = tuple(
            tuple(int(v) for v in cell)
            for cell in meta.get("coarse_tx_cells", [])
        )
        if expected_frequency is not None and abs(meta_frequency - float(expected_frequency)) > 1e-9:
            print(
                "[APCache] LOAD SKIP "
                f"frequency mismatch persisted={meta_frequency} current={float(expected_frequency)}"
            )
            return None
        if expected_voxel_size is not None and abs(meta_voxel_size - float(expected_voxel_size)) > 1e-9:
            print(
                "[APCache] LOAD SKIP "
                f"voxel_size mismatch persisted={meta_voxel_size} current={float(expected_voxel_size)}"
            )
            return None
        if expected_fixed_height is None:
            if meta_fixed_height is not None:
                print(
                    "[APCache] LOAD SKIP "
                    f"fixed_height mismatch persisted={meta_fixed_height} current=None"
                )
                return None
        elif meta_fixed_height is None or abs(meta_fixed_height - float(expected_fixed_height)) > 1e-9:
            print(
                "[APCache] LOAD SKIP "
                f"fixed_height mismatch persisted={meta_fixed_height} current={float(expected_fixed_height)}"
            )
            return None
        if expected_coarse_tx_cells is not None:
            expected_cells = tuple(tuple(int(v) for v in cell) for cell in expected_coarse_tx_cells)
            if meta_coarse_tx_cells != expected_cells:
                print(
                    "[APCache] LOAD SKIP "
                    f"coarse_tx mismatch persisted={len(meta_coarse_tx_cells)} current={len(expected_cells)}"
                )
                return None
        arrays = np.load(npz_path, allow_pickle=False)
        cache = cls(
            frequency=meta_frequency,
            voxel_size=meta_voxel_size,
            coarse_grid_size_m=float(meta["coarse_grid_size_m"]),
            fixed_height=meta_fixed_height,
        )
        cache.layout_hash = str(meta.get("layout_hash") or layout_hash)
        cache._prev_tensor = np.asarray(arrays["prev_tensor"], dtype=np.int32)
        cache._grid_shape = tuple(int(v) for v in meta.get("grid_shape", [0, 0]))
        cache._coarse_tx_cells = meta_coarse_tx_cells
        cache._coarse_rx_cells = tuple(tuple(int(v) for v in cell) for cell in meta.get("coarse_rx_cells", []))
        cache._rx_bucket_to_rep = {
            tuple(int(v) for v in item["bucket"]): tuple(int(v) for v in item["rep"])
            for item in meta.get("rx_bucket_to_rep", [])
        }
        cache._pair_inputs = {
            (int(item["tx_index"]), int(item["rx_index"])): {
                "tx_cell": tuple(int(v) for v in item["tx_cell"]),
                "rx_cell": tuple(int(v) for v in item["rx_cell"]),
            }
            for item in meta.get("pair_inputs", [])
        }
        cache._pair_voxels = {
            (int(item["tx_index"]), int(item["rx_index"])): frozenset(
                tuple(int(v) for v in voxel) for voxel in item.get("voxels", [])
            )
            for item in meta.get("pair_voxels", [])
        }
        cache._prev_perturbed_pairs = {(int(pair[0]), int(pair[1])) for pair in meta.get("prev_perturbed_pairs", [])}
        tx_indices = [int(v) for v in np.asarray(arrays["tx_indices"], dtype=np.int32).tolist()]
        tx_sinr_stack = np.asarray(arrays["tx_sinr_stack"], dtype=np.float32)
        cache._sinr_shape = (int(tx_sinr_stack.shape[1]), int(tx_sinr_stack.shape[2])) if tx_sinr_stack.ndim == 3 else None
        cache._tx_sinr_maps = {
            int(tx_idx): np.array(tx_sinr_stack[pos], dtype=np.float32, copy=True)
            for pos, tx_idx in enumerate(tx_indices)
        }
        print(
            "[APCache] LOAD DONE "
            f"layout_hash={cache.layout_hash} coarse_tx={len(cache._coarse_tx_cells)} pseudo_rx={len(cache._coarse_rx_cells)}"
        )
        return cache

    def _compute_tx_sinr_maps(
        self,
        *,
        voxel_tensor: np.ndarray,
        tx_cells: list[tuple[int, int]],
        geometry_cache_key: str | None,
    ) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        if not tx_cells:
            return out
        batch_size = self._tx_sinr_batch_size(len(tx_cells))
        total_jobs = len(tx_cells)
        print(
            "[APCache] SINR BATCHED START "
            f"tx={len(tx_cells)} batch_size={batch_size}"
        )

        def _solve_batch(batch_idx: int, batch_start: int, batch_cells: list[tuple[int, int]]) -> np.ndarray:
            print(
                "[APCache] SINR BATCH START "
                f"{batch_idx} tx={len(batch_cells)} "
                f"tx_range=[{batch_start},{batch_start + len(batch_cells) - 1}]"
            )
            mapper = VoxelSINRMapper(
                voxel_file=None,
                voxel_data=voxel_tensor,
                frequency=self.frequency,
                voxel_size=self.voxel_size,
                tx_cells=batch_cells,
                fixed_height=self.fixed_height,
                geometry_cache_key=geometry_cache_key,
                map_cell_size=self.coarse_grid_size_m,
                scene_cache_variant="tx_batch",
                radio_metric=_AP_CACHE_RADIO_METRIC,
            )
            sinr_tensor = np.asarray(mapper.compute_sinr_map(), dtype=np.float32)
            if sinr_tensor.ndim == 2:
                sinr_tensor = sinr_tensor[np.newaxis, ...]
            if int(sinr_tensor.shape[0]) != len(batch_cells):
                raise RuntimeError(
                    "Unexpected Sionna SINR tensor TX dimension: "
                    f"got {int(sinr_tensor.shape[0])}, expected {len(batch_cells)}."
                )
            print(
                "[APCache] SINR BATCH DONE "
                f"{batch_idx} tx={len(batch_cells)}"
            )
            return sinr_tensor

        total_batches = max(1, (len(tx_cells) + batch_size - 1) // batch_size)
        for batch_idx, batch_start in enumerate(range(0, len(tx_cells), batch_size), start=1):
            batch_cells = tx_cells[batch_start : batch_start + batch_size]
            sinr_tensor = _solve_batch(batch_idx, batch_start, batch_cells)
            for local_idx in range(sinr_tensor.shape[0]):
                global_idx = batch_start + local_idx
                sinr_map = np.array(sinr_tensor[local_idx], dtype=np.float32, copy=True)
                if self._sinr_shape is None:
                    self._sinr_shape = (int(sinr_map.shape[0]), int(sinr_map.shape[1]))
                out[global_idx] = sinr_map
            print(
                "[APCache] SINR BATCHED PROGRESS "
                f"{min(batch_start + len(batch_cells), total_jobs)}/{total_jobs} "
                f"cached_tx_maps={len(out)}"
            )
        return out

    def _refresh_ray_cache_for_tx_indices(
        self,
        *,
        voxel_tensor: np.ndarray,
        tx_indices: list[int],
        geometry_cache_key: str | None,
        commit_if=None,
    ) -> int:
        if not tx_indices:
            return 0
        tx_indices = sorted({int(idx) for idx in tx_indices})
        batch_size = self._ray_trace_batch_size(len(tx_indices))
        batches = [
            tx_indices[batch_start : batch_start + batch_size]
            for batch_start in range(0, len(tx_indices), batch_size)
        ]
        workers = self._ray_trace_workers(len(batches))
        print(
            "[APCache] RAY REFRESH CHUNKED START "
            f"tx={len(tx_indices)} rx={len(self._coarse_rx_cells)} "
            f"batch_size={batch_size} workers={workers}"
        )
        traced_voxels: dict[tuple[int, int], frozenset[tuple[int, int, int]]] = {}
        traced_inputs: dict[tuple[int, int], dict[str, tuple[int, int]]] = {}

        def _trace_batch(batch_idx: int, batch_tx_indices: list[int]) -> tuple[int, dict, dict]:
            print(
                "[APCache] RAY REFRESH BATCH START "
                f"{batch_idx}/{len(batches)} tx={len(batch_tx_indices)} "
                f"tx_range=[{batch_tx_indices[0]},{batch_tx_indices[-1]}]"
            )
            debug = impactful_object_finder(
                voxel_data=voxel_tensor,
                tx_cells=[self._coarse_tx_cells[idx] for idx in batch_tx_indices],
                rx_cells=list(self._coarse_rx_cells),
                frequency=self.frequency,
                voxel_size=self.voxel_size,
                rx_grid_size=self.coarse_grid_size_m,
                geometry_cache_key=geometry_cache_key,
                scene_cache_variant=f"ray_{threading.current_thread().name}",
                return_debug=True,
            )
            batch_voxels = _normalize_pair_mapping(
                debug.get("pair_rays"),
                caster=lambda rays: frozenset(
                    tuple(int(v) for v in cell)
                    for ray in (rays or [])
                    for cell in ray.get("voxels_3d", [])
                ),
            )
            batch_inputs = _normalize_pair_inputs(debug.get("pair_inputs"))
            return batch_idx, batch_voxels, batch_inputs

        def _merge_batch(batch_tx_indices: list[int], batch_voxels: dict, batch_inputs: dict):
            for (local_tx_idx, rx_idx), voxels in batch_voxels.items():
                global_tx_idx = int(batch_tx_indices[int(local_tx_idx)])
                traced_voxels[(global_tx_idx, int(rx_idx))] = voxels
            for (local_tx_idx, rx_idx), info in batch_inputs.items():
                global_tx_idx = int(batch_tx_indices[int(local_tx_idx)])
                traced_inputs[(global_tx_idx, int(rx_idx))] = info

        if workers <= 1:
            for batch_idx, batch_tx_indices in enumerate(batches, start=1):
                _, batch_voxels, batch_inputs = _trace_batch(batch_idx, batch_tx_indices)
                _merge_batch(batch_tx_indices, batch_voxels, batch_inputs)
                print(
                    "[APCache] RAY REFRESH BATCH DONE "
                    f"{batch_idx}/{len(batches)} accumulated_pairs={len(traced_voxels)}"
                )
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ap-rays") as executor:
                future_to_batch = {
                    executor.submit(_trace_batch, batch_idx, batch_tx_indices): (batch_idx, batch_tx_indices)
                    for batch_idx, batch_tx_indices in enumerate(batches, start=1)
                }
                for future in as_completed(future_to_batch):
                    batch_idx, batch_tx_indices = future_to_batch[future]
                    _, batch_voxels, batch_inputs = future.result()
                    _merge_batch(batch_tx_indices, batch_voxels, batch_inputs)
                    print(
                        "[APCache] RAY REFRESH BATCH DONE "
                        f"{batch_idx}/{len(batches)} accumulated_pairs={len(traced_voxels)}"
                    )

        if commit_if is not None and not commit_if():
            print("[APCache] RAY REFRESH COMMIT SKIPPED")
            return 0
        with self._ray_cache_lock:
            for tx_idx in tx_indices:
                stale_keys = [pair_key for pair_key in self._pair_voxels if int(pair_key[0]) == int(tx_idx)]
                for pair_key in stale_keys:
                    self._pair_voxels.pop(pair_key, None)
                    self._pair_inputs.pop(pair_key, None)
            self._pair_voxels.update(traced_voxels)
            self._pair_inputs.update(traced_inputs)
        print(
            "[APCache] RAY REFRESH CHUNKED DONE "
            f"refreshed_pairs={len(traced_voxels)}"
        )
        return len(traced_voxels)

    def _schedule_ray_cache_refresh(
        self,
        *,
        voxel_tensor: np.ndarray,
        tx_indices: list[int],
        geometry_cache_key: str | None,
        layout_hash: str,
    ):
        tx_indices = sorted({int(idx) for idx in tx_indices})
        if not tx_indices:
            return
        self._ray_refresh_generation += 1
        generation = int(self._ray_refresh_generation)
        voxel_snapshot = np.array(voxel_tensor, copy=True)

        def _worker():
            print(
                "[APCache] RAY REFRESH ASYNC START "
                f"layout_hash={layout_hash} tx={len(tx_indices)} generation={generation}"
            )
            try:
                refreshed_pairs = self._refresh_ray_cache_for_tx_indices(
                    voxel_tensor=voxel_snapshot,
                    tx_indices=tx_indices,
                    geometry_cache_key=geometry_cache_key,
                    commit_if=lambda: generation == self._ray_refresh_generation and self.layout_hash == layout_hash,
                )
                if refreshed_pairs == 0 and (generation != self._ray_refresh_generation or self.layout_hash != layout_hash):
                    print(f"[APCache] RAY REFRESH ASYNC DISCARD layout_hash={layout_hash} generation={generation}")
                    return
                self.save_persistent()
                print(
                    "[APCache] RAY REFRESH ASYNC DONE "
                    f"layout_hash={layout_hash} refreshed_pairs={refreshed_pairs}"
                )
            except Exception as exc:
                print(f"[APCache] RAY REFRESH ASYNC ERROR {exc}")

        previous = self._ray_refresh_thread
        if previous is not None and previous.is_alive():
            print("[APCache] RAY REFRESH ASYNC superseding older refresh")
        thread = threading.Thread(target=_worker, name="ap-ray-refresh", daemon=True)
        self._ray_refresh_thread = thread
        thread.start()

    def _queue_ray_cache_refresh(
        self,
        *,
        voxel_tensor: np.ndarray,
        tx_indices: list[int],
        geometry_cache_key: str | None,
        layout_hash: str,
    ):
        tx_indices = sorted({int(idx) for idx in tx_indices})
        if not tx_indices:
            return
        self._ray_refresh_generation += 1
        self._pending_ray_refresh = {
            "voxel_tensor": np.array(voxel_tensor, copy=True),
            "tx_indices": tx_indices,
            "geometry_cache_key": geometry_cache_key,
            "layout_hash": str(layout_hash),
        }
        print(
            "[APCache] RAY REFRESH QUEUED "
            f"layout_hash={layout_hash} tx={len(tx_indices)}"
        )

    def start_pending_ray_cache_refresh(self) -> bool:
        pending = self._pending_ray_refresh
        if pending is None:
            return False
        self._pending_ray_refresh = None
        self._schedule_ray_cache_refresh(
            voxel_tensor=pending["voxel_tensor"],
            tx_indices=pending["tx_indices"],
            geometry_cache_key=pending["geometry_cache_key"],
            layout_hash=pending["layout_hash"],
        )
        return True

    def build_scene_cache(
        self,
        *,
        voxel_tensor: np.ndarray,
        candidate_cells: list[tuple[int, int]],
        occupied_mask: np.ndarray,
        geometry_cache_key: str | None = None,
        build_ray_cache: bool = True,
    ) -> IncrementalAPSearchResult:
        voxel_tensor = np.asarray(voxel_tensor)
        occupied_mask = np.asarray(occupied_mask, dtype=bool)
        coarse_tx_cells, _ = build_coarse_tx_candidates(candidate_cells, self.coarse_grid_size_m, self.voxel_size)
        pseudo_rx_cells, bucket_to_rep = build_scene_pseudo_receivers(occupied_mask, self.coarse_grid_size_m, self.voxel_size)
        self._grid_shape = (int(occupied_mask.shape[0]), int(occupied_mask.shape[1]))
        self._sinr_shape = None

        print(
            "[APCache] BUILD START "
            f"coarse_tx={len(coarse_tx_cells)} pseudo_rx={len(pseudo_rx_cells)} coarse_grid_m={self.coarse_grid_size_m:.3f}"
        )
        self._coarse_tx_cells = tuple(coarse_tx_cells)
        self._coarse_rx_cells = tuple(pseudo_rx_cells)
        self._rx_bucket_to_rep = dict(bucket_to_rep)

        tx_sinr_maps = self._compute_tx_sinr_maps(
            voxel_tensor=voxel_tensor,
            tx_cells=list(self._coarse_tx_cells),
            geometry_cache_key=geometry_cache_key,
        )

        self._pair_voxels = {}
        self._pair_inputs = {}
        all_tx_indices = list(range(len(self._coarse_tx_cells)))

        self.layout_hash = tensor_layout_hash(voxel_tensor)
        self._prev_tensor = np.array(voxel_tensor, copy=True)
        self._tx_sinr_maps = tx_sinr_maps
        self._prev_perturbed_pairs = set()
        if build_ray_cache:
            self._refresh_ray_cache_for_tx_indices(
                voxel_tensor=voxel_tensor,
                tx_indices=all_tx_indices,
                geometry_cache_key=geometry_cache_key,
            )
        else:
            self._queue_ray_cache_refresh(
                voxel_tensor=voxel_tensor,
                tx_indices=all_tx_indices,
                geometry_cache_key=geometry_cache_key,
                layout_hash=self.layout_hash,
            )
        self.save_persistent()
        print(
            "[APCache] BUILD DONE "
            f"layout_hash={self.layout_hash} coarse_tx={len(self._coarse_tx_cells)} "
            f"pseudo_rx={len(self._coarse_rx_cells)} ray_cache={'built' if build_ray_cache else 'queued'}"
        )
        return IncrementalAPSearchResult(
            ranked_candidates=[],
            layout_hash=self.layout_hash,
            pseudo_rx_count=len(self._coarse_rx_cells),
            coarse_tx_count=len(self._coarse_tx_cells),
            changed_voxel_count=0,
            perturbed_pair_count=len(self._pair_voxels),
            offending_tx_count=len(self._coarse_tx_cells),
            full_rebuild=True,
            loaded_from_disk=False,
        )

    def update_for_motion(
        self,
        *,
        voxel_tensor: np.ndarray,
        geometry_cache_key: str | None = None,
    ) -> IncrementalAPSearchResult:
        if not self.has_scene_cache():
            raise ValueError("Scene-wide coarse SINR cache has not been built yet.")
        voxel_tensor = np.asarray(voxel_tensor)
        changed_voxels = {
            tuple(int(v) for v in cell)
            for cell in np.argwhere(self._prev_tensor != voxel_tensor)
        }
        if not changed_voxels:
            print("[APCache] UPDATE skipped changed_voxels=0")
            self.layout_hash = tensor_layout_hash(voxel_tensor)
            self._prev_tensor = np.array(voxel_tensor, copy=True)
            self._prev_perturbed_pairs = set()
            return IncrementalAPSearchResult(
                ranked_candidates=[],
                layout_hash=self.layout_hash,
                pseudo_rx_count=len(self._coarse_rx_cells),
                coarse_tx_count=len(self._coarse_tx_cells),
                changed_voxel_count=0,
                perturbed_pair_count=0,
                offending_tx_count=0,
                full_rebuild=False,
                loaded_from_disk=False,
            )

        ray_refresh_pending = self._pending_ray_refresh is not None
        ray_refresh_active = self._ray_refresh_thread is not None and self._ray_refresh_thread.is_alive()
        if ray_refresh_pending or ray_refresh_active:
            perturbed_pairs = []
            offending_tx_indices = list(range(len(self._coarse_tx_cells)))
            print(
                "[APCache] UPDATE conservative "
                "ray cache refresh is pending/active; treating all coarse TXs as offending"
            )
        else:
            with self._ray_cache_lock:
                pair_voxel_snapshot = list(self._pair_voxels.items())
            perturbed_pairs = [
                pair_key
                for pair_key, ray_voxels in pair_voxel_snapshot
                if ray_voxels and ray_voxels.intersection(changed_voxels)
            ]
            perturbed_pairs.sort()
            offending_tx_indices = sorted({int(pair_key[0]) for pair_key in perturbed_pairs})
        print(
            "[APCache] UPDATE START "
            f"changed_voxels={len(changed_voxels)} perturbed_pairs={len(perturbed_pairs)} "
            f"offending_txs={len(offending_tx_indices)}"
        )

        if offending_tx_indices:
            offending_cells = [self._coarse_tx_cells[idx] for idx in offending_tx_indices]
            updated_maps = self._compute_tx_sinr_maps(
                voxel_tensor=voxel_tensor,
                tx_cells=offending_cells,
                geometry_cache_key=geometry_cache_key,
            )
            for local_idx, tx_idx in enumerate(offending_tx_indices):
                self._tx_sinr_maps[tx_idx] = np.array(updated_maps[local_idx], dtype=np.float32, copy=True)

        self.layout_hash = tensor_layout_hash(voxel_tensor)
        self._prev_tensor = np.array(voxel_tensor, copy=True)
        self._prev_perturbed_pairs = set()
        if offending_tx_indices:
            self._queue_ray_cache_refresh(
                voxel_tensor=voxel_tensor,
                tx_indices=offending_tx_indices,
                geometry_cache_key=geometry_cache_key,
                layout_hash=self.layout_hash,
            )
        else:
            self.save_persistent()
        print(
            "[APCache] UPDATE DONE "
            f"layout_hash={self.layout_hash} offending_txs={len(offending_tx_indices)} "
            f"ray_refresh={'queued' if offending_tx_indices else 'none'}"
        )
        return IncrementalAPSearchResult(
            ranked_candidates=[],
            layout_hash=self.layout_hash,
            pseudo_rx_count=len(self._coarse_rx_cells),
            coarse_tx_count=len(self._coarse_tx_cells),
            changed_voxel_count=len(changed_voxels),
            perturbed_pair_count=len(perturbed_pairs),
            offending_tx_count=len(offending_tx_indices),
            full_rebuild=False,
            loaded_from_disk=False,
        )

    def optimize_tx_positions(
        self,
        *,
        rx_zone: set[tuple[int, int]] | list[tuple[int, int]],
        split_ratio: float,
    ) -> IncrementalAPSearchResult:
        if not self.has_scene_cache():
            raise ValueError("Scene-wide coarse SINR cache has not been built yet.")

        selected_reps, rep_to_bucket = map_rx_zone_to_pseudo_receivers(
            rx_zone,
            self._rx_bucket_to_rep,
            self.coarse_grid_size_m,
            self.voxel_size,
        )
        print(
            "[APCache] OPTIMIZE START "
            f"rx_cells={len(set((int(r), int(c)) for (r, c) in rx_zone))} "
            f"mapped_pseudo_rx={len(selected_reps)} split_ratio={float(np.clip(split_ratio, 0.0, 1.0)):.3f}"
        )
        if not selected_reps:
            print("[APCache] OPTIMIZE no pseudo-receivers selected for current RX zone")
            return IncrementalAPSearchResult(
                ranked_candidates=[],
                layout_hash=self.layout_hash or "",
                pseudo_rx_count=len(self._coarse_rx_cells),
                coarse_tx_count=len(self._coarse_tx_cells),
                changed_voxel_count=0,
                perturbed_pair_count=0,
                offending_tx_count=0,
                full_rebuild=False,
                loaded_from_disk=False,
            )

        split_ratio = float(np.clip(split_ratio, 0.0, 1.0))
        components = _connected_components(selected_reps, rep_to_bucket)
        components_idx = [
            [_map_cell_to_sinr_index(rep, self._grid_shape, self._sinr_shape) for rep in component]
            for component in components
        ]
        ranked: list[dict] = []

        if len(components) <= 1:
            comp_weights = [1.0]
        else:
            sizes = np.asarray([len(comp) for comp in components], dtype=np.float64)
            size_share = sizes / max(float(np.sum(sizes)), 1.0)
            eq_share = np.full(len(components), 1.0 / len(components), dtype=np.float64)
            comp_weights = ((1.0 - split_ratio) * size_share + split_ratio * eq_share).tolist()

        for tx_idx, tx_cell in enumerate(self._coarse_tx_cells):
            sinr_map = self._tx_sinr_maps.get(tx_idx)
            if sinr_map is None:
                continue
            component_scores: list[float] = []
            aggregate_vals: list[float] = []
            aggregate_wts: list[float] = []
            max_lin = float(_EPS)
            for comp_weight, component in zip(comp_weights, components_idx):
                comp_vals = np.array([float(sinr_map[rr, cc]) for rr, cc in component], dtype=np.float64)
                comp_vals = np.maximum(comp_vals[np.isfinite(comp_vals)], _EPS)
                if comp_vals.size == 0:
                    continue
                max_lin = max(max_lin, float(np.max(comp_vals)))
                comp_wts = np.full(comp_vals.shape, float(comp_weight) / max(comp_vals.size, 1), dtype=np.float64)
                component_scores.append(_weighted_quantile_db(comp_vals, comp_wts, q=0.5))
                aggregate_vals.extend(comp_vals.tolist())
                aggregate_wts.extend(comp_wts.tolist())

            if not aggregate_vals:
                continue
            aggregate_arr = np.maximum(np.asarray(aggregate_vals, dtype=np.float64), _EPS)
            aggregate_wts_arr = np.maximum(np.asarray(aggregate_wts, dtype=np.float64), _EPS)
            global_db = _weighted_quantile_db(aggregate_arr, aggregate_wts_arr, q=0.5)
            balanced_db = min(component_scores) if component_scores else global_db
            objective_db = (1.0 - split_ratio) * global_db + split_ratio * balanced_db
            ranked.append(
                {
                    "tx_index": int(tx_idx),
                    "tx_cell": tuple(int(v) for v in tx_cell),
                    "objective_db": float(objective_db),
                    "throughput_db": float(global_db),
                    "balanced_throughput_db": float(balanced_db),
                    "max_throughput_db": float(10.0 * np.log10(max(max_lin, _EPS))),
                    "component_count": int(len(component_scores)),
                }
            )

        ranked.sort(
            key=lambda item: (
                float(item["objective_db"]),
                float(item["balanced_throughput_db"]),
                float(item["throughput_db"]),
                float(item["max_throughput_db"]),
            ),
            reverse=True,
        )
        if ranked:
            best = ranked[0]
            print(
                "[APCache] OPTIMIZE DONE "
                f"best_tx={best['tx_cell']} objective_db={best['objective_db']:.3f} "
                f"throughput_db={best['throughput_db']:.3f} balanced_db={best['balanced_throughput_db']:.3f}"
            )
        else:
            print("[APCache] OPTIMIZE DONE no ranked candidates")
        return IncrementalAPSearchResult(
            ranked_candidates=ranked,
            layout_hash=self.layout_hash or "",
            pseudo_rx_count=len(self._coarse_rx_cells),
            coarse_tx_count=len(self._coarse_tx_cells),
            changed_voxel_count=0,
            perturbed_pair_count=0,
            offending_tx_count=0,
            full_rebuild=False,
            loaded_from_disk=False,
        )
