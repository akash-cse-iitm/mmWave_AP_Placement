"""Reusable blackbox/Morpheus layout-search engine with exhaustive exports."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..config import HP_ALPHA, HP_BETA, HP_EPS, HP_SINR_FREQ, HP_SINR_TX, HP_SINR_VOXSZ
from ..data import ObjectManager, SessionManager, reconstruct_3d_tensor
from ..evaluation_exports import (
    build_churn_rows,
    build_location_affinity_rows,
    compute_zone_displacement,
    export_sinr_bundle,
    session_type_for_mode,
    write_relation_matrix_csv,
)
from ..runtime_logging import NoopRuntimeLogger
from ..scoring import _normalized_intent_cost, compute_final_score, score_churn_norm, score_zone_norm
from ..sinr_metrics import normalize_sinr_tensor, summarize_sinr_tensor
from ..utils import cluster_centroid, euclidean_dist
from voxelmap_to_sinr import VoxelSINRMapper


MODE_BLACKBOX = "blackbox"
MODE_MORPHEUS = "morpheus_no_learn"
MODE_MORPHEUS_FULL = "morpheus_full"
ROTATION_CHOICES = tuple(range(0, 360, 30))


@dataclass
class SearchConfig:
    attempts: int = 3
    beam_width: int = 3
    top_k: int = 3
    samples_per_object: int = 8
    random_seed: int = 41


@dataclass
class LayoutProposal:
    attempt: int
    rank: int
    map_hash: str
    label_map: np.ndarray
    evaluation: dict
    transforms: dict[int, dict]
    fixed_oids: set[int] = field(default_factory=set)
    save_dir: str | None = None


class LayoutSearchEngine:
    """Beam-search over impactful objects with exhaustive logging and exports."""

    def __init__(
        self,
        *,
        label_map: np.ndarray,
        original_tensor: np.ndarray,
        rel_mgr,
        zone_mgr,
        tx_cells: list[tuple[int, int]],
        rx_zone: set[tuple[int, int]],
        locked_oids: set[int] | None = None,
        mode: str = MODE_BLACKBOX,
        config: SearchConfig | None = None,
        impactful_finder: Callable[..., dict[int, int]] | None = None,
        attempt_start_callback: Callable[[int, int], bool] | None = None,
        ui_callback: Callable[[str], None] | None = None,
        runtime_logger=None,
        session_username: str | None = None,
        session_base_dir: str = "sessions",
        adaptive_change_rows: list[dict] | None = None,
    ):
        self.base_label_map = np.array(label_map, dtype=np.int32, copy=True)
        self.original_tensor = np.array(original_tensor, dtype=np.int32, copy=True)
        self.rel_mgr = rel_mgr
        self.zone_mgr = zone_mgr
        self.tx_cells = [tuple(map(int, cell)) for cell in tx_cells]
        self.rx_zone = {tuple(map(int, cell)) for cell in rx_zone}
        self.locked_oids = set(locked_oids or set())
        self.mode = mode
        self.config = config or SearchConfig()
        self.impactful_finder = impactful_finder
        self.attempt_start_callback = attempt_start_callback
        self.ui_callback = ui_callback
        self.runtime_logger = runtime_logger or NoopRuntimeLogger()
        self.session_username = session_username or mode
        self.session_base_dir = session_base_dir
        self._adaptive_change_rows = list(adaptive_change_rows or [])

        self.stop_flag = False
        self._rng = np.random.default_rng(self.config.random_seed)
        self._log_lines: list[str] = []
        self._candidate_memory: dict[int, list[dict]] = {}
        self._eval_cache: dict[str, dict] = {}
        self._original_tensor_hash = hashlib.sha1(self.original_tensor.tobytes()).hexdigest()[:16]
        self._baseline_path_stats = {
            "total_overlap_voxels": 0,
            "unique_overlap_voxels": 0,
            "pair_count": 0,
            "hit_pair_count": 0,
            "mean_overlap_per_pair": 0.0,
        }
        self._baseline_impactful_counts: dict[int, int] = {}

        self.base_obj_mgr = ObjectManager(self.base_label_map)
        self.session = SessionManager(base_dir=self.session_base_dir)
        self.session.init_user(self.session_username, session_type=session_type_for_mode(self.mode))
        self.session_dir = self.session.session_dir
        self._session_candidate_rows: list[dict] = []
        self._session_proposal_rows: list[dict] = []
        self._session_timing_rows: list[dict] = []

    def _is_morpheus_mode(self) -> bool:
        return self.mode in {MODE_MORPHEUS, MODE_MORPHEUS_FULL}

    def stop(self):
        self.stop_flag = True

    def _log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self._log_lines.append(line)
        if self.ui_callback:
            self.ui_callback(line)

    def _map_hash(self, label_map: np.ndarray) -> str:
        return hashlib.sha1(label_map.tobytes()).hexdigest()[:16]

    def _geometry_cache_key(self, map_hash: str) -> str:
        return f"{self._original_tensor_hash}_{map_hash}_vs{float(HP_SINR_VOXSZ):.6f}"

    def _write_text(self, path: str, lines: list[str]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
            if lines:
                fh.write("\n")

    def _write_csv(self, path: str, fieldnames: list[str], rows: list[dict]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row.get(name, "") for name in fieldnames})

    def _write_matrix_csv(self, path: str, matrix: np.ndarray, oids: list[int]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["oid"] + [str(oid) for oid in oids])
            for idx, oid in enumerate(oids):
                writer.writerow([oid] + matrix[idx].tolist())

    def _fieldnames_from_rows(self, rows: list[dict], preferred: list[str] | None = None) -> list[str]:
        names: list[str] = []
        seen: set[str] = set()
        for name in preferred or []:
            if name not in seen:
                seen.add(name)
                names.append(name)
        for row in rows:
            for name in row.keys():
                if name not in seen:
                    seen.add(name)
                    names.append(name)
        return names

    def _timing_row(self, *, scope: str, reference: str, stage: str, runtime_ms: float, details: str = "") -> dict:
        return {
            "scope": scope,
            "reference": reference,
            "stage": stage,
            "runtime_ms": f"{float(runtime_ms):.6f}",
            "details": details,
        }

    def _build_tx_cells(self) -> list[tuple[int, int]]:
        if self.tx_cells:
            return list(self.tx_cells)
        rows, cols = self.base_label_map.shape
        return [(rows // 2, cols // 2)]

    def _tensor_for_obj_mgr(self, obj_mgr: ObjectManager) -> np.ndarray:
        return reconstruct_3d_tensor(obj_mgr, self.original_tensor)

    def _summarize_impactful_debug(self, debug: dict | None) -> dict:
        debug = debug or {}
        pair_counts_raw = debug.get("pair_counts", {}) or {}
        pair_rays_raw = debug.get("pair_rays", {}) or {}
        pair_inputs_raw = debug.get("pair_inputs", {}) or {}

        pair_counts: dict[tuple[int, int], dict[int, int]] = {}
        for pair_key, counts in pair_counts_raw.items():
            norm_key = (int(pair_key[0]), int(pair_key[1]))
            pair_counts[norm_key] = {int(oid): int(count) for oid, count in (counts or {}).items()}

        pair_rays: dict[tuple[int, int], list[dict]] = {}
        pair_voxels: dict[tuple[int, int], frozenset[tuple[int, int, int]]] = {}
        for pair_key, rays in pair_rays_raw.items():
            norm_key = (int(pair_key[0]), int(pair_key[1]))
            norm_rays: list[dict] = []
            voxel_union: set[tuple[int, int, int]] = set()
            for ray in rays or []:
                voxels = [tuple(int(v) for v in cell) for cell in ray.get("voxels_3d", [])]
                ray_path = [tuple(int(v) for v in cell) for cell in ray.get("ray_path", [])]
                voxel_union.update(voxels)
                norm_rays.append(
                    {
                        "tx_index": int(ray.get("tx_index", norm_key[0])),
                        "rx_index": int(ray.get("rx_index", norm_key[1])),
                        "path_index": int(ray.get("path_index", 0)),
                        "ray_path": ray_path,
                        "voxels_3d": voxels,
                        "hit_oids": [int(oid) for oid in ray.get("hit_oids", [])],
                    }
                )
            pair_rays[norm_key] = norm_rays
            pair_voxels[norm_key] = frozenset(voxel_union)

        pair_inputs: dict[tuple[int, int], dict[str, tuple[int, int]]] = {}
        for pair_key, info in pair_inputs_raw.items():
            norm_key = (int(pair_key[0]), int(pair_key[1]))
            tx_cell = tuple(int(v) for v in info.get("tx_cell", (0, 0)))
            rx_cell = tuple(int(v) for v in info.get("rx_cell", (0, 0)))
            pair_inputs[norm_key] = {
                "tx_cell": tx_cell,
                "rx_cell": rx_cell,
            }
            pair_counts.setdefault(norm_key, {})
            pair_rays.setdefault(norm_key, [])
            pair_voxels.setdefault(norm_key, frozenset())

        aggregate_counts = self._aggregate_pair_counts(pair_counts)
        return {
            "aggregate_counts": aggregate_counts,
            "pair_counts": pair_counts,
            "pair_rays": pair_rays,
            "pair_voxels": pair_voxels,
            "pair_inputs": pair_inputs,
        }

    def _impactful_trace_from_tensor(
        self,
        tensor: np.ndarray,
        *,
        tx_cells: list[tuple[int, int]] | None = None,
        rx_cells: list[tuple[int, int]] | None = None,
        geometry_cache_key: str | None = None,
        details: str = "",
    ) -> dict:
        if self.impactful_finder is None:
            return {
                "aggregate_counts": {},
                "pair_counts": {},
                "pair_rays": {},
                "pair_voxels": {},
                "pair_inputs": {},
            }

        tx_cells = [tuple(map(int, cell)) for cell in (tx_cells or self._build_tx_cells())]
        rx_cells = [tuple(map(int, cell)) for cell in (rx_cells or sorted(self.rx_zone))]
        with self.runtime_logger.timed(
            tab=self.mode,
            tool="impactful_finder",
            stage="trace_pairs",
            details=details or f"tx={len(tx_cells)} rx={len(rx_cells)}",
        ):
            debug = self.impactful_finder(
                voxel_data=tensor,
                tx_cells=tx_cells,
                rx_cells=rx_cells,
                voxel_size=HP_SINR_VOXSZ,
                geometry_cache_key=geometry_cache_key,
                return_debug=True,
            )
        return self._summarize_impactful_debug(debug)

    def _aggregate_pair_counts(self, pair_counts: dict[tuple[int, int], dict[int, int]]) -> dict[int, int]:
        aggregate: dict[int, int] = {}
        for counts in pair_counts.values():
            for oid, count in counts.items():
                aggregate[int(oid)] = aggregate.get(int(oid), 0) + int(count)
        return aggregate

    def _clone_impactful_analysis(self, analysis: dict) -> dict:
        return {
            "aggregate_counts": dict(analysis.get("aggregate_counts", {})),
            "pair_counts": {key: dict(value) for key, value in analysis.get("pair_counts", {}).items()},
            "pair_rays": {key: [dict(ray) for ray in value] for key, value in analysis.get("pair_rays", {}).items()},
            "pair_voxels": {key: frozenset(value) for key, value in analysis.get("pair_voxels", {}).items()},
            "pair_inputs": {
                key: {
                    "tx_cell": tuple(value.get("tx_cell", (0, 0))),
                    "rx_cell": tuple(value.get("rx_cell", (0, 0))),
                }
                for key, value in analysis.get("pair_inputs", {}).items()
            },
        }

    def _path_overlap_stats(self, analysis: dict | None) -> dict:
        analysis = analysis or {}
        pair_counts = analysis.get("pair_counts", {}) or {}
        pair_voxels = analysis.get("pair_voxels", {}) or {}
        pair_inputs = analysis.get("pair_inputs", {}) or {}

        total_overlap = 0
        hit_pair_count = 0
        for counts in pair_counts.values():
            pair_total = sum(int(count) for count in counts.values())
            total_overlap += pair_total
            if pair_total > 0:
                hit_pair_count += 1

        unique_overlap_voxels = len(set().union(*pair_voxels.values())) if pair_voxels else 0
        pair_count = max(len(pair_inputs), len(pair_counts))
        mean_overlap = float(total_overlap) / max(pair_count, 1)
        return {
            "total_overlap_voxels": int(total_overlap),
            "unique_overlap_voxels": int(unique_overlap_voxels),
            "pair_count": int(pair_count),
            "hit_pair_count": int(hit_pair_count),
            "mean_overlap_per_pair": float(mean_overlap),
        }

    def _frozen_oids(self, placed_oids: set[int]) -> set[int]:
        return {int(oid) for oid in self.locked_oids}.union(int(oid) for oid in placed_oids)

    def _format_impactful_oids(self, ordered_oids: list[int], impactful_counts: dict[int, int]) -> str:
        if not ordered_oids:
            return "[]"
        return "[" + ", ".join(f"{int(oid)}({int(impactful_counts.get(int(oid), 0))})" for oid in ordered_oids) + "]"

    def _impactful_overlap_total(self, analysis: dict | None, active_oids: list[int] | set[int] | None = None) -> int:
        analysis = analysis or {}
        aggregate_counts = analysis.get("aggregate_counts", {}) or {}
        if active_oids is None:
            return int(sum(int(count) for count in aggregate_counts.values()))
        active_set = {int(oid) for oid in active_oids}
        return int(sum(int(count) for oid, count in aggregate_counts.items() if int(oid) in active_set))

    def _impactful_working_set(
        self,
        analysis: dict | None,
        placed_oids: set[int],
        *,
        fallback_order: list[int] | None = None,
        fallback_when_empty: bool = True,
    ) -> tuple[list[int], int, str]:
        analysis = analysis or {}
        impactful_counts = {
            int(oid): int(count)
            for oid, count in (analysis.get("aggregate_counts", {}) or {}).items()
        }
        ordered_oids = self._rank_impactful_oids(
            impactful_counts,
            placed_oids,
            fallback_order=fallback_order,
            fallback_when_empty=fallback_when_empty,
        )
        overlap_total = self._impactful_overlap_total(analysis, ordered_oids)
        return ordered_oids, overlap_total, self._format_impactful_oids(ordered_oids, impactful_counts)

    def _rank_impactful_oids(
        self,
        impactful_counts: dict[int, int],
        placed_oids: set[int],
        *,
        fallback_order: list[int] | None = None,
        fallback_when_empty: bool = True,
    ) -> list[int]:
        movable = [
            oid
            for oid in self.base_obj_mgr.oids
            if oid not in self.locked_oids and oid not in placed_oids
        ]
        positive = [
            oid
            for oid in movable
            if int(impactful_counts.get(oid, 0)) > 0
        ]
        positive.sort(
            key=lambda oid: (
                -int(impactful_counts.get(oid, 0)),
                -len(self.base_obj_mgr.cells_at(oid)),
                int(oid),
            )
        )
        if positive:
            return list(positive)
        if not fallback_when_empty:
            return []

        ranked: list[int] = []
        seen = set(ranked)
        if fallback_order:
            for oid in fallback_order:
                if oid in movable and oid not in seen:
                    ranked.append(int(oid))
                    seen.add(int(oid))
        for oid in movable:
            if oid not in seen:
                ranked.append(int(oid))
        return ranked

    def _detect_perturbed_pairs(
        self,
        prev_tensor: np.ndarray,
        next_tensor: np.ndarray,
        analysis: dict,
    ) -> tuple[list[tuple[int, int]], int]:
        changed_voxels = {
            tuple(int(v) for v in cell)
            for cell in np.argwhere(prev_tensor != next_tensor)
        }
        if not changed_voxels:
            return [], 0
        perturbed_pairs = [
            pair_key
            for pair_key, ray_voxels in analysis.get("pair_voxels", {}).items()
            if ray_voxels and ray_voxels.intersection(changed_voxels)
        ]
        perturbed_pairs.sort()
        return perturbed_pairs, len(changed_voxels)

    def _refresh_state_impactful_analysis(
        self,
        *,
        prev_analysis: dict,
        prev_tensor: np.ndarray,
        next_tensor: np.ndarray,
        next_placed: set[int],
        fallback_order: list[int],
        geometry_cache_key: str | None = None,
    ) -> tuple[dict, list[int], dict]:
        perturb_started = time.perf_counter()
        perturbed_pairs, changed_voxel_count = self._detect_perturbed_pairs(prev_tensor, next_tensor, prev_analysis)
        perturb_ms = (time.perf_counter() - perturb_started) * 1000.0

        retrace_ms = 0.0
        if perturbed_pairs:
            retrace_started = time.perf_counter()
            next_analysis = self._clone_impactful_analysis(prev_analysis)
            for pair_key in perturbed_pairs:
                pair_input = next_analysis["pair_inputs"].get(pair_key)
                if not pair_input:
                    continue
                pair_analysis = self._impactful_trace_from_tensor(
                    next_tensor,
                    tx_cells=[pair_input["tx_cell"]],
                    rx_cells=[pair_input["rx_cell"]],
                    geometry_cache_key=geometry_cache_key,
                    details=f"pair={pair_key}",
                )
                traced_counts = next(iter(pair_analysis["pair_counts"].values()), {})
                traced_rays = next(iter(pair_analysis["pair_rays"].values()), [])
                traced_voxels = next(iter(pair_analysis["pair_voxels"].values()), frozenset())
                next_analysis["pair_counts"][pair_key] = traced_counts
                next_analysis["pair_rays"][pair_key] = traced_rays
                next_analysis["pair_voxels"][pair_key] = traced_voxels
            next_analysis["aggregate_counts"] = self._aggregate_pair_counts(next_analysis["pair_counts"])
            retrace_ms = (time.perf_counter() - retrace_started) * 1000.0
        else:
            next_analysis = prev_analysis

        reorder_started = time.perf_counter()
        prev_pending_summary = self._format_impactful_oids(
            list(fallback_order),
            {
                int(oid): int(count)
                for oid, count in (prev_analysis.get("aggregate_counts", {}) or {}).items()
            },
        )
        next_pending, next_overlap_total, next_pending_summary = self._impactful_working_set(
            next_analysis,
            next_placed,
            fallback_order=fallback_order,
            fallback_when_empty=False,
        )
        reorder_ms = (time.perf_counter() - reorder_started) * 1000.0
        return next_analysis, next_pending, {
            "perturbed_pairs": perturbed_pairs,
            "changed_voxel_count": changed_voxel_count,
            "perturb_ms": perturb_ms,
            "retrace_ms": retrace_ms,
            "reorder_ms": reorder_ms,
            "impactful_changed": prev_pending_summary != next_pending_summary,
            "impactful_previous": prev_pending_summary,
            "impactful_current": next_pending_summary,
            "impactful_overlap_total_voxels": int(next_overlap_total),
        }

    def _compute_impactful_counts(self) -> dict[int, int]:
        if self.impactful_finder is None:
            return {}
        with self.runtime_logger.timed(
            tab=self.mode,
            tool="impactful_finder",
            stage="compute_counts",
            details=f"oids={len(self.base_obj_mgr.oids)}",
        ):
            tensor = self._tensor_for_obj_mgr(self.base_obj_mgr)
            analysis = self._impactful_trace_from_tensor(
                tensor,
                geometry_cache_key=self._geometry_cache_key(self._map_hash(self.base_label_map)),
                details=f"oids={len(self.base_obj_mgr.oids)}",
            )
        return {int(oid): int(count) for oid, count in analysis.get("aggregate_counts", {}).items()}

    def _static_relation_matrices(self, oids: list[int]) -> dict[str, np.ndarray]:
        n = len(oids)
        relation = np.zeros((n, n), dtype=np.int32)
        friend = np.zeros((n, n), dtype=np.int32)
        enemy = np.zeros((n, n), dtype=np.int32)
        for i, oid_i in enumerate(oids):
            for j, oid_j in enumerate(oids):
                if oid_i == oid_j:
                    continue
                rel = int(self.rel_mgr.get_relation(oid_i, oid_j)) if self.rel_mgr is not None else 0
                relation[i, j] = rel
                friend[i, j] = int(rel == 1)
                enemy[i, j] = int(rel == -1)
        return {
            "relation_matrix": relation,
            "friend_matrix": friend,
            "enemy_matrix": enemy,
        }

    def _layout_matrices(self, obj_mgr: ObjectManager) -> tuple[dict[str, np.ndarray], list[dict], list[dict]]:
        oids = obj_mgr.oids
        n = len(oids)
        distance = np.zeros((n, n), dtype=np.float32)
        directed_cost = np.zeros((n, n), dtype=np.float32)
        signed_cost = np.zeros((n, n), dtype=np.float32)
        pair_rows: list[dict] = []
        zone_rows: list[dict] = []
        cents = {oid: cluster_centroid(obj_mgr.cells_at(oid)) for oid in oids}

        for i, oid_i in enumerate(oids):
            cr_i, cc_i = cents[oid_i]
            zone_val = 0
            if self.zone_mgr is not None:
                zm = self.zone_mgr.get_map(oid_i)
                if zm is not None:
                    rr = max(0, min(zm.shape[0] - 1, int(round(cr_i))))
                    cc = max(0, min(zm.shape[1] - 1, int(round(cc_i))))
                    zone_val = int(zm[rr, cc])
            zone_rows.append(
                {
                    "oid": oid_i,
                    "centroid_row": f"{cr_i:.4f}",
                    "centroid_col": f"{cc_i:.4f}",
                    "zone_value": zone_val,
                    "zone_label": "friend" if zone_val == 1 else "enemy" if zone_val == -1 else "neutral",
                }
            )
            for j, oid_j in enumerate(oids):
                if oid_i == oid_j:
                    continue
                dist = euclidean_dist(cents[oid_i], cents[oid_j])
                distance[i, j] = dist
                rel = int(self.rel_mgr.get_relation(oid_i, oid_j)) if self.rel_mgr is not None else 0
                cost = 0.0
                signed = 0.0
                relation_label = "neutral"
                if rel == 1:
                    cost = HP_ALPHA * dist
                    signed = cost
                    relation_label = "friend"
                elif rel == -1:
                    cost = HP_BETA / (dist + HP_EPS)
                    signed = -cost
                    relation_label = "enemy"
                directed_cost[i, j] = cost
                signed_cost[i, j] = signed
                pair_rows.append(
                    {
                        "oid_a": oid_i,
                        "oid_b": oid_j,
                        "relation": rel,
                        "relation_label": relation_label,
                        "distance": f"{dist:.6f}",
                        "directed_cost": f"{cost:.6f}",
                        "signed_cost": f"{signed:.6f}",
                    }
                )

        return (
            {
                "distance_matrix": distance,
                "directed_cost_matrix": directed_cost,
                "signed_cost_matrix": signed_cost,
            },
            pair_rows,
            zone_rows,
        )

    def _enemy_zone_violations(self, obj_mgr: ObjectManager, frozen_oids: set[int]) -> list[int]:
        violations: list[int] = []
        if self.zone_mgr is None:
            return violations
        for oid in sorted(frozen_oids):
            if self._oid_hits_enemy_zone(obj_mgr, oid):
                violations.append(oid)
        return violations

    def _new_enemy_zone_violations(
        self,
        *,
        prev_violations: set[int],
        next_violations: list[int],
    ) -> list[int]:
        return [oid for oid in next_violations if int(oid) not in prev_violations]

    def _carry_blocked_oid_state(
        self,
        *,
        state: dict,
        oid: int,
        pending_oids: list[int],
        attempt_idx: int,
        depth: int,
        beam_idx: int,
        candidates_tried: int,
    ) -> tuple[dict | None, dict | None, str]:
        remaining = [int(x) for x in pending_oids[1:]]
        deferred_oids = {
            int(key): int(value)
            for key, value in (state.get("deferred_oids", {}) or {}).items()
        }
        prior_defers = int(deferred_oids.get(int(oid), 0))

        if remaining and prior_defers < 1:
            deferred_oids[int(oid)] = prior_defers + 1
            next_pending = remaining + [int(oid)]
            action = "deferred"
            summary = (
                f"Attempt {attempt_idx} depth {depth}: beam {beam_idx} OID {oid} had no viable candidates after "
                f"{candidates_tried} tries; deferring it and continuing with OID {next_pending[0]}."
            )
        else:
            deferred_oids.pop(int(oid), None)
            next_pending = remaining
            action = "skipped"
            if next_pending:
                summary = (
                    f"Attempt {attempt_idx} depth {depth}: beam {beam_idx} OID {oid} remained blocked after "
                    f"{candidates_tried} tries; skipping it and continuing with OID {next_pending[0]}."
                )
            else:
                summary = (
                    f"Attempt {attempt_idx} depth {depth}: beam {beam_idx} OID {oid} remained blocked after "
                    f"{candidates_tried} tries; skipping it because no other pending OIDs remain."
                )

        current_anchor = state.get("transforms", {}).get(int(oid), {})
        row = {
            "attempt": attempt_idx,
            "depth": depth,
            "oid": int(oid),
            "beam_index": beam_idx,
            "candidate_index": max(int(candidates_tried), 0) + 1,
            "source": action,
            "status": action,
            "prune_reason": "",
            "pending_before": ",".join(map(str, pending_oids)),
            "pending_after": ",".join(map(str, next_pending)),
            "anchor_row": int(current_anchor.get("anchor_row", 0)),
            "anchor_col": int(current_anchor.get("anchor_col", 0)),
            "angle_deg": int(current_anchor.get("angle_deg", 0)),
            "actual_anchor_row": int(current_anchor.get("anchor_row", 0)),
            "actual_anchor_col": int(current_anchor.get("anchor_col", 0)),
            "map_hash": state.get("map_hash", ""),
            "objective": f"{self._search_objective(state):.6f}",
            "impactful_next_oid": next_pending[0] if next_pending else "",
        }

        if self._is_morpheus_mode():
            search_metrics = dict(state.get("search_metrics", {}) or {})
            row.update(
                {
                    "heuristic_score": f"{search_metrics.get('score', 0.0):.6f}",
                    "heuristic_zone_pref": f"{search_metrics.get('zone_pref', 0.0):.6f}",
                    "heuristic_friend_pref": f"{search_metrics.get('friend_pref', 0.0):.6f}",
                    "heuristic_enemy_pref": f"{search_metrics.get('enemy_pref', 0.0):.6f}",
                    "heuristic_churn_pref": f"{search_metrics.get('churn_pref', 0.0):.6f}",
                    "heuristic_path_clearance": f"{search_metrics.get('path_clearance_pref', 0.0):.6f}",
                    "path_overlap_total_voxels": int(search_metrics.get("path_overlap_total_voxels", 0)),
                    "path_overlap_unique_voxels": int(search_metrics.get("path_overlap_unique_voxels", 0)),
                    "path_overlap_pair_count": int(search_metrics.get("path_overlap_pair_count", 0)),
                    "impactful_retrace_ms": f"{0.0:.6f}",
                }
            )
        else:
            evaluation = state.get("evaluation")
            if evaluation is not None:
                row.update(
                    {
                        "throughput_median_db": f"{evaluation['throughput_db']:.6f}",
                        "throughput_max_db": f"{evaluation['max_throughput_db']:.6f}",
                        "final_score": f"{evaluation['score_breakdown']['score']:.6f}",
                        "intent_raw": f"{evaluation['score_breakdown']['intent_raw']:.6f}",
                        "intent_norm": f"{evaluation['score_breakdown']['C_norm']:.6f}",
                        "zone_norm": f"{evaluation['score_breakdown']['Zone_norm']:.6f}",
                        "churn_raw": f"{evaluation['score_breakdown']['churn_raw']:.6f}",
                        "agg_std_mean_db": f"{evaluation['agg_std_mean_db']:.6f}",
                    }
                )

        if not next_pending:
            return None, row, summary

        carry_state = {
            **state,
            "pending_oids": next_pending,
            "deferred_oids": deferred_oids,
            "zone_violations": set(state.get("zone_violations", set())),
        }
        return carry_state, row, summary

    def _zone_value_for_oid(self, obj_mgr: ObjectManager, oid: int) -> int:
        if self.zone_mgr is None:
            return 0
        zm = self.zone_mgr.get_map(oid)
        if zm is None:
            return 0
        cr, cc = cluster_centroid(obj_mgr.cells_at(oid))
        rr = max(0, min(zm.shape[0] - 1, int(round(cr))))
        cc_i = max(0, min(zm.shape[1] - 1, int(round(cc))))
        return int(zm[rr, cc_i])

    def _oid_hits_enemy_zone(self, obj_mgr: ObjectManager, oid: int) -> bool:
        if self.zone_mgr is None:
            return False
        zm = self.zone_mgr.get_map(oid)
        if zm is None:
            return False
        for r, c in obj_mgr.cells_at(oid):
            rr = max(0, min(zm.shape[0] - 1, int(r)))
            cc = max(0, min(zm.shape[1] - 1, int(c)))
            if int(zm[rr, cc]) == -1:
                return True
        return False

    def _morpheus_heuristic(
        self,
        obj_mgr: ObjectManager,
        fixed_oids: set[int],
        depth: int,
        total_depth: int,
        *,
        impactful_analysis: dict | None = None,
        active_oids: list[int] | None = None,
    ) -> dict:
        """
        Fast layout heuristic for Morpheus partial layouts.

        The tree search uses this score instead of running SINR on every state:
        - enemy zones are hard rejected elsewhere
        - friend zones are preferred, neutral is acceptable
        - objects should stay close to friends and farther from enemies
        - total occupied ray-voxels along all traced TX/RX paths should go down
        - lower churn is preferred
        """
        rows, cols = self.base_label_map.shape
        diag = max(float(np.hypot(rows, cols)), 1.0)
        focus_oids = sorted(set(int(oid) for oid in fixed_oids if oid in obj_mgr.oids))
        if not focus_oids:
            focus_oids = list(obj_mgr.oids)
        focus_set = set(focus_oids)

        zone_friend = 0
        zone_neutral = 0
        zone_score_total = 0.0
        for oid in focus_oids:
            zone_val = self._zone_value_for_oid(obj_mgr, oid)
            if zone_val == 1:
                zone_friend += 1
                zone_score_total += 1.0
            elif zone_val == 0:
                zone_neutral += 1
                zone_score_total += 0.35
        zone_pref = zone_score_total / max(len(focus_oids), 1)

        cents = {oid: cluster_centroid(obj_mgr.cells_at(oid)) for oid in obj_mgr.oids}
        friend_terms: list[float] = []
        enemy_terms: list[float] = []
        for idx, oid_i in enumerate(obj_mgr.oids):
            for oid_j in obj_mgr.oids[idx + 1:]:
                if oid_i not in focus_set and oid_j not in focus_set:
                    continue
                rel_ij = int(self.rel_mgr.get_relation(oid_i, oid_j)) if self.rel_mgr is not None else 0
                rel_ji = int(self.rel_mgr.get_relation(oid_j, oid_i)) if self.rel_mgr is not None else 0
                if rel_ij == 0 and rel_ji == 0:
                    continue
                dist = euclidean_dist(cents[oid_i], cents[oid_j])
                dist_norm = float(np.clip(dist / diag, 0.0, 1.0))
                if rel_ij == 1 or rel_ji == 1:
                    friend_terms.append(1.0 - dist_norm)
                if rel_ij == -1 or rel_ji == -1:
                    enemy_terms.append(dist_norm)

        friend_pref = float(np.mean(friend_terms)) if friend_terms else 0.5
        enemy_pref = float(np.mean(enemy_terms)) if enemy_terms else 0.5
        churn_pref = 1.0 - float(score_churn_norm(obj_mgr, rows, cols))

        path_stats = self._path_overlap_stats(impactful_analysis)
        active_oids = [int(oid) for oid in (active_oids or []) if int(oid) in obj_mgr.oids]
        active_overlap_total = self._impactful_overlap_total(impactful_analysis, active_oids)
        baseline_active_total = int(
            sum(int(self._baseline_impactful_counts.get(int(oid), 0)) for oid in active_oids)
        )
        active_summary = self._format_impactful_oids(
            active_oids,
            {
                int(oid): int(count)
                for oid, count in ((impactful_analysis or {}).get("aggregate_counts", {}) or {}).items()
            },
        )
        if impactful_analysis is None:
            path_clearance_pref = 0.5
        else:
            current_total = float(active_overlap_total)
            if current_total <= 0.0:
                path_clearance_pref = 1.0
            elif baseline_active_total > 0.0:
                path_clearance_pref = float(baseline_active_total / (baseline_active_total + current_total))
            else:
                path_clearance_pref = float(1.0 / (1.0 + current_total))

        if depth <= 1:
            path_w, zone_w, friend_w, enemy_w, churn_w = 0.40, 0.35, 0.10, 0.10, 0.05
        else:
            path_w, zone_w, friend_w, enemy_w, churn_w = 0.35, 0.25, 0.15, 0.15, 0.10
        total_w = path_w + zone_w + friend_w + enemy_w + churn_w
        progress = min(depth, total_depth) / max(total_depth, 1)
        score = 100.0 * (
            path_w * path_clearance_pref
            + zone_w * zone_pref
            + friend_w * friend_pref
            + enemy_w * enemy_pref
            + churn_w * churn_pref
        ) / total_w

        return {
            "score": float(score),
            "path_clearance_pref": float(path_clearance_pref),
            "zone_pref": float(zone_pref),
            "friend_pref": float(friend_pref),
            "enemy_pref": float(enemy_pref),
            "churn_pref": float(churn_pref),
            "depth_progress": float(progress),
            "focus_count": int(len(focus_oids)),
            "zone_friend_count": int(zone_friend),
            "zone_neutral_count": int(zone_neutral),
            "path_overlap_total_voxels": int(active_overlap_total),
            "path_overlap_unique_voxels": int(path_stats["unique_overlap_voxels"]),
            "path_overlap_pair_count": int(path_stats["pair_count"]),
            "path_overlap_hit_pair_count": int(path_stats["hit_pair_count"]),
            "path_overlap_mean_per_pair": float(path_stats["mean_overlap_per_pair"]),
            "impactful_working_set": active_summary,
            "impactful_oid_count": int(len(active_oids)),
        }

    def _evaluate_layout(self, label_map: np.ndarray) -> dict:
        map_hash = self._map_hash(label_map)
        cached = self._eval_cache.get(map_hash)
        if cached is not None:
            return cached

        eval_started = time.perf_counter()
        with self.runtime_logger.timed(
            tab=self.mode,
            tool="layout_evaluation",
            stage="sinr_throughput",
            details=f"map_hash={map_hash}",
        ):
            obj_mgr = ObjectManager(label_map)
            tensor = reconstruct_3d_tensor(obj_mgr, self.original_tensor)
            mapper = VoxelSINRMapper(
                voxel_file=None,
                voxel_data=tensor,
                geometry_cache_key=self._geometry_cache_key(map_hash),
                frequency=HP_SINR_FREQ,
                voxel_size=HP_SINR_VOXSZ,
                tx_cells=self._build_tx_cells(),
                fixed_height=float(HP_SINR_TX[2]) if HP_SINR_TX else None,
            )
            sinr_tensor = normalize_sinr_tensor(mapper.compute_sinr_map())

        rows, cols = label_map.shape
        summary = summarize_sinr_tensor(
            sinr_tensor,
            (rows, cols),
            self.rx_zone,
            mask_aggregate_maps_to_rx=False,
        )

        matrices, pair_rows, zone_rows = self._layout_matrices(obj_mgr)
        score_breakdown = compute_final_score(
            summary["throughput_db"],
            obj_mgr,
            self.rel_mgr,
            rows,
            cols,
            zone_mgr=self.zone_mgr,
        )
        score_breakdown["zone_raw"] = score_zone_norm(obj_mgr, self.zone_mgr) if self.zone_mgr is not None else 0.0
        score_breakdown["intent_raw"] = _normalized_intent_cost(obj_mgr, self.rel_mgr)

        evaluation = {
            "map_hash": map_hash,
            "sinr_linear": sinr_tensor,
            "tx_median_db": summary["tx_median_db"],
            "tx_max_db": summary["tx_max_db"],
            "throughput_db": summary["throughput_db"],
            "max_throughput_db": summary["max_throughput_db"],
            "agg_median_linear": summary["agg_median_linear"],
            "agg_max_linear": summary["agg_max_linear"],
            "agg_std_db": summary["agg_std_db"],
            "agg_std_mean_db": summary["agg_std_mean_db"],
            "score_breakdown": score_breakdown,
            "matrices": matrices,
            "pair_rows": pair_rows,
            "zone_rows": zone_rows,
            "evaluation_ms": (time.perf_counter() - eval_started) * 1000.0,
        }
        if self._is_morpheus_mode():
            evaluation["heuristic_breakdown"] = self._morpheus_heuristic(
                obj_mgr,
                set(obj_mgr.oids),
                len(obj_mgr.oids),
                len(obj_mgr.oids),
                active_oids=list(obj_mgr.oids),
            )
        self._eval_cache[map_hash] = evaluation
        return evaluation

    def _objective_value(self, evaluation: dict) -> float:
        if self._is_morpheus_mode():
            return float(evaluation["score_breakdown"]["score"])
        return float(evaluation["throughput_db"])

    def _search_objective(self, state: dict) -> float:
        if self._is_morpheus_mode():
            return float(state.get("search_metrics", {}).get("score", 0.0))
        return self._objective_value(state["evaluation"])

    def _final_rank_key(self, evaluation: dict) -> tuple[float, float, float, float]:
        if self._is_morpheus_mode():
            heuristic = evaluation.get("heuristic_breakdown", {}).get("score", 0.0)
            return (
                float(evaluation["throughput_db"]),
                float(evaluation["max_throughput_db"]),
                float(-evaluation["agg_std_mean_db"]),
                float(heuristic),
            )
        return (
            float(evaluation["throughput_db"]),
            float(evaluation["max_throughput_db"]),
            float(-evaluation["agg_std_mean_db"]),
            float(evaluation["score_breakdown"]["score"]),
        )

    def _proposal_objective_value(self, evaluation: dict) -> float:
        if self._is_morpheus_mode():
            return float(evaluation["throughput_db"])
        return self._objective_value(evaluation)

    def _current_anchor(self, obj_mgr: ObjectManager, oid: int) -> tuple[int, int]:
        cells = list(obj_mgr.cells_at(oid))
        if not cells:
            return (0, 0)
        return (min(r for r, _ in cells), min(c for _, c in cells))

    def _candidate_relative_cells(
        self,
        *,
        state_map: np.ndarray,
        oid: int,
        angle: int,
    ) -> list[tuple[int, int]]:
        rows, cols = state_map.shape
        cells = np.argwhere(state_map == oid)
        if cells.size == 0:
            return []

        single_map = np.zeros((rows, cols), dtype=np.int32)
        single_map[cells[:, 0], cells[:, 1]] = oid
        single_mgr = ObjectManager(single_map)
        base_cells = single_mgr.cells_at(oid)
        if angle and not single_mgr.try_rotate_angle(oid, angle, base_cells):
            return []

        rotated_cells = list(single_mgr.cells_at(oid))
        if not rotated_cells:
            return []
        anchor = self._current_anchor(single_mgr, oid)
        return sorted((int(r - anchor[0]), int(c - anchor[1])) for r, c in rotated_cells)

    def _placement_mask(
        self,
        *,
        state_map: np.ndarray,
        oid: int,
        angle: int,
    ) -> np.ndarray:
        rows, cols = state_map.shape
        mask = np.full((rows, cols), -1, dtype=np.int8)
        rel_cells = self._candidate_relative_cells(state_map=state_map, oid=oid, angle=angle)
        if not rel_cells:
            return mask

        max_r = max(r for r, _ in rel_cells)
        max_c = max(c for _, c in rel_cells)
        anchor_rows = rows - max_r
        anchor_cols = cols - max_c
        if anchor_rows <= 0 or anchor_cols <= 0:
            return mask

        base_map = np.array(state_map, dtype=np.int32, copy=True)
        base_map[base_map == oid] = 0
        occupied = (base_map > 0).astype(np.int16, copy=False)

        collision_counts = np.zeros((anchor_rows, anchor_cols), dtype=np.int16)
        friend_counts = np.zeros((anchor_rows, anchor_cols), dtype=np.int16)
        enemy_counts = np.zeros((anchor_rows, anchor_cols), dtype=np.int16)

        zm = self.zone_mgr.get_map(oid) if self.zone_mgr is not None else None
        friend_map = None
        enemy_map = None
        if zm is not None and zm.shape == (rows, cols):
            friend_map = (zm == 1).astype(np.int16, copy=False)
            enemy_map = (zm == -1).astype(np.int16, copy=False)

        for dr, dc in rel_cells:
            collision_counts += occupied[dr:dr + anchor_rows, dc:dc + anchor_cols]
            if friend_map is not None:
                friend_counts += friend_map[dr:dr + anchor_rows, dc:dc + anchor_cols]
            if enemy_map is not None:
                enemy_counts += enemy_map[dr:dr + anchor_rows, dc:dc + anchor_cols]

        local_mask = np.zeros((anchor_rows, anchor_cols), dtype=np.int8)
        invalid = collision_counts > 0
        if enemy_map is not None:
            invalid |= enemy_counts > 0
            local_mask[(~invalid) & (friend_counts > 0)] = 1
        local_mask[invalid] = -1
        mask[:anchor_rows, :anchor_cols] = local_mask
        return mask

    def _mask_value(self, mask: np.ndarray | None, anchor: tuple[int, int]) -> int:
        if mask is None:
            return -1
        r, c = int(anchor[0]), int(anchor[1])
        if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]:
            return int(mask[r, c])
        return -1

    def _draw_mask_candidate(
        self,
        *,
        mask_by_angle: dict[int, np.ndarray],
        target_value: int,
        seen: set[tuple[tuple[int, int], int]],
        source: str,
    ) -> dict | None:
        candidate_angles = [
            angle
            for angle, mask in mask_by_angle.items()
            if np.any(mask == target_value)
        ]
        if not candidate_angles:
            return None

        angle_order = list(candidate_angles)
        self._rng.shuffle(angle_order)
        for angle in angle_order:
            coords = np.argwhere(mask_by_angle[angle] == target_value)
            if coords.size == 0:
                continue
            for idx in self._rng.permutation(len(coords)):
                anchor = (int(coords[idx][0]), int(coords[idx][1]))
                key = (anchor, int(angle))
                if key in seen:
                    continue
                return {
                    "source": source,
                    "anchor": anchor,
                    "angle": int(angle),
                    "mask_value": int(target_value),
                }
        return None

    def _apply_candidate(
        self,
        *,
        state_map: np.ndarray,
        oid: int,
        anchor: tuple[int, int],
        angle: int,
    ) -> tuple[ObjectManager | None, tuple[int, int] | None, str]:
        work_map = np.array(state_map, dtype=np.int32, copy=True)
        rows, cols = work_map.shape
        cells = np.argwhere(work_map == oid)
        if cells.size == 0:
            return None, None, "OID_NOT_FOUND"

        work_map[work_map == oid] = 0
        single_map = np.zeros((rows, cols), dtype=np.int32)
        single_map[cells[:, 0], cells[:, 1]] = oid
        single_mgr = ObjectManager(single_map)
        base_cells = single_mgr.cells_at(oid)
        if angle:
            if not single_mgr.try_rotate_angle(oid, angle, base_cells):
                return None, None, "ROT_FAIL"

        rotated_anchor = self._current_anchor(single_mgr, oid)
        dr = int(anchor[0] - rotated_anchor[0])
        dc = int(anchor[1] - rotated_anchor[1])
        if not single_mgr.try_move(oid, dr, dc):
            return None, None, "MOVE_FAIL"

        obj_map = single_mgr.build_current_map()
        if np.any((work_map > 0) & (obj_map > 0)):
            return None, None, "COLLISION"

        merged = work_map
        merged[obj_map > 0] = oid
        new_mgr = ObjectManager(merged)
        return new_mgr, self._current_anchor(new_mgr, oid), "OK"

    def _generate_candidates(
        self,
        *,
        state_map: np.ndarray,
        obj_mgr: ObjectManager,
        oid: int,
        attempt_idx: int,
    ) -> list[dict]:
        current_anchor = self._current_anchor(obj_mgr, oid)
        candidate_angles = sorted(set([0, *ROTATION_CHOICES]))
        mask_by_angle = {
            int(angle): self._placement_mask(
                state_map=state_map,
                oid=oid,
                angle=int(angle),
            )
            for angle in candidate_angles
        }
        stay_mask_value = self._mask_value(mask_by_angle.get(0), current_anchor)
        candidates = [
            {
                "source": "stay",
                "anchor": current_anchor,
                "angle": 0,
                "mask_value": stay_mask_value,
            }
        ]
        seen = {(current_anchor, 0)}
        memory_entries = self._candidate_memory.get(oid, [])
        memory_quota = min(len(memory_entries), max(1, self.config.samples_per_object // 2))
        jitter = max(1, 4 - min(attempt_idx, 3))

        for entry in memory_entries[:memory_quota]:
            anchor = (
                int(entry["anchor_row"]) + int(self._rng.integers(-jitter, jitter + 1)),
                int(entry["anchor_col"]) + int(self._rng.integers(-jitter, jitter + 1)),
            )
            angle = int(entry["angle_deg"])
            mask_value = self._mask_value(mask_by_angle.get(angle), anchor)
            if (anchor, angle) in seen:
                continue
            if mask_value < 0:
                continue
            candidates.append(
                {
                    "source": "memory_best" if mask_value > 0 else "memory_neutral",
                    "anchor": anchor,
                    "angle": angle,
                    "mask_value": mask_value,
                }
            )
            seen.add((anchor, angle))

        max_random = self.config.samples_per_object
        while len(candidates) < max_random + 1:
            candidate = self._draw_mask_candidate(
                mask_by_angle=mask_by_angle,
                target_value=1,
                seen=seen,
                source="mask_best",
            )
            if candidate is None:
                candidate = self._draw_mask_candidate(
                    mask_by_angle=mask_by_angle,
                    target_value=0,
                    seen=seen,
                    source="mask_neutral",
                )
            if candidate is None:
                break
            candidates.append(candidate)
            seen.add((candidate["anchor"], candidate["angle"]))
        return candidates

    def _initial_fixed_oids(self, impactful_oids: list[int]) -> set[int]:
        return set()

    def _save_static_attempt_data(self, attempt_dir: str, impactful_counts: dict[int, int]):
        matrices_dir = os.path.join(attempt_dir, "matrices")
        scores_dir = os.path.join(attempt_dir, "scores")
        static_matrices = self._static_relation_matrices(self.base_obj_mgr.oids)
        for name, matrix in static_matrices.items():
            self._write_matrix_csv(
                os.path.join(matrices_dir, f"{name}.csv"),
                matrix,
                self.base_obj_mgr.oids,
            )
            np.save(os.path.join(matrices_dir, f"{name}.npy"), matrix)
        if self.zone_mgr is not None:
            np.save(os.path.join(matrices_dir, "zone_maps.npy"), self.zone_mgr.zone_maps)
        impactful_rows = [
            {"oid": oid, "impact_count": impactful_counts.get(oid, 0), "locked": int(oid in self.locked_oids)}
            for oid in self.base_obj_mgr.oids
        ]
        self._write_csv(
            os.path.join(scores_dir, "impactful_objects.csv"),
            ["oid", "impact_count", "locked"],
            impactful_rows,
        )

    def _proposal_score_row(self, proposal: LayoutProposal, objective: float) -> dict:
        score = proposal.evaluation["score_breakdown"]
        heuristic = proposal.evaluation.get("heuristic_breakdown", {})
        return {
            "attempt": proposal.attempt,
            "rank": proposal.rank,
            "map_hash": proposal.map_hash,
            "throughput_median_db": f"{proposal.evaluation['throughput_db']:.6f}",
            "throughput_max_db": f"{proposal.evaluation['max_throughput_db']:.6f}",
            "final_score": f"{score['score']:.6f}",
            "intent_raw": f"{score['intent_raw']:.6f}",
            "intent_norm": f"{score['C_norm']:.6f}",
            "object_relationship_score": f"{score['C_norm']:.6f}",
            "zone_norm": f"{score['Zone_norm']:.6f}",
            "location_affinity_score": f"{score['Zone_norm']:.6f}",
            "churn_norm": f"{score['Churn_norm']:.6f}",
            "churn_score": f"{score['Churn_norm']:.6f}",
            "churn_raw": f"{score['churn_raw']:.6f}",
            "objective": f"{objective:.6f}",
            "agg_std_mean_db": f"{proposal.evaluation['agg_std_mean_db']:.6f}",
            "heuristic_score": f"{heuristic.get('score', 0.0):.6f}" if heuristic else "",
            "heuristic_zone_pref": f"{heuristic.get('zone_pref', 0.0):.6f}" if heuristic else "",
            "heuristic_friend_pref": f"{heuristic.get('friend_pref', 0.0):.6f}" if heuristic else "",
            "heuristic_enemy_pref": f"{heuristic.get('enemy_pref', 0.0):.6f}" if heuristic else "",
            "heuristic_churn_pref": f"{heuristic.get('churn_pref', 0.0):.6f}" if heuristic else "",
            "heuristic_path_clearance": f"{heuristic.get('path_clearance_pref', 0.0):.6f}" if heuristic else "",
            "path_overlap_total_voxels": int(heuristic.get("path_overlap_total_voxels", 0)) if heuristic else "",
            "path_overlap_unique_voxels": int(heuristic.get("path_overlap_unique_voxels", 0)) if heuristic else "",
            "path_overlap_pair_count": int(heuristic.get("path_overlap_pair_count", 0)) if heuristic else "",
            "mode": self.mode,
            "tx_count": len(self._build_tx_cells()),
        }

    def _session_stats_row(self, attempt_idx: int, evaluation: dict, attempt_dir: str, label_map: np.ndarray) -> dict:
        score = evaluation.get("score_breakdown", {})
        displacement = compute_zone_displacement(ObjectManager(label_map), self.zone_mgr)
        return {
            "ATTEMPT NUMBER": int(attempt_idx),
            "CHURN SCORE": f"{float(score.get('Churn_norm', 0.0)):.6f}",
            "OBJECT ZONE SCORE": f"{float(score.get('Zone_norm', 0.0)):.6f}",
            "OBJECT RELATIONSHIP SCORE": f"{float(score.get('C_norm', 0.0)):.6f}",
            "THROUGHPUT": f"{float(evaluation.get('throughput_db', 0.0)):.6f}",
            "CHURN RAW": f"{float(score.get('churn_raw', 0.0)):.6f}",
            "MAX THROUGHPUT": f"{float(evaluation.get('max_throughput_db', 0.0)):.6f}",
            "FINAL SCORE": f"{float(score.get('score', 0.0)):.6f}",
            "displacement": f"{float(displacement):.6f}",
            "ATTEMPT FOLDER": attempt_dir,
        }

    def _blackbox_decision_rows(self, attempt_candidate_rows: list[dict], proposal: LayoutProposal) -> list[dict]:
        chosen_by_oid = {
            int(oid): (
                int(transform.get("anchor_row", 0)),
                int(transform.get("anchor_col", 0)),
                int(transform.get("angle_deg", 0)),
            )
            for oid, transform in proposal.transforms.items()
        }
        rows: list[dict] = []
        for row in attempt_candidate_rows:
            oid_raw = row.get("oid", "")
            chosen = 0
            if oid_raw not in ("", None):
                oid = int(oid_raw)
                target = chosen_by_oid.get(oid)
                if target is not None:
                    row_anchor = int(row.get("actual_anchor_row") or row.get("anchor_row") or 0)
                    col_anchor = int(row.get("actual_anchor_col") or row.get("anchor_col") or 0)
                    angle = int(row.get("angle_deg") or 0)
                    chosen = int((row_anchor, col_anchor, angle) == target and row.get("status") == "accepted")
            rows.append(
                {
                    "attempt": row.get("attempt", ""),
                    "depth": row.get("depth", ""),
                    "oid": row.get("oid", ""),
                    "beam_index": row.get("beam_index", ""),
                    "candidate_index": row.get("candidate_index", ""),
                    "source": row.get("source", ""),
                    "status": row.get("status", ""),
                    "anchor_row": row.get("actual_anchor_row") or row.get("anchor_row", ""),
                    "anchor_col": row.get("actual_anchor_col") or row.get("anchor_col", ""),
                    "angle_deg": row.get("angle_deg", ""),
                    "throughput": row.get("throughput_median_db", ""),
                    "max_throughput": row.get("throughput_max_db", ""),
                    "objective": row.get("objective", ""),
                    "chosen": chosen,
                    "map_hash": row.get("map_hash", ""),
                    "prune_reason": row.get("prune_reason", ""),
                }
            )
        return rows

    def _morpheus_decision_rows(self, proposal_rows: list[dict], chosen_rank: int) -> list[dict]:
        rows: list[dict] = []
        for row in proposal_rows:
            rank = int(row.get("rank", 0) or 0)
            rows.append(
                {
                    "recommendation_rank": rank,
                    "throughput": row.get("throughput_median_db", ""),
                    "max_throughput": row.get("throughput_max_db", ""),
                    "churn_score": row.get("churn_score", row.get("churn_norm", "")),
                    "object_relationship_score": row.get("object_relationship_score", row.get("intent_norm", "")),
                    "location_affinity_score": row.get("location_affinity_score", row.get("zone_norm", "")),
                    "final_score": row.get("final_score", ""),
                    "heuristic_score": row.get("heuristic_score", ""),
                    "chosen": int(rank == int(chosen_rank)),
                    "map_hash": row.get("map_hash", ""),
                }
            )
        return rows

    def _attempt_timing_rows(
        self,
        *,
        attempt_idx: int,
        attempt_candidate_rows: list[dict],
        attempt_runtime_ms: float,
        proposal_timing_rows: list[dict],
    ) -> list[dict]:
        ref = f"attempt_{int(attempt_idx)}"
        rows = [
            self._timing_row(
                scope="attempt",
                reference=ref,
                stage="attempt_total",
                runtime_ms=attempt_runtime_ms,
                details=f"candidates={len(attempt_candidate_rows)}",
            )
        ]
        for row in attempt_candidate_rows:
            cand_ref = (
                f"attempt_{row.get('attempt', attempt_idx)}"
                f"_depth_{row.get('depth', '')}"
                f"_oid_{row.get('oid', '')}"
                f"_cand_{row.get('candidate_index', '')}"
            )
            tensor_ms = row.get("tensor_rebuild_ms", "")
            if tensor_ms not in ("", None):
                rows.append(
                    self._timing_row(
                        scope="candidate",
                        reference=cand_ref,
                        stage="tensor_rebuild",
                        runtime_ms=float(tensor_ms),
                        details=f"map_hash={row.get('map_hash', '')}",
                    )
                )
            retrace_ms = row.get("impactful_retrace_ms", "")
            if retrace_ms not in ("", None):
                rows.append(
                    self._timing_row(
                        scope="candidate",
                        reference=cand_ref,
                        stage="impactful_retrace",
                        runtime_ms=float(retrace_ms),
                        details=f"perturbed_pairs={row.get('perturbed_pairs', '')}",
                    )
                )
        rows.extend(proposal_timing_rows)
        return rows

    def _write_attempt_exports(self, attempt_dir: str, proposal: LayoutProposal, timing_rows: list[dict]):
        obj_mgr = ObjectManager(proposal.label_map)
        np.save(os.path.join(attempt_dir, "best_label_map.npy"), proposal.label_map)
        np.save(os.path.join(attempt_dir, "best_voxel_tensor.npy"), reconstruct_3d_tensor(obj_mgr, self.original_tensor))
        with open(os.path.join(attempt_dir, "best_transforms.json"), "w", encoding="utf-8") as fh:
            json.dump(proposal.transforms, fh, indent=2)
        write_relation_matrix_csv(os.path.join(attempt_dir, "Object relations matrix.csv"), self.rel_mgr)
        self._write_csv(
            os.path.join(attempt_dir, "Churn.csv"),
            ["CLUSTER ID", "CHURN FROM SESSION START"],
            build_churn_rows(obj_mgr),
        )
        self._write_csv(
            os.path.join(attempt_dir, "Location affinity.csv"),
            [
                "CLUSTER ID",
                "TOTAL VOXELS",
                "TOTAL VOXELS IN FRIEND ZONE",
                "TOTAL VOXELS IN ENEMY ZONE",
                "TOTAL VOXELS IN NEUTRAL ZONE",
            ],
            build_location_affinity_rows(obj_mgr, self.zone_mgr),
        )
        export_sinr_bundle(attempt_dir, proposal.evaluation, *proposal.label_map.shape)
        if timing_rows:
            self._write_csv(
                os.path.join(attempt_dir, "timings.csv"),
                ["scope", "reference", "stage", "runtime_ms", "details"],
                timing_rows,
            )

    def _save_proposal(
        self,
        proposal_dir: str,
        proposal: LayoutProposal,
        *,
        decision_rows: list[dict] | None = None,
        timing_rows: list[dict] | None = None,
    ):
        save_started = time.perf_counter()
        os.makedirs(proposal_dir, exist_ok=True)
        label_map = proposal.label_map
        evaluation = proposal.evaluation
        obj_mgr = ObjectManager(label_map)
        tensor3d = reconstruct_3d_tensor(obj_mgr, self.original_tensor)

        np.save(os.path.join(proposal_dir, "label_map.npy"), label_map)
        np.save(os.path.join(proposal_dir, "voxel_tensor.npy"), tensor3d)
        np.save(os.path.join(proposal_dir, "sinr_linear.npy"), evaluation["sinr_linear"])
        np.save(os.path.join(proposal_dir, "sinr_db.npy"), 10.0 * np.log10(np.maximum(evaluation["sinr_linear"], 1e-12)))
        np.save(os.path.join(proposal_dir, "agg_median_linear.npy"), evaluation["agg_median_linear"])
        np.save(os.path.join(proposal_dir, "agg_max_linear.npy"), evaluation["agg_max_linear"])
        np.save(os.path.join(proposal_dir, "agg_std_db.npy"), evaluation["agg_std_db"])
        export_started = time.perf_counter()
        export_sinr_bundle(proposal_dir, evaluation, *label_map.shape)
        export_ms = (time.perf_counter() - export_started) * 1000.0

        with open(os.path.join(proposal_dir, "score_breakdown.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    **proposal.evaluation["score_breakdown"],
                    "heuristic_breakdown": proposal.evaluation.get("heuristic_breakdown", {}),
                    "throughput_median_db": proposal.evaluation["throughput_db"],
                    "throughput_max_db": proposal.evaluation["max_throughput_db"],
                    "agg_std_mean_db": proposal.evaluation["agg_std_mean_db"],
                    "map_hash": proposal.map_hash,
                    "mode": self.mode,
                    "transforms": proposal.transforms,
                },
                fh,
                indent=2,
            )

        self._write_csv(
            os.path.join(proposal_dir, "tx_summary.csv"),
            ["tx_index", "median_db", "max_db"],
            [
                {"tx_index": idx + 1, "median_db": f"{med:.6f}", "max_db": f"{mx:.6f}"}
                for idx, (med, mx) in enumerate(zip(evaluation["tx_median_db"], evaluation["tx_max_db"]))
            ],
        )
        self._write_csv(
            os.path.join(proposal_dir, "zone_summary.csv"),
            ["oid", "centroid_row", "centroid_col", "zone_value", "zone_label"],
            evaluation["zone_rows"],
        )
        self._write_csv(
            os.path.join(proposal_dir, "intent_pairs.csv"),
            ["oid_a", "oid_b", "relation", "relation_label", "distance", "directed_cost", "signed_cost"],
            evaluation["pair_rows"],
        )
        self._write_csv(
            os.path.join(proposal_dir, "score_breakdown.csv"),
            [
                "throughput_median_db",
                "throughput_max_db",
                "final_score",
                "intent_raw",
                "intent_norm",
                "object_relationship_score",
                "zone_norm",
                "location_affinity_score",
                "churn_norm",
                "churn_raw",
                "agg_std_mean_db",
                "heuristic_score",
                "heuristic_zone_pref",
                "heuristic_friend_pref",
                "heuristic_enemy_pref",
                "heuristic_churn_pref",
                "heuristic_path_clearance",
                "path_overlap_total_voxels",
                "path_overlap_unique_voxels",
                "path_overlap_pair_count",
            ],
            [
                {
                    "throughput_median_db": f"{evaluation['throughput_db']:.6f}",
                    "throughput_max_db": f"{evaluation['max_throughput_db']:.6f}",
                    "final_score": f"{evaluation['score_breakdown']['score']:.6f}",
                    "intent_raw": f"{evaluation['score_breakdown']['intent_raw']:.6f}",
                    "intent_norm": f"{evaluation['score_breakdown']['C_norm']:.6f}",
                    "object_relationship_score": f"{evaluation['score_breakdown']['C_norm']:.6f}",
                    "zone_norm": f"{evaluation['score_breakdown']['Zone_norm']:.6f}",
                    "location_affinity_score": f"{evaluation['score_breakdown']['Zone_norm']:.6f}",
                    "churn_norm": f"{evaluation['score_breakdown']['Churn_norm']:.6f}",
                    "churn_raw": f"{evaluation['score_breakdown']['churn_raw']:.6f}",
                    "agg_std_mean_db": f"{evaluation['agg_std_mean_db']:.6f}",
                    "heuristic_score": f"{evaluation.get('heuristic_breakdown', {}).get('score', 0.0):.6f}",
                    "heuristic_zone_pref": f"{evaluation.get('heuristic_breakdown', {}).get('zone_pref', 0.0):.6f}",
                    "heuristic_friend_pref": f"{evaluation.get('heuristic_breakdown', {}).get('friend_pref', 0.0):.6f}",
                    "heuristic_enemy_pref": f"{evaluation.get('heuristic_breakdown', {}).get('enemy_pref', 0.0):.6f}",
                    "heuristic_churn_pref": f"{evaluation.get('heuristic_breakdown', {}).get('churn_pref', 0.0):.6f}",
                    "heuristic_path_clearance": f"{evaluation.get('heuristic_breakdown', {}).get('path_clearance_pref', 0.0):.6f}",
                    "path_overlap_total_voxels": int(evaluation.get("heuristic_breakdown", {}).get("path_overlap_total_voxels", 0)),
                    "path_overlap_unique_voxels": int(evaluation.get("heuristic_breakdown", {}).get("path_overlap_unique_voxels", 0)),
                    "path_overlap_pair_count": int(evaluation.get("heuristic_breakdown", {}).get("path_overlap_pair_count", 0)),
                }
            ],
        )

        for name, matrix in evaluation["matrices"].items():
            self._write_matrix_csv(os.path.join(proposal_dir, f"{name}.csv"), matrix, obj_mgr.oids)
            np.save(os.path.join(proposal_dir, f"{name}.npy"), matrix)

        with open(os.path.join(proposal_dir, "transforms.json"), "w", encoding="utf-8") as fh:
            json.dump(proposal.transforms, fh, indent=2)

        write_relation_matrix_csv(os.path.join(proposal_dir, "Object relations matrix.csv"), self.rel_mgr)
        self._write_csv(
            os.path.join(proposal_dir, "Churn.csv"),
            ["CLUSTER ID", "CHURN FROM SESSION START"],
            build_churn_rows(obj_mgr),
        )
        self._write_csv(
            os.path.join(proposal_dir, "Location affinity.csv"),
            [
                "CLUSTER ID",
                "TOTAL VOXELS",
                "TOTAL VOXELS IN FRIEND ZONE",
                "TOTAL VOXELS IN ENEMY ZONE",
                "TOTAL VOXELS IN NEUTRAL ZONE",
            ],
            build_location_affinity_rows(obj_mgr, self.zone_mgr),
        )
        if decision_rows:
            self._write_csv(
                os.path.join(proposal_dir, "decisions.csv"),
                self._fieldnames_from_rows(decision_rows),
                decision_rows,
            )
        if self._adaptive_change_rows:
            self._write_csv(
                os.path.join(proposal_dir, "Friendship Enmity Changes.csv"),
                self._fieldnames_from_rows(
                    self._adaptive_change_rows,
                    preferred=[
                        "change_type",
                        "oid_a",
                        "oid_b",
                        "old_relation",
                        "new_relation",
                        "oid",
                        "summary",
                        "trigger",
                        "rationale",
                    ],
                ),
                self._adaptive_change_rows,
            )

        proposal_timing_rows = list(timing_rows or [])
        proposal_timing_rows.extend(
            [
                self._timing_row(
                    scope="recommendation",
                    reference=os.path.basename(proposal_dir),
                    stage="layout_evaluation",
                    runtime_ms=float(evaluation.get("evaluation_ms", 0.0)),
                    details=f"map_hash={proposal.map_hash}",
                ),
                self._timing_row(
                    scope="recommendation",
                    reference=os.path.basename(proposal_dir),
                    stage="sinr_map_export",
                    runtime_ms=export_ms,
                    details=f"tx_count={len(evaluation.get('tx_median_db', []))}",
                ),
                self._timing_row(
                    scope="recommendation",
                    reference=os.path.basename(proposal_dir),
                    stage="recommendation_save_total",
                    runtime_ms=(time.perf_counter() - save_started) * 1000.0,
                    details=f"rank={proposal.rank}",
                ),
            ]
        )
        self._write_csv(
            os.path.join(proposal_dir, "timings.csv"),
            ["scope", "reference", "stage", "runtime_ms", "details"],
            proposal_timing_rows,
        )

    def _update_memory(self, proposals: list[LayoutProposal]):
        for proposal in proposals:
            for oid, transform in proposal.transforms.items():
                mem = self._candidate_memory.setdefault(int(oid), [])
                mem.append(
                    {
                        "anchor_row": int(transform["anchor_row"]),
                        "anchor_col": int(transform["anchor_col"]),
                        "angle_deg": int(transform["angle_deg"]),
                        "objective": float(transform["objective"]),
                    }
                )
                mem.sort(key=lambda item: item["objective"], reverse=True)
                del mem[6:]

    def run(self) -> dict:
        run_timer = time.perf_counter()
        self._log(f"Session folder: {self.session_dir}")
        baseline_tensor_started = time.perf_counter()
        baseline_tensor = self._tensor_for_obj_mgr(self.base_obj_mgr)
        baseline_tensor_ms = (time.perf_counter() - baseline_tensor_started) * 1000.0
        self.runtime_logger.log(
            tab=self.mode,
            tool="impactful_finder",
            stage="baseline_tensor",
            runtime_ms=baseline_tensor_ms,
            details=f"shape={baseline_tensor.shape}",
        )
        self._log(f"Baseline tensor rebuilt in {baseline_tensor_ms:.1f}ms")

        baseline_impactful = self._impactful_trace_from_tensor(
            baseline_tensor,
            geometry_cache_key=self._geometry_cache_key(self._map_hash(self.base_label_map)),
            details=f"baseline_oids={len(self.base_obj_mgr.oids)}",
        )
        self._baseline_path_stats = self._path_overlap_stats(baseline_impactful)
        impactful_counts = {
            int(oid): int(count)
            for oid, count in baseline_impactful.get("aggregate_counts", {}).items()
        }
        self._baseline_impactful_counts = dict(impactful_counts)
        impactful_oids, baseline_overlap_total, impactful_summary = self._impactful_working_set(
            baseline_impactful,
            set(),
            fallback_when_empty=True,
        )
        total_depth = max(
            1,
            len([oid for oid in self.base_obj_mgr.oids if oid not in self.locked_oids]),
        )
        initial_fixed = self._initial_fixed_oids(impactful_oids)
        self._log(
            "Baseline path overlap: "
            f"total={self._baseline_path_stats['total_overlap_voxels']} "
            f"unique={self._baseline_path_stats['unique_overlap_voxels']} "
            f"pairs={self._baseline_path_stats['hit_pair_count']}/{self._baseline_path_stats['pair_count']}"
        )
        self._log(
            f"Initial impactful working set: {impactful_summary} | overlap={baseline_overlap_total}"
        )

        if any(impactful_counts.get(oid, 0) > 0 for oid in impactful_oids):
            self._log(
                "Impactful movable objects: "
                + ", ".join(f"{oid}({impactful_counts.get(oid, 0)})" for oid in impactful_oids)
            )
        else:
            self._log("Impactful finder returned no movable objects; falling back to all unlocked objects.")

        base_hash = self._map_hash(self.base_label_map)
        base_eval = self._evaluate_layout(self.base_label_map)
        base_search_metrics = (
            self._morpheus_heuristic(
                self.base_obj_mgr,
                set(self.base_obj_mgr.oids) - set(impactful_oids),
                0,
                total_depth,
                impactful_analysis=baseline_impactful,
                active_oids=impactful_oids,
            )
            if self._is_morpheus_mode()
            else None
        )
        if base_search_metrics is not None:
            base_eval = {**base_eval, "heuristic_breakdown": dict(base_search_metrics)}
        baseline = LayoutProposal(
            attempt=0,
            rank=1,
            map_hash=base_hash,
            label_map=np.array(self.base_label_map, copy=True),
            evaluation=base_eval,
            transforms={
                oid: {
                    "anchor_row": int(self._current_anchor(self.base_obj_mgr, oid)[0]),
                    "anchor_col": int(self._current_anchor(self.base_obj_mgr, oid)[1]),
                    "angle_deg": 0,
                    "source": "baseline",
                    "objective": base_search_metrics.get("score", self._objective_value(base_eval))
                    if self._is_morpheus_mode()
                    else self._objective_value(base_eval),
                }
                for oid in impactful_oids
            },
            fixed_oids=set(self.base_obj_mgr.oids) - set(impactful_oids),
        )

        all_attempt_proposals: list[LayoutProposal] = [baseline]
        baseline_dir = os.path.join(self.session_dir, "baseline")
        self._save_proposal(baseline_dir, baseline)
        session_stats_rows: list[dict] = []
        best_attempt_idx = 0
        best_attempt_throughput = float("-inf")

        for attempt_idx in range(1, self.config.attempts + 1):
            if self.stop_flag:
                self._log("Search stopped before next attempt.")
                break
            if self.attempt_start_callback is not None:
                if not self.attempt_start_callback(attempt_idx, self.config.attempts):
                    self._log(f"Attempt {attempt_idx} aborted before spending a life.")
                    break

            attempt_dir = self.session.new_attempt_dir()
            self._save_static_attempt_data(attempt_dir, impactful_counts)
            attempt_logs_start = len(self._log_lines)
            self._log(f"Attempt {attempt_idx}/{self.config.attempts} started.")
            attempt_timer = time.perf_counter()

            beam = [
                {
                    "label_map": np.array(self.base_label_map, copy=True),
                    "obj_mgr": ObjectManager(self.base_label_map),
                    "evaluation": base_eval,
                    "search_metrics": dict(base_search_metrics) if base_search_metrics is not None else None,
                    "transforms": dict(baseline.transforms),
                    "fixed_oids": set(initial_fixed),
                    "map_hash": base_hash,
                    "tensor": np.array(baseline_tensor, copy=True),
                    "impactful_analysis": baseline_impactful,
                    "pending_oids": list(impactful_oids),
                    "zone_violations": set(self._enemy_zone_violations(self.base_obj_mgr, self._frozen_oids(initial_fixed))),
                    "deferred_oids": {},
                }
            ]
            attempt_candidate_rows: list[dict] = []

            max_search_depth = max(1, total_depth * (2 if self._is_morpheus_mode() else 1))
            for depth in range(1, max_search_depth + 1):
                if self.stop_flag:
                    self._log("Stop requested during beam expansion.")
                    break
                active_states = sum(1 for state in beam if state.get("pending_oids"))
                if active_states == 0:
                    break
                self._log(
                    f"Attempt {attempt_idx}: depth {depth}/{max_search_depth} expanding {active_states} active beam state(s)."
                )
                next_states: list[dict] = []
                seen_hashes: set[str] = set()

                for beam_idx, state in enumerate(beam, start=1):
                    if self.stop_flag:
                        break
                    pending_oids = list(state.get("pending_oids", []))
                    if not pending_oids:
                        next_states.append(state)
                        continue
                    oid = int(pending_oids[0])
                    state_obj = state["obj_mgr"]
                    candidates = self._generate_candidates(
                        state_map=state["label_map"],
                        obj_mgr=state_obj,
                        oid=oid,
                        attempt_idx=attempt_idx,
                    )
                    self._log(
                        f"Attempt {attempt_idx} depth {depth}: beam {beam_idx}/{len(beam)} expanding OID {oid} generated {len(candidates)} candidate placements."
                    )
                    prev_zone_violations = {
                        int(v)
                        for v in (
                            state.get("zone_violations")
                            if state.get("zone_violations") is not None
                            else self._enemy_zone_violations(state_obj, self._frozen_oids(set(state["fixed_oids"])))
                        )
                    }
                    accepted_for_oid = False

                    for cand_idx, candidate in enumerate(candidates, start=1):
                        if self.stop_flag:
                            break
                        row = {
                            "attempt": attempt_idx,
                            "depth": depth,
                            "oid": oid,
                            "beam_index": beam_idx,
                            "candidate_index": cand_idx,
                            "source": candidate["source"],
                            "anchor_row": candidate["anchor"][0],
                            "anchor_col": candidate["anchor"][1],
                            "angle_deg": candidate["angle"],
                            "pending_before": ",".join(map(str, pending_oids)),
                        }
                        next_mgr, actual_anchor, status = self._apply_candidate(
                            state_map=state["label_map"],
                            oid=oid,
                            anchor=candidate["anchor"],
                            angle=candidate["angle"],
                        )
                        if next_mgr is None:
                            row.update({"status": "pruned", "prune_reason": status})
                            attempt_candidate_rows.append(row)
                            self._log(
                                f"  OID {oid} cand {cand_idx}: {candidate['source']} anchor={candidate['anchor']} angle={candidate['angle']} -> {status}"
                            )
                            continue

                        next_label_map = next_mgr.build_current_map()
                        map_hash = self._map_hash(next_label_map)
                        next_fixed = set(state["fixed_oids"])
                        next_fixed.add(oid)

                        if self._is_morpheus_mode():
                            violations = self._enemy_zone_violations(next_mgr, self._frozen_oids(next_fixed))
                            new_violations = self._new_enemy_zone_violations(
                                prev_violations=prev_zone_violations,
                                next_violations=violations,
                            )
                            if new_violations:
                                row.update(
                                    {
                                        "status": "pruned",
                                        "prune_reason": f"enemy_zone:{','.join(map(str, new_violations))}",
                                        "map_hash": map_hash,
                                        "enemy_zone_violation": ",".join(map(str, new_violations)),
                                    }
                                )
                                attempt_candidate_rows.append(row)
                                self._log(
                                    f"  OID {oid} cand {cand_idx}: rejected for new enemy-zone violation(s) by frozen objects {new_violations}"
                                )
                                continue

                        next_pending = pending_oids[1:]
                        if self._is_morpheus_mode():
                            tensor_started = time.perf_counter()
                            next_tensor = self._tensor_for_obj_mgr(next_mgr)
                            tensor_ms = (time.perf_counter() - tensor_started) * 1000.0
                            self.runtime_logger.log(
                                tab=self.mode,
                                tool="candidate_state",
                                stage="tensor_rebuild",
                                runtime_ms=tensor_ms,
                                details=f"attempt={attempt_idx} depth={depth} oid={oid} cand={cand_idx} map_hash={map_hash}",
                            )

                            next_analysis, next_pending, perturb_metrics = self._refresh_state_impactful_analysis(
                                prev_analysis=state["impactful_analysis"],
                                prev_tensor=state["tensor"],
                                next_tensor=next_tensor,
                                next_placed=next_fixed,
                                fallback_order=next_pending,
                                geometry_cache_key=self._geometry_cache_key(map_hash),
                            )
                            self.runtime_logger.log(
                                tab=self.mode,
                                tool="candidate_state",
                                stage="perturb_detect",
                                runtime_ms=perturb_metrics["perturb_ms"],
                                details=(
                                    f"attempt={attempt_idx} depth={depth} oid={oid} cand={cand_idx}"
                                    f" changed_voxels={perturb_metrics['changed_voxel_count']}"
                                    f" perturbed_pairs={len(perturb_metrics['perturbed_pairs'])}"
                                ),
                            )
                            self.runtime_logger.log(
                                tab=self.mode,
                                tool="candidate_state",
                                stage="pair_retrace",
                                runtime_ms=perturb_metrics["retrace_ms"],
                                details=(
                                    f"attempt={attempt_idx} depth={depth} oid={oid} cand={cand_idx}"
                                    f" pairs={';'.join(f'{tx}-{rx}' for tx, rx in perturb_metrics['perturbed_pairs'])}"
                                ),
                            )
                            self.runtime_logger.log(
                                tab=self.mode,
                                tool="candidate_state",
                                stage="impactful_reorder",
                                runtime_ms=perturb_metrics["reorder_ms"],
                                details=(
                                    f"attempt={attempt_idx} depth={depth} oid={oid} cand={cand_idx}"
                                    f" next_oid={(next_pending[0] if next_pending else '')}"
                                ),
                            )
                            search_metrics = self._morpheus_heuristic(
                                next_mgr,
                                set(next_mgr.oids) - set(next_pending),
                                depth,
                                total_depth,
                                impactful_analysis=next_analysis,
                                active_oids=next_pending,
                            )
                            objective = float(search_metrics["score"])
                            row.update(
                                {
                                    "status": "accepted",
                                    "prune_reason": "",
                                    "map_hash": map_hash,
                                    "actual_anchor_row": actual_anchor[0],
                                    "actual_anchor_col": actual_anchor[1],
                                    "objective": f"{objective:.6f}",
                                    "heuristic_score": f"{search_metrics['score']:.6f}",
                                    "heuristic_zone_pref": f"{search_metrics['zone_pref']:.6f}",
                                    "heuristic_friend_pref": f"{search_metrics['friend_pref']:.6f}",
                                    "heuristic_enemy_pref": f"{search_metrics['enemy_pref']:.6f}",
                                    "heuristic_churn_pref": f"{search_metrics['churn_pref']:.6f}",
                                    "heuristic_path_clearance": f"{search_metrics['path_clearance_pref']:.6f}",
                                    "path_overlap_total_voxels": int(search_metrics["path_overlap_total_voxels"]),
                                    "path_overlap_unique_voxels": int(search_metrics["path_overlap_unique_voxels"]),
                                    "path_overlap_pair_count": int(search_metrics["path_overlap_pair_count"]),
                                    "tensor_rebuild_ms": f"{tensor_ms:.6f}",
                                    "changed_voxel_count": int(perturb_metrics["changed_voxel_count"]),
                                    "perturbed_pair_count": int(len(perturb_metrics["perturbed_pairs"])),
                                    "perturbed_pairs": ";".join(
                                        f"tx{tx}_rx{rx}" for tx, rx in perturb_metrics["perturbed_pairs"]
                                    ),
                                    "impactful_retrace_ms": f"{perturb_metrics['retrace_ms']:.6f}",
                                    "impactful_next_oid": next_pending[0] if next_pending else "",
                                    "pending_after": ",".join(map(str, next_pending)),
                                }
                            )
                            attempt_candidate_rows.append(row)
                            self._log(
                                "  "
                                f"OID {oid} cand {cand_idx}: {candidate['source']} anchor={actual_anchor} angle={candidate['angle']}"
                                f" -> heuristic={objective:.3f}"
                                f" clear={search_metrics['path_clearance_pref']:.3f}"
                                f" overlap={search_metrics['path_overlap_total_voxels']}"
                                f" zone={search_metrics['zone_pref']:.3f}"
                                f" friend={search_metrics['friend_pref']:.3f}"
                                f" enemy={search_metrics['enemy_pref']:.3f}"
                                f" churn={search_metrics['churn_pref']:.3f}"
                                f" | tensor={tensor_ms:.1f}ms"
                                f" perturb={perturb_metrics['perturb_ms']:.1f}ms"
                                f" retrace={perturb_metrics['retrace_ms']:.1f}ms"
                                f" next={next_pending[0] if next_pending else '—'}"
                            )
                            if perturb_metrics["impactful_changed"]:
                                self._log(
                                    "    "
                                    f"impactful array changed: {perturb_metrics['impactful_previous']}"
                                    f" -> {perturb_metrics['impactful_current']}"
                                    f" | overlap={perturb_metrics['impactful_overlap_total_voxels']}"
                                )
                        else:
                            evaluation = self._evaluate_layout(next_label_map)
                            next_tensor = None
                            next_analysis = None
                            search_metrics = None
                            objective = self._objective_value(evaluation)
                            row.update(
                                {
                                    "status": "accepted",
                                    "prune_reason": "",
                                    "map_hash": map_hash,
                                    "actual_anchor_row": actual_anchor[0],
                                    "actual_anchor_col": actual_anchor[1],
                                    "throughput_median_db": f"{evaluation['throughput_db']:.6f}",
                                    "throughput_max_db": f"{evaluation['max_throughput_db']:.6f}",
                                    "final_score": f"{evaluation['score_breakdown']['score']:.6f}",
                                    "intent_raw": f"{evaluation['score_breakdown']['intent_raw']:.6f}",
                                    "intent_norm": f"{evaluation['score_breakdown']['C_norm']:.6f}",
                                    "object_relationship_score": f"{evaluation['score_breakdown']['C_norm']:.6f}",
                                    "zone_norm": f"{evaluation['score_breakdown']['Zone_norm']:.6f}",
                                    "location_affinity_score": f"{evaluation['score_breakdown']['Zone_norm']:.6f}",
                                    "churn_norm": f"{evaluation['score_breakdown']['Churn_norm']:.6f}",
                                    "churn_raw": f"{evaluation['score_breakdown']['churn_raw']:.6f}",
                                    "objective": f"{objective:.6f}",
                                    "agg_std_mean_db": f"{evaluation['agg_std_mean_db']:.6f}",
                                    "pending_after": ",".join(map(str, next_pending)),
                                }
                            )
                            attempt_candidate_rows.append(row)
                            self._log(
                                f"  OID {oid} cand {cand_idx}: {candidate['source']} anchor={actual_anchor} angle={candidate['angle']} -> objective={objective:.3f} throughput={evaluation['throughput_db']:.3f}dB"
                            )

                        if map_hash in seen_hashes:
                            self._log(f"  OID {oid} cand {cand_idx}: duplicate map hash {map_hash} skipped after scoring.")
                            continue
                        seen_hashes.add(map_hash)
                        transforms = dict(state["transforms"])
                        transforms[oid] = {
                            "anchor_row": int(actual_anchor[0]),
                            "anchor_col": int(actual_anchor[1]),
                            "angle_deg": int(candidate["angle"]),
                            "source": candidate["source"],
                            "objective": float(objective),
                        }
                        next_deferred = {
                            int(key): int(value)
                            for key, value in (state.get("deferred_oids", {}) or {}).items()
                            if int(key) != int(oid)
                        }
                        next_states.append(
                            {
                                "label_map": next_label_map,
                                "obj_mgr": next_mgr,
                                "evaluation": evaluation if not self._is_morpheus_mode() else None,
                                "search_metrics": search_metrics,
                                "transforms": transforms,
                                "fixed_oids": next_fixed,
                                "map_hash": map_hash,
                                "tensor": next_tensor if self._is_morpheus_mode() else None,
                                "impactful_analysis": next_analysis if self._is_morpheus_mode() else None,
                                "pending_oids": next_pending,
                                "zone_violations": set(violations) if self._is_morpheus_mode() else set(),
                                "deferred_oids": next_deferred,
                            }
                        )
                        accepted_for_oid = True

                    if self.stop_flag:
                        break
                    if not accepted_for_oid:
                        carry_state, carry_row, carry_msg = self._carry_blocked_oid_state(
                            state=state,
                            oid=oid,
                            pending_oids=pending_oids,
                            attempt_idx=attempt_idx,
                            depth=depth,
                            beam_idx=beam_idx,
                            candidates_tried=len(candidates),
                        )
                        if carry_row is not None:
                            attempt_candidate_rows.append(carry_row)
                        self._log(carry_msg)
                        if carry_state is not None:
                            carry_hash = carry_state.get("map_hash", "")
                            if carry_hash in seen_hashes:
                                self._log(
                                    f"  OID {oid}: carry-forward state {carry_hash} duplicated an existing state and was skipped."
                                )
                            else:
                                seen_hashes.add(carry_hash)
                                next_states.append(carry_state)

                if not next_states:
                    self._log(f"Attempt {attempt_idx}: no viable states after depth {depth}.")
                    break

                next_states.sort(key=self._search_objective, reverse=True)
                beam = next_states[: max(1, self.config.beam_width)]
                self._log(
                    "Attempt "
                    f"{attempt_idx}: beam pruned to "
                    + ", ".join(
                        f"{state['map_hash']}[{','.join(map(str, state.get('pending_oids', [])))}]={self._search_objective(state):.3f}"
                        for state in beam
                    )
                )

            ranked_states = sorted(beam, key=self._search_objective, reverse=True)
            if self._is_morpheus_mode():
                shortlist = ranked_states[: max(1, self.config.top_k)]
                ranked_states = []
                for shortlist_idx, state in enumerate(shortlist, start=1):
                    evaluation = self._evaluate_layout(state["label_map"])
                    if state.get("search_metrics") is not None:
                        evaluation = {**evaluation, "heuristic_breakdown": dict(state["search_metrics"])}
                    ranked_states.append({**state, "evaluation": evaluation})
                    self._log(
                        "Attempt "
                        f"{attempt_idx}: finalist {shortlist_idx}/{len(shortlist)}"
                        f" heuristic={state.get('search_metrics', {}).get('score', 0.0):.3f}"
                        f" clear={state.get('search_metrics', {}).get('path_clearance_pref', 0.0):.3f}"
                        f" overlap={state.get('search_metrics', {}).get('path_overlap_total_voxels', 0)}"
                        f" -> throughput={evaluation['throughput_db']:.3f}dB"
                        f" max={evaluation['max_throughput_db']:.3f}dB"
                        f" std={evaluation['agg_std_mean_db']:.3f}dB"
                    )
                ranked_states = sorted(
                    ranked_states,
                    key=lambda item: self._final_rank_key(item["evaluation"]),
                    reverse=True,
                )[: max(1, self.config.top_k)]
            else:
                ranked_states = ranked_states[: max(1, self.config.top_k)]

            attempt_proposals: list[LayoutProposal] = []
            proposal_rows: list[dict] = []
            for rank, state in enumerate(ranked_states, start=1):
                proposal = LayoutProposal(
                    attempt=attempt_idx,
                    rank=rank,
                    map_hash=state["map_hash"],
                    label_map=state["label_map"],
                    evaluation=state["evaluation"],
                    transforms=state["transforms"],
                    fixed_oids=state["fixed_oids"],
                )
                proposal_dir = os.path.join(attempt_dir, "recommendations", f"recommendation_{rank:02d}")
                proposal.save_dir = proposal_dir
                self._save_proposal(proposal_dir, proposal)
                proposal_rows.append(self._proposal_score_row(proposal, self._proposal_objective_value(proposal.evaluation)))
                attempt_proposals.append(proposal)
                if self._is_morpheus_mode():
                    self._log(
                        f"Attempt {attempt_idx}: proposal #{rank}"
                        f" heuristic={proposal.evaluation.get('heuristic_breakdown', {}).get('score', 0.0):.3f}"
                        f" clear={proposal.evaluation.get('heuristic_breakdown', {}).get('path_clearance_pref', 0.0):.3f}"
                        f" overlap={proposal.evaluation.get('heuristic_breakdown', {}).get('path_overlap_total_voxels', 0)}"
                        f" throughput={proposal.evaluation['throughput_db']:.3f}dB"
                        f" max={proposal.evaluation['max_throughput_db']:.3f}dB"
                        f" std={proposal.evaluation['agg_std_mean_db']:.3f}dB saved to {proposal_dir}"
                    )
                else:
                    self._log(
                        f"Attempt {attempt_idx}: proposal #{rank} objective={self._objective_value(proposal.evaluation):.3f} throughput={proposal.evaluation['throughput_db']:.3f}dB saved to {proposal_dir}"
                    )

            for proposal in attempt_proposals:
                if not proposal.save_dir:
                    continue
                if self._is_morpheus_mode():
                    decision_rows = self._morpheus_decision_rows(proposal_rows, proposal.rank)
                else:
                    decision_rows = self._blackbox_decision_rows(attempt_candidate_rows, proposal)
                if decision_rows:
                    self._write_csv(
                        os.path.join(proposal.save_dir, "decisions.csv"),
                        self._fieldnames_from_rows(decision_rows),
                        decision_rows,
                    )

            self._update_memory(attempt_proposals)
            self._session_candidate_rows.extend(attempt_candidate_rows)
            self._session_proposal_rows.extend(proposal_rows)
            all_attempt_proposals.extend(attempt_proposals)

            attempt_runtime_ms = (time.perf_counter() - attempt_timer) * 1000.0
            proposal_timing_rows = [
                self._timing_row(
                    scope="recommendation",
                    reference=os.path.basename(proposal.save_dir or f"recommendation_{proposal.rank:02d}"),
                    stage="layout_evaluation",
                    runtime_ms=float(proposal.evaluation.get("evaluation_ms", 0.0)),
                    details=f"rank={proposal.rank} map_hash={proposal.map_hash}",
                )
                for proposal in attempt_proposals
            ]
            attempt_timing_rows = self._attempt_timing_rows(
                attempt_idx=attempt_idx,
                attempt_candidate_rows=attempt_candidate_rows,
                attempt_runtime_ms=attempt_runtime_ms,
                proposal_timing_rows=proposal_timing_rows,
            )
            self._session_timing_rows.extend(attempt_timing_rows)
            if attempt_proposals:
                best_attempt_proposal = max(
                    attempt_proposals,
                    key=lambda item: self._final_rank_key(item.evaluation),
                )
                self._write_attempt_exports(attempt_dir, best_attempt_proposal, attempt_timing_rows)
                session_stats_rows.append(
                    self._session_stats_row(
                        attempt_idx,
                        best_attempt_proposal.evaluation,
                        attempt_dir,
                        best_attempt_proposal.label_map,
                    )
                )
                if float(best_attempt_proposal.evaluation.get("throughput_db", 0.0)) > best_attempt_throughput:
                    best_attempt_throughput = float(best_attempt_proposal.evaluation.get("throughput_db", 0.0))
                    best_attempt_idx = int(attempt_idx)

            self._write_csv(
                os.path.join(attempt_dir, "scores", "candidate_scores.csv"),
                [
                    "attempt",
                    "depth",
                    "oid",
                    "beam_index",
                    "candidate_index",
                    "source",
                    "status",
                    "prune_reason",
                    "pending_before",
                    "pending_after",
                    "anchor_row",
                    "anchor_col",
                    "angle_deg",
                    "actual_anchor_row",
                    "actual_anchor_col",
                    "map_hash",
                    "throughput_median_db",
                    "throughput_max_db",
                    "final_score",
                    "intent_raw",
                    "intent_norm",
                    "zone_norm",
                    "object_relationship_score",
                    "location_affinity_score",
                    "churn_norm",
                    "churn_raw",
                    "objective",
                    "agg_std_mean_db",
                    "heuristic_score",
                    "heuristic_zone_pref",
                    "heuristic_friend_pref",
                    "heuristic_enemy_pref",
                    "heuristic_churn_pref",
                    "heuristic_path_clearance",
                    "path_overlap_total_voxels",
                    "path_overlap_unique_voxels",
                    "path_overlap_pair_count",
                    "enemy_zone_violation",
                    "tensor_rebuild_ms",
                    "changed_voxel_count",
                    "perturbed_pair_count",
                    "perturbed_pairs",
                    "impactful_retrace_ms",
                    "impactful_next_oid",
                ],
                attempt_candidate_rows,
            )
            self._write_csv(
                os.path.join(attempt_dir, "scores", "proposal_scores.csv"),
                [
                    "attempt",
                    "rank",
                    "map_hash",
                    "throughput_median_db",
                    "throughput_max_db",
                    "final_score",
                    "intent_raw",
                    "intent_norm",
                    "object_relationship_score",
                    "zone_norm",
                    "location_affinity_score",
                    "churn_norm",
                    "churn_raw",
                    "objective",
                    "agg_std_mean_db",
                    "heuristic_score",
                    "heuristic_zone_pref",
                    "heuristic_friend_pref",
                    "heuristic_enemy_pref",
                    "heuristic_churn_pref",
                    "heuristic_path_clearance",
                    "path_overlap_total_voxels",
                    "path_overlap_unique_voxels",
                    "path_overlap_pair_count",
                    "mode",
                    "tx_count",
                ],
                proposal_rows,
            )
            self._write_text(
                os.path.join(attempt_dir, "logs", "run.log"),
                self._log_lines[attempt_logs_start:],
            )
            with open(os.path.join(attempt_dir, "summary.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "attempt": attempt_idx,
                        "mode": self.mode,
                        "impactful_oids": impactful_oids,
                        "proposal_count": len(attempt_proposals),
                        "candidate_count": len(attempt_candidate_rows),
                    },
                    fh,
                    indent=2,
                )
            self.runtime_logger.log(
                tab=self.mode,
                tool="search_attempt",
                stage=f"attempt_{attempt_idx}",
                runtime_ms=attempt_runtime_ms,
                details=f"candidates={len(attempt_candidate_rows)} proposals={len(attempt_proposals)}",
            )

        unique_best: dict[str, LayoutProposal] = {}
        for proposal in all_attempt_proposals:
            existing = unique_best.get(proposal.map_hash)
            if existing is None or self._final_rank_key(proposal.evaluation) > self._final_rank_key(existing.evaluation):
                unique_best[proposal.map_hash] = proposal

        final_proposals = sorted(
            unique_best.values(),
            key=lambda item: self._final_rank_key(item.evaluation),
            reverse=True,
        )[: max(1, self.config.top_k)]
        final_rows: list[dict] = []
        final_dir = os.path.join(self.session_dir, "final_top_k")
        os.makedirs(final_dir, exist_ok=True)
        for rank, proposal in enumerate(final_proposals, start=1):
            proposal.rank = rank
            save_dir = os.path.join(final_dir, f"proposal_{rank:02d}")
            proposal.save_dir = save_dir
            self._save_proposal(save_dir, proposal)
            final_rows.append(self._proposal_score_row(proposal, self._proposal_objective_value(proposal.evaluation)))

        self._write_csv(
            os.path.join(self.session_dir, "master_candidates.csv"),
            [
                "attempt",
                "depth",
                "oid",
                "beam_index",
                "candidate_index",
                "source",
                "status",
                "prune_reason",
                "pending_before",
                "pending_after",
                "anchor_row",
                "anchor_col",
                "angle_deg",
                "actual_anchor_row",
                "actual_anchor_col",
                "map_hash",
                "throughput_median_db",
                "throughput_max_db",
                "final_score",
                "intent_raw",
                "intent_norm",
                "object_relationship_score",
                "zone_norm",
                "location_affinity_score",
                "churn_norm",
                "churn_raw",
                "objective",
                "agg_std_mean_db",
                "heuristic_score",
                "heuristic_zone_pref",
                "heuristic_friend_pref",
                "heuristic_enemy_pref",
                "heuristic_churn_pref",
                "heuristic_path_clearance",
                "path_overlap_total_voxels",
                "path_overlap_unique_voxels",
                "path_overlap_pair_count",
                "enemy_zone_violation",
                "tensor_rebuild_ms",
                "changed_voxel_count",
                "perturbed_pair_count",
                "perturbed_pairs",
                "impactful_retrace_ms",
                "impactful_next_oid",
            ],
            self._session_candidate_rows,
        )
        self._write_csv(
            os.path.join(self.session_dir, "master_proposals.csv"),
            [
                "attempt",
                "rank",
                "map_hash",
                "throughput_median_db",
                "throughput_max_db",
                "final_score",
                "intent_raw",
                "intent_norm",
                "object_relationship_score",
                "zone_norm",
                "location_affinity_score",
                "churn_norm",
                "churn_raw",
                "objective",
                "agg_std_mean_db",
                "heuristic_score",
                "heuristic_zone_pref",
                "heuristic_friend_pref",
                "heuristic_enemy_pref",
                "heuristic_churn_pref",
                "heuristic_path_clearance",
                "path_overlap_total_voxels",
                "path_overlap_unique_voxels",
                "path_overlap_pair_count",
                "mode",
                "tx_count",
            ],
            self._session_proposal_rows,
        )
        self._write_csv(
            os.path.join(self.session_dir, "final_top_k.csv"),
            [
                "attempt",
                "rank",
                "map_hash",
                "throughput_median_db",
                "throughput_max_db",
                "final_score",
                "intent_raw",
                "intent_norm",
                "object_relationship_score",
                "zone_norm",
                "location_affinity_score",
                "churn_norm",
                "churn_raw",
                "objective",
                "agg_std_mean_db",
                "heuristic_score",
                "heuristic_zone_pref",
                "heuristic_friend_pref",
                "heuristic_enemy_pref",
                "heuristic_churn_pref",
                "heuristic_path_clearance",
                "path_overlap_total_voxels",
                "path_overlap_unique_voxels",
                "path_overlap_pair_count",
                "mode",
                "tx_count",
            ],
            final_rows,
        )
        self._write_csv(
            os.path.join(self.session_dir, "timings.csv"),
            ["scope", "reference", "stage", "runtime_ms", "details"],
            self._session_timing_rows
            + [
                self._timing_row(
                    scope="session",
                    reference=os.path.basename(self.session_dir),
                    stage="session_total",
                    runtime_ms=(time.perf_counter() - run_timer) * 1000.0,
                    details=f"final_top_k={len(final_proposals)}",
                )
            ],
        )
        self._write_csv(
            os.path.join(self.session_dir, "session stats.csv"),
            [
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
            ],
            session_stats_rows,
        )
        if best_attempt_idx > 0:
            best_dir = self.session.mark_best_throughput_attempt(best_attempt_idx)
            if best_dir:
                for row in session_stats_rows:
                    if int(row.get("ATTEMPT NUMBER", 0) or 0) == best_attempt_idx:
                        row["ATTEMPT FOLDER"] = best_dir
                self._write_csv(
                    os.path.join(self.session_dir, "session stats.csv"),
                    [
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
                    ],
                    session_stats_rows,
                )
        self._write_text(os.path.join(self.session_dir, "session.log"), self._log_lines)
        self.runtime_logger.log(
            tab=self.mode,
            tool="search_session",
            stage="complete",
            runtime_ms=(time.perf_counter() - run_timer) * 1000.0,
            details=f"session_dir={self.session_dir} final_top_k={len(final_proposals)}",
        )
        with open(os.path.join(self.session_dir, "session_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "mode": self.mode,
                    "attempts_requested": self.config.attempts,
                    "beam_width": self.config.beam_width,
                    "top_k": self.config.top_k,
                    "samples_per_object": self.config.samples_per_object,
                    "impactful_oids": impactful_oids,
                    "locked_oids": sorted(self.locked_oids),
                    "final_top_k": [self._proposal_score_row(p, self._proposal_objective_value(p.evaluation)) for p in final_proposals],
                    "session_dir": self.session_dir,
                },
                fh,
                indent=2,
            )

        self.session.backfill_readmes(self.session_dir)
        self._log(f"Search complete. Final proposals saved to {final_dir}")
        return {
            "session_dir": self.session_dir,
            "impactful_counts": impactful_counts,
            "impactful_oids": impactful_oids,
            "top_proposals": final_proposals,
            "baseline": baseline,
            "final_top_k_csv": os.path.join(self.session_dir, "final_top_k.csv"),
        }
