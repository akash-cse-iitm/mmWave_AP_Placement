"""Projection, persistence, and state-management helpers for voxel data."""

from __future__ import annotations

import math
import os
import re
import weakref
from collections import Counter

import numpy as np

from ..config import HAS_PD, pd
from ..utils import cluster_centroid, euclidean_dist


_RECONSTRUCT_CACHE_LIMIT = 4
_RECONSTRUCT_META_CACHE: dict[tuple[int, tuple[int, ...], str], dict] = {}
_RECONSTRUCT_META_ORDER: list[tuple[int, tuple[int, ...], str]] = []


class SessionManager:
    """Create per-user session folders and numbered attempt directories."""

    _LEGACY_SESSION_RE = re.compile(r"^Session(\d+)$")
    _TYPED_SESSION_RE = re.compile(r"^(?P<kind>[A-Za-z0-9_]+)_session_(?P<idx>\d+)$")
    _ATTEMPT_RE = re.compile(r"^(?:ATTEMPT|attempt)_(\d+)$")
    _BEST_ATTEMPT_RE = re.compile(r"^BEST_THROUGHPUT_ATTEMPT_(\d+)$")
    _RECOMMENDATION_RE = re.compile(r"^recommendation_(\d+)$")

    _KNOWN_FILE_DESCRIPTIONS = {
        "times.csv": "Timing log with per-stage runtime in milliseconds.",
        "timings.csv": "Timing log with per-stage runtime in milliseconds.",
        "session.log": "Chronological text log for the full session.",
        "session stats.csv": "One row per attempt with throughput, evaluation scores, and zone displacement.",
        "session_summary.json": "Top-level session metadata, settings, and final ranked outputs.",
        "master_candidates.csv": "Every candidate explored across all attempts.",
        "master_proposals.csv": "Every proposal kept across all attempts.",
        "final_top_k.csv": "Final session-wide ranked shortlist.",
        "summary.json": "Attempt-level summary with candidate and proposal counts.",
        "run.log": "Detailed text log for this attempt only.",
        "candidate_scores.csv": "Per-candidate search metrics for this attempt.",
        "proposal_scores.csv": "Per-proposal metrics for this attempt.",
        "impactful_objects.csv": "Impactful-object counts used to seed MORPHEUS/BLACKBOX search.",
        "Object relations matrix.csv": "Final directed object-to-object relationship matrix for this attempt or recommendation.",
        "Churn.csv": "Per-cluster churn from the start of the session to this artifact.",
        "Location affinity.csv": "Per-cluster footprint counts inside friend, enemy, and neutral zones.",
        "decisions.csv": "Decision trace showing compared candidates or recommendations and which one was chosen.",
        "relation_matrix.csv": "Directed relation matrix in CSV form.",
        "relation_matrix.npy": "Directed relation matrix in NumPy form.",
        "friend_matrix.csv": "Binary friend-relation matrix in CSV form.",
        "friend_matrix.npy": "Binary friend-relation matrix in NumPy form.",
        "enemy_matrix.csv": "Binary enemy-relation matrix in CSV form.",
        "enemy_matrix.npy": "Binary enemy-relation matrix in NumPy form.",
        "zone_maps.npy": "Saved zone maps for the attempt/session.",
        "label_map.npy": "2D cluster layout for this layout/proposal.",
        "voxel_tensor.npy": "Reconstructed 3D voxel tensor for this layout/proposal.",
        "sinr_linear.npy": "Raw SINR tensor in linear scale.",
        "sinr_db.npy": "SINR tensor converted to dB.",
        "agg_median_linear.npy": "Per-cell median SINR over TX samples in linear scale.",
        "agg_max_linear.npy": "Per-cell max SINR over TX samples in linear scale.",
        "agg_std_db.npy": "Per-cell SINR variability in dB.",
        "score_breakdown.json": "Detailed score summary, heuristic summary, and transforms.",
        "score_breakdown.csv": "Compact score summary for spreadsheet inspection.",
        "tx_summary.csv": "Per-transmitter throughput summary.",
        "zone_summary.csv": "Per-object zone placement summary.",
        "intent_pairs.csv": "Pairwise relation, distance, and cost summary.",
        "distance_matrix.csv": "Pairwise distance matrix in CSV form.",
        "distance_matrix.npy": "Pairwise distance matrix in NumPy form.",
        "directed_cost_matrix.csv": "Pairwise directed intent costs in CSV form.",
        "directed_cost_matrix.npy": "Pairwise directed intent costs in NumPy form.",
        "signed_cost_matrix.csv": "Signed pairwise costs in CSV form.",
        "signed_cost_matrix.npy": "Signed pairwise costs in NumPy form.",
        "transforms.json": "Per-object anchor, rotation, and source used to build this layout.",
        "context_memory.csv": "Adaptive Morpheus Full context memory for tracked object pairs.",
        "context_updates.csv": "Logged relation updates triggered by Morpheus Full manual edits.",
        "feedback_churn.csv": "One row per regenerate cycle with total displacement from the selected proposal to the feedback layout.",
        "Friendship Enmity Changes.csv": "Human-readable relation and zone changes carried into Morpheus Full recommendations.",
        "working_relations.json": "Current relation graph after adaptive Morpheus updates.",
        "working_zone_maps.npy": "Current zone maps after adaptive Morpheus updates.",
        "current_label_map.npy": "Current edited 2D label map saved from the Morpheus human loop.",
        "voxelmap.npy": "Saved voxel map snapshot.",
        "voxelmap_final.npy": "Final voxel map snapshot from an autorun session.",
        "sinr_final.npy": "Final SINR snapshot from an autorun session.",
        "log.csv": "Legacy step-by-step autorun log.",
    }

    def __init__(self, base_dir="sessions"):
        self.base_dir = base_dir
        self.username = None
        self.session_type = None
        self.user_dir = None
        self.session_dir = None
        self.attempt_counter = 0

    @classmethod
    def _session_dir_role(cls, path: str) -> str:
        name = os.path.basename(path.rstrip(os.sep))
        parent = os.path.basename(os.path.dirname(path.rstrip(os.sep)))
        if name == "sessions":
            return "sessions_root"
        if cls._LEGACY_SESSION_RE.match(name) or cls._TYPED_SESSION_RE.match(name):
            return "session"
        if name == "attempts":
            return "attempts"
        if cls._ATTEMPT_RE.match(name) or cls._BEST_ATTEMPT_RE.match(name):
            return "attempt"
        if name == "baseline":
            return "baseline"
        if name == "final_top_k":
            return "final_top_k"
        if name in {"proposals", "recommendations"}:
            return "proposals"
        if name.startswith("proposal_") or cls._RECOMMENDATION_RE.match(name):
            return "proposal"
        if name == "scores":
            return "scores"
        if name == "matrices":
            return "matrices"
        if name == "logs":
            return "logs"
        if name == "human_loop":
            return "human_loop"
        try:
            child_names = [entry for entry in os.listdir(path) if entry != "README.md"]
        except OSError:
            child_names = []
        if any(cls._LEGACY_SESSION_RE.match(child) or cls._TYPED_SESSION_RE.match(child) for child in child_names):
            return "session_bucket"
        if parent == "sessions":
            return "session_bucket"
        return "generic"

    @classmethod
    def _describe_session_entry(cls, parent_role: str, name: str, is_dir: bool) -> str:
        if is_dir:
            if cls._LEGACY_SESSION_RE.match(name) or cls._TYPED_SESSION_RE.match(name):
                return "One numbered session run."
            if name == "attempts":
                return "Per-attempt artifacts for this session."
            if cls._BEST_ATTEMPT_RE.match(name):
                return "The attempt folder whose best recommendation achieved the top throughput in this session."
            if cls._ATTEMPT_RE.match(name):
                return "One search attempt with logs, scores, matrices, and proposals."
            if name == "baseline":
                return "Baseline exports before any search moves are applied."
            if name == "final_top_k":
                return "Final top-ranked proposals copied out for quick review."
            if name in {"proposals", "recommendations"}:
                return "All saved recommendation folders for this attempt."
            if name.startswith("proposal_") or cls._RECOMMENDATION_RE.match(name):
                return "One saved proposal/layout export."
            if name == "scores":
                return "CSV summaries for candidates, proposals, and impactful objects."
            if name == "matrices":
                return "Static relation and zone matrices saved for this attempt."
            if name == "logs":
                return "Text logs for this attempt."
            if name == "human_loop":
                return "Adaptive Morpheus Full context and manual-edit state exports."
            return "Generated subfolder for this session."

        if name in cls._KNOWN_FILE_DESCRIPTIONS:
            return cls._KNOWN_FILE_DESCRIPTIONS[name]
        if name.startswith("tensor_step_"):
            return "Intermediate reconstructed tensor snapshot after one step."
        if name.startswith("sinr_step_"):
            return "Intermediate SINR snapshot after one step."
        if name.startswith("voxelmap_step_"):
            return "Intermediate voxel-map snapshot after one step."
        if name.endswith(".npy"):
            return "Generated NumPy artifact for this session."
        if name.endswith(".csv"):
            return "Generated CSV artifact for this session."
        if name.endswith(".json"):
            return "Generated JSON artifact for this session."
        if name.endswith(".log"):
            return "Generated text log for this session."
        return "Generated artifact for this session."

    @classmethod
    def _readme_intro(cls, role: str, path: str) -> str:
        rel_path = os.path.normpath(path)
        if role == "session":
            return f"This is a numbered session folder: `{rel_path}`."
        if role == "attempt":
            return f"This folder stores one attempt inside `{os.path.dirname(rel_path)}`."
        if role == "proposal":
            return f"This folder stores one saved proposal/layout export from `{os.path.dirname(rel_path)}`."
        if role == "baseline":
            return "This folder stores the baseline layout before the search starts moving objects."
        if role == "final_top_k":
            return "This folder stores the final top-ranked proposals copied out of the search."
        if role == "scores":
            return "This folder stores tabular scoring outputs."
        if role == "matrices":
            return "This folder stores matrix exports used to inspect relations and costs."
        if role == "logs":
            return "This folder stores human-readable logs."
        if role == "human_loop":
            return "This folder stores Morpheus Full human-in-the-loop adaptive context exports."
        if role == "attempts":
            return "This folder collects numbered attempts for the current session."
        if role == "proposals":
            return "This folder collects proposal subfolders for the current attempt."
        if role == "session_bucket":
            return "This folder groups numbered session runs."
        if role == "sessions_root":
            return "This is the top-level sessions tree."
        return "This folder stores generated session artifacts."

    @classmethod
    def _build_readme_lines(cls, path: str) -> list[str]:
        role = cls._session_dir_role(path)
        lines = [
            "# Session Guide",
            "",
            cls._readme_intro(role, path),
            "",
            "Use this quick map to see what each file or subfolder is for:",
            "",
        ]
        try:
            entries = sorted(
                (entry for entry in os.scandir(path) if entry.name != "README.md"),
                key=lambda entry: (not entry.is_dir(), entry.name.lower()),
            )
        except OSError:
            entries = []
        if not entries:
            lines.append("- This folder is currently empty except for this README.")
            return lines
        for entry in entries:
            desc = cls._describe_session_entry(role, entry.name, entry.is_dir())
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"- `{entry.name}{suffix}`: {desc}")
        return lines

    @classmethod
    def _write_readme(cls, path: str):
        if not path or not os.path.isdir(path):
            return
        readme_path = os.path.join(path, "README.md")
        lines = cls._build_readme_lines(path)
        with open(readme_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    @classmethod
    def backfill_readmes(cls, root: str):
        if not root or not os.path.isdir(root):
            return
        for current, dirnames, _ in os.walk(root):
            dirnames[:] = [name for name in dirnames if not name.startswith(".")]
            cls._write_readme(current)

    @classmethod
    def _normalize_username(cls, username: str) -> str:
        username = (username or "").strip().replace(" ", "_")
        return username or "default_user"

    @classmethod
    def _normalize_session_type(cls, session_type: str | None) -> str:
        value = str(session_type or "simulation").strip().lower().replace(" ", "_")
        return value or "simulation"

    @classmethod
    def _scan_attempt_numbers(cls, attempts_dir: str) -> list[int]:
        if not attempts_dir or not os.path.isdir(attempts_dir):
            return []
        nums: list[int] = []
        for name in os.listdir(attempts_dir):
            match = cls._ATTEMPT_RE.match(name) or cls._BEST_ATTEMPT_RE.match(name)
            if match:
                nums.append(int(match.group(1)))
        return nums

    def bind_existing_session(self, session_dir: str):
        """Attach to an already-created session directory and continue numbering attempts."""
        self.session_dir = session_dir
        self.user_dir = os.path.dirname(session_dir.rstrip(os.sep))
        self.base_dir = os.path.dirname(self.user_dir.rstrip(os.sep))
        self.username = os.path.basename(self.user_dir.rstrip(os.sep))
        session_name = os.path.basename(session_dir.rstrip(os.sep))
        match = self._TYPED_SESSION_RE.match(session_name)
        self.session_type = match.group("kind") if match else None
        self.attempt_counter = max(self._scan_attempt_numbers(self._attempts_dir()), default=0)
        os.makedirs(self._attempts_dir(), exist_ok=True)
        self._write_readme(self.session_dir)
        self._write_readme(self._attempts_dir())

    def init_user(self, username: str, session_type: str = "simulation"):
        """Initialize a new numbered session for the given user name."""
        self.username = self._normalize_username(username)
        self.session_type = self._normalize_session_type(session_type)
        self.user_dir = os.path.join(self.base_dir, self.username)
        os.makedirs(self.user_dir, exist_ok=True)
        self._write_readme(self.user_dir)
        nums: list[int] = []
        for name in os.listdir(self.user_dir):
            legacy = self._LEGACY_SESSION_RE.match(name)
            typed = self._TYPED_SESSION_RE.match(name)
            if legacy:
                nums.append(int(legacy.group(1)))
            elif typed:
                nums.append(int(typed.group("idx")))
        next_session = max(nums) + 1 if nums else 1
        self.session_dir = os.path.join(self.user_dir, f"{self.session_type}_session_{next_session}")
        os.makedirs(self.session_dir, exist_ok=True)
        os.makedirs(self._attempts_dir(), exist_ok=True)
        self._write_readme(self.session_dir)
        self._write_readme(self._attempts_dir())
        self.attempt_counter = 0

    def _attempts_dir(self):
        return os.path.join(self.session_dir, "attempts")

    def new_attempt_dir(self):
        """Create and return the next numbered attempt directory."""
        self.attempt_counter += 1
        d = os.path.join(self._attempts_dir(), f"ATTEMPT_{self.attempt_counter}")
        os.makedirs(d, exist_ok=True)
        self._write_readme(self._attempts_dir())
        self._write_readme(d)
        return d

    def mark_best_throughput_attempt(self, attempt_number: int) -> str | None:
        """Rename the winning attempt folder so it is easy to spot in the session tree."""
        if int(attempt_number) <= 0:
            return None
        attempts_dir = self._attempts_dir()
        for name in os.listdir(attempts_dir) if os.path.isdir(attempts_dir) else []:
            match = self._BEST_ATTEMPT_RE.match(name)
            if not match:
                continue
            prev_num = int(match.group(1))
            prev_src = os.path.join(attempts_dir, name)
            prev_dst = os.path.join(attempts_dir, f"ATTEMPT_{prev_num}")
            if prev_num != int(attempt_number) and not os.path.exists(prev_dst):
                os.rename(prev_src, prev_dst)
                self._write_readme(prev_dst)
        src = os.path.join(attempts_dir, f"ATTEMPT_{int(attempt_number)}")
        dst = os.path.join(attempts_dir, f"BEST_THROUGHPUT_ATTEMPT_{int(attempt_number)}")
        if not os.path.isdir(src):
            if os.path.isdir(dst):
                return dst
            return None
        if os.path.exists(dst):
            return dst
        os.rename(src, dst)
        self._write_readme(attempts_dir)
        self._write_readme(dst)
        return dst


class Projection2D:
    """Load voxel data and project it into a 2D cluster label map."""

    def __init__(self):
        self.tensor = None
        self.label_map = None

    def load_tensor(self, path):
        """Load a 3D voxel tensor from a NumPy file."""
        self.tensor = np.load(path).astype(np.int32)
        return self

    def load_csv(self, path):
        """Load clustered voxel points from CSV and rasterize them into 2D."""
        if not HAS_PD:
            raise ImportError("pip install pandas")
        df = pd.read_csv(path)
        df["x"] -= df["x"].min()
        df["y"] -= df["y"].min()
        xs = np.sort(df["x"].unique())
        vs = float(xs[1] - xs[0]) if len(xs) > 1 else 0.05
        df["col"] = (df["x"] / vs).round().astype(int)
        df["row"] = (df["y"] / vs).round().astype(int)
        lm = np.zeros((int(df["row"].max()) + 1, int(df["col"].max()) + 1), dtype=np.int32)
        for (row, col), grp in df.groupby(["row", "col"]):
            lm[row, col] = int(Counter(grp["cluster_id"].tolist()).most_common(1)[0][0])
        self.label_map = lm
        return self

    def load_npy(self, path):
        """Load an already-projected 2D label map from a NumPy file."""
        self.label_map = np.load(path).astype(np.int32)
        return self

    def project(self):
        """Project the current 3D tensor into a 2D majority-vote label map."""
        if self.tensor is None:
            raise ValueError("load_tensor first")
        l, b, _ = self.tensor.shape
        lm = np.zeros((b, l), dtype=np.int32)
        for i in range(l):
            for j in range(b):
                nz = self.tensor[i, j, :]
                nz = nz[nz > 0]
                if nz.size:
                    lm[j, i] = int(np.bincount(nz).argmax())
        self.label_map = lm
        return self

    def save(self, path="label_map_2d.npy"):
        """Save the projected label map to disk."""
        np.save(path, self.label_map)
        return self

    def get(self):
        """Return a copy of the current 2D label map."""
        if self.label_map is None:
            raise ValueError("No map")
        return self.label_map.copy()


class ObjectManager:
    """Track cluster geometry, motion, rotation, and trajectories on the grid."""

    def __init__(self, label_map: np.ndarray):
        rows, cols = label_map.shape
        self.rows = rows
        self.cols = cols
        oids = sorted({int(v) for v in label_map.flat if v > 0})
        self._oids = oids
        self._orig = {}
        self._off = {}
        self._traj = {}
        self._initial_cents = {}
        self._angle = {oid: 0.0 for oid in oids}
        for oid in oids:
            rs, cs = np.where(label_map == oid)
            cells = frozenset(zip(rs.tolist(), cs.tolist()))
            self._orig[oid] = cells
            self._off[oid] = (0, 0)
            self._traj[oid] = [(int(rs.min()), int(cs.min()))]
            self._initial_cents[oid] = cluster_centroid(cells)

    @property
    def oids(self):
        """Return the cluster ids known to the current map."""
        return list(self._oids)

    def cells_at(self, oid, dr=None, dc=None):
        """Return the set of cells occupied by a cluster at the given offset."""
        if dr is None:
            dr, dc = self._off.get(oid, (0, 0))
        return frozenset((r + dr, c + dc) for r, c in self._orig.get(oid, frozenset()) if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols)

    def _anchor_of(self, oid):
        cells = self.cells_at(oid)
        if not cells:
            return (0, 0)
        return (min(r for r, _ in cells), min(c for _, c in cells))

    def _all_occupied_except(self, ex):
        occupied = set()
        for oid in self._oids:
            if oid != ex:
                occupied |= self.cells_at(oid)
        return occupied

    def object_at(self, r, c):
        """Return the cluster id occupying a cell, or None if empty."""
        for oid in self._oids:
            if (r, c) in self.cells_at(oid):
                return oid
        return None

    def try_move(self, oid, new_dr, new_dc):
        """Move a cluster if the destination stays in-bounds and non-overlapping."""
        orig = self._orig.get(oid, frozenset())
        desired = frozenset((r + new_dr, c + new_dc) for r, c in orig if 0 <= r + new_dr < self.rows and 0 <= c + new_dc < self.cols)
        if len(desired) < len(orig):
            return False
        if desired & self._all_occupied_except(oid):
            return False
        self._off[oid] = (new_dr, new_dc)
        ar, ac = self._anchor_of(oid)
        if not self._traj[oid] or self._traj[oid][-1] != (ar, ac):
            self._traj[oid].append((ar, ac))
        return True

    def try_rotate_angle(self, oid, angle_deg, base_cells):
        if not base_cells:
            return False

        # accumulate angle
        new_angle = self._angle.get(oid, 0.0) + angle_deg

        base = list(self._orig[oid])  # ALWAYS rotate original shape

        # -------- centroid --------
        cr = sum(r for r, _ in base) / len(base)
        cc = sum(c for _, c in base) / len(base)

        rad = math.radians(new_angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        # =========================
        # 🔥 SUPERSAMPLING START
        # =========================
        SCALE = 3  # try 3 or 4

        high_res_points = []

        for r, c in base:
            for dr in range(SCALE):
                for dc in range(SCALE):
                    high_res_points.append((
                        r * SCALE + dr,
                        c * SCALE + dc
                    ))

        cr_h = cr * SCALE
        cc_h = cc * SCALE

        rotated_hr = []

        for r, c in high_res_points:
            dr = r - cr_h
            dc = c - cc_h

            nr = cr_h + cos_a * dr - sin_a * dc
            nc = cc_h + sin_a * dr + cos_a * dc

            rotated_hr.append((nr, nc))

        # =========================
        # 🔥 DOWNSAMPLE BACK
        # =========================
        voxel_votes = {}

        for nr, nc in rotated_hr:
            r_low = int(round(nr / SCALE))
            c_low = int(round(nc / SCALE))

            key = (r_low, c_low)
            voxel_votes[key] = voxel_votes.get(key, 0) + 1

        # keep cells with enough support
        THRESH = SCALE  # tweak if needed

        rotated_set = set()
        for (r, c), count in voxel_votes.items():
            if count >= THRESH:
                rotated_set.add((r, c))

        rotated_set = frozenset(rotated_set)

        # =========================
        # 🔒 VALIDATION
        # =========================

        # bounds
        for r, c in rotated_set:
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                return False

        # collision
        if rotated_set & self._all_occupied_except(oid):
            return False

        # =========================
        # ✅ COMMIT
        # =========================
        self._angle[oid] = new_angle
        self._off[oid] = (0, 0)
        self._orig[oid] = rotated_set

        return True

    def commit_rotation_waypoint(self, oid):
        """Persist the current post-rotation anchor into the trajectory."""
        ar, ac = self._anchor_of(oid)
        if not self._traj[oid] or self._traj[oid][-1] != (ar, ac):
            self._traj[oid].append((ar, ac))

    def try_rotate(self, oid, clockwise=True):
        """Rotate a cluster by 90 degrees if the rotated footprint is valid."""
        current = list(self.cells_at(oid))
        if not current:
            return False
        cr = sum(r for r, _ in current) / len(current)
        cc = sum(c for _, c in current) / len(current)
        rotated = []
        for r, c in current:
            dr, dc = r - cr, c - cc
            if clockwise:
                nr, nc = cr + dc, cc - dr
            else:
                nr, nc = cr - dc, cc + dr
            rotated.append((round(nr), round(nc)))
        rs = frozenset(rotated)
        for r, c in rs:
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                return False
        if rs & self._all_occupied_except(oid):
            return False
        self._orig[oid] = rs
        self._off[oid] = (0, 0)
        self.commit_rotation_waypoint(oid)
        return True

    def get_offset(self, oid):
        """Return the current (row, col) translation offset for a cluster."""
        return self._off.get(oid, (0, 0))

    def get_trajectory(self, oid):
        """Return the saved trajectory for a cluster as a NumPy array."""
        return np.array(self._traj.get(oid, []), dtype=np.int32)

    def build_current_map(self):
        """Render the current cluster layout back into a 2D label map."""
        out = np.zeros((self.rows, self.cols), dtype=np.int32)
        for oid in self._oids:
            for r, c in self.cells_at(oid):
                out[r, c] = oid
        return out

    def final_positions(self):
        """Return anchor positions for each cluster id."""
        mid = max(self._oids) if self._oids else 0
        pos = np.zeros((mid + 1, 2), dtype=np.int32)
        for oid in self._oids:
            ar, ac = self._anchor_of(oid)
            pos[oid] = [ar, ac]
        return pos

    def compute_displacement_cost(self):
        """Return total centroid displacement from the initial input layout."""
        if not self._oids:
            return 0.0
        return sum(
            euclidean_dist(self._initial_cents[oid], cluster_centroid(self.cells_at(oid)))
            for oid in self._oids
        )

    def per_cluster_churn(self):
        """Return per-cluster centroid displacement values."""
        return {oid: euclidean_dist(self._initial_cents[oid], cluster_centroid(self.cells_at(oid))) for oid in self._oids}


def reconstruct_3d_tensor(obj_mgr, original_tensor):
    """
    Rebuild a moved 3D tensor by mapping each cluster's 2D footprint.

    This keeps the existing centroid-shift + nearest-neighbor mapping semantics,
    but caches the expensive original-tensor analysis so repeated rebuilds only
    recompute the current 2D placement match.
    """
    meta = _reconstruct_meta(original_tensor)
    l, b, h = original_tensor.shape
    out = np.zeros((l, b, h), dtype=np.int32)

    for oid in obj_mgr.oids:
        oid_meta = meta.get(int(oid))
        if oid_meta is None:
            continue

        current_cells = np.array(list(obj_mgr.cells_at(oid)), dtype=np.int32)
        if current_cells.size == 0:
            continue

        current_cells = current_cells.reshape(-1, 2)
        orig_cells = oid_meta["orig_cells"]
        cr_o, cc_o = oid_meta["orig_centroid"]
        cr_n, cc_n = np.mean(current_cells, axis=0)

        predicted = np.rint(
            orig_cells
            - np.array([cr_o, cc_o], dtype=np.float32)
            + np.array([cr_n, cc_n], dtype=np.float32)
        ).astype(np.int32)

        diff = predicted[:, None, :] - current_cells[None, :, :]
        dists = np.sum(diff * diff, axis=2, dtype=np.int32)
        nn_idx = np.argmin(dists, axis=1)
        nn_dist = dists[np.arange(orig_cells.shape[0]), nn_idx]
        valid_idx = np.flatnonzero(nn_dist <= 4)
        if valid_idx.size == 0:
            continue

        matched_current = current_cells[nn_idx[valid_idx]]
        src_columns = oid_meta["source_columns"]
        for idx, (r_n, c_n) in zip(valid_idx.tolist(), matched_current.tolist()):
            out[int(c_n), int(r_n), :] = src_columns[idx]

    return out


def _reconstruct_cache_key(original_tensor: np.ndarray) -> tuple[int, tuple[int, ...], str]:
    arr = np.asarray(original_tensor)
    return (id(arr), tuple(arr.shape), arr.dtype.str)


def _reconstruct_meta(original_tensor: np.ndarray) -> dict[int, dict]:
    arr = np.asarray(original_tensor)
    key = _reconstruct_cache_key(arr)
    cached = _RECONSTRUCT_META_CACHE.get(key)
    if cached is not None:
        ref = cached.get("tensor_ref")
        if ref is not None and ref() is arr:
            return cached["meta"]
        _RECONSTRUCT_META_CACHE.pop(key, None)
        try:
            _RECONSTRUCT_META_ORDER.remove(key)
        except ValueError:
            pass

    meta = _build_reconstruct_meta(arr)
    _RECONSTRUCT_META_CACHE[key] = {
        "tensor_ref": weakref.ref(arr),
        "meta": meta,
    }
    _RECONSTRUCT_META_ORDER.append(key)
    while len(_RECONSTRUCT_META_ORDER) > _RECONSTRUCT_CACHE_LIMIT:
        old_key = _RECONSTRUCT_META_ORDER.pop(0)
        _RECONSTRUCT_META_CACHE.pop(old_key, None)
    return meta


def _build_reconstruct_meta(original_tensor: np.ndarray) -> dict[int, dict]:
    occupied = np.argwhere(original_tensor > 0)
    if occupied.size == 0:
        return {}

    oids = original_tensor[occupied[:, 0], occupied[:, 1], occupied[:, 2]].astype(np.int32, copy=False)
    keys = np.empty(
        occupied.shape[0],
        dtype=[("oid", np.int32), ("x", np.int32), ("y", np.int32)],
    )
    keys["oid"] = oids
    keys["x"] = occupied[:, 0]
    keys["y"] = occupied[:, 1]

    unique_keys, counts = np.unique(keys, return_counts=True)
    if unique_keys.size == 0:
        return {}

    unique_oids, start_idx, oid_counts = np.unique(
        unique_keys["oid"],
        return_index=True,
        return_counts=True,
    )

    meta: dict[int, dict] = {}
    for oid, start, count in zip(unique_oids.tolist(), start_idx.tolist(), oid_counts.tolist()):
        stop = start + count
        x_vals = unique_keys["x"][start:stop].astype(np.int32, copy=False)
        y_vals = unique_keys["y"][start:stop].astype(np.int32, copy=False)
        weights = counts[start:stop].astype(np.float32, copy=False)
        orig_cells = np.column_stack((y_vals, x_vals)).astype(np.int32, copy=False)
        orig_centroid = np.average(orig_cells.astype(np.float32), axis=0, weights=weights)
        meta[int(oid)] = {
            "orig_cells": orig_cells,
            "orig_centroid": (float(orig_centroid[0]), float(orig_centroid[1])),
            "source_columns": np.array(original_tensor[x_vals, y_vals, :], dtype=np.int32, copy=True),
        }
    return meta

class RelationManager:
    """Store directed friend/enemy relations between clusters."""

    def __init__(self, oids):
        self.oids = sorted(int(o) for o in oids)
        self._rel = {oid: {other: 0 for other in self.oids if other != oid} for oid in self.oids}

    def set_relation(self, oid_a, oid_b, val):
        """Set a directed relation value: 1 friend, -1 enemy, 0 neutral."""
        if oid_a in self._rel and oid_b in self._rel[oid_a]:
            self._rel[oid_a][oid_b] = val

    def set_relation_pair(self, oid_a, oid_b, val):
        """Set the same relation value in both directions."""
        self.set_relation(oid_a, oid_b, val)
        self.set_relation(oid_b, oid_a, val)

    def get_relation(self, oid_a, oid_b):
        """Return the directed relation value from one cluster to another."""
        return self._rel.get(oid_a, {}).get(oid_b, 0)

    def as_array(self, oid):
        """Return one cluster's relations as a dense NumPy array."""
        max_id = max(self.oids) if self.oids else 0
        arr = np.zeros(max_id + 1, dtype=np.int32)
        for other, val in self._rel.get(oid, {}).items():
            arr[other] = val
        return arr

    def is_cluster_done(self, oid):
        """Return True when the cluster has at least one non-neutral relation."""
        return any(v != 0 for v in self._rel.get(oid, {}).values())

    def save(self, base_dir):
        """Save relation arrays to a cluster_relations output folder."""
        out = os.path.join(base_dir, "cluster_relations")
        os.makedirs(out, exist_ok=True)
        for oid in self.oids:
            np.save(os.path.join(out, f"cluster_{oid:02d}_relations.npy"), self.as_array(oid))
        return out

    def clone(self):
        """Return a deep copy of the relation graph."""
        cloned = RelationManager(self.oids)
        cloned._rel = {
            oid: {other: int(val) for other, val in rels.items()}
            for oid, rels in self._rel.items()
        }
        return cloned


class ZoneManager:
    """Manage per-cluster friend and danger zone maps with undo support."""

    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.zone_maps = {}
        self._undo_stack = {}
        self._active_oid = None
        self._current_stroke_start = None

    def set_active(self, oid):
        """Select which cluster's zone map is currently being edited."""
        self._active_oid = oid
        if oid not in self.zone_maps:
            self.zone_maps[oid] = np.zeros((self.rows, self.cols), dtype=np.int8)
            self._undo_stack[oid] = []

    def get_map(self, oid):
        """Return the zone map for a cluster, or None if not initialized."""
        return self.zone_maps.get(oid, None)

    def current(self):
        """Return the currently active zone map."""
        if self._active_oid is None:
            return None
        return self.zone_maps[self._active_oid]

    def begin_stroke(self):
        """Start a paint stroke and snapshot the pre-stroke state for undo."""
        if self._active_oid is None:
            return
        self._current_stroke_start = self.current().copy()

    def paint(self, r, c, brush, radius):
        """Paint a square brush onto the active zone map."""
        if self._active_oid is None:
            return
        zm = self.current()
        r0 = max(0, r - radius)
        r1 = min(self.rows, r + radius + 1)
        c0 = max(0, c - radius)
        c1 = min(self.cols, c + radius + 1)
        zm[r0:r1, c0:c1] = brush

    def end_stroke(self):
        """Complete a stroke and push the snapshot into the undo stack."""
        if self._active_oid is None:
            return
        if self._current_stroke_start is not None:
            self._undo_stack[self._active_oid].append(self._current_stroke_start)
            self._current_stroke_start = None

    def undo(self):
        """Undo the most recent stroke for the active cluster."""
        if self._active_oid is None:
            return False
        if self._undo_stack[self._active_oid]:
            self.zone_maps[self._active_oid] = self._undo_stack[self._active_oid].pop()
            return True
        return False

    def clear(self):
        """Clear the active cluster's zone map."""
        if self._active_oid is None:
            return
        self._undo_stack[self._active_oid].append(self.current().copy())
        self.zone_maps[self._active_oid] = np.zeros((self.rows, self.cols), dtype=np.int8)

    def resize(self, rows, cols):
        """Reset all zone maps to match a newly loaded label-map size."""
        self.rows = rows
        self.cols = cols
        self.zone_maps = {}
        self._undo_stack = {}

    def save(self, path):
        """Save all per-cluster zone maps to disk."""
        np.save(path, self.zone_maps)

    def load(self, path):
        """Load all per-cluster zone maps from disk."""
        data = np.load(path, allow_pickle=True).item()
        self.zone_maps = data
        for oid in data:
            self._undo_stack[oid] = []
        return True

    def clone(self):
        """Return a deep copy of the current zone maps."""
        cloned = ZoneManager(self.rows, self.cols)
        cloned.zone_maps = {
            int(oid): np.array(zm, copy=True)
            for oid, zm in self.zone_maps.items()
        }
        cloned._undo_stack = {int(oid): [] for oid in cloned.zone_maps}
        cloned._active_oid = self._active_oid
        return cloned

    def set_map(self, oid, zm):
        """Replace one cluster's zone map with a copy of the provided array."""
        self.zone_maps[int(oid)] = np.array(zm, dtype=np.int8, copy=True)
        self._undo_stack[int(oid)] = []
