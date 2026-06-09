import os
import time
import tempfile
import numpy as np

from ..data import ObjectManager, reconstruct_3d_tensor, SessionManager
from ..config import HP_SINR_FREQ, HP_SINR_VOXSZ, HP_SINR_TX
from voxelmap_to_sinr import VoxelSINRMapper


class AutoRunEngine:

    def __init__(self, label_map, original_tensor, ui_callback=None,
                 max_backtracks=5, sinr_threshold_db=-20):

        self.base_label_map = label_map
        self.original_tensor = original_tensor
        self.ui_callback = ui_callback
        self.stop_flag = False

        self.max_backtracks = max_backtracks
        self.sinr_threshold_db = sinr_threshold_db

        self.session = SessionManager()
        self.session.init_user("autorun")

    # ------------------ Utils ------------------

    def stop(self):
        self.stop_flag = True

    def _log(self, msg):
        if self.ui_callback:
            self.ui_callback(msg)

    def _evaluate(self, mgr):
        tensor = reconstruct_3d_tensor(mgr, self.original_tensor)

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".npy")
        np.save(tmp.name, tensor)

        mapper = VoxelSINRMapper(
            voxel_file=tmp.name,
            frequency=HP_SINR_FREQ,
            voxel_size=HP_SINR_VOXSZ,
            tx_position=HP_SINR_TX
        )

        sinr = mapper.compute_sinr_map()
        os.unlink(tmp.name)

        sinr = np.maximum(sinr, 1e-12)
        sinr_db = 10.0 * np.log10(sinr)

        return tensor, sinr_db, float(np.median(sinr_db))

    def _get_object_shape(self, oid):
        mask = (self.base_label_map == oid).astype(np.int32) * oid
        return ObjectManager(mask)

    # ------------------ MAP MERGE (CRITICAL FIX) ------------------

    def _merge_maps(self, base_map, obj_map):

        overlap = (base_map > 0) & (obj_map > 0)

        if np.any(overlap):
            return None  # reject completely

        merged = base_map.copy()
        merged[obj_map > 0] = obj_map[obj_map > 0]

        return merged

    # ------------------ COLLISION-FREE SAMPLING ------------------

    def _sample_collision_free(self, base_map, oid, max_trials=200):

        free_cells = np.argwhere(base_map == 0)

        if len(free_cells) == 0:
            return None

        base_mgr = self._get_object_shape(oid)
        base_cells = list(base_mgr.cells_at(oid))

        min_r = min(r for r, _ in base_cells)
        min_c = min(c for _, c in base_cells)

        rotations = list(range(0, 360, 30))

        for _ in range(max_trials):

            target_r, target_c = free_cells[np.random.randint(len(free_cells))]

            dr = target_r - min_r
            dc = target_c - min_c
            angle = np.random.choice(rotations)

            test_mgr = self._get_object_shape(oid)

            if not test_mgr.try_move(oid, dr, dc):
                continue

            if angle != 0:
                bc = test_mgr.cells_at(oid)
                if not test_mgr.try_rotate_angle(oid, angle, bc):
                    continue

            obj_map = test_mgr.build_current_map()

            # collision check
            if np.any((base_map > 0) & (obj_map > 0)):
                continue

            return dr, dc, angle

        return None

    # ------------------ MAIN LOOP ------------------

    def run(self, num_runs=1, K=5, P=50, BRANCH=5, TOPK=3):

        all_oids = sorted({int(v) for v in self.base_label_map.flat if v > 0})

        for run_id in range(num_runs):

            self._log(f"\n=== RUN {run_id+1}/{num_runs} ===")
            attempt_dir = self.session.new_attempt_dir()

            # ---------------- ROOT ----------------
            root = {
                "map": np.zeros_like(self.base_label_map),
                "placed": [],
                "score": 0.0
            }

            frontier = [root]

            for depth in range(len(all_oids)):

                next_frontier = []

                oid = all_oids[depth]

                self._log(f"\n--- Expanding depth {depth} (OID={oid}) ---")

                for node in frontier:

                    base_map = node["map"]

                    children = []

                    # -------- generate candidates --------
                    for _ in range(K * 3):

                        proposal = self._sample_collision_free(base_map, oid)

                        if proposal is None:
                            continue

                        dr, dc, angle = proposal

                        mgr = self._get_object_shape(oid)
                        mgr.try_move(oid, dr, dc)

                        if angle != 0:
                            bc = mgr.cells_at(oid)
                            mgr.try_rotate_angle(oid, angle, bc)

                        obj_map = mgr.build_current_map()
                        merged = self._merge_maps(base_map, obj_map)

                        if merged is None:
                            continue

                        # -------- similarity pruning --------
                        too_similar = False
                        for c in children:
                            diff = np.sum(c["map"] != merged)
                            if diff < P:
                                too_similar = True
                                break

                        if too_similar:
                            continue

                        try:
                            _, _, score = self._evaluate(ObjectManager(merged))
                        except Exception:
                            continue

                        if score < self.sinr_threshold_db:
                            continue

                        children.append({
                            "map": merged,
                            "placed": node["placed"] + [oid],
                            "score": score
                        })

                    # -------- limit branching --------
                    if len(children) > BRANCH:
                        children = sorted(children, key=lambda x: -x["score"])[:BRANCH]

                    next_frontier.extend(children)

                # -------- global pruning --------
                if not next_frontier:
                    self._log("❌ Dead branch → restarting run")
                    break

                next_frontier = sorted(next_frontier, key=lambda x: -x["score"])[:TOPK]

                frontier = next_frontier

                self._log(f"Frontier size: {len(frontier)}")

            # ---------------- FINAL SELECTION ----------------
            if not frontier:
                self._log("❌ Run failed")
                continue

            best = max(frontier, key=lambda x: x["score"])

            np.save(os.path.join(attempt_dir, "voxelmap_final.npy"), best["map"])

            self._log(f"✅ Best SINR: {best['score']:.2f} dB")
            self._log(f"Saved → {attempt_dir}")