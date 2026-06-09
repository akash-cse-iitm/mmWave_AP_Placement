import numpy as np
import tempfile
import os

from lib.data import ObjectManager, reconstruct_3d_tensor
from voxelmap_to_sinr import VoxelSINRMapper
from lib.config import HP_SINR_FREQ, HP_SINR_VOXSZ, HP_SINR_TX


# =========================================================
# STATE
# =========================================================
class LayoutState:
    def __init__(self, obj_mgr, placed_oids, score):
        self.obj_mgr = obj_mgr
        self.placed_oids = placed_oids
        self.score = score


# =========================================================
# ENGINE
# =========================================================
class BeamSearchEngine:

    def __init__(self, label_map, original_tensor, rel_mgr, zone_mgr, ui_callback=None):
        self.base_label_map = label_map
        self.original_tensor = original_tensor
        self.rel_mgr = rel_mgr
        self.zone_mgr = zone_mgr
        self.ui_callback = ui_callback

        self.base_obj_mgr = ObjectManager(label_map)

    def _log(self, msg):
        if self.ui_callback:
            self.ui_callback(msg)
        else:
            print(msg)

    # =========================================================
    # 🔥 SCORE (VERBOSE)
    # =========================================================
    def _score_layout(self, obj_mgr, verbose=False):

        score = 0.0

        for oid in obj_mgr.oids:

            cells = obj_mgr.cells_at(oid)
            if not cells:
                continue

            cr = np.mean([r for r, _ in cells])
            cc = np.mean([c for _, c in cells])

            if verbose:
                self._log(f"  [OID {oid}] centroid=({cr:.1f},{cc:.1f})")

            # ---------------- ZONE ----------------
            zm = self.zone_mgr.get_map(oid)
            if zm is not None:
                r = int(round(cr))
                c = int(round(cc))

                if zm[r, c] == -1:
                    if verbose:
                        self._log("    ❌ enemy zone → penalty")
                    score -= 50

                elif zm[r, c] == 1:
                    if verbose:
                        self._log("    ✅ friend zone +5")
                    score += 5

            # ---------------- RELATIONS ----------------
            for other in obj_mgr.oids:
                if other == oid:
                    continue

                rel = self.rel_mgr.get_relation(oid, other)
                if rel == 0:
                    continue

                cells_o = obj_mgr.cells_at(other)
                if not cells_o:
                    continue

                cr_o = np.mean([r for r, _ in cells_o])
                cc_o = np.mean([c for _, c in cells_o])

                dist = np.sqrt((cr - cr_o) ** 2 + (cc - cc_o) ** 2)

                if rel == 1:
                    score += 1.0 / (dist + 1e-3)
                elif rel == -1:
                    score -= 1.0 / (dist + 1e-3)

        return score

    # =========================================================
    # 🎯 ZONE MASK GENERATION
    # =========================================================
    def _generate_candidates(self, obj_mgr, oid, num_samples=40):

        rows, cols = obj_mgr.rows, obj_mgr.cols
        base_cells = self.base_obj_mgr.cells_at(oid)

        rs = [r for r, _ in base_cells]
        cs = [c for _, c in base_cells]

        h = max(rs) - min(rs)
        w = max(cs) - min(cs)

        zm = self.zone_mgr.get_map(oid)

        valid_positions = []

        for r in range(rows - h):
            for c in range(cols - w):

                if zm is not None and zm[r, c] == -1:
                    continue

                valid_positions.append((r, c))

        self._log(f"[OID {oid}] valid zone positions: {len(valid_positions)}")

        if not valid_positions:
            return []

        idx = np.random.choice(len(valid_positions),
                               size=min(num_samples, len(valid_positions)),
                               replace=False)

        rotations = list(range(0, 360, 30))

        candidates = []
        for i in idx:
            r, c = valid_positions[i]
            rot = np.random.choice(rotations)
            candidates.append((r, c, rot))

        return candidates

    # =========================================================
    # 🧱 PLACE OBJECT
    # =========================================================
    def _try_place(self, obj_mgr, oid, dr, dc, angle):

        base_map = obj_mgr.build_current_map()
        test_map = base_map.copy()

        test_mgr = ObjectManager(test_map)
        base_cells = self.base_obj_mgr.cells_at(oid)

        new_cells = []

        for (r, c) in base_cells:
            rr = r + dr
            cc = c + dc

            if not (0 <= rr < test_mgr.rows and 0 <= cc < test_mgr.cols):
                return None, "OOB"

            if test_map[rr, cc] != 0:
                return None, "COLLISION"

            new_cells.append((rr, cc))

        for (rr, cc) in new_cells:
            test_map[rr, cc] = oid

        test_mgr = ObjectManager(test_map)

        if angle != 0:
            ok = test_mgr.try_rotate_angle(oid, angle, test_mgr.cells_at(oid))
            if not ok:
                return None, "ROT_FAIL"

        return test_mgr, "OK"

    # =========================================================
    # 🌲 BEAM SEARCH (FULL VERBOSE)
    # =========================================================
    def run(self, beam_width=5, final_k=3):

        empty_map = np.zeros_like(self.base_label_map)
        initial_mgr = ObjectManager(empty_map)

        oids = self.base_obj_mgr.oids.copy()
        oids = sorted(oids, key=lambda o: -len(self.base_obj_mgr.cells_at(o)))

        beam = [LayoutState(initial_mgr, [], 0.0)]
        remaining_oids = set(oids)

        for step in range(len(oids)):

            self._log(f"\n==============================")
            self._log(f"STEP {step+1}/{len(oids)}")
            self._log(f"Remaining: {remaining_oids}")
            self._log(f"==============================")

            new_states = []

            for b_idx, state in enumerate(beam):

                self._log(f"\n--- Beam State {b_idx} | score={state.score:.3f} ---")

                for oid in list(remaining_oids):

                    self._log(f"\nTrying OID {oid}")

                    candidates = self._generate_candidates(state.obj_mgr, oid)

                    for (dr, dc, angle) in candidates:

                        self._log(f"  → Try dr={dr}, dc={dc}, ang={angle}")

                        mgr_new, status = self._try_place(
                            state.obj_mgr, oid, dr, dc, angle
                        )

                        if mgr_new is None:
                            self._log(f"    ❌ {status}")
                            continue

                        score = self._score_layout(mgr_new)

                        self._log(f"    ✅ score={score:.3f}")

                        new_states.append(
                            LayoutState(
                                mgr_new,
                                state.placed_oids + [oid],
                                state.score + score
                            )
                        )

            if not new_states:
                self._log("❌ DEAD END")
                return []

            new_states.sort(key=lambda x: x.score, reverse=True)

            self._log("\n--- TOP STATES ---")
            for i, s in enumerate(new_states[:beam_width]):
                self._log(f"#{i+1} score={s.score:.3f} placed={s.placed_oids}")

            beam = new_states[:beam_width]

            used = set()
            for s in beam:
                used |= set(s.placed_oids)

            remaining_oids = set(oids) - used

        # =====================================================
        # 📡 FINAL SINR
        # =====================================================
        self._log("\n==============================")
        self._log("FINAL SINR")
        self._log("==============================")

        results = []

        for i, state in enumerate(beam):

            tensor = reconstruct_3d_tensor(state.obj_mgr, self.original_tensor)

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".npy")
            np.save(tmp.name, tensor)

            mapper = VoxelSINRMapper(
                voxel_file=tmp.name,
                frequency=HP_SINR_FREQ,
                voxel_size=HP_SINR_VOXSZ,
                tx_position=HP_SINR_TX
            )

            sinr = mapper.compute_sinr_map()
            score = float(np.median(sinr))

            os.unlink(tmp.name)

            self._log(f"[{i}] SINR = {score:.2f} dB")

            results.append((state, score))

        results.sort(key=lambda x: x[1], reverse=True)

        self._log("\n=== FINAL TOP ===")
        for i, (_, s) in enumerate(results[:final_k]):
            self._log(f"#{i+1} → {s:.2f} dB")

        return results[:final_k]