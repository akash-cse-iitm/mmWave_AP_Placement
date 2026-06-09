import os
import struct
import numpy as np

from sionna.rt import (
    Transmitter, PlanarArray, RadioMapSolver
)
from rt_mesh_cache import build_cached_scene_geometry
from rt_scene_cache import cached_static_rt_scene

# ─────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────
FACE_DELTAS = [
    (+1, 0, 0), (-1, 0, 0),
    (0, +1, 0), (0, -1, 0),
    (0, 0, +1), (0, 0, -1),
]

FACE_VERTS = {
    (1,0,0):  [(1,0,0),(1,1,0),(1,1,1),(1,0,1)],
    (-1,0,0): [(0,0,0),(0,0,1),(0,1,1),(0,1,0)],
    (0,1,0):  [(0,1,0),(0,1,1),(1,1,1),(1,1,0)],
    (0,-1,0): [(0,0,0),(1,0,0),(1,0,1),(0,0,1)],
    (0,0,1):  [(0,0,1),(1,0,1),(1,1,1),(0,1,1)],
    (0,0,-1): [(0,0,0),(0,1,0),(1,1,0),(1,0,0)],
}


def voxel_to_mesh(mask, vs):
    print("[Geometry] voxel_to_mesh: start")
    vertices, faces, vmap = [], [], {}

    def get_vid(v):
        if v not in vmap:
            vmap[v] = len(vertices)
            vertices.append(v)
        return vmap[v]

    L, B, H = mask.shape
    print(f"[Geometry] mask shape: {mask.shape}, voxel size: {vs}")

    count_faces = 0

    for x, y, z in zip(*np.nonzero(mask)):
        for d in FACE_DELTAS:
            nx, ny, nz = x+d[0], y+d[1], z+d[2]
            if (0 <= nx < L and 0 <= ny < B and 0 <= nz < H and mask[nx, ny, nz]):
                continue

            quad = []
            for vx, vy, vz in FACE_VERTS[d]:
                px = (x + vx) * vs
                py = (y + vy) * vs
                pz = (z + vz) * vs
                quad.append(get_vid((px, py, pz)))

            faces.append([quad[0], quad[1], quad[2]])
            faces.append([quad[0], quad[2], quad[3]])
            count_faces += 2

    print(f"[Geometry] vertices: {len(vertices)}, faces: {count_faces}")
    return np.array(vertices), np.array(faces)


def write_ply(fname, vertices, faces):
    print(f"[IO] Writing PLY: {fname} (V={len(vertices)}, F={len(faces)})")
    with open(fname, "wb") as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        )
        f.write(header.encode("ascii"))

        for v in vertices:
            f.write(struct.pack("<fff", *v))

        for tri in faces:
            f.write(struct.pack("<Biii", 3, *tri))


# ─────────────────────────────────────────────
# Bounding box
# ─────────────────────────────────────────────
def compute_bbox(voxel, vs):
    print("[BBox] Computing bounding box")
    xs, ys, zs = np.nonzero(voxel)

    bmin = np.array([xs.min(), ys.min(), zs.min()]) * vs
    bmax = np.array([xs.max()+1, ys.max()+1, zs.max()+1]) * vs

    print(f"[BBox] bmin: {bmin}, bmax: {bmax}")
    return bmin, bmax


def bbox_to_mesh(bmin, bmax):
    print("[BBox] Converting bbox to mesh")
    x0,y0,z0 = bmin
    x1,y1,z1 = bmax

    vertices = np.array([
        (x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
        (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1),
    ])

    faces = np.array([
        (0,1,2),(0,2,3),
        (4,5,6),(4,6,7),
        (0,1,5),(0,5,4),
        (2,3,7),(2,7,6),
        (1,2,6),(1,6,5),
        (3,0,4),(3,4,7),
    ])

    print(f"[BBox] bbox mesh vertices: {len(vertices)}, faces: {len(faces)}")
    return vertices, faces


# ─────────────────────────────────────────────
# Height from voxel
# ─────────────────────────────────────────────
def get_height_from_voxel(voxel, r, c, vs):
    # The GUI uses (row, col), while the voxel tensor is stored as (x, y, z).
    # Convert back to tensor coordinates before sampling the occupied column.
    x = int(c)
    y = int(r)
    if not (0 <= x < voxel.shape[0] and 0 <= y < voxel.shape[1]):
        raise ValueError(
            f"TX cell ({r},{c}) is outside the voxel footprint "
            f"(rows={voxel.shape[1]}, cols={voxel.shape[0]})."
        )

    col = voxel[x, y, :]
    occ = np.where(col > 0)[0]
    if len(occ) == 0:
        print(f"[Height] ({r},{c}) empty → default 0.1")
        return 0.1
    h = (occ.max() + 1) * vs
    print(f"[Height] ({r},{c}) → {h}")
    return h


# ─────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────
class VoxelSINRMapper:

    def __init__(self, voxel_file, frequency, voxel_size,
                 tx_positions=None, tx_cells=None,
                 tx_look_at_positions=None,
                 fixed_height=None,
                 voxel_data=None,
                 geometry_cache_key=None,
                 map_cell_size=None,
                 samples_per_tx=None,
                 scene_cache_variant=None,
                 radio_metric="sinr"):

        print("[Init] Initializing VoxelSINRMapper")

        self.voxel_file = voxel_file
        self.frequency = frequency
        self.vs = voxel_size
        self.voxel_data = None if voxel_data is None else np.asarray(voxel_data)
        self.geometry_cache_key = geometry_cache_key
        self.map_cell_size = float(map_cell_size) if map_cell_size is not None else float(voxel_size)
        self.samples_per_tx = int(samples_per_tx) if samples_per_tx is not None else 10**7
        self.scene_cache_variant = scene_cache_variant
        self.radio_metric = str(radio_metric or "sinr").lower()
        if self.radio_metric not in ("sinr", "snr", "rss", "path_gain"):
            raise ValueError(f"Unsupported radio_metric: {radio_metric}")

        self.tx_positions = None
        self.tx_cells = tx_cells
        self.tx_look_at_positions = None
        self.fixed_height = fixed_height

        print(f"[Init] voxel_file: {voxel_file}")
        print(f"[Init] frequency: {frequency}")
        print(f"[Init] voxel_size: {voxel_size}")
        print(f"[Init] map_cell_size: {self.map_cell_size}")
        print(f"[Init] samples_per_tx: {self.samples_per_tx}")
        print(f"[Init] fixed_height: {fixed_height}")
        print(f"[Init] scene_cache_variant: {scene_cache_variant}")
        print(f"[Init] radio_metric: {self.radio_metric}")

        if tx_positions is not None:
            tx_positions = np.asarray(tx_positions, dtype=float)
            if tx_positions.ndim == 1:
                tx_positions = tx_positions[None, :]
            self.tx_positions = tx_positions
            print(f"[Init] Using explicit TX positions: {self.tx_positions}")
        else:
            print(f"[Init] Using TX cells: {tx_cells}")

        if tx_look_at_positions is not None:
            tx_look_at_positions = np.asarray(tx_look_at_positions, dtype=float)
            if tx_look_at_positions.ndim == 1:
                tx_look_at_positions = tx_look_at_positions[None, :]
            self.tx_look_at_positions = tx_look_at_positions
            print(f"[Init] Using TX look-at positions: {self.tx_look_at_positions}")

    def compute_sinr_map(self):

        print("\n[Phase 1] Loading voxel")
        if self.voxel_data is not None:
            voxel = np.asarray(self.voxel_data)
            print("[Phase 1] using in-memory voxel tensor")
        else:
            voxel = np.load(self.voxel_file)
        print(f"[Phase 1] voxel shape: {voxel.shape}, dtype: {voxel.dtype}")

        print("\n[Phase 2] Mesh generation / cache lookup")
        geometry = build_cached_scene_geometry(
            voxel,
            self.vs,
            cache_key=self.geometry_cache_key,
            include_bbox=True,
        )
        ply_files = list(geometry["cluster_ply_files"])
        if geometry["bbox_ply"] is not None:
            ply_files.append(geometry["bbox_ply"])
        bmin = geometry["bmin"]
        bmax = geometry["bmax"]
        center = geometry["center"]
        size_xy = geometry["size_xy"]
        print(f"[Phase 2] cached objects: {len(ply_files)}")
        print(f"[Phase 3] center: {center}, size_xy: {size_xy}")

        print("\n[Phase 4] TX generation")
        if self.tx_positions is None and self.tx_cells is not None:
            tx_positions = []
            for r, c in self.tx_cells:
                x = float((c + 0.5) * self.vs)
                y = float((r + 0.5) * self.vs)

                if self.fixed_height is None:
                    z = float(get_height_from_voxel(voxel, r, c, self.vs))
                else:
                    z = float(self.fixed_height)
                    print(f"[Height] fixed height used: {z}")

                tx_positions.append([x, y, z])
                print(f"[TX] cell ({r},{c}) → ({x},{y},{z})")

            tx_positions = np.array(tx_positions, dtype=float)
        else:
            tx_positions = self.tx_positions
            print(f"[TX] Using provided positions: {tx_positions}")

        print("\n[Phase 5] Scene setup")
        with cached_static_rt_scene(
            geometry,
            frequency=self.frequency,
            include_bbox=True,
            variant=self.scene_cache_variant,
            log_prefix="SceneCache:RadioMap",
        ) as (scene, device_names):
            scene.tx_array = PlanarArray(
                num_rows=1,
                num_cols=1,
                pattern="tr38901",
                polarization="VH"
            )
            print("[Scene] TX array configured")

            for i, pos in enumerate(tx_positions):
                pos = [float(pos[0]), float(pos[1]), float(pos[2])]
                print(f"[Scene] Adding TX {i}: {pos}")

                tx_name = f"tx_{i}"
                if self.tx_look_at_positions is not None:
                    look_at_pos = self.tx_look_at_positions[min(i, len(self.tx_look_at_positions) - 1)]
                    look_at = [float(look_at_pos[0]), float(look_at_pos[1]), float(look_at_pos[2])]
                else:
                    look_at = [float(center[0]), float(center[1]), pos[2]]
                tx = Transmitter(
                    name=tx_name,
                    position=pos,
                    look_at=look_at,
                    power_dbm=5
                )
                scene.add(tx)
                device_names.add(tx_name)

            print("\n[Phase 6] Solving radio map")
            rm_solver = RadioMapSolver()

            rm = rm_solver(
                scene,
                max_depth=5,
                samples_per_tx=self.samples_per_tx,
                cell_size=(self.map_cell_size, self.map_cell_size),
                center=[float(center[0]), float(center[1]), 0.1],
                size=[float(size_xy[0]), float(size_xy[1])],
                orientation=[0, 0, 0]
            )
            if self.radio_metric == "sinr":
                radio_map = np.asarray(rm.sinr)
            elif self.radio_metric == "snr":
                rss = np.asarray(rm.rss, dtype=np.float32)
                noise = float(np.asarray(scene.thermal_noise_power).reshape(-1)[0])
                radio_map = rss / max(noise, 1e-30)
            elif self.radio_metric == "rss":
                radio_map = np.asarray(rm.rss, dtype=np.float32)
            else:
                radio_map = np.asarray(rm.path_gain, dtype=np.float32)

        print("[Phase 6] Solve complete")
        print(f"[Output] {self.radio_metric} shape: {radio_map.shape}")
        print(f"[Output] {self.radio_metric} stats: min={np.min(radio_map)}, max={np.max(radio_map)}")

        return radio_map
