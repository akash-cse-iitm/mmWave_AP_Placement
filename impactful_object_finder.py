import os
import struct
import json
import numpy as np

from sionna.rt import (
    Transmitter, Receiver, PlanarArray, PathSolver
)
from rt_mesh_cache import build_cached_scene_geometry
from rt_scene_cache import cached_static_rt_scene

# ─────────────────────────────────────────────
# JSON
# ─────────────────────────────────────────────
def process_tx_rx_json(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    rx_array = np.array([[p["row"], p["col"]] for p in data["rx_zone"]], dtype=int)
    tx_array = np.array([[p["row"], p["col"]] for p in data["tx"]], dtype=int)

    print(f"[JSON] RX={len(rx_array)}, TX={len(tx_array)}")
    return rx_array, tx_array


def prepare_rx_array(rx_grid_size, current_cell_size, rx_array):
    scale = int(round(rx_grid_size / current_cell_size))
    coarse = rx_array // scale
    coarse, first_idx = np.unique(coarse, axis=0, return_index=True)
    rx_array_m = (coarse + 0.5) * rx_grid_size
    representatives = rx_array[first_idx]
    print(f"[RX] Downsampled: {len(rx_array)} → {len(rx_array_m)}")
    return rx_array_m, representatives


# ─────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────
FACE_DELTAS = [
    (+1,0,0),(-1,0,0),
    (0,1,0),(0,-1,0),
    (0,0,1),(0,0,-1)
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
    vertices, faces, vmap = [], [], {}

    def get_vid(v):
        if v not in vmap:
            vmap[v] = len(vertices)
            vertices.append(v)
        return vmap[v]

    for x,y,z in zip(*np.nonzero(mask)):
        for d in FACE_DELTAS:
            nx,ny,nz = x+d[0], y+d[1], z+d[2]
            if (0<=nx<mask.shape[0] and 0<=ny<mask.shape[1] and 0<=nz<mask.shape[2] and mask[nx,ny,nz]):
                continue

            quad=[]
            for vx,vy,vz in FACE_VERTS[d]:
                px=(x+vx)*vs
                py=(y+vy)*vs
                pz=(z+vz)*vs
                quad.append(get_vid((px,py,pz)))

            faces.append([quad[0],quad[1],quad[2]])
            faces.append([quad[0],quad[2],quad[3]])

    return np.array(vertices), np.array(faces)


def write_ply(fname, vertices, faces):
    print(f"[PLY] Writing binary: {fname}")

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


def compute_bbox(voxel, vs):
    xs,ys,zs = np.nonzero(voxel)
    bmin = np.array([xs.min(), ys.min(), zs.min()]) * vs
    bmax = np.array([xs.max()+1, ys.max()+1, zs.max()+1]) * vs
    return bmin, bmax


def get_height_from_voxel(voxel, r, c, vs):
    x = int(np.clip(c, 0, voxel.shape[0] - 1))
    y = int(np.clip(r, 0, voxel.shape[1] - 1))
    col = voxel[x, y, :]
    occ = np.where(col>0)[0]
    return 1.5 if len(occ)==0 else (occ.max()+1)*vs


# ─────────────────────────────────────────────
# Ray utils
# ─────────────────────────────────────────────
def world_to_voxel(coords, vs):
    """
    Convert world-space coordinates back into full tensor voxel indices.

    The simulator's 2D label map is projected from the full tensor grid with
    row=y and col=x. The scene geometry is also authored in that same absolute
    tensor space, so subtracting the occupied-scene bounding box here shifts
    debug traces away from the visible TX/RX markers.
    """
    return np.floor(coords / vs).astype(int)


def extract_valid_vertices(vx,vy,vz):
    coords = np.stack([vx,vy,vz],axis=1)
    valid=[]
    for c in coords:
        if np.allclose(c,0):
            break
        valid.append(c)
    return np.array(valid)


def bresenham_3d(p0,p1):
    x0,y0,z0=p0
    x1,y1,z1=p1

    dx,dy,dz = abs(x1-x0),abs(y1-y0),abs(z1-z0)
    xs,ys,zs = (1 if x1>x0 else -1,
                1 if y1>y0 else -1,
                1 if z1>z0 else -1)

    pts=[]

    if dx>=dy and dx>=dz:
        p1e,p2e = 2*dy-dx,2*dz-dx
        while x0!=x1:
            pts.append((x0,y0,z0)); x0+=xs
            if p1e>=0: y0+=ys; p1e-=2*dx
            if p2e>=0: z0+=zs; p2e-=2*dx
            p1e+=2*dy; p2e+=2*dz

    elif dy>=dx and dy>=dz:
        p1e,p2e = 2*dx-dy,2*dz-dy
        while y0!=y1:
            pts.append((x0,y0,z0)); y0+=ys
            if p1e>=0: x0+=xs; p1e-=2*dy
            if p2e>=0: z0+=zs; p2e-=2*dy
            p1e+=2*dx; p2e+=2*dz

    else:
        p1e,p2e = 2*dy-dz,2*dx-dz
        while z0!=z1:
            pts.append((x0,y0,z0)); z0+=zs
            if p1e>=0: y0+=ys; p1e-=2*dz
            if p2e>=0: x0+=xs; p2e-=2*dz
            p1e+=2*dy; p2e+=2*dx

    pts.append((x1,y1,z1))
    return pts


def _to_numpy(arr):
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.array(arr)


def _normalize_device_points(points, expected_count):
    pts = np.asarray(_to_numpy(points), dtype=float)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] != expected_count and pts.ndim == 2 and pts.shape[0] == 3 and pts.shape[1] == expected_count:
        pts = pts.T
    if pts.shape[0] != expected_count and pts.ndim == 2 and pts.shape[-1] == 3:
        pts = pts.reshape(expected_count, 3)
    return pts[:, :3]


def _collapse_paths_geometry(paths):
    valid = np.asarray(_to_numpy(paths.valid), dtype=bool)
    vertices = np.asarray(_to_numpy(paths.vertices), dtype=float)

    if valid.ndim == 5:
        valid = valid[:, 0, :, 0, :]
    else:
        valid = np.squeeze(valid)
    if valid.ndim != 3:
        raise ValueError(f"Unexpected valid-path tensor shape: {valid.shape}")

    if vertices.ndim == 7:
        vertices = vertices[:, :, 0, :, 0, :, :]
    else:
        vertices = np.squeeze(vertices)
    if vertices.ndim != 5:
        raise ValueError(f"Unexpected path-vertex tensor shape: {vertices.shape}")

    sources = _normalize_device_points(paths.sources, valid.shape[1])
    targets = _normalize_device_points(paths.targets, valid.shape[0])
    return valid, vertices, sources, targets


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def impactful_object_finder(voxel_file=None, txrx_json=None,
                             frequency=3.5e9,
                             voxel_size=0.05,
                             rx_grid_size=1.0,
                             return_debug=False,
                             voxel_data=None,
                             tx_cells=None,
                             rx_cells=None,
                             geometry_cache_key=None,
                             scene_cache_variant=None):

    print("\n[ImpactfulObjectFinder] START")

    if voxel_data is not None:
        voxel = np.asarray(voxel_data)
        print("[ImpactfulObjectFinder] using in-memory voxel tensor")
    else:
        voxel = np.load(voxel_file)
    bmin,bmax = compute_bbox(voxel, voxel_size)
    center = (bmin+bmax)/2

    geometry = build_cached_scene_geometry(
        voxel,
        voxel_size,
        cache_key=geometry_cache_key,
        include_bbox=False,
    )
    ply_files = list(geometry["cluster_ply_files"])

    # ---- RX / TX ----
    if tx_cells is not None and rx_cells is not None:
        tx_array = np.asarray(tx_cells, dtype=int)
        rx_array = np.asarray(sorted(rx_cells), dtype=int)
        print(f"[JSON] RX={len(rx_array)}, TX={len(tx_array)} (direct)")
    else:
        rx_array, tx_array = process_tx_rx_json(txrx_json)
    rx_array_m, rx_representatives = prepare_rx_array(rx_grid_size, voxel_size, rx_array)

    with cached_static_rt_scene(
        geometry,
        frequency=frequency,
        include_bbox=False,
        variant=scene_cache_variant,
        log_prefix="SceneCache:Rays",
    ) as (scene, device_names):
        scene.tx_array = PlanarArray(
            num_rows=1,
            num_cols=1,
            pattern="tr38901",
            polarization="VH"
        )
        print("[Scene] TX array configured")
        
        scene.rx_array = PlanarArray(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="dipole",
            polarization="cross"
        )

        for i,r in enumerate(rx_array_m):
            rx_name = f"rx_{i}"
            scene.add(Receiver(
                name=rx_name,
                position=[float(r[1]),float(r[0]),1.5]
            ))
            device_names.add(rx_name)

        for i,(r,c) in enumerate(tx_array):
            # Keep the debug ray origin aligned with the visible TX marker,
            # which is drawn at the center of the selected grid cell.
            x = (c + 0.5) * voxel_size
            y = (r + 0.5) * voxel_size
            z = get_height_from_voxel(voxel, r, c, voxel_size)

            tx_name = f"tx_{i}"
            scene.add(Transmitter(
                name=tx_name,
                position=[float(x),float(y),float(z)],
                look_at=[float(center[0]),float(center[1]),float(z)],
                power_dbm=44
            ))
            device_names.add(tx_name)

        print("[Scene] Ready")

        # ---- RT ----
        paths = PathSolver()(
            scene=scene,
            max_depth=5,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=True,
            synthetic_array=False,
            seed=41
        )
        valid_paths, path_vertices, sources, targets = _collapse_paths_geometry(paths)

    print("[RT] Done")

    # ---- aggregation ----
    counts={}
    ray_paths_2d = []
    voxel_hit_cells = set()
    pair_counts = {}
    pair_rays = {}
    pair_inputs = {}
    pair_scores = {}

    for rx_idx in range(valid_paths.shape[0]):
        for tx_idx in range(valid_paths.shape[1]):
            pair_key = (int(tx_idx), int(rx_idx))
            pair_inputs[pair_key] = {
                "tx_cell": tuple(int(v) for v in tx_array[tx_idx]),
                "rx_cell": tuple(int(v) for v in rx_representatives[rx_idx]),
            }
            pair_counts[pair_key] = {}
            pair_rays[pair_key] = []
            pair_scores[pair_key] = 0.0

            for path_idx in range(valid_paths.shape[2]):
                if not valid_paths[rx_idx, tx_idx, path_idx]:
                    continue

                interactions = []
                for depth_idx in range(path_vertices.shape[0]):
                    vertex = np.asarray(path_vertices[depth_idx, rx_idx, tx_idx, path_idx], dtype=float)
                    if np.allclose(vertex, 0.0):
                        break
                    interactions.append(vertex)

                points = [np.asarray(sources[tx_idx], dtype=float)]
                points.extend(interactions)
                points.append(np.asarray(targets[rx_idx], dtype=float))

                path_len = 0.0
                for start_pt, end_pt in zip(points, points[1:]):
                    path_len += float(np.linalg.norm(np.asarray(end_pt, dtype=float) - np.asarray(start_pt, dtype=float)))
                interaction_penalty = float((len(interactions) + 1) ** 2)
                pair_scores[pair_key] += 1.0 / max((path_len * path_len) * interaction_penalty, 1e-12)

                ray_proj = []
                ray_voxels = []
                hit_oids = []

                for start_pt, end_pt in zip(points, points[1:]):
                    start_vox = tuple(int(v) for v in world_to_voxel(np.asarray([start_pt]), voxel_size)[0])
                    end_vox = tuple(int(v) for v in world_to_voxel(np.asarray([end_pt]), voxel_size)[0])
                    seg = bresenham_3d(start_vox, end_vox)

                    for (x, y, z) in seg:
                        if (
                            0 <= x < voxel.shape[0]
                            and 0 <= y < voxel.shape[1]
                            and 0 <= z < voxel.shape[2]
                        ):
                            voxel_cell = (int(x), int(y), int(z))
                            if not ray_voxels or ray_voxels[-1] != voxel_cell:
                                ray_voxels.append(voxel_cell)

                            cell_2d = (int(y), int(x))
                            if not ray_proj or ray_proj[-1] != cell_2d:
                                ray_proj.append(cell_2d)

                            cid = int(voxel[x, y, z])
                            if cid != 0:
                                counts[cid] = counts.get(cid, 0) + 1
                                pair_counts[pair_key][cid] = pair_counts[pair_key].get(cid, 0) + 1
                                voxel_hit_cells.add(cell_2d)
                                hit_oids.append(cid)

                if ray_voxels:
                    ray_info = {
                        "tx_index": int(tx_idx),
                        "rx_index": int(rx_idx),
                        "path_index": int(path_idx),
                        "ray_path": list(ray_proj),
                        "voxels_3d": list(ray_voxels),
                        "hit_oids": list(hit_oids),
                    }
                    pair_rays[pair_key].append(ray_info)
                    if len(ray_proj) >= 2:
                        ray_paths_2d.append(list(ray_proj))

    print("[ImpactfulObjectFinder] DONE")
    if return_debug:
        return {
            "counts": counts,
            "ray_paths": ray_paths_2d,
            "voxel_hits": sorted(voxel_hit_cells),
            "pair_counts": pair_counts,
            "pair_rays": pair_rays,
            "pair_inputs": pair_inputs,
            "pair_scores": pair_scores,
        }
    return counts
