from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import threading

import numpy as np


FACE_DELTAS = [
    (+1, 0, 0),
    (-1, 0, 0),
    (0, +1, 0),
    (0, -1, 0),
    (0, 0, +1),
    (0, 0, -1),
]

FACE_VERTS = {
    (1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    (-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
    (0, 1, 0): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
    (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
}

_CACHE_ROOT = os.path.join(tempfile.gettempdir(), "voxel_tool_rt_mesh_cache")
_CACHE_LOCK = threading.Lock()
_CACHE_ENTRIES: dict[str, dict] = {}
_KEY_LOCKS: dict[str, threading.Lock] = {}


def _get_key_lock(cache_id: str) -> threading.Lock:
    with _CACHE_LOCK:
        lock = _KEY_LOCKS.get(cache_id)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[cache_id] = lock
        return lock


def voxel_to_mesh(mask: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    vertex_ids: dict[tuple[float, float, float], int] = {}

    def get_vertex_id(vertex: tuple[float, float, float]) -> int:
        vid = vertex_ids.get(vertex)
        if vid is None:
            vid = len(vertices)
            vertex_ids[vertex] = vid
            vertices.append(vertex)
        return vid

    for x, y, z in zip(*np.nonzero(mask)):
        for delta in FACE_DELTAS:
            nx, ny, nz = x + delta[0], y + delta[1], z + delta[2]
            if (
                0 <= nx < mask.shape[0]
                and 0 <= ny < mask.shape[1]
                and 0 <= nz < mask.shape[2]
                and mask[nx, ny, nz]
            ):
                continue

            quad: list[int] = []
            for vx, vy, vz in FACE_VERTS[delta]:
                px = float((x + vx) * voxel_size)
                py = float((y + vy) * voxel_size)
                pz = float((z + vz) * voxel_size)
                quad.append(get_vertex_id((px, py, pz)))

            faces.append([quad[0], quad[1], quad[2]])
            faces.append([quad[0], quad[2], quad[3]])

    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def write_ply(path: str, vertices: np.ndarray, faces: np.ndarray):
    with open(path, "wb") as fh:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        )
        fh.write(header.encode("ascii"))

        for vertex in vertices:
            fh.write(struct.pack("<fff", *vertex))

        for face in faces:
            fh.write(struct.pack("<Biii", 3, *face))


def compute_bbox(voxel: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    xs, ys, zs = np.nonzero(voxel)
    if xs.size == 0:
        raise ValueError("Cannot build RT geometry from an empty voxel tensor.")
    bmin = np.array([xs.min(), ys.min(), zs.min()], dtype=np.float32) * float(voxel_size)
    bmax = np.array([xs.max() + 1, ys.max() + 1, zs.max() + 1], dtype=np.float32) * float(voxel_size)
    return bmin, bmax


def bbox_to_mesh(bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = [float(v) for v in bmin]
    x1, y1, z1 = [float(v) for v in bmax]
    vertices = np.array(
        [
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            (0, 1, 2),
            (0, 2, 3),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (1, 2, 6),
            (1, 6, 5),
            (3, 0, 4),
            (3, 4, 7),
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _cache_id(voxel: np.ndarray, voxel_size: float, cache_key: str | None) -> str:
    digest = hashlib.sha1()
    digest.update(f"voxel_size={float(voxel_size):.12g}|".encode("utf-8"))
    if cache_key:
        digest.update(f"cache_key={cache_key}".encode("utf-8"))
    else:
        arr = np.ascontiguousarray(voxel)
        digest.update(str(arr.shape).encode("utf-8"))
        digest.update(str(arr.dtype).encode("utf-8"))
        digest.update(memoryview(arr.view(np.uint8)))
    return digest.hexdigest()


def _entry_is_valid(entry: dict | None, *, include_bbox: bool) -> bool:
    if not entry:
        return False
    cluster_paths = entry.get("cluster_ply_files", [])
    if not cluster_paths or any(not os.path.exists(path) for path in cluster_paths):
        return False
    if include_bbox:
        bbox_path = entry.get("bbox_ply")
        if not bbox_path or not os.path.exists(bbox_path):
            return False
    return True


def build_cached_scene_geometry(
    voxel: np.ndarray,
    voxel_size: float,
    *,
    cache_key: str | None = None,
    include_bbox: bool = False,
) -> dict:
    voxel = np.asarray(voxel)
    if voxel.ndim != 3:
        raise ValueError(f"Expected a 3D voxel tensor, got shape {voxel.shape}.")

    cache_id = _cache_id(voxel, voxel_size, cache_key)
    cache_lock = _get_key_lock(cache_id)

    with cache_lock:
        cached = _CACHE_ENTRIES.get(cache_id)
        if _entry_is_valid(cached, include_bbox=include_bbox):
            print(f"[MeshCache] HIT {cache_id[:12]}")
            return cached

        os.makedirs(_CACHE_ROOT, exist_ok=True)
        cache_dir = os.path.join(_CACHE_ROOT, cache_id)
        os.makedirs(cache_dir, exist_ok=True)

        cluster_ids = [int(cid) for cid in np.unique(voxel) if int(cid) != 0]
        cluster_ids.sort()
        cluster_paths: list[str] = []

        print(f"[MeshCache] BUILD {cache_id[:12]} clusters={len(cluster_ids)} include_bbox={int(include_bbox)}")
        for cid in cluster_ids:
            path = os.path.join(cache_dir, f"cluster_{cid}.ply")
            if not os.path.exists(path):
                mask = voxel == cid
                vertices, faces = voxel_to_mesh(mask, voxel_size)
                write_ply(path, vertices, faces)
            cluster_paths.append(path)

        bmin, bmax = compute_bbox(voxel, voxel_size)
        center = (bmin + bmax) / 2.0
        size_xy = (bmax - bmin)[:2]

        bbox_path = os.path.join(cache_dir, "bbox.ply") if include_bbox else None
        if include_bbox and bbox_path is not None and not os.path.exists(bbox_path):
            bbox_vertices, bbox_faces = bbox_to_mesh(bmin, bmax)
            write_ply(bbox_path, bbox_vertices, bbox_faces)

        entry = {
            "cache_id": cache_id,
            "cache_dir": cache_dir,
            "cluster_ids": cluster_ids,
            "cluster_ply_files": cluster_paths,
            "bbox_ply": bbox_path,
            "bmin": np.array(bmin, dtype=np.float32, copy=True),
            "bmax": np.array(bmax, dtype=np.float32, copy=True),
            "center": np.array(center, dtype=np.float32, copy=True),
            "size_xy": np.array(size_xy, dtype=np.float32, copy=True),
        }
        _CACHE_ENTRIES[cache_id] = entry
        return entry
