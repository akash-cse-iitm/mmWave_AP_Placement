from __future__ import annotations

from contextlib import contextmanager
import threading

from sionna.rt import ITURadioMaterial, SceneObject, load_scene


_SCENE_CACHE_LOCK = threading.Lock()
_SCENE_CACHE: dict[tuple, dict] = {}


def _scene_key(geometry: dict, *, frequency: float, include_bbox: bool, variant: str | None = None) -> tuple:
    ply_files = list(geometry.get("cluster_ply_files", ()))
    if include_bbox and geometry.get("bbox_ply") is not None:
        ply_files.append(geometry["bbox_ply"])
    return (
        str(geometry.get("cache_id", "")),
        float(frequency),
        bool(include_bbox),
        str(variant or "default"),
        tuple(ply_files),
    )


def _remove_known_devices(scene, entry: dict):
    for name in list(entry.get("device_names", ())):
        try:
            scene.remove(name)
        except Exception:
            pass
    entry["device_names"] = set()


@contextmanager
def cached_static_rt_scene(
    geometry: dict,
    *,
    frequency: float,
    include_bbox: bool,
    variant: str | None = None,
    log_prefix: str = "SceneCache",
):
    """Yield a Sionna scene whose static mesh objects are already loaded.

    The scene is locked while yielded because TX/RX devices are mutable scene
    state. Callers should add their transmitters/receivers and solve inside the
    context. Static cluster objects remain cached; dynamic devices are removed
    before and after each use.
    """
    key = _scene_key(geometry, frequency=frequency, include_bbox=include_bbox, variant=variant)
    with _SCENE_CACHE_LOCK:
        entry = _SCENE_CACHE.get(key)
        if entry is None:
            entry = {"scene": None, "lock": threading.Lock(), "device_names": set()}
            _SCENE_CACHE[key] = entry

    lock = entry["lock"]
    with lock:
        scene = entry.get("scene")
        cache_id = str(geometry.get("cache_id", ""))[:12]
        variant_label = str(variant or "default")
        if scene is None:
            ply_files = list(geometry.get("cluster_ply_files", ()))
            if include_bbox and geometry.get("bbox_ply") is not None:
                ply_files.append(geometry["bbox_ply"])
            print(f"[{log_prefix}] MISS layout={cache_id} variant={variant_label} static_objects={len(ply_files)}")
            scene = load_scene()
            scene.frequency = float(frequency)
            objects = [
                SceneObject(
                    fname=fpath,
                    name=f"obj_{idx}",
                    radio_material=ITURadioMaterial(
                        name=f"mat_{idx}",
                        itu_type="metal",
                        thickness=0.01,
                    ),
                )
                for idx, fpath in enumerate(ply_files)
            ]
            scene.edit(add=objects)
            entry["scene"] = scene
        else:
            print(f"[{log_prefix}] HIT layout={cache_id} variant={variant_label}")
            scene.frequency = float(frequency)
            _remove_known_devices(scene, entry)

        try:
            yield scene, entry["device_names"]
        finally:
            _remove_known_devices(scene, entry)
