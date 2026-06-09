"""Color-mapping helpers for SINR and zone overlays."""

from __future__ import annotations

import os
import re
import time

import numpy as np

from .config import EMPTY_COLOR, HAS_PIL, Image, ZONE_DANGER_RGB, ZONE_FRIEND_RGB
from .utils import hex_to_rgb


def _build_sinr_cmap():
    try:
        import matplotlib.pyplot as plt
        lut = (plt.get_cmap("viridis")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        return lut
    except Exception:
        pass
    key = np.array([
        [68, 1, 84], [72, 20, 103], [71, 40, 122], [62, 60, 140],
        [49, 80, 152], [38, 100, 158], [31, 120, 160], [30, 140, 156],
        [40, 160, 143], [62, 180, 120], [95, 197, 91], [134, 211, 57],
        [173, 220, 44], [210, 225, 27], [240, 228, 26], [253, 231, 37],
    ], dtype=np.float32)
    t_key = np.linspace(0, 1, len(key))
    t = np.linspace(0, 1, 256)
    out = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        out[:, ch] = np.clip(np.interp(t, t_key, key[:, ch]), 0, 255).astype(np.uint8)
    return out


SINR_CMAP = _build_sinr_cmap()
SINR_CMAP_MAX_IDX = 210


def sinr_to_rgb_array(sinr_map, rows, cols):
    """Resample a SINR map to grid size and colorize it for Tk display."""
    sinr_db = 10.0 * np.log10(np.maximum(sinr_map, 1e-12))
    sm_r, sm_c = sinr_db.shape
    row_idx = (np.arange(rows) * sm_r / rows).astype(int).clip(0, sm_r - 1)
    col_idx = (np.arange(cols) * sm_c / cols).astype(int).clip(0, sm_c - 1)
    resampled = sinr_db[np.ix_(row_idx, col_idx)]
    finite_mask = np.isfinite(resampled)
    finite = resampled[finite_mask]
    if finite.size == 0:
        return np.full((rows, cols, 3), hex_to_rgb(EMPTY_COLOR), dtype=np.uint8)
    vmin = float(np.percentile(finite, 5))
    vmax = float(np.percentile(finite, 90))
    if vmax <= vmin:
        vmax = vmin + 1.0
    if vmax - vmin < 10.0:
        vmid = (vmax + vmin) / 2.0
        vmin, vmax = vmid - 5.0, vmid + 5.0
    rgb = np.full((rows, cols, 3), hex_to_rgb(EMPTY_COLOR), dtype=np.uint8)
    normed = np.zeros_like(resampled, dtype=np.float32)
    normed[finite_mask] = np.clip((resampled[finite_mask] - vmin) / (vmax - vmin), 0.0, 1.0)
    indices = np.zeros_like(resampled, dtype=np.uint8)
    indices[finite_mask] = (normed[finite_mask] * SINR_CMAP_MAX_IDX).astype(np.uint8)
    rgb[finite_mask] = SINR_CMAP[indices[finite_mask]]
    return rgb


def zone_to_rgb_array(zone_map: np.ndarray) -> np.ndarray:
    """Convert zone map values into an RGB overlay array."""
    rows, cols = zone_map.shape
    out = np.full((rows, cols, 3), hex_to_rgb(EMPTY_COLOR), dtype=np.uint8)
    out[zone_map == 1] = ZONE_FRIEND_RGB
    out[zone_map == -1] = ZONE_DANGER_RGB
    return out


def _filename_part(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return value.strip("._-") or "rem"


def _artifact_folder(prefix: str, label: str) -> tuple[str, str]:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root_dir = os.path.join(repo_root, "screenshots")
    os.makedirs(root_dir, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    millis = int((time.time() % 1.0) * 1000.0)
    name_parts = [_filename_part(prefix)]
    if label:
        name_parts.append(_filename_part(label))
    folder_name = f"{'_'.join(name_parts)}_{stamp}_{millis:03d}"
    folder_path = os.path.join(root_dir, folder_name)

    suffix = 1
    while os.path.exists(folder_path):
        folder_path = os.path.join(root_dir, f"{folder_name}_{suffix:02d}")
        suffix += 1
    os.makedirs(folder_path, exist_ok=False)
    return root_dir, folder_path


def save_rem_artifacts(
    rgb_array: np.ndarray,
    data_array: np.ndarray,
    *,
    prefix: str = "rem",
    label: str = "",
) -> dict[str, str]:
    """Save a REM PNG + NPY bundle into a timestamped folder under ``screenshots/``."""
    if not HAS_PIL or Image is None:
        raise RuntimeError("Pillow is required to save REM images.")

    rgb = np.asarray(rgb_array)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected an RGB overlay with shape [H, W, 3], got {rgb.shape}.")
    rgb = np.clip(rgb, 0, 255).astype(np.uint8, copy=False)

    _, folder_path = _artifact_folder(prefix, label)
    png_path = os.path.join(folder_path, "rem.png")
    npy_path = os.path.join(folder_path, "rem.npy")

    Image.fromarray(rgb, "RGB").save(png_path)
    np.save(npy_path, np.asarray(data_array))
    return {
        "folder_path": folder_path,
        "png_path": png_path,
        "npy_path": npy_path,
    }


def save_rgb_overlay(rgb_array: np.ndarray, *, prefix: str = "rem", label: str = "") -> str:
    """Save an RGB REM overlay to ``screenshots/`` and return the file path."""
    if not HAS_PIL or Image is None:
        raise RuntimeError("Pillow is required to save REM images.")
    arr = np.asarray(rgb_array)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an RGB overlay with shape [H, W, 3], got {arr.shape}.")
    arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)

    out_dir, folder_path = _artifact_folder(prefix, label)
    filename = f"{os.path.basename(folder_path)}.png"
    out_path = os.path.join(out_dir, filename)
    Image.fromarray(arr, "RGB").save(out_path)
    return out_path
