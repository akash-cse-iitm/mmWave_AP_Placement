# CS6651: Recent Topics in IoT
- title: Vision-Driven Digital Twin for mmWave AP Placement in Dynamic Indoor Scenarios
- author: Akash Kumar Paul (CS25S016)
- Indian Institute of Technology Madras


# IoT6651 mmWave Digital-Twin AP Placement Tool

This README is the current handoff guide for the project. It records the final tool behavior, UI state, important algorithms, and the exact files to edit when changing the AP-placement or REM-coverage tools.

## What This Project Does

The project is a Python/Tkinter desktop tool for indoor 60 GHz mmWave access-point placement over a voxelized digital twin.

The current system supports two related workflows:

- `main.py`: automatic single-AP placement for painted RX zones.
- `find_coverage.py`: manual/baseline REM coverage evaluation for chosen TX positions such as center, corners, or user-clicked TX.

Both workflows use the same shared rendering, RX-zone painting, TX/RX marker drawing, Sionna-based radio-map computation, and calibrated throughput reporting.

## How To Run

Use the project conda environment. The default shell Python may not have `numpy`, `sionna`, or other required packages. First install the conda environment required packages using the `3d_env.yml` file. 

```bash
conda run -n 3d_env python main.py
```

```bash
conda run -n 3d_env python find_coverage.py voxel_tensor.npy
```

You can also start `find_coverage.py` without an argument and load the map from the UI.

```bash
conda run -n 3d_env python find_coverage.py
```

## Main Entrypoints

### `main.py`

Launches the automatic AP-placement GUI through `lib.app.cli()`.

Current behavior:

- Opens the AP Placement window.
- Loads a 3D voxel tensor or a 2D map.
- Lets the user paint one or more RX zones.
- Builds or reuses the AP cache.
- Finds a recommended wall-side TX/AP position.
- Displays the selected TX, RX zones, radio map, and calibrated per-zone throughput.

### `find_coverage.py`

Launches a standalone REM coverage/baseline GUI.

Current behavior:

- Reuses `SimulatorTab`.
- Allows manual `Add TX` placement by clicking on the map.
- Allows baseline TX placement using `TX Center` and `TX Corners`.
- Allows RX-zone painting.
- The action button is named `REM`.
- Pressing `REM` computes radio environment maps and RX-zone throughput.
- For mmWave directionality, each TX is oriented toward the centroid of the painted RX zone during REM computation.
- It supports multi-TX navigation with `PREV`/`NEXT` and aggregate views.

## Current UI Theme

The tool is currently in light mode.

Shared theme values live in [lib/config.py](lib/config.py):

```python
EMPTY_COLOR = "#f8fafc"
GRID_COLOR = "#e2e8f0"
BG = "#f1f5f9"
PANEL_BG = "#ffffff"
```

Common light-mode button colors are hardcoded in UI files:

- Normal button background: `#e2e8f0`
- Active/hover background: `#dbeafe`
- Dark blue UI text/accent replacing yellow/orange: `#0f3b82`
- Main blue accent: `#0369a1`

If future changes need global light/dark theme changes, start with:

- [lib/config.py](lib/config.py)
- [lib/tabs/_module.py](lib/tabs/_module.py)
- [lib/ui/_module.py](lib/ui/_module.py)
- [find_coverage.py](find_coverage.py)

## Current Marker And Paint Colors

Shared marker constants live in [lib/config.py](lib/config.py):

```python
TX_MARKER_COLOR = "#dd0000"
RX_MARKER_COLOR = "#7f8c8d"
TX_MARKER_OUTLINE = "#ffffff"
RX_MARKER_OUTLINE = "#6b7280"
TX_MARKER_LABEL = "TX"
RX_MARKER_LABEL = "RX"
```

RX-zone paint fill lives in [lib/tabs/_module.py](lib/tabs/_module.py):

```python
_RX_ZONE_FILL = "#E8E8E8"
```

The RX-zone fill is conditional in `SimulatorTab._draw_all_markers()`:

- Before REM/SINR is visible, painted RX-zone cells use `_RX_ZONE_FILL`, currently `#E8E8E8`.
- When a REM/SINR overlay is visible, painted RX-zone cells are drawn as solid white `#ffffff` with no stipple pattern so they stand out on the heatmap.
- If changing `_RX_ZONE_FILL` appears to have no effect, check whether a REM overlay is currently visible; the white REM override is intentional.

Current map-marker behavior:

- TX marker is a red circle.
- TX label is red.
- RX painted-zone cells are light gray `#E8E8E8` before REM and white `#ffffff` when REM is visible.
- RX painted-zone outline is gray `#6b7280`.
- RX label text is aqua `#00ffff`.
- RX labels are `RX`, `RX1`, `RX2`, etc.
- Multiple RX zones are created by separate press-drag-release paint strokes.

The TX/RX drawing code is in:

- [lib/tabs/_module.py](lib/tabs/_module.py), method `SimulatorTab._draw_all_markers()`

## AP Placement Workflow In `main.py`

The AP Placement workflow is implemented by `APPlacementTab`, which subclasses `SimulatorTab`.

Important files:

- [main.py](main.py): launcher.
- [lib/app.py](lib/app.py): creates the Tk app and attaches `APPlacementTab`.
- [lib/tabs/_module.py](lib/tabs/_module.py): contains `SimulatorTab` and `APPlacementTab`.
- [lib/ap_incremental.py](lib/ap_incremental.py): cache-aware AP search.
- [voxelmap_to_sinr.py](voxelmap_to_sinr.py): Sionna/SINR/REM mapper.
- [lib/throughput_model.py](lib/throughput_model.py): calibrated dB-to-Mbps conversion.

User flow:

1. Click `Load Map`.
2. Load a 3D tensor such as `voxel_tensor.npy` for full SINR/AP functionality.
3. Click `Paint RX Zone`.
4. Paint RX1 by press-drag-release.
5. Paint RX2 by pressing/dragging/releasing again, if needed.
6. Optionally click `Build Cache`.
7. Click `Find TX Position`.
8. The tool searches wall-side AP candidates, selects the best TX, renders the REM/SINR map, and reports throughput.

Important current AP UI choices:

- The old AP-placement title on the far left was removed.
- The `Reset Layout` button no longer uses a return arrow icon.
- The `Find TX Position` button is intentionally compact.
- Status/cache text is simplified.
- Pseudo-receiver count is not shown in the UI.
- Important visible cache info is only cache state and coarse-TX count.

## Coverage/REM Workflow In `find_coverage.py`

`find_coverage.py` is for baseline coverage testing rather than automatic TX search.

User flow:

1. Run `find_coverage.py`.
2. Load a tensor-backed map.
3. Place TX manually using `Add TX`, or choose `TX Center` / `TX Corners`.
4. Paint RX zones.
5. Click `REM`.
6. Inspect the REM heatmap and throughput display.

Important current coverage behavior:

- The extra `REM COVERAGE` text before the `Load Map` button was removed.
- The tab name still shows `REM COVERAGE`.
- Cluster colors use the normal `PALETTE` from `lib/config.py`, same as `main.py`.
- The previous gray-only cluster override was removed.
- The dashed TX-to-RX visual direction line was removed.
- Internally, TX still points toward RX-zone centroid for mmWave REM computation.

Technical note:

- `find_coverage.py` overrides `SimulatorTab._compute_sinr_summary()`.
- It passes `tx_look_at_positions` into `VoxelSINRMapper`.
- This keeps the REM physically closer to a directed mmWave link without drawing visual arrows on the map.

## Digital Twin And Map Loading

The tool supports three map input styles:

- 3D voxel tensor `.npy`
- 2D label map `.npy`
- CSV cluster map

For AP placement and REM computation, prefer loading a 3D tensor. A 2D map can be displayed and edited, but SINR/REM requires the 3D tensor so the scene can be reconstructed and ray traced.

Projection and reconstruction files:

- [lib/data/_module.py](lib/data/_module.py), class `Projection2D`
- [lib/data/_module.py](lib/data/_module.py), function `reconstruct_3d_tensor()`

## RX Zone Semantics

RX painting is stroke-based.

- One press-drag-release creates one RX zone.
- First stroke is RX1.
- Second stroke is RX2.
- Third stroke is RX3.

The union of all RX zones is used for aggregate scoring, while per-zone throughput is reported separately.

Relevant code:

- `SimulatorTab._begin_rx_zone()`
- `SimulatorTab._paint_rx_cell()`
- `SimulatorTab._finish_rx_zone()`
- `SimulatorTab._rx_zone_components()`
- `SimulatorTab._add_rx_zone_throughputs()`

All are in [lib/tabs/_module.py](lib/tabs/_module.py).

## Throughput Model

The UI displays calibrated Mbps, not raw dB.

The conversion is implemented in:

- [lib/throughput_model.py](lib/throughput_model.py)

Current interpretation:

- The radio pipeline produces SINR/SNR-like dB values.
- A calibrated Shannon-style model maps those values to Mbps.
- The model is configured for a 60 GHz MikroTik-style mmWave AP.
- Bandwidth assumption: 2.16 GHz.
- Ethernet bottleneck cap: 942 Mbps.
- Around the selected LOS baseline maps to near maximum practical throughput.

The important user-facing result is:

- `RX1: ... Mbps`
- `RX2: ... Mbps`
- `RX3: ... Mbps`

Do not label these values as raw dB in UI/report text.

## SINR/REM Pipeline

Core mapper:

- [voxelmap_to_sinr.py](voxelmap_to_sinr.py), class `VoxelSINRMapper`

Current mapper features:

- Loads voxel tensor or accepts in-memory voxel data.
- Builds/caches scene geometry.
- Adds TX objects to a Sionna RT scene.
- Solves a radio map using `RadioMapSolver`.
- Supports metrics: `sinr`, `snr`, `rss`, `path_gain`.
- Supports `tx_cells`.
- Supports optional `tx_look_at_positions`.

Important current behavior:

- Normal AP-placement calls use default TX look direction unless explicitly changed.
- `find_coverage.py` passes `tx_look_at_positions` so manual/baseline TX points toward painted RX-zone centroid.

## AP Search And Cache

Automatic AP placement uses a cache-aware search to avoid ray tracing every candidate for every RX-zone edit.

Important files:

- [lib/ap_incremental.py](lib/ap_incremental.py)
- [lib/tabs/_module.py](lib/tabs/_module.py), class `APPlacementTab`

High-level algorithm:

1. Load/reconstruct current voxel tensor.
2. Generate wall-side candidate cells.
3. Build or load scene-wide coarse radio cache.
4. Score candidates against painted RX zone.
5. Refine around the best coarse candidate.
6. Select final TX.
7. Render REM and display throughput.

Persistent cache location:

```text
ap_cache_store/
```

Do not move this folder into `trash/` if you want AP search to stay fast. It is intentionally local/generated data and should normally be ignored by Git.

Current UI intentionally hides pseudo-receiver details. The cache may still use pseudo-RX cells internally, but the visible UI should not show that term unless debugging.

## Current Important UI Text Rules

For the current submission/demo UI:

- Use light theme.
- Avoid yellow/orange text on white backgrounds.
- Use dark blue `#0f3b82` for former yellow/orange UI labels.
- Keep TX label red on map.
- Keep RX label aqua on map.
- Keep RX painted region light gray.
- Keep cache/status messages short.
- Do not show pseudo-receiver details in normal UI.
- Do not show layout hashes in normal UI unless debugging.

## Where To Edit Common Changes

### Change overall app light/dark theme

Start here:

- [lib/config.py](lib/config.py)

Then check hardcoded UI colors in:

- [lib/tabs/_module.py](lib/tabs/_module.py)
- [lib/ui/_module.py](lib/ui/_module.py)
- [find_coverage.py](find_coverage.py)

### Change TX/RX marker colors or labels

Shared marker constants:

- [lib/config.py](lib/config.py)

Marker drawing:

- [lib/tabs/_module.py](lib/tabs/_module.py), `SimulatorTab._draw_all_markers()`

### Change RX-zone paint fill

Edit:

- [lib/tabs/_module.py](lib/tabs/_module.py)

Current line:

```python
_RX_ZONE_FILL = "#E8E8E8"
```

This affects both `main.py` and `find_coverage.py`.

### Change AP search status text

Edit:

- [lib/tabs/_module.py](lib/tabs/_module.py), `APPlacementTab`

Relevant methods:

- `_update_ap_cache_label()`
- `_on_ap_cache_built()`
- `_on_ap_search_done()`
- `_find_best_tx_position()`

### Change REM button or coverage-only workflow

Edit:

- [find_coverage.py](find_coverage.py)

Relevant class:

- `CoverageTab`

Relevant methods:

- `_configure_coverage_ui()`
- `_place_center_tx()`
- `_place_corner_txs()`
- `_compute_sinr_summary()`

### Change the throughput model

Edit:

- [lib/throughput_model.py](lib/throughput_model.py)

This changes Mbps values shown in both tools.

### Change Sionna/ray-tracing behavior

Edit:

- [voxelmap_to_sinr.py](voxelmap_to_sinr.py)

Be careful: this affects both automatic AP placement and manual coverage REM.

## File Map

### Root

- `main.py`: automatic AP-placement launcher.
- `find_coverage.py`: standalone manual/baseline coverage REM launcher.
- `voxelmap_to_sinr.py`: Sionna RT radio-map engine.
- `impactful_object_finder.py`: helper for object impact tracing.
- `voxel_tensor.npy`: main example voxel tensor.
- `txrx_config.json`: current TX/RX saved configuration.
- `ap_cache_store/`: generated persistent AP search cache.
- `docs/`: report and documentation.
- `trash/`: moved/irrelevant older files.

### `lib/`

- `app.py`: top-level Tk app for `main.py`.
- `config.py`: shared constants, colors, optional imports.
- `throughput_model.py`: calibrated SINR/SNR dB to Mbps conversion.
- `rendering.py`: REM/SINR color maps and save helpers.
- `sinr_metrics.py`: summarization of SINR tensors over RX zones.
- `ap_incremental.py`: cache-aware AP search.
- `runtime_logging.py`: runtime logs.
- `evaluation_exports.py`: output/export helpers.
- `data/`: projection, object manager, zone manager, tensor reconstruction.
- `ui/`: reusable canvas/status widgets.
- `tabs/`: GUI tabs and workflow classes.

## Important Classes

### `VoxelMotionApp`

File:

- [lib/app.py](lib/app.py)

Creates the main AP-placement app used by `main.py`.

### `SimulatorTab`

File:

- [lib/tabs/_module.py](lib/tabs/_module.py)

Shared base class for:

- manual TX placement
- RX painting
- object movement
- REM computation
- marker drawing
- throughput display

Both `APPlacementTab` and `CoverageTab` reuse this behavior.

### `APPlacementTab`

File:

- [lib/tabs/_module.py](lib/tabs/_module.py)

Automatic AP search workflow used by `main.py`.

### `CoverageTab`

File:

- [find_coverage.py](find_coverage.py)

Manual/baseline REM workflow used by `find_coverage.py`.

### `VoxelMapCanvas`

File:

- [lib/ui/_module.py](lib/ui/_module.py)

Draws the cluster map, REM overlay, grid, object colors, and scrollable canvas.

### `StatusPane`

File:

- [lib/ui/_module.py](lib/ui/_module.py)

Displays action button, busy messages, and throughput values.

### `VoxelSINRMapper`

File:

- [voxelmap_to_sinr.py](voxelmap_to_sinr.py)

Builds the Sionna scene and computes radio maps.

## Validation Commands

Use these after UI or technical changes:

```bash
python -m py_compile main.py find_coverage.py lib/config.py lib/ui/_module.py lib/tabs/_module.py voxelmap_to_sinr.py
```

```bash
conda run -n 3d_env python -c "import find_coverage; from lib.app import VoxelMotionApp; print('ok')"
```

If `python` outside conda fails with `ModuleNotFoundError: numpy`, use the conda environment.

## Common Pitfalls

- Do not edit only `main.py` for UI behavior; it is only a launcher.
- Do not edit only `find_coverage.py` for shared marker behavior; most marker drawing lives in `SimulatorTab`.
- Do not show pseudo-receiver counts in normal UI; keep them internal unless debugging cache behavior.
- Do not move/delete `ap_cache_store/` unless you are okay with slower first-time AP search.
- Do not present calibrated Mbps as raw dB.
- Do not remove `tx_look_at_positions` support from `voxelmap_to_sinr.py`; `find_coverage.py` uses it for mmWave-directed REM.

## Current Final UI State Summary

- Light/whitish UI.
- Automatic AP-placement tool starts from `main.py`.
- Manual coverage/baseline REM tool starts from `find_coverage.py`.
- TX marker: red circle.
- TX label: red.
- RX painted region: `#E8E8E8` before REM, white `#ffffff` when REM is visible.
- RX outline: gray.
- RX label: aqua.
- `find_coverage.py` clusters: normal multi-color palette.
- `find_coverage.py` REM button: `REM`.
- `find_coverage.py` has `TX Center` and `TX Corners` baseline buttons.
- AP cache text is simplified and hides pseudo-receiver details.
- Throughput is shown in calibrated Mbps per RX zone.
