"""Shared configuration, optional dependency flags, and UI constants."""

from __future__ import annotations

import os
import sys

try:
    import pandas as pd
    HAS_PD = True
except ImportError:
    pd = None
    HAS_PD = False

try:
    from PIL import Image, ImageDraw, ImageTk
    HAS_PIL = True
except ImportError:
    Image = ImageDraw = ImageTk = None
    HAS_PIL = False

try:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from voxelmap_to_sinr import VoxelSINRMapper
    HAS_SINR = True
except ImportError as exc:
    print("IMPORT ERROR:", exc)
    VoxelSINRMapper = None
    HAS_SINR = False

HP_ALPHA = 1.0
HP_BETA = 2.0
HP_EPS = 1e-6
HP_W_THROUGHPUT = 1.0
HP_W_CHURN = 0.5
HP_W_INTENT = 1.0
HP_W_ZONE = 0.8
HP_K_ZONE = 1.0
HP_K_SIGMOID = 3.0
HP_T_MIN_DB = 0.0
HP_T_MAX_DB = 100.0
HP_CHURN_REF = 0.5
HP_SINR_FREQ = 60e9
HP_SINR_VOXSZ = 0.05
HP_SINR_TX = [0.357, 5.371, 1.800]
HP_MAX_LIVES = 20
HP_RX_SEARCH_RADIUS_VOXELS = 10
PALETTE = [
    "#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261",
    "#8338ec", "#06d6a0", "#fb5607", "#ffbe0b", "#4cc9f0",
    "#f72585", "#7209b7", "#3a86ff", "#ef233c", "#00f5d4",
    "#48cae4", "#023e8a", "#264653", "#a8dadc", "#1d3557",
    "#6b4c3b", "#8b6347", "#a07850", "#6e3f1e", "#704030",
    "#5c4033", "#4a3728", "#543020", "#3d2b1f", "#7a5c4a",
]
EMPTY_COLOR = "#f8fafc"
GRID_COLOR = "#e2e8f0"
BG = "#f1f5f9"
PANEL_BG = "#ffffff"
SEL_COLOR = (255, 220, 0)
FRIEND_COLOR = (0, 210, 90)
ENEMY_COLOR = (220, 40, 40)
MAX_CANVAS_W = 1000
MAX_CANVAS_H = 680
STATUS_W = 500
HEART = "♥"
ZONE_FRIEND_RGB = (34, 139, 34)
ZONE_DANGER_RGB = (178, 34, 34)
TX_MARKER_COLOR = "#dd0000"
RX_MARKER_COLOR = "#7f8c8d"
TX_MARKER_VOXELS = 1
RX_MARKER_VOXELS = 1
TX_MARKER_OUTLINE = "#ffffff"
RX_MARKER_OUTLINE = "#6b7280"
TX_MARKER_LABEL = "TX"
RX_MARKER_LABEL = "RX"
