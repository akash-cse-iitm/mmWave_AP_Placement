"""Reusable Tk widgets for map rendering and status display."""

from __future__ import annotations

import tkinter as tk

import numpy as np

from ..config import BG, EMPTY_COLOR, ENEMY_COLOR, FRIEND_COLOR, GRID_COLOR, HAS_PIL, PANEL_BG, SEL_COLOR, STATUS_W
from ..throughput_model import DEFAULT_THROUGHPUT_MODEL, format_mbps
from ..utils import auto_cell, hex_to_rgb, obj_color

if HAS_PIL:
    from ..config import Image, ImageDraw, ImageTk


class VoxelMapCanvas(tk.Frame):
    """Scrollable map canvas that renders the cluster map and overlays."""

    def __init__(self, parent, rows, cols, cell=None, focus_content=False, object_color_fn=None, **kw):
        super().__init__(parent, bg=BG, **kw)
        if cell is None:
            cell = auto_cell(rows, cols)
        self.rows = rows
        self.cols = cols
        self.cell = cell
        self._base_cell = cell          # preserved for non-focus mode
        self._focus_content = bool(focus_content)
        vw = cols * cell + 2
        vh = rows * cell + 2
        self._xsb = tk.Scrollbar(self, orient="horizontal")
        self._ysb = tk.Scrollbar(self, orient="vertical")
        self._xsb.pack(side="bottom", fill="x")
        self._ysb.pack(side="right", fill="y")
        self._cv = tk.Canvas(
            self,
            bg=EMPTY_COLOR,
            scrollregion=(0, 0, vw, vh),
            xscrollcommand=self._xsb.set,
            yscrollcommand=self._ysb.set,
            highlightthickness=2,
            highlightbackground="#dbeafe",
        )
        self._cv.pack(side="left", fill="both", expand=True)
        self._xsb.config(command=self._cv.xview)
        self._ysb.config(command=self._cv.yview)
        self._img_ref = None
        self._img_id = None
        self._sinr_rgb = None
        self._zone_rgb = None
        self._show_zone = False
        self._object_color_fn = object_color_fn or obj_color
        self._bg_cache_key = None
        self._bg_cache_img = None
        self._view_bbox = (0, 0, rows, cols)
        self._display_origin = (0, 0)
        # Stash the last render args so resize events can trigger a full re-render
        self._last_render_kwargs = None
        self._cv.bind("<MouseWheel>", lambda e: self._cv.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self._cv.bind("<Shift-MouseWheel>", lambda e: self._cv.xview_scroll(-1 if e.delta > 0 else 1, "units"))
        if self._focus_content:
            self._cv.bind("<Configure>", self._on_canvas_configure)

    def _invalidate_bg_cache(self):
        self._bg_cache_key = None
        self._bg_cache_img = None

    def _on_canvas_configure(self, _event):
        """Re-render at new cell size when the canvas is resized."""
        if self._last_render_kwargs is not None:
            self._invalidate_bg_cache()
            self.render(**self._last_render_kwargs)
        else:
            self._update_canvas_layout()

    def _recompute_cell_for_content(self):
        """When focus_content is on, scale cell so the content bbox fills the canvas.

        Falls back silently to the existing self.cell if the canvas has not yet
        been mapped (winfo_width/height return 1 before the window is shown).
        """
        if not self._focus_content:
            return
        row0, col0, row1, col1 = self._view_bbox
        view_rows = max(1, row1 - row0)
        view_cols = max(1, col1 - col0)
        cv_w = self._cv.winfo_width()
        cv_h = self._cv.winfo_height()
        # Canvas is not yet realized; keep whatever cell we have
        if cv_w <= 1 or cv_h <= 1:
            return
        cell_by_w = cv_w // view_cols
        cell_by_h = cv_h // view_rows
        # Never let the focused view shrink below the original minimum size.
        new_cell = max(2, self._base_cell, min(cell_by_w, cell_by_h))
        if new_cell != self.cell:
            self.cell = new_cell
            self._invalidate_bg_cache()

    def _content_bbox(self, obj_mgr=None, label_map=None, margin=2):
        if not self._focus_content:
            return (0, 0, self.rows, self.cols)

        min_r = self.rows
        min_c = self.cols
        max_r = -1
        max_c = -1

        if obj_mgr is not None:
            for oid in obj_mgr.oids:
                cells = obj_mgr.cells_at(oid)
                if not cells:
                    continue
                rs_l = [r for r, _ in cells]
                cs_l = [c for _, c in cells]
                min_r = min(min_r, min(rs_l))
                min_c = min(min_c, min(cs_l))
                max_r = max(max_r, max(rs_l))
                max_c = max(max_c, max(cs_l))
        elif label_map is not None:
            rs_l, cs_l = np.where(label_map > 0)
            if rs_l.size:
                min_r = int(rs_l.min())
                min_c = int(cs_l.min())
                max_r = int(rs_l.max())
                max_c = int(cs_l.max())

        if max_r < min_r or max_c < min_c:
            return (0, 0, self.rows, self.cols)

        row0 = max(0, min_r - margin)
        col0 = max(0, min_c - margin)
        row1 = min(self.rows, max_r + margin + 1)
        col1 = min(self.cols, max_c + margin + 1)
        return (row0, col0, row1, col1)

    def _view_shape(self):
        row0, col0, row1, col1 = self._view_bbox
        return max(1, row1 - row0), max(1, col1 - col0)

    def _update_canvas_layout(self):
        if self._img_id is None:
            return
        view_rows, view_cols = self._view_shape()
        img_w = max(1, view_cols * self.cell)
        img_h = max(1, view_rows * self.cell)
        if not self._focus_content:
            self._display_origin = (0, 0)
            self._cv.config(scrollregion=(0, 0, img_w, img_h))
            self._cv.coords(self._img_id, 0, 0)
            return

        cv_w = max(1, self._cv.winfo_width())
        cv_h = max(1, self._cv.winfo_height())
        origin_x = 0 if img_w >= cv_w else (cv_w - img_w) // 2
        origin_y = 0 if img_h >= cv_h else (cv_h - img_h) // 2
        self._display_origin = (origin_x, origin_y)
        self._cv.config(scrollregion=(0, 0, max(img_w, cv_w), max(img_h, cv_h)))
        self._cv.coords(self._img_id, origin_x, origin_y)

    def set_sinr_overlay(self, rgb_array):
        """Set the SINR overlay image shown behind the clusters."""
        self._sinr_rgb = rgb_array
        self._invalidate_bg_cache()

    def set_zone_overlay(self, rgb_array):
        """Set the zone overlay image shown behind the clusters."""
        self._zone_rgb = rgb_array
        self._invalidate_bg_cache()

    def clear_sinr_overlay(self):
        """Remove the SINR overlay."""
        self._sinr_rgb = None
        self._invalidate_bg_cache()

    def clear_zone_overlay(self):
        """Remove the zone overlay."""
        self._zone_rgb = None
        self._invalidate_bg_cache()

    def show_zone_during_drag(self, flag):
        """Switch to the zone overlay temporarily while dragging."""
        self._show_zone = flag

    def _background_cache_key(self, use_zone):
        row0, col0, row1, col1 = self._view_bbox
        if use_zone and self._zone_rgb is not None:
            return ("zone", id(self._zone_rgb), row0, col0, row1, col1, self.cell)
        if self._sinr_rgb is not None:
            return ("sinr", id(self._sinr_rgb), row0, col0, row1, col1, self.cell)
        return ("empty", row0, col0, row1, col1, self.cell)

    def _build_background_image(self, use_zone):
        row0, col0, row1, col1 = self._view_bbox
        view_rows, view_cols = self._view_shape()
        if use_zone and self._zone_rgb is not None and self._zone_rgb.shape[:2] == (self.rows, self.cols):
            bg_arr = self._zone_rgb[row0:row1, col0:col1].copy()
        elif self._sinr_rgb is not None and self._sinr_rgb.shape[:2] == (self.rows, self.cols):
            bg_arr = self._sinr_rgb[row0:row1, col0:col1].copy()
        else:
            bg_arr = np.full((view_rows, view_cols, 3), hex_to_rgb(EMPTY_COLOR), dtype=np.uint8)

        pil_img = Image.fromarray(bg_arr, "RGB")
        if self.cell > 1:
            pil_img = pil_img.resize((view_cols * self.cell, view_rows * self.cell), Image.NEAREST)

        if self.cell >= 5:
            draw = ImageDraw.Draw(pil_img)
            gl = hex_to_rgb(GRID_COLOR)
            w, h = view_cols * self.cell, view_rows * self.cell
            for row in range(0, h + 1, self.cell):
                draw.line([(0, row), (w, row)], fill=gl, width=1)
            for col in range(0, w + 1, self.cell):
                draw.line([(col, 0), (col, h)], fill=gl, width=1)
        return pil_img

    def pixel_to_grid(self, ex, ey):
        """Convert widget pixel coordinates into a grid cell or None."""
        row0, col0, row1, col1 = self._view_bbox
        ox, oy = self._display_origin
        cx = int(self._cv.canvasx(ex)) - ox
        cy = int(self._cv.canvasy(ey)) - oy
        if cx < 0 or cy < 0:
            return None, None
        r, c = row0 + cy // self.cell, col0 + cx // self.cell
        if 0 <= r < self.rows and 0 <= c < self.cols and row0 <= r < row1 and col0 <= c < col1:
            return r, c
        return None, None

    def pixel_to_grid_clamped(self, ex, ey):
        """Convert widget pixel coordinates into the nearest valid grid cell."""
        row0, col0, _, _ = self._view_bbox
        ox, oy = self._display_origin
        cx = int(self._cv.canvasx(ex)) - ox
        cy = int(self._cv.canvasy(ey)) - oy
        view_rows, view_cols = self._view_shape()
        local_r = max(0, min(view_rows - 1, cy // self.cell))
        local_c = max(0, min(view_cols - 1, cx // self.cell))
        return (
            max(0, min(self.rows - 1, row0 + local_r)),
            max(0, min(self.cols - 1, col0 + local_c)),
        )

    def render(self, obj_mgr=None, label_map=None, selected_oid=None, rel_mgr=None, force_zone=False):
        """Render the current map with overlays and selection styling."""
        if not HAS_PIL:
            return

        # ── Save args so resize events can replay the last render ──────────
        self._last_render_kwargs = dict(
            obj_mgr=obj_mgr,
            label_map=label_map,
            selected_oid=selected_oid,
            rel_mgr=rel_mgr,
            force_zone=force_zone,
        )

        # ── Compute the content-cropped view and fit cell size to it ───────
        self._view_bbox = self._content_bbox(obj_mgr=obj_mgr, label_map=label_map)
        self._recompute_cell_for_content()   # no-op when focus_content=False

        cell = self.cell
        row0, col0, row1, col1 = self._view_bbox
        view_rows, view_cols = self._view_shape()
        use_zone = (force_zone or self._show_zone) and self._zone_rgb is not None
        bg_key = self._background_cache_key(use_zone)
        if self._bg_cache_img is None or self._bg_cache_key != bg_key:
            self._bg_cache_img = self._build_background_image(use_zone)
            self._bg_cache_key = bg_key

        fg_arr = np.zeros((view_rows, view_cols, 3), dtype=np.uint8)
        mask_arr = np.zeros((view_rows, view_cols), dtype=np.uint8)

        if obj_mgr is not None:
            for oid in obj_mgr.oids:
                rgb = np.array(hex_to_rgb(self._object_color_fn(oid)), dtype=np.uint8)
                if selected_oid is not None:
                    if oid == selected_oid:
                        rgb = np.array(SEL_COLOR, dtype=np.uint8)
                    elif rel_mgr is not None:
                        rel = rel_mgr.get_relation(selected_oid, oid)
                        if rel == 1:
                            rgb = np.array(FRIEND_COLOR, dtype=np.uint8)
                        elif rel == -1:
                            rgb = np.array(ENEMY_COLOR, dtype=np.uint8)
                cells = obj_mgr.cells_at(oid)
                if cells:
                    local_cells = [(r - row0, c - col0) for r, c in cells if row0 <= r < row1 and col0 <= c < col1]
                    if not local_cells:
                        continue
                    rs_l = [r for r, _ in local_cells]
                    cs_l = [c for _, c in local_cells]
                    fg_arr[rs_l, cs_l] = rgb
                    mask_arr[rs_l, cs_l] = 255
        elif label_map is not None:
            view_map = label_map[row0:row1, col0:col1]
            for oid in np.unique(view_map):
                if oid == 0:
                    continue
                rgb = np.array(hex_to_rgb(self._object_color_fn(int(oid))), dtype=np.uint8)
                rs_l, cs_l = np.where(view_map == oid)
                fg_arr[rs_l, cs_l] = rgb
                mask_arr[rs_l, cs_l] = 255

        pil_bg = self._bg_cache_img.copy()
        pil_fg = Image.fromarray(fg_arr, "RGB")
        pil_mask = Image.fromarray(mask_arr, "L")
        if cell > 1:
            # Keep the cluster layer aligned with the scaled background image.
            scaled_size = (view_cols * cell, view_rows * cell)
            pil_fg = pil_fg.resize(scaled_size, Image.NEAREST)
            pil_mask = pil_mask.resize(scaled_size, Image.NEAREST)
        pil_bg.paste(pil_fg, mask=pil_mask)
        pil_img = pil_bg
        draw = ImageDraw.Draw(pil_img)

        if selected_oid is not None and obj_mgr is not None:
            bw = max(1, cell // 4)
            border_map = {selected_oid: SEL_COLOR}
            if rel_mgr is not None:
                for oid in obj_mgr.oids:
                    if oid == selected_oid:
                        continue
                    rel = rel_mgr.get_relation(selected_oid, oid)
                    if rel == 1:
                        border_map[oid] = FRIEND_COLOR
                    elif rel == -1:
                        border_map[oid] = ENEMY_COLOR
            for oid, color in border_map.items():
                for r2, c2 in obj_mgr.cells_at(oid):
                    if not (row0 <= r2 < row1 and col0 <= c2 < col1):
                        continue
                    x1, y1 = (c2 - col0) * cell, (r2 - row0) * cell
                    draw.rectangle([x1, y1, x1 + cell - 1, y1 + cell - 1], outline=color, width=bw)

        if cell >= 18 and obj_mgr is not None:
            for oid in obj_mgr.oids:
                cells = [(r - row0, c - col0) for r, c in obj_mgr.cells_at(oid) if row0 <= r < row1 and col0 <= c < col1]
                if not cells:
                    continue
                rs_l = [r for r, _ in cells]
                cs_l = [c for _, c in cells]
                cr = (min(rs_l) + max(rs_l)) // 2
                cc = (min(cs_l) + max(cs_l)) // 2
                draw.text((cc * cell + cell // 2, cr * cell + cell // 2), str(oid), fill=(0, 0, 0), anchor="mm")

        tk_img = ImageTk.PhotoImage(pil_img)
        if self._img_id is None:
            self._img_id = self._cv.create_image(0, 0, anchor="nw", image=tk_img)
        else:
            self._cv.itemconfig(self._img_id, image=tk_img)
        self._img_ref = tk_img
        self._update_canvas_layout()

    def bind_event(self, event_name, callback):
        """Bind a Tk event directly to the inner canvas."""
        self._cv.bind(event_name, callback)


class RelationVoxelCanvas(VoxelMapCanvas):
    """Specialized canvas used by the relation-assignment workflow."""

    def __init__(self, parent, rows, cols, cell=None, **kw):
        super().__init__(parent, rows, cols, cell=cell, focus_content=True, **kw)

    def render_with_relations(self, obj_mgr, subject_oid=None, rel_mgr=None):
        """Render relations using border highlighting around each cluster."""
        self.render(obj_mgr=obj_mgr, selected_oid=subject_oid, rel_mgr=rel_mgr)


class StatusPane(tk.Frame):
    """Minimal side panel for SINR calculation and throughput."""

    def __init__(
        self,
        parent,
        show_action_button=True,
        show_lives=True,
        action_uses_life=True,
        compact=False,
        action_text="⚡   CALCULATE SINR",
        action_fg="#0f766e",
        compact_action_font=("Consolas", 11, "bold"),
        compact_action_padx=10,
        compact_action_pady=8,
        spinner_below=False,
        **kw,
    ):
        if not compact:
            kw.setdefault("width", STATUS_W)
        super().__init__(parent, bg=PANEL_BG, **kw)
        self._compact = bool(compact)
        if not self._compact:
            self.pack_propagate(False)
        self._show_action_button = show_action_button
        self._action_text = action_text
        self._action_fg = action_fg
        self._compact_action_font = compact_action_font
        self._compact_action_padx = compact_action_padx
        self._compact_action_pady = compact_action_pady
        self._spinner_below = bool(spinner_below)
        self._score_callback = None
        self._throughput_var = tk.StringVar(value="—")
        self._build()

    def _build(self):
        if self._compact:
            row = tk.Frame(self, bg=PANEL_BG, padx=10, pady=8)
            row.pack(fill="x")
            if self._show_action_button:
                self._calc_btn = tk.Button(row, text=self._action_text, command=self._on_calculate, bg="#e2e8f0", fg=self._action_fg, font=self._compact_action_font, relief="flat", padx=self._compact_action_padx, pady=self._compact_action_pady, cursor="hand2", activebackground="#dbeafe", activeforeground=self._action_fg)
                self._calc_btn.pack(side="left")
                self._spinner_lbl = tk.Label(self if self._spinner_below else row, text="", bg=PANEL_BG, fg="#0f3b82", font=("Consolas", 9), anchor="w", justify="left")
                if not self._spinner_below:
                    self._spinner_lbl.pack(side="left", padx=(10, 18))
            else:
                self._calc_btn = None
                self._spinner_lbl = None
            tk.Label(row, text="THROUGHPUT", bg=PANEL_BG, fg="#0369a1", font=("Consolas", 10, "bold")).pack(side="left", padx=(36, 0))
            tk.Label(row, textvariable=self._throughput_var, bg=PANEL_BG, fg="#075985", font=("Consolas", 10, "bold")).pack(side="left", padx=(12, 0))
            if self._show_action_button and self._spinner_below:
                self._spinner_lbl.pack(fill="x", padx=10, pady=(0, 6))
            return

        bot = tk.Frame(self, bg=PANEL_BG)
        bot.pack(fill="x", padx=10, pady=(14, 10))
        if self._show_action_button:
            self._calc_btn = tk.Button(bot, text=self._action_text, command=self._on_calculate, bg="#e2e8f0", fg=self._action_fg, font=("Consolas", 11, "bold"), relief="flat", padx=8, pady=9, cursor="hand2", activebackground="#dbeafe", activeforeground=self._action_fg)
            self._calc_btn.pack(fill="x", pady=(0, 6))
            self._spinner_lbl = tk.Label(bot, text="", bg=PANEL_BG, fg="#0f3b82", font=("Consolas", 9))
            self._spinner_lbl.pack()
        else:
            self._calc_btn = None
            self._spinner_lbl = None

        tk.Label(self, text="THROUGHPUT", bg=PANEL_BG, fg="#2a9d8f", font=("Consolas", 10, "bold")).pack(pady=(20, 6))
        tk.Label(self, textvariable=self._throughput_var, bg=PANEL_BG, fg="#0f172a", font=("Consolas", 20, "bold")).pack()

    def set_sim_refs(self, obj_mgr, rel_mgr, zone_mgr, rows, cols):
        """Retained for compatibility with the simulator tab."""
        return None

    def update_matrix(self, obj_mgr):
        """Retained for compatibility with the simulator tab."""
        return None

    def refresh_cost_matrix(self, obj_mgr, rel_mgr):
        """Retained for compatibility with the simulator tab."""
        return None

    def reset_scores(self):
        """Clear the throughput readout."""
        self._throughput_var.set("—")

    def update_throughput(self, throughput_db, zone_throughputs=None):
        """Update the throughput label."""
        if zone_throughputs:
            parts = []
            for zone in zone_throughputs:
                label = zone.get("label", "RX")
                value = DEFAULT_THROUGHPUT_MODEL.calibrated_mbps(zone.get("throughput_db", 0.0))
                parts.append(f"{label}: {format_mbps(value)}")
            self._throughput_var.set("  |  ".join(parts))
            return
        value = DEFAULT_THROUGHPUT_MODEL.calibrated_mbps(throughput_db)
        self._throughput_var.set(format_mbps(value))

    def set_spinner(self, msg):
        """Show a busy message while SINR is being computed."""
        if self._spinner_lbl is not None:
            self._spinner_lbl.config(text=msg)
        if self._calc_btn is not None:
            self._calc_btn.config(state="disabled")

    def clear_spinner(self):
        """Clear the busy message and re-enable the SINR button."""
        if self._spinner_lbl is not None:
            self._spinner_lbl.config(text="")
        if self._calc_btn is not None:
            self._calc_btn.config(state="normal")

    def get_lives(self):
        return 10**9

    def set_lives(self, lives: int):
        return None

    def consume_life(self, count: int = 1, warn: bool = True) -> bool:
        return True

    def set_score_callback(self, fn):
        """Register the callback invoked by the action button."""
        self._score_callback = fn

    def _on_calculate(self):
        if self._score_callback:
            self._score_callback()
