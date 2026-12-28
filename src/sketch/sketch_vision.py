"""Computer vision preprocessing, perspective unwarping, room segmentation, and sketch draft extraction."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.core.models import (
    PlotSide,
    RoomType,
    SketchDraft,
    SketchNormRect,
    SketchRoomHint,
    SketchSpatialOrder,
    SketchTouchingPair,
)
from src.core.rules import RoomCatalog, infer_front_edge_from_perimeter
from src.sketch.sketch_ocr import (
    OCRToken,
    SketchOCR,
    classify_room_token,
    parse_plot_dim_token,
    parse_side_token,
)


@dataclass
class RectifiedSketch:
    """Warped top-down sketch image, binary ink mask, and inner plot pixel bounds."""

    warped_bgr: np.ndarray
    warped_ink: np.ndarray
    plot_x1: int
    plot_y1: int
    plot_x2: int
    plot_y2: int


def load_and_orient_image(source: str | Path | bytes | np.ndarray, max_dim: int = 2048) -> np.ndarray:
    """Load image from path/bytes/array, apply EXIF orientation, and cap longest edge."""
    if isinstance(source, np.ndarray):
        bgr = source.copy()
    else:
        if isinstance(source, (str, Path)):
            pil_img = Image.open(source)
        elif isinstance(source, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(source))
        else:
            raise TypeError(f"Unsupported image source type: {type(source).__name__}")
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return bgr


def normalize_paper_and_ink_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Remove uneven paper lighting/shadows and extract a clean binary ink mask (255 = ink)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Estimate smooth paper illumination background
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    dilated = cv2.dilate(gray, bg_kernel)
    bg = cv2.medianBlur(dilated, 21)
    norm = cv2.divide(gray, bg, scale=255)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)

    ink = cv2.adaptiveThreshold(
        norm,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        14,
    )
    # Strip single-pixel camera grain
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ink


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points strictly as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _find_outer_plot_quad(ink_mask: np.ndarray) -> np.ndarray:
    """Locate the 4 corners of the hand-drawn outer plot boundary."""
    h, w = ink_mask.shape[:2]
    img_area = float(h * w)
    closed = cv2.morphologyEx(
        ink_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_contour = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.08 * img_area or area > 0.96 * img_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Skip thin edge artifacts touching full image border
        if bw > 0.98 * w and bh > 0.98 * h:
            continue
        if area > best_area:
            best_area = area
            best_contour = cnt

    if best_contour is None:
        # Fallback to tight margin rectangle if paper is already straight/cropped
        m_x, m_y = int(0.05 * w), int(0.05 * h)
        return np.array(
            [[m_x, m_y], [w - m_x, m_y], [w - m_x, h - m_y], [m_x, h - m_y]],
            dtype=np.float32,
        )

    peri = cv2.arcLength(best_contour, True)
    for eps_factor in (0.02, 0.03, 0.04, 0.05, 0.015):
        approx = cv2.approxPolyDP(best_contour, eps_factor * peri, True)
        if len(approx) == 4:
            return _order_quad_points(approx.reshape(4, 2).astype(np.float32))

    # Fallback: extreme hull corners when hand-drawn walls bow outward/inward
    hull = cv2.convexHull(best_contour).reshape(-1, 2).astype(np.float32)
    return _order_quad_points(hull)


def detect_outer_plot_and_rectify(
    image_bgr: np.ndarray,
    ink_mask: np.ndarray,
    pad_ratio: float = 0.16,
) -> RectifiedSketch:
    """Warp the skewed photo into a flat top-down view preserving outer margin annotations."""
    quad = _find_outer_plot_quad(ink_mask)
    tl, tr, br, bl = quad
    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    plot_w_px = max(300, int(round(max(width_top, width_bot))))
    plot_h_px = max(300, int(round(max(height_left, height_right))))
    pad_x = int(round(plot_w_px * pad_ratio))
    pad_y = int(round(plot_h_px * pad_ratio))

    dst_quad = np.array(
        [
            [pad_x, pad_y],
            [pad_x + plot_w_px, pad_y],
            [pad_x + plot_w_px, pad_y + plot_h_px],
            [pad_x, pad_y + plot_h_px],
        ],
        dtype=np.float32,
    )
    canvas_w = plot_w_px + 2 * pad_x
    canvas_h = plot_h_px + 2 * pad_y

    matrix = cv2.getPerspectiveTransform(quad, dst_quad)
    warped_bgr = cv2.warpPerspective(
        image_bgr,
        matrix,
        (canvas_w, canvas_h),
        flags=cv2.INTER_CUBIC,
        borderValue=(255, 255, 255),
    )
    warped_ink = normalize_paper_and_ink_mask(warped_bgr)

    return RectifiedSketch(
        warped_bgr=warped_bgr,
        warped_ink=warped_ink,
        plot_x1=pad_x,
        plot_y1=pad_y,
        plot_x2=pad_x + plot_w_px,
        plot_y2=pad_y + plot_h_px,
    )


def _erase_text_preserve_walls(
    ink_mask: np.ndarray,
    tokens: list[OCRToken],
) -> np.ndarray:
    """Remove text strokes inside OCR boxes without erasing long wall lines passing through."""
    cleaned = ink_mask.copy()
    h, w = cleaned.shape[:2]
    for tok in tokens:
        bx1 = max(0, int(tok.x1) - 3)
        by1 = max(0, int(tok.y1) - 3)
        bx2 = min(w, int(tok.x2) + 3)
        by2 = min(h, int(tok.y2) + 3)
        bw = bx2 - bx1
        bh = by2 - by1
        if bw <= 0 or bh <= 0:
            continue
        roi = cleaned[by1:by2, bx1:bx2]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        for cid in range(1, num_labels):
            cx, cy, cw, ch, area = stats[cid]
            # Only erase stroke blobs contained cleanly inside text box (not walls spanning edge-to-edge)
            touches_opposite_x = cx == 0 and (cx + cw) >= bw - 1
            touches_opposite_y = cy == 0 and (cy + ch) >= bh - 1
            if touches_opposite_x and cw > bh * 1.4:
                continue
            if touches_opposite_y and ch > bw * 1.4:
                continue
            if area < 0.75 * bw * bh:
                roi[labels == cid] = 0
    return cleaned


def _detect_front_gate_hint(
    ink_mask: np.ndarray,
    rect: RectifiedSketch,
    front_edge: Literal["top", "bottom", "left", "right"],
) -> float | None:
    """Detect two short perpendicular gate tick marks crossing the FRONT wall line."""
    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    band = 18
    if front_edge in ("bottom", "top"):
        wy = py2 if front_edge == "bottom" else py1
        y_lo, y_hi = max(0, wy - band), min(ink_mask.shape[0], wy + band)
        strip = ink_mask[y_lo:y_hi, px1:px2]
        if strip.size == 0:
            return None
        # Keep vertical tick strokes intersecting the wall strip
        vert = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
        col_sum = (vert > 0).sum(axis=0)
        peaks = np.where(col_sum >= 8)[0]
        wall_len = max(1, px2 - px1)
    else:
        wx = px2 if front_edge == "right" else px1
        x_lo, x_hi = max(0, wx - band), min(ink_mask.shape[1], wx + band)
        strip = ink_mask[py1:py2, x_lo:x_hi]
        if strip.size == 0:
            return None
        horiz = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
        col_sum = (horiz > 0).sum(axis=1)
        peaks = np.where(col_sum >= 8)[0]
        wall_len = max(1, py2 - py1)

    if len(peaks) < 2:
        return None

    # Group contiguous peak columns into tick centers, ignore ticks right on plot corners
    groups: list[float] = []
    start = int(peaks[0])
    prev = int(peaks[0])
    for idx in peaks[1:]:
        idx_i = int(idx)
        if idx_i - prev > 10:
            groups.append((start + prev) / 2.0)
            start = idx_i
        prev = idx_i
    groups.append((start + prev) / 2.0)

    inner_ticks = [g / wall_len for g in groups if 0.08 <= (g / wall_len) <= 0.92]
    if len(inner_ticks) >= 2:
        # Pick best pair spaced like a residential main gate (10%..55% of frontage)
        best_pair: tuple[float, float] | None = None
        best_span = 0.0
        for i in range(len(inner_ticks)):
            for j in range(i + 1, len(inner_ticks)):
                span = abs(inner_ticks[j] - inner_ticks[i])
                if 0.08 <= span <= 0.55 and span > best_span:
                    best_span = span
                    best_pair = (inner_ticks[i], inner_ticks[j])
        if best_pair is not None:
            return round((best_pair[0] + best_pair[1]) / 2.0, 4)
    return None


def _segment_rooms_from_walls(
    wall_ink_no_text: np.ndarray,
    rect: RectifiedSketch,
    inside_tokens: list[tuple[OCRToken, RoomType, str, float, int | None, int | None]],
    min_area_ratio: float,
) -> tuple[np.ndarray, dict[int, list[int]]]:
    """Segment closed room cells and split merged components if broken walls share >1 label."""
    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    roi = wall_ink_no_text[py1:py2, px1:px2].copy()
    rh, rw = roi.shape[:2]

    # Remove tiny isolated pen specks inside rooms before healing walls
    n_specks, sp_lbl, sp_stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    for sid in range(1, n_specks):
        if sp_stats[sid, cv2.CC_STAT_AREA] < 35:
            roi[sp_lbl == sid] = 0

    # Reinforce walls & draw crisp outer perimeter so plot is closed
    h_heal = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8))
    v_heal = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((11, 1), np.uint8))
    walls = cv2.bitwise_or(roi, cv2.bitwise_or(h_heal, v_heal))
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cv2.rectangle(walls, (0, 0), (rw - 1, rh - 1), 255, thickness=3)

    free_space = cv2.bitwise_not(walls)
    n_comp, comp_map, comp_stats, _ = cv2.connectedComponentsWithStats(free_space, connectivity=4)

    plot_area = float(rh * rw)
    min_pixels = max(250, int(round(min_area_ratio * plot_area)))

    # Map each token index to its containing connected component
    comp_to_tokens: dict[int, list[int]] = {}
    for tidx, (tok, *_rest) in enumerate(inside_tokens):
        lx = int(np.clip(round(tok.cx - px1), 0, rw - 1))
        ly = int(np.clip(round(tok.cy - py1), 0, rh - 1))
        cid = int(comp_map[ly, lx])
        if cid == 0 or comp_stats[cid, cv2.CC_STAT_AREA] < min_pixels:
            # Search tiny neighborhood if centroid fell directly on a drawn line
            patch = comp_map[max(0, ly - 10) : min(rh, ly + 11), max(0, lx - 10) : min(rw, lx + 11)]
            vals, counts = np.unique(patch[patch > 0], return_counts=True)
            valid = [(int(v), int(c)) for v, c in zip(vals, counts) if comp_stats[int(v), cv2.CC_STAT_AREA] >= min_pixels]
            cid = max(valid, key=lambda x: x[1])[0] if valid else 0
        if cid > 0:
            comp_to_tokens.setdefault(cid, []).append(tidx)

    # Split any component claimed by 2+ labels using seeded watershed
    final_map = np.zeros((rh, rw), dtype=np.int32)
    next_id = 1
    region_to_tokens: dict[int, list[int]] = {}

    for cid in range(1, n_comp):
        if comp_stats[cid, cv2.CC_STAT_AREA] < min_pixels:
            continue
        tidxs = comp_to_tokens.get(cid, [])
        if len(tidxs) <= 1:
            final_map[comp_map == cid] = next_id
            region_to_tokens[next_id] = list(tidxs)
            next_id += 1
            continue

        # Multi-label merged component -> watershed split
        markers = np.zeros((rh, rw), dtype=np.int32)
        markers[comp_map != cid] = 1  # background barrier
        seed_to_tok: dict[int, int] = {}
        for offset, tidx in enumerate(tidxs):
            seed_val = offset + 2
            tok = inside_tokens[tidx][0]
            lx = int(np.clip(round(tok.cx - px1), 1, rw - 2))
            ly = int(np.clip(round(tok.cy - py1), 1, rh - 2))
            cv2.circle(markers, (lx, ly), 6, seed_val, -1)
            seed_to_tok[seed_val] = tidx

        ws_input = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        cv2.watershed(ws_input, markers)
        for seed_val, tidx in seed_to_tok.items():
            sub_mask = (markers == seed_val) & (comp_map == cid)
            if int(sub_mask.sum()) >= min_pixels // 2:
                final_map[sub_mask] = next_id
                region_to_tokens[next_id] = [tidx]
                next_id += 1

    return final_map, region_to_tokens


def _rotate_norm_point(nx: float, ny: float, front_edge: str) -> tuple[float, float]:
    """Rotate normalized [0..1] point so `front_edge` lands at bottom (`ny == 1.0`)."""
    if front_edge == "bottom":
        return nx, ny
    if front_edge == "top":
        return 1.0 - nx, 1.0 - ny
    if front_edge == "left":
        return ny, 1.0 - nx
    if front_edge == "right":
        return 1.0 - ny, nx
    return nx, ny


def _rotate_norm_box(nx1: float, ny1: float, nx2: float, ny2: float, front_edge: str) -> tuple[float, float, float, float]:
    p1 = _rotate_norm_point(nx1, ny1, front_edge)
    p2 = _rotate_norm_point(nx2, ny2, front_edge)
    return (
        max(0.0, min(1.0, min(p1[0], p2[0]))),
        max(0.0, min(1.0, min(p1[1], p2[1]))),
        max(0.0, min(1.0, max(p1[0], p2[0]))),
        max(0.0, min(1.0, max(p1[1], p2[1]))),
    )


def _rotate_label_map(label_map: np.ndarray, front_edge: str) -> np.ndarray:
    if front_edge == "bottom":
        return label_map
    if front_edge == "top":
        return np.rot90(label_map, 2)
    if front_edge == "left":
        return np.rot90(label_map, 1)  # 90° CCW puts left edge at bottom
    if front_edge == "right":
        return np.rot90(label_map, 3)  # 90° CW puts right edge at bottom
    return label_map


def _decompose_l_shape_norm(mask: np.ndarray, rw: int, rh: int) -> list[SketchNormRect]:
    """Approximate an L-shaped room mask with 2 clean normalized sub-rectangles."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    mid_y = (y1 + y2) // 2
    top_xs = xs[ys < mid_y]
    bot_xs = xs[ys >= mid_y]
    if len(top_xs) > 0 and len(bot_xs) > 0:
        return [
            SketchNormRect(
                x1=float(top_xs.min()) / rw,
                y1=float(y1) / rh,
                x2=float(top_xs.max() + 1) / rw,
                y2=float(mid_y) / rh,
            ),
            SketchNormRect(
                x1=float(bot_xs.min()) / rw,
                y1=float(mid_y) / rh,
                x2=float(bot_xs.max() + 1) / rw,
                y2=float(y2) / rh,
            ),
        ]
    return [SketchNormRect(x1=float(x1) / rw, y1=float(y1) / rh, x2=float(x2) / rw, y2=float(y2) / rh)]


def _render_debug_overlay(
    rect: RectifiedSketch,
    region_map: np.ndarray,
    hints: list[SketchRoomHint],
    plot_text: str,
    front_edge: str,
) -> bytes:
    """Create a diagnostic PNG showing detected plot boundary, room masks, and OCR labels."""
    vis = rect.warped_bgr.copy()
    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    rw, rh = px2 - px1, py2 - py1

    palette = [
        (255, 190, 120),
        (160, 220, 160),
        (170, 200, 255),
        (255, 180, 220),
        (200, 230, 240),
        (230, 210, 160),
    ]
    overlay = vis.copy()
    # Un-rotate region_map only for drawing directly onto warped_bgr
    roi = overlay[py1:py2, px1:px2]
    unique_rids = [int(v) for v in np.unique(region_map) if v > 0]
    for idx, rid_val in enumerate(unique_rids):
        color = palette[idx % len(palette)]
        roi[region_map == rid_val] = color
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 140, 0), 3)

    # Draw canonical room hint labels mapped back onto canonical preview corner info
    cv2.putText(
        vis,
        f"PLOT: {plot_text} | FRONT: {front_edge.upper()} | ROOMS: {len(hints)}",
        (px1, max(24, py1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 30, 30),
        2,
    )
    ok, buf = cv2.imencode(".png", vis)
    return buf.tobytes() if ok else b""


def _infer_front_edge_universally(
    raw_region_map: np.ndarray,
    region_to_tokens: dict[int, list[int]],
    inside_room_tokens: list[tuple[OCRToken, RoomType, str, float, int | None, int | None]],
    cleaned_ink: np.ndarray,
    rect: RectifiedSketch,
    catalog: RoomCatalog,
) -> Literal["top", "bottom", "left", "right"]:
    """Infer FRONT edge universally from gate tick marks + config-driven room perimeter roles."""
    rh, rw = raw_region_map.shape[:2]
    if rh == 0 or rw == 0:
        return "bottom"

    gate_edges: set[str] = set()
    for side in ("bottom", "top", "left", "right"):
        if _detect_front_gate_hint(cleaned_ink, rect, side) is not None:  # type: ignore[arg-type]
            gate_edges.add(side)

    room_boxes: list[tuple[RoomType, float, float, float, float, bool]] = []
    unique_rids = [int(v) for v in np.unique(raw_region_map) if v > 0]
    for reg_id in unique_rids:
        ys, xs = np.where(raw_region_map == reg_id)
        if len(xs) == 0:
            continue
        nx1, nx2 = float(xs.min()) / rw, float(xs.max() + 1) / rw
        ny1, ny2 = float(ys.min()) / rh, float(ys.max() + 1) / rh
        tidxs = region_to_tokens.get(reg_id, [])
        if tidxs:
            best_tidx = max(tidxs, key=lambda idx: inside_room_tokens[idx][3])
            rtype = inside_room_tokens[best_tidx][1]
            is_fb = False
        else:
            area_frac = float(len(xs)) / float(rw * rh)
            if area_frac < 0.03:
                continue
            rtype = RoomType.LOBBY
            is_fb = True
        room_boxes.append((rtype, nx1, ny1, nx2, ny2, is_fb))

    return infer_front_edge_from_perimeter(room_boxes, catalog, gate_edges=gate_edges)


def extract_sketch_draft(
    image_source: str | Path | bytes | np.ndarray,
    catalog: RoomCatalog | None = None,
    plot_override: str | None = None,
    open_sides_override: list[PlotSide | str] | None = None,
    front_edge_override: Literal["top", "bottom", "left", "right"] | None = None,
) -> tuple[SketchDraft, bytes]:
    """Full CV + PaddleOCR extraction from handwritten photo to editable SketchDraft."""
    active_catalog = catalog or RoomCatalog.from_file()
    sk_cfg = active_catalog.sketch_config

    raw_bgr = load_and_orient_image(image_source, max_dim=sk_cfg.working_max_dim_px)
    raw_ink = normalize_paper_and_ink_mask(raw_bgr)
    rect = detect_outer_plot_and_rectify(raw_bgr, raw_ink, pad_ratio=sk_cfg.margin_pad_ratio)

    ocr = SketchOCR(catalog=active_catalog)
    tokens = ocr.recognize_image(rect.warped_bgr)

    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    rw, rh = max(1, px2 - px1), max(1, py2 - py1)
    tol = 8.0

    outside_tokens: list[OCRToken] = []
    inside_room_tokens: list[tuple[OCRToken, RoomType, str, float, int | None, int | None]] = []
    warnings: list[str] = list(ocr.diagnostics.get("warnings", []))

    detected_plot_text: str | None = None
    detected_front_edge: Literal["top", "bottom", "left", "right"] = (
        front_edge_override if front_edge_override in ("top", "bottom", "left", "right") else "bottom"
    )
    found_front_label = front_edge_override in ("top", "bottom", "left", "right")

    for tok in tokens:
        in_plot = (px1 - tol) <= tok.cx <= (px2 + tol) and (py1 - tol) <= tok.cy <= (py2 + tol)
        if not in_plot:
            outside_tokens.append(tok)
            if detected_plot_text is None:
                dim_cand = parse_plot_dim_token(tok.raw_text)
                if dim_cand:
                    detected_plot_text = dim_cand
            side = parse_side_token(tok.raw_text)
            if side == "FRONT" and not found_front_label:
                found_front_label = True
                # Determine which plot edge this label sits nearest
                dists = {
                    "top": abs(tok.cy - py1),
                    "bottom": abs(tok.cy - py2),
                    "left": abs(tok.cx - px1),
                    "right": abs(tok.cx - px2),
                }
                detected_front_edge = min(dists, key=dists.get)  # type: ignore[arg-type]
            continue

        # Inside plot: check if stray plot dimension or room label
        room_cls = classify_room_token(tok.raw_text, active_catalog)
        if room_cls is not None:
            rtype, label, fuzzy_score, tw, tl = room_cls
            eff_conf = round(min(1.0, (tok.confidence * 0.6 + (fuzzy_score / 100.0) * 0.4)), 3)
            inside_room_tokens.append((tok, rtype, label, eff_conf, tw, tl))
        else:
            dim_cand = parse_plot_dim_token(tok.raw_text)
            if dim_cand and detected_plot_text is None:
                detected_plot_text = dim_cand

    if plot_override:
        final_plot_text = plot_override.strip()
    elif detected_plot_text:
        final_plot_text = detected_plot_text
    else:
        # Estimate rough 5-ft rounded dimensions from plot aspect ratio if no plot dims written
        est_w = 30
        est_l = max(20, int(round((est_w * (rh / float(rw))) / 5.0) * 5))
        final_plot_text = f"{est_w}x{est_l}"
        warnings.append(
            f"Could not detect plot dimensions on sketch; estimated '{final_plot_text}' from aspect ratio."
        )

    # Erase text safely and segment closed rooms
    cleaned_ink = _erase_text_preserve_walls(rect.warped_ink, tokens)
    raw_region_map, region_to_tokens = _segment_rooms_from_walls(
        cleaned_ink,
        rect,
        inside_room_tokens,
        min_area_ratio=sk_cfg.min_room_area_ratio,
    )

    if not found_front_label:
        detected_front_edge = _infer_front_edge_universally(
            raw_region_map,
            region_to_tokens,
            inside_room_tokens,
            cleaned_ink,
            rect,
            active_catalog,
        )

    gate_raw_x = _detect_front_gate_hint(cleaned_ink, rect, detected_front_edge)

    # Rotate region map & gate coordinate so FRONT always maps to bottom (y = plot_length)
    canon_map = _rotate_label_map(raw_region_map, detected_front_edge)
    canon_h, canon_w = canon_map.shape[:2]

    canon_gate_x: float | None = None
    if gate_raw_x is not None:
        if detected_front_edge == "bottom":
            canon_gate_x = gate_raw_x
        elif detected_front_edge == "top":
            canon_gate_x = 1.0 - gate_raw_x
        elif detected_front_edge == "left":
            canon_gate_x = gate_raw_x
        elif detected_front_edge == "right":
            canon_gate_x = 1.0 - gate_raw_x

    # Build SketchRoomHints from segmented regions
    raw_entries: list[tuple[int, RoomType, str, str, str, float, int | None, int | None, float, float, float, float, list[SketchNormRect]]] = []
    unique_rids = [int(v) for v in np.unique(canon_map) if v > 0]

    for reg_id in unique_rids:
        mask = canon_map == reg_id
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        x1_px, x2_px = int(xs.min()), int(xs.max()) + 1
        y1_px, y2_px = int(ys.min()), int(ys.max()) + 1
        nx1 = round(float(x1_px) / canon_w, 4)
        ny1 = round(float(y1_px) / canon_h, 4)
        nx2 = round(float(x2_px) / canon_w, 4)
        ny2 = round(float(y2_px) / canon_h, 4)

        bbox_area = max(1, (x2_px - x1_px) * (y2_px - y1_px))
        area_ratio = float(len(xs)) / float(bbox_area)
        norm_rects = (
            _decompose_l_shape_norm(mask, canon_w, canon_h)
            if area_ratio < sk_cfg.l_shape_area_ratio_threshold
            else [SketchNormRect(x1=nx1, y1=ny1, x2=nx2, y2=ny2)]
        )

        tidxs = region_to_tokens.get(reg_id, [])
        if tidxs:
            # Pick highest-confidence token inside region
            best_tidx = max(tidxs, key=lambda idx: inside_room_tokens[idx][3])
            tok, rtype, label, conf, tw, tl = inside_room_tokens[best_tidx]
            ocr_txt = tok.raw_text
            ocr_eng = tok.engine
        else:
            # Fallback if a major region missed OCR
            area_frac = float(len(xs)) / float(canon_w * canon_h)
            if area_frac < 0.03:
                continue
            rtype = RoomType.LOBBY
            label = "LOBBY"
            conf = 0.25
            tw = tl = None
            ocr_txt = ""
            ocr_eng = "fallback"
            warnings.append(
                f"Detected an unlabeled room region at ({nx1:.2f}, {ny1:.2f}); defaulted to 'LOBBY' — review before export."
            )

        raw_entries.append((reg_id, rtype, label, ocr_txt, ocr_eng, conf, tw, tl, nx1, ny1, nx2, ny2, norm_rects))

    # Sort rooms top-to-bottom, left-to-right for deterministic room IDs
    raw_entries.sort(key=lambda e: (round(e[9], 2), round(e[8], 2)))
    type_counts: dict[str, int] = {}
    for entry in raw_entries:
        tval = entry[1].value
        type_counts[tval] = type_counts.get(tval, 0) + 1

    seen_type: dict[str, int] = {}
    hints: list[SketchRoomHint] = []
    reg_to_room_id: dict[int, str] = {}

    for reg_id, rtype, label, ocr_txt, ocr_eng, conf, tw, tl, nx1, ny1, nx2, ny2, norm_rects in raw_entries:
        tval = rtype.value
        seen_type[tval] = seen_type.get(tval, 0) + 1
        rid = tval if type_counts[tval] == 1 else f"{tval}_{seen_type[tval]}"
        reg_to_room_id[reg_id] = rid

        touches_sides: list[PlotSide] = []
        if nx1 <= 0.05:
            touches_sides.append(PlotSide.LEFT)
        if nx2 >= 0.95:
            touches_sides.append(PlotSide.RIGHT)
        if ny1 <= 0.05:
            touches_sides.append(PlotSide.REAR)
        if ny2 >= 0.95:
            touches_sides.append(PlotSide.FRONT)

        hints.append(
            SketchRoomHint(
                id=rid,
                type=rtype,
                label=label,
                norm_x1=nx1,
                norm_y1=ny1,
                norm_x2=nx2,
                norm_y2=ny2,
                norm_rects=norm_rects,
                target_width=tw,
                target_length=tl,
                ocr_text=ocr_txt,
                ocr_engine=ocr_eng,  # type: ignore[arg-type]
                confidence=conf,
                touches_sides=touches_sides,
            )
        )

    # Extract pairwise relative spatial orders and touching adjacencies on canonical masks
    spatial_orders: list[SketchSpatialOrder] = []
    touching_pairs: list[SketchTouchingPair] = []

    dilate_px = max(10, int(round(min(canon_w, canon_h) * 0.018)))
    dilate_kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
    dilated_masks: dict[str, np.ndarray] = {}
    for reg_id, rid in reg_to_room_id.items():
        m_u8 = ((canon_map == reg_id).astype(np.uint8)) * 255
        dilated_masks[rid] = cv2.dilate(m_u8, dilate_kernel) > 0

    for i in range(len(hints)):
        for j in range(i + 1, len(hints)):
            ha, hb = hints[i], hints[j]
            # Spatial order
            v_ov = min(ha.norm_y2, hb.norm_y2) - max(ha.norm_y1, hb.norm_y1)
            h_ov = min(ha.norm_x2, hb.norm_x2) - max(ha.norm_x1, hb.norm_x1)
            tol_ord = 0.05
            if v_ov > 0.04:
                if ha.norm_x2 <= hb.norm_x1 + tol_ord:
                    spatial_orders.append(SketchSpatialOrder(source=ha.id, target=hb.id, relation="left_of"))
                elif hb.norm_x2 <= ha.norm_x1 + tol_ord:
                    spatial_orders.append(SketchSpatialOrder(source=hb.id, target=ha.id, relation="left_of"))
            if h_ov > 0.04:
                if ha.norm_y2 <= hb.norm_y1 + tol_ord:
                    spatial_orders.append(SketchSpatialOrder(source=ha.id, target=hb.id, relation="above"))
                elif hb.norm_y2 <= ha.norm_y1 + tol_ord:
                    spatial_orders.append(SketchSpatialOrder(source=hb.id, target=ha.id, relation="above"))

            # Touching adjacency via dilated mask overlap
            inter = dilated_masks[ha.id] & dilated_masks[hb.id]
            if int(inter.sum()) > 0:
                ys_i, xs_i = np.where(inter)
                span_x = float(xs_i.max() - xs_i.min()) / canon_w
                span_y = float(ys_i.max() - ys_i.min()) / canon_h
                contact = max(span_x, span_y)
                axis: Literal["horizontal", "vertical"] = "horizontal" if span_x >= span_y else "vertical"
                if contact >= sk_cfg.min_wall_contact_ratio:
                    touching_pairs.append(
                        SketchTouchingPair(
                            room_a=ha.id,
                            room_b=hb.id,
                            axis=axis,
                            contact_ratio=round(contact, 4),
                        )
                    )

    if open_sides_override is not None:
        open_sides = [s if isinstance(s, PlotSide) else PlotSide(s.lower()) for s in open_sides_override]
    else:
        open_sides = [PlotSide.FRONT]

    overlay_png = _render_debug_overlay(
        rect,
        raw_region_map,
        hints,
        final_plot_text,
        detected_front_edge,
    )

    draft = SketchDraft(
        plot_text=final_plot_text,
        open_sides=open_sides,
        front_edge_detected=detected_front_edge,
        gate_hint_x=canon_gate_x,
        rooms=hints,
        spatial_orders=spatial_orders,
        touching_pairs=touching_pairs,
        warnings=warnings,
        diagnostics=ocr.diagnostics,
    )
    return draft, overlay_png
