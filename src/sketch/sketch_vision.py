"""Computer vision preprocessing, perspective unwarping, room segmentation, and sketch draft extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from src.core.models import (
    PlotSide,
    RoomType,
    SketchDraft,
    SketchNormRect,
    SketchRoomHint,
    SketchSpatialOrder,
    SketchTouchingPair,
)
from src.core.rules import (
    RoomCatalog,
    compute_spatial_orders,
    infer_front_edge_from_perimeter,
    plot_side_to_canvas_edge,
)
from src.sketch.sketch_ocr import (
    OCRToken,
    SketchOCR,
    classify_room_token,
    merge_split_plot_dim_tokens,
    parse_plot_dim_token,
    parse_side_token,
)


@dataclass
class RectifiedSketch:
    """Deskewed top-down sketch image, binary ink mask, plot bounds, and outer polygon."""

    warped_bgr: np.ndarray
    warped_ink: np.ndarray
    plot_x1: int
    plot_y1: int
    plot_x2: int
    plot_y2: int
    plot_mask: np.ndarray | None = None
    plot_polygon_norm: list[tuple[float, float]] | None = None
    exclusion_rects_norm: list[SketchNormRect] = field(default_factory=list)
    has_slanted_edge: bool = False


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


def normalize_paper_and_ink_mask(
    image_bgr: np.ndarray,
    suppress_bleed: bool = True,
) -> np.ndarray:
    """Remove uneven shadows & reverse-page bleed-through, returning a clean ink mask (255 = ink)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    dilated = cv2.dilate(gray, bg_kernel)
    bg = cv2.medianBlur(dilated, 21)
    norm = cv2.divide(gray, bg, scale=255)
    norm_blur = cv2.GaussianBlur(norm, (3, 3), 0)

    c_val = 12 if suppress_bleed else 10
    ink = cv2.adaptiveThreshold(
        norm_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        c_val,
    )
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    if suppress_bleed:
        # Hysteresis filter: keep connected strokes only if they contain real dark pen pixels,
        # dropping pale reverse-side notebook bleed-through.
        otsu_t, _ = cv2.threshold(norm_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark_cutoff = min(225, max(175, int(otsu_t) + 12))
        n_cc, cc_map, _, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        min_per_comp = np.full(n_cc, 255, dtype=np.int32)
        np.minimum.at(min_per_comp, cc_map, norm_blur)
        keep = min_per_comp <= dark_cutoff
        keep[0] = False
        filtered = np.where(keep[cc_map], np.uint8(255), np.uint8(0))
        if int((filtered > 0).sum()) >= max(200, int(0.0015 * ink.size)):
            ink = filtered

    return ink


def _estimate_skew_angle_deg(ink_mask: np.ndarray, max_snap_deg: float = 18.0) -> float:
    """Estimate global camera tilt near 0/90 degrees from dominant Hough line segments."""
    h, w = ink_mask.shape[:2]
    min_len = max(40, min(h, w) // 10)
    lines = cv2.HoughLinesP(
        ink_mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=70,
        minLineLength=min_len,
        maxLineGap=14,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for seg in lines[:, 0, :]:
        x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        # Fold onto (-45, 45] so horizontal and vertical walls vote consistently
        folded = ((ang + 45.0) % 90.0) - 45.0
        if abs(folded) <= max_snap_deg:
            angles.append(folded)
            weights.append(length)

    if not angles:
        return 0.0
    # Weighted median rejects skewed diagonal artifacts robustly
    order = np.argsort(angles)
    sorted_a = np.array(angles)[order]
    sorted_w = np.array(weights)[order]
    cum_w = np.cumsum(sorted_w)
    med_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
    return float(sorted_a[min(med_idx, len(sorted_a) - 1)])


def _rotate_bgr_preserve(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Apply similarity rotation expanding canvas with replicated paper edges (zero hard frames)."""
    if abs(angle_deg) < 1.0:
        return image_bgr.copy()
    h, w = image_bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_v = abs(mat[0, 0])
    sin_v = abs(mat[0, 1])
    new_w = int(np.ceil((h * sin_v) + (w * cos_v)))
    new_h = int(np.ceil((h * cos_v) + (w * sin_v)))
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy
    return cv2.warpAffine(
        image_bgr,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _find_outer_plot_contour(ink_mask: np.ndarray) -> np.ndarray | None:
    """Locate the drawn outer plot boundary contour via RETR_TREE hierarchy (ignoring page frames)."""
    h, w = ink_mask.shape[:2]
    img_area = float(h * w)

    # Strip full-width/full-height thin ruled notebook lines near borders before closing
    cleaned = ink_mask.copy()
    n_cc, cc_map, cc_stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    for cid in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in cc_stats[cid]]
        # Thin full-span ruled line or isolated paper edge bar not closing a tall shape
        if (cw > 0.88 * w and ch <= max(14, int(0.025 * h))) or (ch > 0.88 * h and cw <= max(14, int(0.025 * w))):
            cleaned[cc_map == cid] = 0

    for ksize in (7, 11):
        closed = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)),
        )
        contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            continue
        hier = hierarchy[0]  # shape (N, 4): [next, prev, first_child, parent]
        areas = [float(cv2.contourArea(cnt)) for cnt in contours]

        def _is_valid_plot_cand(idx: int) -> bool:
            area = areas[idx]
            if area < 0.06 * img_area or area > 0.92 * img_area:
                return False
            _, _, bw, bh = cv2.boundingRect(contours[idx])
            if bw > 0.96 * w and bh > 0.96 * h:
                return False
            if bw < 0.15 * w or bh < 0.15 * h:
                return False
            return True

        def _child_room_info(idx: int) -> tuple[int, float]:
            """Count interior room-sized descendant loops directly belonging to contour idx."""
            p_area = max(1.0, areas[idx])
            n_rooms = 0
            sum_room_area = 0.0
            child = int(hier[idx][2])
            while child != -1:
                c_area = areas[child]
                if 0.015 * p_area <= c_area <= 0.88 * p_area:
                    # Also check if this child itself contains sub-rooms (i.e. outer page frame wrapping plot)
                    sub_rooms = 0
                    sub = int(hier[child][2])
                    while sub != -1:
                        if areas[sub] >= 0.02 * max(1.0, c_area):
                            sub_rooms += 1
                        sub = int(hier[sub][0])
                    if sub_rooms >= 2:
                        # Prefer returning inner plot loop info when evaluating
                        pass
                    n_rooms += 1
                    sum_room_area += c_area
                child = int(hier[child][0])
            return n_rooms, sum_room_area / p_area

        # Prefer contour wrapping >= 2 closed interior rooms with minimal empty border waste;
        # avoid descending into single room cells when their parent is a multi-room building.
        best_idx: int | None = None
        best_score = -1.0
        for idx in range(len(contours)):
            if not _is_valid_plot_cand(idx):
                continue
            n_rooms, fill_ratio = _child_room_info(idx)
            # Check if a single child is ALREADY a multi-room building contour (page frame vs plot)
            wraps_nested_building = False
            child = int(hier[idx][2])
            while child != -1:
                if _is_valid_plot_cand(child):
                    cn_rooms, _ = _child_room_info(child)
                    if cn_rooms >= 2:
                        wraps_nested_building = True
                        break
                child = int(hier[child][0])
            if wraps_nested_building:
                continue

            if n_rooms >= 2:
                # Score favors higher child room fill ratio and larger building area
                score = (fill_ratio * 2.5) + (areas[idx] / img_area)
                if score > best_score:
                    best_score = score
                    best_idx = idx

        if best_idx is not None:
            return contours[best_idx]

        # Fallback: largest valid contour if sketch has no internal closed room divisions
        valid_idxs = [i for i in range(len(contours)) if _is_valid_plot_cand(i)]
        if valid_idxs:
            return contours[max(valid_idxs, key=lambda i: areas[i])]
    return None


def _snap_edge_01(val: float, snap_tol: float = 0.03) -> float:
    if val <= snap_tol:
        return 0.0
    if val >= 1.0 - snap_tol:
        return 1.0
    return round(val, 4)


def _extract_orthogonal_cutouts_and_polygon(
    contour_mask: np.ndarray,
    min_cutout_area_ratio: float = 0.04,
) -> tuple[list[tuple[float, float]] | None, list[SketchNormRect]]:
    """Decompose exterior empty cutouts inside bbox into clean axis-aligned exclusion_rects."""
    rh, rw = contour_mask.shape[:2]
    if rh <= 0 or rw <= 0:
        return None, []

    bbox_area = float(rh * rw)
    empty_raw = ((contour_mask == 0).astype(np.uint8)) * 255
    # Strip thin hand-drawn wall-bowing wedges/margins (< 12% span) so only true setbacks remain
    k_w = max(10, int(round(0.11 * rw)))
    k_h = max(10, int(round(0.11 * rh)))
    empty_opened = cv2.morphologyEx(empty_raw, cv2.MORPH_OPEN, np.ones((k_h, k_w), np.uint8))
    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats((empty_opened > 0).astype(np.uint8), connectivity=4)

    raw_rects: list[SketchNormRect] = []
    edge_tol_x = max(8, int(round(0.05 * rw)))
    edge_tol_y = max(8, int(round(0.05 * rh)))
    min_span_w = max(10, int(round(0.12 * rw)))
    min_span_h = max(10, int(round(0.12 * rh)))
    for cid in range(1, n_cc):
        ex, ey, ew, eh, area = [int(v) for v in stats[cid]]
        touches_bbox = (
            ex <= edge_tol_x
            or ey <= edge_tol_y
            or (ex + ew) >= rw - edge_tol_x
            or (ey + eh) >= rh - edge_tol_y
        )
        if not touches_bbox:
            continue
        if float(area) / bbox_area < min_cutout_area_ratio:
            continue
        if ew < min_span_w or eh < min_span_h:
            continue
        fill = float(area) / float(max(1, ew * eh))
        if fill < 0.60:
            continue

        comp_roi = (cc_map[ey : ey + eh, ex : ex + ew] == cid)
        row_widths = comp_roi.sum(axis=1)
        nz_widths = row_widths[row_widths > 0]
        if len(nz_widths) == 0:
            continue

        q10, q90 = float(np.percentile(nz_widths, 10)), float(np.percentile(nz_widths, 90))
        if (q90 - q10) <= 0.25 * ew:
            # Reject triangular perspective/skew wedges (< 78% rectangular fill)
            if fill < 0.78:
                continue
            rx1 = _snap_edge_01(float(ex) / rw)
            ry1 = _snap_edge_01(float(ey) / rh)
            rx2 = _snap_edge_01(float(ex + ew) / rw)
            ry2 = _snap_edge_01(float(ey + eh) / rh)
            if rx2 > rx1 and ry2 > ry1:
                raw_rects.append(SketchNormRect(x1=rx1, y1=ry1, x2=rx2, y2=ry2))
        else:
            # Stepped notch: slice into horizontal bands where width jumps, each band must be >= 12% span
            step_thresh = max(4, int(round(0.14 * rw)))
            bands: list[tuple[int, int]] = []
            b_start = 0
            ref_w = int(row_widths[0])
            for r_idx in range(1, eh):
                if abs(int(row_widths[r_idx]) - ref_w) > step_thresh and (r_idx - b_start) >= min_span_h:
                    bands.append((b_start, r_idx))
                    b_start = r_idx
                    ref_w = int(row_widths[r_idx])
            bands.append((b_start, eh))

            for bs, be in bands:
                sub = comp_roi[bs:be, :]
                _, xs_s = np.where(sub)
                if len(xs_s) == 0:
                    continue
                sx1 = ex + int(xs_s.min())
                sx2 = ex + int(xs_s.max()) + 1
                sub_w = sx2 - sx1
                sub_h = be - bs
                if sub_w < min_span_w or sub_h < min_span_h:
                    continue
                sub_area = float(sub.sum())
                if sub_area / float(max(1, sub_w * sub_h)) < 0.75:
                    continue
                if sub_area / bbox_area < min_cutout_area_ratio:
                    continue
                rx1 = _snap_edge_01(float(sx1) / rw)
                ry1 = _snap_edge_01(float(ey + bs) / rh)
                rx2 = _snap_edge_01(float(sx2) / rw)
                ry2 = _snap_edge_01(float(ey + be) / rh)
                if rx2 > rx1 and ry2 > ry1:
                    raw_rects.append(SketchNormRect(x1=rx1, y1=ry1, x2=rx2, y2=ry2))

    if not raw_rects:
        return None, []

    plot_geom = box(0.0, 0.0, 1.0, 1.0).difference(
        unary_union([box(r.x1, r.y1, r.x2, r.y2) for r in raw_rects])
    )
    if plot_geom.is_empty or plot_geom.geom_type != "Polygon" or not plot_geom.is_valid:
        return None, []

    coords = [(round(float(x), 4), round(float(y), 4)) for x, y in list(plot_geom.exterior.coords)[:-1]]
    if len(coords) < 4:
        return None, []
    return coords, raw_rects


def _extract_non_orthogonal_polygon(
    contour: np.ndarray,
    px1: int,
    py1: int,
    pw: int,
    ph: int,
) -> list[tuple[float, float]] | None:
    """Extract a clean normalized multi-vertex polygon preserving diagonal/slanted outer walls."""
    peri = float(cv2.arcLength(contour, True))
    if peri <= 0.0 or pw <= 0 or ph <= 0:
        return None

    chosen: np.ndarray | None = None
    for eps in (0.015, 0.02, 0.012, 0.025):
        approx = cv2.approxPolyDP(contour, eps * peri, True).reshape(-1, 2)
        if 3 <= len(approx) <= 10:
            chosen = approx
            break
    if chosen is None:
        chosen = cv2.approxPolyDP(contour, 0.02 * peri, True).reshape(-1, 2)
    if len(chosen) < 3:
        return None

    def _clamp_edge(v: float, tol: float = 0.018) -> float:
        if v <= tol:
            return 0.0
        if v >= 1.0 - tol:
            return 1.0
        return round(max(0.0, min(1.0, v)), 4)

    pts = [
        (_clamp_edge(float(pt[0] - px1) / pw), _clamp_edge(float(pt[1] - py1) / ph))
        for pt in chosen
    ]
    dedup: list[tuple[float, float]] = []
    for pt in pts:
        if not dedup or np.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) >= 0.02:
            dedup.append(pt)
    if len(dedup) >= 2 and np.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < 0.02:
        dedup.pop()
    if len(dedup) < 3:
        return None

    # Merge near-collinear edges (e.g. slight hand-drawn bow on a straight slanted wall)
    # without collapsing real sharp corners (like 5-vertex 15x25 slanted pentagons).
    def _poly_area(vs: list[tuple[float, float]]) -> float:
        s = 0.0
        n = len(vs)
        for idx in range(n):
            x1, y1 = vs[idx]
            x2, y2 = vs[(idx + 1) % n]
            s += x1 * y2 - x2 * y1
        return abs(s) * 0.5

    orig_area = max(1e-6, _poly_area(dedup))
    merged = True
    while merged and len(dedup) > 4:
        merged = False
        n = len(dedup)
        for i in range(n):
            p_prev = dedup[(i - 1) % n]
            p_curr = dedup[i]
            p_next = dedup[(i + 1) % n]
            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1, l2 = float(np.hypot(v1x, v1y)), float(np.hypot(v2x, v2y))
            if l1 < 1e-4 or l2 < 1e-4:
                continue
            cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
            turn_deg = float(np.degrees(np.arccos(cos_t)))
            if turn_deg < 14.0:
                cand = dedup[:i] + dedup[i + 1 :]
                if abs(_poly_area(cand) - orig_area) / orig_area <= 0.06:
                    dedup = cand
                    merged = True
                    break

    # Snap near-horizontal / near-vertical edges (<= 6.5 deg, or <= 13 deg when one end
    # was pulled to the outer gate-tick border <= 0.02) cleanly to flat axis lines.
    tan_snap = float(np.tan(np.radians(6.5)))
    tan_tick_snap = float(np.tan(np.radians(13.0)))
    n_pts = len(dedup)
    for i in range(n_pts):
        j = (i + 1) % n_pts
        x1, y1 = dedup[i]
        x2, y2 = dedup[j]
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        tick_pulled_h = (min(y1, y2) <= 0.02 and max(y1, y2) <= 0.09) or (max(y1, y2) >= 0.98 and min(y1, y2) >= 0.91)
        if dx > 0.08 and (dy <= dx * tan_snap or (tick_pulled_h and dy <= dx * tan_tick_snap)):
            if tick_pulled_h and max(y1, y2) <= 0.09:
                ay = round(max(y1, y2), 4)
            elif tick_pulled_h and min(y1, y2) >= 0.91:
                ay = round(min(y1, y2), 4)
            else:
                ay = (y1 + y2) * 0.5
                ay = 0.0 if ay <= 0.03 else (1.0 if ay >= 0.97 else round(ay, 4))
            dedup[i] = (x1, ay)
            dedup[j] = (x2, ay)
        elif dy > 0.08 and dx <= dy * tan_snap:
            ax = (x1 + x2) * 0.5
            ax = 0.0 if ax <= 0.03 else (1.0 if ax >= 0.97 else round(ax, 4))
            dedup[i] = (ax, y1)
            dedup[j] = (ax, y2)

    poly = Polygon(dedup)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area < 0.30:
        return None
    coords = [(round(float(x), 4), round(float(y), 4)) for x, y in list(poly.exterior.coords)[:-1]]
    return coords if len(coords) >= 3 else None


def _has_significant_diagonal_edge(
    contour: np.ndarray,
    pw: int,
    ph: int,
    diag_thresh_deg: float = 18.0,
    convexity_step_threshold: float = 0.94,
    taper_convergence_deg: float = 6.5,
    single_wall_slant_deg: float = 9.0,
) -> bool:
    """Distinguish true slanted/converging plots from orthogonal cutouts and parallel camera tilt."""
    peri = float(cv2.arcLength(contour, True))
    if peri <= 0.0:
        return False
    cnt_area = float(cv2.contourArea(contour))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    convexity = cnt_area / max(1.0, hull_area)

    approx = cv2.approxPolyDP(contour, 0.015 * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        return False

    min_wall_len = max(24.0, 0.22 * float(min(pw, ph)))
    h_tilts: list[tuple[float, float]] = []  # (signed_tilt_from_0, length)
    v_tilts: list[tuple[float, float]] = []  # (signed_tilt_from_90, length)

    for i in range(len(approx)):
        x1, y1 = int(approx[i][0]), int(approx[i][1])
        x2, y2 = int(approx[(i + 1) % len(approx)][0]), int(approx[(i + 1) % len(approx)][1])
        dx, dy = float(x2 - x1), float(y2 - y1)
        seg_len = float(np.hypot(dx, dy))
        if seg_len < min_wall_len:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        folded = abs(((ang + 45.0) % 90.0) - 45.0)
        # Dramatic diagonal cut (> 18 deg) always counts as non_orthogonal
        if folded > diag_thresh_deg:
            return True

        # Signed tilt near horizontal axis (-45..45) vs vertical axis (-45..45)
        h_ang = ((ang + 90.0) % 180.0) - 90.0
        if abs(h_ang) <= 35.0:
            h_tilts.append((h_ang, seg_len))
        else:
            v_ang = ((ang) % 180.0) - 90.0
            if abs(v_ang) <= 35.0:
                v_tilts.append((v_ang, seg_len))

    # Concave L/T/U plots (convexity < 0.94) stay orthogonal unless a major >18° cut existed above
    if convexity < convexity_step_threshold:
        return False

    # Convex plot: detect intentional real-estate tapers while keeping parallel camera skew rectangular
    full_h_vals = [t for t, l in h_tilts if l >= 0.62 * float(pw)]
    full_v_vals = [t for t, l in v_tilts if l >= 0.62 * float(ph)]
    max_single = max(
        [abs(t) for t in full_h_vals] + [abs(t) for t in full_v_vals] + [0.0]
    )
    if max_single >= single_wall_slant_deg:
        return True

    if len(full_h_vals) >= 2 and (max(full_h_vals) - min(full_h_vals)) >= taper_convergence_deg:
        return True
    if len(full_v_vals) >= 2 and (max(full_v_vals) - min(full_v_vals)) >= taper_convergence_deg:
        return True
    return False


def detect_outer_plot_and_rectify(
    image_bgr: np.ndarray,
    ink_mask: np.ndarray,
    pad_ratio: float = 0.16,
    max_angle_snap_deg: float = 18.0,
    convexity_step_threshold: float = 0.94,
    taper_convergence_deg: float = 6.5,
    single_wall_slant_deg: float = 9.0,
    min_cutout_area_ratio: float = 0.04,
    suppress_bleed: bool = True,
) -> RectifiedSketch:
    """Deskew camera tilt without perspective-stretching notches and extract outer plot polygon."""
    del pad_ratio  # Margins around rotated photo are preserved directly by _rotate_bgr_preserve
    skew_deg = _estimate_skew_angle_deg(ink_mask, max_snap_deg=max_angle_snap_deg)
    warped_bgr = _rotate_bgr_preserve(image_bgr, skew_deg)
    warped_ink = (
        normalize_paper_and_ink_mask(warped_bgr, suppress_bleed=suppress_bleed)
        if abs(skew_deg) >= 1.0
        else ink_mask.copy()
    )

    h, w = warped_ink.shape[:2]
    best_contour = _find_outer_plot_contour(warped_ink)
    if best_contour is None:
        m_x, m_y = int(0.05 * w), int(0.05 * h)
        px1, py1, px2, py2 = m_x, m_y, max(m_x + 1, w - m_x), max(m_y + 1, h - m_y)
        plot_mask = np.full((py2 - py1, px2 - px1), 255, dtype=np.uint8)
        return RectifiedSketch(
            warped_bgr=warped_bgr,
            warped_ink=warped_ink,
            plot_x1=px1,
            plot_y1=py1,
            plot_x2=px2,
            plot_y2=py2,
            plot_mask=plot_mask,
            plot_polygon_norm=None,
            exclusion_rects_norm=[],
        )

    px1, py1, pw, ph = cv2.boundingRect(best_contour)
    px2, py2 = px1 + pw, py1 + ph
    plot_mask = np.zeros((ph, pw), dtype=np.uint8)
    shifted_cnt = best_contour.copy()
    shifted_cnt[:, 0, 0] -= px1
    shifted_cnt[:, 0, 1] -= py1
    cv2.drawContours(plot_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)

    convexity = float(cv2.contourArea(best_contour)) / float(max(1.0, cv2.contourArea(cv2.convexHull(best_contour))))
    has_slanted = _has_significant_diagonal_edge(
        best_contour,
        pw,
        ph,
        diag_thresh_deg=max_angle_snap_deg,
        convexity_step_threshold=convexity_step_threshold,
        taper_convergence_deg=taper_convergence_deg,
        single_wall_slant_deg=single_wall_slant_deg,
    )
    if has_slanted:
        exclusion_rects = []
        poly_norm = _extract_non_orthogonal_polygon(best_contour, px1, py1, pw, ph)
        if poly_norm:
            poly_px = np.array(
                [[int(round(px * pw)), int(round(py * ph))] for px, py in poly_norm],
                dtype=np.int32,
            )
            clean_mask = np.zeros((ph, pw), dtype=np.uint8)
            cv2.fillPoly(clean_mask, [poly_px], 255)
            plot_mask = clean_mask
    elif convexity >= convexity_step_threshold:
        # Convex rectangular plot without significant taper -> never fabricate corner cutouts
        poly_norm, exclusion_rects = None, []
    else:
        poly_norm, exclusion_rects = _extract_orthogonal_cutouts_and_polygon(
            plot_mask,
            min_cutout_area_ratio=min_cutout_area_ratio,
        )
    if exclusion_rects:
        # Clean plot_mask inside bbox to reflect snapped orthogonal notch geometry
        clean_mask = np.full((ph, pw), 255, dtype=np.uint8)
        for er in exclusion_rects:
            cx1, cy1 = int(round(er.x1 * pw)), int(round(er.y1 * ph))
            cx2, cy2 = int(round(er.x2 * pw)), int(round(er.y2 * ph))
            clean_mask[cy1:cy2, cx1:cx2] = 0
        plot_mask = clean_mask

    return RectifiedSketch(
        warped_bgr=warped_bgr,
        warped_ink=warped_ink,
        plot_x1=px1,
        plot_y1=py1,
        plot_x2=px2,
        plot_y2=py2,
        plot_mask=plot_mask,
        plot_polygon_norm=poly_norm,
        exclusion_rects_norm=exclusion_rects,
        has_slanted_edge=has_slanted,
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
            # Never erase any ink component touching the OCR box border (protects adjacent walls)
            touches_border = cx == 0 or cy == 0 or (cx + cw) >= bw or (cy + ch) >= bh
            if touches_border:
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


def _cluster_seed_tokens(
    walls_bin: np.ndarray,
    points: list[tuple[int, int]],
    rw: int,
    rh: int,
) -> list[tuple[int, int]]:
    """Group stacked multi-line (BED + ROOM) or same-line (Living + room) labels with no divider wall."""
    if len(points) <= 1:
        return list(points)

    visited = [False] * len(points)
    clusters: list[tuple[int, int]] = []
    stack_dx = max(12, int(round(0.12 * rw)))
    stack_dy = max(12, int(round(0.10 * rh)))
    inline_dx = max(40, int(round(0.28 * rw)))
    inline_dy = max(18, int(round(0.055 * rh)))

    for i in range(len(points)):
        if visited[i]:
            continue
        visited[i] = True
        group = [points[i]]
        for j in range(i + 1, len(points)):
            if visited[j]:
                continue
            x1, y1 = points[i]
            x2, y2 = points[j]
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            is_stacked = dx <= stack_dx and dy <= stack_dy
            is_inline = dx <= inline_dx and dy <= inline_dy
            if is_stacked or is_inline:
                # Sample straight segment on walls_bin to verify no wall divides these words
                steps = max(4, int(np.hypot(x2 - x1, y2 - y1)))
                xs = np.linspace(x1, x2, steps).astype(int)
                ys = np.linspace(y1, y2, steps).astype(int)
                xs = np.clip(xs, 0, rw - 1)
                ys = np.clip(ys, 0, rh - 1)
                if int((walls_bin[ys, xs] > 0).sum()) <= 1:
                    visited[j] = True
                    group.append((x2, y2))
        clusters.append((
            int(round(sum(p[0] for p in group) / len(group))),
            int(round(sum(p[1] for p in group) / len(group))),
        ))
    return clusters


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Shortest Euclidean distance from point (px, py) to segment [(x1, y1), (x2, y2)]."""
    dx, dy = x2 - x1, y2 - y1
    denom = dx * dx + dy * dy
    if denom <= 1e-6:
        return float(np.hypot(px - x1, py - y1))
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
    return float(np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))


def _project_wall_stubs_in_component(
    walls_bin: np.ndarray,
    roi_ink: np.ndarray,
    comp_mask: np.ndarray,
    seeds: list[tuple[int, int]],
) -> np.ndarray:
    """Project partial H/V wall stubs across open doorway gaps when separating 2+ room seeds."""
    ys_c, xs_c = np.where(comp_mask)
    if len(xs_c) == 0 or len(seeds) < 2:
        return walls_bin

    rh, rw = walls_bin.shape[:2]
    x1_b = max(0, int(xs_c.min()) - 6)
    y1_b = max(0, int(ys_c.min()) - 6)
    x2_b = min(rw, int(xs_c.max()) + 7)
    y2_b = min(rh, int(ys_c.max()) + 7)
    bw, bh = max(1, x2_b - x1_b), max(1, y2_b - y1_b)

    sub_ink = roi_ink[y1_b:y2_b, x1_b:x2_b]
    min_stub = max(14, int(round(0.08 * min(bw, bh))))
    lines = cv2.HoughLinesP(
        sub_ink,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(16, min_stub),
        minLineLength=min_stub,
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return walls_bin

    updated_walls = walls_bin.copy()
    max_proj = max(bw, bh)
    seed_clear_px = 14.0

    def _seed_group_count(w_mat: np.ndarray) -> int:
        _, lbl = cv2.connectedComponents(cv2.bitwise_not(w_mat[y1_b:y2_b, x1_b:x2_b]), connectivity=4)
        return len(
            {
                int(lbl[np.clip(py - y1_b, 0, bh - 1), np.clip(px - x1_b, 0, bw - 1)])
                for px, py in seeds
            }
            - {0}
        )

    prev_groups = _seed_group_count(updated_walls)
    sorted_segs = sorted(
        lines[:, 0, :],
        key=lambda s: float(np.hypot(int(s[2]) - int(s[0]), int(s[3]) - int(s[1]))),
        reverse=True,
    )

    for seg in sorted_segs:
        lx1, ly1 = int(seg[0]) + x1_b, int(seg[1]) + y1_b
        lx2, ly2 = int(seg[2]) + x1_b, int(seg[3]) + y1_b
        dx, dy = lx2 - lx1, ly2 - ly1
        if abs(dx) >= 4 * max(1, abs(dy)):
            sx_sign = 1 if dx >= 0 else -1
            candidates = [((lx2, ly2), sx_sign, 0), ((lx1, ly1), -sx_sign, 0)]
        elif abs(dy) >= 4 * max(1, abs(dx)):
            sy_sign = 1 if dy >= 0 else -1
            candidates = [((lx2, ly2), 0, sy_sign), ((lx1, ly1), 0, -sy_sign)]
        else:
            continue

        for (sx, sy), ux, uy in candidates:
            hit_pt: tuple[int, int] | None = None
            entered_comp = False
            for step in range(4, max_proj + 1):
                nx, ny = sx + ux * step, sy + uy * step
                if nx < x1_b or nx >= x2_b or ny < y1_b or ny >= y2_b:
                    break
                if comp_mask[ny, nx]:
                    entered_comp = True
                elif entered_comp and updated_walls[ny, nx] > 0:
                    if step >= 8:
                        hit_pt = (nx, ny)
                    break
                elif updated_walls[ny, nx] == 0 and not comp_mask[ny, nx]:
                    break
            if hit_pt is None or not entered_comp:
                continue

            hx, hy = hit_pt
            if any(_point_to_seg_dist(px, py, sx, sy, hx, hy) < seed_clear_px for px, py in seeds):
                continue

            # Accept projection ONLY if it strictly increases separated room seed components
            probe_walls = updated_walls.copy()
            cv2.line(probe_walls, (sx, sy), (hx, hy), 255, thickness=3)
            new_groups = _seed_group_count(probe_walls)
            if new_groups > prev_groups:
                updated_walls = probe_walls
                prev_groups = new_groups

    return updated_walls


def _segment_rooms_from_walls(
    wall_ink_no_text: np.ndarray,
    rect: RectifiedSketch,
    inside_tokens: list[tuple[OCRToken, RoomType, str, float, int | None, int | None]],
    min_area_ratio: float,
    seed_tokens: list[OCRToken] | None = None,
) -> tuple[np.ndarray, dict[int, list[int]]]:
    """Segment closed room cells inside irregular plot_mask and split merged open components."""
    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    roi = wall_ink_no_text[py1:py2, px1:px2].copy()
    rh, rw = roi.shape[:2]

    # Remove tiny isolated pen specks inside rooms before healing walls
    n_specks, sp_lbl, sp_stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    for sid in range(1, n_specks):
        if sp_stats[sid, cv2.CC_STAT_AREA] < 35:
            roi[sp_lbl == sid] = 0

    # Reinforce slightly angled/thin walls and seal irregular plot perimeter
    h_heal = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((3, 17), np.uint8))
    v_heal = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((17, 3), np.uint8))
    walls = cv2.bitwise_or(roi, cv2.bitwise_or(h_heal, v_heal))
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    if rect.plot_mask is not None and rect.plot_mask.shape[:2] == (rh, rw):
        plot_mask_bin = rect.plot_mask > 0
        # Draw outer irregular boundary wall & mask out exterior cutout space
        cnts, _ = cv2.findContours(rect.plot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(walls, cnts, -1, 255, thickness=3)
        walls[~plot_mask_bin] = 255
        effective_plot_area = float(max(1, int(plot_mask_bin.sum())))
    else:
        plot_mask_bin = np.ones((rh, rw), dtype=bool)
        cv2.rectangle(walls, (0, 0), (rw - 1, rh - 1), 255, thickness=3)
        effective_plot_area = float(max(1, rh * rw))

    free_space = cv2.bitwise_not(walls)
    n_comp, comp_map, comp_stats, _ = cv2.connectedComponentsWithStats(free_space, connectivity=4)
    min_pixels = max(250, int(round(min_area_ratio * effective_plot_area)))

    def _find_comp_id(cx_abs: float, cy_abs: float) -> int:
        lx = int(np.clip(round(cx_abs - px1), 0, rw - 1))
        ly = int(np.clip(round(cy_abs - py1), 0, rh - 1))
        cid_val = int(comp_map[ly, lx])
        if cid_val == 0 or comp_stats[cid_val, cv2.CC_STAT_AREA] < min_pixels:
            patch = comp_map[max(0, ly - 10) : min(rh, ly + 11), max(0, lx - 10) : min(rw, lx + 11)]
            vals, counts = np.unique(patch[patch > 0], return_counts=True)
            valid = [
                (int(v), int(c))
                for v, c in zip(vals, counts)
                if comp_stats[int(v), cv2.CC_STAT_AREA] >= min_pixels
            ]
            cid_val = max(valid, key=lambda x: x[1])[0] if valid else 0
        return cid_val

    # Map matched room tokens AND all raw inside OCR seeds to connected components
    comp_to_tokens: dict[int, list[int]] = {}
    for tidx, (tok, *_rest) in enumerate(inside_tokens):
        cid = _find_comp_id(tok.cx, tok.cy)
        if cid > 0:
            comp_to_tokens.setdefault(cid, []).append(tidx)

    comp_to_raw_pts: dict[int, list[tuple[int, int]]] = {}
    for stok in (seed_tokens or []):
        cid = _find_comp_id(stok.cx, stok.cy)
        if cid > 0:
            lx = int(np.clip(round(stok.cx - px1), 1, rw - 2))
            ly = int(np.clip(round(stok.cy - py1), 1, rh - 2))
            comp_to_raw_pts.setdefault(cid, []).append((lx, ly))

    # Split any component claimed by 2+ clustered room labels using seeded watershed
    final_map = np.zeros((rh, rw), dtype=np.int32)
    next_id = 1
    region_to_tokens: dict[int, list[int]] = {}

    for cid in range(1, n_comp):
        if comp_stats[cid, cv2.CC_STAT_AREA] < min_pixels:
            continue
        tidxs = comp_to_tokens.get(cid, [])
        raw_pts = comp_to_raw_pts.get(cid, [])
        # Combine matched token positions & unmatched OCR centroids
        all_pts = raw_pts if raw_pts else [
            (
                int(np.clip(round(inside_tokens[idx][0].cx - px1), 1, rw - 2)),
                int(np.clip(round(inside_tokens[idx][0].cy - py1), 1, rh - 2)),
            )
            for idx in tidxs
        ]
        clustered_seeds = _cluster_seed_tokens(walls, all_pts, rw, rh)
        if len(clustered_seeds) <= 1 and len(tidxs) <= 1:
            final_map[(comp_map == cid) & plot_mask_bin] = next_id
            region_to_tokens[next_id] = list(tidxs)
            next_id += 1
            continue

        # Multi-label merged component -> try geometric wall-stub projection first, then watershed split
        seeds_to_use = clustered_seeds if len(clustered_seeds) >= len(tidxs) else [
            (
                int(np.clip(round(inside_tokens[idx][0].cx - px1), 1, rw - 2)),
                int(np.clip(round(inside_tokens[idx][0].cy - py1), 1, rh - 2)),
            )
            for idx in tidxs
        ]
        cid_mask = (comp_map == cid) & plot_mask_bin
        projected_walls = _project_wall_stubs_in_component(walls, roi, cid_mask, seeds_to_use)
        if not np.array_equal(projected_walls, walls):
            sub_free = ((projected_walls == 0) & cid_mask).astype(np.uint8)
            n_sub, sub_map, sub_stats, _ = cv2.connectedComponentsWithStats(sub_free, connectivity=4)
            for scid in range(1, n_sub):
                if sub_stats[scid, cv2.CC_STAT_AREA] < max(150, min_pixels // 2):
                    continue
                sub_seeds = [s for s in seeds_to_use if sub_map[s[1], s[0]] == scid]
                if len(sub_seeds) <= 1:
                    final_map[sub_map == scid] = next_id
                    matched_here = [
                        tidx
                        for tidx in tidxs
                        if sub_map[
                            int(np.clip(round(inside_tokens[tidx][0].cy - py1), 0, rh - 1)),
                            int(np.clip(round(inside_tokens[tidx][0].cx - px1), 0, rw - 1)),
                        ] == scid
                    ]
                    region_to_tokens[next_id] = matched_here
                    next_id += 1
                else:
                    sub_markers = np.zeros((rh, rw), dtype=np.int32)
                    sub_markers[sub_map != scid] = 1
                    sub_coords: dict[int, tuple[int, int]] = {}
                    for off, (sx, sy) in enumerate(sub_seeds):
                        s_val = off + 2
                        cv2.circle(sub_markers, (sx, sy), 6, s_val, -1)
                        sub_coords[s_val] = (sx, sy)
                    ws_guide = cv2.GaussianBlur(cv2.bitwise_or(roi, cv2.Canny(projected_walls, 50, 150)), (3, 3), 0)
                    cv2.watershed(cv2.cvtColor(ws_guide, cv2.COLOR_GRAY2BGR), sub_markers)
                    for s_val in sub_coords:
                        sm = (sub_markers == s_val) & (sub_map == scid) & plot_mask_bin
                        if int(sm.sum()) >= max(150, min_pixels // 2):
                            final_map[sm] = next_id
                            region_to_tokens[next_id] = [
                                tidx
                                for tidx in tidxs
                                if sub_markers[
                                    int(np.clip(round(inside_tokens[tidx][0].cy - py1), 0, rh - 1)),
                                    int(np.clip(round(inside_tokens[tidx][0].cx - px1), 0, rw - 1)),
                                ] == s_val
                            ]
                            next_id += 1
            continue

        markers = np.zeros((rh, rw), dtype=np.int32)
        markers[comp_map != cid] = 1
        seed_coords: dict[int, tuple[int, int]] = {}
        for offset, (sx, sy) in enumerate(seeds_to_use):
            seed_val = offset + 2
            cv2.circle(markers, (sx, sy), 6, seed_val, -1)
            seed_coords[seed_val] = (sx, sy)

        # Feed gradient of healed walls + original ink so partial wall stubs strongly guide dams
        ws_guide = cv2.GaussianBlur(cv2.bitwise_or(roi, cv2.Canny(walls, 50, 150)), (3, 3), 0)
        ws_input = cv2.cvtColor(ws_guide, cv2.COLOR_GRAY2BGR)
        cv2.watershed(ws_input, markers)

        for seed_val in seed_coords:
            sub_mask = (markers == seed_val) & (comp_map == cid) & plot_mask_bin
            if int(sub_mask.sum()) >= max(150, min_pixels // 2):
                final_map[sub_mask] = next_id
                matched_here: list[int] = []
                for tidx in tidxs:
                    tok = inside_tokens[tidx][0]
                    tx = int(np.clip(round(tok.cx - px1), 0, rw - 1))
                    ty = int(np.clip(round(tok.cy - py1), 0, rh - 1))
                    if markers[ty, tx] == seed_val or sub_mask[ty, tx]:
                        matched_here.append(tidx)
                region_to_tokens[next_id] = matched_here
                next_id += 1

    return final_map, region_to_tokens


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
    """Create a diagnostic PNG showing multi-vertex plot polygon, cutouts, room masks, and labels."""
    vis = rect.warped_bgr.copy()
    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    rw, rh = max(1, px2 - px1), max(1, py2 - py1)

    palette = [
        (255, 190, 120),
        (160, 220, 160),
        (170, 200, 255),
        (255, 180, 220),
        (200, 230, 240),
        (230, 210, 160),
    ]
    overlay = vis.copy()
    roi = overlay[py1:py2, px1:px2]
    unique_rids = [int(v) for v in np.unique(region_map) if v > 0]
    for idx, rid_val in enumerate(unique_rids):
        color = palette[idx % len(palette)]
        roi[region_map == rid_val] = color

    # Highlight empty exterior cutouts cleanly in soft crimson tint
    for er in rect.exclusion_rects_norm:
        ex1 = int(round(er.x1 * rw))
        ey1 = int(round(er.y1 * rh))
        ex2 = int(round(er.x2 * rw))
        ey2 = int(round(er.y2 * rh))
        roi[ey1:ey2, ex1:ex2] = (170, 170, 255)

    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    # Draw crisp dashed/solid cutout boundaries with text tag
    for er in rect.exclusion_rects_norm:
        cx1 = px1 + int(round(er.x1 * rw))
        cy1 = py1 + int(round(er.y1 * rh))
        cx2 = px1 + int(round(er.x2 * rw))
        cy2 = py1 + int(round(er.y2 * rh))
        cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (40, 40, 200), 2)
        cv2.putText(
            vis,
            "CUTOUT",
            (cx1 + 8, min(cy2 - 8, cy1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 180),
            2,
        )

    # Draw multi-vertex green outer boundary polygon (or rectangle when regular)
    if rect.plot_polygon_norm and len(rect.plot_polygon_norm) >= 3:
        poly_pts = np.array(
            [[px1 + int(round(px * rw)), py1 + int(round(py * rh))] for px, py in rect.plot_polygon_norm],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(vis, [poly_pts], isClosed=True, color=(0, 140, 0), thickness=3)
        shape_tag = "SLANTED" if (rect.has_slanted_edge and not rect.exclusion_rects_norm) else "IRREGULAR"
    else:
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 140, 0), 3)
        shape_tag = "RECT"

    # Draw crisp #1..#N centroid badges matching left Review list order
    for h_idx, hint in enumerate(hints):
        badge_num = hint.overlay_index if hint.overlay_index is not None else (h_idx + 1)
        bx_c = px1 + int(round(((hint.norm_x1 + hint.norm_x2) * 0.5) * rw))
        by_c = py1 + int(round(((hint.norm_y1 + hint.norm_y2) * 0.5) * rh))
        if hint.norm_rects:
            # Prefer center of largest decomposed sub-rect so L-shaped room badge sits inside ink
            biggest_r = max(hint.norm_rects, key=lambda r: (r.x2 - r.x1) * (r.y2 - r.y1))
            bx_c = px1 + int(round(((biggest_r.x1 + biggest_r.x2) * 0.5) * rw))
            by_c = py1 + int(round(((biggest_r.y1 + biggest_r.y2) * 0.5) * rh))
        bx_c = int(np.clip(bx_c, px1 + 14, max(px1 + 14, px2 - 14)))
        by_c = int(np.clip(by_c, py1 + 14, max(py1 + 14, py2 - 14)))
        badge_color = (16, 130, 220) if hint.ocr_engine != "fallback" else (18, 125, 225)
        if hint.ocr_engine == "fallback":
            badge_color = (0, 145, 235)
        cv2.circle(vis, (bx_c, by_c), 13, badge_color, -1)
        cv2.circle(vis, (bx_c, by_c), 13, (255, 255, 255), 2)
        tag = f"#{badge_num}"
        txt_x = bx_c - (10 if badge_num >= 10 else 8)
        cv2.putText(vis, tag, (txt_x, by_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(
        vis,
        f"PLOT: {plot_text} ({shape_tag}) | FRONT: {front_edge.upper()} | ROOMS: {len(hints)}",
        (px1, max(24, py1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 30, 30),
        2,
    )
    ok, buf = cv2.imencode(".png", vis)
    return buf.tobytes() if ok else b""


def _infer_front_edge_universally(
    room_boxes: list[tuple[RoomType, float, float, float, float, bool]],
    cleaned_ink: np.ndarray,
    rect: RectifiedSketch,
    catalog: RoomCatalog,
) -> Literal["top", "bottom", "left", "right"]:
    """Infer FRONT edge universally from gate tick marks + config-driven room perimeter roles."""
    gate_edges: set[str] = set()
    for side in ("bottom", "top", "left", "right"):
        if _detect_front_gate_hint(cleaned_ink, rect, side) is not None:  # type: ignore[arg-type]
            gate_edges.add(side)
    return infer_front_edge_from_perimeter(room_boxes, catalog, gate_edges=gate_edges)


def _mask_outer_edge_wall_ink_ratio(
    cleaned_ink_roi: np.ndarray,
    room_mask: np.ndarray,
    edge: Literal["left", "right", "top", "bottom"],
) -> float:
    """Measure real pen-wall continuity along a room mask's own outer boundary facing `edge`."""
    rh, rw = room_mask.shape[:2]
    ys, xs = np.where(room_mask)
    if len(xs) == 0:
        return 0.0
    band = 6
    hits = 0
    total = 0
    if edge in ("left", "right"):
        y_lo, y_hi = int(ys.min()), int(ys.max())
        step = max(1, (y_hi - y_lo) // 80)
        for y in range(y_lo, y_hi + 1, step):
            row_xs = np.where(room_mask[y])[0]
            if len(row_xs) == 0:
                continue
            bx = int(row_xs.min()) if edge == "left" else int(row_xs.max())
            x_a, x_b = max(0, bx - band), min(rw, bx + band + 1)
            y_a, y_b = max(0, y - 2), min(rh, y + 3)
            total += 1
            if int((cleaned_ink_roi[y_a:y_b, x_a:x_b] > 0).sum()) > 0:
                hits += 1
    else:
        x_lo, x_hi = int(xs.min()), int(xs.max())
        step = max(1, (x_hi - x_lo) // 80)
        for x in range(x_lo, x_hi + 1, step):
            col_ys = np.where(room_mask[:, x])[0]
            if len(col_ys) == 0:
                continue
            by = int(col_ys.min()) if edge == "top" else int(col_ys.max())
            y_a, y_b = max(0, by - band), min(rh, by + band + 1)
            x_a, x_b = max(0, x - 2), min(rw, x + 3)
            total += 1
            if int((cleaned_ink_roi[y_a:y_b, x_a:x_b] > 0).sum()) > 0:
                hits += 1
    return float(hits) / float(max(1, total))


def _scan_exterior_margins_for_dim_and_front(
    ocr: SketchOCR,
    rect: RectifiedSketch,
    need_dim: bool,
    need_front: bool,
) -> tuple[str | None, Literal["top", "bottom", "left", "right"] | None]:
    """Scan ink clusters strictly outside drawn plot walls & empty cutouts across 4 rotations."""
    if not need_dim and not need_front:
        return None, None

    img_bgr = rect.warped_bgr
    img_ink = rect.warped_ink.copy()
    img_h, img_w = img_bgr.shape[:2]
    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    rw, rh = max(1, px2 - px1), max(1, py2 - py1)

    # Zero out only the interior of drawn building (5px dilate) so exterior labels ~8px outside walls stay intact
    if rect.plot_mask is not None and rect.plot_mask.shape[:2] == (rh, rw):
        plot_dil = cv2.dilate(rect.plot_mask, np.ones((5, 5), np.uint8))
        img_ink[py1:py2, px1:px2][plot_dil > 0] = 0
    else:
        bx1, by1 = max(0, px1 + 6), max(0, py1 + 6)
        bx2, by2 = max(bx1, px2 - 6), max(by1, py2 - 6)
        img_ink[by1:by2, bx1:bx2] = 0

    found_dim: str | None = None
    found_front_edge: Literal["top", "bottom", "left", "right"] | None = None

    strips: list[tuple[Literal["top", "bottom", "left", "right"], int, int, int, int, bool]] = [
        ("top", max(0, px1 - 24), 0, min(img_w, px2 + 24), max(0, py1 - 2), False),
        ("bottom", max(0, px1 - 24), min(img_h, py2 + 2), min(img_w, px2 + 24), img_h, False),
        ("left", 0, max(0, py1 - 24), max(0, px1 - 2), min(img_h, py2 + 24), True),
        ("right", min(img_w, px2 + 2), max(0, py1 - 24), img_w, min(img_h, py2 + 24), True),
    ]
    for er in rect.exclusion_rects_norm:
        ex1 = max(0, px1 + int(round(er.x1 * rw)))
        ey1 = max(0, py1 + int(round(er.y1 * rh)))
        ex2 = min(img_w, px1 + int(round(er.x2 * rw)))
        ey2 = min(img_h, py1 + int(round(er.y2 * rh)))
        dists = {"top": er.y1, "bottom": 1.0 - er.y2, "left": er.x1, "right": 1.0 - er.x2}
        closest_side = min(dists, key=dists.get)  # type: ignore[arg-type]
        strips.append((closest_side, ex1, ey1, ex2, ey2, closest_side in ("left", "right")))

    if rect.plot_mask is not None:
        empty_pocket = (rect.plot_mask == 0).astype(np.uint8) * 255
        n_pk, _, pk_stats, _ = cv2.connectedComponentsWithStats(empty_pocket, connectivity=4)
        for pid in range(1, n_pk):
            kx, ky, kw, kh, karea = [int(v) for v in pk_stats[pid]]
            if karea < 250 or kw < 20 or kh < 20:
                continue
            kx1, ky1 = max(0, px1 + kx), max(0, py1 + ky)
            kx2, ky2 = min(img_w, px1 + kx + kw), min(img_h, py1 + ky + kh)
            dists = {
                "top": ky / float(rh),
                "bottom": 1.0 - (ky + kh) / float(rh),
                "left": kx / float(rw),
                "right": 1.0 - (kx + kw) / float(rw),
            }
            closest_side = min(dists, key=dists.get)  # type: ignore[arg-type]
            strips.append((closest_side, kx1, ky1, kx2, ky2, closest_side in ("left", "right")))

    def _dist_to_plot(cx_p: float, cy_p: float) -> float:
        dx = max(px1 - cx_p, 0.0, cx_p - px2)
        dy = max(py1 - cy_p, 0.0, cy_p - py2)
        return float(np.hypot(dx, dy))

    for side_name, sx1, sy1, sx2, sy2, pref_v in strips:
        if sx2 - sx1 < 20 or sy2 - sy1 < 20:
            continue
        m_ink = img_ink[sy1:sy2, sx1:sx2].copy()
        if int((m_ink > 0).sum()) < 30:
            continue

        dil = cv2.dilate(m_ink, np.ones((15, 15), np.uint8))
        n_cc, _, cstats, _ = cv2.connectedComponentsWithStats((dil > 0).astype(np.uint8), connectivity=8)
        clusters: list[tuple[float, int, int, int, int]] = []
        sw, sh = sx2 - sx1, sy2 - sy1
        for cid in range(1, n_cc):
            cx_l, cy_l, cw_l, ch_l, carea = [int(v) for v in cstats[cid]]
            if carea < 70:
                continue
            # Skip only thin full-span notebook ruled lines, never compact cutout labels
            if min(cw_l, ch_l) <= 18 and max(cw_l, ch_l) > 0.88 * max(sw, sh):
                continue
            gx1 = max(0, sx1 + cx_l - 10)
            gy1 = max(0, sy1 + cy_l - 10)
            gx2 = min(img_w, sx1 + cx_l + cw_l + 10)
            gy2 = min(img_h, sy1 + cy_l + ch_l + 10)
            dist = _dist_to_plot((gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5)
            clusters.append((dist, gx1, gy1, gx2, gy2))

        clusters.sort(key=lambda c: c[0])
        for _d, gx1, gy1, gx2, gy2 in clusters[:2]:
            cw_c, ch_c = gx2 - gx1, gy2 - gy1
            is_vert = pref_v or (ch_c > cw_c * 1.25)
            strict_orient = (max(cw_c, ch_c) > 1.35 * min(cw_c, ch_c)) and not need_dim
            d_cand, s_cand = ocr.scan_crop_for_plot_dim_and_side(
                img_bgr[gy1:gy2, gx1:gx2],
                prefer_vertical=is_vert,
                only_preferred_orientations=strict_orient,
            )
            if need_dim and found_dim is None and d_cand is not None:
                found_dim = d_cand
            if need_front and found_front_edge is None and s_cand == "FRONT":
                found_front_edge = side_name
            if (not need_dim or found_dim is not None) and (not need_front or found_front_edge is not None):
                return found_dim, found_front_edge

    # Full-cutout fallback pass for upside-down/multi-token dimensions inside exclusion cutouts
    if need_dim and found_dim is None:
        for er in rect.exclusion_rects_norm:
            ex1 = max(0, px1 + int(round(er.x1 * rw)))
            ey1 = max(0, py1 + int(round(er.y1 * rh)))
            ex2 = min(img_w, px1 + int(round(er.x2 * rw)))
            ey2 = min(img_h, py1 + int(round(er.y2 * rh)))
            if ex2 - ex1 >= 24 and ey2 - ey1 >= 24:
                d_cand, _ = ocr.scan_crop_for_plot_dim_and_side(
                    img_bgr[ey1:ey2, ex1:ex2],
                    prefer_vertical=False,
                    only_preferred_orientations=False,
                )
                if d_cand is not None:
                    found_dim = d_cand
                    break

    return found_dim, found_front_edge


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
    raw_ink = normalize_paper_and_ink_mask(raw_bgr, suppress_bleed=sk_cfg.bleed_suppress_enabled)
    rect = detect_outer_plot_and_rectify(
        raw_bgr,
        raw_ink,
        pad_ratio=sk_cfg.margin_pad_ratio,
        max_angle_snap_deg=sk_cfg.orthogonal_angle_snap_deg,
        convexity_step_threshold=sk_cfg.convexity_step_threshold,
        taper_convergence_deg=sk_cfg.taper_convergence_deg,
        single_wall_slant_deg=sk_cfg.single_wall_slant_deg,
        min_cutout_area_ratio=sk_cfg.min_cutout_area_ratio,
        suppress_bleed=sk_cfg.bleed_suppress_enabled,
    )

    ocr = SketchOCR(catalog=active_catalog)
    tokens = ocr.recognize_image(rect.warped_bgr)

    px1, py1, px2, py2 = rect.plot_x1, rect.plot_y1, rect.plot_x2, rect.plot_y2
    rw, rh = max(1, px2 - px1), max(1, py2 - py1)
    tol = 8.0

    outside_tokens: list[OCRToken] = []
    inside_room_tokens: list[tuple[OCRToken, RoomType, str, float, int | None, int | None]] = []
    inside_raw_tokens: list[OCRToken] = []
    warnings: list[str] = list(ocr.diagnostics.get("warnings", []))

    detected_plot_text: str | None = None
    manual_front = front_edge_override in ("top", "bottom", "left", "right")
    detected_front_edge: Literal["top", "bottom", "left", "right"] = (
        front_edge_override if manual_front else "bottom"  # type: ignore[assignment]
    )
    found_front_label = manual_front
    front_edge_source: Literal["ocr_label", "inferred", "manual"] = "manual" if manual_front else "inferred"

    for tok in tokens:
        in_bbox = (px1 - tol) <= tok.cx <= (px2 + tol) and (py1 - tol) <= tok.cy <= (py2 + tol)
        in_plot = in_bbox
        if in_bbox and rect.plot_mask is not None:
            lx = int(np.clip(round(tok.cx - px1), 0, rw - 1))
            ly = int(np.clip(round(tok.cy - py1), 0, rh - 1))
            in_plot = bool(rect.plot_mask[ly, lx] > 0)

        if not in_plot:
            outside_tokens.append(tok)
            if detected_plot_text is None:
                dim_cand = parse_plot_dim_token(tok.raw_text)
                if dim_cand:
                    detected_plot_text = dim_cand
            side = parse_side_token(tok.raw_text)
            if side == "FRONT" and tok.confidence >= 0.65 and not found_front_label:
                found_front_label = True
                front_edge_source = "ocr_label"
                dists = {
                    "top": abs(tok.cy - py1),
                    "bottom": abs(tok.cy - py2),
                    "left": abs(tok.cx - px1),
                    "right": abs(tok.cx - px2),
                }
                detected_front_edge = min(dists, key=dists.get)  # type: ignore[arg-type]
            continue

        # Inside actual plot polygon: check plot dim, side token, or room label
        dim_cand = parse_plot_dim_token(tok.raw_text)
        if dim_cand and detected_plot_text is None:
            detected_plot_text = dim_cand
            continue
        if parse_side_token(tok.raw_text) is not None:
            continue

        # Only accept strong dark-ink alphabetic tokens as watershed room seeds (reject pale bleed-through)
        txt_s = tok.raw_text.strip()
        n_alpha = sum(1 for c in txt_s if c.isalpha())
        n_digit = sum(1 for c in txt_s if c.isdigit())
        tx1_i = max(0, int(tok.x1))
        ty1_i = max(0, int(tok.y1))
        tx2_i = min(rect.warped_ink.shape[1], int(tok.x2))
        ty2_i = min(rect.warped_ink.shape[0], int(tok.y2))
        box_ink = rect.warped_ink[ty1_i:ty2_i, tx1_i:tx2_i]
        ink_ratio = float((box_ink > 0).sum()) / float(max(1, box_ink.size))

        room_cls = classify_room_token(tok.raw_text, active_catalog)
        if room_cls is not None:
            rtype, label, fuzzy_score, tw, tl = room_cls
            eff_conf = round(min(1.0, (tok.confidence * 0.6 + (fuzzy_score / 100.0) * 0.4)), 3)
            inside_room_tokens.append((tok, rtype, label, eff_conf, tw, tl))
            inside_raw_tokens.append(tok)
        elif tok.confidence >= 0.60 and n_alpha >= 3 and n_digit == 0 and ink_ratio >= 0.03:
            inside_raw_tokens.append(tok)

    # Fast-path: re-probe digit/x outside_tokens (e.g. rotated '40x30', '60x40') before scanning all margins
    if detected_plot_text is None and not plot_override:
        detected_plot_text = merge_split_plot_dim_tokens(outside_tokens)
    if detected_plot_text is None and not plot_override:
        img_h_w, img_w_w = rect.warped_bgr.shape[:2]
        for tok in outside_tokens:
            if any(c.isdigit() or c in "xX×" for c in tok.raw_text):
                tx1_p = max(0, int(tok.x1) - 16)
                ty1_p = max(0, int(tok.y1) - 16)
                tx2_p = min(img_w_w, int(tok.x2) + 16)
                ty2_p = min(img_h_w, int(tok.y2) + 16)
                d_tok, s_tok = ocr.scan_crop_for_plot_dim_and_side(
                    rect.warped_bgr[ty1_p:ty2_p, tx1_p:tx2_p],
                    prefer_vertical=(ty2_p - ty1_p) > (tx2_p - tx1_p) * 1.15,
                )
                if d_tok is not None:
                    detected_plot_text = d_tok
                    break
    if (detected_plot_text is None and not plot_override) or (not found_front_label):
        m_dim, m_front = _scan_exterior_margins_for_dim_and_front(
            ocr,
            rect,
            need_dim=(detected_plot_text is None and not plot_override),
            need_front=(not found_front_label),
        )
        if detected_plot_text is None and m_dim is not None:
            detected_plot_text = m_dim
        if not found_front_label and m_front is not None:
            found_front_label = True
            front_edge_source = "ocr_label"
            detected_front_edge = m_front

    # Erase text safely and segment closed rooms in native orientation
    cleaned_ink = _erase_text_preserve_walls(rect.warped_ink, tokens)
    raw_region_map, region_to_tokens = _segment_rooms_from_walls(
        cleaned_ink,
        rect,
        inside_room_tokens,
        min_area_ratio=sk_cfg.min_room_area_ratio,
        seed_tokens=inside_raw_tokens,
    )

    # Preserve native sketch orientation across all 3 views (NO rotation)
    work_map = raw_region_map.copy()
    work_bgr = rect.warped_bgr[py1:py2, px1:px2]
    cleaned_ink_roi = cleaned_ink[py1:py2, px1:px2]
    work_h, work_w = work_map.shape[:2]

    # Stage 1 & 2 Cleanup BEFORE OCR Rescue: strip open-edge pockets, exterior plot_dim zones, & thin border slivers
    removed_open_pocket = False
    eff_plot_area = float(max(1, int((rect.plot_mask > 0).sum()))) if rect.plot_mask is not None else float(max(1, work_w * work_h))
    unique_rids = [int(v) for v in np.unique(work_map) if v > 0]
    for reg_id in unique_rids:
        mask = work_map == reg_id
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        x1_px, x2_px = int(xs.min()), int(xs.max()) + 1
        y1_px, y2_px = int(ys.min()), int(ys.max()) + 1
        nx1 = float(x1_px) / work_w
        ny1 = float(y1_px) / work_h
        nx2 = float(x2_px) / work_w
        ny2 = float(y2_px) / work_h
        area_px = len(xs)
        area_frac = float(area_px) / eff_plot_area
        bbox_w_px = max(1, x2_px - x1_px)
        bbox_h_px = max(1, y2_px - y1_px)
        area_ratio = float(area_px) / float(bbox_w_px * bbox_h_px)
        eff_thick_x = (float(area_px) / float(bbox_h_px)) / float(max(1, work_w))
        eff_thick_y = (float(area_px) / float(bbox_w_px)) / float(max(1, work_h))
        min_eff_thick = min(eff_thick_x, eff_thick_y)

        touches_outer = nx1 <= 0.03 or nx2 >= 0.97 or ny1 <= 0.03 or ny2 >= 0.97
        tidxs = region_to_tokens.get(reg_id, [])

        # Strip thin boundary skew wedges / double-pen wall gaps BEFORE OCR rescue
        if touches_outer and (min_eff_thick < 0.064 or (area_frac < 0.038 and not tidxs) or (area_ratio < 0.44 and area_frac < 0.065)):
            work_map[mask] = 0
            continue

        # Open-edge pocket & trapped exterior annotation guard on outer cells lacking pass-1 room words
        if touches_outer and not tidxs:
            exposed_edges: list[Literal["left", "right", "top", "bottom"]] = []
            if nx1 <= 0.03:
                exposed_edges.append("left")
            if nx2 >= 0.97:
                exposed_edges.append("right")
            if ny1 <= 0.03:
                exposed_edges.append("top")
            if ny2 >= 0.97:
                exposed_edges.append("bottom")

            has_open_edge = False
            open_side_name: Literal["left", "right", "top", "bottom"] | None = None
            for ed_name in exposed_edges:
                edge_ink = _mask_outer_edge_wall_ink_ratio(cleaned_ink_roi, mask, ed_name)
                if edge_ink < 0.25:
                    has_open_edge = True
                    open_side_name = ed_name
                    break

            sub_bgr = work_bgr[y1_px:y2_px, x1_px:x2_px]
            sub_mask = mask[y1_px:y2_px, x1_px:x2_px]
            # Only probe interior if the room either lacks an outer wall OR might be trapped exterior text
            if has_open_edge:
                rescued_room = ocr.recognize_room_crop(sub_bgr, room_mask=sub_mask)
                if rescued_room is None:
                    ext_dim, ext_side = ocr.scan_crop_for_plot_dim_and_side(
                        sub_bgr,
                        prefer_vertical=(y2_px - y1_px) > (x2_px - x1_px) * 1.15,
                    )
                    if detected_plot_text is None and ext_dim is not None:
                        detected_plot_text = ext_dim
                    if not found_front_label and ext_side == "FRONT" and open_side_name is not None:
                        found_front_label = True
                        front_edge_source = "ocr_label"
                        detected_front_edge = open_side_name
                    work_map[mask] = 0
                    if rect.plot_mask is not None:
                        rect.plot_mask[mask] = 0
                        removed_open_pocket = True
                    continue

    if removed_open_pocket and rect.plot_mask is not None and not rect.has_slanted_edge:
        new_poly, new_ex = _extract_orthogonal_cutouts_and_polygon(
            rect.plot_mask,
            min_cutout_area_ratio=sk_cfg.min_cutout_area_ratio,
        )
        if new_ex:
            rect.plot_polygon_norm = new_poly
            rect.exclusion_rects_norm = new_ex
        eff_plot_area = float(max(1, int((rect.plot_mask > 0).sum())))

    plot_text_estimated = False
    if plot_override:
        final_plot_text = plot_override.strip()
    elif detected_plot_text:
        final_plot_text = detected_plot_text
    else:
        est_w = 30
        est_l = max(20, int(round((est_w * (rh / float(rw))) / 5.0) * 5))
        final_plot_text = f"{est_w}x{est_l}"
        plot_text_estimated = True
        warnings.append(
            f"Could not detect plot dimensions on sketch; estimated '{final_plot_text}' from aspect ratio."
        )

    # Stage 3: Classify ALL surviving rooms (with masked, tight-ink 4-rotation OCR) BEFORE front-edge inference
    raw_entries: list[tuple[int, RoomType, str, str, str, float, int | None, int | None, float, float, float, float, list[SketchNormRect]]] = []
    surviving_rids = [int(v) for v in np.unique(work_map) if v > 0]

    for reg_id in surviving_rids:
        mask = work_map == reg_id
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        x1_px, x2_px = int(xs.min()), int(xs.max()) + 1
        y1_px, y2_px = int(ys.min()), int(ys.max()) + 1
        nx1 = round(float(x1_px) / work_w, 4)
        ny1 = round(float(y1_px) / work_h, 4)
        nx2 = round(float(x2_px) / work_w, 4)
        ny2 = round(float(y2_px) / work_h, 4)

        bbox_area = max(1, (x2_px - x1_px) * (y2_px - y1_px))
        area_ratio = float(len(xs)) / float(bbox_area)
        area_frac = float(len(xs)) / eff_plot_area
        norm_rects = (
            _decompose_l_shape_norm(mask, work_w, work_h)
            if area_ratio < sk_cfg.l_shape_area_ratio_threshold
            else [SketchNormRect(x1=nx1, y1=ny1, x2=nx2, y2=ny2)]
        )

        tidxs = region_to_tokens.get(reg_id, [])
        if tidxs:
            best_tidx = max(tidxs, key=lambda idx: inside_room_tokens[idx][3])
            tok, rtype, label, conf, tw, tl = inside_room_tokens[best_tidx]
            ocr_txt = tok.raw_text
            ocr_eng = tok.engine
        else:
            if area_frac < 0.03:
                continue
            room_crop = work_bgr[y1_px:y2_px, x1_px:x2_px]
            room_submask = mask[y1_px:y2_px, x1_px:x2_px]
            rescued = ocr.recognize_room_crop(room_crop, room_mask=room_submask)
            if rescued is not None:
                ocr_txt, rtype, label, conf, tw, tl = rescued
                ocr_eng = "paddle"
            else:
                if area_frac < 0.045 or area_ratio < 0.48 or min(nx2 - nx1, ny2 - ny1) < 0.09:
                    continue
                rtype = RoomType.LOBBY
                label = "UNLABELED (CHECK)"
                conf = 0.25
                tw = tl = None
                ocr_txt = ""
                ocr_eng = "fallback"
                warnings.append(
                    f"Detected an unlabeled room region at ({nx1:.2f}, {ny1:.2f}); defaulted to 'LOBBY' — review before export."
                )

        raw_entries.append((reg_id, rtype, label, ocr_txt, ocr_eng, conf, tw, tl, nx1, ny1, nx2, ny2, norm_rects))

    # Stage 4: Resolve front_edge LAST so 90°/180° rescued Porch/entrance rooms anchor perimeter scoring
    if not found_front_label:
        front_boxes = [
            (e[1], e[8], e[9], e[10], e[11], e[4] == "fallback")
            for e in raw_entries
        ]
        detected_front_edge = _infer_front_edge_universally(
            front_boxes,
            cleaned_ink,
            rect,
            active_catalog,
        )

    gate_pos = _detect_front_gate_hint(cleaned_ink, rect, detected_front_edge)

    # Sort rooms top-to-bottom, left-to-right for deterministic room IDs
    raw_entries.sort(key=lambda e: (round(e[9], 2), round(e[8], 2)))
    type_counts: dict[str, int] = {}
    for entry in raw_entries:
        tval = entry[1].value
        type_counts[tval] = type_counts.get(tval, 0) + 1

    seen_type: dict[str, int] = {}
    hints: list[SketchRoomHint] = []
    reg_to_room_id: dict[int, str] = {}
    edge_to_side = {
        plot_side_to_canvas_edge(s, detected_front_edge): s
        for s in (PlotSide.FRONT, PlotSide.REAR, PlotSide.LEFT, PlotSide.RIGHT)
    }

    for h_idx, (reg_id, rtype, label, ocr_txt, ocr_eng, conf, tw, tl, nx1, ny1, nx2, ny2, norm_rects) in enumerate(raw_entries):
        tval = rtype.value
        seen_type[tval] = seen_type.get(tval, 0) + 1
        rid = tval if type_counts[tval] == 1 else f"{tval}_{seen_type[tval]}"
        reg_to_room_id[reg_id] = rid

        touches_sides: list[PlotSide] = []
        if nx1 <= 0.05:
            touches_sides.append(edge_to_side["left"])
        if nx2 >= 0.95:
            touches_sides.append(edge_to_side["right"])
        if ny1 <= 0.05:
            touches_sides.append(edge_to_side["top"])
        if ny2 >= 0.95:
            touches_sides.append(edge_to_side["bottom"])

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
                overlay_index=h_idx + 1,
                touches_sides=touches_sides,
            )
        )

    spatial_orders = compute_spatial_orders(hints)
    touching_pairs: list[SketchTouchingPair] = []

    dilate_px = max(10, int(round(min(work_w, work_h) * 0.018)))
    dilate_kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
    dilated_masks: dict[str, np.ndarray] = {}
    for reg_id, rid in reg_to_room_id.items():
        m_u8 = ((work_map == reg_id).astype(np.uint8)) * 255
        dilated_masks[rid] = cv2.dilate(m_u8, dilate_kernel) > 0

    for i in range(len(hints)):
        for j in range(i + 1, len(hints)):
            ha, hb = hints[i], hints[j]
            inter = dilated_masks[ha.id] & dilated_masks[hb.id]
            if int(inter.sum()) > 0:
                ys_i, xs_i = np.where(inter)
                span_x = float(xs_i.max() - xs_i.min()) / work_w
                span_y = float(ys_i.max() - ys_i.min()) / work_h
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
        work_map,
        hints,
        final_plot_text,
        detected_front_edge,
    )

    if rect.exclusion_rects_norm:
        shape_kind: Literal["rectangle", "orthogonal_polygon", "non_orthogonal"] = "orthogonal_polygon"
    elif rect.has_slanted_edge:
        shape_kind = "non_orthogonal"
    else:
        shape_kind = "rectangle"
    draft = SketchDraft(
        plot_text=final_plot_text,
        plot_text_estimated=plot_text_estimated,
        open_sides=open_sides,
        front_edge_detected=detected_front_edge,
        front_edge=detected_front_edge,
        front_edge_source=front_edge_source,
        plot_shape_kind=shape_kind,
        plot_polygon_norm=rect.plot_polygon_norm,
        exclusion_rects_norm=list(rect.exclusion_rects_norm),
        gate_hint_x=gate_pos if detected_front_edge in ("top", "bottom") else None,
        gate_hint_pos=gate_pos,
        rooms=hints,
        spatial_orders=spatial_orders,
        touching_pairs=touching_pairs,
        warnings=warnings,
        diagnostics=ocr.diagnostics,
    )
    return draft, overlay_png
