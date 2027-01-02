"""CAD polygon geometry builder, symbol generators, SVG/DXF renderers, and export pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cairosvg
import drawsvg as draw
import ezdxf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient as _orient_poly
from shapely.ops import unary_union
try:
    from shapely import polylabel as _shapely_polylabel
except ImportError:
    _shapely_polylabel = None

from src.core.models import (
    DoorOpening,
    GeometryModel,
    PlotSide,
    PlotSpec,
    RelationshipType,
    RoomRect,
    RoomType,
    SketchPlotSpec,
    SolvedLayout,
    SolvedRoom,
    StaircaseSpec,
    StyleConfig,
    ValidationGateError,
    WallKind,
    WallSegment,
    WindowOpening,
    UNITS_PER_INCH,
    format_imperial,
    units_to_inches,
    units_to_sqft,
    validate_geometry_gate,
    validate_layout_gate,
)
from src.core.rules import ArchitecturalRulesEngine, plot_side_to_canvas_edge
from src.core.solver import LayoutSolver, SketchRectifierSolver, TopologyBuilder, TopologyPlan


def _iter_plot_edges_u(plot_polygon: list[tuple[int, int]] | None):
    """Yield (p1, p2, ux, uy, nx, ny, seg_len, is_angled) in units with outward normal."""
    if not plot_polygon or len(plot_polygon) < 3:
        return
    poly = _orient_poly(Polygon(plot_polygon), 1.0)
    if not poly.is_valid or poly.is_empty:
        return
    coords = list(poly.exterior.coords)
    for idx in range(len(coords) - 1):
        x1, y1 = float(coords[idx][0]), float(coords[idx][1])
        x2, y2 = float(coords[idx + 1][0]), float(coords[idx + 1][1])
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len < 1.0:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        nx, ny = -uy, ux
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if poly.contains(Point(mx + nx * 0.5, my + ny * 0.5)):
            nx, ny = -nx, -ny
        is_angled = abs(dx) > 1.0 and abs(dy) > 1.0
        yield (x1, y1), (x2, y2), ux, uy, nx, ny, seg_len, is_angled


def _upright_angle_deg(ux: float, uy: float) -> float:
    """Return text rotation angle in degrees kept strictly upright in (-90, 90]."""
    deg = math.degrees(math.atan2(uy, ux))
    while deg <= -90.0:
        deg += 180.0
    while deg > 90.0:
        deg -= 180.0
    return deg


def _room_span_on_edge_u(
    room_poly,
    p1: tuple[float, float],
    p2: tuple[float, float],
    ext_t: float,
) -> tuple[float, float] | None:
    """Project `room_poly` near boundary line `p1->p2` onto [0, seg_len] if adjacent."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    seg_len = math.hypot(dx, dy)
    if seg_len < 1.0:
        return None
    ux, uy = dx / seg_len, dy / seg_len
    band = LineString([p1, p2]).buffer(ext_t + 3.0, cap_style=2)
    touch = room_poly.intersection(band)
    if touch.is_empty or touch.area < 1.0:
        return None
    geoms = list(touch.geoms) if hasattr(touch, "geoms") else [touch]
    ts: list[float] = []
    for g in geoms:
        if g.is_empty or not hasattr(g, "exterior"):
            continue
        for vx, vy in g.exterior.coords:
            t = (vx - p1[0]) * ux + (vy - p1[1]) * uy
            ts.append(max(0.0, min(seg_len, t)))
    if len(ts) < 2:
        return None
    s, e = min(ts), max(ts)
    return (s, e) if e - s > 2.0 else None


def _front_gate_room_anchor_and_span(
    room: SolvedRoom,
    layout: SolvedLayout,
) -> tuple[int, int, int, int | None, bool] | None:
    """Return (span_s, span_e, wall_outer_anchor_u, cavity_depth_u, is_outer_flush) along front_edge."""
    ext_t = layout.external_wall_thickness
    fe = layout.front_edge
    plot_w = layout.plot_width
    plot_l = layout.plot_length
    best: tuple[int, int, int, int | None, bool] | None = None

    def _consider(span: tuple[int, int], anchor_u: int, cav_u: int | None, is_flush: bool) -> None:
        nonlocal best
        if span[1] <= span[0]:
            return
        if best is None:
            best = (span[0], span[1], anchor_u, cav_u, is_flush)
            return
        # Prefer flush outer front edge over recessed, else wider front span
        if (is_flush and not best[4]) or (is_flush == best[4] and (span[1] - span[0]) > (best[1] - best[0])):
            best = (span[0], span[1], anchor_u, cav_u, is_flush)

    for rc in room.all_rects:
        if fe == "bottom" and rc.y2 >= plot_l - ext_t:
            _consider((rc.x, rc.x2), plot_l, None, True)
        elif fe == "top" and rc.y <= ext_t:
            _consider((rc.x, rc.x2), 0, None, True)
        elif fe == "left" and rc.x <= ext_t:
            _consider((rc.y, rc.y2), 0, None, True)
        elif fe == "right" and rc.x2 >= plot_w - ext_t:
            _consider((rc.y, rc.y2), plot_w, None, True)

        # Also detect rooms flush against an open-front orthogonal exclusion_rect setback
        for ex1, ey1, ex2, ey2 in (layout.exclusion_rects or ()):
            if fe == "left" and ex1 <= ext_t and abs(rc.x - (ex2 + ext_t)) <= ext_t:
                lo, hi = max(rc.y, ey1), min(rc.y2, ey2)
                if hi > lo:
                    _consider((lo, hi), ex2, max(0, ex2 - ex1), False)
            elif fe == "right" and ex2 >= plot_w - ext_t and abs(rc.x2 - (ex1 - ext_t)) <= ext_t:
                lo, hi = max(rc.y, ey1), min(rc.y2, ey2)
                if hi > lo:
                    _consider((lo, hi), ex1, max(0, ex2 - ex1), False)
            elif fe == "top" and ey1 <= ext_t and abs(rc.y - (ey2 + ext_t)) <= ext_t:
                lo, hi = max(rc.x, ex1), min(rc.x2, ex2)
                if hi > lo:
                    _consider((lo, hi), ey2, max(0, ey2 - ey1), False)
            elif fe == "bottom" and ey2 >= plot_l - ext_t and abs(rc.y2 - (ey1 - ext_t)) <= ext_t:
                lo, hi = max(rc.x, ex1), min(rc.x2, ex2)
                if hi > lo:
                    _consider((lo, hi), ey1, max(0, ey2 - ey1), False)

    return best


def _front_gate_room_span(
    room: SolvedRoom,
    layout: SolvedLayout,
) -> tuple[int, int] | None:
    """Return widening [start, end] units of `room` along `layout.front_edge`, or None."""
    res = _front_gate_room_anchor_and_span(room, layout)
    return (res[0], res[1]) if res is not None else None


def select_main_gate_placement_units(
    layout: SolvedLayout,
    st: StyleConfig,
) -> tuple[SolvedRoom, int, int, int, int, int, int | None] | None:
    """Resolve front Main Gate host room, span, wall anchor, and recessed cavity depth in units."""
    if not st.show_main_gate or not layout.rooms:
        return None
    if layout.open_sides and PlotSide.FRONT not in set(layout.open_sides):
        return None

    info_by_room: dict[str, tuple[int, int, int, int | None, bool]] = {}
    front_rooms: list[SolvedRoom] = []
    for r in layout.rooms:
        sp = _front_gate_room_anchor_and_span(r, layout)
        if sp is not None:
            info_by_room[r.id] = sp
            front_rooms.append(r)
    if not front_rooms:
        return None

    gate_room: SolvedRoom | None = None
    for rtype in st.main_gate_room_priority:
        cand = [r for r in front_rooms if r.type == rtype]
        if cand:
            gate_room = max(
                cand,
                key=lambda r: (1 if info_by_room[r.id][4] else 0, info_by_room[r.id][1] - info_by_room[r.id][0]),
            )
            break
    if gate_room is None:
        return None

    span_s, span_e, anchor_u, cavity_u, _ = info_by_room[gate_room.id]
    room_span_u = span_e - span_s
    pillar_u = min(
        int(round(st.main_gate_pillar_inches * UNITS_PER_INCH)),
        max(3 * UNITS_PER_INCH, int(round(room_span_u * 0.08))),
    )
    inner_u = max(12 * UNITS_PER_INCH, room_span_u - 2 * pillar_u)
    max_w_u = int(round(st.main_gate_max_width_inches * UNITS_PER_INCH))
    min_w_u = int(round(st.main_gate_min_width_inches * UNITS_PER_INCH))
    gate_w_u = min(max_w_u, max(min(inner_u, min_w_u), inner_u))

    axis_len = layout.plot_width if layout.front_edge in ("top", "bottom") else layout.plot_length
    gate_hint_pos = layout.metadata.get("gate_hint_x") if isinstance(layout.metadata, dict) else None
    if isinstance(gate_hint_pos, (int, float)) and 0.0 <= float(gate_hint_pos) <= 1.0:
        hint_u = int(round(float(gate_hint_pos) * axis_len))
        min_mid = span_s + pillar_u + gate_w_u // 2
        max_mid = span_e - pillar_u - gate_w_u // 2
        mid_u = max(min_mid, min(max_mid, hint_u)) if min_mid <= max_mid else (span_s + span_e) // 2
    else:
        mid_u = (span_s + span_e) // 2
    gs_u = mid_u - gate_w_u // 2
    ge_u = gs_u + gate_w_u
    return gate_room, gs_u, ge_u, gate_w_u, pillar_u, anchor_u, cavity_u


def select_main_gate_span_units(
    layout: SolvedLayout,
    st: StyleConfig,
) -> tuple[SolvedRoom, int, int, int, int] | None:
    """Resolve front Main Gate host room and (gs_u, ge_u, gate_w_u, pillar_u) along front_edge."""
    res = select_main_gate_placement_units(layout, st)
    if res is None:
        return None
    gate_room, gs_u, ge_u, gate_w_u, pillar_u, _, _ = res
    return gate_room, gs_u, ge_u, gate_w_u, pillar_u


# ==============================================================================
# GEOMETRY BUILDER
# ==============================================================================

@dataclass
class PolygonWithHoles:
    exterior: list[tuple[float, float]]
    interiors: list[list[tuple[float, float]]]


@dataclass
class GeometryArtifacts:
    """GeometryModel plus derived Shapely polygons (in inches) for CAD rendering."""

    model: GeometryModel
    wall_solid_polygons: list[PolygonWithHoles]
    room_polygons: dict[str, list[tuple[float, float]]]


@dataclass(frozen=True)
class _BoundarySeg:
    """Single oriented boundary segment of a room polygon in half-inch units."""

    side: str  # "left", "right", "top", "bottom"
    fixed: int
    start: int
    end: int

    @property
    def orientation(self) -> str:
        return "vertical" if self.side in {"left", "right"} else "horizontal"


def select_vector_main_gate(
    layout: SolvedLayout,
    st: StyleConfig,
) -> dict | None:
    """Resolve Main Gate endpoints & outward normal on slanted/non-orthogonal front walls."""
    if not st.show_main_gate or not layout.rooms:
        return None
    if layout.open_sides and PlotSide.FRONT not in set(layout.open_sides):
        return None
    if layout.plot_shape_kind != "non_orthogonal" or not layout.plot_polygon or len(layout.plot_polygon) < 3:
        return None

    fe = layout.front_edge
    ext_t = layout.external_wall_thickness
    front_edges = []
    for p1, p2, ux, uy, nx, ny, seg_len, is_angled in _iter_plot_edges_u(layout.plot_polygon):
        matches_fe = (
            (fe == "top" and ny < -0.35)
            or (fe == "bottom" and ny > 0.35)
            or (fe == "left" and nx < -0.35)
            or (fe == "right" and nx > 0.35)
        )
        if matches_fe:
            front_edges.append((p1, p2, ux, uy, nx, ny, seg_len, is_angled))
    if not front_edges:
        return None

    room_polys = {r.id: _room_union_polygon(r) for r in layout.rooms}
    matches: list[tuple[int, SolvedRoom, tuple, float, float]] = []
    for prio, rtype in enumerate(st.main_gate_room_priority):
        for r in layout.rooms:
            if r.type != rtype:
                continue
            rpoly = room_polys[r.id]
            for edge in front_edges:
                sp = _room_span_on_edge_u(rpoly, edge[0], edge[1], ext_t)
                if sp is not None and sp[1] - sp[0] > 12.0:
                    matches.append((prio, r, edge, sp[0], sp[1]))
    if not matches:
        return None

    matches.sort(key=lambda item: (item[0], -(item[4] - item[3])))
    _, gate_room, edge, span_s, span_e = matches[0]
    p1, p2, ux, uy, nx, ny, seg_len, is_angled = edge
    room_span_u = span_e - span_s
    pillar_u = min(
        float(st.main_gate_pillar_inches * UNITS_PER_INCH),
        max(3.0 * UNITS_PER_INCH, room_span_u * 0.08),
    )
    inner_u = max(12.0 * UNITS_PER_INCH, room_span_u - 2.0 * pillar_u)
    max_w_u = float(st.main_gate_max_width_inches * UNITS_PER_INCH)
    min_w_u = float(st.main_gate_min_width_inches * UNITS_PER_INCH)
    gate_w_u = min(max_w_u, max(min(inner_u, min_w_u), inner_u))
    if gate_w_u > room_span_u - 2.0:
        gate_w_u = max(12.0, room_span_u - 2.0 * pillar_u)

    axis_len = layout.plot_width if fe in ("top", "bottom") else layout.plot_length
    gate_hint_pos = layout.metadata.get("gate_hint_x") if isinstance(layout.metadata, dict) else None
    min_mid = span_s + pillar_u + gate_w_u * 0.5
    max_mid = span_e - pillar_u - gate_w_u * 0.5
    if isinstance(gate_hint_pos, (int, float)) and 0.0 <= float(gate_hint_pos) <= 1.0 and min_mid <= max_mid:
        hint_coord = float(gate_hint_pos) * axis_len
        if fe in ("top", "bottom"):
            hint_t = (hint_coord - p1[0]) / ux if abs(ux) > 0.1 else 0.5 * (span_s + span_e)
        else:
            hint_t = (hint_coord - p1[1]) / uy if abs(uy) > 0.1 else 0.5 * (span_s + span_e)
        mid_u = max(min_mid, min(max_mid, hint_t))
    else:
        mid_u = 0.5 * (span_s + span_e)

    gs_t = mid_u - 0.5 * gate_w_u
    ge_t = gs_t + gate_w_u
    # Ensure tangent goes left->right (top/bottom) or top->bottom (left/right) for clean upright text
    if (fe in ("top", "bottom") and ux < 0) or (fe in ("left", "right") and uy < 0):
        origin = (p1[0] + ux * ge_t, p1[1] + uy * ge_t)
        end_pt = (p1[0] + ux * gs_t, p1[1] + uy * gs_t)
        ux, uy = -ux, -uy
        raw_s = seg_len - ge_t
        raw_e = seg_len - gs_t
    else:
        origin = (p1[0] + ux * gs_t, p1[1] + uy * gs_t)
        end_pt = (p1[0] + ux * ge_t, p1[1] + uy * ge_t)
        raw_s, raw_e = gs_t, ge_t

    return {
        "room": gate_room,
        "edge_p1": p1,
        "edge_p2": p2,
        "origin": origin,
        "end_pt": end_pt,
        "u_vec": (ux, uy),
        "n_vec": (nx, ny),
        "gate_w_u": gate_w_u,
        "pillar_u": pillar_u,
        "edge_span_s": raw_s,
        "edge_span_e": raw_e,
        "is_angled": is_angled,
    }


def _room_union_polygon(room: SolvedRoom):
    """Return Shapely polygon of room's clipped polygon when present, else union of all rects."""
    if room.polygon and len(room.polygon) >= 3:
        poly = _orient_poly(Polygon(room.polygon), 1.0)
        if poly.is_valid and not poly.is_empty:
            return poly
    return unary_union([box(rc.x, rc.y, rc.x2, rc.y2) for rc in room.all_rects])


def _extract_room_boundary_segments(room: SolvedRoom, poly) -> list[_BoundarySeg]:
    """Extract merged orthogonal outer/hole boundary segments tagged by inward normal."""
    raw: list[_BoundarySeg] = []
    geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    for g in geoms:
        if g.is_empty:
            continue
        for ring in [g.exterior, *g.interiors]:
            coords = list(ring.coords)
            for idx in range(len(coords) - 1):
                dx = coords[idx + 1][0] - coords[idx][0]
                dy = coords[idx + 1][1] - coords[idx][1]
                x1, y1 = int(round(coords[idx][0])), int(round(coords[idx][1]))
                x2, y2 = int(round(coords[idx + 1][0])), int(round(coords[idx + 1][1]))
                if abs(dx) <= 0.6 and abs(dy) > 0.6 and y1 != y2:
                    s, e = min(y1, y2), max(y1, y2)
                    my = 0.5 * (s + e)
                    side = "left" if g.contains(Point(x1 + 0.5, my)) else "right"
                    raw.append(_BoundarySeg(side=side, fixed=x1, start=s, end=e))
                elif abs(dy) <= 0.6 and abs(dx) > 0.6 and x1 != x2:
                    s, e = min(x1, x2), max(x1, x2)
                    mx = 0.5 * (s + e)
                    side = "top" if g.contains(Point(mx, y1 + 0.5)) else "bottom"
                    raw.append(_BoundarySeg(side=side, fixed=y1, start=s, end=e))

    # Merge any contiguous collinear segments with the same side & fixed coordinate
    merged: list[_BoundarySeg] = []
    by_key: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for seg in raw:
        by_key.setdefault((seg.side, seg.fixed), []).append((seg.start, seg.end))
    for (side, fixed), spans in by_key.items():
        spans.sort()
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append(_BoundarySeg(side=side, fixed=fixed, start=cur_s, end=cur_e))
                cur_s, cur_e = s, e
        merged.append(_BoundarySeg(side=side, fixed=fixed, start=cur_s, end=cur_e))
    return merged


class GeometryBuilder:
    """Constructs unified walls (no duplicates), doors, and windows from SolvedLayout."""

    def __init__(self, rules_engine: ArchitecturalRulesEngine) -> None:
        self.rules_engine = rules_engine

    def build(self, layout: SolvedLayout) -> GeometryArtifacts:
        """Build walls, openings, and Shapely-validated wall polygons without mutating input."""
        layout_copy = layout.model_copy(deep=True)
        room_polys_units = {r.id: _room_union_polygon(r) for r in layout_copy.rooms}
        room_segs = {
            r.id: _extract_room_boundary_segments(r, room_polys_units[r.id])
            for r in layout_copy.rooms
        }

        walls = self._build_deduplicated_walls(layout_copy, room_polys_units, room_segs)
        doors, unplaced_doors = self._place_doors(layout_copy, walls, room_segs)
        windows, unplaced_windows = self._place_windows(layout_copy, walls, doors, room_segs, room_polys_units)

        room_map = {r.id: r for r in layout_copy.rooms}
        for r in layout_copy.rooms:
            r.wall_ids = []
            r.door_ids = []
            r.window_ids = []

        for w in walls:
            for rid in w.room_ids:
                if rid in room_map and w.id not in room_map[rid].wall_ids:
                    room_map[rid].wall_ids.append(w.id)
        for d in doors:
            for rid in d.connected_rooms:
                if rid in room_map and d.id not in room_map[rid].door_ids:
                    room_map[rid].door_ids.append(d.id)
        for win in windows:
            if win.room_id in room_map and win.id not in room_map[win.room_id].window_ids:
                room_map[win.room_id].window_ids.append(win.id)

        geom_model = GeometryModel(
            layout=layout_copy,
            walls=walls,
            doors=doors,
            windows=windows,
            plot_bounds=(0, 0, layout_copy.plot_width, layout_copy.plot_length),
            unplaced_door_connections=unplaced_doors,
            unplaced_required_windows=unplaced_windows,
        )

        wall_boxes = []
        for w in walls:
            if w.is_dashed or w.thickness <= 0:
                continue
            if w.orientation == "angled" and w.p1 is not None and w.p2 is not None:
                wall_boxes.append(
                    LineString(
                        [
                            (units_to_inches(w.p1[0]), units_to_inches(w.p1[1])),
                            (units_to_inches(w.p2[0]), units_to_inches(w.p2[1])),
                        ]
                    ).buffer(units_to_inches(w.thickness) / 2.0, cap_style=2, join_style=2)
                )
            else:
                wall_boxes.append(
                    box(
                        units_to_inches(w.x1),
                        units_to_inches(w.y1),
                        units_to_inches(w.x2),
                        units_to_inches(w.y2),
                    )
                )

        # Include exact mitered perimeter shell for slanted/non-orthogonal outer plots
        if (
            layout_copy.plot_shape_kind == "non_orthogonal"
            and layout_copy.plot_polygon
            and len(layout_copy.plot_polygon) >= 3
        ):
            ext_t_in = units_to_inches(layout_copy.external_wall_thickness)
            plot_poly_in = _orient_poly(
                Polygon([(units_to_inches(px), units_to_inches(py)) for px, py in layout_copy.plot_polygon]),
                1.0,
            )
            if plot_poly_in.is_valid and not plot_poly_in.is_empty:
                inner_in = plot_poly_in.buffer(-ext_t_in, join_style=2)
                if inner_in.is_empty:
                    inner_in = plot_poly_in.buffer(-max(0.5, ext_t_in * 0.5), join_style=2)
                if not inner_in.is_empty:
                    outer_shell = plot_poly_in.difference(inner_in)
                    if not outer_shell.is_empty:
                        wall_boxes.append(outer_shell)

        def _scale_poly_to_inches(upoly):
            geoms = list(upoly.geoms) if hasattr(upoly, "geoms") else [upoly]
            scaled = []
            for g in geoms:
                if g.is_empty or not hasattr(g, "exterior"):
                    continue
                ext_pts = [(units_to_inches(float(px)), units_to_inches(float(py))) for px, py in g.exterior.coords]
                holes = [
                    [(units_to_inches(float(hx)), units_to_inches(float(hy))) for hx, hy in ring.coords]
                    for ring in g.interiors
                ]
                sp = Polygon(ext_pts, holes)
                if sp.is_valid and not sp.is_empty:
                    scaled.append(sp)
            return scaled

        room_clear_cuts = []
        for r in layout_copy.rooms:
            if r.polygon and len(r.polygon) >= 3:
                room_clear_cuts.extend(_scale_poly_to_inches(room_polys_units[r.id]))
            else:
                for rc in r.all_rects:
                    room_clear_cuts.append(
                        box(
                            units_to_inches(rc.x),
                            units_to_inches(rc.y),
                            units_to_inches(rc.x2),
                            units_to_inches(rc.y2),
                        )
                    )

        carved_polys: list[PolygonWithHoles] = []
        if wall_boxes:
            merged_walls = unary_union(wall_boxes)
            wall_t_map = {w.id: w.thickness for w in walls}

            def _opening_cut_geom(op):
                if op.p1 is not None and op.p2 is not None:
                    cut_t = max(layout_copy.external_wall_thickness, wall_t_map.get(op.wall_id, layout_copy.external_wall_thickness))
                    return LineString(
                        [
                            (units_to_inches(op.p1[0]), units_to_inches(op.p1[1])),
                            (units_to_inches(op.p2[0]), units_to_inches(op.p2[1])),
                        ]
                    ).buffer(units_to_inches(cut_t) / 2.0 + 0.5, cap_style=2, join_style=2)
                return box(
                    units_to_inches(op.x1),
                    units_to_inches(op.y1),
                    units_to_inches(op.x2),
                    units_to_inches(op.y2),
                )

            opening_cuts = (
                [_opening_cut_geom(d) for d in doors]
                + [_opening_cut_geom(win) for win in windows]
                + room_clear_cuts
            )
            front_open_types = set(self.rules_engine.catalog.solver_config.front_open_room_types)
            vec_gate = select_vector_main_gate(layout_copy, self.rules_engine.catalog.style)
            if vec_gate is not None:
                if vec_gate["room"].type not in front_open_types:
                    ext_t_u = layout_copy.external_wall_thickness
                    nx, ny = vec_gate["n_vec"]
                    gp1 = vec_gate["origin"]
                    gp2 = vec_gate["end_pt"]
                    c1 = (units_to_inches(gp1[0] - nx * 0.5 * ext_t_u), units_to_inches(gp1[1] - ny * 0.5 * ext_t_u))
                    c2 = (units_to_inches(gp2[0] - nx * 0.5 * ext_t_u), units_to_inches(gp2[1] - ny * 0.5 * ext_t_u))
                    opening_cuts.append(
                        LineString([c1, c2]).buffer(units_to_inches(ext_t_u) / 2.0 + 0.75, cap_style=2, join_style=2)
                    )
            else:
                gate_info = select_main_gate_placement_units(layout_copy, self.rules_engine.catalog.style)
                if gate_info is not None:
                    gate_room, gx1_u, gx2_u, _, _, anchor_u, _ = gate_info
                    if gate_room.type not in front_open_types:
                        ext_t_u = layout_copy.external_wall_thickness
                        fe = layout_copy.front_edge
                        if fe == "bottom":
                            opening_cuts.append(box(units_to_inches(gx1_u), units_to_inches(anchor_u - ext_t_u), units_to_inches(gx2_u), units_to_inches(anchor_u)))
                        elif fe == "top":
                            opening_cuts.append(box(units_to_inches(gx1_u), units_to_inches(anchor_u), units_to_inches(gx2_u), units_to_inches(anchor_u + ext_t_u)))
                        elif fe == "left":
                            opening_cuts.append(box(units_to_inches(anchor_u), units_to_inches(gx1_u), units_to_inches(anchor_u + ext_t_u), units_to_inches(gx2_u)))
                        else:
                            opening_cuts.append(box(units_to_inches(anchor_u - ext_t_u), units_to_inches(gx1_u), units_to_inches(anchor_u), units_to_inches(gx2_u)))
            if opening_cuts:
                merged_walls = merged_walls.difference(unary_union(opening_cuts))

            geoms = (
                list(merged_walls.geoms)
                if hasattr(merged_walls, "geoms")
                else [merged_walls]
            )
            for g in geoms:
                if not g.is_empty and g.area > 1e-4:
                    carved_polys.append(
                        PolygonWithHoles(
                            exterior=[(float(x), float(y)) for x, y in g.exterior.coords],
                            interiors=[
                                [(float(x), float(y)) for x, y in ring.coords]
                                for ring in g.interiors
                            ],
                        )
                    )

        room_poly_coords: dict[str, list[tuple[float, float]]] = {}
        for r in layout_copy.rooms:
            upoly = room_polys_units[r.id]
            rep_poly = (
                max(upoly.geoms, key=lambda g: g.area)
                if hasattr(upoly, "geoms")
                else upoly
            )
            room_poly_coords[r.id] = [
                (units_to_inches(float(px)), units_to_inches(float(py)))
                for px, py in rep_poly.exterior.coords
            ]

        return GeometryArtifacts(
            model=geom_model,
            wall_solid_polygons=carved_polys,
            room_polygons=room_poly_coords,
        )

    def _build_deduplicated_walls(
        self,
        layout: SolvedLayout,
        room_polys_units: dict[str, object],
        room_segs: dict[str, list[_BoundarySeg]],
    ) -> list[WallSegment]:
        """Generate perimeter and shared partition walls across polygon rooms with zero duplicates."""
        ext_t = layout.external_wall_thickness
        int_t = layout.internal_wall_thickness
        plot_w = layout.plot_width
        plot_l = layout.plot_length
        scfg = self.rules_engine.catalog.solver_config
        threshold_t = max(1, self.rules_engine.catalog.open_threshold_thickness)
        threshold_half = threshold_t // 2
        front_open_types = set(scfg.front_open_room_types)
        open_stair_types = set(scfg.open_stair_threshold_types)
        room_map = {r.id: r for r in layout.rooms}
        stair_arch_pairs = {
            tuple(sorted((r.source, r.target)))
            for r in layout.relationships
            if r.relationship == RelationshipType.OPEN_ARCH_CONNECTION
        }
        stairs_with_arch = {
            rid
            for r in layout.relationships
            if r.relationship == RelationshipType.OPEN_ARCH_CONNECTION
            for rid in (r.source, r.target)
            if room_map.get(rid) and room_map[rid].type == RoomType.STAIRCASE
        }

        walls: list[WallSegment] = []
        seen_keys: set[tuple[str, int, int, int, int]] = set()
        wall_idx = 0

        def _add_wall(
            kind: WallKind,
            orientation: str,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            thickness: int,
            room_ids: list[str],
            exterior_side: PlotSide | None = None,
            is_dashed: bool = False,
            p1: tuple[float, float] | None = None,
            p2: tuple[float, float] | None = None,
            normal_vec: tuple[float, float] | None = None,
        ) -> None:
            nonlocal wall_idx
            if orientation == "angled" and p1 is not None and p2 is not None:
                wall_idx += 1
                walls.append(
                    WallSegment(
                        id=f"W_{wall_idx:03d}",
                        kind=kind,
                        orientation="angled",
                        x1=int(round(min(p1[0], p2[0]))),
                        y1=int(round(min(p1[1], p2[1]))),
                        x2=max(int(round(min(p1[0], p2[0]))) + 1, int(round(max(p1[0], p2[0])))),
                        y2=max(int(round(min(p1[1], p2[1]))) + 1, int(round(max(p1[1], p2[1])))),
                        p1=(round(p1[0], 3), round(p1[1], 3)),
                        p2=(round(p2[0], 3), round(p2[1], 3)),
                        normal_vec=(round(normal_vec[0], 5), round(normal_vec[1], 5)) if normal_vec else None,
                        thickness=thickness,
                        room_ids=room_ids,
                        exterior_side=exterior_side,
                        is_dashed=is_dashed,
                    )
                )
                return

            if not is_dashed:
                # Trim end-cap extensions cleanly so solid walls never protrude into another room's clear interior
                for room in layout.rooms:
                    if room.polygon and len(room.polygon) >= 3:
                        rpoly = room_polys_units[room.id]
                        if orientation == "horizontal":
                            if rpoly.intersects(box(x1 + 0.5, y1 + 0.5, x2 - 0.5, y2 - 0.5)):
                                minx, miny, maxx, maxy = rpoly.bounds
                                if miny <= y1 + 0.5 and maxy >= y2 - 0.5:
                                    if minx <= x1 < maxx and not rpoly.intersects(box(x1 + 0.5, y1 + 0.5, min(maxx, x2), y2 - 0.5)):
                                        pass
                                    elif rpoly.intersects(box(x1, y1 + 1.0, min(x1 + thickness, x2), y2 - 1.0)):
                                        ix1, _, ix2, _ = rpoly.intersection(box(x1, y1 + 1.0, x2, y2 - 1.0)).bounds
                                        if ix1 <= x1 + 0.5:
                                            x1 = int(round(ix2))
                                        elif ix2 >= x2 - 0.5:
                                            x2 = int(round(ix1))
                        elif orientation == "vertical":
                            if rpoly.intersects(box(x1 + 0.5, y1 + 0.5, x2 - 0.5, y2 - 0.5)):
                                ix1, iy1, ix2, iy2 = rpoly.intersection(box(x1 + 1.0, y1, x2 - 1.0, y2)).bounds
                                if iy1 <= y1 + 0.5 and iy2 < y2 - 0.5:
                                    y1 = int(round(iy2))
                                elif iy2 >= y2 - 0.5 and iy1 > y1 + 0.5:
                                    y2 = int(round(iy1))
                        continue
                    for rc in room.all_rects:
                        if orientation == "horizontal" and rc.y <= y1 and rc.y2 >= y2:
                            if rc.x < x2 and rc.x2 > x1:
                                if rc.x <= x1 < rc.x2:
                                    x1 = rc.x2
                                elif rc.x < x2 <= rc.x2:
                                    x2 = rc.x
                        elif orientation == "vertical" and rc.x <= x1 and rc.x2 >= x2:
                            if rc.y < y2 and rc.y2 > y1:
                                if rc.y <= y1 < rc.y2:
                                    y1 = rc.y2
                                elif rc.y < y2 <= rc.y2:
                                    y2 = rc.y
            if x2 <= x1 or y2 <= y1:
                return
            key = (orientation, x1, y1, x2, y2)
            if key in seen_keys:
                return
            seen_keys.add(key)
            wall_idx += 1
            walls.append(
                WallSegment(
                    id=f"W_{wall_idx:03d}",
                    kind=kind,
                    orientation=orientation,  # type: ignore[arg-type]
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    thickness=thickness,
                    room_ids=room_ids,
                    exterior_side=exterior_side,
                    is_dashed=is_dashed,
                )
            )

        def _is_open_stair_pair(a: SolvedRoom, b: SolvedRoom) -> bool:
            if a.type == RoomType.STAIRCASE:
                stair_r, other_r = a, b
            elif b.type == RoomType.STAIRCASE:
                stair_r, other_r = b, a
            else:
                return False
            if stair_r.id in stairs_with_arch:
                return tuple(sorted((a.id, b.id))) in stair_arch_pairs
            return other_r.type in open_stair_types

        def _add_shared_edges(a: SolvedRoom, b: SolvedRoom) -> None:
            segs_a = room_segs[a.id]
            segs_b = room_segs[b.id]
            open_stair = _is_open_stair_pair(a, b)

            # Vertical shared segments
            for left_segs, right_segs in ((segs_a, segs_b), (segs_b, segs_a)):
                for ls in left_segs:
                    if ls.side != "right":
                        continue
                    for rs in right_segs:
                        if rs.side != "left":
                            continue
                        if ls.fixed + int_t == rs.fixed or ls.fixed == rs.fixed:
                            oy1 = max(ls.start, rs.start)
                            oy2 = min(ls.end, rs.end)
                            if oy2 <= oy1:
                                continue
                            wx1, wx2 = ls.fixed, rs.fixed
                            if wx2 == wx1 or open_stair:
                                mid = (wx1 + wx2) // 2
                                tx1 = mid - threshold_half
                                tx2 = tx1 + threshold_t
                                _add_wall(
                                    WallKind.OPEN_THRESHOLD,
                                    "vertical",
                                    tx1,
                                    oy1,
                                    tx2,
                                    oy2,
                                    threshold_t,
                                    [a.id, b.id],
                                    is_dashed=True,
                                )
                            else:
                                _add_wall(
                                    WallKind.SHARED,
                                    "vertical",
                                    wx1,
                                    max(0, oy1 - int_t),
                                    wx2,
                                    min(plot_l, oy2 + int_t),
                                    wx2 - wx1,
                                    [a.id, b.id],
                                )

            # Horizontal shared segments
            for top_segs, bot_segs in ((segs_a, segs_b), (segs_b, segs_a)):
                for ts in top_segs:
                    if ts.side != "bottom":
                        continue
                    for bs in bot_segs:
                        if bs.side != "top":
                            continue
                        if ts.fixed + int_t == bs.fixed or ts.fixed == bs.fixed:
                            ox1 = max(ts.start, bs.start)
                            ox2 = min(ts.end, bs.end)
                            if ox2 <= ox1:
                                continue
                            wy1, wy2 = ts.fixed, bs.fixed
                            if wy2 == wy1 or open_stair:
                                mid = (wy1 + wy2) // 2
                                ty1 = mid - threshold_half
                                ty2 = ty1 + threshold_t
                                _add_wall(
                                    WallKind.OPEN_THRESHOLD,
                                    "horizontal",
                                    ox1,
                                    ty1,
                                    ox2,
                                    ty2,
                                    threshold_t,
                                    [a.id, b.id],
                                    is_dashed=True,
                                )
                            else:
                                _add_wall(
                                    WallKind.SHARED,
                                    "horizontal",
                                    max(0, ox1 - int_t),
                                    wy1,
                                    min(plot_w, ox2 + int_t),
                                    wy2,
                                    wy2 - wy1,
                                    [a.id, b.id],
                                )

        rooms = layout.rooms
        open_set = set(layout.open_sides)
        open_canvas_edges = {plot_side_to_canvas_edge(s, layout.front_edge) for s in open_set}
        canvas_to_side = {
            plot_side_to_canvas_edge(s, layout.front_edge): s
            for s in (PlotSide.FRONT, PlotSide.REAR, PlotSide.LEFT, PlotSide.RIGHT)
        }
        cutouts = [
            (ex1, ey1, ex2, ey2)
            for ex1, ey1, ex2, ey2 in (layout.exclusion_rects or [])
            if ex2 > ex1 and ey2 > ey1
        ]

        padded_interior = unary_union(
            [
                box(rc.x - int_t, rc.y - int_t, rc.x2 + int_t, rc.y2 + int_t)
                for rm in rooms
                for rc in rm.all_rects
            ]
        ) if rooms else box(0, 0, 0, 0)
        interior_box = box(ext_t, ext_t, plot_w - ext_t, plot_l - ext_t)
        if layout.plot_shape_kind == "non_orthogonal" and layout.plot_polygon and len(layout.plot_polygon) >= 3:
            p_poly = _orient_poly(Polygon(layout.plot_polygon), 1.0)
            if p_poly.is_valid and not p_poly.is_empty:
                in_p = p_poly.buffer(-ext_t, join_style=2)
                if not in_p.is_empty:
                    interior_box = interior_box.intersection(in_p)
        for ex1, ey1, ex2, ey2 in cutouts:
            ox1 = 0 if ex1 <= 0 else ex1 - ext_t
            oy1 = 0 if ey1 <= 0 else ey1 - ext_t
            ox2 = plot_w if ex2 >= plot_w else ex2 + ext_t
            oy2 = plot_l if ey2 >= plot_l else ey2 + ext_t
            interior_box = interior_box.difference(box(ox1, oy1, ox2, oy2))
        interior_free = interior_box.difference(padded_interior)
        free_comps = list(interior_free.geoms) if hasattr(interior_free, "geoms") else [interior_free]
        outdoor_geoms = [
            fg
            for fg in free_comps
            if not fg.is_empty
            and fg.area > 1.0
            and (
                ("bottom" in open_canvas_edges and fg.bounds[3] >= plot_l - ext_t - 1e-6)
                or ("top" in open_canvas_edges and fg.bounds[1] <= ext_t + 1e-6)
                or ("left" in open_canvas_edges and fg.bounds[0] <= ext_t + 1e-6)
                or ("right" in open_canvas_edges and fg.bounds[2] >= plot_w - ext_t - 1e-6)
            )
        ]

        def _is_cutout_edge(seg: _BoundarySeg) -> PlotSide | None:
            for ex1, ey1, ex2, ey2 in cutouts:
                if seg.side == "left" and ex2 < plot_w and seg.fixed in (ex2, ex2 + ext_t) and min(seg.end, ey2) > max(seg.start, ey1):
                    is_open_co = (
                        ("left" in open_canvas_edges and ex1 <= 0)
                        or ("top" in open_canvas_edges and ey1 <= 0)
                        or ("bottom" in open_canvas_edges and ey2 >= plot_l)
                    )
                    return PlotSide.FRONT if is_open_co else canvas_to_side["left"]
                if seg.side == "right" and ex1 > 0 and seg.fixed in (ex1, ex1 - ext_t) and min(seg.end, ey2) > max(seg.start, ey1):
                    is_open_co = (
                        ("right" in open_canvas_edges and ex2 >= plot_w)
                        or ("top" in open_canvas_edges and ey1 <= 0)
                        or ("bottom" in open_canvas_edges and ey2 >= plot_l)
                    )
                    return PlotSide.FRONT if is_open_co else canvas_to_side["right"]
                if seg.side == "top" and ey2 < plot_l and seg.fixed in (ey2, ey2 + ext_t) and min(seg.end, ex2) > max(seg.start, ex1):
                    is_open_co = (
                        ("top" in open_canvas_edges and ey1 <= 0)
                        or ("left" in open_canvas_edges and ex1 <= 0)
                        or ("right" in open_canvas_edges and ex2 >= plot_w)
                    )
                    return PlotSide.FRONT if is_open_co else canvas_to_side["top"]
                if seg.side == "bottom" and ey1 > 0 and seg.fixed in (ey1, ey1 - ext_t) and min(seg.end, ex2) > max(seg.start, ex1):
                    is_open_co = (
                        ("bottom" in open_canvas_edges and ey2 >= plot_l)
                        or ("left" in open_canvas_edges and ex1 <= 0)
                        or ("right" in open_canvas_edges and ex2 >= plot_w)
                    )
                    return PlotSide.FRONT if is_open_co else canvas_to_side["bottom"]
            return None

        def _is_outdoor_pocket(seg: _BoundarySeg) -> bool:
            if not outdoor_geoms:
                return False
            probe = ext_t + int_t
            if seg.side == "left":
                pbox = box(max(ext_t, seg.fixed - probe), seg.start, seg.fixed, seg.end)
            elif seg.side == "right":
                pbox = box(seg.fixed, seg.start, min(plot_w - ext_t, seg.fixed + probe), seg.end)
            elif seg.side == "top":
                pbox = box(seg.start, max(ext_t, seg.fixed - probe), seg.end, seg.fixed)
            else:
                pbox = box(seg.start, seg.fixed, seg.end, min(plot_l - ext_t, seg.fixed + probe))
            return any(og.intersects(pbox) and og.intersection(pbox).area > 1e-6 for og in outdoor_geoms)

        # 1. Shared edges across all room pairs
        for i in range(len(rooms)):
            for j in range(i + 1, len(rooms)):
                _add_shared_edges(rooms[i], rooms[j])

        # 2. Perimeter walls along uncovered outer/cutout/inset polygon boundary spans
        for r in rooms:
            is_open_front_room = r.type in front_open_types
            for seg in room_segs[r.id]:
                c_side = seg.side
                is_front_dashed = is_open_front_room and layout.front_edge == c_side
                mapped_side = canvas_to_side[c_side]

                if c_side == "left":
                    if seg.fixed == ext_t:
                        _add_wall(
                            WallKind.EXTERNAL,
                            "vertical",
                            0,
                            max(0, seg.start - ext_t),
                            ext_t,
                            min(plot_l, seg.end + ext_t),
                            ext_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=is_front_dashed,
                        )
                    elif seg.fixed == 0:
                        _add_wall(
                            WallKind.OPEN_THRESHOLD,
                            "vertical",
                            0,
                            seg.start,
                            min(plot_w, threshold_t),
                            seg.end,
                            threshold_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=True,
                        )
                    else:
                        uncovered = _uncovered_spans(walls, "vertical", seg.fixed - int_t, seg.fixed, seg.start, seg.end)
                        if not uncovered:
                            continue
                        has_neighbor = _poly_on_other_side(room_polys_units, r.id, seg, ext_t)
                        co_side = _is_cutout_edge(seg)
                        is_ext = (co_side is not None) or (seg.fixed >= ext_t and not has_neighbor and _is_outdoor_pocket(seg))
                        inset_t = ext_t if is_ext else int_t
                        for us, ue in uncovered:
                            _add_wall(
                                WallKind.EXTERNAL if inset_t == ext_t else WallKind.INTERNAL,
                                "vertical",
                                max(0, seg.fixed - inset_t),
                                max(0, us - inset_t),
                                seg.fixed,
                                min(plot_l, ue + inset_t),
                                inset_t,
                                [r.id],
                                exterior_side=(co_side or mapped_side) if inset_t == ext_t else None,
                                is_dashed=is_front_dashed,
                            )

                elif c_side == "right":
                    if seg.fixed == plot_w - ext_t:
                        _add_wall(
                            WallKind.EXTERNAL,
                            "vertical",
                            plot_w - ext_t,
                            max(0, seg.start - ext_t),
                            plot_w,
                            min(plot_l, seg.end + ext_t),
                            ext_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=is_front_dashed,
                        )
                    elif seg.fixed == plot_w:
                        _add_wall(
                            WallKind.OPEN_THRESHOLD,
                            "vertical",
                            max(0, plot_w - threshold_t),
                            seg.start,
                            plot_w,
                            seg.end,
                            threshold_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=True,
                        )
                    else:
                        uncovered = _uncovered_spans(walls, "vertical", seg.fixed, seg.fixed + int_t, seg.start, seg.end)
                        if not uncovered:
                            continue
                        has_neighbor = _poly_on_other_side(room_polys_units, r.id, seg, ext_t)
                        co_side = _is_cutout_edge(seg)
                        is_ext = (co_side is not None) or (plot_w - seg.fixed >= ext_t and not has_neighbor and _is_outdoor_pocket(seg))
                        inset_t = ext_t if is_ext else int_t
                        for us, ue in uncovered:
                            _add_wall(
                                WallKind.EXTERNAL if inset_t == ext_t else WallKind.INTERNAL,
                                "vertical",
                                seg.fixed,
                                max(0, us - inset_t),
                                min(plot_w, seg.fixed + inset_t),
                                min(plot_l, ue + inset_t),
                                inset_t,
                                [r.id],
                                exterior_side=(co_side or mapped_side) if inset_t == ext_t else None,
                                is_dashed=is_front_dashed,
                            )

                elif c_side == "top":
                    if seg.fixed == ext_t:
                        _add_wall(
                            WallKind.EXTERNAL,
                            "horizontal",
                            max(0, seg.start - ext_t),
                            0,
                            min(plot_w, seg.end + ext_t),
                            ext_t,
                            ext_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=is_front_dashed,
                        )
                    elif seg.fixed == 0:
                        _add_wall(
                            WallKind.OPEN_THRESHOLD,
                            "horizontal",
                            seg.start,
                            0,
                            seg.end,
                            min(plot_l, threshold_t),
                            threshold_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=True,
                        )
                    else:
                        uncovered = _uncovered_spans(walls, "horizontal", seg.fixed - int_t, seg.fixed, seg.start, seg.end)
                        if not uncovered:
                            continue
                        has_neighbor = _poly_on_other_side(room_polys_units, r.id, seg, ext_t)
                        co_side = _is_cutout_edge(seg)
                        is_ext = (co_side is not None) or (seg.fixed >= ext_t and not has_neighbor and _is_outdoor_pocket(seg))
                        inset_t = ext_t if is_ext else int_t
                        for us, ue in uncovered:
                            _add_wall(
                                WallKind.EXTERNAL if inset_t == ext_t else WallKind.INTERNAL,
                                "horizontal",
                                max(0, us - inset_t),
                                max(0, seg.fixed - inset_t),
                                min(plot_w, ue + inset_t),
                                seg.fixed,
                                inset_t,
                                [r.id],
                                exterior_side=(co_side or mapped_side) if inset_t == ext_t else None,
                                is_dashed=is_front_dashed,
                            )

                elif c_side == "bottom":
                    if seg.fixed == plot_l - ext_t:
                        _add_wall(
                            WallKind.EXTERNAL,
                            "horizontal",
                            max(0, seg.start - ext_t),
                            plot_l - ext_t,
                            min(plot_w, seg.end + ext_t),
                            plot_l,
                            ext_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=is_front_dashed,
                        )
                    elif seg.fixed == plot_l:
                        _add_wall(
                            WallKind.OPEN_THRESHOLD,
                            "horizontal",
                            seg.start,
                            max(0, plot_l - threshold_t),
                            seg.end,
                            plot_l,
                            threshold_t,
                            [r.id],
                            exterior_side=mapped_side,
                            is_dashed=True,
                        )
                    else:
                        uncovered = _uncovered_spans(walls, "horizontal", seg.fixed, seg.fixed + int_t, seg.start, seg.end)
                        if not uncovered:
                            continue
                        has_neighbor = _poly_on_other_side(room_polys_units, r.id, seg, ext_t)
                        co_side = _is_cutout_edge(seg)
                        is_ext = (co_side is not None) or (plot_l - seg.fixed >= ext_t and not has_neighbor and _is_outdoor_pocket(seg))
                        inset_t = ext_t if is_ext else int_t
                        for us, ue in uncovered:
                            _add_wall(
                                WallKind.EXTERNAL if inset_t == ext_t else WallKind.INTERNAL,
                                "horizontal",
                                max(0, us - inset_t),
                                seg.fixed,
                                min(plot_w, ue + inset_t),
                                min(plot_l, seg.fixed + inset_t),
                                inset_t,
                                [r.id],
                                exterior_side=(co_side or mapped_side) if inset_t == ext_t else None,
                                is_dashed=is_front_dashed,
                            )

        # 3. Slanted / diagonal outer perimeter segments for non_orthogonal plots
        if layout.plot_shape_kind == "non_orthogonal" and layout.plot_polygon and len(layout.plot_polygon) >= 3:
            for p1, p2, ux, uy, nx, ny, seg_len, is_angled in _iter_plot_edges_u(layout.plot_polygon):
                if not is_angled:
                    continue
                c1 = (p1[0] - nx * (0.5 * ext_t), p1[1] - ny * (0.5 * ext_t))
                c2 = (p2[0] - nx * (0.5 * ext_t), p2[1] - ny * (0.5 * ext_t))
                dom_c = ("right" if nx > 0 else "left") if abs(nx) >= abs(ny) else ("bottom" if ny > 0 else "top")
                mapped_side = canvas_to_side[dom_c]
                adj_rooms = [
                    r.id
                    for r in rooms
                    if _room_span_on_edge_u(room_polys_units[r.id], p1, p2, ext_t) is not None
                ]
                _add_wall(
                    WallKind.EXTERNAL,
                    "angled",
                    0,
                    0,
                    0,
                    0,
                    ext_t,
                    adj_rooms,
                    exterior_side=mapped_side,
                    is_dashed=False,
                    p1=c1,
                    p2=c2,
                    normal_vec=(nx, ny),
                )

        # Seal small interior pockets between outer boundary walls on closed neighbor sides (skipping cutouts)
        for c_side, orient, fixed_lo, fixed_hi in (
            ("left", "vertical", 0, ext_t),
            ("right", "vertical", plot_w - ext_t, plot_w),
            ("top", "horizontal", 0, ext_t),
            ("bottom", "horizontal", plot_l - ext_t, plot_l),
        ):
            mapped_side = canvas_to_side[c_side]
            if mapped_side in open_set or c_side == layout.front_edge:
                continue
            ext_side_walls = sorted(
                (
                    w
                    for w in walls
                    if w.exterior_side == mapped_side
                    and w.orientation == orient
                    and (
                        w.x1 == fixed_lo and w.x2 == fixed_hi
                        if orient == "vertical"
                        else w.y1 == fixed_lo and w.y2 == fixed_hi
                    )
                ),
                key=lambda w: w.y1 if orient == "vertical" else w.x1,
            )
            if len(ext_side_walls) < 2:
                continue
            spans = [
                (w.y1, w.y2) if orient == "vertical" else (w.x1, w.x2)
                for w in ext_side_walls
            ]
            merged: list[tuple[int, int]] = []
            for s, e in spans:
                if merged and s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            for idx in range(len(merged) - 1):
                gap_s = merged[idx][1]
                gap_e = merged[idx + 1][0]
                if gap_e <= gap_s:
                    continue
                if orient == "vertical":
                    if any(ex1 < fixed_hi and ex2 > fixed_lo and min(ey2, gap_e) > max(ey1, gap_s) for ex1, ey1, ex2, ey2 in cutouts):
                        continue
                    _add_wall(WallKind.EXTERNAL, "vertical", fixed_lo, gap_s, fixed_hi, gap_e, ext_t, [], exterior_side=mapped_side)
                else:
                    if any(ey1 < fixed_hi and ey2 > fixed_lo and min(ex2, gap_e) > max(ex1, gap_s) for ex1, ey1, ex2, ey2 in cutouts):
                        continue
                    _add_wall(WallKind.EXTERNAL, "horizontal", gap_s, fixed_lo, gap_e, fixed_hi, ext_t, [], exterior_side=mapped_side)

        return walls

    def _place_doors(
        self,
        layout: SolvedLayout,
        walls: list[WallSegment],
        room_segs: dict[str, list[_BoundarySeg]],
    ) -> tuple[list[DoorOpening], list[tuple[str, str]]]:
        """Place DoorOpenings strictly inside shared polygon walls; track unplaced mandatory pairs."""
        room_map = {r.id: r for r in layout.rooms}
        catalog = self.rules_engine.catalog
        ocfg = catalog.openings
        margin = ocfg.door_jamb_margin
        doors: list[DoorOpening] = []
        unplaced: list[tuple[str, str]] = []
        used_spans: dict[str, list[tuple[int, int]]] = {}

        door_idx = 0
        for rel in layout.relationships:
            if rel.relationship not in {
                RelationshipType.DOOR_CONNECTION,
                RelationshipType.OPEN_ARCH_CONNECTION,
            }:
                continue
            ra = room_map.get(rel.source)
            rb = room_map.get(rel.target)
            if not ra or not rb:
                continue
            # Never place a Pooja door into Bedroom/Toilet, never place a door into OTS, and never Toilet-to-Toilet
            if {ra.type, rb.type} & {RoomType.PUJA} and {ra.type, rb.type} & {RoomType.BEDROOM, RoomType.TOILET}:
                continue
            if RoomType.OTS in {ra.type, rb.type}:
                continue
            if ra.type == RoomType.TOILET and rb.type == RoomType.TOILET:
                continue

            ext_t = layout.external_wall_thickness
            plot_w = layout.plot_width
            plot_l = layout.plot_length

            def _is_exterior_wall(w: WallSegment) -> bool:
                if w.kind == WallKind.EXTERNAL or w.exterior_side is not None:
                    return True
                if w.orientation == "horizontal":
                    return w.y2 <= ext_t or w.y1 >= plot_l - ext_t
                return w.x2 <= ext_t or w.x1 >= plot_w - ext_t

            def _has_usable_room_depth(room: SolvedRoom, w: WallSegment, seg_s: int, seg_e: int, min_depth: int = 48) -> bool:
                g_s = (w.x1 if w.orientation == "horizontal" else w.y1) + seg_s
                g_e = (w.x1 if w.orientation == "horizontal" else w.y1) + seg_e
                tol = max(w.thickness, layout.internal_wall_thickness)
                for rc in room.all_rects:
                    if w.orientation == "horizontal":
                        if rc.x < g_e and rc.x2 > g_s and (abs(rc.y2 - w.y1) <= tol or abs(rc.y - w.y2) <= tol):
                            if rc.length >= min_depth:
                                return True
                    else:
                        if rc.y < g_e and rc.y2 > g_s and (abs(rc.x2 - w.x1) <= tol or abs(rc.x - w.x2) <= tol):
                            if rc.width >= min_depth:
                                return True
                return False

            candidate_walls = [
                w for w in walls
                if ra.id in w.room_ids and rb.id in w.room_ids and not _is_exterior_wall(w)
            ]
            if not candidate_walls:
                if rel.mandatory:
                    unplaced.append((ra.id, rb.id))
                continue

            best_wall_choice: tuple[tuple[int, int], WallSegment, int, int, _BoundarySeg, _BoundarySeg] | None = None
            for cand_w in candidate_walls:
                match = _shared_contact_on_wall(
                    cand_w,
                    room_segs[ra.id],
                    room_segs[rb.id],
                    int_t=layout.internal_wall_thickness,
                )
                if match is None:
                    continue
                seg_s, seg_e, seg_a, seg_b = match
                if not (
                    _has_usable_room_depth(ra, cand_w, seg_s, seg_e)
                    and _has_usable_room_depth(rb, cand_w, seg_s, seg_e)
                ):
                    continue
                span_len = seg_e - seg_s
                # Prefer interior walls away from OTS/outer corners when multiple contacts exist
                is_clean_interior = 1 if (
                    cand_w.x1 > ext_t and cand_w.x2 < plot_w - ext_t
                    and cand_w.y1 > ext_t and cand_w.y2 < plot_l - ext_t
                ) else 0
                score = (is_clean_interior, span_len)
                if best_wall_choice is None or score > best_wall_choice[0]:
                    best_wall_choice = (score, cand_w, seg_s, seg_e, seg_a, seg_b)

            if best_wall_choice is None:
                if rel.mandatory:
                    unplaced.append((ra.id, rb.id))
                continue

            _, w, seg_start, seg_end, _seg_a, seg_b = best_wall_choice
            avail = seg_end - seg_start
            wall_len = (w.x2 - w.x1) if w.orientation == "horizontal" else (w.y2 - w.y1)
            if avail <= 0:
                if rel.mandatory:
                    unplaced.append((ra.id, rb.id))
                continue

            is_arch = rel.relationship == RelationshipType.OPEN_ARCH_CONNECTION
            if rel.min_opening_width is not None:
                desired_w = rel.min_opening_width
            elif is_arch:
                desired_w = ocfg.arch_opening_width
            else:
                desired_w = min(
                    catalog.get(ra.type).door_width or ocfg.room_door_width,
                    catalog.get(rb.type).door_width or ocfg.room_door_width,
                )
            min_door = (
                min(desired_w, ocfg.room_door_width)
                if (desired_w >= ocfg.room_door_width and avail >= ocfg.room_door_width)
                else min(desired_w, ocfg.service_door_width)
            )
            if avail < min_door:
                if avail >= 48:
                    # Allow compact 2'-0"+ doorway on narrow 15ft plots instead of failing
                    min_door = avail
                else:
                    if rel.mandatory:
                        unplaced.append((ra.id, rb.id))
                    continue
            door_w = max(min_door, min(desired_w, avail - 2 * margin))
            if door_w > avail:
                door_w = avail

            preferred = seg_start + min(margin, max(0, (avail - door_w) // 2))
            pos = _find_free_offset(
                seg_start=seg_start,
                preferred_start=preferred,
                seg_end=seg_end,
                width=door_w,
                occupied=used_spans.get(w.id, []),
                wall_len=wall_len,
                step=ocfg.offset_step,
            )
            if pos is None:
                if rel.mandatory:
                    unplaced.append((ra.id, rb.id))
                continue
            used_spans.setdefault(w.id, []).append((pos, pos + door_w))

            if w.orientation == "horizontal":
                dx1, dy1, dx2, dy2 = w.x1 + pos, w.y1, w.x1 + pos + door_w, w.y2
                open_dir = "south" if seg_b.side == "top" else "north"
                hinge_at_end = (dx1 - seg_b.start) > (seg_b.end - dx2)
            else:
                dx1, dy1, dx2, dy2 = w.x1, w.y1 + pos, w.x2, w.y1 + pos + door_w
                open_dir = "east" if seg_b.side == "left" else "west"
                hinge_at_end = (dy1 - seg_b.start) > (seg_b.end - dy2)

            door_idx += 1
            tag = ocfg.arch_tag if is_arch else catalog.door_tag_for_width(door_w)
            doors.append(
                DoorOpening(
                    id=f"D_{door_idx:03d}",
                    tag=tag,
                    wall_id=w.id,
                    width=door_w,
                    position_along_wall=pos,
                    x1=dx1,
                    y1=dy1,
                    x2=dx2,
                    y2=dy2,
                    opening_direction=open_dir,  # type: ignore[arg-type]
                    hinge_at_end=hinge_at_end,
                    swing_direction="clockwise",
                    connected_rooms=(ra.id, rb.id),
                    is_arch=is_arch,
                )
            )
        return doors, unplaced

    def _place_windows(
        self,
        layout: SolvedLayout,
        walls: list[WallSegment],
        doors: list[DoorOpening],
        room_segs: dict[str, list[_BoundarySeg]],
        room_polys_units: dict[str, object] | None = None,
    ) -> tuple[list[WindowOpening], list[str]]:
        """Place windows/ventilators strictly on open_sides external walls or O.T.S. walls."""
        catalog = self.rules_engine.catalog
        ocfg = catalog.openings
        open_set = set(layout.open_sides)
        vent_room_types = set(ocfg.ventilator_room_types)
        room_map = {r.id: r for r in layout.rooms}
        vent_providers = {r.id for r in layout.rooms if catalog.get(r.type).provides_ventilation}

        used_spans: dict[str, list[tuple[int, int]]] = {}
        for d in doors:
            used_spans.setdefault(d.wall_id, []).append(
                (d.position_along_wall, d.position_along_wall + d.width)
            )
        front_open_types = set(catalog.solver_config.front_open_room_types)
        vec_gate = select_vector_main_gate(layout, catalog.style)
        if vec_gate is not None:
            gate_room = vec_gate["room"]
            if gate_room.type not in front_open_types:
                gp1 = vec_gate["origin"]
                gp2 = vec_gate["end_pt"]
                gate_line = LineString([gp1, gp2]).buffer(layout.external_wall_thickness + 2.0)
                for w in walls:
                    if w.kind != WallKind.EXTERNAL or w.exterior_side != PlotSide.FRONT or gate_room.id not in w.room_ids:
                        continue
                    if w.orientation == "angled" and w.p1 and w.p2:
                        dx, dy = w.p2[0] - w.p1[0], w.p2[1] - w.p1[1]
                        wlen = math.hypot(dx, dy)
                        if wlen < 1.0:
                            continue
                        ux, uy = dx / wlen, dy / wlen
                        if LineString([w.p1, w.p2]).buffer(w.thickness + 2.0).intersects(gate_line):
                            t1 = (gp1[0] - w.p1[0]) * ux + (gp1[1] - w.p1[1]) * uy
                            t2 = (gp2[0] - w.p1[0]) * ux + (gp2[1] - w.p1[1]) * uy
                            rel_s = max(0, int(math.floor(min(t1, t2))) - ocfg.door_jamb_margin)
                            rel_e = min(int(math.ceil(wlen)), int(math.ceil(max(t1, t2))) + ocfg.door_jamb_margin)
                            if rel_e > rel_s:
                                used_spans.setdefault(w.id, []).append((rel_s, rel_e))
                    else:
                        wbox = box(w.x1, w.y1, w.x2, w.y2)
                        if wbox.intersects(gate_line):
                            w_s = w.x1 if w.orientation == "horizontal" else w.y1
                            g_vals = (gp1[0], gp2[0]) if w.orientation == "horizontal" else (gp1[1], gp2[1])
                            rel_s = max(0, int(math.floor(min(g_vals))) - w_s - ocfg.door_jamb_margin)
                            rel_e = min((w.x2 - w.x1) if w.orientation == "horizontal" else (w.y2 - w.y1), int(math.ceil(max(g_vals))) - w_s + ocfg.door_jamb_margin)
                            if rel_e > rel_s:
                                used_spans.setdefault(w.id, []).append((rel_s, rel_e))
        else:
            gate_info = select_main_gate_span_units(layout, catalog.style)
            if gate_info is not None:
                gate_room, gs_u, ge_u, _, _ = gate_info
                if gate_room.type not in front_open_types:
                    gate_orient = "horizontal" if layout.front_edge in ("top", "bottom") else "vertical"
                    for w in walls:
                        w_s, w_e = (w.x1, w.x2) if gate_orient == "horizontal" else (w.y1, w.y2)
                        if (
                            w.orientation == gate_orient
                            and w.kind == WallKind.EXTERNAL
                            and w.exterior_side == PlotSide.FRONT
                            and gate_room.id in w.room_ids
                            and w_s < ge_u
                            and w_e > gs_u
                        ):
                            rel_s = max(0, gs_u - w_s - ocfg.door_jamb_margin)
                            rel_e = min(w_e - w_s, ge_u - w_s + ocfg.door_jamb_margin)
                            if rel_e > rel_s:
                                used_spans.setdefault(w.id, []).append((rel_s, rel_e))

        windows: list[WindowOpening] = []
        unplaced_required: list[str] = []
        win_idx = 0

        for room in layout.rooms:
            cfg = catalog.get(room.type)
            needs_win = cfg.requires_natural_light or cfg.requires_ventilation
            if not needs_win and cfg.window_width == 0:
                continue
            desired_w = cfg.window_width or ocfg.window_width
            is_vent = room.type in vent_room_types

            candidates = [
                w
                for w in walls
                if not w.is_dashed
                and room.id in w.room_ids
                and (
                    (w.kind == WallKind.EXTERNAL and w.exterior_side in open_set)
                    or (
                        w.kind != WallKind.EXTERNAL
                        and any(other in vent_providers for other in w.room_ids if other != room.id)
                    )
                )
            ]
            if layout.plot_shape_kind == "non_orthogonal" and len(candidates) > 1:
                rpoly = room_polys_units.get(room.id) if room_polys_units else None
                def _cand_max_span(cand_w: WallSegment) -> float:
                    sp_list = _room_spans_on_wall(cand_w, room_segs[room.id], room_poly=rpoly)
                    return max((e - s for s, e in sp_list), default=0.0)
                candidates.sort(key=_cand_max_span, reverse=True)

            placed = False
            for w in candidates:
                if w.orientation == "angled" and w.p1 is not None and w.p2 is not None:
                    wall_len = int(math.floor(math.hypot(w.p2[0] - w.p1[0], w.p2[1] - w.p1[1])))
                else:
                    wall_len = (w.x2 - w.x1) if w.orientation == "horizontal" else (w.y2 - w.y1)
                rpoly = room_polys_units.get(room.id) if room_polys_units else None
                spans = _room_spans_on_wall(w, room_segs[room.id], room_poly=rpoly)
                if not spans:
                    continue
                for seg_start, seg_end in sorted(spans, key=lambda sp: -(sp[1] - sp[0])):
                    avail = seg_end - seg_start
                    if avail < ocfg.min_opening_span:
                        continue
                    win_w = min(
                        desired_w,
                        avail - ocfg.window_margin if avail >= ocfg.window_margin_threshold else avail,
                    )
                    center_start = seg_start + max(0, (avail - win_w) // 2)
                    pos = _find_free_offset(
                        seg_start=seg_start,
                        preferred_start=center_start,
                        seg_end=seg_end,
                        width=win_w,
                        occupied=used_spans.get(w.id, []),
                        wall_len=wall_len,
                        step=ocfg.offset_step,
                    )
                    if pos is None:
                        continue
                    used_spans.setdefault(w.id, []).append((pos, pos + win_w))

                    wp1: tuple[float, float] | None = None
                    wp2: tuple[float, float] | None = None
                    wnorm: tuple[float, float] | None = None
                    if w.orientation == "angled" and w.p1 is not None and w.p2 is not None and wall_len > 0:
                        f_len = math.hypot(w.p2[0] - w.p1[0], w.p2[1] - w.p1[1])
                        ux = (w.p2[0] - w.p1[0]) / f_len
                        uy = (w.p2[1] - w.p1[1]) / f_len
                        wp1 = (round(w.p1[0] + ux * pos, 3), round(w.p1[1] + uy * pos, 3))
                        wp2 = (round(w.p1[0] + ux * (pos + win_w), 3), round(w.p1[1] + uy * (pos + win_w), 3))
                        wnorm = w.normal_vec
                        half_t = 0.5 * max(1, w.thickness)
                        wx1 = int(math.floor(min(wp1[0], wp2[0]) - half_t))
                        wy1 = int(math.floor(min(wp1[1], wp2[1]) - half_t))
                        wx2 = max(wx1 + 1, int(math.ceil(max(wp1[0], wp2[0]) + half_t)))
                        wy2 = max(wy1 + 1, int(math.ceil(max(wp1[1], wp2[1]) + half_t)))
                    elif w.orientation == "horizontal":
                        wx1, wy1, wx2, wy2 = w.x1 + pos, w.y1, w.x1 + pos + win_w, w.y2
                    else:
                        wx1, wy1, wx2, wy2 = w.x1, w.y1 + pos, w.x2, w.y1 + pos + win_w

                    other_open = next(
                        (room_map[oid].id for oid in w.room_ids if oid != room.id and oid in vent_providers),
                        "exterior",
                    )
                    win_idx += 1
                    tag = (
                        ocfg.ventilator_tag
                        if is_vent
                        else (ocfg.kitchen_window_tag if room.type == RoomType.KITCHEN else ocfg.default_window_tag)
                    )
                    windows.append(
                        WindowOpening(
                            id=f"WIN_{win_idx:03d}",
                            tag=tag,
                            wall_id=w.id,
                            width=win_w,
                            height=ocfg.ventilator_height if is_vent else ocfg.window_height,
                            position_along_wall=pos,
                            x1=wx1,
                            y1=wy1,
                            x2=wx2,
                            y2=wy2,
                            p1=wp1,
                            p2=wp2,
                            normal_vec=wnorm,
                            room_id=room.id,
                            exterior_or_ots=other_open,
                            is_ventilator=is_vent,
                        )
                    )
                    placed = True
                    break
                if placed:
                    break

            if not placed and needs_win:
                unplaced_required.append(room.id)

        return windows, unplaced_required


def _shared_contact_on_wall(
    w: WallSegment,
    segs_a: list[_BoundarySeg],
    segs_b: list[_BoundarySeg],
    int_t: int = 9,
) -> tuple[int, int, _BoundarySeg, _BoundarySeg] | None:
    """Return (seg_start, seg_end, seg_a, seg_b) in wall-local coords for touching sides on `w`."""
    best: tuple[int, int, int, _BoundarySeg, _BoundarySeg] | None = None
    w_start = w.x1 if w.orientation == "horizontal" else w.y1
    w_len = (w.x2 - w.x1) if w.orientation == "horizontal" else (w.y2 - w.y1)
    expected_pair = {("top", "bottom"), ("bottom", "top")} if w.orientation == "horizontal" else {("left", "right"), ("right", "left")}
    w_t1, w_t2 = (w.y1, w.y2) if w.orientation == "horizontal" else (w.x1, w.x2)

    for sa in segs_a:
        if sa.orientation != w.orientation:
            continue
        for sb in segs_b:
            if sb.orientation != w.orientation or (sa.side, sb.side) not in expected_pair:
                continue
            low_f, high_f = min(sa.fixed, sb.fixed), max(sa.fixed, sb.fixed)
            if high_f - low_f > int_t:
                continue
            open_thresh_tol = max(1, (w.thickness + 1) // 2)
            matches_thickness = (w_t1 <= low_f and high_f <= w_t2) or (
                w.kind == WallKind.OPEN_THRESHOLD and (low_f - open_thresh_tol) <= w_t1 and w_t2 <= (high_f + open_thresh_tol)
            )
            if not matches_thickness:
                continue
            ov1 = max(sa.start, sb.start) - w_start
            ov2 = min(sa.end, sb.end) - w_start
            ov1_c = max(0, ov1)
            ov2_c = min(w_len, ov2)
            span = ov2_c - ov1_c
            if span > 0 and (best is None or span > best[0]):
                best = (span, ov1_c, ov2_c, sa, sb)

    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _room_spans_on_wall(
    w: WallSegment,
    segs: list[_BoundarySeg],
    room_poly=None,
) -> list[tuple[int, int]]:
    """Return wall-local [start, end] spans where `segs` or `room_poly` touch wall `w`."""
    if w.orientation == "angled" and w.p1 is not None and w.p2 is not None and room_poly is not None:
        sp = _room_span_on_edge_u(room_poly, w.p1, w.p2, max(1, w.thickness))
        if sp is None:
            return []
        s_i = int(math.ceil(sp[0] + 1.0))
        e_i = int(math.floor(sp[1] - 1.0))
        return [(s_i, e_i)] if e_i > s_i else []

    w_start = w.x1 if w.orientation == "horizontal" else w.y1
    w_len = (w.x2 - w.x1) if w.orientation == "horizontal" else (w.y2 - w.y1)
    w_t1, w_t2 = (w.y1, w.y2) if w.orientation == "horizontal" else (w.x1, w.x2)
    spans: list[tuple[int, int]] = []
    for seg in segs:
        if seg.orientation != w.orientation:
            continue
        if seg.fixed in (w_t1, w_t2) or (w_t1 <= seg.fixed <= w_t2):
            s = max(0, seg.start - w_start)
            e = min(w_len, seg.end - w_start)
            if e > s:
                spans.append((s, e))
    return spans


def _poly_on_other_side(
    room_polys_units: dict[str, object],
    room_id: str,
    seg: _BoundarySeg,
    probe: int,
) -> bool:
    """True if any other room polygon overlaps the band `probe` outside boundary `seg`."""
    if seg.side == "left":
        pbox = box(seg.fixed - probe, seg.start, seg.fixed, seg.end)
    elif seg.side == "right":
        pbox = box(seg.fixed, seg.start, seg.fixed + probe, seg.end)
    elif seg.side == "top":
        pbox = box(seg.start, seg.fixed - probe, seg.end, seg.fixed)
    else:
        pbox = box(seg.start, seg.fixed, seg.end, seg.fixed + probe)

    for oid, opoly in room_polys_units.items():
        if oid == room_id:
            continue
        if opoly.intersects(pbox) and opoly.intersection(pbox).area > 1e-6:
            return True
    return False


def _uncovered_spans(
    walls: list[WallSegment],
    orientation: str,
    t1: int,
    t2: int,
    span_start: int,
    span_end: int,
) -> list[tuple[int, int]]:
    """Subtract existing walls (including perpendicular wall corners & open thresholds) covering [t1, t2]."""
    covered: list[tuple[int, int]] = []
    threshold_ends: set[int] = set()
    for w in walls:
        if orientation == "vertical":
            if w.orientation == "vertical":
                w_cov_t = (w.x1 <= t1 and w.x2 >= t2) or (
                    w.kind == WallKind.OPEN_THRESHOLD and w.x1 <= t2 and w.x2 >= t1
                )
                if w_cov_t and w.y2 > span_start and w.y1 < span_end:
                    s, e = max(span_start, w.y1), min(span_end, w.y2)
                    covered.append((s, e))
                    if w.kind == WallKind.OPEN_THRESHOLD:
                        threshold_ends.update((s, e))
            elif not w.is_dashed and w.x1 <= t1 and w.x2 >= t2 and w.y2 > span_start and w.y1 < span_end:
                covered.append((max(span_start, w.y1), min(span_end, w.y2)))
        else:
            if w.orientation == "horizontal":
                w_cov_t = (w.y1 <= t1 and w.y2 >= t2) or (
                    w.kind == WallKind.OPEN_THRESHOLD and w.y1 <= t2 and w.y2 >= t1
                )
                if w_cov_t and w.x2 > span_start and w.x1 < span_end:
                    s, e = max(span_start, w.x1), min(span_end, w.x2)
                    covered.append((s, e))
                    if w.kind == WallKind.OPEN_THRESHOLD:
                        threshold_ends.update((s, e))
            elif not w.is_dashed and w.y1 <= t1 and w.y2 >= t2 and w.x2 > span_start and w.x1 < span_end:
                covered.append((max(span_start, w.x1), min(span_end, w.x2)))

    if not covered:
        return [(span_start, span_end)]

    covered.sort()
    uncovered: list[tuple[int, int]] = []
    cur = span_start
    for cs, ce in covered:
        if cs > cur:
            uncovered.append((cur, cs))
        cur = max(cur, ce)
    if cur < span_end:
        uncovered.append((cur, span_end))

    strip_t = max(1, t2 - t1)
    return [
        (s, e)
        for s, e in uncovered
        if e > s and not ((e - s) <= strip_t and (s in threshold_ends or e in threshold_ends))
    ]


def _find_free_offset(
    seg_start: int,
    preferred_start: int,
    seg_end: int,
    width: int,
    occupied: list[tuple[int, int]],
    wall_len: int,
    step: int = 6,
) -> int | None:
    """Find a non-overlapping [pos, pos + width] strictly inside [seg_start, seg_end]."""
    candidates = [preferred_start]
    for delta in range(step, max(1, seg_end - seg_start) + 1, step):
        candidates.append(preferred_start - delta)
        candidates.append(preferred_start + delta)

    for pos in candidates:
        if pos < seg_start or pos < 0 or pos + width > wall_len or pos + width > seg_end:
            continue
        if all(pos + width <= occ_s or pos >= occ_e for occ_s, occ_e in occupied):
            return pos
    return None


# ==============================================================================
# CAD SYMBOLS
# ==============================================================================

@dataclass(frozen=True)
class LinePrimitive:
    x1: float
    y1: float
    x2: float
    y2: float
    stroke: str = "#000000"
    stroke_width: float = 0.8
    dasharray: str | None = None
    layer: str = "SYMBOLS"


@dataclass(frozen=True)
class ArcPrimitive:
    center_x: float
    center_y: float
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    radius: float
    sweep_flag: int  # 0 or 1 in SVG Y-down coordinates
    stroke: str = "#7A2E28"
    stroke_width: float = 0.7
    layer: str = "DOORS"


@dataclass(frozen=True)
class TextPrimitive:
    x: float
    y: float
    text: str
    font_size: float = 9.0
    fill: str = "#000000"
    anchor: str = "middle"
    rotate_deg: float = 0.0
    bold: bool = False
    layer: str = "LABELS"


@dataclass(frozen=True)
class SymbolBundle:
    doors: list[LinePrimitive | ArcPrimitive | TextPrimitive]
    windows: list[LinePrimitive | TextPrimitive]
    stairs: list[LinePrimitive | TextPrimitive]
    dimensions: list[LinePrimitive | TextPrimitive]
    labels: list[TextPrimitive]
    extras: list[LinePrimitive | ArcPrimitive | TextPrimitive]


def build_door_symbols(
    doors: list[DoorOpening],
    style: StyleConfig | None = None,
    show_tags: bool = True,
    room_map: dict[str, SolvedRoom] | None = None,
) -> list[LinePrimitive | ArcPrimitive | TextPrimitive]:
    """Generate CAD door leaf + 90-degree swing arc (or dashed arch)."""
    st = style or StyleConfig()
    out: list[LinePrimitive | ArcPrimitive | TextPrimitive] = []

    for d in doors:
        x1 = units_to_inches(d.x1)
        y1 = units_to_inches(d.y1)
        x2 = units_to_inches(d.x2)
        y2 = units_to_inches(d.y2)
        w = units_to_inches(d.width)

        if d.is_arch:
            cx1, cy1 = x1, (y1 + y2) / 2.0
            cx2, cy2 = x2, (y1 + y2) / 2.0
            if (y2 - y1) > (x2 - x1):
                cx1, cy1 = (x1 + x2) / 2.0, y1
                cx2, cy2 = (x1 + x2) / 2.0, y2
            out.append(
                LinePrimitive(
                    cx1, cy1, cx2, cy2,
                    stroke=st.arch_color,
                    stroke_width=0.9,
                    dasharray=st.arch_dasharray,
                    layer="DOORS",
                )
            )
            if show_tags and d.tag:
                out.append(
                    TextPrimitive(
                        (cx1 + cx2) / 2.0,
                        (cy1 + cy2) / 2.0 - 4.0,
                        d.tag,
                        font_size=st.stair_font_size,
                        fill=st.label_color,
                        bold=True,
                        layer="DOORS",
                    )
                )
            continue

        is_horizontal = (x2 - x1) >= (y2 - y1)
        swing_in_micro = False
        if room_map and len(d.connected_rooms) >= 2:
            # Flip door tag onto parent side when swinging into micro or compact utility/puja rooms
            target_r = room_map.get(d.connected_rooms[1])
            if target_r is not None:
                tw_in = units_to_inches(target_r.width)
                th_in = units_to_inches(target_r.length)
                if (tw_in < 44.0 and th_in < 44.0) or (
                    target_r.type in (RoomType.TOILET, RoomType.PUJA)
                    and min(tw_in, th_in) < 60.0
                    and max(tw_in, th_in) < 72.0
                ):
                    swing_in_micro = True
        if is_horizontal:
            hx = x2 if d.hinge_at_end else x1
            latch_x = x1 if d.hinge_at_end else x2
            hy = y2 if d.opening_direction == "south" else y1
            tip_x = hx
            tip_y = hy + w if d.opening_direction == "south" else hy - w
            latch_y = hy
            if d.opening_direction == "south":
                sweep = 1 if d.hinge_at_end else 0
            else:
                sweep = 0 if d.hinge_at_end else 1
            tag_x = (x1 + x2) / 2.0
            if swing_in_micro:
                tag_y = y1 - 6.0 if d.opening_direction == "south" else y2 + 9.0
            else:
                tag_y = hy + (11.0 if d.opening_direction == "south" else -7.0)
        else:
            hx = x2 if d.opening_direction == "east" else x1
            hy = y2 if d.hinge_at_end else y1
            latch_y = y1 if d.hinge_at_end else y2
            tip_x = hx + w if d.opening_direction == "east" else hx - w
            tip_y = hy
            latch_x = hx
            if d.opening_direction == "east":
                sweep = 0 if d.hinge_at_end else 1
            else:
                sweep = 1 if d.hinge_at_end else 0
            if swing_in_micro:
                tag_x = x1 - 9.0 if d.opening_direction == "east" else x2 + 9.0
            else:
                tag_x = hx + (12.0 if d.opening_direction == "east" else -12.0)
            tag_y = (y1 + y2) / 2.0

        out.append(
            LinePrimitive(hx, hy, tip_x, tip_y, stroke=st.door_color, stroke_width=st.door_leaf_width, layer="DOORS")
        )
        out.append(
            ArcPrimitive(
                center_x=hx,
                center_y=hy,
                start_x=tip_x,
                start_y=tip_y,
                end_x=latch_x,
                end_y=latch_y,
                radius=w,
                sweep_flag=sweep,
                stroke=st.door_color,
                stroke_width=st.door_arc_width,
                layer="DOORS",
            )
        )
        if show_tags and d.tag:
            out.append(
                TextPrimitive(tag_x, tag_y, d.tag, font_size=st.tag_font_size, fill=st.tag_color, bold=True, layer="DOORS")
            )

    return out


def build_window_symbols(
    windows: list[WindowOpening],
    style: StyleConfig | None = None,
    show_tags: bool = True,
    room_map: dict[str, SolvedRoom] | None = None,
) -> list[LinePrimitive | TextPrimitive]:
    """Generate CAD multi-line window and ventilator symbols."""
    st = style or StyleConfig()
    out: list[LinePrimitive | TextPrimitive] = []

    for win in windows:
        if win.p1 is not None and win.p2 is not None:
            px1, py1 = units_to_inches(win.p1[0]), units_to_inches(win.p1[1])
            px2, py2 = units_to_inches(win.p2[0]), units_to_inches(win.p2[1])
            wlen = math.hypot(px2 - px1, py2 - py1)
            if wlen > 0.5:
                ux, uy = (px2 - px1) / wlen, (py2 - py1) / wlen
                nx, ny = win.normal_vec if win.normal_vec else (-uy, ux)
                half_jamb = 4.5
                for offset in (-1.0, 0.0, 1.0):
                    out.append(
                        LinePrimitive(
                            px1 + nx * offset,
                            py1 + ny * offset,
                            px2 + nx * offset,
                            py2 + ny * offset,
                            stroke=st.window_color,
                            stroke_width=st.window_stroke_width,
                            layer="WINDOWS",
                        )
                    )
                for jx, jy in ((px1, py1), (px2, py2)):
                    out.append(
                        LinePrimitive(
                            jx - nx * half_jamb,
                            jy - ny * half_jamb,
                            jx + nx * half_jamb,
                            jy + ny * half_jamb,
                            stroke=st.window_jamb_color,
                            stroke_width=st.window_stroke_width,
                            layer="WINDOWS",
                        )
                    )
                if show_tags:
                    mx, my = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
                    other = room_map.get(win.exterior_or_ots) if (room_map and win.exterior_or_ots != "exterior") else None
                    sign = -1.0 if (other is not None and other.type == RoomType.OTS) else 1.0
                    tx, ty = mx + nx * (9.5 * sign), my + ny * (9.5 * sign)
                    out.append(
                        TextPrimitive(
                            tx,
                            ty,
                            win.tag,
                            font_size=st.tag_font_size,
                            fill=st.label_color,
                            rotate_deg=_upright_angle_deg(ux, uy),
                            bold=True,
                            layer="WINDOWS",
                        )
                    )
            continue

        x1 = units_to_inches(win.x1)
        y1 = units_to_inches(win.y1)
        x2 = units_to_inches(win.x2)
        y2 = units_to_inches(win.y2)
        is_horizontal = (x2 - x1) >= (y2 - y1)
        host = room_map.get(win.room_id) if room_map else None
        other = room_map.get(win.exterior_or_ots) if (room_map and win.exterior_or_ots != "exterior") else None
        prefer_host_side = other is not None and other.type == RoomType.OTS

        if is_horizontal:
            ym = (y1 + y2) / 2.0
            for y_line in (y1 + 1.0, ym, y2 - 1.0):
                out.append(LinePrimitive(x1, y_line, x2, y_line, stroke=st.window_color, stroke_width=st.window_stroke_width, layer="WINDOWS"))
            out.append(LinePrimitive(x1, y1, x1, y2, stroke=st.window_jamb_color, stroke_width=st.window_stroke_width, layer="WINDOWS"))
            out.append(LinePrimitive(x2, y1, x2, y2, stroke=st.window_jamb_color, stroke_width=st.window_stroke_width, layer="WINDOWS"))
            if show_tags:
                if host is not None:
                    host_cy = units_to_inches(host.y + host.y2) / 2.0
                    host_above = host_cy < ym
                    tag_y = (y1 - 4.0 if host_above else y2 + 9.0) if prefer_host_side else (y2 + 9.0 if host_above else y1 - 4.0)
                else:
                    tag_y = y1 - 4.0 if y1 <= 12.0 else y2 + 9.0
                out.append(TextPrimitive((x1 + x2) / 2.0, tag_y, win.tag, font_size=st.tag_font_size, fill=st.label_color, bold=True, layer="WINDOWS"))
        else:
            xm = (x1 + x2) / 2.0
            for x_line in (x1 + 1.0, xm, x2 - 1.0):
                out.append(LinePrimitive(x_line, y1, x_line, y2, stroke=st.window_color, stroke_width=st.window_stroke_width, layer="WINDOWS"))
            out.append(LinePrimitive(x1, y1, x2, y1, stroke=st.window_jamb_color, stroke_width=st.window_stroke_width, layer="WINDOWS"))
            out.append(LinePrimitive(x1, y2, x2, y2, stroke=st.window_jamb_color, stroke_width=st.window_stroke_width, layer="WINDOWS"))
            if show_tags:
                if host is not None:
                    host_cx = units_to_inches(host.x + host.x2) / 2.0
                    host_left = host_cx < xm
                    tag_x = (x1 - 7.0 if host_left else x2 + 7.0) if prefer_host_side else (x2 + 7.0 if host_left else x1 - 7.0)
                else:
                    tag_x = x1 - 7.0 if x1 <= 12.0 else x2 + 7.0
                out.append(TextPrimitive(tag_x, (y1 + y2) / 2.0 + 2.0, win.tag, font_size=st.tag_font_size, fill=st.label_color, bold=True, layer="WINDOWS"))

    return out


def build_staircase_symbols(
    rooms: list[SolvedRoom],
    staircases: list[StaircaseSpec],
    style: StyleConfig | None = None,
) -> list[LinePrimitive | TextPrimitive]:
    """Draw adaptive straight, L-shaped, or U-shaped staircase treads based on room geometry."""
    st = style or StyleConfig()
    out: list[LinePrimitive | TextPrimitive] = []
    room_map = {r.id: r for r in rooms}

    for sc in staircases:
        r = room_map.get(sc.room_id)
        if not r:
            continue
        x1 = units_to_inches(r.x)
        y1 = units_to_inches(r.y)
        x2 = units_to_inches(r.x2)
        y2 = units_to_inches(r.y2)
        w = x2 - x1
        h = y2 - y1
        tread = min(units_to_inches(sc.tread_units), max(7.0, max(w, h) / 8.0))

        # 1. Straight-flight staircase for narrow shafts
        if w < st.narrow_stair_threshold_inches:
            y_cur = y1 + tread
            while y_cur < y2 - 2.0:
                out.append(LinePrimitive(x1, y_cur, x2, y_cur, stroke=st.stair_stroke_color, stroke_width=0.65, layer="STAIRS"))
                y_cur += tread
            cx = (x1 + x2) / 2.0
            out.append(LinePrimitive(cx, y2 - 6.0, cx, y1 + 8.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
            out.append(LinePrimitive(cx - 4.0, y1 + 14.0, cx, y1 + 8.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
            out.append(LinePrimitive(cx + 4.0, y1 + 14.0, cx, y1 + 8.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
            out.append(TextPrimitive(cx, y2 - 12.0, st.stair_up_label, font_size=st.stair_font_size, fill=st.label_color, bold=True, layer="STAIRS"))
            continue

        # 2. Wide shallow staircase -> L-shaped horizontal + turn
        if h < w * 0.85:
            landing_w = min(h * 0.65, w * 0.35)
            split_x = x2 - landing_w
            out.append(LinePrimitive(split_x, y1, split_x, y2, stroke=st.stair_stroke_color, stroke_width=0.8, layer="STAIRS"))
            x_cur = x1 + tread
            while x_cur < split_x - 2.0:
                out.append(LinePrimitive(x_cur, y1, x_cur, y2, stroke=st.stair_stroke_color, stroke_width=0.65, layer="STAIRS"))
                x_cur += tread
            ym = (y1 + y2) / 2.0
            out.append(LinePrimitive(x1 + 6.0, ym, split_x + landing_w * 0.5, ym, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
            out.append(LinePrimitive(split_x + landing_w * 0.5, ym, split_x + landing_w * 0.5, y1 + 8.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
            up_x = min(split_x - 10.0, max(x1 + 22.0, (x1 + split_x) * 0.5))
            out.append(TextPrimitive(up_x, ym - 5.0, st.stair_up_label, font_size=st.stair_font_size, fill=st.label_color, bold=True, layer="STAIRS"))
            continue

        # 3. Classic U-shaped dog-leg / winder staircase
        landing_h = min(w * 0.45, h * 0.28)
        mid_x = (x1 + x2) / 2.0
        flight_bottom = y2
        flight_top = y1 + landing_h

        out.append(LinePrimitive(mid_x, flight_top, mid_x, flight_bottom, stroke=st.stair_stroke_color, stroke_width=0.9, layer="STAIRS"))
        out.append(LinePrimitive(x1, flight_top, x2, flight_top, stroke=st.stair_stroke_color, stroke_width=0.8, layer="STAIRS"))
        out.append(LinePrimitive(mid_x, flight_top, x1, y1, stroke=st.stair_stroke_color, stroke_width=0.7, layer="STAIRS"))
        out.append(LinePrimitive(mid_x, flight_top, x2, y1, stroke=st.stair_stroke_color, stroke_width=0.7, layer="STAIRS"))

        y_cur = flight_top + tread
        while y_cur < flight_bottom - 2.0:
            out.append(LinePrimitive(x1, y_cur, mid_x, y_cur, stroke=st.stair_stroke_color, stroke_width=0.65, layer="STAIRS"))
            out.append(LinePrimitive(mid_x, y_cur, x2, y_cur, stroke=st.stair_stroke_color, stroke_width=0.65, layer="STAIRS"))
            y_cur += tread

        rx_mid = (mid_x + x2) / 2.0
        lx_mid = (x1 + mid_x) / 2.0
        arrow_top = y1 + landing_h * 0.5
        out.append(LinePrimitive(rx_mid, flight_bottom - 6.0, rx_mid, arrow_top, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
        out.append(LinePrimitive(rx_mid, arrow_top, lx_mid, arrow_top, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
        out.append(LinePrimitive(lx_mid, arrow_top, lx_mid, flight_bottom - 12.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
        out.append(LinePrimitive(lx_mid - 4.0, flight_bottom - 18.0, lx_mid, flight_bottom - 12.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
        out.append(LinePrimitive(lx_mid + 4.0, flight_bottom - 18.0, lx_mid, flight_bottom - 12.0, stroke=st.stair_arrow_color, stroke_width=0.8, layer="STAIRS"))
        out.append(TextPrimitive(rx_mid, flight_bottom - 10.0, st.stair_up_label, font_size=st.stair_font_size, fill=st.label_color, bold=True, layer="STAIRS"))

    return out


def build_dimension_lines(
    geom: GeometryModel,
    style: StyleConfig | None = None,
) -> list[LinePrimitive | TextPrimitive]:
    """Generate plot-scaled outer dimension chains (width on top, depth on right)."""
    st = style or StyleConfig()
    out: list[LinePrimitive | TextPrimitive] = []
    pw = units_to_inches(geom.layout.plot_width)
    pl = units_to_inches(geom.layout.plot_length)

    offset = min(st.dim_offset_max, max(st.dim_offset_min, min(pw, pl) * st.dim_offset_factor))
    tick = st.dim_tick_inches
    dim_font = min(14.0, max(9.0, min(pw, pl) * 0.03))

    top_y_l, top_y_r = 0.0, 0.0
    right_x_t, right_x_b = pw, pw
    right_y_t, right_y_b = 0.0, pl
    if geom.layout.plot_polygon and len(geom.layout.plot_polygon) >= 3:
        pts_in = [(units_to_inches(x), units_to_inches(y)) for x, y in geom.layout.plot_polygon]
        left_ys = [py for px, py in pts_in if abs(px) <= 1.5]
        right_ys = [py for px, py in pts_in if abs(px - pw) <= 1.5]
        top_xs = [px for px, py in pts_in if abs(py) <= 1.5]
        bot_xs = [px for px, py in pts_in if abs(py - pl) <= 1.5]
        if left_ys:
            top_y_l = min(left_ys)
        if right_ys:
            top_y_r = min(right_ys)
        else:
            top_half = [(px, py) for px, py in pts_in if py <= pl * 0.4 and px >= pw * 0.4]
            if top_half:
                tr_pt = min(top_half, key=lambda p: (p[1], -p[0]))
                right_x_t, right_y_t = tr_pt[0], tr_pt[1]
            bot_half = [(px, py) for px, py in pts_in if py >= pl * 0.6 and px >= pw * 0.4]
            if bot_half:
                br_pt = max(bot_half, key=lambda p: (p[1], p[0]))
                right_x_b, right_y_b = br_pt[0], br_pt[1]
        if top_xs:
            right_x_t = max(right_x_t if not right_ys else 0.0, max(top_xs))
        if bot_xs:
            right_x_b = max(right_x_b if not right_ys else 0.0, max(bot_xs))

    dy = -offset - (
        (st.main_gate_ramp_depth_inches + 26.0)
        if (st.show_main_gate and geom.layout.front_edge == "top")
        else 0.0
    )
    out.append(LinePrimitive(0.0, top_y_l, 0.0, dy - 6.0, stroke=st.dim_color, stroke_width=0.6, layer="DIMENSIONS"))
    out.append(LinePrimitive(pw, top_y_r, pw, dy - 6.0, stroke=st.dim_color, stroke_width=0.6, layer="DIMENSIONS"))
    out.append(LinePrimitive(0.0, dy, pw, dy, stroke=st.dim_color, stroke_width=0.8, layer="DIMENSIONS"))
    out.append(LinePrimitive(-tick, dy + tick, tick, dy - tick, stroke=st.dim_color, stroke_width=0.9, layer="DIMENSIONS"))
    out.append(LinePrimitive(pw - tick, dy + tick, pw + tick, dy - tick, stroke=st.dim_color, stroke_width=0.9, layer="DIMENSIONS"))
    if st.show_outer_dimensions:
        out.append(
            TextPrimitive(
                pw / 2.0,
                dy - 5.0,
                format_imperial(geom.layout.plot_width, compact=True),
                font_size=dim_font,
                fill=st.dim_text_color,
                layer="DIMENSIONS",
            )
        )

    dx = pw + offset + (
        (st.main_gate_ramp_depth_inches + 22.0)
        if (st.show_main_gate and geom.layout.front_edge == "right")
        else 0.0
    )
    out.append(LinePrimitive(right_x_t, right_y_t, dx + 6.0, right_y_t, stroke=st.dim_color, stroke_width=0.6, layer="DIMENSIONS"))
    out.append(LinePrimitive(right_x_b, right_y_b, dx + 6.0, right_y_b, stroke=st.dim_color, stroke_width=0.6, layer="DIMENSIONS"))
    out.append(LinePrimitive(dx, right_y_t, dx, right_y_b, stroke=st.dim_color, stroke_width=0.8, layer="DIMENSIONS"))
    out.append(LinePrimitive(dx - tick, right_y_t + tick, dx + tick, right_y_t - tick, stroke=st.dim_color, stroke_width=0.9, layer="DIMENSIONS"))
    out.append(LinePrimitive(dx - tick, right_y_b + tick, dx + tick, right_y_b - tick, stroke=st.dim_color, stroke_width=0.9, layer="DIMENSIONS"))
    if st.show_outer_dimensions:
        out.append(
            TextPrimitive(
                dx + dim_font * 1.1,
                pl / 2.0,
                format_imperial(geom.layout.plot_length, compact=True),
                font_size=dim_font,
                fill=st.dim_text_color,
                rotate_deg=-90.0,
                layer="DIMENSIONS",
            )
        )

        # Stepped segment dimension labels along cutout notches when irregular plot is active
        for ex1_u, ey1_u, ex2_u, ey2_u in (geom.layout.exclusion_rects or []):
            ex1_i, ey1_i = units_to_inches(ex1_u), units_to_inches(ey1_u)
            ex2_i, ey2_i = units_to_inches(ex2_u), units_to_inches(ey2_u)
            ew_u, eh_u = ex2_u - ex1_u, ey2_u - ey1_u
            if ew_u <= 0 or eh_u <= 0:
                continue
            ew_i, eh_i = ex2_i - ex1_i, ey2_i - ey1_i
            cut_font = max(7.0, dim_font * 0.85)
            # Offset comfortably beyond external window 'W' tags (~9" off wall face) inside empty notch
            off_y = min(max(18.0, eh_i * 0.22), 26.0, max(10.0, eh_i - 12.0))
            off_x = min(max(18.0, ew_i * 0.22), 26.0, max(10.0, ew_i - 12.0))
            s_tick = tick * 0.65
            # Label horizontal interior wall of notch
            if 0 < ey2_u < geom.layout.plot_length:
                ly = ey2_i - off_y
                out.append(LinePrimitive(ex1_i, ey2_i, ex1_i, ly - 4.0, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex2_i, ey2_i, ex2_i, ly - 4.0, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex1_i, ly, ex2_i, ly, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex1_i - s_tick, ly + s_tick, ex1_i + s_tick, ly - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex2_i - s_tick, ly + s_tick, ex2_i + s_tick, ly - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(TextPrimitive((ex1_i + ex2_i) / 2.0, ly - 5.0, format_imperial(ew_u, compact=True), font_size=cut_font, fill=st.dim_text_color, layer="DIMENSIONS"))
            elif 0 < ey1_u < geom.layout.plot_length:
                ly = ey1_i + off_y
                out.append(LinePrimitive(ex1_i, ey1_i, ex1_i, ly + 4.0, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex2_i, ey1_i, ex2_i, ly + 4.0, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex1_i, ly, ex2_i, ly, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex1_i - s_tick, ly + s_tick, ex1_i + s_tick, ly - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex2_i - s_tick, ly + s_tick, ex2_i + s_tick, ly - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(TextPrimitive((ex1_i + ex2_i) / 2.0, ly + cut_font + 2.0, format_imperial(ew_u, compact=True), font_size=cut_font, fill=st.dim_text_color, layer="DIMENSIONS"))
            # Label vertical step wall of notch
            if 0 < ex2_u < geom.layout.plot_width:
                lx = ex2_i - off_x
                out.append(LinePrimitive(ex2_i, ey1_i, lx - 4.0, ey1_i, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex2_i, ey2_i, lx - 4.0, ey2_i, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(lx, ey1_i, lx, ey2_i, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(lx - s_tick, ey1_i + s_tick, lx + s_tick, ey1_i - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(lx - s_tick, ey2_i + s_tick, lx + s_tick, ey2_i - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(TextPrimitive(lx - 6.0, (ey1_i + ey2_i) / 2.0, format_imperial(eh_u, compact=True), font_size=cut_font, fill=st.dim_text_color, rotate_deg=-90.0, layer="DIMENSIONS"))
            elif 0 < ex1_u < geom.layout.plot_width:
                lx = ex1_i + off_x
                out.append(LinePrimitive(ex1_i, ey1_i, lx + 4.0, ey1_i, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(ex1_i, ey2_i, lx + 4.0, ey2_i, stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(lx, ey1_i, lx, ey2_i, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(lx - s_tick, ey1_i + s_tick, lx + s_tick, ey1_i - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(lx - s_tick, ey2_i + s_tick, lx + s_tick, ey2_i - s_tick, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(TextPrimitive(lx + cut_font + 2.0, (ey1_i + ey2_i) / 2.0, format_imperial(eh_u, compact=True), font_size=cut_font, fill=st.dim_text_color, rotate_deg=-90.0, layer="DIMENSIONS"))

        # Aligned outer dimension chains along angled perimeter walls
        if geom.layout.plot_shape_kind == "non_orthogonal" and geom.layout.plot_polygon and len(geom.layout.plot_polygon) >= 3:
            vec_gate = select_vector_main_gate(geom.layout, st)
            cut_font = max(7.0, dim_font * 0.85)
            s_tick = max(2.5, tick * 0.75)
            for p1_u, p2_u, ux, uy, nx, ny, seg_len_u, is_angled in _iter_plot_edges_u(geom.layout.plot_polygon):
                if not is_angled:
                    continue
                p1_i = (units_to_inches(p1_u[0]), units_to_inches(p1_u[1]))
                p2_i = (units_to_inches(p2_u[0]), units_to_inches(p2_u[1]))
                edge_off = 14.0
                if vec_gate is not None and abs(vec_gate["edge_p1"][0] - p1_u[0]) < 1.0 and abs(vec_gate["edge_p1"][1] - p1_u[1]) < 1.0:
                    edge_off = (st.main_gate_ramp_depth_inches if st.show_main_gate_ramp else 0.0) + 26.0
                lp1 = (p1_i[0] + nx * edge_off, p1_i[1] + ny * edge_off)
                lp2 = (p2_i[0] + nx * edge_off, p2_i[1] + ny * edge_off)
                ext1 = (p1_i[0] + nx * (edge_off + 4.0), p1_i[1] + ny * (edge_off + 4.0))
                ext2 = (p2_i[0] + nx * (edge_off + 4.0), p2_i[1] + ny * (edge_off + 4.0))
                out.append(LinePrimitive(p1_i[0], p1_i[1], ext1[0], ext1[1], stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(p2_i[0], p2_i[1], ext2[0], ext2[1], stroke=st.dim_color, stroke_width=0.5, layer="DIMENSIONS"))
                out.append(LinePrimitive(lp1[0], lp1[1], lp2[0], lp2[1], stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                # Slanted tick marks perpendicular to diagonal edge
                tx_v, ty_v = (ux + nx) * (s_tick * 0.7), (uy + ny) * (s_tick * 0.7)
                out.append(LinePrimitive(lp1[0] - tx_v, lp1[1] - ty_v, lp1[0] + tx_v, lp1[1] + ty_v, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                out.append(LinePrimitive(lp2[0] - tx_v, lp2[1] - ty_v, lp2[0] + tx_v, lp2[1] + ty_v, stroke=st.dim_color, stroke_width=0.7, layer="DIMENSIONS"))
                mx, my = 0.5 * (lp1[0] + lp2[0]) + nx * (cut_font * 0.9), 0.5 * (lp1[1] + lp2[1]) + ny * (cut_font * 0.9)
                out.append(
                    TextPrimitive(
                        mx,
                        my,
                        format_imperial(int(round(seg_len_u)), compact=True),
                        font_size=cut_font,
                        fill=st.dim_text_color,
                        rotate_deg=_upright_angle_deg(ux, uy),
                        layer="DIMENSIONS",
                    )
                )

    return out


def build_room_labels(
    rooms: list[SolvedRoom],
    style: StyleConfig | None = None,
    gate_room_id: str | None = None,
    gate_leaf_len: float = 0.0,
    doors: list[DoorOpening] | None = None,
    windows: list[WindowOpening] | None = None,
    front_edge: str = "bottom",
    gate_span: tuple[float, float] | None = None,
    gate_vec: dict | None = None,
) -> list[TextPrimitive]:
    """Generate centered serif room labels auto-fitted inside clear room boundaries."""
    st = style or StyleConfig()
    out: list[TextPrimitive] = []
    room_map = {rm.id: rm for rm in rooms}
    for r in rooms:
        if r.type == RoomType.STAIRCASE:
            continue
        rx1 = units_to_inches(r.x)
        ry1 = units_to_inches(r.y)
        rx2 = units_to_inches(r.x2)
        ry2 = units_to_inches(r.y2)
        cx = (rx1 + rx2) / 2.0
        cy = (ry1 + ry2) / 2.0
        w_in = units_to_inches(r.width)
        h_in = units_to_inches(r.length)

        rpoly_in = None
        label_target = None
        if r.polygon and len(r.polygon) >= 3:
            cand_poly = _orient_poly(
                Polygon([(units_to_inches(px), units_to_inches(py)) for px, py in r.polygon]),
                1.0,
            )
            if cand_poly.is_valid and not cand_poly.is_empty:
                rpoly_in = cand_poly
                label_target = rpoly_in.buffer(-2.5)
                if label_target.is_empty:
                    label_target = rpoly_in
                # Subtract inward Main Gate leaf sweep polygon when this room hosts a vector gate
                if gate_vec is not None and gate_room_id == r.id and gate_leaf_len > 0.0:
                    gox, goy = units_to_inches(gate_vec["origin"][0]), units_to_inches(gate_vec["origin"][1])
                    gex, gey = units_to_inches(gate_vec["end_pt"][0]), units_to_inches(gate_vec["end_pt"][1])
                    nx, ny = gate_vec["n_vec"]
                    swing_zone = Polygon([
                        (gox, goy),
                        (gex, gey),
                        (gex - nx * (gate_leaf_len + 4.0), gey - ny * (gate_leaf_len + 4.0)),
                        (gox - nx * (gate_leaf_len + 4.0), goy - ny * (gate_leaf_len + 4.0)),
                    ])
                    cleared = label_target.difference(swing_zone)
                    if not cleared.is_empty and cleared.area > label_target.area * 0.2:
                        label_target = max(cleared.geoms, key=lambda g: g.area) if hasattr(cleared, "geoms") else cleared
                pole = _shapely_polylabel(label_target, tolerance=0.5) if _shapely_polylabel is not None else label_target.representative_point()
                cx, cy = float(pole.x), float(pole.y)
                h_slice = label_target.intersection(LineString([(rx1 - 2.0, cy), (rx2 + 2.0, cy)]))
                v_slice = label_target.intersection(LineString([(cx, ry1 - 2.0), (cx, ry2 + 2.0)]))
                if not h_slice.is_empty and h_slice.length > 8.0:
                    w_in = min(w_in, float(h_slice.length))
                if not v_slice.is_empty and v_slice.length > 8.0:
                    h_in = min(h_in, float(v_slice.length))

        # Nudge room labels in compact rooms clear of intruding inward door swings and O.T.S. window tags
        clear_w_in = w_in
        clear_h_in = h_in
        if (doors or windows) and (w_in < 110.0 or h_in < 90.0 or (r.type == RoomType.PORCH and (w_in < 140.0 or h_in < 120.0))):
            clear_x1, clear_x2 = rx1 + 4.0, rx2 - 4.0
            clear_y1, clear_y2 = ry1 + 4.0, ry2 - 4.0
            for d in (doors or ()):
                if d.is_arch or r.id not in d.connected_rooms:
                    continue
                dx1, dy1 = units_to_inches(d.x1), units_to_inches(d.y1)
                dx2, dy2 = units_to_inches(d.x2), units_to_inches(d.y2)
                dw = units_to_inches(d.width)
                if d.opening_direction == "south":
                    sx1, sy1, sx2, sy2 = dx1, dy2, dx2, dy2 + dw
                elif d.opening_direction == "north":
                    sx1, sy1, sx2, sy2 = dx1, dy1 - dw, dx2, dy1
                elif d.opening_direction == "east":
                    sx1, sy1, sx2, sy2 = dx2, dy1, dx2 + dw, dy2
                else:
                    sx1, sy1, sx2, sy2 = dx1 - dw, dy1, dx1, dy2
                ix1, iy1 = max(rx1, sx1), max(ry1, sy1)
                ix2, iy2 = min(rx2, sx2), min(ry2, sy2)
                if ix2 - ix1 <= 4.0 or iy2 - iy1 <= 4.0:
                    continue
                left_free = sx1 - rx1
                right_free = rx2 - sx2
                top_free = sy1 - ry1
                bot_free = ry2 - sy2
                best_horiz = max(left_free, right_free)
                best_vert = max(top_free, bot_free)
                if best_horiz >= best_vert and best_horiz >= 14.0:
                    if right_free >= left_free:
                        clear_x1 = max(clear_x1, sx2 + 2.0)
                    else:
                        clear_x2 = min(clear_x2, sx1 - 2.0)
                elif best_vert >= 12.0:
                    if bot_free >= top_free:
                        clear_y1 = max(clear_y1, sy2 + 2.0)
                    else:
                        clear_y2 = min(clear_y2, sy1 - 2.0)
            for win in (windows or ()):
                if win.room_id == r.id:
                    if win.exterior_or_ots == "exterior":
                        continue
                    other_r = room_map.get(win.exterior_or_ots)
                    if other_r is None or other_r.type != RoomType.OTS:
                        continue
                elif r.type == RoomType.PORCH and win.exterior_or_ots in {r.id, "exterior"}:
                    wx1_chk, wy1_chk = units_to_inches(win.x1), units_to_inches(win.y1)
                    wx2_chk, wy2_chk = units_to_inches(win.x2), units_to_inches(win.y2)
                    if wx2_chk < rx1 - 12.0 or wx1_chk > rx2 + 12.0 or wy2_chk < ry1 - 12.0 or wy1_chk > ry2 + 12.0:
                        continue
                else:
                    continue
                wx1, wy1 = units_to_inches(win.x1), units_to_inches(win.y1)
                wx2, wy2 = units_to_inches(win.x2), units_to_inches(win.y2)
                if (wx2 - wx1) >= (wy2 - wy1):
                    if cy < (wy1 + wy2) / 2.0:
                        clear_y2 = min(clear_y2, wy1 - 12.0)
                    else:
                        clear_y1 = max(clear_y1, wy2 + 12.0)
                else:
                    if cx < (wx1 + wx2) / 2.0:
                        clear_x2 = min(clear_x2, wx1 - 12.0)
                    else:
                        clear_x1 = max(clear_x1, wx2 + 12.0)
            if clear_x2 - clear_x1 >= 14.0:
                cx = (clear_x1 + clear_x2) / 2.0
                clear_w_in = clear_x2 - clear_x1
            if clear_y2 - clear_y1 >= 12.0:
                cy = (clear_y1 + clear_y2) / 2.0
                clear_h_in = clear_y2 - clear_y1

        avail_w = max(16.0, clear_w_in * 0.85)
        lines = r.label.split("\n")
        title_len = len(lines[0]) if lines else 8
        dim_len = max((len(l) for l in lines[1:]), default=title_len)
        height_cap = max(st.base_font_min * 0.85, clear_h_in * 0.25)
        font_sz = min(
            st.base_font_max,
            max(st.base_font_min * 0.9, avail_w / max(1, title_len * 0.58)),
            height_cap,
        )
        dim_sz = min(
            font_sz * 0.95,
            max(st.base_font_min * 0.8, avail_w / max(1, dim_len * 0.56)),
            height_cap * 0.95,
        )

        # Keep front entrance room label clear of inward Main Gate swing arcs on any front_edge
        if gate_room_id is not None and r.id == gate_room_id and gate_leaf_len > 0.0 and rpoly_in is None:
            if front_edge == "bottom":
                clear_h = h_in - min(h_in * 0.65, gate_leaf_len)
                if clear_h >= font_sz * 2.8 and (cy + font_sz * 1.2) > (ry2 - gate_leaf_len):
                    cy = ry1 + clear_h / 2.0
            elif front_edge == "top":
                clear_h = h_in - min(h_in * 0.65, gate_leaf_len)
                if clear_h >= font_sz * 2.8 and (cy - font_sz * 0.8) < (ry1 + gate_leaf_len):
                    cy = ry2 - clear_h / 2.0
            elif front_edge in ("left", "right") and gate_span is not None:
                gs_in, ge_in = gate_span
                top_free = max(0.0, gs_in - ry1)
                bot_free = max(0.0, ry2 - ge_in)
                if top_free >= font_sz * 2.6 or bot_free >= font_sz * 2.6:
                    cy = (ry1 + gs_in) / 2.0 if top_free >= bot_free else (ge_in + ry2) / 2.0
                else:
                    clear_w = w_in - min(w_in * 0.65, gate_leaf_len)
                    if clear_w >= font_sz * 3.0:
                        cx = (rx2 - clear_w / 2.0) if front_edge == "left" else (rx1 + clear_w / 2.0)

        # Ensure full 2-line text bounding box fits inside tapered/polygonal rooms without touching sloped walls or gate swing
        if rpoly_in is not None:
            safe_poly = rpoly_in.buffer(-2.5)
            if safe_poly.is_empty:
                safe_poly = rpoly_in
            fit_polys = [label_target] if (label_target is not None and not label_target.is_empty) else []
            fit_polys.append(safe_poly)
            best_fit: tuple[float, float, float] | None = None
            for target_p in fit_polys:
                for scale in (1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.42):
                    tw = max(title_len * font_sz * 0.62, (dim_len * dim_sz * 0.58 if len(lines) > 1 else 0.0)) * scale
                    top_h = font_sz * 1.15 * scale
                    bot_h = (font_sz * 1.15 + dim_sz * 0.35 if len(lines) > 1 else font_sz * 0.55) * scale
                    for dy_off in (0.0, 5.0, 10.0, 16.0, -5.0, -10.0):
                        for dx_off in (0.0, -6.0, -12.0, 6.0, 12.0):
                            tx, ty = cx + dx_off, cy + dy_off
                            tbox = box(tx - 0.5 * tw, ty - top_h, tx + 0.5 * tw, ty + bot_h)
                            if target_p.covers(tbox):
                                best_fit = (scale, tx, ty)
                                break
                        if best_fit is not None:
                            break
                    if best_fit is not None:
                        break
                if best_fit is not None:
                    break
            if best_fit is not None:
                sc_fit, cx, cy = best_fit
                font_sz *= sc_fit
                dim_sz *= sc_fit

        rotate_deg = 0.0
        est_tw = max(title_len * font_sz * 0.62, (dim_len * dim_sz * 0.58 if len(lines) > 1 else 0.0))
        if rpoly_in is None:
            pad_in = 14.0 if clear_w_in > 40.0 else 5.0
            max_h_width = max(12.0, clear_w_in - pad_in)
            if est_tw > max_h_width:
                if clear_h_in > clear_w_in * 1.55:
                    # Auto-rotate narrow vertical room labels -90° so text never crosses vertical walls
                    rotate_deg = -90.0
                    v_avail_w = max(16.0, clear_h_in * 0.85)
                    v_height_cap = max(3.8, clear_w_in * 0.28)
                    font_sz = min(
                        st.base_font_max,
                        max(st.base_font_min * 0.85, v_avail_w / max(1, title_len * 0.58)),
                        v_height_cap,
                    )
                    dim_sz = min(
                        font_sz * 0.95,
                        max(st.base_font_min * 0.75, v_avail_w / max(1, dim_len * 0.56)),
                        v_height_cap * 0.95,
                    )
                    v_tw = max(title_len * font_sz * 0.62, (dim_len * dim_sz * 0.58 if len(lines) > 1 else 0.0))
                    if v_tw > max(12.0, clear_h_in - 5.0):
                        v_sc = max(0.55, (clear_h_in - 5.0) / max(1.0, v_tw))
                        font_sz *= v_sc
                        dim_sz *= v_sc
                else:
                    h_sc = max(0.55, max_h_width / max(1.0, est_tw))
                    font_sz *= h_sc
                    dim_sz *= h_sc

        if rotate_deg != 0.0:
            if len(lines) == 1:
                out.append(TextPrimitive(cx, cy, lines[0], font_size=font_sz, fill=st.label_color, rotate_deg=rotate_deg, layer="LABELS"))
            else:
                out.append(TextPrimitive(cx + font_sz * 0.55, cy, lines[0], font_size=font_sz, fill=st.label_color, rotate_deg=rotate_deg, layer="LABELS"))
                out.append(TextPrimitive(cx - dim_sz * 0.65, cy, lines[1], font_size=dim_sz, fill=st.label_color, rotate_deg=rotate_deg, layer="LABELS"))
        elif len(lines) == 1:
            out.append(TextPrimitive(cx, cy + font_sz * 0.35, lines[0], font_size=font_sz, fill=st.label_color, layer="LABELS"))
        else:
            out.append(TextPrimitive(cx, cy - font_sz * 0.25, lines[0], font_size=font_sz, fill=st.label_color, layer="LABELS"))
            out.append(TextPrimitive(cx, cy + font_sz * 1.0, lines[1], font_size=dim_sz, fill=st.label_color, layer="LABELS"))

    return out


def build_extra_cad_symbols(
    geom: GeometryModel,
    style: StyleConfig | None = None,
) -> list[LinePrimitive | ArcPrimitive | TextPrimitive]:
    """Generate O.T.S. cross dashes, front Main Gate + driveway ramp, optional title, and area footer."""
    st = style or StyleConfig()
    out: list[LinePrimitive | ArcPrimitive | TextPrimitive] = []
    pw = units_to_inches(geom.layout.plot_width)
    pl = units_to_inches(geom.layout.plot_length)

    for r in geom.layout.rooms:
        if r.type == RoomType.OTS:
            x1 = units_to_inches(r.x) + 4.0
            y1 = units_to_inches(r.y) + 4.0
            x2 = units_to_inches(r.x2) - 4.0
            y2 = units_to_inches(r.y2) - 4.0
            if x2 > x1 and y2 > y1:
                out.append(LinePrimitive(x1, y1, x2, y2, stroke=st.ots_cross_color, stroke_width=st.ots_cross_width, dasharray="4,4", layer="EXTRAS"))
                out.append(LinePrimitive(x1, y2, x2, y1, stroke=st.ots_cross_color, stroke_width=st.ots_cross_width, dasharray="4,4", layer="EXTRAS"))

    if geom.layout.title:
        title_font = min(st.title_font_max, max(st.title_font_min, min(pw, pl) * 0.04))
        title_y = -42.0
        if st.show_main_gate and geom.layout.front_edge == "top":
            title_y = -(st.main_gate_ramp_depth_inches if st.show_main_gate_ramp else 0.0) - 48.0
        out.append(
            TextPrimitive(
                pw / 2.0,
                title_y,
                geom.layout.title.upper(),
                font_size=title_font,
                fill=st.label_color,
                bold=True,
                layer="EXTRAS",
            )
        )

    extra_footer_drop = _add_main_gate_and_ramp(geom, st, out)

    if geom.layout.plot_polygon and len(geom.layout.plot_polygon) >= 3:
        poly_ft = Polygon(
            [(units_to_inches(x) / 12.0, units_to_inches(y) / 12.0) for x, y in geom.layout.plot_polygon]
        )
        area_sqft = int(round(poly_ft.area)) if (poly_ft.is_valid and poly_ft.area > 0) else units_to_sqft(geom.layout.plot_width, geom.layout.plot_length)
    else:
        area_sqft = units_to_sqft(geom.layout.plot_width, geom.layout.plot_length)
    footer_font = min(st.footer_font_max, max(st.footer_font_min, min(pw, pl) * 0.03))
    out.append(
        TextPrimitive(
            pw / 2.0,
            pl + st.footer_base_offset_inches + extra_footer_drop,
            st.area_footer_template.format(area_sqft=area_sqft, floor=geom.layout.floor.upper()),
            font_size=footer_font,
            fill=st.label_color,
            bold=True,
            layer="EXTRAS",
        )
    )
    return out


def _select_main_gate_geometry(
    geom: GeometryModel,
    st: StyleConfig,
) -> tuple[SolvedRoom, float, float, float, float, float, float, float | None] | None:
    """Resolve front Main Gate room and (gs, ge, anchor, gate_w, leaf_len, pillar, cavity_d) in inches."""
    gate_units = select_main_gate_placement_units(geom.layout, st)
    if gate_units is None:
        return None
    gate_room, gs_u, ge_u, gate_w_u, pillar_u, anchor_u, cavity_u = gate_units
    anchor = units_to_inches(anchor_u)
    cavity_in = units_to_inches(cavity_u) if cavity_u is not None else None
    gate_w = units_to_inches(gate_w_u)
    return (
        gate_room,
        units_to_inches(gs_u),
        units_to_inches(ge_u),
        anchor,
        gate_w,
        gate_w / 2.0,
        units_to_inches(pillar_u),
        cavity_in,
    )


def _add_main_gate_and_ramp(
    geom: GeometryModel,
    st: StyleConfig,
    out: list[LinePrimitive | ArcPrimitive | TextPrimitive],
) -> float:
    """Draw Main Gate (pillars + inward swing) and Ramp on any `front_edge` or slanted wall."""
    vec_gate = select_vector_main_gate(geom.layout, st)
    if vec_gate is not None:
        ox, oy = units_to_inches(vec_gate["origin"][0]), units_to_inches(vec_gate["origin"][1])
        ux, uy = vec_gate["u_vec"]
        nx, ny = vec_gate["n_vec"]
        ix, iy = -nx, -ny
        gate_w = units_to_inches(vec_gate["gate_w_u"])
        leaf_len = gate_w * 0.5
        pillar = units_to_inches(vec_gate["pillar_u"])

        def _pt(t: float, out_d: float) -> tuple[float, float]:
            return (ox + ux * t + nx * out_d, oy + uy * t + ny * out_d)

        # Two boundary pillars flanking the gate opening
        for t0, t1 in ((-pillar, 0.0), (gate_w, gate_w + pillar)):
            c00 = _pt(t0, 0.0)
            c10 = _pt(t1, 0.0)
            c11 = _pt(t1, -pillar)
            c01 = _pt(t0, -pillar)
            for a, b in ((c00, c10), (c10, c11), (c11, c01), (c01, c00)):
                out.append(LinePrimitive(a[0], a[1], b[0], b[1], stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))

        # Double-leaf inward gate swing arcs (cross product ensures valid Y-down SVG sweep direction)
        cross = ux * iy - uy * ix
        sweep_1 = 0 if cross > 0 else 1
        sweep_2 = 1 if cross > 0 else 0
        h1 = _pt(0.0, 0.0)
        tip1 = _pt(0.0, -leaf_len)
        mid_pt = _pt(leaf_len, 0.0)
        h2 = _pt(gate_w, 0.0)
        tip2 = _pt(gate_w, -leaf_len)

        out.append(LinePrimitive(h1[0], h1[1], tip1[0], tip1[1], stroke=st.main_gate_arc_color, stroke_width=st.door_leaf_width, layer="DOORS"))
        out.append(ArcPrimitive(center_x=h1[0], center_y=h1[1], start_x=tip1[0], start_y=tip1[1], end_x=mid_pt[0], end_y=mid_pt[1], radius=leaf_len, sweep_flag=sweep_1, stroke=st.main_gate_arc_color, stroke_width=st.door_arc_width, layer="DOORS"))
        out.append(LinePrimitive(h2[0], h2[1], tip2[0], tip2[1], stroke=st.main_gate_arc_color, stroke_width=st.door_leaf_width, layer="DOORS"))
        out.append(ArcPrimitive(center_x=h2[0], center_y=h2[1], start_x=tip2[0], start_y=tip2[1], end_x=mid_pt[0], end_y=mid_pt[1], radius=leaf_len, sweep_flag=sweep_2, stroke=st.main_gate_arc_color, stroke_width=st.door_arc_width, layer="DOORS"))

        deg = _upright_angle_deg(ux, uy)
        ramp_d = 0.0
        if st.show_main_gate_ramp and st.main_gate_ramp_depth_inches > 0:
            ramp_d = st.main_gate_ramp_depth_inches
            r00, r10 = _pt(0.0, 0.0), _pt(gate_w, 0.0)
            r01, r11 = _pt(0.0, ramp_d), _pt(gate_w, ramp_d)
            out.append(LinePrimitive(r00[0], r00[1], r01[0], r01[1], stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))
            out.append(LinePrimitive(r10[0], r10[1], r11[0], r11[1], stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))
            out.append(LinePrimitive(r01[0], r01[1], r11[0], r11[1], stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))

            step = max(4.0, st.main_gate_ramp_step_inches)
            dist = step
            while dist < ramp_d - 2.0:
                s0, s1 = _pt(1.5, dist), _pt(gate_w - 1.5, dist)
                out.append(LinePrimitive(s0[0], s0[1], s1[0], s1[1], stroke=st.main_gate_ramp_color, stroke_width=0.45, dasharray="3,3", layer="EXTRAS"))
                dist += step

            arr_s = _pt(leaf_len, ramp_d - 4.0)
            arr_e = _pt(leaf_len, 4.0)
            hl = _pt(leaf_len - 3.5, 10.0)
            hr = _pt(leaf_len + 3.5, 10.0)
            out.append(LinePrimitive(arr_s[0], arr_s[1], arr_e[0], arr_e[1], stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))
            out.append(LinePrimitive(hl[0], hl[1], arr_e[0], arr_e[1], stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))
            out.append(LinePrimitive(hr[0], hr[1], arr_e[0], arr_e[1], stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))

            ramp_font = min(8.0, max(5.5, gate_w * 0.07))
            ramp_dx = max(11.0, gate_w * 0.22)
            parts = st.main_gate_ramp_label.split(None, 1)
            if len(parts) == 2:
                rl = _pt(leaf_len - ramp_dx, ramp_d * 0.5)
                rr = _pt(leaf_len + ramp_dx, ramp_d * 0.5)
                out.append(TextPrimitive(rl[0], rl[1], parts[0], font_size=ramp_font, fill=st.main_gate_color, rotate_deg=deg, bold=True, layer="LABELS"))
                out.append(TextPrimitive(rr[0], rr[1], parts[1], font_size=ramp_font, fill=st.main_gate_color, rotate_deg=deg, bold=True, layer="LABELS"))
            else:
                rm = _pt(leaf_len, ramp_d * 0.5)
                out.append(TextPrimitive(rm[0], rm[1], st.main_gate_ramp_label, font_size=ramp_font, fill=st.main_gate_color, rotate_deg=deg, bold=True, layer="LABELS"))

        gate_font = min(9.5, max(6.5, gate_w * 0.08))
        lbl = _pt(leaf_len, ramp_d + 13.0)
        out.append(TextPrimitive(lbl[0], lbl[1], st.main_gate_label, font_size=gate_font, fill=st.label_color, rotate_deg=deg, bold=True, layer="LABELS"))
        return (ramp_d + st.footer_gate_clearance_inches) if ny > 0.35 else 0.0

    gate_geom = _select_main_gate_geometry(geom, st)
    if gate_geom is None:
        return 0.0

    gate_room, gs, ge, anchor, gate_w, leaf_len, pillar, cavity_in = gate_geom
    effective_ramp_d = (
        min(st.main_gate_ramp_depth_inches, max(10.0, cavity_in - 16.0))
        if cavity_in is not None
        else st.main_gate_ramp_depth_inches
    )
    fe = geom.layout.front_edge
    mid_pos = (gs + ge) / 2.0

    if fe in ("top", "bottom"):
        rx1 = units_to_inches(gate_room.x)
        rx2 = units_to_inches(gate_room.x2)
        inward_sign = 1.0 if fe == "top" else -1.0
        outward_sign = -inward_sign
        py_in = anchor + inward_sign * pillar
        gy = anchor

        p_l = max(rx1, gs - pillar)
        p_r = min(rx2, ge + pillar)
        for px1, px2 in ((p_l, gs), (ge, p_r)):
            if px2 - px1 > 0.5:
                y_lo, y_hi = min(gy, py_in), max(gy, py_in)
                out.append(LinePrimitive(px1, y_lo, px2, y_lo, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))
                out.append(LinePrimitive(px1, y_hi, px2, y_hi, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))
                out.append(LinePrimitive(px1, y_lo, px1, y_hi, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))
                out.append(LinePrimitive(px2, y_lo, px2, y_hi, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))

        tip_y = gy + inward_sign * leaf_len
        out.append(LinePrimitive(gs, gy, gs, tip_y, stroke=st.main_gate_arc_color, stroke_width=st.door_leaf_width, layer="DOORS"))
        out.append(
            ArcPrimitive(
                center_x=gs,
                center_y=gy,
                start_x=gs,
                start_y=tip_y,
                end_x=mid_pos,
                end_y=gy,
                radius=leaf_len,
                sweep_flag=0 if fe == "top" else 1,
                stroke=st.main_gate_arc_color,
                stroke_width=st.door_arc_width,
                layer="DOORS",
            )
        )
        out.append(LinePrimitive(ge, gy, ge, tip_y, stroke=st.main_gate_arc_color, stroke_width=st.door_leaf_width, layer="DOORS"))
        out.append(
            ArcPrimitive(
                center_x=ge,
                center_y=gy,
                start_x=ge,
                start_y=tip_y,
                end_x=mid_pos,
                end_y=gy,
                radius=leaf_len,
                sweep_flag=1 if fe == "top" else 0,
                stroke=st.main_gate_arc_color,
                stroke_width=st.door_arc_width,
                layer="DOORS",
            )
        )

        ramp_d = 0.0
        if st.show_main_gate_ramp and effective_ramp_d > 0:
            ramp_d = effective_ramp_d
            ry_end = gy + outward_sign * ramp_d
            out.append(LinePrimitive(gs, gy, gs, ry_end, stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))
            out.append(LinePrimitive(ge, gy, ge, ry_end, stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))
            out.append(LinePrimitive(gs, ry_end, ge, ry_end, stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))

            step = max(4.0, st.main_gate_ramp_step_inches)
            dist = step
            while dist < ramp_d - 2.0:
                yl = gy + outward_sign * dist
                out.append(LinePrimitive(gs + 1.5, yl, ge - 1.5, yl, stroke=st.main_gate_ramp_color, stroke_width=0.45, dasharray="3,3", layer="EXTRAS"))
                dist += step

            arr_y1 = ry_end - outward_sign * 4.0
            arr_y2 = gy + outward_sign * 4.0
            out.append(LinePrimitive(mid_pos, arr_y1, mid_pos, arr_y2, stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))
            head_y = arr_y2 + outward_sign * 6.0
            out.append(LinePrimitive(mid_pos - 3.5, head_y, mid_pos, arr_y2, stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))
            out.append(LinePrimitive(mid_pos + 3.5, head_y, mid_pos, arr_y2, stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))

            ramp_font = min(8.0, max(5.5, gate_w * 0.07))
            ramp_mid_y = (gy + ry_end) / 2.0 + ramp_font * 0.35
            ramp_lbl_dx = max(11.0, gate_w * 0.20)
            parts = st.main_gate_ramp_label.split(None, 1)
            if len(parts) == 2:
                out.append(TextPrimitive(mid_pos - ramp_lbl_dx, ramp_mid_y, parts[0], font_size=ramp_font, fill=st.main_gate_color, bold=True, layer="LABELS"))
                out.append(TextPrimitive(mid_pos + ramp_lbl_dx, ramp_mid_y, parts[1], font_size=ramp_font, fill=st.main_gate_color, bold=True, layer="LABELS"))
            else:
                out.append(TextPrimitive(mid_pos - ramp_lbl_dx, ramp_mid_y, st.main_gate_ramp_label, font_size=ramp_font, fill=st.main_gate_color, bold=True, layer="LABELS"))
        else:
            arr_out = gy + outward_sign * 10.0
            arr_in = gy + inward_sign * 8.0
            out.append(LinePrimitive(mid_pos, arr_out, mid_pos, arr_in, stroke=st.main_gate_color, stroke_width=0.9, layer="SYMBOLS"))
            out.append(LinePrimitive(mid_pos - 3.5, arr_in - inward_sign * 6.0, mid_pos, arr_in, stroke=st.main_gate_color, stroke_width=0.9, layer="SYMBOLS"))
            out.append(LinePrimitive(mid_pos + 3.5, arr_in - inward_sign * 6.0, mid_pos, arr_in, stroke=st.main_gate_color, stroke_width=0.9, layer="SYMBOLS"))

        gate_font = min(9.5, max(6.5, gate_w * 0.08))
        label_y = gy + outward_sign * (ramp_d + 13.0)
        if cavity_in is not None:
            ext_t_in = units_to_inches(geom.layout.external_wall_thickness)
            plot_l_in = units_to_inches(geom.layout.plot_length)
            if fe == "top" and -ext_t_in <= label_y <= ext_t_in + 6.0:
                label_y = -13.0
            elif fe == "bottom" and (plot_l_in - ext_t_in - 6.0) <= label_y <= (plot_l_in + ext_t_in):
                label_y = plot_l_in + 13.0
        out.append(TextPrimitive(mid_pos, label_y, st.main_gate_label, font_size=gate_font, fill=st.label_color, bold=True, layer="LABELS"))
        return (ramp_d + st.footer_gate_clearance_inches) if fe == "bottom" else 0.0

    # Vertical front_edge ("left" or "right")
    ry1 = units_to_inches(gate_room.y)
    ry2 = units_to_inches(gate_room.y2)
    inward_sign = 1.0 if fe == "left" else -1.0
    outward_sign = -inward_sign
    gx = anchor
    px_in = anchor + inward_sign * pillar

    p_t = max(ry1, gs - pillar)
    p_b = min(ry2, ge + pillar)
    for py1, py2 in ((p_t, gs), (ge, p_b)):
        if py2 - py1 > 0.5:
            x_lo, x_hi = min(gx, px_in), max(gx, px_in)
            out.append(LinePrimitive(x_lo, py1, x_hi, py1, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))
            out.append(LinePrimitive(x_lo, py2, x_hi, py2, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))
            out.append(LinePrimitive(x_lo, py1, x_lo, py2, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))
            out.append(LinePrimitive(x_hi, py1, x_hi, py2, stroke=st.main_gate_color, stroke_width=1.1, layer="SYMBOLS"))

    tip_x = gx + inward_sign * leaf_len
    out.append(LinePrimitive(gx, gs, tip_x, gs, stroke=st.main_gate_arc_color, stroke_width=st.door_leaf_width, layer="DOORS"))
    out.append(
        ArcPrimitive(
            center_x=gx,
            center_y=gs,
            start_x=tip_x,
            start_y=gs,
            end_x=gx,
            end_y=mid_pos,
            radius=leaf_len,
            sweep_flag=1 if fe == "left" else 0,
            stroke=st.main_gate_arc_color,
            stroke_width=st.door_arc_width,
            layer="DOORS",
        )
    )
    out.append(LinePrimitive(gx, ge, tip_x, ge, stroke=st.main_gate_arc_color, stroke_width=st.door_leaf_width, layer="DOORS"))
    out.append(
        ArcPrimitive(
            center_x=gx,
            center_y=ge,
            start_x=tip_x,
            start_y=ge,
            end_x=gx,
            end_y=mid_pos,
            radius=leaf_len,
            sweep_flag=0 if fe == "left" else 1,
            stroke=st.main_gate_arc_color,
            stroke_width=st.door_arc_width,
            layer="DOORS",
        )
    )

    ramp_d = 0.0
    if st.show_main_gate_ramp and effective_ramp_d > 0:
        ramp_d = effective_ramp_d
        rx_end = gx + outward_sign * ramp_d
        out.append(LinePrimitive(gx, gs, rx_end, gs, stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))
        out.append(LinePrimitive(gx, ge, rx_end, ge, stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))
        out.append(LinePrimitive(rx_end, gs, rx_end, ge, stroke=st.main_gate_color, stroke_width=0.9, layer="EXTRAS"))

        step = max(4.0, st.main_gate_ramp_step_inches)
        dist = step
        while dist < ramp_d - 2.0:
            xl = gx + outward_sign * dist
            out.append(LinePrimitive(xl, gs + 1.5, xl, ge - 1.5, stroke=st.main_gate_ramp_color, stroke_width=0.45, dasharray="3,3", layer="EXTRAS"))
            dist += step

        arr_x1 = rx_end - outward_sign * 4.0
        arr_x2 = gx + outward_sign * 4.0
        out.append(LinePrimitive(arr_x1, mid_pos, arr_x2, mid_pos, stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))
        head_x = arr_x2 + outward_sign * 6.0
        out.append(LinePrimitive(head_x, mid_pos - 3.5, arr_x2, mid_pos, stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))
        out.append(LinePrimitive(head_x, mid_pos + 3.5, arr_x2, mid_pos, stroke=st.main_gate_color, stroke_width=0.95, layer="SYMBOLS"))

        ramp_font = min(8.0, max(5.5, gate_w * 0.07))
        ramp_mid_x = (gx + rx_end) / 2.0
        ramp_lbl_dy = max(12.0, gate_w * 0.22)
        parts = st.main_gate_ramp_label.split(None, 1)
        if len(parts) == 2:
            out.append(TextPrimitive(ramp_mid_x, mid_pos - ramp_lbl_dy, parts[0], font_size=ramp_font, fill=st.main_gate_color, rotate_deg=-90.0, bold=True, layer="LABELS"))
            out.append(TextPrimitive(ramp_mid_x, mid_pos + ramp_lbl_dy, parts[1], font_size=ramp_font, fill=st.main_gate_color, rotate_deg=-90.0, bold=True, layer="LABELS"))
        else:
            out.append(TextPrimitive(ramp_mid_x, mid_pos, st.main_gate_ramp_label, font_size=ramp_font, fill=st.main_gate_color, rotate_deg=-90.0, bold=True, layer="LABELS"))
    else:
        arr_out = gx + outward_sign * 10.0
        arr_in = gx + inward_sign * 8.0
        out.append(LinePrimitive(arr_out, mid_pos, arr_in, mid_pos, stroke=st.main_gate_color, stroke_width=0.9, layer="SYMBOLS"))
        out.append(LinePrimitive(arr_in - inward_sign * 6.0, mid_pos - 3.5, arr_in, mid_pos, stroke=st.main_gate_color, stroke_width=0.9, layer="SYMBOLS"))
        out.append(LinePrimitive(arr_in - inward_sign * 6.0, mid_pos + 3.5, arr_in, mid_pos, stroke=st.main_gate_color, stroke_width=0.9, layer="SYMBOLS"))

    gate_font = min(9.5, max(6.5, gate_w * 0.08))
    label_x = gx + outward_sign * (ramp_d + 13.0)
    if cavity_in is not None:
        ext_t_in = units_to_inches(geom.layout.external_wall_thickness)
        plot_w_in = units_to_inches(geom.layout.plot_width)
        if fe == "left" and -ext_t_in <= label_x <= ext_t_in + 6.0:
            label_x = -13.0
        elif fe == "right" and (plot_w_in - ext_t_in - 6.0) <= label_x <= (plot_w_in + ext_t_in):
            label_x = plot_w_in + 13.0
    out.append(
        TextPrimitive(
            label_x,
            mid_pos,
            st.main_gate_label,
            font_size=gate_font,
            fill=st.label_color,
            rotate_deg=-90.0,
            bold=True,
            layer="LABELS",
        )
    )
    return 0.0


def build_all_symbols(
    geom: GeometryModel,
    style: StyleConfig | None = None,
    show_tags: bool = True,
) -> SymbolBundle:
    """Assemble complete symbol layers from a finalized GeometryModel."""
    st = style or StyleConfig()
    vec_gate = select_vector_main_gate(geom.layout, st)
    if vec_gate is not None:
        gate_room_id = vec_gate["room"].id
        gate_leaf_len = units_to_inches(vec_gate["gate_w_u"]) * 0.5
        gate_span = None
    else:
        gate_geom = _select_main_gate_geometry(geom, st)
        gate_room_id = gate_geom[0].id if gate_geom is not None else None
        gate_leaf_len = gate_geom[5] if gate_geom is not None else 0.0
        gate_span = (gate_geom[1], gate_geom[2]) if gate_geom is not None else None
    room_map = {r.id: r for r in geom.layout.rooms}
    return SymbolBundle(
        doors=build_door_symbols(geom.doors, style=st, show_tags=show_tags, room_map=room_map),
        windows=build_window_symbols(geom.windows, style=st, show_tags=show_tags, room_map=room_map),
        stairs=build_staircase_symbols(geom.layout.rooms, geom.layout.staircases, style=st),
        dimensions=build_dimension_lines(geom, style=st),
        labels=build_room_labels(
            geom.layout.rooms,
            style=st,
            gate_room_id=gate_room_id,
            gate_leaf_len=gate_leaf_len,
            doors=geom.doors,
            windows=geom.windows,
            front_edge=geom.layout.front_edge,
            gate_span=gate_span,
            gate_vec=vec_gate,
        ),
        extras=build_extra_cad_symbols(geom, style=st),
    )


# ==============================================================================
# SVG RENDERER
# ==============================================================================

class SVGRenderer:
    """Renders finalized CAD geometry and symbols into clean vector SVG."""

    def __init__(self, style: StyleConfig | None = None) -> None:
        self.style = style or StyleConfig()

    def render(self, artifacts: GeometryArtifacts, symbols: SymbolBundle) -> draw.Drawing:
        st = self.style
        geom = artifacts.model
        pw = units_to_inches(geom.layout.plot_width)
        pl = units_to_inches(geom.layout.plot_length)

        gate_pad = (
            (st.main_gate_ramp_depth_inches if st.show_main_gate_ramp else 0.0)
            + st.footer_base_offset_inches
            + st.footer_gate_clearance_inches
            + 20.0
            if st.show_main_gate
            else st.min_padding_inches
        )
        padding = min(
            st.max_padding_inches,
            max(st.min_padding_inches, gate_pad, max(pw, pl) * st.padding_factor),
        )
        total_w = pw + 2.0 * padding
        total_h = pl + 2.0 * padding
        canvas_w = total_w * st.scale_px_per_inch
        canvas_h = total_h * st.scale_px_per_inch

        d = draw.Drawing(
            canvas_w,
            canvas_h,
            origin=(-padding, -padding),
            viewBox=f"{-padding} {-padding} {total_w} {total_h}",
        )

        # Layer 1: Pure paper background
        d.append(draw.Rectangle(-padding, -padding, total_w, total_h, fill=st.paper_color))

        # Layer 2: Shapely-merged hollow CAD walls (holes preserved)
        for poly in artifacts.wall_solid_polygons:
            if len(poly.exterior) < 3:
                continue
            path = draw.Path(
                fill=st.wall_fill_color,
                fill_rule="evenodd",
                stroke=st.wall_stroke_color,
                stroke_width=st.wall_stroke_width,
                stroke_linejoin="miter",
            )
            _append_ring(path, poly.exterior)
            for hole in poly.interiors:
                if len(hole) >= 3:
                    _append_ring(path, hole)
            d.append(path)

        # Dashed threshold / overhang walls
        for w in geom.walls:
            if not w.is_dashed:
                continue
            if w.orientation == "angled" and w.p1 is not None and w.p2 is not None:
                d.append(
                    draw.Line(
                        units_to_inches(w.p1[0]),
                        units_to_inches(w.p1[1]),
                        units_to_inches(w.p2[0]),
                        units_to_inches(w.p2[1]),
                        stroke=st.dashed_wall_color,
                        stroke_width=st.dashed_wall_width,
                        stroke_dasharray=st.dashed_wall_pattern,
                    )
                )
                continue
            x1 = units_to_inches(w.x1)
            y1 = units_to_inches(w.y1)
            x2 = units_to_inches(w.x2)
            y2 = units_to_inches(w.y2)
            if w.orientation == "horizontal":
                ym = (y1 + y2) / 2.0
                d.append(
                    draw.Line(
                        x1, ym, x2, ym,
                        stroke=st.dashed_wall_color,
                        stroke_width=st.dashed_wall_width,
                        stroke_dasharray=st.dashed_wall_pattern,
                    )
                )
            else:
                xm = (x1 + x2) / 2.0
                d.append(
                    draw.Line(
                        xm, y1, xm, y2,
                        stroke=st.dashed_wall_color,
                        stroke_width=st.dashed_wall_width,
                        stroke_dasharray=st.dashed_wall_pattern,
                    )
                )

        # Layers 3..7: Symbol primitives
        for prim in (
            symbols.extras
            + symbols.stairs
            + symbols.windows
            + symbols.doors
            + symbols.dimensions
            + symbols.labels
        ):
            self._append_primitive(d, prim, st.font_family)

        return d

    @staticmethod
    def _append_primitive(
        d: draw.Drawing,
        prim: LinePrimitive | ArcPrimitive | TextPrimitive,
        font_family: str,
    ) -> None:
        if isinstance(prim, LinePrimitive):
            kwargs = {"stroke": prim.stroke, "stroke_width": prim.stroke_width}
            if prim.dasharray:
                kwargs["stroke_dasharray"] = prim.dasharray
            d.append(draw.Line(prim.x1, prim.y1, prim.x2, prim.y2, **kwargs))
        elif isinstance(prim, ArcPrimitive):
            path = draw.Path(fill="none", stroke=prim.stroke, stroke_width=prim.stroke_width)
            path.M(prim.start_x, prim.start_y)
            path.A(prim.radius, prim.radius, 0, 0, prim.sweep_flag, prim.end_x, prim.end_y)
            d.append(path)
        elif isinstance(prim, TextPrimitive):
            kwargs = {
                "fill": prim.fill,
                "text_anchor": prim.anchor,
                "font_family": font_family,
            }
            if prim.bold:
                kwargs["font_weight"] = "bold"
            if abs(prim.rotate_deg) > 1e-3:
                kwargs["transform"] = f"rotate({prim.rotate_deg}, {prim.x}, {prim.y})"
            d.append(draw.Text(prim.text, prim.font_size, prim.x, prim.y, **kwargs))


def _append_ring(path: draw.Path, ring: list[tuple[float, float]]) -> None:
    path.M(ring[0][0], ring[0][1])
    for x, y in ring[1:]:
        path.L(x, y)
    path.Z()


# ==============================================================================
# DXF RENDERER
# ==============================================================================

class DXFRenderer:
    """Exports GeometryArtifacts and SymbolBundle to an AutoCAD R2010 DXF document."""

    def __init__(self, style: StyleConfig | None = None) -> None:
        self.style = style or StyleConfig()

    def build_document(
        self,
        artifacts: GeometryArtifacts,
        symbols: SymbolBundle | None = None,
    ) -> ezdxf.document.Drawing:
        doc = ezdxf.new(dxfversion="R2010")
        msp = doc.modelspace()
        geom = artifacts.model
        sym = symbols or build_all_symbols(geom, style=self.style)
        pl = units_to_inches(geom.layout.plot_length)

        for lname, color in self.style.dxf_layer_colors.items():
            if lname not in doc.layers:
                doc.layers.add(lname, color=color)

        def _pt(x_in: float, y_in: float) -> tuple[float, float]:
            return (x_in, pl - y_in)

        # Solid wall polygons (exterior + inner hole loops)
        for poly in artifacts.wall_solid_polygons:
            if len(poly.exterior) >= 3:
                msp.add_lwpolyline([_pt(x, y) for x, y in poly.exterior], close=True, dxfattribs={"layer": "WALLS"})
            for hole in poly.interiors:
                if len(hole) >= 3:
                    msp.add_lwpolyline([_pt(x, y) for x, y in hole], close=True, dxfattribs={"layer": "WALLS"})

        # Dashed threshold walls
        for w in geom.walls:
            if not w.is_dashed:
                continue
            if w.orientation == "angled" and w.p1 is not None and w.p2 is not None:
                msp.add_line(
                    _pt(units_to_inches(w.p1[0]), units_to_inches(w.p1[1])),
                    _pt(units_to_inches(w.p2[0]), units_to_inches(w.p2[1])),
                    dxfattribs={"layer": "WALLS"},
                )
                continue
            x1, y1 = units_to_inches(w.x1), units_to_inches(w.y1)
            x2, y2 = units_to_inches(w.x2), units_to_inches(w.y2)
            if w.orientation == "horizontal":
                ym = (y1 + y2) / 2.0
                msp.add_line(_pt(x1, ym), _pt(x2, ym), dxfattribs={"layer": "WALLS"})
            else:
                xm = (x1 + x2) / 2.0
                msp.add_line(_pt(xm, y1), _pt(xm, y2), dxfattribs={"layer": "WALLS"})

        # Export all SymbolBundle primitives (doors, windows, stairs, dimensions, labels, extras)
        for prim in (
            sym.extras
            + sym.stairs
            + sym.windows
            + sym.doors
            + sym.dimensions
            + sym.labels
        ):
            layer = prim.layer if prim.layer in self.style.dxf_layer_colors else "SYMBOLS"
            if isinstance(prim, LinePrimitive):
                msp.add_line(_pt(prim.x1, prim.y1), _pt(prim.x2, prim.y2), dxfattribs={"layer": layer})
            elif isinstance(prim, ArcPrimitive):
                cx, cy = _pt(prim.center_x, prim.center_y)
                sx, sy = _pt(prim.start_x, prim.start_y)
                ex, ey = _pt(prim.end_x, prim.end_y)
                a1 = math.degrees(math.atan2(sy - cy, sx - cx)) % 360.0
                a2 = math.degrees(math.atan2(ey - cy, ex - cx)) % 360.0
                # SVG sweep_flag=1 in Y-down corresponds to clockwise in Y-up (swap angles for CCW DXF arc)
                start_a, end_a = (a2, a1) if prim.sweep_flag == 1 else (a1, a2)
                msp.add_arc(
                    (cx, cy),
                    radius=prim.radius,
                    start_angle=start_a,
                    end_angle=end_a,
                    dxfattribs={"layer": layer},
                )
            elif isinstance(prim, TextPrimitive):
                msp.add_text(
                    prim.text,
                    dxfattribs={
                        "layer": layer,
                        "height": prim.font_size,
                        "rotation": -prim.rotate_deg,
                    },
                ).set_placement(_pt(prim.x, prim.y))

        return doc

    def export(
        self,
        artifacts: GeometryArtifacts,
        path: Path | str,
        symbols: SymbolBundle | None = None,
    ) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = self.build_document(artifacts, symbols=symbols)
        doc.saveas(str(out_path))
        return out_path


# ==============================================================================
# PIPELINE & MULTI-FORMAT EXPORTER
# ==============================================================================

@dataclass
class PipelineResult:
    spec: PlotSpec
    topology: TopologyPlan
    layout: SolvedLayout
    artifacts: GeometryArtifacts
    symbols: SymbolBundle
    svg_drawing: draw.Drawing
    warnings: list[str]


class FloorPlanPipeline:
    """Strictly layered 9-stage deterministic floor plan generation pipeline."""

    def __init__(
        self,
        rules_engine: ArchitecturalRulesEngine | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.rules_engine = rules_engine or ArchitecturalRulesEngine()
        style = self.rules_engine.catalog.style
        self.topology_builder = TopologyBuilder(self.rules_engine)
        self.solver = LayoutSolver(self.rules_engine, timeout_seconds=timeout_seconds)
        self.sketch_solver = SketchRectifierSolver(self.rules_engine, timeout_seconds=timeout_seconds)
        self.geometry_builder = GeometryBuilder(self.rules_engine)
        self.svg_renderer = SVGRenderer(style=style)
        self.dxf_renderer = DXFRenderer(style=style)

    def run(self, spec: PlotSpec, show_tags: bool = True) -> PipelineResult:
        """Execute all 9 pipeline stages; raise ValidationGateError on mandatory failure."""
        warnings: list[str] = []

        # Stage 1 & 2: Input & Rules Validation
        input_report = self.rules_engine.validate_input_spec(spec)
        warnings.extend(w.message for w in input_report.warnings)
        if not input_report.is_valid:
            raise ValidationGateError("InputRules", input_report)

        # Stage 3: NetworkX Topology
        topology, topo_report = self.topology_builder.build(spec)
        warnings.extend(w.message for w in topo_report.warnings)
        if not topo_report.is_valid:
            raise ValidationGateError("Topology", topo_report)

        # Stage 4: OR-Tools Layout Solver (or Sketch Rectifier when SketchPlotSpec)
        if isinstance(spec, SketchPlotSpec):
            layout = self.sketch_solver.solve(spec, topology)
        else:
            layout = self.solver.solve(spec, topology)

        # Stage 5: Layout Validation Gate
        layout_report = validate_layout_gate(spec, layout, self.rules_engine)
        warnings.extend(w.message for w in layout_report.warnings)
        vent_warned_rooms = {
            rid
            for w in layout_report.warnings
            if w.code == "VENTILATION_MISSING"
            for rid in w.room_ids
        }

        # Stage 6: Shapely Geometry Generation + Geometry Validation Gate
        artifacts = self.geometry_builder.build(layout)
        geom_report = validate_geometry_gate(
            artifacts.model,
            enforce_required_windows=self.rules_engine.catalog.openings.enforce_window_constraints,
        )
        for gw in geom_report.warnings:
            if gw.code == "MISSING_REQUIRED_WINDOW" and gw.room_ids and all(r in vent_warned_rooms for r in gw.room_ids):
                continue
            warnings.append(gw.message)

        # Stage 7: Architectural Symbols
        symbols = build_all_symbols(
            artifacts.model,
            style=self.rules_engine.catalog.style,
            show_tags=show_tags,
        )

        # Stage 8: Pure SVG Rendering
        svg_drawing = self.svg_renderer.render(artifacts, symbols)

        return PipelineResult(
            spec=spec,
            topology=topology,
            layout=layout,
            artifacts=artifacts,
            symbols=symbols,
            svg_drawing=svg_drawing,
            warnings=warnings,
        )

    def export_all(
        self,
        result: PipelineResult,
        out_dir: Path | str,
        stem: str,
        formats: tuple[str, ...] = ("svg", "png", "pdf", "dxf"),
        png_scale: float | None = None,
    ) -> dict[str, Path]:
        """Stage 9: Export SVG, PNG, PDF, and optional DXF from the exact same model."""
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        exported: dict[str, Path] = {}
        effective_png_scale = (
            png_scale if png_scale is not None else self.rules_engine.catalog.style.png_scale
        )

        svg_str = result.svg_drawing.as_svg()
        svg_bytes = svg_str.encode("utf-8")

        if "svg" in formats:
            p = out_root / f"{stem}.svg"
            p.write_text(svg_str, encoding="utf-8")
            exported["svg"] = p

        if "png" in formats:
            p = out_root / f"{stem}.png"
            cairosvg.svg2png(
                bytestring=svg_bytes,
                write_to=str(p),
                background_color=self.rules_engine.catalog.style.paper_color,
                scale=effective_png_scale,
            )
            exported["png"] = p

        if "pdf" in formats:
            p = out_root / f"{stem}.pdf"
            cairosvg.svg2pdf(bytestring=svg_bytes, write_to=str(p))
            exported["pdf"] = p

        if "dxf" in formats:
            p = out_root / f"{stem}.dxf"
            self.dxf_renderer.export(result.artifacts, p, symbols=result.symbols)
            exported["dxf"] = p

        return exported
