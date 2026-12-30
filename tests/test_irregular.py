"""Tests for Phase A orthogonal irregular plots, native orientation, cutouts, and strict WxL."""

from __future__ import annotations

import base64
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from shapely.geometry import Polygon, box

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.cad_render import FloorPlanPipeline
from src.core.models import (
    PlotSide,
    RoomType,
    SketchDraft,
    SketchNormRect,
    SketchRoomHint,
    SketchTouchingPair,
    UNITS_PER_FOOT,
)
from src.core.rules import (
    ArchitecturalRulesEngine,
    RoomCatalog,
    build_spec_from_prompt,
    build_spec_from_sketch_draft,
)
from src.sketch.sketch_ocr import OCRToken, parse_plot_dim_token
from src.sketch.sketch_vision import (
    _segment_rooms_from_walls,
    detect_outer_plot_and_rectify,
    normalize_paper_and_ink_mask,
)
import ui as studio_ui


def _make_l_shape_image(width: int = 900, height: int = 500) -> np.ndarray:
    """Create a crisp hand-like L-shaped orthogonal floorplan image with top-left empty cutout."""
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    # L-shape contour: top-left cutout [120..460, 70..230] is empty
    pts = np.array(
        [
            [120, 230],
            [460, 230],
            [460, 70],
            [800, 70],
            [800, 440],
            [120, 440],
        ],
        dtype=np.int32,
    )
    cv2.polylines(img, [pts], isClosed=True, color=(35, 40, 95), thickness=4)
    # Internal room dividers (Porch left, Lobby middle, Kitchen bottom-right, Bedroom top-right)
    cv2.line(img, (260, 230), (260, 440), (35, 40, 95), 3)
    cv2.line(img, (540, 230), (540, 440), (35, 40, 95), 3)
    cv2.line(img, (460, 260), (800, 260), (35, 40, 95), 3)
    return img


class TestPhaseAIrregularPlots(unittest.TestCase):
    def test_ocr_plot_dim_homoglyphs_and_20x40(self) -> None:
        self.assertEqual(parse_plot_dim_token("2OXY0"), "20x40")
        self.assertEqual(parse_plot_dim_token("15X25"), "15x25")
        self.assertEqual(parse_plot_dim_token("30 x 5O"), "30x50")
        self.assertIsNone(parse_plot_dim_token("LOBBY"))

    def test_cv_extracts_l_shape_cutout_and_rejects_slight_skew_wedge(self) -> None:
        l_img = _make_l_shape_image()
        ink = normalize_paper_and_ink_mask(l_img, suppress_bleed=True)
        rect = detect_outer_plot_and_rectify(l_img, ink)
        self.assertEqual(len(rect.exclusion_rects_norm), 1)
        co = rect.exclusion_rects_norm[0]
        self.assertAlmostEqual(co.x1, 0.0, delta=0.05)
        self.assertAlmostEqual(co.y1, 0.0, delta=0.05)
        self.assertAlmostEqual(co.x2, 0.50, delta=0.08)
        self.assertAlmostEqual(co.y2, 0.43, delta=0.08)
        self.assertIsNotNone(rect.plot_polygon_norm)
        self.assertGreaterEqual(len(rect.plot_polygon_norm or []), 6)

        # Slightly tapered trapezoid (4% lean) must stay rectangle (no false cutout)
        rect_img = np.full((600, 500, 3), 245, dtype=np.uint8)
        quad = np.array([[95, 80], [405, 80], [420, 520], [80, 520]], dtype=np.int32)
        cv2.polylines(rect_img, [quad], isClosed=True, color=(30, 30, 80), thickness=4)
        cv2.line(rect_img, (250, 80), (250, 520), (30, 30, 80), 3)
        r_ink = normalize_paper_and_ink_mask(rect_img, suppress_bleed=True)
        r_rect = detect_outer_plot_and_rectify(rect_img, r_ink)
        self.assertEqual(r_rect.exclusion_rects_norm, [])
        self.assertIsNone(r_rect.plot_polygon_norm)

    def test_l_shape_left_front_strict_wxl_and_cutout_walls(self) -> None:
        # Strict WxL: 20x40 (20' wide x 40' deep) even with left-front L-cutout (10'x15' -> 650 sqft)
        draft = SketchDraft(
            plot_text="20x40",
            open_sides=[PlotSide.FRONT],
            front_edge_detected="left",
            front_edge="left",
            plot_shape_kind="orthogonal_polygon",
            plot_polygon_norm=[
                (0.0, 1.0),
                (1.0, 1.0),
                (1.0, 0.0),
                (0.50, 0.0),
                (0.50, 0.375),
                (0.0, 0.375),
            ],
            exclusion_rects_norm=[SketchNormRect(x1=0.0, y1=0.0, x2=0.50, y2=0.375)],
            gate_hint_pos=0.68,
            rooms=[
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.50, norm_y1=0.0, norm_x2=1.0, norm_y2=0.52),
                SketchRoomHint(id="porch", type=RoomType.PORCH, label="PORCH", norm_x1=0.0, norm_y1=0.375, norm_x2=0.22, norm_y2=1.0),
                SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.22, norm_y1=0.375, norm_x2=0.65, norm_y2=0.73),
                SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.65, norm_y1=0.52, norm_x2=1.0, norm_y2=1.0),
                SketchRoomHint(id="staircase", type=RoomType.STAIRCASE, label="STAIRCASE", norm_x1=0.22, norm_y1=0.73, norm_x2=0.44, norm_y2=1.0),
                SketchRoomHint(id="toilet", type=RoomType.TOILET, label="TOILET", norm_x1=0.44, norm_y1=0.73, norm_x2=0.65, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="porch", room_b="lobby", axis="vertical", contact_ratio=0.35),
                SketchTouchingPair(room_a="lobby", room_b="bedroom", axis="vertical", contact_ratio=0.15),
                SketchTouchingPair(room_a="lobby", room_b="kitchen", axis="vertical", contact_ratio=0.20),
                SketchTouchingPair(room_a="lobby", room_b="staircase", axis="horizontal", contact_ratio=0.22),
                SketchTouchingPair(room_a="lobby", room_b="toilet", axis="horizontal", contact_ratio=0.21),
            ],
        )
        cat = RoomCatalog.from_file()
        cat.style.show_outer_dimensions = True
        eng = ArchitecturalRulesEngine(catalog=cat)
        spec = build_spec_from_sketch_draft(draft, catalog=cat)

        # W and L never swapped
        self.assertEqual(spec.width, 20 * UNITS_PER_FOOT)
        self.assertEqual(spec.length, 40 * UNITS_PER_FOOT)
        self.assertEqual(spec.front_edge, "left")
        self.assertEqual(len(spec.exclusion_rects), 1)

        pipe = FloorPlanPipeline(rules_engine=eng)
        res = pipe.run(spec)
        self.assertEqual(res.layout.front_edge, "left")
        self.assertTrue(res.layout.exclusion_rects)

        cut_box = box(*res.layout.exclusion_rects[0])
        for room in res.layout.rooms:
            for rc in room.all_rects:
                self.assertEqual(cut_box.intersection(box(rc.x, rc.y, rc.x2, rc.y2)).area, 0.0)

        svg = res.svg_drawing.as_svg()
        self.assertIn("MAIN GATE", svg)
        self.assertIn("AREA = 650 SQFT", svg)

        with tempfile.TemporaryDirectory() as td:
            files = pipe.export_all(res, td, stem="l_plan", formats=("svg", "png", "pdf", "dxf"))
            self.assertTrue(files["svg"].is_file())
            self.assertGreater(files["png"].stat().st_size, 1000)
            self.assertGreater(files["pdf"].stat().st_size, 1000)
            self.assertGreater(files["dxf"].stat().st_size, 1000)

    def test_bleed_through_suppression_and_partial_stub_projection(self) -> None:
        # 1. Pale reverse-side bleed-through drops out while crisp dark foreground walls remain intact
        img = np.full((420, 620, 3), 245, dtype=np.uint8)
        cv2.rectangle(img, (60, 50), (560, 370), (35, 40, 105), 4)
        # Hanging open vertical divider stub at x=280 stopping halfway down (y=50..210)
        cv2.line(img, (280, 50), (280, 210), (35, 40, 105), 4)
        # Pale back-page bleed-through handwriting inside empty area
        cv2.putText(img, "back page notes 123", (110, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (215, 215, 215), 2)

        ink = normalize_paper_and_ink_mask(img, suppress_bleed=True)
        # Foreground wall pixels present on outer border & stub, while pale bleed-through box stays mostly clean
        self.assertGreater(int((ink[200:220, 56:64] > 0).sum()), 10)
        self.assertLess(int((ink[280:310, 105:380] > 0).sum()), 60)

        # 2. Geometric wall-stub projection splits open 2-room cell along x=280 stub with unmatched cursive seeds
        rect = detect_outer_plot_and_rectify(img, ink)
        tok_left = OCRToken(
            polygon=[(120, 220), (200, 220), (200, 250), (120, 250)],
            x1=120, y1=220, x2=200, y2=250, cx=160.0, cy=235.0,
            raw_text="CursiveLeft", confidence=0.72, engine="paddle",
        )
        tok_right = OCRToken(
            polygon=[(370, 220), (470, 220), (470, 250), (370, 250)],
            x1=370, y1=220, x2=470, y2=250, cx=420.0, cy=235.0,
            raw_text="CursiveRight", confidence=0.72, engine="paddle",
        )
        reg_map, _ = _segment_rooms_from_walls(
            ink,
            rect,
            inside_tokens=[],
            min_area_ratio=0.04,
            seed_tokens=[tok_left, tok_right],
        )
        unique_regs = [int(v) for v in np.unique(reg_map) if v > 0]
        self.assertEqual(len(unique_regs), 2)
        # Left split cell must not cross past the projected x~280 wall stub
        stub_local_x = 280 - rect.plot_x1
        xs_split = [np.where(reg_map == rid)[1] for rid in unique_regs]
        max_xs = sorted(int(arr.max()) for arr in xs_split)
        min_xs = sorted(int(arr.min()) for arr in xs_split)
        self.assertLessEqual(max_xs[0], stub_local_x + 8)
        self.assertGreaterEqual(min_xs[1], stub_local_x - 8)

    def test_stepped_t_shape_and_studio_endpoint_and_prompt_regression(self) -> None:
        # T-shape setback on left & right of top frontage (front_edge="top") -> native orientation preserved
        t_draft = SketchDraft(
            plot_text="30x40",
            open_sides=[PlotSide.FRONT],
            front_edge_detected="top",
            front_edge="top",
            plot_shape_kind="orthogonal_polygon",
            plot_polygon_norm=[
                (0.25, 0.0),
                (0.75, 0.0),
                (0.75, 0.25),
                (1.0, 0.25),
                (1.0, 1.0),
                (0.0, 1.0),
                (0.0, 0.25),
                (0.25, 0.25),
            ],
            exclusion_rects_norm=[
                SketchNormRect(x1=0.0, y1=0.0, x2=0.25, y2=0.25),
                SketchNormRect(x1=0.75, y1=0.0, x2=1.0, y2=0.25),
            ],
            rooms=[
                SketchRoomHint(id="porch", type=RoomType.PORCH, label="PORCH", norm_x1=0.25, norm_y1=0.0, norm_x2=0.75, norm_y2=0.25),
                SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.0, norm_y1=0.25, norm_x2=0.50, norm_y2=0.65),
                SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.50, norm_y1=0.25, norm_x2=1.0, norm_y2=0.65),
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.0, norm_y1=0.65, norm_x2=0.55, norm_y2=1.0),
                SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.55, norm_y1=0.65, norm_x2=1.0, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="porch", room_b="living_room", axis="horizontal", contact_ratio=0.25),
                SketchTouchingPair(room_a="porch", room_b="lobby", axis="horizontal", contact_ratio=0.25),
                SketchTouchingPair(room_a="living_room", room_b="lobby", axis="vertical", contact_ratio=0.40),
                SketchTouchingPair(room_a="bedroom", room_b="living_room", axis="horizontal", contact_ratio=0.50),
                SketchTouchingPair(room_a="kitchen", room_b="lobby", axis="horizontal", contact_ratio=0.45),
            ],
        )
        status, resp = studio_ui.generate_studio_from_sketch({"draft": t_draft.model_dump(mode="json")})
        self.assertEqual(status, 200, msg=resp)
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["front_edge"], "top")
        self.assertEqual(resp["plot_shape_kind"], "orthogonal_polygon")
        self.assertIn("plot_polygon_inches", resp)
        self.assertGreaterEqual(len(resp["plot_polygon_inches"]), 8)
        # True area = 30*40 - 2*(7.5*10) = 1200 - 150 = 1050 sqft
        self.assertAlmostEqual(resp["area_sqft"], 1050.0, delta=5.0)
        self.assertIn("MAIN GATE", resp["svg"])

        # Prompt-based generation stays 100% unchanged (rectangular, bottom front edge)
        p_spec = build_spec_from_prompt("25x50", "bedroom, kitchen, living, toilet, lobby, porch")
        self.assertEqual(p_spec.front_edge, "bottom")
        self.assertIsNone(p_spec.plot_polygon)
        self.assertEqual(p_spec.exclusion_rects, [])
        p_res = FloorPlanPipeline().run(p_spec)
        self.assertEqual(p_res.layout.front_edge, "bottom")
        self.assertIn("AREA = 1250 SQFT", p_res.svg_drawing.as_svg())

    def test_slanted_non_orthogonal_detection_and_phase_b_warning(self) -> None:
        # Top-right slanted boundary (15x25 style chamfer) sets has_slanted_edge without false cutouts
        slanted = np.full((460, 760, 3), 245, dtype=np.uint8)
        poly = np.array([[90, 70], [410, 70], [670, 220], [670, 400], [90, 400]], dtype=np.int32)
        cv2.polylines(slanted, [poly], isClosed=True, color=(35, 40, 105), thickness=4)
        cv2.line(slanted, (90, 220), (670, 220), (35, 40, 105), 3)
        ink = normalize_paper_and_ink_mask(slanted, suppress_bleed=True)
        rect = detect_outer_plot_and_rectify(slanted, ink)
        self.assertTrue(rect.has_slanted_edge)
        self.assertEqual(rect.exclusion_rects_norm, [])
        self.assertIsNotNone(rect.plot_polygon_norm)
        self.assertGreaterEqual(len(rect.plot_polygon_norm or []), 5)

        # Slight 4-deg skewed rectangle must NOT trigger non_orthogonal false positive
        mild = np.full((500, 420, 3), 245, dtype=np.uint8)
        quad = np.array([[75, 60], [345, 60], [360, 440], [60, 440]], dtype=np.int32)
        cv2.polylines(mild, [quad], isClosed=True, color=(35, 40, 105), thickness=4)
        m_ink = normalize_paper_and_ink_mask(mild, suppress_bleed=True)
        m_rect = detect_outer_plot_and_rectify(mild, m_ink)
        self.assertFalse(m_rect.has_slanted_edge)

        # SketchDraft -> build_spec preserves non_orthogonal flag with rectangular solver bounds
        slanted_draft = SketchDraft(
            plot_text="15x25",
            open_sides=[PlotSide.FRONT],
            front_edge="top",
            plot_shape_kind="non_orthogonal",
            rooms=[
                SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.0, norm_y1=0.0, norm_x2=0.45, norm_y2=0.45),
                SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.45, norm_y1=0.0, norm_x2=1.0, norm_y2=0.45),
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.0, norm_y1=0.45, norm_x2=1.0, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="lobby", room_b="living_room", axis="vertical", contact_ratio=0.45),
                SketchTouchingPair(room_a="lobby", room_b="bedroom", axis="horizontal", contact_ratio=0.45),
            ],
        )
        spec = build_spec_from_sketch_draft(slanted_draft)
        self.assertEqual(spec.plot_shape_kind, "non_orthogonal")
        self.assertIsNone(spec.plot_polygon)
        self.assertEqual(spec.exclusion_rects, [])

    def test_phase_b_non_orthogonal_slanted_roof_e2e(self) -> None:
        """Verify 5-vertex slanted pentagon (15x25 style) solves, clips polygons, and exports all formats."""
        import ui as studio_ui

        slanted_draft = SketchDraft(
            plot_text="25x15",
            open_sides=[PlotSide.FRONT, PlotSide.RIGHT, PlotSide.LEFT],
            front_edge="top",
            plot_shape_kind="non_orthogonal",
            plot_polygon_norm=[
                (0.0, 0.13),
                (0.0, 1.0),
                (1.0, 1.0),
                (1.0, 0.50),
                (0.47, 0.0),
            ],
            rooms=[
                SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.0, norm_y1=0.08, norm_x2=0.30, norm_y2=0.49),
                SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.30, norm_y1=0.02, norm_x2=0.95, norm_y2=0.50),
                SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.0, norm_y1=0.49, norm_x2=0.24, norm_y2=1.0),
                SketchRoomHint(id="store", type=RoomType.STORE, label="STORE", norm_x1=0.24, norm_y1=0.49, norm_x2=0.42, norm_y2=1.0),
                SketchRoomHint(id="toilet", type=RoomType.TOILET, label="TOILET", norm_x1=0.42, norm_y1=0.49, norm_x2=0.58, norm_y2=1.0),
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.58, norm_y1=0.49, norm_x2=1.0, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="lobby", room_b="living_room", axis="vertical", contact_ratio=0.40),
                SketchTouchingPair(room_a="lobby", room_b="kitchen", axis="horizontal", contact_ratio=0.24),
                SketchTouchingPair(room_a="living_room", room_b="store", axis="horizontal", contact_ratio=0.18),
                SketchTouchingPair(room_a="living_room", room_b="toilet", axis="horizontal", contact_ratio=0.16),
                SketchTouchingPair(room_a="living_room", room_b="bedroom", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="kitchen", room_b="store", axis="vertical", contact_ratio=0.50),
                SketchTouchingPair(room_a="store", room_b="toilet", axis="vertical", contact_ratio=0.50),
                SketchTouchingPair(room_a="toilet", room_b="bedroom", axis="vertical", contact_ratio=0.50),
            ],
        )
        status, resp = studio_ui.generate_studio_from_sketch({"draft": slanted_draft.model_dump(mode="json")})
        self.assertEqual(status, 200, msg=resp)
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["plot_shape_kind"], "non_orthogonal")
        self.assertEqual(resp["front_edge"], "top")
        self.assertIn("plot_polygon_inches", resp)
        self.assertGreaterEqual(len(resp["plot_polygon_inches"]), 5)
        self.assertLess(resp["area_sqft"], 375.0)
        self.assertIn("MAIN GATE", resp["svg"])

        spec = build_spec_from_sketch_draft(slanted_draft)
        pipe = FloorPlanPipeline()
        res = pipe.run(spec)
        self.assertTrue(any(rm.polygon is not None and len(rm.polygon) >= 3 for rm in res.layout.rooms))
        angled_walls = [w for w in res.artifacts.model.walls if w.orientation == "angled"]
        self.assertGreaterEqual(len(angled_walls), 1)
        angled_wins = [win for win in res.artifacts.model.windows if win.p1 is not None and win.p2 is not None]
        self.assertGreaterEqual(len(angled_wins), 1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            exported = pipe.export_all(res, Path(tmp_dir), stem="phase_b_slanted", formats=("png", "svg", "pdf", "dxf"))
            for fmt in ("png", "svg", "pdf", "dxf"):
                self.assertIn(fmt, exported)
                self.assertGreater(exported[fmt].stat().st_size, 0)

        # Verify DXFRenderer exports dashed angled threshold lines cleanly
        from src.core.cad_render import DXFRenderer
        from src.core.models import WallKind, WallSegment
        res.artifacts.model.walls.append(
            WallSegment(
                id="W_DASH_ANG",
                kind=WallKind.OPEN_THRESHOLD,
                orientation="angled",
                x1=0,
                y1=0,
                x2=100,
                y2=50,
                p1=(0.0, 50.0),
                p2=(100.0, 0.0),
                thickness=4,
                room_ids=["lobby"],
                is_dashed=True,
            )
        )
        dxf_doc = DXFRenderer().build_document(res.artifacts, symbols=res.symbols)
        self.assertTrue(any(e.dxftype() == "LINE" for e in dxf_doc.modelspace()))


if __name__ == "__main__":
    unittest.main()
