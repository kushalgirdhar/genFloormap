"""Unit and integration tests for the Handwritten Sketch-to-CAD pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import ezdxf
import numpy as np

import genFloormap
import ui
from src.core.cad_render import FloorPlanPipeline
from src.core.models import (
    PlotSide,
    RoomType,
    SketchDraft,
    SketchRoomHint,
    SketchSpatialOrder,
    SketchTouchingPair,
)
from src.core.rules import RoomCatalog, build_spec_from_sketch_draft
from src.sketch.sketch_ocr import (
    SketchOCR,
    classify_room_token,
    parse_plot_dim_token,
    parse_side_token,
)
from src.sketch.sketch_vision import (
    detect_outer_plot_and_rectify,
    load_and_orient_image,
    normalize_paper_and_ink_mask,
)


class TestSketchOCRAndAliases(unittest.TestCase):
    """Verify OCR token normalization, fuzzy alias resolution, and TrOCR fallback gating."""

    def setUp(self) -> None:
        self.catalog = RoomCatalog.from_file()

    def test_fuzzy_handwriting_typos(self) -> None:
        for raw, expected in [
            ("PORSH", RoomType.PORCH),
            ("BEROOM", RoomType.BEDROOM),
            ("BED ROOM", RoomType.BEDROOM),
            ("O T S", RoomType.OTS),
            ("STARIS", RoomType.STAIRCASE),
            ("LOBY", RoomType.LOBBY),
        ]:
            rtype, _label, score = self.catalog.fuzzy_resolve_room_alias(raw)
            self.assertEqual(rtype, expected, msg=f"Failed alias for {raw}")
            self.assertGreaterEqual(score, 75.0)
        for noise in ("he", "SH", "a", "x", "Room", "rooms"):
            with self.assertRaises(ValueError):
                self.catalog.fuzzy_resolve_room_alias(noise)

    def test_plot_and_side_token_parsers(self) -> None:
        self.assertEqual(parse_plot_dim_token("30x50"), "30x50")
        self.assertEqual(parse_plot_dim_token("30 X 5O"), "30x50")
        self.assertIsNone(parse_plot_dim_token("Ox50"))
        self.assertIsNone(parse_plot_dim_token("0x50"))
        self.assertIsNone(parse_plot_dim_token("BED ROOM"))
        self.assertEqual(parse_side_token("FRONT"), "FRONT")
        self.assertEqual(parse_side_token("FRNT"), "FRONT")
        self.assertIsNone(parse_side_token("STORE"))
        with self.assertRaises(ValueError):
            build_spec_from_sketch_draft(SketchDraft(plot_text="0x50"))

    def test_room_token_with_dimensions(self) -> None:
        res = classify_room_token("BED ROOM 12x14", self.catalog)
        self.assertIsNotNone(res)
        assert res is not None
        rtype, _label, _score, tw, tl = res
        self.assertEqual(rtype, RoomType.BEDROOM)
        self.assertEqual((tw, tl), (288, 336))

    def test_rotated_crop_retry_gating(self) -> None:
        img = np.full((300, 300, 3), 255, dtype=np.uint8)
        fake_boxes = [
            # High-confidence horizontal match: no retry needed
            ([(10, 10), (120, 10), (120, 45), (10, 45)], "KITCHEN", 0.96),
            # Low-confidence horizontal box: triggers 1 contrast-enhanced retry
            ([(10, 60), (120, 60), (120, 95), (10, 95)], "HOROD", 0.70),
            # Vertical box misread on full image: triggers 90/270 crop retry
            ([(180, 20), (215, 20), (215, 160), (180, 160)], "18907", 0.89),
        ]

        ocr = SketchOCR(catalog=self.catalog)
        with (
            patch.object(ocr, "_run_paddle_raw", return_value=fake_boxes),
            patch.object(
                ocr,
                "_run_paddle_crop",
                side_effect=[("PORSH", 0.89), ("junk", 0.3), ("18907", 0.4), ("LOBBY", 0.94)],
            ) as crop_mock,
        ):
            tokens = ocr.recognize_image(img)
            self.assertEqual(crop_mock.call_count, 4)
            self.assertEqual(ocr.diagnostics["rotated_retries"], 4)
            self.assertEqual(tokens[0].raw_text, "KITCHEN")
            self.assertEqual(tokens[1].raw_text, "PORSH")
            self.assertEqual(tokens[2].raw_text, "LOBBY")
            self.assertEqual(tokens[2].angle, 270)

    def test_ocr_rescaling_and_singleton_cache(self) -> None:
        # 2048px image is scaled down to ocr_max_dim_px=1024 (factor 0.5), boxes must scale back x2
        big_img = np.full((2048, 1024, 3), 255, dtype=np.uint8)
        ocr = SketchOCR(catalog=self.catalog)
        scaled_box = [([(100, 100), (200, 100), (200, 130), (100, 130)], "PORCH", 0.95)]
        with patch.object(ocr, "_run_paddle_raw", return_value=scaled_box) as raw_mock:
            tokens = ocr.recognize_image(big_img)
            called_shape = raw_mock.call_args[0][0].shape
            self.assertEqual(max(called_shape[:2]), self.catalog.sketch_config.ocr_max_dim_px)
            self.assertAlmostEqual(tokens[0].x1, 200.0, delta=1.5)
            self.assertAlmostEqual(tokens[0].x2, 400.0, delta=1.5)

        # Verify _PADDLE_CACHE reuses engine across SketchOCR instances
        from src.sketch import sketch_ocr as so_mod

        fake_engine = object()
        key = (
            self.catalog.sketch_config.paddle_lang,
            self.catalog.sketch_config.paddle_ocr_version,
            self.catalog.sketch_config.paddle_det_model_name,
            self.catalog.sketch_config.paddle_rec_model_name,
            self.catalog.sketch_config.paddle_det_limit_side_len,
            self.catalog.sketch_config.paddle_use_textline_orientation,
        )
        with patch.dict(so_mod._PADDLE_CACHE, {key: (fake_engine, "v3")}, clear=False):
            ocr2 = SketchOCR(catalog=self.catalog)
            self.assertIs(ocr2._ensure_paddle(), fake_engine)
            self.assertTrue(ocr2.diagnostics["paddle_cache_hit"])


class TestSketchRectificationAndPipeline(unittest.TestCase):
    """Verify CP-SAT layout rectification preserves handwritten sketch layout & passes CAD gates."""

    def _build_30x50_sketch_draft(self) -> SketchDraft:
        rooms = [
            SketchRoomHint(id="bedroom_1", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.0, norm_y1=0.0, norm_x2=0.45, norm_y2=0.45),
            SketchRoomHint(id="toilet_1", type=RoomType.TOILET, label="TOILET", norm_x1=0.45, norm_y1=0.0, norm_x2=0.68, norm_y2=0.22),
            SketchRoomHint(id="ots_1", type=RoomType.OTS, label="O.T.S.", norm_x1=0.68, norm_y1=0.0, norm_x2=1.0, norm_y2=0.18),
            SketchRoomHint(id="ots_2", type=RoomType.OTS, label="O.T.S.", norm_x1=0.45, norm_y1=0.22, norm_x2=0.68, norm_y2=0.40),
            SketchRoomHint(id="bedroom_2", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.68, norm_y1=0.18, norm_x2=1.0, norm_y2=0.62),
            SketchRoomHint(id="store", type=RoomType.STORE, label="STORE", norm_x1=0.0, norm_y1=0.45, norm_x2=0.45, norm_y2=0.60),
            SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.45, norm_y1=0.40, norm_x2=0.68, norm_y2=0.80),
            SketchRoomHint(id="toilet_2", type=RoomType.TOILET, label="TOILET", norm_x1=0.0, norm_y1=0.60, norm_x2=0.45, norm_y2=0.80),
            SketchRoomHint(id="staircase", type=RoomType.STAIRCASE, label="STAIRCASE", norm_x1=0.68, norm_y1=0.62, norm_x2=1.0, norm_y2=0.80),
            SketchRoomHint(id="porch", type=RoomType.PORCH, label="PORCH", norm_x1=0.0, norm_y1=0.80, norm_x2=1.0, norm_y2=1.0),
        ]
        orders = [
            SketchSpatialOrder(source="bedroom_1", target="toilet_1", relation="left_of"),
            SketchSpatialOrder(source="toilet_1", target="ots_1", relation="left_of"),
            SketchSpatialOrder(source="store", target="lobby", relation="left_of"),
            SketchSpatialOrder(source="lobby", target="bedroom_2", relation="left_of"),
            SketchSpatialOrder(source="toilet_2", target="lobby", relation="left_of"),
            SketchSpatialOrder(source="lobby", target="staircase", relation="left_of"),
            SketchSpatialOrder(source="bedroom_1", target="store", relation="above"),
            SketchSpatialOrder(source="store", target="toilet_2", relation="above"),
            SketchSpatialOrder(source="toilet_1", target="ots_2", relation="above"),
            SketchSpatialOrder(source="ots_2", target="lobby", relation="above"),
            SketchSpatialOrder(source="ots_1", target="bedroom_2", relation="above"),
            SketchSpatialOrder(source="bedroom_2", target="staircase", relation="above"),
            SketchSpatialOrder(source="lobby", target="porch", relation="above"),
        ]
        touching = [
            SketchTouchingPair(room_a="porch", room_b="lobby", axis="horizontal", contact_ratio=0.23),
            SketchTouchingPair(room_a="porch", room_b="toilet_2", axis="horizontal", contact_ratio=0.45),
            SketchTouchingPair(room_a="porch", room_b="staircase", axis="horizontal", contact_ratio=0.32),
            SketchTouchingPair(room_a="lobby", room_b="staircase", axis="vertical", contact_ratio=0.18),
            SketchTouchingPair(room_a="lobby", room_b="toilet_2", axis="vertical", contact_ratio=0.20),
            SketchTouchingPair(room_a="lobby", room_b="store", axis="vertical", contact_ratio=0.15),
            SketchTouchingPair(room_a="lobby", room_b="bedroom_1", axis="vertical", contact_ratio=0.08),
            SketchTouchingPair(room_a="lobby", room_b="bedroom_2", axis="vertical", contact_ratio=0.22),
            SketchTouchingPair(room_a="lobby", room_b="ots_2", axis="horizontal", contact_ratio=0.23),
            SketchTouchingPair(room_a="bedroom_1", room_b="store", axis="horizontal", contact_ratio=0.45),
            SketchTouchingPair(room_a="bedroom_1", room_b="toilet_1", axis="vertical", contact_ratio=0.22),
            SketchTouchingPair(room_a="bedroom_1", room_b="ots_2", axis="vertical", contact_ratio=0.18),
            SketchTouchingPair(room_a="toilet_1", room_b="ots_1", axis="vertical", contact_ratio=0.18),
            SketchTouchingPair(room_a="toilet_1", room_b="ots_2", axis="horizontal", contact_ratio=0.23),
            SketchTouchingPair(room_a="bedroom_2", room_b="ots_1", axis="horizontal", contact_ratio=0.32),
            SketchTouchingPair(room_a="bedroom_2", room_b="ots_2", axis="vertical", contact_ratio=0.18),
            SketchTouchingPair(room_a="bedroom_2", room_b="staircase", axis="horizontal", contact_ratio=0.32),
            SketchTouchingPair(room_a="store", room_b="toilet_2", axis="horizontal", contact_ratio=0.45),
        ]
        return SketchDraft(
            plot_text="30x50",
            open_sides=[PlotSide.FRONT],
            front_edge_detected="bottom",
            gate_hint_x=0.58,
            rooms=rooms,
            spatial_orders=orders,
            touching_pairs=touching,
        )

    def test_rectify_30x50_layout_and_exports(self) -> None:
        draft = self._build_30x50_sketch_draft()
        spec = build_spec_from_sketch_draft(draft)
        pipeline = FloorPlanPipeline()
        result = pipeline.run(spec)
        room_map = {r.id: r for r in result.layout.rooms}

        self.assertEqual(len(room_map), 10)
        # Verify spatial layout faithfully matches handwritten sketch
        self.assertLess(room_map["bedroom_1"].x2, room_map["toilet_1"].x)
        self.assertLess(room_map["toilet_1"].x2, room_map["ots_1"].x)
        self.assertLess(room_map["bedroom_1"].y2, room_map["store"].y)
        self.assertLess(room_map["store"].y2, room_map["toilet_2"].y)
        self.assertLess(room_map["lobby"].y2, room_map["porch"].y)
        self.assertEqual(room_map["porch"].y2, result.layout.plot_length)

        with tempfile.TemporaryDirectory() as tmpdir:
            exported = pipeline.export_all(
                result,
                out_dir=Path(tmpdir),
                stem="sketch_30x50",
                formats=("svg", "png", "pdf", "dxf"),
            )
            ET.fromstring(exported["svg"].read_text(encoding="utf-8"))
            self.assertTrue(exported["png"].read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(exported["pdf"].read_bytes().startswith(b"%PDF-"))
            doc = ezdxf.readfile(exported["dxf"])
            self.assertIn("WALLS", doc.layers)

    def test_perspective_warp_synthetic_quad(self) -> None:
        canvas = np.full((600, 500, 3), 245, dtype=np.uint8)
        pts = np.array([[90, 70], [400, 85], [440, 520], [55, 505]], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=(120, 30, 20), thickness=4)
        bgr = load_and_orient_image(canvas)
        ink = normalize_paper_and_ink_mask(bgr)
        rect = detect_outer_plot_and_rectify(bgr, ink, pad_ratio=0.15)
        self.assertGreater(rect.plot_x2 - rect.plot_x1, 250)
        self.assertGreater(rect.plot_y2 - rect.plot_y1, 350)

    def test_studio_sketch_api_and_cli_errors(self) -> None:
        bad_status, _ = ui.extract_studio_sketch({"image_base64": ""})
        self.assertEqual(bad_status, 400)

        draft = self._build_30x50_sketch_draft()
        status, body = ui.generate_studio_from_sketch({"draft": draft.model_dump(mode="json")})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        exp_status, dxf_bytes, _, _ = ui.export_studio_bytes(body["plan_id"], "dxf")
        self.assertEqual(exp_status, 200)
        self.assertGreater(len(dxf_bytes), 100)

        rc = genFloormap.main(["--sketch", "/nonexistent/sketch.jpg", "--output", "/tmp/unused"])
        self.assertEqual(rc, 1)

    def test_top_porch_auto_rotates_and_draws_main_gate(self) -> None:
        # Mirror the user's case: PORCH sits at the top edge and Toilet/Stairs/Kitchen at bottom
        top_porch_draft = SketchDraft(
            plot_text="30x60",
            open_sides=[PlotSide.FRONT],
            front_edge_detected="bottom",
            rooms=[
                SketchRoomHint(id="porch", type=RoomType.PORCH, label="PORCH", norm_x1=0.0, norm_y1=0.0, norm_x2=1.0, norm_y2=0.20),
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.0, norm_y1=0.20, norm_x2=0.35, norm_y2=0.48),
                SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.35, norm_y1=0.20, norm_x2=0.65, norm_y2=0.68),
                SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.65, norm_y1=0.20, norm_x2=1.0, norm_y2=0.45),
                SketchRoomHint(id="ots", type=RoomType.OTS, label="O.T.S.", norm_x1=0.0, norm_y1=0.48, norm_x2=0.35, norm_y2=0.68),
                SketchRoomHint(id="puja", type=RoomType.PUJA, label="POOJA", norm_x1=0.65, norm_y1=0.45, norm_x2=1.0, norm_y2=0.68),
                SketchRoomHint(id="toilet", type=RoomType.TOILET, label="TOILET", norm_x1=0.0, norm_y1=0.68, norm_x2=0.35, norm_y2=1.0),
                SketchRoomHint(id="staircase", type=RoomType.STAIRCASE, label="STAIRCASE", norm_x1=0.35, norm_y1=0.68, norm_x2=0.65, norm_y2=1.0),
                SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.65, norm_y1=0.68, norm_x2=1.0, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="porch", room_b="lobby", axis="horizontal", contact_ratio=0.30),
                SketchTouchingPair(room_a="porch", room_b="bedroom", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="porch", room_b="living_room", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="lobby", room_b="bedroom", axis="vertical", contact_ratio=0.28),
                SketchTouchingPair(room_a="lobby", room_b="living_room", axis="vertical", contact_ratio=0.25),
                SketchTouchingPair(room_a="lobby", room_b="puja", axis="vertical", contact_ratio=0.23),
                SketchTouchingPair(room_a="lobby", room_b="staircase", axis="horizontal", contact_ratio=0.30),
                SketchTouchingPair(room_a="lobby", room_b="ots", axis="vertical", contact_ratio=0.20),
                SketchTouchingPair(room_a="toilet", room_b="ots", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="toilet", room_b="staircase", axis="vertical", contact_ratio=0.32),
                SketchTouchingPair(room_a="kitchen", room_b="staircase", axis="vertical", contact_ratio=0.32),
            ],
        )
        spec = build_spec_from_sketch_draft(top_porch_draft, front_edge_override="auto")
        pipeline = FloorPlanPipeline()
        result = pipeline.run(spec)
        room_map = {r.id: r for r in result.layout.rooms}
        # Native orientation preserved: Porch stays at TOP (y == 0) with front_edge="top" and hosts MAIN GATE
        self.assertEqual(result.layout.front_edge, "top")
        self.assertEqual(room_map["porch"].y, 0)
        extra_texts = [getattr(item, "text", None) for item in result.symbols.extras]
        self.assertIn("MAIN GATE", extra_texts)
        self.assertIn("MAIN GATE", result.svg_drawing.as_svg())

    def test_universal_front_edge_with_fallback_top_lobby_and_side_living(self) -> None:
        # Case 1: Wide top entrance defaulted to lobby (fallback), second lobby inside, toilet/kitchen at bottom
        fb_draft = SketchDraft(
            plot_text="30x50",
            open_sides=[PlotSide.FRONT],
            rooms=[
                SketchRoomHint(id="lobby_1", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.0, norm_y1=0.0, norm_x2=1.0, norm_y2=0.20, ocr_engine="fallback"),
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.0, norm_y1=0.20, norm_x2=0.35, norm_y2=0.48),
                SketchRoomHint(id="lobby_2", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.35, norm_y1=0.20, norm_x2=0.65, norm_y2=0.68),
                SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.65, norm_y1=0.20, norm_x2=1.0, norm_y2=0.45),
                SketchRoomHint(id="ots", type=RoomType.OTS, label="O.T.S.", norm_x1=0.0, norm_y1=0.48, norm_x2=0.35, norm_y2=0.68),
                SketchRoomHint(id="puja", type=RoomType.PUJA, label="POOJA", norm_x1=0.65, norm_y1=0.45, norm_x2=1.0, norm_y2=0.68),
                SketchRoomHint(id="toilet", type=RoomType.TOILET, label="TOILET", norm_x1=0.0, norm_y1=0.68, norm_x2=0.35, norm_y2=1.0),
                SketchRoomHint(id="staircase", type=RoomType.STAIRCASE, label="STAIRCASE", norm_x1=0.35, norm_y1=0.68, norm_x2=0.65, norm_y2=1.0),
                SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.65, norm_y1=0.68, norm_x2=1.0, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="lobby_1", room_b="lobby_2", axis="horizontal", contact_ratio=0.30),
                SketchTouchingPair(room_a="lobby_1", room_b="bedroom", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="lobby_1", room_b="living_room", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="lobby_2", room_b="bedroom", axis="vertical", contact_ratio=0.28),
                SketchTouchingPair(room_a="lobby_2", room_b="living_room", axis="vertical", contact_ratio=0.25),
                SketchTouchingPair(room_a="lobby_2", room_b="puja", axis="vertical", contact_ratio=0.23),
                SketchTouchingPair(room_a="lobby_2", room_b="staircase", axis="horizontal", contact_ratio=0.30),
                SketchTouchingPair(room_a="lobby_2", room_b="ots", axis="vertical", contact_ratio=0.20),
                SketchTouchingPair(room_a="toilet", room_b="ots", axis="horizontal", contact_ratio=0.35),
                SketchTouchingPair(room_a="toilet", room_b="staircase", axis="vertical", contact_ratio=0.32),
                SketchTouchingPair(room_a="kitchen", room_b="staircase", axis="vertical", contact_ratio=0.32),
            ],
        )
        spec_fb = build_spec_from_sketch_draft(fb_draft, front_edge_override="auto")
        res_fb = FloorPlanPipeline().run(spec_fb)
        self.assertIn("MAIN GATE", res_fb.svg_drawing.as_svg())

        # Case 2: No porch at all; Living Room on LEFT edge, Bedroom + Toilet on RIGHT edge -> auto-rotates Left to Front
        side_draft = SketchDraft(
            plot_text="30x40",
            open_sides=[PlotSide.FRONT],
            rooms=[
                SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.0, norm_y1=0.0, norm_x2=0.45, norm_y2=1.0),
                SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.45, norm_y1=0.0, norm_x2=1.0, norm_y2=0.50),
                SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.45, norm_y1=0.50, norm_x2=1.0, norm_y2=1.0),
            ],
            touching_pairs=[
                SketchTouchingPair(room_a="living_room", room_b="bedroom", axis="vertical", contact_ratio=0.50),
                SketchTouchingPair(room_a="living_room", room_b="kitchen", axis="vertical", contact_ratio=0.50),
            ],
        )
        spec_side = build_spec_from_sketch_draft(side_draft, front_edge_override="auto")
        res_side = FloorPlanPipeline().run(spec_side)
        rm_side = {r.id: r for r in res_side.layout.rooms}
        self.assertEqual(rm_side["living_room"].y2, res_side.layout.plot_length - res_side.layout.external_wall_thickness)
        self.assertIn("MAIN GATE", res_side.svg_drawing.as_svg())

    def test_cursive_layout_convergence_without_distortion(self) -> None:
        from src.core.rules import compute_spatial_orders

        hints = [
            SketchRoomHint(id="kitchen", type=RoomType.KITCHEN, label="KITCHEN", norm_x1=0.007, norm_y1=0.004, norm_x2=0.424, norm_y2=0.408),
            SketchRoomHint(id="staircase", type=RoomType.STAIRCASE, label="STAIRCASE", norm_x1=0.408, norm_y1=0.007, norm_x2=0.667, norm_y2=0.281),
            SketchRoomHint(id="toilet", type=RoomType.TOILET, label="TOILET", norm_x1=0.667, norm_y1=0.012, norm_x2=0.993, norm_y2=0.324),
            SketchRoomHint(id="lobby", type=RoomType.LOBBY, label="LOBBY", norm_x1=0.427, norm_y1=0.284, norm_x2=0.706, norm_y2=0.791),
            SketchRoomHint(id="ots", type=RoomType.OTS, label="O.T.S.", norm_x1=0.681, norm_y1=0.324, norm_x2=0.993, norm_y2=0.504),
            SketchRoomHint(id="puja", type=RoomType.PUJA, label="POOJA", norm_x1=0.021, norm_y1=0.373, norm_x2=0.431, norm_y2=0.562),
            SketchRoomHint(id="bedroom", type=RoomType.BEDROOM, label="BED ROOM", norm_x1=0.692, norm_y1=0.500, norm_x2=0.993, norm_y2=0.790),
            SketchRoomHint(id="living_room", type=RoomType.LIVING_ROOM, label="LIVING ROOM", norm_x1=0.033, norm_y1=0.549, norm_x2=0.448, norm_y2=0.793),
            SketchRoomHint(id="porch", type=RoomType.PORCH, label="PORCH", norm_x1=0.012, norm_y1=0.790, norm_x2=0.993, norm_y2=0.996),
        ]
        touches = [
            SketchTouchingPair(room_a="kitchen", room_b="staircase", axis="vertical", contact_ratio=0.29),
            SketchTouchingPair(room_a="kitchen", room_b="lobby", axis="vertical", contact_ratio=0.15),
            SketchTouchingPair(room_a="kitchen", room_b="puja", axis="horizontal", contact_ratio=0.45),
            SketchTouchingPair(room_a="staircase", room_b="toilet", axis="vertical", contact_ratio=0.29),
            SketchTouchingPair(room_a="staircase", room_b="lobby", axis="horizontal", contact_ratio=0.28),
            SketchTouchingPair(room_a="toilet", room_b="ots", axis="horizontal", contact_ratio=0.34),
            SketchTouchingPair(room_a="lobby", room_b="ots", axis="vertical", contact_ratio=0.20),
            SketchTouchingPair(room_a="lobby", room_b="puja", axis="vertical", contact_ratio=0.18),
            SketchTouchingPair(room_a="lobby", room_b="bedroom", axis="vertical", contact_ratio=0.32),
            SketchTouchingPair(room_a="lobby", room_b="living_room", axis="vertical", contact_ratio=0.25),
            SketchTouchingPair(room_a="lobby", room_b="porch", axis="horizontal", contact_ratio=0.29),
            SketchTouchingPair(room_a="ots", room_b="bedroom", axis="horizontal", contact_ratio=0.33),
            SketchTouchingPair(room_a="puja", room_b="living_room", axis="horizontal", contact_ratio=0.44),
            SketchTouchingPair(room_a="bedroom", room_b="porch", axis="horizontal", contact_ratio=0.31),
            SketchTouchingPair(room_a="living_room", room_b="porch", axis="horizontal", contact_ratio=0.46),
        ]
        draft = SketchDraft(
            plot_text="30x50",
            open_sides=[PlotSide.FRONT],
            rooms=hints,
            spatial_orders=compute_spatial_orders(hints),
            touching_pairs=touches,
        )
        spec = build_spec_from_sketch_draft(draft, front_edge_override="auto")
        res = FloorPlanPipeline().run(spec)
        rm = {r.id: r for r in res.layout.rooms}

        self.assertGreaterEqual(rm["porch"].width, 25 * 24)
        self.assertGreaterEqual(rm["kitchen"].width, 9 * 24)
        self.assertGreaterEqual(rm["bedroom"].width, 7 * 24)
        self.assertGreaterEqual(rm["living_room"].width, 9 * 24)
        self.assertLess(rm["kitchen"].x2, rm["staircase"].x)
        self.assertLess(rm["lobby"].x2, rm["bedroom"].x)
        self.assertIn("MAIN GATE", res.svg_drawing.as_svg())


if __name__ == "__main__":
    unittest.main()
