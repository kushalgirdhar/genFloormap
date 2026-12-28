"""Core unit and integration tests verifying genFloormap's src/core layout."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import ezdxf

import genFloormap
import ui
from src.core.cad_render import FloorPlanPipeline
from src.core.models import format_imperial, parse_imperial, units_to_sqft
from src.core.rules import RoomCatalog, build_spec_from_prompt, parse_room_names


class TestCoreUnitsAndParsing(unittest.TestCase):
    """Verify unit math, catalog loading, and prompt parsing after src/core refactor."""

    def test_imperial_round_trip(self) -> None:
        self.assertEqual(parse_imperial("25'"), 600)
        self.assertEqual(parse_imperial("10'-9\""), 258)
        self.assertEqual(parse_imperial("10'-10½\""), 261)
        self.assertEqual(format_imperial(261), "10'-10½\"")
        self.assertEqual(units_to_sqft(240, 288), 120.0)

    def test_catalog_and_room_aliases(self) -> None:
        catalog = RoomCatalog.from_file()
        rooms = parse_room_names(
            "2 bedrooms, kitchen, living room, toilet, ots, stairs, porch",
            catalog=catalog,
        )
        self.assertEqual(len(rooms), 8)
        self.assertEqual([r.id for r in rooms[:2]], ["bedroom_1", "bedroom_2"])


class TestPipelineAndEntrypoints(unittest.TestCase):
    """Verify end-to-end pipeline, CLI, and Studio API generation."""

    def test_pipeline_and_exports(self) -> None:
        spec = build_spec_from_prompt(
            "20x30",
            "2 bedrooms, kitchen, living room, 2 toilets, store, ots, stairs, porch",
            open_sides=["front"],
        )
        pipeline = FloorPlanPipeline()
        result = pipeline.run(spec)
        self.assertEqual(len(result.layout.rooms), 10)

        with tempfile.TemporaryDirectory() as tmpdir:
            exported = pipeline.export_all(
                result,
                out_dir=Path(tmpdir),
                stem="smoke_20x30",
                formats=("svg", "png", "pdf", "dxf"),
            )
            ET.fromstring(exported["svg"].read_text(encoding="utf-8"))
            self.assertTrue(exported["png"].read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(exported["pdf"].read_bytes().startswith(b"%PDF-"))
            doc = ezdxf.readfile(exported["dxf"])
            self.assertIn("WALLS", doc.layers)

    def test_cli_happy_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = genFloormap.main(
                [
                    "--input",
                    "20x30 2 bedrooms, kitchen, living room, 2 toilets, store, ots, stairs, porch",
                    "--output",
                    tmpdir,
                    "--name",
                    "cli_smoke",
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads((Path(tmpdir) / "cli_smoke.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["ok"])
            self.assertTrue(Path(payload["files"]["png"]).is_file())

        err_rc = genFloormap.main(["--input", "10x10 3 bedrooms, kitchen", "--output", "/tmp/unused"])
        self.assertEqual(err_rc, 1)

    def test_studio_api_generate_and_export(self) -> None:
        status, body = ui.generate_studio_plan(
            {
                "plot": "30x40",
                "rooms": "2 bedrooms, kitchen, lobby, toilet, porch",
                "open_sides": ["front"],
            }
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        exp_status, data, ctype, _ = ui.export_studio_bytes(body["plan_id"], "png")
        self.assertEqual(exp_status, 200)
        self.assertEqual(ctype, "image/png")
        self.assertTrue(data.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
