"""CLI entrypoint for standalone floor plan generation (PNG + JSON output)."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any
import uuid

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from src.core.cad_render import FloorPlanPipeline
from src.core.models import SketchDraft, ValidationGateError, format_imperial, units_to_inches, units_to_sqft
from src.core.rules import (
    ArchitecturalRulesEngine,
    RoomCatalog,
    build_spec_from_prompt,
    build_spec_from_sketch_draft,
)
from src.core.solver import SolverError
from src.sketch.sketch_vision import extract_sketch_draft


_SINGLE_DIM = (
    r"\d+(?:\s*(?:'|ft\.?)(?:\s*-\s*\d+(?:\s*(?:½|1/2|\.5))?\s*(?:\"|in\.?)?|\s+\d+(?:\s*(?:½|1/2|\.5))?\s*(?:\"|in\.?))?|"
    r"\s*(?:½|1/2|\.5)?\s*(?:\"|in\.?)?)"
)
_COMBINED_INPUT_RE = re.compile(
    rf"^\s*(?P<plot>{_SINGLE_DIM}\s*[xX×]\s*{_SINGLE_DIM})\s*[,;:\-]?\s+(?P<rooms>.+?)\s*$",
    re.IGNORECASE,
)


def _split_input_text(raw_input: str) -> tuple[str, str]:
    """Split a combined '--input' string into (plot_dimensions, room_names)."""
    match = _COMBINED_INPUT_RE.match(raw_input)
    if not match:
        raise ValueError(
            f"Could not parse --input {raw_input!r}. Start with plot dimensions followed by rooms, "
            "e.g.: --input \"20x30 2 bedrooms, kitchen, living room, 2 toilets, store, ots, stairs, porch\""
        )
    return match.group("plot").strip(), match.group("rooms").strip()


def _resolve_output_target(raw_output: str, plot_str: str, explicit_name: str | None) -> tuple[Path, str]:
    """Resolve user-provided --output path into (target_dir, file_stem) with no auto ./output folder."""
    target = Path(raw_output).expanduser()
    if target.suffix.lower() in {".png", ".svg", ".pdf", ".dxf", ".json"}:
        out_dir = target.parent.resolve()
        stem = explicit_name.strip() if explicit_name else target.stem
    else:
        out_dir = target.resolve()
        stem = explicit_name.strip() if explicit_name else _default_stem(plot_str)
    return out_dir, stem


def _default_stem(plot_raw: str) -> str:
    """Create a collision-free filename stem from plot dimensions + timestamp."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", plot_raw.strip()).strip("_").lower() or "plan"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6]
    return f"{slug}_{ts}_{short_id}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="genFloormap",
        description="Generate a 2D architectural floor plan (.png + .json details) from --input and save to --output.",
    )
    parser.add_argument(
        "--input",
        dest="input_text",
        default=None,
        help="Combined plot dimensions and rooms, e.g. \"20x30 2 bedrooms, kitchen, living room, 2 toilets, store, ots, stairs, porch\"",
    )
    parser.add_argument(
        "--sketch",
        dest="sketch_path",
        default=None,
        help="Path to a handwritten floor-plan photo/image to convert into CAD output",
    )
    parser.add_argument(
        "--plot",
        dest="plot_override",
        default=None,
        help="Optional plot dimensions override (e.g. '30x50') when using --sketch",
    )
    parser.add_argument(
        "--sketch-front",
        dest="sketch_front",
        choices=["auto", "bottom", "top", "left", "right"],
        default="auto",
        help="Which edge of the sketch photo is FRONT (default: auto from FRONT label or Porch)",
    )
    parser.add_argument(
        "--save-draft",
        dest="save_draft",
        default=None,
        help="Optional path to save intermediate extracted SketchDraft JSON",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default=None,
        help="Destination folder path (or file path like /path/plan.png) where generated image and JSON will be saved",
    )
    parser.add_argument(
        "--open-sides",
        nargs="+",
        choices=["front", "rear", "left", "right"],
        default=["front"],
        help="Open exterior plot sides receiving daylight/ventilation (default: front)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Output filename stem without extension when --output is a folder (default: unique timestamped name)",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["png", "svg", "pdf", "dxf"],
        default=["png"],
        help="Image/CAD formats to export alongside JSON details (default: png)",
    )
    parser.add_argument("--title", default=None, help="Optional heading title on the plan")
    parser.add_argument("--config", default=None, help="Optional custom rules JSON config path")
    parser.add_argument("--timeout", type=float, default=None, help="Solver timeout in seconds")
    return parser


def _room_payload(room: Any) -> dict[str, Any]:
    area_sqft = sum(units_to_sqft(rc.width, rc.length) for rc in room.all_rects)
    return {
        "id": room.id,
        "type": room.type.value,
        "category": room.category.value,
        "label": room.label.replace("\n", " "),
        "x_inches": round(units_to_inches(room.x), 2),
        "y_inches": round(units_to_inches(room.y), 2),
        "width_inches": round(units_to_inches(room.width), 2),
        "length_inches": round(units_to_inches(room.length), 2),
        "area_sqft": round(area_sqft, 2),
        "rects": [
            {
                "x_inches": round(units_to_inches(rc.x), 2),
                "y_inches": round(units_to_inches(rc.y), 2),
                "width_inches": round(units_to_inches(rc.width), 2),
                "length_inches": round(units_to_inches(rc.length), 2),
            }
            for rc in room.all_rects
        ],
    }


def _emit_error(error_type: str, message: str, issues: list[dict[str, Any]] | None = None) -> int:
    payload = {
        "ok": False,
        "error_type": error_type,
        "error": message,
        "issues": issues or [],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    raw_input = (args.input_text or "").strip()
    raw_sketch = (args.sketch_path or "").strip()
    raw_output = (args.output_path or "").strip()

    if (not raw_input and not raw_sketch) or not raw_output:
        return _emit_error(
            "ArgumentError",
            "Provide (--input or --sketch) and --output, e.g.: "
            "python genFloormap.py --input \"20x30 2 bedrooms, kitchen, living room, 2 toilets, store, ots, stairs, porch\" --output \"/path/to/save_folder\" "
            "or python genFloormap.py --sketch sketch.jpg --output \"/path/to/save_folder\"",
        )

    draft_info: SketchDraft | None = None
    try:
        catalog = RoomCatalog.from_file(args.config) if args.config else RoomCatalog.from_file()
        engine = ArchitecturalRulesEngine(catalog=catalog)

        if raw_sketch:
            sketch_file = Path(raw_sketch).expanduser()
            if not sketch_file.is_file():
                raise FileNotFoundError(f"Sketch image not found: {sketch_file}")
            plot_ovr = (args.plot_override or raw_input or "").strip() or None
            open_ovr = args.open_sides if "--open-sides" in (argv or sys.argv[1:]) else None
            front_ovr = None if args.sketch_front == "auto" else args.sketch_front
            draft_info, _overlay = extract_sketch_draft(
                sketch_file,
                catalog=catalog,
                plot_override=plot_ovr,
                open_sides_override=open_ovr,
                front_edge_override=front_ovr,  # type: ignore[arg-type]
            )
            if args.save_draft:
                draft_path = Path(args.save_draft).expanduser()
                draft_path.parent.mkdir(parents=True, exist_ok=True)
                draft_path.write_text(draft_info.model_dump_json(indent=2) + "\n", encoding="utf-8")

            out_dir, stem = _resolve_output_target(raw_output, draft_info.plot_text, args.name)
            out_dir.mkdir(parents=True, exist_ok=True)
            spec = build_spec_from_sketch_draft(
                draft_info,
                plot_override=plot_ovr,
                open_sides_override=open_ovr,
                front_edge_override=args.sketch_front,  # type: ignore[arg-type]
                title=args.title,
                spec_id=stem,
                catalog=catalog,
            )
        else:
            plot_str, rooms_str = _split_input_text(raw_input)
            out_dir, stem = _resolve_output_target(raw_output, plot_str, args.name)
            out_dir.mkdir(parents=True, exist_ok=True)
            spec = build_spec_from_prompt(
                plot_str,
                rooms_str,
                open_sides=args.open_sides,
                title=args.title,
                spec_id=stem,
                catalog=catalog,
            )

        pipeline = FloorPlanPipeline(rules_engine=engine, timeout_seconds=args.timeout)
        result = pipeline.run(spec)
        exported = pipeline.export_all(
            result,
            out_dir=out_dir,
            stem=stem,
            formats=tuple(args.formats),
        )
    except ValidationGateError as exc:
        issues = [
            {"code": i.code, "severity": i.severity, "message": i.message, "room_ids": i.room_ids}
            for i in exc.report.errors
        ]
        return _emit_error(f"{exc.stage}ValidationError", str(exc), issues=issues)
    except SolverError as exc:
        return _emit_error("SolverError", str(exc))
    except Exception as exc:
        return _emit_error(type(exc).__name__, str(exc))

    files_map: dict[str, str] = {fmt: str(path.resolve()) for fmt, path in exported.items()}
    json_path = (out_dir / f"{stem}.json").resolve()
    files_map["json"] = str(json_path)

    payload = {
        "ok": True,
        "id": stem,
        "plot": f"{format_imperial(spec.width, compact=True)} × {format_imperial(spec.length, compact=True)}",
        "plot_width_inches": round(units_to_inches(spec.width), 2),
        "plot_length_inches": round(units_to_inches(spec.length), 2),
        "area_sqft": round(units_to_sqft(spec.width, spec.length), 2),
        "open_sides": [s.value for s in result.layout.open_sides],
        "output_dir": str(out_dir),
        "files": files_map,
        "rooms": [_room_payload(r) for r in result.layout.rooms],
        "counts": {
            "rooms": len(result.layout.rooms),
            "walls": len(result.artifacts.model.walls),
            "doors": len(result.artifacts.model.doors),
            "windows": len(result.artifacts.model.windows),
        },
        "warnings": (list(draft_info.warnings) if draft_info else []) + result.warnings,
    }
    if draft_info is not None:
        payload["from_sketch"] = True
        payload["ocr_diagnostics"] = draft_info.diagnostics

    json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    json_path.write_text(json_text + "\n", encoding="utf-8")
    print(json_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
