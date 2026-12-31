"""Standalone CAD Studio Web UI for genFloormap (zero dependency on src/floorplan_gen)."""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid

import cairosvg
from shapely.geometry import Polygon

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from src.core.cad_render import DXFRenderer, FloorPlanPipeline, PipelineResult
from src.core.models import (
    PlotSpec,
    SketchDraft,
    ValidationGateError,
    format_imperial,
    room_to_payload,
    units_to_inches,
    units_to_sqft,
)
from src.core.rules import (
    ArchitecturalRulesEngine,
    RoomCatalog,
    build_spec_from_prompt,
    build_spec_from_sketch_draft,
)
from src.core.solver import SolverError
from src.sketch.sketch_vision import extract_sketch_draft

_MAX_CACHED_PLANS = 8
_PLAN_CACHE: OrderedDict[str, tuple[PipelineResult, dict[str, Any]]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _store_plan(result: PipelineResult, summary: dict[str, Any]) -> str:
    """Save a generated plan in a bounded thread-safe LRU cache."""
    plan_id = uuid.uuid4().hex[:12]
    with _CACHE_LOCK:
        _PLAN_CACHE[plan_id] = (result, summary)
        while len(_PLAN_CACHE) > _MAX_CACHED_PLANS:
            _PLAN_CACHE.popitem(last=False)
    return plan_id


def _get_plan(plan_id: str | None) -> tuple[PipelineResult, dict[str, Any]] | None:
    """Return cached (PipelineResult, summary) by plan_id or most recent."""
    with _CACHE_LOCK:
        if plan_id:
            return _PLAN_CACHE.get(plan_id)
        if not _PLAN_CACHE:
            return None
        latest_key = next(reversed(_PLAN_CACHE))
        return _PLAN_CACHE[latest_key]


def _effective_plot_area_units(layout: Any) -> float:
    """Return actual enclosed plot area in squared half-inch units (excluding empty cutouts)."""
    if getattr(layout, "plot_polygon", None) and len(layout.plot_polygon) >= 3:
        poly = Polygon(layout.plot_polygon)
        if poly.is_valid and poly.area > 0:
            return float(poly.area)
    return float(max(1, layout.plot_width * layout.plot_length))


def _build_plan_summary(result: PipelineResult, elapsed_sec: float) -> dict[str, Any]:
    """Serialize solved layout details in genFloormap's structured JSON format."""
    layout = result.layout
    geom = result.artifacts.model
    rooms_out = [room_to_payload(room) for room in layout.rooms]
    plot_area_u = _effective_plot_area_units(layout)
    area_sqft = round(plot_area_u / (24.0 * 24.0), 2)
    room_area_sum = sum(
        float(Polygon(r.polygon).area)
        if (getattr(r, "polygon", None) and len(r.polygon) >= 3)
        else float(sum(rc.width * rc.length for rc in r.all_rects))
        for r in layout.rooms
    )
    fill_pct = round(100.0 * room_area_sum / max(1.0, plot_area_u), 1)
    summary: dict[str, Any] = {
        "ok": True,
        "plot": f"{format_imperial(layout.plot_width, compact=True)} × {format_imperial(layout.plot_length, compact=True)}",
        "area_sqft": area_sqft,
        "utilization_pct": fill_pct,
        "elapsed_sec": round(elapsed_sec, 2),
        "open_sides": [s.value for s in layout.open_sides],
        "front_edge": layout.front_edge,
        "plot_shape_kind": getattr(layout, "plot_shape_kind", "orthogonal_polygon" if layout.exclusion_rects else "rectangle"),
        "counts": {
            "rooms": len(layout.rooms),
            "walls": len(geom.walls),
            "doors": len(geom.doors),
            "windows": len(geom.windows),
        },
        "rooms": rooms_out,
        "warnings": result.warnings,
    }
    if layout.plot_polygon and len(layout.plot_polygon) >= 3:
        summary["plot_polygon_inches"] = [
            [round(units_to_inches(px), 2), round(units_to_inches(py), 2)]
            for px, py in layout.plot_polygon
        ]
    return summary


def _execute_studio_spec(
    spec_builder: Any,
    *,
    show_tags: bool,
    show_outer_dims: bool,
    timeout: Any,
    extra_warnings: list[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Shared execution and error-mapping helper for prompt and sketch Studio endpoints."""
    try:
        t0 = time.monotonic()
        catalog = RoomCatalog.from_file()
        catalog.style.show_outer_dimensions = show_outer_dims
        engine = ArchitecturalRulesEngine(catalog=catalog)
        spec: PlotSpec = spec_builder(catalog)
        t_lim = float(timeout) if timeout is not None else None
        pipeline = FloorPlanPipeline(rules_engine=engine, timeout_seconds=t_lim)
        result = pipeline.run(spec, show_tags=show_tags)
        elapsed = time.monotonic() - t0
    except ValidationGateError as exc:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {
            "ok": False,
            "error": str(exc),
            "issues": [
                {"code": i.code, "message": i.message, "room_ids": i.room_ids}
                for i in exc.report.errors
            ],
        }
    except (SolverError, ValueError) as exc:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)}
    except Exception as exc:
        return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    summary = _build_plan_summary(result, elapsed)
    if extra_warnings:
        summary["warnings"] = list(extra_warnings) + list(summary.get("warnings", []))
    plan_id = _store_plan(result, summary)
    summary["plan_id"] = plan_id
    summary["svg"] = result.svg_drawing.as_svg()
    return HTTPStatus.OK, summary


def generate_studio_plan(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Run genFloormap pipeline from a Studio UI JSON payload."""
    plot_dim = str(payload.get("plot", "")).strip()
    rooms_txt = str(payload.get("rooms", "")).strip()
    title = str(payload.get("title", "")).strip() or None
    open_sides = payload.get("open_sides") or ["front"]

    if not plot_dim or not rooms_txt:
        return HTTPStatus.BAD_REQUEST, {
            "ok": False,
            "error": "Enter both a plot size (e.g. 35x55) and room list.",
        }

    return _execute_studio_spec(
        lambda catalog: build_spec_from_prompt(
            plot_dim,
            rooms_txt,
            open_sides=open_sides,
            title=title,
            catalog=catalog,
        ),
        show_tags=bool(payload.get("show_tags", True)),
        show_outer_dims=bool(payload.get("show_outer_dimensions", False)),
        timeout=payload.get("timeout"),
    )


def extract_studio_sketch(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Extract an editable SketchDraft + annotated overlay PNG from a base64 sketch image."""
    raw_b64 = str(payload.get("image_base64", "")).strip()
    if not raw_b64:
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing 'image_base64' sketch image."}
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid base64 image: {exc}"}

    plot_override = str(payload.get("plot_override", "")).strip() or None
    open_sides = payload.get("open_sides")
    raw_front = str(payload.get("front_edge_override", "auto")).strip().lower()
    front_edge_ovr = raw_front if raw_front in ("top", "bottom", "left", "right") else None

    try:
        catalog = RoomCatalog.from_file()
        draft, overlay_png = extract_sketch_draft(
            img_bytes,
            catalog=catalog,
            plot_override=plot_override,
            open_sides_override=open_sides,
            front_edge_override=front_edge_ovr,  # type: ignore[arg-type]
        )
    except Exception as exc:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return HTTPStatus.OK, {
        "ok": True,
        "draft": draft.model_dump(mode="json"),
        "overlay_png_base64": base64.b64encode(overlay_png).decode("ascii"),
    }


def generate_studio_from_sketch(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Rectify an extracted/reviewed SketchDraft and render CAD SVG + exports."""
    raw_draft = payload.get("draft")
    if not isinstance(raw_draft, dict):
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing 'draft' object."}

    title = str(payload.get("title", "")).strip() or None
    front_edge_ovr = str(payload.get("front_edge_override", "auto")).strip().lower()
    if front_edge_ovr not in ("auto", "top", "bottom", "left", "right"):
        front_edge_ovr = "auto"
    shape_ovr = str(payload.get("plot_shape_override", "auto")).strip().lower()
    if shape_ovr not in ("auto", "rectangle", "orthogonal_polygon", "non_orthogonal"):
        shape_ovr = "auto"

    try:
        draft = SketchDraft(**raw_draft)
    except ValueError as exc:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "error": str(exc)}

    return _execute_studio_spec(
        lambda catalog: build_spec_from_sketch_draft(
            draft,
            front_edge_override=front_edge_ovr,  # type: ignore[arg-type]
            plot_shape_override=shape_ovr,  # type: ignore[arg-type]
            title=title,
            catalog=catalog,
        ),
        show_tags=bool(payload.get("show_tags", True)),
        show_outer_dims=bool(payload.get("show_outer_dimensions", False)),
        timeout=payload.get("timeout"),
        extra_warnings=list(draft.warnings),
    )


def export_studio_bytes(plan_id: str | None, fmt: str) -> tuple[int, bytes, str, str]:
    """Export a cached plan into png, svg, pdf, dxf, or json bytes."""
    cached = _get_plan(plan_id)
    if cached is None:
        return HTTPStatus.NOT_FOUND, b'{"ok":false,"error":"Plan not found or expired."}', "application/json", "error.json"

    result, summary = cached
    fmt = fmt.lower().strip()
    stem = f"genfloormap_{plan_id or 'plan'}"

    if fmt == "svg":
        return HTTPStatus.OK, result.svg_drawing.as_svg().encode("utf-8"), "image/svg+xml", f"{stem}.svg"
    if fmt == "png":
        png = cairosvg.svg2png(bytestring=result.svg_drawing.as_svg().encode("utf-8"))
        return HTTPStatus.OK, png, "image/png", f"{stem}.png"
    if fmt == "pdf":
        pdf = cairosvg.svg2pdf(bytestring=result.svg_drawing.as_svg().encode("utf-8"))
        return HTTPStatus.OK, pdf, "application/pdf", f"{stem}.pdf"
    if fmt == "dxf":
        with tempfile.TemporaryDirectory() as tmpdir:
            dxf_path = Path(tmpdir) / f"{stem}.dxf"
            DXFRenderer(style=RoomCatalog.from_file().style).export(
                result.artifacts, path=dxf_path, symbols=result.symbols
            )
            return HTTPStatus.OK, dxf_path.read_bytes(), "application/dxf", f"{stem}.dxf"
    if fmt == "json":
        clean_json = {k: v for k, v in summary.items() if k != "svg"}
        return (
            HTTPStatus.OK,
            json.dumps(clean_json, indent=2, ensure_ascii=False).encode("utf-8"),
            "application/json",
            f"{stem}.json",
        )
    return HTTPStatus.BAD_REQUEST, b'{"ok":false,"error":"Unsupported format."}', "application/json", "error.json"


_STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>genFloormap Studio</title>
  <style>
    :root {
      --dock-bg: #0f172a;
      --dock-card: #1e293b;
      --dock-border: #334155;
      --dock-text: #f1f5f9;
      --dock-muted: #94a3b8;
      --accent: #38bdf8;
      --accent-strong: #0284c7;
      --paper-bg: #f1f5f9;
      --surface: #ffffff;
      --ink: #0f172a;
      --border: #cbd5e1;
      --warn-bg: #fef3c7;
      --warn-fg: #92400e;
      --err-bg: #fee2e2;
      --err-fg: #991b1b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--paper-bg);
      color: var(--ink);
      height: 100vh;
      overflow: hidden;
      display: grid;
      grid-template-columns: clamp(350px, 26vw, 420px) 1fr;
    }
    /* Left Studio Dock */
    .dock {
      background: linear-gradient(180deg, #0b1324 0%, #0f172a 100%);
      color: var(--dock-text);
      border-right: 1px solid rgba(148, 163, 184, 0.16);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow-y: auto;
      scrollbar-width: thin;
      scrollbar-color: #334155 transparent;
      padding: 16px;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 10px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }
    .brand h1 {
      margin: 0;
      font-size: 16.5px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .brand span {
      font-size: 11px;
      padding: 3px 9px;
      border-radius: 999px;
      background: rgba(56, 189, 248, 0.14);
      border: 1px solid rgba(56, 189, 248, 0.25);
      color: var(--accent);
      font-weight: 600;
    }
    .section {
      background: rgba(30, 41, 59, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.16);
      border-radius: 12px;
      padding: 13px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      box-shadow: 0 4px 16px rgba(2, 6, 23, 0.22);
    }
    .sec-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .sec-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #93c5fd;
    }
    .draft-meta-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .meta-chip {
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.22);
      color: #e2e8f0;
    }
    .meta-chip.accent {
      background: rgba(56, 189, 248, 0.14);
      border-color: rgba(56, 189, 248, 0.32);
      color: #7dd3fc;
    }
    .dock-grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      align-items: end;
    }
    .field-group {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    label { font-size: 12px; color: #cbd5e1; font-weight: 500; }
    input[type="text"], textarea {
      width: 100%;
      background: #0f172a;
      color: var(--dock-text);
      border: 1px solid var(--dock-border);
      border-radius: 7px;
      padding: 8px 10px;
      font-size: 13px;
      font-family: inherit;
      outline: none;
    }
    input[type="text"]:focus, textarea:focus { border-color: var(--accent); }
    textarea { resize: vertical; min-height: 68px; line-height: 1.4; }
    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .chip-btn {
      background: #0f172a;
      color: #cbd5e1;
      border: 1px solid var(--dock-border);
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 11.5px;
      cursor: pointer;
    }
    .chip-btn:hover { border-color: var(--accent); color: #fff; }
    /* Compass Open Sides */
    .compass {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
      max-width: 240px;
      margin: 2px auto 0;
    }
    .side-pill {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 4px;
      padding: 6px 8px;
      border-radius: 7px;
      border: 1px solid var(--dock-border);
      background: #0f172a;
      font-size: 12px;
      cursor: pointer;
      user-select: none;
    }
    .side-pill.active {
      background: rgba(56, 189, 248, 0.2);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    .compass-center {
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 10px;
      color: var(--dock-muted);
      border: 1px dashed var(--dock-border);
      border-radius: 7px;
    }
    /* Room Counter Grid */
    .room-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    .room-stepper {
      display: flex;
      align-items: center;
      justify-content: space-between;
      background: #0f172a;
      border: 1px solid var(--dock-border);
      border-radius: 7px;
      padding: 4px 6px;
      font-size: 11.5px;
    }
    .stepper-btns { display: flex; align-items: center; gap: 4px; }
    .stepper-btns button {
      width: 20px; height: 20px;
      border-radius: 4px;
      border: 1px solid var(--dock-border);
      background: #1e293b;
      color: #e2e8f0;
      cursor: pointer;
      font-weight: 700;
      line-height: 1;
      padding: 0;
    }
    .stepper-btns button:hover { border-color: var(--accent); }
    .stepper-val { min-width: 14px; text-align: center; font-weight: 600; color: var(--accent); }
    .toggles { display: flex; flex-direction: column; gap: 7px; }
    .toggle-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 12px;
      color: #cbd5e1;
      cursor: pointer;
    }
    .gen-btn {
      width: 100%;
      padding: 11px 14px;
      border-radius: 8px;
      border: none;
      background: linear-gradient(135deg, #38bdf8, #0284c7);
      color: #fff;
      font-weight: 700;
      font-size: 14px;
      cursor: pointer;
      transition: opacity 0.15s;
    }
    .gen-btn:disabled { opacity: 0.55; cursor: wait; }
    .mode-switch {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      background: #0f172a;
      border: 1px solid var(--dock-border);
      border-radius: 8px;
      padding: 4px;
    }
    .mode-btn {
      border: none;
      background: transparent;
      color: var(--dock-muted);
      padding: 6px 8px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .mode-btn.active { background: var(--accent-strong); color: #fff; }
    select, input[type="file"] {
      width: 100%;
      background: #0f172a;
      color: var(--dock-text);
      border: 1px solid var(--dock-border);
      border-radius: 7px;
      padding: 7px 9px;
      font-size: 12px;
    }
    select:focus, input[type="file"]:focus { border-color: var(--accent); outline: none; }
    .sketch-lightbox {
      position: fixed;
      inset: 0;
      z-index: 9999;
      background: rgba(2, 6, 23, 0.88);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      cursor: zoom-out;
    }
    .sketch-lightbox.open { display: flex; }
    .sketch-lightbox img {
      max-width: 92vw;
      max-height: 90vh;
      object-fit: contain;
      border-radius: 8px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
      background: #fff;
      cursor: default;
    }
    .lightbox-close {
      position: fixed;
      top: 16px;
      right: 20px;
      background: #1e293b;
      color: #f8fafc;
      border: 1px solid #475569;
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
    }
    .lightbox-close:hover { background: #334155; }
    .draft-rooms {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 340px;
      overflow-y: auto;
      padding-right: 2px;
    }
    .draft-row {
      display: grid;
      grid-template-columns: 30px minmax(0, 1.1fr) minmax(0, 0.95fr) 28px;
      gap: 6px;
      align-items: center;
      font-size: 11.5px;
      background: rgba(15, 23, 42, 0.55);
      border: 1px solid rgba(51, 65, 85, 0.7);
      border-radius: 8px;
      padding: 5px;
    }
    .draft-row.is-fallback {
      border-color: rgba(245, 158, 11, 0.75);
      background: rgba(120, 53, 15, 0.25);
    }
    .draft-num-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      height: 24px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      background: rgba(56, 189, 248, 0.16);
      color: #7dd3fc;
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .draft-row.is-fallback .draft-num-badge {
      background: rgba(245, 158, 11, 0.2);
      color: #fcd34d;
      border-color: rgba(245, 158, 11, 0.45);
    }
    .draft-warn-chip {
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 6px 8px;
      border-radius: 7px;
      font-size: 11px;
      font-weight: 600;
      background: rgba(120, 53, 15, 0.35);
      color: #fcd34d;
      border: 1px solid rgba(245, 158, 11, 0.5);
    }
    .draft-warn-chip button {
      background: rgba(245, 158, 11, 0.22);
      color: #fef3c7;
      border: 1px solid rgba(245, 158, 11, 0.55);
      border-radius: 5px;
      padding: 3px 7px;
      font-size: 10.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
    }
    .draft-warn-chip button:hover { background: rgba(245, 158, 11, 0.4); }
    .draft-row select, .draft-row input[type="text"] {
      padding: 6px 7px;
      font-size: 12px;
    }
    .draft-row button {
      background: rgba(127, 29, 29, 0.85);
      color: #fecaca;
      border: 1px solid rgba(248, 113, 113, 0.25);
      border-radius: 6px;
      height: 30px;
      cursor: pointer;
      font-weight: 700;
    }
    .draft-row button:hover { background: #991b1b; color: #fff; }
    .history-list { display: flex; flex-direction: column; gap: 5px; }
    .hist-item {
      background: #0f172a;
      border: 1px solid var(--dock-border);
      border-radius: 6px;
      padding: 6px 8px;
      font-size: 11.5px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      color: #cbd5e1;
    }
    .hist-item:hover { border-color: var(--accent); }

    /* Right Workspace */
    .workspace {
      display: grid;
      grid-template-rows: 52px 1fr 220px;
      height: 100vh;
      overflow: hidden;
    }
    .toolbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      gap: 12px;
    }
    .tb-group { display: flex; align-items: center; gap: 6px; }
    .tb-btn {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
      cursor: pointer;
    }
    .tb-btn:hover { background: #f8fafc; border-color: #94a3b8; }
    .tb-btn.active { background: #0284c7; color: #fff; border-color: #0284c7; }
    .tb-btn:disabled { opacity: 0.4; cursor: default; }
    .compare-grid {
      position: absolute;
      inset: 0;
      display: none;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      padding: 14px;
      overflow: auto;
      cursor: default;
    }
    .compare-grid.open { display: grid; }
    .cmp-card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 10px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
      min-height: 260px;
    }
    .cmp-head {
      padding: 8px 12px;
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      font-weight: 700;
      color: var(--ink);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .cmp-head span { font-size: 11px; color: #64748b; font-weight: 500; }
    .cmp-body {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 10px;
      overflow: hidden;
      background: #f8fafc;
      position: relative;
    }
    .cmp-body img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      cursor: zoom-in;
      border-radius: 4px;
    }
    .cmp-cad-box {
      width: 100%;
      height: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: zoom-in;
    }
    .cmp-cad-box svg {
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      display: block;
      background: #fff;
    }
    .cmp-placeholder {
      color: #64748b;
      font-size: 12.5px;
      text-align: center;
      padding: 16px;
      line-height: 1.4;
    }
    .stats-pill {
      font-size: 12px;
      color: #475569;
      background: #f1f5f9;
      padding: 4px 10px;
      border-radius: 999px;
      font-weight: 500;
    }
    .canvas-wrap {
      position: relative;
      overflow: hidden;
      background-color: #e2e8f0;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: grab;
    }
    .canvas-wrap.grid-on {
      background-image:
        linear-gradient(to right, rgba(148, 163, 184, 0.25) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(148, 163, 184, 0.25) 1px, transparent 1px);
      background-size: 24px 24px;
    }
    .canvas-wrap:active { cursor: grabbing; }
    #svgStage {
      transform-origin: center center;
      transition: transform 0.05s linear;
      box-shadow: 0 14px 36px rgba(15, 23, 42, 0.14);
      background: #fff;
      border-radius: 4px;
    }
    #svgStage svg { display: block; max-width: none; max-height: none; }
    .empty-msg {
      color: #475569;
      font-size: 14px;
      text-align: center;
      max-width: 360px;
      line-height: 1.5;
    }
    .status-banner {
      position: absolute;
      top: 12px;
      left: 50%;
      transform: translateX(-50%);
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 12.5px;
      font-weight: 600;
      z-index: 10;
      display: none;
      box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }
    .status-banner.err { display: block; background: var(--err-bg); color: var(--err-fg); }

    /* Bottom Inspector Drawer */
    .inspector {
      background: var(--surface);
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .tabs {
      display: flex;
      border-bottom: 1px solid var(--border);
      padding: 0 14px;
      gap: 4px;
      background: #f8fafc;
    }
    .tab-btn {
      border: none;
      background: none;
      padding: 8px 12px;
      font-size: 12px;
      font-weight: 600;
      color: #64748b;
      cursor: pointer;
      border-bottom: 2px solid transparent;
    }
    .tab-btn.active { color: var(--accent-strong); border-bottom-color: var(--accent-strong); }
    .tab-body { flex: 1; overflow: auto; padding: 10px 16px; font-size: 12.5px; }
    table { width: 100%; border-collapse: collapse; }
    th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #e2e8f0; }
    th { font-size: 11px; text-transform: uppercase; color: #64748b; }
    pre { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; }
    .warn-item {
      background: var(--warn-bg);
      color: var(--warn-fg);
      padding: 6px 10px;
      border-radius: 6px;
      margin-bottom: 6px;
      font-size: 12px;
    }
    @media (max-width: 900px) {
      body { grid-template-columns: 1fr; height: auto; overflow: auto; }
      .dock { height: auto; }
      .workspace { height: 85vh; }
    }
  </style>
</head>
<body>
  <aside class="dock">
    <div class="brand">
      <h1>genFloormap Studio</h1>
      <span>Standalone</span>
    </div>

    <div class="mode-switch">
      <button class="mode-btn active" id="modePromptBtn" onclick="switchMode('prompt')">Text Prompt</button>
      <button class="mode-btn" id="modeSketchBtn" onclick="switchMode('sketch')">From Sketch</button>
    </div>

    <div id="sketchDock" style="display:none; flex-direction:column; gap:12px;">
      <div class="section">
        <div class="sec-title">1. Upload Handwritten Sketch</div>
        <input id="sketchFile" type="file" accept="image/*" />
        <label for="sketchFrontSel">Front Side on Sketch Photo</label>
        <select id="sketchFrontSel">
          <option value="auto" selected>Auto-detect (keep original orientation)</option>
          <option value="bottom">Bottom edge is Front</option>
          <option value="top">Top edge is Front</option>
          <option value="left">Left edge is Front</option>
          <option value="right">Right edge is Front</option>
        </select>
        <label for="sketchPlotOverride">Plot Size Override (W x L, e.g. 20x40)</label>
        <input id="sketchPlotOverride" type="text" placeholder="Auto-detect from sketch" />
        <button id="extractBtn" class="gen-btn" onclick="extractSketch()">Extract Layout Draft</button>
      </div>

      <div class="section" id="draftReviewSec" style="display:none;">
        <div class="sec-head">
          <div class="sec-title">2. Review Detected Rooms</div>
          <span class="meta-chip accent" id="draftRoomsCountChip">0 Rooms</span>
        </div>
        <div class="draft-meta-row">
          <span class="meta-chip" id="draftShapeChip">Shape: Rectangle</span>
          <span class="meta-chip" id="draftFrontChip">Front: Bottom</span>
        </div>
        <div class="field-group">
          <label for="draftPlotInput">Plot Size (W × L)</label>
          <div style="display:flex; gap:5px; align-items:center;">
            <input id="draftPlotInput" type="text" style="flex:1; min-width:0;" oninput="updateDraftAspectHint()" />
            <button type="button" class="chip-btn" onclick="swapDraftPlotDims()" title="Manually swap Width and Length" style="padding:7px 8px; white-space:nowrap;">W↔L</button>
          </div>
        </div>
        <div id="draftEstChip" class="draft-warn-chip">
          <span>! Estimated — please verify W×L</span>
        </div>
        <div id="draftAspectChip" class="draft-warn-chip">
          <span id="draftAspectText">! Portrait sketch — W > L detected</span>
          <button type="button" onclick="swapDraftPlotDims()">Swap W↔L</button>
        </div>
        <div class="dock-grid-2">
          <div class="field-group">
            <label for="draftFrontSel">Front Edge</label>
            <select id="draftFrontSel">
              <option value="auto" selected>Auto-detect</option>
              <option value="bottom">Bottom</option>
              <option value="top">Top</option>
              <option value="left">Left</option>
              <option value="right">Right</option>
            </select>
          </div>
          <div class="field-group">
            <label for="draftShapeSel">Shape</label>
            <select id="draftShapeSel">
              <option value="auto" selected>Auto-detect</option>
              <option value="rectangle">Rectangle</option>
              <option value="orthogonal_polygon">Irregular</option>
              <option value="non_orthogonal">Slanted</option>
            </select>
          </div>
        </div>
        <div class="draft-rooms" id="draftRoomsList"></div>
        <label class="toggle-row" style="padding: 4px 2px;">
          <span>Show Plot Dimensions on CAD</span>
          <input id="sketchShowOuterDims" type="checkbox" onchange="onOuterDimsToggle(this.checked)" />
        </label>
        <button id="sketchGenBtn" class="gen-btn" onclick="generateFromSketch()">Generate CAD Plan</button>
      </div>
    </div>

    <div id="promptDock" style="display:flex; flex-direction:column; gap:14px;">
    <div class="section">
      <div class="sec-title">1. Plot Size</div>
      <input id="plotInput" type="text" value="35x55" placeholder="e.g. 30x40 or 25x50" />
      <div class="presets">
        <button class="chip-btn" onclick="setPlot('20x30')">20x30</button>
        <button class="chip-btn" onclick="setPlot('25x50')">25x50</button>
        <button class="chip-btn" onclick="setPlot('30x40')">30x40</button>
        <button class="chip-btn" onclick="setPlot('35x55')">35x55</button>
        <button class="chip-btn" onclick="setPlot('40x60')">40x60</button>
        <button class="chip-btn" onclick="setPlot('50x40')">50x40</button>
      </div>
    </div>

    <div class="section">
      <div class="sec-title">2. Quick Room Builder</div>
      <div class="room-grid" id="roomSteppers"></div>
      <label for="roomsInput">Room Prompt (editable directly)</label>
      <textarea id="roomsInput">2 bedrooms, living room, dining room, kitchen, lobby, store, pooja, 2 toilets, ots, stairs, porch</textarea>
    </div>

    <div class="section">
      <div class="sec-title">3. Open Plot Sides</div>
      <div class="compass">
        <div></div>
        <div class="side-pill" data-side="rear" onclick="toggleSide(this)">Rear</div>
        <div></div>
        <div class="side-pill" data-side="left" onclick="toggleSide(this)">Left</div>
        <div class="compass-center">PLOT</div>
        <div class="side-pill" data-side="right" onclick="toggleSide(this)">Right</div>
        <div></div>
        <div class="side-pill active" data-side="front" onclick="toggleSide(this)">Front</div>
        <div></div>
      </div>
    </div>

    <div class="section">
      <div class="sec-title">4. Display &amp; Title</div>
      <input id="titleInput" type="text" placeholder="Optional drawing title" />
      <div class="toggles">
        <label class="toggle-row">
          <span>Show Door/Window Tags (D1, W, V)</span>
          <input id="showTags" type="checkbox" checked />
        </label>
        <label class="toggle-row">
          <span>Show Outer Plot Dimensions</span>
          <input id="showOuterDims" type="checkbox" onchange="onOuterDimsToggle(this.checked)" />
        </label>
      </div>
    </div>

    <button id="genBtn" class="gen-btn" onclick="generatePlan()">Generate Floor Plan</button>
    </div>

    <div class="section" id="historySec" style="display:none;">
      <div class="sec-title">Recent Plans</div>
      <div class="history-list" id="historyList"></div>
    </div>
  </aside>

  <main class="workspace">
    <div class="toolbar">
      <div class="tb-group">
        <button class="tb-btn" onclick="zoomBy(0.85)">-</button>
        <button class="tb-btn" onclick="resetView()">Fit</button>
        <button class="tb-btn" onclick="zoomBy(1.18)">+</button>
        <button class="tb-btn" onclick="toggleGrid()">Grid</button>
        <button class="tb-btn" id="compareBtn" onclick="toggleCompareMode()">Compare 3 Views</button>
        <span class="stats-pill" id="statsPill">Ready</span>
      </div>
      <div class="tb-group">
        <button class="tb-btn export-btn" disabled onclick="downloadPlan('png')">PNG</button>
        <button class="tb-btn export-btn" disabled onclick="downloadPlan('svg')">SVG</button>
        <button class="tb-btn export-btn" disabled onclick="downloadPlan('pdf')">PDF</button>
        <button class="tb-btn export-btn" disabled onclick="downloadPlan('dxf')">DXF</button>
        <button class="tb-btn export-btn" disabled onclick="downloadPlan('json')">JSON</button>
      </div>
    </div>

    <div class="canvas-wrap grid-on" id="canvasWrap">
      <div class="status-banner" id="errBanner"></div>
      <div id="svgStage">
        <div class="empty-msg" style="padding: 40px;">
          Configure plot dimensions &amp; rooms on the left and click <b>Generate Floor Plan</b> (or press <b>Ctrl+Enter</b>).
        </div>
      </div>
      <div id="compareStage" class="compare-grid">
        <div class="cmp-card">
          <div class="cmp-head">1. Original Uploaded Sketch <span>Click to zoom</span></div>
          <div class="cmp-body">
            <img id="cmpOrigImg" style="display:none;" alt="Original Uploaded Sketch" onclick="openImageLightbox(this.src)" />
            <div id="cmpOrigEmpty" class="cmp-placeholder">Choose a handwritten sketch image on the left.</div>
          </div>
        </div>
        <div class="cmp-card">
          <div class="cmp-head">2. Detected Overlay (CV + PaddleOCR) <span>Click to zoom</span></div>
          <div class="cmp-body">
            <img id="cmpOverlayImg" style="display:none;" alt="Detected Sketch Overlay" onclick="openImageLightbox(this.src)" />
            <div id="cmpOverlayEmpty" class="cmp-placeholder">Click <b>Extract Layout Draft</b> to see detected walls &amp; rooms.</div>
          </div>
        </div>
        <div class="cmp-card">
          <div class="cmp-head">3. Generated CAD Floor Plan <span>Click to zoom</span></div>
          <div class="cmp-body">
            <div id="cmpCadBox" class="cmp-cad-box" style="display:none;" onclick="openCadLightbox()"></div>
            <div id="cmpCadEmpty" class="cmp-placeholder">Click <b>Generate CAD Plan</b> to render final CAD output.</div>
          </div>
        </div>
      </div>
    </div>

    <section class="inspector">
      <div class="tabs">
        <button class="tab-btn active" onclick="switchTab('rooms', this)">Room Schedule</button>
        <button class="tab-btn" onclick="switchTab('warnings', this)">Warnings (<span id="warnCount">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('json', this)">JSON Output</button>
      </div>
      <div class="tab-body" id="tabRooms">No plan generated yet.</div>
      <div class="tab-body" id="tabWarnings" style="display:none;">No warnings.</div>
      <div class="tab-body" id="tabJson" style="display:none;"><pre>{}</pre></div>
    </section>
  </main>

  <script>
    const ROOM_DEFS = [
      { key: "bedroom", singular: "bedroom", plural: "bedrooms", label: "Bedroom", def: 2 },
      { key: "living room", singular: "living room", plural: "living rooms", label: "Living", def: 1 },
      { key: "dining room", singular: "dining room", plural: "dining rooms", label: "Dining", def: 1 },
      { key: "lobby", singular: "lobby", plural: "lobbies", label: "Lobby", def: 1 },
      { key: "kitchen", singular: "kitchen", plural: "kitchens", label: "Kitchen", def: 1 },
      { key: "toilet", singular: "toilet", plural: "toilets", label: "Toilet", def: 2 },
      { key: "store", singular: "store", plural: "stores", label: "Store", def: 1 },
      { key: "puja", singular: "pooja", plural: "poojas", label: "Pooja", def: 1 },
      { key: "ots", singular: "ots", plural: "ots", label: "O.T.S.", def: 1 },
      { key: "stairs", singular: "stairs", plural: "stairs", label: "Stairs", def: 1 },
      { key: "porch", singular: "porch", plural: "porches", label: "Porch", def: 1 },
    ];
    const counts = Object.fromEntries(ROOM_DEFS.map(r => [r.key, r.def]));
    let currentPlanId = null;
    let zoom = 1.0, panX = 0, panY = 0, dragging = false, startX = 0, startY = 0;
    const history = [];

    function renderSteppers() {
      const box = document.getElementById("roomSteppers");
      box.innerHTML = ROOM_DEFS.map(r => `
        <div class="room-stepper">
          <span>${r.label}</span>
          <div class="stepper-btns">
            <button onclick="stepRoom('${r.key}', -1)">-</button>
            <span class="stepper-val" id="cnt_${r.key}">${counts[r.key]}</span>
            <button onclick="stepRoom('${r.key}', 1)">+</button>
          </div>
        </div>
      `).join("");
    }

    function stepRoom(key, delta) {
      counts[key] = Math.max(0, Math.min(8, (counts[key] || 0) + delta));
      document.getElementById("cnt_" + key).textContent = counts[key];
      const parts = [];
      for (const r of ROOM_DEFS) {
        const c = counts[r.key] || 0;
        if (c === 1) parts.push(r.singular);
        else if (c > 1) parts.push(`${c} ${r.plural}`);
      }
      document.getElementById("roomsInput").value = parts.join(", ");
    }

    function setPlot(val) { document.getElementById("plotInput").value = val; }
    function toggleSide(el) { el.classList.toggle("active"); }

    function activeSides() {
      const sides = [...document.querySelectorAll(".side-pill.active")].map(e => e.dataset.side);
      return sides.length ? sides : ["front"];
    }

    function applyTransform() {
      document.getElementById("svgStage").style.transform = `translate(${panX}px, ${panY}px) scale(${zoom})`;
    }
    function zoomBy(factor) { zoom = Math.max(0.2, Math.min(4.0, zoom * factor)); applyTransform(); }
    function resetView() {
      const wrap = document.getElementById("canvasWrap");
      const svg = document.querySelector("#svgStage svg");
      if (!svg) { zoom = 1; panX = 0; panY = 0; applyTransform(); return; }
      const sw = svg.viewBox.baseVal.width || svg.getBoundingClientRect().width;
      const sh = svg.viewBox.baseVal.height || svg.getBoundingClientRect().height;
      const scale = Math.min((wrap.clientWidth - 48) / sw, (wrap.clientHeight - 48) / sh, 1.4);
      zoom = Math.max(0.25, scale);
      panX = 0; panY = 0;
      applyTransform();
    }
    function toggleGrid() { document.getElementById("canvasWrap").classList.toggle("grid-on"); }

    const wrap = document.getElementById("canvasWrap");
    wrap.addEventListener("mousedown", e => { if (compareMode) return; dragging = true; startX = e.clientX - panX; startY = e.clientY - panY; });
    window.addEventListener("mousemove", e => { if (!dragging) return; panX = e.clientX - startX; panY = e.clientY - startY; applyTransform(); });
    window.addEventListener("mouseup", () => { dragging = false; });
    wrap.addEventListener("wheel", e => { if (compareMode) return; e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.09 : 0.92); }, { passive: false });

    function switchTab(name, btn) {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("tabRooms").style.display = name === "rooms" ? "block" : "none";
      document.getElementById("tabWarnings").style.display = name === "warnings" ? "block" : "none";
      document.getElementById("tabJson").style.display = name === "json" ? "block" : "none";
    }

    function showPlan(data) {
      currentPlanId = data.plan_id;
      currentCadSvg = data.svg;
      document.querySelectorAll(".export-btn").forEach(b => b.disabled = false);
      document.getElementById("svgStage").innerHTML = data.svg;
      const cmpCadBox = document.getElementById("cmpCadBox");
      cmpCadBox.innerHTML = data.svg;
      cmpCadBox.style.display = "flex";
      document.getElementById("cmpCadEmpty").style.display = "none";
      resetView();
      const shapeMap = {
        orthogonal_polygon: "Irregular",
        non_orthogonal: "Slanted",
        rectangle: "Rectangle",
      };
      const shapeBadge = shapeMap[data.plot_shape_kind] || "Rectangle";
      const frontTag = data.front_edge ? ` | Front: ${data.front_edge.toUpperCase()}` : "";
      document.getElementById("statsPill").textContent =
        `${data.plot} | ${shapeBadge}${frontTag} | ${data.area_sqft} sqft | Fill ${data.utilization_pct}% | ${data.elapsed_sec}s`;

      const rows = data.rooms.map(r => `
        <tr>
          <td><code>${r.id}</code></td>
          <td>${r.label}</td>
          <td>${r.area_sqft} sq.ft</td>
          <td>${r.rects.length}</td>
        </tr>
      `).join("");
      document.getElementById("tabRooms").innerHTML =
        `<table><thead><tr><th>ID</th><th>Label &amp; Size</th><th>Area</th><th>Rects</th></tr></thead><tbody>${rows}</tbody></table>`;

      const warns = data.warnings || [];
      document.getElementById("warnCount").textContent = warns.length;
      document.getElementById("tabWarnings").innerHTML = warns.length
        ? warns.map(w => `<div class="warn-item">${w}</div>`).join("")
        : "No warnings.";

      const jsonCopy = { ...data }; delete jsonCopy.svg;
      document.getElementById("tabJson").innerHTML = `<pre>${JSON.stringify(jsonCopy, null, 2)}</pre>`;
    }

    function addHistory(data) {
      history.unshift(data);
      if (history.length > 6) history.pop();
      const sec = document.getElementById("historySec");
      const list = document.getElementById("historyList");
      sec.style.display = "flex";
      list.innerHTML = history.map((h, i) => `
        <div class="hist-item" onclick="showPlan(history[${i}])">
          <span>${h.plot} (${h.counts.rooms} rooms)</span>
          <span>${h.utilization_pct}%</span>
        </div>
      `).join("");
    }

    async function generatePlan() {
      const btn = document.getElementById("genBtn");
      const err = document.getElementById("errBanner");
      err.classList.remove("err");
      err.textContent = "";
      btn.disabled = true;
      btn.textContent = "Solving Layout...";
      try {
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            plot: document.getElementById("plotInput").value,
            rooms: document.getElementById("roomsInput").value,
            open_sides: activeSides(),
            title: document.getElementById("titleInput").value,
            show_tags: document.getElementById("showTags").checked,
            show_outer_dimensions: document.getElementById("showOuterDims").checked,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          err.textContent = data.error || "Failed to generate floor plan.";
          err.classList.add("err");
          return;
        }
        showPlan(data);
        addHistory(data);
      } catch (e) {
        err.textContent = "Request failed: " + e.message;
        err.classList.add("err");
      } finally {
        btn.disabled = false;
        btn.textContent = "Generate Floor Plan";
      }
    }

    function downloadPlan(fmt) {
      if (!currentPlanId) return;
      window.location.href = `/api/export?plan_id=${encodeURIComponent(currentPlanId)}&fmt=${encodeURIComponent(fmt)}`;
    }

    let currentDraft = null;
    let activeMode = "prompt";
    let compareMode = false;
    let currentOriginalB64 = "";
    let currentCadSvg = "";
    const ROOM_TYPES_OPT = ["bedroom","porch","kitchen","living_room","dining_room","store","toilet","puja","ots","lobby","staircase"];

    function setCompareMode(enabled) {
      compareMode = !!enabled;
      document.getElementById("compareStage").classList.toggle("open", compareMode);
      document.getElementById("svgStage").style.display = compareMode ? "none" : "block";
      document.getElementById("compareBtn").classList.toggle("active", compareMode);
      document.getElementById("canvasWrap").style.cursor = compareMode ? "default" : "grab";
    }

    function toggleCompareMode() {
      setCompareMode(!compareMode);
    }

    function switchMode(mode) {
      const isSketch = mode === "sketch";
      activeMode = isSketch ? "sketch" : "prompt";
      document.getElementById("modePromptBtn").classList.toggle("active", !isSketch);
      document.getElementById("modeSketchBtn").classList.toggle("active", isSketch);
      document.getElementById("promptDock").style.display = isSketch ? "none" : "flex";
      document.getElementById("sketchDock").style.display = isSketch ? "flex" : "none";
      setCompareMode(isSketch);
    }

    function onOuterDimsToggle(checked) {
      const val = !!checked;
      document.getElementById("showOuterDims").checked = val;
      const sk = document.getElementById("sketchShowOuterDims");
      if (sk) sk.checked = val;
      if (activeMode === "sketch" && currentDraft && currentCadSvg) {
        generateFromSketch();
      } else if (activeMode === "prompt" && currentCadSvg) {
        generatePlan();
      }
    }

    document.getElementById("sketchFile").addEventListener("change", async e => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const b64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      currentOriginalB64 = b64;
      const origImg = document.getElementById("cmpOrigImg");
      origImg.src = b64;
      origImg.style.display = "block";
      document.getElementById("cmpOrigEmpty").style.display = "none";
      setCompareMode(true);
    });

    function updateDraftAspectHint() {
      const chip = document.getElementById("draftAspectChip");
      const txt = document.getElementById("draftAspectText");
      const origImg = document.getElementById("cmpOrigImg");
      if (!chip || !txt || !origImg || !origImg.naturalWidth || !origImg.naturalHeight) {
        if (chip) chip.style.display = "none";
        return;
      }
      const raw = (document.getElementById("draftPlotInput").value || "").trim();
      const m = raw.match(/^\\s*(\\d+(?:\\.\\d+)?)\\s*[xX×]\\s*(\\d+(?:\\.\\d+)?)\\s*$/);
      if (!m) { chip.style.display = "none"; return; }
      const pw = parseFloat(m[1]), pl = parseFloat(m[2]);
      const iw = origImg.naturalWidth, ih = origImg.naturalHeight;
      if (pw > pl && ih > iw * 1.15) {
        txt.textContent = `! Portrait sketch — W > L (${raw})`;
        chip.style.display = "flex";
      } else if (pl > pw && iw > ih * 1.15) {
        txt.textContent = `! Landscape sketch — L > W (${raw})`;
        chip.style.display = "flex";
      } else {
        chip.style.display = "none";
      }
    }

    function escapeHtmlAttr(str) {
      return String(str || "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
    }

    function renderDraftRooms() {
      const list = document.getElementById("draftRoomsList");
      const countEl = document.getElementById("draftRoomsCountChip");
      if (!currentDraft) {
        list.innerHTML = "";
        if (countEl) countEl.textContent = "0 Rooms";
        return;
      }
      if (countEl) countEl.textContent = `${currentDraft.rooms.length} Room${currentDraft.rooms.length === 1 ? "" : "s"}`;
      list.innerHTML = currentDraft.rooms.map((r, idx) => {
        const badgeNum = r.overlay_index != null ? r.overlay_index : (idx + 1);
        const isFallback = r.ocr_engine === "fallback";
        return `
        <div class="draft-row ${isFallback ? "is-fallback" : ""}">
          <span class="draft-num-badge" title="Matches #${badgeNum} on overlay">#${badgeNum}</span>
          <select onchange="currentDraft.rooms[${idx}].type = this.value; currentDraft.rooms[${idx}].label = this.value.toUpperCase().replace('_',' ');">
            ${ROOM_TYPES_OPT.map(t => `<option value="${t}" ${r.type === t ? "selected" : ""}>${t} (${r.ocr_engine})</option>`).join("")}
          </select>
          <input type="text" value="${escapeHtmlAttr(r.label)}" onchange="currentDraft.rooms[${idx}].label = this.value;" />
          <button onclick="currentDraft.rooms.splice(${idx}, 1); renderDraftRooms();">×</button>
        </div>`;
      }).join("");
    }

    async function extractSketch() {
      const fileInput = document.getElementById("sketchFile");
      const err = document.getElementById("errBanner");
      err.classList.remove("err"); err.textContent = "";
      if (!fileInput.files || !fileInput.files[0]) {
        err.textContent = "Choose a handwritten sketch image first.";
        err.classList.add("err");
        return;
      }
      const btn = document.getElementById("extractBtn");
      btn.disabled = true; btn.textContent = "Running CV + OCR...";
      try {
        const b64 = currentOriginalB64 || await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = reject;
          reader.readAsDataURL(fileInput.files[0]);
        });
        currentOriginalB64 = b64;
        const origImg = document.getElementById("cmpOrigImg");
        origImg.src = b64;
        origImg.style.display = "block";
        document.getElementById("cmpOrigEmpty").style.display = "none";
        const res = await fetch("/api/sketch/extract", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_base64: b64,
            plot_override: document.getElementById("sketchPlotOverride").value,
            front_edge_override: document.getElementById("sketchFrontSel").value,
            open_sides: activeSides(),
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          err.textContent = data.error || "Sketch extraction failed.";
          err.classList.add("err");
          return;
        }
        currentDraft = data.draft;
        document.getElementById("draftReviewSec").style.display = "flex";
        document.getElementById("draftPlotInput").value = currentDraft.plot_text;
        const detFront = currentDraft.front_edge || currentDraft.front_edge_detected || "bottom";
        document.getElementById("draftFrontSel").value = detFront;
        const shapeNames = {
          orthogonal_polygon: "Irregular",
          non_orthogonal: "Slanted",
          rectangle: "Rectangle",
        };
        document.getElementById("draftShapeChip").textContent =
          "Shape: " + (shapeNames[currentDraft.plot_shape_kind] || "Rectangle");
        document.getElementById("draftShapeSel").value = "auto";
        document.getElementById("draftFrontChip").textContent = "Front: " + detFront.toUpperCase();
        const estChip = document.getElementById("draftEstChip");
        if (estChip) estChip.style.display = currentDraft.plot_text_estimated ? "flex" : "none";
        updateDraftAspectHint();
        const cmpOv = document.getElementById("cmpOverlayImg");
        if (data.overlay_png_base64) {
          const ovSrc = "data:image/png;base64," + data.overlay_png_base64;
          cmpOv.src = ovSrc;
          cmpOv.style.display = "block";
          document.getElementById("cmpOverlayEmpty").style.display = "none";
        }
        setCompareMode(true);
        renderDraftRooms();
      } catch (e) {
        err.textContent = "Extract failed: " + e.message;
        err.classList.add("err");
      } finally {
        btn.disabled = false; btn.textContent = "Extract Layout Draft";
      }
    }

    function swapDraftPlotDims() {
      const inp = document.getElementById("draftPlotInput");
      const raw = (inp.value || "").trim();
      const m = raw.match(/^\\s*([^xX×]+?)\\s*[xX×]\\s*([^xX×]+?)\\s*$/);
      if (m) {
        inp.value = m[2].trim() + "x" + m[1].trim();
        if (currentDraft) currentDraft.plot_text = inp.value;
        updateDraftAspectHint();
      }
    }

    async function generateFromSketch() {
      if (!currentDraft) return;
      const err = document.getElementById("errBanner");
      err.classList.remove("err"); err.textContent = "";
      currentDraft.plot_text = document.getElementById("draftPlotInput").value.trim() || currentDraft.plot_text;
      const btn = document.getElementById("sketchGenBtn");
      btn.disabled = true; btn.textContent = "Rectifying Layout...";
      try {
        const res = await fetch("/api/sketch/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            draft: currentDraft,
            front_edge_override: document.getElementById("draftFrontSel").value,
            plot_shape_override: document.getElementById("draftShapeSel").value,
            title: document.getElementById("titleInput").value,
            show_tags: document.getElementById("showTags").checked,
            show_outer_dimensions: document.getElementById("showOuterDims").checked,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          err.textContent = data.error || "Failed to generate CAD plan from sketch.";
          err.classList.add("err");
          return;
        }
        showPlan(data);
        addHistory(data);
      } catch (e) {
        err.textContent = "Sketch CAD failed: " + e.message;
        err.classList.add("err");
      } finally {
        btn.disabled = false; btn.textContent = "Generate CAD Plan";
      }
    }

    function openImageLightbox(src) {
      if (!src) return;
      document.getElementById("sketchLightboxImg").src = src;
      document.getElementById("sketchLightbox").classList.add("open");
    }

    function openCadLightbox() {
      if (!currentCadSvg) return;
      const svgUrl = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(currentCadSvg);
      openImageLightbox(svgUrl);
    }

    function closeSketchLightbox() {
      document.getElementById("sketchLightbox").classList.remove("open");
    }

    document.addEventListener("keydown", e => {
      if (e.key === "Escape") closeSketchLightbox();
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") generatePlan();
    });

    renderSteppers();
  </script>
  <div id="sketchLightbox" class="sketch-lightbox" onclick="if (event.target === this) closeSketchLightbox()">
    <button class="lightbox-close" onclick="closeSketchLightbox()">Close (Esc)</button>
    <img id="sketchLightboxImg" alt="Enlarged Sketch Detection Overlay" />
  </div>
</body>
</html>
"""


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving genFloormap Studio HTML, /api/generate, and /api/export."""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, data: bytes, ctype: str, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_bytes(HTTPStatus.OK, _STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/export":
            qs = parse_qs(parsed.query)
            plan_id = qs.get("plan_id", [None])[0]
            fmt = qs.get("fmt", ["png"])[0]
            status, data, ctype, fname = export_studio_bytes(plan_id, fmt)
            self._send_bytes(status, data, ctype, filename=fname if status == HTTPStatus.OK else None)
            return
        self._send_bytes(HTTPStatus.NOT_FOUND, b'{"ok":false,"error":"Not found"}', "application/json")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        routes = {
            "/api/generate": generate_studio_plan,
            "/api/sketch/extract": extract_studio_sketch,
            "/api/sketch/generate": generate_studio_from_sketch,
        }
        handler = routes.get(parsed.path)
        if handler is None:
            self._send_bytes(HTTPStatus.NOT_FOUND, b'{"ok":false,"error":"Not found"}', "application/json")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_bytes(HTTPStatus.BAD_REQUEST, b'{"ok":false,"error":"Invalid JSON"}', "application/json")
            return
        status, body = handler(payload)
        self._send_bytes(status, json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json")


def serve_studio(host: str = "127.0.0.1", port: int = 8050) -> None:
    """Start the standalone genFloormap Studio Web UI server."""
    server = ThreadingHTTPServer((host, port), StudioRequestHandler)
    print(f"genFloormap Studio running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down genFloormap Studio.")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the standalone genFloormap Studio Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args(argv)
    serve_studio(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
