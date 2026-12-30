# Implementation Plan: Irregular & Non-Rectangular Plot Support (`genFloormap`)

> **Status:** Phase A & Phase B Implemented & Verified (`rectangle`, `orthogonal_polygon`, and `non_orthogonal` slanted plots)  
> **Scope:** Phase A (Orthogonal Stepped / L / T / U Plots) followed by Phase B (Non-Orthogonal / Diagonal Plots)  
> **Compatibility Guarantee:** Prompt-based generation (`--input` / Text Prompt UI / `LayoutSolver`) remains **100% isolated and unchanged**.

---

## 1. Confirmed Design Decisions

1. **Phased Delivery:**
   - **Phase A first:** All `90°` orthogonal irregular plots (L-shape, T-shape, U-shape, front/rear/side setbacks like the `20x40` sketch).
   - **Phase B second:** Non-orthogonal / slanted / chamfered / trapezoidal plots (like the `15x25` sketch).
2. **Strict `W × L` Dimension Interpretation:**
   - User-provided `W × L` (e.g., `20x40`, `15x25`) is treated strictly as `Width (left-to-right) × Depth (top-to-bottom)` of the **overall bounding box** with **no automatic swapping**.
   - An optional manual **`Swap W ↔ L`** button is exposed in the UI review panel (only triggered if the user clicks it).
   - Empty cutout notch proportions are measured automatically from the drawn outer boundary relative to the bounding box and snapped to CAD grid increments (`snap_units = 6`, i.e., `3"`).
3. **Same Orientation Across All 3 UI Views (`Original` = `Overlay` = `Generated CAD`):**
   - **Never rotate** the sketch or CAD output away from the photo's orientation.
   - Store `front_edge` (`"bottom" | "top" | "left" | "right"`) on the draft/spec/layout and render `MAIN GATE`, `RAMP UP`, and open-porch thresholds directly on whichever perimeter edge is `FRONT` in the sketch.
4. **True Plot Area & Stepped Outer Dimensions:**
   - Footer `AREA = ... SQFT` displays the **true enclosed polygon area** (excluding empty cutouts).
   - Outer CAD dimensions draw **stepped segment lengths** around recessed/protruding perimeter walls when `show_outer_dimensions` is enabled.
5. **Lightweight `PaddleOCR`-Only + OpenCV Cleanup:**
   - Keep `PaddleOCR`-only (no `PyTorch`/`TrOCR`, no external Vision API).
   - Add OpenCV bleed-through & ruled-line suppression, raw-centroid watershed splitting for partial/open dividers, and UI dropdown review for cursive `(fallback)` rooms.

---

## 2. End-to-End Architecture Pipeline

```text
Handwritten Photo (Front on Left / Top / Right / Bottom)
  │
  ▼  [1. Image Cleanup & Similarity Deskew — src/sketch/sketch_vision.py]
  │  • EXIF auto-orient + cap working resolution (working_max_dim_px = 2048)
  │  • Bleed-through & ruled-line suppression (normalized luminance + Otsu darkness hysteresis)
  │  • Hough-line deskew (corrects camera tilt without stretching irregular corners)
  │
  ▼  [2. Multi-Vertex Outer Boundary & Cutout Extraction — src/sketch/sketch_vision.py]
  │  • Trace largest closed external contour -> cv2.approxPolyDP
  │  • Snap near-axis edges (±8°) to exact 0°/90° (Phase A); preserve >8° diagonals (Phase B)
  │  • Build plot_polygon_norm + exclusion_rects_norm = (bounding_box - plot_mask)
  │
  ▼  [3. Hybrid Detection & Open-Divider Segmentation — src/sketch/sketch_ocr.py & sketch_vision.py]
  │  • PaddleOCR full scan + upright/contrast retry + minAreaRect angled retry (for tilted 15x25)
  │  • Partition outside tokens (W×L, FRONT/REAR/LEFT/RIGHT) vs. inside room labels
  │  • Extend partial wall stubs lightly (HoughLinesP) + seed watershed at ALL OCR box centroids
  │    (so open-gap rooms like Lobby <-> Living room split even if cursive text fell back)
  │  • Infer front_edge in native orientation + scan that edge for gate tick marks
  │  • Render Panel 2 overlay in native orientation (green outer polygon + shaded red EMPTY CUTOUT)
  │
  ▼  [4. Editable UI / Draft Review — ui.py]
  │  • All 3 panels (Original, Overlay, Generated CAD) share the exact same orientation
  │  • Show Plot Shape badge (Rectangle / L-Shape / Stepped), Detected Plot Size + manual Swap W↔L
  │  • Editable room rows (type dropdown, label text, delete ×)
  │
  ▼  [5. CP-SAT Cutout-Aware Rectification — src/core/solver.py]
  │  • Align nearly collinear room edges + outer polygon step edges onto 3" snap grid
  │  • Reserve ext_t (18u = 9") wall clearance around every exclusion_rect
  │  • Hard disjoint constraints: no room overlaps another room or any padded exclusion_rect
  │  • Preserve spatial_orders (left_of / above) + mandatory door/arch touching spans
  │  • Run shape_layout_voids() treating exclusion_rects as immovable solid obstacles
  │
  ▼  [6. Arbitrary-Side CAD Geometry & Export — src/core/cad_render.py & models.py]
     • GeometryBuilder emits WallKind.EXTERNAL (ext_t = 9") on all cutout faces
     • select_main_gate_span_units & _add_main_gate_and_ramp support Left / Top / Right / Bottom front edges
     • validate_geometry_gate verifies Polygon(plot_polygon).covers(room_poly)
     • True polygon area footer + stepped outer dimension chains -> PNG / SVG / PDF / DXF / JSON
```

---

## 3. Exact File-by-File Implementation Details (Phase A)

### 3.1 [src/core/models.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/models.py)
- **`SketchConfig`**:
  - Add `orthogonal_angle_snap_deg: float = 18.0`
  - Add `min_cutout_area_ratio: float = 0.04` (ignore tiny corner bevel noise `< 4%` of bounding box)
  - Add `bleed_suppress_enabled: bool = True`
- **`SketchDraft`**:
  - Add `plot_shape_kind: Literal["rectangle", "orthogonal_polygon", "non_orthogonal"] = "rectangle"`
  - Add `plot_polygon_norm: list[tuple[float, float]] | None = None`
  - Add `exclusion_rects_norm: list[SketchNormRect] = Field(default_factory=list)`
  - Add `front_edge: Literal["top", "bottom", "left", "right"] = "bottom"` alongside `front_edge_detected` and `gate_hint_pos: float | None = None` (along the `front_edge` axis, `[0..1]`; keep `gate_hint_x` for backwards compatibility).
- **`PlotSpec`, `SketchPlotSpec`, `SolvedLayout`**:
  - Add backwards-compatible optional fields (defaulting cleanly so text-prompt `PlotSpec` is unchanged):
    - `front_edge: Literal["bottom", "top", "left", "right"] = "bottom"`
    - `plot_shape_kind: Literal["rectangle", "orthogonal_polygon", "non_orthogonal"] = "rectangle"`
    - `plot_polygon: list[tuple[int, int]] | None = None` *(half-inch integer vertices)*
    - `exclusion_rects: list[tuple[int, int, int, int]] = Field(default_factory=list)`
- **`validate_geometry_gate(geom_model, ...)`**:
  - When `layout.plot_polygon` has `>= 3` vertices, construct `plot_box = Polygon([(units_to_inches(x), units_to_inches(y)) for x, y in layout.plot_polygon])` instead of `box(0, 0, px2, py2)`.
  - Verify every room polygon is covered by `plot_box` and disjoint from every `exclusion_rect` (`inter.area <= 1e-6`).

### 3.2 [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py) & [src/sketch/sketch_ocr.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_ocr.py)
1. **Bleed-Through & Notebook-Line Suppression (`normalize_paper_and_ink_mask`, `_find_outer_plot_contour`)**:
   - Compute normalized grayscale (`gray / dilated_bg * 255`) and adaptive threshold.
   - Apply per-component Otsu darkness hysteresis so faint reverse-page bleed-through disappears regardless of black/blue/pencil ink color, while full-span ruled lines are stripped before `RETR_TREE` contour selection.
2. **Hough Deskew (`deskew_sketch_image`)**:
   - Run `cv2.HoughLinesP` on the binary wall mask to collect dominant line segment angles modulo `90°` in `[-15°, +15°]`.
   - Rotate `image_bgr` and `ink_mask` around image center by median angle so drawn horizontal/vertical walls become orthogonal without stretching an L-shape into a rectangle.
3. **Outer Polygon & Exclusion Cutout Extraction (`extract_outer_plot_polygon`)**:
   - Close small gaps on `ink_mask` (`5×5` / `7×7`), extract largest external contour (`0.08..0.96` image area).
   - Run `cv2.approxPolyDP` (sweeping epsilon `0.01..0.03 * perimeter`).
   - Snap vertices onto dominant orthogonal edge lines when adjacent edges are within `±8°` of `0°/90°` (removing tiny hand-drawn zigzags).
   - Compute bounding rectangle `[bx1, by1, bx2, by2]` of the outer polygon and add `margin_pad_ratio` padding for outside labels (`20x40`, `FRONT`).
   - Compute `cutout_mask = bbox_mask & (~plot_fill_mask)` inside `(bx1..bx2, by1..by2)`.
   - Decompose `cutout_mask` into clean maximal axis-aligned rectangles (`exclusion_rects_norm`), discarding slivers `< min_cutout_area_ratio`.
   - Classify `plot_shape_kind`:
     - `"rectangle"` if `len(exclusion_rects_norm) == 0` and all edges orthogonal
     - `"orthogonal_irregular"` if `len(exclusion_rects_norm) >= 1` and all edges orthogonal
     - `"non_orthogonal"` if any edge deviates `> 8°` from `0°/90°` (emit clear warning in Phase A until Phase B is enabled).
4. **Raw-Centroid Watershed & Stub Extension (`_segment_rooms_from_walls`)**:
   - Before connected components, lightly extend short dangling wall endpoints (`HoughLinesP` segments near internal gaps) within `<= 25px` if aligned with a perpendicular wall.
   - Map **all inside-plot `OCRToken`s** (both matched room aliases AND unmatched text boxes!) to connected components.
   - Whenever `>= 2` OCR boxes fall in the same connected component, split via `cv2.watershed` seeded at every OCR box centroid so unclosed rooms (e.g., `Lobby` ↔ `Living room`) become separate editable rows.
5. **Angled OCR Crop Retry (`src/sketch/sketch_ocr.py`)**:
   - In `_extract_retry_crops`, compute `cv2.minAreaRect(poly)` angle for tilted boxes (e.g., diagonal `15x25`) and warp the crop horizontal before running `_run_paddle_crop`, in addition to `90°`/`270°` vertical crops and CLAHE `2×` contrast enhancement.
6. **Same-Orientation Preservation (`extract_sketch_draft`)**:
   - Do **not** rotate `raw_region_map`, `hints`, `plot_polygon_norm`, `exclusion_rects_norm`, or `gate_hint_pos` away from the photo's orientation.
   - Run `infer_front_edge_from_perimeter` (if no explicit `"FRONT"` OCR label or `front_edge_override`) to detect which edge (`left`, `top`, `right`, `bottom`) is `FRONT`, scan that edge for gate ticks (`_detect_front_gate_hint`), and store `front_edge_detected`.
   - Render Panel 2's debug overlay directly in this same orientation: green multi-vertex `plot_polygon`, red hatched `EMPTY CUTOUT` boxes, shaded rooms, and `PLOT | FRONT | SHAPE | ROOMS` header.

### 3.3 [src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py)
- **`build_spec_from_sketch_draft(draft, ...)`**:
  - Do **NOT** call `reorient_sketch_draft` to rotate `FRONT` to bottom! Keep coordinates in `draft`'s native orientation and pass `front_edge = draft.front_edge_detected` (unless user explicitly chooses a manual rotation in UI/CLI).
  - Scale `draft.plot_polygon_norm` and `draft.exclusion_rects_norm` into half-inch integer coordinates (`plot_w × plot_l`, snapped to `snap_units = 6`), clamping `exclusion_rects` cleanly to `[0..plot_w] × [0..plot_l]`.
  - Pass `plot_polygon`, `exclusion_rects`, `plot_shape_kind`, and `front_edge` onto `SketchPlotSpec`.
- **`_touches_open_exterior` & `validate_input_spec`**:
  - Update `_touches_open_exterior` so a room border touching an `exclusion_rect` that reaches an `open_sides` edge counts as open exterior frontage for daylight/ventilation.
  - In `validate_input_spec`, when `spec.plot_polygon` is present, compute `plot_area` from `Polygon(spec.plot_polygon).area` (instead of `spec.width * spec.length`).

### 3.4 [src/core/solver.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/solver.py)
- **`SketchRectifierSolver.solve(spec, topology)`**:
  - Align nearly collinear room edges **and** cutout boundary coordinates (`ex.x`, `ex.x2`, `ex.y`, `ex.y2`) together so stepped walls align flush on the `3"` grid.
  - **Cutout `ext_t` wall clearance & disjoint constraints**:
    - For each `ex` in `spec.exclusion_rects`, define padded forbidden zone:
      - `[max(0, ex.x - ext_t) .. min(plot_w, ex.x2 + ext_t)] × [max(0, ex.y - ext_t) .. min(plot_l, ex.y2 + ext_t)]` (Wait: at the outer perimeter edge where `ex` touches `0` or `plot_w`/`plot_l`, only pad inward on the sides that face inside the plot so `ext_t` external wall fits cleanly between the rooms and the cutout!).
    - Enforce `x + w <= px1 OR px2 <= x OR y + l <= py1 OR py2 <= y` for every room `(x, y, w, l)` and every padded cutout `px1, py1, px2, py2`.
  - **Arbitrary `front_edge` boundary allowance**:
    - For rooms in `front_open_room_types` (`porch`), allow sitting flush to the outer edge on `spec.front_edge` (`x >= 0` if `left`, `x + w <= plot_w` if `right`, `y >= 0` if `top`, `y + l <= plot_l` if `bottom`), while non-open rooms stay inset by `ext_t`.
  - Store `front_edge`, `plot_polygon`, `exclusion_rects`, `plot_shape_kind`, and `gate_hint_pos` on `SolvedLayout` / `SolvedLayout.metadata`.
- **`shape_layout_voids(spec, layout, ...)`**:
  - Pass `exclusion_rects` (with `ext_t` clearance) into `_widen_rooms_flat`, `_absorb_voids_into_wings`, and `_eliminate_interior_holes` as hard obstacles so void shaping never fills an outside plot notch.

### 3.5 [src/core/cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py)
- **`GeometryBuilder._build_deduplicated_walls`**:
  - When `layout.exclusion_rects` is non-empty, check each uncovered boundary segment of a room: if it borders a padded `exclusion_rect` (within `ext_t` tolerance), emit **`WallKind.EXTERNAL`** (`thickness = ext_t`) instead of `INTERNAL`, even if that side is not in `open_sides`.
  - Generalize open-porch threshold placement (`WallKind.OPEN_THRESHOLD`, dashed line) to check whichever edge equals `front_edge` (`left`: `seg.fixed == 0`, `right`: `seg.fixed == plot_w`, `top`: `seg.fixed == 0`, `bottom`: `seg.fixed == plot_l`).
- **`select_main_gate_span_units` & `_add_main_gate_and_ramp`**:
  - Support `front_edge` in `{"bottom", "top", "left", "right"}`:
    - Find host rooms (`porch` → `lobby` → `living_room`) touching the front-most exterior edge on `front_edge` (including stepped front segments when `plot_polygon` is stepped!).
    - Orient gate pillars, double-leaf inward swing arcs, `RAMP UP` slope lines/arrow, and `MAIN GATE` label perpendicular to that edge (leftward for `left`, upward for `top`, rightward for `right`, downward for `bottom`).
    - Return bounding clearance offsets for all 4 sides so footer/title/padding never collide with a top/left/right ramp.
- **`build_extra_cad_symbols` & `SVGRenderer` / `DXFRenderer`**:
  - Compute `area_sqft` in footer from `Polygon(layout.plot_polygon).area` when `layout.plot_polygon` is present.
  - Update `build_dimension_lines` to draw stepped outer dimension chains along irregular edges when `show_outer_dimensions` is `True`.

### 3.6 [ui.py](file:///home/kushalgirdhar/Desktop/genFloormap/ui.py) & [genFloormap.py](file:///home/kushalgirdhar/Desktop/genFloormap/genFloormap.py)
- **Web Studio (`ui.py`)**:
  - Keep all 3 panels (`Original`, `Detected Overlay`, `Generated CAD`) in the **same orientation** by default.
  - Add a **`Swap W ↔ L`** button next to `Detected Plot Size` (manual user click only—never automatic).
  - Show detected shape badge (`Rectangle` / `L-Shape` / `Stepped`) and true polygon `area_sqft` in `#statsPill` and JSON output.
  - Update `Front Side on Sketch Photo` dropdown to specify which edge is `FRONT` without rotating the layout (`Auto-detect`, `Bottom`, `Top`, `Left`, `Right`).
- **CLI (`genFloormap.py`)**:
  - Include `plot_shape_kind`, `plot_polygon_inches` (when irregular), and true polygon `area_sqft` in JSON output.

---

## 4. Phase B Roadmap (Slanted / Diagonal Outer Walls — Follow-Up)

Once Phase A is implemented and tested:
1. Add `SolvedRoom.polygon: list[tuple[int, int]] | None` and vector `WallSegment` (`p1`, `p2`, `orientation="angled"`) in `models.py`.
2. Solve orthogonal interior partitions in `SketchRectifierSolver` and clip exterior rooms against `Polygon(plot_polygon).buffer(-ext_t)` via `Shapely`.
3. Buffer vector walls with `LineString([p1, p2]).buffer(thickness / 2, cap_style="square", join_style="mitre")`, and align doors, windows, and outer dimensions along edge tangent `(ux, uy)` and normal `(-uy, ux)` vectors in `SVGRenderer` and `DXFRenderer`.

---

## 5. Impact Analysis: Will This Affect Prompt-Based Output?

**Short answer: No — prompt-based accuracy and output will remain 100% unchanged**, provided we preserve these clean isolation guards during implementation:

| Component | Prompt-Based Path (`--input` / Text Prompt UI) | Why It Stays Unaffected |
| :--- | :--- | :--- |
| **`build_spec_from_prompt` & `LayoutSolver`** | Runs `PlotSpec` (`plot_polygon=None`, `exclusion_rects=[]`, `front_edge="bottom"`) through `LayoutSolver` with `random_seed: 42`. | We do **not** modify `LayoutSolver` at all; `SketchRectifierSolver` is only invoked for `SketchPlotSpec`. |
| **`shape_layout_voids`** | Void flattening and L-wing expansion in `solver.py`. | The `exclusion_rects` obstacle guard is a no-op when `spec.exclusion_rects` is empty. |
| **`GeometryBuilder` & `validate_geometry_gate`** | Standard rectangular `box(0, 0, px2, py2)` bounds and existing `_is_outdoor_pocket` logic. | Polygon containment and cutout external walls only activate when `plot_polygon` / `exclusion_rects` are non-empty. |
| **`select_main_gate_span_units` & `_add_main_gate_and_ramp`** | `front_edge` defaults to `"bottom"`. | The `"bottom"` branch executes the exact same gate, ramp, and footer Y-offset math as today. |
| **`build_extra_cad_symbols` & `build_dimension_lines`** | Area footer and top/right outer dimensions. | True-polygon area and stepped dimension chains only run when `layout.plot_polygon` is present; otherwise `plot_width * plot_length` is used. |
| **`ui.py` (`POST /api/generate`)** | `Text Prompt` tab and `generate_studio_plan`. | Untouched endpoint; `Text Prompt` mode keeps `compareMode = false` (single pan/zoom `#svgStage`). |

> **Verification Gate:** Running the existing [tests/test_core.py](file:///home/kushalgirdhar/Desktop/genFloormap/tests/test_core.py) regression suite after implementing Phase A directly verifies that prompt-based layouts, room coordinates, counts, and PNG/SVG/PDF/DXF exports are preserved without regression.

---

## 6. Verification & Test Matrix (Phase A)

1. **Synthetic & Real Irregular Sketch Tests (`tests/test_irregular.py`)**:
   - **L-Shaped `20x40` (`Front = Left`):** Verify bleed-through suppression + Hough deskew + `plot_polygon` extraction, `exclusion_rects` remains empty with `9"` `EXTERNAL` walls, `MAIN GATE` + `RAMP` render on the **Left** edge, all 3 views share the exact same orientation, true area `< 800 sq.ft`, and PNG/SVG/PDF/DXF exports succeed.
   - **T-Shaped / Stepped Front Setback (`Front = Top` / `Right`):** Verify `MAIN GATE` selects the front-most stepped host segment and stepped outer dimensions render cleanly.
   - **Open-Divider Split (`Lobby` ↔ `Living room`):** Verify raw-centroid watershed splits two rooms even when OCR fails to match one cursive label.
2. **Existing Regression Suites**:
   - `./.venv/bin/python -m unittest discover -s tests -v` covering [tests/test_core.py](file:///home/kushalgirdhar/Desktop/genFloormap/tests/test_core.py) (text-prompt generation & exports), [tests/test_sketch.py](file:///home/kushalgirdhar/Desktop/genFloormap/tests/test_sketch.py) (rectangular sketches), and `tests/test_irregular.py`.
