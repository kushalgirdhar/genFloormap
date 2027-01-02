# Trapezoid Sketch Issues Analysis (`40x30` Top-Front Trapezoid)

> **Status:** Implemented & Verified (`Q1 = Option A`, `Q2 = Option A`)  
> **Input Sketch:** [media_1798696777362_e5f3627e.jpg](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/.user_uploaded/media_1798696777362_e5f3627e.jpg)  
> **Current vs. Expected Demo:** [demo_trapezoid_40x30_current_vs_expected.png](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/demo_trapezoid_40x30_current_vs_expected.png)

![Current vs Expected CAD Demo](/home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/demo_trapezoid_40x30_current_vs_expected.png)

---

## 1. Observed Current Output vs. Expected Output

| Aspect | Current Output | Expected Output |
| :--- | :--- | :--- |
| **Plot Size & Front** | `40x30` (`estimated=False`), `Front: TOP` (`ocr_label`) | Same (`40x30`, `Front: TOP`) |
| **Detected Rooms (7/7)** | `#1 PORCH`, `#2 KITCHEN`, `#3 LOBBY`, `#4 STAIRCASE`, `#5 TOILET`, `#6 BED ROOM`, `#7 DINING ROOM` (all `paddle`, 0 fallbacks) | Same 7 rooms |
| **Outer Polygon** | **5-vertex bent polygon**: `[(0.0, 0.926), (1.0, 1.0), (0.7387, 0.0604), (0.4562, 0.0), (0.1532, 0.5006)]` | Clean **4-vertex symmetric trapezoid** with flat top/bottom edges and straight slanted left/right edges |
| **Front Porch & Gate** | Top `PORCH` edge slopes downward right (`y=0.0 → 0.0604`); `MAIN GATE` & `RAMP UP` tilt right near `STAIRCASE` and cross the top dimension line | Flat horizontal `PORCH` edge with centered `MAIN GATE` + `RAMP UP` |
| **Door Routing** | `PORCH → KITCHEN (D2)` directly; `DINING ROOM → BED ROOM (D1)` | `PORCH → LOBBY (D1)`; central `LOBBY` connects to `KITCHEN (D2)`, `STAIRCASE (O)`, `TOILET (D3)`, `BED ROOM (D1)`, and `DINING ROOM (O)` |

---

## 2. Root-Cause Analysis & Universal Fixes (No Hardcoding)

### Issue 1 (P0): Extra Midpoint Bend Vertex on Straight Slanted Wall (`5` Vertices Instead of `4`)
- **Code Location:** [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L398-L452) (`_extract_non_orthogonal_polygon`)
- **Root Cause:**
  - `cv2.approxPolyDP(contour, eps * peri, True)` starts at `eps = 0.015` (`1.5%` of perimeter) and immediately returns the first polygon with `3 <= len(approx) <= 10`.
  - A slight hand-drawn bow (`~2%` curvature) along the left slanted wall caused `approxPolyDP` to split one straight slanted wall into two segments at `(0.1532, 0.5006)`, pinching the left side of `PORCH`.
- **Universal Fix:**
  - After `approxPolyDP`, merge consecutive collinear/near-collinear edges whose exterior turn angle is small (`< 12°`) when merging keeps polygon IoU / area ratio `>= 0.96` relative to the contour.
  - On convex plots (`convexity >= 0.94`), prefer a 4-vertex quadrilateral approximation (`eps` sweep up to `0.035`) whenever the 4-vertex hull covers `>= 96%` of the contour area.

---

### Issue 2 (P0): Tilted Top `PORCH` Edge & `MAIN GATE` Crossing Dimension Line
- **Code Location:** [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L418-L440) (`_extract_non_orthogonal_polygon`, `_find_outer_plot_contour`) and [src/core/cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py#L2636-L2735) (`_add_main_gate_and_ramp`)
- **Root Cause:**
  - The two short vertical gate tick marks drawn above `PORCH` (`front`) pulled the top-left contour vertex up to `y = 0.0`, while the top-right corner sat at `y = 0.0604`, giving the top `PORCH` wall an artificial downward slope (and leaving `gate_hint_pos = None`).
  - Because `PORCH`'s top-right corner sat at `y = 0.0604` (`~22"` below `y = 0.0`), the right-hand outer dimension extension line `LinePrimitive(right_x_t, 0.0, dx + 6.0, 0.0)` in `cad_render.py` (`~L2224`) drew horizontally at `y = 0.0` **directly across the `RAMP UP` box**.
- **Universal Fix:**
  - In `_extract_non_orthogonal_polygon()`, snap near-horizontal edges (`|dy| / length <= sin(7°)`) to a shared horizontal `y` and near-vertical edges (`|dx| / length <= sin(7°)`) to a shared vertical `x`.
  - Use morphological opening / tick-pruning or robust line fitting on `best_contour` so short perpendicular gate ticks don't warp corner vertices.
  - Anchor `right_x_t` / `top_y_l` dimension extension lines in `cad_render.py` to the actual top-right / top-left polygon vertex `y` (not hardcoded `0.0`) when `plot_polygon` is present.

---

### Issue 3 (P0): `PORCH` Connects Directly to `KITCHEN` (`D2`), and `BED ROOM` Connects to `DINING ROOM` (`D1`) Instead of `LOBBY`
- **Code Location:** [src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py#L519-L645) (`infer_sketch_relationships`)
- **Root Cause:**
  1. `entry_priority` puts `PORCH` (`entrance_types`) ahead of `LOBBY` (`hub_types`), so BFS starts at `PORCH` and expands all of `PORCH`'s neighbors **before** `LOBBY` is processed. Since `PORCH` shares a horizontal wall with `KITCHEN`, `PORCH` immediately claims `KITCHEN` with a `D2` door.
  2. `BED ROOM` (`norm_x2=0.483`) and `LOBBY` (`norm_x1=0.473`) only overlapped by `~1%` horizontally in the raw hand-drawn sketch, whereas `BED ROOM` shared a full vertical wall with `DINING ROOM`, so `DINING ROOM` claimed `BED ROOM` instead of `LOBBY`.
- **Universal Fix:**
  - **Circulation Hub Protection:** When a `PORCH` (or open entrance) touches a `LOBBY` / `HALL` hub, do **not** let `PORCH` claim service/private rooms (`KITCHEN`, `TOILET`, `BEDROOM`, `STORE`, `PUJA`) directly during BFS—route `PORCH` only to circulation/reception hubs (`LOBBY`, `LIVING_ROOM`, `DINING_ROOM`, `STAIRCASE`) so `LOBBY` distributes doors to `KITCHEN`, `TOILET`, and `BEDROOM`.
  - **Hub-First Bedroom Routing:** When a `BEDROOM` touches (or comes within corner-snap tolerance of) a `LOBBY` hub, prefer `LOBBY → BEDROOM` over `DINING_ROOM → BEDROOM` or `KITCHEN → BEDROOM`.

---

### Issue 4 (P1): `STAIRCASE` Right-Wall Triangular Notch, `DINING ROOM` Zone Warning & `BED ROOM` Window Warning
- **Code Location:** [src/core/cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py#L1205-L1258) (`_place_windows`) and [src/core/solver.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/solver.py) (`SketchRectifierSolver`)
- **Root Cause:**
  - `STAIRCASE` (`norm_x2=0.811`) solved narrower than `TOILET` (`norm_x2=0.871`) against the slanted right wall, leaving a small triangular step/notch on the right exterior wall at the `STAIRCASE`–`TOILET` divider.
  - `DINING ROOM` is at the rear-right of the sketch, triggering a solver zone warning (`shifted outside its typical central/public zone`) even though `sketch_faithful` layouts should respect the user's drawn placement.
  - Only `Front` is marked open by default, and `BED ROOM`'s top/right neighbors are interior rooms, triggering a missing-ventilation warning.
- **Universal Fix:**
  - Extend `SketchRectifierSolver` outer-row room `x2` targets cleanly to the enclosing slanted edge so `STAIRCASE` and `TOILET` meet flush along the right exterior wall without a step notch.
  - Once Issue 1 fixes the 4-vertex trapezoid symmetry and Issue 3 routes `LOBBY` centrally, `STAIRCASE`, `BED ROOM`, and `DINING ROOM` proportions balance naturally.

---

## 3. Recommended Implementation Plan
1. **[src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py):** Add collinear-edge merging + near-axis (`<= 7°`) edge snapping + convex 4-vertex quad preference in `_extract_non_orthogonal_polygon()`.
2. **[src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py):** Update `infer_sketch_relationships()` so `PORCH` routes through `LOBBY` when a hub exists (never directly to `KITCHEN`/`TOILET`/`BEDROOM`) and `BEDROOM` prefers `LOBBY` over `DINING_ROOM`.
3. **Verify:** Run `python -m unittest discover -s tests -v`, re-test `media_1798696777362_e5f3627e.jpg` + all 7 previous real-world sketches (`60x40`, `45X22`, `40x30`, `25x15`, `20x40`, `30x50`, `15x25`), and visually inspect the generated CAD PNGs.

---

## 4. Senior Developer Recommendations & Architecture Notes

1. **Collinear Angle-Threshold Merging Instead of Blind `eps` Increase (Protects `15x25_slant`):**
   - Increasing `cv2.approxPolyDP` `eps` globally risks collapsing genuine 5-vertex pentagons like `15x25_slant` into 4-vertex quads.
   - **Recommended:** Merge adjacent edges `(A→B, B→C)` in `_extract_non_orthogonal_polygon()` **only** when the turn angle at `B` is `< 14°` and `merged.area >= 0.96 * orig.area`. That removes the `~10°` hand-drawn bow on `40x30` trapezoid while preserving real `~25°+` corners on 5-vertex plots.
2. **Near-Axis Edge Snapping (`<= 6.5°`) + Polygon-Anchored Dimension Extensions:**
   - Snap near-horizontal/near-vertical polygon edges (`<= 6.5°`) to flat lines while leaving `> 7°` slanted walls intact.
   - In `cad_render.py` (`~L2224`), anchor the outer dimension extension lines to the actual polygon corner `y`/`x` coordinates (`top_y_r_actual`, `top_y_l_actual`) instead of hardcoded `0.0` so extension lines never cut across outward `RAMP UP` geometry.
3. **Hub-First Entrance & Bedroom Routing (`rules.py` + `solver.py`):**
   - When a `LOBBY` / `LIVING_ROOM` hub exists, prevent `PORCH` from claiming `KITCHEN`, `TOILET`, `BEDROOM`, `STORE`, or `PUJA` directly in `infer_sketch_relationships()`.
   - Prefer `LOBBY → BEDROOM` over `DINING_ROOM → BEDROOM` when `BEDROOM` is adjacent to or within `4%` alignment of `LOBBY`.
4. **Right-Wall Flush Envelope & `sketch_faithful` Zone Warnings:**
   - Align stacked exterior-edge rooms (`STAIRCASE` + `TOILET`) to the slanted wall envelope so no triangular corner notch forms.
   - Suppress `"shifted outside its typical zone"` warnings when `sketch_faithful=True` and the room sits where the user drew it.

---

## 5. Locked Decisions

1. **Q1 (`LOBBY → BED ROOM` Door Alignment) → LOCKED: Option A:** Automatically align the `BED ROOM` / `DINING ROOM` divider slightly (`>= 3'`) when `BED ROOM` and `LOBBY` touch near a corner so `LOBBY` connects directly to `BED ROOM` (`D1`).
2. **Q2 (`sketch_faithful` Zone Warnings) → LOCKED: Option A:** Suppress `"shifted outside its typical central/public zone"` warnings in `sketch_faithful` mode while keeping all real actionable warnings (such as missing windows/ventilation).
