# Senior Code Review & Root-Cause Issues Report (`genFloormap` Sketch Pipeline)

> **Status:** Implemented & Verified (Stages 1–3 Complete; Q1–Q4 Confirmed)  
> **Scope:** End-to-end comparison of **Original Sketch (Panel 1)** vs. **Detected Overlay (Panel 2)** vs. **Generated CAD Floor Plan (Panel 3)** across all 4 live-verified real-world photos — [media_1798623223312_7e406731.jpg](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/.user_uploaded/media_1798623223312_7e406731.jpg) (`60x40`), [media_1798622931915_f63e4cdc.jpg](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/.user_uploaded/media_1798622931915_f63e4cdc.jpg) (`45X22`), [media_1798622656208_e94913e9.jpg](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/.user_uploaded/media_1798622656208_e94913e9.jpg) (`40x30`), and [media_1798621891020_f3945d3f.jpg](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/.user_uploaded/media_1798621891020_f3945d3f.jpg) (`25x15`) — plus confirmed **Q1 (Option 1 Offline OCR)**, **Q2 (Real-Estate Converging Taper Detection)**, and **Q3 (Option A Smart Review UI)** decisions.

![25x15 Current vs Expected CAD Demo](/home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/demo_25x15_current_vs_expected.png)

![40x30 Current vs Expected CAD Demo](/home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/demo_40x30_current_vs_expected.png)

![45x22 Current vs Expected CAD Demo](/home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/demo_45x22_current_vs_expected.png)

![60x40 Current vs Expected CAD Demo](/home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/demo_60x40_current_vs_expected.png)

---

## 0. Confirmed Fix Decisions (Locked)

1. **OCR Strategy (Q1 → Option 1):** Keep **100% offline `PaddleOCR` + OpenCV** (no Cloud VLM / API dependency, no PyTorch). Improve accuracy via room-masked rotated retries, 4-rotation margin/cutout `W × L` scanning, and execution-order fixes.
2. **Real-Estate Taper / Mild Slant Detection (Q2 → Converging Slants):** Preserve real-estate tapered plots (`~5°–14°` converging walls like `60x40`, `45X22`) as **`Slanted` (`non_orthogonal`)** CAD plots instead of forcing fake `CUTOUT` rectangles — using a **Convexity (`contour.area / hull.area >= 0.94`) + Convergence/Single-Wall Slant Gate** to distinguish convex real-estate tapers (`>= 6.5°` opposite-wall convergence or `>= 9°` single-wall slant) from mild parallel camera tilt (`< 6°`, which stays `rectangle`) and true concave L/T cutouts (`convexity < 0.94`).
3. **Smart Review UI (Q3 → Option A):**
   - Render matching **`#1`, `#2`, `#3`…** badges (`overlay_index`) on **both Panel 2 overlay** and **left Review room rows**.
   - Highlight missed **`lobby (fallback)`** rows in amber and show an amber **`! Estimated — please verify W×L`** badge whenever Plot Size fell back to estimation.
   - Add a manual **`Shape` dropdown** (`Auto / Rectangle / Irregular / Slanted`) in Section **2. Review Detected Rooms** (`override` before generating CAD).

---

## 0A. Senior Architectural Upgrades ("Best Options" — Root Pipeline & Guards)

Instead of patching symptoms individually, fixing the **4-stage execution order** and shared geometry contracts eliminates the cascade across Issues 1–7 cleanly:

1. **Convexity + Convergence Gate (Replaces Raw `5.5°` Taper Threshold):**
   - *Why raw `5.5°` alone is risky:* Real handheld notebook photos of rectangles (`30x50`) often show `4°–8°` perspective convergence and would false-trigger `Slanted`.
   - *Upgraded Rule:* Measure **`convexity = contour.area / hull.area`** first. Concave L/T/U setbacks (`20x40`, `25x15`, `40x30`) have real `>= 4%` inward step defects (`convexity < 0.94`), whereas tapered trapezoids (`60x40`, `45X22`, `15x25`) are convex (`convexity >= 0.94`). Convex plots **skip `_extract_orthogonal_cutouts_and_polygon()` completely** (preventing fake corner `CUTOUT`s), routing to `non_orthogonal` when opposite walls converge `>= 6.5°` or a single wall slants `>= 9°`, and keeping `< 6°` camera skew as `rectangle`.
2. **2-Signal Open-Edge & Exterior-Token Margin Stripper (Geometry First):**
   - *Why OCR filtering alone isn't enough:* Blocking `'oh 9 O X −'` from matching `O.T.S.` still leaves the trapped margin gap as a phantom **`UNLABELED (CHECK)`** room (`60x40` left/right strips, `25x15` right pocket).
   - *Upgraded Rule:* Before registering any outer-bbox-touching cell as a room:
     - **Open-Edge Wall Check:** Inspect `warped_ink` along the exposed outer-bbox perimeter edge; if `< 25%` has continuous pen ink, there is no enclosed room (convert open axis-aligned insets like `25x15`'s right pocket into `exclusion_rects_norm` + rebuild `plot_polygon_norm`; strip thin open margin gaps like `60x40` `toilet_1`).
     - **Exterior-Token Check:** If dominant ink inside an edge pocket parses as `plot_dim` / `"front"` across `0°/90°/180°/270°` (`"60 x 40"`), strip it as outside annotation rather than emitting `O.T.S.` or `UNLABELED`.
3. **Strict 4-Stage Pipeline Order in `extract_sketch_draft()`:**
   - **Stage 1 — Shell & Margin Cleanup:** Outer contour, Convexity+Convergence shape selection, Open-Edge & `plot_dim` pocket stripping.
   - **Stage 2 — Pre-OCR Sliver Pruning Across ALL Regions:** Compute `effective_thickness = region_area / max(bbox_w, bbox_h) < 0.06` (and outer perimeter fill) on **every** segmented cell **before** OCR rescue, so border slivers (`40x30` `'Nedroom'`, `60x40` `toilet_1`) never survive just because they grazed adjacent text.
   - **Stage 3 — Masked + Tight-Ink-Cluster 4-Rotation `recognize_room_crop()`:** Whiten all pixels outside `eroded(mask == reg_id)` (`255`) so L-shaped rooms (`Kitchen` wrapping `Store` in `45X22`) never swallow neighbor labels and boundary wall lines don't cut vertical letters; crop tightly around dark ink contours (`minAreaRect` + unconditional CLAHE on low contrast) and run `0°/90°/180°/270°` OCR.
   - **Stage 4 — Front Edge & Margin `W × L` Resolution Last:** Now that `Porch` / `Lobby` are already rescued, run `_infer_front_edge_universally()` (with zero `+55.0` fallback `LOBBY` bonus in `rules.py`, and explicit `front_edge_source == "ocr_label"` locked against `_infer_porch_rotation_edge()` override) + 4-rotation margin/cutout scan for missing `W × L` / `"FRONT"`.
4. **Digit & Operator Pre-Filter on Short Fuzzy Aliases (`rules.py`):**
   - After stripping valid trailing room specs (`10x12`), reject tokens containing digits or math symbols (`0-9`, `×`, `−`, `+`) from fuzzy-matching short `<= 5`-char aliases (`ots`, `puja`, `hall`, `store`, `wc`, `kit`) so garbled `"60 x 40"` OCR (`'oh 9 O X −'`) cannot invent `O.T.S.`.
5. **Recessed `MAIN GATE` Single Source of Truth via `WallSegment` (`cad_render.py`):**
   - Instead of duplicating `rc.x <= ext_t` / `anchor = 0.0` magic numbers across 4 functions, resolve the actual external front `WallSegment` (outer perimeter or flush against an open-front `exclusion_rect`) once and pass `(wall_fixed_coord, wall_thickness, open_cavity_depth)` to `_front_gate_room_span()`, `_select_main_gate_geometry()`, `opening_cuts`, `_add_main_gate_and_ramp()` (clamping `RAMP UP` depth to `min(ramp_d, max(12.0, cutout_depth_inches - 4.0))`), and `_place_windows()`.
6. **Auto `-90°` Rotation for Narrow Room Labels (`cad_render.py`):**
   - Check actual rendered text width `tw <= clear_w_in - 6.0` on **all** rooms; whenever `h_in > w_in * 1.6` and horizontal text cannot fit inside `clear_w_in` at readable font size, rotate the label `-90°` vertically so text never crosses vertical walls.

---

## 1. Per-Image Visual Comparison (`Input` vs. `Overlay` vs. `CAD`)

| Case | User Input (Panel 1) | Process 1: Overlay & Review Panel (Panel 2) | Process 2: Generated CAD (Panel 3) | Severity |
| :--- | :--- | :--- | :--- | :--- |
| **1. `60x40` (Top Front, Tapered Trapezoid — re-tested with `media_1798623223312_7e406731.jpg`)** | • Plot size **`60 x 40`** rotated `90°` **outside** the left slanted wall on a portrait trapezoid (wide top tapering inward toward bottom; `40x60` portrait via `Swap W↔L`)<br>• **`Front`** (upside-down) + 2 top gate ticks at Top<br>• `6` rooms: `Lobby`, `Dining room`, `Stairs`, `Toilet`, `Kitchen`, `Bedroom` (zero OTS) | • Plot size fell back to **`30x50`** (`"estimated from aspect ratio"`)<br>• Outer contour wrapped the left & top margins: **`60 x 40`** read as **`'oh 9 O X −'`** and **fuzzy-matched to `O.T.S.`** `(0.004..0.194, 0.053..0.689)`<br>• Classified as **`IRREGULAR`** with fake bottom-left **`CUTOUT` `(0.0, 0.6909, 0.2741, 1.0)`** (`8'-3"×15'-6"`) instead of **`SLANTED`**<br>• Top/right margin gap trapped **`toilet_1`** (`0.367..0.996, 0.137..0.998`), turning `6` rooms into `8`; `gate_hint_pos=None` | • Renders unwanted **`O.T.S. 5'-6"×33'-0"`** on left + phantom **`TOILET 2'-6"×41'-9"`** strip on far right (`D3` from `DINING ROOM`; tiny text crowds vertical walls)<br>• Orthogonal `30'×50'` L-shell (`polygon=False`, `AREA = 1372 SQFT` instead of slanted `~2040–2400 SQFT`)<br>• `7` solver warnings (`4` missing vents + duplicate `toilet` adjacency) | **P0 (Critical)** |
| **2. `45X22` (Right Front, Tapered Trapezoid — re-tested with `media_1798622931915_f63e4cdc.jpg`)** | • Plot size **`45X22`** clearly below plot<br>• **`Front`** rotated `90°` along bottom-right tapered edge<br>• **Tapered trapezoid** (`~8°–12°` converging outer walls, no real cutout)<br>• `7` vertical/`180°` labeled rooms (`Kitchen` wrapping `Store`, `Bedroom` L, `Lobby`, `Toilet`, `Bedroom` R, `Stairs`) + `1` genuinely blank middle-right cell beside `Front` | • Plot size fell back to **`30x20`**<br>• **Misclassified as `IRREGULAR`** with **fake bottom-right `CUTOUT` `(0.8766, 0.5557, 1.0, 1.0)` covering `"front"`** (taper fell below `12°`/`18°` diagonal snap!)<br>• **`FRONT` wrongly detected as `LEFT`**<br>• L-shaped `Kitchen` bbox crop swallowed `'Store'` → **`store_1` + `store_2` (`2` Stores, `0` Kitchen)**<br>• `Lobby`, `Bedroom` (R), `Bedroom` (L) + blank cell became **`4× fallback` (`UNLABELED`)** | • **`MAIN GATE` + `RAMP UP` placed on WRONG edge (`LEFT`)** into `lobby_3`<br>• Solves into **`30'×20'`** (`AREA = 566 SQFT`, `polygon=False`) + fake `3'-9"×9'` right notch & pushed-in top-left `STORE`<br>• Half the house prints **`UNLABELED (CHECK)`**; top-left shows **`2× STORE`**; **`lobby_3` label bleeds across right wall**; **`0` exterior windows (`windows: []`)** | **P0 (Critical)** |
| **3. `40x30` (Left Front, T-Shaped `Porch` — re-tested with `media_1798622656208_e94913e9.jpg`)** | • Plot size **`40x30`** upside-down (`180°`) inside top-left cutout<br>• **`Front`** + **`Porch`** (`90°`) clearly on **Left** (protruding T-bay)<br>• `9` drawn rooms: `Porch`, `Living`, `Toilet`, `Lobby`, `Store`, `Kitchen`, `Toilet`, `2×Bedroom` | • Plot size fell back to **`30x20`** (`"estimated from aspect ratio"`)<br>• **`DRAFT` set `FRONT: RIGHT`** (`gate_hint_pos=None`) because `Porch` wasn't rescued until *after* `_infer_front_edge_universally()` ran<br>• Right outer wall slight tilt (`~2°`) trapped a narrow gap `(0.848..0.998, 0.054..0.997)` next to `Bedroom` and rescued partial `'Nedroom'` strokes as a **phantom `3rd Bedroom` (`bedroom_2`)** (`10` rooms instead of `9`) | • Solved into crushed **`30'×20'`** (`AREA = 530 SQFT` instead of `~1067 SQFT`)<br>• **In Web UI:** `draftFrontSel` inherits `draft.front_edge="right"`, causing **`MAIN GATE` to disappear**; in CLI `front_edge_override="auto"` re-infers `left` *after* `Porch` rescue<br>• Renders **`BED ROOM 2'-6"×18'-6"`** phantom sliver along full right edge; **`D3` overlaps bottom-right `BED ROOM`** text; `TOILET` touches `D3` arc; `13` solver warnings (`6` missing vents) | **P0 (Critical)** |
| **4. `25x15` (Left Front, 2 Stepped Cutouts — re-tested with `media_1798621891020_f3945d3f.jpg`)** | • Plot size **`25x15`** rotated `90°` vertically along bottom-left setback on a **portrait** sketch (`15'` horizontal × `25'` vertical — strict `W×L` holds unless user clicks `Swap W↔L` to `15x25`)<br>• **`Front`** + 2 gate ticks clearly on recessed **Left** `Lobby` wall<br>• `6` drawn rooms: `2×Bedroom`, `Lobby`, `Toilet`, `Kitchen`, `Stairs` (`Staurs`)<br>• Open empty right setback continues beside `Toilet` above bottom-right cutout | • **`25x15`**, **`FRONT: LEFT`**, `gate_hint_pos=0.2945`, and **2 cutouts** (`5'-6"×8'-9"` BL & `8'-9"×5'-9"` BR) detected<br>• **7 rooms instead of 6:** unclosed exterior pocket right of `Toilet` `(0.812, 0.291, 0.997, 0.619)` got trapped inside contour and turned into phantom **`lobby_1: UNLABELED (CHECK)` (`fallback`)**<br>• Left `Lobby` wall recessed behind `5'-6"` cutout | • **`HAS_MAIN_GATE: False` — `MAIN GATE` & `RAMP UP` completely missing!** Window `W` was placed on `LOBBY`'s recessed front wall `(132, 150..222)` instead<br>• Phantom **`UNLABELED (CHECK) 3'-10½"×3'-9"`** rendered right of `TOILET` with **`D3` overlapping its text** & clipping right wall, plus `BED ROOM 1` `D1` routed into it<br>• Portrait layout squeezed into **`25'×15'`** (`277 SQFT`; bedrooms `3'-7½"` tall; hollow wall pocket `y=105..132`; `10` solver warnings) | **P0 (Critical)** |

---

## 2. Detailed Root Causes Found in Codebase

### Issue 1 (P0): `recognise_room_crop()` Runs *After* `_infer_front_edge_universally()`, Blinding Front-Edge Detection on Vertical `Porch` Sketches
- **Observed In:** Screenshot 3 (`40x30`, `Porch` on Left → detected `FRONT: RIGHT`), Screenshot 2 (`45X22`).
- **Code Location:** [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L1265-L1335) (`extract_sketch_draft`) and [src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py#L1429-L1545) (`infer_front_edge_from_perimeter`, `_infer_porch_rotation_edge`).
- **Root Cause:**
  1. On pass 1 (`ocr.recognize_image`), vertical handwriting like `"Porch"` or `"front"` may not match yet, leaving `"Porch"` as an untagged component in `region_to_tokens`.
  2. `_infer_front_edge_universally()` runs at **lines 1266–1274**, *before* `ocr.recognize_room_crop()` runs at **line 1320** to rescue `"Porch"`. During inference, `"Porch"` is treated as fallback `RoomType.LOBBY` (`is_fb=True`), so `RIGHT` outscores `LEFT`. Even though `"Porch"` is rescued to `RoomType.PORCH` 50 lines later, **`detected_front_edge` is never recomputed**, locking `"right"` on Panel 2.
  3. Furthermore, in [src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py#L1479), fallback `LOBBY` regions receive an inflated `+25 + 55 = +80` score bonus (`if is_fb and span >= 0.55: scores[side] += 55.0`), so failed OCR regions on `LEFT` (`Screenshot 2`) overpowered the real `FRONT` signal on `RIGHT`.
  4. `_infer_porch_rotation_edge()` in [build_spec_from_sketch_draft](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py#L1541-L1544) runs even when explicit `"FRONT"` OCR was found (`found_front_label = True` isn't preserved on `SketchDraft`), letting noisy fallback room boxes override a handwritten `"FRONT"` label.
- **Recommended Fix:**
  - Store `front_edge_source: Literal["ocr_label", "inferred", "manual"]` on `SketchDraft`; never override an explicit `"FRONT"` OCR match in `rules.py`.
  - Move `recognize_room_crop()` rescue **before** `_infer_front_edge_universally()` (or re-run `_infer_front_edge_universally()` after all rooms are classified).
  - Remove/reduce the `+55.0` fallback `LOBBY` front bonus so failed OCR regions cannot hijack `front_edge`.

---

### Issue 2 (P0): `MAIN GATE` Disappears on Recessed Orthogonal Frontage (`25x15` Screenshot 4)
- **Observed In:** Screenshot 4 (`25x15` / `media_1798621891020_f3945d3f.jpg`), where `Lobby` is recessed `5'-6"` (`132` units) behind an orthogonal front-left cutout (`gate_hint_pos = 0.2945`), resulting in **`HAS_MAIN_GATE: False` (no `MAIN GATE`, no `RAMP UP`, and a blue window `W` placed on `LOBBY`'s recessed front wall `(132, 150, 150, 222)` instead)**.
- **Code Location:** [src/core/cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py#L112-L134) (`_front_gate_room_span`), [cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py#L542-L554) (`opening_cuts`), [cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py#L1205-L1240) (`_place_windows`), and `cad_render.py` (`_select_main_gate_geometry` / `_add_main_gate_and_ramp`).
- **Root Cause:**
  1. Phase A `_front_gate_room_span()` strictly checks `rc.x <= ext_t` (`<= 9"` from outer bbox edge `x = 0`). When a `PORCH`/`LOBBY` sits flush against an **open-front `exclusion_rect` setback** (`rc.x = ex2 + ext_t = 150 > 18`), `_front_gate_room_span()` returns `None`.
  2. `_select_main_gate_geometry()` hardcodes `anchor = 0.0` for `left`/`top`, and `opening_cuts` cuts only `[0 .. ext_t]` on outer bbox edges instead of the actual recessed wall `box(w.x1, gy1, w.x2, gy2)`.
  3. Because `gate_info` is `None`, `_place_windows()` treats the entire recessed exterior wall `(132..150)` as free space and inserts window `W` right where the Main Gate should go.
- **Recommended Fix:**
  - Generalize `_front_gate_room_span()`, `_select_main_gate_geometry()`, and `opening_cuts` to inspect all `WallSegment`s where `kind == WallKind.EXTERNAL` and `exterior_side == PlotSide.FRONT` (or rooms flush against an `exclusion_rect` that touches `front_edge`), anchoring gate leaves, pillars, and wall cuts directly at that wall's coordinate (`ex2` / `w.x1` etc.).
  - Cap outward `RAMP UP` depth inside recessed front setbacks (`min(ramp_d, max(12.0, cutout_depth_inches - 4.0))`) so the ramp sits cleanly inside the empty front cutout cavity without colliding with adjacent protruding rooms (`BED ROOM 2`).

---

### Issue 3 (P0): Plot Size Detection Misses Rotated / Upside-Down / Cutout `W × L` & Silently Falls Back to `30x20` / `30x50`
- **Observed In:** Screenshot 1 (`60x40` → `30x50`), Screenshot 2 (`45X22` → `30x20`), Screenshot 3 (`40x30` → `30x20`).
- **Code Location:** [src/sketch/sketch_ocr.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_ocr.py#L36-L65) (`parse_plot_dim_token`, `_PLOT_DIM_RE`), [sketch_ocr.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_ocr.py#L415-L455) (`recognize_image`), and [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L1240-L1250).
- **Root Cause:**
  1. `_PLOT_DIM_RE` requires exact full-string match (`^\s*...\s*$`) with zero surrounding punctuation (`ft`, `.`, `,`, trailing stray strokes) and fails whenever PaddleOCR splits `"45"`, `"X"`, `"22"` across adjacent tokens or misreads `×`/`x` as `+`/`*`/blank.
  2. When dimensions are written **rotated `90°`/`180°`** (`60x40` on the side, `40x30` upside-down in top-left cutout), full-image `PaddleOCR` (`ocr_max_dim_px = 1024`) often misses small exterior margin digits or reads upside-down `"40x30"` into non-matching text without testing explicit `90°/180°/270°` margin sweeps on the outer strips (`top`, `bottom`, `left`, `right`, plus `exclusion_rects`).
  3. On fallback ([sketch_vision.py#L1244-L1248](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L1244-L1248)), `est_w = 30` with `max(20, ...)` produces **`30x20`** for any landscape plot or **`30x50`** for portrait plots — **far too small** for a 10-room house (`40x30` → `30x20`) or double the area error (`60x40` → `30x50`).
- **Recommended Fix:**
  - Loosen `_PLOT_DIM_RE` safely (allow optional `ft`/`'`/`"`, spaces, adjacent split-token pair merging when `"NN"` + `"[xX]"` + `"NN"` sit on the same baseline).
  - Run a lightweight **exterior-margin + cutout OCR scan** in `0°`, `90°`, `180°`, and `270°` whenever `detected_plot_text is None` before falling back to aspect-ratio estimation.
  - Show an explicit highlighted warning banner in the UI Review section when `plot_text` was estimated rather than OCR-detected.

---

### Issue 4 (P0): Poor OCR Accuracy on `90°` Vertical & `180°` Upside-Down Cursive Room Labels + False Fuzzy Matches
- **Observed In:** Screenshot 2 (`45X22` / `media_1798622931915_f63e4cdc.jpg`: L-shaped `Kitchen` bbox crop misread `'Store'` → `2` Stores, `0` Kitchen; `3` vertical labeled rooms `Lobby`, `Bedroom` R, `Bedroom` L → `UNLABELED`), Screenshot 1 (`60x40` / `media_1798623223312_7e406731.jpg`: `'oh 9 O X −'` from rotated `"60 x 40"` fuzzy-matched to `O.T.S.` + top/right sliver matched `toilet_1`).
- **Code Location:** [src/sketch/sketch_ocr.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_ocr.py#L343-L407) (`recognize_room_crop`), [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L1315-L1325), and [src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py#L183-L220) (`fuzzy_resolve_room_alias`).
- **Root Cause:**
  1. **Unmasked Bounding-Box Crop Bleeds Into Neighboring L-Inset Rooms (`sketch_vision.py#L1318`):** `recognize_room_crop()` crops `[y1+6 : y2-6, x1+6 : x2-6]` directly from the rectangular bounding box. In `45X22`, `Kitchen` is an L-shape wrapping around `Store`, so its bbox crop **physically contains the `'Store'` text box**, misclassifying `Kitchen` as `store_1` (`2` Stores, `0` Kitchen)! Additionally, dark boundary walls & reverse-side lines remain inside crops, slicing `90°` vertical cursive text (`Bedroom`, `Lobby`).
  2. **Upscale / CLAHE threshold (`sketch_ocr.py#L367`):** `self._enhance_crop(cand)` is skipped whenever `max(cand.shape[:2]) >= 450`, even for faint ballpoint ink on large rooms (`Bedroom`).
  3. **No polygon masking:** Non-room pixels outside `mask = (work_map == reg_id)` are not whitened out before calling `recognize_room_crop`.
  4. **Over-permissive short-word fuzzy match (`rules.py#L184`):** With `cutoff = 72..75` (`fuzz.WRatio`), garbled numeric/symbol strings like **`'oh 9 O X −'`** (from rotated `"60 x 40"`) or short broken fragments (`"tor"` / `"ktc"`) falsely match **`ots`** (`O.T.S.`), `"store"`, or `"toilet"`, inventing phantom `O.T.S.` rooms instead of falling back honestly or parsing as `W × L`.
- **Recommended Fix:**
  - Inside `extract_sketch_draft`, pass the eroded room polygon/region mask to whiten all pixels outside the room cell (`clean_crop[~eroded_mask] = 255`) before running `recognize_room_crop()`.
  - Apply CLAHE contrast normalization unconditionally when ink contrast is low, and detect orientation via **both `0/180/90/270` tight ink bounding-box crop (`contours` of dark ink inside room)** rather than raw full-room padding.
  - Tighten `WRatio` / require minimum character edit sanity (`Levenshtein` / length guard + reject tokens containing digits or math symbols like `0-9`, `×`, `−` from short 3–4 letter aliases like `ots`, `puja`, `hall`, `store`) so **`'oh 9 O X −'`** / `"60x40"` artifacts can never match **`O.T.S.`**.

---

### Issue 5 (P1): `18°` Diagonal Threshold Misclassifies Tapered Walls as Rectangular Cutouts & Margin Slivers as Rooms (`Screenshot 1` & `Screenshot 3`)
- **Observed In:** Screenshot 1 (`60x40` / `media_1798623223312_7e406731.jpg`: `~12°` slanted left edge became `8'-3"×15'-6"` `CUTOUT` + exterior `"60 x 40"` margin wrapped as **`O.T.S. 5'-6"×33'-0"`** + top/right gap trapped **`TOILET 2'-6"×41'-9"`** + top `"front"` gate ticks swallowed so `gate_hint_pos=None`), Screenshot 2 (`45X22` / `media_1798622931915_f63e4cdc.jpg` inward-tapered left/right trapezoid fell below `12°`/`18°` diagonal detection and fabricated a `3'-9"×9'` bottom-right `CUTOUT` directly on top of `"front"`), Screenshot 3 (`40x30` / `media_1798622656208_e94913e9.jpg` far-right outer tilt gap `(0.848..0.998, 0.054..0.997)` picked up partial `'Nedroom'` strokes and became a **`bedroom_2: BED ROOM 2'-6"×18'-6"`** sliver).
- **Code Location:** [src/core/models.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/models.py#L519) (`orthogonal_angle_snap_deg = 18.0`), [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L185-L275) (`_find_outer_plot_contour`), and [sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L1295-L1345) (`extract_sketch_draft`).
- **Root Cause:**
  1. `orthogonal_angle_snap_deg = 18.0` is too high for moderate slanted walls (`8°–17°`), forcing real slanted trapezoids into `_extract_orthogonal_cutouts_and_polygon()`, which fabricates rectangular cutouts in the tapered corner.
  2. When a user writes `"60 x 40"` outside the building next to a notebook page crease/margin shadow, `_find_outer_plot_contour()` can wrap an artificial box around both the plot and the `"60 x 40"` margin text.
  3. Faint pen double-strokes / slightly tilted outer walls inside the axis-aligned green bounding box create a skinny border wedge (`mean width < 6%` of plot width). Currently **sliver filtering only runs on unlabeled fallback regions (`if rescued is None`)**, so whenever `recognize_room_crop()` grazes adjacent room letters (`'Nedroom'`), that matched border wedge bypasses filtering and becomes a duplicate `2'-6"×18'-6"` `BED ROOM` strip!
- **Recommended Fix:**
  - Lower `diagonal_edge_threshold_deg` / `orthogonal_angle_snap_deg` check carefully (e.g. compare `minAreaRect` vs polygon edge variance — genuine `> 10°` slanted walls without right-angle step corners should route to `non_orthogonal` instead of fabricating rectangular cutouts).
  - Filter out detected exterior-margin dimension boxes (any cell whose dominant ink content is a `plot_dim` token like `60x40`) from room segmentation.
  - **Border-Sliver Deduplication (even when OCR rescued!):** Check `effective_thickness = region_area / max(bbox_w, bbox_h)` — drop or merge into its adjacent neighbor any boundary sliver whose effective thickness is `< 6%` of plot span (`< ~1'-6"`–`2'-6"` scaled) OR `fill < 0.45` along the outer plot perimeter when adjacent to the same `RoomType`.

---

### Issue 6 (P1): CAD Label Overlap & Tight Multi-Room Cramping (`Screenshot 1, 2, 3, 4`)
- **Observed In:**
  - Screenshot 1: Right-edge `TOILET 2'-6"X41'-9"` label crosses the outer black wall; `D1` sits tight near step corner.
  - Screenshot 2: `UNLABELED (CHECK)` overlaps staircase UP divider.
  - Screenshot 3: `STORE`/`KITCHEN`/`TOILET` tiny labels overlap `D3` door swings; narrow `BED ROOM 2'-6"X16'-9"` text collides with wall.
- **Code Location:** [src/core/cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py#L2285-L2460) (`build_room_labels`).
- **Root Cause:**
  - `build_room_labels` only runs strict 2D bounding-box containment (`safe_poly.covers(tbox)`) when `r.polygon` is set (`non_orthogonal`), and only nudges rectangular rooms when `w_in < 110 or h_in < 90` — wait: **`clear_w_in` / `font_sz` does NOT check whether `w_in` is tiny (`30"` = `2'-6"`) on a tall narrow sliver (`41'-9"` tall)** where horizontal text width exceeds room width! (`font_sz` floor `st.base_font_min * 0.9` = `5.4pt` still makes `"TOILET 2'-6\"X41'-9\""` ~ `55"` wide inside a `30"` room!).
- **Recommended Fix:**
  - In `build_room_labels`, enforce hard `tw <= (clear_w_in - 6.0)` (automatically scaling down or **rotating `-90°`** when `h_in > w_in * 1.8` and horizontal text cannot fit inside `clear_w_in`) so room labels never bleed across vertical walls!

---

### Issue 7 (P0): Unclosed Exterior Setback Trapped as Phantom `UNLABELED (CHECK)` Room + Portrait `25x15` Aspect Mismatch (`25x15` Screenshot 4)
- **Observed In:** `25x15` ([media_1798621891020_f3945d3f.jpg](file:///home/kushalgirdhar/.gemini/antigravity/brain/3eeddf7a-8426-4cf9-bba2-a46f36380e5c/.user_uploaded/media_1798621891020_f3945d3f.jpg)) — produced **`lobby_1: UNLABELED (CHECK)`** at `(0.812, 0.291, 0.997, 0.619)` right of `Toilet`, routed `BED ROOM 1` `D1` into it, clipped `D3` across its text, left a hollow sliver gap under `BED ROOM 1` (`y=105..132`), and squeezed the portrait sketch into `25'×15'` (`277 SQFT`; `3'-7½"` tall bedrooms).
- **Code Location:** [src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L290-L360) (`_extract_orthogonal_cutouts_and_polygon`), [sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py#L1295-L1335) (`extract_sketch_draft`), and [ui.py](file:///home/kushalgirdhar/Desktop/genFloormap/ui.py#L815-L825).
- **Root Cause:**
  1. **Stepped Right Setback Missed:** Beside `Toilet` (`x = 0.81..1.0, y = 0.43..0.62`), there is **no enclosing right-hand pen wall** in the original sketch — it is a narrower upper continuation of the wider bottom-right cutout `(0.65..1.0, 0.62..1.0)`. However, `MORPH_CLOSE` + faint paper/edge ink closed the outer border `x=0.997`, while `MORPH_OPEN` (`11% × 11%` kernel) treated the narrower upper extension inconsistently, leaving it inside `plot_mask` where it became an `UNLABELED (CHECK)` fallback room (`lobby_1`).
  2. **No Exterior-Missing-Wall Check on Unlabeled Edge Cells:** `extract_sketch_draft` defaults any unlabeled region `>= 4.5%` near the bbox edge to `LOBBY` without checking `warped_ink` along its outer bbox edge to verify a real drawn exterior wall exists.
  3. **Portrait Drawing vs Horizontal-First `25x15` String:** Under strict `W × L`, `"25x15"` written vertically along a portrait sketch sets `Width=25', Depth=15'` instead of `15'×25'` unless the user notices and clicks **`Swap W↔L`** in the UI (there is currently no aspect-mismatch prompt reminding the user).
  4. **Minor Interior Pocket (`y=105..132`):** Unequal room depths between `bedroom_1` and `bedroom_2` left a small unfilled interior pocket above `toilet`.
- **Recommended Fix:**
  - **Open-Edge Setback Guard:** In `extract_sketch_draft()`, before turning any unlabeled perimeter region into `UNLABELED (CHECK)` (or any stepped cell touching both an outer bbox edge and an existing `exclusion_rect`), check `rect.warped_ink` along the exposed outer edge segment; if `< 25%` of that outer edge has actual pen ink (no drawn wall), convert the region into an `exclusion_rect_norm` cutout and rebuild `plot_polygon_norm` instead of inventing a fake room.
  - **Portrait/Landscape Aspect Hint in UI:** Keep strict `W × L` (no auto-swap!), but detect when `(plot_w > plot_l and sketch_h > sketch_w * 1.2)` (or vice-versa) and display a subtle amber warning chip next to `Swap W↔L`: **`! Portrait sketch — click Swap W↔L (15x25)?`**.
  - **Snap Adjacent Wing Ceilings:** In `SketchRectifierSolver`, allow aligned top-row bedrooms (`bedroom_1`, `bedroom_2`) sharing `y2` within `8%` in the sketch to share bottom `y2` targets cleanly so no shallow hollow gap pocket forms above `toilet`.

---

## 3. Exact Planned Implementation Scope (File-by-File)

1. **[src/core/models.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/models.py):**
   - Add `plot_text_estimated: bool = False` and `front_edge_source: Literal["ocr_label", "inferred", "manual"] = "inferred"` on `SketchDraft`, plus `overlay_index: int | None = None` on `SketchRoomHint` so badge numbers stay 1-to-1 with Panel 2 even after deleting rows.
   - Add config thresholds for the Convexity + Convergence gate (`convexity_step_threshold: float = 0.94`, `taper_convergence_deg: float = 6.5`, `single_wall_slant_deg: float = 9.0`) while preserving `orthogonal_angle_snap_deg` for parallel hand tilt.

ZA2. **[src/sketch/sketch_ocr.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_ocr.py) & [src/core/rules.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/rules.py):**
   - Loosen `_PLOT_DIM_RE` for punctuation/split-token `W×L` pairs (`45X22`, `60 x 40`, `40x30`) and add `scan_margins_for_plot_dim_and_front()` running `0°/90°/180°/270°` crops on outer margins + empty cutout pockets when pass-1 OCR misses `W×L` or `"FRONT"`.
   - Update `recognize_room_crop()` to accept an **eroded room mask** (whitening out walls/outside pixels with `255`), run CLAHE unconditionally on low-contrast ink, locate tight dark-ink contours (`minAreaRect`), and probe across `0°/90°/180°/270°`.
   - Hard-reject tokens containing digits/operators (`0-9`, `×`, `−`, `+`) after unit stripping from matching short `<= 5`-char aliases (`ots`, `puja`, `hall`, `store`, `wc`, `kit`) in `fuzzy_resolve_room_alias()`, plus tighten length/edit sanity.
   - Remove the `+55.0` `is_fb` `LOBBY` front bonus in `infer_front_edge_from_perimeter()` and respect `front_edge_source == "ocr_label"` in `build_spec_from_sketch_draft()`.
   - Support manual `plot_shape_override` (`"auto" | "rectangle" | "orthogonal_polygon" | "non_orthogonal"`) in `build_spec_from_sketch_draft()`:
     - `"rectangle"` drops both `plot_polygon` and `exclusion_rects`;
     - `"orthogonal_polygon"` retains `exclusion_rects` and orthogonal `plot_polygon`;
     - `"non_orthogonal"` clears `exclusion_rects` and derives/keeps `plot_polygon` cleanly for slanted/tapered CAD clipping.

3. **[src/sketch/sketch_vision.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/sketch/sketch_vision.py):**
   - **Enforce 4-stage pipeline order in `extract_sketch_draft()`:**
     1. Outer shell + Convexity (`>= 0.94`) & Convergence (`>= 6.5°` / single-wall `>= 9°`) shape classification (skip `_extract_orthogonal_cutouts_and_polygon()` on convex trapezoids) + 2-Signal Open-Edge (`< 25%` outer `warped_ink`) & `plot_dim` margin stripping (`25x15` right pocket → exclusion cutout; `60x40` `O.T.S.`/`toilet_1` margin strips dropped).
     2. **Prune thin border slivers (`effective_thickness < 0.06` or low perimeter fill) across ALL segmented cells BEFORE OCR rescue** (`40x30` `'Nedroom'`, `60x40` `toilet_1`).
     3. Run **masked, tight-ink `recognize_room_crop()`** with `eroded(mask == reg_id)` (`45X22` `Kitchen` isolated from `'Store'`).
     4. Run `_infer_front_edge_universally()` and margin `W × L` / `"FRONT"` scan **last** (`40x30` rescued `Porch` anchors `FRONT: LEFT`).
   - Assign stable `overlay_index = 1..N` on each `SketchRoomHint` and draw crisp **`#1`, `#2`, `#3`…** numbered circles at each room centroid inside `_render_debug_overlay()`.

4. **[src/core/solver.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/solver.py):**
   - Snap aligned adjacent top-row room bottom targets (`bedroom_1`, `bedroom_2` within `8%` in the sketch) cleanly in `SketchRectifierSolver` so minor unequal depths don't leave a hollow interior pocket above `Toilet` (`25x15`).

5. **[src/core/cad_render.py](file:///home/kushalgirdhar/Desktop/genFloormap/src/core/cad_render.py):**
   - **Recessed orthogonal `MAIN GATE` via `WallSegment`:** Resolve the front external `WallSegment` (outer perimeter or flush against an open-front `exclusion_rect`) once and share `(wall_fixed_coord, wall_thickness, open_cavity_depth)` across `_front_gate_room_span()`, `_select_main_gate_geometry()`, `opening_cuts`, `_add_main_gate_and_ramp()` (cap `RAMP UP` depth to `cutout_depth - 4"`), and `_place_windows()`.
   - **Narrow room label fitting (`build_room_labels`):** Enforce horizontal `tw <= clear_w_in - 6.0` across ALL rooms and automatically rotate labels **`-90°`** when tall narrow spaces (`h_in > w_in * 1.6`) cannot hold horizontal text without crossing vertical walls.

6. **[ui.py](file:///home/kushalgirdhar/Desktop/genFloormap/ui.py):**
   - Add stable **`#1`, `#2`, `#3`…** numbered badges (`r.overlay_index`) on each `.draft-row` matching Panel 2 overlay numbers (so deleting a row with `×` never shifts remaining numbers out of sync with Panel 2), and highlight `ocr_engine == "fallback"` (`UNLABELED`) rows in amber.
   - Show **`! Estimated — please verify W×L`** badge on Plot Size when `draft.plot_text_estimated` is true, plus the 1-click amber **`! Portrait sketch — W > L` / `Swap W↔L`** helper banner when drawing aspect contradicts `W × L` (strict `W × L` preserved unless clicked).
   - Add a **`Shape` dropdown** (`Auto / Rectangle / Irregular / Slanted`) next to `Front Edge` in **2. Review Detected Rooms**, wired to `/api/sketch/generate`.

7. **Verification Gate (Real-World + Regression):**
   - Run full existing `unittest` suite (`test_core.py`, `test_sketch.py`, `test_irregular.py`) + verify Prompt-mode generation is unaffected.
   - Re-test all **6 real-world photos** (`60x40`, `45X22`, `40x30`, `25x15`, `20x40`, `30x50`) plus `15x25` slanted trapezoid (`HAS_MAIN_GATE`, room counts, zero phantom `O.T.S.`/`UNLABELED` strips, no label overlaps) and visually inspect every regenerated overlay & CAD PNG via `read_file`.

---

## 4. Finalized Decisions Checklist (All Q1–Q4 Locked)

1. **Q1 — Portrait vs. Landscape Helper Banner (`25x15`, `60x40`) → LOCKED: Option A:** Keep strict `W × L` by default, and show a 1-click amber **`! Portrait sketch — W > L detected (25x15)`** (`1-Click Swap W↔L to 15x25`) banner whenever drawing aspect contradicts `W × L`.
2. **Q2 — Deliberately Blank Front Cell (`45X22`) → LOCKED: Option A:** Keep genuinely unlabeled closed cells honest as **`UNLABELED (CHECK)`** with an amber highlight and matching **`#N`** overlay badge (never silently auto-guess `PORCH`).
3. **Q3 — Tapered Slanted CAD Fidelity (`45X22`, `60x40`) → LOCKED: Option A:** Auto-detect converging trapezoids (`~7°–12°`, via Convexity `>= 0.94` + opposite-wall convergence `>= 6.5°` or single-wall slant `>= 9°`) as **`Slanted` (`non_orthogonal`)** by default, while keeping parallel camera-tilted rectangles (`< 6°`) as **`Rectangle`** and providing the UI **`Shape`** dropdown for manual override.
4. **Q4 — Implementation Batching → LOCKED: Option A (Full Cohesive Pass):** Implement Stages 1–3 together (`sketch_vision`, `sketch_ocr`, `rules`, `models`, `solver`, `cad_render`, `ui`) in one clean pass, followed by full unit + real-world visual verification across all **6 sketches** (`60x40`, `45X22`, `40x30`, `25x15`, `20x40`, `30x50`), `15x25`, and Prompt mode.
