"""PaddleOCR-based sketch text detection, rotated-crop retry, and room-alias parsing."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import threading
from typing import Any, Literal

import cv2
import numpy as np

from src.core.models import RoomType
from src.core.rules import RoomCatalog, parse_plot_dimensions

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
if "PADDLE_PDX_CACHE_HOME" not in os.environ:
    _default_pdx = os.path.join(os.path.expanduser("~"), ".paddlex")
    if not os.access(os.path.dirname(_default_pdx), os.W_OK) and not os.access(_default_pdx, os.W_OK):
        os.environ["PADDLE_PDX_CACHE_HOME"] = "/tmp/paddlex_cache"


@dataclass
class OCRToken:
    """Single recognized text box in warped sketch pixel coordinates."""

    polygon: list[tuple[float, float]]
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    raw_text: str
    confidence: float
    engine: Literal["paddle", "manual", "fallback"]
    angle: int = 0


_PLOT_DIM_RE = re.compile(
    r"^\s*(?:plot\s*[:=-]?\s*)?([0-9OoIlSsYyZzQqGgBb]{1,3}(?:\s*['′])?(?:\s*-\s*[0-9OoIl]{1,2}\s*[\"″]?)?)\s*[xX×*]\s*([0-9OoIlSsYyZzQqGgBb]{1,3}(?:\s*['′])?(?:\s*-\s*[0-9OoIl]{1,2}\s*[\"″]?)?)(?:\s*(?:ft|feet|sq\.?\s*ft\.?|only))?\s*$",
    re.IGNORECASE,
)
_DIGIT_TRANSLATE = str.maketrans({
    "O": "0", "o": "0", "D": "0", "Q": "0",
    "I": "1", "l": "1", "|": "1",
    "Z": "2", "z": "2",
    "Y": "4", "y": "4",
    "S": "5", "s": "5",
    "G": "6",
    "B": "8",
    "q": "9", "g": "9",
    "′": "'", "″": '"',
})


def parse_plot_dim_token(text: str) -> str | None:
    """Parse an OCR token representing plot dimensions like '30x50', '45X22', or '60 x 40'."""
    cleaned = re.sub(r"\s+", " ", text.strip()).strip(".,;:()[]{}")
    m = _PLOT_DIM_RE.match(cleaned)
    if not m:
        return None
    w_raw = m.group(1).translate(_DIGIT_TRANSLATE).replace(" ", "")
    l_raw = m.group(2).translate(_DIGIT_TRANSLATE).replace(" ", "")
    candidate = f"{w_raw}x{l_raw}"
    try:
        pw, pl = parse_plot_dimensions(candidate)
    except ValueError:
        return None
    # Reject implausible OCR artifacts (< 5 ft or > 200 ft)
    if pw < 120 or pl < 120 or pw > 4800 or pl > 4800:
        return None
    return candidate


def merge_split_plot_dim_tokens(tokens: list[OCRToken]) -> str | None:
    """Try merging nearby OCR tokens along a shared baseline/column (e.g. '45' + 'X' + '22')."""
    if len(tokens) < 2:
        return None
    candidates: list[OCRToken] = [
        t for t in tokens
        if any(c.isdigit() or c in "OoIlSsYyZzQqGgBbxX×*" for c in t.raw_text) and len(t.raw_text.strip()) <= 12
    ]
    for i in range(len(candidates)):
        ti = candidates[i]
        sz_i = max(12.0, min(ti.x2 - ti.x1, ti.y2 - ti.y1))
        for j in range(len(candidates)):
            if i == j:
                continue
            tj = candidates[j]
            dist = float(np.hypot(tj.cx - ti.cx, tj.cy - ti.cy))
            if dist > max(90.0, 5.5 * sz_i):
                continue
            pair = parse_plot_dim_token(f"{ti.raw_text.strip()} {tj.raw_text.strip()}")
            if pair:
                return pair
            pair_tight = parse_plot_dim_token(f"{ti.raw_text.strip()}{tj.raw_text.strip()}")
            if pair_tight:
                return pair_tight
            for k in range(len(candidates)):
                if k in (i, j):
                    continue
                tk = candidates[k]
                if float(np.hypot(tk.cx - tj.cx, tk.cy - tj.cy)) <= max(90.0, 5.5 * sz_i):
                    triple = parse_plot_dim_token(
                        f"{ti.raw_text.strip()}{tj.raw_text.strip()}{tk.raw_text.strip()}"
                    )
                    if triple:
                        return triple
    return None


def parse_side_token(text: str) -> str | None:
    """Return canonical side token ('FRONT', 'REAR', 'LEFT', 'RIGHT') if recognized."""
    norm = re.sub(r"[^A-Z0-9]", "", text.upper())
    if not norm:
        return None
    if norm in {"FRONT", "FRNT", "FR0NT", "FRON", "ROAD", "ENTRANCE", "ENTRY", "MAINROAD"}:
        return "FRONT"
    if norm in {"REAR", "BACK", "BAKC"}:
        return "REAR"
    if norm in {"LEFT"}:
        return "LEFT"
    if norm in {"RIGHT"}:
        return "RIGHT"
    try:
        from rapidfuzz import fuzz

        if (norm.startswith("F") and fuzz.WRatio(norm, "FRONT") >= 80) or (
            fuzz.WRatio(norm, "FRONT") >= 88 and fuzz.ratio(norm, "FRONT") >= 82
        ):
            return "FRONT"
        if fuzz.WRatio(norm, "REAR") >= 88 and fuzz.ratio(norm, "REAR") >= 82:
            return "REAR"
    except ImportError:
        pass
    return None


def classify_room_token(
    text: str,
    catalog: RoomCatalog,
) -> tuple[RoomType, str, float, int | None, int | None] | None:
    """Match an OCR string against RoomCatalog aliases + optional trailing dimensions."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned or len(cleaned) < 2:
        return None
    if catalog.is_ignored_non_room_token(cleaned):
        return None

    tw: int | None = None
    tl: int | None = None
    head = cleaned
    dim_match = re.search(
        r"(\d+(?:'-\d+\"?|'|ft)?\s*[xX×*]\s*\d+(?:'-\d+\"?|'|ft)?)\s*$",
        cleaned,
        re.IGNORECASE,
    )
    if dim_match:
        dim_str = parse_plot_dim_token(dim_match.group(1))
        if dim_str:
            try:
                tw, tl = parse_plot_dimensions(dim_str)
                head = cleaned[: dim_match.start()].strip()
            except ValueError:
                tw = tl = None

    if not head:
        return None

    try:
        rtype, label, score = catalog.fuzzy_resolve_room_alias(head)
        return rtype, label, score, tw, tl
    except ValueError:
        return None


def _domain_match_score(text: str, catalog: RoomCatalog) -> float:
    """Score how strongly `text` matches a valid floor-plan token (0..100)."""
    if parse_plot_dim_token(text) is not None:
        return 100.0
    if parse_side_token(text) is not None:
        return 96.0
    room_match = classify_room_token(text, catalog)
    if room_match is not None:
        return float(room_match[2])
    return 0.0


_PADDLE_CACHE: dict[tuple[Any, ...], tuple[Any, str]] = {}
_PADDLE_LOCK = threading.Lock()


class SketchOCR:
    """Lightweight singleton PaddleOCR pipeline with rotated/contrast retry and bounded OCR scale."""

    def __init__(self, catalog: RoomCatalog | None = None) -> None:
        self.catalog = catalog or RoomCatalog.from_file()
        self.sk_cfg = self.catalog.sketch_config
        self._paddle: Any = None
        self._paddle_mode: str = "unknown"
        self.diagnostics: dict[str, Any] = {
            "ocr_engine": "paddle",
            "paddle_ocr_version": self.sk_cfg.paddle_ocr_version,
            "paddle_calls": 0,
            "rotated_retries": 0,
            "paddle_cache_hit": False,
            "warnings": [],
        }

    def _ensure_paddle(self) -> Any:
        if self._paddle is not None:
            return self._paddle

        cache_key = (
            self.sk_cfg.paddle_lang,
            self.sk_cfg.paddle_ocr_version,
            self.sk_cfg.paddle_det_model_name,
            self.sk_cfg.paddle_rec_model_name,
            self.sk_cfg.paddle_det_limit_side_len,
            self.sk_cfg.paddle_use_textline_orientation,
        )
        with _PADDLE_LOCK:
            cached = _PADDLE_CACHE.get(cache_key)
            if cached is not None:
                self._paddle, self._paddle_mode = cached
                self.diagnostics["paddle_cache_hit"] = True
                return self._paddle

            from paddleocr import PaddleOCR

            v3_kwargs: dict[str, Any] = {
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": self.sk_cfg.paddle_use_textline_orientation,
                "text_det_limit_side_len": self.sk_cfg.paddle_det_limit_side_len,
                "enable_mkldnn": False,
            }
            if self.sk_cfg.paddle_det_model_name or self.sk_cfg.paddle_rec_model_name:
                if self.sk_cfg.paddle_det_model_name:
                    v3_kwargs["text_detection_model_name"] = self.sk_cfg.paddle_det_model_name
                if self.sk_cfg.paddle_rec_model_name:
                    v3_kwargs["text_recognition_model_name"] = self.sk_cfg.paddle_rec_model_name
            else:
                v3_kwargs["lang"] = self.sk_cfg.paddle_lang
                if self.sk_cfg.paddle_ocr_version:
                    v3_kwargs["ocr_version"] = self.sk_cfg.paddle_ocr_version

            # Support both PaddleOCR 3.x and 2.x
            try:
                engine = PaddleOCR(**v3_kwargs)
                mode = "v3" if hasattr(engine, "predict") else "v2"
            except TypeError:
                engine = PaddleOCR(
                    lang=self.sk_cfg.paddle_lang,
                    use_angle_cls=self.sk_cfg.paddle_use_textline_orientation,
                    enable_mkldnn=False,
                )
                mode = "v2"

            _PADDLE_CACHE[cache_key] = (engine, mode)
            self._paddle, self._paddle_mode = engine, mode
            return engine

    def _run_paddle_raw(self, image_bgr: np.ndarray) -> list[tuple[list[tuple[float, float]], str, float]]:
        engine = self._ensure_paddle()
        self.diagnostics["paddle_calls"] += 1
        items: list[tuple[list[tuple[float, float]], str, float]] = []

        if self._paddle_mode == "v3" and hasattr(engine, "predict"):
            results = engine.predict(image_bgr)
            for res in results:
                data = res.json if hasattr(res, "json") else res
                if isinstance(data, dict) and "res" in data and isinstance(data["res"], dict):
                    data = data["res"]
                if not isinstance(data, dict):
                    continue
                polys = data.get("dt_polys") or data.get("rec_polys") or []
                texts = data.get("rec_texts") or []
                scores = data.get("rec_scores") or []
                for poly, txt, sc in zip(polys, texts, scores):
                    pts = [(float(p[0]), float(p[1])) for p in poly]
                    items.append((pts, str(txt), float(sc)))
            return items

        raw = engine.ocr(image_bgr, cls=True) if hasattr(engine, "ocr") else []
        for page in raw or []:
            if not page:
                continue
            for entry in page:
                if not entry or len(entry) < 2:
                    continue
                poly = entry[0]
                txt, sc = entry[1]
                pts = [(float(p[0]), float(p[1])) for p in poly]
                items.append((pts, str(txt), float(sc)))
        return items

    def _run_paddle_crop(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        if crop_bgr.size == 0:
            return None
        padded = self._pad_to_safe_aspect(crop_bgr, pad_px=24, min_short_side=180)
        entries = self._run_paddle_raw(padded)
        if not entries:
            return None
        best_txt = " ".join(txt.strip() for _, txt, _ in entries if txt.strip())
        best_conf = float(sum(sc for _, _, sc in entries) / len(entries))
        return best_txt, best_conf

    @staticmethod
    def _enhance_crop(crop: np.ndarray, scale: float = 2.0) -> np.ndarray:
        """Optionally upscale and boost ink contrast via CLAHE for faint handwritten strokes."""
        work = (
            cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale > 1.05
            else crop
        )
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _tight_ink_crop(
        crop_bgr: np.ndarray,
        region_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, bool]:
        """Mask out pixels outside room polygon with median paper color and optionally tighten bounds."""
        work = crop_bgr.copy()
        h_c, w_c = work.shape[:2]
        if region_mask is not None and region_mask.shape[:2] == (h_c, w_c):
            m_u8 = (region_mask > 0).astype(np.uint8) * 255
            k_erode = max(5, min(9, min(h_c, w_c) // 16))
            eroded = cv2.erode(m_u8, np.ones((k_erode, k_erode), np.uint8))
            if int((eroded > 0).sum()) >= 120:
                m_u8 = eroded
            roi_mask = m_u8 > 0
            roi_pixels = work[roi_mask]
            if roi_pixels.size == 0:
                return None, False
            med_bgr = np.median(roi_pixels, axis=0).astype(np.uint8)
            work[~roi_mask] = med_bgr
        else:
            roi_mask = np.ones((h_c, w_c), dtype=bool)

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        vals = gray[roi_mask]
        if vals.size == 0:
            return None, False
        # Skip completely uniform blank regions (no strokes inside), preserve faint 1px pen text otherwise
        p1, p95 = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 95.0))
        if (p95 - p1) < 12.0:
            return None, False

        # Gently tighten only around clear dark strokes (without morphological erosion that deletes 1px strokes)
        bg = cv2.medianBlur(cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), 21)
        norm = cv2.divide(gray, bg, scale=255)
        dark_mask = roi_mask & (norm < 230)
        ys, xs = np.where(dark_mask)
        if len(xs) >= 40:
            pad = 28
            tx1 = max(0, int(xs.min()) - pad)
            ty1 = max(0, int(ys.min()) - pad)
            tx2 = min(w_c, int(xs.max()) + 1 + pad)
            ty2 = min(h_c, int(ys.max()) + 1 + pad)
            if (tx2 - tx1) >= max(56, int(0.25 * w_c)) and (ty2 - ty1) >= max(44, int(0.20 * h_c)):
                tight = work[ty1:ty2, tx1:tx2]
                if tight.size > 0 and min(tight.shape[:2]) >= 40:
                    return tight, True
        return work, True

    @staticmethod
    def _pad_to_safe_aspect(img: np.ndarray, pad_px: int = 28, min_short_side: int = 220) -> np.ndarray:
        """Pad crop with white paper margin so PaddleOCR never blows up skinny 6:1 strips."""
        h, w = img.shape[:2]
        py = max(pad_px, (min_short_side - h + 1) // 2)
        px = max(pad_px, (min_short_side - w + 1) // 2)
        return cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    @staticmethod
    def _bound_scale(img: np.ndarray, target_min_upscale: int = 300, max_side_px: int = 720) -> np.ndarray:
        """Resize gently into PaddleOCR sweet spot without blowing up max dimensions."""
        h, w = img.shape[:2]
        mx = max(h, w)
        if mx == 0:
            return img
        if mx < target_min_upscale:
            sc = min(1.8, float(target_min_upscale) / float(mx))
            return cv2.resize(img, (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        if mx > max_side_px:
            sc = float(max_side_px) / float(mx)
            return cv2.resize(img, (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        return img

    @staticmethod
    def _extract_retry_crops(
        image_bgr: np.ndarray,
        poly: list[tuple[float, float]],
    ) -> list[tuple[int, np.ndarray]]:
        """Extract upright rotated crops (0/180, 90/270, plus minAreaRect deskewed for tilted text)."""
        h_img, w_img = image_bgr.shape[:2]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        pad = 12
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w_img, int(max(xs)) + pad)
        y2 = min(h_img, int(max(ys)) + pad)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        results: list[tuple[int, np.ndarray]] = []
        bw = max(1.0, max(xs) - min(xs))
        bh = max(1.0, max(ys) - min(ys))

        # Deskew tilted text boxes via minAreaRect when skewed > 5 degrees off axes
        if len(poly) >= 4:
            pts = np.array(poly, dtype=np.float32)
            (rcx, rcy), (rw, rh), r_angle = cv2.minAreaRect(pts)
            if rw < rh:
                rw, rh = rh, rw
                r_angle += 90.0
            mod_ang = abs(((r_angle + 45.0) % 90.0) - 45.0)
            if rw > 12 and rh > 6 and mod_ang > 5.0:
                diag = int(np.ceil(np.hypot(rw, rh))) + 24
                px1 = max(0, int(round(rcx - diag / 2.0)))
                py1 = max(0, int(round(rcy - diag / 2.0)))
                px2 = min(w_img, int(round(rcx + diag / 2.0)))
                py2 = min(h_img, int(round(rcy + diag / 2.0)))
                patch = image_bgr[py1:py2, px1:px2]
                if patch.size > 0:
                    ph, pw = patch.shape[:2]
                    mat = cv2.getRotationMatrix2D((rcx - px1, rcy - py1), r_angle, 1.0)
                    rot = cv2.warpAffine(patch, mat, (pw, ph), borderValue=(255, 255, 255))
                    mx1 = max(0, int(round((rcx - px1) - rw / 2.0 - 8)))
                    my1 = max(0, int(round((rcy - py1) - rh / 2.0 - 8)))
                    mx2 = min(pw, int(round((rcx - px1) + rw / 2.0 + 8)))
                    my2 = min(ph, int(round((rcy - py1) + rh / 2.0 + 8)))
                    tilted_crop = rot[my1:my2, mx1:mx2]
                    if tilted_crop.size > 0:
                        results.append((int(round(r_angle)), SketchOCR._enhance_crop(tilted_crop)))
                        results.append((int(round(r_angle + 180)), SketchOCR._enhance_crop(cv2.rotate(tilted_crop, cv2.ROTATE_180))))

        if bh > bw * 1.35:
            results.extend([
                (90, SketchOCR._bound_scale(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE), target_min_upscale=240, max_side_px=640)),
                (270, SketchOCR._bound_scale(cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE), target_min_upscale=240, max_side_px=640)),
            ])
        else:
            results.extend([
                (0, SketchOCR._bound_scale(crop, target_min_upscale=240, max_side_px=640)),
                (180, SketchOCR._bound_scale(cv2.rotate(crop, cv2.ROTATE_180), target_min_upscale=240, max_side_px=640)),
            ])
        return results

    def recognize_room_crop(
        self,
        room_crop_bgr: np.ndarray,
        room_mask: np.ndarray | None = None,
    ) -> tuple[str, RoomType, str, float, int | None, int | None] | None:
        """Fallback recognition on an unlabeled room using clean rectangular crop + mask-centroid gating."""
        if room_crop_bgr.size == 0:
            return None
        h_c, w_c = room_crop_bgr.shape[:2]
        if h_c < 28 or w_c < 28 or max(h_c, w_c) / float(max(1, min(h_c, w_c))) > 8.5:
            return None

        # Use clean natural rectangular inset (zero jagged polygon edges that break Paddle det),
        # and verify detected word centroids fall strictly inside `room_mask`!
        inset = 6 if (h_c > 32 and w_c > 32) else 0
        base = room_crop_bgr[inset : h_c - inset, inset : w_c - inset]
        bh, bw = base.shape[:2]
        if bh < 16 or bw < 16:
            return None

        # Fill internal text-ink holes inside room_mask while preserving exterior L-cutouts (e.g. Store in Kitchen)
        filled_mask: np.ndarray | None = None
        if room_mask is not None and room_mask.shape[:2] == (h_c, w_c):
            m_u8 = (room_mask > 0).astype(np.uint8)
            if int(m_u8.sum()) == 0:
                return None
            ext_cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if ext_cnts:
                filled_u8 = np.zeros_like(m_u8)
                cv2.drawContours(filled_u8, ext_cnts, -1, 1, thickness=cv2.FILLED)
                filled_mask = filled_u8 > 0
            else:
                filled_mask = m_u8 > 0

        orientations = (
            [
                cv2.ROTATE_90_CLOCKWISE,
                cv2.ROTATE_90_COUNTERCLOCKWISE,
                None,
                cv2.ROTATE_180,
            ]
            if bh > bw * 1.15
            else [
                None,
                cv2.ROTATE_180,
                cv2.ROTATE_90_CLOCKWISE,
                cv2.ROTATE_90_COUNTERCLOCKWISE,
            ]
        )
        best: tuple[float, str, RoomType, str, float, int | None, int | None] | None = None
        pad_px = 28

        def _word_inside_room_mask(poly: list[tuple[float, float]], rot_code: int | None, sw: int, sh: int, cw: int, ch: int, pad_x: int, pad_y: int) -> bool:
            if filled_mask is None or not poly:
                return True
            cx_p = sum(p[0] for p in poly) / len(poly)
            cy_p = sum(p[1] for p in poly) / len(poly)
            cx_c = (cx_p - pad_x) * (float(cw) / float(max(1, sw)))
            cy_c = (cy_p - pad_y) * (float(ch) / float(max(1, sh)))
            if rot_code is None:
                bx, by = cx_c, cy_c
            elif rot_code == cv2.ROTATE_90_CLOCKWISE:
                bx, by = cy_c, float(bh - 1) - cx_c
            elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
                bx, by = float(bw - 1) - cy_c, cx_c
            else:  # cv2.ROTATE_180
                bx, by = float(bw - 1) - cx_c, float(bh - 1) - cy_c
            mx = int(np.clip(round(bx + inset), 0, w_c - 1))
            my = int(np.clip(round(by + inset), 0, h_c - 1))
            y_lo, y_hi = max(0, my - 3), min(h_c, my + 4)
            x_lo, x_hi = max(0, mx - 3), min(w_c, mx + 4)
            return bool(filled_mask[my, mx]) or float(filled_mask[y_lo:y_hi, x_lo:x_hi].mean()) >= 0.4

        def _probe(use_clahe: bool, rot_list: list[int | None]) -> None:
            nonlocal best
            for rot_code in rot_list:
                cand = base if rot_code is None else cv2.rotate(base, rot_code)
                ch, cw = cand.shape[:2]
                scaled = self._bound_scale(cand, target_min_upscale=300, max_side_px=720)
                sh, sw = scaled.shape[:2]
                if use_clahe:
                    scaled = self._enhance_crop(scaled, scale=1.0)
                self.diagnostics["rotated_retries"] += 1
                padded = self._pad_to_safe_aspect(scaled, pad_px=pad_px, min_short_side=220)
                pad_y = max(pad_px, (220 - sh + 1) // 2)
                pad_x = max(pad_px, (220 - sw + 1) // 2)
                entries = self._run_paddle_raw(padded)
                kept = [
                    (txt.strip(), float(sc))
                    for poly, txt, sc in entries
                    if txt.strip() and float(sc) >= 0.35 and _word_inside_room_mask(poly, rot_code, sw, sh, cw, ch, pad_x, pad_y)
                ]
                candidates: list[tuple[str, float]] = list(kept)
                if len(kept) >= 2:
                    joined_txt = " ".join(t for t, _ in kept)
                    avg_sc = sum(s for _, s in kept) / len(kept)
                    candidates.append((joined_txt, avg_sc))
                for txt, sc in candidates:
                    matched = classify_room_token(txt, self.catalog)
                    if matched is None:
                        continue
                    rtype, label, f_score, tw, tl = matched
                    eff_conf = round(min(1.0, (float(sc) * 0.6 + (f_score / 100.0) * 0.4)), 3)
                    rank = f_score + eff_conf * 20.0
                    if best is None or rank > best[0]:
                        best = (rank, txt.strip(), rtype, label, eff_conf, tw, tl)
                if best is not None and best[0] >= 100.0:
                    return

        _probe(use_clahe=False, rot_list=orientations)
        if best is None:
            _probe(use_clahe=True, rot_list=orientations[:2])

        if best is None:
            return None
        return best[1], best[2], best[3], best[4], best[5], best[6]

    def scan_crop_for_plot_dim_and_side(
        self,
        crop_bgr: np.ndarray,
        prefer_vertical: bool = False,
        only_preferred_orientations: bool = False,
    ) -> tuple[str | None, str | None]:
        """Scan an exterior margin/cutout strip across 0/180 or 90/270 for WxL plot dims or FRONT."""
        if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 16:
            return None, None
        orientations = (
            [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]
            if (prefer_vertical and only_preferred_orientations)
            else (
                [None, cv2.ROTATE_180]
                if (not prefer_vertical and only_preferred_orientations)
                else (
                    [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, None, cv2.ROTATE_180]
                    if prefer_vertical
                    else [None, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]
                )
            )
        )
        found_dim: str | None = None
        found_side: str | None = None
        for rot_code in orientations:
            cand = crop_bgr if rot_code is None else cv2.rotate(crop_bgr, rot_code)
            scaled = self._bound_scale(cand, target_min_upscale=300, max_side_px=720)
            self.diagnostics["rotated_retries"] += 1
            entries = self._run_paddle_raw(
                self._pad_to_safe_aspect(scaled, pad_px=28, min_short_side=220)
            )
            if not entries:
                continue
            cand_texts: list[tuple[str, float]] = [
                (txt.strip(), float(sc)) for _poly, txt, sc in entries if txt.strip()
            ]
            if len(cand_texts) >= 2:
                joined_s = " ".join(t for t, sc in cand_texts if sc >= 0.45)
                tight_s = "".join(t for t, sc in cand_texts if sc >= 0.45)
                valid_scs = [sc for _, sc in cand_texts if sc >= 0.45]
                if joined_s and valid_scs:
                    avg_sc = sum(valid_scs) / len(valid_scs)
                    cand_texts.append((joined_s, avg_sc))
                    cand_texts.append((tight_s, avg_sc))
            for txt, sc in cand_texts:
                if found_dim is None and sc >= 0.50:
                    found_dim = parse_plot_dim_token(txt)
                if found_side is None and sc >= 0.65:
                    st = parse_side_token(txt)
                    if st == "FRONT":
                        found_side = "FRONT"
            if found_dim is not None and found_side is not None:
                break
        return found_dim, found_side

    def recognize_image(self, image_bgr: np.ndarray) -> list[OCRToken]:
        """Run PaddleOCR detection/recognition on bounded resolution + rotated-crop retries."""
        h_img, w_img = image_bgr.shape[:2]
        ocr_cap = max(320, int(self.sk_cfg.ocr_max_dim_px))
        longest = max(h_img, w_img)
        if longest > ocr_cap:
            scale = ocr_cap / float(longest)
            ocr_img = cv2.resize(
                image_bgr,
                (int(round(w_img * scale)), int(round(h_img * scale))),
                interpolation=cv2.INTER_AREA,
            )
            inv_scale = 1.0 / scale
            raw_boxes = [
                ([(pt[0] * inv_scale, pt[1] * inv_scale) for pt in poly], txt, sc)
                for poly, txt, sc in self._run_paddle_raw(ocr_img)
            ]
        else:
            raw_boxes = self._run_paddle_raw(image_bgr)

        tokens: list[OCRToken] = []
        conf_thresh = float(self.sk_cfg.paddle_confidence_threshold)

        for poly, paddle_text, paddle_conf in raw_boxes:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue

            best_text = paddle_text.strip()
            best_conf = float(paddle_conf)
            best_angle = 0
            best_domain = _domain_match_score(best_text, self.catalog)

            needs_retry = not best_text or best_domain < 82.0
            if needs_retry:
                for angle, crop in self._extract_retry_crops(image_bgr, poly):
                    self.diagnostics["rotated_retries"] += 1
                    retry_res = self._run_paddle_crop(crop)
                    if retry_res is None:
                        continue
                    r_text, r_conf = retry_res
                    r_domain = _domain_match_score(r_text, self.catalog)
                    if (r_domain > best_domain + 5.0) or (
                        abs(r_domain - best_domain) <= 5.0 and r_domain > 0 and r_conf > best_conf
                    ) or (not best_text and r_text):
                        best_text = r_text
                        best_conf = r_conf
                        best_angle = angle
                        best_domain = r_domain

            if not best_text:
                continue

            tokens.append(
                OCRToken(
                    polygon=poly,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=(x1 + x2) / 2.0,
                    cy=(y1 + y2) / 2.0,
                    raw_text=best_text,
                    confidence=round(best_conf, 3),
                    engine="paddle",
                    angle=best_angle,
                )
            )

        return tokens
