"""PaddleOCR-based sketch text detection, rotated-crop retry, and room-alias parsing."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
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
    r"^\s*([0-9OoIlSs]{1,3}(?:\s*['′])?(?:\s*-\s*[0-9OoIl]{1,2}\s*[\"″]?)?)\s*[xX×*]\s*([0-9OoIlSs]{1,3}(?:\s*['′])?(?:\s*-\s*[0-9OoIl]{1,2}\s*[\"″]?)?)\s*$"
)
_DIGIT_TRANSLATE = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "s": "5", "′": "'", "″": '"'})


def parse_plot_dim_token(text: str) -> str | None:
    """Parse an OCR token representing plot dimensions like '30x50' or '30X5O'."""
    cleaned = re.sub(r"\s+", " ", text.strip())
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
    # Reject implausible OCR artifacts like "0x50", "OxO", or "1x2" (< 5 ft)
    if pw < 120 or pl < 120:
        return None
    return candidate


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

        if fuzz.WRatio(norm, "FRONT") >= 80:
            return "FRONT"
        if fuzz.WRatio(norm, "REAR") >= 82:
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


class SketchOCR:
    """Lightweight PaddleOCR pipeline with upright rotated-crop retry for vertical labels."""

    def __init__(self, catalog: RoomCatalog | None = None) -> None:
        self.catalog = catalog or RoomCatalog.from_file()
        self.sk_cfg = self.catalog.sketch_config
        self._paddle: Any = None
        self._paddle_mode: str = "unknown"
        self.diagnostics: dict[str, Any] = {
            "ocr_engine": "paddle",
            "paddle_calls": 0,
            "rotated_retries": 0,
            "warnings": [],
        }

    def _ensure_paddle(self) -> Any:
        if self._paddle is not None:
            return self._paddle
        from paddleocr import PaddleOCR

        # Support both PaddleOCR 3.x (use_textline_orientation, enable_mkldnn=False) and 2.x
        try:
            self._paddle = PaddleOCR(
                lang=self.sk_cfg.paddle_lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                enable_mkldnn=False,
            )
            self._paddle_mode = "v3" if hasattr(self._paddle, "predict") else "v2"
        except TypeError:
            self._paddle = PaddleOCR(
                lang=self.sk_cfg.paddle_lang,
                use_angle_cls=True,
                enable_mkldnn=False,
            )
            self._paddle_mode = "v2"
        return self._paddle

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
        # Add generous white margin so PaddleOCR detector reliably frames single-word crops
        padded = cv2.copyMakeBorder(crop_bgr, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        entries = self._run_paddle_raw(padded)
        if not entries:
            return None
        best_txt = " ".join(txt.strip() for _, txt, _ in entries if txt.strip())
        best_conf = float(sum(sc for _, _, sc in entries) / len(entries))
        return best_txt, best_conf

    @staticmethod
    def _enhance_crop(crop: np.ndarray) -> np.ndarray:
        """Upscale 2x and boost ink contrast via CLAHE for faint handwritten strokes."""
        upscaled = cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _extract_retry_crops(
        image_bgr: np.ndarray,
        poly: list[tuple[float, float]],
    ) -> list[tuple[int, np.ndarray]]:
        """Extract upright rotated crops for vertical boxes and contrast-boosted crops for faint text."""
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

        bw = max(1.0, max(xs) - min(xs))
        bh = max(1.0, max(ys) - min(ys))
        if bh > bw * 1.35:
            return [
                (90, cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)),
                (270, cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)),
            ]
        return [(0, SketchOCR._enhance_crop(crop))]

    def recognize_image(self, image_bgr: np.ndarray) -> list[OCRToken]:
        """Run PaddleOCR detection/recognition with rotated-crop retry on vertical labels."""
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

            if not best_text or best_conf < conf_thresh or best_domain < 85.0:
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
