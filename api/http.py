intitla code


lnjknknkjnk
\

yugyijuiju0
"""
Bank Receipt Verification Engine v2.1 (Sri Lankan bank / wallet receipts)
========================================================================

Produces a *risk assessment* for an uploaded receipt image and manages
eMerchantLK duplicate detection, merchant verdicts, and Global Buyer Trust Scores.
Treat the OCR/forensic output as triage for merchant verification, not as proof
that funds settled in your bank account.

Install (Python 3.9+):
    pip install fastapi "uvicorn[standard]" python-multipart pillow imagehash \
        opencv-python-headless numpy python-dateutil paddlepaddle paddleocr

Run (the OCR model is loaded once per worker process):
    uvicorn main:app --workers 1

Environment variables (all optional):
    MAX_UPLOAD_BYTES, MAX_PIXELS, MAX_RECEIPT_AGE_DAYS, RECEIPT_DB_PATH,
    LOW_TRUST_THRESHOLD, PHASH_SCAN_LIMIT
"""
from __future__ import annotations
from PIL import ExifTags, Image, ImageChops, ImageOps
from paddleocr import PaddleOCR
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from dateutil import parser as date_parser
import numpy as np
import imagehash
import cv2

import hashlib
import io
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping, Iterable
from typing import Any, cast
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, cast

import cv2
import imagehash
import numpy as np
from dateutil.parser import parse as parse_dt
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR
from PIL import ExifTags, Image, ImageChops, ImageOps

os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

log = logging.getLogger("receipt-engine")
LK_TZ = timezone(timedelta(hours=5, minutes=30))  # Sri Lanka has no DST
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass(frozen=True)
class Config:
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
    max_pixels: int = int(os.getenv("MAX_PIXELS", 25_000_000))
    ocr_max_side: int = 1800          # larger images are downscaled for OCR
    ocr_min_side: int = 900           # smaller images are upscaled 2x for OCR
    ocr_low_conf: float = 0.70
    ela_quality: int = 90
    phash_max_distance: int = 4       # Hamming distance (of 64 bits) for "near duplicate"
    phash_scan_limit: int = int(os.getenv("PHASH_SCAN_LIMIT", 5000))
    min_bank_score: int = 3
    max_receipt_age_days: int = int(os.getenv("MAX_RECEIPT_AGE_DAYS", 30))
    low_trust_threshold: int = int(os.getenv("LOW_TRUST_THRESHOLD", 60))
    fraud_trust_penalty: int = 35
    approved_trust_bonus: int = 2
    db_path: str = os.getenv("RECEIPT_DB_PATH", "receipts.db")


CFG = Config()

@dataclass
class Signal:
    code: str
    weight: float   # 0 = informational; otherwise rough risk probability
    detail: str


def combine_risk(signals: list[Signal]) -> float:
    """Noisy-OR: independent signals compound while staying within 0-100."""
    p_ok = 1.0
    for s in signals:
        p_ok *= 1.0 - min(max(s.weight, 0.0), 0.99)
    return round((1.0 - p_ok) * 100, 1)


def risk_level(score: float) -> tuple[str, str]:
    if score < 20:
        return "low", "accept"
    if score < 50:
        return "medium", "manual_review"
    return "high", "escalate"

    @dataclass
class Signal:
    code: str
    weight: float
    detail: str
    source: str = "ocr"


def combine_risk(signals: list[Signal]) -> float:
    p_ok = 1.0
    for s in signals:
        w = min(max(float(s.weight), 0.0), 0.99)
        p_ok *= 1.0 - w
    return round((1.0 - p_ok) * 100, 1)


def risk_level(score: float) -> tuple[str, str]:
    if score < 20:
        return "low", "accept"
    if score < 50:
        return "medium", "manual_review"
    return "high", "escalate"


@dataclass
class Signal:
    code: str
    weight: float
    detail: str
    source: str = "ocr"

    def clamped_weight(self) -> float:
        return min(max(float(self.weight), 0.0), 0.99)


def combine_risk(signals: list[Signal]) -> float:
    if not signals:
        return 0.0
    p_ok = 1.0
    for s in signals:
        p_ok *= 1.0 - s.clamped_weight()
    return round((1.0 - p_ok) * 100, 1)


def risk_level(score: float) -> tuple[str, str]:
    if score < 20.0:
        return "low", "accept"
    if score < 50.0:
        return "medium", "manual_review"
    return "high", "escalate"

    def normalize_phone(phone: Optional[str]) -> Optional[str]:
    """Normalizes Sri Lankan phone numbers to +94XXXXXXXXX format."""
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 10 and digits.startswith("0"):
        return "+94" + digits[1:]
    if len(digits) == 9:
        return "+94" + digits
    if len(digits) == 11 and digits.startswith("94"):
        return "+" + digits
    return "+" + digits if len(digits) >= 9 else None

    def normalize_phone(phone: Optional[str]) -> Optional[str]:
    if not phone or not str(phone).strip():
        return None
    digits = re.sub(r"\D", "", str(phone))
    if len(digits) == 10 and digits.startswith("0"):
        return f"+94{digits[1:]}"
    if len(digits) == 9 and digits[0] in {"7", "1", "2", "3", "4", "5", "6", "8", "9"}:
        return f"+94{digits}"
    if len(digits) == 11 and digits.startswith("94"):
        return f"+{digits}"
    return f"+{digits}" if len(digits) >= 9 else None

    @dataclass
class OcrItem:
    text: str
    conf: float
    bbox: tuple[int, int, int, int]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def yc(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2


def _bbox(points) -> tuple[int, int, int, int]:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return int(x1), int(y1), int(x2), int(y2)

    @dataclass
class OcrItem:
    text: str
    conf: float
    bbox: tuple[int, int, int, int]

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def yc(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0


def _bbox(points) -> tuple[int, int, int, int]:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x1, y1 = np.floor(pts.min(axis=0)).astype(int)
    x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
    return int(x1), int(y1), int(x2), int(y2)

 @dataclass
class OcrItem:
    text: str
    conf: float
    bbox: tuple[int, int, int, int]

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def xc(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def yc(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0


def _bbox(points) -> tuple[int, int, int, int]:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return int(round(float(x1))), int(round(float(y1))), int(round(float(x2))), int(round(float(y2)))   
@dataclass
class Signal:
    code: str
    weight: float
    detail: str
    source: str = "ocr"

    def clamped_weight(self) -> float:
        return min(max(float(self.weight), 0.0), 0.99)


def combine_risk(signals: list[Signal]) -> float:
    if not signals:
        return 0.0
    p_ok = 1.0
    for s in signals:
        p_ok *= 1.0 - s.clamped_weight()
    return round((1.0 - p_ok) * 100, 1)


def risk_level(score: float) -> tuple[str, str]:
    if score < 20.0:
        return "low", "accept"
    if score < 50.0:
        return "medium", "manual_review"
    return "high", "escalate"


def normalize_phone(phone: Optional[str]) -> Optional[str]:
    if not phone:
        return None
    cleaned = re.sub(r"[^\d+]", "", str(phone))
    digits = re.sub(r"\D", "", cleaned)
    if not digits:
        return None
    if len(digits) == 10 and digits.startswith("0"):
        return "+94" + digits[1:]
    if len(digits) == 9:
        return "+94" + digits
    if len(digits) == 11 and digits.startswith("94"):
        return "+" + digits
    return ("+" + digits) if len(digits) >= 9 else None


@dataclass
class OcrItem:
    text: str
    conf: float
    bbox: tuple[int, int, int, int]

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def xc(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def yc(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0


def _bbox(points) -> tuple[int, int, int, int]:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return int(round(float(x1))), int(round(float(y1))), int(round(float(x2))), int(round(float(y2)))

    def parse_ocr_result(raw) -> list[OcrItem]:
    items: list[OcrItem] = []
    if not raw:
        return items
    page = raw[0] if isinstance(raw, (list, tuple)) else next(iter(raw), None)
    if page is None:
        return items

    if hasattr(page, "res") and isinstance(page.res, Mapping):
        page = page.res
    elif isinstance(page, Mapping) and isinstance(page.get("res"), Mapping):
        page = page["res"]

    if isinstance(page, Mapping):
        texts = page.get("rec_texts", [])
        scores = page.get("rec_scores", [])
        polys = page.get("rec_polys", page.get("dt_polys", []))
        for text, score, poly in zip(texts, scores, polys):
            items.append(OcrItem(str(text).strip(), float(score), _bbox(poly)))
    else:
        for line in page:
            (text, conf) = line[1]
            items.append(OcrItem(str(text).strip(), float(conf), _bbox(line[0])))
    return [i for i in items if i.text]   

    def _unwrap_ocr_page(raw):
    if not raw:
        return None
    page = raw[0] if isinstance(raw, (list, tuple)) else next(iter(raw), None)
    if page is None:
        return None
    if hasattr(page, "res") and isinstance(page.res, Mapping):
        return page.res
    if isinstance(page, Mapping) and isinstance(page.get("res"), Mapping):
        return page["res"]
    return page


def parse_ocr_result(raw) -> list[OcrItem]:
    page = _unwrap_ocr_page(raw)
    if page is None:
        return []
    items: list[OcrItem] = []
    if isinstance(page, Mapping):
        texts = page.get("rec_texts", [])
        scores = page.get("rec_scores", [])
        polys = page.get("rec_polys", page.get("dt_polys", []))
        for text, score, poly in zip(texts, scores, polys):
            items.append(OcrItem(str(text).strip(), float(score), _bbox(poly)))
    else:
        for line in page:
            (text, conf) = line[1]
            items.append(OcrItem(str(text).strip(), float(conf), _bbox(line[0])))
    return [i for i in items if i.text] 

    def parse_ocr_result(raw) -> list[OcrItem]:
    page = _unwrap_ocr_page(raw)
    if page is None:
        return []
    items: list[OcrItem] = []
    if isinstance(page, Mapping):
        texts = page.get("rec_texts", [])
        scores = page.get("rec_scores", [])
        polys = page.get("rec_polys", page.get("dt_polys", []))
        for text, score, poly in zip(texts, scores, polys):
            cleaned = str(text).strip()
            if cleaned:
                items.append(OcrItem(cleaned, float(score), _bbox(poly)))
        return items
    for line in page:
        text, conf = line[1]
        cleaned = str(text).strip()
        if cleaned:
            items.append(OcrItem(cleaned, float(conf), _bbox(line[0])))
    return items

    class OcrEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine, self._is_v3 = self._build()

    @staticmethod
    def _build():
        threads = min(4, os.cpu_count() or 2)
        attempts = (
            (
                True,
                dict(
                    lang="en",
                    enable_mkldnn=False,
                    cpu_threads=threads,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=True,
                    text_det_limit_type="max",
                    text_det_limit_side_len=CFG.ocr_max_side,
                ),
            ),
            (
                True,
                dict(
                    lang="en",
                    enable_mkldnn=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                ),
            ),
            (
                False,
                dict(
                    use_angle_cls=True,
                    lang="en",
                    show_log=False,
                    det_limit_type="max",
                    det_limit_side_len=CFG.ocr_max_side,
                    cpu_threads=threads,
                    enable_mkldnn=False,
                ),
            ),
            (False, dict(lang="en")),
        )
        last: Optional[Exception] = None
        for is_v3, kwargs in attempts:
            try:
                engine = PaddleOCR(**kwargs)
                return engine, (is_v3 or hasattr(engine, "predict"))
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError("Could not initialise PaddleOCR") from last

    def read(self, bgr: np.ndarray) -> list[OcrItem]:
        with self._lock:
            predict = getattr(self._engine, "predict", None)
            if callable(predict):
                result = predict(bgr)
                raw = list(cast(Iterable[Any], result))
            else:
                legacy_ocr = getattr(self._engine, "ocr")
                try:
                    raw = legacy_ocr(bgr, cls=True)
                except TypeError:
                    raw = legacy_ocr(bgr)
        return parse_ocr_result(raw)

        class OcrEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine, self._is_v3 = self._build()

    @staticmethod
    def _build_attempts(threads: int):
        return (
            (True, dict(lang="en", enable_mkldnn=False, cpu_threads=threads, use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True, text_det_limit_type="max", text_det_limit_side_len=CFG.ocr_max_side)),
            (True, dict(lang="en", enable_mkldnn=False, use_doc_orientation_classify=False, use_doc_unwarping=False)),
            (False, dict(use_angle_cls=True, lang="en", show_log=False, det_limit_type="max", det_limit_side_len=CFG.ocr_max_side, cpu_threads=threads, enable_mkldnn=False)),
            (False, dict(lang="en")),
        )

    @classmethod
    def _build(cls):
        threads = min(4, os.cpu_count() or 2)
        last: Optional[Exception] = None
        for is_v3, kwargs in cls._build_attempts(threads):
            try:
                engine = PaddleOCR(**kwargs)
                return engine, (is_v3 or hasattr(engine, "predict"))
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError("Could not initialise PaddleOCR") from last

    def read(self, bgr: np.ndarray) -> list[OcrItem]:
        with self._lock:
            predict = getattr(self._engine, "predict", None)
            if callable(predict):
                raw = list(cast(Iterable[Any], predict(bgr)))
            else:
                legacy_ocr = getattr(self._engine, "ocr")
                try:
                    raw = legacy_ocr(bgr, cls=True)
                except TypeError:
                    raw = legacy_ocr(bgr)
        return parse_ocr_result(raw)

        @dataclass
class Document:
    items: list[OcrItem]
    text: str
    spans: list[tuple[int, int, int]]

    @classmethod
    def build(cls, items: list[OcrItem]) -> "Document":
        if not items:
            return cls([], "", [])
        med_h = max(float(np.median([max(i.height, 1) for i in items])), 1.0)
        rows: list[list[OcrItem]] = []
        row_y = 0.0
        for it in sorted(items, key=lambda i: i.yc):
            if rows and abs(it.yc - row_y) <= 0.6 * med_h:
                rows[-1].append(it)
                row_y = float(np.mean([i.yc for i in rows[-1]]))
            else:
                rows.append([it])
                row_y = it.yc

        parts: list[str] = []
        spans: list[tuple[int, int, int]] = []
        ordered: list[OcrItem] = []
        pos = 0
        for row in rows:
            for it in sorted(row, key=lambda i: i.bbox[0]):
                spans.append((pos, pos + len(it.text), len(ordered)))
                ordered.append(it)
                parts.append(it.text)
                pos += len(it.text)
                parts.append(" ")
                pos += 1
            parts[-1] = "\n"
        return cls(ordered, "".join(parts), spans)

        @dataclass
class Document:
    items: list[OcrItem]
    text: str
    spans: list[tuple[int, int, int]]

    @classmethod
    def build(cls, items: list[OcrItem]) -> "Document":
        if not items:
            return cls([], "", [])
        med_h = max(float(np.median([max(i.height, 1) for i in items])), 1.0)
        rows: list[list[OcrItem]] = []
        row_y = 0.0
        for it in sorted(items, key=lambda i: i.yc):
            if rows and abs(it.yc - row_y) <= 0.6 * med_h:
                rows[-1].append(it)
                row_y = float(np.mean([i.yc for i in rows[-1]]))
            else:
                rows.append([it])
                row_y = it.yc

        parts: list[str] = []
        spans: list[tuple[int, int, int]] = []
        ordered: list[OcrItem] = []
        pos = 0
        for row in rows:
            for it in sorted(row, key=lambda i: i.bbox[0]):
                spans.append((pos, pos + len(it.text), len(ordered)))
                ordered.append(it)
                parts.append(it.text)
                pos += len(it.text)
                parts.append(" ")
                pos += 1
            parts[-1] = "\n"
        return cls(ordered, "".join(parts), spans)

    def items_in(self, start: int, end: int) -> list[OcrItem]:
        return [self.items[i] for s, e, i in self.spans if s < end and e > start]
@dataclass
class Document:
    items: list[OcrItem]
    text: str
    spans: list[tuple[int, int, int]]

    @classmethod
    def build(cls, items: list[OcrItem]) -> "Document":
        if not items:
            return cls([], "", [])
        med_h = max(float(np.median([max(i.height, 1) for i in items])), 1.0)
        rows: list[list[OcrItem]] = []
        row_y = 0.0
        for it in sorted(items, key=lambda i: i.yc):
            if rows and abs(it.yc - row_y) <= 0.6 * med_h:
                rows[-1].append(it)
                row_y = float(np.mean([i.yc for i in rows[-1]]))
            else:
                rows.append([it])
                row_y = it.yc

        parts: list[str] = []
        spans: list[tuple[int, int, int]] = []
        ordered: list[OcrItem] = []
        pos = 0
        for row in rows:
            for it in sorted(row, key=lambda i: i.bbox[0]):
                spans.append((pos, pos + len(it.text), len(ordered)))
                ordered.append(it)
                parts.append(it.text)
                pos += len(it.text)
                parts.append(" ")
                pos += 1
            parts[-1] = "\n"
        return cls(ordered, "".join(parts), spans)

    def items_in(self, start: int, end: int) -> list[OcrItem]:
        return [self.items[i] for s, e, i in self.spans if s < end and e > start]

    def line_context(self, start: int, end: int) -> str:
        ls = self.text.rfind("\n", 0, start) + 1
        le = self.text.find("\n", end)
        le = len(self.text) if le == -1 else le
        own = f"{self.text[ls:start]} {self.text[end:le]}"
        letters = re.sub(r"[^A-Za-z]", "", re.sub(r"\b(?:LKR|RS)\b\.?", "", own, flags=re.I))
        if len(letters) < 3 and ls > 0:
            ps = self.text.rfind("\n", 0, ls - 1) + 1
            own = f"{self.text[ps:ls - 1]} {own}"
        return own.upper() 

@dataclass
class Field:
    value: Any
    raw: str
    items: list[OcrItem]

    @property
    def confidence(self) -> float:
        return round(min((i.conf for i in self.items), default=0.0), 3)

    def public(self) -> dict:
        v = self.value
        if isinstance(v, Decimal):
            v = f"{v:.2f}"
        elif isinstance(v, datetime):
            v = v.isoformat(timespec="minutes")
        return {"value": v, "raw": self.raw, "confidence": self.confidence}

@dataclass
class Field:
    value: Any
    raw: str
    items: list[OcrItem]

    @property
    def confidence(self) -> float:
        if not self.items:
            return 0.0
        return round(min(float(i.conf) for i in self.items), 3)

    def public(self) -> dict:
        v = self.value
        if isinstance(v, Decimal):
            v = f"{v:.2f}"
        elif isinstance(v, datetime):
            v = v.isoformat(timespec="minutes")
        return {"value": v, "raw": self.raw, "confidence": self.confidence, "box_count": len(self.items)}

