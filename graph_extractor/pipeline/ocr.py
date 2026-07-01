"""Stage 3 — OCR over text-bearing detections.

We don't OCR the entire image — only the regions classified as `title`,
`tick_label`, or `legend`. This is significantly faster and avoids picking
up stray text from gridlines or watermarks.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from ..config import PipelineConfig
from ..utils.schemas import BBox, Detection, OcrToken

_TEXT_CLASSES = {"title", "tick_label", "legend"}


class OcrEngine:
    """PaddleOCR wrapper with a deterministic mock fallback."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig.from_env()
        self._engine = None
        if not self.config.use_mock_ocr:
            self._engine = self._load_engine(self.config.ocr_language)

    @staticmethod
    def _load_engine(language: str):
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "paddleocr is not installed. `pip install paddleocr paddlepaddle` "
                "or set GS_MOCK_OCR=1."
            ) from exc
        # use_angle_cls handles rotated tick labels (common on x-axes).
        return PaddleOCR(use_angle_cls=True, lang=language, show_log=False)

    def read(self, image: np.ndarray, detections: Sequence[Detection]) -> List[OcrToken]:
        """Run OCR on each text-bearing detection and return one token per box.

        Returned tokens preserve the source bbox so downstream stages can match
        OCR text back to the detection that produced it (e.g. tick → tick value).
        """
        text_boxes = [d for d in detections if d.class_name in _TEXT_CLASSES]
        if not text_boxes:
            return []

        if self.config.use_mock_ocr or self._engine is None:
            # Mock needs the full detection set to partition ticks against the y-axis.
            return _mock_read(image, text_boxes, detections)
        return self._real_read(image, text_boxes)

    def _real_read(self, image: np.ndarray, detections: Sequence[Detection]) -> List[OcrToken]:
        tokens: List[OcrToken] = []
        for det in detections:
            crop = _crop(image, det.bbox)
            if crop.size == 0:
                continue
            result = self._engine.ocr(crop, cls=True)  # type: ignore[union-attr]
            text, conf = _flatten_paddle_result(result)
            if text:
                tokens.append(OcrToken(text=text, bbox=det.bbox, confidence=conf))
        return tokens


def _crop(image: np.ndarray, bbox: BBox) -> np.ndarray:
    h, w = image.shape[:2]
    x1 = max(0, int(bbox.x1))
    y1 = max(0, int(bbox.y1))
    x2 = min(w, int(bbox.x2))
    y2 = min(h, int(bbox.y2))
    return image[y1:y2, x1:x2]


def _flatten_paddle_result(result) -> tuple[str, float]:
    """PaddleOCR returns nested lists; we collapse to a single string + mean conf."""
    if not result or not result[0]:
        return "", 0.0
    texts: List[str] = []
    confs: List[float] = []
    for line in result[0]:
        # line == [bbox_polygon, (text, confidence)]
        text_block = line[1]
        texts.append(text_block[0])
        confs.append(float(text_block[1]))
    if not texts:
        return "", 0.0
    return " ".join(texts).strip(), float(sum(confs) / len(confs))


# ---- Mock OCR ------------------------------------------------------------

def _mock_read(
    image: np.ndarray,
    text_detections: Sequence[Detection],
    all_detections: Sequence[Detection],
) -> List[OcrToken]:
    """Generate plausible OCR results aligned with the mock detector layout.

    The y-axis tick labels are sorted top-to-bottom and assigned values
    {20, 15, 10, 5, 0}. The x-axis tick labels are sorted left-to-right and
    assigned {Jan, Feb, Mar, Apr}. Title is fixed.
    """
    tokens: List[OcrToken] = []

    titles = [d for d in text_detections if d.class_name == "title"]
    ticks = [d for d in text_detections if d.class_name == "tick_label"]

    # Title
    for t in titles:
        tokens.append(OcrToken(text="Sales Report", bbox=t.bbox, confidence=0.97))

    if not ticks:
        return tokens

    # Partition ticks using the actual y_axis detection. A tick is a y-tick
    # iff its center sits left of the y-axis line; everything else is an x-tick.
    y_axis = next((d for d in all_detections if d.class_name == "y_axis"), None)
    if y_axis is not None:
        split_x = y_axis.bbox.center[0]
    else:
        split_x = sum(t.bbox.center[0] for t in ticks) / len(ticks)
    y_ticks = sorted([t for t in ticks if t.bbox.center[0] < split_x], key=lambda d: d.bbox.center[1])
    x_ticks = sorted([t for t in ticks if t.bbox.center[0] >= split_x], key=lambda d: d.bbox.center[0])

    # Y-axis: top→bottom = max→min. Default to a 0..20 scale matching the detector mock.
    y_values = ["20", "15", "10", "5", "0"]
    for det, value in zip(y_ticks, y_values):
        tokens.append(OcrToken(text=value, bbox=det.bbox, confidence=0.94))

    x_values = ["Jan", "Feb", "Mar", "Apr"]
    for det, value in zip(x_ticks, x_values):
        tokens.append(OcrToken(text=value, bbox=det.bbox, confidence=0.93))

    return tokens
