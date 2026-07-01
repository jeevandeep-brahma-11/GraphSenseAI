"""End-to-end orchestrator.

Wires the five stages together and produces a single `GraphExtraction`.
Stage objects are constructed once per `GraphExtractor` instance so
expensive model loads (when running real inference) happen at startup,
not per request.
"""

from __future__ import annotations

from typing import List

from ..config import PipelineConfig
from ..utils.image import ImageLike, load_image
from ..utils.schemas import DataPoint, GraphExtraction, OcrToken
from .classify import GraphClassifier
from .detect import GraphDetector
from .ocr import OcrEngine
from .reconstruct import reconstruct
from .validate import validate


class GraphExtractor:
    """Top-level pipeline. One instance per process is enough."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig.from_env()
        self.classifier = GraphClassifier(self.config)
        self.detector = GraphDetector(self.config)
        self.ocr = OcrEngine(self.config)

    def extract(self, image_source: ImageLike) -> GraphExtraction:
        image = load_image(image_source)

        # 1. Graph type
        cls = self.classifier.predict(image)
        graph_type, type_conf = cls.graph_type, cls.confidence

        # 2. Detection
        detections = self.detector.detect(image)

        # 3. OCR (only on text-bearing detections)
        tokens = self.ocr.read(image, detections)

        # 4. Reconstruction
        data: List[DataPoint]
        try:
            data, axis_meta = reconstruct(graph_type, detections, tokens)
        except NotImplementedError:
            data, axis_meta = [], {"title": None, "x_axis": None, "y_axis": None}

        # 5. Validation
        report = validate(graph_type, detections, tokens, data)

        confidence = _aggregate_confidence(type_conf, detections, tokens)

        return GraphExtraction(
            graph_type=graph_type,
            title=axis_meta.get("title"),
            x_axis=axis_meta.get("x_axis"),
            y_axis=axis_meta.get("y_axis"),
            data=data,
            confidence_score=round(confidence, 4),
            validation=report,
        )


def _aggregate_confidence(
    type_conf: float,
    detections,
    tokens: List[OcrToken],
) -> float:
    """Coarse blended score: classifier × mean detection × mean OCR.

    Multiplicative composition so a weak signal in any stage drags the
    overall confidence down — desirable for downstream gating.
    """
    det_conf = (
        sum(d.confidence for d in detections) / len(detections) if detections else 0.0
    )
    ocr_conf = sum(t.confidence for t in tokens) / len(tokens) if tokens else 0.0
    # If OCR produced nothing, don't zero out the whole score — fall back to det conf.
    blended = type_conf * det_conf * (ocr_conf if ocr_conf > 0 else 1.0)
    return blended
