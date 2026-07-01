"""Runtime configuration for the extraction pipeline.

Each stage (classifier, detector, OCR) can be flipped between a real model
and a deterministic mock. This keeps the pipeline runnable end-to-end before
weights or PaddleOCR are installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class PipelineConfig:
    """Toggles + paths consumed by the pipeline stages."""

    # Toggle each stage between real model and mock. Defaults to mock so the
    # repo runs out-of-the-box; production sets these to False.
    use_mock_classifier: bool = True
    use_mock_detector: bool = True
    use_mock_ocr: bool = True

    # Model artifact paths. Loaded only when the corresponding mock flag is False.
    detector_weights: str = "models/yolov8_graph.pt"
    classifier_weights: str = "models/graph_type_classifier.pt"

    # OCR language hint (PaddleOCR).
    ocr_language: str = "en"

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        return cls(
            use_mock_classifier=_env_bool("GS_MOCK_CLASSIFIER", True),
            use_mock_detector=_env_bool("GS_MOCK_DETECTOR", True),
            use_mock_ocr=_env_bool("GS_MOCK_OCR", True),
            detector_weights=os.getenv("GS_DETECTOR_WEIGHTS", "models/yolov8_graph.pt"),
            classifier_weights=os.getenv("GS_CLASSIFIER_WEIGHTS", "models/graph_type_classifier.pt"),
            ocr_language=os.getenv("GS_OCR_LANG", "en"),
        )
