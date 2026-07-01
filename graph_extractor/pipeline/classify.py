"""Stage 1 — Graph type classification.

Real implementation plan:
    A small CNN (EfficientNet-B0) or zero-shot CLIP head over the four
    supported classes: bar_chart, line_chart, pie_chart, scatter_plot.

This module exposes a stable interface (`GraphClassifier.predict`) so the
mock can be swapped for the trained model without changing callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..config import PipelineConfig
from ..utils.schemas import GraphType


@dataclass
class ClassificationResult:
    graph_type: GraphType
    confidence: float


class GraphClassifier:
    """Wraps the graph-type model. Falls back to a deterministic mock."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig.from_env()
        self._model = None
        if not self.config.use_mock_classifier:
            self._model = self._load_model(self.config.classifier_weights)

    @staticmethod
    def _load_model(weights_path: str):
        """Load a trained classifier. Implement when weights are available."""
        # Placeholder — wire EfficientNet/CLIP here once trained.
        # e.g. torch.load(weights_path, map_location="cpu")
        raise NotImplementedError(
            "Real classifier not wired yet. Set GS_MOCK_CLASSIFIER=1 or implement "
            "GraphClassifier._load_model."
        )

    def predict(self, image: np.ndarray) -> ClassificationResult:
        if self.config.use_mock_classifier or self._model is None:
            return self._mock_predict(image)
        return self._real_predict(image)

    def _real_predict(self, image: np.ndarray) -> ClassificationResult:
        # Stub kept for shape clarity. Real impl would resize → normalize →
        # forward pass → argmax over the 4 classes → softmax confidence.
        raise NotImplementedError

    @staticmethod
    def _mock_predict(image: np.ndarray) -> ClassificationResult:
        """Deterministic mock — assumes bar_chart so the bar pipeline can run end-to-end."""
        return ClassificationResult(graph_type="bar_chart", confidence=0.95)


def classify(image: np.ndarray, config: PipelineConfig | None = None) -> Tuple[GraphType, float]:
    """Functional convenience wrapper used by the orchestrator."""
    result = GraphClassifier(config).predict(image)
    return result.graph_type, result.confidence
