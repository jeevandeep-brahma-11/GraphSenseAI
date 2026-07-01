"""Stage 2 — Object detection (YOLOv8).

Detects the structural components of a chart: title, axes, tick labels,
legend, and graph-type-specific marks (bar / line / point / pie_slice).

Until the YOLO weights are trained, the mock returns a hand-crafted layout
matching `data/sample_bar_chart.png` so the rest of the pipeline can run
end-to-end and tests stay deterministic.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ..config import PipelineConfig
from ..utils.image import image_size
from ..utils.schemas import BBox, Detection


class GraphDetector:
    """YOLOv8 wrapper with a mock fallback."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig.from_env()
        self._model = None
        if not self.config.use_mock_detector:
            self._model = self._load_model(self.config.detector_weights)

    @staticmethod
    def _load_model(weights_path: str):
        """Load YOLOv8. Imported lazily so ultralytics is optional at install time."""
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. `pip install ultralytics` or set "
                "GS_MOCK_DETECTOR=1 to use the mock detector."
            ) from exc
        return YOLO(weights_path)

    def detect(self, image: np.ndarray) -> List[Detection]:
        if self.config.use_mock_detector or self._model is None:
            return self._mock_detect(image)
        return self._real_detect(image)

    def _real_detect(self, image: np.ndarray) -> List[Detection]:
        """Run YOLO and map raw outputs into the project's Detection schema."""
        results = self._model(image, verbose=False)  # type: ignore[operator]
        detections: List[Detection] = []
        # Ultralytics returns a list (one entry per image). We pass a single image.
        result = results[0]
        names = result.names  # id → class name (must match DetectionClass vocab)
        for box in result.boxes:
            cls_id = int(box.cls.item())
            class_name = names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf.item())
            detections.append(
                Detection.model_validate(
                    {
                        "class": class_name,
                        "bbox": BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        "confidence": conf,
                    }
                )
            )
        return detections

    @staticmethod
    def _mock_detect(image: np.ndarray) -> List[Detection]:
        """Synthesize a plausible bar-chart layout based on image dimensions.

        The geometry is consistent with how `data/sample_bar_chart.png` is drawn,
        so the OCR mock and reconstruction logic line up. Layout assumptions:

            - plot area occupies the central ~70% of the canvas
            - 5 horizontal grid ticks on the y-axis (0, 5, 10, 15, 20)
            - 4 bars (Jan, Feb, Mar, Apr)
        """
        w, h = image_size(image)

        # Plot bounding box (everything inside the axes).
        plot_x1, plot_x2 = int(0.12 * w), int(0.95 * w)
        plot_y1, plot_y2 = int(0.15 * h), int(0.85 * h)

        # Axes.
        y_axis = Detection.model_validate(
            {
                "class": "y_axis",
                "bbox": BBox(x1=plot_x1 - 2, y1=plot_y1, x2=plot_x1 + 2, y2=plot_y2),
                "confidence": 0.92,
            }
        )
        x_axis = Detection.model_validate(
            {
                "class": "x_axis",
                "bbox": BBox(x1=plot_x1, y1=plot_y2 - 2, x2=plot_x2, y2=plot_y2 + 2),
                "confidence": 0.92,
            }
        )

        # Title across the top.
        title = Detection.model_validate(
            {
                "class": "title",
                "bbox": BBox(x1=int(0.30 * w), y1=int(0.03 * h), x2=int(0.70 * w), y2=int(0.10 * h)),
                "confidence": 0.90,
            }
        )

        # Y-axis tick labels — 5 of them, evenly spaced. The mock OCR will
        # later attach numeric text to each by matching bbox identity.
        tick_labels: List[Detection] = []
        for i in range(5):
            cy = plot_y2 - i * (plot_y2 - plot_y1) / 4
            tick_labels.append(
                Detection.model_validate(
                    {
                        "class": "tick_label",
                        "bbox": BBox(
                            x1=plot_x1 - int(0.08 * w),
                            y1=cy - 10,
                            x2=plot_x1 - 4,
                            y2=cy + 10,
                        ),
                        "confidence": 0.88,
                    }
                )
            )

        # X-axis tick labels — 4 categorical labels, one per bar.
        bar_count = 4
        bar_slot = (plot_x2 - plot_x1) / bar_count
        for i in range(bar_count):
            cx = plot_x1 + (i + 0.5) * bar_slot
            tick_labels.append(
                Detection.model_validate(
                    {
                        "class": "tick_label",
                        "bbox": BBox(x1=cx - 25, y1=plot_y2 + 6, x2=cx + 25, y2=plot_y2 + 26),
                        "confidence": 0.87,
                    }
                )
            )

        # Bars — heights chosen to map to integers under the mock y-scale (0–20).
        # With 5 ticks at {0,5,10,15,20}, target values are {12, 18, 9, 15}.
        bar_targets = [12.0, 18.0, 9.0, 15.0]
        y_min, y_max = 0.0, 20.0
        bars: List[Detection] = []
        for i, target in enumerate(bar_targets):
            cx = plot_x1 + (i + 0.5) * bar_slot
            bar_w = bar_slot * 0.55
            top_pixel = plot_y2 - (target - y_min) / (y_max - y_min) * (plot_y2 - plot_y1)
            bars.append(
                Detection.model_validate(
                    {
                        "class": "bar",
                        "bbox": BBox(x1=cx - bar_w / 2, y1=top_pixel, x2=cx + bar_w / 2, y2=plot_y2),
                        "confidence": 0.93,
                    }
                )
            )

        return [title, y_axis, x_axis, *tick_labels, *bars]
