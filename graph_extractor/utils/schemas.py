"""Pydantic schemas shared across pipeline stages and the API layer.

Stage outputs are typed so a swap from mock to real inference cannot silently
change the shape downstream stages depend on.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

GraphType = Literal["bar_chart", "line_chart", "pie_chart", "scatter_plot", "unknown"]

# Detection class vocabulary. Keep stable: pipeline stages key off these strings.
DetectionClass = Literal[
    "title",
    "x_axis",
    "y_axis",
    "tick_label",
    "legend",
    "bar",
    "line",
    "point",
    "pie_slice",
]


class BBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates: (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


class Detection(BaseModel):
    """One YOLO detection."""

    class_name: DetectionClass = Field(..., alias="class")
    bbox: BBox
    confidence: float = 1.0

    model_config = {"populate_by_name": True}


class OcrToken(BaseModel):
    """One OCR result. `bbox` is the token's bounding box in image space."""

    text: str
    bbox: BBox
    confidence: float = 1.0


class DataPoint(BaseModel):
    """A reconstructed (x, y) pair. `x` is categorical (bar/line) or numeric (scatter)."""

    x: object
    y: float


class ValidationReport(BaseModel):
    is_valid_graph: bool
    issues: List[str] = Field(default_factory=list)


class GraphExtraction(BaseModel):
    """Final pipeline output."""

    graph_type: GraphType
    title: Optional[str] = None
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    data: List[DataPoint] = Field(default_factory=list)
    confidence_score: float = 0.0
    validation: ValidationReport
