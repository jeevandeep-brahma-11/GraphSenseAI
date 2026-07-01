"""Stage 5 — Validation.

Inspects the artifacts produced by detection, OCR, and reconstruction to
flag charts that are unlikely to have been parsed correctly. The goal is
*correctness signaling*, not blocking — the report is returned alongside
the data so downstream systems can decide what to do.
"""

from __future__ import annotations

from typing import Sequence

from ..utils.schemas import (
    DataPoint,
    Detection,
    GraphType,
    OcrToken,
    ValidationReport,
)


def validate(
    graph_type: GraphType,
    detections: Sequence[Detection],
    ocr_tokens: Sequence[OcrToken],
    data: Sequence[DataPoint],
) -> ValidationReport:
    issues: list[str] = []

    classes = {d.class_name for d in detections}

    if "x_axis" not in classes:
        issues.append("x_axis not detected")
    if "y_axis" not in classes:
        issues.append("y_axis not detected")
    if not any(d.class_name == "tick_label" for d in detections):
        issues.append("no tick labels detected")
    if not ocr_tokens:
        issues.append("OCR returned no tokens")

    expected_marks = {
        "bar_chart": "bar",
        "line_chart": "line",
        "scatter_plot": "point",
        "pie_chart": "pie_slice",
    }.get(graph_type)
    if expected_marks and expected_marks not in classes:
        issues.append(f"no {expected_marks} elements detected for {graph_type}")

    if not data:
        issues.append("no data points reconstructed")

    return ValidationReport(is_valid_graph=not issues, issues=issues)
