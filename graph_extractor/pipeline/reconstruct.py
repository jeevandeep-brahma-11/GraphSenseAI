"""Stage 4 — Reconstruct numeric data from detections + OCR.

Currently implemented for `bar_chart`. Other graph types raise NotImplemented
so the pipeline fails loudly rather than returning silently-wrong data.

Bar-chart algorithm:
    1. Identify the y-axis numeric scale from tick labels that lie left of the
       plot area (i.e. on the y-axis side).
    2. Fit a linear pixel→value map across the topmost and bottommost numeric
       ticks. We intentionally use the extremes rather than fitting all ticks,
       because OCR errors on a single intermediate tick shouldn't shift the scale.
    3. For each detected bar, compute its value as
            value = pixel_to_value(bar.top_y) - pixel_to_value(bar.bottom_y)
       which is robust to non-zero-baselined charts.
    4. Match each bar to its x-axis category by horizontal proximity.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..utils.schemas import (
    BBox,
    DataPoint,
    Detection,
    GraphType,
    OcrToken,
)


def reconstruct(
    graph_type: GraphType,
    detections: Sequence[Detection],
    ocr_tokens: Sequence[OcrToken],
) -> Tuple[List[DataPoint], Dict[str, Optional[str]]]:
    """Dispatch on graph type. Returns (data_points, axis_metadata)."""
    if graph_type == "bar_chart":
        return _reconstruct_bar(detections, ocr_tokens)
    raise NotImplementedError(f"Reconstruction for {graph_type} is not implemented yet")


def _reconstruct_bar(
    detections: Sequence[Detection],
    ocr_tokens: Sequence[OcrToken],
) -> Tuple[List[DataPoint], Dict[str, Optional[str]]]:
    bars = [d for d in detections if d.class_name == "bar"]
    y_axis = _first(detections, "y_axis")
    x_axis = _first(detections, "x_axis")
    title = _first(detections, "title")

    if not bars or y_axis is None:
        return [], _axis_metadata(title, ocr_tokens, x_ticks_text=[])

    token_by_bbox = {_bbox_key(t.bbox): t for t in ocr_tokens}

    # Partition tick labels into y (numeric) and x (categorical).
    tick_dets = [d for d in detections if d.class_name == "tick_label"]
    y_ticks_with_value: List[Tuple[Detection, float]] = []
    x_ticks_with_text: List[Tuple[Detection, str]] = []
    for det in tick_dets:
        token = token_by_bbox.get(_bbox_key(det.bbox))
        if token is None:
            continue
        # A tick is a y-tick if its bbox lies left of the y-axis line.
        if det.bbox.center[0] < y_axis.bbox.center[0]:
            value = _try_parse_number(token.text)
            if value is not None:
                y_ticks_with_value.append((det, value))
        else:
            x_ticks_with_text.append((det, token.text))

    pixel_to_value = _build_y_scale(y_ticks_with_value)
    if pixel_to_value is None:
        return [], _axis_metadata(title, ocr_tokens, x_ticks_text=[t for _, t in x_ticks_with_text])

    # Sort bars left-to-right so output order matches reading order.
    bars_sorted = sorted(bars, key=lambda d: d.bbox.center[0])

    data: List[DataPoint] = []
    for bar in bars_sorted:
        top_value = pixel_to_value(bar.bbox.y1)
        bottom_value = pixel_to_value(bar.bbox.y2)
        value = round(top_value - bottom_value, 4)
        x_label = _nearest_x_label(bar.bbox, x_ticks_with_text)
        data.append(DataPoint(x=x_label if x_label is not None else len(data), y=value))

    return data, _axis_metadata(title, ocr_tokens, x_ticks_text=[t for _, t in x_ticks_with_text])


# ---- helpers -------------------------------------------------------------

def _first(detections: Sequence[Detection], class_name: str) -> Optional[Detection]:
    for d in detections:
        if d.class_name == class_name:
            return d
    return None


def _bbox_key(b: BBox) -> Tuple[float, float, float, float]:
    return (round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2))


def _try_parse_number(text: str) -> Optional[float]:
    cleaned = text.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _build_y_scale(ticks: Sequence[Tuple[Detection, float]]):
    """Return a callable mapping pixel-y → data value, or None if underdetermined."""
    if len(ticks) < 2:
        return None
    # Anchor on extreme ticks (max value at top of plot, min value at bottom).
    top = max(ticks, key=lambda t: t[1])
    bottom = min(ticks, key=lambda t: t[1])
    top_pixel = top[0].bbox.center[1]
    bottom_pixel = bottom[0].bbox.center[1]
    if abs(bottom_pixel - top_pixel) < 1e-3:
        return None
    top_value, bottom_value = top[1], bottom[1]

    def pixel_to_value(py: float) -> float:
        # Linear interpolation in image-y (which grows downward).
        ratio = (py - top_pixel) / (bottom_pixel - top_pixel)
        return top_value + ratio * (bottom_value - top_value)

    return pixel_to_value


def _nearest_x_label(
    bar_bbox: BBox,
    x_ticks: Sequence[Tuple[Detection, str]],
) -> Optional[str]:
    if not x_ticks:
        return None
    bar_cx = bar_bbox.center[0]
    nearest = min(x_ticks, key=lambda t: abs(t[0].bbox.center[0] - bar_cx))
    return nearest[1]


def _axis_metadata(
    title_det: Optional[Detection],
    ocr_tokens: Sequence[OcrToken],
    x_ticks_text: Sequence[str],
) -> Dict[str, Optional[str]]:
    """Best-effort extraction of title and axis names.

    Axis-name OCR (e.g. "Months", "Revenue") would come from dedicated
    axis-title detections in a richer model. For now we surface the title
    text and leave axis names unset unless the caller injects them.
    """
    title_text: Optional[str] = None
    if title_det is not None:
        for tok in ocr_tokens:
            if _bbox_key(tok.bbox) == _bbox_key(title_det.bbox):
                title_text = tok.text
                break
    return {"title": title_text, "x_axis": None, "y_axis": None}
