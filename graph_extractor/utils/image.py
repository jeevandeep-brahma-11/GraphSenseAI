"""Image I/O helpers. Centralized so stages don't each reinvent loading/decoding."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - opencv is in requirements
    cv2 = None  # type: ignore


ImageLike = Union[str, Path, bytes, np.ndarray]


def load_image(source: ImageLike) -> np.ndarray:
    """Load an image into a BGR numpy array.

    Accepts a filesystem path, raw bytes (e.g. an uploaded file), or a numpy
    array (returned as-is, allowing callers to pre-process before invoking
    the pipeline).
    """
    if isinstance(source, np.ndarray):
        return source

    if cv2 is None:
        raise RuntimeError("opencv-python is required to decode images")

    if isinstance(source, (str, Path)):
        path = str(source)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return img

    if isinstance(source, bytes):
        buf = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes")
        return img

    raise TypeError(f"Unsupported image source type: {type(source)!r}")


def image_size(img: np.ndarray) -> tuple[int, int]:
    """Return (width, height) of a HxWxC image array."""
    h, w = img.shape[:2]
    return w, h
