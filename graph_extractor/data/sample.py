"""Generate a synthetic bar-chart image used by the sample test.

We could ship a PNG, but a generator keeps the repo binary-free and lets the
test run even before any real data is collected.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_sample_bar_chart(path: str | Path) -> Path:
    """Render a 800x600 bar chart with title, axes, ticks, and 4 bars."""
    w, h = 800, 600
    img = np.full((h, w, 3), 255, dtype=np.uint8)

    plot_x1, plot_x2 = int(0.12 * w), int(0.95 * w)
    plot_y1, plot_y2 = int(0.15 * h), int(0.85 * h)

    # Title
    cv2.putText(img, "Sales Report", (int(0.32 * w), int(0.10 * h)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)

    # Axes
    cv2.line(img, (plot_x1, plot_y1), (plot_x1, plot_y2), (0, 0, 0), 2)
    cv2.line(img, (plot_x1, plot_y2), (plot_x2, plot_y2), (0, 0, 0), 2)

    # Y ticks
    y_values = [20, 15, 10, 5, 0]
    for i, v in enumerate(y_values):
        cy = plot_y1 + i * (plot_y2 - plot_y1) // 4
        cv2.line(img, (plot_x1 - 5, cy), (plot_x1, cy), (0, 0, 0), 1)
        cv2.putText(img, str(v), (plot_x1 - 45, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Bars + x ticks
    bar_targets = [12.0, 18.0, 9.0, 15.0]
    labels = ["Jan", "Feb", "Mar", "Apr"]
    bar_slot = (plot_x2 - plot_x1) / len(bar_targets)
    for i, (target, label) in enumerate(zip(bar_targets, labels)):
        cx = plot_x1 + (i + 0.5) * bar_slot
        bar_w = bar_slot * 0.55
        top_y = int(plot_y2 - target / 20.0 * (plot_y2 - plot_y1))
        cv2.rectangle(img,
                      (int(cx - bar_w / 2), top_y),
                      (int(cx + bar_w / 2), plot_y2),
                      (180, 80, 60), -1)
        cv2.putText(img, label, (int(cx - 18), plot_y2 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "sample_bar_chart.png"
    generate_sample_bar_chart(target)
    print(f"Wrote {target}")
