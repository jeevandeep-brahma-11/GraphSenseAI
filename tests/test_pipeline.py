"""End-to-end smoke test for the bar-chart pipeline.

Runs the full pipeline against a generated sample image using the mock
classifier/detector/OCR. Exits nonzero if reconstruction fails.

Usage:
    python -m tests.test_pipeline
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from graph_extractor.config import PipelineConfig
from graph_extractor.data.sample import generate_sample_bar_chart
from graph_extractor.pipeline.extractor import GraphExtractor


def main() -> int:
    sample_path = Path(__file__).resolve().parent.parent / "graph_extractor" / "data" / "sample_bar_chart.png"
    generate_sample_bar_chart(sample_path)

    extractor = GraphExtractor(PipelineConfig.from_env())
    result = extractor.extract(sample_path)

    print(json.dumps(result.model_dump(), indent=2, default=str))

    # Sanity assertions for the mock pipeline.
    assert result.graph_type == "bar_chart"
    assert result.title == "Sales Report"
    assert len(result.data) == 4
    assert [p.x for p in result.data] == ["Jan", "Feb", "Mar", "Apr"]
    expected_y = [12.0, 18.0, 9.0, 15.0]
    for point, expected in zip(result.data, expected_y):
        assert abs(point.y - expected) < 0.5, f"{point.y} vs {expected}"
    assert result.validation.is_valid_graph is True
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
