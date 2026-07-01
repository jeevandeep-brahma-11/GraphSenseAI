"""FastAPI app exposing the extraction pipeline.

Run with:

    uvicorn graph_extractor.api.main:app --reload --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile

from ..config import PipelineConfig
from ..pipeline.extractor import GraphExtractor
from ..utils.schemas import GraphExtraction

app = FastAPI(
    title="GraphSenseAI",
    description="Extract structured data from chart images.",
    version="0.1.0",
)

# Build the pipeline once at startup so model weights load on boot, not per request.
_extractor = GraphExtractor(PipelineConfig.from_env())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract-graph", response_model=GraphExtraction)
async def extract_graph(file: UploadFile = File(...)) -> GraphExtraction:
    """Accept an image, return the structured extraction."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail=f"Unsupported content type: {file.content_type}")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        return _extractor.extract(payload)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
