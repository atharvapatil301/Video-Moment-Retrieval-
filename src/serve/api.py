"""FastAPI service for the moment retrieval cascade.

Endpoints
  GET  /health            the service is up and the models are loaded
  POST /videos            upload a video (multipart, field "file"); returns video_id
  POST /queries           {"video_id", "text"}; returns query_id
  POST /predict           {"query_id", "mode"?, "top_k"?}; returns the best moment first,
                          then the other ranked candidates

Ids travel in the request body, never in the path, so per-path request metrics stay one series
per endpoint.

Run (from the folder that contains repo/):
  uvicorn repo.src.serve.api:app --port 8000
Interactive docs: http://localhost:8000/docs
"""
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from repo.src.predict_video import MAX_TRAIN_CLIPS
from repo.src.serve import metrics
from repo.src.serve.core import BadVideo, MomentService, NotFound

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 500))
service: MomentService | None = None
load_error: str | None = None


@asynccontextmanager
async def lifespan(_app):
    global service, load_error
    if service is not None:  # already created by the host (the Modal app does this)
        yield
        return
    try:
        service = MomentService()
    except Exception as e:  # reported by /health instead of crashing the server
        load_error = f"{type(e).__name__}: {e}"
    yield


app = FastAPI(title="Video moment retrieval", version="1.0",
              description="Find the moment in a video that matches a sentence, with a "
              "confidence cascade that runs SlowFast only when the CLIP-only model is unsure.",
              lifespan=lifespan)


def ready():
    if service is None:
        raise HTTPException(503, f"models are not loaded: {load_error or 'still starting'}")
    return service


# ---- schemas

class VideoOut(BaseModel):
    video_id: str
    filename: str
    duration: float
    n_clips: int
    clip_features_s: float
    warning: str | None = None


class QueryIn(BaseModel):
    video_id: str
    text: str = Field(min_length=1, max_length=300)


class QueryOut(BaseModel):
    query_id: str
    video_id: str
    text: str


class PredictIn(BaseModel):
    query_id: str
    mode: Literal["cascade", "clip", "full"] = "cascade"
    top_k: int = Field(10, ge=1, le=10)


class Moment(BaseModel):
    start: float
    end: float
    score: float


class Candidate(Moment):
    rank: int
    source: Literal["greedy", "proposal"]


class PredictOut(BaseModel):
    query_id: str
    video_id: str
    query: str | None  # None if the service restarted since the query was added
    mode: str
    best_moment: Moment
    candidates: list[Candidate]
    answered_by: Literal["clip_only", "full"]
    clip_only_confidence: float
    threshold: float
    used_slowfast: bool
    slowfast_cached: bool
    timing: dict[str, float]


@app.get("/", include_in_schema=False)
def root():
    """The bare URL opens the interactive API docs."""
    return RedirectResponse("/docs")


# ---- health

@app.get("/health")
def health():
    if service is None:
        return JSONResponse({"status": "error" if load_error else "starting",
                             "detail": load_error}, status_code=503)
    return service.health()


@app.get("/metrics")
def prometheus_metrics():
    """Prometheus metrics when the app runs without BentoML (under BentoML, its own /metrics
    route comes first and also includes these)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---- inference

@app.post("/videos", response_model=VideoOut)
def upload_video(file: UploadFile = File(...)):
    svc = ready()
    limit = MAX_UPLOAD_MB * 1024 * 1024
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        size = 0
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                tmp.close()
                os.unlink(tmp.name)
                metrics.uploads.labels("too_large").inc()
                raise HTTPException(413, f"the file is larger than {MAX_UPLOAD_MB} MB")
            tmp.write(chunk)
    try:
        video, clip_s = svc.add_video(tmp.name, file.filename or "video.mp4")
    except BadVideo as e:
        metrics.uploads.labels(e.reason).inc()
        raise HTTPException(400, str(e))
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)
    trained = svc.health()["trained_max_duration_s"]
    return VideoOut(video_id=video.id, filename=video.name, duration=video.duration,
                    n_clips=len(video.clip_v), clip_features_s=round(clip_s, 3),
                    warning=None if len(video.clip_v) <= MAX_TRAIN_CLIPS else
                    f"the models were trained on videos up to {trained:.0f} s, so results on "
                    "longer videos are less reliable")


@app.post("/queries", response_model=QueryOut)
def add_query(body: QueryIn):
    try:
        q = ready().add_query(body.video_id, body.text.strip())
    except NotFound as e:
        raise HTTPException(404, e.args[0])
    return QueryOut(query_id=q.id, video_id=q.video_id, text=q.text)


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn):
    try:
        return ready().predict(body.query_id, body.mode, body.top_k)
    except NotFound as e:
        raise HTTPException(404, e.args[0])
