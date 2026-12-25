"""Custom metrics and the per-prediction log.

Under `bentoml serve` these metrics appear at /metrics next to BentoML's request metrics, and
each prediction is written as one JSON line to monitoring/moment_predictions/data/. The query
text is never logged. Under plain uvicorn the metrics are still counted but not exposed, and the
prediction log is skipped.

If PREDICTION_LOG is set (on Modal), each prediction is appended as one JSON line to that file
instead.

Every label has a small fixed set of values, so each metric stays a few series.
"""
import json
import os
import time

from prometheus_client import Counter, Gauge, Histogram

try:
    import bentoml
except ImportError:  # running without BentoML
    bentoml = None

STAGE_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300)

predictions = Counter(
    "moment_predictions_total", "Predictions, by requested mode and the model that answered",
    ["mode", "answered_by"])
confidence = Histogram(
    "moment_clip_only_confidence", "CLIP-only confidence of each prediction; the cascade "
    "skips SlowFast at or above the threshold",
    buckets=(0.01, 0.02, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0))
stage_seconds = Histogram(
    "moment_stage_seconds", "Time spent in each stage of serving",
    ["stage"], buckets=STAGE_BUCKETS)  # clip_features, text_features, slowfast_features, models
slowfast_requests = Counter(
    "moment_slowfast_requests_total", "Predictions that needed SlowFast features, by whether "
    "they were already computed for the video", ["cache"])  # hit or miss
video_duration = Histogram(
    "moment_video_duration_seconds", "Length of accepted videos (training videos are at most 150 s)",
    buckets=(10, 30, 60, 90, 120, 152, 200, 300, 450, 600))  # 152: QVHighlights clips run to ~150.02 s
uploads = Counter(
    "moment_uploads_total", "Video uploads, by outcome",
    ["result"])  # accepted, not_a_video, too_long, too_large
threshold = Gauge(
    "moment_cascade_threshold", "CLIP-only confidence needed to skip SlowFast",
    multiprocess_mode="max")
videos_stored = Gauge(
    "moment_videos_stored", "Videos currently kept in memory", multiprocess_mode="livesum")


def log_prediction(result, video_duration_s):
    """One line per prediction, without the query text."""
    b = result["best_moment"]
    path = os.environ.get("PREDICTION_LOG")
    if path or bentoml is None:
        if path:
            row = {"video_duration_s": video_duration_s, "mode": result["mode"],
                   "clip_only_confidence": result["clip_only_confidence"],
                   "threshold": result["threshold"], "answered_by": result["answered_by"],
                   "best_start": b["start"], "best_end": b["end"], "best_score": b["score"],
                   "slowfast_cached": result["slowfast_cached"],
                   "total_s": result["timing"]["total_s"],
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())}
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return
    with bentoml.monitor("moment_predictions") as mon:
        mon.log(video_duration_s, name="video_duration_s", role="feature", data_type="numerical")
        mon.log(result["mode"], name="mode", role="feature", data_type="categorical")
        mon.log(result["clip_only_confidence"], name="clip_only_confidence", role="feature",
                data_type="numerical")
        mon.log(result["threshold"], name="threshold", role="feature", data_type="numerical")
        mon.log(result["answered_by"], name="answered_by", role="prediction",
                data_type="categorical")
        mon.log(b["start"], name="best_start", role="prediction", data_type="numerical")
        mon.log(b["end"], name="best_end", role="prediction", data_type="numerical")
        mon.log(b["score"], name="best_score", role="prediction", data_type="numerical")
        mon.log(result["slowfast_cached"], name="slowfast_cached", role="feature",
                data_type="categorical")
        mon.log(result["timing"]["total_s"], name="total_s", role="feature",
                data_type="numerical")


# Create every labelled series at 0 on startup. A series that first appears at its first
# increment loses that increment in Prometheus's increase() and rate().
for _mode in ("cascade", "clip", "full"):
    for _model in ("clip_only", "full"):
        predictions.labels(_mode, _model)
for _stage in ("clip_features", "text_features", "slowfast_features", "models"):
    stage_seconds.labels(_stage)
for _cache in ("hit", "miss"):
    slowfast_requests.labels(_cache)
for _result in ("accepted", "not_a_video", "too_long", "too_large"):
    uploads.labels(_result)
