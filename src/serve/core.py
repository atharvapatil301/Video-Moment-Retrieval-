"""The state behind the API: uploaded videos, their features, queries, and predictions.

A video's CLIP features are computed once, when it is uploaded, because every query needs
them. Its SlowFast features are computed only when a query first needs the full model, and
then kept for later queries on the same video. One model call runs at a time, so a single GPU
is never shared by two requests.

With STATE_DIR set (on Modal, a Volume), each video file, its features and each query's
embedding are also written there, so a restarted or different container can pick them up.
Query text is never written to disk.
"""
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import ffmpeg
import numpy as np

from repo.src.data import CLIP_LEN, l2_normalize
from repo.src.serve import metrics
from repo.src.predict_video import MAX_TRAIN_CLIPS, CascadePredictor
from repo.src.slowfast_features import HERO_DIR, SLOWFAST_CKPT

STATE_DIR = Path(os.environ["STATE_DIR"]) if os.environ.get("STATE_DIR") else None
VIDEO_DIR = (STATE_DIR / "videos" if STATE_DIR else
             Path(os.environ.get("VIDEO_DIR", Path(tempfile.gettempdir()) / "moment_videos")))
MAX_VIDEOS = int(os.environ.get("MAX_VIDEOS", 20))           # oldest are deleted past this
MAX_DURATION_S = float(os.environ.get("MAX_DURATION_S", 600))  # longer uploads are refused


class NotFound(KeyError):
    pass


class BadVideo(ValueError):
    def __init__(self, message, reason):
        super().__init__(message)
        self.reason = reason  # not_a_video or too_long, the label of the uploads metric


@dataclass
class Video:
    id: str
    name: str
    path: Path
    duration: float
    clip_v: np.ndarray                  # (T, 512), normalized
    slowfast: np.ndarray | None = None  # (T, 2304), raw; filled the first time it is needed
    queries: list = field(default_factory=list)


@dataclass
class Query:
    id: str
    video_id: str
    text: str | None  # None when reloaded from disk, where text is not kept
    q: np.ndarray     # (512,), normalized


class Store:
    """Videos, features and query embeddings on disk. on_write runs after each write (Volume
    commit on Modal); on_miss runs before reading something not in memory (Volume reload)."""

    def __init__(self, root, on_write=None, on_miss=None):
        self.meta = Path(root) / "meta"
        self.meta.mkdir(parents=True, exist_ok=True)
        self.on_write, self.on_miss = on_write or (lambda: None), on_miss or (lambda: None)

    def save_video(self, v):
        np.save(self.meta / f"{v.id}.clip.npy", v.clip_v)
        (self.meta / f"{v.id}.json").write_text(json.dumps(
            {"name": v.name, "file": v.path.name, "duration": v.duration, "created": time.time()}))
        self.on_write()

    def save_slowfast(self, v):
        np.save(self.meta / f"{v.id}.sf.npy", v.slowfast)
        self.on_write()

    def save_query(self, q):
        np.save(self.meta / f"q_{q.id}.npy", q.q)
        (self.meta / f"q_{q.id}.json").write_text(json.dumps({"video_id": q.video_id}))
        self.on_write()

    def load_video(self, vid):
        self.on_miss()
        meta = self.meta / f"{vid}.json"
        if not meta.is_file():
            return None
        m = json.loads(meta.read_text())
        sf = self.meta / f"{vid}.sf.npy"
        return Video(vid, m["name"], VIDEO_DIR / m["file"], m["duration"],
                     np.load(self.meta / f"{vid}.clip.npy"),
                     np.load(sf) if sf.is_file() else None)

    def load_query(self, qid):
        self.on_miss()
        meta = self.meta / f"q_{qid}.json"
        if not meta.is_file():
            return None
        return Query(qid, json.loads(meta.read_text())["video_id"], None,
                     np.load(self.meta / f"q_{qid}.npy"))

    def prune(self, keep):
        """Delete all but the newest `keep` videos, with their queries."""
        metas = sorted(self.meta.glob("[0-9a-f]*.json"),
                       key=lambda p: json.loads(p.read_text())["created"])
        old = metas[:max(len(metas) - keep, 0)]
        if not old:
            return
        gone = {p.stem for p in old}
        for p in old:
            m = json.loads(p.read_text())
            (VIDEO_DIR / m["file"]).unlink(missing_ok=True)
            for f in self.meta.glob(f"{p.stem}.*"):
                f.unlink(missing_ok=True)
        for qm in self.meta.glob("q_*.json"):
            if json.loads(qm.read_text())["video_id"] in gone:
                for f in self.meta.glob(f"{qm.stem}.*"):
                    f.unlink(missing_ok=True)
        self.on_write()

    def count(self):
        return len(list(self.meta.glob("[0-9a-f]*.json")))


class MomentService:
    def __init__(self, device=None, threshold=None, on_write=None, on_miss=None):
        self.predictor = CascadePredictor(device=device, threshold=threshold)
        self.store = Store(STATE_DIR, on_write, on_miss) if STATE_DIR else None
        self.videos: OrderedDict[str, Video] = OrderedDict()
        self.queries: dict[str, Query] = {}
        self.model_lock = threading.Lock()  # one model call at a time
        self.state_lock = threading.Lock()  # guards the two dicts above
        self.started = time.time()
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        metrics.threshold.set(self.predictor.threshold)
        metrics.videos_stored.set(0)

    # ---- videos

    def add_video(self, src, name):
        """src: path to the uploaded file, moved into VIDEO_DIR. Computes CLIP features."""
        vid = uuid.uuid4().hex
        path = VIDEO_DIR / f"{vid}{Path(name).suffix.lower() or '.mp4'}"
        shutil.move(str(src), path)
        try:
            probe = ffmpeg.probe(str(path))
            if not any(s.get("codec_type") == "video" for s in probe["streams"]):
                raise BadVideo("the file has no video stream", "not_a_video")
            duration = float(probe["format"]["duration"])
        except (ffmpeg.Error, KeyError, ValueError) as e:
            path.unlink(missing_ok=True)
            raise e if isinstance(e, BadVideo) else BadVideo("not a readable video file",
                                                             "not_a_video")
        if duration > MAX_DURATION_S:
            path.unlink(missing_ok=True)
            raise BadVideo(f"the video is {duration:.0f} s long; the limit is "
                           f"{MAX_DURATION_S:.0f} s", "too_long")
        t = time.time()
        with self.model_lock:
            clip_v = l2_normalize(self.predictor.clip_video(path))
        clip_s = time.time() - t
        video = Video(vid, name, path, duration, clip_v)
        with self.state_lock:
            self.videos[vid] = video
            while len(self.videos) > MAX_VIDEOS:
                self._drop(next(iter(self.videos)))
            metrics.videos_stored.set(len(self.videos))
        if self.store:
            self.store.save_video(video)
            self.store.prune(MAX_VIDEOS)
        metrics.stage_seconds.labels("clip_features").observe(clip_s)
        metrics.video_duration.observe(duration)
        metrics.uploads.labels("accepted").inc()
        return video, clip_s

    def _drop(self, vid):
        video = self.videos.pop(vid)
        for qid in video.queries:
            self.queries.pop(qid, None)
        if not self.store:  # with a store, Store.prune decides when files go
            video.path.unlink(missing_ok=True)

    def video(self, vid):
        with self.state_lock:
            if vid in self.videos:
                return self.videos[vid]
        video = self.store.load_video(vid) if self.store else None
        if video is None:
            raise NotFound(f"no video with id {vid}")
        with self.state_lock:
            return self.videos.setdefault(vid, video)

    def _slowfast(self, video):
        if video.slowfast is None:  # called inside model_lock, so it runs once per video
            video.slowfast = self.predictor.slowfast.encode_video(str(video.path))
            if self.store:
                self.store.save_slowfast(video)
        return video.slowfast

    # ---- queries and predictions

    def add_query(self, vid, text):
        video = self.video(vid)
        t = time.time()
        with self.model_lock:
            q = l2_normalize(self.predictor.clip_text([text]))[0]
        metrics.stage_seconds.labels("text_features").observe(time.time() - t)
        query = Query(uuid.uuid4().hex, vid, text, q)
        with self.state_lock:
            self.queries[query.id] = query
            video.queries.append(query.id)
        if self.store:
            self.store.save_query(query)
        return query

    def query(self, qid):
        with self.state_lock:
            if qid in self.queries:
                return self.queries[qid]
        query = self.store.load_query(qid) if self.store else None
        if query is None:
            raise NotFound(f"no query with id {qid}")
        with self.state_lock:
            return self.queries.setdefault(qid, query)

    def predict(self, qid, mode="cascade", top_k=10):
        query = self.query(qid)
        video = self.video(query.video_id)
        had_slowfast = video.slowfast is not None
        t = time.time()
        with self.model_lock:
            [(wins, model, conf)], sf_s = self.predictor.route(
                video.clip_v, query.q[None], lambda: self._slowfast(video), mode)
        total_s = time.time() - t
        candidates = []
        for rank, (st, ed, sc) in enumerate(wins[:top_k], 1):
            greedy = sc >= 1.0  # add_proposals puts greedy answers on top with score + 1
            candidates.append({"rank": rank, "start": float(st * CLIP_LEN),
                               "end": float(min((ed + 1) * CLIP_LEN, video.duration)),
                               "score": round(sc - 1.0 if greedy else sc, 4),
                               "source": "greedy" if greedy else "proposal"})
        best = candidates[0]
        result = {"query_id": qid, "video_id": video.id, "query": query.text, "mode": mode,
                "best_moment": {k: best[k] for k in ("start", "end", "score")},
                "candidates": candidates, "answered_by": model,
                "clip_only_confidence": round(conf, 4),
                "threshold": round(self.predictor.threshold, 4),
                "used_slowfast": model == "full",
                "slowfast_cached": model == "full" and had_slowfast,
                "timing": {"slowfast_features_s": round(sf_s, 3),
                           "total_s": round(total_s, 3)}}
        metrics.predictions.labels(mode, model).inc()
        metrics.confidence.observe(conf)
        if model == "full":
            metrics.slowfast_requests.labels("hit" if had_slowfast else "miss").inc()
            if not had_slowfast:
                metrics.stage_seconds.labels("slowfast_features").observe(sf_s)
        metrics.stage_seconds.labels("models").observe(total_s - sf_s)
        metrics.log_prediction(result, video.duration)
        return result

    # ---- health

    def health(self):
        return {"status": "ok", "device": str(self.predictor.device),
                "threshold": round(self.predictor.threshold, 4),
                "slowfast_ready": (HERO_DIR / "slowfast").is_dir() and SLOWFAST_CKPT.is_file(),
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "videos_stored": self.store.count() if self.store else len(self.videos),
                "max_videos": MAX_VIDEOS, "persistent_storage": self.store is not None,
                "max_duration_s": MAX_DURATION_S, "trained_max_duration_s":
                MAX_TRAIN_CLIPS * CLIP_LEN, "uptime_s": round(time.time() - self.started, 1)}
