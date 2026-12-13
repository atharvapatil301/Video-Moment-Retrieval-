"""Load QVHighlights annotations and the precomputed Moment-DETR features.

Feature layout (after extracting moment_detr_features.tar.gz into moment_detr-main/):
    features/slowfast_features/{vid}.npz      key "features": (n_clips, 2304)
    features/clip_features/{vid}.npz          key "features": (n_clips, 512)
    features/clip_text_features/qid{qid}.npz  keys "pooler_output": (512,),
                                                   "last_hidden_state": (n_tokens, 512)
Each video clip covers 2 seconds. Loading follows moment_detr/start_end_dataset.py.
"""
import json
import os
from pathlib import Path

import numpy as np

# repo/ (this project's code, results and figures)
REPO_ROOT = Path(__file__).resolve().parents[1]


def _locate(name, env_var):
    """Find a large folder kept outside git: $env_var, else repo/<name>, else ../<name>."""
    if os.environ.get(env_var):
        return Path(os.environ[env_var]).expanduser().resolve()
    for base in (REPO_ROOT, REPO_ROOT.parent):
        if (base / name).exists():
            return base / name
    return REPO_ROOT / name  # default for a fresh setup (created on first use if needed)


REPO = _locate("moment_detr-main", "MOMENT_DETR_DIR")  # official repo with data/ and features/
CACHE_DIR = _locate("cache", "CACHE_DIR")              # built features, models, checkpoint
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO / "data"
FEAT_DIR = REPO / "features"
CLIP_LEN = 2  # seconds per clip

SPLIT_FILES = {
    "train": "highlight_train_release.jsonl",
    "val": "highlight_val_release.jsonl",
    "test": "highlight_test_with_gt.jsonl",  # test GT released after Codalab shut down
}


def load_annotations(split):
    with open(DATA_DIR / SPLIT_FILES[split]) as f:
        return [json.loads(line) for line in f]


def l2_normalize(x, eps=1e-5):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def load_video_feats(vid, kinds=("slowfast", "clip"), normalize=True, max_clips=75):
    """Concatenate the chosen video features for one video: (n_clips, D)."""
    feats = []
    for kind in kinds:
        f = np.load(FEAT_DIR / f"{kind}_features" / f"{vid}.npz")["features"][:max_clips]
        f = f.astype(np.float32)
        feats.append(l2_normalize(f) if normalize else f)
    n = min(len(f) for f in feats)  # some feature types are a clip longer than others
    return np.concatenate([f[:n] for f in feats], axis=1)


def load_query_feats(qid, kind="pooler_output", normalize=True, max_tokens=32):
    """CLIP text features: (512,) sentence vector, or (n_tokens, 512) with kind="last_hidden_state"."""
    q = np.load(FEAT_DIR / "clip_text_features" / f"qid{qid}.npz")[kind].astype(np.float32)
    if kind == "last_hidden_state":
        q = q[:max_tokens]
    return l2_normalize(q) if normalize else q


def clip_labels(ann, n_clips):
    """Binary per-clip label: 1 if the clip lies inside any ground-truth window."""
    y = np.zeros(n_clips, dtype=np.int64)
    ids = [i for i in ann.get("relevant_clip_ids", []) if i < n_clips]
    y[ids] = 1
    return y


if __name__ == "__main__":
    # Quick check: annotation counts, then feature shapes for one val example.
    for s in SPLIT_FILES:
        print(s, len(load_annotations(s)), "queries")
    ann = load_annotations("val")[0]
    v = load_video_feats(ann["vid"])
    q = load_query_feats(ann["qid"])
    print("query:", ann["query"])
    print("video feats", v.shape, "query feats", q.shape,
          "positive clips", clip_labels(ann, len(v)).sum(), "windows", ann["relevant_windows"])
