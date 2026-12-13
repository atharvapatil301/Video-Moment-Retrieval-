"""CLIP similarity baseline for QVHighlights moment retrieval.

No training. For each query:
  1. Score every 2-second clip by cosine similarity between its CLIP image feature
     and the query's CLIP sentence feature (these scores are also the highlight predictions).
  2. Generate candidate windows the way the paper's CLIP baseline does (TAG / watershed):
     min-max normalize the scores, and at many thresholds take every run of clips above
     the threshold, allowing gaps of up to `gap` clips.
  3. Score each window, remove overlaps with temporal NMS, keep the top 10.

The few settings (smoothing, gap, window scoring) are tuned on a subset of TRAIN,
then val and test are evaluated once with the official evaluation script.

Usage (from the folder containing repo/):  python -m repo.src.clip_baseline
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from repo.src.data import (CLIP_LEN, REPO, RESULTS_DIR, load_annotations, load_query_feats,
                           load_video_feats)

sys.path.insert(0, str(REPO))
from standalone_eval.eval import eval_submission  # noqa: E402
from utils.temporal_nms import temporal_nms  # noqa: E402

OUT_DIR = RESULTS_DIR / "clip_baseline"
THRESHOLDS = np.linspace(0.05, 0.95, 19)


def clip_similarity(ann):
    """Cosine similarity of the query with each clip, for the clips inside the video."""
    v = load_video_feats(ann["vid"], kinds=("clip",))  # (n_clips, 512), L2-normalized
    q = load_query_feats(ann["qid"])                    # (512,), L2-normalized
    n = min(len(v), int(np.ceil(ann["duration"] / CLIP_LEN)))
    # numpy's Accelerate matmul on Apple Silicon emits spurious divide/overflow warnings;
    # results were checked against float64 (max diff ~4e-8).
    with np.errstate(all="ignore"):
        return v[:n] @ q


def smooth(x, k):
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def runs_above(mask, gap):
    """(start, end) clip index pairs (end inclusive) of runs of True, bridging gaps <= gap."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs, st, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev - 1 > gap:
            runs.append((st, prev))
            st = i
        prev = i
    runs.append((st, prev))
    return runs


def predict_windows(sim, duration, k_smooth=1, gap=0, scoring="contrast", nms_thd=0.7, top_k=10):
    s = smooth(sim, k_smooth)
    rng = s.max() - s.min()
    s = (s - s.min()) / rng if rng > 0 else np.zeros_like(s)

    proposals = set()
    for t in THRESHOLDS:
        proposals.update(runs_above(s >= t, gap))
    proposals.add((0, len(s) - 1))  # whole video as a fallback proposal

    preds = []
    for st, ed in proposals:
        inner = s[st:ed + 1].mean()
        if scoring == "mean":
            score = inner
        else:  # contrast: inside the window should score higher than outside it
            outer = np.concatenate([s[:st], s[ed + 1:]])
            score = inner - (outer.mean() if len(outer) else 0.0)
        preds.append([float(st * CLIP_LEN), float(min((ed + 1) * CLIP_LEN, duration)), float(score)])
    preds = temporal_nms(preds, nms_thd=nms_thd, max_after_nms=top_k)
    return [[round(a, 2), round(b, 2), round(c, 4)] for a, b, c in preds]


def make_submission(anns, scores, **cfg):
    """scores: qid -> per-clip score array (higher = more relevant)."""
    return [{
        "qid": a["qid"], "query": a["query"], "vid": a["vid"],
        "pred_relevant_windows": predict_windows(scores[a["qid"]], a["duration"], **cfg),
        "pred_saliency_scores": [round(float(x), 4) for x in scores[a["qid"]]],
    } for a in anns]


def tune_subset(train_anns, size=2000):
    """The fixed random subset of train used to tune the grouping step for every method."""
    rng = np.random.default_rng(0)
    return [train_anns[i] for i in rng.choice(len(train_anns), size, replace=False)]


def tune_grouping(tune_anns, scores, out_path):
    """Grid-search the window-grouping settings on train queries by moment retrieval mAP."""
    grid = list(itertools.product([1, 3, 5], [0, 1, 2], ["contrast", "mean"]))
    results = []
    for k, g, sc in grid:
        cfg = {"k_smooth": k, "gap": g, "scoring": sc}
        sub = [{kk: v for kk, v in e.items() if kk != "pred_saliency_scores"}
               for e in make_submission(tune_anns, scores, **cfg)]
        m = eval_submission(sub, tune_anns, verbose=False)["brief"]
        results.append((m["MR-full-mAP"], m["MR-full-R1@0.5"], cfg))
        print(f"{cfg}  mAP={m['MR-full-mAP']:.2f}  R1@0.5={m['MR-full-R1@0.5']:.2f}")
    best = max(results, key=lambda r: r[0])[2]
    print("best grouping config (by train mAP):", best)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"best": best, "grid": results}, f, indent=2)
    return best


def evaluate_split(anns, scores, cfg, out_dir, split):
    """Write predictions and official metrics for one split; return the brief metrics."""
    sub = make_submission(anns, scores, **cfg)
    with open(out_dir / f"{split}_preds.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in sub)
    metrics = eval_submission(sub, anns, verbose=False)
    with open(out_dir / f"{split}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n== {split} ==")
    for key, val in metrics["brief"].items():
        print(f"  {key:22s} {val}")
    return metrics["brief"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {s: load_annotations(s) for s in ("train", "val", "test")}

    tune = tune_subset(splits["train"])
    best = tune_grouping(tune, {a["qid"]: clip_similarity(a) for a in tune},
                         OUT_DIR / "tuning_train.json")

    # evaluate once on val and test with the official script
    for split in ("val", "test"):
        anns = splits[split]
        evaluate_split(anns, {a["qid"]: clip_similarity(a) for a in anns}, best, OUT_DIR, split)


if __name__ == "__main__":
    main()
