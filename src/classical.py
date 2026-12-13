"""Traditional ML clip classifiers for QVHighlights moment retrieval.

Each training example is one (query, 2-second clip) pair, labelled 1 if the clip lies in a
ground-truth window. Two models score clips; the CLIP baseline's window-grouping step then
turns clip scores into ranked windows.

  Logistic regression (556 features):
    - query * clip elementwise product of the CLIP vectors (512): a learned, weighted cosine
    - context of the cosine within the video (9): z-score, rank, smoothed, neighbours, ...
    - position / video stats (3)
    - SlowFast motion features compressed with PCA (32)
  Gradient boosting (53 features), stacked on logistic regression:
    - the same context, position and SlowFast-PCA features
    - the same 9 context features computed from the logistic regression score
      (out-of-fold on train, so boosting never sees overconfident training scores)

Protocol: everything is fit on train only. Folds are split by video. The grouping step is
tuned on out-of-fold train scores for the same 2000 train queries the baseline used.
Val and test are evaluated once.

Usage (from the folder containing repo/):  python -m repo.src.classical
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repo.src.clip_baseline import evaluate_split, smooth, tune_grouping, tune_subset
from repo.src.data import (CACHE_DIR, CLIP_LEN, RESULTS_DIR, clip_labels, load_annotations,
                           load_query_feats, load_video_feats)

# Apple Accelerate's matmul raises spurious warnings, also inside scikit-learn (values verified).
warnings.filterwarnings("ignore", message=".*encountered in matmul")

CACHE = CACHE_DIR
RESULTS = RESULTS_DIR
N_PCA = 32
SEED = 0


# ---------------------------------------------------------------- features
def context_feats(s):
    """9 features describing each clip's score relative to the rest of its video."""
    n = len(s)
    z = (s - s.mean()) / (s.std() + 1e-6)
    rank = np.argsort(np.argsort(s)) / max(n - 1, 1)
    prev_z = np.concatenate([[z[0]], z[:-1]])
    next_z = np.concatenate([z[1:], [z[-1]]])
    cols = [s, z, s - s.max(), rank, smooth(z, 3), smooth(z, 5), smooth(z, 9), prev_z, next_z]
    return np.stack(cols, axis=1).astype(np.float32)


def load_clip_inputs(ann):
    """Per-clip CLIP and SlowFast features, and the query vector, trimmed to the video."""
    clip = load_video_feats(ann["vid"], kinds=("clip",))
    sf = load_video_feats(ann["vid"], kinds=("slowfast",))
    n = min(len(clip), len(sf), int(np.ceil(ann["duration"] / CLIP_LEN)))
    return clip[:n], sf[:n], load_query_feats(ann["qid"])


def fit_pca(train_anns):
    path = CACHE / "slowfast_pca.joblib"
    if path.exists():
        return joblib.load(path)
    rng = np.random.default_rng(SEED)
    sample = [train_anns[i] for i in rng.choice(len(train_anns), 600, replace=False)]
    sf = np.concatenate([load_clip_inputs(a)[1] for a in sample])
    pca = PCA(N_PCA, random_state=SEED).fit(sf)
    print(f"SlowFast PCA: {N_PCA} components keep {pca.explained_variance_ratio_.sum():.1%} "
          f"of variance (fit on {len(sf):,} clips)")
    joblib.dump(pca, path)
    return pca


def build_split(split, anns, pca):
    """Feature arrays for every (query, clip) row of a split, cached to disk."""
    path = CACHE / f"feats_{split}.npz"
    if path.exists():
        return dict(np.load(path))
    t0 = time.time()
    prod, ctx, pos, sfp, y, qidx, vids = [], [], [], [], [], [], []
    for i, a in enumerate(anns):
        clip, sf, q = load_clip_inputs(a)
        n = len(clip)
        with np.errstate(all="ignore"):  # spurious Apple Accelerate matmul warnings
            sim = clip @ q
            sfp.append(pca.transform(sf).astype(np.float32))
        prod.append((clip * q).astype(np.float32))
        ctx.append(context_feats(sim))
        pos.append(np.stack([np.arange(n) / max(n - 1, 1), np.full(n, n / 75),
                             np.full(n, sim.mean())], axis=1).astype(np.float32))
        y.append(clip_labels(a, n))
        qidx.append(np.full(n, i))
        vids.append(np.full(n, a["vid"]))
    arrays = {k: np.concatenate(v) for k, v in
              dict(prod=prod, ctx=ctx, pos=pos, sfp=sfp, y=y, qidx=qidx, vid=vids).items()}
    np.savez(path, **arrays)
    print(f"{split}: {len(arrays['y']):,} clip rows built in {time.time() - t0:.0f}s")
    return arrays


def query_slices(qidx):
    """Row ranges of each query (rows are stored grouped by query, in order)."""
    bounds = np.flatnonzero(np.diff(qidx)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(qidx)]])
    return [slice(a, b) for a, b in zip(starts, ends)]


def lr_matrix(d):
    return np.concatenate([d["prod"], d["ctx"], d["pos"], d["sfp"]], axis=1)


def gb_matrix(d, lr_scores):
    lr_ctx = np.concatenate([context_feats(lr_scores[sl]) for sl in query_slices(d["qidx"])])
    return np.concatenate([d["ctx"], d["pos"], d["sfp"], lr_ctx], axis=1)


# ---------------------------------------------------------------- models
def make_lr(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))


def fit_gb(X, y, groups):
    """Boosting with early stopping on a held-out 10% of videos (no clip leakage)."""
    tr, va = next(GroupShuffleSplit(1, test_size=0.1, random_state=SEED).split(X, y, groups))
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=2000, max_leaf_nodes=31,
                                        min_samples_leaf=100, l2_regularization=1.0,
                                        early_stopping=True, n_iter_no_change=50,
                                        random_state=SEED)
    gb.fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
    return gb


def per_query_auc(y, s, qidx):
    """Mean over queries of the AUC for ranking clips within the query's own video."""
    aucs = [roc_auc_score(y[sl], s[sl]) for sl in query_slices(qidx)
            if 0 < y[sl].sum() < len(y[sl])]
    return float(np.mean(aucs))


def clip_metrics(d, s):
    return {"query_AUC": round(100 * per_query_auc(d["y"], s, d["qidx"]), 2),
            "clip_AP": round(100 * average_precision_score(d["y"], s), 2)}


def scores_by_qid(anns, d, s):
    slices = query_slices(d["qidx"])
    assert len(slices) == len(anns)
    return {a["qid"]: s[sl] for a, sl in zip(anns, slices)}


# ---------------------------------------------------------------- main
def main():
    CACHE.mkdir(exist_ok=True)
    anns = {s: load_annotations(s) for s in ("train", "val", "test")}
    pca = fit_pca(anns["train"])
    data = {s: build_split(s, anns[s], pca) for s in anns}
    tr = data["train"]
    X_lr = {s: lr_matrix(data[s]) for s in data}
    folds = list(GroupKFold(5).split(X_lr["train"], tr["y"], tr["vid"]))

    # --- logistic regression: choose C on one video-grouped 80/20 split of train ---
    a_idx, b_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
                        .split(X_lr["train"], tr["y"], tr["vid"]))
    sub_b = {k: v[b_idx] for k, v in tr.items()}
    c_scores = {}
    for c in (0.001, 0.01, 0.1, 1.0):
        t0 = time.time()
        m = make_lr(c).fit(X_lr["train"][a_idx], tr["y"][a_idx])
        c_scores[c] = per_query_auc(sub_b["y"], m.predict_proba(X_lr["train"][b_idx])[:, 1],
                                    sub_b["qidx"])
        print(f"LR C={c}: held-out query AUC {100 * c_scores[c]:.2f}  ({time.time() - t0:.0f}s)")
    best_c = max(c_scores, key=c_scores.get)
    print("LR best C:", best_c)

    lr_oof = np.zeros(len(tr["y"]))
    for k, (f_tr, f_te) in enumerate(folds):
        lr_oof[f_te] = make_lr(best_c).fit(X_lr["train"][f_tr], tr["y"][f_tr]) \
            .predict_proba(X_lr["train"][f_te])[:, 1]
        print(f"LR out-of-fold {k + 1}/5 done")
    lr = make_lr(best_c).fit(X_lr["train"], tr["y"])
    joblib.dump(lr, CACHE / "logreg.joblib")
    lr_scores = {"train": lr_oof, **{s: lr.predict_proba(X_lr[s])[:, 1] for s in ("val", "test")}}

    # --- gradient boosting stacked on the LR scores ---
    X_gb = {s: gb_matrix(data[s], lr_scores[s]) for s in data}
    gb_oof = np.zeros(len(tr["y"]))
    for k, (f_tr, f_te) in enumerate(folds):
        gb = fit_gb(X_gb["train"][f_tr], tr["y"][f_tr], tr["vid"][f_tr])
        gb_oof[f_te] = gb.predict_proba(X_gb["train"][f_te])[:, 1]
        print(f"GB out-of-fold {k + 1}/5 done ({gb.n_iter_} trees)")
    gb = fit_gb(X_gb["train"], tr["y"], tr["vid"])
    print(f"GB final model: {gb.n_iter_} trees")
    joblib.dump(gb, CACHE / "boosting.joblib")
    gb_scores = {"train": gb_oof, **{s: gb.predict_proba(X_gb[s])[:, 1] for s in ("val", "test")}}

    # --- clip-level metrics (cosine = the baseline's clip score, for reference) ---
    summary = {}
    for name, sc in (("cosine", {s: data[s]["ctx"][:, 0] for s in data}),
                     ("logreg", lr_scores), ("boosting", gb_scores)):
        summary[name] = {s: clip_metrics(data[s], sc[s]) for s in data}
        print(f"clip-level {name}: {summary[name]}")

    # --- group clips into windows, tuned on out-of-fold train scores, then val/test ---
    tune = tune_subset(anns["train"])
    tune_qids = {a["qid"] for a in tune}
    for name, sc in (("logreg", lr_scores), ("boosting", gb_scores)):
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n######## {name}")
        train_q = scores_by_qid(anns["train"], tr, sc["train"])
        cfg = tune_grouping(tune, {q: train_q[q] for q in tune_qids}, out / "tuning_train.json")
        for s in ("val", "test"):
            summary[name][s].update(
                evaluate_split(anns[s], scores_by_qid(anns[s], data[s], sc[s]), cfg, out, s))
    with open(RESULTS / "classical_summary.json", "w", encoding="utf-8") as f:
        json.dump({"logreg_C": best_c, **summary}, f, indent=2)


if __name__ == "__main__":
    main()
