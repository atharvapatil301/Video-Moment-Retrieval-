"""Does the query text help the cascade decide when to skip SlowFast?

For each seed pair (CLIP-only seed i, full seed i), a logistic regression predicts whether the
CLIP-only model's top window is correct (IoU >= 0.5). Three routers are compared:
  - conf: log of the CLIP-only model's confidence, P(start) * P(end) of its top window
  - text: the CLIP text vector (PCA to 32 dims, fit on train queries) plus word count and the
    number of motion verbs in the query
  - both: conf + text
Routers are trained on val only (the RNNs were trained on train, so their train predictions are
overfit). Results are reported on val (5-fold out-of-fold scores) and then on test (router fit
on all of val, applied unchanged). The skip threshold always comes from val scores. A query skips SlowFast when its score is above the
threshold.

Usage (from the folder that contains repo/):  python -m repo.src.text_router
"""
import json
import re

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repo.src.cascade import brief, load_preds, top_correct
from repo.src.cascade_seeds import cheap_dir, full_dir, ms
from repo.src.data import RESULTS_DIR, load_annotations, load_query_feats

OUT = RESULTS_DIR / "cascade"
SEEDS = range(5)
SKIPS = [0.4, 0.5, 0.6, 0.7]
N_PCA = 32
MOTION = ("walk", "run", "jump", "throw", "toss", "danc", "drive", "ride", "riding", "swim",
          "climb", "fall", "kick", "hit", "catch", "pour", "stir", "chop", "cut", "spin", "turn",
          "wav", "hug", "push", "pull", "swing", "lift", "carr", "chas", "skat", "surf", "ski",
          "clap", "enter", "leav", "mov", "fly", "flies", "shak", "roll", "slid", "bounc", "fight",
          "punch", "play", "pick", "grab", "drop", "flip", "crawl", "hop", "stretch", "exercis")


def text_extras(query):
    words = re.findall(r"[a-z]+", query.lower())
    return [len(words), sum(any(w.startswith(m) for m in MOTION) for w in words)]


def router(n_features):
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=10, cv=5, scoring="roc_auc", max_iter=5000))


def features(anns, preds, pca):
    conf = np.array([[np.log(preds[a["qid"]]["pred_relevant_windows"][0][2] + 1e-12)]
                     for a in anns])
    txt = pca.transform(np.stack([load_query_feats(a["qid"]) for a in anns]))
    extra = np.array([text_extras(a["query"]) for a in anns], dtype=float)
    text = np.hstack([txt, extra])
    return {"conf": conf, "text": text, "both": np.hstack([conf, text])}


def routed(anns, keep, first, second):
    return [first[a["qid"]] if a["qid"] in keep else second[a["qid"]] for a in anns]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    splits = ("val", "test")
    anns = {sp: load_annotations(sp) for sp in splits}
    train = load_annotations("train")
    pca = PCA(N_PCA, random_state=0).fit(np.stack([load_query_feats(a["qid"]) for a in train]))
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    names = ["conf", "text", "both"]
    res = {sp: {n: {"auc": [], "greedy": {k: [] for k in SKIPS}, "proposals": [], "skipped": []}
                for n in names} for sp in splits}
    weights = []
    for s in SEEDS:
        cp = {sp: load_preds(cheap_dir(s) / f"{sp}_preds.jsonl") for sp in splits}
        y = {sp: np.array([top_correct(cp[sp][a["qid"]], a) for a in anns[sp]]) for sp in splits}
        f = {sp: features(anns[sp], cp[sp], pca) for sp in splits}
        cheap = {(sp, p): load_preds(cheap_dir(s, p) / f"{sp}_preds.jsonl")
                 for sp in splits for p in (False, True)}
        full = {(sp, p): load_preds(full_dir(s, p) / f"{sp}_preds.jsonl")
                for sp in splits for p in (False, True)}
        for n in names:
            # val scores are out-of-fold, so val numbers never use a router that saw the query
            scores = {"val": cross_val_predict(router(0), f["val"][n], y["val"], cv=folds,
                                               method="predict_proba")[:, 1]}
            model = router(0).fit(f["val"][n], y["val"])
            scores["test"] = model.predict_proba(f["test"][n])[:, 1]
            for sp in splits:  # val first, test last
                r = res[sp][n]
                r["auc"].append(100 * roc_auc_score(y[sp], scores[sp]))
                for skip in SKIPS:
                    thr = np.quantile(scores["val"], 1 - skip)
                    keep = {a["qid"] for a, v in zip(anns[sp], scores[sp]) if v >= thr}
                    r["greedy"][skip].append(brief(routed(anns[sp], keep, cheap[sp, False],
                                                          full[sp, False]), anns[sp]))
                    if skip == 0.5:
                        r["proposals"].append(brief(routed(anns[sp], keep, cheap[sp, True],
                                                           full[sp, True]), anns[sp]))
                        r["skipped"].append(100 * len(keep) / len(anns[sp]))
            if n == "both":
                coef = model[-1].coef_[0]  # features are standardized, so sizes are comparable
                weights.append({"conf": abs(coef[0]),
                                "text_pca_norm": float(np.linalg.norm(coef[1:1 + N_PCA])),
                                "word_count": abs(coef[1 + N_PCA]),
                                "motion_verbs": coef[2 + N_PCA]})
        print(f"seed {s} done", flush=True)

    lines = ["# Text router test (mean ± std over 5 seed pairs)", "",
             "Each router predicts whether the CLIP-only model's top window is correct. It is "
             "trained on val only. Val numbers use 5-fold out-of-fold scores; test numbers use "
             "the router fit on all of val, applied unchanged. The skip threshold always comes "
             "from val.", ""]
    for sp in splits:
        R = res[sp]
        lines += [f"## {sp}", "", "AUC for spotting a correct CLIP-only answer (50 = random)", "",
                  "| Router | AUC |", "|---|---|"]
        lines += [f"| {n} | {ms(R[n]['auc'])} |" for n in names]
        lines += ["", "Cascade R1@0.5 (greedy) at each skip rate", "",
                  "| Router | " + " | ".join(f"skip {int(100 * k)}%" for k in SKIPS) + " |",
                  "|---" * (len(SKIPS) + 1) + "|"]
        lines += [f"| {n} | " + " | ".join(ms([m["R1@0.5"] for m in R[n]["greedy"][k]])
                                           for k in SKIPS) + " |" for n in names]
        lines += ["", "Cascade at 50% skip", "",
                  "| Router | skipped % | R1@0.5 | R1@0.7 | mAP (greedy) | mAP (proposals) |",
                  "|---|---|---|---|---|---|"]
        for n in names:
            g = R[n]["greedy"][0.5]
            lines.append(f"| {n} | {ms(R[n]['skipped'])} | {ms([m['R1@0.5'] for m in g])} | "
                         f"{ms([m['R1@0.7'] for m in g])} | {ms([m['mAP'] for m in g])} | "
                         f"{ms([m['mAP'] for m in R[n]['proposals']])} |")
        lines.append("")
    lines += ["## Weights in the 'both' router (standardized features)", "",
              "| Feature | size of coefficient |", "|---|---|"]
    lines += [f"| {k} | {ms([w[k] for w in weights])} |" for k in weights[0]]
    lines += ["", "text_pca_norm is the length of the 32 text coefficients taken together. "
              "motion_verbs keeps its sign: negative means motion verbs make a correct CLIP-only "
              "answer less likely."]
    (OUT / "text_router.md").write_text("\n".join(lines) + "\n")
    (OUT / "text_router.json").write_text(json.dumps(
        {"results": {sp: {n: {**r, "greedy": {str(k): v for k, v in r["greedy"].items()}}
                          for n, r in res[sp].items()} for sp in splits}, "weights": weights},
        indent=2, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
