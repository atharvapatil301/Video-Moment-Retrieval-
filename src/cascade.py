"""Oracle check and confidence cascade: CLIP-only pointer RNN first, full (SlowFast + CLIP)
pointer RNN only when the cheap model is unsure.

1. Oracle check. Per query, is the top window of each model correct (IoU >= 0.5 with any true
   window)? Shows how many queries the cheap model already solves, and the best any router
   could do.
2. Cascade. Confidence = score of the CLIP-only model's top greedy window, P(start) x P(end).
   Queries with confidence >= t keep the cheap answer and skip SlowFast; the rest use the full
   model. Thresholds are set from val confidence quantiles and applied unchanged to test.

Inputs: results/pointer_rnn_cliponly/ (from train_pointer --clip_only) and the seed 0 full
model in results/pointer_rnn/ and results/pointer_rnn_proposals/.

Usage (from the folder that contains repo/):  python -m repo.src.cascade
"""
import json
import sys

import numpy as np

from repo.src.data import REPO, RESULTS_DIR, load_annotations

sys.path.insert(0, str(REPO))
from standalone_eval.eval import eval_submission  # noqa: E402

OUT = RESULTS_DIR / "cascade"
CHEAP = RESULTS_DIR / "pointer_rnn_cliponly"
FULL = {False: RESULTS_DIR / "pointer_rnn", True: RESULTS_DIR / "pointer_rnn_proposals"}
SKIP_FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        return {p["qid"]: p for p in map(json.loads, f)}


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def top_correct(pred, ann, thr=0.5):
    w = pred["pred_relevant_windows"][0]
    return max(iou(w, g) for g in ann["relevant_windows"]) >= thr


def brief(sub, anns):
    m = eval_submission(sub, anns, verbose=False)["brief"]
    return {"R1@0.5": m["MR-full-R1@0.5"], "R1@0.7": m["MR-full-R1@0.7"],
            "mAP@0.5": m["MR-full-mAP@0.5"], "mAP": m["MR-full-mAP"]}


def oracle(split, anns):
    cheap = load_preds(CHEAP / f"{split}_preds.jsonl")
    full = load_preds(FULL[False] / f"{split}_preds.jsonl")
    c = np.array([top_correct(cheap[a["qid"]], a) for a in anns])
    f = np.array([top_correct(full[a["qid"]], a) for a in anns])
    n = len(anns)
    return {
        "queries": n,
        "cheap_correct_%": round(100 * c.mean(), 2),
        "full_correct_%": round(100 * f.mean(), 2),
        "both_correct_%": round(100 * (c & f).mean(), 2),
        "only_cheap_correct_%": round(100 * (c & ~f).mean(), 2),
        "only_full_correct_%": round(100 * (~c & f).mean(), 2),
        "neither_correct_%": round(100 * (~c & ~f).mean(), 2),
        # an oracle router uses the cheap model whenever it is right and the full one otherwise
        "oracle_router_R1@0.5": round(100 * (c | f).mean(), 2),
        "oracle_skip_%": round(100 * c.mean(), 2),
    }


def confidence(split):
    cheap = load_preds(CHEAP / f"{split}_preds.jsonl")
    return {q: p["pred_relevant_windows"][0][2] for q, p in cheap.items()}


def cascade(split, anns, thresholds, proposals):
    cheap_dir = CHEAP / "proposals" if proposals else CHEAP
    cheap = load_preds(cheap_dir / f"{split}_preds.jsonl")
    full = load_preds(FULL[proposals] / f"{split}_preds.jsonl")
    conf = confidence(split)
    rows = []
    for frac, t in thresholds:
        keep = {q for q, c in conf.items() if c >= t}
        sub = [cheap[a["qid"]] if a["qid"] in keep else full[a["qid"]] for a in anns]
        rows.append({"target_skip": frac, "threshold": t,
                     "skipped_%": round(100 * len(keep & {a["qid"] for a in anns}) / len(anns), 1),
                     **brief(sub, anns)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    anns = {s: load_annotations(s) for s in ("val", "test")}
    val_conf = np.array(sorted(confidence("val").values()))
    # threshold t skips the most confident `frac` of val queries; inf = never skip, -inf = always
    thresholds = []
    for frac in SKIP_FRACTIONS:
        if frac == 0.0:
            t = float("inf")
        elif frac == 1.0:
            t = float("-inf")
        else:
            t = float(np.quantile(val_conf, 1 - frac))
        thresholds.append((frac, t))

    report = {"oracle": {s: oracle(s, anns[s]) for s in ("val", "test")}, "cascade": {}}
    lines = ["# CLIP-only first, full model when unsure", "",
             "Correct = top window has IoU >= 0.5 with a true window. Full model = seed 0.", "",
             "## Oracle check", "",
             "| | val | test |", "|---|---|---|"]
    for k in report["oracle"]["val"]:
        lines.append(f"| {k} | {report['oracle']['val'][k]} | {report['oracle']['test'][k]} |")
    for proposals in (False, True):
        name = "with proposals" if proposals else "greedy"
        for split in ("val", "test"):
            rows = cascade(split, anns[split], thresholds, proposals)
            report["cascade"][f"{name} | {split}"] = rows
            lines += ["", f"## Cascade, {name}, {split}", "",
                      "| Skip SlowFast (%) | R1@0.5 | R1@0.7 | mAP@0.5 | mAP |",
                      "|---|---|---|---|---|"]
            for r in rows:
                lines.append(f"| {r['skipped_%']} | {r['R1@0.5']:.2f} | {r['R1@0.7']:.2f} | "
                             f"{r['mAP@0.5']:.2f} | {r['mAP']:.2f} |")
    (OUT / "cascade.json").write_text(json.dumps(report, indent=2, default=str))
    (OUT / "cascade.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
