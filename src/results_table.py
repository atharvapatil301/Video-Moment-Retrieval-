"""Build the results table for every method from its saved predictions.

Reads results/{method}/{split}_preds.jsonl, runs the official eval on all queries and on
single-moment vs multi-moment queries, and writes results/results_table.md (+ .json).
Moment-DETR rows: the repo's sample val predictions (val, full breakdown) and the paper's
Table 3 numbers (test, all queries only).

Usage (from the folder containing repo/):  python -m repo.src.results_table
"""
import json
import sys
from pathlib import Path

from repo.src.data import REPO, RESULTS_DIR, load_annotations

sys.path.insert(0, str(REPO))
from standalone_eval.eval import compute_mr_ap, compute_mr_r1  # noqa: E402

RESULTS = RESULTS_DIR
METHODS = [("CLIP baseline", "clip_baseline"), ("Logistic regression", "logreg"),
           ("Boosting", "boosting"), ("Pointer RNN", "pointer_rnn"),
           ("Pointer RNN + proposals", "pointer_rnn_proposals")]
METRICS = ["MR-full-R1@0.5", "MR-full-R1@0.7", "MR-full-mAP@0.5", "MR-full-mAP@0.75",
           "MR-full-mAP"]
HEADERS = ["R1@0.5", "R1@0.7", "mAP@0.5", "mAP@0.75", "mAP"]
PAPER_TEST = {"MR-full-R1@0.5": 52.89, "MR-full-R1@0.7": 33.02, "MR-full-mAP@0.5": 54.82,
              "MR-full-mAP@0.75": 29.40, "MR-full-mAP": 30.73}
SUBSETS = {"all": lambda a: True,
           "single": lambda a: len(a["relevant_windows"]) == 1,
           "multi": lambda a: len(a["relevant_windows"]) > 1}


def read_preds(path):
    with open(path, encoding="utf-8") as f:
        return [{k: v for k, v in json.loads(line).items() if k != "pred_saliency_scores"}
                for line in f]


def evaluate(preds, anns):
    """Official full-range moment retrieval metrics per subset.

    eval_submission also splits every subset by moment length and crashes when a length
    bucket is empty, so this calls the two official functions it uses for the full range
    (range [0, 150] leaves the data unchanged), giving identical "MR-full-*" numbers.
    """
    by_qid = {p["qid"]: p for p in preds}
    out = {}
    for name, keep in SUBSETS.items():
        gt = [a for a in anns if keep(a)]
        sub = [by_qid[a["qid"]] for a in gt]
        ap, r1 = compute_mr_ap(sub, gt), compute_mr_r1(sub, gt)
        out[name] = {"MR-full-R1@0.5": r1["0.5"], "MR-full-R1@0.7": r1["0.7"],
                     "MR-full-mAP@0.5": ap["0.5"], "MR-full-mAP@0.75": ap["0.75"],
                     "MR-full-mAP": ap["average"], "n": len(gt)}
    return out


def main():
    table = {}
    for split in ("val", "test"):
        anns = load_annotations(split)
        rows = {}
        for label, d in METHODS:
            path = RESULTS / d / f"{split}_preds.jsonl"
            if path.exists():
                rows[label] = evaluate(read_preds(path), anns)
        if split == "val":
            rows["Moment-DETR (repo sample val preds)"] = evaluate(
                read_preds(REPO / "standalone_eval" / "sample_val_preds.jsonl"), anns)
        else:
            rows["Moment-DETR (paper, avg of 5 runs)"] = {"all": PAPER_TEST}
        table[split] = rows

    lines = ["# Moment retrieval results (official QVHighlights eval)", "",
             "Baselines were tuned on train only. The Pointer RNN checkpoint was chosen by "
             "val R1@0.5, so its val numbers are slightly optimistic; test is untouched by "
             "every method.", ""]
    for split, rows in table.items():
        for subset in SUBSETS:
            n = next(r[subset]["n"] for r in rows.values() if subset in r)
            lines += [f"## {split} — {subset} queries (n={n})", "",
                      "| Method | " + " | ".join(HEADERS) + " |",
                      "|---|" + "---|" * len(HEADERS)]
            for label, r in rows.items():
                if subset in r:
                    lines.append(f"| {label} | " + " | ".join(f"{r[subset][k]:.2f}"
                                                            for k in METRICS) + " |")
            lines.append("")
    (RESULTS / "results_table.md").write_text("\n".join(lines), encoding="utf-8")
    with open(RESULTS / "results_table.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
