"""Cascade over 5 seeds, plus the control experiment.

Pairs (seed i of each model, i = 0..4):
  - CLIP-only model alone, mean ± std over its 5 seeds
  - Oracle check for (CLIP-only seed i, full seed i)
  - Cascade: CLIP-only seed i first, full seed i when unsure (skip SlowFast on 50%)
  - Control: full seed (i+1) % 5 first, full seed i when unsure, same 50% routing. This has a
    second model to pick answers from but saves no compute, so it measures how much of the
    cascade's accuracy gain is plain ensembling.

The 50% threshold for each "first" model is the median of its own val confidence, applied
unchanged to test.

Usage (from the folder that contains repo/):  python -m repo.src.cascade_seeds
"""
import json

import numpy as np

from repo.src.cascade import brief, load_preds, top_correct
from repo.src.data import RESULTS_DIR, load_annotations

OUT = RESULTS_DIR / "cascade"
SEEDS = range(5)


def full_dir(s, proposals=False):
    if s == 0:
        return RESULTS_DIR / ("pointer_rnn_proposals" if proposals else "pointer_rnn")
    d = RESULTS_DIR / "pointer_rnn_seeds" / f"seed{s}"
    return d / "proposals" if proposals else d


def cheap_dir(s, proposals=False):
    d = RESULTS_DIR / "pointer_rnn_cliponly" if s == 0 else \
        RESULTS_DIR / "pointer_rnn_cliponly_seeds" / f"seed{s}"
    return d / "proposals" if proposals else d


def conf(d, split):
    return {q: p["pred_relevant_windows"][0][2]
            for q, p in load_preds(d / f"{split}_preds.jsonl").items()}


def route(first, second, anns, split, skip=0.5):
    """first/second: callables proposals -> dir. Returns metrics (greedy and proposals)."""
    t = float(np.quantile(list(conf(first(False), "val").values()), 1 - skip))
    c = conf(first(False), split)
    keep = {q for q, v in c.items() if v >= t}
    out = {"skipped_%": round(100 * sum(a["qid"] in keep for a in anns) / len(anns), 1)}
    for proposals, tag in ((False, "greedy"), (True, "proposals")):
        a_, b_ = (load_preds(f(proposals) / f"{split}_preds.jsonl") for f in (first, second))
        sub = [a_[a["qid"]] if a["qid"] in keep else b_[a["qid"]] for a in anns]
        out[tag] = brief(sub, anns)
    return out


def oracle(cd, fd, anns, split):
    c_, f_ = (load_preds(d / f"{split}_preds.jsonl") for d in (cd, fd))
    c = np.array([top_correct(c_[a["qid"]], a) for a in anns])
    f = np.array([top_correct(f_[a["qid"]], a) for a in anns])
    return {"both": 100 * (c & f).mean(), "only_clip": 100 * (c & ~f).mean(),
            "only_full": 100 * (~c & f).mean(), "neither": 100 * (~c & ~f).mean(),
            "oracle_R1@0.5": 100 * (c | f).mean()}


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    anns = load_annotations("test")
    keys = ["R1@0.5", "R1@0.7", "mAP@0.5", "mAP"]
    rows = {k: {} for k in ("CLIP-only alone", "Full alone", "Cascade (CLIP-only -> full)",
                            "Control (full -> full)")}
    orc = []
    for s in SEEDS:
        for name, d in (("CLIP-only alone", cheap_dir), ("Full alone", full_dir)):
            for tag, prop in (("greedy", False), ("proposals", True)):
                m = brief(list(load_preds(d(s, prop) / "test_preds.jsonl").values()), anns)
                rows[name].setdefault(tag, []).append(m)
        cas = route(lambda p, s=s: cheap_dir(s, p), lambda p, s=s: full_dir(s, p), anns, "test")
        ctl = route(lambda p, s=s: full_dir((s + 1) % 5, p), lambda p, s=s: full_dir(s, p),
                    anns, "test")
        for name, r in (("Cascade (CLIP-only -> full)", cas), ("Control (full -> full)", ctl)):
            for tag in ("greedy", "proposals"):
                rows[name].setdefault(tag, []).append(r[tag])
            rows[name].setdefault("skipped", []).append(r["skipped_%"])
        orc.append(oracle(cheap_dir(s), full_dir(s), anns, "test"))
        print(f"seed {s} done", flush=True)

    lines = ["# Cascade over 5 seeds and the control (test split)", "",
             "Each row is mean ± std over 5 seeds. Cascade and control route the 50% most "
             "confident queries (threshold from val) to the first model.", ""]
    for tag in ("greedy", "proposals"):
        lines += [f"## {tag}", "", "| | " + " | ".join(keys) + " |", "|---" * 5 + "|"]
        for name, r in rows.items():
            lines.append(f"| {name} | " + " | ".join(ms([m[k] for m in r[tag]]) for k in keys)
                         + " |")
        lines.append("")
    lines += ["Queries sent to the first model: cascade "
              + ms(rows["Cascade (CLIP-only -> full)"]["skipped"]) + "%, control "
              + ms(rows["Control (full -> full)"]["skipped"]) + "%", "",
              "## Oracle check, CLIP-only seed i vs full seed i (% of test queries)", "",
              "| | mean ± std |", "|---|---|"]
    for k in orc[0]:
        lines.append(f"| {k} | {ms([o[k] for o in orc])} |")
    (OUT / "cascade_seeds.md").write_text("\n".join(lines) + "\n")
    (OUT / "cascade_seeds.json").write_text(json.dumps({"rows": rows, "oracle": orc}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
