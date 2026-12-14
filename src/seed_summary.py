"""Mean and standard deviation of the pointer RNN over 5 seeds, as the QVHighlights paper
reports for Moment-DETR ("standard deviation of 5 runs with different random seeds").

Seed 0 is the main run (results/pointer_rnn, results/pointer_rnn_proposals); seeds 1-4 come
from `python -m repo.src.train_pointer --seed_run --seed N`.

Usage (from the folder that contains repo/):  python -m repo.src.seed_summary
"""
import json

import numpy as np

from repo.src.data import RESULTS_DIR

SEEDS_DIR = RESULTS_DIR / "pointer_rnn_seeds"
METRICS = [("MR-full-R1@0.5", "R1@0.5"), ("MR-full-R1@0.7", "R1@0.7"),
           ("MR-full-mAP@0.5", "mAP@0.5"), ("MR-full-mAP@0.75", "mAP@0.75"),
           ("MR-full-mAP", "mAP")]


def run_dirs(proposals):
    main = RESULTS_DIR / ("pointer_rnn_proposals" if proposals else "pointer_rnn")
    dirs = {0: main}
    for d in sorted(SEEDS_DIR.glob("seed*")):
        dirs[int(d.name[4:])] = d / "proposals" if proposals else d
    return dirs


def load(proposals, split):
    out = {}
    for seed, d in run_dirs(proposals).items():
        f = d / f"{split}_metrics.json"
        if f.exists():
            out[seed] = json.loads(f.read_text())["brief"]
    return out


def main():
    summary, lines = {}, ["# Pointer RNN over random seeds", "",
                          "Mean ± sample standard deviation over the runs listed. "
                          "Checkpoints chosen by val R1@0.5, so val is slightly optimistic.", ""]
    for proposals in (False, True):
        name = "Pointer RNN + proposals" if proposals else "Pointer RNN (greedy)"
        for split in ("val", "test"):
            runs = load(proposals, split)
            key = f"{name} | {split}"
            stats = {}
            for k, label in METRICS:
                v = np.array([runs[s][k] for s in sorted(runs)], dtype=float)
                stats[label] = {"mean": round(v.mean(), 2),
                                "std": round(v.std(ddof=1), 2) if len(v) > 1 else 0.0,
                                "per_seed": dict(zip(map(str, sorted(runs)), v.tolist()))}
            summary[key] = {"seeds": sorted(runs), **stats}
            lines += [f"## {name}, {split} (seeds {sorted(runs)})", "",
                      "| Seed | " + " | ".join(l for _, l in METRICS) + " |",
                      "|---" * (len(METRICS) + 1) + "|"]
            for s in sorted(runs):
                lines.append(f"| {s} | " + " | ".join(f"{runs[s][k]:.2f}" for k, _ in METRICS)
                             + " |")
            lines.append("| **mean ± std** | " + " | ".join(
                f"**{stats[l]['mean']:.2f} ± {stats[l]['std']:.2f}**" for _, l in METRICS) + " |")
            lines.append("")
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    (SEEDS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (SEEDS_DIR / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
