# Cascade over 5 seeds and the control (test split)

Each row is mean ± std over 5 seeds. Cascade and control route the 50% most confident queries (threshold from val) to the first model.

## greedy

| | R1@0.5 | R1@0.7 | mAP@0.5 | mAP |
|---|---|---|---|---|
| CLIP-only alone | 52.36 ± 1.30 | 37.29 ± 0.66 | 45.37 ± 1.25 | 30.40 ± 0.65 |
| Full alone | 54.15 ± 0.91 | 39.14 ± 0.70 | 46.73 ± 0.84 | 32.86 ± 0.57 |
| Cascade (CLIP-only -> full) | 55.37 ± 1.05 | 39.91 ± 0.93 | 47.99 ± 1.07 | 33.18 ± 0.75 |
| Control (full -> full) | 55.24 ± 1.01 | 40.39 ± 1.09 | 47.72 ± 1.10 | 33.82 ± 0.92 |

## proposals

| | R1@0.5 | R1@0.7 | mAP@0.5 | mAP |
|---|---|---|---|---|
| CLIP-only alone | 52.36 ± 1.30 | 37.29 ± 0.66 | 54.98 ± 0.96 | 37.57 ± 0.72 |
| Full alone | 54.15 ± 0.91 | 39.14 ± 0.70 | 58.24 ± 0.71 | 41.87 ± 0.52 |
| Cascade (CLIP-only -> full) | 55.37 ± 1.05 | 39.91 ± 0.93 | 58.00 ± 0.80 | 40.93 ± 0.62 |
| Control (full -> full) | 55.24 ± 1.01 | 40.39 ± 1.09 | 58.77 ± 0.86 | 42.49 ± 0.73 |

Queries sent to the first model: cascade 49.02 ± 1.48%, control 47.38 ± 1.54%

## Oracle check, CLIP-only seed i vs full seed i (% of test queries)

| | mean ± std |
|---|---|
| both | 38.72 ± 0.55 |
| only_clip | 13.64 ± 0.76 |
| only_full | 15.43 ± 1.14 |
| neither | 32.20 ± 1.18 |
| oracle_R1@0.5 | 67.80 ± 1.18 |
