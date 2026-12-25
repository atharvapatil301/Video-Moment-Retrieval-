# Text router test (mean ± std over 5 seed pairs)

Each router predicts whether the CLIP-only model's top window is correct. It is trained on val only. Val numbers use 5-fold out-of-fold scores; test numbers use the router fit on all of val, applied unchanged. The skip threshold always comes from val.

## val

AUC for spotting a correct CLIP-only answer (50 = random)

| Router | AUC |
|---|---|
| conf | 66.59 ± 0.81 |
| text | 55.79 ± 1.86 |
| both | 64.84 ± 0.82 |

Cascade R1@0.5 (greedy) at each skip rate

| Router | skip 40% | skip 50% | skip 60% | skip 70% |
|---|---|---|---|---|
| conf | 55.28 ± 0.73 | 55.80 ± 0.39 | 55.84 ± 0.34 | 55.33 ± 0.57 |
| text | 54.18 ± 1.05 | 54.18 ± 0.98 | 54.09 ± 0.64 | 54.00 ± 0.63 |
| both | 55.25 ± 0.50 | 55.52 ± 0.44 | 55.43 ± 0.51 | 55.21 ± 0.53 |

Cascade at 50% skip

| Router | skipped % | R1@0.5 | R1@0.7 | mAP (greedy) | mAP (proposals) |
|---|---|---|---|---|---|
| conf | 50.00 ± 0.00 | 55.80 ± 0.39 | 41.28 ± 1.07 | 33.59 ± 0.48 | 41.37 ± 0.38 |
| text | 50.00 ± 0.00 | 54.18 ± 0.98 | 39.57 ± 0.97 | 32.30 ± 0.82 | 40.25 ± 0.60 |
| both | 50.00 ± 0.00 | 55.52 ± 0.44 | 41.08 ± 1.33 | 33.30 ± 0.71 | 41.17 ± 0.57 |

## test

AUC for spotting a correct CLIP-only answer (50 = random)

| Router | AUC |
|---|---|
| conf | 68.48 ± 1.29 |
| text | 59.13 ± 1.26 |
| both | 69.26 ± 0.52 |

Cascade R1@0.5 (greedy) at each skip rate

| Router | skip 40% | skip 50% | skip 60% | skip 70% |
|---|---|---|---|---|
| conf | 55.21 ± 0.91 | 55.41 ± 0.98 | 55.55 ± 0.95 | 55.33 ± 0.95 |
| text | 53.32 ± 1.02 | 53.10 ± 0.99 | 53.09 ± 1.15 | 52.94 ± 0.99 |
| both | 55.31 ± 1.00 | 55.36 ± 0.70 | 55.23 ± 0.84 | 54.98 ± 0.61 |

Cascade at 50% skip

| Router | skipped % | R1@0.5 | R1@0.7 | mAP (greedy) | mAP (proposals) |
|---|---|---|---|---|---|
| conf | 49.61 ± 1.28 | 55.41 ± 0.98 | 39.97 ± 0.87 | 33.19 ± 0.71 | 40.93 ± 0.62 |
| text | 49.55 ± 0.49 | 53.10 ± 0.99 | 38.09 ± 0.94 | 31.33 ± 0.67 | 39.56 ± 0.55 |
| both | 50.58 ± 0.64 | 55.36 ± 0.70 | 39.82 ± 1.05 | 32.86 ± 0.53 | 40.70 ± 0.49 |

## Weights in the 'both' router (standardized features)

| Feature | size of coefficient |
|---|---|
| conf | 0.22 ± 0.17 |
| text_pca_norm | 0.15 ± 0.12 |
| word_count | 0.02 ± 0.02 |
| motion_verbs | 0.01 ± 0.01 |

text_pca_norm is the length of the 32 text coefficients taken together. motion_verbs keeps its sign: negative means motion verbs make a correct CLIP-only answer less likely.
