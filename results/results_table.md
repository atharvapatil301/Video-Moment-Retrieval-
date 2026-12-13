# Moment retrieval results (official QVHighlights eval)

Baselines were tuned on train only. The Pointer RNN checkpoint was chosen by val R1@0.5, so its val numbers are slightly optimistic; test is untouched by every method.

## val — all queries (n=1550)

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 24.19 | 14.45 | 39.10 | 24.65 | 24.46 |
| Logistic regression | 37.94 | 24.39 | 46.28 | 30.15 | 29.61 |
| Boosting | 49.81 | 31.68 | 53.15 | 34.81 | 33.85 |
| Pointer RNN | 54.52 | 40.45 | 47.36 | 34.19 | 34.20 |
| Pointer RNN + proposals | 54.52 | 40.45 | 58.49 | 43.27 | 42.57 |
| Moment-DETR (repo sample val preds) | 53.94 | 34.84 | 54.96 | 31.01 | 32.20 |

## val — single queries (n=1020)

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 27.84 | 18.24 | 48.15 | 32.65 | 31.77 |
| Logistic regression | 40.29 | 28.63 | 56.07 | 39.00 | 37.55 |
| Boosting | 54.71 | 37.84 | 65.50 | 45.12 | 43.34 |
| Pointer RNN | 59.22 | 46.37 | 60.52 | 45.00 | 44.75 |
| Pointer RNN + proposals | 59.22 | 46.37 | 70.05 | 54.06 | 52.83 |
| Moment-DETR (repo sample val preds) | 57.94 | 41.08 | 66.41 | 40.85 | 41.19 |

## val — multi queries (n=530)

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 17.17 | 7.17 | 21.69 | 9.28 | 10.39 |
| Logistic regression | 33.40 | 16.23 | 27.43 | 13.12 | 14.32 |
| Boosting | 40.38 | 19.81 | 29.39 | 14.95 | 15.60 |
| Pointer RNN | 45.47 | 29.06 | 22.03 | 13.37 | 13.90 |
| Pointer RNN + proposals | 45.47 | 29.06 | 36.25 | 22.51 | 22.83 |
| Moment-DETR (repo sample val preds) | 46.23 | 22.83 | 32.94 | 12.07 | 14.91 |

## test — all queries (n=1542)

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 25.36 | 14.33 | 40.34 | 25.78 | 25.46 |
| Logistic regression | 36.71 | 22.70 | 46.27 | 30.11 | 29.74 |
| Boosting | 47.67 | 29.05 | 52.43 | 34.09 | 33.57 |
| Pointer RNN | 54.99 | 39.62 | 47.73 | 33.09 | 33.34 |
| Pointer RNN + proposals | 54.99 | 39.62 | 59.17 | 43.09 | 42.52 |
| Moment-DETR (paper, avg of 5 runs) | 52.89 | 33.02 | 54.82 | 29.40 | 30.73 |

## test — single queries (n=1031)

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 29.19 | 18.04 | 49.06 | 33.83 | 32.68 |
| Logistic regression | 39.57 | 26.58 | 55.61 | 38.90 | 37.64 |
| Boosting | 52.09 | 34.63 | 64.15 | 44.13 | 42.89 |
| Pointer RNN | 59.55 | 46.27 | 60.43 | 43.70 | 43.56 |
| Pointer RNN + proposals | 59.55 | 46.27 | 70.40 | 54.05 | 52.71 |

## test — multi queries (n=511)

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 17.61 | 6.85 | 22.77 | 9.55 | 10.88 |
| Logistic regression | 30.92 | 14.87 | 27.44 | 12.39 | 13.82 |
| Boosting | 38.75 | 17.81 | 28.79 | 13.84 | 14.78 |
| Pointer RNN | 45.79 | 26.22 | 22.13 | 11.67 | 12.73 |
| Pointer RNN + proposals | 45.79 | 26.22 | 36.52 | 20.98 | 21.95 |
