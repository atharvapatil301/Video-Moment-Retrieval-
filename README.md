# Finding the Right Moment in a Video from a Text Description

CS6140 course project by Atharva Patil.

Given a video and a sentence such as *"the part where the chef adds the garlic"*, the system returns the start and end time of that moment. This task is called **video moment retrieval**. I built it up in steps of increasing complexity and compared each step with the published results of Moment-DETR on the QVHighlights benchmark.

| Run | Method | Training |
|---|---|---|
| 1 | CLIP similarity baseline | None (zero-shot) |
| 2 | Logistic regression per clip | scikit-learn |
| 3 | Gradient boosting per clip, stacked on run 2 | scikit-learn |
| 4 | Pointer RNN encoder decoder | PyTorch |
| 5 | Pointer RNN + extra candidate windows | Same model as run 4 |

## Results (test split)

All numbers come from the official QVHighlights evaluation script. Every setting was tuned on the training split. The pointer RNN checkpoint was chosen by validation R1@0.5, and the test split was used once at the end.

| Method | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP |
|---|---|---|---|---|---|
| CLIP baseline | 25.36 | 14.33 | 40.34 | 25.78 | 25.46 |
| Logistic regression | 36.71 | 22.70 | 46.27 | 30.11 | 29.74 |
| Boosting | 47.67 | 29.05 | 52.43 | 34.09 | 33.57 |
| Pointer RNN, greedy (5 runs) | 54.15 ±0.9 | 39.14 ±0.7 | 46.73 ±0.8 | 32.57 ±0.7 | 32.86 ±0.6 |
| **Pointer RNN + proposals (5 runs)** | **54.15 ±0.9** | **39.14 ±0.7** | **58.24 ±0.7** | **42.28 ±0.7** | **41.87 ±0.5** |
| CLIP, paper [1] | 16.88 | 5.19 | 18.11 | 7.00 | 7.67 |
| Moment-DETR, paper [1] (5 runs) | 52.89 ±2.3 | 33.02 ±1.7 | 54.82 ±1.7 | 29.40 ±1.7 | 30.73 ±1.4 |
| Moment-DETR + ASR pretraining, paper [1] | 59.78 | 40.33 | 60.51 | 35.36 | 36.14 |

Like the paper, the pointer RNN rows are the mean ± standard deviation over 5 runs with seeds 0 to 4. Runs 1 to 3 are single runs. The pointer RNN matches Moment-DETR on R1@0.5 (its 1.3 point lead is inside the paper's ±2.3 spread), clearly beats it on R1@0.7 (+6.1) and on mAP with proposals (+11.1), and varies less between seeds on every metric. Greedy decoding alone is behind on mAP@0.5 because it returns too few windows. Per-seed numbers are in [results/pointer_rnn_seeds/summary.md](results/pointer_rnn_seeds/summary.md). Validation results and a breakdown into single-moment and multi-moment queries are in [results/results_table.md](results/results_table.md).

## The pointer RNN

![Pointer RNN architecture](figures/pointer_rnn_model.png)

The model follows the encoder decoder recipe of Show and Tell [2], but its decoder writes clip positions instead of words.

1. Each 2-second clip (SlowFast 2304 + CLIP 512 features) and the query (CLIP text, 512) are projected to 256 numbers with Linear, LayerNorm and Dropout.
2. Each clip is fused with the query as `[c_t ; q ; c_t * q]`.
3. A bidirectional GRU (256 per direction) reads the clips in order. Its outputs `h_t` are the memory slots, and one learned STOP vector is added as an extra slot.
4. A GRUCell decoder (512) starts from the mean of the memory. At each step it scores every slot with Bahdanau attention [4], `v^T tanh(W1 h_j + W2 s_k)`, and a softmax picks one. This is the pointer network idea [3].
5. The chosen slot's vector is fed back as the next input. The output alternates start, end, start, end and finishes at STOP, for example `[5, 8, 20, 22, STOP]`.

Training uses the sum of cross-entropy over decoder steps with teacher forcing, AdamW (learning rate 1e-4, weight decay 1e-4), batch 32, gradient clipping 1.0, dropout 0.1 and up to 50 epochs. The best checkpoint was epoch 7 in all five seeds, after which the model overfits. Greedy decoding enforces end >= start and puts each new start after the previous end. The proposals mode keeps the greedy windows on top and adds extra first-step candidates up to 10 windows, so R1 does not change. The model has 4.27M parameters.

## Saving compute with a confidence cascade

SlowFast is the expensive feature. I tested whether it can be skipped for easy queries.

1. Compute the CLIP features of the video, which are cheap and always needed.
2. Run a pointer RNN trained on CLIP video features only (3.68M parameters).
3. If its top window score is above a threshold, return its answer and skip SlowFast.
4. Otherwise run the full SlowFast + CLIP pointer RNN.

The threshold is the median confidence on the validation split, so about half of the queries skip SlowFast. To check whether any gain comes from the CLIP-only path itself or just from combining two models, I also ran a **control** that routes between two full models trained with different seeds. All rows are the mean ± std over 5 seeds (test split).

| Method | R1@0.5 | R1@0.7 | mAP (greedy) | mAP (proposals) |
|---|---|---|---|---|
| CLIP-only pointer RNN | 52.36 ±1.3 | 37.29 ±0.7 | 30.40 ±0.7 | 37.57 ±0.7 |
| Full pointer RNN | 54.15 ±0.9 | 39.14 ±0.7 | 32.86 ±0.6 | 41.87 ±0.5 |
| **Cascade (CLIP-only, then full)** | **55.37 ±1.1** | **39.91 ±0.9** | **33.18 ±0.8** | **40.93 ±0.6** |
| Control (full, then full) | 55.24 ±1.0 | 40.39 ±1.1 | 33.82 ±0.9 | 42.49 ±0.7 |

- The cascade skips SlowFast on **49% of test queries** and still matches or beats the full model on R1 and greedy mAP. It loses about 0.9 mAP with proposals.
- The control gains just as much on R1, so the small accuracy gain comes from combining two models. The real benefit of the cascade is the compute it saves.
- An oracle check shows the room left. The two models are both right on 38.7% of queries, only the CLIP-only model is right on 13.6%, and only the full model on 15.4%. A perfect router would reach 67.8 R1@0.5, so a better confidence signal could help a lot.
- The saving is counted in queries. The features here are precomputed, so I did not measure wall-clock time.

Full tables are in [results/cascade/cascade_seeds.md](results/cascade/cascade_seeds.md), and the single-seed sweep over skip rates is in [results/cascade/cascade.md](results/cascade/cascade.md).

## Repository layout

```
repo/
├── README.md
├── requirements.txt          pinned dependencies
├── .gitignore                keeps the dataset, features, cache and venv out of git
├── figures/pointer_rnn_model.png   architecture figure used above
├── src/
│   ├── data.py               loads annotations and precomputed features
│   ├── clip_baseline.py      run 1, plus the shared window-grouping and eval helpers
│   ├── classical.py          runs 2 and 3 (logistic regression and boosting)
│   ├── models/pointer_rnn.py runs 4 and 5 (model, greedy decoding, proposals)
│   ├── train_pointer.py      trains and evaluates the pointer RNN
│   ├── seed_summary.py       mean ± std of the pointer RNN over 5 seeds
│   ├── cascade.py            oracle check and skip-rate sweep (seed 0)
│   ├── cascade_seeds.py      cascade, oracle and control over 5 seeds
│   └── results_table.py      builds results/results_table.md
└── results/                  predictions (*_preds.jsonl) and metrics for every run
    ├── pointer_rnn_seeds/    seeds 1 to 4 and the 5-seed summary (seed 0 is pointer_rnn/)
    ├── pointer_rnn_cliponly/ CLIP-only pointer RNN, seed 0
    ├── pointer_rnn_cliponly_seeds/  CLIP-only seeds 1 to 4
    └── cascade/              cascade, oracle and control results
```

Two large folders are **not part of this repo**. You set them up yourself, next to `repo/`:

```
workspace/
├── repo/                this repository
├── moment_detr-main/    official Moment-DETR repo, with the dataset, eval script and features
├── cache/               built features, fitted models and the RNN checkpoint (created by the scripts)
└── .venv/
```

The code looks for each folder inside `repo/` first and then next to it. To keep them somewhere else, set `MOMENT_DETR_DIR` and `CACHE_DIR` to their paths.

## Setup

The code was developed on an Apple M4 Mac with Python 3.10 and runs on the Mac GPU (MPS) or the CPU. The official repo asks for Python 3.7, PyTorch 1.9 and CUDA 11, which are not available on Apple Silicon, so I used current versions instead. The official evaluation script gives identical numbers with them.

Run every command from the workspace folder that contains `repo/`.

0. Make a workspace folder and clone this repo into it under the name `repo`. The folder must be called `repo`, because the scripts import each other as `repo.src.*`.
   ```
   mkdir workspace && cd workspace
   git clone https://github.com/atharvapatil301/Video-Moment-Retrieval-.git repo
   ```
1. Clone the official Moment-DETR repo next to `repo/`. It holds the QVHighlights annotations and the official evaluation script.
   ```
   git clone https://github.com/jayleicn/moment_detr.git moment_detr-main
   ```
2. Download the precomputed features, `moment_detr_features.tar.gz` (8 GB), from the link in the official README (Google Drive blocks scripted downloads, so use a browser). Extract it inside `moment_detr-main/`, which creates `moment_detr-main/features/`.
   ```
   tar -xzf ~/Downloads/moment_detr_features.tar.gz -C moment_detr-main
   ```
3. Create a virtual environment and install the dependencies.
   ```
   python3.10 -m venv .venv
   .venv/bin/pip install -r repo/requirements.txt
   ```
   Keep `scipy==1.14.1`. Newer scipy wheels fail to load on recent macOS versions.

## Running

The scripts import each other as `repo.src.*`, so run them as modules from the folder that **contains** `repo/`.

| Step | Command | Time on an M4 |
|---|---|---|
| Run 1, CLIP baseline | `python -m repo.src.clip_baseline` | about 1 minute |
| Runs 2 and 3 | `python -m repo.src.classical` | a few minutes |
| Pointer RNN sanity check | `python -m repo.src.train_pointer --overfit` | about 1 minute |
| Run 4, train the pointer RNN | `python -m repo.src.train_pointer` | about 42 minutes |
| Run 5, evaluate with proposals | `python -m repo.src.train_pointer --eval_only --proposals` | about 1 minute |
| Results table | `python -m repo.src.results_table` | under 1 minute |
| Seeds 1 to 4 (repeat for each N) | `python -m repo.src.train_pointer --seed_run --seed N` | about 45 minutes each |
| 5-seed mean ± std | `python -m repo.src.seed_summary` | under 1 minute |
| CLIP-only pointer RNN | `python -m repo.src.train_pointer --clip_only` | about 42 minutes |
| CLIP-only seeds 1 to 4 | `python -m repo.src.train_pointer --clip_only --seed_run --seed N` | about 42 minutes each |
| Cascade sweep and oracle (seed 0) | `python -m repo.src.cascade` | a few minutes |
| Cascade, oracle and control (5 seeds) | `python -m repo.src.cascade_seeds` | a few minutes |

Use the virtual environment's Python (`.venv/bin/python`). Each script writes its predictions and metrics to `results/<run>/`. `--eval_only` on its own reevaluates the saved checkpoint with greedy decoding.

## Notes

- The official evaluation server has shut down, and the authors released the test answers in `data/highlight_test_with_gt.jsonl`. That is why test metrics can be computed locally.
- numpy's matrix multiply on Apple Silicon prints harmless divide or overflow warnings. The results were checked against float64, and the scripts silence these warnings.
- Highlight detection metrics are reported for runs 1 to 3 only. The pointer RNN has no saliency head.

## References

1. J. Lei, T. L. Berg, M. Bansal. QVHighlights: Detecting Moments and Highlights in Videos via Natural Language Queries. NeurIPS 2021. [arXiv:2107.09609](https://arxiv.org/abs/2107.09609). Code and data: [github.com/jayleicn/moment_detr](https://github.com/jayleicn/moment_detr).
2. O. Vinyals, A. Toshev, S. Bengio, D. Erhan. Show and Tell: A Neural Image Caption Generator. CVPR 2015. [arXiv:1411.4555](https://arxiv.org/abs/1411.4555).
3. O. Vinyals, M. Fortunato, N. Jaitly. Pointer Networks. NeurIPS 2015.
4. D. Bahdanau, K. Cho, Y. Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR 2015. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473).

The QVHighlights annotations are licensed CC BY-NC-SA 4.0 and the Moment-DETR code is MIT, see the official repo.
