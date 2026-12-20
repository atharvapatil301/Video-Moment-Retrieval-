"""Train and evaluate the pointer RNN (src/models/pointer_rnn.py) on QVHighlights.

Same features, splits, prediction format and official eval as the baselines:
  - clips: load_video_feats (SlowFast + CLIP, each L2-normalized, 2816 dims), trimmed to
    min(feature length, ceil(duration / 2)) clips, as in the classical models
  - query: load_query_feats (CLIP pooler_output, L2-normalized, 512 dims)
  - targets: clip indices [start1, end1, ..., STOP]; window [s, e] seconds -> (s/2, e/2 - 1)
  - predictions: (st, ed) clips -> [2*st, min(2*(ed+1), duration), score], sorted by score

Usage (from the folder containing repo/):
  python -m repo.src.train_pointer --overfit    # sanity check: overfit 32 train examples
  python -m repo.src.train_pointer              # full training, then val/test eval
"""
import argparse
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from repo.src.data import (CACHE_DIR, CLIP_LEN, REPO, RESULTS_DIR, load_annotations,
                           load_query_feats, load_video_feats)
from repo.src.models.pointer_rnn import PointerRNN

sys.path.insert(0, str(REPO))
from standalone_eval.eval import eval_submission  # noqa: E402

warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate quirk

OUT = RESULTS_DIR / "pointer_rnn"
CKPT = CACHE_DIR / "pointer_rnn_best.pt"
STOP, PAD = -1, -100  # STOP is mapped to position T (the extra memory slot) per batch
SLOWFAST_DIM = 2304  # load_video_feats returns [SlowFast 2304 ; CLIP 512] per clip
VIDEO_COLS = slice(None)  # --clip_only switches this to the CLIP columns only


def v_dim():
    return 2816 - SLOWFAST_DIM if VIDEO_COLS.start == SLOWFAST_DIM else 2816


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- data
def load_split(anns):
    """Per query: clip features (float16 to save memory), query vector, pointer targets."""
    items = []
    for a in anns:
        v = load_video_feats(a["vid"])[:, VIDEO_COLS]  # same clips for both feature sets
        n = min(len(v), int(np.ceil(a["duration"] / CLIP_LEN)))
        tgt = []
        for s, e in sorted(a.get("relevant_windows", [])):
            tgt += [min(int(s // CLIP_LEN), n - 1), min(int(e // CLIP_LEN) - 1, n - 1)]
        items.append({"v": torch.from_numpy(v[:n]).half(),
                      "q": torch.from_numpy(load_query_feats(a["qid"])),
                      "tgt": tgt + [STOP]})
    return items


def collate(batch):
    B, T = len(batch), max(len(b["v"]) for b in batch)
    K = max(len(b["tgt"]) for b in batch)
    clips = torch.zeros(B, T, batch[0]["v"].shape[1])
    targets = torch.full((B, K), PAD, dtype=torch.long)
    for i, b in enumerate(batch):
        clips[i, :len(b["v"])] = b["v"].float()
        targets[i, :len(b["tgt"])] = torch.tensor([T if t == STOP else t for t in b["tgt"]])
    lengths = torch.tensor([len(b["v"]) for b in batch])
    return clips, torch.stack([b["q"] for b in batch]), lengths, targets


def batches(items, bsz, shuffle, rng=None):
    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), bsz):
        yield collate([items[j] for j in order[i:i + bsz]])


# ---------------------------------------------------------------- train / predict
def loss_fn(logits, targets):
    """Sum of cross-entropy over decoder steps, averaged over the batch."""
    ce = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                                     ignore_index=PAD, reduction="sum")
    return ce / targets.shape[0]


def train_epoch(model, opt, items, bsz, device, rng):
    model.train()
    total, n = 0.0, 0
    for clips, q, lengths, targets in batches(items, bsz, True, rng):
        clips, q, lengths, targets = (x.to(device) for x in (clips, q, lengths, targets))
        loss = loss_fn(model(clips, q, lengths, targets), targets)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total, n = total + loss.item() * len(targets), n + len(targets)
    return total / n


def clip_iou(a, b):
    """IoU of two (start, end) clip-index windows, ends inclusive."""
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - max(inter, 0)
    return max(inter, 0) / union


def add_proposals(greedy, extra, top_k=10, nms_thd=0.7):
    """Greedy windows first (score + 1 keeps them on top, so R1 is unchanged), then
    extra candidates by score, skipping any with IoU > nms_thd to a kept window."""
    kept = [(st, ed, 1.0 + sc) for st, ed, sc in sorted(greedy, key=lambda w: -w[2])]
    for st, ed, sc in sorted(extra, key=lambda w: -w[2]):
        if len(kept) >= top_k:
            break
        if all(clip_iou((st, ed), k) <= nms_thd for k in kept):
            kept.append((st, ed, sc))
    return kept


def predict(model, anns, items, device, bsz=128, proposals=False):
    """Greedy decode (optionally plus extra first-window proposals) -> submission dicts
    in the baselines' prediction format."""
    model.eval()
    sub, i = [], 0
    for clips, q, lengths, _ in batches(items, bsz, False):
        clips, q, lengths = clips.to(device), q.to(device), lengths.to(device)
        wins = model.decode(clips, q, lengths)
        if proposals:
            extra = model.first_window_proposals(clips, q, lengths)
            wins = [add_proposals(w, e) for w, e in zip(wins, extra)]
        for w in wins:
            a = anns[i]
            preds = [[float(st * CLIP_LEN), float(min((ed + 1) * CLIP_LEN, a["duration"])),
                      round(sc, 4)] for st, ed, sc in w]
            sub.append({"qid": a["qid"], "query": a["query"], "vid": a["vid"],
                        "pred_relevant_windows": sorted(preds, key=lambda x: -x[2])})
            i += 1
    return sub


def write_eval(model, anns, items, device, out_dir, proposals):
    """Decode val and test with the given model; write predictions and official metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        sub = predict(model, anns[split], items[split], device, proposals=proposals)
        with open(out_dir / f"{split}_preds.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in sub)
        metrics = eval_submission(sub, anns[split], verbose=False)
        with open(out_dir / f"{split}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"== {split} ==  " + "  ".join(f"{k} {v}" for k, v in metrics["brief"].items()))


def eval_only(args, device):
    """Load the saved best checkpoint and evaluate it (no training)."""
    anns = {s: load_annotations(s) for s in ("val", "test")}
    items = {s: load_split(anns[s]) for s in anns}
    ckpt = torch.load(CKPT, map_location=device)
    model = PointerRNN(v_dim=v_dim(), dropout=ckpt["args"]["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"checkpoint epoch {ckpt['epoch']}; proposals={args.proposals}")
    if args.proposals:  # the main run keeps its own folder; other runs use a subfolder
        out = OUT / "proposals" if (args.clip_only or args.seed_run) else \
            OUT.with_name("pointer_rnn_proposals")
    else:
        out = OUT
    write_eval(model, anns, items, device, out, args.proposals)


def brief(sub, anns):
    return eval_submission(sub, anns, verbose=False)["brief"]


# ---------------------------------------------------------------- modes
def overfit(args, device):
    """Sanity check: 32 training examples, no dropout, should reach near-zero loss."""
    anns = load_annotations("train")[:32]
    items = load_split(anns)
    model = PointerRNN(v_dim=v_dim(), dropout=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.overfit_lr, weight_decay=1e-4)
    rng = random.Random(args.seed)
    for step in range(1, args.overfit_steps + 1):
        loss = train_epoch(model, opt, items, 32, device, rng)
        if step % 50 == 0 or step == 1:
            print(f"step {step:4d}  loss {loss:.4f}")
    sub = predict(model, anns, items, device)
    exact = sum(sorted(p[:2] for p in s["pred_relevant_windows"]) == sorted(a["relevant_windows"])
                for s, a in zip(sub, anns))
    print(f"final loss {loss:.4f}; greedy decode reproduces all windows exactly "
          f"for {exact}/32 examples")


def train(args, device):
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.parent.mkdir(exist_ok=True)
    anns = {s: load_annotations(s) for s in ("train", "val", "test")}
    t0 = time.time()
    items = {s: load_split(anns[s]) for s in anns}
    print(f"loaded features in {time.time() - t0:.0f}s; device {device}")

    model = PointerRNN(v_dim=v_dim(), dropout=args.dropout).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(args.seed)
    best, log = -1.0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss = train_epoch(model, opt, items["train"], args.bsz, device, rng)
        t_train = time.time() - t0
        m = brief(predict(model, anns["val"], items["val"], device), anns["val"])
        r1 = m["MR-full-R1@0.5"]
        if r1 > best:
            best = r1
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, CKPT)
        log.append({"epoch": epoch, "train_loss": loss, "train_sec": round(t_train, 1),
                    "epoch_sec": round(time.time() - t0, 1), **m})
        print(f"epoch {epoch:2d}  loss {loss:7.3f}  val R1@0.5 {r1:5.2f}  "
              f"mAP {m['MR-full-mAP']:5.2f}  {t_train:.0f}s train / {time.time() - t0:.0f}s "
              f"total{'  *best*' if r1 == best else ''}", flush=True)
        with open(OUT / "train_log.json", "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    ckpt = torch.load(CKPT, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"\nbest checkpoint: epoch {ckpt['epoch']} (val R1@0.5 {best})")
    write_eval(model, anns, items, device, OUT, proposals=False)
    if args.seed_run or args.clip_only:  # also evaluate with proposals, in a subfolder
        write_eval(model, anns, items, device, OUT / "proposals", proposals=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--eval_only", action="store_true", help="evaluate the saved checkpoint")
    p.add_argument("--proposals", action="store_true",
                   help="with --eval_only: add extra first-window proposals (up to 10)")
    p.add_argument("--overfit_steps", type=int, default=300)
    p.add_argument("--overfit_lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--bsz", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed_run", action="store_true",
                   help="write results to results/pointer_rnn_seeds/seed<N>/ and the checkpoint "
                        "to cache/pointer_rnn_seed<N>.pt, leaving the main run untouched")
    p.add_argument("--clip_only", action="store_true",
                   help="use only the 512 CLIP numbers per clip (no SlowFast); writes to "
                        "results/pointer_rnn_cliponly/ and cache/pointer_rnn_cliponly.pt")
    args = p.parse_args()
    global OUT, CKPT, VIDEO_COLS
    if args.clip_only:
        VIDEO_COLS = slice(SLOWFAST_DIM, None)
        OUT = RESULTS_DIR / "pointer_rnn_cliponly"
        CKPT = CACHE_DIR / "pointer_rnn_cliponly.pt"
    if args.seed_run:
        name = "pointer_rnn_cliponly" if args.clip_only else "pointer_rnn"
        OUT = RESULTS_DIR / f"{name}_seeds" / f"seed{args.seed}"
        CKPT = CACHE_DIR / f"{name}_seed{args.seed}.pt"
    set_seed(args.seed)
    device = get_device()
    if args.overfit:
        overfit(args, device)
    elif args.eval_only:
        eval_only(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
