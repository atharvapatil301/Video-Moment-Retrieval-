"""Find moments in your own video with the confidence cascade.

For each query:
  1. Extract CLIP features of the video (cheap, always needed) and of the query.
  2. Run the CLIP-only pointer RNN.
  3. If its confidence (P(start) * P(end) of its top window) is at or above the threshold,
     return its answer. SlowFast is never computed for this query.
  4. Otherwise extract SlowFast features (once per video, only if some query needs them) and
     return the answer of the full SlowFast + CLIP pointer RNN.

The default threshold is the median CLIP-only confidence on the val split, so about half of
the queries skip SlowFast (test split: 49%, with R1@0.5 55.4 vs 54.2 for the full model alone).

Features are made the same way as the QVHighlights features: CLIP ViT-B/32 with the official
run_on_video code, SlowFast with repo/src/slowfast_features.py. --check verifies this on the
example video shipped with Moment-DETR, whose official features are in the dataset.

Runs on an NVIDIA GPU (CUDA), an Apple GPU (MPS) or the CPU, picked in that order.

Needs ffmpeg on the PATH, the two pointer RNN checkpoints (cache/pointer_rnn_best.pt and
cache/pointer_rnn_cliponly.pt), and the SlowFast setup described in slowfast_features.py.

Usage (from the folder that contains repo/):
  python -m repo.src.predict_video --video my.mp4 --query "a man throws a ball to his dog"
  python -m repo.src.predict_video --video my.mp4 --query "first" --query "second" --out p.json
  python -m repo.src.predict_video --video my.mp4 --query "..." --mode full   # always SlowFast
  python -m repo.src.predict_video --check                                   # verify features
"""
import argparse
import json
import sys
import time

import ffmpeg
import numpy as np
import torch

from repo.src.cascade import load_preds
from repo.src.data import (CACHE_DIR, CLIP_LEN, FEAT_DIR, REPO, RESULTS_DIR, l2_normalize,
                           load_query_feats, load_video_feats)
from repo.src.models.pointer_rnn import PointerRNN
from repo.src.train_pointer import add_proposals

sys.path.insert(0, str(REPO))  # the official Moment-DETR repo, for run_on_video
from run_on_video import clip  # noqa: E402
from run_on_video.data_utils import ClipFeatureExtractor  # noqa: E402

CKPT_CLIP_ONLY = CACHE_DIR / "pointer_rnn_cliponly.pt"
CKPT_FULL = CACHE_DIR / "pointer_rnn_best.pt"
# a local copy of the CLIP weights (used in the Docker image); otherwise CLIP downloads them
CLIP_WEIGHTS = CACHE_DIR / "clip" / "ViT-B-32.pt"
MAX_TRAIN_CLIPS = 75  # QVHighlights videos are at most 150 s
EXAMPLE_VIDEO = REPO / "run_on_video" / "example" / "RoripwjYFp8_60.0_210.0.mp4"
EXAMPLE_QID, EXAMPLE_GT = 8056, (106, 122)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_threshold():
    """Median CLIP-only confidence on val: about half of the queries skip SlowFast."""
    preds = load_preds(RESULTS_DIR / "pointer_rnn_cliponly" / "val_preds.jsonl")
    return float(np.median([p["pred_relevant_windows"][0][2] for p in preds.values()]))


def fmt(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def load_model(path, v_dim, device):
    ckpt = torch.load(path, map_location=device)
    model = PointerRNN(v_dim=v_dim, dropout=ckpt["args"]["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


class CascadePredictor:
    def __init__(self, device=None, threshold=None):
        self.device = device or pick_device()
        self.threshold = default_threshold() if threshold is None else threshold
        self.clip = ClipFeatureExtractor(framerate=1 / CLIP_LEN, size=224, centercrop=True,
                                         model_name_or_path=str(CLIP_WEIGHTS) if CLIP_WEIGHTS.is_file()
                                         else "ViT-B/32", device=str(self.device))
        self.cheap = load_model(CKPT_CLIP_ONLY, 512, self.device)
        self.full = load_model(CKPT_FULL, 2816, self.device)
        self._slowfast = None  # loaded the first time a query needs it

    @property
    def slowfast(self):
        if self._slowfast is None:
            from repo.src.slowfast_features import SlowFastExtractor
            self._slowfast = SlowFastExtractor(device=self.device)
        return self._slowfast

    def clip_video(self, video):
        return self.clip.encode_video(str(video)).float().cpu().numpy()

    @torch.no_grad()
    def clip_text(self, queries):
        tok = clip.tokenize(queries, context_length=77).to(self.device)
        return self.clip.clip_extractor.encode_text(tok)["pooler_output"].float().cpu().numpy()

    @torch.no_grad()
    def _run(self, model, v, q):
        """v (T, D) features, q (n, 512) queries -> (greedy windows, windows with proposals)."""
        n = len(q)
        clips = torch.from_numpy(v).float().unsqueeze(0).expand(n, -1, -1).contiguous()
        clips, query = clips.to(self.device), torch.from_numpy(q).float().to(self.device)
        lengths = torch.full((n,), len(v), dtype=torch.long, device=self.device)
        greedy = model.decode(clips, query, lengths)
        extra = model.first_window_proposals(clips, query, lengths)
        return greedy, [add_proposals(g, e) for g, e in zip(greedy, extra)]

    def route(self, clip_v, q, get_slowfast, mode="cascade"):
        """The cascade on precomputed features.

        clip_v: (T, 512) normalized CLIP video features; q: (n, 512) normalized queries;
        get_slowfast: called with no arguments only if some query needs the full model, returns
        (T', 2304) raw SlowFast features. Returns, per query, (windows as clip indices,
        "full" or "clip_only", CLIP-only confidence), and the SlowFast time (0 if skipped).
        """
        greedy, wins = self._run(self.cheap, clip_v, q)
        conf = [g[0][2] for g in greedy]
        if mode == "clip":
            use_full = [False] * len(q)
        elif mode == "full":
            use_full = [True] * len(q)
        else:
            use_full = [c < self.threshold for c in conf]
        sf_time = 0.0
        if any(use_full):
            t = time.time()
            sf = get_slowfast()
            sf_time = time.time() - t
            n = min(len(sf), len(clip_v))  # the two extractors can differ by one clip
            full_v = np.concatenate([l2_normalize(sf[:n]), clip_v[:n]], axis=1)
            idx = [i for i, u in enumerate(use_full) if u]
            _, full_wins = self._run(self.full, full_v, q[idx])
            for i, w in zip(idx, full_wins):
                wins[i] = w
        return ([(wins[i], "full" if use_full[i] else "clip_only", conf[i])
                 for i in range(len(q))], sf_time)

    def predict(self, video, queries, mode="cascade"):
        """mode: cascade, clip (CLIP-only model always) or full (full model always)."""
        duration = float(ffmpeg.probe(str(video))["format"]["duration"])
        t = time.time()
        clip_v = l2_normalize(self.clip_video(video))
        q = l2_normalize(self.clip_text(queries))
        timing = {"clip_features_s": time.time() - t}
        answers, timing["slowfast_features_s"] = self.route(
            clip_v, q, lambda: self.slowfast.encode_video(str(video)), mode)
        results = []
        for text, (wins, model, conf) in zip(queries, answers):
            windows = [[st * CLIP_LEN, min((ed + 1) * CLIP_LEN, duration), round(sc, 4)]
                       for st, ed, sc in wins]
            results.append({"query": text, "model": model, "clip_only_confidence": round(conf, 4),
                            "pred_relevant_windows": windows})
        return {"video": str(video), "duration": duration, "n_clips": len(clip_v),
                "threshold": round(self.threshold, 4), "mode": mode,
                "timing": {k: round(v, 2) for k, v in timing.items()}, "results": results}


def cosine_rows(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def check(predictor, min_cos=0.99):
    """Extract features of the Moment-DETR example video and compare with the dataset."""
    vid = EXAMPLE_VIDEO.stem
    print(f"Device: {predictor.device}\nChecking against the dataset features of {vid}")
    ok = True
    clip_v = predictor.clip_video(EXAMPLE_VIDEO)
    sf = predictor.slowfast.encode_video(str(EXAMPLE_VIDEO))
    for name, new in (("clip", clip_v), ("slowfast", sf)):
        ref = np.load(FEAT_DIR / f"{name}_features" / f"{vid}.npz")["features"].astype(np.float32)
        c = cosine_rows(new, ref)
        good = len(new) == len(ref) and c.min() >= min_cos
        ok &= good
        print(f"  {name:9s} clips {len(new)} vs {len(ref)}, cosine mean {c.mean():.4f} "
              f"min {c.min():.4f}  {'OK' if good else 'MISMATCH'}")
    q_new = predictor.clip_text([json.loads(l)["query"] for l in
                                 open(EXAMPLE_VIDEO.parent / "queries.jsonl")])[0]
    c = float(cosine_rows(q_new[None], load_query_feats(EXAMPLE_QID, normalize=False)[None])[0])
    good = c >= min_cos
    ok &= good
    print(f"  text      cosine {c:.4f}  {'OK' if good else 'MISMATCH'}")

    # the full model should give the same top window on extracted and on dataset features
    n = min(len(sf), len(clip_v))
    new = np.concatenate([l2_normalize(sf[:n]), l2_normalize(clip_v[:n])], axis=1)
    q = load_query_feats(EXAMPLE_QID)[None]
    top = [predictor._run(predictor.full, v, q)[0][0][0] for v in (load_video_feats(vid), new)]
    (s0, e0, p0), (s1, e1, p1) = top
    good = (s0, e0) == (s1, e1)
    ok &= good
    print(f"  full model top window: dataset {s0 * 2}-{(e0 + 1) * 2} s ({p0:.3f}), extracted "
          f"{s1 * 2}-{(e1 + 1) * 2} s ({p1:.3f}), true {EXAMPLE_GT[0]}-{EXAMPLE_GT[1]} s  "
          f"{'OK' if good else 'MISMATCH'}")
    print("All checks passed." if ok else "Some checks failed: features differ from the dataset.")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video")
    ap.add_argument("--query", action="append", help="repeat for more queries")
    ap.add_argument("--mode", choices=["cascade", "clip", "full"], default="cascade")
    ap.add_argument("--threshold", type=float, help="CLIP-only confidence needed to skip "
                    "SlowFast (default: median on val)")
    ap.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--top_k", type=int, default=5, help="windows to print per query")
    ap.add_argument("--out", help="optional path to save predictions as JSON")
    ap.add_argument("--check", action="store_true", help="verify features on the example video")
    args = ap.parse_args()
    if not args.check and not (args.video and args.query):
        ap.error("give --video and at least one --query, or --check")

    device = torch.device(args.device) if args.device else None
    predictor = CascadePredictor(device=device, threshold=args.threshold)
    if args.check:
        sys.exit(0 if check(predictor) else 1)

    out = predictor.predict(args.video, args.query, mode=args.mode)
    print(f"Video: {args.video} ({fmt(out['duration'])}, {out['n_clips']} clips) "
          f"on {predictor.device}, mode {args.mode}")
    if out["n_clips"] > MAX_TRAIN_CLIPS:
        print(f"Note: the models were trained on videos up to {MAX_TRAIN_CLIPS * CLIP_LEN} s, so "
              "longer videos are outside what they have seen.")
    sf_s = out["timing"]["slowfast_features_s"]
    print(f"CLIP features {out['timing']['clip_features_s']:.1f} s, SlowFast "
          + (f"{sf_s:.1f} s" if sf_s else "skipped"))
    for r in out["results"]:
        w = r["pred_relevant_windows"]
        print(f"\nQuery: {r['query']}")
        print(f"  Best moment: {fmt(w[0][0])} - {fmt(w[0][1])}")
        how = ("CLIP-only model (confident)" if r["model"] == "clip_only" else
               "full SlowFast + CLIP model") if args.mode == "cascade" else r["model"]
        print(f"  Answered by: {how}; CLIP-only confidence {r['clip_only_confidence']:.3f}, "
              f"threshold {out['threshold']:.3f}")
        print("  Ranked windows (start - end, score; scores above 1 are greedy answers):")
        for st, ed, sc in w[:args.top_k]:
            print(f"    {fmt(st)} - {fmt(ed)}   {sc:.3f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
