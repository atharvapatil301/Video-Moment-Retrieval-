"""SlowFast features for a new video, made the same way as the QVHighlights features.

QVHighlights SlowFast features come from the HERO feature extractor
(github.com/linjieli222/HERO_Video_Feature_Extractor, MIT): SlowFast 8x8 R50 with the original
Caffe2 Kinetics-400 weights, one 2304-dim feature per 2-second clip. This file reproduces that
recipe and uses the SlowFast model code bundled in the HERO repo:
  - decode at 30 fps, scale the shorter side to 224, center crop 224x224, RGB
  - pad the last frames by repeating the last frame, cut into 2-second clips (60 frames)
  - per clip, sample 32 frames over a span of 64 * floor(source fps) / 30 frames, as HERO does;
    the slow pathway takes 8 of them (alpha = 4)
  - scale to [0, 1], normalize with mean 0.45 and std 0.225
  - global average pool of each pathway's last stage, concatenated slow (2048) then fast (256)

Setup (once, from the folder that contains repo/):
  git clone https://github.com/linjieli222/HERO_Video_Feature_Extractor.git third_party/hero
  curl -L -o cache/slowfast/SLOWFAST_8x8_R50.pkl \\
      https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl
  pip install fvcore simplejson
Set HERO_DIR to use another location for the clone.
"""
import math
import os
import sys
import types
from pathlib import Path

import ffmpeg
import numpy as np
import torch

from repo.src.data import CACHE_DIR, REPO_ROOT

HERO_DIR = Path(os.environ.get("HERO_DIR", REPO_ROOT.parent / "third_party" / "hero"))
SLOWFAST_CKPT = CACHE_DIR / "slowfast" / "SLOWFAST_8x8_R50.pkl"
CFG_FILE = HERO_DIR / "slowfast" / "configs" / "Kinetics" / "c2" / "extract_SLOWFAST_8x8_R50.yaml"
TARGET_FPS, SIZE, CLIP_SEC = 30, 224, 2
MEAN, STD = 0.45, 0.225


def _import_slowfast():
    sys.path.insert(0, str(HERO_DIR / "slowfast"))
    # head_helper imports detectron2 only for the detection head, which feature extraction never
    # uses; torchvision's RoIAlign is the same op, so register it under that name instead.
    if "detectron2" not in sys.modules:
        from torchvision.ops import RoIAlign
        d2, layers = types.ModuleType("detectron2"), types.ModuleType("detectron2.layers")
        layers.ROIAlign = RoIAlign
        d2.layers = layers
        sys.modules.update({"detectron2": d2, "detectron2.layers": layers})
    from slowfast.config.defaults import get_cfg
    from slowfast.models.video_model_builder import SlowFastModel
    from slowfast.utils.checkpoint import load_checkpoint
    return get_cfg, SlowFastModel, load_checkpoint


class SlowFastExtractor:
    def __init__(self, device="cpu"):
        get_cfg, SlowFastModel, load_checkpoint = _import_slowfast()
        cfg = get_cfg()
        cfg.merge_from_file(str(CFG_FILE))
        cfg.NUM_GPUS = 0
        self.cfg, self.device = cfg, device
        model = SlowFastModel(cfg)
        load_checkpoint(str(SLOWFAST_CKPT), model, data_parallel=False, optimizer=None,
                        inflation=False, convert_from_caffe2=True)
        self.model = model.eval().to(device)

    def _decode(self, video_path):
        probe = ffmpeg.probe(video_path)
        vs = next(s for s in probe["streams"] if s["codec_type"] == "video")
        h, w = int(vs["height"]), int(vs["width"])
        num, den = (vs["avg_frame_rate"].split("/") + ["1"])[:2]
        src_fps = math.floor(float(num) / float(den))
        try:
            duration = float(vs["duration"])
        except (KeyError, ValueError):
            duration = float(probe["format"]["duration"])
        oh, ow = (int(h * SIZE / w), SIZE) if h >= w else (SIZE, int(w * SIZE / h))
        x, y = int((ow - SIZE) / 2.0), int((oh - SIZE) / 2.0)
        out, _ = (ffmpeg.input(video_path).filter("fps", fps=TARGET_FPS)
                  .filter("scale", ow, oh).crop(x, y, SIZE, SIZE)
                  .output("pipe:", format="rawvideo", pix_fmt="rgb24")
                  .run(capture_stdout=True, quiet=True))
        frames = torch.from_numpy(np.frombuffer(out, np.uint8).reshape(-1, SIZE, SIZE, 3).copy())
        return frames, src_fps, duration

    def _clips(self, frames, src_fps, duration):
        """HERO's Preprocessing for 3d models: (n_clips, 32, H, W, 3) uint8."""
        n = TARGET_FPS - len(frames) % TARGET_FPS
        if n != TARGET_FPS:
            frames = torch.cat([frames, frames[-1:].repeat(n, 1, 1, 1)])
        secs = frames.view(-1, TARGET_FPS, SIZE, SIZE, 3)
        n = CLIP_SEC - len(secs) % CLIP_SEC
        if n != CLIP_SEC:
            secs = torch.cat([secs, secs[-1:].repeat(n, 1, 1, 1, 1)])
        clips = secs.view(-1, CLIP_SEC * TARGET_FPS, SIZE, SIZE, 3)
        if duration > 0:
            clips = clips[:int(math.ceil(duration / CLIP_SEC))]
        nf, rate = self.cfg.DATA.NUM_FRAMES, self.cfg.DATA.SAMPLING_RATE
        clip_size = nf * rate * src_fps / TARGET_FPS
        # HERO's get_start_end_idx with clip_idx 0 of 1 clip: start at 0. Note the span uses
        # the source fps while indexing 30 fps frames; kept as is to match the dataset.
        idx = torch.linspace(0, clip_size - 1, nf)
        idx = torch.clamp(idx, 0, clips.shape[1] - 1).long()
        return clips.index_select(1, idx)

    @torch.no_grad()
    def encode_video(self, video_path, bsz=8):
        """(n_clips, 2304) float32 numpy array, not normalized (like the dataset .npz files)."""
        clips = self._clips(*self._decode(video_path))
        alpha = self.cfg.SLOWFAST.ALPHA
        feats = []
        for i in range(0, len(clips), bsz):
            fast = clips[i:i + bsz].float().permute(0, 4, 1, 2, 3).to(self.device)  # B C T H W
            fast = (fast / 255.0 - MEAN) / (STD + 1e-8)
            slow = fast.index_select(2, torch.linspace(0, fast.shape[2] - 1,
                                                       fast.shape[2] // alpha).long()
                                     .to(self.device))
            feats.append(self.model([slow, fast]).float().cpu())
        return torch.cat(feats).numpy()
