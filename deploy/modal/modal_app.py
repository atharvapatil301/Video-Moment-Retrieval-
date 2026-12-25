"""Deploy the moment retrieval service on Modal: the API on an NVIDIA T4, the web page on a CPU.

  api  FastAPI app (src/serve/api.py) on a T4. Uploaded videos, their features and query
       embeddings are kept in the Volume "moment-retrieval-data", so a restarted container can
       continue a user's upload -> query -> predict. Each prediction is appended to
       /data/predictions.jsonl (no query text).
  ui   The Gradio page (src/serve/ui.py) on a CPU, calling the api function's URL.

Both run in at most one container: the GPU work is serialized anyway, and the Gradio page keeps
per-session state in memory. Containers stop after 5 idle minutes, so an idle service costs
nothing. Do not scrape /metrics every few seconds: each request keeps the GPU container awake.
Use Modal's dashboard for logs and usage, and the prediction log for the cascade's behaviour.

Setup (once): pip install modal==1.6.4, then `modal setup` (browser login). Using a GPU needs a
payment method on the Modal account; the Starter plan includes monthly free credits.
The weights and code must be in place as for local use (README setup steps 1 to 5).

Deploy (from the folder that contains repo/):
  modal deploy repo/deploy/modal/modal_app.py      # prints the two URLs
  modal serve repo/deploy/modal/modal_app.py       # temporary dev deployment, reloads on edits
"""
from pathlib import Path

import modal

# the folder that contains repo/; only used locally, to build the image (inside the container
# this file is /root/modal_app.py and the image is already built)
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
APP = "/root/app"                           # the same layout inside the container
MD = "moment_detr-main"
EXAMPLE = "RoripwjYFp8_60.0_210.0"
IGNORE = ["**/__pycache__", "**/*.pyc"]

app = modal.App("moment-retrieval")
data = modal.Volume.from_name("moment-retrieval-data", create_if_missing=True)

api_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install_from_requirements(str(ROOT / "repo/deploy/bento/requirements.txt"))
    .env({"PYTHONPATH": APP, "STATE_DIR": "/data", "PREDICTION_LOG": "/data/predictions.jsonl"})
    # weights: the two pointer RNNs (seed 0), CLIP ViT-B/32, SlowFast 8x8 R50
    .add_local_file(ROOT / "cache/pointer_rnn_best.pt", f"{APP}/cache/pointer_rnn_best.pt", copy=True)
    .add_local_file(ROOT / "cache/pointer_rnn_cliponly.pt", f"{APP}/cache/pointer_rnn_cliponly.pt", copy=True)
    .add_local_file(ROOT / "cache/clip/ViT-B-32.pt", f"{APP}/cache/clip/ViT-B-32.pt", copy=True)
    .add_local_file(ROOT / "cache/slowfast/SLOWFAST_8x8_R50.pkl",
                    f"{APP}/cache/slowfast/SLOWFAST_8x8_R50.pkl", copy=True)
    # official Moment-DETR code: CLIP features, eval module, and the example for the check
    .add_local_dir(ROOT / f"{MD}/run_on_video/clip", f"{APP}/{MD}/run_on_video/clip", copy=True,
                   ignore=IGNORE)
    .add_local_file(ROOT / f"{MD}/run_on_video/data_utils.py",
                    f"{APP}/{MD}/run_on_video/data_utils.py", copy=True)
    .add_local_dir(ROOT / f"{MD}/run_on_video/example", f"{APP}/{MD}/run_on_video/example",
                   copy=True)
    .add_local_file(ROOT / f"{MD}/standalone_eval/eval.py", f"{APP}/{MD}/standalone_eval/eval.py",
                    copy=True)
    .add_local_file(ROOT / f"{MD}/standalone_eval/utils.py",
                    f"{APP}/{MD}/standalone_eval/utils.py", copy=True)
    .add_local_file(ROOT / f"{MD}/features/clip_features/{EXAMPLE}.npz",
                    f"{APP}/{MD}/features/clip_features/{EXAMPLE}.npz", copy=True)
    .add_local_file(ROOT / f"{MD}/features/slowfast_features/{EXAMPLE}.npz",
                    f"{APP}/{MD}/features/slowfast_features/{EXAMPLE}.npz", copy=True)
    .add_local_file(ROOT / f"{MD}/features/clip_text_features/qid8056.npz",
                    f"{APP}/{MD}/features/clip_text_features/qid8056.npz", copy=True)
    # SlowFast model code from the HERO feature extractor (MIT)
    .add_local_file(ROOT / "third_party/hero/LICENSE", f"{APP}/third_party/hero/LICENSE", copy=True)
    .add_local_dir(ROOT / "third_party/hero/slowfast/slowfast",
                   f"{APP}/third_party/hero/slowfast/slowfast", copy=True, ignore=IGNORE)
    .add_local_file(ROOT / "third_party/hero/slowfast/configs/Kinetics/c2/extract_SLOWFAST_8x8_R50.yaml",
                    f"{APP}/third_party/hero/slowfast/configs/Kinetics/c2/extract_SLOWFAST_8x8_R50.yaml",
                    copy=True)
    # the cascade threshold is the median CLIP-only confidence on val
    .add_local_file(ROOT / "repo/results/pointer_rnn_cliponly/val_preds.jsonl",
                    f"{APP}/repo/results/pointer_rnn_cliponly/val_preds.jsonl", copy=True)
    # the code last and not copied, so code changes redeploy without rebuilding the image
    .add_local_dir(ROOT / "repo/src", f"{APP}/repo/src", ignore=IGNORE)
)

ui_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")  # cuts the found moment out of the video for the player
    .pip_install("gradio==6.34.0", "httpx==0.29.0", "fastapi==0.162.5")
    .env({"PYTHONPATH": APP})
    .add_local_file(ROOT / "repo/src/serve/__init__.py", f"{APP}/repo/src/serve/__init__.py")
    .add_local_file(ROOT / "repo/src/serve/ui.py", f"{APP}/repo/src/serve/ui.py")
)


def _reload():
    try:
        data.reload()  # see what an earlier container committed
    except Exception as e:  # e.g. a file is still open; the lookup then just misses
        print(f"volume reload skipped: {e}")


@app.function(image=api_image, gpu="T4", volumes={"/data": data}, max_containers=1,
              scaledown_window=300, timeout=900, startup_timeout=600)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def api():
    from repo.src.serve import api as api_module
    from repo.src.serve.core import MomentService

    # created here so that every write is committed to the Volume
    api_module.service = MomentService(on_write=data.commit, on_miss=_reload)
    return api_module.app


@app.function(image=ui_image, max_containers=1, scaledown_window=300, timeout=900)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def ui():
    import os

    os.environ["MOMENT_API"] = api.get_web_url()  # read when ui.py is imported
    import gradio as gr
    from fastapi import FastAPI

    from repo.src.serve import ui as ui_module

    return gr.mount_gradio_app(FastAPI(), ui_module.interface(), path="/",
                               allowed_paths=[str(ui_module.CLIP_DIR)])
