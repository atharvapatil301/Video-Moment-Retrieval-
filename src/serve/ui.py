"""Gradio page for the moment retrieval service. It talks to the FastAPI service over HTTP.

Video names and queries can contain anything, so all of that text is escaped before it goes
into the page.

Run (from the folder that contains repo/), with the API already running:
  python -m repo.src.serve.ui                 # http://localhost:7860
Set MOMENT_API to use an API somewhere other than http://localhost:3000 (bentoml serve).
"""
import os
import subprocess
import tempfile
import uuid
from html import escape
from pathlib import Path

import gradio as gr
import httpx

API = os.environ.get("MOMENT_API", "http://localhost:3000").rstrip("/")
CLIP_DIR = Path(tempfile.gettempdir()) / "moment_clips"
CLIP_DIR.mkdir(exist_ok=True)

CSS = """
.box { border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; }
.box p { margin: 0 0 8px; } .box p:last-child { margin: 0; }
.box .big { font-size: 26px; font-weight: 700; }
.box .text { white-space: pre-wrap; overflow-wrap: anywhere; }
.box .soft { color: #565b61 !important; } .dark .box .soft { color: #b4b9bf !important; }
.good { color: #1c7a47 !important; font-weight: 600; } .bad { color: #c22b38 !important; font-weight: 600; }
.dark .good { color: #58bd87 !important; } .dark .bad { color: #f08088 !important; }
.status { font-size: 17px; margin: 0 0 12px; }
.quote { border-left: 4px solid #8a9096; padding-left: 10px; white-space: pre-wrap; overflow-wrap: anywhere; }
"""

MODES = [("Cascade: SlowFast only when the fast model is unsure (recommended)", "cascade"),
         ("CLIP only: fastest, appearance only", "clip"),
         ("Full: always use SlowFast motion features", "full")]

WAITING = '<p class="status soft">Upload a video to start.</p>'


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def call(method, path, **kw):
    """Call the API. Returns (json, None) or (None, an error message for the page)."""
    try:
        # Modal answers requests longer than 150 s with a 303 to the result, so follow it
        r = httpx.request(method, f"{API}{path}", timeout=600, follow_redirects=True, **kw)
    except httpx.HTTPError as e:
        return None, f"The service at {API} is not reachable ({type(e).__name__})."
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        return None, f"The service said: {detail} (HTTP {r.status_code})."
    return r.json(), None


def cut(video_path, start, end):
    """Cut [start, end] out of the video so the page can play just that moment."""
    out = CLIP_DIR / f"{uuid.uuid4().hex}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(video_path),
           "-t", f"{max(end - start, 0.5):.2f}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-c:a", "aac", "-movflags", "+faststart", str(out)]
    try:
        subprocess.run(cmd, check=True, timeout=120)
    except (subprocess.SubprocessError, OSError):
        return None
    return str(out)


# ---- what the screen shows

def error_html(message):
    return f'<p class="status"><span class="bad">{escape(message)}</span></p>'


def video_status(v):
    note = f'<p class="soft">{escape(v["warning"])}</p>' if v.get("warning") else ""
    return (f'<div class="box"><p class="good">Ready. Ask about any moment in it.</p>'
            f'<p>{escape(v["filename"])}: {mmss(v["duration"])} long, {v["n_clips"]} two-second '
            f'clips. Reading its appearance took {v["clip_features_s"]:.1f} s.</p>{note}</div>')


def explain(r):
    conf, thr = r["clip_only_confidence"], r["threshold"]
    sf = r["timing"]["slowfast_features_s"]
    motion = ("Its motion features were already computed for this video, so this was quick."
              if r["slowfast_cached"] else f"Reading the motion in the video took {sf:.1f} s.")
    if r["mode"] == "clip":
        return "You chose the CLIP-only model. It looks at what the video looks like, not at motion."
    if r["mode"] == "full":
        return f"You chose the full model, which also looks at motion. {motion}"
    if r["answered_by"] == "clip_only":
        return (f'The fast CLIP-only model was <span class="good">confident</span> (confidence '
                f"{conf:.3f}, needed {thr:.3f}), so the slow motion model was skipped.")
    return (f'The fast CLIP-only model was <span class="bad">unsure</span> (confidence {conf:.3f}, '
            f"needed {thr:.3f}), so the full model, which also looks at motion, answered. {motion}")


def result_html(r, shown=1):
    b = r["best_moment"]
    query = r.get("query") or ""
    showing = ("" if shown == 1 else
               f'<p class="soft">The player below shows candidate {shown}, not the best moment.</p>')
    return f"""<div class="box"><p class="soft">Best moment for</p><p class="quote">{escape(query)}</p>
<p class="big">{mmss(b['start'])} to {mmss(b['end'])}</p>
<p>{explain(r)}</p><p class="soft">Answered in {r['timing']['total_s']:.1f} s.</p>{showing}</div>"""


def table(r):
    return [[c["rank"], mmss(c["start"]), mmss(c["end"]), round(c["score"], 3),
             "first answer" if c["source"] == "greedy" else "other candidate"]
            for c in r["candidates"]]


def health_html():
    h, err = call("GET", "/health")
    if err:
        return error_html(err)
    sf = ('<span class="good">ready</span>' if h["slowfast_ready"] else
          '<span class="bad">not set up</span>, so only the CLIP-only model can answer')
    return f"""<div class="box"><p><span class="good">The service is up.</span> It runs on <strong>{escape(h['device'])}</strong>.</p>
<p>SlowFast motion model: {sf}.</p>
<p>Confidence needed to skip SlowFast: {h['threshold']:.3f}</p>
<p>Videos kept: {h['videos_stored']} of {h['max_videos']}. Longest video accepted: {h['max_duration_s']:.0f} s
(the models were trained on videos up to {h['trained_max_duration_s']:.0f} s).</p>
<p class="soft">Up for {h['uptime_s']:.0f} s. API: <a href="{escape(API)}/docs" target="_blank" rel="noopener">{escape(API)}/docs</a></p></div>"""


# ---- what the controls do

def on_upload(path):
    """Send the video to the API. Returns status, video_id, and clears old results."""
    clear = (None, None, gr.update(value=[], visible=False), "")
    if not path:
        return (WAITING, None, *clear)
    yield ('<p class="status"><strong>Reading the video...</strong></p>', None, *clear)
    with open(path, "rb") as f:
        v, err = call("POST", "/videos", files={"file": (Path(path).name, f, "video/mp4")})
    if err:
        yield (error_html(err), None, *clear)
        return
    yield (video_status(v), v["video_id"], *clear)


def on_find(video_id, path, text, mode):
    """Ask the question. Returns result html, last result, clip, table, error."""
    nothing = (gr.update(), None, None, gr.update(value=[], visible=False))
    if not video_id:
        return (*nothing, error_html("Upload a video first, and wait until it says Ready."))
    if not text.strip():
        return (*nothing, error_html("Type what you are looking for first."))
    q, err = call("POST", "/queries", json={"video_id": video_id, "text": text.strip()})
    if err:
        return (*nothing, error_html(err))
    r, err = call("POST", "/predict", json={"query_id": q["query_id"], "mode": mode, "top_k": 10})
    if err:
        return (*nothing, error_html(err))
    r["query"] = r.get("query") or text.strip()  # None if the service restarted in between
    b = r["best_moment"]
    return (result_html(r), r, cut(path, b["start"], b["end"]),
            gr.update(value=table(r), visible=True), "")


def on_pick(r, path, evt: gr.SelectData):
    """Play the candidate the user clicked in the table."""
    if not r:
        return gr.update(), gr.update()
    c = r["candidates"][evt.index[0]]
    return result_html(r, shown=c["rank"]), cut(path, c["start"], c["end"])


def interface():
    with gr.Blocks(title="Find the moment") as demo:
        gr.HTML(f"<style>{CSS}</style>", padding=False)
        gr.Markdown("# Find the moment\n\nUpload a video and describe a moment in it, for example "
                    "*a chef cuts the pizza*. The model finds when it happens.")
        with gr.Tab("Search a video"):
            with gr.Row():
                with gr.Column(min_width=320):
                    video = gr.Video(label="Your video", sources=["upload"], height=320)
                    upload_status = gr.HTML(WAITING, padding=False)
                    text = gr.Textbox(label="What are you looking for?",
                                      placeholder="a man throws a ball to his dog", max_length=300)
                    with gr.Accordion("Which model to use", open=False):
                        mode = gr.Radio(MODES, value="cascade", label=None, show_label=False)
                    find = gr.Button("Find the moment", variant="primary")
                    error = gr.HTML(padding=False)
                with gr.Column(min_width=320):
                    result = gr.HTML(padding=False)
                    clip = gr.Video(label="The moment", interactive=False, height=320)
                    ranked = gr.Dataframe(headers=["Rank", "Start", "End", "Score", "Kind"],
                                          label="Other possible moments (click one to play it)",
                                          interactive=False, visible=False, wrap=True)
            with gr.Accordion("How it works", open=False):
                gr.Markdown(
                    "Two models can answer. A fast one looks only at what each 2-second clip "
                    "*looks like* (CLIP). A slower one also reads *motion* (SlowFast, a 3D CNN). "
                    "The fast model always goes first. If it is confident, its answer is used and "
                    "motion is never computed. If not, the full model answers. On the QVHighlights "
                    "test set this skips the slow model for about half of the questions with no "
                    "loss in accuracy.")
        with gr.Tab("Service") as service_tab:
            health = gr.HTML(padding=False)
            refresh = gr.Button("Refresh")

        video_id, last = gr.State(), gr.State()
        video.change(on_upload, video, [upload_status, video_id, result, clip, ranked, error],
                     show_progress="hidden")
        ask = dict(fn=on_find, inputs=[video_id, video, text, mode],
                   outputs=[result, last, clip, ranked, error])
        find.click(**ask)
        text.submit(**ask)
        ranked.select(on_pick, [last, video], [result, clip])
        service_tab.select(health_html, outputs=health)
        refresh.click(health_html, outputs=health)
        demo.load(health_html, outputs=health)
    return demo


if __name__ == "__main__":
    interface().launch(server_name=os.environ.get("UI_HOST", "127.0.0.1"),
                       server_port=int(os.environ.get("UI_PORT", 7860)),
                       allowed_paths=[str(CLIP_DIR)])
