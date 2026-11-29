"""VoiceGuard web demo: record or upload a voice clip, get a verdict.

Run it locally:
    uv run --group demo python app.py        # then open http://localhost:7860

Which model it uses, and where its verdict bands start (set on messy dev copies),
come from calibration.json, written by scripts/calibrate_demo.py. Swapping in
another model = one command, no code changes.
"""

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage data sent to Gradio

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from voiceguard.audio import SAMPLE_RATE, load_audio
from voiceguard.detect import HOP, Calibration, check
from voiceguard.features import DEVICE
from voiceguard.ssl_aasist import load_checkpoint

CAL, SETTINGS = Calibration.load(os.environ.get("VOICEGUARD_CALIBRATION", "calibration.json"))
MAX_SECONDS = 60

model = load_checkpoint(SETTINGS["checkpoint"]).eval().to(DEVICE)

VERDICTS = {
    "likely fake": ("Likely AI-generated",
                    "This voice shows strong signs of being made by AI (text-to-speech or a voice clone)."),
    "uncertain": ("Uncertain",
                  "The signs are mixed. Treat the call or message with care and check another way."),
    "partly fake": ("Part of this clip may be AI-generated",
                    "Most of it sounds real, but one stretch shows strong signs of AI. A real call with a "
                    "cloned sentence inside would look like this. See the timeline."),
    "likely real": ("No strong signs of AI",
                    "This sounds like a real recording to the model. That is not proof: "
                    "new voice generators can fool any detector."),
}
COLOURS = {"likely fake": "#c0392b", "uncertain": "#95a5a6", "likely real": "#27ae60"}


def timeline(report):
    """One bar per 4-second window: above the line = sounds fake, below = sounds real."""
    grey = "#888888"  # readable on light and dark pages
    fig, ax = plt.subplots(figsize=(8, 2.8))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    shown = np.clip(CAL.scale(report.evidence), -1.5, 1.5)  # +1 = like a typical fake
    hop = HOP / SAMPLE_RATE
    ax.bar(report.starts + hop, shown, width=hop * 0.9, color=[COLOURS[b] for b in report.bands])
    if CAL.high > CAL.low:  # the uncertain zone, if dev says there is one
        ax.axhspan(*CAL.scale([CAL.low, CAL.high]), color=COLOURS["uncertain"], alpha=0.2, lw=0)
    ax.axhline(0, color=grey, lw=1)
    ax.set_ylim(-1.6, 1.6)
    ax.set_yticks([-1, 0, 1], ["like a typical\nreal voice", "the line", "like a typical\nAI voice"])
    ax.set_xlabel("time in the clip (seconds)", color=grey)
    ax.tick_params(colors=grey)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grey)
    fig.tight_layout()
    return fig


def analyse(path):
    if not path:
        raise gr.Error("Record or upload a voice clip first.")
    try:
        audio = load_audio(path)
    except Exception:
        raise gr.Error("Couldn't read that file. Try MP3, WAV, M4A, OGG/Opus (WhatsApp) or FLAC.")
    if len(audio) < SAMPLE_RATE:
        raise gr.Error("The clip is shorter than 1 second. Give it at least a few seconds of speech.")
    if np.sqrt(np.mean(audio ** 2)) < 1e-3:
        raise gr.Error("The clip is almost silent. Check the microphone or the file.")

    note = ""
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        audio = audio[: MAX_SECONDS * SAMPLE_RATE]
        note = f" Only the first {MAX_SECONDS} seconds were checked."

    report = check(model, audio, CAL, DEVICE)
    verdict = report.verdict
    if verdict != "likely fake" and report.fake_run >= 2:  # >= ~6 s in a row clearly fake
        verdict = "partly fake"
    title, explanation = VERDICTS[verdict]
    n = len(report.starts)
    details = f"Checked {len(audio) / SAMPLE_RATE:.1f} s of audio in {n} overlapping 4-second window(s).{note}"
    if verdict not in ("likely fake", "partly fake") and report.fake_windows:
        details += (f" **{report.fake_windows} of {n} window(s) lean towards fake**: "
                    "part of the clip may be generated. See the timeline.")
    return f"## {title}\n{explanation}", timeline(report), details


ABOUT = f"""
**How it works.** A large speech model (Meta's XLS-R, 300M parameters) turns the audio into
features, and a graph-attention network (AASIST) judges real vs AI-generated. The clip is
checked 4 seconds at a time; the timeline shows each part.

**How good is it?** Measured results, on lab test sets and on real internet audio, are in
the project's README (link below). Real-world audio is always harder than lab audio: new
voices, microphones and generators.

**Limits.** This is a risk signal, not proof. It will sometimes call a real person fake
(especially with heavy noise, music or unusual recordings) and miss some fakes, especially
from voice generators newer than its training data. It was trained mostly on English.

**If you suspect a voice-clone scam:** don't send money or codes. Hang up and call the
person back on a number you already know, or ask a question only they could answer.

**Privacy.** Your audio is analysed and not kept: VoiceGuard saves nothing, and the
temporary upload is deleted automatically within minutes.

Model: {SETTINGS["label"]}. Code: [github.com/adamkhouryedy2308-eng/voiceguard](https://github.com/adamkhouryedy2308-eng/voiceguard).
"""

with gr.Blocks(title="VoiceGuard", analytics_enabled=False, delete_cache=(300, 600)) as demo:
    gr.Markdown("# VoiceGuard\nIs this voice a real person or AI? Record or upload a clip of speech "
                "(a voice note, a call recording, a video's audio).")
    with gr.Row():
        with gr.Column():
            clip = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Voice clip")
            button = gr.Button("Check this voice", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            details = gr.Markdown()
    examples = sorted(Path("examples").glob("*.wav"))
    if examples:
        gr.Examples([[str(e)] for e in examples], inputs=clip, label="No clip at hand? Try one of these")
    plot = gr.Plot(label="Timeline")
    with gr.Accordion("How it works, how good it is, and its limits", open=False):
        gr.Markdown(ABOUT)
    button.click(analyse, inputs=clip, outputs=[verdict, plot, details])

if __name__ == "__main__":
    demo.launch()
