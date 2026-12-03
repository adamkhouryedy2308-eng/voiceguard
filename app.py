"""VoiceGuard web demo: record or upload a voice clip, get a verdict.

Run it locally:
    uv run --group demo python app.py        # then open http://localhost:7860

Visitors can switch between models. Each one comes from a calibration file written
by scripts/calibrate_demo.py: which checkpoint to load, the name shown on the page,
and where its verdict bands start (set on messy dev copies). Files that don't exist
are skipped, so a copy hosted without the published model just shows ours.
Adding a model = one command, no code changes.
"""

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage data sent to Gradio

import gradio as gr
import numpy as np

from voiceguard.audio import SAMPLE_RATE, load_audio
from voiceguard.detect import Calibration, check
from voiceguard.features import DEVICE
from voiceguard.ssl_aasist import load_checkpoint

MODEL_FILES = os.environ.get("VOICEGUARD_MODELS", "calibration_df.json,calibration_run3.json").split(",")
MAX_SECONDS = 60
GITHUB = "https://github.com/adamkhouryedy2308-eng/voiceguard"

# name shown on the page -> (calibration, the loaded model); the first one is the default
MODELS = {}
for path in MODEL_FILES:
    if Path(path).exists():
        cal, settings = Calibration.load(path)
        MODELS[settings["label"]] = (cal, load_checkpoint(settings["checkpoint"]).eval().to(DEVICE))
if not MODELS:
    raise SystemExit(f"No model found ({', '.join(MODEL_FILES)}): run scripts/calibrate_demo.py first.")
DEFAULT = next(iter(MODELS))

# --------------------------------------------------------------------------
# Look: small inline icons (no external requests) and colours for light/dark mode
# --------------------------------------------------------------------------


def icon(paths, size=22):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths}</svg>')


SHIELD = icon('<path d="M12 3l8 4v5c0 5-3.5 8-8 9-4.5-1-8-4-8-9V7z"/><path d="M9 12l2 2 4-4"/>')
ALERT = icon('<path d="M12 4l9 16H3z"/><path d="M12 10v4"/><path d="M12 17v.01"/>')
QUESTION = icon('<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .9-1 1.6"/><path d="M12 17v.01"/>')
CHECK = icon('<circle cx="12" cy="12" r="9"/><path d="M8.5 12l2.5 2.5 4.5-5"/>')
WAVE = icon('<path d="M3 12h2l2-6 3 12 3-9 2 6 2-3h4"/>')
PHONE = icon('<path d="M5 4h4l2 5-2.5 1.5a11 11 0 0 0 5 5L15 13l5 2v4a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2"/>', 16)

CSS = """
.vg-header {display:flex; gap:14px; align-items:center; margin: 4px 0 6px;}
.vg-logo {width:44px; height:44px; border-radius:50%; display:flex; align-items:center; justify-content:center;
          background:#e6f1fb; color:#185fa5; flex:none;}
.dark .vg-logo {background:#0c447c; color:#b5d4f4;}
.vg-title {margin:0; font-size:26px; font-weight:600; line-height:1.2;}
.vg-sub {margin:2px 0 0; opacity:.75;}
.vg-pill {display:inline-block; margin-top:8px; padding:2px 10px; border-radius:999px; font-size:13px;
          background:#faeeda; color:#633806;}
.dark .vg-pill {background:#633806; color:#fac775;}
.vg-steps {display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:8px; margin:14px 0 4px; font-size:14px; opacity:.8;}
@media (max-width: 640px) {.vg-steps {grid-template-columns:1fr;}}
.vg-card {border-radius:14px; padding:18px 20px; border:1px solid;}
.vg-card h2 {display:flex; gap:10px; align-items:center; margin:0 0 6px; font-size:21px; font-weight:600;}
.vg-card p {margin:6px 0 0; line-height:1.5;}
.vg-tip {display:flex; gap:6px; align-items:center; font-size:14px; margin-top:10px !important;}
.vg-red   {background:#fcebeb; border-color:#f09595; color:#791f1f;}
.vg-amber {background:#faeeda; border-color:#ef9f27; color:#633806;}
.vg-green {background:#eaf3de; border-color:#97c459; color:#27500a;}
.vg-empty {background:transparent; border-style:dashed; border-color:#b4b2a9; color:inherit; opacity:.75;}
.dark .vg-red   {background:#501313; border-color:#a32d2d; color:#f7c1c1;}
.dark .vg-amber {background:#412402; border-color:#854f0b; color:#fac775;}
.dark .vg-green {background:#173404; border-color:#3b6d11; color:#c0dd97;}
.vg-timeline {border:1px solid #d3d1c7; border-radius:14px; padding:14px 16px;}
.dark .vg-timeline {border-color:#444441;}
.vg-tl-head {display:flex; justify-content:space-between; font-size:14px; margin-bottom:8px;}
.vg-tl-head span:last-child, .vg-tl-axis, .vg-tl-time {opacity:.65; font-size:12px;}
.vg-tl-body {display:flex; gap:8px;}
.vg-tl-axis {display:flex; flex-direction:column; justify-content:space-between; text-align:right; padding:8px 0;}
.vg-tl-box {position:relative; flex:1; height:140px; display:flex; gap:3px;}
.vg-tl-mid {position:absolute; left:0; right:0; top:50%; border-top:1px solid #888780;}
.vg-slot {position:relative; flex:1; height:100%;}
.vg-bar {position:absolute; left:0; right:0; border-radius:3px;}
.vg-bar-red {background:#e24b4a;} .vg-bar-amber {background:#ba7517;} .vg-bar-green {background:#639922;}
.vg-tl-time {display:flex; justify-content:space-between; margin:4px 0 0 52px;}
.vg-footer {text-align:center; font-size:13px; opacity:.7; margin-top:8px;}
"""

HEADER = f"""
<div class="vg-header">
  <div class="vg-logo">{SHIELD}</div>
  <div>
    <p class="vg-title">VoiceGuard</p>
    <p class="vg-sub">Is this voice a real person or AI? Check a voice note, a call recording or a video's audio.</p>
    <span class="vg-pill">Works best on clear English speech</span>
  </div>
</div>
<div class="vg-steps">
  <div>1. Record or upload a clip</div>
  <div>2. It's checked in seconds</div>
  <div>3. See which parts sound like AI</div>
</div>
"""

SCAM_TIP = f'<p class="vg-tip">{PHONE} Not sure? Don\'t send money or codes. Call back on a number you know.</p>'


def card(colour, symbol, title, body, extra=""):
    return f'<div class="vg-card vg-{colour}"><h2>{symbol}{title}</h2><p>{body}</p>{extra}</div>'


EMPTY = card("empty", WAVE, "Your result will appear here",
             "Record with the microphone or upload a file. It's checked automatically.")


def seconds(spans):
    return ", ".join(f"{a:.0f}–{b:.0f} s" for a, b in spans)


def verdict_card(report):
    fake_spans = report.spans("likely fake")
    if report.verdict == "likely fake":
        return card("red", ALERT, "Likely AI-generated",
                    "This voice shows strong signs of being made by AI (text-to-speech or a voice clone).", SCAM_TIP)
    if report.fake_run >= 2:  # >= ~6 s in a row clearly fake inside an otherwise real-sounding clip
        return card("amber", ALERT, "Part of this clip may be AI-generated",
                    f"Most of it sounds real, but {seconds(fake_spans)} shows strong signs of AI. "
                    "A real call with a cloned sentence inside would look like this.", SCAM_TIP)
    if report.verdict == "uncertain":
        return card("amber", QUESTION, "Uncertain",
                    "The signs are mixed. Treat it with care and check another way.", SCAM_TIP)
    return card("green", CHECK, "No strong signs of AI",
                "This sounds like a real recording to the model, but that isn't proof. It often misses "
                "fakes re-uploaded from social media, made with the newest voice generators, or in "
                "languages other than English.")


LABELS = {"likely fake": "sounds like AI", "uncertain": "uncertain", "likely real": "sounds real"}
BAR = {"likely fake": "red", "uncertain": "amber", "likely real": "green"}


def timeline(report, cal):
    """One bar per 4-second piece, drawn in plain HTML: above the middle line = sounds
    like AI, below = sounds real. Scaled so a full half-height bar = 1.5x as clear as a
    typical AI / real clip on messy dev. Hover a bar to see its time and verdict."""
    bars = []
    for i, (value, b) in enumerate(zip(np.clip(cal.scale(report.evidence), -1.5, 1.5), report.bands)):
        height = max(abs(value) / 1.5 * 50, 1.5)  # % of the box; at least a sliver
        side = f"bottom:50%" if value > 0 else f"top:50%"
        tip = f"{report.starts[i]:.0f}–{report.window_end(i):.0f} s: {LABELS[b]}"
        bars.append(f'<div class="vg-slot" title="{tip}"><div class="vg-bar vg-bar-{BAR[b]}" '
                    f'style="{side}; height:{height:.1f}%"></div></div>')
    end = report.duration
    return f"""
<div class="vg-timeline">
  <div class="vg-tl-head"><span>Timeline</span><span>hover a bar for details</span></div>
  <div class="vg-tl-body">
    <div class="vg-tl-axis"><span>sounds<br>like AI</span><span>sounds<br>real</span></div>
    <div class="vg-tl-box"><div class="vg-tl-mid"></div>{''.join(bars)}</div>
  </div>
  <div class="vg-tl-time"><span>0 s</span><span>{end / 2:.0f} s</span><span>{end:.0f} s</span></div>
</div>"""


def analyse(path, model_name=DEFAULT):
    if not path:
        raise gr.Error("Record or upload a voice clip first.")
    try:
        audio = load_audio(path)
    except Exception:
        raise gr.Error("Couldn't read that file. Try MP3, WAV, M4A, OGG/Opus (WhatsApp) or FLAC.")
    if len(audio) < SAMPLE_RATE:
        raise gr.Error("The clip is shorter than 1 second. Give it a few seconds of speech.")
    if np.sqrt(np.mean(audio ** 2)) < 1e-3:
        raise gr.Error("The clip is almost silent. Check the microphone or the file.")

    note = ""
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        audio = audio[: MAX_SECONDS * SAMPLE_RATE]
        note = f" Only the first {MAX_SECONDS} seconds were checked."

    cal, model = MODELS.get(model_name, MODELS[DEFAULT])
    report = check(model, audio, cal, DEVICE)
    n = len(report.starts)
    details = f"Checked {report.duration:.1f} s of audio in {n} overlapping 4-second piece{'s' * (n > 1)}.{note}"
    if report.verdict != "likely fake" and report.fake_run < 2 and report.fake_windows:
        details += f" {report.fake_windows} of {n} lean towards AI: see the timeline."
    if len(MODELS) > 1:
        details += f" Model: {model_name}."
    return verdict_card(report), timeline(report, cal), details


def reset():
    return EMPTY, "", ""


def recheck(path, model_name):
    """Switching models re-checks the clip already loaded; with no clip there's nothing to do."""
    return analyse(path, model_name) if path else reset()


ABOUT = f"""
**How it works.** A large speech model (Meta's XLS-R, 300M parameters, trained on 128 languages)
turns the audio into features, and a graph-attention network (AASIST) judges real vs AI-generated.
The clip is checked 4 seconds at a time, so the timeline can show *which part* sounds generated.

**Where it works, and where it doesn't.** The detector learned from clean English recordings
and fakes made with older voice generators, and it works best on clear speech. In our tests on
real internet audio it missed many fakes: clips taken from social media (re-compressed, with
music or noise), the newest commercial voices, and other languages. So "No strong signs of AI"
on such a clip means very little.

**How good is it?** Measured results, on lab test sets and on real internet audio, are on
[GitHub]({GITHUB}). Real-world audio is always harder than lab audio.

**Limits.** A risk signal, not proof. It will sometimes call a real person fake (heavy noise,
music, unusual microphones) and miss some fakes. Never decide something important on this alone.

**If you suspect a voice-clone scam:** don't send money or codes. Hang up and call the person
back on a number you already know, or ask something only they would know.

**Privacy.** Your audio is analysed and not kept: VoiceGuard saves nothing, and the temporary
upload is deleted automatically within minutes. No analytics.

**The models.** *Our model (Run 3)* is SSL-AASIST that we trained ourselves on ASVspoof 2019
and ASVspoof 5. The *published model* is the DF model released by its authors (Tak et al.,
2022). It is more accurate on real internet audio, but only after our calibration: with the
threshold its makers would use, it calls about half of real speakers fake. Both use the same
calibration, the same 4-second checks and the same timeline, which are our work.
Available here: {", ".join(MODELS)}.
"""

EXAMPLE_NAMES = {"real_person": "Real person", "ai_voice": "AI voice",
                 "real_call_with_fake_middle": "Call with a cloned middle"}

THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                       font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
                       font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"])

with gr.Blocks(title="VoiceGuard: is this voice real or AI?", analytics_enabled=False,
               delete_cache=(300, 600)) as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column():
            clip = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your clip")
            button = gr.Button("Check this voice", variant="primary")
            model_choice = gr.Radio(list(MODELS), value=DEFAULT, label="Model",
                                    info="Switch to compare: the clip is checked again.",
                                    visible=len(MODELS) > 1)
        with gr.Column():
            verdict = gr.HTML(EMPTY)
            details = gr.Markdown()
    plot = gr.HTML()
    outputs = [verdict, plot, details]
    examples = sorted(Path("examples").glob("*.wav"))
    inputs = [clip, model_choice]
    if examples:
        # Clicking an example fills in the clip, then checks it with the chosen model.
        shown = gr.Examples([[str(e)] for e in examples], inputs=clip, cache_examples=False,
                            label="No clip at hand? Try one", api_visibility="private",
                            example_labels=[EXAMPLE_NAMES.get(e.stem, e.stem) for e in examples])
        shown.load_input_event.then(analyse, inputs=inputs, outputs=outputs, api_visibility="private")
        # Gradio copies example files into its temp folder at start-up but doesn't mark the
        # copies as "keep", so delete_cache would remove them after 10 minutes and the
        # examples would stop working. Mark them as kept.
        for processed in shown.non_none_processed_examples.values():
            clip.keep_in_cache.update(v["path"] for v in processed if isinstance(v, dict) and v.get("path"))
    with gr.Accordion("How it works, where it works, limits and privacy", open=False):
        gr.Markdown(ABOUT)
    gr.HTML(f'<p class="vg-footer">A risk signal, not proof · nothing is saved · '
            f'<a href="{GITHUB}" target="_blank">open source on GitHub</a></p>')

    # Check automatically when a recording stops or an upload finishes, and on the button.
    for event in (button.click, clip.stop_recording, clip.upload):
        event(analyse, inputs=inputs, outputs=outputs, api_visibility="private")
    model_choice.change(recheck, inputs=inputs, outputs=outputs, api_visibility="private")
    clip.clear(reset, outputs=outputs, api_visibility="private")

demo.queue(default_concurrency_limit=1, max_size=20)  # one check at a time; at most 20 waiting

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, footer_links=["gradio", "settings"])
