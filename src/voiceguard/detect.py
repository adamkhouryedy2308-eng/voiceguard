"""Check a whole recording of any length: score it 4 s at a time, then give a verdict.

The models were trained and calibrated on ~4-second clips, so a longer recording is
cut into 4-second windows that overlap by half (a fake part can't hide between two
windows). Each window gets its own score; the recording's verdict uses their average.

Scores are compared in log-odds ("evidence") instead of raw chances. SSL-AASIST's
chances sit extremely close to 0 or 1 (the DF model's line is at 0.9996), so
0.9990 vs 0.9999 is a real difference that raw numbers hide. Log-odds spread them
out: evidence = log(chance of fake / chance of real), 0 = a coin flip.

The verdict has three bands, all set from messy dev copies (never from a test set):
  likely fake  above `high`: at most 1% of messy-dev real clips score this high
  likely real  below `low`:  at most 1% of messy-dev fakes score this low
  uncertain    in between, where dev says the model often gets it wrong
The line (the EER threshold) always sits between low and high.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from voiceguard.audio import LENGTH, SAMPLE_RATE, fix_length

HOP = LENGTH // 2  # windows overlap by half


def window_starts(n_samples, length=LENGTH, hop=HOP):
    """Where each window starts. A short clip is one window (repeat-padded, like in
    training); the last window is pulled back so the end of the clip is covered."""
    if n_samples <= length:
        return [0]
    starts = list(range(0, n_samples - length + 1, hop))
    if starts[-1] + length < n_samples:
        starts.append(n_samples - length)
    return starts


def logit(p):
    """Chance -> log-odds, in float64 so 0.9996 doesn't round to 1."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def score_windows(model, audio, device="cpu", batch_size=8):
    """Evidence of "fake" for every window: logit[spoof] - logit[real], straight from
    the model (no softmax, so nothing gets rounded to exactly 0 or 1)."""
    starts = window_starts(len(audio))
    windows = np.stack([fix_length(audio[s:s + LENGTH]) for s in starts]).astype(np.float32)
    evidence = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            logits = model(torch.from_numpy(windows[i:i + batch_size]).to(device)).cpu().double()
            evidence.append((logits[:, 0] - logits[:, 1]).numpy())  # index 0 = spoof
    return np.array(starts) / SAMPLE_RATE, np.concatenate(evidence)


@dataclass
class Calibration:
    """Where the bands start, in evidence (log-odds of fake)."""
    line: float  # the EER line on messy dev
    low: float  # below: likely real
    high: float  # above: likely fake
    typical_real: float = -10.0  # median evidence of messy-dev real clips
    typical_fake: float = 10.0  # median evidence of messy-dev fakes

    @classmethod
    def from_dev(cls, scores, labels, line, rate=0.01):
        """scores: chances of fake on messy dev; line: their EER threshold (a chance)."""
        evidence = logit(scores)
        real, fake = evidence[np.asarray(labels) == 0], evidence[np.asarray(labels) == 1]
        line = float(logit(line))
        high = max(line, float(np.quantile(real, 1 - rate)))  # <= 1% of real clips above
        low = min(line, float(np.quantile(fake, rate)))  # <= 1% of fakes below
        return cls(line, low, high, float(np.median(real)), float(np.median(fake)))

    def scale(self, evidence):
        """For drawing: 0 = the line, +1 = like a typical dev fake, -1 = like a typical
        dev real clip. Each side is stretched separately, because a model's fakes can sit
        just above its line while its real clips sit far below (or the other way round)."""
        e = np.asarray(evidence, dtype=np.float64) - self.line
        up, down = max(self.typical_fake - self.line, 1e-6), max(self.line - self.typical_real, 1e-6)
        return np.where(e > 0, e / up, e / down)

    def save(self, path, **extra):
        with open(path, "w") as f:
            json.dump({**asdict(self), **extra}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            saved = json.load(f)
        fields = ("line", "low", "high", "typical_real", "typical_fake")
        return cls(**{k: saved[k] for k in fields if k in saved}), saved


def band(evidence, cal):
    if evidence > cal.high:
        return "likely fake"
    if evidence < cal.low:
        return "likely real"
    return "uncertain"


@dataclass
class Report:
    starts: np.ndarray  # window start times, seconds
    evidence: np.ndarray  # each window's evidence of fake
    bands: list  # each window's band
    verdict: str  # the whole recording's band (from its average evidence)
    fake_windows: int  # how many windows are on the fake side of the line
    fake_run: int  # the longest stretch of back-to-back "likely fake" windows
    duration: float = 0.0  # seconds of audio checked

    def window_end(self, i):
        return min(self.starts[i] + LENGTH / SAMPLE_RATE, self.duration)

    def spans(self, wanted="likely fake"):
        """Time ranges (seconds) covered by back-to-back windows in the wanted band,
        e.g. [(6.0, 14.1)] for a fake sentence in the middle of a real call."""
        spans, start = [], None
        for i, b in enumerate(self.bands + [None]):
            if b == wanted and start is None:
                start = i
            elif b != wanted and start is not None:
                spans.append((float(self.starts[start]), float(self.window_end(i - 1))))
                start = None
        return spans


def check(model, audio, cal, device="cpu"):
    """Score a recording window by window and judge it with bands set on messy dev."""
    starts, evidence = score_windows(model, audio, device)
    bands = [band(e, cal) for e in evidence]
    verdict = band(float(evidence.mean()), cal)
    return Report(starts, evidence, bands, verdict, int((evidence > cal.line).sum()),
                  longest_run(bands, "likely fake"), len(audio) / SAMPLE_RATE)


def longest_run(bands, wanted):
    """Longest stretch of back-to-back windows in the wanted band. A cloned sentence
    inside a real call shows up as a run, while a single odd window may be a fluke."""
    best = current = 0
    for b in bands:
        current = current + 1 if b == wanted else 0
        best = max(best, current)
    return best
