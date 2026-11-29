import numpy as np
import torch

from voiceguard.audio import LENGTH
from voiceguard.detect import Calibration, band, check, logit, longest_run, window_starts


def test_short_clip_is_one_window():
    assert window_starts(16000) == [0]
    assert window_starts(LENGTH) == [0]


def test_windows_overlap_by_half_and_cover_the_end():
    starts = window_starts(3 * LENGTH)
    assert starts[:3] == [0, LENGTH // 2, LENGTH // 2 * 2]
    assert starts[-1] + LENGTH == 3 * LENGTH
    odd = window_starts(LENGTH + 1000)
    assert odd == [0, 1000]  # the second window is pulled back to end exactly at the end


def test_logit_keeps_tiny_differences():
    assert logit(0.5) == 0
    assert logit(0.9999) - logit(0.9996) > 1  # far apart in log-odds, though both look like ~1


def test_band():
    cal = Calibration(line=0, low=-1, high=2)
    assert band(3, cal) == "likely fake"
    assert band(-3, cal) == "likely real"
    assert band(0.5, cal) == "uncertain"


def test_calibration_from_dev():
    rng = np.random.default_rng(0)
    real = 1 / (1 + np.exp(-rng.normal(-5, 1, 1000)))  # chances of fake, mostly low
    fake = 1 / (1 + np.exp(-rng.normal(5, 1, 1000)))
    scores = np.concatenate([real, fake]); labels = np.r_[np.zeros(1000), np.ones(1000)]
    cal = Calibration.from_dev(scores, labels, line=0.5)
    assert cal.low <= cal.line <= cal.high
    assert (logit(real) > cal.high).mean() <= 0.011  # at most ~1% of real clips called likely fake
    assert (logit(fake) < cal.low).mean() <= 0.011


class FixedModel(torch.nn.Module):
    """Says "fake" for loud windows, "real" for quiet ones."""

    def forward(self, audio):
        loud = audio.abs().mean(dim=1) > 0.05
        fake = torch.where(loud, 4.0, -4.0)
        return torch.stack([fake, torch.zeros_like(fake)], dim=1)


def test_check_flags_the_fake_part():
    quiet = np.full(2 * LENGTH, 0.01, dtype=np.float32)
    loud = np.full(LENGTH, 0.5, dtype=np.float32)
    report = check(FixedModel(), np.concatenate([quiet, loud]), Calibration(line=0, low=-1, high=1))
    assert report.bands[0] == "likely real" and report.bands[-1] == "likely fake"
    assert 0 < report.fake_windows < len(report.starts)


def test_longest_run():
    bands = ["likely real", "likely fake", "likely fake", "uncertain", "likely fake"]
    assert longest_run(bands, "likely fake") == 2
    assert longest_run([], "likely fake") == 0


def test_scale_puts_typical_clips_at_plus_minus_one():
    cal = Calibration(line=8, low=8, high=8, typical_real=-10, typical_fake=8.5)
    assert np.allclose(cal.scale([8, 8.5, -10]), [0, 1, -1])


def test_spans_give_the_time_range_of_the_fake_part():
    quiet = np.full(2 * LENGTH, 0.01, dtype=np.float32)
    loud = np.full(2 * LENGTH, 0.5, dtype=np.float32)
    report = check(FixedModel(), np.concatenate([quiet, loud, quiet]), Calibration(line=0, low=-1, high=1))
    (start, end), = report.spans()
    assert 2 * LENGTH / 16000 - 2.1 < start <= 2 * LENGTH / 16000  # starts where the loud part does (+- a half window)
    assert 4 * LENGTH / 16000 <= end <= 4 * LENGTH / 16000 + 2.1
    assert report.duration == 6 * LENGTH / 16000
