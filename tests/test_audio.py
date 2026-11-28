import numpy as np
import soundfile as sf

from voiceguard import audio
from voiceguard.audio import load_audio, load_with_ffmpeg


def write_flac(path, seconds=1.5):
    samples = np.random.default_rng(0).integers(-32768, 32767, int(16000 * seconds), dtype=np.int16)
    sf.write(path, samples, 16000, subtype="PCM_16")


def test_ffmpeg_decodes_flac_exactly_like_librosa(tmp_path):
    # FLAC is lossless, so both decoders must give the very same samples.
    path = tmp_path / "clip.flac"
    write_flac(path)
    np.testing.assert_array_equal(load_with_ffmpeg(path), load_audio(path))


def test_load_audio_falls_back_to_ffmpeg(tmp_path, monkeypatch):
    path = tmp_path / "clip.flac"
    write_flac(path)
    expected = load_audio(path)

    def broken_librosa(*args, **kwargs):
        raise sf.LibsndfileError(161)

    monkeypatch.setattr(audio.librosa, "load", broken_librosa)
    np.testing.assert_array_equal(load_audio(path), expected)
