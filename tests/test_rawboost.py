import numpy as np
import pytest

from voiceguard.rawboost import isd_additive_noise, lnl_convolutive_noise, rawboost, ssi_additive_noise


def clip():
    return np.random.default_rng(1).normal(0, 0.1, 16000).astype(np.float32)


def test_df_recipe_is_ssi_only():
    expected = ssi_additive_noise(clip().astype(np.float64), np.random.default_rng(5)).astype(np.float32)
    np.testing.assert_array_equal(rawboost(clip(), np.random.default_rng(5), "df"), expected)


def test_la_recipe_is_lnl_then_isd():
    rng = np.random.default_rng(5)
    expected = isd_additive_noise(lnl_convolutive_noise(clip().astype(np.float64), rng), rng).astype(np.float32)
    np.testing.assert_array_equal(rawboost(clip(), np.random.default_rng(5), "la"), expected)


def test_mix_is_unchanged_for_runs_2_and_3():
    # Same coin flip as before the recipe option existed, so old runs stay reproducible.
    rng = np.random.default_rng(5)
    x = clip().astype(np.float64)
    if rng.random() < 0.5:
        expected = isd_additive_noise(lnl_convolutive_noise(x, rng), rng)
    else:
        expected = ssi_additive_noise(x, rng)
    np.testing.assert_array_equal(rawboost(clip(), np.random.default_rng(5)), expected.astype(np.float32))


def test_unknown_recipe_fails():
    with pytest.raises(ValueError):
        rawboost(clip(), np.random.default_rng(0), "pa")
