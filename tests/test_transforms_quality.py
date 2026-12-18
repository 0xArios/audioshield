import numpy as np
import pytest
from conftest import tone

from audioshield.metrics.quality import eps_from_snr, linf, rms, snr_db
from audioshield.transforms import (
    TransformUnavailable,
    add_noise_snr,
    apply_defense,
    lowpass,
    pcm16,
    resample_roundtrip,
)


def test_snr_known():
    x = tone(300)
    assert snr_db(x, x * 1.1) == pytest.approx(20.0, abs=0.01)
    assert snr_db(x, x) == float("inf")


def test_eps_from_snr_saturated_sign_noise_hits_target():
    x = tone(300)
    rng = np.random.default_rng(0)
    eps = eps_from_snr(x, 30)
    adv = x + eps * rng.choice([-1.0, 1.0], x.shape)
    assert snr_db(x, adv) == pytest.approx(30, abs=0.3)
    assert linf(x, adv) == pytest.approx(eps, rel=1e-3)


def test_lowpass_kills_high_tone_keeps_low():
    assert rms(lowpass(tone(6000), 4000)) < 0.01 * rms(tone(6000))
    assert rms(lowpass(tone(500), 4000)) > 0.95 * rms(tone(500))


def test_resample_roundtrip_8k_keeps_low_removes_high():
    assert rms(resample_roundtrip(tone(500), 8000)) > 0.9 * rms(tone(500))
    assert rms(resample_roundtrip(tone(7000), 8000)) < 0.1 * rms(tone(7000))
    assert len(resample_roundtrip(tone(500), 8000)) == len(tone(500))


def test_noise_snr_exact():
    x = tone(300)
    y = add_noise_snr(x, 25, np.random.default_rng(0))
    assert snr_db(x, y) == pytest.approx(25, abs=0.5)


def test_pcm16_quantises():
    x = np.array([0.1234567, -0.5, 1.5], np.float32)
    y = pcm16(x)
    assert y[2] == pytest.approx(1.0) and abs(y[0] - x[0]) < 1 / 32767


def test_defense_chain_and_unknown():
    x = tone(500)
    y = apply_defense(x, "resample8k+pcm16+lowpass4k+noise40", np.random.default_rng(0))
    assert y.shape == x.shape and y.dtype == np.float32
    with pytest.raises(ValueError):
        apply_defense(x, "bogus")


@pytest.mark.parametrize("spec", ["mp3_64k", "opus_24k", "aac_64k"])
def test_codecs_roundtrip(spec):
    x = tone(500, dur=1.0)
    try:
        y = apply_defense(x, spec)
    except TransformUnavailable:
        pytest.skip("no ffmpeg")
    assert len(y) == len(x) and rms(y) > 0.5 * rms(x)
