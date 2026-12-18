import numpy as np
from conftest import tone

from audioshield.io import fix_length, load_audio, resample, save_audio
from audioshield.textnorm import simple_en


def test_simple_en():
    assert simple_en("Hello,  WORLD!  It’s fine.") == "hello world it's fine"


def test_save_load_exact_float32(tmp_path):
    x = (np.random.default_rng(0).standard_normal(1600) * 1e-4).astype(np.float32)
    save_audio(tmp_path / "a.wav", x)
    np.testing.assert_array_equal(load_audio(tmp_path / "a.wav"), x)  # tiny values survive


def test_load_resamples_and_downmixes(tmp_path):
    import soundfile as sf
    sf.write(tmp_path / "s.wav", np.stack([tone(440, sr=44100)] * 2, 1), 44100)
    y = load_audio(tmp_path / "s.wav")
    assert y.ndim == 1 and abs(len(y) - 32000) <= 1


def test_fix_length():
    assert len(fix_length(np.ones(5, np.float32), 8)) == 8
    assert len(fix_length(np.ones(9, np.float32), 8)) == 8


def test_resample_identity():
    x = tone(300)
    assert resample(x, 16000, 16000) is x or np.array_equal(resample(x, 16000, 16000), x)
