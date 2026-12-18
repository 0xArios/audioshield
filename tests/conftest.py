import numpy as np
import pytest
import soundfile as sf

SR = 16000


def tone(freq, dur=2.0, amp=0.3, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def librispeech(tmp_path):
    """Tiny fake LibriSpeech tree: 4 speakers x 2 utts, each utt a unique tone."""
    root = tmp_path / "LibriSpeech"
    words = ["alpha beta", "gamma delta", "hello world", "good morning", "open sesame",
             "red green blue", "one two three", "the cat sat"]
    k = 0
    for s in ("100", "200", "300", "400"):
        d = root / "test-clean" / s / "1"
        d.mkdir(parents=True)
        lines = []
        for u in range(2):
            uid = f"{s}-1-{u:04d}"
            sf.write(d / f"{uid}.flac", tone(300 + 100 * k, dur=2.0 + 0.5 * u), SR)
            lines.append(f"{uid} {words[k].upper()}")
            k += 1
        (d / f"{s}-1.trans.txt").write_text("\n".join(lines) + "\n")
    return root
