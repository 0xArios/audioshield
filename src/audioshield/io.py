from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16_000


def resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    if orig_sr == new_sr:
        return x.astype(np.float32, copy=False)
    g = gcd(int(orig_sr), int(new_sr))
    return resample_poly(x, int(new_sr) // g, int(orig_sr) // g).astype(np.float32)


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    """Mono float32 in [-1, 1] at `sr`."""
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        x = resample(x, file_sr, sr)
    return np.ascontiguousarray(x, dtype=np.float32)


def save_audio(path: str | Path, x: np.ndarray, sr: int = SR) -> None:
    """Always float32 WAV: no int16 quantisation confound (pcm16 is tested as a defense)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr, subtype="FLOAT")


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad or crop to exactly n samples."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))
