"""Numpy/scipy 'attacker preprocessing' transforms used for robustness evaluation.

Spec grammar for apply_defense (chain with '+'):
  none | pcm16 | resample8k | resample11k | lowpass4k | noise40 | mp3_128k | opus_24k | aac_64k
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .io import SR, fix_length, load_audio, resample, save_audio
from .metrics.quality import rms


class TransformUnavailable(RuntimeError):
    pass


def resample_roundtrip(x: np.ndarray, mid_sr: int, sr: int = SR) -> np.ndarray:
    return fix_length(resample(resample(x, sr, mid_sr), mid_sr, sr), len(x))


def lowpass(x: np.ndarray, cutoff: float, sr: int = SR, order: int = 8) -> np.ndarray:
    sos = butter(order, cutoff, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def add_noise_snr(x: np.ndarray, snr: float, rng: np.random.Generator) -> np.ndarray:
    sigma = rms(x) * 10 ** (-snr / 20)
    return (x + rng.normal(0.0, sigma, x.shape)).astype(np.float32)


def pcm16(x: np.ndarray) -> np.ndarray:
    return (np.round(np.clip(x, -1, 1) * 32767) / 32767).astype(np.float32)


_CODECS = {
    "mp3": (["-c:a", "libmp3lame"], "mp3"),
    "opus": (["-c:a", "libopus"], "opus"),
    "aac": (["-c:a", "aac"], "m4a"),
}


def codec_roundtrip(x: np.ndarray, codec: str, kbps: int, sr: int = SR) -> np.ndarray:
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise TransformUnavailable("ffmpeg not found; install it to evaluate codec defenses")
    args, ext = _CODECS[codec]
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d) / "in.wav", Path(d) / f"enc.{ext}", Path(d) / "dec.wav"
        save_audio(src, x, sr)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), *args,
                        "-b:a", f"{kbps}k", str(enc)], check=True, capture_output=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(enc), "-ar", str(sr), "-ac", "1",
                        "-c:a", "pcm_f32le", str(dec)], check=True, capture_output=True)
        y = load_audio(dec, sr)
    return fix_length(y, len(x))


_MID = {"8": 8000, "11": 11025, "16": 16000, "22": 22050, "44": 44100}


def apply_defense(x: np.ndarray, spec: str | None, rng: np.random.Generator | None = None) -> np.ndarray:
    if not spec or spec == "none":
        return x
    rng = rng or np.random.default_rng(0)
    for tok in spec.split("+"):
        if tok == "none":
            continue
        elif tok == "pcm16":
            x = pcm16(x)
        elif m := re.fullmatch(r"resample(\d+)k", tok):
            x = resample_roundtrip(x, _MID.get(m[1], int(m[1]) * 1000))
        elif m := re.fullmatch(r"lowpass(\d+(?:\.\d+)?)k", tok):
            x = lowpass(x, float(m[1]) * 1000)
        elif m := re.fullmatch(r"noise(\d+)", tok):
            x = add_noise_snr(x, float(m[1]), rng)
        elif m := re.fullmatch(r"(mp3|opus|aac)_(\d+)k", tok):
            x = codec_roundtrip(x, m[1], int(m[2]))
        else:
            raise ValueError(f"unknown defense token {tok!r} in {spec!r}")
    return x
