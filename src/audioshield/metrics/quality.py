from __future__ import annotations

import numpy as np


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def snr_db(clean: np.ndarray, test: np.ndarray) -> float:
    n = min(len(clean), len(test))
    c = clean[:n].astype(np.float64)
    d = test[:n].astype(np.float64) - c
    den = float(np.sum(d**2))
    if den == 0.0:
        return float("inf")
    return float(10 * np.log10(max(float(np.sum(c**2)), 1e-20) / den))


def linf(clean: np.ndarray, test: np.ndarray) -> float:
    n = min(len(clean), len(test))
    return float(np.max(np.abs(test[:n].astype(np.float64) - clean[:n]))) if n else 0.0


def eps_from_snr(x: np.ndarray, snr: float) -> float:
    """L-inf bound giving the target SNR *if the perturbation saturates the ball*
    (sign-gradient attacks mostly do, so RMS(delta) ~= eps). Measured SNR is reported
    separately and is >= target when the ball is not fully saturated."""
    return float(rms(x) * 10 ** (-snr / 20))


def stoi_score(clean: np.ndarray, test: np.ndarray, sr: int = 16000):
    try:
        from pystoi import stoi
    except ImportError:
        return None
    n = min(len(clean), len(test))
    return float(stoi(clean[:n], test[:n], sr, extended=False))


def pesq_score(clean: np.ndarray, test: np.ndarray, sr: int = 16000):
    try:
        from pesq import pesq
    except ImportError:
        return None
    n = min(len(clean), len(test))
    return float(pesq(sr, clean[:n], test[:n], "wb"))
