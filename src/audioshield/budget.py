"""Perturbation budget + hybrid projection (numpy- AND torch-compatible, duck-typed).

Budget semantics (universal delta):
  sigma    = rms_ref * 10^(-snr_db/20)     target RMS of delta (rms_ref = MEDIAN clip RMS of the train set)
  l2_radius= sigma * sqrt(length)          => RMS(delta) <= sigma  <=> SNR >= snr_db on a clip with rms_ref
  linf     = crest_max * sigma             cap on the peak (crest factor = linf / rms(delta) <= crest_max)
A clip louder/quieter than rms_ref gets a lower/higher SNR (20*log10(rms_x/sigma)); we report the
distribution (see snr_percentiles) instead of pretending it is constant. With rms_scale=True the delta is
multiplied by rms(x)/rms_ref for every clip (training AND apply), so the SNR is the same for all clips
(quiet clips get a proportionally smaller delta = less protection, but no louder-than-budget noise).

project_hybrid is the EXACT Euclidean projection onto {||z||_2 <= R} ∩ {||z||_inf <= c}:
    z_i = clip(t * d_i, -c, c),  t in (0, 1]  chosen (bisection) so that ||z||_2 = R   (if not already inside)
Scale-then-clip (project_alternating) is feasible but leaves slack in the L2 budget when clipping bites
(SNR lands above target); the exact projection lands ON the sphere. Only uses .clip, *, **, .sum, float(),
so it works for numpy arrays and torch tensors alike (call it under torch.no_grad()).
If c < sigma the intersection cannot reach the sphere (c*sqrt(n) < R): result saturates at the box.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .metrics.quality import rms


def sigma_from_snr(rms_ref: float, snr_db: float) -> float:
    return float(rms_ref) * 10 ** (-float(snr_db) / 20)


@dataclass
class Budget:
    snr_db: float
    rms_ref: float
    crest_max: float = 3.0
    length: int = 160_000
    rms_scale: bool = False   # True: delta is multiplied by rms(x)/rms_ref per clip => constant per-clip SNR

    @property
    def sigma(self) -> float:
        return sigma_from_snr(self.rms_ref, self.snr_db)

    @property
    def linf(self) -> float:
        return self.crest_max * self.sigma

    @property
    def l2_radius(self) -> float:
        return self.sigma * math.sqrt(self.length)

    def to_dict(self) -> dict:
        return {**asdict(self), "sigma": self.sigma, "linf": self.linf}

    @classmethod
    def from_dict(cls, d: dict) -> Budget:
        return cls(d["snr_db"], d["rms_ref"], d.get("crest_max", 3.0), int(d["length"]),
                   bool(d.get("rms_scale", False)))


def _l2(z) -> float:
    return float((z * z).sum()) ** 0.5


def project_hybrid(d, l2_radius: float, linf: float, iters: int = 40):
    z = d.clip(-linf, linf)
    if _l2(z) <= l2_radius:
        return z
    lo, hi = 0.0, 1.0   # g(t) = ||clip(t d, c)|| is nondecreasing; g(1) > R, g(0) = 0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _l2((d * mid).clip(-linf, linf)) > l2_radius:
            hi = mid
        else:
            lo = mid
    return (d * lo).clip(-linf, linf)


def project_alternating(d, l2_radius: float, linf: float):
    """Reference only: L2 scale then L-inf clip. Feasible, but not the nearest point (SNR overshoots)."""
    n = _l2(d)
    z = d * min(1.0, l2_radius / n) if n > 0 else d
    return z.clip(-linf, linf)


def crest_factor(d) -> float:
    r = _l2(d) / math.sqrt(len(d))
    return float(abs(d).max()) / r if r > 0 else float("inf")


def fit_delta_np(delta: np.ndarray, n: int, shift: int = 0) -> np.ndarray:
    """Circularly shift, tile if shorter than n, crop to n. Mirrors attacks.universal.fit_delta (torch)."""
    d = np.roll(delta, shift)
    if n > len(d):
        d = np.tile(d, -(-n // len(d)))
    return d[:n]


def snr_percentiles(snrs, qs=(0, 10, 50, 90, 100)) -> dict:
    return {f"p{q}": float(np.percentile(snrs, q)) for q in qs}


def effective_delta_np(x: np.ndarray, delta: np.ndarray, shift: int = 0, rms_ref: float | None = None):
    """Delta as actually added to clip x: circular shift / tile / crop, and (if rms_ref is given) scaled by
    rms(x)/rms_ref for constant per-clip SNR. Returns (d, scale)."""
    d = fit_delta_np(delta, len(x), shift).astype(np.float32)
    scale = float(rms(x) / rms_ref) if rms_ref else 1.0
    return d * scale, scale


def apply_delta_np(x: np.ndarray, delta: np.ndarray, shift: int = 0, *, rms_ref: float | None = None,
                   min_snr: float | None = None):
    """Protected clip = clip(x + delta_eff, -1, 1). `min_snr` (dB) additionally shrinks delta_eff on clips where
    the SNR would fall below it. Returns (adv, total_scale)."""
    d, scale = effective_delta_np(x, delta, shift, rms_ref)
    rd = rms(d)
    if min_snr is not None and rd > 0:
        s2 = min(1.0, 10 ** ((20 * np.log10(max(rms(x), 1e-12) / rd) - min_snr) / 20))
        d, scale = d * s2, scale * s2
    return np.clip(x + d, -1, 1).astype(np.float32), float(scale)


def rescale_delta_np(delta: np.ndarray, old_budget: Budget, new_snr_db: float,
                     new_crest_max: float | None = None) -> tuple[np.ndarray, Budget]:
    """Rescale an already-trained delta to a NEW target SNR at the SAME rms_ref -- no training, no GPU.

    Uniform scaling (new_delta = delta * target_sigma / rms(delta)) preserves direction exactly and leaves
    the crest factor UNCHANGED (L2 and L-inf scale by the same factor), so if `delta` already respects
    old_budget.crest_max (true of anything produced by train_universal's own projection) and new_crest_max
    is left at its default (reuse old_budget's), the rescaled delta automatically respects it too -- no
    clipping needed, and the result hits new_snr_db exactly. project_hybrid is applied ONLY as a safety net
    when an explicit, TIGHTER new_crest_max is requested; in that case the result may land under (not
    exactly at) new_snr_db -- compare the budget's nominal sigma against the delta's own measured RMS (or
    apply-universal's snr_distribution.json) rather than assuming the target was reached.
    project_hybrid only ever SHRINKS, so this function (plain multiplication) is what makes GROWING the
    delta to a louder, more aggressive budget (lower snr_db) possible at all.
    """
    cur = rms(delta)
    if cur <= 0:
        raise ValueError("delta is all-zero (or empty); nothing to rescale")
    new_budget = Budget(new_snr_db, old_budget.rms_ref,
                        old_budget.crest_max if new_crest_max is None else new_crest_max,
                        old_budget.length, old_budget.rms_scale)
    scaled = (delta * (new_budget.sigma / cur)).astype(np.float32)
    if crest_factor(scaled) > new_budget.crest_max * (1 + 1e-6):
        scaled = project_hybrid(scaled, new_budget.l2_radius, new_budget.linf)
    return scaled, new_budget
