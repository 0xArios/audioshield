"""Representation-level transfer diagnostic (numpy only; the model wrapper lives in scripts/transfer_probe.py).

Question answered: does the trained delta move a model's encoder embeddings MORE than a random perturbation of
exactly the same energy? Per clip and model we compute mean_frames(1 - cos(enc(x + p), enc(x))) for
  delta         the trained delta (several circular shifts, same scaling as deployment)
  rademacher    random +-r signs, same RMS            (white, flat)
  permuted      the delta's own samples shuffled in time (same amplitude histogram + RMS, no temporal structure)
  spec_matched  random-phase copy of the delta (same magnitude spectrum + RMS, no phase structure)
Two heuristic verdicts (strong: ratio >= 1.5 and paired CI > 0; weak: >= 1.15 and CI > 0; none otherwise):
  verdict              vs the stronger of rademacher/permuted ("is the delta more than energy-matched noise?")
  verdict_vs_spec      vs spec_matched ("does it need its phase/temporal structure, or is its spectral shape enough?")
'none' on `verdict` for a held-out model: the feature loss does not transfer at the representation level
(change the loss / ensemble). 'weak/strong' with unchanged WER: the representation moves but the decoder absorbs
it (train longer / add that family / lower SNR). `verdict_vs_spec` == 'none' while `verdict` is strong: the
effect is carried by the delta's SPECTRAL SHAPE (a random-phase copy works as well) — informative, not a failure.
"""
from __future__ import annotations

import zlib

import numpy as np

from .budget import apply_delta_np, effective_delta_np
from .metrics.quality import rms

CONDS = ("delta", "rademacher", "permuted", "spec_matched")


def make_controls(d: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    r = rms(d)
    out = {"rademacher": (rng.choice([-1.0, 1.0], len(d)) * r).astype(np.float32),
           "permuted": rng.permutation(d).astype(np.float32)}
    spec = np.fft.rfft(d.astype(np.float64))
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, len(spec)))
    phase[0] = 1.0
    if len(d) % 2 == 0:
        phase[-1] = 1.0
    y = np.fft.irfft(np.abs(spec) * phase, n=len(d))
    out["spec_matched"] = (y * (r / max(rms(y), 1e-20))).astype(np.float32)
    return out


def cos_loss_np(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"embedding shape mismatch {a.shape} vs {b.shape}")
    a, b = a.astype(np.float64), b.astype(np.float64)
    cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return float(np.mean(1.0 - cos))


def probe_model(encode, clips, delta: np.ndarray, *, shifts: int = 2, rms_ref: float | None = None,
                seed: int = 0) -> dict[str, np.ndarray]:
    """encode: np.ndarray (T,) -> np.ndarray (frames, d). clips: [(id, x)]. Returns per-clip mean loss per condition."""
    res = {c: [] for c in CONDS}
    for cid, x in clips:
        ref = encode(x)
        acc = {c: [] for c in CONDS}
        for k in range(shifts):
            base = zlib.crc32(cid.encode())
            shift = (base + 7919 * k + seed) % len(delta)
            d, _ = effective_delta_np(x, delta, shift, rms_ref)
            ctrls = make_controls(d, np.random.default_rng((base ^ (seed * 1_000_003) ^ k) & 0xFFFFFFFF))
            for name, p in {"delta": d, **ctrls}.items():
                acc[name].append(cos_loss_np(encode(np.clip(x + p, -1, 1).astype(np.float32)), ref))
        for c in CONDS:
            res[c].append(float(np.mean(acc[c])))
    return {c: np.asarray(v) for c, v in res.items()}


def verdict(ratio: float, ci_lo: float) -> str:
    if ci_lo > 0 and ratio >= 1.5:
        return "strong"
    if ci_lo > 0 and ratio >= 1.15:
        return "weak"
    return "none"


def _paired(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int):
    diff = a - b
    boot = diff[np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))].mean(1)
    return float(diff.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)), float(np.mean(diff > 0))


def summarize(per_clip: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0) -> dict:
    d = per_clip["delta"]
    means = {c: float(per_clip[c].mean()) for c in CONDS}
    noise = max(("rademacher", "permuted"), key=means.get)
    r_noise = float(means["delta"] / max(means[noise], 1e-12))
    r_spec = float(means["delta"] / max(means["spec_matched"], 1e-12))
    dn, ln, hn, fn = _paired(d, per_clip[noise], n_boot, seed)
    ds, ls, hs, fs = _paired(d, per_clip["spec_matched"], n_boot, seed)
    return {"n_clips": len(d), **{f"loss_{c}": means[c] for c in CONDS},
            "best_noise_control": noise, "ratio_vs_noise": r_noise, "paired_diff_noise": dn,
            "paired_lo_noise": ln, "paired_hi_noise": hn, "frac_clips_delta_gt_noise": fn,
            "verdict": verdict(r_noise, ln),
            "ratio_vs_spec_matched": r_spec, "paired_diff_spec": ds, "paired_lo_spec": ls, "paired_hi_spec": hs,
            "frac_clips_delta_gt_spec": fs, "verdict_vs_spec": verdict(r_spec, ls)}


__all__ = ["CONDS", "apply_delta_np", "cos_loss_np", "make_controls", "probe_model", "summarize", "verdict"]
