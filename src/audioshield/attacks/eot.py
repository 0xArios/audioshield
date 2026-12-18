from __future__ import annotations

import random
import re

import torch
import torch.nn.functional as F
import torchaudio.functional as AF


class EOTDraw:
    """ONE fixed realisation of the augmentation (resample mid-rate, optional low-pass, gain, a fixed noise
    vector). Affine in its input, so T(x + d) - T(x) = T(d) - T(0): the SAME draw can be applied to the clean
    clip (reference) and to the protected clip, isolating the effect of delta from the distortion of T."""

    def __init__(self, eot: EOT, mid: int, cutoff: float | None, gain: float, noise: torch.Tensor):
        self.eot, self.mid, self.cutoff, self.gain, self.noise = eot, mid, cutoff, gain, noise

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.eot.t_resample(x, self.mid)
        if self.cutoff is not None:
            x = self.eot.t_lowpass(x, self.cutoff)
        return self.eot.t_gain(x, self.gain) + self.noise


class EOT:
    """Differentiable Expectation-over-Transformation augmentation (Phase 2 training).

    Individual transforms (t_resample / t_lowpass / t_gain / t_noise) are exposed so each can be
    gradient-checked in isolation (scripts/smoke_eot.py); draw() samples one reusable realisation;
    __call__ = draw(...)(x). ALL randomness is seedable: Python `random` for choices, a per-device
    torch.Generator for noise. Codec (MP3/AAC) straight-through is NOT here yet.
    """

    TRANSFORMS = ("resample8000", "resample11025", "resample22050", "lowpass", "gain", "noise")

    def __init__(self, sr: int = 16000, resample_srs=(8000, 11025, 16000, 22050),
                 gain=(0.6, 1.2), noise_std: float = 5e-4, lowpass=(4000.0, 7500.0),
                 p_lowpass: float = 0.3, seed: int | None = None):
        self.sr, self.srs = sr, tuple(resample_srs)
        self.gain_range, self.lowpass_range = tuple(gain), tuple(lowpass)
        self.noise_std, self.p_lowpass = noise_std, p_lowpass
        self.seed = seed
        self.rng = random.Random(seed)
        self._gens: dict[str, torch.Generator] = {}

    def _generator(self, device) -> torch.Generator:
        key = str(device)
        if key not in self._gens:
            g = torch.Generator(device=device)
            g.manual_seed(self.seed if self.seed is not None else random.SystemRandom().randrange(2**31))
            self._gens[key] = g
        return self._gens[key]

    # ---- individual transforms (all differentiable w.r.t. x) ----
    def t_resample(self, x: torch.Tensor, mid: int) -> torch.Tensor:
        if mid == self.sr:
            return x
        n = x.shape[-1]
        y = AF.resample(AF.resample(x, self.sr, mid), mid, self.sr)
        return F.pad(y, (0, max(0, n - y.shape[-1])))[..., :n]

    def t_lowpass(self, x: torch.Tensor, cutoff: float) -> torch.Tensor:
        return AF.lowpass_biquad(x, self.sr, cutoff)

    def t_gain(self, x: torch.Tensor, g: float) -> torch.Tensor:
        return x * g

    def _noise(self, shape, device, dtype) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator(device), device=device, dtype=dtype)

    def t_noise(self, x: torch.Tensor, std: float) -> torch.Tensor:
        return x + std * self._noise(x.shape, x.device, x.dtype)

    def apply(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """One transform with FIXED parameters (deterministic apart from noise) — for smoke tests."""
        if m := re.fullmatch(r"resample(\d+)", name):
            return self.t_resample(x, int(m[1]))
        if name == "lowpass":
            return self.t_lowpass(x, sum(self.lowpass_range) / 2)
        if name == "gain":
            return self.t_gain(x, sum(self.gain_range) / 2)
        if name == "noise":
            return self.t_noise(x, self.noise_std)
        raise ValueError(f"unknown EOT transform {name!r}; choose from {self.TRANSFORMS}")

    def draw(self, n: int, device="cpu", dtype=torch.float32) -> EOTDraw:
        mid = self.rng.choice(self.srs)
        cutoff = self.rng.uniform(*self.lowpass_range) if self.rng.random() < self.p_lowpass else None
        gain = self.rng.uniform(*self.gain_range)
        noise = self.noise_std * self._noise((n,), device, dtype)
        return EOTDraw(self, mid, cutoff, gain, noise)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.draw(x.shape[-1], x.device, x.dtype)(x)
