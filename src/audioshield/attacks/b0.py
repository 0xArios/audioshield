from __future__ import annotations

import numpy as np


def white_noise(x: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """B0: random +-eps noise (Rademacher). Same L-inf and, roughly, the same RMS as a saturated
    PGD perturbation, so the comparison against B1/B3 is energy-fair (uniform noise would be
    weaker: RMS = eps/sqrt(3))."""
    noise = eps * rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=x.shape)
    return np.clip(x + noise, -1.0, 1.0).astype(np.float32)
