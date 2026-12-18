from __future__ import annotations

import numpy as np
import torch

from .pgd import pgd


def attack_b1(asr, x: np.ndarray, text: str, eps: float, *, steps: int = 100,
              alpha: float | None = None, momentum: float = 0.0, aug=None):
    """B1: per-file PGD maximising Whisper's teacher-forced NLL of `text`. Returns (delta, loss_hist)."""
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(asr.device)
    delta, hist = pgd(xt, lambda a: asr.ce_loss(a, text), eps, alpha=alpha, steps=steps,
                      momentum=momentum, aug=aug)
    return delta.cpu().numpy(), hist
