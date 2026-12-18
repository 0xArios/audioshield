from __future__ import annotations

from collections.abc import Callable

import torch


def pgd(x: torch.Tensor, loss_fn: Callable[[torch.Tensor], torch.Tensor], eps: float, *,
        alpha: float | None = None, steps: int = 100, momentum: float = 0.0,
        random_start: bool = False, aug: Callable[[torch.Tensor], torch.Tensor] | None = None,
        clip: tuple[float, float] = (-1.0, 1.0)):
    """Untargeted L-inf PGD that MAXIMISES loss_fn(x + delta). Returns (delta, loss_history).

    momentum > 0 gives MI-FGSM. `aug` is applied to the adversarial input before the loss (EOT).
    Default alpha = 2.5 * eps / steps (Madry et al.).
    """
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    x = x.detach()
    delta = (torch.empty_like(x).uniform_(-eps, eps) if random_start else torch.zeros_like(x))
    delta.requires_grad_(True)
    g_acc = torch.zeros_like(x)
    hist: list[float] = []
    for _ in range(steps):
        adv = (x + delta).clamp(*clip)
        if aug is not None:
            adv = aug(adv)
        loss = loss_fn(adv)
        (grad,) = torch.autograd.grad(loss, delta)
        hist.append(float(loss.detach()))
        with torch.no_grad():
            if momentum > 0:
                g_acc = momentum * g_acc + grad / (grad.abs().mean() + 1e-12)
                step = g_acc.sign()
            else:
                step = grad.sign()
            delta += alpha * step
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(*clip) - x)
    return delta.detach(), hist
