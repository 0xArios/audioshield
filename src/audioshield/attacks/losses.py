from __future__ import annotations

import torch
import torch.nn.functional as F


def cos_loss(adv_emb: torch.Tensor, ref_emb: torch.Tensor) -> torch.Tensor:
    """mean over frames of (1 - cos(adv, ref)); both (frames, dim). Attacks MAXIMISE it.
    NB: gradient is exactly 0 when adv == ref (cos peaks at 1) -> never start PGD from delta=0
    without augmentation; use a random start."""
    if adv_emb.shape != ref_emb.shape:
        raise ValueError(f"embedding shape mismatch {tuple(adv_emb.shape)} vs {tuple(ref_emb.shape)}")
    return (1.0 - F.cosine_similarity(adv_emb, ref_emb, dim=-1)).mean()


@torch.no_grad()
def encode_refs(models, x: torch.Tensor) -> list[torch.Tensor]:
    return [m.encode(x).detach() for m in models]


def per_model_losses(models, adv: torch.Tensor, refs) -> list[torch.Tensor]:
    if len(models) != len(refs):
        raise ValueError(f"{len(models)} models but {len(refs)} reference embeddings")
    return [cos_loss(m.encode(adv), r) for m, r in zip(models, refs)]


def ensemble_loss(models, weights, adv: torch.Tensor, refs) -> torch.Tensor:
    if not (len(models) == len(weights) == len(refs)):
        raise ValueError(f"length mismatch: {len(models)} models, {len(weights)} weights, {len(refs)} refs")
    return sum(w * l for w, l in zip(weights, per_model_losses(models, adv, refs)))
