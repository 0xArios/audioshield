"""Mask-conditioned perturbation generator (Phase 3 main line).

G_theta(STFT(x)) -> delta_STFT, clamped per-bin to the psychoacoustic
masking threshold of x. The universal object is the function, not a fixed
waveform: delta adapts to each clip's own masking budget.
"""
import torch
import torch.nn as nn

from .masking import masking_threshold


class MaskGenerator(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        c = channels
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=(1, 2), dilation=(1, 2)), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=(2, 1), dilation=(2, 1)), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, 2, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, spec: torch.Tensor, margin: float = 0.25) -> torch.Tensor:
        """spec: complex STFT (freq, time). Returns complex delta, same shape,
        magnitude <= margin * masking_threshold(|spec|)."""
        mag = spec.abs()
        thr = masking_threshold(mag, margin=margin)
        inp = torch.stack([
            torch.log1p(mag * 100),
            torch.log1p(thr * 100),
            spec.angle() / 3.14159,
        ])[None]
        out = self.net(inp)[0]
        # per-component soft clamp; gradient at raw=0 is 1 (previous magnitude
        # form had zero gradient at the zero-init output -> dead generator)
        re_ = thr * torch.tanh(out[0] / (thr + 1e-9))
        im_ = thr * torch.tanh(out[1] / (thr + 1e-9))
        return torch.complex(re_, im_) / 1.41421
