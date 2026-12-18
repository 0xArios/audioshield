"""Psychoacoustic masking budget (Phase 3).

Computes a per-bin masking threshold |delta(f,t)| <= threshold(f,t) from the
clean signal, using Bark critical bands and an asymmetric spreading function
(upward masking stronger than downward), simplified from Johnston (1988) /
MPEG psychoacoustic models. The constraint follows the signal: more energy is
allowed near strong formants/transients, almost none in quiet gaps.
"""
import torch


def bark_scale(freqs: torch.Tensor) -> torch.Tensor:
    return 13 * torch.atan(0.00076 * freqs) + 3.5 * torch.atan((freqs / 7500) ** 2)


def masking_threshold(
    mag: torch.Tensor,
    sr: int = 16000,
    n_fft: int = 512,
    n_bands: int = 24,
    margin: float = 0.5,
) -> torch.Tensor:
    """mag: STFT magnitude (freq, time). Returns threshold, same shape.

    margin < 1 tightens the budget (0.5 = -6 dB safety margin).
    """
    freqs = torch.fft.rfftfreq(n_fft, 1 / sr).to(mag.device)
    bark = bark_scale(freqs)
    edges = torch.linspace(0, 24, n_bands + 1, device=mag.device)
    band_e = torch.zeros(n_bands, mag.shape[1], device=mag.device)
    masks = []
    for b in range(n_bands):
        m = (bark >= edges[b]) & (bark < edges[b + 1])
        masks.append(m)
        if m.any():
            band_e[b] = (mag[m] ** 2).sum(0)
    thr_band = torch.zeros_like(band_e)
    for b in range(n_bands):
        dz = torch.arange(n_bands, device=mag.device) - b
        spread_db = torch.where(dz >= 0, -17.0 * dz, -6.0 * (-dz))
        thr_band[b] = (band_e * 10 ** (spread_db[:, None] / 10)).sum(0)
    thr = torch.zeros_like(mag)
    for b in range(n_bands):
        m = masks[b]
        if m.any():
            thr[m] = torch.sqrt(thr_band[b] / m.sum())[None, :]
    return thr * margin


def project_masked(delta_spec: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
    """Clamp complex STFT delta magnitude to the masking threshold, in place."""
    with torch.no_grad():
        over = delta_spec.abs() > thr
        delta_spec[over] = delta_spec[over] / delta_spec[over].abs() * thr[over]
    return delta_spec
