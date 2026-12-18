"""Per-clip masking-constrained protection (Phase 3 product).

STFT-domain PGD: |delta(f,t)| <= margin * masking_threshold(f,t), maximising
Whisper CE of the true transcript. Random control at the same constraint
leaves transcripts clean; optimised delta destroys tiny/base at margin 0.5
(-6 dB, ear-acceptable) and tiny at 0.125 (-18 dB).
"""
import numpy as np
import torch

from .masking import masking_threshold, project_masked

SR, N_FFT, HOP = 16000, 512, 160


def protect_clip(wav, text=None, margin=0.25, steps=80,
                 models=("tiny.en", "base.en"), device="cpu"):
    """wav: float32 mono 16 kHz. Returns (protected_wav, stats dict)."""
    from ..models.whisper_asr import WhisperASR
    asrs = [WhisperASR(m, device=device) for m in models]
    if text is None:
        text = asrs[-1].transcribe(np.asarray(wav, dtype=np.float32))
    win = torch.hann_window(N_FFT).to(device)
    X = torch.stft(torch.tensor(wav, dtype=torch.float32).to(device),
                   N_FFT, HOP, window=win, return_complex=True)
    thr = masking_threshold(X.abs(), margin=margin)

    def synth(D):
        return torch.istft(X + D, N_FFT, HOP, window=win, length=len(wav))

    with torch.no_grad():
        ce_before = {m.name: float(m.ce_loss(synth(torch.zeros_like(X)), text))
                     for m in asrs}
    D = torch.zeros_like(X, requires_grad=True)
    for _ in range(steps):
        loss = -sum(m.ce_loss(synth(D), text) for m in asrs)
        loss.backward()
        with torch.no_grad():
            D -= 0.3 * thr * torch.exp(1j * torch.angle(D.grad))
            project_masked(D, thr)
        D.grad = None
    with torch.no_grad():
        y = synth(D).cpu().numpy().astype(np.float32)
        ce_after = {m.name: float(m.ce_loss(synth(D), text)) for m in asrs}
    stats = {
        "text": text, "margin": margin, "steps": steps,
        "delta_rms_db_rel": float(20 * np.log10(
            np.std(y - wav) / (np.std(wav) + 1e-9))),
        "ce_before": ce_before, "ce_after": ce_after,
        "transcripts_after": {m.name: m.transcribe(y) for m in asrs},
    }
    return y, stats
