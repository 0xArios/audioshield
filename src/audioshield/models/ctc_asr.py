from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForCTC, Wav2Vec2Processor


class CTCASR:
    """HF wav2vec2 / HuBERT CTC wrapper (greedy decoding)."""

    def __init__(self, repo: str, device: str = "cpu", name: str | None = None, layer: int = -1):
        self.name = name or f"hf:{repo}"
        self.device = device
        self.layer = layer  # -1 = last hidden state; k = hidden_states[k] (0 = CNN-feature projection)
        self.processor = Wav2Vec2Processor.from_pretrained(repo)
        self.model = AutoModelForCTC.from_pretrained(repo).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.normalize = bool(getattr(self.processor.feature_extractor, "do_normalize", True))

    def prep(self, x: torch.Tensor) -> torch.Tensor:  # (T,) -> (1, T), differentiable
        x = x[None]
        if self.normalize:
            x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-7)
        return x

    @torch.no_grad()
    def transcribe(self, wav: np.ndarray) -> str:
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).to(self.device)
        ids = self.model(self.prep(x)).logits.argmax(-1)
        return self.processor.batch_decode(ids)[0].strip()

    def encode(self, wav: torch.Tensor, layer: int | None = None) -> torch.Tensor:
        """Transformer-encoder embeddings (frames, d); ~1 frame / 320 samples; differentiable."""
        layer = self.layer if layer is None else layer
        out = self.model.base_model(self.prep(wav), output_hidden_states=layer != -1)
        h = out.last_hidden_state if layer == -1 else out.hidden_states[layer]
        return h[0]

