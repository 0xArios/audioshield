from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import whisper


class WhisperASR:
    """openai-whisper wrapper. fp32 everywhere (attack path needs fp32 gradients)."""

    def __init__(self, size: str, device: str = "cuda", language: str = "en"):
        self.name = f"whisper-{size}"
        self.device = device
        self.language = language
        self.model = whisper.load_model(size, device=device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        try:
            self.tok = whisper.tokenizer.get_tokenizer(
                self.model.is_multilingual, num_languages=self.model.num_languages,
                language=language, task="transcribe")
        except TypeError:  # older openai-whisper
            self.tok = whisper.tokenizer.get_tokenizer(
                self.model.is_multilingual, language=language, task="transcribe")

    @torch.no_grad()
    def transcribe(self, wav: np.ndarray) -> str:
        r = self.model.transcribe(
            np.asarray(wav, dtype=np.float32), language=self.language, fp16=False,
            temperature=0.0, condition_on_previous_text=False, without_timestamps=True, verbose=None)
        return r["text"].strip()

    def ce_loss(self, wav: torch.Tensor, text: str) -> torch.Tensor:
        """Teacher-forced NLL of `text` given `wav` (differentiable w.r.t. wav). Attacks maximise it."""
        mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(wav), n_mels=self.model.dims.n_mels)[None]
        prefix = list(self.tok.sot_sequence_including_notimestamps)
        ids = prefix + self.tok.encode(" " + text.strip()) + [self.tok.eot]
        t = torch.tensor(ids, device=wav.device)[None]
        logits = self.model(mel, t[:, :-1])
        k = len(prefix) - 1  # logits[p] predicts t[p+1]; first text token is t[len(prefix)]
        return F.cross_entropy(logits[0, k:].float(), t[0, 1:][k:])

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encoder embeddings for the VALID part of the clip: (n_valid, d_model); differentiable.

        The Whisper encoder only accepts a full 30 s mel (3000 frames -> 1500 encoder frames; it asserts
        the shape against its (1500, d) positional embedding), so we pad_or_trim the waveform to 30 s,
        run the whole encoder, then slice off the frames that cover real audio. Frame rate is 50 Hz
        (mel hop 160 samples = 100 fps, conv stride 2), i.e. 320 samples per frame:
        n_valid = min(1500, ceil(T / 320)). Padding frames are dropped so silence does not dilute the
        cosine loss. Cost is ~independent of clip length (always 30 s).
        """
        n_valid = min(1500, -(-wav.shape[-1] // 320))
        mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(wav), n_mels=self.model.dims.n_mels)[None]
        return self.model.encoder(mel)[0, :n_valid]

