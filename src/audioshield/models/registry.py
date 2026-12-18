from __future__ import annotations

from collections.abc import Callable

from .base import ASRModel

_FACTORIES: dict[str, Callable[[str], ASRModel]] = {}

HF_CTC = {
    "w2v-base-960h": "facebook/wav2vec2-base-960h",
    "w2v-large-960h": "facebook/wav2vec2-large-960h-lv60-self",
    "hubert-large-ft": "facebook/hubert-large-ls960-ft",
}


def register_model(name: str, factory: Callable[[str], ASRModel]) -> None:
    """Hook for tests / custom models: factory(device) -> ASRModel."""
    _FACTORIES[name] = factory


def default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_model(name: str, device: str | None = None) -> ASRModel:
    device = device or default_device()
    if name in _FACTORIES:
        return _FACTORIES[name](device)
    if name.startswith("whisper-"):
        from .whisper_asr import WhisperASR

        return WhisperASR(name[len("whisper-"):], device)
    if name in HF_CTC or name.startswith("hf:"):
        from .ctc_asr import CTCASR

        return CTCASR(HF_CTC.get(name, name[3:]), device, name=name)
    raise KeyError(f"unknown model {name!r}")
