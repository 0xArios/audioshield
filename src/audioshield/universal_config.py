from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

DEFAULT_UNIVERSAL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "universal.yaml"


@dataclass
class UniversalConfig:
    models: list = field(default_factory=lambda: [
        "whisper-tiny.en", "whisper-base.en", "whisper-small.en", "w2v-base-960h"])
    weights: list | None = None        # None -> equal weights
    length_s: float = 10.0             # delta length; shorter clips crop, longer clips tile it
    snr_db: float = 30.0               # budget at the MEDIAN train-clip RMS
    crest_max: float = 3.0             # linf = crest_max * sigma
    steps: int = 3000
    batch_size: int = 4
    alpha_frac: float = 0.1            # step size = alpha_frac * linf, cosine-decayed ...
    alpha_min_frac: float = 0.01       # ... to alpha_min_frac * linf
    momentum: float = 0.9              # MI-FGSM
    ref_mode: str = "transformed"      # "transformed": ref = enc(T(x)) with the SAME EOT draw as the adv input
                                       # (isolates delta's effect); "clean": ref = enc(x) (old behaviour)
    normalize_grads: bool = True       # L1-normalise each (sample, model) gradient before accumulation
    rms_scale: bool = False            # delta_eff = delta * rms(x)/rms_ref per clip -> constant per-clip SNR
    ce_models: list = field(default_factory=list)   # subset of `models` with a .ce_loss(wav, text) method
                                       # (Whisper wrappers): adds a decoder teacher-forced-NLL term per model,
                                       # maximised alongside the encoder feature loss. [] = feature loss only (default)
    ce_weight: float = 1.0             # relative vote weight of EACH ce_model term (same scale as `weights` entries;
                                       # per-term gradients are L1-normalised like feature terms when normalize_grads)
    use_eot: bool = True
    eot: dict = field(default_factory=lambda: {
        "resample_srs": [8000, 11025, 16000, 22050], "gain": [0.6, 1.2],
        "noise_std": 0.0005, "lowpass": [4000.0, 7500.0], "p_lowpass": 0.3})
    seed: int = 0
    log_every: int = 10
    ckpt_every: int = 100
    n_train: int = 2000
    threads: int | None = None         # torch.set_num_threads (use 1 on cgroup-limited CPUs)

    def __post_init__(self):
        for k in ("steps", "batch_size", "log_every", "ckpt_every", "n_train"):
            if int(getattr(self, k)) < 1:
                raise ValueError(f"{k} must be >= 1 (got {getattr(self, k)})")
        if self.ref_mode not in ("clean", "transformed"):
            raise ValueError(f"ref_mode must be 'clean' or 'transformed' (got {self.ref_mode!r})")
        if self.weights is not None and len(self.weights) != len(self.models):
            raise ValueError("weights and models must have the same length")
        if not set(self.ce_models) <= set(self.models):
            raise ValueError(f"ce_models {sorted(set(self.ce_models) - set(self.models))} not in models")
        if self.ce_weight < 0:
            raise ValueError("ce_weight must be >= 0")

    @classmethod
    def from_yaml(cls, path=None, **overrides) -> UniversalConfig:
        d = {}
        p = Path(path) if path else DEFAULT_UNIVERSAL_CONFIG
        if path and not p.exists():
            raise FileNotFoundError(f"universal config not found: {p}")
        if p.exists():
            d = yaml.safe_load(p.read_text()) or {}
        d.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown universal config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)
