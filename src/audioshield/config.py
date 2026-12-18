from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


def resolve_models(spec: str, cfg: dict) -> list[str]:
    """'whisper-base.en,@heldout' -> flat, de-duplicated model-name list."""
    out: list[str] = []
    for tok in (t.strip() for t in spec.split(",")):
        if not tok:
            continue
        if tok.startswith("@"):
            group = cfg.get("models", {}).get(tok[1:])
            if not isinstance(group, list):
                raise KeyError(f"unknown model group {tok!r}")
            out.extend(group)
        else:
            out.append(tok)
    return list(dict.fromkeys(out))
