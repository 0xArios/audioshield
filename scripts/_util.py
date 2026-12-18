import sys

import numpy as np

SR = 16000


def get_clip(manifest: str | None, index: int = 0, max_seconds: float = 6.0) -> np.ndarray:
    """A real LibriSpeech clip if a manifest is given, else a synthetic speech-ish signal (plumbing only)."""
    if manifest:
        from audioshield.data.manifest import read_manifest
        from audioshield.io import load_audio

        recs = [r for r in read_manifest(manifest) if r.duration <= max_seconds] or read_manifest(manifest)
        return load_audio(recs[index % len(recs)].path)
    rng = np.random.default_rng(index)
    t = np.arange(SR * 3) / SR
    f0 = 120 + 20 * index
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return (0.05 * x / np.abs(x).max() + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def set_threads(n):
    if n:
        import torch

        torch.set_num_threads(n)


class Checks:
    def __init__(self):
        self.failed = 0

    def __call__(self, name: str, ok: bool, detail: str = ""):
        print(f"[{' OK ' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")
        self.failed += 0 if ok else 1

    def warn(self, name: str, detail: str = ""):
        print(f"[WARN] {name}{(': ' + detail) if detail else ''}")

    def exit(self):
        print("ALL OK" if not self.failed else f"{self.failed} CHECK(S) FAILED")
        sys.exit(1 if self.failed else 0)
