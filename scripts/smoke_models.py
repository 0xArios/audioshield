"""First thing to run on a GPU box (Kaggle/Colab): verifies the REAL model wrappers + PGD plumbing.

  python scripts/smoke_models.py --manifest manifests/test-clean-en.jsonl
Without --manifest it uses a synthetic clip (plumbing only; transcripts will be meaningless).
"""
import argparse
import sys
import traceback

import numpy as np
import torch

from audioshield.attacks.b1 import attack_b1
from audioshield.data.manifest import read_manifest
from audioshield.io import load_audio
from audioshield.models.registry import default_device, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--manifest")
ap.add_argument("--whisper", default="whisper-tiny.en")
ap.add_argument("--ctc", default="w2v-base-960h")
a = ap.parse_args()

dev = default_device()
x = (load_audio(read_manifest(a.manifest)[0].path) if a.manifest
     else (0.05 * np.random.default_rng(0).standard_normal(16000 * 3)).astype(np.float32))
print(f"device={dev} clip={len(x) / 16000:.1f}s torch={torch.__version__}")
fails = 0


def step(name, fn):
    global fails
    try:
        print(f"[ OK ] {name}: {fn()}")
    except Exception:
        fails += 1
        print(f"[FAIL] {name}")
        traceback.print_exc()


w = load_model(a.whisper, dev)
step("whisper transcribe", lambda: repr(w.transcribe(x)))


def b1():
    eps = 0.003
    text = w.transcribe(x) or "hello"
    d, hist = attack_b1(w, x, text, eps, steps=8)
    assert np.abs(d).max() <= eps + 1e-6, "eps violated"
    assert hist[-1] > hist[0], f"loss did not increase: {hist}"
    return f"NLL {hist[0]:.3f} -> {hist[-1]:.3f}, linf={np.abs(d).max():.4f}"


step("whisper PGD (8 steps)", b1)
w = None
c = load_model(a.ctc, dev)
step("ctc transcribe", lambda: repr(c.transcribe(x)))
sys.exit(1 if fails else 0)
