#!/usr/bin/env python3
"""audioshield protect: python scripts/protect_cli.py in.wav -o out.wav --margin 0.25"""
import argparse, json, sys
import numpy as np
import whisper
from scipy.io import wavfile
sys.path.insert(0, "src")
from audioshield.psycho.protect import protect_clip

p = argparse.ArgumentParser()
p.add_argument("input"); p.add_argument("-o", "--output", required=True)
p.add_argument("--margin", type=float, default=0.25)
p.add_argument("--steps", type=int, default=80)
p.add_argument("--text", default=None)
a = p.parse_args()
x = whisper.load_audio(a.input)
y, stats = protect_clip(x, text=a.text, margin=a.margin, steps=a.steps)
y = y / max(1e-9, np.max(np.abs(y))) * 0.9
wavfile.write(a.output, 16000, (y * 32767).astype(np.int16))
print(json.dumps(stats, indent=1, ensure_ascii=False))
