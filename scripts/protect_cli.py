#!/usr/bin/env python3
"""Backward-compatible wrapper: delegates to scripts/audioshield_cli.py protect.

    python scripts/protect_cli.py in.wav -o out.wav --margin 0.25

Kept so existing invocations keep working. The previous behaviour of this
script (peak-normalizing to 0.9, int16 output at 16 kHz, no device option,
no chunking) was a defect set; it now delegates to the unified CLI, which
preserves the amplitude scale, writes float32 WAV, resolves
--device auto/cpu/cuda, chunks long audio, and prints final-file metrics
JSON (previously it printed protect_clip stats JSON).
"""
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audioshield_cli


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    return audioshield_cli.main(["protect", *list(argv)])


if __name__ == "__main__":
    raise SystemExit(main())
