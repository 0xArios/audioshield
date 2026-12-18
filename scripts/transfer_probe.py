"""Representation-level transfer diagnostic (v0.0.6) — ~5 min on a Colab T4 (encoder forwards only, no training).

  python scripts/transfer_probe.py --delta artifacts/universal/u30/delta.npy \
      --manifest manifests/test-clean-en.jsonl --n 40 --shifts 2 --out results/transfer_probe.json
  # default models: white-box tiny/base/w2v-base + held-out medium.en/w2v-large; add whisper-large-v3 if you have VRAM/time

For every model: mean_frames(1 - cos(enc(x+p), enc(x))) for p = trained delta vs three equal-RMS controls
(rademacher / permuted / spec_matched). See audioshield/diagnostics.py for the verdict logic.
Columns: x noise = delta loss / stronger of rademacher,permuted; x spec = delta loss / spec_matched.
budget.json next to delta.npy supplies rms_ref/rms_scale (override with --rms-scale on|off).
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from _util import set_threads

ap = argparse.ArgumentParser()
ap.add_argument("--delta", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--models", default="whisper-tiny.en,whisper-base.en,w2v-base-960h,whisper-medium.en,w2v-large-960h")
ap.add_argument("--n", type=int, default=40, help="clips (speaker-stratified)")
ap.add_argument("--shifts", type=int, default=2, help="delta shifts per clip (controls use the same count)")
ap.add_argument("--rms-scale", choices=["auto", "on", "off"], default="auto")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
set_threads(a.threads)

import torch

from audioshield.data.manifest import read_manifest, sample_stratified
from audioshield.diagnostics import probe_model, summarize
from audioshield.io import load_audio
from audioshield.models.registry import default_device, load_model

delta = np.load(a.delta).astype(np.float32)
bj = Path(a.delta).with_name("budget.json")
budget = json.loads(bj.read_text()) if bj.exists() else {}
use_scale = {"on": True, "off": False}.get(a.rms_scale, bool(budget.get("rms_scale", False)))
rms_ref = budget.get("rms_ref")
if use_scale and not rms_ref:
    raise SystemExit("rms_scale needs rms_ref (budget.json next to delta.npy)")
recs = sample_stratified(read_manifest(a.manifest), a.n, a.seed)
clips = [(r.id, load_audio(r.path)) for r in recs]
dev = default_device()
print(f"device={dev} clips={len(clips)} shifts={a.shifts} rms_scale={use_scale} delta_rms={float(np.sqrt((delta ** 2).mean())):.6f}")

results = {}
hdr = (f"{'model':<22}{'delta':>9}{'rademach':>10}{'permuted':>10}{'spec_match':>11}{'x noise':>9}{'x spec':>8}"
       f"{'paired CI (delta - best noise)':>34}  verdict(noise/spec)")
print("\n" + hdr)
for name in a.models.split(","):
    m = load_model(name, dev)

    def enc(x, m=m):
        with torch.no_grad():
            return m.encode(torch.from_numpy(x).to(dev)).detach().cpu().numpy()

    r = summarize(probe_model(enc, clips, delta, shifts=a.shifts, rms_ref=rms_ref if use_scale else None, seed=a.seed))
    results[name] = r
    ci = "{:+.4f} [{:+.4f}, {:+.4f}]".format(r["paired_diff_noise"], r["paired_lo_noise"], r["paired_hi_noise"])
    print(f"{name:<22}{r['loss_delta']:>9.4f}{r['loss_rademacher']:>10.4f}{r['loss_permuted']:>10.4f}"
          f"{r['loss_spec_matched']:>11.4f}{r['ratio_vs_noise']:>9.2f}{r['ratio_vs_spec_matched']:>8.2f}{ci:>34}  "
          f"{r['verdict']}/{r['verdict_vs_spec']}")
    m = enc = None
    gc.collect()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

print("""
reading it (heuristic thresholds): ratio = delta loss / strongest control loss.
  none   (~1)  : delta moves this model's embeddings no more than random noise of the same energy -> no representation-level
                 transfer: the feature loss (last-layer cosine) does not carry over; change the loss / add this family.
  weak/strong  : the representation IS disturbed beyond noise. If WER barely moves anyway, the decoder absorbs it:
                 train longer, add a closer model to the ensemble, or lower the SNR.
  permuted/spec_matched close to delta -> the effect is mostly amplitude/spectral colouring, not learned structure.""")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print(f"saved {a.out}")
