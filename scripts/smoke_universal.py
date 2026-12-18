"""Step 4 — universal-delta smoke: few steps / few clips on tiny + w2v. Checks that the loss moves, that
delta stays inside the budget, that artifacts + resume work. Prints (does not assert) whether the trained
delta beats its own random init and a same-budget Rademacher control on the no-aug loss.

  python scripts/smoke_universal.py --manifest manifests/test-clean-en.jsonl --threads 1
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from _util import Checks, get_clip, set_threads

from audioshield.attacks.losses import encode_refs, ensemble_loss
from audioshield.attacks.universal import fit_delta, init_delta, train_universal
from audioshield.models.registry import default_device, load_model
from audioshield.universal_config import UniversalConfig

ap = argparse.ArgumentParser()
ap.add_argument("--manifest")
ap.add_argument("--models", default="whisper-tiny.en,w2v-base-960h")
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--clips", type=int, default=3)
ap.add_argument("--snr", type=float, default=30.0)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
set_threads(a.threads)
dev = default_device()
chk = Checks()
names = a.models.split(",")
clips = [get_clip(a.manifest, i, max_seconds=5.0) for i in range(a.clips)]
cfg = UniversalConfig(models=names, length_s=5.0, snr_db=a.snr, steps=a.steps, batch_size=1,
                      log_every=2, ckpt_every=5, threads=a.threads or None)
models = [load_model(n, dev) for n in names]
out = Path(a.out or tempfile.mkdtemp(prefix="univ_smoke_"))
print(f"device={dev} out={out}")

res = train_universal(cfg, clips, out, models=models, device=dev, resume=False)
b, delta = res["budget"], res["delta"]
loss = [h["loss"] for h in res["history"]]
chk("history has >=2 finite entries", len(loss) >= 2 and all(np.isfinite(loss)), f"{[round(v, 4) for v in loss]}")
chk("loss moves (not constant)", max(loss) - min(loss) > 1e-9)
chk("delta within L-inf cap", float(np.abs(delta).max()) <= b.linf * (1 + 1e-6), f"{np.abs(delta).max():.6f} <= {b.linf:.6f}")
chk("delta RMS within budget (SNR@ref >= target - 0.05 dB)",
    20 * np.log10(b.rms_ref / np.sqrt((delta ** 2).mean())) >= a.snr - 0.05,
    f"{20 * np.log10(b.rms_ref / np.sqrt((delta ** 2).mean())):.2f} dB")
chk("delta non-trivial", float(np.abs(delta).max()) > 0)
for f in ("ckpt.pt", "delta.npy", "delta.wav", "budget.json", "history.jsonl"):
    chk(f"artifact {f}", (out / f).exists())


def noaug_loss(d):
    tot = 0.0
    with torch.no_grad():
        for c in clips:
            xt = torch.from_numpy(c).to(dev)
            refs = encode_refs(models, xt)
            adv = (xt + fit_delta(torch.from_numpy(np.asarray(d)).to(dev), len(c), 0)).clamp(-1, 1)
            tot += float(ensemble_loss(models, [1.0] * len(models), adv, refs)) / len(clips)
    return tot


rad = np.random.default_rng(0).choice([-1.0, 1.0], len(delta)).astype(np.float32) * b.sigma
l_init, l_fin, l_rad = noaug_loss(init_delta(cfg, b).numpy()), noaug_loss(delta), noaug_loss(rad)
print(f"info: no-aug ensemble loss  init={l_init:.5f}  trained={l_fin:.5f}  rademacher-control={l_rad:.5f}")
if l_fin <= l_init:
    chk.warn("trained delta did not beat its random init after so few steps (try --steps 30)")

# resume: 2 more steps continue from the saved step
cfg2 = UniversalConfig(**{**cfg.to_dict(), "steps": a.steps + 2})
res2 = train_universal(cfg2, clips, out, models=models, device=dev, resume=True)
last = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()][-1]
chk("resume continues from checkpoint", last["step"] == a.steps + 2, f"last logged step={last['step']}")
chk("resumed delta still within budget", float(np.abs(res2["delta"]).max()) <= b.linf * (1 + 1e-6))
chk.exit()
