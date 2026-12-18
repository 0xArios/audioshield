"""Step 2 — encode() smoke: shapes + gradient + feature-loss sanity on real models.

  python scripts/smoke_encode.py --manifest manifests/test-clean-en.jsonl --threads 1 [--models ...]
"""
import argparse
import math

import torch
from _util import Checks, get_clip, set_threads

from audioshield.attacks.losses import cos_loss
from audioshield.models.registry import default_device, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--manifest")
ap.add_argument("--models", default="whisper-tiny.en,w2v-base-960h")
ap.add_argument("--eps", type=float, default=0.003)
ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
set_threads(a.threads)
dev = default_device()
chk = Checks()
x = get_clip(a.manifest)
T = len(x)
xt = torch.from_numpy(x).to(dev)
print(f"device={dev} clip={T / 16000:.2f}s ({T} samples)")

for mname in a.models.split(","):
    m = load_model(mname, dev)
    with torch.no_grad():
        e = m.encode(xt)
    if mname.startswith("whisper-"):
        expect = min(1500, math.ceil(T / 320))
        chk(f"{mname} frames == ceil(T/320)={expect} (valid part of the 30 s encoder output)",
            e.shape[0] == expect and e.shape[1] == m.model.dims.n_audio_state, f"shape={tuple(e.shape)}")
    else:
        expect = (T - 400) // 320 + 1   # wav2vec2 CNN: kernel 400, hop 320
        chk(f"{mname} frames ~= {expect}", abs(e.shape[0] - expect) <= 2, f"shape={tuple(e.shape)}")
    chk(f"{mname} embeddings finite", bool(torch.isfinite(e).all()))

    chk(f"{mname} cos_loss(x, x) == 0", float(cos_loss(e, e)) < 1e-6)
    delta = (torch.rand(T, generator=torch.Generator().manual_seed(0)) * 2 - 1).to(dev) * a.eps
    delta.requires_grad_(True)
    adv = (xt + delta).clamp(-1, 1)
    loss_t = cos_loss(m.encode(adv), e)
    (g,) = torch.autograd.grad(loss_t, delta)
    loss = float(loss_t.detach())
    chk(f"{mname} loss(x+random delta) > 0 and finite", 0 < loss < 2.0, f"loss={loss:.5f}")
    chk(f"{mname} grad reaches delta: finite, non-zero", bool(torch.isfinite(g).all()) and float(g.norm()) > 1e-12,
        f"||g||={float(g.norm()):.4g}, nonzero={float((g != 0).float().mean()) * 100:.1f}%")

    d0 = torch.zeros(T, device=dev, requires_grad=True)   # informational: the zero-start trap
    g_zero = torch.autograd.grad(cos_loss(m.encode((xt + d0).clamp(-1, 1)), e), d0)[0]
    print(f"      info: ||grad|| at delta=0 without aug = {float(g_zero.norm()):.3g} (expected ~0: 1-cos is flat at identity)")

    # a few ascent steps should raise the loss => gradient points the right way
    d = delta.detach().clone()
    for _ in range(5):
        d.requires_grad_(True)
        l = cos_loss(m.encode((xt + d).clamp(-1, 1)), e)
        (gg,) = torch.autograd.grad(l, d)
        d = (d.detach() + a.eps / 5 * gg.sign()).clamp(-a.eps, a.eps)
    with torch.no_grad():
        l5 = float(cos_loss(m.encode((xt + d).clamp(-1, 1)), e))
    chk(f"{mname} 5 sign-ascent steps raise the loss", l5 > loss, f"{loss:.5f} -> {l5:.5f}")
    m = None
chk.exit()
