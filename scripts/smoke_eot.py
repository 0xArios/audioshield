"""Step 1 — EOT gradient smoke. Each transform alone, on REAL models, must give a gradient that
reaches delta: finite, non-zero, bounded. Also checks that EOT noise is seedable.

  python scripts/smoke_eot.py --manifest manifests/test-clean-en.jsonl --threads 1
Loss = feature loss (1 - cos) of the encoder embeddings vs the clean clip. delta starts RANDOM
(a zero start gives an exactly-zero gradient for this loss without augmentation).
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from _util import Checks, get_clip, set_threads

from audioshield.attacks.eot import EOT
from audioshield.attacks.losses import cos_loss
from audioshield.models.registry import default_device, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--manifest")
ap.add_argument("--models", default="whisper-tiny.en,w2v-base-960h")
ap.add_argument("--eps", type=float, default=0.003)
ap.add_argument("--max-norm", type=float, default=1e4, help="upper bound on ||grad||_2")
ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
set_threads(a.threads)
dev = default_device()
chk = Checks()
x = get_clip(a.manifest)
xt = torch.from_numpy(x).to(dev)
print(f"device={dev} torch={torch.__version__} clip={len(x) / 16000:.2f}s eps={a.eps}")

# --- seeding (no model needed) ---
probe = torch.from_numpy(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.05).to(dev)
e1, e2, e3 = EOT(seed=7, noise_std=1e-3), EOT(seed=7, noise_std=1e-3), EOT(seed=8, noise_std=1e-3)
same = all(torch.equal(e1(probe), e2(probe)) for _ in range(3))
chk("EOT same seed -> identical outputs (3 calls)", same)
chk("EOT different seed -> different outputs", not torch.equal(e3(probe), EOT(seed=7, noise_std=1e-3)(probe)))
n1, n2 = e1.apply("noise", probe), e1.apply("noise", probe)
chk("EOT noise advances its generator (successive calls differ)", not torch.equal(n1, n2))

# --- gradient per transform on real models ---
for mname in a.models.split(","):
    m = load_model(mname, dev)
    with torch.no_grad():
        ref = m.encode(xt)
    print(f"\n== {mname}: encode -> {tuple(ref.shape)}")
    g_gen = torch.Generator().manual_seed(0)
    delta = ((torch.rand(len(x), generator=g_gen) * 2 - 1) * a.eps).to(dev).requires_grad_(True)

    def grad_for(aug, m=m, ref=ref, delta=delta):
        adv = (xt + delta).clamp(-1, 1)
        if aug is not None:
            adv = aug(adv)
        loss = cos_loss(m.encode(adv), ref)
        (g,) = torch.autograd.grad(loss, delta)
        return float(loss.detach()), g

    l0, g0 = grad_for(None)
    print(f"{'transform':<15}{'loss':>9}{'||g||2':>12}{'max|g|':>12}{'nonzero%':>10}{'cos(g,g_noaug)':>16}")
    rows = [("none", l0, g0)]
    eot = EOT(seed=0)
    for name in list(EOT.TRANSFORMS) + ["full(__call__)"]:
        aug = eot if name.startswith("full") else (lambda t, n=name, e=eot: e.apply(n, t))
        rows.append((name, *grad_for(aug)))
    for name, loss, g in rows:
        norm, mx = float(g.norm()), float(g.abs().max())
        nz = float((g.abs() > 1e-12 * max(mx, 1e-30)).float().mean()) * 100
        cs = float(F.cosine_similarity(g, g0, dim=0)) if name != "none" else 1.0
        print(f"{name:<15}{loss:>9.4f}{norm:>12.4g}{mx:>12.4g}{nz:>9.1f}%{cs:>16.3f}")
        ok = bool(torch.isfinite(g).all()) and 1e-12 < norm < a.max_norm
        chk(f"{mname} grad[{name}] finite, 0 < ||g|| < {a.max_norm:g}", ok, f"||g||={norm:.3g}")
        if name != "none" and not (1e-3 < norm / max(float(g0.norm()), 1e-30) < 1e3):
            chk.warn(f"{mname} grad[{name}] norm differs >1000x from the no-aug gradient")
    m = None
chk.exit()
