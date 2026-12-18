"""Universal delta trainer (Phase 2): ONE fixed-length delta, trained on an ensemble with a feature loss,
plus an optional decoder-level (CE) loss for models that support it (v0.0.7).

Per step: sample `batch_size` clips; for each, draw ONE EOT realisation T, random circular shift of delta
(+ tile/crop; x rms(clip)/rms_ref if rms_scale), adv = T(clip + delta). Maximise, as one pooled set of terms:
  feature terms: w_m * mean_frames(1 - cos(enc_m(adv), enc_m(ref)))           for every model in cfg.models
  CE terms:      ce_weight * NLL_m(adv, pseudo_text_m[clip])                  for every model in cfg.ce_models
ref_mode="transformed" (default): ref = T(clip) with the SAME draw, so the feature loss measures delta's
effect, not the distortion T would cause anyway; "clean": ref = clip. pseudo_text_m is the model's own
transcript of the CLEAN clip, generated once and cached (pseudo_labels.py) — never regenerated under an
EOT draw. Each (sample, term) gradient is L1-normalised before accumulation (normalize_grads) so no single
model / loss type / transform draw dominates the update.
MI-FGSM sign step with cosine-decayed alpha (horizon = cfg.steps; `stop_at` stops early WITHOUT changing
the schedule, so chunked runs with WER probes in between have no saw-tooth), then exact hybrid projection.
Reference embeddings are recomputed under no_grad every step (no big RAM cache).
Checkpoint/resume: ckpt.pt (delta, momentum, step, budget, cfg); delta.npy + budget.json + delta.wav
are rewritten at every checkpoint, so an interrupted run is already usable with `apply-universal`.
Resume with the SAME `steps` (schedule horizon) and the SAME `ce_models`; a different `steps` only logs a
warning, a different `ce_models` raises (the pseudo-label cache and loss composition would no longer match).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..budget import Budget, project_hybrid
from ..io import SR, save_audio
from ..metrics.quality import rms
from ..pseudo_labels import get_or_make as get_or_make_labels
from ..pseudo_labels import safe_name
from ..runlog import truncate_history
from ..universal_config import UniversalConfig
from .eot import EOT
from .losses import encode_refs, per_model_losses


def fit_delta(delta: torch.Tensor, n: int, shift: int = 0) -> torch.Tensor:
    """torch twin of budget.fit_delta_np (differentiable w.r.t. delta)."""
    d = torch.roll(delta, shifts=int(shift), dims=-1)
    if n > d.shape[-1]:
        d = d.repeat(-(-n // d.shape[-1]))
    return d[:n]


def make_budget(cfg: UniversalConfig, clips) -> Budget:
    rms_ref = float(np.median([rms(c) for c in clips]))
    return Budget(cfg.snr_db, rms_ref, cfg.crest_max, int(cfg.length_s * SR), cfg.rms_scale)


def init_delta(cfg: UniversalConfig, budget: Budget) -> torch.Tensor:
    """Random start inside the budget (feature loss has zero gradient at delta=0 without aug)."""
    g = torch.Generator().manual_seed(cfg.seed)
    d0 = (torch.rand(budget.length, generator=g) * 2 - 1) * budget.linf
    with torch.no_grad():
        return project_hybrid(d0, budget.l2_radius, budget.linf)


def make_eot(cfg: UniversalConfig, seed: int) -> EOT:
    e = dict(cfg.eot)
    for k in ("resample_srs", "gain", "lowpass"):
        if k in e:
            e[k] = tuple(e[k])
    return EOT(sr=SR, seed=seed, **e)


def _atomic_save(obj, path: Path) -> None:
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_artifacts(out: Path, delta: torch.Tensor, g_acc, step: int, budget: Budget, cfg) -> None:
    d = delta.detach().cpu()
    _atomic_save({"delta": d, "g_acc": g_acc.detach().cpu(), "step": step,
                  "budget": budget.to_dict(), "cfg": cfg.to_dict()}, out / "ckpt.pt")
    np.save(out / "delta.npy", d.numpy())
    save_audio(out / "delta.wav", d.numpy())
    (out / "budget.json").write_text(json.dumps(budget.to_dict(), indent=2))


def train_universal(cfg: UniversalConfig, clips: list[np.ndarray], out_dir, *, clip_ids: list[str] | None = None,
                    models=None, device: str | None = None, resume: bool = True, stop_at: int | None = None,
                    init_delta_np: np.ndarray | None = None, log=print) -> dict:
    """clips: float32 mono 16 kHz arrays. clip_ids: stable id per clip (required when cfg.ce_models is non-empty,
    so pseudo-labels can be cached per clip; defaults to str(index) otherwise). models: pre-loaded objects with
    .encode(wav_tensor) — and, for any name in cfg.ce_models, .ce_loss(wav_tensor, text) and .transcribe(np_wav)
    — else loaded by name from cfg.models. stop_at: stop (and checkpoint) after this many TOTAL steps; cfg.steps
    stays the schedule horizon. init_delta_np: warm start (fresh runs only; ignored when resuming) — projected
    into this run's budget, must have length cfg.length_s*16000. Returns {"delta", "budget", "history", "step"}."""
    from ..models.registry import default_device, load_model

    device = device or default_device()
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if clip_ids is not None and len(clip_ids) != len(clips):
        raise ValueError(f"{len(clip_ids)} clip_ids for {len(clips)} clips")
    clip_rms = [rms(c) for c in clips]
    if cfg.rms_scale:                        # silent clips have no meaningful SNR (and a zero scale)
        keep = [i for i, r in enumerate(clip_rms) if r > 1e-4]
        if not keep:
            raise ValueError("rms_scale: every training clip is (near-)silent")
        if len(keep) < len(clips):
            log(f"[warn] rms_scale: dropping {len(clips) - len(keep)} near-silent clip(s) (rms < 1e-4)")
        clips, clip_rms = [clips[i] for i in keep], [clip_rms[i] for i in keep]
        if clip_ids is not None:             # keep ids aligned with the filtered clips (fixes a v0.0.7 bug)
            clip_ids = [clip_ids[i] for i in keep]
    budget = make_budget(cfg, clips)
    if models is None:
        models = [load_model(n, device) for n in cfg.models]
    weights = cfg.weights or [1.0] * len(models)
    if len(weights) != len(models):
        raise ValueError(f"{len(weights)} weights for {len(models)} models")
    by_name = dict(zip(cfg.models, models))   # canonical key is the CONFIG name, not model.name (which real
                                              # wrappers set to match it, but fakes/tests may not)
    for n in cfg.ce_models:
        if not hasattr(by_name.get(n), "ce_loss"):
            raise ValueError(f"ce_model {n!r} has no .ce_loss (only Whisper wrappers support decoder loss)")
    clip_ids = [str(i) for i in range(len(clips))] if clip_ids is None else list(clip_ids)
    if len(clip_ids) != len(clips):
        raise ValueError(f"{len(clip_ids)} clip_ids for {len(clips)} clips")
    if cfg.ce_models and clip_ids == [str(i) for i in range(len(clips))] and len(clips) > 1:
        log("[warn] ce_models set but no clip_ids given: pseudo-label cache keyed by position in `clips`, "
            "which must stay IDENTICAL across resumes/restarts for the cache to stay valid")
    pseudo: dict[str, dict[str, str]] = {}
    for n in cfg.ce_models:
        by_id = dict(zip(clip_ids, clips))
        pseudo[n] = get_or_make_labels(by_name[n].transcribe, clip_ids, by_id, out / f"pseudo_{safe_name(n)}.jsonl",
                                       model_name=n, log=log)
        n_empty = sum(1 for t in pseudo[n].values() if not t.strip())
        if n_empty:
            log(f"[warn] ce_model {n}: {n_empty}/{len(pseudo[n])} clip(s) transcribed empty; skipped for CE each time they're drawn")
    L, start = budget.length, 0
    hist_path = out / "history.jsonl"

    delta = init_delta(cfg, budget).to(device)
    warm = init_delta_np is not None
    if warm:
        w = np.asarray(init_delta_np, dtype=np.float32).reshape(-1)
        if len(w) != L:
            raise ValueError(f"init delta has {len(w)} samples but this run's delta has {L} "
                             f"(length_s={cfg.length_s}); use a matching --length-s")
        with torch.no_grad():
            delta = project_hybrid(torch.from_numpy(w).to(device), budget.l2_radius, budget.linf)
    g_acc = torch.zeros(L, device=device)
    ckpt_path = out / "ckpt.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ck["cfg"]["models"] != list(cfg.models) or ck["budget"]["length"] != L:
            raise ValueError("checkpoint was trained with different models/length; use another --out")
        if list(ck["cfg"].get("ce_models", [])) != list(cfg.ce_models):
            raise ValueError(f"checkpoint ce_models={ck['cfg'].get('ce_models', [])} differs from config "
                             f"ce_models={cfg.ce_models}; use another --out")
        if (ck["budget"]["snr_db"] != cfg.snr_db or ck["budget"]["crest_max"] != cfg.crest_max):
            raise ValueError(
                f"checkpoint budget (snr={ck['budget']['snr_db']}, crest={ck['budget']['crest_max']}) differs "
                f"from config (snr={cfg.snr_db}, crest={cfg.crest_max}); use another --out")
        if bool(ck["budget"].get("rms_scale", False)) != cfg.rms_scale:
            raise ValueError(f"checkpoint rms_scale={ck['budget'].get('rms_scale', False)} differs from config "
                             f"rms_scale={cfg.rms_scale}; use another --out")
        if warm:
            log("[warn] --init-delta ignored: resuming from an existing checkpoint")
        if ck["cfg"]["steps"] != cfg.steps:
            log(f"[warn] cfg.steps {cfg.steps} != checkpoint's {ck['cfg']['steps']}: alpha schedule horizon changed")
        delta, g_acc, start = ck["delta"].to(device), ck["g_acc"].to(device), int(ck["step"])
        budget = Budget.from_dict(ck["budget"])  # keep the ORIGINAL rms_ref
        dropped = truncate_history(hist_path, start)
        log(f"[resume] step {start}/{cfg.steps}" + (f" (dropped {dropped} stale history rows)" if dropped else ""))
    else:
        if hist_path.exists():
            hist_path.unlink()
        if warm:
            log(f"[init] warm start from a given delta (projected into budget; rms {float((delta ** 2).mean()) ** 0.5:.6f})")
    delta = delta.clone().requires_grad_(True)

    end = cfg.steps if stop_at is None else min(int(stop_at), cfg.steps)
    rng = random.Random(cfg.seed * 100_003 + start)
    eot = make_eot(cfg, cfg.seed + start) if cfg.use_eot else None
    a0, a1 = cfg.alpha_frac * budget.linf, cfg.alpha_min_frac * budget.linf
    hist: list[dict] = []
    t0 = time.time()
    log(f"[budget] rms_ref={budget.rms_ref:.5f} sigma={budget.sigma:.6f} linf={budget.linf:.6f} "
        f"(SNR {cfg.snr_db} dB @ median clip, crest<= {cfg.crest_max}), L={L}, device={device}, "
        f"steps {start}->{end} of {cfg.steps}, ref_mode={cfg.ref_mode}, normalize_grads={cfg.normalize_grads}, "
        f"rms_scale={budget.rms_scale}, ce_models={cfg.ce_models}, ce_weight={cfg.ce_weight}")
    for step in range(start, end):
        alpha = a1 + 0.5 * (a0 - a1) * (1 + math.cos(math.pi * step / cfg.steps))
        gsum = torch.zeros_like(delta)
        loss_sum, per_model = 0.0, [0.0] * len(models)
        per_ce = dict.fromkeys(cfg.ce_models, 0.0)
        for _ in range(cfg.batch_size):
            ci = rng.randrange(len(clips))
            cid = clip_ids[ci]
            xt = torch.from_numpy(clips[ci]).to(device)
            scale = clip_rms[ci] / budget.rms_ref if budget.rms_scale else 1.0
            draw = eot.draw(xt.shape[-1], device, xt.dtype) if eot is not None else None
            ref_in = draw(xt) if (draw is not None and cfg.ref_mode == "transformed") else xt
            refs = encode_refs(models, ref_in)
            adv = (xt + scale * fit_delta(delta, xt.shape[-1], rng.randrange(L))).clamp(-1, 1)
            if draw is not None:
                adv = draw(adv)
            losses = per_model_losses(models, adv, refs)
            terms = [(weights[k], losses[k], f"feat:{cfg.models[k]}") for k in range(len(models))]
            for n in cfg.ce_models:
                text = pseudo[n][cid]
                if text.strip():
                    terms.append((cfg.ce_weight, by_name[n].ce_loss(adv, text), f"ce:{n}"))
            for idx, (w, lk, label) in enumerate(terms):
                (g,) = torch.autograd.grad(lk, delta, retain_graph=idx < len(terms) - 1)
                lv = float(lk.detach())
                if not (torch.isfinite(g).all() and math.isfinite(lv)):
                    raise FloatingPointError(f"non-finite loss/gradient at step {step + 1}, term {label}: loss={lv}")
                if cfg.normalize_grads:
                    g = g / (g.abs().mean() + 1e-12)
                gsum += w * g / cfg.batch_size
                loss_sum += w * lv / cfg.batch_size
            for k in range(len(models)):                                    # bookkeeping only: re-read already-computed losses
                per_model[k] += float(losses[k].detach()) / cfg.batch_size
            for n in cfg.ce_models:
                if pseudo[n][cid].strip():
                    per_ce[n] += float(next(t[1] for t in terms if t[2] == f"ce:{n}").detach()) / cfg.batch_size
        with torch.no_grad():
            g_acc = cfg.momentum * g_acc + gsum / (gsum.abs().mean() + 1e-12)
            delta.add_(alpha * g_acc.sign())
            delta.copy_(project_hybrid(delta, budget.l2_radius, budget.linf))
        if (step + 1) % cfg.log_every == 0 or step + 1 == end or step == start:
            d_rms = float((delta.detach() ** 2).mean()) ** 0.5
            row = {"step": step + 1, "loss": loss_sum, "loss_models": per_model, "loss_ce": per_ce, "alpha": alpha,
                   "delta_rms": d_rms, "linf": float(delta.detach().abs().max()),
                   "snr_vs_ref": 20 * math.log10(budget.rms_ref / max(d_rms, 1e-12)),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            with open(hist_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"  step {row['step']:>5}  loss {loss_sum:.4f}  snr@ref {row['snr_vs_ref']:.1f} dB  "
                f"linf {row['linf']:.5f}  {row['sec']}s")
        if (step + 1) % cfg.ckpt_every == 0 or step + 1 == end:
            _write_artifacts(out, delta, g_acc, step + 1, budget, cfg)
    return {"delta": delta.detach().cpu().numpy(), "budget": budget, "history": hist, "step": max(end, start)}
