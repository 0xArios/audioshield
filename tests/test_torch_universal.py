"""Torch-dependent Phase 2 tests (skipped when torch/torchaudio are missing). Use FAKE encoders, no weights."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

import torch.nn.functional as F

from audioshield.attacks.eot import EOT
from audioshield.attacks.losses import cos_loss, encode_refs, ensemble_loss
from audioshield.attacks.universal import fit_delta, init_delta, make_budget, train_universal
from audioshield.budget import crest_factor, fit_delta_np, project_hybrid
from audioshield.universal_config import UniversalConfig

pytestmark = pytest.mark.torch
SR = 16000


class FakeEnc:
    """Stand-in for WhisperASR/CTCASR: .encode((T,)) -> (frames, d), differentiable, no weights."""
    name = "fake"

    def __init__(self, d=8, seed=0):
        torch.manual_seed(seed)
        self.conv = torch.nn.Conv1d(1, d, 400, stride=320)
        for p in self.conv.parameters():
            p.requires_grad_(False)

    def encode(self, wav):
        return torch.tanh(self.conv(wav[None, None]))[0].T


class FakeCEModel(FakeEnc):
    """Adds .ce_loss(wav, text) and .transcribe(wav_np)->str on top of FakeEnc's .encode, with NO shared
    weights requirement with real Whisper -- just enough structure to exercise the trainer's CE path:
    a linear head over the first `tlen` encoder frames predicts one of `vocab` symbols per position; the
    "text" is mapped to target ids by char code, so changing the waveform changes the logits (and the loss)
    while transcribe() gives a deterministic, cacheable string."""

    def __init__(self, d=8, seed=0, vocab=5, tlen=3):
        super().__init__(d, seed)
        torch.manual_seed(seed + 97)
        self.head = torch.nn.Linear(d, vocab)
        for p in self.head.parameters():
            p.requires_grad_(False)
        self.vocab, self.tlen = vocab, tlen

    def _logits(self, wav):
        e = self.encode(wav)[: self.tlen]
        if e.shape[0] < self.tlen:
            e = F.pad(e, (0, 0, 0, self.tlen - e.shape[0]))
        return self.head(e)

    def _ids(self, text):
        ids = [ord(c) % self.vocab for c in (text or "a")[: self.tlen]]
        return ids + [0] * (self.tlen - len(ids))

    def ce_loss(self, wav, text):
        return F.cross_entropy(self._logits(wav), torch.tensor(self._ids(text)))

    @torch.no_grad()
    def transcribe(self, wav_np):
        ids = self._logits(torch.from_numpy(wav_np)).argmax(-1).tolist()
        return "".join(chr(97 + i) for i in ids)


def _clips(n=3, dur=1.0):
    t = np.arange(int(dur * SR)) / SR
    return [(0.3 * np.sin(2 * np.pi * (200 + 150 * k) * t)).astype(np.float32) for k in range(n)]


def _cfg(**kw):
    base = {"models": ["fake"], "length_s": 1.0, "snr_db": 10.0, "steps": 8, "batch_size": 2,
            "log_every": 1, "ckpt_every": 4, "use_eot": False, "seed": 0}
    return UniversalConfig(**{**base, **kw})


def test_eot_seeded_and_noise_advances():
    x = torch.randn(16000) * 0.05
    a, b, c = (EOT(seed=s, noise_std=1e-3) for s in (7, 7, 8))
    for _ in range(3):
        assert torch.equal(a(x), b(x))
    assert not torch.equal(c(x), EOT(seed=7, noise_std=1e-3)(x))
    assert not torch.equal(a.apply("noise", x), a.apply("noise", x))


@pytest.mark.parametrize("name", EOT.TRANSFORMS)
def test_eot_each_transform_passes_gradient(name):
    x = (torch.randn(16000) * 0.05).requires_grad_(True)
    y = EOT(seed=0).apply(name, x)
    assert y.shape == x.shape
    (y * torch.randn_like(y)).sum().backward()
    assert torch.isfinite(x.grad).all() and 0 < float(x.grad.norm()) < 1e4


def test_fit_delta_matches_numpy_and_backprops():
    d = torch.arange(10, dtype=torch.float32)
    for n, s in [(4, 0), (4, 3), (25, 0), (25, 5)]:
        np.testing.assert_array_equal(fit_delta(d, n, s).numpy(), fit_delta_np(d.numpy(), n, s))
    d = d.clone().requires_grad_(True)
    fit_delta(d, 25, 3).sum().backward()
    assert float(d.grad.sum()) == 25.0


def test_project_hybrid_torch_matches_numpy():
    n = 20000
    d = np.random.default_rng(0).standard_normal(n).astype(np.float32) * 0.01
    zn = project_hybrid(d, 0.05 * np.sqrt(n) * 0.03, 0.004)
    zt = project_hybrid(torch.from_numpy(d), 0.05 * np.sqrt(n) * 0.03, 0.004)
    np.testing.assert_allclose(zt.numpy(), zn, atol=1e-6)
    assert crest_factor(zt) <= 0.004 / (0.05 * 0.03) + 1e-2


def test_cos_loss_flat_at_identity_but_not_elsewhere():
    m, x = FakeEnc(), torch.from_numpy(_clips(1)[0])
    ref = encode_refs([m], x)
    d0 = torch.zeros_like(x, requires_grad=True)
    (g0,) = torch.autograd.grad(cos_loss(m.encode(x + d0), ref[0]), d0)
    assert float(g0.norm()) < 1e-6                              # the zero-start trap
    d1 = (torch.randn_like(x) * 0.02).requires_grad_(True)
    (g1,) = torch.autograd.grad(cos_loss(m.encode(x + d1), ref[0]), d1)
    assert float(g1.norm()) > 1e-6
    with pytest.raises(ValueError):
        cos_loss(torch.zeros(3, 4), torch.zeros(3, 5))


def _noaug(models, clips, delta, n_shifts=32):
    """Expected no-aug ensemble loss under the training distribution (uniform random circular shift): average
    over `n_shifts` evenly spaced shifts x all clips. A single shift is a high-variance estimate (an init can be an
    outlier at shift 0), which is why shift-0 comparisons flake."""
    L, tot, k = len(delta), 0.0, 0
    with torch.no_grad():
        for c in clips:
            x = torch.from_numpy(c)
            refs = encode_refs(models, x)
            for shift in range(0, L, max(L // n_shifts, 1)):
                adv = (x + fit_delta(torch.from_numpy(np.asarray(delta)), len(c), shift)).clamp(-1, 1)
                tot += float(ensemble_loss(models, [1.0] * len(models), adv, refs))
                k += 1
    return tot / k


def test_train_universal_budget_loss_artifacts(tmp_path):
    steps = 24                      # enough steps for a clear margin over the random init (8 gave +14 %)
    clips, models, cfg = _clips(), [FakeEnc()], _cfg(steps=steps, ckpt_every=4)
    res = train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=False, log=lambda *_: None)
    b, delta = res["budget"], res["delta"]
    assert float(np.abs(delta).max()) <= b.linf * (1 + 1e-6)
    assert float(np.sqrt((delta ** 2).mean())) <= b.sigma * (1 + 1e-3)
    assert len(res["history"]) == steps and all(np.isfinite(h["loss"]) for h in res["history"])
    init = init_delta(cfg, make_budget(cfg, clips)).numpy()
    l_trained, l_init = _noaug(models, clips, delta), _noaug(models, clips, init)
    assert l_trained > l_init, f"trained {l_trained:.5f} <= init {l_init:.5f} (32-shift expectation, {steps} steps)"
    for f in ("ckpt.pt", "delta.npy", "delta.wav", "budget.json", "history.jsonl"):
        assert (tmp_path / f).exists()
    ck = torch.load(tmp_path / "ckpt.pt", weights_only=True)
    assert ck["step"] == steps and tuple(ck["delta"].shape) == (16000,)
    np.testing.assert_array_equal(np.load(tmp_path / "delta.npy"), ck["delta"].numpy())


def test_eot_draw_is_one_affine_realisation():
    """Same draw on clean and protected clip: T(x+d) - T(x) == T(d) - T(0)  (so ref = T(x) isolates delta)."""
    e = EOT(seed=3, noise_std=1e-3, p_lowpass=1.0)
    for _ in range(4):                                       # several draws: different mid-rates / cutoffs
        draw = e.draw(16000)
        x, d = torch.randn(16000) * 0.05, torch.randn(16000) * 0.002
        lhs = draw(x + d) - draw(x)
        rhs = draw(d) - draw(torch.zeros(16000))
        torch.testing.assert_close(lhs, rhs, atol=1e-5, rtol=1e-4)
        assert torch.equal(draw(x), draw(x))                 # deterministic once drawn
    assert not torch.equal(e.draw(16000).noise, e.draw(16000).noise)


def test_per_model_losses_length_mismatch_raises():
    m, x = FakeEnc(), torch.from_numpy(_clips(1)[0])
    refs = encode_refs([m], x)
    with pytest.raises(ValueError):
        ensemble_loss([m, m], [1.0], x, refs)
    with pytest.raises(ValueError):
        ensemble_loss([m], [1.0, 1.0], x, refs)
    with pytest.raises(ValueError):
        from audioshield.attacks.losses import per_model_losses
        per_model_losses([m, m], x, refs)


def test_train_universal_stop_at_keeps_schedule_and_history(tmp_path):
    clips, models = _clips(), [FakeEnc()]
    cfg = _cfg(steps=8, ckpt_every=2)
    r1 = train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=False, stop_at=4,
                         log=lambda *_: None)
    assert r1["step"] == 4 and torch.load(tmp_path / "ckpt.pt", weights_only=True)["step"] == 4
    r2 = train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=True, log=lambda *_: None)
    assert r2["step"] == 8 and r2["history"][0]["step"] == 5
    rows = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == sorted({r["step"] for r in rows})          # no duplicates
    b = r2["budget"]
    a0, a1 = cfg.alpha_frac * b.linf, cfg.alpha_min_frac * b.linf
    want = a1 + 0.5 * (a0 - a1) * (1 + np.cos(np.pi * 4 / 8))                          # horizon = cfg.steps, not stop_at
    assert next(r for r in rows if r["step"] == 5)["alpha"] == pytest.approx(want)


def test_resume_drops_stale_history_rows(tmp_path):
    clips, models = _clips(), [FakeEnc()]
    cfg = _cfg(steps=6, ckpt_every=2)
    train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=False, stop_at=4, log=lambda *_: None)
    with open(tmp_path / "history.jsonl", "a") as f:     # crash after logging step 5 but before checkpointing it
        f.write(json.dumps({"step": 5, "loss": 123.0}) + "\n")
    train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=True, log=lambda *_: None)
    rows = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    steps = [r["step"] for r in rows]
    assert steps == [1, 2, 3, 4, 5, 6] and all(r["loss"] != 123.0 for r in rows)


def test_resume_rejects_different_budget(tmp_path):
    clips, models = _clips(), [FakeEnc()]
    train_universal(_cfg(steps=2, ckpt_every=1), clips, tmp_path, models=models, device="cpu", resume=False,
                    log=lambda *_: None)
    with pytest.raises(ValueError):
        train_universal(_cfg(steps=4, snr_db=20.0), clips, tmp_path, models=models, device="cpu", resume=True,
                        log=lambda *_: None)
    with pytest.raises(ValueError):
        train_universal(_cfg(steps=4, crest_max=2.0), clips, tmp_path, models=models, device="cpu", resume=True,
                        log=lambda *_: None)


class NanEnc(FakeEnc):
    def encode(self, wav):
        return super().encode(wav) * float("nan")


def test_nonfinite_guard(tmp_path):
    with pytest.raises(FloatingPointError):
        train_universal(_cfg(steps=2), _clips(), tmp_path, models=[NanEnc()], device="cpu", resume=False,
                        log=lambda *_: None)


@pytest.mark.parametrize("kw", [{"ref_mode": "clean"}, {"normalize_grads": False},
                                {"ref_mode": "transformed", "use_eot": True}])
def test_train_universal_modes_and_per_model_history(tmp_path, kw):
    clips = _clips(2)
    models = [FakeEnc(seed=0), FakeEnc(seed=1)]
    cfg = _cfg(steps=3, batch_size=1, models=["a", "b"], **kw)
    res = train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=False, log=lambda *_: None)
    h = res["history"][-1]
    assert len(h["loss_models"]) == 2 and h["loss"] == pytest.approx(sum(h["loss_models"]))
    assert float(np.abs(res["delta"]).max()) <= res["budget"].linf * (1 + 1e-6)


def test_train_universal_resume(tmp_path):
    clips, models = _clips(), [FakeEnc()]
    cfg8 = _cfg(steps=8, ckpt_every=2)
    cfg4 = UniversalConfig(**{**cfg8.to_dict(), "steps": 4})
    train_universal(cfg4, clips, tmp_path, models=models, device="cpu", resume=False, log=lambda *_: None)
    assert torch.load(tmp_path / "ckpt.pt", weights_only=True)["step"] == 4
    res = train_universal(cfg8, clips, tmp_path, models=models, device="cpu", resume=True, log=lambda *_: None)
    assert res["history"][0]["step"] == 5 and res["history"][-1]["step"] == 8
    assert torch.load(tmp_path / "ckpt.pt", weights_only=True)["step"] == 8
    assert float(np.abs(res["delta"]).max()) <= res["budget"].linf * (1 + 1e-6)


def test_train_universal_rejects_mismatched_checkpoint(tmp_path):
    clips, models = _clips(), [FakeEnc()]
    train_universal(_cfg(steps=2, ckpt_every=1), clips, tmp_path, models=models, device="cpu",
                    resume=False, log=lambda *_: None)
    with pytest.raises(ValueError):
        train_universal(_cfg(steps=4, models=["other"]), clips, tmp_path, models=models, device="cpu",
                        resume=True, log=lambda *_: None)


def test_train_universal_with_eot(tmp_path):
    clips, models = _clips(2), [FakeEnc()]
    res = train_universal(_cfg(steps=3, use_eot=True, batch_size=1), clips, tmp_path, models=models,
                          device="cpu", resume=False, log=lambda *_: None)
    assert float(np.abs(res["delta"]).max()) <= res["budget"].linf * (1 + 1e-6)
    assert all(np.isfinite(h["loss"]) for h in res["history"])


def _loud_quiet_clips():
    t = np.arange(16000) / SR
    return [(a * np.sin(2 * np.pi * (200 + 120 * k) * t)).astype(np.float32) for k, a in enumerate((0.05, 0.2, 0.4))]


def test_train_universal_rms_scale_budget_and_resume_guard(tmp_path):
    clips, models = _loud_quiet_clips(), [FakeEnc()]
    cfg = _cfg(steps=4, ckpt_every=2, rms_scale=True, batch_size=3)
    res = train_universal(cfg, clips, tmp_path, models=models, device="cpu", resume=False, log=lambda *_: None)
    b = res["budget"]
    assert b.rms_scale is True and b.rms_ref == pytest.approx(float(np.median([float(np.sqrt((c ** 2).mean())) for c in clips])))
    assert float(np.abs(res["delta"]).max()) <= b.linf * (1 + 1e-6)
    assert json.loads((tmp_path / "budget.json").read_text())["rms_scale"] is True
    with pytest.raises(ValueError):                                   # resuming with a different rms_scale is refused
        train_universal(_cfg(steps=6, rms_scale=False), clips, tmp_path, models=models, device="cpu", resume=True,
                        log=lambda *_: None)


def test_train_universal_rms_scale_drops_silent_clips(tmp_path):
    clips = _loud_quiet_clips() + [np.zeros(16000, np.float32)]
    msgs = []
    res = train_universal(_cfg(steps=2, rms_scale=True), clips, tmp_path, models=[FakeEnc()], device="cpu",
                          resume=False, log=msgs.append)
    assert any("near-silent" in m for m in msgs) and np.isfinite(res["budget"].rms_ref) and res["budget"].rms_ref > 0.01
    with pytest.raises(ValueError):
        train_universal(_cfg(steps=2, rms_scale=True), [np.zeros(16000, np.float32)], tmp_path / "z",
                        models=[FakeEnc()], device="cpu", resume=False, log=lambda *_: None)


def test_init_delta_warm_start_projection_length_and_resume_ignored(tmp_path):
    clips, models = _clips(), [FakeEnc()]
    cfg = _cfg(steps=4, ckpt_every=2)
    b = make_budget(cfg, clips)
    big = (np.random.default_rng(0).standard_normal(16000) * 10 * b.sigma).astype(np.float32)   # outside the budget
    r0 = train_universal(cfg, clips, tmp_path / "a", models=models, device="cpu", resume=False, stop_at=0,
                         init_delta_np=big, log=lambda *_: None)                                  # no steps: just the warm start
    np.testing.assert_allclose(r0["delta"], project_hybrid(torch.from_numpy(big), b.l2_radius, b.linf).numpy(), atol=1e-7)
    assert float(np.abs(r0["delta"]).max()) <= b.linf * (1 + 1e-6)
    d_rand = init_delta(cfg, b).numpy()
    assert not np.allclose(r0["delta"], d_rand)                                                    # really not the random init
    with pytest.raises(ValueError, match="samples"):
        train_universal(cfg, clips, tmp_path / "b", models=models, device="cpu", resume=False,
                        init_delta_np=np.zeros(100, np.float32), log=lambda *_: None)
    train_universal(cfg, clips, tmp_path / "c", models=models, device="cpu", resume=False, stop_at=2, log=lambda *_: None)
    msgs = []
    train_universal(cfg, clips, tmp_path / "c", models=models, device="cpu", resume=True, init_delta_np=big, log=msgs.append)
    assert any("ignored" in m for m in msgs)


# ---------- CE / decoder loss (v0.0.7) ----------
def test_ce_model_must_support_ce_loss(tmp_path):
    with pytest.raises(ValueError, match="ce_loss"):
        train_universal(_cfg(models=["a", "b"], ce_models=["b"]), _clips(2), tmp_path,
                        models=[FakeEnc(), FakeEnc()], device="cpu", resume=False, log=lambda *_: None)


def test_train_universal_with_ce_moves_loss_and_caches_labels(tmp_path):
    clips, ids = _clips(3), ["c0", "c1", "c2"]
    models = [FakeEnc(seed=0), FakeCEModel(seed=1)]
    cfg = _cfg(steps=6, batch_size=2, ckpt_every=3, models=["feat", "dec"], ce_models=["dec"], ce_weight=0.7)
    res = train_universal(cfg, clips, tmp_path, clip_ids=ids, models=models, device="cpu", resume=False,
                          log=lambda *_: None)
    assert (tmp_path / "pseudo_dec.jsonl").exists()
    cached = {json.loads(line)["id"] for line in (tmp_path / "pseudo_dec.jsonl").read_text().splitlines()}
    assert cached == set(ids)
    h = res["history"][-1]
    assert set(h["loss_ce"]) == {"dec"} and h["loss_ce"]["dec"] > 0
    assert h["loss"] == pytest.approx(h["loss_models"][0] + h["loss_models"][1] + 0.7 * h["loss_ce"]["dec"], rel=1e-5)
    assert float(np.abs(res["delta"]).max()) <= res["budget"].linf * (1 + 1e-6)

    # re-running with the SAME out_dir and ids reuses the cache (no new transcribe calls -> same labels)
    calls = []
    orig_transcribe = models[1].transcribe

    def counting_transcribe(x, _orig=orig_transcribe):
        calls.append(1)
        return _orig(x)

    models[1].transcribe = counting_transcribe
    train_universal(UniversalConfig(**{**cfg.to_dict(), "steps": 6}), clips, tmp_path, clip_ids=ids,
                    models=models, device="cpu", resume=True, log=lambda *_: None)
    assert calls == []   # nothing left to do: checkpoint already at step 6, and labels were already cached


def test_ce_weight_scales_aggregate_but_not_raw_components(tmp_path):
    """loss_models / loss_ce store RAW (unweighted) per-term values -- identical across runs that only differ
    in ce_weight, as long as nothing has actually been updated yet (step 0, same init, same seed). Only the
    aggregate `loss` (and the gradient actually applied) depends on ce_weight."""
    def run(w, out):
        torch.manual_seed(0)
        models = [FakeCEModel(seed=1)]
        cfg = _cfg(steps=1, batch_size=1, models=["dec"], ce_models=["dec"], ce_weight=w, use_eot=False)
        return train_universal(cfg, _clips(1), out, clip_ids=["c0"], models=models, device="cpu",
                               resume=False, log=lambda *_: None)["history"][0]
    h1, h3 = run(1.0, tmp_path / "w1"), run(3.0, tmp_path / "w3")
    assert h1["loss_models"] == pytest.approx(h3["loss_models"])
    assert h1["loss_ce"]["dec"] == pytest.approx(h3["loss_ce"]["dec"])
    feat = h1["loss_models"][0]
    assert (h3["loss"] - feat) == pytest.approx(3.0 * (h1["loss"] - feat), rel=1e-4)


def test_ce_skips_empty_pseudo_label_without_crashing(tmp_path):
    class SilentCE(FakeCEModel):
        @torch.no_grad()
        def transcribe(self, wav_np):
            return "   "   # whitespace-only: must be treated as empty and skipped for CE each draw

    msgs = []
    res = train_universal(_cfg(steps=2, models=["dec"], ce_models=["dec"]), _clips(2), tmp_path, clip_ids=["c0", "c1"],
                          models=[SilentCE(seed=0)], device="cpu", resume=False, log=msgs.append)
    assert any("empty" in m for m in msgs)
    assert all(v == 0.0 for h in res["history"] for v in h["loss_ce"].values())   # never contributed
    assert float(np.abs(res["delta"]).max()) <= res["budget"].linf * (1 + 1e-6)   # still trained fine on feature loss alone... 
    # ^ note: models=["dec"] only, no separate feature model, but encode() feature term for "dec" itself still fires


def test_ce_models_mismatch_on_resume_raises(tmp_path):
    models = [FakeEnc(seed=0), FakeCEModel(seed=1)]
    cfg_names = ["feat", "dec"]
    train_universal(_cfg(steps=2, ckpt_every=1, models=cfg_names, ce_models=["dec"]), _clips(2), tmp_path,
                    clip_ids=["c0", "c1"], models=models, device="cpu", resume=False, log=lambda *_: None)
    with pytest.raises(ValueError, match="ce_models"):
        train_universal(_cfg(steps=4, models=cfg_names, ce_models=[]), _clips(2), tmp_path, clip_ids=["c0", "c1"],
                        models=models, device="cpu", resume=True, log=lambda *_: None)


def test_clip_ids_length_mismatch_raises(tmp_path):
    with pytest.raises(ValueError, match="clip_ids"):
        train_universal(_cfg(steps=1), _clips(3), tmp_path, clip_ids=["a", "b"], models=[FakeEnc()], device="cpu",
                        resume=False, log=lambda *_: None)


def test_clip_ids_default_and_warns_without_ids_when_ce_models_set(tmp_path):
    msgs = []
    train_universal(_cfg(steps=1, models=["dec"], ce_models=["dec"]), _clips(2), tmp_path,
                    models=[FakeCEModel(seed=0)], device="cpu", resume=False, log=msgs.append)
    assert any("no clip_ids given" in m for m in msgs)
    assert (tmp_path / "pseudo_dec.jsonl").exists()


def test_rms_scale_silent_clip_drop_keeps_clip_ids_aligned(tmp_path):
    """Regression (v0.0.7): explicit clip_ids must be filtered in lockstep when rms_scale drops silent clips,
    otherwise ids/clips misalign (or a spurious length-mismatch error fires)."""
    clips = [*_loud_quiet_clips(), np.zeros(16000, np.float32)]
    ids = ["loud", "mid", "quiet", "silent"]
    cfg = _cfg(steps=1, models=["dec"], ce_models=["dec"], rms_scale=True)
    res = train_universal(cfg, clips, tmp_path, clip_ids=ids, models=[FakeCEModel(seed=0)], device="cpu",
                          resume=False, log=lambda *_: None)
    cached_ids = {json.loads(line)["id"] for line in (tmp_path / "pseudo_dec.jsonl").read_text().splitlines()}
    assert cached_ids == {"loud", "mid", "quiet"}            # "silent" dropped, not misattributed to another id
    assert float(np.abs(res["delta"]).max()) <= res["budget"].linf * (1 + 1e-6)
