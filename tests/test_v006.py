"""v0.0.6 (numpy): rms-scaled delta, paired WER, transfer-diagnostic controls, data stage, init-delta CLI plumbing."""
import csv
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import tone

from audioshield.budget import Budget, apply_delta_np, effective_delta_np
from audioshield.cli import main
from audioshield.data.manifest import scan_librispeech
from audioshield.diagnostics import (
    CONDS,
    cos_loss_np,
    make_controls,
    probe_model,
    summarize,
    verdict,
)
from audioshield.io import load_audio
from audioshield.metrics.paired import paired_delta, paired_markdown, paired_table
from audioshield.metrics.quality import rms, snr_db

ROOT = Path(__file__).resolve().parents[1]


# ---------- rms-scaled delta ----------
def test_budget_rms_scale_roundtrip():
    b = Budget(30.0, 0.05, 3.0, 1000, True)
    assert Budget.from_dict(b.to_dict()) == b
    assert Budget.from_dict({"snr_db": 30, "rms_ref": 0.05, "length": 1000}).rms_scale is False   # old budget.json


def test_effective_delta_constant_snr_with_rms_ref():
    delta = (np.random.default_rng(0).choice([-1.0, 1.0], 8000) * 0.002).astype(np.float32)   # sigma 0.002
    rms_ref = 0.2
    for amp in (0.05, 0.2, 0.6):
        x = tone(300, dur=1.0, amp=amp)
        d, scale = effective_delta_np(x, delta, 0, rms_ref)
        assert scale == pytest.approx(rms(x) / rms_ref)
        assert 20 * np.log10(rms(x) / rms(d)) == pytest.approx(20 * np.log10(rms_ref / 0.002), abs=1e-3)   # same SNR
    _, s_off = effective_delta_np(x, delta, 0, None)
    assert s_off == 1.0


def test_apply_delta_np_min_snr_on_top_of_rms_scale():
    delta = np.full(4000, 0.01, np.float32)
    x = tone(300, dur=0.5, amp=0.3)
    adv, s = apply_delta_np(x, delta, 0, rms_ref=rms(x), min_snr=40.0)        # constant-SNR gives ~27 dB; floor 40 dB wins
    assert snr_db(x, adv) == pytest.approx(40.0, abs=0.1) and s < 1.0


def _loudness_manifest(tmp_path):
    rows = ["path,text,speaker,id"]
    for i, amp in enumerate((0.04, 0.1, 0.2, 0.4)):
        p = tmp_path / f"c{i}.wav"
        sf.write(p, tone(200 + 70 * i, dur=1.5, amp=amp), 16000)
        rows.append(f"{p},word{i},spk{i},c{i}")
    (tmp_path / "in.csv").write_text("\n".join(rows) + "\n")
    man = tmp_path / "m.jsonl"
    main(["manifest", "--csv", str(tmp_path / "in.csv"), "--out", str(man), "--min-seconds", "1.0"])
    return man


def test_apply_universal_rms_scale_auto_and_override(tmp_path):
    man = _loudness_manifest(tmp_path)
    rr = float(np.median([rms(load_audio(tmp_path / f"c{i}.wav")) for i in range(4)]))
    b = Budget(30.0, rr, 3.0, 24_000, True)
    delta = (np.random.default_rng(0).choice([-1.0, 1.0], b.length) * b.sigma).astype(np.float32)
    d = tmp_path / "run"
    d.mkdir()
    np.save(d / "delta.npy", delta)
    (d / "budget.json").write_text(json.dumps(b.to_dict()))

    def spread(extra):
        o = tmp_path / ("o_" + "_".join(extra).replace("-", "") if extra else "o_auto")
        main(["apply-universal", "--delta", str(d / "delta.npy"), "--manifest", str(man), "--out", str(o), "--no-shift", *extra])
        dist = json.loads((o / "snr_distribution.json").read_text())
        return dist["p100"] - dist["p0"]

    assert spread([]) < 0.3                                       # auto: budget.json says rms_scale -> constant SNR
    assert spread(["--rms-scale", "off"]) > 15                    # 0.04 vs 0.4 amplitude -> 20 dB spread
    (d / "budget.json").write_text(json.dumps({**b.to_dict(), "rms_scale": False}))
    assert spread([]) > 15                                        # auto follows the file
    assert spread(["--rms-scale", "on"]) < 0.3                    # explicit override
    (d / "budget.json").unlink()
    with pytest.raises(SystemExit):
        main(["apply-universal", "--delta", str(d / "delta.npy"), "--manifest", str(man), "--out", str(tmp_path / "x"),
              "--rms-scale", "on"])
    main(["apply-universal", "--delta", str(d / "delta.npy"), "--manifest", str(man), "--out", str(tmp_path / "y"),
          "--rms-scale", "on", "--rms-ref", str(rr)])


# ---------- paired WER ----------
def test_paired_delta_known_effect_and_pairing_power():
    rng = np.random.default_rng(0)
    n = 200
    base_n = rng.integers(8, 30, n)
    base_err = rng.binomial(base_n, 0.05)
    extra = (rng.random(n) < 0.3).astype(int) * rng.integers(1, 4, n)        # 30% of utterances get 1-3 more errors
    test_err = base_err + extra
    r = paired_delta(base_err, base_n, test_err, base_n, n_boot=2000, seed=1)
    true = extra.sum() / base_n.sum()
    assert r["delta"] == pytest.approx(true) and r["delta_lo"] < true < r["delta_hi"] and r["delta_lo"] > 0
    assert r["p_boot"] <= 0.01 and r["frac_better"] == 0.0 and 0.2 < r["frac_worse"] < 0.4
    # unpaired bootstrap of the same data is far wider
    idx = np.random.default_rng(2).integers(0, n, (2000, n)); idy = np.random.default_rng(3).integers(0, n, (2000, n))
    unpaired = (test_err[idx].sum(1) / base_n[idx].sum(1)) - (base_err[idy].sum(1) / base_n[idy].sum(1))
    assert (r["delta_hi"] - r["delta_lo"]) < 0.8 * (np.quantile(unpaired, 0.975) - np.quantile(unpaired, 0.025))


def test_paired_delta_no_effect_ci_covers_zero():
    rng = np.random.default_rng(1)
    n_ref = rng.integers(8, 30, 150)
    e = rng.binomial(n_ref, 0.1)
    r = paired_delta(e, n_ref, e.copy(), n_ref)
    assert r["delta"] == 0 and r["delta_lo"] <= 0 <= r["delta_hi"] and r["frac_worse"] == 0 and r["p_boot"] == 1.0


def test_paired_table_and_markdown():
    rows = []
    for k in range(20):
        ref = "a b c d"
        rows += [{"model": "m", "condition": "clean", "id": f"u{k}", "ref": ref, "hyp": ref, "errors": 0},
                 {"model": "m", "condition": "adv", "id": f"u{k}", "ref": ref, "hyp": "x y z w q", "errors": 5},
                 {"model": "m", "condition": "same", "id": f"u{k}", "ref": ref, "hyp": ref, "errors": 0},
                 {"model": "other", "condition": "adv", "id": f"u{k}", "ref": ref, "hyp": ref, "errors": 0}]   # no baseline
    t = paired_table(rows, "clean", n_boot=200)
    by = {r["condition"]: r for r in t}
    assert set(by) == {"adv", "same"} and all(r["model"] == "m" for r in t)
    assert by["adv"]["delta"] == pytest.approx(5 / 4) and by["adv"]["frac_worse"] == 1.0
    assert by["adv"]["ins_rate_test"] == pytest.approx(1 / 4) and by["same"]["delta"] == 0
    assert "adv" in paired_markdown(t) and "no paired rows" in paired_markdown([])


def test_eval_writes_paired_and_paired_cli(librispeech, tmp_path):
    from test_eval_cli import TEXTS, FakeASR

    from audioshield.models.registry import register_model
    register_model("fake", lambda device: FakeASR())
    man = tmp_path / "m.jsonl"
    main(["manifest", "--librispeech", str(librispeech), "--subset", "test-clean", "--out", str(man), "--min-seconds", "1.0"])
    for r in map(json.loads, man.read_text().splitlines()):
        x = load_audio(r["path"])
        TEXTS[round(np.argmax(np.abs(np.fft.rfft(x)) ** 2) * 16000 / len(x) / 100) * 100] = r["text"].lower()
    for snr in (60, 20):
        main(["attack", "--method", "b0", "--manifest", str(man), "--out", str(tmp_path / f"b0_{snr}"), "--snr", str(snr)])
    res = tmp_path / "res"
    main(["eval", "--manifest", str(man), "--models", "fake", "--out", str(res), "--cond", "clean",
          "--cond", f"b0_60={tmp_path / 'b0_60'}", "--cond", f"b0_20={tmp_path / 'b0_20'}", "--n-boot", "50"])
    with open(res / "paired.csv") as f:
        rows = {r["condition"]: r for r in csv.DictReader(f)}
    assert float(rows["b0_60"]["delta"]) == 0.0 and float(rows["b0_20"]["delta"]) > 0.9
    assert (res / "paired.md").exists() and "b0_20" in (res / "paired.md").read_text()
    (res / "paired.csv").unlink()
    main(["paired", "--results", str(res), "--n-boot", "100"])                     # recompute from per_utt.jsonl
    assert (res / "paired.csv").exists()
    main(["paired", "--results", str(res), "--baseline", "nope"])                  # missing baseline: message, no crash


# ---------- transfer diagnostic ----------
def test_make_controls_properties():
    d = (np.random.default_rng(0).standard_normal(4001) * 0.002).astype(np.float32)   # odd length on purpose
    c = make_controls(d, np.random.default_rng(1))
    for name in ("rademacher", "permuted", "spec_matched"):
        assert rms(c[name]) == pytest.approx(rms(d), rel=1e-4) and len(c[name]) == len(d)
    assert np.allclose(np.sort(np.abs(c["rademacher"])), rms(d), rtol=1e-4)
    np.testing.assert_allclose(np.sort(c["permuted"]), np.sort(d))
    np.testing.assert_allclose(np.abs(np.fft.rfft(c["spec_matched"])), np.abs(np.fft.rfft(d)) *
                               (rms(c["spec_matched"]) / rms(d)), rtol=1e-3, atol=1e-4 * np.abs(np.fft.rfft(d)).max())
    assert not np.allclose(c["spec_matched"], d)
    c2 = make_controls(d, np.random.default_rng(1))
    np.testing.assert_array_equal(c["permuted"], c2["permuted"])                # seeded


def test_cos_loss_np():
    a = np.random.default_rng(0).standard_normal((5, 8))
    assert cos_loss_np(a, a) == pytest.approx(0.0, abs=1e-12)
    assert cos_loss_np(a, -a) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        cos_loss_np(a, a[:4])


def _fake_encoder():
    """Embedding = tanh-projection of each 320-sample frame on cos/sin at 50..200 Hz (8 dims) + a constant: only
    low-frequency energy matters, and (cos AND sin) the response is shift-invariant in magnitude."""
    t = np.arange(320)
    w = np.stack([f(2 * np.pi * k * t / 320) for k in (1, 2, 3, 4) for f in (np.cos, np.sin)], 1)

    def enc(x):
        n = len(x) // 320
        return np.tanh(30 * x[: n * 320].reshape(n, 320) @ w / 320) + 0.05
    return enc


def test_probe_model_separates_structured_delta_from_controls():
    enc = _fake_encoder()
    clips = [(f"c{i}", tone(3000 + 100 * i, dur=1.0, amp=0.2)) for i in range(6)]       # no energy in the sensitive band
    t = np.arange(16000)
    aligned = (0.004 * np.cos(2 * np.pi * 2 * t / 320)).astype(np.float32)                # lives in the encoder's subspace
    s = summarize(probe_model(enc, clips, aligned, shifts=2), n_boot=300)
    assert s["verdict"] == "strong", s                                                   # far above energy-matched noise
    assert s["ratio_vs_noise"] > 10 and s["paired_lo_noise"] > 0 and s["frac_clips_delta_gt_noise"] == 1.0
    # ... but a random-phase copy of a pure tone is just as effective for a spectrum-driven encoder: the diagnostic says so
    assert s["verdict_vs_spec"] == "none" and 0.7 < s["ratio_vs_spec_matched"] < 1.5, s
    # a delta that is itself white noise is not separable from its controls at all
    noise = (np.random.default_rng(0).standard_normal(16000) * 0.004).astype(np.float32)
    s2 = summarize(probe_model(enc, clips, noise, shifts=2), n_boot=300)
    assert s2["verdict"] == "none" and s2["verdict_vs_spec"] == "none" and 0.5 < s2["ratio_vs_noise"] < 1.3, s2
    z = probe_model(enc, clips, np.zeros(16000, np.float32), shifts=1)                  # zero delta -> zero loss everywhere
    assert all(np.allclose(v, 0) for v in z.values()) and set(z) == set(CONDS)


def test_verdict_thresholds():
    assert verdict(2.0, 0.1) == "strong" and verdict(1.3, 0.1) == "weak"
    assert verdict(2.0, -0.01) == "none" and verdict(1.05, 0.1) == "none"


# ---------- data stage ----------
def _fake_openslr(tmp_path, subset="test-clean"):
    tree = tmp_path / "src" / "LibriSpeech" / subset / "100" / "1"
    tree.mkdir(parents=True)
    sf.write(tree / "100-1-0000.flac", tone(300, dur=2.0), 16000)
    (tree / "100-1.trans.txt").write_text("100-1-0000 HELLO WORLD\n")
    base = tmp_path / "mirror"
    base.mkdir()
    with tarfile.open(base / f"{subset}.tar.gz", "w:gz") as t:
        t.add(tmp_path / "src" / "LibriSpeech", arcname="LibriSpeech")
    return base


def _run_get(base, dest, subset="test-clean"):
    env = {**os.environ, "LIBRISPEECH_URL_BASE": f"file://{base}"}
    return subprocess.run(["bash", str(ROOT / "scripts" / "get_librispeech.sh"), subset, str(dest)],
                          check=False, env=env, capture_output=True, text=True)


def test_get_librispeech_creates_dest_and_is_idempotent(tmp_path):
    base = _fake_openslr(tmp_path)
    dest = tmp_path / "does" / "not" / "exist"                                          # the Colab bug: data/ missing
    r = _run_get(base, dest)
    assert r.returncode == 0, r.stderr
    assert len(scan_librispeech(dest / "LibriSpeech", "test-clean")) == 1
    assert not (dest / "test-clean.tar.gz").exists()                                    # tarball removed
    r2 = _run_get(tmp_path / "gone", dest)                                              # mirror unreachable but already present
    assert r2.returncode == 0 and "already present" in r2.stdout


def test_get_librispeech_fails_cleanly(tmp_path):
    base = _fake_openslr(tmp_path)
    assert _run_get(base, tmp_path / "d", "dev-clean").returncode != 0                  # subset not on the mirror
    assert subprocess.run(["bash", str(ROOT / "scripts" / "get_librispeech.sh")], check=False, capture_output=True).returncode != 0


def test_manifest_errors_are_loud(tmp_path):
    with pytest.raises(FileNotFoundError, match="get_librispeech"):
        scan_librispeech(tmp_path, "dev-clean")
    (tmp_path / "LibriSpeech" / "dev-clean").mkdir(parents=True)
    with pytest.raises(SystemExit):
        main(["manifest", "--librispeech", str(tmp_path / "LibriSpeech"), "--subset", "dev-clean",
              "--out", str(tmp_path / "m.jsonl")])


# ---------- CLI plumbing for init-delta / rms-scale (parser only; training itself needs torch) ----------
def test_train_universal_parser_accepts_new_flags(monkeypatch, tmp_path):
    from audioshield import cli
    seen = {}
    monkeypatch.setattr(cli, "cmd_train_universal", lambda a: seen.update(vars(a)))
    # the parser binds the function object at build time, so go through main() after patching
    main(["train-universal", "--manifest", "m.jsonl", "--out", "o", "--init-delta", "d.npy", "--rms-scale", "on",
          "--total-steps", "50", "--stop-at", "10"])
    assert seen["init_delta"] == "d.npy" and seen["rms_scale"] == "on" and seen["steps"] == 50 and seen["stop_at"] == 10
