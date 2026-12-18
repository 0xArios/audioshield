"""v0.0.8: rescale_delta_np (pure numpy, no training/GPU needed) and the rescale-delta CLI."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import tone

from audioshield.budget import Budget, crest_factor, project_hybrid, rescale_delta_np
from audioshield.cli import main
from audioshield.io import load_audio
from audioshield.metrics.quality import rms, snr_db

ROOT = Path(__file__).resolve().parents[1]
N = 80_000


def _trained_delta(snr=30.0, crest=3.0, rms_ref=0.065, seed=0):
    """Something that looks like train_universal's own output: exactly on the budget's sphere, crest<=cap."""
    b = Budget(snr, rms_ref, crest, N)
    raw = np.random.default_rng(seed).standard_normal(N).astype(np.float32)
    return project_hybrid(raw, b.l2_radius, b.linf), b


def test_rescale_hits_target_snr_and_preserves_crest_and_direction():
    delta, old = _trained_delta()
    for snr in (40.0, 30.0, 25.0, 15.0, 5.0):           # both quieter and much louder than the original
        new_delta, new_b = rescale_delta_np(delta, old, snr)
        x = tone(300, dur=N / 16000, amp=0.065 * 2 ** 0.5)   # sine RMS = amp/sqrt(2): scale up to hit rms_ref exactly
        assert snr_db(x, x + new_delta) == pytest.approx(snr, abs=0.05)
        assert crest_factor(new_delta) == pytest.approx(crest_factor(delta), rel=1e-4)
        cos = float(np.dot(delta, new_delta) / (np.linalg.norm(delta) * np.linalg.norm(new_delta)))
        assert cos == pytest.approx(1.0, abs=1e-5)       # pure positive scaling: identical direction
        assert new_b.rms_ref == old.rms_ref and new_b.length == old.length and new_b.snr_db == snr


def test_rescale_is_a_true_inverse_round_trip():
    delta, old = _trained_delta(snr=30.0)
    louder, b20 = rescale_delta_np(delta, old, 20.0)
    back, _b30 = rescale_delta_np(louder, b20, 30.0)
    np.testing.assert_allclose(back, delta, rtol=1e-5, atol=1e-8)   # scaling is exactly invertible


def test_rescale_tighter_crest_clips_and_can_undershoot_target():
    """A heavily-saturated delta (crest already pinned at its OLD cap, as training output typically is) can be
    a genuinely hard vector to re-clip tightly: the guaranteed invariant is the absolute peak cap (||z||_inf),
    NOT that the output's own (peak / its own rms) ratio lands exactly at the nominal crest_max -- that ratio
    can land ABOVE nominal when the L2 target is undershot (saturates at the box; see budget.py's docstring)."""
    delta, old = _trained_delta(snr=30.0, crest=3.0)
    new_delta, new_b = rescale_delta_np(delta, old, 20.0, new_crest_max=1.0)   # much tighter peak cap
    assert float(np.abs(new_delta).max()) <= new_b.linf * (1 + 1e-6)          # the ACTUALLY guaranteed invariant
    assert rms(new_delta) <= new_b.sigma * (1 + 1e-6)     # clipping can only reduce energy below the nominal target
    unclipped, _ = rescale_delta_np(delta, old, 20.0)                          # same SNR, default crest: no clipping
    assert rms(new_delta) < rms(unclipped)                                     # clipping cost some energy vs no-clip case
    assert crest_factor(unclipped) == pytest.approx(crest_factor(delta), rel=1e-4)   # no-clip case: direction preserved


def test_rescale_all_zero_delta_raises():
    with pytest.raises(ValueError, match="zero"):
        rescale_delta_np(np.zeros(N, np.float32), Budget(30.0, 0.05, 3.0, N), 20.0)


def test_rescale_delta_cli_writes_expected_layout(tmp_path):
    delta, old = _trained_delta()
    src = tmp_path / "trained"
    src.mkdir()
    np.save(src / "delta.npy", delta)
    (src / "budget.json").write_text(json.dumps(old.to_dict()))
    out = tmp_path / "out"
    main(["rescale-delta", "--delta", str(src / "delta.npy"), "--snrs", "25,20,15", "--out-dir", str(out)])
    for tok in ("25", "20", "15"):
        d = out / f"snr{tok}"
        assert (d / "delta.npy").exists() and (d / "budget.json").exists() and (d / "delta.wav").exists()
        b = json.loads((d / "budget.json").read_text())
        assert b["snr_db"] == float(tok) and b["rms_ref"] == old.rms_ref
        got = np.load(d / "delta.npy")
        x = tone(300, dur=N / 16000, amp=old.rms_ref * 2 ** 0.5)
        assert snr_db(x, x + got) == pytest.approx(float(tok), abs=0.1)


def test_rescale_delta_cli_requires_sibling_budget(tmp_path):
    np.save(tmp_path / "delta.npy", np.ones(100, np.float32))
    with pytest.raises(SystemExit, match="budget.json"):
        main(["rescale-delta", "--delta", str(tmp_path / "delta.npy"), "--snrs", "20", "--out-dir", str(tmp_path / "o")])


def test_rescale_then_apply_universal_chains_cleanly(librispeech, tmp_path):
    """Full v0.0.8 flow without any training: rescale -> apply-universal -> read measured SNR."""
    man = tmp_path / "m.jsonl"
    main(["manifest", "--librispeech", str(librispeech), "--subset", "test-clean", "--out", str(man),
          "--min-seconds", "1.0"])
    recs = [json.loads(line) for line in man.read_text().splitlines()]
    rms_ref = float(np.median([rms(load_audio(r["path"])) for r in recs]))
    delta, old = _trained_delta(snr=30.0, rms_ref=rms_ref)
    delta, old = delta[:24_000], Budget(30.0, rms_ref, 3.0, 24_000)   # shorter delta: gets tiled onto longer clips
    delta = project_hybrid(delta, old.l2_radius, old.linf)
    src = tmp_path / "trained"
    src.mkdir()
    np.save(src / "delta.npy", delta)
    (src / "budget.json").write_text(json.dumps(old.to_dict()))
    rescaled = tmp_path / "rescaled"
    main(["rescale-delta", "--delta", str(src / "delta.npy"), "--snrs", "15", "--out-dir", str(rescaled)])
    out = tmp_path / "audio"
    main(["apply-universal", "--delta", str(rescaled / "snr15" / "delta.npy"), "--manifest", str(man), "--out", str(out)])
    dist = json.loads((out / "snr_distribution.json").read_text())
    assert dist["p50"] == pytest.approx(15.0, abs=1.5)


def test_snr_sweep_script_exists_and_has_valid_bash_syntax():
    p = ROOT / "scripts" / "snr_sweep_eval.sh"
    assert p.exists()
    r = subprocess.run(["bash", "-n", str(p)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_snr_sweep_script_requests_stoi():
    """v0.0.9 regression: the 15-20 dB decision range needs a quality number alongside WER, and we forgot it
    the first time (RESULTS_SNR_SWEEP.md's sweep ran with --quality only, no --stoi)."""
    text = (ROOT / "scripts" / "snr_sweep_eval.sh").read_text()
    eval_line = next(line for line in text.splitlines() if line.strip().startswith("audioshield eval"))
    assert "--stoi" in eval_line and "--quality" in eval_line



def test_pilot_config_reflects_v009_adopted_settings():
    """Regression guard: v0.0.9 moved snr_db 30->20 and baked ce_models in as the standing default so the next
    round can't silently forget them (the way alpha_frac was forgotten between the v0.0.5 and v0.0.6 runs)."""
    from audioshield.universal_config import UniversalConfig

    c = UniversalConfig.from_yaml(ROOT / "configs" / "universal_pilot.yaml")
    assert c.snr_db == 20.0
    assert c.ce_models == ["whisper-tiny.en", "whisper-base.en"]
    assert c.alpha_frac == 0.2 and c.rms_scale is True and c.ce_weight == 1.0   # unchanged on purpose this round
