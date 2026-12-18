import json

import numpy as np
import pytest
from conftest import tone

from audioshield.budget import Budget
from audioshield.cli import main
from audioshield.io import load_audio
from audioshield.metrics.quality import rms
from audioshield.universal_config import UniversalConfig


def test_config_defaults_yaml_and_errors(tmp_path):
    c = UniversalConfig.from_yaml(None, steps=7, snr_db=None)   # None overrides are ignored
    assert c.steps == 7 and c.snr_db == 30.0 and "w2v-base-960h" in c.models and c.eot["p_lowpass"] == 0.3
    p = tmp_path / "u.yaml"
    p.write_text("snr_db: 25\nmodels: [a, b]\n")
    c = UniversalConfig.from_yaml(p)
    assert c.snr_db == 25 and c.models == ["a", "b"]
    p.write_text("snr: 25\n")
    with pytest.raises(ValueError):
        UniversalConfig.from_yaml(p)
    assert UniversalConfig(**c.to_dict()) == c


def test_config_explicit_missing_path_and_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        UniversalConfig.from_yaml(tmp_path / "nope.yaml")
    for bad in ({"log_every": 0}, {"ckpt_every": 0}, {"steps": 0}, {"batch_size": 0},
                {"ref_mode": "weird"}, {"models": ["a"], "weights": [1.0, 2.0]},
                {"models": ["a"], "ce_models": ["b"]}, {"ce_weight": -1.0}):
        with pytest.raises(ValueError):
            UniversalConfig(**bad)
    c = UniversalConfig()
    assert c.ref_mode == "transformed" and c.normalize_grads is True and c.ce_models == [] and c.ce_weight == 1.0


def test_config_ce_models_must_be_subset_and_cli_override(tmp_path):
    UniversalConfig(models=["a", "b"], ce_models=["a"])                     # ok: subset
    UniversalConfig(models=["a", "b"], ce_models=["a", "b"])                # ok: all of them
    with pytest.raises(ValueError, match="ce_models"):
        UniversalConfig(models=["a", "b"], ce_models=["c"])
    p = tmp_path / "u.yaml"
    p.write_text("models: [whisper-tiny.en, w2v-base-960h]\nce_models: [whisper-tiny.en]\nce_weight: 2.0\n")
    c = UniversalConfig.from_yaml(p)
    assert c.ce_models == ["whisper-tiny.en"] and c.ce_weight == 2.0
    c2 = UniversalConfig.from_yaml(p, ce_models=[], ce_weight=None)         # CLI --ce-models '' disables; ce_weight unset keeps YAML
    assert c2.ce_models == [] and c2.ce_weight == 2.0


def test_apply_universal(librispeech, tmp_path, capsys):
    man = tmp_path / "m.jsonl"
    main(["manifest", "--librispeech", str(librispeech), "--subset", "test-clean", "--out", str(man),
          "--min-seconds", "1.0"])
    recs = [json.loads(line) for line in man.read_text().splitlines()]
    rms_ref = float(np.median([rms(load_audio(r["path"])) for r in recs]))
    b = Budget(30.0, rms_ref, 3.0, 24_000)                      # 1.5 s delta: longer clips get tiled
    delta = (np.random.default_rng(0).choice([-1.0, 1.0], b.length) * b.sigma).astype(np.float32)
    np.save(tmp_path / "delta.npy", delta)

    out = tmp_path / "u"
    main(["apply-universal", "--delta", str(tmp_path / "delta.npy"), "--manifest", str(man), "--out", str(out)])
    dist = json.loads((out / "snr_distribution.json").read_text())
    assert dist["p0"] <= dist["p50"] <= dist["p100"]
    assert dist["p50"] == pytest.approx(30.0, abs=3.0)          # median clip ~ budget SNR
    meta = [json.loads(line) for line in (out / "meta.jsonl").read_text().splitlines()]
    assert len(meta) == len(recs) and all(m["linf"] <= b.sigma * (1 + 1e-4) for m in meta)
    for r in recs:                                               # same length as the original
        assert len(load_audio(out / f"{r['id']}.wav")) == len(load_audio(r["path"]))

    out2 = tmp_path / "u_noshift"
    main(["apply-universal", "--delta", str(tmp_path / "delta.npy"), "--manifest", str(man),
          "--out", str(out2), "--no-shift"])
    assert all(json.loads(line)["shift"] == 0 for line in (out2 / "meta.jsonl").read_text().splitlines())
    out3 = tmp_path / "u_again"                                  # deterministic per-id shifts
    main(["apply-universal", "--delta", str(tmp_path / "delta.npy"), "--manifest", str(man), "--out", str(out3)])
    assert [m["shift"] for m in meta] == [json.loads(line)["shift"] for line in (out3 / "meta.jsonl").read_text().splitlines()]


def test_apply_then_eval_roundtrip_condition_syntax(librispeech, tmp_path):
    from audioshield.eval.harness import parse_condition
    c = parse_condition("u30=artifacts/audio/u30@mp3_128k")
    assert (c.name, c.audio_dir, c.defense) == ("u30@mp3_128k", "artifacts/audio/u30", "mp3_128k")
    assert tone(300).dtype == np.float32


def _manifest(librispeech, tmp_path):
    man = tmp_path / "m.jsonl"
    main(["manifest", "--librispeech", str(librispeech), "--subset", "test-clean", "--out", str(man),
          "--min-seconds", "1.0"])
    return man, [json.loads(line) for line in man.read_text().splitlines()]


def test_apply_universal_rerun_does_not_duplicate_meta(librispeech, tmp_path):
    man, recs = _manifest(librispeech, tmp_path)
    np.save(tmp_path / "d.npy", np.full(16_000, 1e-3, np.float32))
    for _ in range(2):
        main(["apply-universal", "--delta", str(tmp_path / "d.npy"), "--manifest", str(man),
              "--out", str(tmp_path / "o")])
    assert len((tmp_path / "o" / "meta.jsonl").read_text().splitlines()) == len(recs)


def test_apply_universal_min_snr_floor(librispeech, tmp_path):
    man, _ = _manifest(librispeech, tmp_path)
    delta = (np.random.default_rng(0).choice([-1.0, 1.0], 16_000) * 0.05).astype(np.float32)  # loud: ~14 dB SNR
    np.save(tmp_path / "d.npy", delta)
    main(["apply-universal", "--delta", str(tmp_path / "d.npy"), "--manifest", str(man), "--out", str(tmp_path / "a")])
    main(["apply-universal", "--delta", str(tmp_path / "d.npy"), "--manifest", str(man), "--out", str(tmp_path / "b"),
          "--min-snr", "25"])
    a = [json.loads(line) for line in (tmp_path / "a" / "meta.jsonl").read_text().splitlines()]
    b = [json.loads(line) for line in (tmp_path / "b" / "meta.jsonl").read_text().splitlines()]
    assert min(m["snr_db"] for m in a) < 20 and all(m["scale"] == 1.0 for m in a)
    assert all(m["snr_db"] >= 25 - 0.1 for m in b) and any(m["scale"] < 1.0 for m in b)
    assert all(m["snr_db"] <= 25 + 0.5 or m["scale"] == 1.0 for m in b)       # floor is tight, not overshoot


def test_truncate_history(tmp_path):
    from audioshield.runlog import truncate_history
    p = tmp_path / "h.jsonl"
    p.write_text("".join(json.dumps({"step": k}) + "\n" for k in (1, 2, 3, 4, 5)))
    assert truncate_history(p, 3) == 2
    assert [json.loads(line)["step"] for line in p.read_text().splitlines()] == [1, 2, 3]
    assert truncate_history(tmp_path / "missing.jsonl", 3) == 0
