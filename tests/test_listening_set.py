"""v0.0.10: blinded listening-set export/scoring (pure numpy/stdlib) and the quality_stats PESQ wiring."""
import json

import numpy as np
import pytest
import soundfile as sf
from conftest import tone

from audioshield.cli import main
from audioshield.listening_set import plan_pairs, score_listening_set, write_listening_set


def test_plan_pairs_shape_balance_and_determinism():
    pairs = plan_pairs(["a", "b", "c"], ["snr20", "snr15"], seed=0)
    assert len(pairs) == 6
    assert {(p.clip_id, p.condition) for p in pairs} == {(c, k) for c in "abc" for k in ("snr20", "snr15")}
    assert plan_pairs(["a", "b", "c"], ["snr20", "snr15"], seed=0) == pairs           # deterministic
    assert plan_pairs(["a", "b", "c"], ["snr20", "snr15"], seed=1) != pairs           # different seed differs


def test_plan_pairs_tokens_unique_and_roughly_balanced_reference_side():
    pairs = plan_pairs([f"c{i}" for i in range(40)], ["snr20"], seed=0)
    toks = [p.token_a for p in pairs] + [p.token_b for p in pairs]
    assert len(set(toks)) == len(toks)                           # no collisions across 80 tokens
    assert all(len(t) == 8 for t in toks)
    side_a = sum(p.a_is_reference for p in pairs)
    assert 10 < side_a < 30                                       # not always-A or always-B (40 pairs, ~coin flip)


def test_plan_pairs_token_never_reveals_role():
    """Tokens must not encode which side is which -- same alphabet regardless of a_is_reference."""
    pairs = plan_pairs(["a"] * 1, ["x"], seed=0)
    import string
    allowed = set("abcdefghjkmnpqrstuvwxyz23456789")
    assert all(set(p.token_a) <= allowed and set(p.token_b) <= allowed for p in pairs)
    assert not set(string.ascii_uppercase) & allowed


def _write_clips(tmp_path, ids, freq0=200):
    d = tmp_path / "ref"
    d.mkdir()
    for i, cid in enumerate(ids):
        sf.write(d / f"{cid}.wav", tone(freq0 + 30 * i, dur=0.5), 16000)
    return d


def test_write_listening_set_copies_files_and_key_matches(tmp_path):
    ids = ["u1", "u2", "u3"]
    ref = _write_clips(tmp_path, ids)
    cond_dir = tmp_path / "snr20"
    cond_dir.mkdir()
    for cid in ids:
        sf.write(cond_dir / f"{cid}.wav", tone(900, dur=0.5), 16000)   # obviously different tone: easy to sanity-check
    pairs = plan_pairs(ids, ["snr20"], seed=0)
    out = tmp_path / "set"
    info = write_listening_set(pairs, ref, {"snr20": cond_dir}, out)
    assert info["n_pairs"] == 3
    key = json.loads((out / "key.json").read_text())
    assert len(key) == 3 and {k["clip_id"] for k in key} == set(ids)
    assert (out / "listening_sheet.md").exists()
    for k in key:
        a = out / "pairs" / f"{k['token_a']}.wav"
        b = out / "pairs" / f"{k['token_b']}.wav"
        assert a.exists() and b.exists()
        ref_file, test_file = (a, b) if k["a_is_reference"] else (b, a)
        import numpy as np_
        np_.testing.assert_array_equal(sf.read(ref_file)[0], sf.read(ref / f"{k['clip_id']}.wav")[0])
        np_.testing.assert_array_equal(sf.read(test_file)[0], sf.read(cond_dir / f"{k['clip_id']}.wav")[0])


def test_score_listening_set_perfect_and_cant_tell_apart(tmp_path):
    ids = ["u1", "u2"]
    ref = _write_clips(tmp_path, ids)
    cond_dir = tmp_path / "snr20"
    cond_dir.mkdir()
    for cid in ids:
        sf.write(cond_dir / f"{cid}.wav", tone(900, dur=0.5), 16000)
    out = tmp_path / "set"
    pairs = plan_pairs(ids, ["snr20"], seed=0)
    write_listening_set(pairs, ref, {"snr20": cond_dir}, out)
    key = json.loads((out / "key.json").read_text())

    # perfect listener: always tells apart, always correctly flags the protected clip
    answers = [{"token_a": k["token_a"], "token_b": k["token_b"], "could_tell_apart": True,
                "worse_token": k["token_b"] if k["a_is_reference"] else k["token_a"]} for k in key]
    scores = score_listening_set(out, answers)
    assert scores["snr20"]["told_apart_rate"] == 1.0 and scores["snr20"]["correctly_flagged_rate"] == 1.0

    # oblivious listener: can never tell apart
    answers2 = [{"token_a": k["token_a"], "token_b": k["token_b"], "could_tell_apart": False,
                "worse_token": None} for k in key]
    scores2 = score_listening_set(out, answers2)
    assert scores2["snr20"]["told_apart_rate"] == 0.0 and scores2["snr20"]["correctly_flagged_rate"] is None

    # answer with tokens in SWAPPED order still matches the same pair
    swapped = [{"token_a": k["token_b"], "token_b": k["token_a"], "could_tell_apart": True,
                "worse_token": k["token_b"] if k["a_is_reference"] else k["token_a"]} for k in key]
    assert score_listening_set(out, swapped) == scores

    with pytest.raises(KeyError):
        score_listening_set(out, [{"token_a": "nonexistent1", "token_b": "nonexistent2", "could_tell_apart": True}])


def test_listening_set_cli_end_to_end(tmp_path):
    ids = ["u1", "u2", "u3", "u4"]
    ref = _write_clips(tmp_path, ids)
    cond_dir = tmp_path / "snr20"
    cond_dir.mkdir()
    for cid in ids:
        sf.write(cond_dir / f"{cid}.wav", tone(900, dur=0.5), 16000)
    rows = ["path,text,speaker,id"]
    for i, cid in enumerate(ids):
        rows.append(f"{ref / f'{cid}.wav'},word{i},spk{i},{cid}")
    man = tmp_path / "in.csv"
    man.write_text("\n".join(rows) + "\n")
    manifest = tmp_path / "m.jsonl"
    main(["manifest", "--csv", str(man), "--out", str(manifest), "--min-seconds", "0.1"])
    out = tmp_path / "lset"
    main(["listening-set", "--manifest", str(manifest), "--reference", str(ref), "--cond", f"snr20={cond_dir}",
          "--n", "4", "--out", str(out)])
    key = json.loads((out / "key.json").read_text())
    assert len(key) == 4
    answers = [{"token_a": k["token_a"], "token_b": k["token_b"], "could_tell_apart": True,
                "worse_token": k["token_b"] if k["a_is_reference"] else k["token_a"]} for k in key]
    (tmp_path / "answers.json").write_text(json.dumps(answers))
    main(["listening-score", "--out", str(out), "--answers", str(tmp_path / "answers.json")])


# ---------- PESQ wiring (graceful no-op if the lib isn't installed, matching the STOI pattern) ----------
def test_quality_stats_pesq_flag(tmp_path):
    from audioshield.data.manifest import Record
    from audioshield.eval.harness import Condition, quality_stats

    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    adv_dir = tmp_path / "adv"
    adv_dir.mkdir()
    rec = Record("u1", str(ref_dir / "u1.wav"), "spk0", "hi", 0.5)
    sf.write(ref_dir / "u1.wav", tone(300, dur=0.5), 16000)
    sf.write(adv_dir / "u1.wav", tone(300, dur=0.5) + 0.01 * np.random.default_rng(0).standard_normal(8000), 16000)
    cond = Condition("adv", str(adv_dir))
    out_no_pesq = quality_stats([rec], cond, with_stoi=False, with_pesq=False)
    assert "pesq" not in out_no_pesq and "stoi" not in out_no_pesq
    out_pesq = quality_stats([rec], cond, with_stoi=False, with_pesq=True)
    try:
        import pesq as _pesq  # noqa: F401
        assert "pesq" in out_pesq and 1.0 <= out_pesq["pesq"] <= 4.5
    except ImportError:
        assert "pesq" not in out_pesq   # graceful no-op, exactly like stoi's own pattern
