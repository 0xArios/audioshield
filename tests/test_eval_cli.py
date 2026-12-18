"""End-to-end: manifest -> attack(b0) -> eval, with a fake ASR that 'breaks' under noise."""
import json

import numpy as np
import pytest

from audioshield.cli import main
from audioshield.io import load_audio
from audioshield.models.registry import register_model

SR = 16000
TEXTS = {}  # filled from the manifest: freq -> text


class FakeASR:
    """Identifies the utterance by its tone frequency; returns garbage if off-peak energy > 1e-3."""
    name = "fake"

    def transcribe(self, wav):
        spec = np.abs(np.fft.rfft(wav)) ** 2
        k = int(spec.argmax())
        f = round(k * SR / len(wav) / 100) * 100
        peak = spec[max(k - 3, 0):k + 4].sum()
        if (spec.sum() - peak) / spec.sum() > 1e-3:
            return "totally wrong words here"
        return TEXTS.get(f, "")


@pytest.fixture(autouse=True)
def _reg():
    register_model("fake", lambda device: FakeASR())


def test_pipeline(librispeech, tmp_path, capsys):
    man = tmp_path / "m.jsonl"
    main(["manifest", "--librispeech", str(librispeech), "--subset", "test-clean", "--out", str(man),
          "--min-seconds", "1.0"])
    recs = [json.loads(l) for l in man.read_text().splitlines()]
    for r in recs:
        f = round(np.argmax(np.abs(np.fft.rfft(load_audio(r["path"]))) ** 2) * SR / len(load_audio(r["path"])) / 100) * 100
        TEXTS[f] = r["text"].lower()

    for snr in (60, 20):   # 60 dB: harmless, 20 dB: breaks the fake model
        main(["attack", "--method", "b0", "--manifest", str(man), "--out", str(tmp_path / f"b0_{snr}"),
              "--snr", str(snr)])
    res = tmp_path / "res"
    main(["eval", "--manifest", str(man), "--models", "fake", "--out", str(res),
          "--cond", "clean", "--cond", f"b0_60={tmp_path / 'b0_60'}", "--cond", f"b0_20={tmp_path / 'b0_20'}",
          "--cond", "clean@pcm16", "--cond", "clean@mp3_128k", "--quality", "--n-boot", "50"])
    import csv
    with open(res / "summary.csv") as f:
        rows = {r["condition"]: r for r in csv.DictReader(f)}
    assert float(rows["clean"]["wer"]) == 0.0
    assert float(rows["clean@pcm16"]["wer"]) == 0.0
    assert float(rows["b0_60"]["wer"]) == 0.0
    assert float(rows["b0_20"]["wer"]) > 0.9
    assert float(rows["b0_20"]["snr_db"]) == pytest.approx(20, abs=1.0)
    assert "b0_20" in (res / "summary.md").read_text()

    # resume: cache hit -> no model calls needed
    class Boom(FakeASR):
        def transcribe(self, wav):
            raise AssertionError("should have been cached")
    register_model("fake", lambda device: Boom())
    main(["eval", "--manifest", str(man), "--models", "fake", "--out", str(res), "--cond", "clean",
          "--n-boot", "50"])


def test_eval_cache_invalidated_when_audio_changes(librispeech, tmp_path):
    """Same --out, same file names, new audio bytes => transcripts must be recomputed (was: stale cache)."""
    from audioshield.io import save_audio
    man = tmp_path / "m.jsonl"
    main(["manifest", "--librispeech", str(librispeech), "--subset", "test-clean", "--out", str(man),
          "--min-seconds", "1.0"])
    recs = [json.loads(line) for line in man.read_text().splitlines()]
    for r in recs:
        x = load_audio(r["path"])
        TEXTS[round(np.argmax(np.abs(np.fft.rfft(x)) ** 2) * SR / len(x) / 100) * 100] = r["text"].lower()
    adir, res = tmp_path / "adv", tmp_path / "res"
    main(["attack", "--method", "b0", "--manifest", str(man), "--out", str(adir), "--snr", "20"])
    args = ["eval", "--manifest", str(man), "--models", "fake", "--out", str(res),
            "--cond", f"x={adir}", "--n-boot", "20"]
    main(args)
    import csv

    def wer():
        with open(res / "summary.csv") as f:
            return float(next(csv.DictReader(f))["wer"])

    assert wer() > 0.9
    for r in recs:                                     # "re-train": overwrite the files with clean audio
        save_audio(adir / f"{r['id']}.wav", load_audio(r["path"]))
    main(args)
    assert wer() == 0.0
