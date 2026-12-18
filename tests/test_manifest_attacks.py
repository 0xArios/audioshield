import numpy as np
import pytest
from conftest import tone

from audioshield.attacks.b0 import white_noise
from audioshield.data.manifest import (
    filter_records,
    read_manifest,
    sample_stratified,
    scan_librispeech,
    speaker_split,
    write_manifest,
)
from audioshield.metrics.quality import linf


def test_scan_and_roundtrip(librispeech, tmp_path):
    recs = scan_librispeech(librispeech, "test-clean")
    assert len(recs) == 8 and {r.speaker for r in recs} == {"100", "200", "300", "400"}
    assert recs[0].text == "ALPHA BETA" and recs[0].duration == pytest.approx(2.0, abs=0.01)
    write_manifest(recs, tmp_path / "m.jsonl")
    assert read_manifest(tmp_path / "m.jsonl") == recs


def test_filter_and_stratified_sampling(librispeech):
    recs = scan_librispeech(librispeech, "test-clean")
    assert all(r.duration >= 2.4 for r in filter_records(recs, min_seconds=2.4))
    s = sample_stratified(recs, 4, seed=0)
    assert len(s) == 4 and len({r.speaker for r in s}) == 4   # one per speaker
    assert sample_stratified(recs, 4, seed=0) == s            # deterministic


def test_speaker_split_is_disjoint(librispeech):
    recs = speaker_split(scan_librispeech(librispeech, "test-clean"), {"train": 0.5, "val": 0.25, "test": 0.25})
    by = {}
    for r in recs:
        by.setdefault(r.speaker, set()).add(r.split)
    assert all(len(v) == 1 for v in by.values())
    assert {r.split for r in recs} == {"train", "val", "test"}


def test_b0_linf_and_determinism():
    x = tone(300)
    a = white_noise(x, 0.003, np.random.default_rng(1))
    assert linf(x, a) == pytest.approx(0.003, abs=1e-6)
    np.testing.assert_array_equal(a, white_noise(x, 0.003, np.random.default_rng(1)))
