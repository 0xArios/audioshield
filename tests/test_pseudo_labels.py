"""pseudo_labels.py is numpy/duck-typed only (no torch) -- test it with a plain FakeASR-like object."""
import json

import numpy as np

from audioshield.pseudo_labels import get_or_make, safe_name


class CountingASR:
    """transcribe() returns a deterministic text from the array's first value; counts calls per id."""
    name = "counting"

    def __init__(self):
        self.calls = []

    def transcribe(self, x: np.ndarray) -> str:
        self.calls.append(float(x[0]))
        return f"word{round(float(x[0]) * 100)}"


def test_safe_name():
    assert safe_name("whisper-tiny.en") == "whisper-tiny.en"
    assert safe_name("w2v/base:960h") == "w2v_base_960h"


def test_get_or_make_computes_once_and_caches(tmp_path):
    m = CountingASR()
    clips = {f"c{i}": np.full(10, i * 0.01, np.float32) for i in range(5)}
    cache = tmp_path / "pseudo_counting.jsonl"
    out = get_or_make(m.transcribe, list(clips), clips, cache, model_name="counting")
    assert out == {cid: f"word{i}" for i, cid in enumerate(clips)} and len(m.calls) == 5
    assert cache.exists() and len(cache.read_text().splitlines()) == 5

    out2 = get_or_make(m.transcribe, list(clips), clips, cache, model_name="counting")   # second call: no new work
    assert out2 == out and len(m.calls) == 5


def test_get_or_make_resumes_partial_cache(tmp_path):
    m = CountingASR()
    cache = tmp_path / "p.jsonl"
    cache.write_text(json.dumps({"id": "c0", "text": "cached0"}) + "\n")
    clips = {f"c{i}": np.full(10, i * 0.01, np.float32) for i in range(3)}
    out = get_or_make(m.transcribe, list(clips), clips, cache, model_name="counting")
    assert out["c0"] == "cached0" and len(m.calls) == 2                                  # c1, c2 only
    assert {json.loads(line)["id"] for line in cache.read_text().splitlines()} == {"c0", "c1", "c2"}


def test_get_or_make_handles_duplicate_and_missing_ids_without_reread(tmp_path):
    m = CountingASR()
    clips = {"a": np.full(10, 0.01, np.float32), "b": np.full(10, 0.02, np.float32)}
    cache = tmp_path / "p.jsonl"
    out = get_or_make(m.transcribe, ["a", "b", "a", "a"], clips, cache, model_name="counting")
    assert out == {"a": "word1", "b": "word2"} and len(m.calls) == 2                      # each id transcribed once


def test_get_or_make_no_work_creates_no_cache_file(tmp_path):
    cache = tmp_path / "sub" / "p.jsonl"
    out = get_or_make(lambda x: "x", [], {}, cache, model_name="m")
    assert out == {} and not cache.exists()


def test_get_or_make_log_called_on_progress(tmp_path):
    m = CountingASR()
    clips = {f"c{i}": np.full(4, i, np.float32) for i in range(3)}
    msgs = []
    get_or_make(m.transcribe, list(clips), clips, tmp_path / "p.jsonl", model_name="counting", log=msgs.append)
    assert any("3/3" in s for s in msgs)
