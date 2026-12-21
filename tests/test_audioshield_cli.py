"""Tests for scripts/audioshield_cli.py (protect/transcribe/suggest/measure)
and the scripts/protect_cli.py backward-compatible wrapper.

Whisper/torch are never loaded for real: protect uses fake chunk functions,
transcribe uses a fake whisper module, and --help/import tests verify the
lazy imports. No model is ever downloaded.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = ROOT / "scripts" / "audioshield_cli.py"
SR = 16000


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def cli():
    return load_module("audioshield_cli", CLI_PATH)


def sine(amp=0.05, dur=1.0, sr=SR, freq=220.0):
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def write_wav(path, x, sr=SR):
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr, subtype="FLOAT")
    return path


def make_fake(scale=1.0, offset=0.0, record=None):
    def fake(chunk, text=None, margin=0.25, steps=80, device="cpu"):
        if record is not None:
            record.append({"len": int(len(chunk)), "text": text, "margin": margin,
                           "steps": steps, "device": device})
        return (np.asarray(chunk, dtype=np.float32) * scale + offset).astype(np.float32), \
            {"fake": True, "margin": float(margin), "steps": int(steps)}
    return fake


# ---------------------------------------------------------------------------
# parser wiring / help / lazy imports
# ---------------------------------------------------------------------------

def test_parser_wiring_defaults(cli):
    p = cli.build_parser()
    a = p.parse_args(["protect", "in.wav", "-o", "out.wav"])
    assert a.fn is cli.cmd_protect
    assert (a.margin, a.steps, a.device) == (0.25, 80, "auto")
    assert (a.chunk_seconds, a.overlap_seconds) == (30.0, 1.0)
    assert a.text is None

    t = p.parse_args(["transcribe", "in.wav"])
    assert t.fn is cli.cmd_transcribe
    assert (t.model, t.device, t.language) == ("base.en", "auto", None)

    s = p.parse_args(["suggest", "tr.json", "--term", "secret"])
    assert s.fn is cli.cmd_suggest and s.term == ["secret"]


def test_help_exits_zero_and_mentions_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        load_module("audioshield_cli_help", CLI_PATH).main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for word in ("protect", "transcribe", "suggest", "measure"):
        assert word in out


def test_protect_help_documents_conversion_and_device():
    r = subprocess.run([sys.executable, str(CLI_PATH), "protect", "--help"],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0
    for word in ("float32", "16 kHz", "normalization", "--device",
                 "--chunk-seconds", "--overlap-seconds"):
        assert word in r.stdout


def test_import_does_not_load_torch_or_whisper():
    code = (
        "import importlib.util,sys;"
        "s=importlib.util.spec_from_file_location('c', r'%s');"
        "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
        "assert 'torch' not in sys.modules, 'torch loaded at import';"
        "assert 'whisper' not in sys.modules, 'whisper loaded at import';"
        "print('ok')"
    ) % CLI_PATH
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout


# ---------------------------------------------------------------------------
# device resolution
# ---------------------------------------------------------------------------

def test_resolve_device_matrix(cli):
    assert cli.resolve_device("cpu", cuda_available=True) == "cpu"
    assert cli.resolve_device("cpu", cuda_available=False) == "cpu"
    assert cli.resolve_device("auto", cuda_available=True) == "cuda"
    assert cli.resolve_device("auto", cuda_available=False) == "cpu"
    assert cli.resolve_device("cuda", cuda_available=True) == "cuda"
    with pytest.raises(SystemExit, match="cuda"):
        cli.resolve_device("cuda", cuda_available=False)
    with pytest.raises(SystemExit, match="--device"):
        cli.resolve_device("tpu", cuda_available=False)


def test_explicit_cuda_unavailable_errors_before_processing(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_cuda_is_available", lambda: False)
    called = []
    inp = write_wav(tmp_path / "in.wav", sine())
    with pytest.raises(SystemExit, match="cuda"):
        cli.run_protect(inp, tmp_path / "out.wav", device_requested="cuda",
                        protect_fn=make_fake(record=called))
    assert called == []


def test_device_threaded_to_protect_fn(cli, tmp_path, monkeypatch):
    inp = write_wav(tmp_path / "in.wav", sine())
    for requested, available, expected in [
            ("cpu", True, "cpu"), ("auto", False, "cpu"), ("auto", True, "cuda")]:
        monkeypatch.setattr(cli, "_cuda_is_available", lambda a=available: a)
        record = []
        cli.run_protect(inp, tmp_path / "out.wav", device_requested=requested,
                        protect_fn=make_fake(record=record))
        assert record and all(r["device"] == expected for r in record)


# ---------------------------------------------------------------------------
# no normalization + float32 + final-file metrics
# ---------------------------------------------------------------------------

def test_no_normalization_low_amplitude_preserved(cli, tmp_path):
    """Fake returns known low-amplitude audio: output stays at that scale,
    never scaled up to 0.9 (the old protect_cli defect)."""
    inp = write_wav(tmp_path / "in.wav", sine(amp=0.02, dur=1.0))
    metrics = cli.run_protect(inp, tmp_path / "out.wav", device_requested="cpu",
                              protect_fn=make_fake(offset=0.001))
    y, sr = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)
    assert sr == SR and y.shape == (SR, 1)
    assert float(np.max(np.abs(y))) == pytest.approx(0.021, abs=1e-4)
    assert float(np.max(np.abs(y))) < 0.1
    assert metrics["peak"] == pytest.approx(0.021, abs=1e-4)


def test_float32_subtype_and_dtype_on_reread(cli, tmp_path):
    inp = write_wav(tmp_path / "in.wav", sine())
    out = tmp_path / "out.wav"
    metrics = cli.run_protect(inp, out, device_requested="cpu",
                              protect_fn=make_fake(scale=0.5))
    info = sf.info(str(out))
    assert info.subtype == "FLOAT"
    y, _ = sf.read(str(out), dtype="float32")
    assert y.dtype == np.float32
    assert metrics["subtype"] == "FLOAT" and metrics["dtype"] == "float32"


def test_final_file_metrics_match_reread_file(cli, tmp_path):
    x = sine(amp=0.1, dur=0.5)
    inp = write_wav(tmp_path / "in.wav", x)
    out = tmp_path / "out.wav"
    metrics = cli.run_protect(inp, out, device_requested="cpu", margin=0.25,
                              steps=7, protect_fn=make_fake(offset=0.002))
    # Independently re-read the file from disk and recompute.
    y, sr = sf.read(str(out), dtype="float32", always_2d=True)
    y64 = y.astype(np.float64)
    assert metrics["sample_rate"] == sr == SR
    assert metrics["channels"] == 1
    assert metrics["frames"] == len(y) == len(x)
    assert metrics["duration_seconds"] == pytest.approx(len(y) / sr)
    assert metrics["peak"] == pytest.approx(float(np.max(np.abs(y64))))
    assert metrics["rms"] == pytest.approx(float(np.sqrt(np.mean(y64 ** 2))))
    assert metrics["clipping_sample_count"] == int(np.sum(np.abs(y64) >= 1.0))
    assert metrics["over_range_sample_count"] == int(np.sum(np.abs(y64) > 1.0))
    # Delta vs aligned original: constant +0.002 offset everywhere.
    assert metrics["snr_db"] is not None
    exp_snr = 10 * np.log10(float(np.sum(x.astype(np.float64) ** 2)) /
                            float(len(x) * 0.002 ** 2))
    assert metrics["snr_db"] == pytest.approx(exp_snr, rel=1e-3)
    assert metrics["delta_rms"] == pytest.approx(0.002, abs=1e-5)
    assert metrics["margin"] == 0.25 and metrics["steps"] == 7
    assert metrics["device"] == "cpu" and metrics["n_chunks"] == 1


def test_cmd_protect_prints_metrics_json(cli, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_protect_one_chunk", make_fake(scale=0.5))
    inp = write_wav(tmp_path / "in.wav", sine(amp=0.04))
    rc = cli.main(["protect", str(inp), "-o", str(tmp_path / "out.wav"),
                   "--device", "cpu"])
    assert rc == 0
    metrics = json.loads(capsys.readouterr().out)
    y, _ = sf.read(str(tmp_path / "out.wav"), dtype="float32")
    assert metrics["peak"] == pytest.approx(float(np.max(np.abs(y))))
    assert metrics["peak"] == pytest.approx(0.02, abs=1e-4)  # scaled by fake, not to 0.9


def test_stereo_other_sr_converted_explicitly_no_gain(cli, tmp_path):
    sr_in = 22050
    left = sine(amp=0.05, dur=1.0, sr=sr_in)
    right = sine(amp=0.03, dur=1.0, sr=sr_in)
    inp = write_wav(tmp_path / "in.wav", np.stack([left, right], axis=1), sr=sr_in)
    metrics = cli.run_protect(inp, tmp_path / "out.wav", device_requested="cpu",
                              protect_fn=make_fake())
    from audioshield.io import resample
    expected_len = len(resample(left * 0 + (left + right) / 2, sr_in, SR))
    assert metrics["input_sample_rate"] == sr_in
    assert metrics["input_channels"] == 2
    assert metrics["sample_rate"] == SR and metrics["channels"] == 1
    assert metrics["frames"] == expected_len
    # Mono mean amplitude ~0.04: no normalization to 0.9 happened.
    assert metrics["peak"] == pytest.approx(0.04, abs=0.01)
    assert metrics["peak"] < 0.09


def test_protect_empty_and_invalid_input_errors(cli, tmp_path):
    with pytest.raises(SystemExit):
        cli.run_protect(tmp_path / "missing.wav", tmp_path / "out.wav",
                        device_requested="cpu", protect_fn=make_fake())
    bad = tmp_path / "bad.wav"
    bad.write_text("not audio", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.run_protect(bad, tmp_path / "out.wav", device_requested="cpu",
                        protect_fn=make_fake())
    with pytest.raises(ValueError):
        cli.process_chunks(np.zeros(0, np.float32), protect_fn=make_fake())


# ---------------------------------------------------------------------------
# chunk stitching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,chunk_s,overlap_s", [
    (40000, 1.0, 0.25),      # long audio, several chunks
    (8000, 1.0, 0.25),       # shorter than one chunk
    (16000, 1.0, 0.25),      # exactly one chunk
    (48000, 1.0, 0.25),      # exact multiple of chunk
    (16001, 1.0, 0.25),      # one sample past a chunk
    (40000, 1.0, 0.0),       # zero overlap
    (12345, 0.3, 0.05),      # odd lengths / small chunks
])
def test_chunk_stitching_exact_length_and_values(cli, n, chunk_s, overlap_s):
    x = (0.05 * np.sin(np.arange(n) / 7.0)).astype(np.float32)
    y, stats = cli.process_chunks(x, sr=SR, chunk_seconds=chunk_s,
                                  overlap_seconds=overlap_s, device="cpu",
                                  protect_fn=make_fake(scale=2.0))
    assert len(y) == n                      # no drift, no dropped/duplicated tail
    np.testing.assert_allclose(y, x * 2.0, atol=1e-6)  # crossfade of identical*2 values
    assert len(stats) >= 1


def test_chunk_validation(cli):
    x = sine()
    with pytest.raises(ValueError, match="chunk-seconds"):
        cli.process_chunks(x, chunk_seconds=0, protect_fn=make_fake())
    with pytest.raises(ValueError, match="overlap"):
        cli.process_chunks(x, chunk_seconds=1.0, overlap_seconds=1.0,
                           protect_fn=make_fake())
    with pytest.raises(ValueError, match="overlap"):
        cli.process_chunks(x, chunk_seconds=1.0, overlap_seconds=-1.0,
                           protect_fn=make_fake())
    with pytest.raises(ValueError, match="non-finite"):
        cli.process_chunks(np.array([np.nan], np.float32), protect_fn=make_fake())


def test_chunk_length_mismatch_from_protect_fn_is_error(cli):
    def bad(chunk, text=None, margin=0.25, steps=80, device="cpu"):
        return chunk[:-1], {}

    with pytest.raises(ValueError, match="returned"):
        cli.process_chunks(sine(), chunk_seconds=0.5, overlap_seconds=0.1,
                           protect_fn=bad)


def test_text_and_params_threaded_to_every_chunk(cli):
    record = []
    x = sine(dur=2.5)
    cli.process_chunks(x, sr=SR, chunk_seconds=1.0, overlap_seconds=0.25,
                       margin=0.4, steps=3, text="hello", device="cpu",
                       protect_fn=make_fake(record=record))
    assert len(record) > 1
    assert all(r["text"] == "hello" and r["margin"] == 0.4 and r["steps"] == 3
               for r in record)


# ---------------------------------------------------------------------------
# measure subcommand / metrics helper
# ---------------------------------------------------------------------------

def test_measure_cmd(cli, tmp_path, capsys):
    clean = write_wav(tmp_path / "c.wav", sine(amp=0.2))
    released = write_wav(tmp_path / "r.wav", sine(amp=0.18))
    assert cli.main(["measure", str(clean), str(released)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["sample_rate"] == SR and rep["frames"] == SR
    assert rep["released_peak"] == pytest.approx(0.18, abs=1e-5)
    assert rep["delta_rms_db_relative"] == pytest.approx(-20.0, rel=0.01)
    assert rep["released"]["peak"] == pytest.approx(0.18, abs=1e-5)


# ---------------------------------------------------------------------------
# transcribe with mocked whisper
# ---------------------------------------------------------------------------

class FakeWhisperModel:
    def __init__(self, owner):
        self.owner = owner

    def transcribe(self, path, **kwargs):
        self.owner.transcribe_path = path
        self.owner.transcribe_kwargs = kwargs
        return {
            "text": " hello world 123 ",
            "segments": [{
                "start": 0.0, "end": 1.2, "text": " hello world 123 ",
                "words": [
                    {"word": " hello", "start": 0.0, "end": 0.4, "probability": 0.9},
                    {"word": " world", "start": 0.4, "end": 0.9, "probability": 0.8},
                    {"word": " 123", "start": 0.9, "end": 1.2},  # no probability
                ],
            }],
        }


class FakeWhisper:
    def __init__(self, fail_load=False):
        self.fail_load = fail_load
        self.load_calls = []
        self.transcribe_path = None
        self.transcribe_kwargs = None

    def load_model(self, name, device=None):
        self.load_calls.append((name, device))
        if self.fail_load:
            raise RuntimeError("no such model")
        return FakeWhisperModel(self)


def test_transcribe_word_timestamps_and_flat_words(cli, tmp_path):
    fake = FakeWhisper()
    inp = write_wav(tmp_path / "in.wav", sine())
    data = cli.transcribe_audio(inp, model_name="tiny.en",
                                device_requested="cpu", whisper_mod=fake)
    assert fake.load_calls == [("tiny.en", "cpu")]
    assert fake.transcribe_kwargs["word_timestamps"] is True
    assert fake.transcribe_kwargs["temperature"] == 0.0  # deterministic, repo convention
    assert data["text"] == " hello world 123 "
    assert len(data["segments"]) == 1
    assert data["words"] == [
        {"word": " hello", "start": 0.0, "end": 0.4, "probability": 0.9},
        {"word": " world", "start": 0.4, "end": 0.9, "probability": 0.8},
        {"word": " 123", "start": 0.9, "end": 1.2},
    ]


def test_transcribe_cmd_stdout_and_file(cli, tmp_path, monkeypatch, capsys):
    fake = FakeWhisper()
    monkeypatch.setattr(cli, "_import_whisper", lambda: fake)
    inp = write_wav(tmp_path / "in.wav", sine())
    assert cli.main(["transcribe", str(inp), "--device", "cpu"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["words"][0]["word"] == " hello"
    assert fake.transcribe_kwargs["word_timestamps"] is True

    out_json = tmp_path / "tr.json"
    assert cli.main(["transcribe", str(inp), "--device", "cpu",
                     "-o", str(out_json), "--language", "en"]) == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["language"] == "en"
    assert fake.transcribe_kwargs["language"] == "en"


def test_transcribe_suggest_integration(cli, tmp_path, monkeypatch):
    fake = FakeWhisper()
    monkeypatch.setattr(cli, "_import_whisper", lambda: fake)
    inp = write_wav(tmp_path / "in.wav", sine())
    out_json = tmp_path / "tr.json"
    cli.main(["transcribe", str(inp), "--device", "cpu", "--suggest",
              "--term", "world", "-o", str(out_json)])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    spans = data["suggestions"]
    assert any(s["kind"] == "manual_term" and s["matched_text"] == "world"
               and s["start"] == 0.4 and s["end"] == 0.9 for s in spans)
    assert any(s["kind"] == "number" and s["matched_text"].strip() == "123"
               for s in spans)


def test_transcribe_missing_whisper_and_model_errors(cli, tmp_path, monkeypatch):
    inp = write_wav(tmp_path / "in.wav", sine())
    monkeypatch.setitem(sys.modules, "whisper", None)
    with pytest.raises(SystemExit, match="not installed"):
        cli.main(["transcribe", str(inp), "--device", "cpu"])

    monkeypatch.setattr(cli, "_import_whisper", lambda: FakeWhisper(fail_load=True))
    with pytest.raises(SystemExit, match="failed to load"):
        cli.main(["transcribe", str(inp), "--device", "cpu", "--model", "nope"])


def test_transcribe_cuda_unavailable_errors(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_cuda_is_available", lambda: False)
    fake = FakeWhisper()
    monkeypatch.setattr(cli, "_import_whisper", lambda: fake)
    inp = write_wav(tmp_path / "in.wav", sine())
    with pytest.raises(SystemExit, match="cuda"):
        cli.main(["transcribe", str(inp), "--device", "cuda"])
    assert fake.load_calls == []


# ---------------------------------------------------------------------------
# suggest consuming word timestamps (existing redact span format)
# ---------------------------------------------------------------------------

def _assert_redact_span_format(spans):
    assert spans
    for s in spans:
        assert set(s) >= {"id", "start", "end", "kind", "matched_text", "decision"}
        assert s["decision"] == "pending"
        assert s["end"] >= s["start"]


def test_suggest_from_transcribe_json(cli, tmp_path, capsys):
    transcript = {
        "text": "hello Alice paid 500",
        "words": [
            {"word": " hello", "start": 0.0, "end": 0.3, "probability": 0.9},
            {"word": " Alice", "start": 0.3, "end": 0.8, "probability": 0.7},
            {"word": " paid", "start": 0.8, "end": 1.1},
            {"word": " 500", "start": 1.1, "end": 1.5},
        ],
    }
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps(transcript), encoding="utf-8")
    assert cli.main(["suggest", str(tr), "--term", "alice"]) == 0
    payload = json.loads(capsys.readouterr().out)
    spans = payload["suggestions"]
    _assert_redact_span_format(spans)
    assert any(s["kind"] == "manual_term" and s["matched_text"] == "alice"
               and s["start"] == 0.3 and s["end"] == 0.8 for s in spans)
    assert any(s["kind"] == "number" and s["start"] == 1.1 for s in spans)


def test_suggest_accepts_redact_style_words_and_terms_file(cli, tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("Alice Morgan\n", encoding="utf-8")
    tr = tmp_path / "words.json"
    tr.write_text(json.dumps([
        {"text": "Alice", "start": 0.0, "end": 0.5},
        {"text": "Morgan", "start": 0.5, "end": 1.0},
        {"text": "250", "start": 1.0, "end": 1.4},
    ]), encoding="utf-8")
    out = tmp_path / "sug.json"
    words = cli.load_words_from_transcript(json.loads(tr.read_text(encoding="utf-8")))
    assert words[0]["text"] == "Alice"
    cli.main(["suggest", str(tr), "--terms", str(terms), "-o", str(out)])
    spans = json.loads(out.read_text(encoding="utf-8"))["suggestions"]
    _assert_redact_span_format(spans)
    assert any(s["kind"] == "manual_term" and s["start"] == 0.0 and s["end"] == 1.0
               for s in spans)


def test_suggest_direct_words_and_invalid(cli, tmp_path):
    spans = cli.suggest_from_words(
        [{"text": "call", "start": 0.0, "end": 0.2},
         {"text": "911", "start": 0.2, "end": 0.6}], terms=[])
    _assert_redact_span_format(spans)
    assert spans[0]["kind"] == "number"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"text": "no words here"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="words"):
        cli.main(["suggest", str(bad)])


def test_transcribe_output_feeds_suggest_end_to_end(cli, tmp_path, monkeypatch):
    fake = FakeWhisper()
    monkeypatch.setattr(cli, "_import_whisper", lambda: fake)
    inp = write_wav(tmp_path / "in.wav", sine())
    tr_json = tmp_path / "tr.json"
    cli.main(["transcribe", str(inp), "--device", "cpu", "-o", str(tr_json)])
    sug_json = tmp_path / "sug.json"
    cli.main(["suggest", str(tr_json), "--term", "hello", "-o", str(sug_json)])
    spans = json.loads(sug_json.read_text(encoding="utf-8"))["suggestions"]
    _assert_redact_span_format(spans)
    assert any(s["kind"] == "manual_term" and s["start"] == 0.0 and s["end"] == 0.4
               for s in spans)


# ---------------------------------------------------------------------------
# scripts/protect_cli.py backward-compatible delegation
# ---------------------------------------------------------------------------

def test_protect_cli_delegates_to_unified_protect(cli, monkeypatch):
    protect_cli = load_module("protect_cli", ROOT / "scripts" / "protect_cli.py")
    captured = {}

    def fake_main(argv=None):
        captured["argv"] = argv
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    assert protect_cli.main(["in.wav", "-o", "out.wav", "--margin", "0.3"]) == 0
    assert captured["argv"] == ["protect", "in.wav", "-o", "out.wav", "--margin", "0.3"]


def test_protect_cli_help_still_works():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "protect_cli.py"),
                        "--help"], capture_output=True, text=True, cwd=ROOT,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    assert "--margin" in r.stdout and "--device" in r.stdout
