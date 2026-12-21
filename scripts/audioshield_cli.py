#!/usr/bin/env python3
"""Unified audioshield CLI: protect / transcribe / suggest / measure /
redact / facts / kill-decide.

Usage:
    python scripts/audioshield_cli.py protect INPUT -o OUTPUT [--margin 0.25]
    python scripts/audioshield_cli.py transcribe INPUT [-o OUT.json]
    python scripts/audioshield_cli.py suggest TRANSCRIPT.json
    python scripts/audioshield_cli.py measure CLEAN RELEASED
    python scripts/audioshield_cli.py redact review INPUT --work WORK [--words-json WORDS] [--terms TERMS]
    python scripts/audioshield_cli.py redact apply --work WORK --output OUT.wav --listened-to-preview
    python scripts/audioshield_cli.py facts TRANSCRIPT.txt FACTS.json [-o OUT.json]
    python scripts/audioshield_cli.py kill-decide MANIFEST.json [-o OUT.json]

Design constraints (see README "Protect a clip"):

* protect NEVER peak/loudness-normalizes and never quantizes to int16.
  The input amplitude scale is preserved sample-for-sample (modulo the
  explicitly documented sample-rate/channel conversion below). Output is
  float32 WAV (subtype FLOAT).
* protect_clip requires mono 16 kHz audio internally, so the input is
  converted explicitly: channels are mixed to mono by mean and the signal
  is resampled to 16 kHz (scipy ``resample_poly`` via
  :func:`audioshield.io.resample`) when needed. Neither conversion rescales
  amplitude (no gain is ever applied). The output file is therefore always
  mono 16 kHz float32, and its frame count equals the frame count of the
  converted (mono 16 kHz) input exactly -- chunking stitches back to that
  length with no drift.
* ``--device auto`` resolves to CUDA when ``torch.cuda.is_available()``
  else CPU. An explicit ``--device cuda`` with no CUDA available is a
  hard error, never a silent fallback.
* Long audio is processed in ``--chunk-seconds`` windows stepped by
  ``chunk - overlap`` seconds and cross-faded in the overlap regions.
* protect prints final-file metrics: after writing, the output file is
  re-read from disk and peak/RMS/clipping/delta/SNR are computed from
  that file, not from pre-write in-memory audio.
* transcribe is local openai-whisper only (no cloud calls), always
  requests ``word_timestamps=True``, and emits full text, segments and a
  flat words list. ``transcribe --suggest`` (or the standalone
  ``suggest`` subcommand) turns word timestamps into redaction
  suggestions in the existing ``scripts/redact.py`` span format,
  reusing redact's ``detect_candidates`` detection logic.
* whisper/torch are lazy-imported so ``--help`` and tests run without
  loading (or downloading) any model.
* ``redact`` mirrors ``scripts/redact.py`` exactly: a two-step reviewed
  workflow (``redact review`` writes ``WORK/review.json`` with suggestions
  from ``redact.detect_candidates``; a human edits decisions/reviewer
  declarations; ``redact apply`` then renders silence/tone over the approved
  intervals via ``redact.render_audio``, verifies the render, and refuses
  to run without ``--listened-to-preview`` or while suggestions are pending).
  There is deliberately no one-step redact shortcut here, because that would
  bypass the existing review gate.
* ``facts`` wraps ``shield_common.score_facts(transcript, facts)`` (the same
  call ``scripts/measure_export.py`` makes for ``--facts-json``) and
  ``kill-decide`` wraps ``kill_test.decide(owner, human, machine, model)``
  (the same call ``scripts/kill_test.py`` makes on a manifest JSON).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
DEFAULT_CHUNK_SECONDS = 30.0
DEFAULT_OVERLAP_SECONDS = 1.0

# Make sibling scripts (redact.py, shield_common.py, measure_export.py) and
# the src/ package importable however this file is invoked (script, module,
# or loaded by path from tests).
_SCRIPTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPTS_DIR.parent / "src"
for _p in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _json_safe(v):
    """Recursively convert numpy scalars / non-finite floats for json.dumps."""
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_safe(v.tolist())
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return v


def _cuda_is_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(requested: str = "auto", cuda_available: bool | None = None) -> str:
    """Resolve ``auto``/``cpu``/``cuda`` to a concrete torch device string.

    ``auto`` -> ``cuda`` when CUDA is available else ``cpu``. ``cpu`` forces
    CPU. Explicit ``cuda`` when CUDA is unavailable is a hard error
    (``SystemExit``), never a silent fallback to CPU.
    """
    if requested not in ("auto", "cpu", "cuda"):
        raise SystemExit(f"--device must be auto, cpu or cuda (got {requested!r})")
    if requested == "cpu":
        return "cpu"
    available = _cuda_is_available() if cuda_available is None else bool(cuda_available)
    if requested == "cuda":
        if not available:
            raise SystemExit(
                "--device cuda requested but CUDA is not available "
                "(torch.cuda.is_available() is False); refusing to fall back "
                "silently -- use --device auto or --device cpu")
        return "cuda"
    return "cuda" if available else "cpu"


def _import_whisper():
    try:
        import whisper

        return whisper
    except ImportError as e:  # pragma: no cover - depends on environment
        raise SystemExit(
            "openai-whisper is not installed; install with "
            "`pip install -e '.[torch]'` (local whisper only, no cloud calls)") from e


def _load_protect_clip():
    """Lazy-import the real protect_clip (needs torch + whisper models)."""
    from audioshield.psycho.protect import protect_clip

    return protect_clip


def _protect_one_chunk(chunk, *, text=None, margin=0.25, steps=80, device="cpu"):
    """Default per-chunk protection: the existing psychoacoustic PGD.

    ``protect_clip`` already accepts ``device`` (default ``"cpu"``) and
    threads it to the Whisper models and tensors, so no signature change
    was needed there -- the CLI resolves ``auto`` and passes it through.
    If ``text`` is None, protect_clip transcribes the chunk itself.
    """
    return _load_protect_clip()(chunk, text=text, margin=margin, steps=steps, device=device)


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------

def process_chunks(x, *, sr=SR, chunk_seconds=DEFAULT_CHUNK_SECONDS,
                   overlap_seconds=DEFAULT_OVERLAP_SECONDS, margin=0.25,
                   steps=80, text=None, device="cpu", protect_fn=None):
    """Protect ``x`` (mono float at ``sr``) in chunks; return (y, chunk_stats).

    Windows of ``chunk_seconds`` are stepped by ``chunk - overlap`` and
    cross-faded (linear ramps) in the overlap regions. The output has
    *exactly* ``len(x)`` samples: short audio and audio shorter than one
    chunk take a single-window path, exact multiples tile exactly, and any
    per-chunk length mismatch from the protect function is an error rather
    than silent drift. ``protect_fn(chunk, text=, margin=, steps=,
    device=) -> (y_chunk, stats)`` defaults to :func:`_protect_one_chunk`.
    When ``text`` is given it is passed to every chunk; otherwise each
    chunk is transcribed/protected independently by protect_clip.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x) == 0:
        raise ValueError("empty audio: nothing to protect")
    if not np.all(np.isfinite(x)):
        raise ValueError("input audio contains non-finite samples")
    if sr <= 0:
        raise ValueError(f"sample rate must be positive (got {sr})")
    if not (chunk_seconds and chunk_seconds > 0):
        raise ValueError(f"--chunk-seconds must be > 0 (got {chunk_seconds})")
    if overlap_seconds is None or overlap_seconds < 0:
        raise ValueError(f"--overlap-seconds must be >= 0 (got {overlap_seconds})")
    if overlap_seconds >= chunk_seconds:
        raise ValueError(
            f"--overlap-seconds ({overlap_seconds}) must be < --chunk-seconds "
            f"({chunk_seconds}) so chunking advances")
    if protect_fn is None:
        protect_fn = _protect_one_chunk

    chunk_len = max(1, int(round(chunk_seconds * sr)))
    overlap_len = int(round(overlap_seconds * sr))
    if overlap_len >= chunk_len:
        raise ValueError(
            f"overlap of {overlap_len} samples must be < chunk of {chunk_len} samples")
    stride = chunk_len - overlap_len
    n = len(x)

    def run_window(seg):
        y_seg, stats = protect_fn(seg, text=text, margin=margin, steps=steps, device=device)
        y_seg = np.asarray(y_seg, dtype=np.float32).reshape(-1)
        if len(y_seg) != len(seg):
            raise ValueError(
                f"protect function returned {len(y_seg)} samples for a chunk of "
                f"{len(seg)} samples; refusing to stitch misaligned audio")
        if not np.all(np.isfinite(y_seg)):
            raise ValueError("protect function returned non-finite samples")
        return y_seg, (stats if isinstance(stats, dict) else {})

    if n <= chunk_len:
        y, stats = run_window(x)
        return np.ascontiguousarray(y, dtype=np.float32), [stats]

    acc = np.zeros(n, dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    chunk_stats = []
    start = 0
    while start < n:
        end = min(n, start + chunk_len)
        seg_len = end - start
        y_seg, stats = run_window(x[start:end])
        chunk_stats.append(stats)
        w = np.ones(seg_len, dtype=np.float64)
        if overlap_len > 0:
            head = min(overlap_len, seg_len) if start > 0 else 0
            tail = min(overlap_len, seg_len) if end < n else 0
            if head > 1:
                w[:head] *= np.linspace(0.0, 1.0, head)
            elif head == 1:
                w[:head] *= 0.0
            if tail > 1:
                w[-tail:] *= np.linspace(1.0, 0.0, tail)
            elif tail == 1:
                w[-tail:] *= 0.0
        acc[start:end] += w * y_seg.astype(np.float64)
        wsum[start:end] += w
        if end >= n:
            break
        start += stride
    if np.any(wsum <= 0):
        raise ValueError("chunk stitching left samples with zero total weight")
    y = (acc / wsum).astype(np.float32)
    if len(y) != n:  # defensive: the stitching above preserves n by construction
        raise ValueError(f"stitched length {len(y)} != input length {n}")
    return np.ascontiguousarray(y, dtype=np.float32), chunk_stats


# --------------------------------------------------------------------------
# final-file metrics (computed from the file on disk, never pre-write audio)
# --------------------------------------------------------------------------

def compute_final_metrics(path, original=None):
    """Re-read ``path`` from disk and compute metrics describing that file.

    ``original`` (optional) is the aligned mono signal the file was
    produced from (for protect: the mono 16 kHz input actually processed);
    when given, delta/SNR versus it are included (``snr_db`` is null when
    the delta is exactly zero, i.e. infinite SNR). Clipping counts samples
    at/over full scale (``|x| >= 1.0``); over-range counts ``|x| > 1.0``.
    """
    path = str(path)
    try:
        info = sf.info(path)
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        raise SystemExit(f"cannot read final file {path!r} for metrics: {e}") from e
    x64 = np.asarray(x, dtype=np.float64)
    frames = int(x.shape[0])
    out = {
        "path": path,
        "sample_rate": int(sr),
        "channels": int(x.shape[1]) if x.ndim == 2 else 1,
        "frames": frames,
        "duration_seconds": float(frames / sr) if sr else 0.0,
        "dtype": "float32",
        "subtype": info.subtype,
        "peak": float(np.max(np.abs(x64))) if x64.size else 0.0,
        "rms": float(np.sqrt(np.mean(x64 ** 2))) if x64.size else 0.0,
        "clipping_sample_count": int(np.sum(np.abs(x64) >= 1.0)) if x64.size else 0,
        "over_range_sample_count": int(np.sum(np.abs(x64) > 1.0)) if x64.size else 0,
    }
    if original is not None:
        orig = np.asarray(original, dtype=np.float64).reshape(-1)
        mono = x64.mean(axis=1) if x64.ndim == 2 else x64.reshape(-1)
        n = min(len(orig), len(mono))
        delta = mono[:n] - orig[:n]
        sig_pow = float(np.sum(orig[:n] ** 2))
        del_pow = float(np.sum(delta ** 2))
        orig_rms = float(np.sqrt(np.mean(orig[:n] ** 2))) if n else 0.0
        delta_rms = float(np.sqrt(np.mean(delta ** 2))) if n else 0.0
        snr = float(10 * np.log10(sig_pow / del_pow)) if del_pow > 0 and sig_pow > 0 else None
        vs = {
            "aligned_frames": int(n),
            "delta_rms": delta_rms,
            "delta_peak": float(np.max(np.abs(delta))) if n else 0.0,
            "snr_db": snr,
            "delta_rms_db_relative": (
                float(20 * np.log10(delta_rms / orig_rms)) if delta_rms > 0 and orig_rms > 0 else None),
        }
        out["vs_original"] = vs
        out["delta_rms"] = vs["delta_rms"]
        out["snr_db"] = vs["snr_db"]
    return out


def measure_files(clean_path, released_path):
    """Final-file comparison of two files (the measure_export.py equivalent)."""
    try:
        c, csr = sf.read(str(clean_path), dtype="float32", always_2d=True)
        r, rsr = sf.read(str(released_path), dtype="float32", always_2d=True)
    except Exception as e:
        raise SystemExit(f"cannot read files for measure: {e}") from e
    if csr != rsr or c.shape != r.shape:
        raise SystemExit(
            f"measure needs identical sample rate/shape (clean {csr}Hz {c.shape} "
            f"vs released {rsr}Hz {r.shape})")
    c64 = np.asarray(c, dtype=np.float64)
    r64 = np.asarray(r, dtype=np.float64)
    delta = r64 - c64

    def _rms(a):
        return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0

    cr, rr, dr = _rms(c64), _rms(r64), _rms(delta)
    return {
        "clean": compute_final_metrics(clean_path),
        "released": compute_final_metrics(released_path),
        "clean_rms": cr,
        "released_rms": rr,
        "released_peak": float(np.max(np.abs(r64))) if r64.size else 0.0,
        "delta_rms": dr,
        "delta_rms_db_relative": float(20 * np.log10(dr / cr)) if dr > 0 and cr > 0 else None,
        "snr_db": (float(10 * np.log10(float(np.sum(c64 ** 2)) / float(np.sum(delta ** 2))))
                   if float(np.sum(delta ** 2)) > 0 else None),
        "frames": int(len(r64)),
        "sample_rate": int(rsr),
        "duration_seconds": float(len(r64) / rsr) if rsr else 0.0,
    }


# --------------------------------------------------------------------------
# protect
# --------------------------------------------------------------------------

def run_protect(input_path, output_path, *, margin=0.25, steps=80, text=None,
                device_requested="auto", chunk_seconds=DEFAULT_CHUNK_SECONDS,
                overlap_seconds=DEFAULT_OVERLAP_SECONDS, protect_fn=None):
    """Protect one file; write float32 WAV; return final-file metrics dict.

    No normalization of any kind is applied: no peak scaling, no loudness
    gain, no int16 quantization. The only conversions are the documented
    channel mix (mean to mono) and resampling to mono 16 kHz that
    ``protect_clip`` requires internally; neither rescales amplitude.
    Device resolution happens first so ``--device cuda`` without CUDA
    fails immediately.
    """
    device = resolve_device(device_requested)
    in_path = Path(input_path)
    try:
        info = sf.info(str(in_path))
        x, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"cannot read input audio {str(in_path)!r}: {e}") from e
    if info.frames == 0 or len(x) == 0:
        raise SystemExit(f"empty audio file: {str(in_path)!r} has no frames")
    if not np.all(np.isfinite(x)):
        raise SystemExit(f"input audio {str(in_path)!r} contains non-finite samples")

    mono = np.ascontiguousarray(x.mean(axis=1), dtype=np.float32) if x.shape[1] > 1 \
        else np.ascontiguousarray(x[:, 0], dtype=np.float32)
    if len(mono) == 0:
        raise SystemExit(f"empty audio file: {str(in_path)!r} has no samples")
    if sr != SR:
        from audioshield.io import resample

        mono = np.ascontiguousarray(resample(mono, int(sr), SR), dtype=np.float32)
        if len(mono) == 0:
            raise SystemExit(f"resampling {str(in_path)!r} from {sr} Hz produced no samples")
    processed_input = mono.copy()

    try:
        y, chunk_stats = process_chunks(
            mono, sr=SR, chunk_seconds=chunk_seconds, overlap_seconds=overlap_seconds,
            margin=margin, steps=steps, text=text, device=device, protect_fn=protect_fn)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if len(y) != len(processed_input):
        raise SystemExit(
            f"protected length {len(y)} != processed input length "
            f"{len(processed_input)}; refusing to write drifted audio")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.asarray(y, dtype=np.float32), SR, subtype="FLOAT")

    metrics = compute_final_metrics(out_path, original=processed_input)
    if metrics["frames"] != len(processed_input):
        raise SystemExit(
            f"written file has {metrics['frames']} frames, expected "
            f"{len(processed_input)}; refusing to report success")
    metrics.update({
        "input": str(in_path),
        "input_sample_rate": int(sr),
        "input_channels": int(info.channels),
        "device": device,
        "device_requested": device_requested,
        "margin": float(margin),
        "steps": int(steps),
        "chunk_seconds": float(chunk_seconds),
        "overlap_seconds": float(overlap_seconds),
        "n_chunks": len(chunk_stats),
        "chunks": chunk_stats,
    })
    return metrics


def cmd_protect(args):
    metrics = run_protect(
        args.input, args.output, margin=args.margin, steps=args.steps, text=args.text,
        device_requested=args.device, chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds)
    print(json.dumps(_json_safe(metrics), indent=2, ensure_ascii=False))
    return 0


# --------------------------------------------------------------------------
# suggest (redact detection over word timestamps)
# --------------------------------------------------------------------------

def _normalise_words(raw_words):
    """Accept transcribe words (``word``) and redact words (``text``)."""
    out = []
    for i, w in enumerate(raw_words):
        if not isinstance(w, dict):
            raise ValueError(f"word #{i} is not an object: {w!r}")
        text = w.get("word", w.get("text", ""))
        if "start" not in w or "end" not in w:
            raise ValueError(f"word #{i} ({text!r}) lacks start/end timestamps")
        entry = {"text": str(text), "start": float(w["start"]), "end": float(w["end"])}
        if "probability" in w and w["probability"] is not None:
            entry["probability"] = float(w["probability"])
        out.append(entry)
    return out


def load_words_from_transcript(data):
    """Extract a flat word list from transcribe JSON / redact words JSON."""
    if isinstance(data, list):
        raw = data
    elif isinstance(data, dict) and isinstance(data.get("words"), list):
        raw = data["words"]
    elif isinstance(data, dict) and isinstance(data.get("segments"), list):
        raw = [w for seg in data["segments"] if isinstance(seg, dict)
               for w in seg.get("words", [])]
    else:
        raise ValueError(
            "transcript JSON has no words list (expected a transcribe output "
            "with 'words', segments with 'words', or a bare list of words)")
    return _normalise_words(raw)


_DETECT_CANDIDATES = ...  # sentinel: unresolved


def _get_detect_candidates():
    """Reuse scripts/redact.py detect_candidates when importable."""
    global _DETECT_CANDIDATES
    if _DETECT_CANDIDATES is ...:
        try:
            from redact import detect_candidates

            _DETECT_CANDIDATES = detect_candidates
        except Exception:
            _DETECT_CANDIDATES = None
    return _DETECT_CANDIDATES


def _fallback_detect(words, manual_terms, duration):
    """Same rules as redact.detect_candidates, used only if redact is missing."""
    try:
        from shield_common import normalize_text, tokens
    except Exception:  # pragma: no cover - last-resort fallback
        import re

        def normalize_text(t):
            return re.sub(r"\s+", " ", re.sub(r"[^\w']+", " ", str(t).casefold())).strip()

        def tokens(t):
            n = normalize_text(t)
            return n.split() if n else []

    sug = []
    norm = [normalize_text(w["text"]) for w in words]
    for term in manual_terms:
        tt = tokens(term)
        if not tt:
            continue
        wlen = len(tt)
        for i in range(len(words) - wlen + 1):
            if norm[i:i + wlen] == tt:
                sug.append({"id": f"S{len(sug) + 1}", "start": words[i]["start"],
                            "end": words[i + wlen - 1]["end"], "kind": "manual_term",
                            "matched_text": term, "decision": "pending"})
    for word in words:
        raw = str(word["text"])
        if any(c.isdigit() for c in raw):
            sug.append({"id": f"S{len(sug) + 1}", "start": word["start"], "end": word["end"],
                        "kind": "number", "matched_text": raw, "decision": "pending"})
    return sug


def suggest_from_words(words, terms=()):
    """Redaction suggestions in the existing redact span format.

    Each span is ``{"id", "start", "end", "kind", "matched_text",
    "decision": "pending"}`` -- exactly what ``scripts/redact.py``
    ``detect_candidates`` emits into ``review.json`` suggestions.
    """
    duration = max((float(w["end"]) for w in words), default=0.0)
    detect = _get_detect_candidates()
    if detect is not None:
        return detect(words, list(terms), duration)
    return _fallback_detect(words, list(terms), duration)


def _collect_terms(args):
    terms = list(getattr(args, "term", None) or [])
    terms_file = getattr(args, "terms", None)
    if terms_file:
        lines = Path(terms_file).read_text(encoding="utf-8").splitlines()
        terms.extend(line.strip() for line in lines if line.strip())
    return terms


def cmd_suggest(args):
    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        words = load_words_from_transcript(data)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"cannot read transcript words from {args.input!r}: {e}") from e
    spans = suggest_from_words(words, _collect_terms(args))
    payload = {"suggestions": spans}
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    else:
        print(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------
# transcribe (local whisper, word timestamps)
# --------------------------------------------------------------------------

def transcribe_audio(input_path, *, model_name="base.en", device_requested="auto",
                     language=None, whisper_mod=None):
    """Transcribe with local openai-whisper; always word_timestamps=True.

    Returns ``{"text", "segments", "words", "model", "device", ...}`` where
    ``words`` is a flat list of ``{word, start, end, probability?}``.
    """
    device = resolve_device(device_requested)
    wm = whisper_mod if whisper_mod is not None else _import_whisper()
    try:
        model = wm.load_model(model_name, device=device)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(
            f"failed to load whisper model {model_name!r} (device={device}): {e}; "
            "check the model name / local cache (no cloud fallback is attempted)") from e
    # Deterministic decode matching audioshield.models.whisper_asr.WhisperASR
    # (temperature=0.0, no conditioning on previous text): whisper's sampled
    # temperature fallback otherwise makes output depend on RNG state.
    kwargs = {"word_timestamps": True, "fp16": device == "cuda",
              "temperature": 0.0, "condition_on_previous_text": False}
    if language:
        kwargs["language"] = language
    try:
        result = model.transcribe(str(input_path), **kwargs)
    except Exception as e:
        raise SystemExit(f"whisper transcription failed for {str(input_path)!r}: {e}") from e
    words = []
    for seg in result.get("segments", []) or []:
        for w in (seg.get("words", []) if isinstance(seg, dict) else []) or []:
            entry = {"word": str(w.get("word", "")),
                     "start": float(w["start"]), "end": float(w["end"])}
            if w.get("probability") is not None:
                entry["probability"] = float(w["probability"])
            words.append(entry)
    return {
        "text": result.get("text", ""),
        "segments": result.get("segments", []),
        "words": words,
        "model": model_name,
        "device": device,
        "language": language or result.get("language"),
    }


def cmd_transcribe(args):
    data = transcribe_audio(
        args.input, model_name=args.model, device_requested=args.device,
        language=args.language)
    if args.suggest:
        words = _normalise_words(data["words"])
        data["suggestions"] = suggest_from_words(words, _collect_terms(args))
    text = json.dumps(_json_safe(data), ensure_ascii=False, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def cmd_measure(args):
    rep = measure_files(args.clean, args.released)
    print(json.dumps(_json_safe(rep), ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------
# redact (scripts/redact.py reviewed two-step workflow, mirrored)
# --------------------------------------------------------------------------

_REDACT_MODULE = ...
_SHIELD_COMMON = ...


def _get_redact_module():
    """Lazy-import scripts/redact.py (sibling of this file)."""
    global _REDACT_MODULE
    if _REDACT_MODULE is ...:
        try:
            import redact as _redact_module

            _REDACT_MODULE = _redact_module
        except Exception as e:
            raise SystemExit(f"cannot import scripts/redact.py: {e}") from e
    return _REDACT_MODULE


def _get_shield_common():
    """Lazy-import scripts/shield_common.py (sibling of this file)."""
    global _SHIELD_COMMON
    if _SHIELD_COMMON is ...:
        try:
            import shield_common as _shield_common_module

            _SHIELD_COMMON = _shield_common_module
        except Exception as e:
            raise SystemExit(f"cannot import scripts/shield_common.py: {e}") from e
    return _SHIELD_COMMON


def _read_text_or_stdin(source, what):
    """Read text from ``source`` (a file path, or ``-`` for stdin)."""
    if source == "-":
        return sys.stdin.read()
    try:
        return Path(source).read_text(encoding="utf-8")
    except Exception as e:
        raise SystemExit(f"cannot read {what} {source!r}: {e}") from e


def _emit_json(payload, output):
    text = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2)
    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _redact_review_words(args):
    """Words for redact review: the bare word list redact.py expects
    (``[{text, start, end}]``), also accepting transcribe-style JSON via
    :func:`load_words_from_transcript`; ``--words-json -`` reads stdin."""
    if not getattr(args, "words_json", None):
        return []
    raw_text = _read_text_or_stdin(args.words_json, "words JSON")
    try:
        data = json.loads(raw_text)
        return load_words_from_transcript(data)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(
            f"cannot parse words JSON {args.words_json!r} for redact review: {e} "
            "(expected a bare list of {text|word, start, end} words, as produced "
            "by transcribe, or redact-style words JSON)") from e


def run_redact_review(input_path, work_dir, *, effect="silence", padding_ms=50.0,
                      words=None, terms=()):
    """Mirror ``redact.py review``: write ``WORK/review.json``; return it.

    Uses the existing ``shield_common.read_audio`` / ``sha256_file`` /
    ``write_json`` (which refuses to overwrite an existing review file) and
    ``redact.detect_candidates`` for suggestions, with the same review.json
    schema, config defaults (tone 880 Hz / -18 dBFS) and all-False reviewer
    declarations as ``scripts/redact.py``.
    """
    redact_mod = _get_redact_module()
    common = _get_shield_common()
    try:
        audio, sr = common.read_audio(str(input_path))
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"cannot read input audio {str(input_path)!r} for redact "
                         f"review: {e}") from e
    words = list(words or [])
    review = {
        "schema": "audio-shield-review-v1",
        "source": {"path": str(Path(input_path).resolve()),
                   "sha256": common.sha256_file(str(input_path)),
                   "sample_rate": sr, "frames": int(len(audio)),
                   "channels": int(audio.shape[1])},
        "config": {"effect": effect, "padding_ms": float(padding_ms),
                   "tone_hz": 880, "tone_dbfs": -18},
        "suggestions": redact_mod.detect_candidates(words, list(terms),
                                                    len(audio) / sr),
        "manual_intervals": [],
        "reviewer": {"listened_to_original": False,
                     "checked_all_sensitive_content": False,
                     "understands_detection_can_miss_content": False},
    }
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    try:
        common.write_json(work / "review.json", review)
    except FileExistsError as e:
        raise SystemExit(f"review file {str(work / 'review.json')!r} already exists; "
                         "refusing to overwrite it (choose a different --work "
                         "directory)") from e
    except Exception as e:
        raise SystemExit(f"cannot write review file {str(work / 'review.json')!r}: {e}") from e
    print(f"review: {work / 'review.json'} suggestions={len(review['suggestions'])}")
    return review


def cmd_redact_review(args):
    terms = list(getattr(args, "term", None) or [])
    if getattr(args, "terms", None):
        try:
            lines = Path(args.terms).read_text(encoding="utf-8").splitlines()
        except Exception as e:
            raise SystemExit(f"cannot read terms file {args.terms!r}: {e}") from e
        terms.extend(line.strip() for line in lines if line.strip())
    run_redact_review(args.input, args.work, effect=args.effect,
                      padding_ms=args.padding_ms,
                      words=_redact_review_words(args), terms=terms)
    return 0


def run_redact_apply(work_dir, output_path, *, listened_to_preview=False):
    """Mirror ``redact.py apply``: render approved intervals to ``output_path``.

    Requires ``listened_to_preview`` (as ``--listened-to-preview`` does in
    redact.py), checks the source file is unchanged (sha256), validates the
    review via ``redact.approved_intervals`` (reviewer declarations all true,
    no pending suggestions, at least one selection), renders via
    ``redact.render_audio``, verifies with ``redact.verify_render`` before
    and after writing through ``shield_common.write_float_wav`` (which
    refuses to overwrite or to write peak > 1.0), and prints the released
    file's sha256 exactly as redact.py does.
    """
    if not listened_to_preview:
        raise SystemExit("pass --listened-to-preview after listening")
    redact_mod = _get_redact_module()
    common = _get_shield_common()
    work = Path(work_dir)
    try:
        review = common.read_json(work / "review.json")
    except Exception as e:
        raise SystemExit(f"cannot read review file {str(work / 'review.json')!r}: {e}") from e
    try:
        source_path = review["source"]["path"]
        source_sha = review["source"]["sha256"]
    except Exception as e:
        raise SystemExit(f"review file {str(work / 'review.json')!r} lacks "
                         f"source.path/source.sha256 (not a redact review.json): {e}") from e
    try:
        changed = common.sha256_file(source_path) != source_sha
    except Exception as e:
        raise SystemExit(f"cannot hash source audio {source_path!r} from review: {e}") from e
    if changed:
        raise SystemExit("source changed")
    try:
        audio, sr = common.read_audio(source_path)
    except Exception as e:
        raise SystemExit(f"cannot read source audio {source_path!r} for redact "
                         f"apply: {e}") from e
    try:
        intervals = redact_mod.approved_intervals(review)
        config = review["config"]
        out = redact_mod.render_audio(audio, sr, intervals, config)
        redact_mod.verify_render(audio, out, sr, intervals, config)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"review not approved for redact apply: {e}") from e
    try:
        common.write_float_wav(str(output_path), out, sr)
    except FileExistsError as e:
        raise SystemExit(f"output {str(output_path)!r} already exists; refusing to "
                         "overwrite it (write_float_wav semantics from redact.py)") from e
    except Exception as e:
        raise SystemExit(f"cannot write redacted audio {str(output_path)!r}: {e}") from e
    try:
        released, rsr = common.read_audio(str(output_path))
        redact_mod.verify_render(audio, released, rsr, intervals, config)
    except Exception as e:
        raise SystemExit(f"verification of written redacted audio failed: {e}") from e
    print(f"released {output_path} sha256={common.sha256_file(str(output_path))}")
    return {"output": str(output_path), "sha256": common.sha256_file(str(output_path))}


def cmd_redact_apply(args):
    run_redact_apply(args.work, args.output,
                     listened_to_preview=args.listened_to_preview)
    return 0


# --------------------------------------------------------------------------
# facts (shield_common.score_facts)
# --------------------------------------------------------------------------

_SCORE_FACTS = ...


def _get_score_facts():
    """Lazy-import shield_common.score_facts (sibling of this file)."""
    global _SCORE_FACTS
    if _SCORE_FACTS is ...:
        try:
            _SCORE_FACTS = _get_shield_common().score_facts
        except SystemExit:
            raise
        except Exception as e:
            raise SystemExit(f"cannot import shield_common.score_facts: {e}") from e
    return _SCORE_FACTS


def load_facts(data):
    """Validate the facts payload ``shield_common.score_facts`` expects.

    The real format (measure_export.py ``--facts-json``, tests/test_pivot.py)
    is a bare list of ``{"id"?, "kind"?, "aliases": [...]}`` objects; a
    ``{"facts": [...]}`` wrapper is also accepted. Each fact must have a
    non-empty ``aliases`` list, which is exactly what ``score_facts`` itself
    rejects (``ValueError: fact no aliases``) -- checked here up front so the
    CLI error names the offending fact. An empty list is rejected because
    there is nothing to score (``score_facts`` would only return recall null).
    """
    if isinstance(data, dict) and isinstance(data.get("facts"), list):
        data = data["facts"]
    if not isinstance(data, list):
        raise ValueError(
            "facts JSON must be a list of {id?, kind?, aliases:[...]} objects "
            "(the format shield_common.score_facts / measure_export --facts-json "
            "expects)")
    if not data:
        raise ValueError("facts JSON is an empty list: no facts to score")
    for i, fact in enumerate(data):
        if not isinstance(fact, dict):
            raise ValueError(f"fact #{i} is not an object: {fact!r}")
        aliases = [str(a) for a in fact.get("aliases", []) if str(a).strip()]
        if not aliases:
            raise ValueError(
                f"fact #{i} (id={fact.get('id')!r}) has no aliases; each fact "
                "needs a non-empty 'aliases' list")
    return data


def score_facts_text(transcript_text, facts):
    """Score ``facts`` against ``transcript_text`` via shield_common.score_facts."""
    return _get_score_facts()(transcript_text, facts)


def cmd_facts(args):
    # Transcript: --text inline, positional file, or '-' stdin (exactly one).
    # Facts: --facts FILE or positional FACTS file, '-' stdin (exactly one).
    # argparse fills the transcript positional first, so with --text a single
    # positional can only be the FACTS argument (facts --text "..." facts.json,
    # or facts --text "..." - for facts on stdin); shift it accordingly.
    has_text = getattr(args, "text", None) is not None
    transcript_pos = getattr(args, "transcript", None)
    facts_pos = getattr(args, "facts_path", None)
    facts_opt = getattr(args, "facts_opt", None)
    if has_text and transcript_pos is not None and facts_pos is None and not facts_opt:
        facts_pos, transcript_pos = transcript_pos, None
    has_positional = transcript_pos is not None
    if has_text and has_positional:
        raise SystemExit("facts: give the transcript once -- either as the "
                         "positional TRANSCRIPT file or with --text, not both")
    if not has_text and not has_positional:
        raise SystemExit("facts: missing transcript (positional TRANSCRIPT file, "
                         "'-' for stdin, or --text \"...\")")
    if facts_opt and facts_pos:
        raise SystemExit("facts: give facts once -- either as the positional "
                         "FACTS file or with --facts, not both")
    facts_source = facts_opt or facts_pos
    if not facts_source:
        raise SystemExit("facts: missing facts JSON (positional FACTS file, "
                         "'-' for stdin, or --facts FILE)")
    if has_positional and transcript_pos == "-" and facts_source == "-":
        raise SystemExit("facts: transcript and facts cannot both come from "
                         "stdin ('-'); give one of them as a file")

    if has_text:
        transcript_text = args.text
    else:
        transcript_text = _read_text_or_stdin(transcript_pos, "transcript")

    facts_raw = _read_text_or_stdin(facts_source, "facts JSON")
    try:
        facts_data = json.loads(facts_raw)
        facts = load_facts(facts_data)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"cannot parse facts JSON {facts_source!r}: {e}") from e
    try:
        result = score_facts_text(transcript_text, facts)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"facts scoring failed: {e}") from e
    _emit_json(result, getattr(args, "output", None))
    return 0


# --------------------------------------------------------------------------
# kill-decide (kill_test.decide over a manifest JSON)
# --------------------------------------------------------------------------

_DECIDE = ...


def _get_decide():
    """Lazy-import kill_test.decide (sibling of this file)."""
    global _DECIDE
    if _DECIDE is ...:
        try:
            if _SCRIPTS_DIR not in sys.path:
                sys.path.insert(0, str(_SCRIPTS_DIR))
            from kill_test import decide

            _DECIDE = decide
        except Exception as e:
            raise SystemExit(f"cannot import kill_test.decide: {e}") from e
    return _DECIDE


_KILL_SECTIONS = ("owner", "human", "machine", "model")
_KILL_NESTED = (
    ("human", "clean", "fact_recall"),
    ("human", "processed", "fact_recall"),
    ("machine", "clean", "fact_recall"),
    ("machine", "processed", "fact_recall"),
)


def load_kill_manifest(data):
    """Validate a kill-test manifest in the shape kill_test.main/decide use.

    ``scripts/kill_test.py`` reads one JSON object with ``owner``, ``human``,
    ``machine`` and ``model`` sections and calls
    ``decide(manifest["owner"], manifest["human"], manifest["machine"],
    manifest["model"])``. Sections must be objects (``model`` may be ``{}``);
    the ``fact_recall`` values decide() dereferences must be present numbers.
    """
    if not isinstance(data, dict):
        raise ValueError(
            "kill-decide manifest must be a JSON object with owner/human/"
            "machine/model sections (the format scripts/kill_test.py reads)")
    missing = [k for k in _KILL_SECTIONS if k not in data]
    if missing:
        raise ValueError(
            f"kill-decide manifest missing required section(s): {', '.join(missing)} "
            "(expected owner, human, machine, model as in scripts/kill_test.py)")
    for section in _KILL_SECTIONS:
        if not isinstance(data[section], dict):
            raise ValueError(f"kill-decide manifest section {section!r} must be a "
                             f"JSON object, got {type(data[section]).__name__}")
    for section, sub, field in _KILL_NESTED:
        holder = data[section].get(sub)
        if not isinstance(holder, dict) or field not in holder:
            raise ValueError(
                f"kill-decide manifest missing {section}.{sub}.{field} "
                "(decide() compares clean vs processed fact_recall)")
        value = holder[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"kill-decide manifest {section}.{sub}.{field} must "
                             f"be a number, got {value!r}")
    return data


def kill_decide_manifest(manifest):
    """Return ``kill_test.decide(owner, human, machine, model)`` for a manifest."""
    return _get_decide()(manifest["owner"], manifest["human"],
                         manifest["machine"], manifest["model"])


def cmd_kill_decide(args):
    raw = _read_text_or_stdin(args.manifest, "kill-decide manifest")
    try:
        manifest = load_kill_manifest(json.loads(raw))
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"cannot parse kill-decide manifest {args.manifest!r}: {e}") from e
    try:
        result = kill_decide_manifest(manifest)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"kill-decide failed (manifest sections must match "
                         f"kill_test.decide's owner/human/machine/model shape): {e}") from e
    _emit_json(result, getattr(args, "output", None))
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="audioshield_cli",
        description="audioshield protect / transcribe / suggest / measure / "
                    "redact / facts / kill-decide "
                    "(scripts/protect_cli.py remains as a compatible wrapper "
                    "around the protect subcommand).")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser(
        "protect",
        help="psychoacoustic-masking protection to a float32 WAV (no normalization)",
        description="Protect INPUT into a mono 16 kHz float32 WAV. No peak or "
                    "loudness normalization is ever applied and the amplitude "
                    "scale is preserved. Because protect_clip works on mono "
                    "16 kHz internally, channels are mixed to mono and the "
                    "audio is resampled to 16 kHz when needed (neither "
                    "conversion rescales amplitude). Long audio is processed "
                    "in --chunk-seconds windows with --overlap-seconds "
                    "cross-fades and stitched back to exactly the converted "
                    "input length. Final-file metrics (re-read from disk) "
                    "are printed as JSON.")
    pr.add_argument("input")
    pr.add_argument("-o", "--output", required=True)
    pr.add_argument("--margin", type=float, default=0.25,
                    help="fraction of masking threshold (default 0.25)")
    pr.add_argument("--steps", type=int, default=80, help="PGD steps per chunk (default 80)")
    pr.add_argument("--text", default=None,
                    help="target transcript; default: transcribe each chunk first. "
                         "When given, the same text is used for every chunk.")
    pr.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto = cuda if available else cpu (default auto); "
                         "explicit cuda without CUDA is an error")
    pr.add_argument("--chunk-seconds", type=float, default=DEFAULT_CHUNK_SECONDS,
                    help=f"chunk duration in seconds (default {DEFAULT_CHUNK_SECONDS:g})")
    pr.add_argument("--overlap-seconds", type=float, default=DEFAULT_OVERLAP_SECONDS,
                    help=f"overlap cross-fade in seconds, < chunk (default {DEFAULT_OVERLAP_SECONDS:g})")
    pr.set_defaults(fn=cmd_protect)

    t = sub.add_parser(
        "transcribe",
        help="local whisper transcription with word timestamps (JSON)",
        description="Transcribe INPUT with the local openai-whisper package "
                    "(no cloud/API calls), always requesting word timestamps. "
                    "Emits JSON with full text, segments and a flat words list "
                    "of {word, start, end, probability}. Add --suggest to also "
                    "emit redact-format suggestion spans, or pipe the JSON into "
                    "the suggest subcommand.")
    t.add_argument("input")
    t.add_argument("-o", "--output", help="write JSON here instead of stdout")
    t.add_argument("--model", default="base.en", help="whisper model name (default base.en)")
    t.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = cuda if available else cpu (default auto); "
                        "explicit cuda without CUDA is an error")
    t.add_argument("--language", default=None,
                   help="language code (default: whisper auto-detect)")
    t.add_argument("--suggest", action="store_true",
                   help="also compute redact-format suggestions from the word timestamps")
    t.add_argument("--terms", help="terms file, one term per line (with --suggest)")
    t.add_argument("--term", action="append", default=[],
                   help="a term to flag, repeatable (with --suggest)")
    t.set_defaults(fn=cmd_transcribe)

    s = sub.add_parser(
        "suggest",
        help="suggested redaction spans from a transcript's word timestamps",
        description="Read word timestamps (transcribe JSON, or redact-style "
                    "words JSON) and emit suggested spans in the existing "
                    "scripts/redact.py format: "
                    '{"suggestions": [{"id","start","end","kind",'
                    '"matched_text","decision":"pending"}]}. Uses '
                    "redact.detect_candidates (manual terms + numbers).")
    s.add_argument("input", help="transcript JSON (transcribe output or words list)")
    s.add_argument("-o", "--output", help="write JSON here instead of stdout")
    s.add_argument("--terms", help="terms file, one term per line")
    s.add_argument("--term", action="append", default=[],
                   help="a term to flag, repeatable")
    s.set_defaults(fn=cmd_suggest)

    m = sub.add_parser(
        "measure",
        help="final-file metrics comparing clean vs released audio",
        description="Re-read both files from disk and print duration, sample "
                    "rate, channels, peak, RMS, clipping/over-range counts "
                    "and delta/SNR of released versus clean.")
    m.add_argument("clean")
    m.add_argument("released")
    m.set_defaults(fn=cmd_measure)

    r = sub.add_parser(
        "redact",
        help="reviewed interval redaction (scripts/redact.py review/apply)",
        description="Reviewed interval redaction, mirroring scripts/redact.py "
                    "exactly -- there is no one-step mode, because redaction "
                    "requires the human review gate. "
                    "'redact review INPUT --work WORK' writes WORK/review.json "
                    "with suggestions from redact.detect_candidates (plus any "
                    "--terms/--term flags, and word timestamps from "
                    "--words-json, which also accepts transcribe JSON); edit "
                    "decisions/manual_intervals and set all reviewer "
                    "declarations true; then 'redact apply --work WORK "
                    "--output OUT.wav --listened-to-preview' renders "
                    "silence/tone over the approved intervals, verifies it, "
                    "and refuses pending/unreviewed input.")
    rsub = r.add_subparsers(dest="redact_cmd", required=True)

    rr = rsub.add_parser(
        "review",
        help="write WORK/review.json with redaction suggestions (pending)",
        description="Review step (redact.py review): read INPUT audio, detect "
                    "suggestion spans from --words-json word timestamps and "
                    "--terms/--term flags via redact.detect_candidates, and "
                    "write WORK/review.json (schema audio-shield-review-v1) "
                    "with decisions pending and reviewer declarations false. "
                    "Refuses to overwrite an existing review.json. Print: "
                    "'review: WORK/review.json suggestions=N'.")
    rr.add_argument("input", help="source WAV to review")
    rr.add_argument("--work", required=True,
                    help="work directory receiving review.json")
    rr.add_argument("--effect", choices=["silence", "tone"], default="silence",
                    help="redaction effect recorded in review.json (default silence)")
    rr.add_argument("--padding-ms", type=float, default=50,
                    help="padding around intervals in ms, applied at apply time (default 50)")
    rr.add_argument("--words-json",
                    help="word timestamps JSON: bare [{text,start,end}] list "
                         "(redact.py format) or transcribe JSON; '-' reads stdin")
    rr.add_argument("--terms",
                    help="terms file, one term per line (redact.py --terms)")
    rr.add_argument("--term", action="append", default=[],
                    help="a term to flag, repeatable (in addition to --terms)")
    rr.set_defaults(fn=cmd_redact_review)

    ra = rsub.add_parser(
        "apply",
        help="render approved redactions from WORK/review.json to OUT.wav",
        description="Apply step (redact.py apply): requires "
                    "--listened-to-preview, verifies the source audio is "
                    "unchanged (sha256), requires all reviewer declarations "
                    "true and no pending suggestions, renders silence/tone "
                    "over approved intervals via redact.render_audio, "
                    "verifies the render before and after writing (float WAV, "
                    "no overwrite, peak <= 1.0), and prints "
                    "'released OUT.wav sha256=...'.")
    ra.add_argument("--work", required=True, help="work directory with review.json")
    ra.add_argument("-o", "--output", required=True,
                    help="output WAV (must not already exist)")
    ra.add_argument("--listened-to-preview", action="store_true",
                    help="required: confirm you listened to the preview first")
    ra.set_defaults(fn=cmd_redact_apply)

    f = sub.add_parser(
        "facts",
        help="score key-fact recall of a transcript (shield_common.score_facts)",
        description="Score how many key facts a transcript recovers, via "
                    "shield_common.score_facts(transcript, facts) -- the same "
                    "call scripts/measure_export.py makes for --facts-json. "
                    "TRANSCRIPT is a plain-text file ('-' = stdin, or use "
                    "--text \"...\"); FACTS is a JSON file ('-' = stdin, or "
                    "--facts FILE) holding a list of "
                    "{id?, kind?, aliases:[...]} objects (a "
                    "{facts:[...]} wrapper is also accepted; with --text a "
                    "single positional is FACTS). Prints "
                    "{recovered,total,recall,all_recovered,by_kind,details} "
                    "as JSON.")
    f.add_argument("transcript", nargs="?", default=None,
                   help="transcript text file ('-' for stdin); omit with --text")
    f.add_argument("facts_path", nargs="?", default=None, metavar="FACTS",
                   help="facts JSON file ('-' for stdin); omit with --facts")
    f.add_argument("--text", default=None,
                   help="transcript text inline (alternative to TRANSCRIPT)")
    f.add_argument("--facts", dest="facts_opt", default=None, metavar="FILE",
                   help="facts JSON file (alternative to positional FACTS)")
    f.add_argument("-o", "--output", help="write JSON here instead of stdout")
    f.set_defaults(fn=cmd_facts)

    k = sub.add_parser(
        "kill-decide",
        help="12-clip kill-test verdict from a manifest (kill_test.decide)",
        description="Print the kill-test verdict for a manifest JSON -- the "
                    "same decide(owner, human, machine, model) call "
                    "scripts/kill_test.py makes. MANIFEST is a JSON object "
                    "with owner/human/machine/model sections where "
                    "human/machine each carry clean.fact_recall and "
                    "processed.fact_recall (model may be {}); '-' reads stdin. "
                    "Prints {verdict, reasons} as JSON: "
                    "KILL_BROAD_PROTECTION_CLAIM, ADVANCE_TO_LARGER_STUDY or "
                    "INCONCLUSIVE. Exit code is 0 for every verdict, as in "
                    "kill_test.py.")
    k.add_argument("manifest", help="manifest JSON file ('-' for stdin)")
    k.add_argument("-o", "--output", help="write JSON here instead of stdout")
    k.set_defaults(fn=cmd_kill_decide)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
