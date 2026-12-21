# Audio Shield

Can audio stay clear to humans and break automatic transcription? Short answer: partly.

Audio Shield adds a perturbation constrained by a psychoacoustic masking budget — energy hidden
where the ear can't hear it — optimised per clip against small ASR models. It works against
Whisper tiny/base. It does nothing to large models: Gemini transcribed a protected clip
perfectly, word for word. That limit is measured, not guessed, and the failures are documented
alongside the successes in `docs/results/`.

English first; Arabic is planned on the same pipeline. Full plan: [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

## Protect a clip (the working route)

```bash
pip install -e ".[dev,torch]"
python scripts/audioshield_cli.py protect input.wav -o protected.wav --margin 0.25 --device auto
python scripts/protect_cli.py input.wav -o protected.wav --margin 0.25   # compatible wrapper, same subcommand
```

- `--margin` is the fraction of the masking threshold the perturbation may use:
  `0.5` (-6 dB) is strongest, `0.25` (-12 dB) is the measured working point,
  `0.125` (-18 dB) only breaks tiny.
- Optimisation is per clip (80 PGD steps, ensemble Whisper tiny.en + base.en, maximising
  transcription loss under `|delta(f,t)| <= margin * masking_threshold(f,t)`).
  If `--text` is omitted, the clip is transcribed with base.en first.
- No normalization: the input amplitude scale is preserved (no peak/loudness gain,
  no int16 quantization); output is float32 WAV. `protect_clip` works on mono
  16 kHz internally, so channels are mixed to mono and audio is resampled to
  16 kHz when needed (neither rescales amplitude) — output is always mono
  16 kHz with exactly the converted input's frame count. Long audio is chunked
  (`--chunk-seconds 30 --overlap-seconds 1`, cross-faded, exact-length stitch).
  `--device auto` picks CUDA when available else CPU; explicit `--device cuda`
  without CUDA is an error. After writing, final-file metrics (duration, peak,
  RMS, clipping, delta/SNR vs the original) are re-read from the output file
  and printed as JSON.

Transcribe locally and suggest redaction spans from the word timestamps
(suggest uses `scripts/redact.py`'s detection and span format):

```bash
python scripts/audioshield_cli.py transcribe input.wav --model base.en --device auto -o transcript.json
python scripts/audioshield_cli.py suggest transcript.json --term SECRET   # or --terms terms.txt
python scripts/audioshield_cli.py transcribe input.wav --suggest --term SECRET  # one-step equivalent
python scripts/audioshield_cli.py measure clean.wav protected.wav          # final-file metrics for two files
python scripts/audioshield_cli.py redact review transcript.json            # reviewed interval redaction
python scripts/audioshield_cli.py redact apply in.wav spans.json -o out.wav
python scripts/audioshield_cli.py facts transcript.json --fact name=term   # key-fact recall
python scripts/audioshield_cli.py kill-decide results.json                 # 12-clip kill-test decision
```
- On the reference clip at margin 0.25: delta RMS -12.8 dB relative to signal,
  CE 0.07 -> 7.2 (tiny) and 0.06 -> 6.2 (base), both transcripts destroyed,
  and a random perturbation under the same constraint leaves the transcript clean —
  the effect comes from the optimisation, not the budget.

## Pivot (2026-12-21)

Reviewed interval redaction is the working privacy mechanism: Gemini transcribed a
protected clip perfectly, but could not recover a redacted middle section. The CLI
above is the functional tool (protect/transcribe/suggest/measure/redact/facts/
kill-decide; full suite 174/174). Adversarial masking stays an experiment against
small/mid ASR only — not confidentiality, not large-model resistance.

## Honest scope

- **Protects against:** small/mid ASR (Whisper tiny/base measured; wav2vec2 family in Phase 2).
- **Does not protect against:** large models. Whisper medium.en stayed resistant at every
  inaudible budget, and Gemini read a protected clip perfectly.
- **Audibility binds.** Every budget strong enough to move large models was clearly audible
  in listening tests. The masking constraint is what makes the small-model result usable.
- A mask-conditioned generator (one network producing the perturbation for any clip) was
  trained three times and did not generalise to held-out clips; per-clip optimisation is the
  product. Reviving the generator would need distillation from per-clip solutions.

## How we got here

| Phase | What | State |
|---|---|---|
| 0 | repo, data manifests, eval harness (WER/CER/CI, defenses, caching), tests | done, tested |
| 1 | baselines: white noise (no effect even at 20 dB), per-file PGD | done — PGD breaks its target, transfers weakly |
| 2 | universal delta (one fixed perturbation, ensemble + EOT) | SNR20 destroyed small models (>100% WER) and wav2vec2-large, medium.en resistant, and clearly audible — fixed additive delta has no worthwhile tradeoff |
| 3 | psychoacoustic masking budget, per-clip PGD | **working route** (above); random control clean at every margin |

Reports for every run, including the dead ends (post-hoc gating, frequency-band surgery,
feature/vocoder resynthesis, the generator): `docs/results/`.

## Research CLI

```bash
pip install -e ".[dev]"              # core + tests (CPU, no torch)
pytest -q
pip install -e ".[dev,torch,quality]"  # on Kaggle/Colab
python scripts/smoke_models.py --manifest manifests/test-clean-en.jsonl
```

```bash
audioshield manifest --librispeech data/LibriSpeech --subset test-clean --n 200 --out manifests/test-clean-en.jsonl
audioshield attack --method b1 --manifest manifests/test-clean-en.jsonl --snr 30 --out artifacts/audio/b1_snr30
audioshield train-universal --manifest manifests/train-en.jsonl --out artifacts/universal/u30 --snr 30   # Phase 2
audioshield apply-universal --delta artifacts/universal/u30/delta.npy --manifest manifests/test-clean-en.jsonl --out artifacts/audio/u30
audioshield eval --manifest manifests/test-clean-en.jsonl --models "@whitebox,@heldout" \
    --cond clean --cond b1_snr30=artifacts/audio/b1_snr30 --cond b1_snr30=artifacts/audio/b1_snr30@mp3_128k \
    --out results/demo --quality
```

Condition syntax: `NAME[=AUDIO_DIR][@DEFENSE]`. Defenses chain with `+`:
`pcm16`, `resample8k`, `lowpass4k`, `noise40`, `mp3_128k`, `opus_24k`, `aac_64k`.

## Design notes

- **Masking budget, not flat SNR.** A flat L2/L-inf ball ignores how hearing works; the
  Phase 3 constraint is per frequency/time, from Bark bands with a spreading function.
- **Float32 WAV everywhere.** No hidden int16 quantisation; `pcm16` is evaluated as an explicit defense.
- **Random controls.** Every claimed effect is checked against a random perturbation under
  the same constraint; if the control does the same thing, the route is dead.
- **Hallucination metric** = `ins_rate` (inserted words / reference words); Whisper emits wrong text, not silence.
- **Held-out is reported in two groups**: same-family (Whisper medium/large) and cross-family (wav2vec2-large, HuBERT-large).
