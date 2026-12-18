# Audio Shield

Adversarial perturbations that keep audio clear for humans but break ASR models (Whisper, wav2vec2, HuBERT).
English first (v0.1); Arabic reuses the same pipeline in v0.2. Full plan: [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

## Status

| Phase | What | State |
|---|---|---|
| 0 | repo, data manifests, eval harness (WER/CER/CI, defenses, caching), tests | done, tested |
| 1 | baselines B0 (white noise), B1 (per-file PGD on Whisper) + SNR sweep | mini run on CPU done (see `docs/RESULTS_MINI_PHASE1.md`); full sweep on GPU pending |
| 2 | universal delta (ensemble + EOT + hybrid SNR/L-inf projection) | v0.0.10: SNR20 training (see `docs/RESULTS_V009_COLAB.md`) destroyed white-box models (>100% WER) and cleared the Phase 2 bar on wav2vec2-large, but medium.en stayed resistant and audibility was never measured -- adds a listening-set/PESQ audibility gate (`docs/RUNBOOK_PHASE2.md` §H) to run BEFORE any further training (see `docs/RESULTS_PHASE2_SMOKE.md`); no WER signal yet (30 steps); real run pending, see `docs/RUNBOOK_PHASE2.md` |

**Verified in CI-less sandbox (no GPU, no model hosts):** metrics, text normalisation, I/O, defenses
(incl. MP3/Opus/AAC via ffmpeg), manifests, B0, and the whole `manifest -> attack -> eval` CLI with a
fake ASR (27 tests).
**Executed on real weights (CPU mini run):** `whisper_asr.py`, `ctc_asr.py`, `pgd.py`, `b1.py`.
**Phase 2 code not yet run against real models:** `attacks/eot.py` (per-transform gradients), `encode()`, `attacks/universal.py`. Verify with `scripts/smoke_{encode,eot,universal}.py`. Notes: `docs/PHASE2_NOTES.md`.

## Quickstart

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

- **Budget is SNR-driven.** `--snr 30` derives a per-clip L-inf eps (`rms(x) * 10^(-snr/20)`); sign-gradient
  attacks saturate the ball, so measured SNR ~ target (reported in `summary.md`). A fixed eps like 0.006
  on typical speech is only ~20 dB SNR.
- **Float32 WAV everywhere.** No hidden int16 quantisation; `pcm16` is evaluated as an explicit defense.
- **Fair B0.** Random +-eps (Rademacher) has the same RMS as saturated PGD, so B0 vs B1 is energy-matched.
- **B1 target** defaults to the model's own clean transcript (`--target pseudo`), not the reference.
- **Hallucination metric** = `ins_rate` (inserted words / reference words); Whisper emits wrong text, not silence.
- **Resumable.** Transcripts are cached per (condition, model) in `results/<run>/hyps/`.
- **Held-out is reported in two groups**: same-family (Whisper medium/large) and cross-family (wav2vec2-large, HuBERT-large).
