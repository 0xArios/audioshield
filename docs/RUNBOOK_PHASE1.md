# Runbook — Phase 1 on Kaggle / Colab (GPU T4)

## 0. Setup (one cell each)
```bash
!git clone <your-repo> audioshield && cd audioshield   # or upload the tarball and `tar xzf`
!pip install -q -e ".[dev,torch,quality]"
!apt-get -qq install -y ffmpeg                           # Kaggle usually has it already
!pytest -q                                               # expect 27 passed + torch tests now run (29 total)
```

## 1. Data (LibriSpeech test-clean, ~346 MB)
```bash
!bash scripts/get_librispeech.sh test-clean data      # creates data/, resumable, idempotent
!audioshield manifest --librispeech data/LibriSpeech --subset test-clean --n 200 --out manifests/test-clean-en.jsonl
```
On Kaggle you can instead attach a LibriSpeech dataset and point `--librispeech` at its `LibriSpeech/` folder.

## 2. Smoke test — do this BEFORE the sweep
```bash
!python scripts/smoke_models.py --manifest manifests/test-clean-en.jsonl
```
Expected: every line `[ OK ]`; whisper PGD shows NLL increasing and linf <= 0.003.
If something fails here, fix it first (likely suspects: openai-whisper API drift, transformers version).

## 3. Clean baseline (this is the number everything else is compared to)
```bash
!audioshield eval --manifest manifests/test-clean-en.jsonl --models "@whitebox,@heldout" --cond clean --out results/clean
```
Sanity: whisper-base.en WER on test-clean should be low (single digits %) with the Whisper normaliser.
If it is not, the normaliser or the manifest is wrong; stop and check before attacking.

## 4. Sweep
```bash
!bash scripts/phase1_sweep.sh manifests/test-clean-en.jsonl results/phase1
```
Resumable: after a disconnect, run the same command again (existing wavs and cached transcripts are skipped).
Rough cost: B1 = 100 steps/clip x 200 clips x 5 SNRs on whisper-base.en; start with `SNRS="30"` to time it.

## 5. What to look at (Phase 1 exit criteria)
- `results/phase1/summary.md`: WER per condition x model with 95% CI, plus measured SNR.
- B0 (white noise) should barely move WER even at 20 dB. That confirms the premise.
- B1 should wreck whisper-base.en but transfer poorly to held-out models. That motivates Phase 2.
- Pick the SNR where B1 still hurts the white-box models but quality is acceptable; that becomes the Phase 2 budget.
