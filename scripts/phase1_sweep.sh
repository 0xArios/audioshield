#!/usr/bin/env bash
# Phase 1: baselines B0 (white noise) and B1 (per-file PGD on whisper-base.en) over an SNR sweep,
# then WER on white-box + held-out models. Resumable: re-run after a disconnect.
set -euo pipefail
MANIFEST=${1:-manifests/test-clean-en.jsonl}
OUT=${2:-results/phase1}
SNRS=${SNRS:-"40 35 30 25 20"}
A=artifacts/audio
CONDS=(--cond clean --cond clean@pcm16 --cond clean@mp3_128k)
for snr in $SNRS; do
  audioshield attack --method b0 --manifest "$MANIFEST" --out $A/b0_snr$snr --snr "$snr"
  audioshield attack --method b1 --manifest "$MANIFEST" --out $A/b1_snr$snr --snr "$snr" --model whisper-base.en
  CONDS+=(--cond "b0_snr$snr=$A/b0_snr$snr" --cond "b1_snr$snr=$A/b1_snr$snr")
done
audioshield eval --manifest "$MANIFEST" --models "@whitebox,@heldout" "${CONDS[@]}" --out "$OUT" --quality
