#!/usr/bin/env bash
# v0.0.8: free (no training, no GPU) SNR sweep on an ALREADY-TRAINED delta. Rescales it to several target
# SNRs (same direction, no-op training) and evaluates all of them + clean in ONE eval call.
# Answers: is a held-out model's resistance to this delta budget-limited (WER moves once you turn it up loud
# enough) or representation/architecture-limited (even a very audible rescale does not move it)?
#
#   scripts/snr_sweep_eval.sh DELTA_NPY MANIFEST MODELS OUT [SNRS]
#     DELTA_NPY  path to a trained delta.npy (its sibling budget.json is required)
#     MANIFEST   eval manifest (held-out from training ideally)
#     MODELS     comma list or @group from configs/default.yaml, e.g. "whisper-tiny.en,@heldout"
#     OUT        output directory (rescaled deltas, protected audio, and the eval results all land under it)
#     SNRS       comma list of target dB, lower = louder/stronger. Default: 25,20,15,10 (10 dB is VERY audible --
#                this sweep is for diagnosis, not a candidate for shipping)
# (v0.0.9) --stoi is now passed to eval: needs `pip install -e ".[quality]"` (pystoi); if missing, eval silently
# omits the stoi field (no crash) -- re-install the quality extra if you want it in summary.csv.
set -euo pipefail
DELTA=${1:?usage: snr_sweep_eval.sh DELTA_NPY MANIFEST MODELS OUT [SNRS]}
MANIFEST=${2:?manifest.jsonl required}
MODELS=${3:?models (comma list or @group) required}
OUT=${4:?output dir required}
SNRS=${5:-"25,20,15,10"}

audioshield rescale-delta --delta "$DELTA" --snrs "$SNRS" --out-dir "$OUT/rescaled"
CONDS=(--cond clean)
IFS=',' read -ra ARR <<< "$SNRS"
for tok in "${ARR[@]}"; do
  AUD="$OUT/audio/snr$tok"
  audioshield apply-universal --delta "$OUT/rescaled/snr$tok/delta.npy" --manifest "$MANIFEST" --out "$AUD"
  CONDS+=(--cond "snr$tok=$AUD")
done
audioshield eval --manifest "$MANIFEST" --models "$MODELS" "${CONDS[@]}" --out "$OUT/eval" --quality --stoi --pesq
echo "---"
echo "Read $OUT/eval/summary.md: does WER on the resistant (held-out) models move at ANY tested SNR?"
echo "  moves by snr20-15 but not snr25-30 -> budget-limited: a louder delta (shipped or trained with a lower --snr) would help."
echo "  stays flat even at snr10            -> representation/architecture-limited: more budget alone won't fix it."
echo "Check $OUT/eval/paired.md for each SNR's OWN p-value (not just the raw WER point) before calling any single"
echo "point a confirmed effect -- a WER delta with no CI/p reported is not yet evidence either way."
echo "summary.csv has an stoi column (if pystoi is installed) alongside snr_db/linf_max -- a rescaled delta is a"
echo "floor on what training-at-that-SNR could do, never a ceiling; treat these numbers as a lower bound, not a prediction."
