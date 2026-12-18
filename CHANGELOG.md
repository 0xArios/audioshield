# Changelog

## 0.0.10
New
- `listening_set.py` + `audioshield listening-set`/`listening-score`: exports a BLINDED clean-vs-protected
  audio pair set (random tokens, shuffled reference side, answer key kept separate) for an informal,
  self-administered audibility check -- no formal listening panel needed. Scores told-apart rate and whether
  the listener correctly identifies the protected clip (not just a difference) as the worse-sounding one, per
  condition.
- PESQ (ITU-T P.862) wired into `quality_stats`/`eval --pesq`, alongside the existing STOI -- PESQ tracks
  perceived quality/annoyance (closer to MOS) where STOI tracks intelligibility; summary.md now shows both
  when available. `scripts/snr_sweep_eval.sh` passes `--pesq` too now.
Context (no code -- why this release exists)
- RESULTS_V009_COLAB.md: real training at snr_db=20 pushed white-box models past 100% WER (destroyed) and
  moved wav2vec2-large to 53.8% (clearing the Phase 2 bar for the first time), while medium.en reached only
  7.2% with a flat free-rescale curve even at 16 dB -- stronger evidence its resistance is a property of that
  checkpoint, not (only) a budget shortfall. Audibility has never been measured in this project; given how
  destructive 20 dB already is to small models, that gap is now a decision-blocking gap, not a nice-to-have --
  see docs/PHASE2_NOTES.md and RUNBOOK_PHASE2.md §H for the recommended audibility-gate workflow, using audio
  that already exists (zero additional GPU time).

## 0.0.9
Config (decision, from RESULTS_SNR_SWEEP.md -- no new capability, just adopting what the free v0.0.8 sweep found)
- `configs/universal_pilot.yaml`: `snr_db` 30.0 -> 20.0 (25 dB was still statistically indistinguishable from
  clean for whisper-medium.en; 15/10 dB clearly moved WER but are explicitly very audible). `ce_models` baked
  in as `[whisper-tiny.en, whisper-base.en]` (previously `[]` with a comment suggesting this as something to
  try -- now adopted). `alpha_frac`/`rms_scale`/`ce_weight`/ensemble all left UNCHANGED on purpose, so the next
  training round is a clean, single-variable test of the SNR change alone.
Fixes
- `scripts/snr_sweep_eval.sh`: now also passes `--stoi` to its `eval` call (the SNR sweep that informed the
  decision above was run with `--quality` only, so the 15-20 dB range -- exactly where the budget/audibility
  tradeoff lives -- had no quality number at all; no-ops safely if `pystoi` isn't installed).
Docs
- RUNBOOK_PHASE2.md §G: exact commands for the snr_db=20 training round, the free re-sweep of neighbouring
  budgets on its result, and the two separate follow-up experiments (CE on/off ablation, small.en in the
  ensemble) this round deliberately does not touch.

## 0.0.8
New
- `rescale_delta_np` (`budget.py`) + `audioshield rescale-delta`: rescale an ALREADY-TRAINED delta.npy to new
  target SNR(s), direction preserved, no training/GPU required (pure uniform scaling; project_hybrid used only
  as a safety net when an explicit, tighter crest cap is also requested, and only ever shrinks). Writes
  `<out-dir>/snr<TOK>/{delta.npy,budget.json,delta.wav}` per target.
- `scripts/snr_sweep_eval.sh`: rescales a delta to a sweep of SNRs and evaluates all of them + clean in one
  `eval` call. Diagnostic for RESULTS_V007_COLAB.md's open question: is a held-out model's resistance
  budget-limited (WER moves once loud enough) or capacity/architecture-limited (stays flat even very loud)?
Context (no code -- decision/analysis only; see docs/PHASE2_NOTES.md and RUNBOOK_PHASE2.md §F)
- CE hypothesis (v0.0.7) did not fix Whisper-family transfer: medium.en stayed at zero WER movement despite a
  strongly disturbed representation. Recommended next step is the free SNR-rescale sweep above BEFORE any
  further GPU-costing change (higher ce_weight, bigger ensemble, or training directly on a size-representative
  model) -- it tells us which of those is actually worth the GPU time.

## 0.0.7
New
- Decoder-level (CE) loss for the universal trainer: `UniversalConfig.ce_models` (subset of `models` with a
  `.ce_loss(wav, text)` method -- Whisper wrappers only) and `ce_weight`. Each ce_model's teacher-forced NLL of
  a CACHED pseudo-label (its own clean-audio transcript, generated once, `pseudo_labels.py`) is maximised
  alongside the encoder feature loss, as an extra L1-normalised gradient term. `--ce-models`/`--ce-weight` CLI
  flags; `train_universal(clip_ids=...)` (CLI passes manifest ids) needed to key the pseudo-label cache.
  Motivation: RESULTS_V006_COLAB.md showed whisper-medium.en's embeddings ARE strongly disturbed by the pure
  feature-loss delta (transfer_probe verdict: strong) yet its WER does not move -- the decoder absorbs it.
  UNTESTED on real models in this release; see docs/PHASE2_NOTES.md and RUNBOOK_PHASE2.md §E.
- `pseudo_labels.py`: numpy/duck-typed caching helper, unit-tested without torch.
Fixes
- Regression found in review while adding clip_ids: `rms_scale`'s near-silent-clip filtering did not filter an
  explicitly-supplied `clip_ids` list in lockstep (ids could misalign with clips, or a confusing length-mismatch
  error could fire) whenever `rms_scale: true` (the v0.0.6+ default) met a near-silent training clip.
Config / defaults
- `configs/universal_pilot.yaml`: `alpha_frac` back to 0.2 (the v0.0.5 pilot's own override; 0.1, the v0.0.6
  default, combined with 2x the steps, gave WEAKER final WER -- see docs/PHASE2_NOTES.md for the reasoning and
  what's still an open, confounded question about `rms_scale`'s own effect).
- `ce_models: []` / `ce_weight: 1.0` added to all three universal configs (off by default; zero behaviour
  change unless set).
Docs
- RUNBOOK_PHASE2.md: §D (cheap alpha_frac/rms_scale ablation, no new code) and §E (CE-loss workflow).

## 0.0.6
New
- `scripts/transfer_probe.py` + `diagnostics.py`: representation-level transfer diagnostic with energy-matched controls
  (rademacher / permuted / spec_matched) and two heuristic verdicts. Encoder forwards only, ~5 min on a T4.
- `train-universal --init-delta delta.npy`: warm start (fresh runs; projected into the new budget; ignored on resume).
- `rms_scale` (config / `--rms-scale on|off`): delta scaled by rms(x)/rms_ref per clip => constant per-clip SNR. On in
  `universal.yaml` and `universal_pilot.yaml`; `apply-universal --rms-scale auto|on|off [--rms-ref]` reads `budget.json`.
  Resume with a different `rms_scale` is refused; silent clips are dropped in this mode.
- Paired WER: `metrics/paired.py`; `eval` writes `paired.csv/.md` (`--baseline`, default `clean`); `audioshield paired --results DIR`.
  `per_utt.jsonl` rows now carry `n_ref`.
Fixes
- Data stage: `scripts/get_librispeech.sh` creates the destination dir (the Colab `tar -C data/` failure); runbooks use it.
  `manifest` raises/exits when the subset dir is missing or no utterances are found.
Internals
- `budget.py`: `Budget.rms_scale`, `effective_delta_np`, `apply_delta_np` (shared by apply-universal and the probe).
- Config note: pilot-vs-v0.0.6 runs differ in `rms_scale`; use `--rms-scale off` for a like-for-like comparison.

## 0.0.5
- `test_train_universal_budget_loss_artifacts`: compares trained vs init on the expected no-aug loss over 32 evenly
  spaced circular shifts (was 8) and trains 24 steps (was 8); the assertion message prints both values.
  v0.0.4 already averaged over 8 shifts; if the old shift-0 comparison is still running somewhere, that is a stale copy.
- `universal.py`: no more requires_grad->float UserWarning (`float(lk.detach())`).
- `train-universal`: `--total-steps` accepted as an alias of `--steps` (schedule horizon).

## 0.0.4 (Phase 2 review round)
Behaviour changes
- **EOT reference = same draw** (`ref_mode: transformed`, default): `EOT.draw()` returns ONE reusable realisation
  (`EOTDraw`, affine); reference embeddings are `enc(T(x))`, adversarial input is `T(x + delta)` with the same T.
  Old behaviour available as `ref_mode: clean`.
- **Per-(sample, model) L1-normalised gradients** (`normalize_grads: true`) before accumulation; history rows now
  carry `loss_models` (per-model loss).
- **`--stop-at N`** (`train_universal(stop_at=)`): stop+checkpoint after N total steps; `--steps` stays the cosine
  schedule horizon, so chunked runs with WER probes in between have no saw-tooth.
- **Eval cache is fingerprinted** (sha1 of the audio file + defense + seed); changed audio => transcripts recomputed.
  Legacy cache lines (no fingerprint) are trusted only for original manifest audio.
- `apply-universal --min-snr DB`: optional SNR floor (scales delta down on quiet clips; `scale` in meta.jsonl).
Fixes
- `UniversalConfig.from_yaml`: explicit missing path raises `FileNotFoundError` (was: silent fallback to defaults).
- Config validation: `steps/batch_size/log_every/ckpt_every/n_train >= 1`, `ref_mode`, `weights` length.
- `ensemble_loss`: raises on models/weights/refs length mismatch (was: zip silently dropped models).
- Resume: raises if `snr_db`/`crest_max` differ from the checkpoint's budget; warns if `steps` differs;
  stale `history.jsonl` rows (> checkpoint step) are dropped; fresh start truncates history.
- Non-finite loss/gradient raises `FloatingPointError` (names the model and step) instead of poisoning delta.
- `apply-universal` rewrites `meta.jsonl` (was: appended, duplicating rows on rerun).
- Test `_noaug`: average over 8 fixed circular shifts (single shift-0 comparison was a flawed metric).
- `smoke_encode.py`: no more requires_grad->float warning.
New: `configs/universal_pilot.yaml`, `runlog.py`.

## 0.0.3
Phase 2: EOT per-transform + seeded, `encode()`, feature loss, hybrid projection, universal trainer, smoke scripts.
