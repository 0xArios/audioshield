# Phase 2 — design notes (v0.0.10)

## What is implemented
| Piece | File | Notes |
|---|---|---|
| EOT, per-transform + seeded | `attacks/eot.py` | `t_resample/t_lowpass/t_gain/t_noise`, `apply(name, x)` (fixed params), `__call__` (random mix). Noise uses a per-device `torch.Generator` seeded from `seed` (was unseeded `randn_like`). |
| `encode()` | `models/whisper_asr.py`, `models/ctc_asr.py` | see below |
| Feature loss | `attacks/losses.py` | `cos_loss` = mean over frames of `1 - cos`; `ensemble_loss` = weighted sum over models |
| Budget + projection | `budget.py` | exact Euclidean projection onto (L2/SNR ball ∩ L-inf box); numpy/torch duck-typed |
| Universal trainer | `attacks/universal.py`, `universal_config.py`, `configs/universal*.yaml` | MI-FGSM, random circular shift, tile/crop, EOT, checkpoint/resume |
| CLI | `cli.py` | `train-universal`, `apply-universal` (numpy only) |

## Whisper `encode()` — 30 s mel and positional embedding
The Whisper encoder only accepts a full 30 s mel (3000 frames -> 1500 encoder frames): it checks the input
shape against its `(1500, d)` positional embedding, so a shorter mel cannot be fed. We therefore
`pad_or_trim` the waveform to 30 s, run the whole encoder, and **slice** the output to the frames that
cover real audio: `n_valid = min(1500, ceil(T / 320))` (mel hop 160 -> 100 fps, conv stride 2 -> 50 fps =
320 samples/frame). Reasons for slicing: padding frames are near-constant and would dilute the cosine loss
(and reward the attack for nothing). Consequences: (1) cost is ~independent of clip length (always 30 s);
(2) the encoder is non-causal, so valid frames still "see" the padding through attention — this is
how the model actually runs at inference, so we keep it; (3) a mel-cropping speed-up would need a patched
encoder that slices the positional embedding — deliberately not done.

wav2vec2/HuBERT: `model.base_model(x).last_hidden_state` (or `hidden_states[k]` via `layer=`),
~1 frame / 320 samples (CNN receptive field 400, hop 320), waveform layer-normalised exactly as at inference.

## Hybrid projection (why exact, not "alternate")
Budget at the **median** train-clip RMS: `sigma = rms_ref * 10^(-SNR/20)`, `||delta||_2 <= sigma*sqrt(L)`,
`||delta||_inf <= crest_max * sigma`. Alternating "scale to the L2 ball, then clip to the box" is always
feasible (both operations only shrink magnitudes) but when clipping bites it leaves L2 budget unused, so the
SNR lands *above* target. We use the exact projection `z = clip(t*d, ±c)` with `t` found by bisection so
that `||z||_2 = R` — SNR lands on target. If `crest_max < 1` the box alone caps the norm below `R` (reported,
no error). Per-clip SNR varies with clip RMS (`20 log10(rms_x / sigma)`): `apply-universal` writes
`snr_distribution.json` (p0/p10/p50/p90/p100) instead of a single number.

## v0.0.4 decisions (answers to the CPU smoke review)
- **masked_spec_embed MISSING** (transformers 5.x, wav2vec2-base-960h): benign. It is only used for SpecAugment time
  masking (training mode / explicit `mask_time_indices`); in `.eval()` it is never read. Evidence: clean WER (1.3-4.7 %).
- **Reference must share the EOT draw**: with `ref = enc(x)` and `adv = enc(T(x+delta))`, part of the loss is distortion
  T causes with or without delta (visible in the smoke table: loss 0.061 -> 0.088 for w2v under resample8000), and
  the gradient rewards amplifying T's own distortion. `ref_mode: transformed` uses `enc(T(x))` with the same draw, so
  the loss measures delta only. `clean` kept for ablation.
- **Gradient scale**: per-(sample, model) L1 normalisation before accumulation (not just after): a lowpass draw with
  ||g|| 27x larger, or w2v vs Whisper scale differences, no longer decide the update direction. `weights` now act as
  vote weights. `gain` has cos = 1.000 for a feature loss (cos is scale-invariant): harmless, adds no diversity.
- **alpha_frac = 0.1** means a sign step of 0.1*linf = 0.3*sigma per element, i.e. ~0.3 of the L2 radius before
  projection: deliberately aggressive for exploration with batch >= 4 and cosine decay to 0.01*linf. With batch 1
  it is noise. First ablation if the pilot loss is flat/noisy: 0.05.
- **Quiet-clip SNR** (p0 ~ 24.5 dB at a 30 dB median budget): by design. `apply-universal --min-snr` is an opt-in floor
  that shrinks delta on quiet clips (less protection there). Default stays report-only; the principled fix is the
  per-frame masking threshold (Phase 3).
- **WER probe stays outside the trainer**; use `--stop-at` + your probe (schedule horizon = `--steps`).
- Not changed on purpose: `clamp(-1, 1)` is applied to the *delivered* signal (what we actually ship); EOT gain > 1
  afterwards is the attacker's float-domain processing, not a delivery constraint.

## v0.0.6 additions
- **Constant per-clip SNR (`rms_scale`)**: `delta_eff = delta * rms(x)/rms_ref` in training and in `apply-universal`
  (and `transfer_probe`). The projection still works on the *unit* delta at `rms_ref` (median train RMS). Quiet clips now get
  a proportionally smaller delta (less protection, same relative loudness); the SNR spread collapses to ~0 (clipping aside).
  Silent clips (rms < 1e-4) are dropped from training in this mode. `rms_scale` is part of the checkpoint budget; resuming
  with a different value is refused. `--min-snr` still works on top. `budget.json` carries `rms_scale`; older files default to false.
- **Warm start (`--init-delta delta.npy`)**: fresh runs only; the delta is projected into THIS run's budget (so SNR/crest/rms_ref
  may differ) and its length must equal `length_s * 16000`. Momentum and the step counter start from zero (full cosine schedule):
  use a smaller `--alpha-frac` when polishing an already good delta. Ignored (with a warning) when resuming a checkpoint.
- **Transfer probe** (`scripts/transfer_probe.py`, logic in `diagnostics.py`): `mean(1 - cos(enc(x+p), enc(x)))` for the trained
  delta vs three controls with EXACTLY the delta's RMS: `rademacher` (flat), `permuted` (same samples shuffled in time:
  amplitude histogram preserved, structure destroyed), `spec_matched` (random-phase copy: magnitude spectrum preserved).
  Two verdicts: vs the stronger noise control (is it more than noise?) and vs `spec_matched` (does it need phase/temporal
  structure, or is spectral shape enough?). Thresholds (1.5x / 1.15x with paired-bootstrap CI > 0) are heuristics.
  Representation-level only: a "strong" verdict with unchanged WER means the decoder absorbs the disturbance.
- **Paired WER** (`metrics/paired.py`): per-utterance difference vs the baseline condition of the same model, paired bootstrap
  CI, two-sided bootstrap p, share of utterances worse/better, share with WER >= 50 % (catastrophic/hallucinated), insertion rate
  base -> test. `eval` writes `paired.csv/.md`; `audioshield paired --results DIR` recomputes from `per_utt.jsonl`.
- **Data stage**: `scripts/get_librispeech.sh <subset> [dest]` creates the destination, resumes, is idempotent and verifies the
  result; `manifest` now fails loudly when the subset directory is missing or empty (was: a silent 0-utterance manifest).

## v0.0.7: decoder-level (CE) loss, and a clip_ids/rms_scale bug found while testing it
Evidence from RESULTS_V006_COLAB.md: at the representation level, whisper-medium.en's encoder embeddings ARE
strongly disturbed by the universal delta (ratio ~2x energy-matched noise, paired CI excludes 0 -> `verdict: strong`
from `transfer_probe.py`) — yet its WER barely moves. Per the probe's own reading: the DECODER absorbs the
disturbance. A purely encoder-level feature loss cannot fix this; the fix has to touch what the decoder does
with a disturbed encoding, which argues for a decoder-level loss term during training.
- **`ce_models` / `ce_weight`**: any model in `cfg.models` with a `.ce_loss(wav, text)` method (the Whisper
  wrappers already had this from Phase 1's B1 attack) can be added to `ce_models`; its teacher-forced NLL of a
  cached pseudo-label (the model's own clean-audio transcript, generated once, never regenerated under an EOT
  draw — matching why `ref_mode` separately fixes the encoder reference) is MAXIMISED alongside the feature
  loss, as one more gradient term, L1-normalised the same way (`normalize_grads`). `ce_weight` is that term's
  vote weight, same scale as a `weights` entry. This does NOT fix medium.en's transfer directly (medium.en is
  held-out, no gradient access) — the hypothesis is that attacking a white-box Whisper decoder (tiny.en/base.en,
  or small.en once added) produces a delta that fools decoding in a way a purely-encoder attack does not, and
  that this generalises across the Whisper family's shared decoder architecture/vocabulary better than cosine
  distance on encoder features alone. **Untested on real models** — this is a hypothesis this release makes
  cheap to try, not a proven fix.
- **Pseudo-label caching** (`pseudo_labels.py`): numpy/duck-typed (`model.transcribe(np.ndarray) -> str`), so
  it is unit-tested without torch. One file per ce_model (`pseudo_<safe_name>.jsonl`) next to the checkpoint;
  resumable, and reused unchanged across `--stop-at` chunks and resumes (labels depend only on clean audio).
  An empty (whitespace-only) transcript for a clip means that model's CE term is skipped for that clip every
  time it's drawn (logged once as a warning), never crashes the run.
- **Known inefficiency, not fixed**: `ce_loss()` recomputes the Whisper encoder forward independently of
  `encode()` (used for the feature term) — a CE-enabled model currently does TWO encoder forward passes per
  batch element. Left as a future optimisation (merge via a shared mel/encoder cache per (model, adv) pair)
  rather than complicating this release.
- **Resume validation**: `ce_models` must match the checkpoint's exactly (raises otherwise) — the pseudo-label
  cache and the loss composition both depend on it.
- **Bug found while testing this (fixed)**: when `rms_scale` drops near-silent clips, an explicitly-supplied
  `clip_ids` list was not filtered in lockstep, so ids could misalign with clips (or raise a confusing
  length-mismatch error) whenever `rms_scale: true` (the current default) met even one near-silent training
  clip. Fixed: `clip_ids` is now filtered alongside `clips`/`clip_rms` in the same step.

## v0.0.7: the alpha_frac / rms_scale regression (RESULTS_V006_COLAB.md)
Two Colab runs are fully confounded: the original pilot (v0.0.5, 1500 steps) used alpha_frac=0.2 (an explicit
CLI override, not the shipped config default of 0.1) and rms_scale effectively off (the flag didn't exist
yet); the v0.0.6 run (3000 steps) used the committed config as-is: alpha_frac=0.1, rms_scale=true (the new
v0.0.6 default). Despite 2x the steps, final WER was WEAKER on every white-box model. We can state one fact
with confidence (it's how projected sign-gradient ascent behaves) and one open question:
- **alpha_frac controls how fast the delta reaches the boundary of the feasible region, not the final budget**
  (the exact projection always lands on the same L2/SNR sphere regardless of step size). A smaller alpha_frac
  needs more steps to traverse the same ball and to refine direction along its boundary; 0.1 at 3000 steps can
  still be earlier in that process than 0.2 was at 1500. This makes alpha_frac the prime suspect, and it is
  why `universal_pilot.yaml` now ships `alpha_frac: 0.2` again (restoring the empirically-good value) —
  **not yet a controlled finding**, just an informed default.
- **rms_scale's effect on CONVERGENCE SPEED (not just final audibility) is genuinely unresolved** and the
  reasoning cuts both ways: on the half of training clips quieter than the median, rms_scale delivers a
  SMALLER absolute perturbation per gradient step than before (so, per clip, a weaker/more-linear local
  signal — in principle either slower to move the loss OR a cleaner, less-saturated gradient direction).
  `normalize_grads` already removes the most obvious confound (gradient MAGNITUDE differences between
  clips/terms), which argues against a large effect, but we have no controlled measurement. Before spending
  more GPU hours on ce_models, we recommend a SHORT, single-variable ablation using flags that already exist
  (no new code): `--rms-scale off` vs the default, both at `--alpha-frac 0.2`, for ~750 steps each (enough to
  see a clear WER signal in the original pilot's own probes) — see RUNBOOK_PHASE2.md §D.

## v0.0.8: CE hypothesis result, and the free SNR-rescale diagnostic
RESULTS_V007_COLAB.md: CE on {tiny.en, base.en} did NOT fix Whisper-family transfer. whisper-medium.en stayed
at 3.3->3.1 (zero movement) despite transfer_probe showing its embeddings STRONGLY disturbed (ratio ~2.5x
noise) -- the same pattern as the pure feature-loss v0.0.6 run, just slightly stronger. White-box numbers were
also not better than the v0.0.5 pilot. Two readings:
- The CE hypothesis (decoder-level loss generalises across the Whisper family better than encoder cosine
  distance) is **not supported** at this ce_weight/model pair. We cannot yet tell whether CE is wrong in
  principle or just underpowered here (too few/too small ce_models, ce_weight too low, or genuinely
  competing with the feature loss early in training -- the probe was FLATTER through step 2000 than the
  pure-feature v0.0.6 run's own probe trajectory at the same steps, consistent with the two loss types
  pulling in different directions early on).
- Every held-out model's resistance tracks roughly with its own CAPACITY (tiny most affected -> base less ->
  w2v-base less -> medium barely moved -> w2v-large partially affected), which looks like the delta is running
  into a genuine robustness-scales-with-capacity effect, not (only) a loss-function mismatch. If that is the
  real mechanism, no loss function confined to attacking SMALL white-box models will transfer well to a much
  larger one without either (a) enough perturbation ENERGY to exceed its margin, or (b) training directly
  against a representative of that size class.
- **Before spending more GPU time on ce_weight, more ce_models, or a bigger ensemble**, v0.0.8 adds a
  near-FREE diagnostic that distinguishes these: `rescale_delta_np` / `audioshield rescale-delta` takes an
  ALREADY-TRAINED delta and rescales it (same direction, no training, no GPU) to a sweep of target SNRs; a new
  `apply-universal`+`eval` pass (inference only) checks whether medium.en's WER moves at ANY tested budget.
  If even a very audible rescale (e.g. 10-15 dB) leaves medium.en flat, that is strong evidence for (a
  genuine capacity/robustness effect, not a budget shortfall) -- supporting the "train directly on a
  representative of that size, promote large-v3 to the held-out check" pivot over more ce-loss tuning.
  If a moderate rescale (20-25 dB) DOES move it, the pure feature/CE loss direction was fine all along and
  the shipped budget (30 dB) was simply too quiet for this model -- worth knowing regardless of what the
  final shipped SNR ends up being.
- `rescale_delta_np` is exact uniform scaling (direction-preserving, crest-factor-preserving) when the new
  crest cap is left at its default; `project_hybrid` is only invoked as a safety net for an explicit, TIGHTER
  crest override, and even then it can only shrink (never grow) a delta, which is why plain multiplication,
  not `project_hybrid` alone, is what makes requesting a LOUDER budget (lower snr_db) possible at all.
- **Zero-cost options not built because they need no code**: adding `whisper-small.en` to `models` (feature
  loss) and/or `ce_models` is a one-line YAML edit on v0.0.7 as-is. Raising `ce_weight` needs a fresh GPU run
  (not free, since it changes training dynamics, not just evaluation) -- deprioritised behind the free SNR
  sweep above until there is a specific signal to justify the GPU time.

## v0.0.9: the SNR sweep answered the question -- it is (at least partly) budget-limited
RESULTS_SNR_SWEEP.md (free rescale of the v0.0.7 CE delta, no training): medium.en WER clean -> snr25 -> snr20
-> snr15 -> snr10 = 3.3 -> 3.6 (n.s., p=0.488) -> 6.1 -> 14.8 -> 46.4. Reading, against the v0.0.8 thresholds:
- 25 dB: still inert (not significantly different from clean). The original 30 dB CE run was definitely too
  quiet, and so, it turns out, was 25.
- 20 dB: the breakeven zone -- some movement, but the sweep did not report a p-value for this specific point;
  treat "3.3->6.1" as suggestive, not confirmed, until a real training run's own paired.md says otherwise.
- 15 dB and 10 dB: clearly move WER, but are explicitly "very audible" per the data itself -- diagnostic upper
  bound, not shipping candidates.
This is evidence for budget-limited (not purely capacity-limited) resistance, at least in the 20-25 dB range --
it does NOT rule out that capacity also plays a role (w2v-large, not a small model, still moved substantially
at every tested SNR, so "bigger = immune" was never a clean story anyway).
- **Decision: train the next round at snr_db=20** (now the `universal_pilot.yaml` default), not 25 (already
  shown inert) or 15 (shown clearly audible, and training at an SNR we may reject on quality grounds alone
  wastes the GPU hours regardless of whether it transfers). A rescaled delta is a FLOOR on what training
  AT that budget from scratch could do (the optimiser gets to use the full budget throughout training and
  under EOT, not just scale up a direction found for a tighter one), so 20 dB trained fresh should do at
  least as well as the sweep's number, plausibly better.
- **ce_models/ce_weight/ensemble are UNCHANGED this round, on purpose**: only `snr_db` moves, so the result is
  a clean, single-variable read on "does lowering the budget fix transfer," uncontaminated by also touching
  the loss composition. Two separate, still-open follow-ups, each independently free of this one: (a) CE-on
  vs CE-off at this SAME new SNR -- we have never had an unconfounded measurement of CE's own marginal
  effect, since every CE run so far also changed alpha_frac and/or SNR at the same time; (b) adding
  whisper-small.en to `models`/`ce_models` (a YAML edit, zero code).
- **Free compounding trick**: after training at 20 dB, run `rescale-delta` AGAIN on the FRESH result to sweep
  neighbouring budgets (e.g. 24,22,20,18,16) for free -- this maps the curve around the real breakeven using
  an actually-trained-at-low-budget direction, instead of extrapolating from the 30 dB one, at zero extra GPU
  cost. See RUNBOOK_PHASE2.md §G.
- **Quality was not measured in the SNR sweep** (`--quality` only, no `--stoi`) -- exactly the range (15-20 dB)
  where it matters most. Fixed: `scripts/snr_sweep_eval.sh` now always passes `--stoi` too (no-ops safely if
  `pystoi` is not installed). Still no listening test; treat STOI as a rough proxy, not a substitute for ears.

## v0.0.10: SNR20 results demand an audibility gate before any more training
RESULTS_V009_COLAB.md (real training at snr_db=20, everything else unchanged from the v0.0.7 CE run):
- **White-box models are DESTROYED, not just "broken": tiny 138.1% WER, base 84.1%, w2v-base 65.3%.** WER over
  100% means insertions alone exceed the reference length -- this is garbage/hallucinated output, likely
  including Whisper's known repetition-loop failure mode under heavy out-of-distribution input (worth a quick
  spot-check of a few `per_utt.jsonl` hypotheses before writing this up as "the attack works": a model stuck
  repeating one token is a different failure mode from genuinely confused transcription, even though both
  count the same way in the WER formula).
- **w2v-large (held-out, different architecture) moved to 53.8% WER -- it CLEARS the Phase 2 exit bar
  (WER >= 40%) for the first time in this project.** medium.en (held-out, same family as the white-box
  Whisper models) only reached 7.2%, far short. Bar is 1-of-2 held-out models, not yet 2-of-2.
- **The free re-sweep's two curves have genuinely different SHAPES, not just different starting points**:
  medium.en is nearly flat even down to 16 dB (3.9 -> 19.0 over a 8 dB range that DESTROYS every white-box
  model), while w2v-large is steep (25.5 -> 101.2 over the SAME range). This is stronger evidence than before
  that medium.en's resistance is not purely a budget shortfall within any remotely reasonable range -- it
  looks like a real property of that checkpoint/family, not (only) "needed more energy."
- **Audibility was not measured at all this round**, and the white-box numbers above make this urgent rather
  than a nice-to-have: a delta that pushes small Whisper models past 100% WER is, on priors, doing a LOT to
  the waveform. Continuing to chase medium.en with more ensemble complexity (option: add small.en/medium.en)
  or more budget (option: train at 18 dB) BEFORE knowing whether 20 dB is already past the point a human
  would call "noticeably degraded" risks spending more GPU time on a budget range that may get rejected on
  audibility grounds regardless of its WER numbers. v0.0.10 therefore prioritises an audibility GATE, not
  another training round:
  - `quality_stats` / `eval --pesq` now also computes PESQ (ITU-T P.862), alongside the existing STOI --
    PESQ tracks perceived quality/annoyance (closer to MOS) where STOI tracks intelligibility; the two can
    disagree, and "still intelligible" was never the actual concern here.
  - `audioshield listening-set` / `listening-score` (`listening_set.py`): exports a BLINDED clean-vs-protected
    pair set (random tokens, shuffled reference side, key kept separate) for an informal self-administered
    listening check -- no formal panel needed, just removes the obvious bias of knowing which file is which.
  - **Do this using audio that ALREADY EXISTS** (this round's `u20` output, and the re-sweep's rescaled
    variants at 24/22/20/18/16 dB) -- zero additional GPU/training cost. See RUNBOOK_PHASE2.md §H.
- Only once the audibility gate's result is in does it make sense to choose between: widening the ensemble
  (small.en and/or medium.en itself -- the latter is a strategic pivot, not a code change, since it means
  giving up medium.en as a true held-out check and promoting large-v3 instead), training at a different SNR,
  or accepting the current family-specific limitation and documenting it as a known gap.

## Traps already hit
- `1 - cos` has **zero gradient when adv == ref**. Never start from `delta = 0` without augmentation;
  `init_delta` is a random start inside the budget.
- Resume must use the same total `steps` (cosine alpha schedule = f(step/steps)); `rms_ref` is restored from
  the checkpoint, not recomputed.
- Threading on cgroup-limited CPUs: set `threads: 1`.

## Not done (on purpose)
Codec (MP3/AAC) straight-through in EOT, psychoacoustic masking (Phase 3), generator network (Phase 4),
per-clip hybrid constraint for B1 (`pgd` still uses a plain L-inf clip), clean-embedding cache.
