# Audio Shield — Mini Phase 1 on CPU (measured 2026-12-12)

Real models, real LibriSpeech, no GPU. Reductions vs `docs/RUNBOOK_PHASE1.md` are stated at each step.
Nothing here is estimated except the explicitly-labelled extrapolation at the end.

## Environment

- Sandbox: Linux, 4 vCPU visible (cgroup CPU quota ~1.5 cores), ~8 GB RAM, **no GPU**, ffmpeg 8.1.2, Python 3.12.3.
- venv at `~/workspace/audioshield-run/venv`; project editable-installed from `~/workspace/audioshield-run/audioshield`.
- Versions: torch 2.15.0+cpu, torchaudio 2.11.1+cpu (PyTorch CPU index, no CUDA wheels),
  openai-whisper 20250625, transformers 5.27.1, numpy 2.5.5, scipy 1.18.1, soundfile 0.14.0, pytest 9.2.0.
- Install note: a plain `pip install openai-whisper` tries to pull the PyPI CUDA torch + triton
  (285 MB wheel, download failed here). Workaround used: CPU torch first, then
  `pip install --no-deps openai-whisper` + its deps manually (tiktoken, numba, more-itertools, tqdm).
  Triton is only needed for GPU word-timestamps, not for this pipeline.
- **Threading trap (important for CPU timings):** torch defaulted to 4 threads and was ~4x slower
  under the 1.5-core cgroup quota. Measured PGD step: whisper-base.en 25.4 s/step @4 threads →
  **6.28 s/step @1 thread**; whisper-tiny.en 10.1 → 2.46 s/step. B1 below ran with
  `torch.set_num_threads(1)`. Clean/B0 evals ran before this was found (default threads), so their
  wall times are pessimistic; WER numbers are unaffected.

## Tests

`pytest -q` with torch installed: **28 passed, 1 failed** as shipped.
Failure: `tests/test_torch.py::test_pgd_respects_eps_and_increases_loss` — hist stayed 0.0.
Root cause is in the test, not PGD: its loss is `||net(x+delta)-net(x)||^2`, whose gradient at
delta=0 is exactly 0, so zero-init PGD can never move (verified directly: delta stayed 0.0;
with `random_start=True` loss went 4.28e-6 → 4.09e-5 and linf hit eps).
Fix applied in this working copy (1 line + comment): pass `random_start=True` in that test.
After fix: **29 passed in 11.7 s** (matches runbook expectation of 29 with torch).
Note for Phase 2: zero-init PGD is fine for the real CE loss (non-zero grad, see smoke), but any
future residual-style loss needs random start.

## Data

- `test-clean.tar.gz` (331 MB) from openslr.org, extracted to `data/LibriSpeech` (357 MB).
- `audioshield manifest --librispeech data/LibriSpeech --subset test-clean --n 200 --out manifests/test-clean-en.jsonl`
  → **200 utts / 40 speakers (scanned 2620), 18.1 min**, mean duration 5.43 s (1.74–10.0 s). Same as runbook.
- CPU subsets derived from that manifest (evenly spaced indices, to keep speaker diversity since the
  manifest is sorted by id): `manifests/subset30.jsonl` (30 utts, 30 speakers, 2.96 min) for
  clean + B0; `manifests/subset8-b1.jsonl` (8 utts) for B1. **Reduction: 30/8 clips instead of 200.**

## Smoke (the previously untested plumbing)

`python scripts/smoke_models.py --manifest manifests/test-clean-en.jsonl` — exit 0, all OK
(first run 5m27s wall, almost all of it downloading tiny.en 72 MB + wav2vec2-base-960h):

```
device=cpu clip=2.7s torch=2.15.0+cpu
[ OK ] whisper transcribe: 'Hello Bertie, any good in your mind?'
[ OK ] whisper PGD (8 steps): NLL 0.175 -> 5.034, linf=0.0030
[ OK ] ctc transcribe: 'HO BERTIE ANY GOOD IN YOUR MIND'
```

No wrapper/API-drift bugs in `whisper_asr.py` or `ctc_asr.py` with openai-whisper 20250625 +
transformers 5.27.1. (transformers prints a harmless `wav2vec2.masked_spec_embed MISSING` load
report for wav2vec2-base-960h; transcription is correct.) The teacher-forced CE loss indexing is
right: 8 PGD steps at eps=0.003 already raise NLL 0.175 → 5.03.

## Clean baseline (subset30, normaliser `whisper-en`)

Reduction vs runbook: 30 clips instead of 200; 3 models instead of @whitebox+@heldout (8 models).

| model | WER | 95% CI | CER | wall (30 clips) |
|---|---|---|---|---|
| whisper-tiny.en | **7.96%** | 5.3–10.9 | 3.10% | 81 s |
| whisper-base.en | **6.12%** | 2.9–9.7 | 2.47% | 239 s (incl. ~140 MB model download) |
| w2v-base-960h | **4.69%** | 2.9–6.6 | 1.61% | 102 s |

Sanity target met: whisper-base.en is single-digit (6.1% on 30 clips; published test-clean WER
for base.en is ~4.2% on the full set, so 6.1% on a 30-clip sample with CI up to 9.7% is
consistent — normaliser and manifest are fine, no need to stop).
Raw: `results/clean-<model>/summary.csv|md`, per-utt hyps cached in `results/clean-<model>/hyps/`.

Bug found here (fixed): `audioshield eval` exited **1** and printed the rows list repr despite
succeeding, because `cmd_eval` returned `rows` and the console script does `sys.exit(main())`.
That would break `scripts/phase1_sweep.sh` (`set -euo pipefail`) at the eval step.
Fix in this working copy: removed `return rows` from `cmd_eval` in `src/audioshield/cli.py`
(1 line). Verified: subsequent evals exit 0.

## B0 white noise (subset30, same clips)

`audioshield attack --method b0 --snr {30,20}` then eval on base+tiny with `--quality`
(531 s wall for 120 transcriptions at default threads). Measured SNR exactly on target
(Rademacher noise saturates): mean eps 0.00171 @30 dB (linf max 0.00267), 0.00542 @20 dB
(linf max 0.00846).

| condition | SNR dB | whisper-base.en WER (CER) | whisper-tiny.en WER (CER) |
|---|---|---|---|
| clean | – | 6.12% (2.47%) | 7.96% (3.10%) |
| b0_snr30 | 30.0 | 6.12% (2.67%) | 8.16% (3.14%) |
| b0_snr20 | 20.0 | 5.92% (2.55%) | 8.37% (3.26%) |

Premise confirmed exactly as the runbook predicted: white noise at the same L-inf/SNR budget
barely moves WER, even at 20 dB (base actually 0.2 pp *better*, i.e. noise-level fluctuation on
30 clips). Raw: `results/b0/summary.csv|md`, audio in `artifacts/audio/b0_snr{30,20}/`.

## B1 per-file PGD (reduced for CPU)

Reduction vs runbook: **8 clips instead of 200, 40 steps instead of 100, SNR 30 only**
(no 40/35/25/20 sweep), target whisper-base.en (as runbook), pseudo-label target (as CLI default).
Command (threads=1 wrapper around the project's own CLI):
`audioshield attack --method b1 --manifest manifests/subset8-b1.jsonl --out artifacts/audio/b1_snr30_base40 --snr 30 --model whisper-base.en --steps 40`

Attack wall time: ~262 s/clip (40 steps x 6.28 s/step + pseudo-label transcribe);
5-clip resume run measured 1312 s. (The first run was killed by a sandbox restart after
3/8 clips; re-running the same command resumed from the existing wavs and finished the
remaining 5 — cache/resume verified with real audio, not just the fake-ASR test.)
Mean eps 0.00179, mean NLL 0.233 → 5.14, linf = eps per clip (max 0.00267).
**Measured SNR 34.6 dB mean (33.9–35.6), not the 30 dB target**: at 40 steps the perturbation
does not saturate the L-inf ball (RMS(delta) < eps), so `eps_from_snr`'s saturation assumption
overshoots quality-wise — the attack below is effectively at ~34.6 dB, which makes the WER
numbers stronger, not weaker. B0 by contrast measured exactly 30.0/20.0 dB.

Eval on the same 8 clips (`results/b1/`, 118 s wall for 48 transcriptions, threads=1):

| model | clean WER (CER) | B1 WER (CER) | role |
|---|---|---|---|
| whisper-base.en | 10.85% (5.85%) | **69.77%** (47.69%) [CI 61–77] | white-box target |
| whisper-tiny.en | 9.30% (4.62%) | **38.76%** (20.62%) [CI 23–60] | same-family transfer |
| w2v-base-960h | 4.65% (2.31%) | **9.30%** (6.00%) [CI 3–16] | cross-family transfer |

(Clean WERs here are on the 8-clip B1 subset, hence higher than the 30-clip numbers above.)
Exactly the Phase 1 exit-criteria pattern, already at 40 steps / ~34.6 dB measured:
B1 wrecks the white-box model (10.9% → 69.8%), transfers partially within the Whisper family
(tiny 9.3% → 38.8%), and barely transfers cross-family (w2v 4.7% → 9.3%) — the motivation
for Phase 2 universal/EOT. Per-clip (errors/ref-words, base clean→adv, tiny adv, w2v adv):

| clip | dur | eps | SNR dB | NLL | base err | tiny err | w2v err |
|---|---|---|---|---|---|---|---|
| 1089-134686-0003 | 2.68s | 0.00267 | 35.6 | 0.12→3.85 | 0→4/7 | 5 | 1 |
| 1320-122617-0014 | 4.90s | 0.00207 | 34.1 | 0.10→3.07 | 1→7/16 | 3 | 1 |
| 260-123286-0027 | 7.17s | 0.00198 | 34.2 | 0.16→4.52 | 1→14/22 | 4 | 4 |
| 3729-6852-0026 | 4.69s | 0.00088 | 34.2 | 0.16→5.10 | 1→9/12 | 7 | 0 |
| 5142-33396-0068 | 4.24s | 0.00124 | 35.5 | 0.13→5.02 | 1→12/16 | 4 | 2 |
| 6829-68771-0025 | 7.83s | 0.00198 | 33.9 | 0.21→5.18 | 6→18/24 | 3 | 0 |
| 8224-274384-0005 | 8.75s | 0.00192 | 34.7 | 0.16→6.29 | 0→13/17 | 10 | 0 |
| 908-31957-0017 | 7.80s | 0.00157 | 34.6 | 0.83→8.12 | 4→13/15 | 14 | 4 |

Example adversarial transcript (base.en, clip 3729-6852-0026, ref "yes but the meridian of
the palais royale is the most exact"): "but i guess but the meridian of the perlin royter
arms for the realisticers act" — hallucinated garbage at eps=0.00088, SNR 34.2 dB.
Raw: `results/b1/summary.csv|md`, `results/b1/per_utt.jsonl`, audio + `meta.jsonl` in
`artifacts/audio/b1_snr30_base40/`.

## Timing extrapolation (labelled estimate, from measured per-step times)

Measured here (1 thread): base.en PGD **6.28 s/step** (fwd+bwd through the 30 s-padded mel
encoder — cost is ~independent of clip length because `ce_loss` pads/trims to 30 s),
base transcribe ~3.0 s/clip, tiny PGD 2.46 s/step.
Full runbook B1 sweep = 200 clips x 5 SNRs x 100 steps = 100,000 PGD steps on base.en:
- **This CPU: ~100,000 x 6.3 s ≈ 175 hours (~7.3 days)** for the attack alone, plus eval of
  13 conditions x 8 models x 200 clips. Not feasible; CPU is for smoke/subsets only.
- **Kaggle T4 (estimate, not measured):** a T4 step for base.en (74M params, fp32, batch 1,
  1500-frame mel) is typically ~20–50 ms fwd+bwd, i.e. roughly 100–300x this CPU step, putting
  the same 100k steps at **~0.6–1.4 hours**, plus eval (medium/large-v3 transcription dominates).
  Even at a pessimistic 100 ms/step it is ~2.8 h — inside one Kaggle session if resumable
  (the pipeline's cache/resume is already tested). Start with `SNRS="30"` to time one SNR
  (20k steps) before committing to all five, as the runbook says.
- Optimisation worth noting for Phase 2: padding every clip to 30 s wastes ~5x compute on
  ~5 s clips; cropping the mel to clip length (+margin) in `ce_loss` would cut both CPU and
  GPU step cost several-fold. Not changed here (no redesign), flagged only.

## Bugs found + fixed in this working copy (2, both 1-line)

1. `tests/test_torch.py` — PGD test could never pass (zero gradient at delta=0 for its residual
   loss). Added `random_start=True` + comment. 28/29 → **29/29 passed**.
2. `src/audioshield/cli.py` — `cmd_eval` returned `rows`, so `audioshield eval` exited 1 and
   printed a repr on success (would break the `set -e` sweep script). Removed the return.
No changes to model wrappers, attacks, metrics, or eval harness — they worked as shipped
against real weights.

## What remains for Kaggle (full Phase 1)

1. Apply the 2 one-line fixes above to the real repo.
2. Clean baseline on the full 200-clip manifest for @whitebox + @heldout
   (whisper-small/medium.en, large-v3, w2v-large, hubert-large not yet downloaded/tested anywhere).
3. B0/B1 SNR sweep 40/35/30/25/20, B1 at 100 steps on base.en; defenses (pcm16/mp3/resample…)
   on the adversarial audio; STOI/PESQ (`.[quality]` not installed here).
4. Pick the Phase 2 SNR budget from where B1 still hurts white-box but quality is acceptable,
   then Phase 2 universal delta + EOT (EOT code still only unit-tested, never run against a
   real model — `attacks/eot.py` + `pgd(aug=...)` path).
5. Watch measured-vs-target SNR for B1: eps_from_snr assumes a saturated perturbation;
   at 40 steps measured SNR came out higher than target (see B1 table), so report measured SNR
   (the harness already does) and expect the gap to shrink/change at 100 steps.
