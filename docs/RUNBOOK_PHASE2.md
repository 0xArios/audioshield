# Runbook — Phase 2 (universal delta)

Design details: [`PHASE2_NOTES.md`](PHASE2_NOTES.md). Numbers marked *estimate* are NOT measured.

## A. CPU verification (Muse / laptop, whisper-tiny.en + wav2vec2-base)
Run in this order; each step must pass before the next. Report the first failure with the full traceback.
```bash
pip install -e ".[dev,torch]"
pytest -q                                   # expect 63 passed (47 numpy + 16 torch), 0 skipped
python scripts/smoke_encode.py   --manifest manifests/test-clean-en.jsonl --threads 1   # step 2: shapes + grad
python scripts/smoke_eot.py      --manifest manifests/test-clean-en.jsonl --threads 1   # step 1: per-transform grad
python scripts/smoke_universal.py --manifest manifests/test-clean-en.jsonl --threads 1  # step 4: trainer, ~2-4 min
```
Optional end-to-end demo (30 steps; tiny effect expected, this is plumbing + a first signal):
```bash
audioshield train-universal --universal-config configs/universal_cpu.yaml \
    --manifest manifests/subset30.jsonl --out artifacts/universal/cpu_demo
audioshield apply-universal --delta artifacts/universal/cpu_demo/delta.npy \
    --manifest manifests/subset30.jsonl --out artifacts/audio/u_cpu          # prints SNR percentiles
audioshield eval --manifest manifests/subset30.jsonl --models whisper-tiny.en,w2v-base-960h \
    --cond clean --cond u_cpu=artifacts/audio/u_cpu --out results/u_cpu --quality
```

## A2. v0.0.4 checks (CPU)
```bash
OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider      # expect 77 passed (52 numpy + 25 torch)
# stop-at keeps the schedule: run 10 of 30, then resume with the SAME --steps
audioshield train-universal --universal-config configs/universal_cpu.yaml --manifest manifests/subset30.jsonl \
    --out artifacts/universal/stop_demo --steps 30 --stop-at 10
audioshield train-universal --universal-config configs/universal_cpu.yaml --manifest manifests/subset30.jsonl \
    --out artifacts/universal/stop_demo --steps 30
# history.jsonl: steps strictly increasing to 30, alpha continuous across step 10/11, loss_models has 2 entries
```

## A3. v0.0.6 checks (CPU)
```bash
OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider        # expect 96 passed (68 numpy + 28 torch), 0 skipped
# 1. transfer probe on the existing pilot delta (CPU: ~10 clips, tiny+w2v-base + w2v-large if cached)
python scripts/transfer_probe.py --delta artifacts/universal_cpu30/delta.npy --manifest manifests/subset30.jsonl \
    --models whisper-tiny.en,w2v-base-960h --n 10 --shifts 2 --threads 1 --out results/probe_cpu.json
# 2. warm start + rms-scale (CPU config, 10 steps): history must show rms_scale=True in the [budget] line
audioshield train-universal --universal-config configs/universal_cpu.yaml --manifest manifests/subset30.jsonl \
    --out artifacts/universal/warm_demo --steps 10 --rms-scale on --init-delta artifacts/universal_cpu30/delta.npy
audioshield apply-universal --delta artifacts/universal/warm_demo/delta.npy --manifest manifests/subset30.jsonl \
    --out artifacts/audio/warm_demo            # auto-reads budget.json: SNR p0..p100 should be ~equal (constant SNR)
# 3. paired WER: re-analyse an old results dir (needs per_utt.jsonl), no re-evaluation
audioshield paired --results results/<old_run> --baseline clean
```

## A4. v0.0.7 checks (CPU)
```bash
OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider        # expect 111 passed (75 numpy + 36 torch), 0 skipped
# pseudo-label caching + CE term, numpy-only sanity (no torch): run the suite above; for the real thing:
audioshield train-universal --universal-config configs/universal_cpu.yaml --manifest manifests/subset30.jsonl \
    --out artifacts/universal/ce_demo --steps 10 --ce-models whisper-tiny.en
# -> look for a "pseudo-labels[whisper-tiny.en]: N/N" line, a artifacts/universal/ce_demo/pseudo_whisper-tiny.en.jsonl
#    file, and history.jsonl rows with a non-empty "loss_ce": {"whisper-tiny.en": ...}
```

## A5. v0.0.8 checks (CPU, fully numpy -- no torch, no GPU, no models needed)
```bash
OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider        # expect 119 passed (83 numpy + 36 torch), 0 skipped
# end-to-end rescale -> apply (no training): sanity-check on any delta.npy you already have, e.g. from a pilot run
audioshield rescale-delta --delta artifacts/universal/u30/delta.npy --snrs 25,20,15,10 --out-dir artifacts/rescaled_demo
audioshield apply-universal --delta artifacts/rescaled_demo/snr15/delta.npy --manifest manifests/subset30.jsonl \
    --out artifacts/audio/rescale_demo_snr15   # snr_distribution.json's p50 should read ~15
```

## B. Kaggle / Colab — real training (full ensemble incl. small.en)
```bash
pip install -q -e ".[dev,torch,quality]" && pytest -q && make smoke
# train data: train-clean-100 (6.3 GB). For a first pilot use dev-clean (337 MB; speaker-disjoint from test-clean):
bash scripts/get_librispeech.sh dev-clean data       # (v0.0.6) creates data/ itself; the old wget|tar one-liner failed without it
bash scripts/get_librispeech.sh test-clean data
audioshield manifest --librispeech data/LibriSpeech --subset dev-clean --n 1000 --out manifests/train-en.jsonl
```
1. **Time it first** (20 steps) and extrapolate before committing:
   `audioshield train-universal --manifest manifests/train-en.jsonl --out artifacts/universal/timing --steps 20 --n-train 200`
   Step cost = per clip: 4 reference forwards + 4 forward/backward passes (3 Whisper encoders always at 30 s
   + w2v), x `batch_size` 4. *Estimate (unmeasured): ~1-3 s/step on a T4, i.e. 3000 steps ~ 1-2.5 h.*
2. **Train** (resumable; re-run the same command after a disconnect, keep `--steps` unchanged; for WER probes every 250 steps call with `--stop-at 250`, `--stop-at 500`, ... and the SAME `--steps`):
   `audioshield train-universal --manifest manifests/train-en.jsonl --out artifacts/universal/u30 --snr 30`
   Watch `history.jsonl`: loss should trend up; `snr_vs_ref` should sit at ~30 dB (the projection lands on the sphere).
3. **Apply** to the held-out test set: 
   `audioshield apply-universal --delta artifacts/universal/u30/delta.npy --manifest manifests/test-clean-en.jsonl --out artifacts/audio/u30`
4. **Evaluate** white-box vs held-out, plain and under defenses (compare with the Phase 1 clean/B0/B1 rows):
   ```bash
   audioshield eval --manifest manifests/test-clean-en.jsonl --models "@whitebox,@heldout" \
     --cond clean --cond u30=artifacts/audio/u30 --cond u30=artifacts/audio/u30@mp3_128k \
     --cond u30=artifacts/audio/u30@resample8k --cond u30=artifacts/audio/u30@pcm16 \
     --out results/u30 --quality --stoi
   ```
5. **Decide**: Phase 2 exit = WER >= 40% on >= 2 held-out models (see plan). Report the measured SNR
   distribution (`artifacts/audio/u30/snr_distribution.json`), not just the target. Then sweep `--snr 35/25/20`
   and `crest_max` (edit `configs/universal.yaml`) as ablations; each run needs its own `--out`.

## C. v0.0.6 workflow on Colab (after the pilot)
1. **Transfer probe first (~5 min, no training)** on the pilot's `delta.npy`:
   `python scripts/transfer_probe.py --delta artifacts/universal/u30/delta.npy --manifest manifests/test-clean-en.jsonl --n 40 --shifts 2 --out results/probe_pilot.json`
   (add `whisper-large-v3` to `--models` only if VRAM/time allow). Read `verdict(noise/spec)` per model — see the end of the script output.
2. **Continue the pilot** instead of restarting: `--init-delta artifacts/universal/u30/delta.npy` into a NEW `--out` (any config change:
   more models, `--rms-scale on`, other SNR), or plain resume of the same `--out` with a larger `--steps`.
3. **Constant per-clip SNR**: `rms_scale: true` is now on in `universal.yaml` / `universal_pilot.yaml`; `apply-universal` reads it from
   `budget.json` (`--rms-scale on|off|auto`). Pilot-vs-new comparisons are confounded by this switch: use `--rms-scale off` to ablate it.
4. **Paired WER** is written by every `eval` (`paired.md` / `paired.csv`, baseline `clean`, change with `--baseline`).
## D. v0.0.7: settling the alpha_frac / rms_scale regression FIRST (cheap, ~30 min)
Before spending GPU hours on the CE idea, isolate whether `rms_scale` also contributed to the v0.0.6 regression
(alpha_frac alone is the prime suspect and is already fixed in `universal_pilot.yaml`; see PHASE2_NOTES.md).
Two short, single-variable runs, 750 steps each (matches a probe point the first pilot already has: tiny 6.3,
base 3.9, w2v-base 4.0 WER at step 750, alpha 0.2, rms_scale off) — no code changes, flags only:
```bash
audioshield train-universal --universal-config configs/universal_pilot.yaml --manifest manifests/train-en.jsonl \
    --out artifacts/universal/abl_rms_on  --steps 750 --alpha-frac 0.2 --rms-scale on
audioshield train-universal --universal-config configs/universal_pilot.yaml --manifest manifests/train-en.jsonl \
    --out artifacts/universal/abl_rms_off --steps 750 --alpha-frac 0.2 --rms-scale off
# apply + eval both at test-clean (use --rms-scale off on the FIRST delta's apply too, or results aren't comparable
# unless you also pass --rms-ref from its budget.json; simplest: apply each with the SAME rms-scale it trained with)
```
If `abl_rms_on` WER is close to `abl_rms_off`, rms_scale was not the problem (alpha_frac was) and the v0.0.7 default
(`rms_scale: true`) stands. If `abl_rms_on` is clearly weaker, keep `rms_scale` for the FINAL delta's quality but
consider training with it off and only turning it on for the last few hundred steps (untested idea, not built).

## E. v0.0.7: decoder-level (CE) loss — the main new capability
Hypothesis (see PHASE2_NOTES.md): attacking a white-box Whisper DECODER, not just its encoder features, produces
a delta that generalises across the Whisper family better than the pure feature loss did (which left
whisper-medium.en's WER completely unmoved despite a strongly disturbed representation).
```bash
# cheapest first test: add the CE term for the white-box Whisper models already in the pilot ensemble
audioshield train-universal --universal-config configs/universal_pilot.yaml --manifest manifests/train-en.jsonl \
    --out artifacts/universal/ce_v1 --ce-models whisper-tiny.en,whisper-base.en --stop-at 250
# -> check artifacts/universal/ce_v1/pseudo_whisper-{tiny,base}.en.jsonl were created (one-time, ~n_train
#    transcriptions EACH -- this is the extra one-off cost; cheap on a T4, could be slow on CPU)
# -> history.jsonl: loss_ce.{whisper-tiny.en,whisper-base.en} should be > 0 and roughly stable in scale vs loss_models
audioshield train-universal --universal-config configs/universal_pilot.yaml --manifest manifests/train-en.jsonl \
    --out artifacts/universal/ce_v1 --ce-models whisper-tiny.en,whisper-base.en --stop-at 500   # continue, probe WER
```
Cost (estimate, NOT measured): the CE term reuses the already-loaded model but runs its decoder forward in
addition to `encode()` -- roughly a modest fraction more than feature-loss-only per added ce_model, plus the
one-time pseudo-label pass (n_train transcriptions per ce_model, done once, cached). Time it on 20-50 steps
before committing to the full 1500-3000.
If small.en is added to the ensemble too (`models: [..., whisper-small.en]` in the YAML — no code change needed),
it can ALSO be added to `ce_models` for the same reason: closer in size to medium.en.

## F. v0.0.8: the free SNR-rescale sweep (do this BEFORE any more GPU training)
Run against the v0.0.7 CE delta (or any trained delta) and a held-out manifest. No training, no GPU, just
rescale + inference:
```bash
bash scripts/snr_sweep_eval.sh artifacts/universal/ce_v1/delta.npy manifests/test-clean-en.jsonl \
    "whisper-medium.en,wav2vec2-large-960h-lv60-self" results/snr_sweep "25,20,15,10"
cat results/snr_sweep/eval/summary.md
cat results/snr_sweep/eval/paired.md       # per-model, per-SNR delta vs clean, paired CI
```
Read it as (see PHASE2_NOTES.md for the reasoning):
- medium.en's WER moves clearly by snr20 or snr15 -> **budget-limited**: the direction (feature+CE) was fine,
  30 dB was just too quiet for this model. Next: ship a lower SNR, or keep 30 dB but accept weaker protection
  against large models specifically.
- medium.en stays flat even at snr10 (very audible) -> **capacity/architecture-limited**: no amount of budget
  along THIS direction will move it. Next: train directly against a representative of that size class
  (add medium.en itself to `models`, which means promoting whisper-large-v3 to be the real held-out check --
  a deliberate pivot, not a code change, Ron's call), or explicitly scope the product to smaller ASR systems.
Only AFTER this sweep's answer is known does it make sense to decide between raising `ce_weight`, widening the
ensemble (small.en costs nothing to add to `models`/`ce_models`, no release needed), or the capacity-pivot above.

## G. v0.0.9: training round at the new SNR (decided from RESULTS_SNR_SWEEP.md)
The sweep showed 25 dB inert, 20 dB the breakeven, 15/10 dB clearly audible. `universal_pilot.yaml` now ships
`snr_db: 20.0` and `ce_models: [whisper-tiny.en, whisper-base.en]` as its committed defaults (baked in so the
next round can't forget them the way `alpha_frac` was forgotten between the pilot and the v0.0.6 run) --
**nothing else changed** this round, for a clean single-variable read:
```bash
audioshield train-universal --universal-config configs/universal_pilot.yaml --manifest manifests/train-en.jsonl \
    --out artifacts/universal/ce_snr20 --stop-at 250   # time it, same as every prior round
audioshield train-universal --universal-config configs/universal_pilot.yaml --manifest manifests/train-en.jsonl \
    --out artifacts/universal/ce_snr20                 # continue to the full 1500 (or whatever --steps the config says)
audioshield apply-universal --delta artifacts/universal/ce_snr20/delta.npy --manifest manifests/test-clean-en.jsonl \
    --out artifacts/audio/ce_snr20
audioshield eval --manifest manifests/test-clean-en.jsonl --models "@whitebox,@heldout" \
    --cond clean --cond ce_snr20=artifacts/audio/ce_snr20 --out results/ce_snr20 --quality --stoi
cat results/ce_snr20/paired.md    # the per-model p-value this round's headline number needs
```
Then, for free (no training, reuses the result above), map the curve around 20 dB precisely:
```bash
bash scripts/snr_sweep_eval.sh artifacts/universal/ce_snr20/delta.npy manifests/test-clean-en.jsonl \
    "whisper-medium.en,wav2vec2-large-960h-lv60-self" results/ce_snr20_resweep "24,22,20,18,16"
```
Planned, SEPARATE follow-ups once this round's result is in (each isolates one variable from this round):
- CE-on vs CE-off at the SAME snr_db=20 (`--ce-models ""` vs the config default) -- the controlled comparison
  we have never actually had for CE's own marginal effect.
- Add `whisper-small.en` to `models:` (and optionally `ce_models:`) -- a YAML edit, no code, independent of SNR.

## H. v0.0.10: audibility gate (do this BEFORE any more training)
RESULTS_V009_COLAB.md: white-box models are now at >100% WER (destroyed) at snr_db=20, and audibility has
never once been measured in this project. Before choosing between more ensemble complexity or more budget,
spend one zero-GPU session checking whether 20 dB (or anything near it) is even still a candidate worth
pursuing. Uses audio that already exists on disk/Drive from the v0.0.9 run and its free re-sweep.

```bash
# 1. automated proxies (free; needs `pip install -e ".[quality]"` for pesq/pystoi -- no-ops if missing)
audioshield eval --manifest manifests/test-clean-en.jsonl --models whisper-tiny.en \
    --cond clean --cond u20=artifacts/audio/ce_snr20 --out results/quality_check --quality --stoi --pesq
cat results/quality_check/summary.md   # STOI / PESQ columns now present

# 2. blinded listening set across the budget range you actually care about (clean counts as "0 protection")
audioshield listening-set --manifest manifests/test-clean-en.jsonl --reference data/LibriSpeech/test-clean \
    --cond snr24=artifacts/rescaled_demo/snr24 --cond snr20=artifacts/audio/ce_snr20 \
    --cond snr18=artifacts/rescaled_demo/snr18 --cond snr16=artifacts/rescaled_demo/snr16 \
    --n 12 --out results/listening_check
# -> listen via results/listening_check/pairs/*.wav, fill in listening_sheet.md, DO NOT open key.json yet
# -> write your answers as JSON: [{"token_a":"...","token_b":"...","could_tell_apart":true,"worse_token":"..."}]
audioshield listening-score --out results/listening_check --answers my_answers.json
```
Read it as: at what SNR does `told_apart_rate` jump from "mostly can't tell" to "obviously different," and does
`correctly_flagged_rate` confirm the protected clip is the one that sounds worse (not just different -- e.g. a
louder resample artifact could be told apart without being judged WORSE)? That SNR, not a WER target, is the
real ceiling on how aggressive training can get. Only then decide between ensemble widening, more budget, or
accepting the current Whisper-family-specific limitation as a documented gap.
