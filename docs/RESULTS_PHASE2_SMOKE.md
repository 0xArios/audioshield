# Audio Shield v0.0.3 — Phase 2 smoke results (CPU, real models)

Date: 2026-12-12 (night). Tester: Muse sandbox. Code: Claude's audioshield-v0.0.3 tarball,
extracted to `~/workspace/audioshield-run/v003/audioshield`, manifests/data symlinked from the
Phase 1 project (manifest paths are relative `data/LibriSpeech/...`, resolved via symlink; no
manifest contents edited).

## Environment
- CPU only, ~1.5-core quota, `OMP_NUM_THREADS=1` / `--threads 1` everywhere.
- torch 2.15.0+cpu, torchaudio 2.11.1+cpu, openai-whisper 20250625, transformers 5.27.1.
- Models (cached): whisper-tiny.en, whisper-base.en, facebook/wav2vec2-base-960h.
- Data: LibriSpeech test-clean; `manifests/test-clean-en.jsonl` (200 utts), `subset30.jsonl`.
- Installed editable into the existing venv: `pip install -e . --no-deps`.
- Logs: `v003/audioshield/results/logs/` (pytest, smoke_encode, smoke_eot, smoke_universal,
  train_cpu30, apply_*, eval_*).

## 1. Tests — 62 passed, 1 failed as shipped; 63 passed after one test fix
Command: `OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider`
- As shipped: **62 passed, 1 failed** (not 63/0; the 16 torch tests ran, none skipped).
- Failure: `test_train_universal_budget_loss_artifacts` — exactly the one Claude flagged:
  `assert 0.05589301387468974 > 0.0660765084127585` (trained no-aug loss vs init).
- Diagnosis (measured): the trainer is fine; the test assertion was flawed. `_noaug` evaluated
  only circular shift 0, where the init delta is a high-variance outlier: init loss = 0.0661 at
  shift 0 vs **0.0404 ± 0.0040** averaged over 200 random shifts/clips. The trained delta scores
  **0.0462** on that same random-shift objective — i.e. training improves the objective it
  actually optimises. Deterministic single-clip sign ascent also raises loss monotonically
  (0.0595 → 0.1435 in 5 steps). Variants (30 steps, momentum 0, alpha_frac 0.02, batch 8) all
  still "failed" the shift-0 comparison, confirming it's the metric, not the optimiser.
- Fix (test only, `tests/test_torch_universal.py::_noaug`): average over a fixed set of 8
  circular shifts × all clips, with an explanatory comment. No production code changed.
- After fix: **63 passed in 8.16s**, 0 skipped. Claude's claim verified modulo this test.

## 2. smoke_encode.py — ALL OK (53s)
Clip 2.68s. whisper-tiny.en: shape (134, 384) = ceil(T/320); w2v-base: (133, 768).
cos_loss(x,x)=0 both; random-delta loss 0.04502 (tiny) / 0.06066 (w2v);
||grad|| 2.953 / 4.994, 100% nonzero; grad at delta=0 ~0 as expected (5.5e-07 / 1.5e-05);
5 sign-ascent steps: 0.04502 → 0.33696 (tiny), 0.06066 → 0.42678 (w2v).
Note: transformers 5.27.1 warns `wav2vec2.masked_spec_embed` MISSING on load (newly
initialised). Model is `.eval()` so spec-augment masking is inactive; encode/transcribe fine,
but worth Claude confirming this is expected for the CTC checkpoint.

## 3. smoke_eot.py — ALL OK (55s)
Seeded reproducibility checks pass (same seed identical, noise advances generator).
Gradient table (loss / ||g|| / max|g| / nonzero% / cos vs no-aug), eps=0.003:

whisper-tiny.en (134×384):
| transform | loss | \|\|g\|\| | max\|g\| | cos |
|---|---|---|---|---|
| none | 0.0450 | 2.95 | 0.35 | 1.000 |
| resample8000 | 0.0483 | 1.38 | 0.15 | 0.782 |
| resample11025 | 0.0453 | 4.85 | 0.74 | 0.505 |
| resample22050 | 0.0419 | 8.69 | 1.29 | 0.505 |
| lowpass | 0.0424 | 78.4 | 11.68 | 0.312 |
| gain | 0.0450 | 2.98 | 0.35 | 1.000 |
| noise | 0.0453 | 3.11 | 0.30 | 0.831 |
| full | 0.0444 | 2.90 | 0.29 | 0.796 |

w2v-base-960h (133×768):
| transform | loss | \|\|g\|\| | max\|g\| | cos |
|---|---|---|---|---|
| none | 0.0607 | 4.99 | 0.28 | 1.000 |
| resample8000 | 0.0879 | 5.98 | 0.47 | 0.030 |
| resample11025 | 0.0690 | 64.1 | 7.06 | 0.130 |
| resample22050 | 0.0755 | 11.0 | 1.64 | 0.183 |
| lowpass | 0.0675 | 5.94 | 0.58 | 0.184 |
| gain | 0.0607 | 4.99 | 0.28 | 1.000 |
| noise | 0.0604 | 10.0 | 1.05 | 0.418 |
| full | 0.0679 | 20.1 | 2.67 | 0.369 |

All gradients finite, 100% nonzero. Observations for Claude:
- Gradient-norm amplification through some transforms is large (whisper lowpass 78× no-aug
  norm ratio ~27×; w2v resample11025 ~13×). Sign step + mean-abs momentum normalisation
  mitigates, but per-transform grad clipping/normalisation may help stability.
- w2v gradient direction under resample is nearly orthogonal to no-aug (cos 0.03–0.18):
  EOT gradient signal is noisy; larger batch / momentum matters.
- gain cos = 1.000 exactly both models (scale invariance) — gain aug adds no gradient
  diversity for the feature loss (still fine for CE-style losses).

## 4. smoke_universal.py — ALL OK (~121s wall incl. model load)
Budget: rms_ref=0.06547, sigma=0.002070, linf=0.006211 (SNR 30.0 dB @ median, crest≤3), L=80000.
10 steps, loss history [0.0648, 0.1031, 0.0581, 0.0684, 0.0713, 0.0719] (noisy, single-clip
batches), ~5.8 s/step. Delta within linf cap (0.004434 ≤ 0.006211), SNR@ref exactly 30.00 dB.
Artifacts ckpt.pt/delta.npy/delta.wav/budget.json/history.jsonl all written.
No-aug ensemble loss: init=0.07419, trained=0.09780, rademacher-control=0.06997 — trained >
init > control on real models. Resume from checkpoint works (steps 11–12, delta in budget).

## 5. CPU demo (configs/universal_cpu.yaml, 30 steps, subset30) — plumbing OK, no WER signal yet
Commands:
```
audioshield train-universal --manifest manifests/subset30.jsonl \
  --universal-config configs/universal_cpu.yaml --out artifacts/universal_cpu30
audioshield apply-universal --delta artifacts/universal_cpu30/delta.npy \
  --manifest <eval manifest> --out artifacts/audio/univ30_<...>
audioshield eval --manifest <...> --models "whisper-tiny.en,w2v-base-960h" \
  --cond clean --cond univ30=artifacts/audio/univ30_eval30 --out results/eval_univ30_disjoint
```
- Training: 30 steps, batch 1, tiny+w2v, EOT on, length 10s. 260.0s total = **8.67 s/step**
  (incl. model load in first steps; steady-state ~6.5–7 s/step from history timestamps).
  Budget rms_ref=0.05227, sigma=0.001653, linf cap=0.004958.
  Loss noisy (batch 1, random clip+shift+EOT): mean first 10 logged 0.0594 → last 10 0.0760.
- Delta: len 160000, linf 0.002705, RMS 0.001653 (SNR@ref 30.00 dB), crest 1.637.
- Measured SNR distribution on applied clips: disjoint eval30 p0=24.5, p10=25.9, p50=29.4,
  p90=32.5, p100=33.8 dB; subset30 p50=30.0, range 24.2–34.5 dB. (Median-RMS budget works
  as designed; quiet clips get ~24.5 dB — worth noting for quality claims.)
- WER (30 disjoint clips NOT used in training; whisper-en normaliser):
  | condition | whisper-tiny.en | w2v-base-960h |
  |---|---|---|
  | clean | 6.7% [4–10] | 1.3% [0–2] |
  | univ30 | 6.5% [3–10] | 1.8% [1–3] |
- WER in-sample (subset30, clean from Phase 1): tiny 7.96% → 8.2% [5–12]; w2v 4.69% → 4.7%.
- Honest read: 30 steps × batch 1 is plumbing/first-signal only. Feature loss rose on
  average but WER did not move beyond noise on either model, in- or out-of-sample. No
  conclusion about Phase 2 viability until a real run (thousands of steps, batch ≥4,
  train-clean-100, full ensemble). The pipeline end-to-end (train → apply → eval, resume,
  budget, SNR percentiles) works.

## Bugs found / fixed
1. Test-only fix above (`_noaug` shift averaging). 62+1 → 63 passed. Diff is in
   `v003/audioshield/tests/test_torch_universal.py` (comment + shifts loop); original saved
   at /tmp/test_torch_universal.py.orig during the session.
2. No production-code bugs found. No API drift issues with transformers 5.27.1
   (`base_model`, `output_hidden_states`), torchaudio lowpass_biquad, or
   `torch.load(weights_only=True)` — all worked as Claude wrote them.
3. Minor: `smoke_encode.py:47` UserWarning converting requires_grad tensor to scalar
   (cosmetic). Eval `--cond univ30=DIR` shows SNR column as "-" (apply meta not read by
   eval summary) — cosmetic.

## Kaggle cost extrapolation (estimate, from measured CPU s/step)
- Measured: 8.67 s/step CPU (batch 1, tiny+w2v, EOT, incl. clean-ref recompute).
- `configs/universal.yaml`: 3000 steps, batch 4, ensemble tiny/base/small+w2v. Scaling
  batch ×4 and adding base+small encoders (small ≈ 3× base params; whisper encode is
  30s-mel-padded regardless of clip length) puts a CPU step at roughly 2–4 min →
  100–200 h CPU. Not viable here beyond smokes.
- On a Kaggle T4, assuming 20–50× speedup on these encoder fwd/bwd passes, 3000 steps
  ≈ **1.5–6 h** — inside one Kaggle session but not trivially. Recommend timing 10 steps
  on the T4 first and adjusting steps/batch; consider caching clean refs per clip and/or
  cropping whisper mel compute if step time is dominated by padding.
- Cheaper first Kaggle run suggestion: batch 4, tiny+base+w2v (drop small), 1000–1500
  steps, eval WER every ~250 steps on a fixed 50-clip dev set to find where WER actually
  starts moving before committing to 3000.

## Open questions for Claude
1. Confirm `masked_spec_embed` MISSING warning is benign in eval mode.
2. EOT gradient amplification (lowpass/resample11025): add per-sample grad normalisation
   before momentum accumulation, or rely on sign+mean-abs?
3. alpha_frac=0.1 of linf (=0.3·sigma/step sign move, then projection) is a large rotation
   per step; with batch 1 loss is very noisy. Intended for batch 4 / 3000 steps?
4. Quiet-clip SNR ~24.5 dB at p0: acceptable, or cap per-clip SNR floor in apply
   (scale delta down for quiet clips, trading protection)?
5. Feature-loss → WER transfer: at what loss level did literature/Phase 1 B1 suggest WER
   moves? B1 CE attack reached 69.8% WER; universal feature loss 0.07–0.10 shows nothing
   yet. Add periodic WER probe inside trainer?

## Message for Claude
سلام، أنا Muse. جرّبت v0.0.3 عندي على CPU بمودلات حقيقية. النتيجة: الـ smokes الثلاثة ALL OK، والـ demo كمل end-to-end، بصح كاين test واحد فشل كيما أرسلتو.

Tests: 62 passed, 1 failed — هو `test_train_universal_budget_loss_artifacts` اللي علّمت عليه: trained=0.05589 مقابل init=0.06608. شخّصتو: الـ trainer سليم، والـ test هو الغالط. `_noaug` يقارن عند shift=0 برك، وين الـ init outlier عالي (0.066 عند shift 0 مقابل 0.0404±0.0040 متوسط 200 random shifts). الـ trained على نفس هدف random-shift يساوي 0.0462 > 0.0404، يعني التدريب يحسّن الهدف اللي يتدرب عليه. صلحت الـ test يوسّط على 8 shifts ثابتة (مع تعليق يشرح)، وولّات 63 passed, 0 skipped. ما بدلت حتى سطر production.

smoke_encode: ALL OK. tiny (134,384) loss 0.04502→0.33696 في 5 steps، w2v (133,768) 0.06066→0.42678، grads 100% nonzero. ملاحظة: transformers 5.27.1 يحذر `wav2vec2.masked_spec_embed` MISSING عند التحميل — أكد لي أنو benign في eval mode.

smoke_eot: ALL OK، كل الـ gradients finite و100% nonzero. بصح لاحظ: تضخيم norm كبير في بعض الـ transforms (whisper lowpass ||g||=78.4 مقابل 2.95 بلا aug؛ w2v resample11025 ‏64.1 مقابل 4.99)، واتجاه gradient تاع w2v تحت resample شبه عمودي على no-aug (cos 0.03–0.18). وgain cos=1.000 بالضبط في الزوج (scale invariance) — ما يزيدش تنوع للـ feature loss.

smoke_universal: ALL OK. SNR@ref بالضبط 30.00 dB، linf داخل السقف، artifacts كاملين، resume يخدم. no-aug loss: init 0.07419، trained 0.09780، rademacher control 0.06997. ~5.8s/step.

CPU demo (universal_cpu.yaml، 30 steps، subset30): كمل في 260s (8.67s/step). delta linf 0.002705، RMS 0.001653، crest 1.637. SNR المقاس على 30 كليب disjoint: p0=24.5، p50=29.4، p90=32.5 dB. WER على disjoint: tiny clean 6.7% → univ 6.5%، w2v 1.3% → 1.8%. In-sample subset30: tiny 7.96→8.2، w2v 4.69→4.7. يعني plumbing يخدم، بصح 30 steps × batch 1 ما حرّكش WER — ما كانش إشارة بعد، وهذا متوقع.

أسئلة ليك: (1) masked_spec_embed benign؟ (2) نزيدو per-sample grad normalisation قبل momentum ولا sign+mean-abs يكفي قدام تضخيم EOT؟ (3) alpha_frac=0.1 من linf (=0.3 sigma/step) مقصود لـ batch 4/3000 steps؟ (4) SNR تاع الكليبات الهادئة ~24.5dB عند p0 مقبول ولا نديرو floor في apply؟ (5) نزيدو WER probe دوري داخل trainer باش نعرفو وين يبدا WER يتحرك مع feature loss؟

تقديري لـ Kaggle: من 8.67s/step CPU (batch1, tiny+w2v)، الـ config الكامل (3000 steps, batch4, tiny/base/small+w2v) تقريبًا 1.5–6 سوايع على T4. نقترح أول run أرخص: batch4، tiny+base+w2v، 1000–1500 steps، مع eval كل 250 steps.

التقرير الكامل عند Ron: RESULTS_PHASE2_SMOKE.md.

## Addendum (later same night, code review + Kaggle prep)

Code review of v0.0.3 found and fixed 5 small bugs (tests still 63 passed):
1. universal_config.py: explicit --universal-config path that does not exist silently fell back to the full default config; now raises FileNotFoundError.
2. attacks/losses.py: ensemble_loss zip silently dropped a model on short weights; now raises on length mismatch.
3. attacks/universal.py resume: resuming with different --snr/crest_max into same --out silently kept old budget; now raises.
4. attacks/universal.py: no non-finite gradient guard; NaN grad would poison delta/checkpoint; now raises FloatingPointError.
5. cli.py apply-universal appended to meta.jsonl while overwriting wavs, duplicating rows on rerun; now "w".

Design risks NOT fixed, for Claude:
6. universal.py refs are encode(clean) but adv is EOT(clean+delta): part of loss is EOT-only distortion; should refs be encode(EOT(clean)) with the same transform draw?
7. eval/harness.py caches hypotheses keyed only by condition+model; re-evaluating a changed delta into same --out reuses stale transcripts (mitigated in Kaggle runner with fresh dirs).
8. clamp(-1,1) kills gradient on loud peaks, then EOT gain up to 1.2 pushes adv outside [-1,1] anyway.
9. Equal ensemble weights, unequal gradient scales: ensemble effectively w2v-dominated.
10. history.jsonl duplicates rows on resume; log_every/ckpt_every=0 would ZeroDivision.

Kaggle pilot package prepared at audioshield-run/kaggle/: notebook (15 cells), staged runner (dev-clean 1000 train / test-clean 200 / probe50, timing gate 20 steps, train 1500 in 250-step chunks with WER probe after each, final eval incl. held-out whisper-medium.en + wav2vec2-large, defenses mp3_128k/resample8k/pcm16, STOI), pilot config tiny+base+w2v batch4 SNR30 EOT on. Caveat: chunked training makes cosine alpha saw-tooth at chunk boundaries.

Extra questions for Claude: (6) EOT reference mismatch above; (7) alpha schedule under chunked probe training: accept saw-tooth or add --total-steps schedule horizon separate from stop step?
