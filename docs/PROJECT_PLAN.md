# Audio Shield — خطة العمل

> **Working title:** Audio Shield
> **الفكرة:** نضيفو لـ audio تشويش (adversarial perturbation) ما يحسّش بيه الإنسان، لكن يخلّي مودلات ASR تخطأ أو تهلوس.
> **Status:** v1.1 · **Owner:** Ron · **Last update:** 2026-12-12
> **Progress:** Phase 0 done (code + tests) · Phase 1 code ready, not yet run on real models

---

## 1. الهدف والنطاق

### الهدف
أداة تاخذ ملف صوت وترجّع نسخة محمية:
- الإنسان يفهمها بنفس السهولة (جودة ≈ الأصل).
- مودلات ASR (متدرّبة وغير متدرّبة عليها) ترفع الـ WER بشكل كبير.
- الحماية تصمد قدام التحويلات الشائعة (resample, MP3, denoise).

### In scope
- Universal perturbation + generator خفيف (real-time-ish).
- **اللغة: English أولًا (v0.1)**. العربي/الفرنسي في v0.2 بنفس الـ pipeline (نضيفو normalizer ومجموعة تقييم).
- تقييم صارم على held-out models و held-out speakers.

### Out of scope (v1)
- ضمان نظري للحماية (ما كاينش، هي arms race).
- حماية ضد voice cloning/TTS (مشروع منفصل لاحقًا، نفس الـ pipeline تقريبًا).
- Over-the-air robustness الكاملة (نقيسها فقط في Phase 5، ما نضمنهاش).

### الاستعمال المقصود
حماية محتوى صوتي تملكو (تسجيلاتك، محاضرات، بودكاست) من النسخ الآلي والسحب. مش لتجاوز أنظمة أمان أو مراقبة مشروعة.

---

## 2. Threat Model

| العنصر | الافتراض |
|---|---|
| **White-box (نتدرّب عليها)** | whisper-tiny.en / base.en / small.en، wav2vec2-base-960h |
| **Held-out same-family** | whisper-medium.en، whisper-large-v3 |
| **Held-out cross-family** | wav2vec2-large-960h-lv60-self، hubert-large-ls960-ft (نبلّغو عليهم بشكل منفصل: هذا هو الـ transfer الحقيقي) |
| **Black-box API (اختياري، بعد مراجعة ToS)** | خدمات transcription سحابية |
| **Attacker preprocessing** | resample، MP3/AAC/Opus، low-pass، denoise (noisereduce, DeepFilterNet)، VAD، time-stretch خفيف |
| **Adaptive attacker** | fine-tune ASR على بيانات فيها perturbation (adversarial training) |
| **Budget المدافع** | L∞ ≤ eps، مع قيد psychoacoustic في المرحلة الثانية |

---

## 3. Success Metrics

> الأرقام هذي **targets أولية**، نعيدو معايرتها بعد Baseline (Phase 1).

### Security (على held-out models)
| Metric | Target | Stretch |
|---|---|---|
| WER (مقابل transcript مرجعي) | ≥ 60% | ≥ 85% |
| CER | ≥ 40% | ≥ 70% |
| Semantic similarity للـ transcript (sentence-embedding cosine) | ≤ 0.5 | ≤ 0.3 |
| WER بعد MP3 128kbps + resample 16→8→16 | ≥ 40% | ≥ 60% |

### Quality (إنسان)
| Metric | Target |
|---|---|
| SNR | ≥ 30 dB |
| PESQ / ViSQOL | drop ≤ 0.3 MOS-LQO |
| STOI | ≥ 0.95 |
| Human intelligibility (word accuracy بشري) | ≥ 97% |
| ABX (هل يفرّق بين الأصل والمحمي؟) | ≤ 60% (قريب من الصدفة) |

### Ops
| Metric | Target |
|---|---|
| Real-time factor (generator على CPU) | < 1.0 |
| Latency للـ offline batch | < 0.1× مدة الصوت على GPU |

**Hallucination rate:** Whisper يهلوس نص بدل الصمت. نقيسو نسبة الـ outputs اللي فيها كلمات غير موجودة في المرجع (insertions / total) كمتريك منفصل.

---

## 4. Data

| Dataset | الاستعمال | ملاحظة |
|---|---|---|
| LibriSpeech train-clean-100 | train (Phase 2) | speaker-disjoint أصلًا |
| LibriSpeech dev-clean | val | اختيار eps/hyperparameters |
| LibriSpeech test-clean | **test** (200 utt، stratified بالمتكلم) | مقفول |
| LibriSpeech test-other | test ثاني (ظروف أصعب) | اختياري |
| تسجيلات خاصة (إنجليزي) | demo + ABX | `audioshield manifest --csv` |

**قواعد:**
- Split ثابت (seeded) ومحفوظ كـ manifest.
- ما نلمسوش test set لا في التدريب ولا في اختيار الـ hyperparameters.
- كل الكليبات 16kHz mono. نفلتر الـ utterances بين 1.5s و10s (ما نقطعوش، باش الـ transcript يبقى مطابق)، والـ padding/tiling للـ δ في Phase 2.
- Transcripts مرجعية: ground truth لـ CV/FLEURS، ويدوية لتسجيلاتي الخاصة.

---

## 5. Architecture & Methods

### Baselines (لازم نقارنو بيهم)
| ID | Method | الغرض |
|---|---|---|
| B0 | White noise عشوائي (نفس eps) | يثبت أن الضجيج العشوائي ما يكفيش |
| B1 | Per-file PGD ضد Whisper-base (CE loss) | سقف الـ white-box، مش عام |
| B2 | Per-file feature-level loss (1 − cos) على ensemble | يقيس الـ transfer |
| B3 | **Universal δ** (ensemble + EOT + MI-FGSM) | الهدف الأساسي v1 |
| B4 | **Generator** (1D conv U-Net) يخرج δ من الصوت | Real-time + generality |

### Loss
```
L = Σ_m w_m · (1 − cos(f_m(x + δ), f_m(x)))     # feature disruption
  + λ_ctc · L_ctc_untargeted (اختياري، على wav2vec2)
  + λ_q · L_quality                              # SNR/multi-res STFT/mask
```
- `f_m` = encoder embedding للمودل m، أوزان `w_m` متساوية في البداية.
- `L_quality` = hinge فوق masking threshold (Phase 3).

### EOT pipeline (الـ augmentations وقت التدريب)
1. Resample roundtrip (8k / 11.025k / 22.05k / 44.1k)
2. MP3/AAC/Opus عبر straight-through estimator
3. Gain عشوائي (0.6–1.2)، ضجيج خفيف (σ ≈ 5e-4)
4. Low-pass (cutoff 4–7 kHz)
5. Random circular shift للـ δ + tiling
6. Room impulse response خفيف (Phase 5)

### Optimization
- MI-FGSM (μ = 0.9)، step decay، clip عند eps.
- AdamW للـ generator، lr 1e-4، cosine schedule.
- Mixed precision، gradient checkpointing للـ Whisper encoders.

---

## 6. Roadmap

> التقدير بـ weeks لشخص واحد، part-time (~10–12h/أسبوع).

### Phase 0 — Setup (أسبوع 1)
- [x] Repo + pyproject + ruff + pytest (بلا pre-commit بعد)
- [x] Config: YAML + argparse (بدل Hydra: أخف وأسهل على Kaggle)، seeds، النتائج CSV/JSONL (W&B اختياري لاحقًا)
- [x] Data pipeline + manifests (LibriSpeech/CSV) + speaker-disjoint split + tests
- [x] Eval harness: `audioshield eval` (WER/CER/ins_rate/CI، defenses، cache قابل للاستئناف)
- **Exit:** `audioshield eval --cond clean` يعطي WER baseline لكل المودلات. *(الكود جاهز ومختبر بـ fake ASR؛ التشغيل على مودلات حقيقية = أول خطوة في Kaggle)*

### Phase 1 — Baselines (أسبوع 2–3)
- [x] كود B0 (white noise) و B1 (per-file PGD) جاهز · [ ] تشغيل على Kaggle (`scripts/phase1_sweep.sh`)
- [ ] قياس WER/CER على كل المودلات (white-box + held-out)
- [ ] قياس الجودة (SNR, PESQ, STOI)
- [ ] معايرة الـ budget: منحنى WER vs **SNR** (eps لكل كليب = rms·10^(−SNR/20)). ملاحظة: eps ثابت 0.006 على كلام عادي ≈ 20 dB فقط، مش 30.
- **Exit:** جدول baselines كامل + تأكيد أن B0 فاشل وB1 ما يـtransferش.

### Phase 2 — Universal δ (أسبوع 4–6)
- [x] كود B3 جاهز (universal δ، ensemble، feature loss، hybrid projection) · [ ] تشغيل كامل على GPU
- [x] EOT: resample + gain + noise + lowpass (seeded، gradient-checked per transform) · [ ] MP3 STE
- [ ] Ablations: (أ) feature loss vs CE، (ب) حجم الـ ensemble، (ج) مع/بلا EOT، (د) eps
- [ ] تقييم على held-out models و held-out speakers
- **Exit:** B3 يحقق WER ≥ 40% على ≥ 2 held-out models.

### Phase 3 — Perceptual Quality (أسبوع 7–8)
- [ ] Psychoacoustic masking threshold (Qin et al.) كـ per-frame bound
- [ ] Frequency-weighted constraint (نتجنّبو المنطقة الحساسة 1–4 kHz)
- [ ] Listening test صغير (ABX، 10+ مستمعين، 20 كليب)
- **Exit:** نفس الـ WER عند SNR أعلى بـ ≥ 5 dB مقارنة بـ eps ثابت.

### Phase 4 — Generator / Real-time (أسبوع 9–11)
- [ ] 1D conv U-Net (~1–3M params)، نفس الـ loss والـ EOT
- [ ] Streaming inference (chunks 1s + overlap-add)
- [ ] تكميم / ONNX export
- [ ] CLI + API بسيط: `audioshield protect in.wav -o out.wav`
- **Exit:** RTF < 1 على CPU، WER قريب من B3 (خسارة ≤ 15% نسبيًا).

### Phase 5 — Robustness & Adaptive Attacks (أسبوع 12–13)
- [ ] مصفوفة defenses: resample، MP3 (64/128/192k)، Opus، denoise، VAD، time-stretch ±5%
- [ ] **Adaptive attack:** fine-tune whisper-small على بيانات محمية، نقيس كم يرجع الـ WER
- [ ] Over-the-air: تشغيل على سبيكر وتسجيل بميكروفون (على الأقل 20 كليب)
- [ ] تحليل الفشل: وين وليش يخسر
- **Exit:** تقرير صادق عن الحدود (مش بس الأرقام الزينة).

### Phase 6 — Release (أسبوع 14)
- [ ] README + demo (Gradio/Space) + before/after audio samples
- [ ] Model card + Limitations section
- [ ] Reproducibility: seeds، checkpoints، `make reproduce`
- [ ] Technical report (4–6 صفحات) أو blog post

---

## 7. Evaluation Protocol

### المصفوفة الأساسية
```
rows    : {clean, B0, B1, B2, B3, B4}
columns : {whisper-tiny/base/small  (white-box),
           whisper-medium/large-v3, xlsr-53, MMS, Conformer (held-out)}
cells   : WER, CER, hallucination-rate, sem-sim
```

### Robustness matrix
```
rows    : {B3, B4}
columns : {none, resample-8k, MP3-64/128, Opus-24k, denoise,
           low-pass-4k, time-stretch±5%, noise σ=1e-3, adaptive-FT}
```

### قواعد التقييم
- نفس normalization للنص قبل WER (إزالة التشكيل، توحيد الهمزات/الألف، lowercase للّاتيني).
- 3 seeds على الأقل للـ training، نبلّغو mean ± std.
- Bootstrap CI (95%) للـ WER.
- أي تغيير في test set = نسخة جديدة من التقرير.

---

## 8. Repo Structure

```
audioshield/
├── configs/            # hydra: data/, model/, attack/, eval/
├── src/audioshield/
│   ├── data/           # loaders, manifests, splits
│   ├── models/         # wrappers: whisper, w2v, hubert, generator
│   ├── attacks/        # pgd.py, universal.py, generator.py, eot.py
│   ├── psycho/         # masking threshold
│   ├── metrics/        # wer.py, quality.py, hallucination.py
│   └── cli.py
├── scripts/            # train_universal.py, train_generator.py, eval.py
├── tests/              # unit tests (augmentations, STE, metrics)
├── notebooks/          # تحليل فقط، ما فيهاش logic
├── reports/            # جداول، plots، audio samples
├── Makefile
└── PROJECT_PLAN.md
```

---

## 9. Infra & Compute

- الجهاز المحلي (ThinkPad L14، بلا CUDA) يخدم للتطوير والـ unit tests فقط.
- **التدريب:** Kaggle (T4/P100، ~30h/أسبوع) أو Colab، مع checkpoints كل N steps على Drive/HF Hub.
- **Budget تقريبي:** Phase 2 ≈ 20–30 GPU-hours، Phase 4 ≈ 30–50 GPU-hours.
- ما نخزّنوش الـ embeddings الكبيرة: نحسبوها on-the-fly، ونكاشيو `clean` embeddings فقط.
- Experiment tracking: W&B (free tier)، كل run يحفظ config + git hash + seed.

---

## 10. Risks & Mitigations

| Risk | احتمال | تأثير | Mitigation |
|---|---|---|---|
| Transfer ضعيف لـ large-v3 | عالي | عالي | ensemble أوسع، feature loss، نقبلو بـ "partial protection" ونوثّقو |
| Denoise/preprocessing يمسح δ | عالي | عالي | EOT مع denoise، تركيز الطاقة في نطاقات ما يشيلهاش |
| MP3 STE غير مستقر | متوسط | متوسط | نبدأو بـ Opus/AAC differentiable تقريبي، نقارنو |
| جودة صوت مزعجة | متوسط | عالي | masking threshold + listening test بكري |
| Whisper يهلوس بدل ما يفشل | عالي | منخفض | نقيسو hallucination rate، ونعتبرو النص الخاطئ نجاح |
| Adaptive attacker يلغي الحماية | عالي | عالي | نختبرو بصراحة في Phase 5، ونذكرو في Limitations |
| Overfitting على test speakers | منخفض | متوسط | split بالمتكلم، test مقفول |
| GPU quota محدود | متوسط | متوسط | مودلات صغيرة أولًا، mixed precision، checkpoints |

---

## 11. Ethics & Responsible Release

- الأداة مصمّمة لحماية صاحب المحتوى لصوته/محتواه.
- لا نوعدو بحماية مطلقة: نكتبو بوضوح أنها **تقلّل** الدقة وتتأثر بالتطور وبالـ preprocessing.
- ما نستعملوش بيانات أشخاص بلا موافقتهم في listening tests أو الـ demo.
- نقرأو ToS أي API قبل ما نختبرو عليه.
- نشر الكود بعد Phase 5 (بعد ما نعرفو الحدود)، مع توثيق واضح للـ limitations.

---

## 12. Milestones

| M | التاريخ التقريبي | Deliverable |
|---|---|---|
| M0 | أسبوع 1 | Repo + eval harness يخدم |
| M1 | أسبوع 3 | Baselines + منحنى WER vs SNR |
| M2 | أسبوع 6 | Universal δ يـtransfer على ≥ 2 held-out |
| M3 | أسبوع 8 | جودة مقبولة (ABX ≤ 60%) |
| M4 | أسبوع 11 | Generator + CLI |
| M5 | أسبوع 13 | تقرير robustness + adaptive attack |
| M6 | أسبوع 14 | Release v0.1 |

---

## 13. Definition of Done (v0.1)

- [ ] WER ≥ 60% على ≥ 2 held-out models (clean conditions)
- [ ] WER ≥ 40% بعد MP3 128k + resample
- [ ] SNR ≥ 30 dB و ABX ≤ 60%
- [ ] RTF < 1 على CPU
- [ ] تقرير فيه قسم Limitations و adaptive attack
- [ ] Reproducible من الصفر بأمر واحد

---

## 14. Decisions (resolved 2026-12-12)

1. **اللغة:** English أولًا (v0.1)، العربي في v0.2.
2. **Budget:** SNR-driven (eps لكل كليب من SNR مستهدف) في Phase 1–2؛ masking threshold في Phase 3.
3. **Voice cloning:** مؤجّل لبعد v0.1 (نفس الـ pipeline مع loss على speaker encoder).
4. **Black-box API testing:** مؤجّل، خارج v0.1 (ToS).
5. **License:** Apache-2.0.
6. **Tooling:** YAML + argparse بدل Hydra؛ النتائج CSV/JSONL؛ W&B اختياري لاحقًا.
7. **Held-out:** نبلّغو على same-family (Whisper medium/large) و cross-family (wav2vec2-large، HuBERT-large) بشكل منفصل.

---

## 15. References

- Neekhara et al. 2019 — *Universal Adversarial Perturbations for Speech Recognition Systems*
- Qin et al. 2019 — *Imperceptible, Robust, and Targeted Adversarial Examples for ASR*
- Olivier & Raj 2022 — *There is more than one kind of robust: Fooling Whisper with adversarial examples*
- Dong et al. 2018 — *Boosting Adversarial Attacks with Momentum (MI-FGSM)*
- Athalye et al. 2018 — *Synthesizing Robust Adversarial Examples (EOT)*
- Yu et al. 2023 — *AntiFake*
- Radford et al. 2022 — *Whisper*; Baevski et al. 2020 — *wav2vec 2.0*; Hsu et al. 2021 — *HuBERT*

> ⚠️ تأكد من العناوين والسنين من المصادر الأصلية قبل ما تستشهد بيهم، لأن ما عنديش وصول لقاعدة بيانات وممكن نغلط في التفاصيل.
