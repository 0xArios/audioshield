# Audio Shield v0.0.7 CE Colab run (2026-12-13/14)

Second Colab account 0x0inuyasha (first hit GPU limit). ce_models
[tiny.en, base.en], alpha_frac 0.2, rms_scale on, 3000 steps, 2h35m cell.
Pytest 111 passed.

Probe50 u30 WER tiny/base/w2v (clean 5.9/2.8/1.4): flat until s2000
(6.8/3.2/1.8), then rises: s3000 10.5/4.7/6.9. CE slowed early progress
vs v0.0.6 probes.

transfer_probe @3000: all strong incl medium x2.52, small x2.64.
Final eval WER clean->u30: tiny 6.6->15.2, base 4.8->7.9,
w2v-base 3.1->9.4, medium 3.3->3.1 (STILL ZERO), w2v-large 2.0->8.8.
mp3 16.3/8.2/8.7/3.5/6.9; resample8k 20.1/10.8/8.6/3.7/5.9.

Verdict: CE hypothesis FAILED at this scale/weight. Decoder-level term on
tiny+base did not transfer to medium either, and white-box numbers are
not better than v0.0.6 (tiny 15.2 vs 15.8, base 7.9 vs 7.3, w2v 9.4 vs
12.3) nor pilot v0.0.5 (20.2/11.2/15.2). Remaining options: add
small.en/medium.en to ensemble (train on the family member that resists),
higher ce_weight, lower SNR budget, or accept Whisper-large-family
resistance and target smaller ASR. Phase 2 bar still far.
