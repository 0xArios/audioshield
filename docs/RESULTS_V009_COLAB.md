# Audio Shield v0.0.9 CE+SNR20 Colab run (2026-12-14)

Account lightphantom31@gmail.com, T4, Drive checkpointing (MyDrive/audioshield_v009_checkpoints/, delta
ce_snr20, v009_outputs.zip 552M). Pytest 121 passed. Train 2h57m. Config = v0.0.7 CE run except snr_db 30->20
(everything else -- ce_models, ce_weight, alpha_frac, rms_scale, ensemble -- unchanged on purpose).

Final eval, test-clean 200 utts, WER % clean -> u20:
tiny 6.6->138.1, base 4.8->84.1, w2v-base 3.1->65.3, medium.en 3.3->7.2, w2v-large 2.0->53.8.

Defenses (tiny / base / w2v-base / medium / w2v-large):
mp3_128k: 145.7 / 72.7 / 64.3 / 8.4 / 47.4
resample8k: 170.1 / 168.8 / 61.2 / 9.8 / 42.1
pcm16: 138.1 / 84.3 / 65.4 / 7.2 / 53.7

Free re-sweep (rescale-delta on this SAME trained delta, no new training), medium.en / w2v-large:
clean 3.3/2.0, 24dB 3.9/25.5, 22dB 5.1/36.6, 20dB 7.2/53.8 (consistency check: matches the final eval's own
20dB number exactly, as expected), 18dB 12.1/76.7, 16dB 19.0/101.2.

Probe50 at step 3000: 76.0/75.2/54.6 (tiny/base/w2v-base). transfer_probe at step 3000: all models verdict
"strong", including medium.en (ratio ~3.0x noise) and w2v-large (ratio ~? , paired diff +0.2042).

Audibility: UNMEASURED (no STOI/PESQ run alongside this eval; no listening check).
