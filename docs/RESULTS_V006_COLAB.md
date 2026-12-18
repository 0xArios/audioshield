# Audio Shield v0.0.6 Colab run (2026-12-13)

Fresh run (pilot delta was not local): train 3000 steps, horizon 3000,
chunks/probes every 250, transfer_probe at 1500 and 3000, final eval.
Config: v0.0.6 universal_pilot.yaml (alpha_frac 0.1, rms_scale true).
Pytest 96 passed on Colab. Train+eval cell 1h45m. Notebook private:
https://colab.research.google.com/drive/1rrtKp3CY6HttgisNRGyENtP0mkCK1eLw
Outputs zip 238M in Colab session (download artifact unconfirmed locally).

transfer_probe @1500 (delta loss / x_noise / x_spec / verdict):
- tiny.en 0.1274 / 5.11 / 4.74 strong
- base.en 0.1228 / 5.51 / 4.94 strong
- w2v-base 0.0472 / 2.56 / 2.59 strong
- medium.en (held-out) 0.1412 / 1.98 / 1.83 strong, paired +0.0700 [0.061,0.079]
- w2v-large (held-out) 0.1382 / 3.98 / 4.49 strong

Final eval 200 utts WER% clean -> u30 (SNR 30.0):
tiny 6.6->15.8, base 4.8->7.3, w2v-base 3.1->12.3,
medium.en 3.3->3.1 (still zero), w2v-large 2.0->9.0.
mp3: 15.5/7.5/11.6/3.6/7.3. resample8k: 17.5/8.9/10.7/4.0/7.5. pcm16 = u30.

Reading:
- KEY: medium.en representation IS strongly disturbed (x2 vs noise,
  paired CI excludes 0) yet WER does not move at all. Per the probe's own
  verdict logic: the decoder absorbs it. Feature loss alone will not fix
  Whisper transfer; need decoder-level loss (CE) or a closer/larger
  Whisper in the ensemble.
- This run is WEAKER than the v0.0.5 pilot at 1500 (tiny 20.2 vs 15.8 at
  3000 here; base 11.2 vs 7.3; w2v-base 15.2 vs 12.3) despite 2x steps.
  Differences: alpha_frac 0.1 (was 0.2), rms_scale on (was off), horizon
  3000. One of these hurt; alpha 0.1 is the prime suspect.
- Phase 2 bar (WER>=40% on >=2 held-out) still far.
