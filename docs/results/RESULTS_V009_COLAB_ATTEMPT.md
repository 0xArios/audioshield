# Audio Shield v0.0.9 CE SNR20 Colab attempt (2026-12-14) — INCOMPLETE, GPU quota

Claude decision (chat afe7140e, Continue 10:37 CET): snr_db 20.0 (not 25 inert,
not 15 audible), ce_models [whisper-tiny.en, whisper-base.en], ce_weight 1.0,
alpha_frac 0.2, rms_scale on — single variable change vs v0.0.7.
v0.0.9 built by Claude: snr20+ce pinned in configs/universal_pilot.yaml,
--stoi in scripts/snr_sweep_eval.sh, +2 tests. sha256 fcc68e460f974e3f...
Verified locally 121 passed; Colab pytest 121 passed in 18.95s.
Package: ~/workspace/audioshield-run/colab4/ (3000 steps, probes/250,
transfer_probe 1500+3000, final eval, resweep 24/22/20/18/16).

Attempt 1 dazai0x13 T4: config verified snr20. Reached step 750/3000,
probe s750 done, runtime disconnected ~12:32 CET, GPU usage-limit dialog
on reconnect. Checkpoint on that VM lost (no Drive mount).
Probe50 WER clean tiny/base/w2v = 5.9/2.8/1.4
s250 u20: 16.0/8.3/7.2 ; s500: 17.8/9.7/6.1 ; s750: 16.1/8.8/7.2
(compare v0.0.7 SNR30 probes flat until s2000, s3000 10.5/4.7/6.9 —
SNR20 moves white-box models far earlier/stronger; medium not yet measured.)

Attempt 2 0x0inuyasha: same GPU usage-limit dialog, no active sessions,
cells not run. No final eval, no resweep, no v009_outputs.zip.

Next: retry full run from scratch when Colab GPU quota resets
(or paid/other GPU). Add Drive checkpointing to notebook before retry
so a disconnect does not lose the delta again.
