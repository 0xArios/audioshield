# RESULTS frequency-band probe on v0.0.9 delta — 2026-12-14 night

Trigger: user 23:01 UTC — samples fine, but the frequency-band thread
was never worked. No training (user paused training 22:40 UTC);
post-hoc band slices of the existing delta only.
Script: gated_probe/band_probe.py; raw gated_probe/band_results.json.
n=16 clips (subset of qwen-spec probe's 24), quality + WER tiny/base
on the same clips. Clean reference (qwen probe, n=24): tiny 6.4,
base 5.3; ungated20 tiny 71.1, base 46.6.

Delta spectrum (10 s delta, Hann FFT): energy by band <200 Hz 3.7%,
200-1k 16.8%, **1-4k 63.0%**, 4-6k 11.7%, 6-8k 4.9%.
A-weighted: 1-4k is 75.2% — three quarters of what the ear hears
sits in its most sensitive band. That part of the user's point is
exactly right.

Each slice below is renormalised to the same total RMS as full
(SNR 20) unless marked as-is, so bands compete at equal energy.

| condition | SNR | ESTOI | PESQ-WB | delta dBA | pause dBFS | tiny WER | base WER |
|---|---|---|---|---|---|---|---|
| full20 | 20.1 | 0.838 | 1.87 | -45.2 | -45.5 | **66.5** | **36.4** |
| <200 renorm | 20.1 | 0.940 | 2.48 | -59.3 | -45.6 | 5.8 | 4.7 |
| 200-1k renorm | 20.1 | 0.920 | 2.26 | -48.3 | -45.5 | 5.1 | 5.5 |
| 1-4k renorm | 20.1 | 0.832 | 1.98 | -44.4 | -45.5 | 13.8 | 7.3 |
| 4-6k renorm | 20.1 | 0.955 | 1.89 | -44.9 | -45.5 | 5.8 | 4.7 |
| 6-8k renorm | 20.1 | 1.000 | 1.91 | -46.0 | -45.5 | 5.5 | 5.1 |
| notch 1-4k renorm (keep <1k + >4k) | 20.1 | 0.911 | 1.83 | -47.0 | -45.5 | 6.9 | 5.1 |
| notch 1-4k as-is | 24.4 | 0.948 | 2.30 | -51.3 | -49.9 | 5.5 | 4.7 |
| 4-8k as-is | 28.0 | 0.984 | 2.52 | -53.1 | -53.4 | 5.1 | 5.1 |

## Reading

- **No band carries the effect alone.** At equal total energy the
  best slice (1-4k, the ear band itself) keeps only tiny 13.8 /
  base 7.3 of full's 66.5 / 36.4. Every ear-quiet band (<200,
  4-6k, 6-8k) is at clean WER even renormalised to SNR 20.
- **Removing 1-4k kills protection entirely** (notch renorm tiny
  6.9 ≈ clean) while barely helping audibility proxies (dBA only
  -45.2 → -47.0, PESQ worse). Post-hoc band surgery on this delta
  is a dead end, same as post-hoc gating/masking.
- The effect is broadband-coherent: it lives in the joint spectral
  shape across bands (consistent with Qwen's x_spec ≈ x_noise
  finding), not in any hideable corner. 16 kHz sampling also caps
  the hiding space: nothing exists above 8 kHz for Whisper or ear.
- Caveat, stated plainly: a slice of a broadband delta is not an
  optimal band-limited delta. Training *inside* a band constraint
  from scratch could do better than these slices — but the slices
  show the model barely reads <200 Hz / >4 kHz energy at SNR 20
  even when it is all the energy there is, so a band-hidden design
  starts from a weak lever. If it is ever tried, it is an in-loop
  constraint like gate/mask, not a filter afterwards.
- Samples (separate wavs, no zip, same clip 4970-29093-0019):
  workspace/goals/audio-shield/files/band_samples/ — clean, full20,
  b1k_4k_renorm, notch_1k_4k_renorm, notch_1k_4k_asis,
  b6k_8k_renorm.
