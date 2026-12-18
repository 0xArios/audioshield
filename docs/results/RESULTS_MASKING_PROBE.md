# Masking-budget probe (Phase 3, one clip, 2026-12-18)

Per-clip PGD in STFT domain, |delta(f,t)| <= masking threshold (Bark bands,
asymmetric spreading, margin applied), 80 steps vs whisper-tiny.en CE.
Random control at same constraint. Clip: LibriSpeech, 6s.

| margin | delta RMS rel | tiny | base | random control |
|---|---|---|---|---|
| -6 dB (0.5) | -7.9 dB | destroyed | destroyed | clean |
| -12 dB (0.25) | -13.0 dB | destroyed | partial | clean |
| -18 dB (0.125) | -18.6 dB | destroyed | mostly intact | clean |

User ear verdict at -6 dB: acceptable. First route passing the random
control: effect comes from optimization, not the constraint itself.
Next: margin sweep on more clips, ensemble loss (tiny+base), then universal
trainer integration. Training not launched yet.
