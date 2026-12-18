# RESULTS pause-gating probe on v0.0.9 delta — 2026-12-14 night

Trigger: user listened to SNR20 ungated delta: "التشويش كارثة مسموع بزااااف"
(very audible, unacceptable). Before the 02:30 Claude v0.0.11 build, tested
post-hoc oracle pause gating on the existing delta (no retraining) to see if
gating is a free audibility win. Script: gated_probe/gated_probe.py;
raw: gated_probe/gated_probe_results.json + hiss.json.

Gate: 20 ms clean frames, soft gate 0 at <=-45 dBFS frame RMS, 1 at >=-30 dBFS,
80 ms smoothing + hangover. Oracle (built from clean) is legitimate at
protection time. Quality n=50 clips (same sample as v0.0.10), WER n=24 clips
(470 words), tiny.en/base.en CPU, simple normalization (subset WERs are not
comparable to the 200-clip Colab eval; compare within this table only).

| condition | total SNR | STOI | PESQ-WB | hiss in pauses | delta energy in pauses | tiny WER | base WER |
|---|---|---|---|---|---|---|---|
| clean | — | — | — | — | — | 6.4 | 5.3 |
| ungated20 (user heard) | 20.0 | 0.938 | 1.82 | -45.3 dBFS | 31.9% | 71.1 | 46.6 |
| gated_same (speech level unchanged) | 22.4 | 0.958 | 2.20 | -53.9 dBFS | 8.3% | 21.3 | 17.7 |
| gated20 (renormalized) | 20.0 | 0.944 | 1.90 | -51.4 dBFS | 8.3% | 31.1 | 22.6 |
| gated25 | 25.0 | 0.973 | 2.53 | -56.4 dBFS | 8.3% | 18.3 | 9.6 |
| gated28 | 28.0 | 0.983 | 2.95 | -59.4 dBFS | 8.3% | 9.6 | 7.9 |

## Reading — gating post-hoc is NOT free
- Audibility proxies improve a lot: hiss in pauses drops 8.6 dB at the same
  speech-region level; gated25 reaches STOI 0.973 / PESQ 2.53 / hiss -56.4.
- But WER collapses with it: tiny 71.1 -> 21.3 (gated_same), and even
  renormalizing back to total SNR20 only recovers 31.1. The gate removes
  ~42% of delta energy (SNR 20 -> 22.4 before renorm), including quiet-speech
  frames, and delta in pauses/quiet frames apparently carries real attack
  weight (encoder context). At gated28 tiny/base are nearly clean again.
- Implication for v0.0.11: do NOT just bolt this gate onto apply. The gate
  (or a softer / speech-shaped mask) must be IN the training loop so delta
  learns to concentrate its budget where the gate lets it through, and the
  SNR target must be judged on gated quality metrics + WER together.
  A softer gate (floor >0, e.g. 0.2-0.3 in pauses) is worth Claude
  considering: full silence in pauses costs too much attack post-hoc.
- Listening samples (one 7.5 s clip, 52% pauses): gated_probe/listening_samples/
  clean.wav, ungated20.wav, gated20.wav, gated25.wav; copies in
  goals/audio-shield/files/gated_samples/. User's ears decide if gated25 is
  acceptable; proxies alone do not settle it.
