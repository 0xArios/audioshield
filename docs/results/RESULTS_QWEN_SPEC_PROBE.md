# RESULTS Qwen-spec gate+mask probe on v0.0.9 delta — 2026-12-14 night

Trigger: user judged gated25 catastrophically audible, chose small/mid ASR
only temporarily, adopted Qwen review. Before the 02:30 v0.0.11 build,
applied Qwen's exact constraints post-hoc to the existing delta (no
retraining): gate 20ms RMS pause<-40dBFS attack10ms release120ms floor
-75dBFS; relative mask per-frame delta RMS cap k*clean RMS.
Script: gated_probe/qwen_spec_probe.py; raw gated_probe/qwen_spec_results.json.
Quality n=50, WER n=24 (470 words, subset; compare within table; clean
tiny 6.4 / base 5.3, ungated20 tiny 71.1 / base 46.6).

| condition | SNR | ESTOI | PESQ-WB | pause delta | tiny WER | base WER |
|---|---|---|---|---|---|---|
| qwen_gate only | 21.3 | 0.860 | 1.98 | -51.4 dBFS | 34.0 | 20.9 |
| gate+mask k=0.2 | 22.5 | 0.899 | 2.30 | -59.5 | 18.1 | 13.6 |
| gate+mask k=0.1 | 24.0 | 0.931 | 2.67 | -64.3 | 11.5 | 9.4 |
| gate+mask k=0.05 (k0.1 + 6dB margin) | 27.0 | 0.965 | 3.25 | -69.8 | 7.7 | 6.4 |

## Reading
- Only k=0.05 passes all Qwen audibility gates (pause <=-65, ESTOI>=0.92,
  PESQ>=3.0). k=0.1 fails PESQ and pause floor; user rejected gated25 at
  PESQ 2.53, so k=0.1 (2.67) is likely still audible to him.
- Post-hoc WER collapses under the mask: k=0.1 tiny 11.5, k=0.05 tiny 7.7
  (~clean). In-loop training reallocates energy and should beat post-hoc
  projection, but Qwen's bars (tiny>=60/base>=40 at these constraints)
  look unreachable; pilot SNR30 ungated was tiny 20.2/base 11.2.
  v0.0.11 needs realistic pre-registered bars or a deliberate k choice
  traded against the user's ears. Samples: gated_probe/qwen_spec_samples/
  (clean, gate_mask_k01, gate_mask_k005; same clip as gated probe).
- Qwen pre-GPU checks done: repetition loops NOT inflating WER (ungated20
  hyp length +18% vs clean, repeated-trigram rate low, max same trigram 2);
  mp3_128k roundtrip alignment lag 0 samples via ffmpeg decode (clean SNR
  22.4dB is codec distortion, not shift; opus 15.8, aac 24.7, lag 0 all);
  pause energy is load-bearing (gated WER collapse), not free to remove.
- Qwen code claims verified in v0.0.10 source: rng seeded seed*100_003+start
  and eot seed+start on resume (universal.py:185-186), resume validation
  covers models/ce_models/snr/crest/rms_scale only, CE terms retain_graph
  across all terms (universal.py:217).
