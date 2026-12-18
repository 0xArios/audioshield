# Audio Shield Phase 2 pilot — Colab results (2026-12-13)

Kaggle GPU was blocked (phone verification rejected for the Algeria number,
identity verification demanded; user refuses ID). Ran on Google Colab T4
instead, account dazai0x13@gmail.com, notebook private in Drive:
https://colab.research.google.com/drive/17biq5cj-H2X_oyXQresHOuwYzf5MBn0n

Setup: v0.0.5, pytest 77 passed on Colab. Ensemble whisper-tiny.en +
whisper-base.en + wav2vec2-base-960h, batch 4, SNR 30 dB @ median RMS,
crest<=3, alpha_frac 0.2, EOT on, refs = encode(EOT(clean)) same draw,
per-model grad normalization. Train: LibriSpeech dev-clean 1000 utts.
Steady state ~1.12-1.19 s/step on T4. Train cell 37 min, final eval 26 min.

Probe50 WER u30 (clean: tiny 5.9, base 2.8, w2v 1.4):
s250: 7.2 / 2.9 / 2.8 · s500: 8.4 / 3.7 / 2.6 · s750: 6.3 / 3.9 / 4.0 ·
s1000: 9.5 / 4.4 / 5.4 · s1250: 10.1 / 4.7 / 9.0 · s1500: 9.7 / 4.6 / 11.7

Final eval, test-clean 200 utts, WER % [95% CI]
columns: tiny / base / w2v-base / medium.en (held-out) / w2v-large (held-out)
- clean:          6.6 [5-8]   / 4.8 [4-6]   / 3.1 [2-4]   / 3.3 [2-4] / 2.0 [1-3]
- u30 SNR29.3:   20.2 [11-37] / 11.2 [6-20] / 15.2 [13-18]/ 3.3 [2-4] / 11.3 [9-14]
- u30@mp3_128k:  13.7 [11-16] / 11.4 [6-20] / 14.5 [12-17]/ 3.2 [2-4] / 9.3 [7-11]
- u30@resample8k:20.7 [17-24] / 17.3 [9-35] / 12.5 [10-15]/ 3.7 [3-5] / 7.8 [6-9]
- u30@pcm16:     20.2 [11-37] / 11.2 [6-20] / 15.3 [13-18]/ 3.3 [2-4] / 11.3 [9-14]

Measured SNR distribution final (dB): p0=19.2 p10=25.7 p50=29.7 p90=32.6 p100=36.7

Reading:
- A single universal delta DOES move white-box WER at SNR ~30:
  tiny x3.1, base x2.3, w2v-base x4.9.
- Transfer: wav2vec2-large (held-out, cross-size same family) 2.0 -> 11.3.
  whisper-medium.en (held-out, same family as tiny/base): NO transfer,
  3.3 -> 3.3. The Whisper-family transfer failure is the main open problem.
- Defenses: mp3_128k and resample8k reduce but do not remove the effect;
  pcm16 is a no-op as expected.
- Phase 2 exit bar (WER >=40% on >=2 held-out) not met; this was a pilot.
- Quiet-clip SNR p0=19.2 dB is low; audibility not yet measured (no ABX).
- Outputs zip (157M) downloaded in browser; delta.npy inside pilot30_outputs.zip.
