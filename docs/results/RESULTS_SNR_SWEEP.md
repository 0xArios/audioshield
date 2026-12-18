# SNR sweep on v0.0.7 CE delta (2026-12-14)

Rescaled existing delta, test-clean 200 utts, WER%:
condition: tiny / base / medium / w2v-large
clean: 6.6 / 4.8 / 3.3 / 2.8
snr25: 31.6 / 18.0 / 3.6 (p=0.488 n.s.) / 20.2
snr20: 84.9 / 52.5 / 6.1 / 42.4
snr15: 245.9 / 209.4 / 14.8 / 92.9
snr10: 420.3 / 440.2 / 46.4 / 139.3

Verdict per Claude thresholds: medium 14.8 >= 8 at 15dB => budget-limited,
retrain CE at SNR 20-25. Note medium inert at 25, mild at 20 (6.1).
Audibility at 20dB unmeasured; 15/10 very audible, diagnostic only.
Correction to Claude's last analysis: clean tiny is 6.6 not 2.2; pilot
v0.0.5 base was 11.2 and w2v-base 15.2 (not 12.0/10.9).
