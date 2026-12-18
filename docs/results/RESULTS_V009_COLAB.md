# RESULTS v0.0.9 Colab (SNR 20dB CE, 3000 steps) — 2026-12-14

Account lightphantom31@gmail.com (3rd, user takeover login), T4, notebook
https://colab.research.google.com/drive/15gaiDJQyxz49K8FK48Xk8weKJvjEFxDn?authuser=2
Drive: MyDrive/audioshield_v009_checkpoints/ (delta.npy ce_snr20, results, v009_outputs.zip 552M)
Pytest 121 passed. Train cell 2h57m. Config = v0.0.7 CE unchanged except snr_db 30->20.

## Final eval n=200 WER% clean -> u20
tiny.en 6.6->138.1 | base.en 4.8->84.1 | w2v-base 3.1->65.3 | medium.en 3.3->7.2 | w2v-large 2.0->53.8

## Defenses u20 WER% (tiny/base/w2v-base/medium/w2v-large)
mp3_128k 145.7/72.7/64.3/8.4/47.4
resample8k 170.1/168.8/61.2/9.8/42.1
pcm16 138.1/84.3/65.4/7.2/53.7

## SNR resweep WER% medium / w2v-large
clean 3.3/2.0; 24dB 3.9/25.5; 22dB 5.1/36.6; 20dB 7.2/53.8; 18dB 12.1/76.7; 16dB 19.0/101.2

## Probe50 s3000 tiny/base/w2v 76.0/75.2/54.6 (clean 5.9/2.8/1.4)
Transfer probe s3000 all strong incl medium loss_delta 0.3036 paired +0.2042.

## Verdict
SNR20 destroys tiny/base/w2v family + w2v-large held-out, defenses don't remove.
Medium finally moves (3.3->7.2, x2.2) but still mild; resweep shows 18dB->12.1, 16dB->19.0.
Open: audibility at 20dB unmeasured; medium needs ensemble inclusion (small/medium)
or lower SNR. Phase2 bar (>=40% on >=2 held-out): w2v-large passes (53.8), medium fails.
