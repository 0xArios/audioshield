# RESULTS v0.0.10 audibility gate — 2026-12-14 night

Claude decision (chat afe7140e, Continue clicked 21:20 run): option (3) audibility/STOI
first; ensemble+medium (1) and SNR18 (2) postponed until audibility known. He shipped
audioshield-v0.0.10.tar.gz sha256 3f0745dda01e1a9bf3e94821d656e9ff1c2dc571bbd1da7b9fed0046671f1b84.
Verified locally: 128 tests passed (121 + 7 new), OMP_NUM_THREADS=1.
Note: tarball adds eval --quality + listening-set/listening-score; quality.py itself is
unchanged (no ESTOI/guards/energy-fraction in code despite Claude's description) — ESTOI
and pause-exposure below were computed by Muse's measure script, not v0.0.10 code.
Claude free messages out until 2026-12-15 02:20.

Delta: downloaded from lightphantom31 Drive audioshield_v009_checkpoints/artifacts/
universal/ce_snr20/{delta.npy,budget.json}. delta RMS 0.005955 = budget sigma exactly,
linf 0.011661, crest 1.96, rms_ref 0.05955, rms_scale true.
Audio: LibriSpeech test-clean downloaded locally (openslr), 50 clips stride-sampled
across speakers, mean dur 7.87s. Delta applied per-clip rms_scale, rescaled to target SNR.
Script + raw: quality_v010/measure_quality.py, quality_v010/quality_results.json.

## Mean over 50 clips
SNR24: measured 24.04 dB, STOI 0.9626 (min 0.8236), ESTOI 0.8907, PESQ-WB 2.2525 (min 1.5567), delta in pauses -49.29 dBFS
SNR20: measured 20.04 dB, STOI 0.9381 (min 0.7736), ESTOI 0.8323, PESQ-WB 1.8209 (min 1.3109), delta in pauses -45.29 dBFS
SNR18: measured 18.04 dB, STOI 0.9217 (min 0.7471), ESTOI 0.7973, PESQ-WB 1.6389 (min 1.2288), delta in pauses -43.29 dBFS
SNR16: measured 16.04 dB, STOI 0.9023 (min 0.7199), ESTOI 0.7588, PESQ-WB 1.4857 (min 1.1580), delta in pauses -41.29 dBFS

Pause stats (all SNR, clean-side): pause frames (clean RMS < -40 dBFS, 20ms) = 31.95% of
frames; loud frames (clean RMS > -20 dBFS) = 11.45%; 31.85% of delta energy sits in pauses.

## Reading
STOI stays high (intelligibility preserved) but PESQ-WB 1.82 at SNR20 is poor quality,
and delta hiss in pauses is only -45.3 dBFS — likely audible in quiet pauses with
headphones. Proxies cannot settle audibility; blind listening decides (Claude's rule:
high told_apart at SNR20 => SNR18 dead as "inaudible", ensemble (1) only candidate;
near-chance => SNR18 defensible).

## Blind listening set (ready, awaiting user's ears)
quality_v010/listening_check/: 60 pairs = 12 clips x (snr24, snr20, snr18, snr16, clean2
calibration), random tokens, key.json kept local (not in the user zip).
User zip (pairs + sheet only): goals/audio-shield/files/listening_check_blind.zip (21M).
Score after: audioshield listening-score --out quality_v010/listening_check --answers my_answers.json
Then send told_apart_rate/correctly_flagged_rate to Claude (after 02:20) for (1) vs (2).
