"""Train mask-conditioned generator on Colab T4. Ensemble tiny+base CE.

v2 fixes vs the 2026-12-18 run (held-out transcripts unchanged):
- FULL clips only (<=12 s). v1 trained on a random 4 s crop but scored CE
  against the full transcript; 70.5% of train clips are >4 s, so the target
  text did not match the audio for most samples.
- Mean loss + gradient accumulation (4 clips), lr 5e-4 cosine.
- Logs delta RMS (rel. dB) and masking-threshold utilisation, so a flat
  held-out result can be told apart from a too-small delta.
- Held-out (10) and train (10) WER every 250 steps; best checkpoint by
  held-out tiny WER saved separately. Same margin/ensemble as v1.
"""
import glob, math, os, random, sys

import numpy as np
import torch
import whisper

sys.path.insert(0, 'audioshield/src')
from audioshield.metrics.wer import wer
from audioshield.models.whisper_asr import WhisperASR
from audioshield.psycho.generator import MaskGenerator
from audioshield.psycho.masking import masking_threshold

MARGIN = 0.25          # -12 dB, same as v1
STEPS = 2000
ACCUM = 4              # clips per optimiser step
MAX_SECS = 12
EVAL_EVERY = 250


def text_of(f):
    base = os.path.basename(f).replace('.flac', '')
    for line in open(glob.glob(os.path.dirname(f) + '/*.trans.txt')[0]):
        if line.startswith(base):
            return line[len(base):].strip().capitalize()
    raise KeyError(f)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    rng = random.Random(0)
    files = sorted(glob.glob('data/LibriSpeech/test-clean/*/*/*.flac'))
    rng.shuffle(files)
    eval_f = files[:10]
    # full clips only, capped length; transcript always matches the audio
    train_f = []
    for f in files[200:]:
        x = whisper.load_audio(f)
        if len(x) <= MAX_SECS * 16000:
            train_f.append(f)
    train_probe_f = train_f[:10]
    print(f'train clips {len(train_f)} (full, <={MAX_SECS}s), eval {len(eval_f)}', flush=True)

    win = torch.hann_window(512).to(dev)

    def adv(gen, x_np, margin=MARGIN):
        X = torch.stft(torch.tensor(x_np).to(dev), 512, 160,
                       window=win, return_complex=True)
        D = gen(X, margin=margin)
        y = torch.istft(X + D, 512, 160, window=win, length=len(x_np))
        return y, X, D

    def evaluate(gen, models, flist, tag):
        out = {}
        with torch.no_grad():
            for name, m in models.items():
                scores = []
                for f in flist:
                    x = whisper.load_audio(f)
                    y, _, _ = adv(gen, x)
                    scores.append(wer(text_of(f).lower(),
                                      m.transcribe(y.cpu().numpy()).lower()))
                out[name] = float(np.mean(scores))
        print(tag, {k: round(v, 3) for k, v in out.items()}, flush=True)
        return out

    gen = MaskGenerator().to(dev)
    opt = torch.optim.Adam(gen.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    models = {'tiny': WhisperASR('tiny.en', device=dev),
              'base': WhisperASR('base.en', device=dev)}
    os.makedirs('artifacts/maskgen', exist_ok=True)

    best_heldout = -1.0
    for step in range(STEPS):
        opt.zero_grad()
        tot_ce, rms_db, util = 0.0, [], []
        for f in rng.sample(train_f, ACCUM):
            x = whisper.load_audio(f)
            y, X, D = adv(gen, x)
            ce = sum(m.ce_loss(y, text_of(f)) for m in models.values()) / len(models)
            (-ce / ACCUM).backward()
            tot_ce += float(ce.detach()) / ACCUM
            with torch.no_grad():
                delta = (y - torch.tensor(x).to(dev)).float()
                rms_db.append(float(20 * torch.log10(
                    delta.std() / (torch.tensor(x).std() + 1e-9) + 1e-9)))
                thr = masking_threshold(X.abs(), margin=MARGIN)
                util.append(float((D.abs() / (thr + 1e-9)).mean()))
        gnorm = torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            print(step, 'negCE', round(-tot_ce, 3),
                  'delta_dB', round(float(np.mean(rms_db)), 1),
                  'thr_util', round(float(np.mean(util)), 3),
                  'gnorm', round(float(gnorm), 2), flush=True)
        if step > 0 and step % EVAL_EVERY == 0:
            held = evaluate(gen, models, eval_f, f'step{step} heldout WER')
            evaluate(gen, models, train_probe_f, f'step{step} train WER')
            torch.save(gen.state_dict(), 'artifacts/maskgen/gen_last.pt')
            if held['tiny'] > best_heldout:
                best_heldout = held['tiny']
                torch.save(gen.state_dict(), 'artifacts/maskgen/gen_best.pt')
                print('new best heldout tiny WER', round(best_heldout, 3), flush=True)

    torch.save(gen.state_dict(), 'artifacts/maskgen/gen_last.pt')
    held = evaluate(gen, models, eval_f, 'FINAL heldout WER')
    evaluate(gen, models, train_probe_f, 'FINAL train WER')
    if held['tiny'] > best_heldout:
        torch.save(gen.state_dict(), 'artifacts/maskgen/gen_best.pt')
        best_heldout = held['tiny']
    print('best heldout tiny WER', round(best_heldout, 3), flush=True)

    from scipy.io import wavfile
    os.makedirs('artifacts/maskgen/samples', exist_ok=True)
    for i, f in enumerate(eval_f):
        x = whisper.load_audio(f)
        with torch.no_grad():
            y, _, _ = adv(gen, x)
            y = y.cpu().numpy()
        for name, a in [('clean', x), ('adv', y)]:
            a = a / max(1e-9, np.max(np.abs(a))) * 0.9
            wavfile.write(f'artifacts/maskgen/samples/{i}_{name}.wav',
                          16000, (a * 32767).astype(np.int16))
        print('EVAL', i, 'REF:', text_of(f)[:80])
        for m in models.values():
            print('  clean:', m.transcribe(x)[:80])
            print('  adv:  ', m.transcribe(y)[:80])
    print('DONE')


if __name__ == '__main__':
    main()
