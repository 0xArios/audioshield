"""Distill per-clip masking PGD into the mask-conditioned generator.

Stage 1: generate PGD delta targets for N train clips (ensemble tiny+base,
margin 0.25). Stage 2: supervised training G(STFT) -> delta_PGD (complex L1
weighted by 1/threshold). Stage 3: held-out WER eval.
"""
import glob, os, random, sys
import numpy as np, torch, whisper
sys.path.insert(0, 'audioshield/src')
from audioshield.psycho.generator import MaskGenerator
from audioshield.psycho.masking import masking_threshold, project_masked
from audioshield.models.whisper_asr import WhisperASR

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, flush=True)
files = sorted(glob.glob('data/LibriSpeech/test-clean/*/*/*.flac'))
random.Random(0).shuffle(files)
eval_f, train_f = files[:10], files[200:500]

def text_of(f):
    base = os.path.basename(f).replace('.flac', '')
    for line in open(glob.glob(os.path.dirname(f) + '/*.trans.txt')[0]):
        if line.startswith(base):
            return line[len(base):].strip().capitalize()

win = torch.hann_window(512).to(dev)
def stft(x):
    return torch.stft(torch.tensor(x).to(dev), 512, 160, window=win, return_complex=True)
def istft(X, n):
    return torch.istft(X, 512, 160, window=win, length=n)

models = [WhisperASR('tiny.en', device=dev), WhisperASR('base.en', device=dev)]
MARGIN = 0.25

# Stage 1: PGD targets
targets = []
for i, f in enumerate(train_f):
    x = whisper.load_audio(f)[:12 * 16000]
    X = stft(x); thr = masking_threshold(X.abs(), margin=MARGIN)
    D = torch.zeros_like(X, requires_grad=True)
    for _ in range(60):
        loss = -sum(m.ce_loss(istft(X + D, len(x)), text_of(f)) for m in models)
        loss.backward()
        with torch.no_grad():
            D -= 0.3 * thr * torch.exp(1j * torch.angle(D.grad))
            project_masked(D, thr)
        D.grad = None
    targets.append((X.detach().cpu(), D.detach().cpu()))
    if i % 50 == 0:
        print('pgd', i, flush=True)

# Stage 2: supervised distillation
gen = MaskGenerator().to(dev)
opt = torch.optim.Adam(gen.parameters(), lr=1e-3)
for epoch in range(30):
    random.shuffle(targets); tot = 0
    for Xc, Dc in targets:
        X, D = Xc.to(dev), Dc.to(dev)
        pred = gen(X, margin=MARGIN)
        thr = masking_threshold(X.abs(), margin=MARGIN)
        loss = ((pred - D).abs() / (thr + 1e-6)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
    if epoch % 5 == 0:
        print('epoch', epoch, 'loss', round(tot / len(targets), 4), flush=True)

os.makedirs('artifacts/distill', exist_ok=True)
torch.save(gen.state_dict(), 'artifacts/distill/gen_distilled.pt')

# Stage 3: held-out eval
from scipy.io import wavfile
os.makedirs('artifacts/distill/samples', exist_ok=True)
for i, f in enumerate(eval_f):
    x = whisper.load_audio(f)
    with torch.no_grad():
        y = istft(stft(x) + gen(stft(x), margin=MARGIN), len(x)).cpu().numpy()
    for name, a in [('clean', x), ('adv', y)]:
        a = a / max(1e-9, np.max(np.abs(a))) * 0.9
        wavfile.write(f'artifacts/distill/samples/{i}_{name}.wav', 16000,
                      (a * 32767).astype(np.int16))
    print('EVAL', i, 'REF:', text_of(f)[:80])
    for m in models:
        print('  clean:', m.transcribe(x)[:80]); print('  adv:  ', m.transcribe(y)[:80])
print('DONE')
