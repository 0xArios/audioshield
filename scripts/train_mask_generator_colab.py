"""Train mask-conditioned generator on Colab T4. Ensemble tiny+base CE."""
import glob, os, random, sys
import numpy as np, torch, whisper
sys.path.insert(0, 'audioshield/src')
from audioshield.psycho.generator import MaskGenerator
from audioshield.models.whisper_asr import WhisperASR

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, flush=True)
files = sorted(glob.glob('data/LibriSpeech/test-clean/*/*/*.flac'))
random.Random(0).shuffle(files)
train_f, eval_f = files[200:], files[:50]

def text_of(f):
    base = os.path.basename(f).replace('.flac', '')
    for line in open(glob.glob(os.path.dirname(f) + '/*.trans.txt')[0]):
        if line.startswith(base):
            return line[len(base):].strip().capitalize()

def load(f, secs=4):
    x = whisper.load_audio(f)
    n = secs * 16000
    if len(x) > n:
        s = random.randint(0, len(x) - n); x = x[s:s + n]
    return np.pad(x, (0, max(0, n - len(x))))

win = torch.hann_window(512).to(dev)
def adv(gen, x_np, margin=0.25):
    X = torch.stft(torch.tensor(x_np).to(dev), 512, 160, window=win, return_complex=True)
    return torch.istft(X + gen(X, margin=margin), 512, 160, window=win, length=len(x_np))

gen = MaskGenerator().to(dev)
opt = torch.optim.Adam(gen.parameters(), lr=1e-3)
models = [WhisperASR('tiny.en', device=dev), WhisperASR('base.en', device=dev)]
os.makedirs('artifacts/maskgen', exist_ok=True)
for step in range(2000):
    loss = 0
    for f in random.sample(train_f, 2):
        y = adv(gen, load(f))
        for m in models:
            loss = loss - m.ce_loss(y, text_of(f))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
    if step % 100 == 0:
        print(step, 'negCE', round(float(loss.detach()), 3), flush=True)
        torch.save(gen.state_dict(), 'artifacts/maskgen/gen.pt')
torch.save(gen.state_dict(), 'artifacts/maskgen/gen.pt')
# eval held-out
from scipy.io import wavfile
os.makedirs('artifacts/maskgen/samples', exist_ok=True)
for i, f in enumerate(eval_f[:10]):
    x = whisper.load_audio(f)
    with torch.no_grad():
        y = adv(gen, x).cpu().numpy()
    for name, a in [('clean', x), ('adv', y)]:
        a = a / max(1e-9, np.max(np.abs(a))) * 0.9
        wavfile.write(f'artifacts/maskgen/samples/{i}_{name}.wav', 16000, (a * 32767).astype(np.int16))
    print('EVAL', i, 'REF:', text_of(f)[:80])
    for m in models:
        print('  clean:', m.transcribe(x)[:80]); print('  adv:  ', m.transcribe(y)[:80])
print('DONE')
