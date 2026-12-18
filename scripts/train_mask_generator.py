import os,sys,glob, numpy as np, torch, whisper
os.environ['OMP_NUM_THREADS']='1'; torch.set_num_threads(1)
sys.path.insert(0,'/home/hatch/workspace/audioshield-repo/src')
from audioshield.psycho.generator import MaskGenerator
from audioshield.models.whisper_asr import WhisperASR
files=sorted(glob.glob('/home/hatch/workspace/audioshield-run/audioshield/data/LibriSpeech/test-clean/*/*/*.flac'))[:8]
# transcripts from .trans.txt
def text_of(f):
    d=os.path.dirname(f); base=os.path.basename(f).replace('.flac','')
    for line in open(glob.glob(d+'/*.trans.txt')[0]):
        if line.startswith(base): return line[len(base):].strip().capitalize()
clips=[(whisper.load_audio(f)[:64000],text_of(f)) for f in files]
win=torch.hann_window(512)
def adv_wave(gen,x):
    X=torch.stft(torch.tensor(x),512,160,window=win,return_complex=True)
    D=gen(X)
    return torch.istft(X+D,512,160,window=win,length=len(x))
gen=MaskGenerator(); opt=torch.optim.Adam(gen.parameters(),lr=1e-3)
m=WhisperASR('tiny.en',device='cpu')
for step in range(30):
    x,t=clips[step%len(clips)]
    y=adv_wave(gen,x)
    ce=m.ce_loss(y,t); loss=-ce
    opt.zero_grad(); loss.backward(); opt.step()
    if step%5==0: print(step,'ce',round(float(ce.detach()),3),flush=True)
torch.save(gen.state_dict(),'/tmp/maskgen_smoke.pt')
with torch.no_grad():
    for x,t in clips[:3]:
        y=adv_wave(gen,x).numpy()
        print('REF:',t[:70]); print('ADV:',m.transcribe(y)[:90])
