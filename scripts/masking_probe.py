import os,sys, numpy as np, torch, whisper
os.environ['OMP_NUM_THREADS']='1'; torch.set_num_threads(1)
sys.path.insert(0,'/home/hatch/workspace/audioshield-run/v010/audioshield/src')
from audioshield.models.whisper_asr import WhisperASR
x=whisper.load_audio('/home/hatch/workspace/goals/audio-shield/files/gated_samples/clean.wav')[:96000]
text="The night was spent in packing up and writing letters for Philip would not take such an important step"
sr=16000; nfft=512; hop=160
win=torch.hann_window(nfft)
X=torch.stft(torch.tensor(x),nfft,hop,window=win,return_complex=True)
mag=X.abs()
freqs=torch.fft.rfftfreq(nfft,1/sr)
bark=13*torch.atan(0.00076*freqs)+3.5*torch.atan((freqs/7500)**2)
# spreading: threshold from band energy, simplified Johnston
nb=24; edges=torch.linspace(0,24,nb+1)
band_e=torch.zeros(nb,mag.shape[1])
for b in range(nb):
    m=(bark>=edges[b])&(bark<edges[b+1])
    if m.any(): band_e[b]= (mag[m]**2).sum(0)
# spreading function dB
thr_band=torch.zeros_like(band_e)
for b in range(nb):
    dz=torch.arange(nb)-b
    spread=torch.where(dz>=0,-17*dz,-6*(-dz))  # dB, asymmetric upward masking stronger
    thr_band[b]= (band_e * 10**(spread[:,None]/10)).sum(0)
thr=torch.zeros_like(mag)
for b in range(nb):
    m=(bark>=edges[b])&(bark<edges[b+1])
    if m.any(): thr[m]= torch.sqrt(thr_band[b]/m.sum())[None,:]
import sys; thr=thr*float(sys.argv[1])
print('thr/mag median',float((thr/(mag+1e-9)).median()))
def synth(D):
    y=torch.istft(X+D,nfft,hop,window=win,length=len(x))
    return y
from scipy.io import wavfile
def save(name,y):
    y=np.asarray(y,dtype=np.float32); y=y/max(1e-9,np.max(np.abs(y)))*0.9
    wavfile.write(f'/home/hatch/workspace/goals/audio-shield/files/{name}.wav',16000,(y*32767).astype(np.int16)); return y
m=WhisperASR('tiny.en',device='cpu'); mb=WhisperASR('base.en',device='cpu')
# random control at threshold
g=torch.Generator().manual_seed(0)
Dr=torch.randn(X.shape,generator=g)+1j*torch.randn(X.shape,generator=g)
Dr=Dr/Dr.abs()*thr*torch.rand(X.shape,generator=g)
with torch.no_grad(): yr=synth(Dr).numpy()
print('random tiny:',m.transcribe(save('mask_random_{sys.argv[1]}',yr)))
# optimized
D=torch.zeros_like(X,requires_grad=True)
for step in range(80):
    y=synth(D)
    ce=m.ce_loss(y,text); loss=-ce
    loss.backward()
    with torch.no_grad():
        D -= 0.3*thr*torch.exp(1j*torch.angle(D.grad))
        over=D.abs()>thr
        D[over]=D[over]/D[over].abs()*thr[over]
    D.grad=None
    if step%20==0: print(step,'ce',float(ce.detach()),flush=True)
with torch.no_grad(): yo=synth(D).numpy()
yy=save('mask_opt_{sys.argv[1]}',yo)
print('opt tiny:',m.transcribe(yy)); print('opt base:',mb.transcribe(yy))
print('delta rms db rel',20*np.log10(np.std(yo-x)/np.std(x)))
