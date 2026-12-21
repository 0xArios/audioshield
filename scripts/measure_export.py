"""Final-file metrics + energy-matched random control (numpy/scipy, no torch)."""
from __future__ import annotations
import argparse, json
import numpy as np
from scipy import signal
from shield_common import read_audio, write_float_wav, rms, db_ratio, sha256_file, word_metrics, score_facts

def energy_matched_control(clean, processed, seed=2026):
    clean=np.asarray(clean,dtype=np.float32).reshape(-1); processed=np.asarray(processed,dtype=np.float32).reshape(-1)
    target=rms(processed.astype(np.float64)-clean.astype(np.float64))
    if target==0: return clean.copy()
    rng=np.random.default_rng(seed)
    f,t,Z=signal.stft(clean,fs=16000,nperseg=512,noverlap=512-160)
    mag=np.abs(Z); phase=rng.uniform(-np.pi,np.pi,mag.shape)
    R=mag*np.exp(1j*phase); R[0,:]=np.abs(R[0,:]); R[-1,:]=np.abs(R[-1,:])
    _,pert=signal.istft(R,fs=16000,nperseg=512,noverlap=512-160)
    pert=pert[:len(clean)].astype(np.float64)
    if len(pert)<len(clean): pert=np.pad(pert,(0,len(clean)-len(pert)))
    pert*=target/rms(pert)
    return (clean.astype(np.float64)+pert).astype(np.float32)

def file_metrics(clean_path, released_path, margin=0.25):
    c,csr=read_audio(clean_path); r,rsr=read_audio(released_path)
    if csr!=rsr or c.shape!=r.shape: raise ValueError("shape/sr mismatch")
    d=r.astype(np.float64)-c.astype(np.float64)
    return {"clean_sha256":sha256_file(clean_path),"released_sha256":sha256_file(released_path),
      "sample_rate":rsr,"frames":int(len(r)),"duration_seconds":len(r)/rsr,
      "clean_rms":rms(c),"released_rms":rms(r),"released_peak":float(np.max(np.abs(r))),
      "delta_rms_db_relative":db_ratio(rms(d),rms(c)),"margin":margin,
      "budget_is_inaudibility_proof":False}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("clean"); ap.add_argument("released")
    ap.add_argument("--margin",type=float,default=0.25); ap.add_argument("--control")
    ap.add_argument("--seed",type=int,default=2026); ap.add_argument("--report")
    ap.add_argument("--reference-text-file"); ap.add_argument("--hypothesis-text-file"); ap.add_argument("--facts-json")
    a=ap.parse_args(); rep={"released":file_metrics(a.clean,a.released,a.margin)}
    if a.control:
        c,_=read_audio(a.clean); r,_=read_audio(a.released)
        write_float_wav(a.control,energy_matched_control(c[:,0],r[:,0],a.seed),16000)
        rep["control"]=file_metrics(a.clean,a.control,a.margin)
    if a.reference_text_file and a.hypothesis_text_file:
        from pathlib import Path
        ref=Path(a.reference_text_file).read_text(encoding="utf-8"); hyp=Path(a.hypothesis_text_file).read_text(encoding="utf-8")
        rep["transcript"]=word_metrics(ref,hyp)
        if a.facts_json: rep["facts"]=score_facts(hyp,json.loads(Path(a.facts_json).read_text(encoding="utf-8")))
    print(json.dumps(rep,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
