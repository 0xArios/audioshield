"""Shared measurement/redaction helpers (Astra pivot, Muse implementation).
No peak normalization, float32 WAV, final-file metrics, fact recall."""
from __future__ import annotations
import hashlib, json, math, re, unicodedata
from pathlib import Path
import numpy as np
from scipy.io import wavfile

def sha256_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_audio(p):
    sr, x = wavfile.read(str(p))
    if x.dtype == np.int16: x = x.astype(np.float32)/32768.0
    elif x.dtype == np.int32: x = x.astype(np.float32)/2147483648.0
    else: x = x.astype(np.float32)
    if x.ndim == 1: x = x[:, None]
    if not np.all(np.isfinite(x)): raise ValueError("non-finite")
    return np.ascontiguousarray(x), int(sr)
def write_float_wav(p, audio, sr, overwrite=False):
    p = Path(p)
    if p.exists() and not overwrite: raise FileExistsError(p)
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1: x = x[:, None]
    if not np.all(np.isfinite(x)): raise ValueError("non-finite")
    if np.max(np.abs(x)) > 1.0: raise ValueError("peak>1 refusing normalize/clip")
    p.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(p), int(sr), x)
    return p
def rms(x): x=np.asarray(x,dtype=np.float64); return float(np.sqrt(np.mean(x*x))) if x.size else 0.0
def db_ratio(a,b): return 20*math.log10(a/b) if a>0 and b>0 else None
_AR=str.maketrans("٠١٢٣٤٥٦٧٨٩","0123456789")
def normalize_text(t):
    v=unicodedata.normalize("NFKC",str(t)).translate(_AR).casefold()
    return re.sub(r"\s+"," ",re.sub(r"[^\w']+"," ",v,flags=re.UNICODE)).strip()
def tokens(t): n=normalize_text(t); return n.split() if n else []
def word_metrics(ref,hyp):
    r,h=tokens(ref),tokens(hyp)
    prev=[(j,0,0,j,0) for j in range(len(h)+1)]
    for i,rw in enumerate(r,1):
        cur=[(i,0,i,0,0)]
        for j,hw in enumerate(h,1):
            d,dl,ins=prev[j-1],prev[j],cur[j-1]
            diag=(d[0],d[1],d[2],d[3],d[4]+1) if rw==hw else (d[0]+1,d[1]+1,d[2],d[3],d[4])
            cur.append(min((diag,(dl[0]+1,dl[1],dl[2]+1,dl[3],dl[4]),(ins[0]+1,ins[1],ins[2],ins[3]+1,ins[4])),key=lambda v:v[0]))
        prev=cur
    dist,s,d,i,c=prev[-1]; den=max(1,len(r))
    return {"reference_words":len(r),"hypothesis_words":len(h),"substitutions":s,"deletions":d,"insertions":i,"correct_aligned_words":c,"wer":dist/den,"insertion_rate":i/den,"aligned_word_recall":c/den if r else None}
def phrase_present(ph,tr):
    n=normalize_text(ph); return bool(n) and f" {n} " in f" {normalize_text(tr)} "
def score_facts(tr,facts):
    det=[]; kinds={}
    for f in facts:
        al=[str(a) for a in f.get("aliases",[]) if str(a).strip()]
        if not al: raise ValueError("fact no aliases")
        m=next((a for a in al if phrase_present(a,tr)),None); k=str(f.get("kind","other"))
        det.append({"id":str(f.get("id","")),"kind":k,"recovered":m is not None,"matched_alias":m})
        b=kinds.setdefault(k,{"recovered":0,"total":0}); b["total"]+=1; b["recovered"]+=int(m is not None)
    for b in kinds.values(): b["recall"]=b["recovered"]/b["total"]
    rec=sum(d["recovered"] for d in det)
    return {"recovered":rec,"total":len(det),"recall":rec/len(det) if det else None,"all_recovered":bool(det and rec==len(det)),"by_kind":kinds,"details":det}
def write_json(p,v,overwrite=False):
    p=Path(p)
    if p.exists() and not overwrite: raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); return p
def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
