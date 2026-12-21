"""Local reviewed interval redaction v1. Manual intervals + optional term detection
on supplied word timestamps JSON. No ASR download, no tracking."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from shield_common import read_audio, write_float_wav, write_json, read_json, sha256_file, normalize_text, tokens

def interval_to_samples(start,end,sr,frames,padding_ms=0.0):
    if not all(math.isfinite(float(v)) for v in (start,end,padding_ms)): raise ValueError("finite")
    dur=frames/sr
    if start<0 or end<=start or end>dur: raise ValueError("outside")
    if padding_ms<0: raise ValueError("padding")
    p=padding_ms/1000
    first=max(0,math.floor((start-p)*sr)); last=min(frames,math.ceil((end+p)*sr))
    if last<=first: raise ValueError("empty")
    return first,last
def merge_intervals(iv):
    if not iv: return []
    o=sorted(iv); m=[list(o[0])]
    for s,e in o[1:]:
        if s<=m[-1][1]: m[-1][1]=max(m[-1][1],e)
        else: m.append([s,e])
    return [(int(a),int(b)) for a,b in m]
def render_audio(audio,sr,intervals,config):
    out=np.array(audio,dtype=np.float32,copy=True)
    if out.ndim==1: out=out[:,None]
    effect=config.get("effect","silence")
    for s,e in merge_intervals(intervals):
        if effect=="silence": out[s:e,:]=0.0
        elif effect=="tone":
            pos=np.arange(s,e,dtype=np.float64); amp=10**(float(config.get("tone_dbfs",-18))/20)
            tone=amp*np.sin(2*np.pi*float(config.get("tone_hz",880))*pos/sr)
            fade=min((e-s)//2,max(1,int(round(0.005*sr))))
            if fade>1:
                ramp=np.linspace(0,1,fade); tone[:fade]*=ramp; tone[-fade:]*=ramp[::-1]
            out[s:e,:]=tone[:,None].astype(np.float32)
        else: raise ValueError(effect)
    return out
def verify_render(orig,out,sr,intervals,config):
    exp=render_audio(orig,sr,intervals,config)
    if not np.array_equal(out,exp): raise RuntimeError("render mismatch")
    mask=np.zeros(len(orig),bool)
    for s,e in merge_intervals(intervals): mask[s:e]=True
    if not np.array_equal(out[~mask],orig[~mask]): raise RuntimeError("unselected changed")
    return {"frames":int(len(orig)),"redacted_frames":int(mask.sum()),"unselected_samples_unchanged":True}
def detect_candidates(words,manual_terms,duration):
    sug=[]; norm=[normalize_text(w["text"]) for w in words]
    for term in manual_terms:
        tt=tokens(term); w=len(tt)
        for i in range(len(words)-w+1):
            if norm[i:i+w]==tt:
                sug.append({"id":f"S{len(sug)+1}","start":words[i]["start"],"end":words[i+w-1]["end"],"kind":"manual_term","matched_text":term,"decision":"pending"})
    for i,word in enumerate(words):
        raw=str(word["text"])
        if any(c.isdigit() for c in raw):
            sug.append({"id":f"S{len(sug)+1}","start":word["start"],"end":word["end"],"kind":"number","matched_text":raw,"decision":"pending"})
    return sug
def canonical_hash(v): return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def approved_intervals(review):
    rev=review.get("reviewer",{})
    for k in ("listened_to_original","checked_all_sensitive_content","understands_detection_can_miss_content"):
        if rev.get(k) is not True: raise ValueError(f"reviewer declaration missing: {k}")
    sel=[]
    for s in review.get("suggestions",[]):
        if s.get("decision")=="pending": raise ValueError("pending suggestion")
        if s.get("decision")=="redact": sel.append((float(s["start"]),float(s["end"])))
    for m in review.get("manual_intervals",[]): sel.append((float(m["start"]),float(m["end"])))
    if not sel: raise ValueError("no redactions selected")
    src=review["source"]; cfg=review["config"]
    return merge_intervals([interval_to_samples(s,e,int(src["sample_rate"]),int(src["frames"]),float(cfg.get("padding_ms",0))) for s,e in sel])
def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("review"); r.add_argument("input"); r.add_argument("--work",required=True)
    r.add_argument("--effect",choices=["silence","tone"],default="silence"); r.add_argument("--padding-ms",type=float,default=50)
    r.add_argument("--words-json"); r.add_argument("--terms")
    a=sub.add_parser("apply"); a.add_argument("--work",required=True); a.add_argument("--output",required=True)
    a.add_argument("--listened-to-preview",action="store_true")
    args=ap.parse_args()
    if args.cmd=="review":
        audio,sr=read_audio(args.input); work=Path(args.work); work.mkdir(parents=True,exist_ok=True)
        words=json.loads(Path(args.words_json).read_text(encoding="utf-8")) if args.words_json else []
        terms=[l.strip() for l in Path(args.terms).read_text(encoding="utf-8").splitlines() if l.strip()] if args.terms else []
        review={"schema":"audio-shield-review-v1","source":{"path":str(Path(args.input).resolve()),"sha256":sha256_file(args.input),"sample_rate":sr,"frames":int(len(audio)),"channels":int(audio.shape[1])},
          "config":{"effect":args.effect,"padding_ms":args.padding_ms,"tone_hz":880,"tone_dbfs":-18},
          "suggestions":detect_candidates(words,terms,len(audio)/sr),"manual_intervals":[],
          "reviewer":{"listened_to_original":False,"checked_all_sensitive_content":False,"understands_detection_can_miss_content":False}}
        write_json(work/"review.json",review); print(f"review: {work/'review.json'} suggestions={len(review['suggestions'])}")
    else:
        if not args.listened_to_preview: raise SystemExit("pass --listened-to-preview after listening")
        work=Path(args.work); review=read_json(work/"review.json")
        if sha256_file(review["source"]["path"])!=review["source"]["sha256"]: raise SystemExit("source changed")
        audio,sr=read_audio(review["source"]["path"]); iv=approved_intervals(review)
        out=render_audio(audio,sr,iv,review["config"]); verify_render(audio,out,sr,iv,review["config"])
        write_float_wav(args.output,out,sr)
        rel,rsr=read_audio(args.output); verify_render(audio,rel,rsr,iv,review["config"])
        print(f"released {args.output} sha256={sha256_file(args.output)}")
if __name__=="__main__": main()
