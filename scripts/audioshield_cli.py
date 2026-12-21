#!/usr/bin/env python3
"""audioshield CLI: redact | measure | facts | kill-decide | protect-info
Functional local tool. No tracking, no upload, human review gate for redaction."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from shield_common import read_audio, write_float_wav, sha256_file, word_metrics, score_facts
from measure_export import file_metrics, energy_matched_control
from redact import render_audio, verify_render, interval_to_samples, merge_intervals, detect_candidates
from kill_test import decide

def parse_intervals(spec, sr, frames, padding_ms):
    out=[]
    for part in spec.split(","):
        s,e=part.split("-"); out.append(interval_to_samples(float(s),float(e),sr,frames,padding_ms))
    return merge_intervals(out)

def main():
    ap=argparse.ArgumentParser(prog="audioshield", description="Local reviewed redaction + honest measurement. Not confidentiality.")
    sub=ap.add_subparsers(dest="cmd", required=True)
    r=sub.add_parser("redact", help="Replace intervals (seconds, e.g. 1.2-2.5,4-5) with silence/tone")
    r.add_argument("input"); r.add_argument("-o","--output",required=True)
    r.add_argument("--intervals",required=True); r.add_argument("--effect",choices=["silence","tone"],default="silence")
    r.add_argument("--padding-ms",type=float,default=50); r.add_argument("--force",action="store_true")
    m=sub.add_parser("measure", help="Final-file metrics clean vs processed")
    m.add_argument("clean"); m.add_argument("processed"); m.add_argument("--control")
    f=sub.add_parser("facts", help="Key-fact recall of a transcript")
    f.add_argument("--transcript",required=True); f.add_argument("--facts-json",required=True)
    f.add_argument("--reference")
    k=sub.add_parser("kill-decide", help="12-clip kill-test decision from summary JSON")
    k.add_argument("summary")
    s=sub.add_parser("suggest", help="Suggest sensitive intervals from word timestamps JSON")
    s.add_argument("--words-json",required=True); s.add_argument("--terms"); s.add_argument("--duration",type=float,required=True)
    a=ap.parse_args()
    if a.cmd=="redact":
        audio,sr=read_audio(a.input); iv=parse_intervals(a.intervals,sr,len(audio),a.padding_ms)
        cfg={"effect":a.effect,"tone_hz":880,"tone_dbfs":-18}
        out=render_audio(audio,sr,iv,cfg); verify_render(audio,out,sr,iv,cfg)
        write_float_wav(a.output,out,sr,overwrite=a.force)
        rel,rsr=read_audio(a.output); verify_render(audio,rel,rsr,iv,cfg)
        print(json.dumps({"output":a.output,"sha256":sha256_file(a.output),"intervals":iv,"verified":True},indent=2))
    elif a.cmd=="measure":
        rep={"released":file_metrics(a.clean,a.processed)}
        if a.control:
            c,_=read_audio(a.clean); p,sr=read_audio(a.processed)
            ctrl=energy_matched_control(c[:,0],p[:,0])
            import numpy as np
            if np.max(np.abs(ctrl))>1.0: print("WARNING control peak>1, excluded from listening",file=sys.stderr)
            else: write_float_wav(a.control,ctrl,sr)
            rep["control"]=file_metrics(a.clean,a.control)
        print(json.dumps(rep,indent=2))
    elif a.cmd=="facts":
        tr=Path(a.transcript).read_text(encoding="utf-8"); facts=json.loads(Path(a.facts_json).read_text(encoding="utf-8"))
        rep={"facts":score_facts(tr,facts)}
        if a.reference: rep["wer"]=word_metrics(Path(a.reference).read_text(encoding="utf-8"),tr)
        print(json.dumps(rep,ensure_ascii=False,indent=2))
    elif a.cmd=="kill-decide":
        m=json.loads(Path(a.summary).read_text(encoding="utf-8"))
        print(json.dumps(decide(m["owner"],m["human"],m["machine"],m.get("model",{})),indent=2))
    elif a.cmd=="suggest":
        words=json.loads(Path(a.words_json).read_text(encoding="utf-8"))
        terms=[l.strip() for l in Path(a.terms).read_text(encoding="utf-8").splitlines() if l.strip()] if a.terms else []
        print(json.dumps(detect_candidates(words,terms,a.duration),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
