"""12-clip kill-test decision harness. Thresholds from Astra verdict."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from shield_common import rms
def matched_pair(x,y):
    x=np.asarray(x,dtype=np.float64).reshape(-1); y=np.asarray(y,dtype=np.float64).reshape(-1)
    target=min(rms(x),rms(y))
    def scale(v):
        r=rms(v); v=v*(target/r) if r else v
        peak=np.max(np.abs(v))
        if peak>0.95: v=v*(0.95/peak)
        return v.astype(np.float32)
    a,b=scale(x),scale(y)
    # re-match after peak limiting
    t=min(rms(a),rms(b)); a=(a*(t/rms(a))).astype(np.float32); b=(b*(t/rms(b))).astype(np.float32)
    return a,b
def decide(owner,human,machine,model):
    reasons=[]
    if not owner.get("owner_approved"): reasons.append("owner veto")
    if owner.get("processed_rejected",0)>2: reasons.append("owner rejected >2/12")
    if machine["processed"]["fact_recall"]>=0.90: reasons.append("strong ASR key-fact recovery >=90%")
    human_loss=human["clean"]["fact_recall"]-human["processed"]["fact_recall"]
    if human_loss>0.05: reasons.append("human fact loss >5pp")
    if reasons: return {"verdict":"KILL_BROAD_PROTECTION_CLAIM","reasons":reasons}
    machine_loss=machine["clean"]["fact_recall"]-machine["processed"]["fact_recall"]
    if machine_loss>=0.30 and model.get("held_out_declared") and model.get("strong_model_declared"):
        return {"verdict":"ADVANCE_TO_LARGER_STUDY","reasons":[]}
    return {"verdict":"INCONCLUSIVE","reasons":[]}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("manifest"); a=ap.parse_args()
    m=json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    print(json.dumps(decide(m["owner"],m["human"],m["machine"],m["model"]),indent=2))
if __name__=="__main__": main()
