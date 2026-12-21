import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from shield_common import write_float_wav, read_audio, word_metrics, score_facts, normalize_text, rms
from measure_export import energy_matched_control, file_metrics
from redact import interval_to_samples, merge_intervals, render_audio, verify_render, approved_intervals
from kill_test import decide, matched_pair

def audio(sr=16000):
    t=np.arange(sr)/sr; return (0.2*np.sin(2*np.pi*220*t)).astype(np.float32)
def test_roundtrip_no_normalize(tmp_path):
    x=audio()*0.5; p=tmp_path/"a.wav"; write_float_wav(p,x,16000)
    y,sr=read_audio(p); assert sr==16000 and np.array_equal(y[:,0],x)
def test_wer_insertions():
    r=word_metrics("one two three","one two three four five six seven eight")
    assert r["wer"]>1 and r["aligned_word_recall"]==1.0
def test_facts():
    r=score_facts("Alice Morgan did not pay five hundred",[{"id":"p","kind":"entity","aliases":["Alice Morgan"]},{"id":"n","kind":"number","aliases":["500","five hundred"]}])
    assert r["recall"]==1.0
def test_control_energy():
    x=audio(); y=(x+np.random.default_rng(1).normal(0,0.01,len(x))).astype(np.float32)
    c=energy_matched_control(x,y,seed=7)
    assert abs(rms(c-x)-rms(y-x))<1e-5
def test_file_metrics(tmp_path):
    x=audio(); write_float_wav(tmp_path/"c.wav",x,16000); write_float_wav(tmp_path/"r.wav",(x*0.9).astype(np.float32),16000)
    m=file_metrics(tmp_path/"c.wav",tmp_path/"r.wav"); assert abs(m["delta_rms_db_relative"]+20)<0.01
def test_redact_silence():
    x=np.stack([audio(),audio()*0.5],axis=1); cfg={"effect":"silence"}
    out=render_audio(x,16000,[(1000,3200)],cfg)
    assert np.all(out[1000:3200]==0); verify_render(x,out,16000,[(1000,3200)],cfg)
def test_intervals():
    assert merge_intervals([(10,20),(15,30),(30,40)])==[(10,40)]
    assert interval_to_samples(0.1,0.2,16000,16000,0)==(1600,3200)
def test_approved_blocks_pending():
    review={"source":{"sample_rate":16000,"frames":16000},"config":{"padding_ms":0},
      "suggestions":[{"id":"S1","start":0.1,"end":0.2,"decision":"pending"}],"manual_intervals":[],
      "reviewer":{"listened_to_original":True,"checked_all_sensitive_content":True,"understands_detection_can_miss_content":True}}
    try:
        approved_intervals(review); assert False
    except ValueError: pass
def test_kill_decision():
    owner={"owner_approved":True,"processed_rejected":0}
    human={"clean":{"fact_recall":1},"processed":{"fact_recall":1}}
    machine={"clean":{"fact_recall":1},"processed":{"fact_recall":0.95}}
    assert decide(owner,human,machine,{})["verdict"]=="KILL_BROAD_PROTECTION_CLAIM"
def test_matched_pair():
    a,b=matched_pair(audio(),audio()*0.5); assert abs(rms(a)-rms(b))<1e-6
def test_normalize_arabic_digits():
    assert normalize_text("١٢٣")== "123"
