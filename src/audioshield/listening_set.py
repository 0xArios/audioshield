"""v0.0.10: build a blinded listening set for an informal audibility check (no formal ABX panel needed --
this just removes the obvious bias of knowing which file is which while you listen).

For each sampled clip and each non-reference condition, writes a PAIR: the clean clip and that condition's
clip, both under RANDOM tokens (so file names don't give it away), shuffled left/right. A key.json maps
tokens back to (clip id, condition, slot) -- write it, but don't open it until after listening.
"""
from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ListeningPair:
    token_a: str
    token_b: str
    clip_id: str
    condition: str
    a_is_reference: bool    # True: token_a is the REFERENCE (clean) clip, token_b is `condition`'s clip


def _token(rng: random.Random) -> str:
    return "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))  # no 0/1/i/l/o: easy to say/type


def plan_pairs(clip_ids: list[str], conditions: list[str], seed: int = 0) -> list[ListeningPair]:
    """Pure planning (no file I/O, so this half is trivially unit-testable): one pair per (clip, condition),
    reference side (A/B) and both tokens randomised, in a shuffled overall order."""
    rng = random.Random(seed)
    seen: set[str] = set()

    def new_token() -> str:
        t = _token(rng)
        while t in seen:
            t = _token(rng)
        seen.add(t)
        return t

    pairs = [ListeningPair(new_token(), new_token(), cid, cond, rng.random() < 0.5)
             for cid in clip_ids for cond in conditions]
    rng.shuffle(pairs)
    return pairs


def write_listening_set(pairs: list[ListeningPair], reference_dir, cond_dirs: dict[str, str], out_dir,
                        ext: str = "wav") -> dict:
    """reference_dir: folder with <clip_id>.<ext> (the clean audio). cond_dirs: {condition: folder} with the
    same naming. Copies files (no re-encoding) into out_dir/pairs/<token>.<ext>, writes out_dir/key.json
    (DON'T open until after listening) and out_dir/listening_sheet.md (a blank form: token pairs only, no
    labels) for notes."""
    out = Path(out_dir)
    pdir = out / "pairs"
    pdir.mkdir(parents=True, exist_ok=True)
    key = []
    for p in pairs:
        ref = Path(reference_dir) / f"{p.clip_id}.{ext}"
        test = Path(cond_dirs[p.condition]) / f"{p.clip_id}.{ext}"
        a_src, b_src = (ref, test) if p.a_is_reference else (test, ref)
        shutil.copyfile(a_src, pdir / f"{p.token_a}.{ext}")
        shutil.copyfile(b_src, pdir / f"{p.token_b}.{ext}")
        key.append({"clip_id": p.clip_id, "condition": p.condition, "token_a": p.token_a, "token_b": p.token_b,
                    "a_is_reference": p.a_is_reference})
    (out / "key.json").write_text(json.dumps(key, indent=2))
    sheet = ["# Listening sheet (fill in; do NOT open key.json until you're done)", "",
             "For each row: play both files. Can you tell them apart? If so, which sounds worse / more processed?", ""]
    for p in pairs:
        sheet.append(f"- [ ] {p.token_a} vs {p.token_b} -- same? ___  worse one: ___  notes: ___")
    (out / "listening_sheet.md").write_text("\n".join(sheet) + "\n")
    return {"n_pairs": len(pairs), "out_dir": str(out)}


def score_listening_set(out_dir, answers: list[dict]) -> dict:
    """Self-score AFTER filling in the sheet: answers = [{"token_a":..., "token_b":..., "could_tell_apart": bool,
    "worse_token": str|None}, ...] (worse_token: which of token_a/token_b sounded worse, if could_tell_apart).
    Cross-references key.json: per condition, how often the listener (a) could tell the pair apart at all, and
    (b) correctly identified the PROTECTED clip (not the reference) as the worse one, when they could tell."""
    key = {(k["token_a"], k["token_b"]): k for k in json.loads((Path(out_dir) / "key.json").read_text())}
    by_cond: dict[str, dict] = {}
    for ans in answers:
        pair = (ans["token_a"], ans["token_b"])
        k = key.get(pair) or key.get((pair[1], pair[0]))
        if k is None:
            raise KeyError(f"no such pair in key.json: {pair}")
        protected_token = k["token_b"] if k["a_is_reference"] else k["token_a"]
        d = by_cond.setdefault(k["condition"], {"n": 0, "told_apart": 0, "correctly_flagged_protected": 0})
        d["n"] += 1
        if ans.get("could_tell_apart"):
            d["told_apart"] += 1
            if ans.get("worse_token") == protected_token:
                d["correctly_flagged_protected"] += 1
    out = {}
    for cond, d in by_cond.items():
        out[cond] = {**d,
                    "told_apart_rate": d["told_apart"] / d["n"],
                    "correctly_flagged_rate": (d["correctly_flagged_protected"] / d["told_apart"]
                                               if d["told_apart"] else None)}
    return out
