from __future__ import annotations

import gc
import hashlib
import json
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.manifest import Record
from ..io import load_audio
from ..metrics.paired import paired_markdown, paired_table
from ..metrics.quality import linf, pesq_score, snr_db, stoi_score
from ..metrics.wer import corpus_scores, counts_words
from ..models.registry import load_model
from ..textnorm import get_normalizer
from ..transforms import apply_defense


@dataclass
class Condition:
    name: str
    audio_dir: str | None = None   # None -> original manifest audio
    defense: str | None = None     # transform spec applied before the model


def parse_condition(s: str) -> Condition:
    """NAME[=DIR][@DEFENSE]  e.g. clean | clean@mp3_128k | b1_snr30=artifacts/audio/b1_snr30@resample8k"""
    defense = None
    if "@" in s:
        s, defense = s.split("@", 1)
    name, _, d = s.partition("=")
    return Condition(name + (f"@{defense}" if defense else ""), d or None, defense)


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _load(rec: Record, cond: Condition, seed: int) -> np.ndarray:
    p = Path(cond.audio_dir) / f"{rec.id}.wav" if cond.audio_dir else Path(rec.path)
    x = load_audio(p)
    if cond.defense:
        rng = np.random.default_rng((zlib.crc32(rec.id.encode()) ^ seed) & 0xFFFFFFFF)
        x = apply_defense(x, cond.defense, rng)
    return x


def _fingerprint(rec: Record, cond: Condition, seed: int) -> str:
    """Identity of what the model will hear: source file bytes + defense + seed. A re-generated delta (same
    file names, new bytes) therefore invalidates the cached transcript."""
    p = Path(cond.audio_dir) / f"{rec.id}.wav" if cond.audio_dir else Path(rec.path)
    h = hashlib.sha1(p.read_bytes())
    h.update(f"|{cond.defense}|{seed}".encode())
    return h.hexdigest()[:16]


def _transcribe_cached(model, recs, cond, cache: Path, seed: int, log) -> dict[str, str]:
    fps = {r.id: _fingerprint(r, cond, seed) for r in recs}
    done: dict[str, str] = {}
    stale = 0
    if cache.exists():
        for line in cache.read_text().splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o["id"] not in fps:
                continue
            # legacy lines (no fp) are trusted only for original, unmodified manifest audio
            ok = o["fp"] == fps[o["id"]] if "fp" in o else cond.audio_dir is None
            if ok:
                done[o["id"]] = o["hyp"]
            else:
                stale += 1
    if stale:
        log(f"    [cache] ignored {stale} stale transcript(s) (audio changed since they were computed)")
    todo = [r for r in recs if r.id not in done]
    with open(cache, "a") as f:
        for i, r in enumerate(todo):
            done[r.id] = model.transcribe(_load(r, cond, seed))
            f.write(json.dumps({"id": r.id, "hyp": done[r.id], "fp": fps[r.id]}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                log(f"    {i + 1}/{len(todo)}")
    return done


def quality_stats(recs, cond: Condition, with_stoi: bool = False, with_pesq: bool = False) -> dict:
    """SNR / L-inf (and STOI / PESQ if the optional libs are installed) of an attacked condition vs the
    original audio. PESQ (ITU-T P.862, "wb" mode here) correlates with human MOS better than STOI alone, which
    was built for intelligibility, not perceived quality/annoyance -- the two can disagree (a delta can stay
    intelligible under STOI's measure while still sounding unpleasant, which is exactly the audibility question
    that matters once WER has already moved a lot). Both are rough automated proxies; neither replaces ears."""
    snrs, linfs, stois, pesqs = [], [], [], []
    for r in recs:
        c, a = load_audio(r.path), load_audio(Path(cond.audio_dir) / f"{r.id}.wav")
        snrs.append(snr_db(c, a))
        linfs.append(linf(c, a))
        if with_stoi and (s := stoi_score(c, a)) is not None:
            stois.append(s)
        if with_pesq and (p := pesq_score(c, a)) is not None:
            pesqs.append(p)
    out = {"snr_db": float(np.mean(snrs)), "linf_max": float(np.max(linfs))}
    if stois:
        out["stoi"] = float(np.mean(stois))
    if pesqs:
        out["pesq"] = float(np.mean(pesqs))
    return out


def _free():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _md_table(rows, models, conds, norm_name) -> str:
    by = {(r["model"], r["condition"]): r for r in rows}
    has_pesq = any("pesq" in r for r in rows)
    has_stoi = any("stoi" in r for r in rows)
    extra_head = ("STOI | " if has_stoi else "") + ("PESQ | " if has_pesq else "")
    head = ("| condition | SNR dB | " + extra_head + " | ".join(models) + " |\n|---|---|"
            + ("---|" if has_stoi else "") + ("---|" if has_pesq else "") + "---|" * len(models) + "\n")
    body = ""
    for c in conds:
        q = next((by[(m, c)] for m in models if (m, c) in by and "snr_db" in by[(m, c)]), None)
        snr = f"{q['snr_db']:.1f}" if q else "-"
        extra = (f"{q['stoi']:.3f} | " if has_stoi and q and "stoi" in q else ("- | " if has_stoi else ""))
        extra += (f"{q['pesq']:.2f} | " if has_pesq and q and "pesq" in q else ("- | " if has_pesq else ""))
        cells = []
        for m in models:
            r = by[(m, c)]
            cells.append(f"{r['wer'] * 100:.1f}% [{r['wer_lo'] * 100:.0f}-{r['wer_hi'] * 100:.0f}]")
        body += f"| {c} | {snr} | " + extra + " | ".join(cells) + " |\n"
    note = " PESQ (ITU-T P.862, wb): ~4.5 near-transparent, ~1 very annoying -- a rough MOS proxy, not a substitute for ears." if has_pesq else ""
    return f"WER (corpus-level, 95% bootstrap CI). Normaliser: `{norm_name}`.{note}\n\n" + head + body


def write_paired(per_utt: list[dict], out: Path, baseline: str, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """paired.csv / paired.md next to summary.* (skipped silently when the baseline condition is absent)."""
    prows = paired_table(per_utt, baseline, n_boot=max(n_boot, 1000), seed=seed)
    if not prows:
        return []
    cols = list(prows[0])
    with open(out / "paired.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        f.writelines(",".join(str(r[c]) for c in cols) + "\n" for r in prows)
    (out / "paired.md").write_text(paired_markdown(prows))
    return prows


def run_eval(records: list[Record], conditions: list[Condition], models: list[str], out_dir, *,
             device=None, normalizer="auto", n_boot=1000, seed=0, quality=False, stoi=False, pesq=False,
             baseline="clean", loader=load_model, log=print) -> list[dict]:
    out = Path(out_dir)
    (out / "hyps").mkdir(parents=True, exist_ok=True)
    norm_name, norm = get_normalizer(normalizer)
    qs = {c.name: quality_stats(records, c, stoi, pesq) for c in conditions
          if quality and c.audio_dir and not c.defense}
    rows, per_utt = [], []
    for mname in models:
        log(f"[model] {mname}")
        model = loader(mname, device)
        for cond in conditions:
            log(f"  [cond] {cond.name}")
            hyps = _transcribe_cached(model, records, cond,
                                      out / "hyps" / f"{_safe(cond.name)}__{_safe(mname)}.jsonl", seed, log)
            refs = [norm(r.text) for r in records]
            hs = [norm(hyps[r.id]) for r in records]
            rows.append({"model": mname, "condition": cond.name,
                         **corpus_scores(refs, hs, n_boot, seed), **qs.get(cond.name, {})})
            for r, rf, h in zip(records, refs, hs):
                per_utt.append({"model": mname, "condition": cond.name, "id": r.id, "ref": rf,
                                "hyp": h, "errors": counts_words(rf, h).errors, "n_ref": len(rf.split())})
            log(f"    WER {rows[-1]['wer'] * 100:.1f}%")
        del model
        _free()
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(c) is None else str(r.get(c, "")) for c in cols) + "\n")
    with open(out / "per_utt.jsonl", "w") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in per_utt)
    (out / "summary.md").write_text(_md_table(rows, models, [c.name for c in conditions], norm_name))
    write_paired(per_utt, out, baseline, n_boot, seed)
    (out / "meta.json").write_text(json.dumps({
        "normalizer": norm_name, "n_utts": len(records), "models": models, "seed": seed,
        "conditions": [c.__dict__ for c in conditions]}, indent=2))
    return rows
