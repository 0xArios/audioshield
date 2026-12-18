from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import soundfile as sf


@dataclass
class Record:
    id: str
    path: str
    speaker: str
    text: str
    duration: float
    split: str = ""
    lang: str = "en"


def write_manifest(recs: list[Record], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in recs)


def read_manifest(path: str | Path) -> list[Record]:
    with open(path) as f:
        return [Record(**json.loads(line)) for line in f if line.strip()]


def scan_librispeech(root: str | Path, subset: str) -> list[Record]:
    """root/<subset>/<speaker>/<chapter>/{<spk>-<chap>.trans.txt, <utt>.flac}"""
    recs: list[Record] = []
    if not (Path(root) / subset).is_dir():
        raise FileNotFoundError(
            f"{Path(root) / subset} not found. Download it first: scripts/get_librispeech.sh {subset} [dest]")
    for trans in sorted((Path(root) / subset).glob("*/*/*.trans.txt")):
        spk = trans.parent.parent.name
        for line in trans.read_text().splitlines():
            uid, _, text = line.partition(" ")
            audio = next((p for e in (".flac", ".wav") if (p := trans.parent / f"{uid}{e}").exists()), None)
            if audio is None:
                continue
            recs.append(Record(uid, str(audio), spk, text.strip(), round(sf.info(str(audio)).duration, 3), subset))
    return recs


def scan_csv(csv_path: str | Path, split: str = "", lang: str = "en") -> list[Record]:
    """Custom recordings. Columns: path,text[,speaker,id]"""
    recs = []
    with open(csv_path, newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            p = row["path"]
            recs.append(Record(row.get("id") or Path(p).stem or str(i), p, row.get("speaker") or "spk0",
                               row["text"], round(sf.info(p).duration, 3), split, lang))
    return recs


def filter_records(recs: list[Record], min_seconds: float = 0.0, max_seconds: float = 1e9) -> list[Record]:
    return [r for r in recs if min_seconds <= r.duration <= max_seconds]


def sample_stratified(recs: list[Record], n: int, seed: int = 0) -> list[Record]:
    """Round-robin across speakers so a small eval set is not dominated by one voice."""
    by: dict[str, list[Record]] = defaultdict(list)
    for r in sorted(recs, key=lambda r: r.id):
        by[r.speaker].append(r)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    spk = sorted(by)
    rng.shuffle(spk)
    out: list[Record] = []
    while len(out) < n and any(by.values()):
        for s in spk:
            if by[s] and len(out) < n:
                out.append(by[s].pop())
    return sorted(out, key=lambda r: r.id)


def speaker_split(recs: list[Record], fractions: dict[str, float], seed: int = 0) -> list[Record]:
    """Assign splits so that no speaker appears in two splits."""
    spk = sorted({r.speaker for r in recs})
    random.Random(seed).shuffle(spk)
    names, total, assign, start = list(fractions), sum(fractions.values()), {}, 0
    for k, name in enumerate(names):
        end = len(spk) if k == len(names) - 1 else start + round(len(spk) * fractions[name] / total)
        for s in spk[start:end]:
            assign[s] = name
        start = end
    return [replace(r, split=assign[r.speaker]) for r in recs]
