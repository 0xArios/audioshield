"""Pseudo-label caching for decoder-level (CE) loss terms (v0.0.7).

Each CE-capable model needs a target TEXT per training clip. We use the model's own clean-audio
transcription (untargeted, like attack_b1's --target pseudo), generated ONCE and cached to disk — never
regenerated under an EOT draw (that would make the "ground truth" itself noisy). Numpy/duck-typed only:
`model.transcribe(x: np.ndarray) -> str`, so this is testable without torch and reused as-is by real
WhisperASR objects.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def get_or_make(transcribe: Callable, clip_ids: list[str], clips_by_id: dict, cache_path, *,
                model_name: str = "?", log=print) -> dict[str, str]:
    """transcribe(np.ndarray) -> str. clip_ids: ids we need (duplicates OK). clips_by_id: dict id -> array
    (only ids actually missing from the cache are read/transcribed). Returns {id: text} for every id in
    clip_ids. Appends new entries to cache_path (JSONL); safe to call again (resumes, skips cached ids)."""
    cache_path = Path(cache_path)
    done: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                done[o["id"]] = o["text"]
    need = [cid for cid in dict.fromkeys(clip_ids) if cid not in done]
    if need:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "a") as f:
            for i, cid in enumerate(need):
                text = transcribe(clips_by_id[cid])
                done[cid] = text
                f.write(json.dumps({"id": cid, "text": text}, ensure_ascii=False) + "\n")
                f.flush()
                if (i + 1) % 50 == 0 or i + 1 == len(need):
                    log(f"    pseudo-labels[{model_name}]: {i + 1}/{len(need)}")
    return {cid: done[cid] for cid in clip_ids}
