from __future__ import annotations

import json
from pathlib import Path


def truncate_history(path: str | Path, keep_step: int) -> int:
    """Drop history.jsonl rows with step > keep_step (rows written after the checkpoint we resume from).
    Returns the number of rows dropped."""
    p = Path(path)
    if not p.exists():
        return 0
    rows = [ln for ln in p.read_text().splitlines() if ln.strip()]
    keep = [ln for ln in rows if json.loads(ln)["step"] <= keep_step]
    p.write_text("".join(ln + "\n" for ln in keep))
    return len(rows) - len(keep)
