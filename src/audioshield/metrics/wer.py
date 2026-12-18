from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Counts:
    sub: int
    dele: int
    ins: int
    hit: int

    @property
    def n_ref(self) -> int:
        return self.sub + self.dele + self.hit

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins


def align(ref: Sequence, hyp: Sequence) -> Counts:
    """Levenshtein alignment -> substitution/deletion/insertion/hit counts."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            c = 0 if ri == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + c, d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, s, de, ins, h = n, m, 0, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                h += 1
            else:
                s += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            de += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return Counts(s, de, ins, h)


def counts_words(ref: str, hyp: str) -> Counts:
    return align(ref.split(), hyp.split())


def counts_chars(ref: str, hyp: str) -> Counts:
    return align(list(ref), list(hyp))


def wer(ref: str, hyp: str) -> float:
    c = counts_words(ref, hyp)
    return c.errors / max(c.n_ref, 1)


def bootstrap_ci(errors, n_ref, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap over utterances for corpus-level error rate."""
    e = np.asarray(errors, dtype=float)
    n = np.asarray(n_ref, dtype=float)
    if len(e) == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(e), size=(n_boot, len(e)))
    r = e[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))


def corpus_scores(refs: Sequence[str], hyps: Sequence[str], n_boot: int = 1000, seed: int = 0) -> dict:
    """Corpus-level WER/CER (+ sub/del/ins rates, empty-output rate, bootstrap CI).

    ins_rate (inserted words / reference words) is our hallucination metric:
    Whisper tends to emit *wrong text* rather than silence under attack.
    """
    wc = [counts_words(r, h) for r, h in zip(refs, hyps)]
    cc = [counts_chars(r, h) for r, h in zip(refs, hyps)]
    nw = max(sum(c.n_ref for c in wc), 1)
    nc = max(sum(c.n_ref for c in cc), 1)
    lo, hi = bootstrap_ci([c.errors for c in wc], [c.n_ref for c in wc], n_boot, seed=seed)
    return {
        "n_utts": len(refs),
        "wer": sum(c.errors for c in wc) / nw,
        "wer_lo": lo,
        "wer_hi": hi,
        "sub_rate": sum(c.sub for c in wc) / nw,
        "del_rate": sum(c.dele for c in wc) / nw,
        "ins_rate": sum(c.ins for c in wc) / nw,
        "cer": sum(c.errors for c in cc) / nc,
        "empty_rate": float(np.mean([h.strip() == "" for h in hyps])) if len(hyps) else 0.0,
    }
