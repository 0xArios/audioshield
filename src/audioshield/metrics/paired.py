"""Paired WER: per-utterance difference vs a baseline condition (same model), with a paired bootstrap.

Unpaired CIs ([11-37] for tiny in the pilot) are dominated by between-utterance variance; pairing each utterance
with its own clean result removes it. Works on results/<run>/per_utt.jsonl (normalised ref/hyp + errors)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .wer import counts_words


def paired_delta(base_err, base_n, test_err, test_n, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    be, bn, te, tn = (np.asarray(a, dtype=float) for a in (base_err, base_n, test_err, test_n))
    n = len(be)
    if n == 0:
        raise ValueError("no paired utterances")
    wb, wt = be.sum() / max(bn.sum(), 1), te.sum() / max(tn.sum(), 1)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    d = (te[idx].sum(1) / np.maximum(tn[idx].sum(1), 1)) - (be[idx].sum(1) / np.maximum(bn[idx].sum(1), 1))
    rb, rt = be / np.maximum(bn, 1), te / np.maximum(tn, 1)
    p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    return {"n": n, "wer_base": float(wb), "wer_test": float(wt), "delta": float(wt - wb),
            "delta_lo": float(np.quantile(d, alpha / 2)), "delta_hi": float(np.quantile(d, 1 - alpha / 2)),
            "p_boot": float(max(p, 1.0 / n_boot)),
            "frac_worse": float(np.mean(rt > rb)), "frac_better": float(np.mean(rt < rb)),
            "frac_base_ge50": float(np.mean(rb >= 0.5)), "frac_test_ge50": float(np.mean(rt >= 0.5)),
            "median_utt_wer_base": float(np.median(rb)), "median_utt_wer_test": float(np.median(rt))}


def paired_table(rows: list[dict], baseline: str = "clean", n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """rows: per_utt dicts {model, condition, id, ref, hyp, errors[, n_ref]}. One output row per (model, condition != baseline)."""
    by: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        n_ref = r.get("n_ref")
        n_ref = len(r["ref"].split()) if n_ref is None else n_ref
        by[(r["model"], r["condition"])][r["id"]] = (r["errors"], n_ref, counts_words(r["ref"], r["hyp"]).ins)
    out = []
    for (model, cond), test in sorted(by.items()):
        base = by.get((model, baseline))
        if cond == baseline or not base:
            continue
        ids = sorted(set(base) & set(test))
        if not ids:
            continue
        pd = paired_delta([base[i][0] for i in ids], [base[i][1] for i in ids],
                          [test[i][0] for i in ids], [test[i][1] for i in ids], n_boot, seed=seed)
        nb, nt = sum(base[i][1] for i in ids), sum(test[i][1] for i in ids)
        out.append({"model": model, "condition": cond, "baseline": baseline, **pd,
                    "ins_rate_base": sum(base[i][2] for i in ids) / max(nb, 1),
                    "ins_rate_test": sum(test[i][2] for i in ids) / max(nt, 1)})
    return out


def paired_markdown(rows: list[dict]) -> str:
    if not rows:
        return "(no paired rows: baseline condition missing)\n"
    md = (f"Paired WER vs `{rows[0]['baseline']}` (same utterances, paired bootstrap 95% CI; "
          "delta in percentage points)\n\n"
          "| model | condition | n | WER base | WER test | delta pp [CI] | p | worse % | >=50% WER (base->test) | ins rate (base->test) |\n"
          "|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        md += (f"| {r['model']} | {r['condition']} | {r['n']} | {r['wer_base'] * 100:.1f}% | {r['wer_test'] * 100:.1f}% | "
               f"{r['delta'] * 100:+.1f} [{r['delta_lo'] * 100:+.1f}, {r['delta_hi'] * 100:+.1f}] | {r['p_boot']:.3f} | "
               f"{r['frac_worse'] * 100:.0f}% | {r['frac_base_ge50'] * 100:.0f}% -> {r['frac_test_ge50'] * 100:.0f}% | "
               f"{r['ins_rate_base'] * 100:.1f}% -> {r['ins_rate_test'] * 100:.1f}% |\n")
    return md
