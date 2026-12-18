from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from .config import load_config, resolve_models
from .data.manifest import (
    filter_records,
    read_manifest,
    sample_stratified,
    scan_csv,
    scan_librispeech,
    write_manifest,
)
from .io import load_audio, save_audio
from .metrics.quality import eps_from_snr, linf, snr_db


def cmd_manifest(a):
    recs = (scan_csv(a.csv, a.subset or "") if a.csv else scan_librispeech(a.librispeech, a.subset))
    n0 = len(recs)
    if n0 == 0:
        raise SystemExit("no utterances found (expected <root>/<subset>/<spk>/<chapter>/*.trans.txt)")
    recs = filter_records(recs, a.min_seconds, a.max_seconds)
    if a.n:
        recs = sample_stratified(recs, a.n, a.seed)
    write_manifest(recs, a.out)
    spk = len({r.speaker for r in recs})
    print(f"{a.out}: {len(recs)} utts / {spk} speakers (scanned {n0}, "
          f"{sum(r.duration for r in recs) / 60:.1f} min)")


def cmd_attack(a):
    if (a.eps is None) == (a.snr is None):
        raise SystemExit("give exactly one of --eps / --snr")
    recs = read_manifest(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    asr = None
    if a.method == "b1":
        from .attacks.b1 import attack_b1
        from .models.registry import load_model

        asr = load_model(a.model, a.device)
    from .attacks.b0 import white_noise

    with open(out / "meta.jsonl", "a") as meta:
        for i, r in enumerate(recs):
            dst = out / f"{r.id}.wav"
            if dst.exists():
                continue
            x = load_audio(r.path)
            eps = a.eps if a.eps is not None else eps_from_snr(x, a.snr)
            row = {"id": r.id, "eps": eps}
            if a.method == "b0":
                adv = white_noise(x, eps, np.random.default_rng((zlib.crc32(r.id.encode()) ^ a.seed) & 0xFFFFFFFF))
            else:
                text = asr.transcribe(x) if a.target == "pseudo" else r.text.lower()
                delta, hist = attack_b1(asr, x, text, eps, steps=a.steps, momentum=a.momentum)
                adv = np.clip(x + delta, -1, 1)
                row.update(target=text, loss_start=hist[0], loss_end=hist[-1])
            save_audio(dst, adv)
            row.update(snr_db=snr_db(x, adv), linf=linf(x, adv))
            meta.write(json.dumps(row) + "\n")
            meta.flush()
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(recs)}  snr={row['snr_db']:.1f}dB")
    print(f"wrote {out}")


def cmd_train_universal(a):
    from .attacks.universal import train_universal
    from .universal_config import UniversalConfig

    cfg = UniversalConfig.from_yaml(a.universal_config, steps=a.steps, n_train=a.n_train,
                                    threads=a.threads, snr_db=a.snr, length_s=a.length_s,
                                    batch_size=a.batch_size, alpha_frac=a.alpha_frac, ref_mode=a.ref_mode,
                                    rms_scale={"on": True, "off": False}.get(a.rms_scale),
                                    ce_models=[m for m in a.ce_models.split(",") if m] if a.ce_models is not None else None,
                                    ce_weight=a.ce_weight)
    init = np.load(a.init_delta) if a.init_delta else None
    recs = read_manifest(a.manifest)
    if len(recs) > cfg.n_train:
        recs = sample_stratified(recs, cfg.n_train, cfg.seed)
    print(f"training on {len(recs)} clips / {len({r.speaker for r in recs})} speakers, models={cfg.models}, "
          f"ce_models={cfg.ce_models}")
    train_universal(cfg, [load_audio(r.path) for r in recs], a.out, clip_ids=[r.id for r in recs], device=a.device,
                    resume=not a.no_resume, stop_at=a.stop_at, init_delta_np=init)


def cmd_apply_universal(a):
    from .budget import apply_delta_np, snr_percentiles

    delta = np.load(a.delta).astype(np.float32)
    bj = Path(a.delta).with_name("budget.json")
    budget = json.loads(bj.read_text()) if bj.exists() else {}
    rms_ref = a.rms_ref or budget.get("rms_ref")
    use_scale = {"on": True, "off": False}.get(a.rms_scale, bool(budget.get("rms_scale", False)))
    if use_scale and not rms_ref:
        raise SystemExit("--rms-scale on needs rms_ref: budget.json next to delta.npy, or --rms-ref")
    recs = read_manifest(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    snrs = []
    with open(out / "meta.jsonl", "w") as meta:
        for r in recs:
            x = load_audio(r.path)
            shift = 0 if a.no_shift else (zlib.crc32(r.id.encode()) ^ a.seed) % len(delta)
            adv, scale = apply_delta_np(x, delta, shift, rms_ref=rms_ref if use_scale else None, min_snr=a.min_snr)
            save_audio(out / f"{r.id}.wav", adv)
            row = {"id": r.id, "shift": int(shift), "scale": scale, "snr_db": snr_db(x, adv), "linf": linf(x, adv)}
            snrs.append(row["snr_db"])
            meta.write(json.dumps(row) + "\n")
    dist = snr_percentiles(snrs)
    (out / "snr_distribution.json").write_text(json.dumps(dist, indent=2))
    print(f"wrote {len(recs)} clips to {out} (rms_scale={use_scale}); measured SNR dB: "
          + ", ".join(f"{k}={v:.1f}" for k, v in dist.items()))


def cmd_rescale_delta(a):
    from .budget import Budget, rescale_delta_np

    delta = np.load(a.delta).astype(np.float32)
    bj = Path(a.delta).with_name("budget.json")
    if not bj.exists():
        raise SystemExit(f"no budget.json next to {a.delta}; rescaling needs the original budget "
                         f"(rms_ref, crest_max, rms_scale)")
    old_budget = Budget.from_dict(json.loads(bj.read_text()))
    out_root = Path(a.out_dir)
    for tok in a.snrs.split(","):
        snr = float(tok)
        new_delta, new_budget = rescale_delta_np(delta, old_budget, snr, a.crest_max)
        d = out_root / f"snr{tok}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "delta.npy", new_delta)
        (d / "budget.json").write_text(json.dumps(new_budget.to_dict(), indent=2))
        save_audio(d / "delta.wav", new_delta)
        print(f"wrote {d} (target SNR {snr} dB @ rms_ref={old_budget.rms_ref:.5f}, linf={new_budget.linf:.6f}, "
              f"crest<={new_budget.crest_max}, rms_scale={new_budget.rms_scale})")


def cmd_listening_set(a):
    from .data.manifest import read_manifest, sample_stratified
    from .listening_set import plan_pairs, write_listening_set

    recs = read_manifest(a.manifest)
    if a.n < len(recs):
        recs = sample_stratified(recs, a.n, a.seed)
    conds = {}
    for tok in a.cond:
        name, _, d = tok.partition("=")
        conds[name] = d or name
    pairs = plan_pairs([r.id for r in recs], list(conds), seed=a.seed)
    info = write_listening_set(pairs, a.reference, conds, a.out)
    print(f"wrote {info['n_pairs']} pairs ({len(recs)} clips x {len(conds)} conditions) to {info['out_dir']}")
    print("Listen via out_dir/pairs/<token>.wav and out_dir/listening_sheet.md -- do NOT open key.json until done.")
    print(f"Then score with: audioshield listening-score --out {a.out} --answers ANSWERS.json")


def cmd_listening_score(a):
    from .listening_set import score_listening_set

    answers = json.loads(Path(a.answers).read_text())
    scores = score_listening_set(a.out, answers)
    for cond, s in scores.items():
        flag = f"{s['correctly_flagged_rate'] * 100:.0f}%" if s["correctly_flagged_rate"] is not None else "n/a"
        print(f"{cond:<20} told apart {s['told_apart_rate'] * 100:.0f}% of {s['n']} pairs; "
              f"when told apart, correctly flagged the protected clip as worse {flag} of the time")


def cmd_paired(a):
    from .eval.harness import write_paired

    rows = [json.loads(line) for line in (Path(a.results) / "per_utt.jsonl").read_text().splitlines() if line.strip()]
    prows = write_paired(rows, Path(a.results), a.baseline, a.n_boot, a.seed)
    print((Path(a.results) / "paired.md").read_text() if prows else f"no baseline condition {a.baseline!r} in {a.results}")


def cmd_eval(a):
    from .eval.harness import parse_condition, run_eval

    cfg = load_config(a.config)
    ev = cfg.get("eval", {})
    run_eval(read_manifest(a.manifest), [parse_condition(c) for c in a.cond],
             resolve_models(a.models, cfg), a.out, device=a.device,
             normalizer=ev.get("normalizer", "auto"), n_boot=a.n_boot or ev.get("n_boot", 1000),
             seed=a.seed, quality=a.quality, stoi=a.stoi, pesq=a.pesq, baseline=a.baseline)
    print((Path(a.out) / "summary.md").read_text())
    if (Path(a.out) / "paired.md").exists():
        print((Path(a.out) / "paired.md").read_text())


def main(argv=None):
    p = argparse.ArgumentParser(prog="audioshield")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="build a (filtered, speaker-stratified) JSONL manifest")
    m.add_argument("--librispeech")
    m.add_argument("--csv")
    m.add_argument("--subset", default="test-clean")
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, default=0)
    m.add_argument("--min-seconds", type=float, default=1.5)
    m.add_argument("--max-seconds", type=float, default=10.0)
    m.add_argument("--seed", type=int, default=0)
    m.set_defaults(fn=cmd_manifest)

    t = sub.add_parser("attack", help="write protected audio (B0 white noise / B1 per-file PGD)")
    t.add_argument("--method", choices=["b0", "b1"], required=True)
    t.add_argument("--manifest", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--eps", type=float)
    t.add_argument("--snr", type=float, help="per-clip eps from target SNR (dB)")
    t.add_argument("--model", default="whisper-base.en")
    t.add_argument("--target", choices=["pseudo", "ref"], default="pseudo")
    t.add_argument("--steps", type=int, default=100)
    t.add_argument("--momentum", type=float, default=0.0)
    t.add_argument("--device", default=None)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_attack)

    u = sub.add_parser("train-universal", help="train one universal delta on an ensemble (Phase 2)")
    u.add_argument("--manifest", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--universal-config", default=None, help="default: configs/universal.yaml")
    u.add_argument("--steps", "--total-steps", dest="steps", type=int,
                   help="schedule horizon (total steps); alias --total-steps")
    u.add_argument("--n-train", type=int)
    u.add_argument("--snr", type=float)
    u.add_argument("--length-s", type=float)
    u.add_argument("--threads", type=int)
    u.add_argument("--device", default=None)
    u.add_argument("--no-resume", action="store_true")
    u.add_argument("--stop-at", type=int, help="stop+checkpoint after this TOTAL step; --steps stays the "
                   "schedule horizon (resume later with the same --steps)")
    u.add_argument("--batch-size", type=int)
    u.add_argument("--alpha-frac", type=float)
    u.add_argument("--ref-mode", choices=["transformed", "clean"])
    u.add_argument("--rms-scale", choices=["on", "off"], help="per-clip delta scale rms(x)/rms_ref (constant SNR); "
                   "default: config value")
    u.add_argument("--init-delta", help="delta.npy to warm-start from (fresh runs only; projected into the budget)")
    u.add_argument("--ce-models", default=None, help="comma-separated subset of the ensemble to add a decoder "
                   "(CE) loss term for, e.g. 'whisper-tiny.en,whisper-base.en'; '' disables. default: config value")
    u.add_argument("--ce-weight", type=float, default=None, help="relative weight of each CE term; default: config value (1.0)")
    u.set_defaults(fn=cmd_train_universal)

    v = sub.add_parser("apply-universal", help="protect clips with a trained delta.npy (numpy only)")
    v.add_argument("--delta", required=True, help="path to delta.npy")
    v.add_argument("--manifest", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--no-shift", action="store_true", help="always start the delta at sample 0")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--rms-scale", choices=["auto", "on", "off"], default="auto",
                   help="scale delta by rms(x)/rms_ref per clip (constant SNR); auto = use budget.json's setting")
    v.add_argument("--rms-ref", type=float, default=None, help="override rms_ref (default: budget.json)")
    v.add_argument("--min-snr", type=float, default=None,
                   help="SNR floor (dB): scale delta down on quiet clips (trades protection); default: off")
    v.set_defaults(fn=cmd_apply_universal)

    e = sub.add_parser("eval", help="WER/CER per model x condition")
    e.add_argument("--manifest", required=True)
    e.add_argument("--models", required=True, help="comma list; @group from config (e.g. @heldout)")
    e.add_argument("--cond", action="append", required=True, help="NAME[=DIR][@DEFENSE]")
    e.add_argument("--out", required=True)
    e.add_argument("--quality", action="store_true")
    e.add_argument("--stoi", action="store_true")
    e.add_argument("--pesq", action="store_true", help="needs the `quality` extra (pesq); rough MOS proxy, "
                   "no-ops if the library is missing")
    e.add_argument("--baseline", default="clean", help="condition the paired WER table compares against")
    e.add_argument("--n-boot", type=int, default=0)
    e.add_argument("--device", default=None)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("rescale-delta", help="rescale an already-trained delta.npy to new target SNR(s), "
                       "direction preserved -- no training, no GPU")
    r.add_argument("--delta", required=True, help="delta.npy; its sibling budget.json supplies rms_ref/crest_max")
    r.add_argument("--snrs", required=True, help="comma list of target SNR(dB), e.g. 25,20,15,10 (lower = louder/stronger)")
    r.add_argument("--crest-max", type=float, default=None, help="override the peak cap (default: reuse the original)")
    r.add_argument("--out-dir", required=True, help="writes <out-dir>/snr<TOK>/{delta.npy,budget.json,delta.wav} per value")
    r.set_defaults(fn=cmd_rescale_delta)

    ls = sub.add_parser("listening-set", help="export a blinded clean/protected pair set for an informal "
                        "audibility check (no formal panel needed)")
    ls.add_argument("--manifest", required=True)
    ls.add_argument("--reference", required=True, help="folder with the ORIGINAL (clean) <id>.wav files, "
                    "e.g. the manifest's own audio dir, or pass the manifest's clips directly via rsync first")
    ls.add_argument("--cond", action="append", required=True, help="NAME=DIR (protected-audio folder), repeatable")
    ls.add_argument("--n", type=int, default=12, help="clips to sample (speaker-stratified); keep this small "
                    "-- a real listening session gets fatiguing fast")
    ls.add_argument("--out", required=True)
    ls.add_argument("--seed", type=int, default=0)
    ls.set_defaults(fn=cmd_listening_set)

    lsc = sub.add_parser("listening-score", help="score a filled-in listening_sheet.md (as a JSON answers file) "
                         "against an exported listening-set's key.json")
    lsc.add_argument("--out", required=True, help="the --out dir used for `listening-set`")
    lsc.add_argument("--answers", required=True, help="JSON list of "
                     '{"token_a","token_b","could_tell_apart","worse_token"}')
    lsc.set_defaults(fn=cmd_listening_score)

    q = sub.add_parser("paired", help="paired WER vs a baseline condition from an existing results dir")
    q.add_argument("--results", required=True, help="results/<run> containing per_utt.jsonl")
    q.add_argument("--baseline", default="clean")
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=cmd_paired)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    main()
