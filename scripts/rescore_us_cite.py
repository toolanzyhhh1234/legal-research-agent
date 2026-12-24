"""Rescore Track C (LePhantomCite) logs under a typo standard, without calling the model.

Each sample's spans are parsed again from the final answer and scored against the dataset's
labels under a typo standard: as labelled (--typos labelled), with every misspelt name of the
right case optional (--typos optional), or with every one a case-name error (--typos errors);
see TYPO_STANDARDS in legal_agent.evals.us_cite. The first run
is the baseline for paired bootstrap differences (2000 resamples of excerpts, 95% CI).

Usage:
    .venv/bin/python scripts/rescore_us_cite.py --typos optional v1=logs/inspect/A.eval v2=B.eval
"""

from __future__ import annotations

import argparse
import random

from inspect_ai.log import read_eval_log

from legal_agent.evals.us_cite import (
    TYPES,
    TYPO_STANDARDS,
    apply_typo_standard,
    parse_spans,
    score_spans,
)

Run = dict[str, tuple[dict[str, float], bool]]


def load(path: str, typos: str) -> Run:
    run: Run = {}
    for s in read_eval_log(path).samples or []:
        if not s.scores:
            continue
        gold = apply_typo_standard(str(s.id), s.metadata["gold"], typos)
        preds = parse_spans(s.output.completion if s.output else "") or []
        run[str(s.id)] = (score_spans(preds, gold), any(t != "optional" for t in gold.values()))
    return run


def metrics(run: Run, ids: list[str]) -> dict[str, float | str]:
    t: dict[str, float] = {}
    for i in ids:
        for k, v in run[i][0].items():
            t[k] = t.get(k, 0.0) + v
    p = t["tp"] / t["n_pred"] if t["n_pred"] else 0.0
    r = t["tp"] / t["n_gold"] if t["n_gold"] else 0.0
    gr = t["gold_found"] / t["n_gold"] if t["n_gold"] else 0.0
    clean = [i for i in ids if not run[i][1]]
    out: dict[str, float | str] = {
        "P": p,
        "R": r,
        "F1": 2 * p * r / (p + r) if p + r else 0.0,
        "goldR": gr,
        "goldF1": 2 * p * gr / (p + gr) if p + gr else 0.0,
        "FP": f"{t['n_pred'] - t['tp']:.0f}",
        "clean_flagged": f"{sum(run[i][0]['n_pred'] > 0 for i in clean)}/{len(clean)}",
    }
    for ty in TYPES:
        n = t.get(f"n_{ty}", 0)
        out[f"R_{ty}"] = t.get(f"found_{ty}", 0) / n if n else float("nan")
    return out


def diff(a: Run, b: Run, key: str, ids: list[str]) -> float:
    return float(metrics(a, ids)[key]) - float(metrics(b, ids)[key])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--typos", choices=TYPO_STANDARDS, default="labelled")
    ap.add_argument("runs", nargs="+", metavar="LABEL=LOG")
    args = ap.parse_args()
    runs = {}
    for arg in args.runs:
        label, path = arg.split("=", 1)
        runs[label] = load(path, args.typos)
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    print(f"typos={args.typos}; {len(common)} excerpts in common")
    for label, run in runs.items():
        cells = []
        for k, v in metrics(run, common).items():
            cells.append(f"{k}={v * 100:.1f}" if isinstance(v, float) else f"{k}={v}")
        print(f"{label:10s} " + " ".join(cells))
    labels = list(runs)
    rng = random.Random(0)
    samples = [[rng.choice(common) for _ in common] for _ in range(2000)]
    for other in labels[1:]:
        for key in ("P", "F1", "goldR", "goldF1"):
            d0 = diff(runs[other], runs[labels[0]], key, common)
            ds = sorted(diff(runs[other], runs[labels[0]], key, b) for b in samples)
            print(
                f"  {other} - {labels[0]} {key}: {d0 * 100:+.1f} "
                f"[{ds[50] * 100:+.1f}, {ds[1949] * 100:+.1f}]"
            )


if __name__ == "__main__":
    main()
