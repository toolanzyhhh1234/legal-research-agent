"""Summarise the latest full run of each configuration from Inspect logs.

Reports both judges' answer scores, retrieval of the gold passage, agent
behaviour, tokens and an estimated cost for the evaluated model at Muse Ember
1.1's post-promotion prices. Token and cost columns include Muse's self-grading
calls (the `grader` role falls back to the evaluated model), about 4k tokens
per question. Responses served from Inspect's cache are not counted, so a run
replayed from the cache under-reports tokens and cost.

With --pair TASK_A TASK_B, also reports the paired difference in each judge's
mean score (B minus A) over the questions both runs answered, with a 95%
bootstrap confidence interval; with --answered-only, only over the questions
whose final answer neither run had stopped by the content filter.

"filter_hit" is the share of questions where the content filter stopped at least
one of the evaluated model's responses, and "filtered" the share where it
stopped the final answer.

Usage:
    .venv/bin/python scripts/compare_runs.py [--log-dir logs/inspect] [--min-samples 100]
        [--pair lrb_agent_search_final lrb_agent_bash] [--answered-only]
        [--by stratum] [--task-prefix oalc]
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

from inspect_ai.log import list_eval_logs, read_eval_log

# USD per million tokens, Meta Model API, after 15 December 2026.
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.07, 0.002, 0.35
GRADE = {"C": 1.0, "P": 0.5, "I": 0.0}


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def summarise(log, samples=None, label: str | None = None) -> dict[str, float | str]:
    samples = log.samples or [] if samples is None else samples
    row: dict[str, float | str] = {"task": label or log.eval.task, "n": len(samples)}
    by_key: dict[str, list[float]] = defaultdict(list)
    for s in samples:
        for name, sc in (s.scores or {}).items():
            if isinstance(sc.value, str) and sc.value in GRADE:
                by_key[name].append(GRADE[sc.value])
            elif isinstance(sc.value, dict):
                for k, v in sc.value.items():
                    if isinstance(v, int | float):
                        by_key[k].append(float(v))
        hit = any(
            e.event == "model" and e.role is None and e.output.stop_reason == "content_filter"
            for e in s.events
        )
        by_key["filter_hit"].append(float(hit))
        by_key["filtered"].append(float(final_filtered(s)))
        if s.limit is not None:
            by_key["hit_limit"].append(1.0)
        else:
            by_key["hit_limit"].append(0.0)
    for k, xs in by_key.items():
        row[k] = mean(xs)
    model = log.eval.model
    usage = log.stats.model_usage.get(model)
    if usage and samples and label is None:
        # Inspect's input_tokens excludes cache reads, which are counted separately.
        cached = usage.input_tokens_cache_read or 0
        uncached = usage.input_tokens + (usage.input_tokens_cache_write or 0)
        cost = (uncached * PRICE_IN + cached * PRICE_CACHED + usage.output_tokens * PRICE_OUT) / 1e6
        row["tokens_per_q"] = (uncached + cached + usage.output_tokens) / len(samples)
        row["cached_share"] = cached / (uncached + cached) if uncached + cached else 0.0
        row["usd_per_q"] = cost / len(samples)
    return row


def final_filtered(sample) -> bool:
    return sample.output is not None and sample.output.stop_reason == "content_filter"


def grades(log, scorer: str, exclude: set[str] = frozenset()) -> dict[str, float]:
    """Per-question grade (C=1, P=0.5, I=0) from one scorer."""
    out = {}
    for s in log.samples or []:
        if str(s.id) in exclude:
            continue
        sc = (s.scores or {}).get(scorer)
        if sc is not None and sc.value in GRADE:
            out[str(s.id)] = GRADE[sc.value]
    return out


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n: int = 10_000, seed: int = 0):
    """Mean of b - a over shared questions, and a 95% percentile bootstrap CI."""
    ids = sorted(a.keys() & b.keys())
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return mean(diffs), boots[int(0.025 * n)], boots[int(0.975 * n) - 1], len(ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="logs/inspect")
    parser.add_argument("--min-samples", type=int, default=100)
    parser.add_argument("--pair", nargs=2, metavar=("TASK_A", "TASK_B"))
    parser.add_argument("--by", help="also break each task down by this sample metadata key")
    parser.add_argument(
        "--answered-only",
        action="store_true",
        help="pair only questions whose final answer neither run had filtered",
    )
    parser.add_argument("--task-prefix", default="", help="only tasks starting with this")
    args = parser.parse_args()

    latest = {}
    for info in list_eval_logs(args.log_dir):
        log = read_eval_log(info)
        if log.status != "success" or len(log.samples or []) < args.min_samples:
            continue
        if not log.eval.task.startswith(args.task_prefix):
            continue
        if log.eval.task not in latest or log.eval.created > latest[log.eval.task].eval.created:
            latest[log.eval.task] = log

    columns = [
        ("grade", "muse"),
        ("grade_second_opinion", "deepseek"),
        ("exact", "exact"),
        ("f1", "f1"),
        (("hit@10", "doc@10"), "gold@10"),
        (("gold_in_search", "gold_seen"), "gold_seen"),
        ("gold_read", "gold_read"),
        ("tool_calls", "calls"),
        ("hit_limit", "limit"),
        ("filter_hit", "filt_hit"),
        ("filtered", "filtered"),
        ("tokens_per_q", "tok/q"),
        ("cached_share", "cached"),
        ("usd_per_q", "$/q"),
    ]
    print(f"{'task':34s} {'n':>4s} " + " ".join(f"{h:>9s}" for _, h in columns))
    rows = []
    for task in sorted(latest):
        log = latest[task]
        rows.append(summarise(log))
        if args.by:
            groups = defaultdict(list)
            for s in log.samples or []:
                groups[str((s.metadata or {}).get(args.by))].append(s)
            rows += [summarise(log, g, f"  {task}[{k}]") for k, g in sorted(groups.items())]
    for row in rows:
        task = row["task"]
        cells = []
        for key, _ in columns:
            if isinstance(key, tuple):  # same column, metric named per agent
                key, v = key[0], next((row[k] for k in key if k in row), None)
            else:
                v = row.get(key)
            if v is None:
                cells.append(f"{'-':>9s}")
            elif key == "tokens_per_q":
                cells.append(f"{v:9.0f}")
            elif key == "usd_per_q":
                cells.append(f"{v:9.4f}")
            else:
                cells.append(f"{v:9.2f}")
        print(f"{task:34s} {row['n']:4d} " + " ".join(cells))

    if args.pair:
        a, b = (latest[t] for t in args.pair)
        exclude = (
            {str(s.id) for log in (a, b) for s in log.samples or [] if final_filtered(s)}
            if args.answered_only
            else set()
        )
        note = f", excluding {len(exclude)} filtered" if exclude else ""
        print(f"\n{args.pair[1]} minus {args.pair[0]} (paired, 95% bootstrap CI{note}):")
        for scorer, label in [("grade", "muse"), ("grade_second_opinion", "deepseek")]:
            d, lo, hi, n = paired_bootstrap(grades(a, scorer, exclude), grades(b, scorer, exclude))
            print(f"  {label:9s} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={n}")


if __name__ == "__main__":
    main()
