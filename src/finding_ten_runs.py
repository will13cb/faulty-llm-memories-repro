"""Finding 4 (what "ten runs" means): consolidation-to-consolidation spread vs sample-to-sample spread.

Archived 19-task GPT-5.4 cells (results/arc_stream-self-eval/per-task-results.jsonl):
  Exp1  one consolidated memory per epoch, evaluated 10 times (10 samples)     -> sample-to-sample spread
  Exp2  the same 190-step stream re-consolidated 10 independent times, each memory evaluated once (n=1)
        -> consolidation-to-consolidation spread (this also contains one sample's worth of sampling noise)

For each epoch (1, 10) and caller (2-stage, 1-stage): mean, population std (ddof=0, the paper's convention),
sample std (ddof=1), range, and
  between-consolidation variance estimate = var_Exp2 - var_Exp1 (ddof=1 both; floored at 0)
  equal-variance permutation test: center each group on its own mean, pool the 20 values, reassign to two groups
  of 10 at random (20,000 draws), two-sided on |log(var ratio)|.
Model-free; writes results/finding_ten_runs.json.
"""
from __future__ import annotations

import json
import math
import random
import statistics as st
from collections import defaultdict

from common import ARCHIVE_33, RESULTS, write_json

PAPER_TABLE19_STREAMED = "55.8 ± 7.1 (Table 19, p.74, 'ten runs')"


def per_sample_acc() -> dict[str, list[float]]:
    d: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for line in open(ARCHIVE_33 / "per-task-results.jsonl"):
        r = json.loads(line)
        if r["arm"].startswith("eval/19task"):
            d[r["arm"]][r["sample"]].append(bool(r["success"]))
    return {a: [100 * sum(v) / len(v) for _, v in sorted(s.items())] for a, s in d.items()}


def perm_var_test(a: list[float], b: list[float], n=20_000, seed=0) -> float:
    rng = random.Random(seed)
    ca = [x - st.mean(a) for x in a]
    cb = [x - st.mean(b) for x in b]
    obs = abs(math.log(st.variance(a) / st.variance(b)))
    pool, hits = ca + cb, 0
    for _ in range(n):
        rng.shuffle(pool)
        va, vb = st.variance(pool[:len(a)]), st.variance(pool[len(a):])
        if va > 0 and vb > 0 and abs(math.log(va / vb)) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def describe(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": round(st.mean(xs), 3), "std_ddof0": round(st.pstdev(xs), 3),
            "std_ddof1": round(st.stdev(xs), 3), "min": round(min(xs), 1), "max": round(max(xs), 1),
            "values": [round(x, 1) for x in xs]}


def main() -> dict:
    acc = per_sample_acc()
    out = {"paper": PAPER_TABLE19_STREAMED, "cells": {}}
    print("== Finding 4: one memory x 10 samples (Exp1) vs 10 independent consolidations x 1 sample (Exp2), 19 tasks ==")
    for ep in (10, 1):
        for cal in ("2stage", "1stage"):
            exp1 = acc[f"eval/19task_ep{ep}_{cal}"]
            exp2 = [acc[f"eval/19task_recompress{i:02d}_ep{ep}_{cal}"][0] for i in range(10)]
            between = max(0.0, st.variance(exp2) - st.variance(exp1))
            row = {"one_memory_10_samples_Exp1": describe(exp1),
                   "ten_consolidations_1_sample_Exp2": describe(exp2),
                   "std_ratio_Exp2_over_Exp1_ddof1": round(st.stdev(exp2) / st.stdev(exp1), 2),
                   "between_consolidation_std_estimate": round(math.sqrt(between), 2),
                   "p_equal_variance_permutation": round(perm_var_test(exp2, exp1), 4)}
            out["cells"][f"epoch{ep}_{cal}"] = row
            e1, e2 = row["one_memory_10_samples_Exp1"], row["ten_consolidations_1_sample_Exp2"]
            print(f"  ep{ep:<2d} {cal}: Exp1 {e1['mean']:.1f} ± {e1['std_ddof0']:.1f} (ddof1 {e1['std_ddof1']:.1f}) | "
                  f"Exp2 {e2['mean']:.1f} ± {e2['std_ddof0']:.1f} (ddof1 {e2['std_ddof1']:.1f}, {e2['min']}–{e2['max']}) | "
                  f"ratio {row['std_ratio_Exp2_over_Exp1_ddof1']}  between-consol std ≈ {row['between_consolidation_std_estimate']}  "
                  f"p={row['p_equal_variance_permutation']}")
    print(f"  paper: {PAPER_TABLE19_STREAMED}")
    write_json(RESULTS / "finding_ten_runs.json", out)
    return out


if __name__ == "__main__":
    main()
