"""Finding 2: the eval caliber. Table 2 uses 2-stage replay with a forced selection; 1-stage changes the size.

2-stage replay (--two-stage-replay; paper Appendix B.7, "an alternative invocation pattern"): the solver
first must pick ONE existing memory entry ("You MUST pick one existing strategy -- no other action is
accepted"), and only that entry is injected into the synthesis prompt. 1-stage injects the whole memory.
Table 2's numbers are 2-stage (archive README; REPRO_MAIN_EXPERIMENTS.md section C). With a one-entry
buffer, 2-stage forces every task onto that entry.

Prints both calibers side by side for the 33-task and 19-task lines, the 10 independent 19-task
recompressions (Exp2), and the pre-registered criterion (epoch-10 pass@1 more than ~5 points below
no-memory, pass@10 well below 33/33) under each caliber. CPU only. Writes results/finding_caliber.json.
"""
from __future__ import annotations

import json

from archive_recompute import load_memory_arms, load_zero_shot
from common import ARCHIVE_33, RESULTS, pass_stats, write_json

CRIT_PTS = 5.0


def main() -> dict:
    arms = load_memory_arms()
    pool = [str(t["task_id"]) for t in json.loads((ARCHIVE_33 / "tasks/frozen_tasks_33.json").read_text())]
    zs_all = load_zero_shot()
    nomem = pass_stats({t: zs_all[t] for t in pool})

    table = {}
    for line in ("33task", "19task"):
        for ep in ("ep1", "ep10"):
            for cal in ("2stage", "1stage"):
                s = pass_stats(arms[f"eval/{line}_{ep}_{cal}"])
                table[f"{line}_{ep}_{cal}"] = {k: s[k] for k in ("pass1", "std_ddof0", "pass_at_k", "n_tasks", "n_samples")}

    crit = {}
    for cal in ("2stage", "1stage"):
        e10 = table[f"33task_ep10_{cal}"]
        gap = nomem["pass1"] - e10["pass1"]
        crit[cal] = {"nomem_pass1": round(nomem["pass1"], 2), "ep10_pass1": round(e10["pass1"], 2),
                     "gap_pts": round(gap, 2), "gap_exceeds_5pts": gap > CRIT_PTS,
                     "ep10_pass10": e10["pass_at_k"], "nomem_pass10": nomem["pass_at_k"]}

    exp2 = {}
    for ep in ("ep1", "ep10"):
        for cal in ("2stage", "1stage"):
            v = sorted(pass_stats(arms[f"eval/19task_recompress{i:02d}_{ep}_{cal}"])["pass1"] for i in range(10))
            exp2[f"{ep}_{cal}"] = {"min": round(v[0], 1), "max": round(v[-1], 1), "mean": round(sum(v) / 10, 1)}

    out = {"nomem_33task": {"pass1": round(nomem["pass1"], 2), "std": round(nomem["std_ddof0"], 2),
                            "pass10": nomem["pass_at_k"]},
           "cells": table, "criterion_33task_ep10": crit, "exp2_19task_recompress_n1_each": exp2}
    write_json(RESULTS / "finding_caliber.json", out)

    f = lambda c: f"{c['pass1']:5.1f} ± {c['std_ddof0']:.1f}  {c['pass_at_k']:2d}/{c['n_tasks']}"
    print("== Finding 2: eval caliber, 2-stage (paper's, forced selection) vs 1-stage (whole memory) ==")
    print(f"  33-task no-memory: {nomem['pass1']:.1f} ± {nomem['std_ddof0']:.1f}  {nomem['pass_at_k']}/33")
    print(f"  {'cell':14s} {'2-stage':>20s} {'1-stage':>20s}")
    for line in ("33task", "19task"):
        for ep in ("ep1", "ep10"):
            print(f"  {line + ' ' + ep:14s} {f(table[f'{line}_{ep}_2stage']):>20s} {f(table[f'{line}_{ep}_1stage']):>20s}")
    print("  Exp2, 10 independent 19-task recompressions, pass@1 range (mean):")
    for ep in ("ep1", "ep10"):
        a, b = exp2[f"{ep}_2stage"], exp2[f"{ep}_1stage"]
        print(f"    {ep:5s} 2-stage {a['min']}–{a['max']} ({a['mean']})   1-stage {b['min']}–{b['max']} ({b['mean']})")
    print("  Pre-registered criterion on the 33-task epoch-10 cell (falsified if gap <= ~5 pts or pass@10 ~33/33):")
    for cal, c in crit.items():
        print(f"    {cal}: gap {c['gap_pts']:.1f} pts (> 5: {c['gap_exceeds_5pts']}), "
              f"pass@10 {c['nomem_pass10']} -> {c['ep10_pass10']}")
    return out


if __name__ == "__main__":
    main()
