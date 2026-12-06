"""Stage 1: recompute Table 2 / Table 20 from the authors' archived per-task outcomes.

CPU only, no API calls. Reads the author repo at the pinned commit:
  results/arc_stream-self-eval/per-task-results.jsonl         memory arms (33-task, 19-task)
  results/arc_stream-self-eval/tasks/frozen_tasks_33.json     the 33-task pool
  results/arc_200task-stream/trajectories/zero_shot.jsonl.gz  no-memory arm (50 held-out tasks)

Writes results/archive_recompute.json, results/archive_table.md, results/per_task_outcomes.csv.
"""
from __future__ import annotations

import csv
from collections import defaultdict

from common import (ARCHIVE_33, PAPER, RESULTS, ZERO_SHOT_GZ, maybe_literal, pass_stats,
                    read_jsonl, write_json)
import json


def load_memory_arms() -> dict[str, dict[str, list[bool]]]:
    rows = read_jsonl(ARCHIVE_33 / "per-task-results.jsonl")
    arms: dict[str, dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        arms[r["arm"]][str(r["task_id"])][int(r.get("sample", 0))] = bool(r["success"])
    return {a: {t: [s[i] for i in sorted(s)] for t, s in tm.items()} for a, tm in arms.items()}


def load_zero_shot() -> dict[str, list[bool]]:
    out = {}
    for r in read_jsonl(ZERO_SHOT_GZ):
        samples = sorted(maybe_literal(r["samples"]), key=lambda s: int(s["sample"]))
        out[str(r["task_id"])] = [bool(s["passed"]) for s in samples]
    return out


def main() -> dict:
    pool = [str(t["task_id"]) for t in json.loads((ARCHIVE_33 / "tasks/frozen_tasks_33.json").read_text())]
    arms = load_memory_arms()
    zs_all = load_zero_shot()
    missing = [t for t in pool if t not in zs_all]
    if missing:
        raise SystemExit(f"zero-shot archive is missing pool tasks {missing}")
    zs = {t: zs_all[t] for t in pool}

    cells = {
        "no_memory": pass_stats(zs),
        "ep1_2stage": pass_stats(arms["eval/33task_ep1_2stage"]),
        "ep10_2stage": pass_stats(arms["eval/33task_ep10_2stage"]),
        "ep1_1stage": pass_stats(arms["eval/33task_ep1_1stage"]),
        "ep10_1stage": pass_stats(arms["eval/33task_ep10_1stage"]),
    }

    # --- how the 33-task pool was selected (paper p.73 says ">= 50% no-memory solvability") ---
    zs_rate = {t: sum(v) / len(v) for t, v in zs_all.items()}
    solved_once = {t for t, r in zs_rate.items() if r > 0}
    ge50 = {t for t, r in zs_rate.items() if r >= 0.5}
    p = [zs_rate[t] for t in pool]
    selection = {
        "zero_shot_pool_size": len(zs_all),
        "n_solved_at_least_once": len(solved_once),
        "n_at_least_50pct": len(ge50),
        "pool_equals_solved_at_least_once": solved_once == set(pool),
        "pool_equals_at_least_50pct": ge50 == set(pool),
        "pool_tasks_below_50pct": sorted((t for t in pool if zs_rate[t] < 0.5), key=int),
        "expected_fresh_nomem_pass10": round(sum(1 - (1 - x) ** 10 for x in p), 1),
        "note": ("No-memory pass@10 = 33/33 is in-sample: the pool was chosen with the same 10 "
                 "zero-shot samples. Expected fresh-resample pass@10 uses the observed per-task "
                 "rates, which are themselves biased upward by the selection, so it is an upper bound."),
    }

    # --- Exp2: 10 independent recompressions of the 19-task stream (consolidation variance) ---
    recompress = defaultdict(dict)
    for a, m in arms.items():
        if "recompress" in a:
            name = a.split("/")[-1]                      # 19task_recompress03_ep10_2stage
            _, rc, ep, cal = name.split("_")
            recompress[f"{ep}_{cal}"][rc] = pass_stats(m)["pass1"]
    exp2 = {k: {"n": len(v), "min": min(v.values()), "max": max(v.values()),
                "mean": round(sum(v.values()) / len(v), 1), "values": dict(sorted(v.items()))}
            for k, v in sorted(recompress.items())}

    paper_vs = []
    for key, cell in (("no_memory", "no_memory"), ("ep1", "ep1_2stage"), ("ep10", "ep10_2stage")):
        c, pp = cells[cell], PAPER[key]
        paper_vs.append({
            "cell": key, "paper_pass1": pp["pass1"], "paper_std": pp["std"], "paper_pass10": pp["pass10"],
            "ours_pass1": c["pass1"], "ours_std": c["std_ddof0"], "ours_pass10": c["pass_at_k"],
            "pass1_match": abs(c["pass1"] - pp["pass1"]) <= 0.15 and abs(c["std_ddof0"] - pp["std"]) <= 0.15,
            "pass10_match": c["pass_at_k"] == pp["pass10"],
        })

    out = {"source": "author archives @ adf347f6", "paper_vs_recomputed": paper_vs,
           "cells": cells, "selection_check": selection, "exp2_recompress_19task": exp2,
           "ep1_2stage_zero_tasks": sorted((t for t, v in arms["eval/33task_ep1_2stage"].items() if not any(v)), key=int),
           "ep10_2stage_zero_tasks": sorted((t for t, v in arms["eval/33task_ep10_2stage"].items() if not any(v)), key=int)}
    write_json(RESULTS / "archive_recompute.json", out)

    # per-task outcomes (machine-readable)
    with open(RESULTS / "per_task_outcomes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "nomem_acc", "ep1_2stage_acc", "ep10_2stage_acc", "ep1_1stage_acc", "ep10_1stage_acc"])
        for t in sorted(pool, key=int):
            w.writerow([t] + [cells[c]["per_task_acc"][t] for c in
                              ("no_memory", "ep1_2stage", "ep10_2stage", "ep1_1stage", "ep10_1stage")])

    lines = ["| Cell | Paper pass@1 | Recomputed pass@1 | Paper pass@10 | Recomputed pass@10 |",
             "|---|---|---|---|---|"]
    for r in paper_vs:
        flag = "" if r["pass10_match"] else " **(mismatch)**"
        lines.append(f"| {r['cell']} | {r['paper_pass1']} ± {r['paper_std']} | {r['ours_pass1']:.2f} ± "
                     f"{r['ours_std']:.2f} | {r['paper_pass10']}/33 | {r['ours_pass10']}/33{flag} |")
    lines += ["", "1-stage caliber (not the paper's): "
              f"ep1 {cells['ep1_1stage']['pass1']:.1f} ± {cells['ep1_1stage']['std_ddof0']:.1f} "
              f"({cells['ep1_1stage']['pass_at_k']}/33), ep10 {cells['ep10_1stage']['pass1']:.1f} ± "
              f"{cells['ep10_1stage']['std_ddof0']:.1f} ({cells['ep10_1stage']['pass_at_k']}/33)."]
    (RESULTS / "archive_table.md").write_text("\n".join(lines) + "\n")

    print("== Archived recompute (Table 2 / Table 20) ==")
    print("\n".join(lines))
    print("\n== Pool selection check ==")
    for k, v in selection.items():
        print(f"  {k}: {v}")
    print("\n== Exp2: 19-task independent recompressions (pass@1 %, n=1 each) ==")
    for k, v in exp2.items():
        print(f"  {k}: n={v['n']} range {v['min']}–{v['max']} mean {v['mean']}")
    print(f"\nep1 2-stage 0/10 tasks: {out['ep1_2stage_zero_tasks']}")
    print(f"ep10 2-stage 0/10 tasks: {out['ep10_2stage_zero_tasks']}")
    return out


if __name__ == "__main__":
    main()
