"""Free step a+b: statistics for the family split in finding_family.py.

Per-task score: archived = share of the 10 samples solved; fresh = 0/1 (one sample).
For each source (archived, fresh), caller (2-stage, 1-stage) and epoch (10: target = family of the step-330
task; 1: target = family of the step-33 task):

  a. effect sizes, target family vs the other five pooled, with intervals
       gap_raw = mean(arm score | target) - mean(arm score | others)
       gap_did = mean(arm - no-memory | target) - mean(arm - no-memory | others)   (per-task paired change)
     95% CI: stratified bootstrap over tasks (resample target tasks and other tasks separately), 10,000 draws.
     p: label permutation over tasks (which tasks carry the "target" label, group sizes fixed), 20,000 draws,
        two-sided on |gap|.
  b. decomposition of the overall change vs no-memory (task-weighted means over 33 tasks):
       overall = (n_t/33) * change_target + (n_o/33) * change_others
     with bootstrap CIs on both changes.

Archived no-memory is in-sample (the pool was selected on those samples; finding_selection.py).
Model-free; seeds fixed. Writes results/finding_family_stats.json.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from common import ARCHIVE_33, RESULTS, write_json
from finding_family import ARMS, archived_outcomes, fresh_outcomes
from finding_overwrite import ORDER33, consumed

N_BOOT, N_PERM = 10_000, 20_000


def mean(xs):
    return sum(xs) / len(xs)


def pct_ci(xs, lo=2.5, hi=97.5):
    s = sorted(xs)
    return [round(s[int(len(s) * lo / 100)], 1), round(s[min(len(s) - 1, int(len(s) * hi / 100))], 1)]


def scores(src: dict[str, dict[str, list[bool]]], arm: str, tasks: list[str]) -> dict[str, float]:
    return {t: 100 * mean(src[arm][t]) for t in tasks if src[arm].get(t)}


def gap(vals: dict[str, float], tgt: set[str]) -> float:
    a = [v for t, v in vals.items() if t in tgt]
    b = [v for t, v in vals.items() if t not in tgt]
    return mean(a) - mean(b)


def boot_gap(vals, tgt, rng):
    a = [v for t, v in vals.items() if t in tgt]
    b = [v for t, v in vals.items() if t not in tgt]
    out = []
    for _ in range(N_BOOT):
        ra = [a[rng.randrange(len(a))] for _ in a]
        rb = [b[rng.randrange(len(b))] for _ in b]
        out.append(mean(ra) - mean(rb))
    return out


def perm_p(vals, tgt, rng):
    obs = abs(gap(vals, tgt))
    keys, k = list(vals), len([t for t in vals if t in tgt])
    hits = 0
    for _ in range(N_PERM):
        lab = set(rng.sample(keys, k))
        hits += abs(gap(vals, lab)) >= obs - 1e-9
    return (hits + 1) / (N_PERM + 1)


def boot_mean(xs, rng):
    return [mean([xs[rng.randrange(len(xs))] for _ in xs]) for _ in range(N_BOOT)]


def analyse(src, fam, target_family, arm) -> dict:
    rng = random.Random(0)
    tasks = sorted(fam, key=int)
    nm = scores(src, "no_memory", tasks)
    am = scores(src, arm, tasks)
    tasks = [t for t in tasks if t in nm and t in am]
    tgt = {t for t in tasks if fam[t] == target_family}
    raw = {t: am[t] for t in tasks}
    did = {t: am[t] - nm[t] for t in tasks}
    res = {"n_target": len(tgt), "n_others": len(tasks) - len(tgt)}
    for name, vals in (("gap_raw", raw), ("gap_did", did)):
        res[name] = {"estimate": round(gap(vals, tgt), 1), "ci95_bootstrap": pct_ci(boot_gap(vals, tgt, rng)),
                     "p_label_permutation": round(perm_p(vals, tgt, rng), 4)}
    ch_t = [did[t] for t in tasks if t in tgt]
    ch_o = [did[t] for t in tasks if t not in tgt]
    n = len(tasks)
    overall = mean(list(did.values()))
    res["decomposition"] = {
        "overall_change_vs_nomem": round(overall, 1),
        "change_target": round(mean(ch_t), 1), "change_target_ci95": pct_ci(boot_mean(ch_t, rng)),
        "change_others": round(mean(ch_o), 1), "change_others_ci95": pct_ci(boot_mean(ch_o, rng)),
        "contribution_target": round(len(ch_t) / n * mean(ch_t), 1),
        "contribution_others": round(len(ch_o) / n * mean(ch_o), 1),
    }
    return res


def main(run=None, tag: str = "") -> dict:
    pool = json.loads((ARCHIVE_33 / "tasks" / "frozen_tasks_33.json").read_text())
    fam = {str(t["task_id"]): t["gt_primary_strategy_id"] for t in pool}
    target = {10: fam[consumed(ORDER33, 330)], 1: fam[consumed(ORDER33, 33)]}
    srcs = {"archived_10_samples": archived_outcomes(), "fresh_1_sample": fresh_outcomes(run)}
    out = {"method": __doc__.split("\n\n")[1].strip(), "targets": {f"epoch{k}": v for k, v in target.items()},
           "note": "archived no-memory is in-sample; fresh = one consolidation, one sample per task and arm"}
    for sname, src in srcs.items():
        out[sname] = {}
        for ep in (10, 1):
            for caller, arm in (("two_stage", f"ep{ep}_2stage"), ("one_stage", f"ep{ep}_1stage")):
                if src.get(arm):
                    out[sname][f"epoch{ep}_{caller}"] = analyse(src, fam, target[ep], arm)
    out["fresh_run"] = (str(Path(run).resolve().relative_to(RESULTS.parent)) if run
                      else "results/runs/gpt54_fresh_check/full33")
    write_json(RESULTS / f"finding_family_stats{tag}.json", out)

    print("== Family effect: target family vs other five (95% bootstrap CI; label-permutation p) ==")
    for sname in srcs:
        for key, r in out[sname].items():
            g, d, dc = r["gap_raw"], r["gap_did"], r["decomposition"]
            print(f"  {sname:20s} {key:18s} raw {g['estimate']:6.1f} {g['ci95_bootstrap']} p={g['p_label_permutation']:.4f} | "
                  f"vs-nomem {d['estimate']:6.1f} {d['ci95_bootstrap']} p={d['p_label_permutation']:.4f}")
            print(f"  {'':20s} {'':18s} overall {dc['overall_change_vs_nomem']:6.1f} = target {dc['contribution_target']:5.1f} "
                  f"(change {dc['change_target']} {dc['change_target_ci95']}) + others {dc['contribution_others']:5.1f} "
                  f"(change {dc['change_others']} {dc['change_others_ci95']})")
    return out


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
