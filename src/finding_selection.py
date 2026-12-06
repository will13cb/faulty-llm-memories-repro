"""Finding 1: how the 33-task pool was selected, and how much that inflates the no-memory baseline.

Paper (p.73): the 33 tasks are "every task with at least 50% no-memory solvability across the ten runs".
Archive: the no-memory run is results/arc_200task-stream/trajectories/zero_shot.jsonl.gz
(50 held-out tasks x 10 samples, GPT-5.4, reasoning_effort none). This script shows that the 33-task pool is
exactly the set of tasks solved in >= 1 of those 10 samples, so the no-memory cell is measured on the same
samples that chose the tasks (in-sample). It then estimates what a fresh no-memory run on the same 33 tasks
would score, two ways:

  A. split-half (no model): select tasks with >= 1 success in samples S, score them on the other samples.
     Done over many random 5/5 splits. Model-free, but it measures the bias of a 5-sample selection, which is
     a noisier filter than the 10-sample one actually used, so it overstates the 10-sample pass@1 effect.
  B. beta-binomial empirical Bayes: fit Beta(a, b) to all 50 tasks' success counts by maximum likelihood, then
     for each pool task take the posterior mean of its true solve rate given k/10. Expected fresh pass@1 is the
     mean posterior rate; expected fresh pass@10 is the posterior expectation of 1 - (1 - p)^10.

CPU only. Writes results/finding_selection.json and prints a summary.
"""
from __future__ import annotations

import json
import math
import random

from common import ARCHIVE_33, RESULTS, ZERO_SHOT_GZ, maybe_literal, read_jsonl, write_json


def load_counts() -> dict[str, list[bool]]:
    out = {}
    for r in read_jsonl(ZERO_SHOT_GZ):
        s = sorted(maybe_literal(r["samples"]), key=lambda x: int(x["sample"]))
        out[str(r["task_id"])] = [bool(x["passed"]) for x in s]
    return out


def betabin_loglik(a: float, b: float, ks: list[int], n: int) -> float:
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    return sum(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + lb(k + a, n - k + b) - lb(a, b)
               for k in ks)


def fit_beta(ks: list[int], n: int) -> tuple[float, float]:
    best = (-1e18, 1.0, 1.0)
    grid = [math.exp(x / 20) for x in range(-80, 61)]          # 0.018 .. 20
    for a in grid:
        for b in grid:
            ll = betabin_loglik(a, b, ks, n)
            if ll > best[0]:
                best = (ll, a, b)
    _, a0, b0 = best                                         # local refinement
    for _ in range(3):
        step = 1.05
        for a in [a0 / step ** i for i in range(1, 6)] + [a0 * step ** i for i in range(6)]:
            for b in [b0 / step ** i for i in range(1, 6)] + [b0 * step ** i for i in range(6)]:
                ll = betabin_loglik(a, b, ks, n)
                if ll > best[0]:
                    best = (ll, a, b)
        _, a0, b0 = best
    return a0, b0


def posterior_expect_miss10(a: float, b: float, k: int, n: int, m: int = 10) -> float:
    """E[(1-p)^m] under Beta(a+k, b+n-k) = B(a+k, b+n-k+m) / B(a+k, b+n-k)."""
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    return math.exp(lb(a + k, b + n - k + m) - lb(a + k, b + n - k))


def main() -> dict:
    zs = load_counts()
    pool = [str(t["task_id"]) for t in json.loads((ARCHIVE_33 / "tasks/frozen_tasks_33.json").read_text())]
    n = 10
    k = {t: sum(v) for t, v in zs.items()}
    solved_once = sorted((t for t in zs if k[t] >= 1), key=int)
    ge50 = sorted((t for t in zs if k[t] >= 5), key=int)
    in_sample_pass1 = 100 * sum(k[t] for t in pool) / (n * len(pool))

    # A. split-half
    rng = random.Random(0)
    deltas, sel_sizes, fresh_acc, insel_acc = [], [], [], []
    for _ in range(2000):
        idx = list(range(n)); rng.shuffle(idx)
        A, B = idx[:5], idx[5:]
        sel = [t for t in zs if any(zs[t][i] for i in A)]
        a_acc = sum(zs[t][i] for t in sel for i in A) / (5 * len(sel))
        b_acc = sum(zs[t][i] for t in sel for i in B) / (5 * len(sel))
        deltas.append(100 * (a_acc - b_acc)); sel_sizes.append(len(sel))
        insel_acc.append(100 * a_acc); fresh_acc.append(100 * b_acc)
    mean = lambda xs: sum(xs) / len(xs)
    split = {"n_splits": 2000, "mean_selected_tasks": round(mean(sel_sizes), 1),
             "selection_half_pass1": round(mean(insel_acc), 1), "held_out_half_pass1": round(mean(fresh_acc), 1),
             "inflation_pts_mean": round(mean(deltas), 1),
             "inflation_pts_p05_p95": [round(sorted(deltas)[100], 1), round(sorted(deltas)[1899], 1)]}

    # A2. coverage (pass@k analogue), all C(10,5) = 252 splits enumerated: select tasks solved >= 1 time in
    # half S; coverage on S is 100% by construction; held-out coverage = share of those tasks solved >= 1 time
    # in the other 5 samples. Also pass@1 on both halves for the same exhaustive splits.
    from itertools import combinations
    cov, p1_sel, p1_out, nsel = [], [], [], []
    for A in combinations(range(n), 5):
        B = [i for i in range(n) if i not in A]
        sel = [t for t in zs if any(zs[t][i] for i in A)]
        cov.append(100 * sum(any(zs[t][i] for i in B) for t in sel) / len(sel))
        p1_sel.append(100 * sum(zs[t][i] for t in sel for i in A) / (5 * len(sel)))
        p1_out.append(100 * sum(zs[t][i] for t in sel for i in B) / (5 * len(sel)))
        nsel.append(len(sel))
    coverage = {"n_splits": len(cov), "mean_selected_tasks": round(mean(nsel), 2),
                "selection_half_coverage_pct": 100.0, "held_out_half_coverage_pct": round(mean(cov), 1),
                "held_out_coverage_min_max": [round(min(cov), 1), round(max(cov), 1)],
                "held_out_tasks_solved_mean": round(mean([c * s / 100 for c, s in zip(cov, nsel)]), 2),
                "selection_half_pass1": round(mean(p1_sel), 1), "held_out_half_pass1": round(mean(p1_out), 1)}

    # B. beta-binomial empirical Bayes on all 50 tasks
    a, b = fit_beta(list(k.values()), n)
    post = {t: (a + k[t]) / (a + b + n) for t in pool}
    exp_pass1 = 100 * mean(list(post.values()))
    exp_pass10 = sum(1 - posterior_expect_miss10(a, b, k[t], n) for t in pool)
    naive_pass10 = sum(1 - (1 - k[t] / n) ** 10 for t in pool)
    eb = {"beta_a": round(a, 3), "beta_b": round(b, 3),
          "expected_fresh_nomem_pass1": round(exp_pass1, 1),
          "inflation_pts": round(in_sample_pass1 - exp_pass1, 1),
          "expected_fresh_nomem_pass10": round(exp_pass10, 1),
          "naive_plugin_fresh_pass10": round(naive_pass10, 1),
          "posterior_rate_by_task": {t: round(100 * post[t], 1) for t in sorted(pool, key=int)}}

    out = {
        "paper_text_p73": "every task with at least 50% no-memory solvability across the ten runs",
        "archive_readme": "the no-memory anchor is 1.0 by construction (zs_pass)",
        "zero_shot_tasks": len(zs), "solved_at_least_once": len(solved_once), "at_least_50pct": len(ge50),
        "pool_is_solved_at_least_once": set(pool) == set(solved_once),
        "pool_is_at_least_50pct": set(pool) == set(ge50),
        "pool_tasks_below_50pct": sorted((t for t in pool if k[t] < 5), key=int),
        "in_sample_nomem_pass1": round(in_sample_pass1, 2), "in_sample_nomem_pass10": len(pool),
        "split_half_check": split, "split_half_coverage_exhaustive": coverage, "empirical_bayes": eb,
        "test": ("The fresh GPT-5.4 no-memory arm on all 33 tasks is the direct test: if selection explains part "
                 "of the baseline, its pass@1 should land near the empirical-Bayes estimate, below 58.5."),
    }
    # 19-task pool (Fig. 2 / §4.1 / Table 19 line) against the same archived zero-shot file
    from finding_overwrite import POOL19
    p19 = [str(t["task_id"]) for t in json.loads(POOL19.read_text())]
    acc19 = [100 * sum(zs[t][i] for t in p19) / len(p19) for i in range(n)]
    thr = {f">={j}/10": sorted(t for t in zs if k[t] >= j) for j in range(1, 11)}
    out["pool19"] = {
        "paper": {"fig2_caption_p3": "a 19-problem ARC-AGI slice it solves at 100% without memory (dashed ceiling)",
                  "sec4_1_p6": "a 19-problem slice of the ARC-AGI Stream that GPT-5.4 solves at 100% accuracy without memory",
                  "L1_p73": "Repeating the 19-task regression (problems GPT-5.4 solves at 100% without memory; §4) ten times",
                  "sec1_p2": "GPT-5.4 first solves a set of ARC-AGI problems at 100% accuracy with no memory"},
        "archive_readme": "the tasks the model already solved with no memory at all (zs_pass = zero-shot pass); "
                          "the no-memory anchor is 1.0 by construction",
        "n_tasks": len(p19), "all_in_zero_shot_file": set(p19) <= set(zs),
        "archived_zero_shot_pass1": round(sum(acc19) / n, 2),
        "archived_zero_shot_std_ddof0": round((sum((a - sum(acc19) / n) ** 2 for a in acc19) / n) ** 0.5, 2),
        "archived_zero_shot_pass10": f"{sum(any(zs[t]) for t in p19)}/{len(p19)}",
        "per_task_successes_out_of_10": sorted(k[t] for t in p19),
        "subset_of_33task_pool": set(p19) <= set(pool),
        "matches_threshold_rule": [r for r, ts in thr.items() if set(ts) == set(p19)],
        "threshold_set_sizes": {r: len(ts) for r, ts in thr.items()},
        "outside_pool_with_>=5/10": {t: k[t] for t in sorted(zs) if t not in p19 and k[t] >= 5},
        "other_archived_no_memory_runs_on_these_tasks": "none found (the 19-task line has no no-memory cell; "
                                                        "zero_shot.jsonl.gz is the only archived no-memory run)",
    }
    write_json(RESULTS / "finding_selection.json", out)

    print("== Finding 1: pool selection ==")
    print(f"  paper p.73: '>= 50% no-memory solvability'   archive README: '1.0 by construction'")
    print(f"  50 zero-shot tasks: {len(solved_once)} solved >= 1/10, {len(ge50)} solved >= 5/10")
    print(f"  33-task pool == solved >= 1/10: {out['pool_is_solved_at_least_once']}   == >= 50%: {out['pool_is_at_least_50pct']}")
    print(f"  pool tasks below 50%: {len(out['pool_tasks_below_50pct'])} {out['pool_tasks_below_50pct']}")
    print(f"  in-sample no-memory: pass@1 {in_sample_pass1:.2f}, pass@10 {len(pool)}/33 (pass@10 = 33/33 by construction)")
    print(f"  A. split-half (select on 5 samples, score on the other 5, {split['n_splits']} splits): "
          f"{split['selection_half_pass1']} -> {split['held_out_half_pass1']} "
          f"(inflation {split['inflation_pts_mean']} pts, 90% range {split['inflation_pts_p05_p95']})")
    print(f"  A2. coverage, all {coverage['n_splits']} 5/5 splits: selection half 100% (by construction) -> held-out "
          f"{coverage['held_out_half_coverage_pct']}% of {coverage['mean_selected_tasks']} selected tasks "
          f"(range {coverage['held_out_coverage_min_max']}); pass@1 {coverage['selection_half_pass1']} -> {coverage['held_out_half_pass1']}")
    q = out["pool19"]
    print(f"  19-task pool vs archived zero-shot file: pass@1 {q['archived_zero_shot_pass1']}, pass@10 "
          f"{q['archived_zero_shot_pass10']}; matches threshold rule: {q['matches_threshold_rule'] or 'none'}; "
          f"per-task successes {q['per_task_successes_out_of_10']}; outside pool with >=5/10: {q['outside_pool_with_>=5/10']}")
    print(f"  B. beta-binomial EB (Beta({a:.2f}, {b:.2f}) fitted on 50 tasks): expected fresh no-memory "
          f"pass@1 {eb['expected_fresh_nomem_pass1']} (inflation {eb['inflation_pts']} pts), "
          f"pass@10 {eb['expected_fresh_nomem_pass10']}/33 (plug-in {eb['naive_plugin_fresh_pass10']})")
    return out


if __name__ == "__main__":
    main()
