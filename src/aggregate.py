"""Stage 4: aggregate fresh-run outcomes and per-call costs into results/.

  results/calls/<track>/<run>.jsonl   per-call ledger written by the metering proxy
  results/costs.json                  totals per track and run (+ per-call rows for gpt54_fresh_check)
  results/fresh_<track>.json          pass@1 / pass@k per arm for every fresh run found
"""
from __future__ import annotations

import json
from pathlib import Path

from common import BUDGET_LIMITS, PAPER, RESULTS, TRACK_PROVIDER, pass_stats, read_jsonl, write_json

CALLS = RESULTS / "calls"
RUNS = RESULTS / "runs"


def read_eval_dir(out_dir: Path) -> dict[str, list[bool]]:
    """task_id -> per-sample outcomes, from the harness's master_log.jsonl (one line per finished task)."""
    ml = out_dir / "master_log.jsonl"
    if not ml.exists():
        return {}
    out = {}
    for r in read_jsonl(ml):
        if r.get("samples"):
            out[str(r["task_id"])] = [bool(s["passed"]) for s in r["samples"]]
        else:
            out[str(r["task_id"])] = [bool(r["solve_passed"])]
    return out


def aggregate_costs() -> dict:
    costs = {}
    for track_dir in sorted(p for p in CALLS.glob("*") if p.is_dir()):
        track = {"runs": {}, "total_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        for f in sorted(track_dir.glob("*.jsonl")):
            rows = read_jsonl(f)
            ok = [r for r in rows if r["status"] == 200]
            run = {"calls": len(rows), "upstream_errors": len(rows) - len(ok),
                   "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
                   "completion_tokens": sum(r["completion_tokens"] for r in rows),
                   "usd": round(sum(r["usd"] for r in rows), 4),
                   "max_prompt_tokens": max((r["prompt_tokens"] for r in rows), default=0),
                   "calls_over_long_ctx": sum(r.get("over_long_ctx", False) for r in rows),
                   "models": sorted({r["model"] for r in rows})}
            if track_dir.name == "gpt54_fresh_check":
                run["per_call"] = [{k: r[k] for k in ("t", "status", "prompt_tokens", "completion_tokens",
                                                      "cached_tokens", "usd", "latency_s")} for r in rows]
            track["runs"][f.stem] = run
            for k in ("prompt_tokens", "completion_tokens", "calls"):
                track[k] += run[k]
            track["total_usd"] = round(track["total_usd"] + run["usd"], 4)
        costs[track_dir.name] = track
    # Spend recorded outside the proxy ledgers (e.g. Modal GPU time from Modal's billing), added by hand
    extra_f = RESULTS / "costs_external.json"
    extra = json.loads(extra_f.read_text()) if extra_f.exists() else {}
    spent = {prov: 0.0 for prov in BUDGET_LIMITS}
    for t, v in costs.items():
        spent[TRACK_PROVIDER.get(t, "unknown")] = spent.get(TRACK_PROVIDER.get(t, "unknown"), 0.0) + v["total_usd"]
    for prov, items in extra.items():
        spent[prov] = spent.get(prov, 0.0) + sum(i["usd"] for i in items)
    budget = {prov: {"limit_usd": lim, "spent_usd": round(spent.get(prov, 0.0), 4),
                     "remaining_usd": round(lim - spent.get(prov, 0.0), 4)} for prov, lim in BUDGET_LIMITS.items()}
    costs = {"budget_by_provider": budget, "external_spend": extra, "tracks": costs}
    write_json(RESULTS / "costs.json", costs)
    return costs


def provider_spent(provider: str) -> float:
    return aggregate_costs()["budget_by_provider"][provider]["spent_usd"]


def aggregate_fresh() -> dict:
    out = {}
    for track_dir in sorted(p for p in RUNS.glob("*") if p.is_dir()):
        runs = {}
        for run_dir in sorted(p for p in track_dir.glob("*") if p.is_dir()):
            arms = {}
            for arm_dir in sorted(run_dir.glob("eval_*")):
                m = read_eval_dir(arm_dir)
                if m:
                    arms[arm_dir.name.removeprefix("eval_")] = pass_stats(m)
            meta = run_dir / "run_meta.json"
            runs[run_dir.name] = {"meta": json.loads(meta.read_text()) if meta.exists() else {},
                                  "arms": arms}
            curve = run_dir / "buffer_curve.json"
            if curve.exists():
                runs[run_dir.name]["buffer_curve"] = json.loads(curve.read_text())
            # flips between no-memory and ep10 on the tasks both arms finished
            if "zero_shot" in arms and "ep10" in arms:
                a, b = arms["zero_shot"]["per_task_acc"], arms["ep10"]["per_task_acc"]
                common_t = sorted(set(a) & set(b), key=int)
                runs[run_dir.name]["flips_solved_to_failed"] = [t for t in common_t if a[t] > 0 and b[t] == 0]
                runs[run_dir.name]["gap_pts"] = round(arms["zero_shot"]["pass1"] - arms["ep10"]["pass1"], 2)
        out[track_dir.name] = runs
        write_json(RESULTS / f"fresh_{track_dir.name}.json", {"paper": PAPER, "runs": runs})
    return out


def main() -> None:
    costs = aggregate_costs()
    fresh = aggregate_fresh()
    print("== Budget by provider (spent / limit, remaining) ==")
    for prov, b in costs["budget_by_provider"].items():
        print(f"  {prov:7s} ${b['spent_usd']:.2f} / ${b['limit_usd']:.0f}   remaining ${b['remaining_usd']:.2f}")
    print("== Costs by track ==")
    if not costs["tracks"]:
        print("  (no paid runs yet)")
    for t, v in costs["tracks"].items():
        print(f"  {t}: ${v['total_usd']:.4f}  calls={v['calls']}  in={v['prompt_tokens']:,}  out={v['completion_tokens']:,}")
    print("== Fresh runs ==")
    if not fresh:
        print("  (none yet)")
    for t, runs in fresh.items():
        for r, d in runs.items():
            arms = ", ".join(f"{a}: {s['pass1']:.1f}% ({s['n_tasks']} tasks x {s['n_samples']})" for a, s in d["arms"].items())
            print(f"  {t}/{r}: {arms}")


if __name__ == "__main__":
    main()
