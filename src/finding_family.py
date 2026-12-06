"""Step 2a: accuracy by strategy family, last-streamed family vs the other five.

With Force consolidation at batch size 1 the buffer ends up holding one entry that describes the task streamed
last (finding_overwrite.py). The 33-task stream ends at step 330 with task 234
(gt_primary_strategy_id = detect_largest_objects_select); epoch 1 ends at step 33 with task 211
(compose_horizontal). This script splits each arm's pass@1 by the pool's gt_primary_strategy_id and reports,
for the family of the epoch's last-streamed task ("target") and for the other five families pooled:

  pass@1 per arm, the change vs the no-memory arm of the same source, and target-minus-others.

Sources: the archived GPT-5.4 cells (10 samples; no-memory = zero_shot.jsonl.gz restricted to the pool, which
is in-sample, see finding_selection.py) and the fresh GPT-5.4 run in results/runs/gpt54_fresh_check/full33
(1 sample per task). Model-free; writes results/finding_family.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import Counter, defaultdict

from common import ARCHIVE_33, RESULTS, ZERO_SHOT_GZ, maybe_literal, read_jsonl, write_json
from aggregate import read_eval_dir
from finding_overwrite import ORDER33, consumed

FRESH = RESULTS / "runs" / "gpt54_fresh_check" / "full33"
ARMS = {  # arm -> (epoch, archived per-task-results arm, fresh eval dir)
    "no_memory": (None, None, "eval_zero_shot"),
    "ep1_2stage": (1, "eval/33task_ep1_2stage", "eval_ep1"),
    "ep10_2stage": (10, "eval/33task_ep10_2stage", "eval_ep10"),
    "ep1_1stage": (1, "eval/33task_ep1_1stage", "eval_ep1_1s"),
    "ep10_1stage": (10, "eval/33task_ep10_1stage", "eval_ep10_1s"),
}


def archived_outcomes() -> dict[str, dict[str, list[bool]]]:
    out: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in read_jsonl(ARCHIVE_33 / "per-task-results.jsonl"):
        for arm, (_, a, _) in ARMS.items():
            if a == r["arm"]:
                out[arm][str(r["task_id"])].append(bool(r["success"]))
    for r in read_jsonl(ZERO_SHOT_GZ):
        s = sorted(maybe_literal(r["samples"]), key=lambda x: int(x["sample"]))
        out["no_memory"][str(r["task_id"])] = [bool(x["passed"]) for x in s]
    return out


def fresh_outcomes(run: Path | None = None) -> dict[str, dict[str, list[bool]]]:
    """Outcomes of a fresh run. A run without its own no-memory arm uses the full33 no-memory eval
    (same model and settings, 1 sample) as its no-memory reference."""
    run = Path(run) if run else FRESH
    out = {arm: read_eval_dir(run / d) for arm, (_, _, d) in ARMS.items()}
    if not out["no_memory"]:
        out["no_memory"] = read_eval_dir(FRESH / "eval_zero_shot")
    return out


def acc(outcomes: dict[str, list[bool]], tasks: list[str]) -> tuple[float | None, int, int]:
    rows = [x for t in tasks for x in outcomes.get(t, [])]
    return (round(100 * sum(rows) / len(rows), 1) if rows else None), sum(rows), len(rows)


def split(src: dict[str, dict[str, list[bool]]], fam: dict[str, str], target: str) -> dict:
    tgt = [t for t in fam if fam[t] == target]
    oth = [t for t in fam if fam[t] != target]
    res = {}
    for arm in ARMS:
        if not src.get(arm):
            continue
        a_t, s_t, n_t = acc(src[arm], tgt)
        a_o, s_o, n_o = acc(src[arm], oth)
        res[arm] = {"target_pass1": a_t, "target_solved_rows": f"{s_t}/{n_t}",
                    "others_pass1": a_o, "others_solved_rows": f"{s_o}/{n_o}",
                    "target_minus_others": None if a_t is None or a_o is None else round(a_t - a_o, 1)}
    base = res.get("no_memory")
    if base:
        for arm, r in res.items():
            if arm != "no_memory":
                r["target_change_vs_nomem"] = round(r["target_pass1"] - base["target_pass1"], 1)
                r["others_change_vs_nomem"] = round(r["others_pass1"] - base["others_pass1"], 1)
    return res


def per_family(src: dict[str, dict[str, list[bool]]], fam: dict[str, str]) -> dict:
    fams = sorted(set(fam.values()))
    return {arm: {f: acc(src[arm], [t for t in fam if fam[t] == f])[0] for f in fams}
            for arm in ARMS if src.get(arm)}


def main(run: Path | None = None, tag: str = "") -> dict:
    pool = json.loads((ARCHIVE_33 / "tasks" / "frozen_tasks_33.json").read_text())
    fam = {str(t["task_id"]): t["gt_primary_strategy_id"] for t in pool}
    last = {1: consumed(ORDER33, 33), 10: consumed(ORDER33, 330)}
    target = {ep: fam[t] for ep, t in last.items()}
    arch, fresh = archived_outcomes(), fresh_outcomes(run)
    fresh_n = {arm: len(v) for arm, v in fresh.items()}

    ow = json.loads((RESULTS / "finding_overwrite.json").read_text()) if (RESULTS / "finding_overwrite.json").exists() else {}
    entry_match = {}
    for key, step in (("fresh_gpt54_epoch_ends", 33), ("fresh_gpt54_epoch_ends", 330),
                      ("archived_33task_epoch_ends", 33), ("archived_33task_epoch_ends", 330)):
        for r in ow.get(key, {}).get("rows", []):
            if r["step"] == step:
                entry_match[f"{key.replace('_epoch_ends', '')}_step{step}"] = r["predicted_strategy"]

    out = {"family_sizes": dict(Counter(fam.values())),
           "last_streamed": {f"epoch{ep}": {"step": 33 * ep, "task": last[ep], "family": target[ep]} for ep in last},
           "final_entry_matched_family": entry_match,
           "fresh_tasks_per_arm": fresh_n,
           "note": "archived = 10 samples per task; fresh = 1 sample per task; archived no-memory is in-sample "
                   "(the pool was selected on those samples)"}
    for name, src in (("archived", arch), ("fresh", fresh)):
        out[name] = {
            f"target_epoch10_{target[10]}": split(src, fam, target[10]),
            f"target_epoch1_{target[1]}": split(src, fam, target[1]),
            "per_family_pass1": per_family(src, fam),
        }
    out["fresh_run"] = str((Path(run).resolve() if run else FRESH).relative_to(RESULTS.parent))
    write_json(RESULTS / f"finding_family{tag}.json", out)

    print("== Step 2a: pass@1 by strategy family ==")
    print(f"  family sizes: {out['family_sizes']}")
    print(f"  last streamed: {out['last_streamed']}")
    print(f"  final entry matched family (TF-IDF): {entry_match}")
    for name in ("archived", "fresh"):
        for ep in (10, 1):
            key = f"target_epoch{ep}_{target[ep]}"
            print(f"  [{name}] target = {target[ep]} (last streamed at epoch {ep})")
            for arm, r in out[name][key].items():
                print(f"    {arm:12s} target {r['target_pass1']!s:>5} ({r['target_solved_rows']:>7})  "
                      f"others {r['others_pass1']!s:>5} ({r['others_solved_rows']:>7})  "
                      f"t-o {r['target_minus_others']!s:>6}  "
                      f"d_vs_nomem t {r.get('target_change_vs_nomem', '')!s:>6} o {r.get('others_change_vs_nomem', '')!s:>6}")
    return out


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
