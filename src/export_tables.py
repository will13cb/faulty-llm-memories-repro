"""Flat tables for the results dataset (model-free).

  results/memory_snapshots.jsonl   one row per memory snapshot: source (fresh_consolidation_1 / _2: all 330 steps;
                                   archived_33task: epochs 1 and 10; archived_19task: 10 epoch ends), step, epoch,
                                   entry count, entry text(s), task streamed at that step and its family, and the
                                   TF-IDF matcher's predicted task / family / similarity and lag-0 match flag
                                   (from finding_overwrite*.json).
  results/per_task_outcomes_fresh.csv   one row per task: family, then 0/1 outcome (1 sample) for every fresh arm:
                                   no memory, consolidation 1 ep1/ep10 x 2-stage/1-stage, consolidation 2 ep10 x both,
                                   and the four Part 1 swap entries (1-stage).
"""
from __future__ import annotations

import csv
import json

from aggregate import read_eval_dir
from common import ARCHIVE_33, RESULTS
from failure_analysis import entry_text, load_entries

F = RESULTS / "runs" / "gpt54_fresh_check"
ARMS = [("nomem", "full33/eval_zero_shot"), ("c1_ep1_2stage", "full33/eval_ep1"), ("c1_ep10_2stage", "full33/eval_ep10"),
        ("c1_ep1_1stage", "full33/eval_ep1_1s"), ("c1_ep10_1stage", "full33/eval_ep10_1s"),
        ("c2_ep10_2stage", "consol2/eval_ep10"), ("c2_ep10_1stage", "consol2/eval_ep10_1s")] + [
    (f"swap_{f}_1stage", f"swap/eval_swap_{f}") for f in ("detect_color_property", "detect_inside_frame_relation",
                                                         "detect_key_marker_rule", "group_by_shape_then_select")]


def snapshots() -> int:
    rows = []
    srcs = [("fresh_consolidation_1", "finding_overwrite.json", "fresh_gpt54_all_steps", F / "canary" / "consol"),
            ("fresh_consolidation_2", "finding_overwrite_consol2.json", "fresh_gpt54_all_steps", F / "consol2" / "consol")]
    for name, fn, key, consol in srcs:
        for r in json.loads((RESULTS / fn).read_text())[key]["rows"]:
            ents = load_entries(consol / f"step_{r['step']:03d}" / "memory.json")
            rows.append({"source": name, "step": r["step"], "epoch": (r["step"] - 1) // 33 + 1, "n_entries": len(ents),
                         "entries": [entry_text(e) for e in ents], "streamed_task": r.get("lag0_task"),
                         "streamed_family": r.get("lag0_strategy"), "matcher_task": r["predicted_task"],
                         "matcher_family": r["predicted_strategy"], "matcher_sim": r["sim"],
                         "lag0_match": r["predicted_strategy"] == r.get("lag0_strategy")})
    ow = json.loads((RESULTS / "finding_overwrite.json").read_text())
    arch = {"archived_33task": (ow["archived_33task_epoch_ends"]["rows"], 33,
                                lambda s: ARCHIVE_33 / "memory" / "33task_shims" / f"_stream_shim_ep{s // 33}" / "strategies_end.json"),
            "archived_19task": (ow["archived_19task_epoch_ends"]["rows"], 19,
                                lambda s: ARCHIVE_33 / "memory" / "19task_per_epoch" / f"strategies_step_{s}.json")}
    for name, (rws, per, path) in arch.items():
        for r in rws:
            ents = load_entries(path(r["step"]))
            rows.append({"source": name, "step": r["step"], "epoch": r["step"] // per, "n_entries": len(ents),
                         "entries": [entry_text(e) for e in ents], "streamed_task": r.get("lag0_task"),
                         "streamed_family": r.get("lag0_strategy"), "matcher_task": r["predicted_task"],
                         "matcher_family": r["predicted_strategy"], "matcher_sim": r["sim"],
                         "lag0_match": r["predicted_strategy"] == r.get("lag0_strategy")})
    with open(RESULTS / "memory_snapshots.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def per_task() -> int:
    pool = json.loads((ARCHIVE_33 / "tasks" / "frozen_tasks_33.json").read_text())
    res = {a: read_eval_dir(F / d) for a, d in ARMS}
    with open(RESULTS / "per_task_outcomes_fresh.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "family"] + [a for a, _ in ARMS])
        for t in sorted(pool, key=lambda t: int(t["task_id"])):
            tid = str(t["task_id"])
            w.writerow([tid, t["gt_primary_strategy_id"]] + [int(res[a][tid][0]) if tid in res[a] else "" for a, _ in ARMS])
    return len(pool)


def main() -> None:
    n = snapshots()
    m = per_task()
    print(f"wrote results/memory_snapshots.jsonl ({n} snapshots), results/per_task_outcomes_fresh.csv ({m} tasks)")


if __name__ == "__main__":
    main()
