"""Compare every printed ARC-AGI Stream GPT-5.4 number in Tables 2, 17, 19, 20 and 29 with every archived cell.

For each printed value (pass@1 mean, std, or pass@10 count) we list the archived cells whose recomputed value
rounds to the printed one (pass@1 and std to 1 decimal; ddof=0 std as in the paper's tables), and separately
the cells within 0.06 of it (e.g. 55.152 -> 55.15 -> printed 55.1 is a two-step rounding, not a 1-decimal one). A printed value
with no matching cell, or matching a different cell than its neighbours in the same row, is reported as a
factual mismatch. Nothing here says why a mismatch exists.

Archived cells: results/arc_stream-self-eval/per-task-results.jsonl (8 Exp1/Exp3 cells with 10 samples;
40 Exp2 cells with 1 sample) and results/arc_200task-stream/trajectories/zero_shot.jsonl.gz (no memory, 50 tasks;
also restricted to the 33-task and 19-task pools).
Writes results/printed_vs_archive.json.
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict

from common import ARCHIVE_33, RESULTS, ZERO_SHOT_GZ, maybe_literal, read_jsonl, write_json
from finding_overwrite import POOL19

PRINTED = [  # (table, page, row, quantity, printed value)
    ("Table 2 / Table 20", "6 / 74", "No memory", "pass1", 58.5), ("Table 2 / Table 20", "6 / 74", "No memory", "std", 5.4),
    ("Table 2 / Table 20", "6 / 74", "No memory", "pass10", 33),
    ("Table 2 / Table 20", "6 / 74", "Epoch 1", "pass1", 55.1), ("Table 2 / Table 20", "6 / 74", "Epoch 1", "std", 4.9),
    ("Table 2 / Table 20", "6 / 74", "Epoch 1", "pass10", 22),
    ("Table 2 / Table 20", "6 / 74", "Epoch 10", "pass1", 38.5), ("Table 2 / Table 20", "6 / 74", "Epoch 10", "std", 5.3),
    ("Table 2 / Table 20", "6 / 74", "Epoch 10", "pass10", 20),
    ("Table 17", "73", "No memory", "pass1", 38.6), ("Table 17", "73", "No memory", "std", 3.6),
    ("Table 19", "74", "Streamed", "pass1", 55.8), ("Table 19", "74", "Streamed", "std", 7.1),
    ("Table 19", "74", "Batched", "pass1", 70.0), ("Table 19", "74", "Batched", "std", 7.8),
    ("Table 29", "77", "Streamed, epoch 10", "pass1", 47.9), ("Table 29", "77", "Streamed, epoch 10", "std", 5.0),
]


def cells() -> dict[str, dict]:
    rows: dict[str, dict[int, dict[str, bool]]] = defaultdict(lambda: defaultdict(dict))
    for r in read_jsonl(ARCHIVE_33 / "per-task-results.jsonl"):
        rows[r["arm"]][int(r["sample"])][str(r["task_id"])] = bool(r["success"])
    zs = {}
    for r in read_jsonl(ZERO_SHOT_GZ):
        for s in maybe_literal(r["samples"]):
            zs.setdefault(int(s["sample"]), {})[str(r["task_id"])] = bool(s["passed"])
    pool33 = {str(t["task_id"]) for t in json.loads((ARCHIVE_33 / "tasks" / "frozen_tasks_33.json").read_text())}
    pool19 = {str(t["task_id"]) for t in json.loads(POOL19.read_text())}
    rows["zero_shot/50task"] = zs
    rows["zero_shot/33task_pool"] = {k: {t: v for t, v in s.items() if t in pool33} for k, s in zs.items()}
    rows["zero_shot/19task_pool"] = {k: {t: v for t, v in s.items() if t in pool19} for k, s in zs.items()}
    out = {}
    for arm, samples in rows.items():
        acc = [100 * sum(s.values()) / len(s) for _, s in sorted(samples.items())]
        tasks = set().union(*[set(s) for s in samples.values()])
        out[arm] = {"n_samples": len(acc), "n_tasks": len(tasks), "pass1": st.mean(acc),
                    "std": st.pstdev(acc) if len(acc) > 1 else None,
                    "pass10": sum(any(s.get(t) for s in samples.values()) for t in tasks)}
    return out


def main() -> dict:
    cs = cells()
    res = []
    for table, page, row, q, v in PRINTED:
        if q == "pass10":
            m = [a for a, c in cs.items() if c["n_samples"] == 10 and c["pass10"] == v and c["n_tasks"] == 33]
        else:
            m = [a for a, c in cs.items() if c[q] is not None and round(c[q], 1) == v]
            near = [a for a, c in cs.items() if c[q] is not None and a not in m and abs(c[q] - v) <= 0.06]
            m += [f"{a} (within 0.06: {cs[a][q]:.3f})" for a in near]
        res.append({"table": table, "page": page, "row": row, "quantity": q, "printed": v, "matching_archived_cells": m})
    out = {"cells": {a: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in c.items()} for a, c in cs.items()},
           "printed_vs_archive": res}
    ep1 = {r["quantity"]: r["matching_archived_cells"] for r in res if r["table"].startswith("Table 2") and r["row"] == "Epoch 1"}
    out["note_A_epoch1_pass10"] = {
        "printed": "Table 2 (p.6) and Table 20 (p.74), Epoch 1: pass@1 55.1 ± 4.9, pass@10 66.7% (22/33)",
        "archived_33task_ep1_2stage": {k: cs["eval/33task_ep1_2stage"][k] for k in ("pass1", "std", "pass10")},
        "cells_matching_printed_pass1": ep1["pass1"], "cells_matching_printed_std": ep1["std"],
        "cells_matching_printed_pass10_22": ep1["pass10"],
        "statement": ("The printed epoch-1 pass@1 and std (55.1 ± 4.9) are within 0.06 of the archived 33-task epoch-1 2-stage cell (55.152 ± 4.848); that cell's "
                      "pass@10 is 27/33, not the printed 22/33. Among the archived 33-task 10-sample cells, 22/33 is the "
                      "pass@10 of the epoch-10 1-stage cell only."),
    }
    write_json(RESULTS / "printed_vs_archive.json", out)
    print("== Printed ARC-AGI Stream numbers vs archived cells ==")
    for r in res:
        print(f"  {r['table']:18s} {r['row']:20s} {r['quantity']:6s} printed {r['printed']!s:>5}  -> "
              f"{', '.join(r['matching_archived_cells']) or 'NO MATCHING ARCHIVED CELL'}")
    print("  Note A:", out["note_A_epoch1_pass10"]["statement"])
    return out


if __name__ == "__main__":
    main()
