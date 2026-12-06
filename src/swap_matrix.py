"""Part 1: entry-swap matrix. Does a frozen single entry help the tasks of its own family?

select (free): mechanical snapshot rule on the fresh GPT-5.4 consolidation (canary). For each family without an
  evaluated entry, take the LAST snapshot in epochs 6-10 (steps 166-330) whose memory has exactly one entry and
  whose entry the TF-IDF matcher (finding_overwrite.py) assigns to that family; if none, the last such snapshot
  anywhere. The two families already evaluated keep their entries: compose_horizontal = step 33 (epoch-1 memory,
  1-stage eval in full33/eval_ep1_1s) and detect_largest_objects_select = step 330 (epoch-10 memory, 1-stage
  eval in full33/eval_ep10_1s). Writes results/swap_matrix_selection.json and one shim per new entry under
  results/runs/gpt54_fresh_check/swap/shim_<family>.

score (free, after the paid evals): 6x6 table entry family x task family (pass@1, 1 sample), diagonal vs
  off-diagonal averages, and the primary within-task test: for each task, its score with its own family's entry
  minus its mean score with the other five entries; mean over tasks; sign-flip permutation test (100,000 draws,
  two-sided) and exact two-sided sign test on tasks with a non-zero difference. Writes results/swap_matrix.json.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

from aggregate import read_eval_dir
from common import ARCHIVE_33, RESULTS, write_json
from failure_analysis import entry_text, load_entries
from harness import build_shim
from writing import LINK

FRESH = RESULTS / "runs" / "gpt54_fresh_check"
CONSOL = FRESH / "canary" / "consol"
SWAP = FRESH / "swap"
EXISTING = {"compose_horizontal": (33, FRESH / "full33" / "eval_ep1_1s"),
            "detect_largest_objects_select": (330, FRESH / "full33" / "eval_ep10_1s")}
FAMILIES = ["compose_horizontal", "detect_color_property", "detect_inside_frame_relation",
            "detect_key_marker_rule", "detect_largest_objects_select", "group_by_shape_then_select"]


def select() -> dict:
    rows = json.loads((RESULTS / "finding_overwrite.json").read_text())["fresh_gpt54_all_steps"]["rows"]
    n_entries = {r["step"]: len(load_entries(CONSOL / f"step_{r['step']:03d}" / "memory.json")) for r in rows}
    out = {"rule": "last single-entry snapshot in steps 166-330 assigned to the family by the TF-IDF matcher; "
                   "else last single-entry snapshot anywhere", "entries": {}}
    for fam in FAMILIES:
        if fam in EXISTING:
            step, ev = EXISTING[fam]
            how = "existing (already evaluated with 1-stage)"
        else:
            cand = [r for r in rows if r["predicted_strategy"] == fam and n_entries[r["step"]] == 1]
            late = [r for r in cand if 166 <= r["step"] <= 330]
            if not cand:
                raise SystemExit(f"no single-entry snapshot is assigned to {fam}")
            step = (late or cand)[-1]["step"]
            how = "epochs 6-10" if late else "fallback: anywhere (none in epochs 6-10)"
            ev = SWAP / f"eval_swap_{fam}"
            build_shim(CONSOL, step, SWAP / f"shim_{fam}")
        r = next(x for x in rows if x["step"] == step)
        out["entries"][fam] = {
            "step": step, "epoch": (step - 1) // 33 + 1, "selection": how,
            "matcher_predicted_task": r["predicted_task"], "matcher_sim": r["sim"],
            "matcher_family": r["predicted_strategy"],
            "task_streamed_at_step": r.get("lag0_task"), "family_streamed_at_step": r.get("lag0_strategy"),
            "entry_text": entry_text(load_entries(CONSOL / f"step_{step:03d}" / "memory.json")[0]),
            "eval_dir": str(ev.relative_to(RESULTS.parent)),
        }
    write_json(RESULTS / "swap_matrix_selection.json", out)
    for fam, e in out["entries"].items():
        print(f"  {fam:30s} step {e['step']:3d} (epoch {e['epoch']:2d}, {e['selection']}); matcher -> {e['matcher_family']} "
              f"via task {e['matcher_predicted_task']} sim {e['matcher_sim']}; streamed {e['task_streamed_at_step']}")
    return out


def sign_test_p(pos: int, neg: int) -> float:
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score() -> dict:
    sel = json.loads((RESULTS / "swap_matrix_selection.json").read_text())["entries"]
    pool = json.loads((ARCHIVE_33 / "tasks" / "frozen_tasks_33.json").read_text())
    fam = {str(t["task_id"]): t["gt_primary_strategy_id"] for t in pool}
    res = {f: read_eval_dir(RESULTS.parent / e["eval_dir"]) for f, e in sel.items()}
    missing = {f: sorted(set(fam) - set(r)) for f, r in res.items() if set(fam) - set(r)}
    if missing:
        raise SystemExit(f"incomplete evals: { {f: len(m) for f, m in missing.items()} }")
    sc = {f: {t: int(v[0]) for t, v in r.items()} for f, r in res.items()}
    table = {ef: {tf: round(100 * sum(sc[ef][t] for t in fam if fam[t] == tf) / sum(fam[t] == tf for t in fam), 1)
                  for tf in FAMILIES} for ef in FAMILIES}
    diag = [sc[fam[t]][t] for t in fam]
    off = [sc[ef][t] for t in fam for ef in FAMILIES if ef != fam[t]]
    d = {t: sc[fam[t]][t] - sum(sc[ef][t] for ef in FAMILIES if ef != fam[t]) / 5 for t in fam}
    obs = sum(d.values()) / len(d)
    rng = random.Random(0)
    vals, hits, N = list(d.values()), 0, 100_000
    for _ in range(N):
        hits += abs(sum(v if rng.random() < 0.5 else -v for v in vals) / len(vals)) >= abs(obs) - 1e-12
    pos, neg = sum(v > 0 for v in vals), sum(v < 0 for v in vals)
    out = {"n_tasks": len(fam), "samples_per_cell": 1,
           "table_pass1_entry_family_x_task_family": table,
           "tasks_per_family": {f: sum(fam[t] == f for t in fam) for f in FAMILIES},
           "diagonal_pass1": round(100 * sum(diag) / len(diag), 1), "off_diagonal_pass1": round(100 * sum(off) / len(off), 1),
           "primary_within_task": {"mean_own_minus_mean_other5_pts": round(100 * obs, 1),
                                   "p_sign_flip_permutation_two_sided": round((hits + 1) / (N + 1), 5),
                                   "tasks_positive": pos, "tasks_negative": neg, "tasks_zero": len(vals) - pos - neg,
                                   "p_sign_test_two_sided": round(sign_test_p(pos, neg), 5),
                                   "per_task": {t: round(v, 3) for t, v in sorted(d.items(), key=lambda x: int(x[0]))}}}
    write_json(RESULTS / "swap_matrix.json", out)
    print("entry family \\ task family: " + "  ".join(f[:10] for f in FAMILIES))
    for ef in FAMILIES:
        print(f"  {ef:30s} " + "  ".join(f"{table[ef][tf]:>10}" for tf in FAMILIES))
    print(f"  diagonal {out['diagonal_pass1']}  off-diagonal {out['off_diagonal_pass1']}")
    print(f"  primary: {out['primary_within_task']}")
    return out


PREREG = ("Pre-registration: `results/prediction_swap_matrix.md`, local git commit `d479d04`, Hub commit "
          "`438fbd0a014bc2f16523f695e36de761656cc250` (2026-12-05 21:06:22 UTC), both made before any Part 1 call.")


def report() -> None:
    """Write results/swap_matrix.md (scored results + exploratory section) from results/swap_matrix.json."""
    d = json.loads((RESULTS / "swap_matrix.json").read_text())
    t, n, p = d["table_pass1_entry_family_x_task_family"], d["tasks_per_family"], d["primary_within_task"]
    L = ["# Entry-swap matrix (Part 1): results", "",
         "Section: extensions (not a reproduction of a paper result). " + PREREG, "",
         "Scale: GPT-5.4 (`gpt-5.4-2026-03-05`), 1-stage, 33 tasks × **1 sample** per entry, entries from **one** fresh "
         "consolidation. Fresh single-sample results; described as consistent / not consistent with the prediction only.", "",
         "## Primary within-task test (pre-registered)", "",
         f"- Mean over 33 tasks of [own-family entry − mean of the other five entries]: **{p['mean_own_minus_mean_other5_pts']:+.1f} pass@1 points**.",
         f"- Sign-flip permutation (100,000 draws, two-sided): **p = {p['p_sign_flip_permutation_two_sided']}**.",
         f"- Sign test (two-sided, ties dropped): {p['tasks_positive']} positive, {p['tasks_negative']} negative, "
         f"{p['tasks_zero']} zero; p = {p['p_sign_test_two_sided']}.",
         "- Pre-registered criterion (mean > 0 and permutation p < 0.05): **"
         + ("met" if p["mean_own_minus_mean_other5_pts"] > 0 and p["p_sign_flip_permutation_two_sided"] < 0.05 else "not met") + "**.", "",
         "## 6×6 table (descriptive only; 3–8 tasks per family, 1 sample per cell)", "",
         "Rows: entry family. Columns: task family (n tasks). Cells: pass@1 (%).", "",
         "| entry \\ task | " + " | ".join(f"{f} ({n[f]})" for f in FAMILIES) + " |", "|---|" + "---|" * len(FAMILIES)]
    for e in FAMILIES:
        L.append(f"| {e} | " + " | ".join(f"**{t[e][f]}**" if e == f else f"{t[e][f]}" for f in FAMILIES) + " |")
    L += ["", f"Diagonal pass@1 {d['diagonal_pass1']} vs off-diagonal {d['off_diagonal_pass1']}.", "",
          "The compose_horizontal and detect_largest_objects_select rows reuse the earlier 1-stage evals (epoch-1 and "
          "epoch-10 memories); the other four rows were evaluated in Part 1. Same model, harness, settings and tasks. "
          "Per-task differences: `results/swap_matrix.json`.", "", LINK, ""]
    (RESULTS / "swap_matrix.md").write_text("\n".join(L))
    exploratory()


# Verbatim operation clause of each frozen entry (from results/swap_matrix_selection.json) and whether it erases objects.
OPERATION = {
    "compose_horizontal": ("mark the center cell of every such object with a designated color", False),
    "detect_color_property": ("drawing a border of a specified color around them while leaving all other objects unchanged", False),
    "detect_inside_frame_relation": ("remove the frame and all objects outside it, then for each object strictly inside the frame clear its center mark", True),
    "detect_key_marker_rule": ("if the marker color is not the designated keep signal then erase every other object's cells", True),
    "detect_largest_objects_select": ("erase every object whose size is smaller than that maximum", True),
    "group_by_shape_then_select": ("erase all objects whose signature differs from that majority shape, and recolor the surviving majority-shape objects", True),
}


def exploratory() -> str:
    """Append the 'Exploratory (not pre-registered)' section to results/swap_matrix.md. Facts only."""
    d = json.loads((RESULTS / "swap_matrix.json").read_text())
    sel = json.loads((RESULTS / "swap_matrix_selection.json").read_text())["entries"]
    t, n = d["table_pass1_entry_family_x_task_family"], d["tasks_per_family"]
    for f, (clause, _) in OPERATION.items():
        assert clause in sel[f]["entry_text"], f"operation clause not verbatim in {f}"
    IF = "detect_inside_frame_relation"
    col = sorted(((t[e][IF], e) for e in FAMILIES), reverse=True)
    L = ["## Exploratory (not pre-registered)", "",
         "Descriptive observations added after scoring. 1 sample per cell; not tested.", "",
         f"**1. The {IF} entry on its own family.** On the {n[IF]} {IF} tasks, pass@1 by entry: "
         + "; ".join(f"{e} {v}" for v, e in col) + f". The {IF} entry scores {t[IF][IF]}, below "
         + ", ".join(e for v, e in col if v > t[IF][IF]) + ". Its text prescribes: \"" + OPERATION[IF][0] + "\".", "",
         "**2. Off-diagonal pass@1 per entry** (mean over the five other task families; task-weighted mean in brackets), "
         "next to the entry's operation clause (verbatim).", "",
         "| entry | off-diagonal pass@1 | erases objects? | operation clause (verbatim) |", "|---|---|---|---|"]
    for e in FAMILIES:
        oth = [f for f in FAMILIES if f != e]
        fm = sum(t[e][f] for f in oth) / len(oth)
        tw = sum(t[e][f] * n[f] for f in oth) / sum(n[f] for f in oth)
        L.append(f"| {e} | {fm:.1f} [{tw:.1f}] | {'yes' if OPERATION[e][1] else 'no'} | \"{OPERATION[e][0]}\" |")
    sec = "\n".join(L) + "\n"
    md = (RESULTS / "swap_matrix.md").read_text()
    if "## Exploratory (not pre-registered)" in md:
        md = md[:md.index("## Exploratory (not pre-registered)")].rstrip() + "\n\n"
    md = md.replace("<!-- WILL WRITES THIS -->", "").replace(LINK, "").rstrip() + "\n\n" + sec + "\n" + LINK + "\n"
    (RESULTS / "swap_matrix.md").write_text(md)
    print(sec)
    return sec


if __name__ == "__main__":
    {"select": select, "score": score, "exploratory": exploratory, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "select"]()
