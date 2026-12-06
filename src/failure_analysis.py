"""Stage 2: per-task failure analysis and memory-buffer (collapse) analysis. CPU only.

Ported from the ML Intern version (published in will13cb/arc-stream-table2-verification)
to read the local author repo instead of GitHub raw URLs, and to write machine-readable
output. The keyword matcher below is a heuristic; the hand classification in RESULTS.md
of the earlier dataset was done by reading the entries, not by this matcher.

Also exposes buffer_curve(), reused on fresh consolidation runs to get entries/chars per epoch.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from common import ARCHIVE_33, RESULTS, maybe_literal, write_json

MEM = ARCHIVE_33 / "memory"


def entry_text(e) -> str:
    if isinstance(e, dict):
        return str(e.get("solve_strategy") or e.get("strategy") or e.get("text") or json.dumps(e))
    return str(e)


def load_entries(path: Path) -> list:
    """Accepts a strategies list file, or a fresh-run step_NNN/memory.json (payload.strategies)."""
    obj = maybe_literal(path.read_text())
    if isinstance(obj, dict):
        obj = (obj.get("payload") or obj).get("strategies", obj.get("entries", []))
    return list(obj)


def buffer_curve(consol_dir: Path, steps_per_epoch: int, n_epochs: int = 10) -> list[dict]:
    """Entries and characters at the end of every epoch of a fresh consolidation run."""
    out = []
    for ep in range(1, n_epochs + 1):
        step = ep * steps_per_epoch
        cands = [consol_dir / f"step_{step:03d}" / "memory.json",
                 consol_dir / f"strategies_step_{step}.json"]
        p = next((c for c in cands if c.exists()), None)
        if p is None:
            out.append({"epoch": ep, "step": step, "entries": None, "chars": None})
            continue
        ents = load_entries(p)
        out.append({"epoch": ep, "step": step, "entries": len(ents),
                    "chars": sum(len(entry_text(e)) for e in ents),
                    "texts": [entry_text(e) for e in ents]})
    return out


def main() -> dict:
    arch = json.loads((RESULTS / "archive_recompute.json").read_text())
    cells = arch["cells"]
    pool = {str(t["task_id"]): t for t in json.loads((ARCHIVE_33 / "tasks/frozen_tasks_33.json").read_text())}
    nomem, ep1, ep10 = (cells[c]["per_task_acc"] for c in ("no_memory", "ep1_2stage", "ep10_2stage"))

    # ---- buffers ----
    buffers = {}
    for ep in (1, 10):
        ents = load_entries(MEM / "33task_shims" / f"_stream_shim_ep{ep}" / "strategies_end.json")
        buffers[f"33task_ep{ep}"] = {"entries": len(ents), "chars": [len(entry_text(e)) for e in ents],
                                     "texts": [entry_text(e) for e in ents]}
    cfg = json.loads((MEM / "33task_shims" / "_stream_shim_ep10" / "config.json").read_text())
    curve19 = []
    for p in sorted((MEM / "19task_per_epoch").glob("strategies_step_*.json"),
                    key=lambda p: int(p.stem.split("_")[-1])):
        ents = load_entries(p)
        curve19.append({"step": int(p.stem.split("_")[-1]), "entries": len(ents),
                        "chars": sum(len(entry_text(e)) for e in ents)})

    # ---- flips ----
    flips = [t for t in sorted(pool, key=int) if nomem[t] > 0 and ep10[t] == 0]
    degraded = [t for t in sorted(pool, key=int) if nomem[t] > 0 and 0 < ep10[t] < nomem[t] - 30]
    survived = [t for t in pool if ep10[t] > 0]
    fam = lambda t: pool[t].get("gt_task_family")
    fam_total = Counter(fam(t) for t in pool)
    fam_flip = Counter(fam(t) for t in flips)
    ep1_zero = [t for t in sorted(pool, key=int) if ep1[t] == 0]

    out = {
        "consolidation_config_archived": {k: cfg.get(k) for k in
                                          ("memory", "history", "backend", "bsz", "trace_source", "model",
                                           "reasoning_effort", "n_steps", "history_cap", "force_period",
                                           "extraction_prompt")},
        "buffers_archived": buffers,
        "buffer_curve_19task": curve19,
        "flips_solved_to_failed": flips,
        "degraded_gt30pp": degraded,
        "family_flip_rate": {f: f"{fam_flip.get(f, 0)}/{n}" for f, n in sorted(fam_total.items())},
        "fragility": {
            "median_nomem_acc_flipped": statistics.median(nomem[t] for t in flips),
            "median_nomem_acc_survived": statistics.median(nomem[t] for t in survived),
            "flipped_with_nomem_le_30": sum(1 for t in flips if nomem[t] <= 30),
        },
        "ep1_zero_tasks": ep1_zero,
        "ep1_zero_and_ep10_zero": sorted(set(ep1_zero) & set(flips), key=int),
    }
    write_json(RESULTS / "failure_analysis.json", out)

    print("== Archived consolidated buffers (33-task, GPT-5.4) ==")
    for k, b in buffers.items():
        print(f"  {k}: {b['entries']} entr{'y' if b['entries'] == 1 else 'ies'}, chars {b['chars']}")
        for t in b["texts"]:
            print(f"     \"{t[:160]}{'…' if len(t) > 160 else ''}\"")
    print(f"  archived consolidation config: {out['consolidation_config_archived']}")
    print("  19-task buffer per epoch (entries/chars): " +
          ", ".join(f"{c['entries']}/{c['chars']}" for c in curve19))
    print(f"\n== Flips (no-memory > 0 -> ep10 2-stage 0/10): {len(flips)} ==\n  {flips}")
    print(f"  degraded > 30pp (not to zero): {degraded}")
    print(f"  family flip rate: {out['family_flip_rate']}")
    print(f"  fragility: {out['fragility']}")
    print(f"  ep1 0/10 tasks: {ep1_zero}; also 0/10 at ep10: {out['ep1_zero_and_ep10_zero']}")
    return out


if __name__ == "__main__":
    main()
