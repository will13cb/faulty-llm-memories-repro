"""Stage the results dataset (dataset_stage/): scrubbed copy of results/ plus the dataset card. Logs are staged
separately (logs_stage/) and uploaded only after their secret-scan output has been reviewed.

Usage: python src/build_dataset.py [--logs]
"""
from __future__ import annotations

import json
import shutil
import sys

from common import ROOT
from scrub import literal_map, scrub_tree
from writing import WRITING, fill_sections

STAGE, LOGSTAGE = ROOT / "dataset_stage", ROOT / "logs_stage"
SPACE = "Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-will13cb"
TRACES = "Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-traces-will13cb"
EXPLAINER = "Neurips-2026-MLIntern-Repro/explainer-2605.12978-which-family-survives-will13cb"
P = "<!-- WILL WRITES THIS -->"

CHANGELOG_V2 = """**v2 (2026-12-05)** — corrections to v1 (v1 stays in the commit history):
1. **Removed the agent-written verdict.** v1 had a "Verdict: VERIFIED … not falsified" section written by
   the agent. Hackathon rules require the verdict reason to be written by the participant; it is now a
   placeholder.
2. **Epoch-1 pass@1 is not a 0.1pp delta.** v1 printed 55.2 ± 4.8 and called it "0.1pp rounding". The exact
   value is 55.15 ± 4.85; the paper's 55.1 ± 4.9 is the same number.
3. **The 33-task pool is "solved at least once in 10 zero-shot samples", not "≥ 50% solvable".** The paper
   (p.73) says ≥ 50%; only 19 of the 50 zero-shot tasks meet that, and 14 of the 33 pool tasks are below 50%.
   The pool equals exactly the 33 tasks with ≥ 1/10 successes, so no-memory pass@10 = 33/33 is guaranteed by
   construction (measured on the same samples that chose the tasks). Expected fresh no-memory pass@10 ≈ 30/33;
   expected pass@1 inflation is about 1 point (beta-binomial estimate; 3.8 points in a 5/5 split-half check).
   See `src/finding_selection.py` in the Space.
4. **Eval caliber.** v1 reported only the 2-stage (forced-selection) numbers. 1-stage numbers are now listed
   next to them; see `src/finding_caliber.py` in the Space.
5. **Failure analysis, fragility (RESULTS.md).** v1 said 10 of the 13 flipped tasks had no-memory pass@1 ≤ 30%
   and survivors had a median of ~80%. Correct: **7 of 13** flipped tasks are ≤ 30%; **6 of 13** were ≥ 60%,
   including three at 100% (203, 204, 224); survivors' median is **70%**.
6. **Failure analysis, degraded tasks.** v1 listed 213 and 254 as degraded > 30 points without dropping to
   zero; **225** (80% → 20%) also qualifies.

**v2.1 (2026-12-05)** — removed remaining agent-written interpretation from README.md and RESULTS.md
(sentences explaining what the numbers mean). Interpretation, verdict and takeaway are written by the
participant; their places are marked as placeholders. Data, counts and tables are unchanged."""


def card() -> str:
    return f"""---
tags:
- ml-intern
- reproduction
- arc-agi
license: mit
configs:
- config_name: per_task_outcomes
  data_files:
  - split: train
    path: results/per_task_outcomes_fresh.csv
  default: true
---

# ARC-AGI Stream Table 2 reproduction (arXiv:2605.12978v2): results, run outputs and memory snapshots

Open artifact for the reproduction of Table 2 (p.6) / Table 20 (p.74) of
["Useful Memories Become Faulty When Continuously Updated by LLMs"](https://arxiv.org/abs/2605.12978v2):
GPT-5.4 on 33 ARC-AGI Stream tasks, authors' harness
[DylanZSZ/Memory-Collapse-Eval @ adf347f](https://github.com/DylanZSZ/Memory-Collapse-Eval/tree/adf347f67a81a19fc71d2529d09108c71a1f9712).

- Repro Space (code, static results page, figures): <https://huggingface.co/spaces/{SPACE}>
- Agent traces: <https://huggingface.co/datasets/{TRACES}>
- Every headline number with its source file: [`results/SUMMARY.md`](results/SUMMARY.md)

## Verdict

{P}

## Scale (read first)

| | Samples per cell | Consolidations | Tasks |
|---|---|---|---|
| Paper / authors' archive | 10 eval samples | 1 memory per epoch | 33 |
| Fresh GPT-5.4 runs (this dataset) | **1** | **2** independent | 33 |

- Fresh runs: `gpt-5.4-2026-03-05`, reasoning effort none, harness unchanged at the pinned commit; 330-step Force
  consolidation, batch size 1, ground-truth solutions, original stream order. Single-sample SE on 33 tasks ≈ ±8–9 points.
- Fresh results are described as consistent / not consistent with archived numbers.
- Both fresh consolidations share one fresh no-memory arm (1 sample).
- Total paid spend: $15.39 (OpenAI), every call in `results/calls/` and `results/costs.json`.

## How the files were produced

All analysis is model-free and reproducible from the Space:

```bash
uv sync --frozen                     # Python 3.14 + locked packages
uv run python run_all.py fetch-runs  # downloads results/runs/ and results/calls/ from this dataset
uv run python run_all.py free        # regenerates every results/*.json, *.md, *.csv and figure (~1 min)
```

Paid steps (`run_all.py fresh`) ran the authors' harness behind a local metering proxy with a hard spend cap; the
proxy recorded tokens and cost per call (no prompt or response content) in `results/calls/`.
Absolute paths in harness outputs were replaced with relative paths or `<HOME>` before upload.

## Files

| Path | What it is | Produced by |
|---|---|---|
| `results/SUMMARY.md` | every headline number with its source file, split into Reproduced / Extensions | written from the files below |
| `results/paper_coverage.md` | what the paper already covers, row by row, with page references | written after reading the full paper |
| `results/printed_vs_archive.json` | every printed Table 2/17/19/20/29 number vs every archived cell | `src/check_printed_numbers.py` |
| `results/archive_recompute.json`, `archive_table.md`, `per_task_outcomes.csv` | archived cells recomputed; per-task archived accuracies | `src/archive_recompute.py` |
| `results/finding_selection.json` | 33-task and 19-task pool selection vs the archived zero-shot file; split-half; beta-binomial | `src/finding_selection.py` |
| `results/finding_caliber.json`, `finding_caliber_prompts.md` | 2-stage vs 1-stage numbers; exact prompts under each caller | `src/finding_caliber.py`, `src/finding_caliber_prompts.py` |
| `results/finding_ten_runs.json` | one memory × 10 samples vs 10 consolidations × 1 sample (19-task archive) | `src/finding_ten_runs.py` |
| `results/finding_overwrite.json`, `finding_overwrite_consol2.json` | entry family vs streamed-task family per step; circular-shift baseline | `src/finding_overwrite.py` |
| `results/finding_family*.json`, `finding_family_stats*.json` | pass@1 by family; bootstrap CIs; permutation tests; decomposition | `src/finding_family.py`, `src/finding_family_stats.py` |
| `results/failure_analysis.json` | flipped / degraded tasks, buffer curves (archive) | `src/failure_analysis.py` |
| `results/fresh_gpt54_fresh_check.json` | pass@1 / pass@k per fresh arm | `src/aggregate.py` |
| `results/per_task_outcomes_fresh.csv` | 0/1 outcome per task for every fresh arm (columns below) | `src/export_tables.py` |
| `results/memory_snapshots.jsonl` | every memory snapshot with matcher scores (fields below); the 330 snapshots of fresh consolidation 1 can be browsed step by step in the [explainer Space](https://huggingface.co/spaces/{EXPLAINER}) | `src/export_tables.py` |
| `results/part2_consolidations.md` | second fresh consolidation, both callers | written from the files above |
| `results/prediction_swap_matrix.md`, `swap_matrix_selection.json` | pre-registered prediction and snapshot selection for the swap matrix | written before any swap-matrix call; also in `preregistration/` |
| `results/swap_matrix.json`, `swap_matrix.md` | 6×6 entry-swap matrix, pre-registered within-task test, exploratory section | `src/swap_matrix.py` |
| `results/figures/*.png` | the four figures | `src/make_figures.py` |
| `results/runs/gpt54_fresh_check/<run>/` | raw harness outputs: `consol/step_NNN/memory.json` (all 330 snapshots), `eval_*/task_NNN/` (prompts, responses, grades), `run_meta*.json`, `buffer_curve.json`, shims | the authors' harness via `run_all.py fresh` |
| `results/calls/gpt54_fresh_check/<run>.jsonl` | per-call ledger: time, model, status, tokens (prompt / completion / cached), USD, cumulative USD | `src/meter_proxy.py` |
| `results/costs.json`, `costs_reconciliation.md` | spend per run and provider; metered vs dashboard reconciliation | `src/aggregate.py` |
| `logs/` | console output of every run (free and paid, including halted and failed runs), scrubbed (paths replaced; secret scan 0 findings) | `run_all.py` tee |
| `preregistration/` | prediction and selection, uploaded before the swap-matrix calls (Hub commit `438fbd0a`, 2026-12-05 21:06:22 UTC) | – |
| `README.md` (v2.1) files at the root: `RESULTS.md`, `recompute_arc_stream.py`, `check_nomem_baseline.py`, `failure_analysis.py` | earlier versions (archive-only recomputation, HF Jobs); superseded by `results/` | ML Intern, corrected in v2/v2.1 |

Runs: `canary` (fresh consolidation 1 + 2-task canary evals), `full33` (33-task evals on consolidation 1: no memory,
ep1/ep10 × 2-stage/1-stage), `consol2` (fresh consolidation 2 + ep10 evals), `swap` (four frozen entries, 1-stage).

`per_task_outcomes_fresh.csv` columns: `task_id`, `family`, `nomem`, `c1_ep1_2stage`, `c1_ep10_2stage`, `c1_ep1_1stage`,
`c1_ep10_1stage`, `c2_ep10_2stage`, `c2_ep10_1stage`, `swap_<family>_1stage` (four entries). `c1` = consolidation 1, `c2` =
consolidation 2; 1 = solved, 0 = failed (1 sample).

`memory_snapshots.jsonl` fields: `source` (`fresh_consolidation_1`, `fresh_consolidation_2`: all 330 steps;
`archived_33task`: epochs 1 and 10; `archived_19task`: 10 epoch ends), `step`, `epoch`, `n_entries`, `entries`,
`streamed_task`, `streamed_family`, `matcher_task`, `matcher_family`, `matcher_sim` (TF-IDF cosine over each task's
ground-truth code and description), `lag0_match` (matcher family == streamed family). Matching is automatic; known misses
are left in.

## Interpretation

{P}

## Changelog

{CHANGELOG_V2}

**v3 (2026-12-05)** — full reproduction added under `results/`: fresh GPT-5.4 runs (two independent consolidations,
1 sample per arm), raw harness outputs, per-call cost ledgers, all memory snapshots with matcher scores, per-task outcomes,
pre-registered entry-swap matrix, figures, and the analysis outputs listed above. The v2.1 root files are kept unchanged.

Data source: <https://github.com/DylanZSZ/Memory-Collapse-Eval> @ `adf347f67a81a19fc71d2529d09108c71a1f9712`
Paper: <https://arxiv.org/abs/2605.12978v2>
"""


def main(logs: bool = False) -> None:
    lits = literal_map()
    if logs:
        if LOGSTAGE.exists():
            shutil.rmtree(LOGSTAGE)
        c = scrub_tree(ROOT / "logs", LOGSTAGE / "logs", lits)
        print("logs staged:", dict(c))
        return
    if STAGE.exists():
        shutil.rmtree(STAGE)
    c = scrub_tree(ROOT / "results", STAGE / "results", lits)
    (STAGE / "README.md").write_text(fill_sections(card()), encoding="utf-8")
    (STAGE / "results" / "SUMMARY.md").write_text(fill_sections((ROOT / "results" / "SUMMARY.md").read_text()), encoding="utf-8")
    shutil.copytree(WRITING, STAGE / "writing", ignore=shutil.ignore_patterns("takeaway.md"))   # takeaway: form only
    print("dataset staged:", dict(c))


if __name__ == "__main__":
    main("--logs" in sys.argv)
