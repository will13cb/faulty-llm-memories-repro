# Do LLM-written memories get worse the more they are rewritten?

A reproduction of **[Useful Memories Become Faulty When Continuously Updated by LLMs](https://arxiv.org/abs/2605.12978)** (arXiv 2605.12978, Table 2), made for the NeurIPS 2026 × Hugging Face ML Intern Repro Hackathon.

**[Results page (HF Space)](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-will13cb)** · **[Interactive explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/explainer-2605.12978-which-family-survives-will13cb)** · **[Data and run outputs](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-results-will13cb)** · [Agent traces](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-traces-will13cb) · [My reading notes](notes/my_notes.pdf) · [Authors' code](https://github.com/DylanZSZ/Memory-Collapse-Eval/tree/adf347f67a81a19fc71d2529d09108c71a1f9712)

## At a glance

| | |
|---|---|
| **Claim tested** | GPT-5.4 solves fewer ARC-AGI Stream puzzles after its memory has been rewritten many times: 58.5% with no memory → 38.5% after 10 epochs of updates (33 tasks) |
| **Verdict** | **Partially reproduced** (details below) |
| **What was done** | Recomputed every Table 2 number from the authors' archived outputs; ran the authors' code again with GPT-5.4 (2 new memories, 1 sample per task); 4 extension analyses, one pre-registered |
| **Scale and cost** | 33 tasks, 1 model; $15.39 of OpenAI API calls, no GPU |
| **Reproducible** | `uv sync --frozen && uv run python run_all.py fetch-runs && uv run python run_all.py free` regenerates every result file byte-for-byte in about a minute, without an API key |

![Table 2 arms: paper vs archive vs fresh GPT-5.4 runs](results/figures/fig_a_table2.png)

*pass@1 on the 33 tasks for each Table 2 arm: the paper's printed value, the authors' archive (10 samples) and the two fresh runs (1 sample each), under both callers.*

## Findings in plain words

**About the paper**
- **Evaluation mode.** The paper's §3 says the model sees all its memory entries when solving a task. Table 2's numbers come from a different mode, where the model first picks one entry and then solves with only that one. Under the mode §3 describes, the archived drop is 11.2 points instead of 20.0.
- **Task pool.** The paper says the 33 tasks were those solved at least 50% of the time without memory. The archive matches a looser rule: solved at least once in 10 tries. That makes the no-memory pass@10 of 33/33 guaranteed by how the tasks were picked.
- **"Ten runs."** The paper describes ten end-to-end runs. The archive holds one memory evaluated 10 times, which measures variation in the answers but not in how the memory is built.
- **19-task slice.** The paper describes it as solved at 100% without memory. In the only archived no-memory run, it averages 72.6% per attempt (100% only as best-of-10).
- **One printed cell.** Epoch-1 pass@10 is printed as 22/33; the archive gives 27/33.
- **Inconsistent headline figure.** The abstract says GPT-5.4 fails on 54%, §1/§2/L.4 say 46%, and Fig. 2 shows 52.6% accuracy.

**New tests (not in the paper)**
- **Entry swap (pre-registered).** Each frozen memory entry was tested on all 33 tasks. Entries scored 20.6 points higher on their own task family than on the other five (p = 0.016). The prediction was committed before any swap-matrix call was made.
- **Overwrite.** The memory shrinks to a single entry, and that entry describes the family of the task just seen in 87% and 89% of steps (two fresh runs), against about 19% expected by chance (sliding the task order).

## Background (for readers new to the paper)

The paper asks what happens when an LLM agent keeps a written memory of lessons and keeps **rewriting** it as new experience arrives. In the ARC-AGI Stream setup, puzzles are streamed to GPT-5.4 one at a time with their solutions. After each puzzle the model must **consolidate**: rewrite its memory into a short set of lessons (the "Force" setting, where no raw examples are kept). The memory is then frozen and used to solve the 33 puzzles again.

| Term | Meaning |
|---|---|
| **Epoch** | One pass through the 33-puzzle stream (33 rewrites). 10 epochs = 330 rewrites. |
| **pass@1** | Share of puzzles solved in a single attempt (averaged over samples). |
| **pass@10** | Number of puzzles solved in at least one of 10 attempts. |
| **Task family** | ARC puzzles come from known concept types (6 families here), so each memory entry can be matched to the family it describes. |
| **Caller** | How the memory is shown at test time. **2-stage**: the harness first makes the model pick one memory entry, then solve with it (the caller used for Table 2). **1-stage**: all memory entries are in context, as the paper's §3 describes ("At evaluation we provide all memory entries in context"). |
| **Archive** | The authors' own saved model outputs, published with their code. |

## Verdict

{{VERDICT}}

## Interpretation

{{INTERPRETATION}}

## What was measured

### Reproduced

Table 2 arms, pass@1 % (pass@k in brackets); rows copied from [`results/SUMMARY.md`](results/SUMMARY.md):

{{TABLE2}}

- Paired vs fresh no memory (solved→failed / failed→solved), epoch 10: fresh 1 2-stage 11/0, 1-stage 9/2; fresh 2
  2-stage 12/2, 1-stage 7/2. The fresh no-memory baseline is a single sample (63.6) vs the archive's 58.5.
- Every printed Table 2/17/19/20/29 number checked against every archived cell: see *Technical details* below.
- Caller, pool selection (33- and 19-task pools) and the "ten runs" description: see `results/SUMMARY.md` and
  `results/paper_coverage.md`.

### Extensions (not in the paper)

- Overwrite (summarised above): per-step counts, lags and the circular-shift test in
  [`results/finding_overwrite.json`](results/finding_overwrite.json) and
  [`results/finding_overwrite_consol2.json`](results/finding_overwrite_consol2.json). Automatic TF-IDF matcher, misses kept.
- Family split at epoch 10: other families' change vs no memory is negative with 95% CIs excluding 0 in the archive and
  both fresh runs, both callers; the target-family gain is archive-only.
- Entry-swap matrix (summarised above): full table, sign test and exploratory section in
  [`results/swap_matrix.md`](results/swap_matrix.md); pre-registration
  [Hub commit 438fbd0a](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-results-will13cb/commit/438fbd0a014bc2f16523f695e36de761656cc250) (2026-12-05 21:06:22 UTC).
- Prompt framing of the same one-entry memory under each caller: `results/finding_caliber_prompts.md`.

More figures: [callers](results/figures/fig_b_callers.png) · [memory tracks the latest family](results/figures/fig_c_overwrite.png) · [entry-swap matrix](results/figures/fig_d_swap.png)

## Run it

Python 3.14 (pinned in `.python-version`); [uv](https://docs.astral.sh/uv/) installs it.

```bash
uv sync --frozen                     # installs Python 3.14 (from .python-version) and the locked packages
uv run python run_all.py fetch-runs  # downloads results/runs/ and results/calls/ from the results dataset
uv run python run_all.py free        # all free analyses + figures, about 1 minute; no API key needed
```

- `free` reproduces every file in `results/` byte-for-byte (tested from a fresh clone in a clean environment).
- Round-trip test: the HF Space downloaded into a clean folder, then `uv sync --frozen`, `run_all.py fetch-runs` (run
  outputs from the results dataset) and `run_all.py free` reproduced every results file in the Space byte-for-byte,
  with no API key.
- The paid steps (`python run_all.py fresh ...`: new GPT-5.4 consolidations and evaluations through a metering proxy
  with a hard spend cap) need `OPENAI_API_KEY` in the environment; the key is read only by the proxy and never written
  to disk.

## Repository layout

| Path | What it is |
|---|---|
| `run_all.py` | single entry point: `free` (analyses, figures), `fetch-runs`, `fresh` (paid, capped) |
| `src/` | analysis scripts, metering proxy, harness driver, figure and Space builders |
| `results/SUMMARY.md` | every headline number with its source file |
| `results/paper_coverage.md` | what the paper already covers, row by row, with page references |
| `results/*.json`, `results/*.md` | outputs of the scripts in `src/` |
| `results/figures/` | the four figures (`src/make_figures.py`) |
| `notes/my_notes.pdf` | my reading notes on the paper |
| `writing/` | my verdict, interpretation and explainer text (inserted verbatim into the pages) |
| `tests/` | offline test of the metering proxy |

## Technical details

<details>
<summary><b>Method: archive recompute</b></summary>

- pass@1 = per-sample accuracy (tasks solved / tasks) for each of the 10 archived samples, reported as mean ± population
  std (ddof=0) over the 10 samples, as in the paper's tables.
- pass@10 = number of tasks solved in at least one of the 10 samples.
- Fresh runs have 1 sample per task and arm: pass@1 = share of tasks solved; ± is the binomial SE √(p(1−p)/33).
- Source files: `results/arc_stream-self-eval/per-task-results.jsonl` and
  `results/arc_200task-stream/trajectories/zero_shot.jsonl.gz` in the authors' repository at the pinned commit
  (`src/archive_recompute.py`, `src/check_printed_numbers.py`).

</details>

<details>
<summary><b>Printed numbers vs archived cells</b></summary>

From `results/printed_vs_archive.json`. "within 0.06" = two-step rounding (e.g. 55.152 → 55.15 → 55.1).

| Table | Row | Quantity | Printed | Matching archived cell(s) |
|---|---|---|---|---|
{{PRINTED_ROWS}}

- Table 19 "Batched 70.0 ± 7.8": no archived cell.
- Printed epoch-1 pass@10 (22/33) does not match the archived epoch-1 2-stage cell (27/33); among the archived 33-task
  10-sample cells it equals only the epoch-10 1-stage cell.

</details>

<details>
<summary><b>Scale</b></summary>

Paper/archive cells: 10 eval samples on one consolidated memory per epoch, 33 tasks. Fresh runs: 2 independent
consolidations, 1 sample per task and arm, 33 tasks (single-sample SE ≈ ±8–9 points).

</details>

<details>
<summary><b>Cost</b></summary>

- OpenAI API: **$15.39** total (matches the OpenAI dashboard): canary $1.35, full33 $6.88, swap $3.32, consol2 $3.84.
  Every call is in `results/calls/` in the results dataset; summary in `results/costs.json`.
- AWS (Bedrock) $0, Modal $0, Hugging Face $0.
- Metering vs dashboard (cached-token pricing fix): [`results/costs_reconciliation.md`](results/costs_reconciliation.md).

</details>

<details>
<summary><b>Failed and halted runs</b></summary>

What the files contain:
- One spend-cap halt: run `full33`, cap $12.65, during the epoch-1 2-stage arm; the message is in two files of `logs/`
  in the results dataset (the run log and the arm log). The arm was resumed later with fewer parallel workers.
- 58 calls in run `full33` (and 1 in `swap`) needed 2–5 attempts; the metering proxy retried them. The attempt counts are
  in `results/calls/`; the status codes of the retried attempts are not recorded.
- Bedrock GPT-5.4: the participant's report of an AWS console test returning 403 ("not available for this account") is in
  the session trace ([trace dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-traces-will13cb)); the Bedrock track was then cancelled without any Bedrock call from the
  harness.

</details>

## How this was made

Built with AI agents, as the hackathon intends: Hugging Face ML Intern (Kimi-K3) for the first archive-only pass, then Claude Code (Claude Opus 5.5) for the fresh runs, analyses and packaging. The full agent traces are in the [trace dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-traces-will13cb). The verdict and interpretation are written by me; my reading notes on the paper are in [`notes/my_notes.pdf`](notes/my_notes.pdf).

## License

MIT, see [LICENSE](LICENSE). The paper and the authors' code belong to their authors.
