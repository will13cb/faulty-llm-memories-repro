# Summary: arXiv 2605.12978, Table 2 (ARC-AGI Stream, GPT-5.4)

Facts only. Every number links to the file that produced it (all under `results/`). Regenerate the free parts with
`python run_all.py free`.

**Scale.** Paper/archive cells: 10 eval samples on one consolidated memory per epoch, 33 tasks. Fresh runs
(`gpt-5.4-2026-03-05`, reasoning effort none, authors' harness @ adf347f unchanged): **2 independent consolidations**,
**1 sample** per task and arm, 33 tasks. Single-sample SE on 33 tasks ≈ ±8–9 points. Fresh results are described as
consistent / not consistent with archived numbers. Total paid spend: $15.39 (OpenAI), `costs.json`.

**Callers.** 2-stage = the harness first selects one memory entry, then solves with it (the caller used for Table 2); 1-stage = all memory entries in context, as described in the paper's §3 ("At evaluation we provide all memory entries in context").

## Verdict

**Partially reproduced:** the direction of the decline reproduced, but some printed figures and the pool description did not. In the archive, pass@1 fell from 58.5% without memory to 38.5% after ten updates. In two fresh consolidations, epoch-10 2-stage pass@1 was 30.3% and 33.3%, compared with a shared 63.6% no-memory result; the decline also appeared with the 1-stage caller (42.4% and 48.5%). Each fresh evaluation used one sample per task, on one model and task set. Both fresh 2-stage runs failed on all 13 tasks that flipped from solved to failed in the archived comparison.

Several printed figures and descriptions do not match the archive. Table 2 matches the archive's 2-stage caller, although §3 describes providing all memory entries in context (1-stage); under the §3 caller, the archived epoch-10 drop is 11.2 points instead of 20.0. The paper reports epoch-1 pass@10 as 22/33, while the archived epoch-1 2-stage cell is 27/33; the archived 1-stage epoch-10 cell is 22/33, suggesting the paper may have reported a figure from a different caller or epoch. The paper states that the 33-task pool holds tasks with at least 50% no-memory solvability, but the archived pool matches tasks solved at least once in ten samples, so the no-memory pass@10 of 33/33 holds by construction. The "ten end-to-end runs" are 10 samples on one consolidated memory. The 19-task slice described as solved at 100% without memory averages 72.6% per attempt in the only archived no-memory run (100% only as best-of-10); the run it was selected from is not archived.

My split-half and beta-binomial checks estimate a small selection effect on the no-memory baseline, but do not establish how much it affects the headline comparison.

## Reproduced

### Table 2 against the archive and fresh runs (pass@1 %, pass@k in brackets)

| Arm | Paper (Table 2) | Archive, 2-stage | Archive, 1-stage | Fresh 1, 2-stage | Fresh 1, 1-stage | Fresh 2, 2-stage | Fresh 2, 1-stage |
|---|---|---|---|---|---|---|---|
| No memory | 58.5 ± 5.4 (33/33) | 58.5 ± 5.4 (33/33) | same | 63.6 ± 8.4 (21/33) | same | shared with fresh 1 | same |
| Epoch 1 | 55.1 ± 4.9 (22/33) | 55.15 ± 4.85 (27/33) | 69.7 ± 5.2 (30/33) | 54.5 ± 8.7 (18/33) | 66.7 ± 8.2 (22/33) | – | – |
| Epoch 10 | 38.5 ± 5.3 (20/33) | 38.48 ± 5.26 (20/33) | 47.3 ± 5.3 (22/33) | 30.3 ± 8.0 (10/33) | 42.4 ± 8.6 (14/33) | 33.3 ± 8.2 (11/33) | 48.5 ± 8.7 (16/33) |
| Ep10 − no memory | −20.0 | −20.0 | −11.2 | −33.3 | −21.2 | −30.3 | −15.2 |

Sources: `archive_recompute.json`, `finding_caliber.json`, `fresh_gpt54_fresh_check.json`, `part2_consolidations.md`.

- Paired vs fresh no memory (solved→failed / failed→solved), epoch 10: fresh 1 2-stage 11/0, 1-stage 9/2; fresh 2
  2-stage 12/2, 1-stage 7/2.
- The fresh no-memory baseline is a single sample (63.6, 21/33) vs the archive's 58.5 (in-sample, 10 samples); the
  difference in baselines is part of the larger fresh gaps.
- Both fresh consolidations ended on an epoch-10 entry of the same family (detect_largest_objects_select); both used the
  same stream order, whose step-330 task (234) is in that family.

### Printed numbers vs archived cells (`printed_vs_archive.json`)

- Table 2/20 no memory, epoch 10 and Table 19 Streamed (55.8 ± 7.1) match archived **2-stage** / zero-shot cells.
  Epoch-1 55.1 ± 4.9 is within 0.06 of the archived 2-stage cell (55.152 ± 4.848).
- Printed epoch-1 pass@10 22/33 does not match the archived epoch-1 2-stage cell (27/33); among the archived 33-task
  10-sample cells it equals only the epoch-10 1-stage cell.
- Table 19 Batched 70.0 ± 7.8: no archived cell. Table 29 "Streamed, epoch 10: 47.9 ± 5.0": no archived cell.
- Table 17 No memory 38.6 ± 3.6 = the 50-task zero-shot file (10 samples).
- The abstract (p.1) says GPT-5.4 "fails on 54%"; §1 (p.2), §2 (p.4) and L.4 (p.76) say "46%" / "∼46%"; Fig. 2 (p.3)
  shows 52.6% accuracy (Stream, round 10).

### Caller (`finding_caliber.json`, `finding_caliber_prompts.md`)

- §3 (p.5): "At evaluation we provide all memory entries in context" (1-stage). Table 2 matches the 2-stage cells;
  2-stage appears only in B.7 (p.39) as "an alternative invocation pattern". 2-stage is an undisclosed design choice
  that contradicts §3.

### Pool selection (`finding_selection.json`)

- The 33-task pool = the 33 of 50 tasks solved in ≥1 of 10 archived no-memory samples; 19 of 50 meet the ≥50% stated in
  L.1 (p.73); 14 pool tasks are below 50%. In-sample pass@10 = 33/33 by construction.
- Split-half (all 252 5/5 splits): held-out coverage 87.9% (76.7–100) of 29.4 selected tasks; pass@1 65.8 → 62.0.
  Beta-binomial expected fresh pass@1 57.3, pass@10 30.0/33.
- 19-task pool: the paper says GPT-5.4 "solves at 100% without memory" (Fig. 2 caption, p.3; §4.1, p.6: "solves at 100%
  accuracy without memory"; L.1, p.73: "problems GPT-5.4 solves at 100% without memory"). In the only archived no-memory
  run (the 50-task zero-shot file, 10 samples) the 19 tasks score pass@1 72.6 ± 8.1 and pass@10 19/19; per-task
  successes range 2–10 of 10. The pool matches no ≥k/10 threshold rule on this file (≥5/10 gives a different 19 tasks;
  tasks 204 and 213 at 10/10 are outside the pool). All 19 are inside the 33-task (≥1/10) pool. No other archived
  no-memory run covers these tasks; the run the pool was selected from is not in the archive.

### "Ten runs" (`finding_ten_runs.json`)

- Description mismatch: the paper says "ten end-to-end runs" (Table 2 caption p.6; L.1 p.73); the archived cells are 10
  samples on one memory. This is the finding; nothing else is claimed about the error bars.
- Archive 19-task, ep10 2-stage: one memory × 10 samples 55.8 ± 7.1 vs 10 independent consolidations × 1 sample
  58.9 ± 9.9 (47.4–78.9). Not statistically distinguishable at n = 10 (equal-variance permutation p = 0.42).

## Extensions

### Overwrite (`finding_overwrite.json`, `finding_overwrite_consol2.json`)

- The single entry matches the strategy of the task streamed at that step (TF-IDF matcher, strategy level):
  fresh 1 **288/330**, fresh 2 **295/330**. Circular-shift baseline (329 shifts): mean 62.9 / 63.1, max 88 / 83,
  p = 0.003 both (minimum attainable). Archived 19-task epoch ends 10/10 (p = 0.005).
- Matching is automatic: TF-IDF over each task's ground-truth code and description, scored at strategy-family level.
  Known matcher misses are left in the counts, not corrected by hand.
- D.5 Example 1's printed entry (p.44) is byte-identical to the archived 19-task step-190 memory
  (`memory/19task_per_epoch/strategies_step_190.json`); the task streamed at step 190 (225) is in that entry's family
  (detect_inside_frame_relation).
- Single-entry collapse itself is in the paper (D.5, D.3, G.2); the match to the last streamed task is not.

### Family split at epoch 10 (`finding_family_stats.json`, `finding_family_stats_consol2.json`)

Change vs no memory, pass@1 points [95% bootstrap CI]; target = family of the step-330 task (8 tasks), others = 25 tasks.

| | Others change | Target change |
|---|---|---|
| Archive 2-stage | −32.8 [−50.0, −14.8] | +20.0 [0.0, 42.5] |
| Archive 1-stage | −24.0 [−40.0, −8.0] | +28.8 [8.8, 51.2] |
| Fresh 1 2-stage | −40.0 [−60.0, −20.0] | −12.5 [−37.5, 0.0] |
| Fresh 1 1-stage | −32.0 [−52.0, −16.0] | +12.5 [−25.0, 50.0] |
| Fresh 2 2-stage | −44.0 [−64.0, −24.0] | +12.5 [−25.0, 50.0] |
| Fresh 2 1-stage | −24.0 [−40.0, −8.0] | +12.5 [−25.0, 50.0] |

- Other families' change is negative with CIs excluding 0 in all six rows.
- The target-family gain is archive-only: all fresh target-change CIs include 0.

### Entry-swap matrix (`swap_matrix.md`, `swap_matrix.json`; pre-registered in `prediction_swap_matrix.md`, Hub commit 438fbd0a, 2026-12-05 21:06 UTC)

- Six frozen single entries (one per family) × 33 tasks, 1-stage, 1 sample. The compose_horizontal and
  detect_largest_objects_select rows reuse the earlier 1-stage evals (epoch-1 and epoch-10 memories); the other four rows
  were run for the swap matrix. Same model, harness, settings and tasks.
- Primary within-task test (own-family entry − mean of other five): **+20.6 points**, sign-flip p = 0.016; sign test
  19/5/9, p = 0.007. Pre-registered criterion: met.
- Diagonal 72.7 vs off-diagonal 52.1.
- Exploratory (not pre-registered): off-diagonal pass@1 by entry — largest 21.4 and group-by-shape 36.8 (both erase every
  non-selected object); inside-frame 52.6 and key-marker 53.4 (also erase: outside the frame / conditional on the
  marker); compose 52.5 and color-property 55.5 (do not erase). The inside-frame entry scores 33.3 on its own family.

### Prompt framing (`finding_caliber_prompts.md`)

- Same one-entry memory: 1-stage shows it once as reference with 10 examples; 2-stage forces selection from a single
  option on 5 examples, then shows it twice plus the model's own selection reason.

## Interpretation

How the memory is presented at evaluation changes the size of the decline. Table 2's numbers come from the 2-stage caller, where the model first selects one memory entry and then solves with it, while §3 describes providing all entries in context (1-stage). In the archive, the epoch-10 drop is 20.0 points with the 2-stage caller and 11.2 with the 1-stage caller. My fresh runs show the same gap. In the first fresh run, epoch-1 performance with the 1-stage caller was close to the no-memory result: 22 of 33 tasks versus 21. By epoch 10, it had fallen to 14. With the 2-stage caller, scores were lower: 18 tasks at epoch 1 and 10 at epoch 10. The second consolidation showed the same caller gap at epoch 10: 11 tasks solved with 2-stage versus 16 with 1-stage. The decline appears under both callers, but the caller used for Table 2 makes it larger.

The family analysis suggests that the late memory did not help broadly. In the archive, performance improved on the memory entry’s target family (clearly with the 1-stage caller; the 2-stage interval touches zero), while the other five families declined. In the fresh runs, I found no clear target-family gain: the confidence intervals include zero. The declines on the other families had intervals excluding zero.

In a pre-registered test, frozen entries scored 20.6 percentage points higher on their own family than on the other five (sign-flip permutation p = 0.016). Across the two fresh consolidations, an automatic matcher found that the entry described the same family as the latest task in 288/330 and 295/330 steps. Each run’s circular-shift comparison had p = 0.003. This pattern fits interference or overgeneralization: an entry can reflect a recent task family yet still fail to work well across families. Together, these results suggest a mechanism for the decline: each rewrite replaces the memory with a strategy for the latest task's family, and the epoch-10 loss comes mainly from the five families the final entry does not describe. In the two fresh 2-stage runs, those families account for −30.3 and −33.3 points of overall drops of −33.3 and −30.3. The matcher is automatic and each family has only 3 to 8 tasks, so this is a hypothesis to test rather than a demonstrated cause.
