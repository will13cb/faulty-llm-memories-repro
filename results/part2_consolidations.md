# Second independent GPT-5.4 consolidation (run `consol2`)

Settings identical to fresh consolidation 1 (run `canary`): `gpt-5.4-2026-03-05`, reasoning effort none, 330-step Force, bsz 1,
gt_solve, legacy_indexed, fifo, original 33-task stream order. Evaluated at epoch 10 with 2-stage and 1-stage,
33 tasks × **1 sample**. Both fresh consolidations use the same fresh no-memory arm (full33, 1 sample, 21/33) as reference;
consol2 has no no-memory arm of its own. Cost $3.84 (cap $6.50, not reached). Single-sample SE shown as ±.
Fresh results are described as consistent / not consistent with archived numbers only.

## Reproduced: epoch-10 drop vs no memory

| | No memory | Ep10 2-stage | Gap | Ep10 1-stage | Gap |
|---|---|---|---|---|---|
| Paper, Table 2 (10 samples, one memory) | 58.5 ± 5.4 (33/33) | 38.5 ± 5.3 (20/33) | −20.0 | – | – |
| Archive (10 samples, one memory) | 58.5 ± 5.4 (33/33) | 38.5 ± 5.3 (20/33) | −20.0 | 47.3 ± 5.3 (22/33) | −11.2 |
| Fresh consolidation 1 (run `canary`) | 63.6 ± 8.4 (21/33) | 30.3 ± 8.0 (10/33) | −33.3 | 42.4 ± 8.6 (14/33) | −21.2 |
| Fresh consolidation 2 (consol2) | same reference | 33.3 ± 8.2 (11/33) | −30.3 | 48.5 ± 8.7 (16/33) | −15.2 |
| Fresh, mean of 2 consolidations | 63.6 | 31.8 | −31.8 | 45.5 | −18.2 |

- Paired vs fresh no memory (solved→failed / failed→solved): consolidation 1 2-stage 11/0, 1-stage 9/2; consolidation 2 2-stage 12/2, 1-stage 7/2.
- Agreement between the two consolidations, per task: 2-stage 26/33 (7 solved by both); 1-stage 29/33 (13 solved by both).
- Epoch-10 memory of consol2: one entry, "Extract connected objects, identify the maximum object size, and erase every
  non-maximum object by setting its cells to background while keeping all largest objects unchanged (including ties)."
  Buffer per epoch: 1 entry at every epoch end (283, 253, 223, 137, 198, 205, 222, 237, 206, 192 chars).

## Extensions

**Overwrite** (`finding_overwrite_consol2.json`): lag-0 match 295/330 (consolidation 1: 288/330); lag 1/2/3: 59, 51, 58.
Circular-shift baseline (329 shifts): mean 63.1, max 83, p = 0.003. Epoch ends 6/10. 330/330 snapshots hold one entry.
Step 33 entry → compose_horizontal (task 211 streamed); step 330 entry → detect_largest_objects_select (task 234 streamed).

**Family split, epoch 10** (target = detect_largest_objects_select, 8 tasks; `finding_family_consol2.json`,
`finding_family_stats_consol2.json`):

| consol2 | target pass@1 | others pass@1 | others change vs no memory [95% CI] | target change [95% CI] |
|---|---|---|---|---|
| No memory (shared) | 75.0 (6/8) | 60.0 (15/25) | – | – |
| Ep10 2-stage | 87.5 (7/8) | 16.0 (4/25) | −44.0 [−64.0, −24.0] | +12.5 [−25.0, 50.0] |
| Ep10 1-stage | 87.5 (7/8) | 36.0 (9/25) | −24.0 [−40.0, −8.0] | +12.5 [−25.0, 50.0] |

Target − others gap in change vs no memory: 2-stage +56.5 [11.0, 102.0] (label-permutation p = 0.033); 1-stage +36.5
[−9.0, 82.0] (p = 0.11). Decomposition of the overall change: 2-stage −30.3 = +3.0 (target) − 33.3 (others);
1-stage −15.2 = +3.0 − 18.2.

Interpretation: see [writing/interpretation.md](../writing/interpretation.md)
