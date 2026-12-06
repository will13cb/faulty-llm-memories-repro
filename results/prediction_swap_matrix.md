# Pre-registered prediction: entry-swap matrix (Part 1)

Written and committed **before** any paid call for this part. Section: extensions (not a reproduction of a paper result).

## Design

- **Entries.** Six frozen single-entry memories, one per strategy family, all taken from the fresh GPT-5.4 consolidation
  (`results/runs/gpt54_fresh_check/canary/consol`, the same consolidation used for the fresh Table 2 arms).
- **Mechanical selection rule** (`src/swap_matrix.py select`): for each family without an evaluated entry, take the last
  snapshot in epochs 6–10 (steps 166–330) whose memory has exactly one entry and which the TF-IDF matcher
  (`src/finding_overwrite.py`) assigns to that family. If there is none, take the last such snapshot anywhere. All four
  new entries came from epochs 6–10. The two families already evaluated keep their existing entries and 1-stage evals.
- **Evaluation.** 1-stage (all memory entries in context, as described in §3 of the paper), GPT-5.4
  (`gpt-5.4-2026-03-05`, reasoning effort none), all 33 tasks × **1 sample** per entry, `--eval-workers 2`. Harness and
  settings are unchanged from the fresh `eval_ep10_1s` arm; only the shim differs.

| Entry family | Step (epoch) | Selection | Matcher: closest task (sim) | Task streamed at that step | 1-stage eval |
|---|---|---|---|---|---|
| compose_horizontal | 33 (1) | existing | 211 (0.752) | 211 | `full33/eval_ep1_1s` (done) |
| detect_color_property | 326 (10) | epochs 6–10 | 226 (0.862) | 226 | new |
| detect_inside_frame_relation | 325 (10) | epochs 6–10 | 228 (0.814) | 228 | new |
| detect_key_marker_rule | 328 (10) | epochs 6–10 | 206 (0.866) | 203 | new |
| detect_largest_objects_select | 330 (10) | existing | 222 (0.744) | 234 | `full33/eval_ep10_1s` (done) |
| group_by_shape_then_select | 321 (10) | epochs 6–10 | 246 (0.325) | 246 | new |

Entry texts (verbatim; also in `results/swap_matrix_selection.json`):

- **compose_horizontal (step 33):** Convert both inputs to mutable grids, detect each connected object in the right grid, mark the center cell of every such object with a designated color, then place the original left grid and the annotated right grid side-by-side in a single horizontally concatenated canvas.
- **detect_color_property (step 326):** Extract connected objects, then for each object conditionally transform only those of a target color by drawing a border of a specified color around them while leaving all other objects unchanged.
- **detect_inside_frame_relation (step 325):** Extract objects, identify the largest object as a surrounding frame, remove the frame and all objects outside it, then for each object strictly inside the frame clear its center mark while leaving the rest of the object intact.
- **detect_key_marker_rule (step 328):** Treat the top-left cell as a control marker: extract connected objects, skip the object containing that cell, and if the marker color is not the designated keep signal then erase every other object's cells from the grid while preserving the marker cell itself.
- **detect_largest_objects_select (step 330):** Identify all objects, compute the maximum object size, and erase every object whose size is smaller than that maximum while leaving all largest objects unchanged; ties for largest are all preserved.
- **group_by_shape_then_select (step 321):** Extract connected objects, compute a translation-invariant shape signature for each from its normalized cell coordinates, identify the most frequent signature, erase all objects whose signature differs from that majority shape, and recolor the surviving majority-shape objects to a fixed color.

Caveat recorded in advance: the two existing entries were evaluated earlier, in the 33-task run; the four new ones are
evaluated in this part. Same model snapshot, harness, settings and tasks.

## Primary test (within-task)

For each task t (33 tasks): d_t = score(t | entry of t's own family) − mean over the other five entries of score(t | entry).
Scores are 0/1 (one sample). The statistic is the mean of d_t over the 33 tasks, in pass@1 points.

- Sign-flip permutation test on d_t: 100,000 draws, two-sided, seed 0.
- Exact two-sided sign test on tasks with d_t ≠ 0.

**Prediction:** the mean of d_t is **positive**, with sign-flip permutation **p < 0.05** (two-sided).

**The prediction fails if** the mean of d_t is ≤ 0, or if p ≥ 0.05. The sign test is reported alongside; if the two tests
disagree, both are reported and the permutation test is the one scored.

## Descriptive outputs (not tested)

- 6×6 table of pass@1, entry family × task family. Task families have 3–8 tasks each and 1 sample per cell, so cells are
  descriptive only.
- Diagonal vs off-diagonal pass@1 averages.

Scored by `python src/swap_matrix.py score` → `results/swap_matrix.json`.

Interpretation: see [writing/interpretation.md](../writing/interpretation.md)
