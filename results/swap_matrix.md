# Entry-swap matrix: results

Section: extensions (not a reproduction of a paper result). Pre-registration: `results/prediction_swap_matrix.md`, local git commit `d479d04`, Hub commit `438fbd0a014bc2f16523f695e36de761656cc250` (2026-12-05 21:06:22 UTC), both made before any swap-matrix call.

Scale: GPT-5.4 (`gpt-5.4-2026-03-05`), 1-stage, 33 tasks × **1 sample** per entry, entries from **one** fresh consolidation. Fresh single-sample results; described as consistent / not consistent with the prediction only.

## Primary within-task test (pre-registered)

- Mean over 33 tasks of [own-family entry − mean of the other five entries]: **+20.6 pass@1 points**.
- Sign-flip permutation (100,000 draws, two-sided): **p = 0.01611**.
- Sign test (two-sided, ties dropped): 19 positive, 5 negative, 9 zero; p = 0.00661.
- Pre-registered criterion (mean > 0 and permutation p < 0.05): **met**.

## 6×6 table (descriptive only; 3–8 tasks per family, 1 sample per cell)

Rows: entry family. Columns: task family (n tasks). Cells: pass@1 (%).

| entry \ task | compose_horizontal (7) | detect_color_property (6) | detect_inside_frame_relation (6) | detect_key_marker_rule (3) | detect_largest_objects_select (8) | group_by_shape_then_select (3) |
|---|---|---|---|---|---|---|
| compose_horizontal | **100.0** | 83.3 | 50.0 | 33.3 | 62.5 | 33.3 |
| detect_color_property | 85.7 | **83.3** | 83.3 | 0.0 | 75.0 | 33.3 |
| detect_inside_frame_relation | 71.4 | 50.0 | **33.3** | 33.3 | 75.0 | 33.3 |
| detect_key_marker_rule | 71.4 | 83.3 | 50.0 | **33.3** | 62.5 | 0.0 |
| detect_largest_objects_select | 57.1 | 16.7 | 33.3 | 0.0 | **87.5** | 0.0 |
| group_by_shape_then_select | 71.4 | 33.3 | 66.7 | 0.0 | 12.5 | **66.7** |

Diagonal pass@1 72.7 vs off-diagonal 52.1.

The compose_horizontal and detect_largest_objects_select rows reuse the earlier 1-stage evals (epoch-1 and epoch-10 memories); the other four rows were evaluated for the swap matrix. Same model, harness, settings and tasks. Per-task differences: `results/swap_matrix.json`.

## Exploratory (not pre-registered)

Descriptive observations added after scoring. 1 sample per cell; not tested.

**1. The detect_inside_frame_relation entry on its own family.** On the 6 detect_inside_frame_relation tasks, pass@1 by entry: detect_color_property 83.3; group_by_shape_then_select 66.7; detect_key_marker_rule 50.0; compose_horizontal 50.0; detect_largest_objects_select 33.3; detect_inside_frame_relation 33.3. The detect_inside_frame_relation entry scores 33.3, below detect_color_property, group_by_shape_then_select, detect_key_marker_rule, compose_horizontal. Its text prescribes: "remove the frame and all objects outside it, then for each object strictly inside the frame clear its center mark".

**2. Off-diagonal pass@1 per entry** (mean over the five other task families; task-weighted mean in brackets), next to the entry's operation clause (verbatim).

| entry | off-diagonal pass@1 | erases objects? | operation clause (verbatim) |
|---|---|---|---|
| compose_horizontal | 52.5 [57.7] | no | "mark the center cell of every such object with a designated color" |
| detect_color_property | 55.5 [66.7] | no | "drawing a border of a specified color around them while leaving all other objects unchanged" |
| detect_inside_frame_relation | 52.6 [59.2] | yes | "remove the frame and all objects outside it, then for each object strictly inside the frame clear its center mark" |
| detect_key_marker_rule | 53.4 [60.0] | yes | "if the marker color is not the designated keep signal then erase every other object's cells" |
| detect_largest_objects_select | 21.4 [28.0] | yes | "erase every object whose size is smaller than that maximum" |
| group_by_shape_then_select | 36.8 [40.0] | yes | "erase all objects whose signature differs from that majority shape, and recolor the surviving majority-shape objects" |

Interpretation: see [writing/interpretation.md](../writing/interpretation.md)
