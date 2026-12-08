## Findings in plain words

**What doesn't match the paper** (all checked against the authors' own archived outputs)

| Problem | What the paper says | What the authors' data shows | Why it matters |
|---|---|---|---|
| **Evaluation mode** | §3: the model sees all its memory entries when solving a task | Table 2's numbers come from a different mode: the model first picks one entry, then solves with only that one | With the mode §3 describes, the drop is 11.2 points, not 20.0 |
| **Task pool** | Appendix L.1: the 33 tasks were solved at least 50% of the time without memory | The pool matches a looser rule: solved at least once in 10 tries | The no-memory score of 33/33 (pass@10) is guaranteed by how the tasks were picked |
| **19-task slice** | §1, §4.1, Fig. 2: solved at 100% without memory | 72.6% per attempt in the only archived no-memory run (100% only as best-of-10); the run used to pick these tasks isn't archived | The 100% can't be checked; on single attempts, the archived drop is 72.6% → 55.8% |
| **"Ten runs"** | Ten end-to-end runs | One memory, evaluated 10 times | The experiment was repeated less than the paper describes |
| **One table value** | Epoch-1 pass@10 = 22/33 | 27/33 (22/33 is the epoch-10, 1-stage cell) | Probably a copy slip |
| **Headline figure** | Abstract: fails on 54%; §1, §2, L.4: 46%; Fig. 2: 52.6% accuracy | – | Three different numbers for the same result |

**New tests (not in the paper)**
- **Entry swap (pre-registered).** Each frozen memory entry was tested on all 33 tasks. Entries scored 20.6 points higher on their own task family than on the other five (p = 0.016). The prediction was committed before any swap-matrix call was made.
- **Overwrite.** The memory shrinks to a single entry, and that entry describes the family of the task just seen in 87% and 89% of steps (two fresh runs), against about 19% expected by chance (sliding the task order).
