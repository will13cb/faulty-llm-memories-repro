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
