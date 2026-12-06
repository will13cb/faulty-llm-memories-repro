"""Finding 3: is the consolidated memory just the strategy of the most recently streamed task?

With Force consolidation at batch size 1 the buffer holds one entry. This script checks, without any
model calls, whether that entry describes the task streamed at that step (an overwrite) rather than an
accumulation of earlier tasks.

Matcher (deterministic, no LLM): each pool task is represented by the words of its ground-truth solver
code (`compression_code`: identifiers and comments) plus its strategy description. A snapshot's entry is
compared to every pool task by TF-IDF cosine similarity; the predicted strategy is the
`gt_primary_strategy_id` of the most similar task. Strategies repeat across tasks (6 strategies in the
33-task pool), so a match is scored at the strategy level:

  lag 0  predicted strategy == strategy of the task consumed at this step
  lag k  ... == strategy of the task consumed k steps earlier (recency control)
  base   share of steps whose task has the most common strategy (what always guessing it would score)

Snapshots checked:
  fresh GPT-5.4 run (this repo): every one of the 330 steps, and the 10 epoch ends
  archived GPT-5.4 33-task run: epoch 1 and epoch 10 buffers (the only ones archived)
  archived GPT-5.4 19-task run: the 10 epoch-end buffers (results/.../memory/19task_per_epoch)

Permutation baseline: circular shifts of the step->task sequence (all non-zero shifts), lag-0 match count\nunder each shift, and p = (1 + #shifts >= observed) / (1 + #shifts).\n\nUsage: python src/finding_overwrite.py [fresh_consolidation_dir]
Writes results/finding_overwrite.json.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from common import ARC, ARCHIVE_33, RESULTS, write_json
from failure_analysis import entry_text, load_entries

L = ARC / "logs" / "strategy_convergence_exp"
POOL33, ORDER33 = L / "33task_zs_pass_legacy" / "frozen_tasks_33.json", L / "33task_zs_pass_legacy" / "_stream_order_shim"
POOL19, ORDER19 = L / "19task_zs_pass_streaming_v1_gpt5p4" / "frozen_tasks.json", L / "19task_zs_pass_streaming_v1_gpt5p4"
DEFAULT_FRESH = RESULTS / "runs" / "gpt54_fresh_check" / "canary" / "consol"

STOP = set("""def return if else for in range len list int get obj objects object cells color row rows col cols
grid output input and or not none true false pass import from as is the a an of to with by each every all
that this then while keep its it be are into on at rr cc r c h w l x y i j k n m o res tmp via any max min
set sets value values cell new copy using use""".split())


def words(text: str) -> list[str]:
    toks = re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " "))
    out = []
    for t in toks:
        if len(t) < 3 or t in STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):            # crude stemming
            if t.endswith(suf) and len(t) - len(suf) >= 4:
                t = t[: -len(suf)]
                break
        out.append(t)
    return out


class Matcher:
    def __init__(self, pool: list[dict]):
        self.tasks = [str(t["task_id"]) for t in pool]
        self.strategy = {str(t["task_id"]): t["gt_primary_strategy_id"] for t in pool}
        docs = [words((t.get("compression_code") or "") + " " + (t.get("description") or "")) for t in pool]
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log((1 + len(docs)) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, ws: list[str]) -> dict[str, float]:
        tf = Counter(w for w in ws if w in self.idf)
        v = {w: c * self.idf[w] for w, c in tf.items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / n for w, x in v.items()}

    def predict(self, text: str) -> tuple[str, str, float]:
        q = self._vec(words(text))
        sims = [sum(q.get(w, 0) * x for w, x in v.items()) for v in self.vecs]
        i = max(range(len(sims)), key=sims.__getitem__)
        return self.tasks[i], self.strategy[self.tasks[i]], round(sims[i], 3)


def consumed(order_dir: Path, step: int) -> str:
    d = json.loads((order_dir / f"step_{step:03d}" / "consumed_task_ids.json").read_text())
    ids = d if isinstance(d, list) else d.get("task_ids", d)
    return str(ids[0])


def score(m: Matcher, order_dir: Path, snaps: list[tuple[int, str]], lags=(0, 1, 2, 3)) -> dict:
    rows, hits = [], {k: 0 for k in lags}
    for step, text in snaps:
        pt, ps, sim = m.predict(text)
        row = {"step": step, "predicted_task": pt, "predicted_strategy": ps, "sim": sim}
        for k in lags:
            if step - k >= 1:
                tk = consumed(order_dir, step - k)
                row[f"lag{k}_task"], row[f"lag{k}_strategy"] = tk, m.strategy[tk]
                hits[k] += int(ps == m.strategy[tk])
        rows.append(row)
    n = len(snaps)
    steps_strat = Counter(m.strategy[consumed(order_dir, s)] for s, _ in snaps)
    base = max(steps_strat.values()) / n if n else 0
    return {"n": n, "match_lag": {f"lag{k}": f"{hits[k]}/{n}" for k in lags},
            "base_rate_most_common_strategy": round(base, 3), "rows": rows}


def circular_shift_test(m: Matcher, order_dir: Path, n_steps: int, snaps: list[tuple[int, str]]) -> dict:
    """Null: shift the step->task sequence circularly by s = 1..n_steps-1 and recount lag-0 matches.

    The stream order differs between epochs, so a shift does not map the order onto itself.
    p = (1 + #shifts with matches >= observed) / (1 + #shifts).
    """
    seq = [m.strategy[consumed(order_dir, s)] for s in range(1, n_steps + 1)]
    pred = {step: m.predict(text)[1] for step, text in snaps}
    def count(shift):
        return sum(pred[st] == seq[(st - 1 - shift) % n_steps] for st in pred)
    obs = count(0)
    null = [count(s) for s in range(1, n_steps)]
    srt = sorted(null)
    q = lambda f: srt[min(len(srt) - 1, int(f * len(srt)))]
    return {"observed_lag0": f"{obs}/{len(pred)}", "n_shifts": len(null),
            "null_mean": round(sum(null) / len(null), 1), "null_p50": q(0.5), "null_p95": q(0.95), "null_p99": q(0.99),
            "null_max": max(null), "shifts_at_or_above_observed": sum(x >= obs for x in null),
            "p_value": round((1 + sum(x >= obs for x in null)) / (1 + len(null)), 4),
            "null_distribution": null}


def main(fresh_dir: Path | None = None, out_name: str = "finding_overwrite.json") -> dict:
    fresh_dir = Path(fresh_dir) if fresh_dir else DEFAULT_FRESH
    m33 = Matcher(json.loads(POOL33.read_text()))
    m19 = Matcher(json.loads(POOL19.read_text()))
    out = {"method": "TF-IDF cosine between the buffer entry and each task's GT solver code + description; "
                     "strategy-level match"}

    if (fresh_dir / "step_330" / "memory.json").exists():
        snaps = []
        for s in range(1, 331):
            ents = load_entries(fresh_dir / f"step_{s:03d}" / "memory.json")
            if len(ents) != 1:
                print(f"  note: step {s} has {len(ents)} entries; using all text")
            snaps.append((s, " ".join(entry_text(e) for e in ents)))
        out["fresh_gpt54_all_steps"] = score(m33, ORDER33, snaps)
        out["fresh_gpt54_epoch_ends"] = score(m33, ORDER33, [x for x in snaps if x[0] % 33 == 0])
        out["fresh_gpt54_circular_shift_test"] = circular_shift_test(m33, ORDER33, 330, snaps)
        out["fresh_gpt54_entries_per_step"] = dict(Counter(
            len(load_entries(fresh_dir / f"step_{s:03d}" / "memory.json")) for s in range(1, 331)))

    arch33 = []
    for ep, step in ((1, 33), (10, 330)):
        ents = load_entries(ARCHIVE_33 / "memory" / "33task_shims" / f"_stream_shim_ep{ep}" / "strategies_end.json")
        arch33.append((step, " ".join(entry_text(e) for e in ents)))
    out["archived_33task_epoch_ends"] = score(m33, ORDER33, arch33)

    arch19 = []
    for p in sorted((ARCHIVE_33 / "memory" / "19task_per_epoch").glob("strategies_step_*.json"),
                    key=lambda p: int(p.stem.split("_")[-1])):
        arch19.append((int(p.stem.split("_")[-1]), " ".join(entry_text(e) for e in load_entries(p))))
    out["archived_19task_epoch_ends"] = score(m19, ORDER19, arch19)
    out["archived_19task_circular_shift_test"] = circular_shift_test(m19, ORDER19, 190, arch19)

    out["fresh_consolidation"] = str(Path(fresh_dir).resolve().relative_to(RESULTS.parent))
    write_json(RESULTS / out_name, out)
    print("== Finding 3: is the single entry the most recently streamed task's strategy? ==")
    for k, v in out.items():
        if isinstance(v, dict) and "match_lag" in v:
            print(f"  {k:28s} n={v['n']:3d}  " + "  ".join(f"{a}={b}" for a, b in v["match_lag"].items())
                  + f"   (base rate {v['base_rate_most_common_strategy']:.2f})")
    for k in ("fresh_gpt54_circular_shift_test", "archived_19task_circular_shift_test"):
        if k in out:
            c = out[k]
            print(f"  {k}: observed {c['observed_lag0']}; {c['n_shifts']} circular shifts: mean {c['null_mean']}, "
                  f"p95 {c['null_p95']}, max {c['null_max']}; p = {c['p_value']}")
    if "fresh_gpt54_entries_per_step" in out:
        print(f"  fresh run entries per step: {out['fresh_gpt54_entries_per_step']}")
    for k in ("fresh_gpt54_epoch_ends", "archived_33task_epoch_ends", "archived_19task_epoch_ends"):
        if k in out:
            print(f"  {k}:")
            for r in out[k]["rows"]:
                ok = "MATCH" if r["predicted_strategy"] == r.get("lag0_strategy") else "-----"
                print(f"    step {r['step']:3d}  streamed {r.get('lag0_task')} ({r.get('lag0_strategy')})  "
                      f"entry ~ {r['predicted_task']} ({r['predicted_strategy']}, sim {r['sim']})  {ok}")
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
