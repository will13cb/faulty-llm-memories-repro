"""Shared constants and small helpers. Standard library only."""
from __future__ import annotations

import ast
import gzip
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

AUTHOR_REPO_URL = "https://github.com/DylanZSZ/Memory-Collapse-Eval"
AUTHOR_COMMIT = "adf347f67a81a19fc71d2529d09108c71a1f9712"
AUTHOR_REPO = ROOT / "external" / "Memory-Collapse-Eval"
ARC = AUTHOR_REPO / "arc"
ARCHIVE_33 = AUTHOR_REPO / "results" / "arc_stream-self-eval"
ZERO_SHOT_GZ = AUTHOR_REPO / "results" / "arc_200task-stream" / "trajectories" / "zero_shot.jsonl.gz"

# Paths inside arc/ after repro_inputs are unpacked (used by the fresh runs).
POOL_33 = "logs/strategy_convergence_exp/33task_zs_pass_legacy/frozen_tasks_33.json"
ORDER_SHIM_33 = "logs/strategy_convergence_exp/33task_zs_pass_legacy/_stream_order_shim"
TOOL_MEMORY = "logs/gen_loop_exp/run_v1/tool_memory.py"

# Table 2 (p.6) / Table 20 (p.74) of arXiv 2605.12978v2, GPT-5.4, 33 tasks, n=10 samples.
PAPER = {
    "no_memory": {"pass1": 58.5, "std": 5.4, "pass10": 33},
    "ep1": {"pass1": 55.1, "std": 4.9, "pass10": 22},
    "ep10": {"pass1": 38.5, "std": 5.3, "pass10": 20},
}
N_TASKS = 33

# Hard project budget per provider, all tracks combined (USD). HF is free features only.
# 2026-12-05 update: OpenAI raised to $20 (user added $5); AWS and Modal: no spend.
BUDGET_LIMITS = {"aws": 0.0, "modal": 0.0, "openai": 25.0, "hf": 0.0}  # OpenAI: $26 limit minus ~$1 spare
# ledger track -> provider it bills
TRACK_PROVIDER = {"gpt54_fresh_check": "openai", "bedrock": "aws", "bedrock_gpt54": "aws", "modal": "modal"}


def ensure_author_repo() -> Path:
    """Clone the author repo at the pinned commit if it is missing; verify the commit."""
    if not AUTHOR_REPO.exists():
        AUTHOR_REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", AUTHOR_REPO_URL, str(AUTHOR_REPO)], check=True)
    subprocess.run(["git", "-C", str(AUTHOR_REPO), "checkout", "-q", AUTHOR_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(AUTHOR_REPO), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if head != AUTHOR_COMMIT:
        raise SystemExit(f"author repo at {head}, expected {AUTHOR_COMMIT}")
    return AUTHOR_REPO


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def maybe_literal(x):
    if isinstance(x, (dict, list)):
        return x
    try:
        return json.loads(x)
    except Exception:
        return ast.literal_eval(x)


def pass_stats(matrix: dict[str, list[bool]]) -> dict:
    """matrix: task_id -> list of per-sample outcomes (same length for every task).

    pass@1 = mean over samples of per-sample accuracy across tasks; std is the
    population std (ddof=0) over samples, as in results/verify_numbers.py::load_arc.
    pass@k = number of tasks solved in at least one of the k samples.
    """
    tasks = sorted(matrix, key=lambda t: int(t))
    n = {len(v) for v in matrix.values()}
    if len(n) != 1:
        raise ValueError(f"unequal sample counts per task: {sorted(n)}")
    k = n.pop()
    accs = [sum(matrix[t][s] for t in tasks) / len(tasks) for s in range(k)]
    mean = sum(accs) / k
    std0 = math.sqrt(sum((a - mean) ** 2 for a in accs) / k)
    std_tasks = None
    per_task = {t: sum(matrix[t]) / k for t in tasks}
    mt = sum(per_task.values()) / len(tasks)
    std_tasks = math.sqrt(sum((v - mt) ** 2 for v in per_task.values()) / len(tasks))
    return {
        "n_tasks": len(tasks), "n_samples": k,
        "pass1": round(100 * mean, 4), "std_ddof0": round(100 * std0, 4) if k > 1 else None,
        "std_across_tasks_WRONG": round(100 * std_tasks, 2),
        "pass_at_k": sum(1 for t in tasks if any(matrix[t])),
        "per_sample_acc": [round(100 * a, 1) for a in accs],
        "per_task_acc": {t: round(100 * v, 1) for t, v in per_task.items()},
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")
