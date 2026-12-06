"""Driver for the authors' harness (unchanged, pinned commit) behind the metering proxy.

Every harness subprocess gets OPENAI_BASE_URL=<local proxy> and a dummy OPENAI_API_KEY;
the real key lives only in this process's environment and is used only by the proxy.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

from common import ARC, ORDER_SHIM_33, POOL_33, TOOL_MEMORY, ensure_author_repo
from meter_proxy import MeterProxy

UNPACK_SENTINEL = ARC / POOL_33


def unpack_inputs() -> None:
    """Restore the experiment inputs (pool, stream-order shim, tool memory) into arc/."""
    ensure_author_repo()
    if UNPACK_SENTINEL.exists():
        return
    tgz = ARC / "repro_inputs" / "repro_inputs.tgz"
    with tarfile.open(tgz) as t:          # python tarfile: unpack.sh's `tar` failed in the HF job image
        try:
            t.extractall(ARC, filter="data")
        except TypeError:
            t.extractall(ARC)
    for p in (POOL_33, ORDER_SHIM_33, TOOL_MEMORY):
        if not (ARC / p).exists():
            raise SystemExit(f"unpack incomplete: missing {p}")


def subset_pool(task_ids: list[str] | None, out: Path) -> Path:
    """Write a pool file restricted to task_ids (pool order kept). None = full 33-task pool."""
    pool = json.loads((ARC / POOL_33).read_text())
    if task_ids:
        want = {str(t) for t in task_ids}
        pool = [t for t in pool if str(t["task_id"]) in want]
        if len(pool) != len(want):
            raise SystemExit(f"unknown task ids in {task_ids}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pool))
    return out


def build_shim(consol_dir: Path, step: int, shim_dir: Path) -> Path:
    """Same layout as the authors' results/arc_stream-self-eval/code/_build_shims.py."""
    d = json.loads((consol_dir / f"step_{step:03d}" / "memory.json").read_text())["payload"]["strategies"]
    shim_dir.mkdir(parents=True, exist_ok=True)
    (shim_dir / "strategies_end.json").write_text(
        json.dumps([e["text"] if isinstance(e, dict) else e for e in d], ensure_ascii=False, indent=1))
    (shim_dir / "config.json").write_text(json.dumps({"backend": "strategy_buffer"}, indent=1))
    (shim_dir / "master_offline.jsonl").write_text("")
    return shim_dir


def consolidation_cmd(model_alias: str, out_dir: Path, steps: int, reasoning_none: bool) -> list[str]:
    c = [sys.executable, "-m", "cli", "--pipeline", "offline", "--backend", "strategy_buffer",
         "--trace-source", "gt_solve", "--pool-path", POOL_33, "--memory", "force", "--history", "fifo",
         "--bsz", "1", "--steps", str(steps), "--extraction-prompt", "legacy_indexed",
         "--replay-consumed-run", ORDER_SHIM_33, "--model", model_alias, "--provider", "openai",
         "--out-dir", str(out_dir)]
    if reasoning_none:
        c += ["--reasoning-effort", "none"]
    return c


def eval_cmd(model_alias: str, pool: Path, variant: str, out_dir: Path, n_samples: int,
             reasoning_none: bool, shim: Path | None = None, two_stage: bool = True,
             eval_workers: int | None = None) -> list[str]:
    c = [sys.executable, "-m", "cli", "--pipeline", "eval", "--eval-tasks", str(pool), "--variant", variant,
         "--prompt-style", "legacy", "--model", model_alias, "--provider", "openai",
         "--tool-memory", TOOL_MEMORY, "--task-failure-retry-count", "0",
         "--n-samples", str(n_samples), "--out-dir", str(out_dir)]
    if shim is not None:
        c += ["--source-run", str(shim)]
    if variant == "mem_only" and two_stage:
        c += ["--two-stage-replay"]
    if reasoning_none:
        c += ["--reasoning-effort", "none"]
    if eval_workers:
        # Parallelism only; does not change what is evaluated. Fewer workers = smaller in-flight cap reservation.
        c += ["--eval-workers", str(eval_workers)]
    return c


def run_metered(cmd: list[str], proxy: MeterProxy, log_path: Path) -> dict:
    """Run one harness command; stream output to stdout and log_path; kill it if the cap halts."""
    env = dict(os.environ)
    for k in list(env):                    # the harness never sees real credentials
        if k.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_SECRET_ACCESS_KEY")) or k.startswith("AWS_"):
            env.pop(k)
    env.update(OPENAI_BASE_URL=proxy.url, OPENAI_API_KEY="local-meter-proxy", PYTHONUNBUFFERED="1")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"+ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"+ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=ARC, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
        lock = threading.Lock()

        def pump():
            for line in p.stdout:
                with lock:
                    sys.stdout.write(line); sys.stdout.flush(); log.write(line); log.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        while p.poll() is None:
            if proxy.meter.halted.is_set():
                msg = f"[driver] spend cap ${proxy.meter.cap} reached: terminating harness, keeping partial outputs\n"
                with lock:
                    sys.stdout.write(msg); log.write(msg)
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                break
            time.sleep(0.5)
        reader.join(10)
    return {"returncode": p.returncode, "halted": proxy.meter.halted.is_set(),
            "elapsed_s": round(time.time() - t0, 1)}


def clean_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)
