#!/usr/bin/env python3
"""Single entry point for the reproduction of arXiv 2605.12978v2, Table 2 / Table 20.

Free, CPU-only stages (default, no credentials needed):
    python run_all.py                      # archive -> failure -> aggregate

Paid fresh runs (each needs its credentials in the environment and an explicit --cap in USD):
    python run_all.py fresh --track gpt54   --model-id gpt-5.4-2026-03-05 --run canary \
        --arms zero_shot,ep10 --tasks 201,206 --n-samples 1 --cap 3
    python run_all.py fresh --track bedrock --model-id <bedrock id> --price-in X --price-out Y \
        --run screen --arms zero_shot --n-samples 1 --cap 3

Each fresh run: 330-step Force consolidation by the same model (if any memory arm is asked
for), ep1 = step 33 and ep10 = step 330 buffers, then the eval arms through the authors'
harness at the pinned commit, all behind a metering proxy that stops at --cap.
Pipe every invocation through tee into logs/ (see README).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import aggregate  # noqa: E402
import archive_recompute  # noqa: E402
import export_tables  # noqa: E402
import failure_analysis  # noqa: E402
import finding_caliber  # noqa: E402
import check_printed_numbers  # noqa: E402
import finding_caliber_prompts  # noqa: E402
import finding_family  # noqa: E402
import finding_family_stats  # noqa: E402
import finding_ten_runs  # noqa: E402
import swap_matrix  # noqa: E402
import finding_overwrite  # noqa: E402
import finding_selection  # noqa: E402
import make_results_json  # noqa: E402
import harness  # noqa: E402
import make_figures  # noqa: E402
import tracks  # noqa: E402
from common import (AUTHOR_COMMIT, BUDGET_LIMITS, LOGS, RESULTS, TRACK_PROVIDER,  # noqa: E402
                    ensure_author_repo, write_json)
from meter_proxy import Meter, MeterProxy  # noqa: E402

STEPS_PER_EPOCH, EPOCHS = 33, 10
# arm -> (epoch of the buffer, 2-stage replay?). "_1s" arms read the same buffer with 1-stage injection.
MEM_ARMS = {"ep1": (1, True), "ep10": (10, True), "ep1_1s": (1, False), "ep10_1s": (10, False)}


def banner(s: str) -> None:
    print(f"\n{'=' * 18} {s} {'=' * 18}", flush=True)


def free_stages() -> None:
    banner("setup: author repo @ " + AUTHOR_COMMIT[:8])
    ensure_author_repo()
    harness.unpack_inputs()          # pools, stream-order shims, tool memory (needed by findings 1 and 3)
    banner("stage 1: archived recompute")
    archive_recompute.main()
    banner("stage 2: failure / collapse analysis")
    failure_analysis.main()
    banner("finding 1: pool selection and baseline inflation")
    finding_selection.main()
    banner("finding 2: eval caliber (2-stage vs 1-stage)")
    finding_caliber.main()
    banner("finding 3: is the single entry the last streamed task? (needs unpacked inputs)")
    harness.unpack_inputs()
    finding_overwrite.main()
    banner("stage 4: aggregate")
    aggregate.main()
    banner("step 2a: pass@1 by strategy family (last-streamed family vs the other five)")
    finding_family.main()
    finding_family_stats.main()
    banner("finding 4: one memory x 10 samples vs 10 consolidations x 1 sample (19-task archive)")
    finding_ten_runs.main()
    banner("printed numbers vs archived cells (incl. note A)")
    check_printed_numbers.main()
    banner("finding 2: prompt framing, 1-stage vs 2-stage (saved prompts, fresh run)")
    if (RESULTS / "runs" / "gpt54_fresh_check" / "full33" / "eval_ep10").exists():
        finding_caliber_prompts.main()
    consol2 = RESULTS / "runs" / "gpt54_fresh_check" / "consol2"
    if (consol2 / "consol" / "step_330" / "memory.json").exists():
        banner("Part 2: second fresh consolidation (overwrite, family split)")
        finding_overwrite.main(consol2 / "consol", "finding_overwrite_consol2.json")
        finding_family.main(consol2, "_consol2")
        finding_family_stats.main(consol2, "_consol2")
    if (RESULTS / "swap_matrix_selection.json").exists() and (RESULTS / "runs" / "gpt54_fresh_check" / "swap").exists():
        banner("Part 1: entry-swap matrix (score pre-registered test, write report)")
        swap_matrix.score()
        swap_matrix.report()
        banner("dataset tables (memory snapshots with matcher scores; fresh per-task outcomes)")
        export_tables.main()
        banner("figures (results/figures/*.png)")
        make_figures.main()
    if (RESULTS / "fresh_gpt54_fresh_check.json").exists():
        banner("results.json (machine-readable Table 2 claim summary, repo root)")
        make_results_json.main()


def fresh(a: argparse.Namespace) -> None:
    if a.track == "gpt54":
        cfg = tracks.gpt54(a.model_id)
    elif a.track == "bedrock":
        if a.price_in is None or a.price_out is None:
            raise SystemExit("--price-in and --price-out (USD per 1M tokens) are required for bedrock")
        cfg = tracks.bedrock(a.model_id, a.price_in, a.price_out, api=a.bedrock_api, temperature=a.temperature)
    else:
        cfg = tracks.modal(a.model_id, a.base_url, temperature=a.temperature)

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    # swap_<family>: 1-stage eval of a frozen single-entry shim built by `src/swap_matrix.py select`
    # (results/runs/<track>/<run>/shim_<family>). Used for the Part 1 entry-swap matrix.
    if bad := {x for x in arms if not x.startswith("swap_")} - {"zero_shot", "ep1", "ep10", "ep1_1s", "ep10_1s"}:
        raise SystemExit(f"unknown arms {bad}")
    tasks = [t.strip() for t in a.tasks.split(",")] if a.tasks else None

    # Budget guard: this run's cap may not push its provider past the project limit.
    provider = TRACK_PROVIDER[cfg["ledger_track"]]
    spent_now = aggregate.provider_spent(provider)
    ledger_prev = RESULTS / "calls" / cfg["ledger_track"] / f"{a.run}.jsonl"
    already_in_run = sum(json.loads(l)["usd"] for l in ledger_prev.open()) if ledger_prev.exists() else 0.0
    worst = spent_now - already_in_run + a.cap
    if worst > BUDGET_LIMITS[provider] + 1e-9:
        raise SystemExit(f"refusing: {provider} spent ${spent_now:.2f}; cap ${a.cap:.2f} for this run could reach "
                         f"${worst:.2f} > limit ${BUDGET_LIMITS[provider]:.2f}")
    print(f"[budget] {provider}: spent ${spent_now:.2f} of ${BUDGET_LIMITS[provider]:.0f}; this run's cap "
          f"${a.cap:.2f} -> worst case ${worst:.2f}", flush=True)

    harness.unpack_inputs()
    run_dir = RESULTS / "runs" / cfg["ledger_track"] / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ledger = RESULTS / "calls" / cfg["ledger_track"] / f"{a.run}.jsonl"
    # A resumed run continues to count what the ledger already holds against the same cap.
    prior = sum(json.loads(l)["usd"] for l in ledger.open()) if ledger.exists() else 0.0
    meter = Meter(cap_usd=a.cap, pricing=cfg["pricing"], ledger=ledger, track=cfg["ledger_track"],
                  run=a.run, warn_prompt_tokens=cfg["warn_prompt_tokens"])
    meter.spent = prior
    proxy = MeterProxy(cfg["upstream"], meter).start()

    meta = {"track": cfg["ledger_track"], "run": a.run, "started_utc": ts, "author_commit": AUTHOR_COMMIT,
            "model_id": a.model_id, "harness_model_alias": cfg["alias"],
            "reasoning_effort_none": cfg["reasoning_none"], "temperature_override": a.temperature,
            "arms": arms, "tasks": tasks or "all 33", "n_samples": a.n_samples,
            "consolidation": "330-step Force, bsz 1, gt_solve, legacy_indexed, fifo" if
                             MEM_ARMS.keys() & set(arms) else None,
            "eval": "mem_only (ep1/ep10: 2-stage replay; *_1s: 1-stage), legacy prompt, retry 0" if MEM_ARMS.keys() & set(arms) else None,
            "cap_usd": a.cap, "prior_spend_usd": round(prior, 4),
            "scale_vs_paper": f"{len(tasks) if tasks else 33} tasks x {a.n_samples} samples "
                              f"(paper: 33 x 10)"}
    if (run_dir / "run_meta.json").exists():          # keep the metadata of earlier invocations of this run
        (run_dir / "run_meta.json").rename(run_dir / f"run_meta_before_{ts}.json")
    write_json(run_dir / "run_meta.json", meta)
    print(json.dumps(meta, indent=1), flush=True)

    log = lambda stage: LOGS / f"{ts}_{cfg['ledger_track']}_{a.run}_{stage}.log"
    status = {}
    try:
        pool = harness.subset_pool(tasks, run_dir / "pool.json")
        shims = {}
        if MEM_ARMS.keys() & set(arms):
            consol = Path(a.reuse_consolidation) if a.reuse_consolidation else run_dir / "consol"
            if not a.reuse_consolidation:
                banner(f"consolidation: {STEPS_PER_EPOCH * EPOCHS} steps, {a.model_id}")
                status["consolidation"] = harness.run_metered(
                    harness.consolidation_cmd(cfg["alias"], consol, STEPS_PER_EPOCH * EPOCHS, cfg["reasoning_none"]),
                    proxy, log("consolidation"))
            curve = failure_analysis.buffer_curve(consol, STEPS_PER_EPOCH, EPOCHS)
            write_json(run_dir / "buffer_curve.json", curve)
            print("buffer per epoch (entries/chars): " +
                  ", ".join(f"ep{c['epoch']}:{c['entries']}/{c['chars']}" for c in curve), flush=True)
            for arm in MEM_ARMS.keys() & set(arms):
                ep = MEM_ARMS[arm][0]
                shims[arm] = harness.build_shim(consol, ep * STEPS_PER_EPOCH, run_dir / f"shim_ep{ep}")
        for arm in (x for x in arms if x.startswith("swap_")):
            shim = run_dir / f"shim_{arm[len('swap_'):]}"
            if not (shim / "strategies_end.json").exists():
                raise SystemExit(f"missing {shim}: run `python src/swap_matrix.py select` first")
            shims[arm] = shim
        for arm in arms:
            if meter.halted.is_set():
                break
            banner(f"eval arm {arm}: {len(tasks) if tasks else 33} tasks x {a.n_samples}")
            variant = "zero_shot" if arm == "zero_shot" else "mem_only"
            two_stage = False if arm.startswith("swap_") else MEM_ARMS.get(arm, (0, True))[1]
            status[f"eval_{arm}"] = harness.run_metered(
                harness.eval_cmd(cfg["alias"], pool, variant, run_dir / f"eval_{arm}", a.n_samples,
                                 cfg["reasoning_none"], shim=shims.get(arm),
                                 two_stage=two_stage, eval_workers=a.eval_workers),
                proxy, log(f"eval_{arm}"))
    finally:
        proxy.stop()
        meta.update(finished_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                    stage_status=status, meter=meter.summary())
        write_json(run_dir / "run_meta.json", meta)
        banner("meter summary")
        print(json.dumps(meter.summary(), indent=1))
        aggregate.main()


RESULTS_DATASET = "Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-results-will13cb"


def fetch_runs() -> None:
    """Download run outputs (results/runs/) and call/cost ledgers (results/calls/) from the results dataset."""
    from huggingface_hub import snapshot_download
    snapshot_download(RESULTS_DATASET, repo_type="dataset", local_dir=RESULTS.parent,
                      allow_patterns=["results/runs/**", "results/calls/**"])
    print("fetched results/runs/ and results/calls/ from", RESULTS_DATASET)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("free", help="archive recompute + failure analysis + aggregate (default)")
    sub.add_parser("aggregate", help="re-aggregate results/ only")
    sub.add_parser("fetch-runs", help="download results/runs/ and results/calls/ from the results dataset")
    f = sub.add_parser("fresh", help="paid fresh run through the metering proxy")
    f.add_argument("--track", choices=["gpt54", "bedrock", "modal"], required=True)
    f.add_argument("--model-id", required=True)
    f.add_argument("--run", required=True, help="run name, e.g. screen / canary / pilot / full")
    f.add_argument("--arms", default="zero_shot,ep1,ep10")
    f.add_argument("--tasks", default=None, help="comma-separated task ids (default: all 33)")
    f.add_argument("--n-samples", type=int, default=1)
    f.add_argument("--cap", type=float, required=True, help="hard spend cap in USD for this run")
    f.add_argument("--price-in", type=float, help="USD per 1M input tokens (bedrock)")
    f.add_argument("--price-out", type=float, help="USD per 1M output tokens (bedrock)")
    f.add_argument("--bedrock-api", choices=["converse", "openai"], default="converse")
    f.add_argument("--base-url", default=None, help="modal: vLLM endpoint")
    f.add_argument("--temperature", type=float, default=None,
                   help="override the sampling temperature the harness sends (plain path default 0.2)")
    f.add_argument("--eval-workers", type=int, default=None,
                   help="harness eval parallelism (default 8); lower = less budget held in reserve by the cap")
    f.add_argument("--reuse-consolidation", default=None, help="existing consolidation dir to reuse")
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == "fresh":
        fresh(a)
    elif a.cmd == "aggregate":
        aggregate.main()
    elif a.cmd == "fetch-runs":
        fetch_runs()
    else:
        free_stages()
    print(f"\n[run_all] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
