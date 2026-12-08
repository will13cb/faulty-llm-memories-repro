"""Write results.json at the repo root: a machine-readable summary of the Table 2 claim (no-memory vs epoch 10, 33 tasks).

Every number is read from results/archive_recompute.json (paper and archive) and results/fresh_gpt54_fresh_check.json
(fresh runs, 1 sample per task and arm; 2-stage caller). Usage: python src/make_results_json.py
"""
from __future__ import annotations

import json

from common import ROOT

RESULTS = ROOT / "results"


def main() -> None:
    pvr = {r["cell"]: r for r in json.loads((RESULTS / "archive_recompute.json").read_text())["paper_vs_recomputed"]}
    runs = json.loads((RESULTS / "fresh_gpt54_fresh_check.json").read_text())["runs"]
    nm, ep10 = pvr["no_memory"], pvr["ep10"]
    out = {
        "claim_id": "2605.12978/table-2",
        "reported": {"no_memory_pass1": nm["paper_pass1"], "ep10_pass1": ep10["paper_pass1"],
                     "no_memory_pass10": nm["paper_pass10"], "ep10_pass10": ep10["paper_pass10"]},
        "measured_archive": {"no_memory_pass1": round(nm["ours_pass1"], 2), "ep10_pass1": round(ep10["ours_pass1"], 2),
                             "no_memory_pass10": nm["ours_pass10"], "ep10_pass10": ep10["ours_pass10"]},
        "measured_fresh_ep10_pass1_2stage": [round(runs[r]["arms"]["ep10"]["pass1"], 1) for r in ("full33", "consol2")],
        "measured_fresh_no_memory_pass1": round(runs["full33"]["arms"]["zero_shot"]["pass1"], 1),
        "tolerance": 0.1,
        "entrypoint": "python run_all.py free",
        "hardware": "CPU only (OpenAI API for fresh runs)",
        "runtime_min": 1,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote results.json")


if __name__ == "__main__":
    main()
