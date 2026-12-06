"""Stage the trace dataset (traces_stage/): scrubbed Claude Code session export, ML Intern trace, README.

Scrubbing = src/scrub.py (paths, AWS account ID / IAM user, credential values, token patterns, emails), plus:
  - encoded project folder names (-home-<user>-...) -> -<HOME>-...
  - the participant's name is kept (allowed); the participant's email is replaced
  - one third-party Hub repository: its name is replaced everywhere, the tool result that fetched its file list and
    README is replaced by a stub, and sentences describing its contents are replaced.
Run `python src/secret_scan.py traces_stage` afterwards and review before uploading.
Usage: python src/build_traces.py
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

from common import ROOT
from scrub import literal_map, scrub_text

STAGE = ROOT / "traces_stage"
PROJ = Path.home() / ".claude" / "projects" / ("-" + str(ROOT).strip("/").replace("/", "-").replace("_", "-"))
SESSION = "54c5343f-6764-4de7-8c0b-ed5e5d7d82ca"
ML_INTERN = ROOT / "agent_traces" / "6b0d9af0aa21849f4004b367-neurips-2026-claim.json"
THIRD_PARTY_RX = re.compile(r"repro-2605-12978-memory-collapse(?:-traces)?")
THIRD_PARTY_TOOL_IDS = {"toolu_01HqBi4VauazsNuuw7yhPFkE"}       # fetched the third-party repo's file list + README
THIRD_PARTY_MARKERS = ("repro-2605-12978-memory", "memory-collapse-traces", "PROPWORLD", "MCE_", "live_2605", "live_qwen", "ontinuity",
                       "Memory Erosion", "cpr_provenance", "launch_neurips_2605", "Qwen-7B", "QWEN7B", "qwen7b")
STUB = "[redacted: file list and README of a third-party Hub repository; not used in this reproduction]"
DESCRIBE_RX = re.compile(r"[^.\n\"\\]{0,240}(?:Qwen-7B|QWEN7B|qwen7b|[Cc]ontinuity [Ll]edger)[^.\n\"\\]{0,240}")
LEDGER_RX = re.compile(r'(?:(?:with )?its own memory |and a |a )?\\?"ledger\\?" (?:intervention|idea)')
DESCRIBE_TRIGGERS = ("Qwen-7B", "QWEN7B", "qwen7b", "ontinuity", "edger")
ENCODED_RX = re.compile(r"-home-[A-Za-z0-9._]+-")


def redact_third_party(obj, counts: Counter):
    """Replace tool results of the listed tool_use ids with a stub (structural, before text scrubbing)."""
    if isinstance(obj, dict):
        if obj.get("type") == "tool_result" and (obj.get("tool_use_id") in THIRD_PARTY_TOOL_IDS or
                                                 any(m in json.dumps(obj.get("content")) for m in THIRD_PARTY_MARKERS)):
            counts["third_party_tool_result"] += 1
            return {**obj, "content": STUB}
        if "toolUseResult" in obj and any(m in json.dumps(obj["toolUseResult"]) for m in THIRD_PARTY_MARKERS):
            obj = {**obj, "toolUseResult": STUB}
        if "toolUseResult" in obj and isinstance(obj.get("message"), dict):
            msg = obj["message"]
            if any(isinstance(c, dict) and c.get("tool_use_id") in THIRD_PARTY_TOOL_IDS
                   for c in (msg.get("content") or [] if isinstance(msg.get("content"), list) else [])):
                obj = {**obj, "toolUseResult": STUB}
        return {k: redact_third_party(v, counts) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_third_party(v, counts) for v in obj]
    return obj


def text_pass(s: str, lits: dict, counts: Counter) -> str:
    s, n = ENCODED_RX.subn("-<HOME>-", s)
    counts["encoded_home"] += n
    if any(t in s for t in DESCRIBE_TRIGGERS):          # sentences describing the repo first, then names/markers
        s, n = DESCRIBE_RX.subn("[redacted: description of a third-party repository]", s)
        counts["third_party_description"] += n
        s, n = LEDGER_RX.subn("[redacted]", s)
        counts["third_party_description"] += n
    s, n = THIRD_PARTY_RX.subn("<third-party-repo>", s)
    counts["third_party_name"] += n
    for m in THIRD_PARTY_MARKERS:
        if m in s:
            counts["third_party_marker"] += s.count(m)
            s = s.replace(m, "<third-party-marker>")
    return scrub_text(s, lits, counts)


def walk(obj, lits, counts):
    """Apply the text pass to every string (keys and values) inside a parsed JSON object."""
    if isinstance(obj, str):
        return text_pass(obj, lits, counts)
    if isinstance(obj, dict):
        return {walk(k, lits, counts): walk(v, lits, counts) for k, v in obj.items()}
    if isinstance(obj, list):
        return [walk(v, lits, counts) for v in obj]
    return obj


def main() -> None:
    lits = {k: v for k, v in literal_map().items() if v != "<NAME>"}      # name may stay
    if STAGE.exists():
        shutil.rmtree(STAGE)
    counts: Counter = Counter()
    dates: list[str] = []                     # session timestamps (UTC) -> first / last date for the README
    out = STAGE / "claude_code"
    out.mkdir(parents=True)
    with open(PROJ / f"{SESSION}.jsonl", encoding="utf-8") as src, \
            open(out / f"session_{SESSION}.jsonl", "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            obj = redact_third_party(json.loads(line), counts)
            ts = obj.get("timestamp") if isinstance(obj, dict) else None
            if isinstance(ts, str) and len(ts) >= 10:
                dates.append(ts[:10])
            dst.write(json.dumps(walk(obj, lits, counts), ensure_ascii=False) + "\n")
            counts["session_lines"] += 1
    tr = PROJ / SESSION / "tool-results"
    if tr.exists():
        for f in sorted(tr.iterdir()):
            (out / "tool-results").mkdir(exist_ok=True)
            (out / "tool-results" / f.name).write_text(
                text_pass(f.read_text(encoding="utf-8", errors="replace"), lits, counts), encoding="utf-8")
            counts["tool_result_files"] += 1
    (STAGE / "ml_intern").mkdir()
    (STAGE / "ml_intern" / ML_INTERN.name).write_text(
        json.dumps(walk(json.loads(ML_INTERN.read_text(encoding="utf-8")), lits, counts), ensure_ascii=False, indent=2),
        encoding="utf-8")
    fill = {"@@NAME@@": counts["third_party_name"], "@@TOOLRES@@": counts["third_party_tool_result"],
            "@@DESC@@": counts["third_party_description"], "@@ACCT@@": counts["<AWS_ACCOUNT_ID>"],
            "@@IAM@@": counts["<IAM_USER>"], "@@EMAIL@@": counts["<EMAIL>"] + counts["email"],
            "@@PATHS@@": counts["project_path"] + counts["home_path"] + counts["encoded_home"],
            "@@TOKEN@@": counts["token"]}
    cc = (min(dates), max(dates)) if dates else ("?", "?")
    fill["@@CC_DATES@@"] = cc[0] if cc[0] == cc[1] else f"{cc[0]} → {cc[1]}"
    readme = (ROOT / "traces" / "README.md").read_text(encoding="utf-8")
    for k, v in fill.items():
        readme = readme.replace(k, v if isinstance(v, str) else f"{v:,}")
    (STAGE / "README.md").write_text(readme, encoding="utf-8")
    # validate JSONL
    for l in open(out / f"session_{SESSION}.jsonl", encoding="utf-8"):
        json.loads(l)
    json.loads((STAGE / "ml_intern" / ML_INTERN.name).read_text())
    print("traces staged:", dict(counts))


if __name__ == "__main__":
    main()
