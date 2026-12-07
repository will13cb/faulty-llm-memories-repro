"""Stage the GitHub mirror (github_stage/) from the built repro Space (space/). Run after src/build_space.py.

README: rendered from src/templates/github_README.md, the participant's own GitHub layout (commits ce2eb34, 7fd66f4 on
will13cb/faulty-llm-memories-repro). Only these parts are filled in; everything else is the template verbatim:
  {{VERDICT}}, {{INTERPRETATION}}  writing/verdict.md, writing/interpretation.md (verbatim; placeholder if empty)
  {{TABLE2}}                       the Table 2 comparison table from results/SUMMARY.md
  {{PRINTED_ROWS}}                 printed-vs-archive rows from results/printed_vs_archive.json (same as the Space README)
  {{PLAIN_WORDS}}                  src/templates/findings_plain.md (shared with the Space README and page)
  {{TAKEAWAY}}                     writing/takeaway.md (verbatim; GitHub only, as the participant asked)
Files: copied from space/ (minus the Space-only README); github_stage/.git, LICENSE and .gitignore are kept; files that
are no longer in space/ are removed. Nothing is committed or pushed here.
Usage: python src/build_github.py
"""
from __future__ import annotations

import json
import shutil

from build_space import table2_from_summary
from common import ROOT
from writing import PLACEHOLDER, read

SPACE_DIR, STAGE = ROOT / "space", ROOT / "github_stage"
TEMPLATE = ROOT / "src" / "templates" / "github_README.md"
PLAIN = ROOT / "src" / "templates" / "findings_plain.md"
KEEP = {".git", "LICENSE", ".gitignore"}
GITIGNORE = ".venv/\nexternal/\n__pycache__/\n*.pyc\nresults/runs/\nresults/calls/\n"


def printed_rows() -> str:
    pva = json.loads((ROOT / "results" / "printed_vs_archive.json").read_text())["printed_vs_archive"]
    return "\n".join(f"| {r['table']} (p.{r['page']}) | {r['row']} | {r['quantity']} | {r['printed']} | "
                     + (", ".join(f"`{x}`" for x in r["matching_archived_cells"]) or "**no archived cell**") + " |"
                     for r in pva)


def github_readme() -> str:
    t = TEMPLATE.read_text(encoding="utf-8")
    return (t.replace("{{PLAIN_WORDS}}", PLAIN.read_text(encoding="utf-8").rstrip("\n"))
             .replace("{{TAKEAWAY}}", read("takeaway.md") or PLACEHOLDER)
             .replace("{{VERDICT}}", read("verdict.md") or PLACEHOLDER)
             .replace("{{INTERPRETATION}}", read("interpretation.md") or PLACEHOLDER)
             .replace("{{TABLE2}}", table2_from_summary())
             .replace("{{PRINTED_ROWS}}", printed_rows()))


def main() -> None:
    STAGE.mkdir(exist_ok=True)
    want = {p.relative_to(SPACE_DIR) for p in SPACE_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    for p in sorted(STAGE.rglob("*"), reverse=True):                 # remove stale files, keep .git / LICENSE
        rel = p.relative_to(STAGE)
        if rel.parts[0] in KEEP:
            continue
        if p.is_file() and rel not in want and rel.as_posix() != "writing/takeaway.md":
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    for rel in want:
        (STAGE / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SPACE_DIR / rel, STAGE / rel)
    (STAGE / "README.md").write_text(github_readme(), encoding="utf-8")
    shutil.copy2(ROOT / "writing" / "takeaway.md", STAGE / "writing" / "takeaway.md")   # GitHub only
    (STAGE / ".gitignore").write_text(GITIGNORE)
    print("built", STAGE, sum(1 for p in STAGE.rglob("*") if p.is_file() and ".git" not in p.relative_to(STAGE).parts[:1]),
          "files (excluding .git)")


if __name__ == "__main__":
    main()
