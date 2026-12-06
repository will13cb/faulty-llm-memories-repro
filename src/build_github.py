"""Stage the GitHub mirror (github_stage/): a copy of the built repro Space (space/) with a GitHub README.

README changes vs the Space README: HF front matter removed, a first line linking the HF Space, and the
`index.html` sentence pointing to the Space. Everything else, including the participant's writing/ text, is identical.
Run after src/build_space.py.  Usage: python src/build_github.py
"""
from __future__ import annotations

import re
import shutil

from common import ROOT

SPACE_DIR, STAGE = ROOT / "space", ROOT / "github_stage"
SPACE_URL = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-will13cb"


def github_readme(space_readme: str) -> str:
    body = re.sub(r"\A---\n.*?\n---\n\n", "", space_readme, flags=re.S)
    body = body.replace("Static results page (no model calls): `index.html`.",
                        f"Static results page (no model calls): [the Hugging Face Space]({SPACE_URL}).")
    body = body.replace("this Space downloaded into a clean folder", "the HF Space downloaded into a clean folder")
    return f"Hugging Face Space (results page, figures, notes): <{SPACE_URL}>\n\n" + body


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    shutil.copytree(SPACE_DIR, STAGE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (STAGE / "README.md").write_text(github_readme((SPACE_DIR / "README.md").read_text()), encoding="utf-8")
    (STAGE / ".gitignore").write_text(".venv/\nexternal/\n__pycache__/\n*.pyc\nresults/runs/\nresults/calls/\n")
    print("built", STAGE, sum(1 for p in STAGE.rglob("*") if p.is_file()), "files")


if __name__ == "__main__":
    main()
