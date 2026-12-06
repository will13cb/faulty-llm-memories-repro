"""Read the participant's own text from writing/ and put it where the placeholders are. This module only READS writing/.

Each writing/*.md file starts with a one-line header (an HTML comment); the content is everything after that line.
An empty content keeps the placeholder <!-- WILL WRITES THIS --> unchanged.

  verdict.md         -> under "## Verdict"          (repro Space README + page, SUMMARY.md, dataset card)
  interpretation.md  -> under "## Interpretation"   (same places)
  explainer_why.md   -> under "## Why this concept" (Explainer README + page)
  takeaway.md        -> not inserted (submission form)
"""
from __future__ import annotations

import re

from common import ROOT

WRITING = ROOT / "writing"
PLACEHOLDER = "<!-- WILL WRITES THIS -->"
SECTIONS = {"Verdict": "verdict.md", "Interpretation": "interpretation.md", "Why this concept": "explainer_why.md"}
LINK = "Interpretation: see [writing/interpretation.md](../writing/interpretation.md)"


def read(name: str) -> str | None:
    p = WRITING / name
    if not p.exists():
        return None
    lines = p.read_text(encoding="utf-8").splitlines()
    body = "\n".join(lines[1:] if lines and lines[0].lstrip().startswith("<!--") else lines).strip()
    return body or None


def fill_sections(md: str) -> str:
    """Replace a placeholder that directly follows '## <Section>' with the matching writing/ file, if non-empty."""
    for heading, name in SECTIONS.items():
        text = read(name)
        if text:
            md = re.sub(rf"(^##\s+{re.escape(heading)}\s*\n\s*\n){re.escape(PLACEHOLDER)}", lambda m: m.group(1) + text,
                        md, flags=re.M)
    return md


def status() -> dict[str, bool]:
    return {n: read(n) is not None for n in ("verdict.md", "interpretation.md", "explainer_why.md", "takeaway.md")}
