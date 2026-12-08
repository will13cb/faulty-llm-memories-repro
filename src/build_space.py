"""Build the repro Space folder (space/) from the repo. No model calls; static page only.

Space contents: code (run_all.py, src/, tests/), env files (pyproject.toml, uv.lock, requirements.txt, .python-version),
results/*.md and results/*.json (except the cost ledger), results/figures/*.png, notes/my_notes.pdf, README.md,
index.html, style.css. Run outputs (results/runs/) and call/cost ledgers (results/calls/, results/costs.json) live in the
results dataset; `python run_all.py fetch-runs` downloads them.

index.html: title, At a glance (from src/templates/github_README.md), In short (src/templates/in_short.md), Findings in
plain words (src/templates/findings_plain.md), Key terms (template's Background), Verdict and Interpretation, then the
detailed evidence: figures and results/SUMMARY.md (single source for the numbers). README.md has the same opening.
Links open in a new tab (<base target="_blank">) so they work inside the Hugging Face frame. Placeholders
<!-- WILL WRITES THIS --> are filled from writing/ (src/writing.py); if a file there is empty the placeholder
is kept and shown as an empty box.
Usage: python src/build_space.py
"""
from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path

from common import ROOT
from writing import WRITING, fill_sections

SPACE = ROOT / "space"
PLAIN = ROOT / "src" / "templates" / "findings_plain.md"   # shared with the GitHub README
IN_SHORT = ROOT / "src" / "templates" / "in_short.md"      # the participant's "In short" text (Space only)
GH_TEMPLATE = ROOT / "src" / "templates" / "github_README.md"
TITLE = "Do LLM memories get worse the more they are rewritten?"
SUBTITLE = ("A reproduction of arXiv 2605.12978 (Table 2) for the NeurIPS 2026 × Hugging Face ML Intern Repro Hackathon. "
            "Static page from saved results; no model calls.")
SHORT_DESCRIPTION = "Rewritten LLM memory hurts: reproduced, likely cause found"
DATASET = "Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-results-will13cb"
TRACES = "Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-traces-will13cb"
AUTHOR = "https://github.com/DylanZSZ/Memory-Collapse-Eval/tree/adf347f67a81a19fc71d2529d09108c71a1f9712"
LINKS = [("Explainer (interactive, one screen)", "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/explainer-2605.12978-which-family-survives-will13cb"),
         ("Results dataset (run outputs, memory snapshots, ledgers)", f"https://huggingface.co/datasets/{DATASET}"),
         ("Agent traces", f"https://huggingface.co/datasets/{TRACES}"),
         ("My reading notes", "notes/my_notes.pdf"),
         ("Paper: arXiv 2605.12978", "https://arxiv.org/abs/2605.12978"),
         ("Authors' code @ adf347f", AUTHOR)]
PLACEHOLDER = "<!-- WILL WRITES THIS -->"
COPY = ["run_all.py", "results.json", "pyproject.toml", "uv.lock", "requirements.txt", ".python-version", "publish_exclude.txt"]
NOT_IN_SPACE = {"costs.json"}          # call/cost ledgers -> dataset
FIGS = [("fig_a_table2.png", "Table 2 arms: paper vs archive vs fresh GPT-5.4 runs, 2-stage and 1-stage callers."),
        ("fig_b_callers.png", "The same memories read by the two callers, 33-task and 19-task lines."),
        ("fig_c_overwrite.png", "Family of the single memory entry vs family of the task streamed at each step, both fresh consolidations."),
        ("fig_d_swap.png", "Entry-swap matrix (pre-registered): one frozen entry per family × 33 tasks, diagonal outlined.")]


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def md_to_html(md: str) -> str:
    """Minimal Markdown for SUMMARY.md: headings, paragraphs, bullet lists (with continuation lines), tables."""
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == PLACEHOLDER:
            out.append(f'{PLACEHOLDER}<div class="placeholder">To be written by the author.</div>')
            i += 1
        elif ln.startswith("#"):
            lvl = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{lvl}>{inline(ln[lvl:].strip())}</h{lvl}>")
            i += 1
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            out.append('<div class="tablewrap"><table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in head)
                       + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
                                                         for r in body) + "</tbody></table></div>")
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and (lines[i].startswith("- ") or (lines[i].startswith("  ") and items)):
                if lines[i].startswith("- "):
                    items.append(lines[i][2:].strip())
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
        elif ln.strip():
            para = [ln.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "- ")) \
                    and lines[i].strip() != PLACEHOLDER:
                para.append(lines[i].strip())
                i += 1
            out.append(f"<p>{inline(' '.join(para))}</p>")
        else:
            i += 1
    return "\n".join(out)


CSS = """:root{color-scheme:light dark;--bg:#fff;--fg:#191919;--fg2:#666;--line:#e3e3e3;--card:#f7f7f7;--accent:#257de0}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--fg:#efefef;--fg2:#9c9c9c;--line:#383838;--card:#222;--accent:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}h1{font-size:26px;margin:0 0 6px}h2{font-size:21px;margin:36px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
h3{font-size:17px;margin:24px 0 8px}h4{font-size:15px;margin:18px 0 6px}p,li{color:var(--fg)}.sub{color:var(--fg2);margin:0 0 14px}
a{color:var(--accent)}code{font:13px ui-monospace,Menlo,monospace;background:var(--card);padding:1px 4px;border-radius:4px}
nav{display:flex;flex-wrap:wrap;gap:8px 16px;margin:10px 0 18px}nav a{text-decoration:none;border:1px solid var(--line);padding:4px 10px;border-radius:6px}
.placeholder{border:2px dashed var(--line);border-radius:8px;padding:14px;color:var(--fg2);margin:8px 0 14px}
.tablewrap{overflow-x:auto;margin:8px 0 14px}table{border-collapse:collapse;font-size:13.5px;min-width:100%}
th,td{border-bottom:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}th{background:var(--card)}
figure{margin:14px 0 26px}figure img{width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px}
figcaption{color:var(--fg2);font-size:13px;margin-top:4px}footer{color:var(--fg2);font-size:13px;margin-top:40px}
pre{background:var(--card);padding:10px 12px;border-radius:6px;overflow-x:auto;font-size:13px}
hr{border:0;border-top:2px solid var(--line);margin:40px 0 8px}"""

RUN = """uv sync --frozen                     # installs Python 3.14 (from .python-version) and the locked packages
uv run python run_all.py fetch-runs  # downloads results/runs/ and results/calls/ from the results dataset
uv run python run_all.py free        # all free analyses + figures, about 1 minute; no API key needed"""


PREREG = ("https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.12978-arc-stream-results-will13cb/"
          "commit/438fbd0a014bc2f16523f695e36de761656cc250")


def table2_from_summary() -> str:
    """The Table 2 comparison table from results/SUMMARY.md, verbatim (single source for the numbers)."""
    lines = (ROOT / "results" / "SUMMARY.md").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("### Table 2 against"))
    rows = []
    for l in lines[i + 1:]:
        if l.startswith("|"):
            rows.append(l)
        elif rows:
            break
    return "\n".join(rows)


def template_section(start: str, stop: str, heading: str | None = None) -> str:
    """Lines of the GitHub README template from the line starting with `start` up to (not including) the first later
    line starting with `stop`, blank lines trimmed; optionally with the first line replaced by `heading`."""
    lines = GH_TEMPLATE.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith(stop))
    sec = lines[i:j]
    if heading:
        sec[0] = heading
    return "\n".join(sec).strip("\n")


def opening_sections() -> str:
    """At a glance, In short, Findings in plain words, Key terms (shared by the Space README and page)."""
    glance = template_section("## At a glance", "![")
    terms = template_section("## Background", "## ", "## Key terms")
    return "\n\n".join([glance, IN_SHORT.read_text(encoding="utf-8").strip("\n"),
                        PLAIN.read_text(encoding="utf-8").strip("\n"), terms])


def readme(printed_rows: str) -> str:
    links = "\n".join(f"- [{t}]({u})" for t, u in LINKS)
    table2, prereg, traces = table2_from_summary(), PREREG, f"https://huggingface.co/datasets/{TRACES}"
    opening = opening_sections()
    return f"""---
title: Repro 2605.12978 ARC-AGI Stream (will13cb)
sdk: static
pinned: false
short_description: "{SHORT_DESCRIPTION}"
---

# {TITLE}

{SUBTITLE}

{links}

{opening}

## Verdict

{PLACEHOLDER}

## Interpretation

{PLACEHOLDER}

## Reproduced vs Extensions

**Reproduced** (checked against the paper and the authors' archive). Table 2 arms, pass@1 % (pass@k in brackets);
rows copied from [`results/SUMMARY.md`](results/SUMMARY.md):

{table2}

- Paired vs fresh no memory (solved→failed / failed→solved), epoch 10: fresh 1 2-stage 11/0, 1-stage 9/2; fresh 2
  2-stage 12/2, 1-stage 7/2. The fresh no-memory baseline is a single sample (63.6) vs the archive's 58.5.
- Every printed Table 2/17/19/20/29 number checked against every archived cell: table below.
- Caller, pool selection (33- and 19-task pools) and the "ten runs" description: see `results/SUMMARY.md` and
  `results/paper_coverage.md`.

**Extensions** (not in the paper; details in `results/SUMMARY.md`):
- Overwrite (summarised above): per-step counts, lags and the circular-shift test in
  [`results/finding_overwrite.json`](results/finding_overwrite.json) and
  [`results/finding_overwrite_consol2.json`](results/finding_overwrite_consol2.json). Automatic TF-IDF matcher, misses kept.
- Family split at epoch 10: other families' change vs no memory is negative with 95% CIs excluding 0 in the archive and
  both fresh runs, both callers; the target-family gain is archive-only.
- Entry-swap matrix (summarised above): full table, sign test and exploratory section in
  [`results/swap_matrix.md`](results/swap_matrix.md); pre-registration
  [Hub commit 438fbd0a]({prereg}) (2026-12-05 21:06:22 UTC).
- Prompt framing of the same one-entry memory under each caller: `results/finding_caliber_prompts.md`.

## Method: archive recompute

- pass@1 = per-sample accuracy (tasks solved / tasks) for each of the 10 archived samples, reported as mean ± population
  std (ddof=0) over the 10 samples, as in the paper's tables.
- pass@10 = number of tasks solved in at least one of the 10 samples.
- Fresh runs have 1 sample per task and arm: pass@1 = share of tasks solved; ± is the binomial SE √(p(1−p)/33).
- Source files: `results/arc_stream-self-eval/per-task-results.jsonl` and
  `results/arc_200task-stream/trajectories/zero_shot.jsonl.gz` in the authors' repository at the pinned commit
  (`src/archive_recompute.py`, `src/check_printed_numbers.py`).

## Run it

Python 3.14 (pinned in `.python-version`); [uv](https://docs.astral.sh/uv/) installs it.

```bash
{RUN}
```

- `free` reproduces every file in `results/` byte-for-byte (tested from a fresh clone in a clean environment).
- Round-trip test: this Space downloaded into a clean folder, then `uv sync --frozen`, `run_all.py fetch-runs` (run
  outputs from the results dataset) and `run_all.py free` reproduced every results file in the Space byte-for-byte,
  with no API key.
- The paid steps (`python run_all.py fresh ...`: new GPT-5.4 consolidations and evaluations through a metering proxy
  with a hard spend cap) need `OPENAI_API_KEY` in the environment; the key is read only by the proxy and never written
  to disk.

## Cost

- OpenAI API: **$15.39** total (matches the OpenAI dashboard): canary $1.35, full33 $6.88, swap $3.32, consol2 $3.84.
  Every call is in `results/calls/` in the results dataset; summary in `results/costs.json`.
- AWS (Bedrock) $0, Modal $0, Hugging Face $0.
- Metering vs dashboard (cached-token pricing fix): [`results/costs_reconciliation.md`](results/costs_reconciliation.md).

## Failed and halted runs

What the files contain:
- One spend-cap halt: run `full33`, cap $12.65, during the epoch-1 2-stage arm; the message is in two files of `logs/`
  in the results dataset (the run log and the arm log). The arm was resumed later with fewer parallel workers.
- 58 calls in run `full33` (and 1 in `swap`) needed 2–5 attempts; the metering proxy retried them. The attempt counts are
  in `results/calls/`; the status codes of the retried attempts are not recorded.
- Bedrock GPT-5.4: the participant's report of an AWS console test returning 403 ("not available for this account") is in
  the session trace ([trace dataset]({traces})); the Bedrock track was then cancelled without any Bedrock call from the
  harness.

## Scale

Paper/archive cells: 10 eval samples on one consolidated memory per epoch, 33 tasks. Fresh runs: 2 independent
consolidations, 1 sample per task and arm, 33 tasks (single-sample SE ≈ ±8–9 points).

## Reproduced: printed numbers vs archived cells

From `results/printed_vs_archive.json`. "within 0.06" = two-step rounding (e.g. 55.152 → 55.15 → 55.1).

| Table | Row | Quantity | Printed | Matching archived cell(s) |
|---|---|---|---|---|
{printed_rows}

- Table 19 "Batched 70.0 ± 7.8": no archived cell.
- Printed epoch-1 pass@10 (22/33) does not match the archived epoch-1 2-stage cell (27/33); among the archived 33-task
  10-sample cells it equals only the epoch-10 1-stage cell.

## Files

| Path | What it is |
|---|---|
| `run_all.py` | single entry point: `free` (analyses, figures), `fetch-runs`, `fresh` (paid, capped) |
| `results.json` | machine-readable summary of the Table 2 claim: paper, archive and fresh values (`src/make_results_json.py`) |
| `src/` | analysis scripts, metering proxy, harness driver, figure and Space builders |
| `results/SUMMARY.md` | every headline number with its source file |
| `results/paper_coverage.md` | what the paper already covers, row by row, with page references |
| `results/*.json`, `results/*.md` | outputs of the scripts in `src/` |
| `results/figures/` | the four figures (`src/make_figures.py`) |
| `notes/my_notes.pdf` | my reading notes on the paper |
"""


def main() -> None:
    notes = SPACE / "notes" / "my_notes.pdf"
    keep = notes.read_bytes() if notes.exists() else (ROOT / "my_notes.pdf").read_bytes()
    if SPACE.exists():
        shutil.rmtree(SPACE)
    (SPACE / "notes").mkdir(parents=True)
    (SPACE / "notes" / "my_notes.pdf").write_bytes(keep)
    for f in COPY:
        shutil.copy2(ROOT / f, SPACE / f)
    for d in ("src", "tests"):
        shutil.copytree(ROOT / d, SPACE / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (SPACE / "results" / "figures").mkdir(parents=True)
    for p in sorted((ROOT / "results").glob("*")):
        if p.is_file() and p.suffix in (".md", ".json", ".csv") and p.name not in NOT_IN_SPACE:
            shutil.copy2(p, SPACE / "results" / p.name)
    for p in sorted((ROOT / "results" / "figures").glob("*.png")):
        shutil.copy2(p, SPACE / "results" / "figures" / p.name)

    pva = json.loads((ROOT / "results" / "printed_vs_archive.json").read_text())["printed_vs_archive"]
    rows = "\n".join(f"| {r['table']} (p.{r['page']}) | {r['row']} | {r['quantity']} | {r['printed']} | "
                     + (", ".join(f"`{x}`" for x in r["matching_archived_cells"]) or "**no archived cell**") + " |"
                     for r in pva)
    (SPACE / "README.md").write_text(fill_sections(readme(rows)), encoding="utf-8")

    # participant's text (writing/) goes where the placeholders are; empty files keep the placeholder
    summary = fill_sections((ROOT / "results" / "SUMMARY.md").read_text())
    (SPACE / "results" / "SUMMARY.md").write_text(summary, encoding="utf-8")
    shutil.copytree(WRITING, SPACE / "writing", ignore=shutil.ignore_patterns("takeaway.md"))   # takeaway: form only
    # SUMMARY.md split at its "## " headings: intro (before the first one), then one entry per section
    parts = re.split(r"^(?=## )", summary.split("\n", 1)[1], flags=re.M)   # drop the H1; the page has its own
    intro, sec = parts[0], {p.split("\n", 1)[0][3:].strip(): p for p in parts[1:]}
    assert list(sec) == ["Verdict", "Reproduced", "Extensions", "Interpretation"], list(sec)
    callers = re.search(r"^\*\*Callers\.\*\*.*\n", intro, flags=re.M)   # the Key terms table covers the callers
    intro = intro.replace(callers.group(0), "") if callers else intro
    nav = "".join(f'<a href="{html.escape(u)}">{html.escape(t)}</a>' for t, u in LINKS)
    figs = "".join(f'<figure><img src="results/figures/{f}" alt="{html.escape(c)}" loading="lazy">'
                   f"<figcaption>{html.escape(c)}</figcaption></figure>" for f, c in FIGS)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><base target="_blank"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Repro 2605.12978: ARC-AGI Stream, Table 2</title><link rel="stylesheet" href="style.css"></head>
<body><main>
<h1>{html.escape(TITLE)}</h1>
<p class="sub">{html.escape(SUBTITLE)}</p>
<nav>{nav}</nav>
{md_to_html(opening_sections())}
{md_to_html(sec["Verdict"])}
{md_to_html(sec["Interpretation"])}
<hr>
<p class="sub">The rest of this page is the detailed evidence: figures, tables, method and cost.</p>
<h2>Figures</h2>{figs}
{md_to_html(intro)}
{md_to_html(sec["Reproduced"])}
{md_to_html(sec["Extensions"])}
<h2>Run it</h2>
<p>Python 3.14 (<code>.python-version</code>); uv installs it. <code>free</code> takes about a minute and needs no API key.
The paid steps need <code>OPENAI_API_KEY</code>.</p>
<pre>{html.escape(RUN)}</pre>
<footer>Every number on this page comes from <code>results/SUMMARY.md</code>, which links to the script output it was taken from.</footer>
</main></body></html>
"""
    (SPACE / "index.html").write_text(page, encoding="utf-8")
    (SPACE / "style.css").write_text(CSS, encoding="utf-8")
    n = sum(1 for p in SPACE.rglob("*") if p.is_file())
    print(f"built {SPACE} ({n} files)")


if __name__ == "__main__":
    main()
