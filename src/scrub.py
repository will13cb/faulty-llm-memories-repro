"""Copy files or folders to a staging location with secrets and personal data replaced. Originals are never modified.

Replacements (text files only; binaries are copied unchanged):
  project path                     -> relative path ("" prefix) / "."
  /home/<user>/...                 -> <HOME>/...
  AWS account ID, IAM user name    -> <AWS_ACCOUNT_ID>, <IAM_USER>   (read at runtime via `aws sts`, never written)
  credential env var values        -> <REDACTED>
  hf_ / sk- / AKIA / ABSK / Bearer -> <REDACTED_TOKEN>
  emails (except allowlist)        -> <EMAIL>
  git user.name / user.email       -> <NAME> / <EMAIL>
Usage (module): scrub_tree(src, dst) -> dict of replacement counts.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from secret_scan import EMAIL_ALLOW, ENV_SECRETS, ROOT, aws_identity_literals

TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".log", ".py", ".csv", ".yaml", ".yml", ".toml", ".sh", ".html", ""}
TOKEN_RX = re.compile(r"\bhf_[A-Za-z0-9]{20,}|\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
                      r"|\bABSK[A-Za-z0-9+/=]{20,}|Bearer\s+[A-Za-z0-9._\-+/=]{12,}")
EMAIL_RX = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
HOME_RX = re.compile(r"/home/[A-Za-z0-9._\-]+/")


def git_literals() -> dict[str, str]:
    out = {}
    for key, tag in (("user.name", "<NAME>"), ("user.email", "<EMAIL>")):
        try:
            v = subprocess.run(["git", "config", key], capture_output=True, text=True, cwd=ROOT).stdout.strip()
            if len(v) >= 4:
                out[v] = tag
        except Exception:
            pass
    return out


def literal_map() -> dict[str, str]:
    m = {k: "<REDACTED>" for k in (os.environ.get(e) for e in ENV_SECRETS) if k and len(k) >= 8}
    for name, v in aws_identity_literals().items():
        m[v] = "<AWS_ACCOUNT_ID>" if name.endswith("account_id") else "<IAM_USER>"
    m.update(git_literals())
    try:                                           # HF token from the local login (never written)
        from huggingface_hub import get_token
        t = get_token()
        if t and len(t) >= 8:
            m[t] = "<REDACTED>"
    except Exception:
        pass
    for key in ("aws_access_key_id", "aws_secret_access_key"):    # AWS CLI credentials (never written)
        try:
            v = subprocess.run(["aws", "configure", "get", key], capture_output=True, text=True, timeout=10).stdout.strip()
            if len(v) >= 8:
                m[v] = "<REDACTED>"
        except Exception:
            pass
    for v in filter(None, os.environ.get("EXTRA_SCAN_LITERALS", "").split(",")):   # e.g. account email, runtime only
        m[v.strip()] = "<EMAIL>" if "@" in v else "<REDACTED>"
    return dict(sorted(m.items(), key=lambda kv: -len(kv[0])))      # longest first


def scrub_text(s: str, lits: dict[str, str], counts: Counter) -> str:
    for path, rep in ((str(ROOT) + "/", ""), (str(ROOT), ".")):
        if path in s:
            counts["project_path"] += s.count(path)
            s = s.replace(path, rep)
    s, n = HOME_RX.subn("<HOME>/", s)
    counts["home_path"] += n
    home = str(Path.home())
    if home in s:
        counts["home_path"] += s.count(home)
        s = s.replace(home, "<HOME>")
    for lit, rep in lits.items():
        if lit in s:
            counts[rep] += s.count(lit)
            s = s.replace(lit, rep)
    s, n = TOKEN_RX.subn("<REDACTED_TOKEN>", s)
    counts["token"] += n

    def em(m):
        if m.group(0).lower() in EMAIL_ALLOW:
            return m.group(0)
        counts["email"] += 1
        return "<EMAIL>"
    return EMAIL_RX.sub(em, s)


def scrub_tree(src: Path, dst: Path, lits: dict[str, str] | None = None) -> Counter:
    lits = literal_map() if lits is None else lits
    counts: Counter = Counter()
    files = [src] if src.is_file() else [p for p in src.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for f in files:
        out = dst if src.is_file() else dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix.lower() in TEXT_SUFFIXES:
            with open(f, encoding="utf-8", errors="surrogateescape", newline="") as fh:     # keep line endings
                text = fh.read()
            with open(out, "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
                fh.write(scrub_text(text, lits, counts))
        else:
            shutil.copy2(f, out)
        counts["files"] += 1
    return counts
