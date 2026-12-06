"""Pre-publish secret scan over everything that would be uploaded.

Patterns: HF tokens, OpenAI keys, AWS access keys, Bedrock API keys, bearer headers,
email addresses, and the literal values of any credential env vars set right now.
Prints file:line and a redacted match. Exit code 1 if anything is found.
Usage: python src/secret_scan.py [paths...]   (default: the publishable folders)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ["run_all.py", "requirements.txt", "src", "tests", "results", "logs", "traces", "space", "README.md"]
SKIP_DIRS = {".venv", "external", "__pycache__", ".git", ".cache"}
PATTERNS = {
    "hf_token": r"\bhf_[A-Za-z0-9]{20,}",
    "openai_key": r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}",
    "aws_access_key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "bedrock_api_key": r"\bABSK[A-Za-z0-9+/=]{20,}",
    "bearer": r"Bearer\s+[A-Za-z0-9._\-+/=]{12,}",
    "aws_secret_kv": r"(?i)aws_secret_access_key\s*[=:]\s*\S{16,}",
    "email": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    "aws_arn_account": r"arn:aws:[a-z0-9\-]*:[a-z0-9\-]*:\d{12}:",
    "aws_account_id_kv": r"(?i)\"?account\"?\s*[:=]\s*\"?\d{12}",
    "home_folder": r"/home/[A-Za-z0-9._\-]+/",
}


def aws_identity_literals() -> dict[str, str]:
    """Account id and IAM user name of the current AWS identity, read at scan time, never written anywhere."""
    import subprocess
    try:
        out = subprocess.run(["aws", "sts", "get-caller-identity", "--output", "json"],
                             capture_output=True, text=True, timeout=20).stdout
        d = __import__("json").loads(out)
        lits = {"AWS:account_id": d["Account"]}
        name = d["Arn"].rsplit("/", 1)[-1]
        if len(name) >= 6:
            lits["AWS:iam_user"] = name
        return lits
    except Exception:
        return {}
ENV_SECRETS = ["OPENAI_API_KEY", "HF_TOKEN", "AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID",
               "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_VLLM_KEY"]
# Emails that are public and expected (paper/author metadata, git attribution). Reviewed, not secrets.
EMAIL_ALLOW = {"noreply@anthropic.com"}


def redact(s: str) -> str:
    return s[:6] + "…" + s[-3:] if len(s) > 12 else s[:3] + "…"


def shown(f: Path) -> str:
    return str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f)


def iter_files(paths):
    for p in paths:
        p = Path(p) if Path(p).is_absolute() else (Path.cwd() / p if (Path.cwd() / p).exists() else ROOT / p)
        if not p.exists():
            raise SystemExit(f"secret_scan: path does not exist: {p}")      # never report 0 for a missing path
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and not (SKIP_DIRS & set(f.relative_to(p).parts)):
                    yield f


def main(argv: list[str]) -> int:
    pats = {k: re.compile(v) for k, v in PATTERNS.items()}
    literals = {k: os.environ[k] for k in ENV_SECRETS if os.environ.get(k) and len(os.environ[k]) >= 8}
    literals.update(aws_identity_literals())
    try:                                    # HF token from the local login, AWS CLI keys, extra literals (runtime only)
        from huggingface_hub import get_token
        if get_token():
            literals["HF:token"] = get_token()
    except Exception:
        pass
    import subprocess
    for key in ("aws_access_key_id", "aws_secret_access_key"):
        try:
            v = subprocess.run(["aws", "configure", "get", key], capture_output=True, text=True, timeout=10).stdout.strip()
            if len(v) >= 8:
                literals[f"AWS:{key}"] = v
        except Exception:
            pass
    for i, v in enumerate(filter(None, os.environ.get("EXTRA_SCAN_LITERALS", "").split(","))):
        literals[f"extra:{i}{'(email)' if '@' in v else ''}"] = v.strip()
    if os.environ.get("SCAN_ALLOW_NAME"):
        allow_name = True
    else:
        allow_name = False
    # personal identifiers from git config, read at scan time
    for key in ("user.name", "user.email"):
        v = subprocess.run(["git", "config", key], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        if len(v) >= 4 and not (allow_name and key == "user.name"):
            literals[f"git:{key}"] = v
    hits = []
    for f in iter_files(argv or DEFAULT):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for name, rx in pats.items():
                for m in rx.finditer(line):
                    if name == "email" and m.group(0).lower() in EMAIL_ALLOW:
                        continue
                    hits.append((shown(f), i, name, redact(m.group(0))))
            for name, val in literals.items():
                if val in line:
                    hits.append((shown(f), i, f"LITERAL:{name}", redact(val)))
    for h in hits:
        print(f"{h[0]}:{h[1]}  [{h[2]}]  {h[3]}")
    print(f"\n{len(hits)} finding(s); env values checked: {sorted(literals) or 'none set'}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
