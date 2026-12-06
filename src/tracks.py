"""Fresh-run tracks: which upstream, how it is priced, and which harness code path it takes.

Model ids and Bedrock prices are filled in from the account's model list and the AWS pricing
page before any paid run (CLI flags override). Nothing here holds a credential: only the
names of the environment variables the proxy reads.
"""
from __future__ import annotations

import os

from meter_proxy import Pricing, Upstream

# The harness picks its request format from the model id (api/llm_clients/openai.py:177):
# ids containing gpt-5 / o3 / os- / claude, or starting with o1, take the "reasoning" path
# (no temperature, max_completion_tokens, typed content, reasoning_effort). We pass the
# harness an alias and let the proxy map it to the real id, so the path is chosen on purpose.
OPEN_MODEL_ALIAS = "open-instruct"      # plain path: temperature + max_tokens
BAD_SUBSTRINGS = ("gpt-5", "o3", "os-", "claude")


def check_alias(alias: str, want_reasoning_path: bool) -> None:
    low = alias.lower()
    is_reasoning = alias.startswith("o1") or any(s in low for s in BAD_SUBSTRINGS)
    if is_reasoning != want_reasoning_path:
        raise SystemExit(f"model alias {alias!r} would take the {'reasoning' if is_reasoning else 'plain'} "
                         f"client path; expected the {'reasoning' if want_reasoning_path else 'plain'} path")


def gpt54(model_id: str) -> dict:
    """User's OpenAI account. Paper settings: gpt-5 client path + --reasoning-effort none."""
    check_alias(model_id, want_reasoning_path=True)
    return dict(
        ledger_track="gpt54_fresh_check",
        upstream=Upstream(kind="openai_compat", base_url="https://api.openai.com",
                          key_env="OPENAI_API_KEY", model_map={}),
        pricing=Pricing(in_per_m=2.50, out_per_m=15.00, long_ctx_threshold=272_000,
                        long_in_mult=2.0, long_out_mult=1.5, cached_in_per_m=0.25),
        warn_prompt_tokens=240_000,
        alias=model_id, reasoning_none=True,
    )


def bedrock(model_id: str, price_in: float, price_out: float, api: str = "converse",
            region: str | None = None, temperature: float | None = None) -> dict:
    """Bedrock-hosted open-weight model, Bedrock API key in AWS_BEARER_TOKEN_BEDROCK."""
    region = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    host = f"https://bedrock-runtime.{region}.amazonaws.com"
    check_alias(OPEN_MODEL_ALIAS, want_reasoning_path=False)
    extra = {} if temperature is None else {"temperature": temperature}
    up = (Upstream(kind="bedrock_converse", base_url=host, key_env="AWS_BEARER_TOKEN_BEDROCK",
                   model_map={OPEN_MODEL_ALIAS: model_id}, region=region, extra_body=extra)
          if api == "converse" else
          Upstream(kind="openai_compat", base_url=f"{host}/openai", key_env="AWS_BEARER_TOKEN_BEDROCK",
                   model_map={OPEN_MODEL_ALIAS: model_id}, region=region, extra_body=extra))
    return dict(ledger_track="bedrock", upstream=up, pricing=Pricing(price_in, price_out),
                warn_prompt_tokens=None, alias=OPEN_MODEL_ALIAS, reasoning_none=False)


def modal(model_id: str, base_url: str | None = None, temperature: float | None = None) -> dict:
    """vLLM OpenAI-compatible server on Modal. Token cost is $0 here; GPU $ is capped on the Modal side."""
    base = base_url or os.environ.get("MODAL_VLLM_URL")
    if not base:
        raise SystemExit("set MODAL_VLLM_URL (the deployed vLLM endpoint) or pass --base-url")
    extra = {} if temperature is None else {"temperature": temperature}
    return dict(ledger_track="modal",
                upstream=Upstream(kind="openai_compat", base_url=base.rstrip("/"),
                                  key_env="MODAL_VLLM_KEY" if os.environ.get("MODAL_VLLM_KEY") else None,
                                  model_map={OPEN_MODEL_ALIAS: model_id}, extra_body=extra),
                pricing=Pricing(0.0, 0.0), warn_prompt_tokens=None,
                alias=OPEN_MODEL_ALIAS, reasoning_none=False)
