"""Local metering proxy between the authors' (unchanged) harness and a real LLM endpoint.

The harness POSTs OpenAI-style requests to  {OPENAI_BASE_URL}/v1/chat/completions.
We point OPENAI_BASE_URL at this proxy and give the harness a dummy key. The proxy:

  * forwards to the real upstream (OpenAI, any OpenAI-compatible endpoint such as
    Bedrock's /openai/v1 or a Modal vLLM server, or Bedrock's Converse API);
  * maps a harness-side model alias to the upstream model id (lets us choose which
    client code path the harness takes, see api/llm_clients/openai.py:177);
  * retries upstream 429/5xx with backoff (the harness only retries timeouts, so a
    429 would otherwise be scored as a failed task);
  * records tokens and $ for every call (no prompt or response text, no keys) to a
    JSONL ledger, and flags prompts close to a long-context pricing threshold;
  * enforces a hard spend cap: once spent + in-flight reservations would exceed the
    cap it stops forwarding, holds new requests, and sets `halted`, so the driver can
    terminate the harness cleanly. Held requests are never answered with an error, so
    nothing is scored as a failure because of the cap.

The real API key is read from the environment of this process only, never written anywhere.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests


@dataclass
class Pricing:
    in_per_m: float
    out_per_m: float
    long_ctx_threshold: int | None = None   # prompt tokens above this are billed at the multipliers
    long_in_mult: float = 1.0
    long_out_mult: float = 1.0
    cached_in_per_m: float | None = None

    def cost(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
        im, om = 1.0, 1.0
        if self.long_ctx_threshold and prompt_tokens > self.long_ctx_threshold:
            im, om = self.long_in_mult, self.long_out_mult
        # Cached-input discounts are ignored unless configured: we over-estimate rather than under.
        uncached = prompt_tokens
        c = 0.0
        if self.cached_in_per_m is not None and cached_tokens:
            uncached = prompt_tokens - cached_tokens
            c += cached_tokens * self.cached_in_per_m * im / 1e6
        return c + uncached * self.in_per_m * im / 1e6 + completion_tokens * self.out_per_m * om / 1e6


@dataclass
class Upstream:
    kind: str                     # "openai_compat" | "bedrock_converse"
    base_url: str                 # e.g. https://api.openai.com  (proxy appends /v1/chat/completions)
    key_env: str | None           # env var holding the real key (never logged)
    model_map: dict[str, str]     # harness alias -> upstream model id
    region: str | None = None     # bedrock_converse only
    extra_body: dict = field(default_factory=dict)


class Meter:
    def __init__(self, cap_usd: float, pricing: Pricing, ledger: Path, track: str, run: str,
                 warn_prompt_tokens: int | None = None, default_max_out: int = 16384):
        self.cap = cap_usd
        self.pricing = pricing
        self.ledger = ledger
        self.track, self.run = track, run
        self.warn_prompt_tokens = warn_prompt_tokens
        self.default_max_out = default_max_out
        self.lock = threading.Lock()
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.errors = 0
        self.near_long_ctx = 0
        self.halted = threading.Event()
        ledger.parent.mkdir(parents=True, exist_ok=True)

    def reserve(self, est_prompt_tokens: int, max_out: int | None) -> float | None:
        r = self.pricing.cost(est_prompt_tokens, max_out or self.default_max_out)
        with self.lock:
            if self.halted.is_set() or self.spent + self.reserved + r > self.cap:
                self.halted.set()
                return None
            self.reserved += r
            return r

    def settle(self, reservation: float, rec: dict) -> None:
        with self.lock:
            self.reserved -= reservation
            self.spent += rec.get("usd", 0.0)
            self.calls += 1
            self.prompt_tokens += rec.get("prompt_tokens", 0)
            self.completion_tokens += rec.get("completion_tokens", 0)
            self.errors += 0 if rec.get("status") == 200 else 1
            self.near_long_ctx += int(bool(rec.get("near_long_ctx")))
            rec["cum_usd"] = round(self.spent, 6)
            with open(self.ledger, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def summary(self) -> dict:
        with self.lock:
            return {"track": self.track, "run": self.run, "calls": self.calls,
                    "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                    "usd": round(self.spent, 4), "cap_usd": self.cap, "halted_at_cap": self.halted.is_set(),
                    "upstream_errors": self.errors, "calls_near_long_ctx": self.near_long_ctx}


def _to_converse(body: dict) -> dict:
    msgs = []
    for m in body.get("messages", []):
        c = m.get("content")
        text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c)
        msgs.append({"role": m.get("role", "user"), "content": [{"text": text}]})
    cfg = {}
    mt = body.get("max_tokens") or body.get("max_completion_tokens")
    if mt:
        cfg["maxTokens"] = int(mt)
    if "temperature" in body:
        cfg["temperature"] = body["temperature"]
    return {"messages": msgs, "inferenceConfig": cfg}


def _from_converse(data: dict, model: str) -> dict:
    blocks = data.get("output", {}).get("message", {}).get("content", [])
    text = "".join(b.get("text", "") for b in blocks if "text" in b)
    u = data.get("usage", {})
    return {"object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": data.get("stopReason")}],
            "usage": {"prompt_tokens": u.get("inputTokens", 0), "completion_tokens": u.get("outputTokens", 0),
                      "total_tokens": u.get("totalTokens", 0)}}


class MeterProxy:
    def __init__(self, upstream: Upstream, meter: Meter, host: str = "127.0.0.1", port: int = 0,
                 max_upstream_retries: int = 6, timeout_s: int = 900):
        self.up, self.meter = upstream, meter
        self.max_retries, self.timeout = max_upstream_retries, timeout_s
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):        # keep stdout clean; the ledger is the record
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                status, payload = proxy.handle(body)
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://{host}:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()

    def _key(self) -> str:
        if not self.up.key_env:
            return "EMPTY"
        k = os.environ.get(self.up.key_env)
        if not k:
            raise SystemExit(f"environment variable {self.up.key_env} is not set")
        return k

    def handle(self, body: dict) -> tuple[int, dict]:
        alias = body.get("model", "")
        model = self.up.model_map.get(alias, alias)
        prompt_chars = sum(len(m["content"]) if isinstance(m.get("content"), str)
                           else sum(len(p.get("text", "")) for p in m.get("content", []))
                           for m in body.get("messages", []))
        est_prompt = prompt_chars // 3 + 1          # conservative chars->tokens
        max_out = body.get("max_tokens") or body.get("max_completion_tokens")
        res = self.meter.reserve(est_prompt, max_out)
        if res is None:
            # Cap reached: hold the request until the driver kills the harness. Never return an error.
            while True:
                time.sleep(3600)

        body = dict(body, model=model, **self.up.extra_body)
        t0 = time.time()
        status, data, attempts, err = 0, {}, 0, None
        for attempts in range(1, self.max_retries + 1):
            try:
                if self.up.kind == "bedrock_converse":
                    url = f"{self.up.base_url}/model/{model}/converse"
                    r = requests.post(url, json=_to_converse(body), timeout=self.timeout,
                                      headers={"Authorization": f"Bearer {self._key()}"})
                else:
                    r = requests.post(f"{self.up.base_url}/v1/chat/completions", json=body, timeout=self.timeout,
                                      headers={"Authorization": f"Bearer {self._key()}"})
                status = r.status_code
                if status == 200:
                    data = r.json()
                    if self.up.kind == "bedrock_converse":
                        data = _from_converse(data, model)
                    break
                err = r.text[:300]
                if status not in (408, 409, 429, 500, 502, 503, 504, 529):
                    break
            except requests.RequestException as e:
                status, err = 599, type(e).__name__
            time.sleep(min(60, 2 ** attempts))

        u = data.get("usage", {}) if status == 200 else {}
        pt, ct = int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0)
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        usd = self.meter.pricing.cost(pt, ct, cached)
        thr = self.meter.pricing.long_ctx_threshold
        rec = {"t": round(t0, 3), "track": self.meter.track, "run": self.meter.run, "model": model,
               "status": status, "attempts": attempts, "latency_s": round(time.time() - t0, 2),
               "prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached, "usd": round(usd, 6),
               "near_long_ctx": bool(self.meter.warn_prompt_tokens and pt >= self.meter.warn_prompt_tokens),
               "over_long_ctx": bool(thr and pt > thr)}
        if status != 200:
            rec["error"] = err
        self.meter.settle(res, rec)
        if rec["near_long_ctx"]:
            print(f"[meter] WARNING prompt of {pt} tokens is near the long-context threshold {thr}", flush=True)
        if status == 200:
            return 200, data
        return status or 502, {"error": {"message": f"upstream error {status}: {err}"}}
