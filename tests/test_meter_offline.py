"""Offline test of the metering proxy (no network, no credentials, $0).

A mock OpenAI-compatible upstream returns a fixed usage block; the first request gets a 429.
Checks: cost accounting, 429 retry, hard-cap halt, and that the authors' harness runs one
zero-shot task end to end through the proxy (the mock's answer is wrong, so it must fail grading).
Run:  .venv/bin/python tests/test_meter_offline.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402

import harness  # noqa: E402
from aggregate import read_eval_dir  # noqa: E402
from meter_proxy import Meter, MeterProxy, Pricing, Upstream  # noqa: E402

ANSWER = "```python\ndef solve(grid):\n    return grid\n```"
state = {"n": 0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        state["n"] += 1
        if state["n"] == 1:
            self.send_response(429); self.end_headers(); self.wfile.write(b'{"error":"slow down"}'); return
        body = json.dumps({"choices": [{"message": {"content": ANSWER}}],
                           "usage": {"prompt_tokens": 100_000, "completion_tokens": 10_000, "total_tokens": 110_000}})
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body.encode())


def main():
    mock = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=mock.serve_forever, daemon=True).start()
    up = Upstream(kind="openai_compat", base_url=f"http://127.0.0.1:{mock.server_address[1]}",
                  key_env=None, model_map={"open-instruct": "mock-model"})
    pricing = Pricing(2.5, 15.0, long_ctx_threshold=272_000, long_in_mult=2, long_out_mult=1.5)
    tmp = Path(tempfile.mkdtemp())

    # 1) accounting + 429 retry: one call = 100k*2.5/1M + 10k*15/1M = $0.40
    m = Meter(cap_usd=10, pricing=pricing, ledger=tmp / "a.jsonl", track="test", run="a")
    p = MeterProxy(up, m, max_upstream_retries=3).start()
    r = requests.post(p.url + "/v1/chat/completions", json={"model": "open-instruct", "max_tokens": 100,
                      "messages": [{"role": "user", "content": "hi"}]}, timeout=30)
    assert r.status_code == 200, r.text
    rec = json.loads((tmp / "a.jsonl").read_text().splitlines()[0])
    assert rec["attempts"] == 2 and abs(rec["usd"] - 0.40) < 1e-9 and rec["model"] == "mock-model", rec
    print("ok  accounting + 429 retry:", {k: rec[k] for k in ("attempts", "usd", "model")})

    # 2) cap: reservation for a call that could exceed the cap -> halted, request held (no error returned)
    m2 = Meter(cap_usd=0.30, pricing=pricing, ledger=tmp / "b.jsonl", track="test", run="b")
    p2 = MeterProxy(up, m2).start()
    try:
        requests.post(p2.url + "/v1/chat/completions", json={"model": "open-instruct", "max_tokens": 50_000,
                      "messages": [{"role": "user", "content": "x"}]}, timeout=3)
        raise AssertionError("request should have been held")
    except requests.Timeout:
        pass
    assert m2.halted.is_set() and m2.spent == 0.0
    print("ok  hard cap: halted before forwarding, request held, $0 spent")

    # 3) harness end to end through the proxy, one zero-shot task, plain client path
    harness.unpack_inputs()
    pool = harness.subset_pool(["201"], tmp / "pool.json")
    out = tmp / "eval_zero_shot"
    st = harness.run_metered(harness.eval_cmd("open-instruct", pool, "zero_shot", out, 1, False), p, tmp / "h.log")
    res = read_eval_dir(out)
    assert res == {"201": [False]}, (st, res, (tmp / "h.log").read_text()[-2000:])
    print("ok  harness zero_shot through proxy:", st, res, "| calls metered:", m.summary()["calls"])
    log = (tmp / "h.log").read_text()
    assert "local-meter-proxy" not in log
    print("PASS")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
