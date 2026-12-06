# OpenAI spend reconciliation (2026-12-05)

The metering proxy originally priced every input token at $2.50/M and ignored
`usage.prompt_tokens_details.cached_tokens`. OpenAI bills cached input at $0.25/M.
Ledgers in `results/calls/gpt54_fresh_check/` were recomputed from the saved per-call token counts
(original values kept as `usd_metered_v1`); the proxy now prices cached input correctly.

| Run | Calls | Input tokens | of which cached | Output tokens | Metered v1 | Recomputed |
|---|---|---|---|---|---|---|
| canary | 336 | 408,650 | 0 (prompts < 1,024 tokens, below the caching minimum) | 21,817 | $1.3489 | $1.3489 |
| full33 | 216 | 3,451,249 | 1,446,144 (42%) | 31,534 | $9.1011 | $5.8473 |
| **Total** | | | | | **$10.45** | **$7.20** |

The OpenAI dashboard (read by the participant, after both runs) showed about $6.20 spent. The remaining
~$1.00 difference is not explained by the ledgers; the dashboard is treated as the source of truth, and
the guard keeps using the (higher) metered figure, so it errs on the side of stopping early.
