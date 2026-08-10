# Robinhood Agentic Trading

Research-grade, **read-first / shadow-first** infrastructure for Robinhood Agentic Trading through Robinhood's official Trading MCP endpoint.

The project is intentionally staged:

```text
frozen broker/market data
  -> deterministic features
     -> deterministic Q momentum baseline
        -> blinded Fundamental LLM evidence
           -> deterministic QF re-ranking
              -> SAME local shadow fills + NAV ledger
                 -> forward Q vs QF evaluation
                    -> later: critic / memory
                       -> much later: constrained live execution
```

## Current milestone — v0.5 first blinded LLM research agent

v0.5 preserves every v0.4 safety boundary and adds the first agentic experiment:

```text
Q   = deterministic cross-sectional momentum
QF  = Q candidate set + blinded fundamental LLM + deterministic re-ranker
```

The LLM **does not receive a broker tool, web tool, Robinhood MCP tool, ticker, company name, company profile, or final portfolio-sizing authority**. It consumes only a sanitized point-in-time subset of the frozen `get_equity_fundamentals`, `get_financials`, and `get_earnings_results` observations.

There is still **no Robinhood execution path**. All mutation tools remain outside `READ_ONLY_ALLOWLIST`; both Q and QF proposals are marked `execution_intent="research_only"` and feed only the local v0.4 shadow broker.

## Setup

Install the normal research stack plus the isolated LLM extra:

```bash
uv sync --extra dev --extra llm
```

Set the API key in your shell (do not commit it):

```bash
export OPENAI_API_KEY='...'
```

Optional model configuration:

```bash
export TRADING_AGENT_LLM_PROVIDER=openai
export TRADING_AGENT_LLM_MODEL=gpt-5.6-terra
export TRADING_AGENT_LLM_REASONING=low
```

Then:

```bash
uv run trading-agent doctor
```

Expected safety line:

```text
Execution    : DISABLED (v0.5 research + shadow only)
```

## 1. Capture one frozen forward snapshot

Keep the strategy universe and benchmark separate:

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,JPM,XOM,COST \
  --benchmark SPY \
  --history-days 180
```

The snapshot contains the read-only account state and point-in-time market/fundamental data used by **both** experimental arms. Persisted brokerage identifiers remain redacted.

```bash
LATEST=$(ls -t data/snapshots/*.json | head -1)
```

## 2. Q control arm

The deterministic score remains:

```text
Q = 0.50 * z(return_20d)
  + 0.30 * z(return_60d)
  - 0.20 * z(realized_vol_20d)
```

Run one Q shadow observation:

```bash
uv run trading-agent shadow-cycle "$LATEST" \
  --name momentum_v1 \
  --top-k 5 \
  --gross-exposure 0.25 \
  --max-position-weight 0.05
```

This uses the v0.4 frozen-price, spread, slippage, fee, idempotency, point-in-time, single-writer, and SPY benchmark machinery unchanged.

## 3. Fundamental Agent — blinded evidence only

Run the LLM once for the top quant candidates:

```bash
uv run trading-agent fundamental-agent "$LATEST" \
  --candidate-k 10
```

The command prints the immutable artifact path, for example:

```text
data/agents/fundamental/
<snapshot_id>.openai.gpt-5-6-terra.low.fundamental_blinded_v1.json
```

The command **refuses to query the same stochastic model again** when that artifact already exists. `--force` exists for intentional reruns, but a clean forward experiment should normally preserve the first response.

### Exact model-input boundary

For each candidate, the program first associates Robinhood data conservatively by explicit ticker field/key. It never assigns an unlabeled row by array position.

Then it strips identifiers and free text before the API call:

```text
removed:
  ticker / symbol
  company name
  company profile / description
  sector / industry
  URL / logo / address
  CIK / CUSIP / ISIN / FIGI / LEI / SEDOL / RIC
  instrument IDs

also removed from get_equity_fundamentals:
  current session open/high/low/close
  last-trade price
  volume / overnight volume
  52-week high/low
```

Arbitrary strings are removed; only numeric values, dates, booleans/null, and a tiny set of earnings/report-period categorical values survive. This also removes a large prompt-injection surface from free-text upstream data.

The model sees a payload shaped like:

```json
{
  "asset_id": "ANON_ASSET",
  "evidence": {
    "get_equity_fundamentals": [...],
    "get_financials": [...],
    "get_earnings_results": [...]
  }
}
```

The real symbol is associated with the output **outside** the model call.

### Structured output contract

The LLM returns only:

```text
growth_score          [0,1]
profitability_score   [0,1]
valuation_score       [0,1]
earnings_score        [0,1]
trend_score           [0,1]
confidence            [0,1]
data_sufficiency      low / medium / high
positive_evidence
negative_evidence
missing_evidence
summary
```

It does **not** return BUY/SELL/HOLD, target price, expected return, position size, or a final overall portfolio score.

v0.5 uses the OpenAI Responses API with Pydantic Structured Outputs, `store=False`, no tools, and the developer prompt hash is persisted alongside every artifact. The exact sanitized model input is also persisted with a SHA-256 hash for replay/audit.

If no safely attributable structured fundamental data exists for a candidate, no LLM call is made. The program assigns a deterministic neutral 0.5 vector with confidence 0 rather than asking the model to invent missing data.

## 4. Deterministic QF re-ranker

Use the artifact path printed above:

```bash
AGENT=data/agents/fundamental/<artifact>.json

uv run trading-agent qf-proposal "$LATEST" "$AGENT" \
  --top-k 5 \
  --fundamental-weight 0.30 \
  --gross-exposure 0.25 \
  --max-position-weight 0.05
```

The LLM is deliberately prevented from supplying the final fundamental scalar. Locally:

```text
five_dimension_mean = mean(
  growth,
  profitability,
  valuation,
  earnings,
  trend
)

confidence_shrunk_fundamental
  = 0.5 + (five_dimension_mean - 0.5) * confidence
```

Thus low confidence shrinks toward **neutral**, not bearish.

Across only the pre-declared top `candidate_k` Q candidates:

```text
QF = 0.70 * z(Q momentum score)
   + 0.30 * z(confidence-shrunk fundamental composite)
```

The default `0.30` fundamental weight is an experimental parameter, not a claim of optimality. Keep it fixed prospectively for the primary forward arm; alternative weights should be separate pre-declared ablations.

QF positions use the same equal-weight/top-k/gross-exposure/max-position logic as Q. This prevents the LLM arm from receiving a different position-sizing advantage.

QF proposal artifacts include:

```text
snapshot ID
feature schema
agent schema
provider / model
prompt version + prompt hash
input/output token counts
candidate_k
fundamental_weight
all Q / F / combined cross-sectional scores
final target positions
```

## 5. QF shadow cycle

Use the **previously frozen** LLM artifact; this command never calls an LLM:

```bash
uv run trading-agent qf-shadow-cycle "$LATEST" "$AGENT" \
  --name qf_v1 \
  --top-k 5 \
  --fundamental-weight 0.30 \
  --gross-exposure 0.25 \
  --max-position-weight 0.05
```

The resulting QF portfolio goes through the exact same v0.4 `ShadowStore`, price extraction, simulated bid/ask fills, slippage, fees, SPY buy-and-hold benchmark, NAV ledger, and performance evaluator as the Q arm.

This separation is intentional:

```text
LLM call
  -> immutable evidence artifact
     -> deterministic QF proposal
        -> shadow execution
```

not:

```text
LLM -> broker
```

## 6. Daily paired forward workflow

For each intended rebalance date, capture **one** snapshot and feed that same snapshot to both arms:

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,JPM,XOM,COST \
  --benchmark SPY \
  --history-days 180

LATEST=$(ls -t data/snapshots/*.json | head -1)

# Q
uv run trading-agent shadow-cycle "$LATEST" --name momentum_v1

# Frozen LLM evidence
uv run trading-agent fundamental-agent "$LATEST" --candidate-k 10
AGENT=$(ls -t data/agents/fundamental/*.json | head -1)

# QF
uv run trading-agent qf-shadow-cycle "$LATEST" "$AGENT" --name qf_v1

# Same evaluator
uv run trading-agent shadow-report --name momentum_v1
uv run trading-agent shadow-report --name qf_v1
uv run trading-agent shadow-compare --left momentum_v1 --right qf_v1
```

`shadow-compare` aligns the two ledgers by the exact `source_snapshot_id`, reports QF-minus-Q total-return/Sharpe differences when available, and computes mean paired period-return delta and QF period win rate only on common snapshots. If the ledgers are not perfectly paired, it emits a diagnostic rather than silently comparing different date sets.

For clean attribution, keep these fixed between Q and QF:

```text
snapshot
universe rule
Q feature definitions
rebalance time
final top_k
gross exposure
max position weight
benchmark
fill model
slippage / fee assumptions
```

The intended treatment difference is only the frozen fundamental-agent evidence plus its deterministic 30% re-ranking weight.

## Agent artifact economics

v0.5 records model **input and output token counts** per candidate and in the QF proposal. It deliberately does not hard-code dollar cost because API pricing can change over time. A later evaluator can apply a dated price table to the immutable token ledger.

## Research safety invariants

1. Robinhood mutation tools are not in `READ_ONLY_ALLOWLIST`.
2. The Fundamental Agent has no Robinhood/MCP/web/functions/tools.
3. Model requests use sanitized frozen data, not live tool calls.
4. Ticker/name/profile and common security identifiers are removed from model input.
5. Arbitrary upstream text is removed before the LLM boundary.
6. Missing safely attributable data produces a deterministic neutral result; no hallucination request is made.
7. The LLM does not output a final portfolio weight or direct order action.
8. Fundamental composite and QF combination are deterministic local functions.
9. Every LLM input is persisted and SHA-256 hashed; prompt version/hash, model, response ID, and tokens are recorded.
10. Responses are frozen once; same-model reruns are refused by default.
11. Q and QF share the exact same shadow execution/evaluation machinery.
12. All proposals remain `research_only`.
13. Interpolated and future-dated OHLCV bars remain excluded.
14. A snapshot ID can enter each shadow portfolio only once.
15. Shadow mutation remains single-writer under an OS file lock.

## Repository layout

```text
src/robinhood_agent/
├── account.py
├── cli.py
├── config.py
├── fundamental.py     # blinded extraction + agent run artifact
├── llm.py             # OpenAI Responses Structured Output adapter; no tools
├── market.py
├── mcp_client.py
├── models.py
├── normalization.py
├── oauth_store.py
├── performance.py
├── permissions.py
├── pricing.py
├── qf.py              # deterministic Q + F re-ranker
├── quant.py            # point-in-time features + Q control arm
├── redaction.py
├── shadow.py           # shared local simulator + ledger
└── snapshot.py
```

## Experimental roadmap after v0.5

```text
Q      deterministic momentum + shadow execution       <- v0.4
QF     + blinded fundamental LLM                       <- v0.5
QT     + technical/reasoning LLM
QTF    + combined independent evidence
QTFC   + adversarial critic
QTFCM  + statistically promoted memory
```

The next milestone should still **not** add Robinhood live execution. The most useful v0.6 work is to automate paired Q-vs-QF experiment reporting/calibration, then add a technical-reasoning arm only after enough forward observations exist to verify the first LLM layer behaves sensibly.
