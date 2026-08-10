# Robinhood Agentic Trading

Research-grade, **read-first / shadow-first** infrastructure for Robinhood Agentic Trading through Robinhood's official Trading MCP endpoint.

The project is intentionally staged:

```text
frozen broker/market data
  -> deterministic features
     -> deterministic baseline
        -> local shadow fills + NAV ledger
           -> forward evaluation
              -> later: LLM agents
                 -> much later: constrained live execution
```

## Current milestone — v0.4 shadow portfolio + evaluation ledger

v0.4 preserves every prior safety boundary and adds a local single-writer shadow broker. It can rebalance the deterministic momentum proposal against prices frozen inside each snapshot, persist fills/holdings/NAV, track SPY as a buy-and-hold benchmark, and compute basic portfolio metrics.

There is still **no Robinhood execution path**. `review_equity_order`, `place_equity_order`, and all other mutation tools remain outside the application's read allowlist.

## Setup

```bash
uv sync --extra dev
uv run trading-agent doctor
```

Expected safety line:

```text
Execution    : DISABLED (v0.4 shadow-only)
```

## 1. Capture a forward snapshot

The strategy universe and benchmark are separated so SPY is fetched for evaluation but excluded from the cross-sectional ranking.

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,JPM,XOM,COST \
  --benchmark SPY \
  --history-days 180
```

The frozen snapshot contains account-scoped read data plus quotes, fundamentals, financials, earnings, tradability, and split-adjusted daily OHLCV for the requested market-data symbols.

Persisted brokerage identifiers remain redacted.

## 2. Normalize frozen account data

```bash
uv run trading-agent account-state data/snapshots/<snapshot>.json
```

Output:

```text
data/normalized/<snapshot_id>.account.json
```

`PortfolioState` and `PositionState` are intentionally conservative: only recognized fields are typed, while the original structured payload is retained under `raw_data`. Unknown Robinhood fields are not invented or discarded.

## 3. Compute deterministic features

```bash
uv run trading-agent features data/snapshots/<snapshot>.json
```

Output:

```text
data/features/<snapshot_id>.features.json
```

Per symbol:

- `return_5d`
- `return_20d`
- `return_60d`
- annualized `realized_vol_20d`
- `sma_20`
- `sma_50`
- Wilder `rsi_14`
- `volume_zscore_20d`

### Point-in-time guards

The local parser excludes:

```text
interpolated=true bars
bar.timestamp > snapshot.captured_at
invalid / non-positive close bars
```

Every exclusion is recorded in diagnostics. This gives the research pipeline its own anti-lookahead boundary even if an upstream payload is malformed.

## 4. Deterministic control strategy

```bash
uv run trading-agent baseline data/snapshots/<snapshot>.json \
  --top-k 5 \
  --gross-exposure 0.25 \
  --max-position-weight 0.05
```

Score:

```text
score = 0.50 * z(return_20d)
      + 0.30 * z(return_60d)
      - 0.20 * z(realized_vol_20d)
```

The benchmark symbol is explicitly excluded from the strategy cross-section. The proposal also records per-symbol feature-completeness reasons such as `missing_return_60d` instead of silently dropping names.

Output:

```text
data/proposals/<snapshot_id>.momentum.json
```

The artifact is still marked:

```json
{"execution_intent": "research_only"}
```

## 5. Run one shadow cycle

```bash
uv run trading-agent shadow-cycle data/snapshots/<snapshot>.json \
  --name momentum_v1 \
  --initial-cash 100000 \
  --benchmark SPY \
  --top-k 5 \
  --gross-exposure 0.25 \
  --max-position-weight 0.05 \
  --slippage-bps 2
```

The first call creates a local portfolio; later calls append new observations.

### Frozen pricing policy

For each symbol, v0.4 uses:

```text
mark:
  bid + ask available -> midpoint
  otherwise           -> last trade
  otherwise           -> same-snapshot last historical close

simulated buy reference -> ask when available, else mark
simulated sell reference -> bid when available, else mark
fill price               -> reference +/- configured slippage
```

Any historical-close fallback is written into the ledger diagnostics and each fill stores its `price_source`.

### Shadow fill assumptions

- long-only
- fractional quantities allowed
- sells are simulated before buys
- no negative cash borrowing
- no short positions
- configurable slippage and fee bps
- minimum trade notional filter
- same snapshot cannot be processed twice
- benchmark cannot silently change after portfolio creation
- missing price for an existing holding or benchmark causes a fail-closed error

## 6. Shadow artifacts

For portfolio name `momentum_v1`:

```text
data/shadow/momentum_v1/
├── state.json
├── ledger.jsonl
├── fills.jsonl
├── report.json
└── .lock
```

`ShadowStore` uses an OS file lock (`fcntl`) so only one local writer can mutate a portfolio at a time.

### `state.json`

Current local cash, fractional positions, average cost, benchmark units, last processed snapshot, and last NAV.

### `fills.jsonl`

Append-only simulated fills containing:

```text
side / quantity
mark price
bid-or-ask reference price
fill price
price source
spread cost
slippage cost
fee
cash change
```

### `ledger.jsonl`

One row per frozen snapshot:

```text
pre-trade NAV
post-trade NAV
cash
marked holdings
gross exposure
gross traded notional
turnover
one-way turnover
spread/slippage/fees
portfolio period return
SPY price / SPY buy-and-hold NAV / SPY period return
```

The first portfolio return is measured from **pre-trade initial cash to post-trade NAV**, so initial transaction costs are not erased by defining the first post-trade value as the starting NAV.

## 7. Performance report

```bash
uv run trading-agent shadow-report --name momentum_v1
```

Current metrics:

- total return
- CAGR when the elapsed window is long enough
- annualized volatility
- Sharpe ratio (risk-free rate = 0 in v0.4)
- Sortino ratio
- maximum drawdown
- SPY total return
- excess total return vs SPY
- cumulative / average turnover
- cumulative spread cost
- cumulative slippage cost
- cumulative modeled fees

Sharpe/Sortino assume one observation per trading day and annualize by `sqrt(252)`. If multiple observations share a calendar date, the report emits a warning rather than pretending the frequency is daily.

## Daily forward workflow

Use one frozen snapshot per intended rebalance date:

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,JPM,XOM,COST \
  --benchmark SPY \
  --history-days 180

LATEST=$(ls -t data/snapshots/*.json | head -1)

uv run trading-agent shadow-cycle "$LATEST" --name momentum_v1
uv run trading-agent shadow-report --name momentum_v1
```

The key experimental requirement is not the ticker list above; it is that the **universe rule remains fixed prospectively** while forward observations accumulate.

## Research safety invariants

1. Broker mutation tools are not in `READ_ONLY_ALLOWLIST`.
2. Shadow code imports no MCP execution tool.
3. Baseline proposals are `research_only`, never order intents.
4. Persistent broker identifiers are redacted.
5. Interpolated and future-dated bars are excluded.
6. Unknown market/account fields are retained raw rather than fabricated.
7. Existing holdings and benchmark require a frozen price or the cycle fails closed.
8. A snapshot ID can enter a shadow portfolio only once.
9. Shadow portfolio mutation is single-writer under a file lock.
10. Pricing assumptions and transaction costs are persisted per fill.

## Repository layout

```text
src/robinhood_agent/
├── account.py
├── cli.py
├── config.py
├── market.py
├── mcp_client.py
├── models.py
├── normalization.py   # PortfolioState / PositionState from frozen reads
├── oauth_store.py
├── performance.py     # return/risk/benchmark metrics
├── permissions.py
├── pricing.py         # frozen quote + historical-close price book
├── quant.py           # point-in-time features + momentum control arm
├── redaction.py
├── shadow.py          # local single-writer simulator + ledger
└── snapshot.py
```

## Experimental roadmap after v0.4

The deterministic arm is now complete enough to start collecting forward observations:

```text
Q      deterministic momentum + shadow execution      <- v0.4
QF     + fundamental LLM                              <- next
QT     + technical/reasoning LLM
QTF    + combined evidence
QTFC   + adversarial critic
QTFCM  + statistically promoted memory
```

The next engineering milestone should **not** add live execution. v0.5 should add the first structured LLM research agent while consuming the exact same frozen snapshots, price model, risk assumptions, and shadow evaluator as `Q`. That makes incremental performance attributable to the agentic layer rather than a changed simulator.
