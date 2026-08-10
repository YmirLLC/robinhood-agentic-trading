# Robinhood Agentic Trading

Research-grade, **read-first** infrastructure for Robinhood Agentic Trading through Robinhood's official Trading MCP endpoint.

The project is intentionally staged: frozen data and reproducible quant baselines come before LLM reasoning, and LLM reasoning comes before execution.

## Current milestone — v0.3 deterministic quant baseline

v0.3 keeps every v0.2 read-only safety boundary and adds a local, replayable quant pipeline:

```text
Robinhood MCP
  -> immutable v0.2 snapshot
     -> local OHLCV parser
        -> deterministic features
           -> cross-sectional momentum score
              -> RESEARCH-ONLY target portfolio proposal
```

There is still **no execution path**. The baseline proposal is deliberately marked `execution_intent="research_only"` and cannot place or review orders.

## Setup

```bash
uv sync --extra dev
uv run trading-agent doctor
```

Inspect Robinhood's live MCP catalog:

```bash
uv run trading-agent tools
```

## Step 1 — capture an enriched frozen snapshot

Use at least ~90 calendar days so 60 trading-day features normally have enough observations; 180 days is a comfortable integration-test window.

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL \
  --history-days 180
```

The snapshot captures daily regular-hours, split-adjusted OHLCV together with account state and other read-only market data. Brokerage account identifiers are redacted before persistence.

## Step 2 — compute deterministic features

```bash
uv run trading-agent features \
  data/snapshots/<snapshot>.json
```

Output:

```text
data/features/<snapshot_id>.features.json
```

For each symbol v0.3 computes locally from frozen OHLCV:

- `return_5d`
- `return_20d`
- `return_60d`
- annualized `realized_vol_20d`
- `sma_20`
- `sma_50`
- Wilder `rsi_14`
- `volume_zscore_20d`

Bars marked `interpolated=true` are excluded rather than treated as new market information.

### Exact feature definitions

```text
return_N              = close_t / close_(t-N) - 1
realized_vol_20d      = stdev(log daily returns, last 20) * sqrt(252)
sma_N                 = arithmetic mean(last N closes)
rsi_14                = Wilder-smoothed RSI
volume_zscore_20d     = (latest volume - mean(previous 20 volumes)) /
                        stdev(previous 20 volumes)
```

All windows are measured in parsed trading bars, not calendar days.

## Step 3 — generate the deterministic control strategy

```bash
uv run trading-agent baseline \
  data/snapshots/<snapshot>.json \
  --top-k 5 \
  --gross-exposure 0.25 \
  --max-position-weight 0.05
```

The cross-sectional score is fixed in v0.3:

```text
score = 0.50 * z(return_20d)
      + 0.30 * z(return_60d)
      - 0.20 * z(realized_vol_20d)
```

The symbols are ranked by score with ticker as the deterministic tie-breaker. The top `K` receive equal target weights subject to `max_position_weight`. If the cap prevents reaching the requested gross exposure, the unused allocation remains cash.

Example with `top_k=5`, `gross_exposure=25%`, `max_position_weight=5%`:

```text
rank 1  5%
rank 2  5%
rank 3  5%
rank 4  5%
rank 5  5%
cash   75%
```

The output is stored at:

```text
data/proposals/<snapshot_id>.momentum.json
```

It is a **research artifact, not an order intent**.

## Why the parser is intentionally tolerant

The live v0.2 tool catalog gave us Robinhood's current input schemas, but we have not yet frozen all successful market-data output payload shapes. v0.3 therefore recognizes several conservative OHLCV container/key aliases while refusing to invent missing prices or timestamps. Unknown fields stay in the raw snapshot; invalid bars are skipped and reported in diagnostics.

Once a real enriched v0.3 snapshot is available, we can tighten the parser around the observed payload instead of guessing Robinhood internals.

## Safety invariants

1. `READ_ONLY_ALLOWLIST` still excludes all order/watchlist/scanner mutation tools.
2. No v0.3 feature or baseline function imports the MCP execution layer.
3. Baseline output has `execution_intent="research_only"`.
4. Missing or invalid OHLCV cannot be fabricated.
5. Interpolated bars are excluded.
6. A cross-sectional baseline requires at least two fully eligible symbols.
7. Account identifiers remain redacted in persisted snapshots.
8. `data/snapshots`, `data/features`, and `data/proposals` JSON artifacts are gitignored.

## Repository layout

```text
src/robinhood_agent/
├── account.py
├── cli.py
├── config.py
├── market.py
├── mcp_client.py
├── models.py
├── oauth_store.py
├── permissions.py
├── quant.py          # v0.3 parser, features, baseline, artifact IO
├── redaction.py
└── snapshot.py
```

## Research role of this baseline

This is the control arm for later Agentic Trading experiments:

```text
Q      deterministic quant baseline          <- v0.3
QF     + fundamental LLM
QT     + technical/reasoning LLM
QTF    + combined evidence
QTFC   + adversarial critic
QTFCM  + validated memory
```

All future strategies should consume the same frozen snapshot and be evaluated under the same portfolio/risk/execution assumptions. That is what lets us attribute any improvement to the agentic layer rather than data timing or broker-side differences.

## Next milestone — v0.4

After running v0.3 on a real enriched snapshot, the next commit should use the observed Robinhood output payload to add:

```text
PortfolioState / PositionState normalization
quote + fundamental + earnings normalization
universe eligibility rules
point-in-time feature completeness checks
portfolio/risk state
shadow fill + NAV accounting
benchmark/evaluation ledger
```

Only after the deterministic shadow portfolio and evaluator are reliable should an LLM agent enter the graph.
