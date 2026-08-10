# Robinhood Agentic Trading

Research-grade, **read-first** infrastructure for Robinhood Agentic Trading through the official Trading MCP endpoint.

The project is intentionally staged: data provenance and deterministic safety boundaries come before agent reasoning, and agent reasoning comes before execution.

## Current milestone — v0.2 account-scoped data plane

v0.2 can:

- authenticate to Robinhood Trading MCP with OAuth/PKCE;
- introspect the live MCP tool catalog at runtime;
- keep all mutation/order tools outside the local read-only allowlist;
- resolve the single active `agentic_allowed=true` account, or require an explicit configured account if there is more than one;
- capture `get_portfolio`, `get_equity_positions`, and `get_equity_orders` with the resolved account number;
- optionally enrich up to 20 explicit equity symbols with quotes, daily split-adjusted OHLCV, fundamentals, quarterly financials, earnings, and account-specific tradability;
- persist immutable JSON snapshots with brokerage account identifiers redacted;
- avoid Robinhood's noisy HTTP 400 on the optional MCP remote session-termination request.

**Execution is still disabled.** `review_*`, `place_*`, `cancel_*`, watchlist mutations, scanner mutations, and option exercise are not callable through the v0.2 read-only wrapper.

## Setup

```bash
uv sync --extra dev
uv run trading-agent doctor
```

Inspect the live MCP capabilities:

```bash
uv run trading-agent tools
```

List accounts safely (terminal output masks account numbers):

```bash
uv run trading-agent accounts
```

If exactly one active account is available to this agent (`agentic_allowed=true`), it is selected automatically. If more than one is available, set the account explicitly **only in your local environment**:

```bash
export TRADING_AGENT_ACCOUNT_NUMBER='<full-local-account-number>'
```

Never commit the value.

## Capture account state

```bash
uv run trading-agent snapshot
```

Expected account-scoped calls:

```text
get_accounts
  -> choose exactly one active agentic_allowed account
     -> get_portfolio(account_number=...)
     -> get_equity_positions(account_number=...)
     -> get_equity_orders(account_number=...)
get_watchlists
get_scans
```

The full account number is used only in memory for MCP calls. Before the JSON artifact is written, `account_number`, `rhs_account_number`, and `rhc_account_number` fields are recursively masked.

## Capture a small market-data slice

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL \
  --history-days 180
```

For explicit symbols, v0.2 additionally captures:

```text
get_equity_quotes
get_equity_fundamentals
get_equity_historicals
get_financials
get_earnings_results
get_equity_tradability
```

Calls are batched to respect the live MCP schema limits observed for each endpoint. OHLCV defaults to daily, regular-hours, split-adjusted bars. This is the raw research data plane; feature computation will be local and deterministic in the next milestone.

## Why not use Robinhood's technical-indicator tool yet?

The system should be able to reproduce every feature from the frozen OHLCV snapshot. v0.2 therefore stores raw bars and will compute momentum, volatility, moving averages, RSI, etc. locally in the next commit. Robinhood's indicator endpoint remains read-allowed for validation and future cross-checks, but it is not the source of truth for quant features.

## Safety invariants

1. No order mutation tool is in `READ_ONLY_ALLOWLIST`.
2. An explicitly configured account must be `agentic_allowed=true` and active.
3. Multiple eligible Agentic accounts cause a hard selection error unless configured explicitly.
4. Snapshot failures are fail-soft per read observation; execution does not exist.
5. Persistent snapshots redact brokerage account identifiers.
6. OAuth credentials are stored outside the repository.
7. `data/snapshots/*.json` is gitignored.

## Repository layout

```text
src/robinhood_agent/
├── account.py       # account parsing + deterministic Agentic account selection
├── cli.py
├── config.py
├── market.py        # symbol normalization/batching/time-window helpers
├── mcp_client.py
├── models.py
├── oauth_store.py
├── permissions.py
├── redaction.py     # persistence boundary for broker identifiers
└── snapshot.py      # one-session account + market-data capture
```

## Next milestone

The next commit should consume a **real v0.2 enriched snapshot** and add normalized, deterministic feature computation:

```text
raw OHLCV
  -> return_5d / return_20d / return_60d
  -> realized_vol_20d
  -> SMA20 / SMA50
  -> RSI14
  -> volume_zscore

fundamentals + financials + earnings
  -> point-in-time fundamental feature table

all features
  -> MarketSnapshot / EquityFeatures
  -> deterministic momentum baseline
```

No LLM is required for that milestone. We first establish a trustworthy quant baseline against which later agents can be ablated.
