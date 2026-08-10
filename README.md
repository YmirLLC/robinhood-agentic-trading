# Robinhood Agentic Trading — v0.1

First commit of a research-grade Agentic Trading system. This version is **read-only by construction**: it can authenticate to Robinhood's Trading MCP, inspect the live MCP tool catalog, and persist raw account/portfolio observations as immutable JSON snapshots. It contains **no order-placement path**.

## Why this is the first commit

Before agents, prompts, backtests, memory, or execution, we need a reproducible ground-truth data plane. Every later decision should be traceable to an exact Robinhood/market snapshot.

## Current commands

```bash
uv sync --extra dev
uv run trading-agent doctor
uv run trading-agent tools
uv run trading-agent snapshot
uv run pytest
```

`tools` and `snapshot` connect to the official Robinhood Trading MCP endpoint:

```text
https://agent.robinhood.com/mcp/trading
```

On first authentication, the MCP SDK performs OAuth discovery + authorization-code/PKCE. The CLI opens the authorization URL and asks you to paste the final redirected URL back into the terminal. OAuth tokens and client-registration state are stored locally (default `~/.config/robinhood-agentic-trading/oauth.json`) with user-only file permissions.

> Robinhood states that opening/authenticating an Agentic account must be done on desktop. If this custom Python MCP client exposes a Robinhood-specific OAuth requirement not represented in the public docs, run `tools`, capture the exact error, and adapt the auth layer rather than falling back to unofficial Robinhood APIs.

## Snapshot behavior

The snapshot command first calls MCP `list_tools()` and records the live schemas. It then attempts only a small read-only set:

- `get_accounts`
- `get_portfolio`
- `get_equity_positions`
- `get_equity_orders`
- `get_watchlists`
- `get_scans`

If Robinhood says a tool requires arguments, v0.1 **does not guess them**. The observation is recorded as `skipped_required_args`, including the required fields. The next commit can add schema-aware argument resolution once we have your actual live tool catalog.

Snapshots are written to:

```text
data/snapshots/<UTC timestamp>_<snapshot UUID>.json
```

Each file includes:

- snapshot UUID + UTC capture time
- MCP endpoint
- `access_mode = read_only`
- full live tool catalog + input schemas
- per-tool raw MCP responses/errors

## Safety boundary

The v0.1 allowlist excludes all documented order-changing tools, including:

- `review_equity_order`
- `place_equity_order`
- `cancel_equity_order`
- option order equivalents

Later execution code should live in a separate single-writer service behind a deterministic risk engine. Research/LLM agents should never receive direct broker-write capability.

## Next commit

After `uv run trading-agent tools` succeeds against your account, use the resulting live schemas to implement:

1. normalized `AccountState` / `PositionState`,
2. account selection (primary vs Agentic account),
3. universe builder,
4. quote/OHLCV/fundamental collectors,
5. typed `MarketSnapshot` and feature engine.
