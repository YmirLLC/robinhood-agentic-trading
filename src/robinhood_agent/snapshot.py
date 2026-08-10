from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .account import AccountSelectionError, parse_accounts, select_agentic_account
from .config import Settings
from .market import batches, history_start_time, normalize_symbols
from .mcp_client import RobinhoodMCPClient, _jsonable
from .models import RobinhoodSnapshot, SnapshotContext, ToolDescriptor, ToolObservation
from .permissions import READ_ONLY_ALLOWLIST
from .redaction import redact_for_persistence


ACCOUNT_SCOPED_SNAPSHOT_TOOLS = (
    "get_portfolio",
    "get_equity_positions",
    "get_equity_orders",
)

GLOBAL_SNAPSHOT_TOOLS = (
    "get_watchlists",
    "get_scans",
)


def _required_args(tool: ToolDescriptor) -> list[str]:
    required = tool.input_schema.get("required", [])
    return list(required) if isinstance(required, list) else []


async def _observe(
    *,
    client: Any,
    descriptor_by_name: dict[str, ToolDescriptor],
    observations: dict[str, ToolObservation],
    observation_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> ToolObservation:
    if tool_name not in READ_ONLY_ALLOWLIST:
        raise RuntimeError(f"Unsafe snapshot configuration: {tool_name}")

    args = arguments or {}
    descriptor = descriptor_by_name.get(tool_name)
    if descriptor is None:
        observation = ToolObservation(tool_name=tool_name, status="unavailable", request_args=args)
        observations[observation_id] = observation
        return observation

    missing = [name for name in _required_args(descriptor) if name not in args]
    if missing:
        observation = ToolObservation(
            tool_name=tool_name,
            status="skipped_required_args",
            request_args=args,
            error=f"Runtime tool schema requires arguments: {missing}",
        )
        observations[observation_id] = observation
        return observation

    try:
        result = await client.call_tool(tool_name, args)
        observation = ToolObservation(
            tool_name=tool_name,
            status="ok",
            request_args=args,
            response=_jsonable(result),
        )
    except Exception as exc:  # fail-soft per observation; preserve partial snapshot
        observation = ToolObservation(
            tool_name=tool_name,
            status="error",
            request_args=args,
            error=f"{type(exc).__name__}: {exc}",
        )

    observations[observation_id] = observation
    return observation


async def capture_snapshot(
    settings: Settings,
    *,
    symbols: list[str] | str | None = None,
    benchmark_symbols: list[str] | str | None = None,
    history_days: int = 120,
) -> tuple[RobinhoodSnapshot, Path]:
    """Capture account-scoped state plus optional explicit-symbol market data."""
    requested_symbols = normalize_symbols(symbols)
    benchmark_symbols_list = normalize_symbols(benchmark_symbols) if requested_symbols else []
    market_symbols = list(dict.fromkeys(requested_symbols + benchmark_symbols_list))
    capture_started_at = datetime.now(timezone.utc)
    client_wrapper = RobinhoodMCPClient(settings)

    async with client_wrapper.session() as client:
        tools_result = await client.list_tools()
        catalog: list[ToolDescriptor] = []
        for tool in tools_result.tools:
            raw = _jsonable(tool)
            schema = raw.get("inputSchema") or raw.get("input_schema") or {}
            catalog.append(
                ToolDescriptor(
                    name=raw["name"],
                    description=raw.get("description"),
                    input_schema=schema,
                )
            )

        descriptor_by_name = {tool.name: tool for tool in catalog}
        observations: dict[str, ToolObservation] = {}

        accounts_obs = await _observe(
            client=client,
            descriptor_by_name=descriptor_by_name,
            observations=observations,
            observation_id="get_accounts",
            tool_name="get_accounts",
        )

        selected_account = None
        if accounts_obs.status == "ok":
            accounts = parse_accounts(accounts_obs.response)
            try:
                selected_account = select_agentic_account(accounts, settings.account_number)
            except AccountSelectionError as exc:
                observations["account_selection"] = ToolObservation(
                    tool_name="internal:account_selection",
                    status="error",
                    error=str(exc),
                )
        else:
            observations["account_selection"] = ToolObservation(
                tool_name="internal:account_selection",
                status="error",
                error="Cannot select an Agentic account because get_accounts did not succeed.",
            )

        if selected_account is not None:
            account_args = {"account_number": selected_account.account_number}
            for tool_name in ACCOUNT_SCOPED_SNAPSHOT_TOOLS:
                await _observe(
                    client=client,
                    descriptor_by_name=descriptor_by_name,
                    observations=observations,
                    observation_id=tool_name,
                    tool_name=tool_name,
                    arguments=account_args,
                )

        for tool_name in GLOBAL_SNAPSHOT_TOOLS:
            await _observe(
                client=client,
                descriptor_by_name=descriptor_by_name,
                observations=observations,
                observation_id=tool_name,
                tool_name=tool_name,
            )

        if market_symbols:
            # Quote endpoint supports larger batches, but <=20 preserves official-close data.
            for idx, batch in enumerate(batches(market_symbols, 20), start=1):
                await _observe(
                    client=client,
                    descriptor_by_name=descriptor_by_name,
                    observations=observations,
                    observation_id=f"get_equity_quotes:{idx}",
                    tool_name="get_equity_quotes",
                    arguments={"symbols": batch},
                )

            # Fundamentals and historicals are capped at 10 symbols per call by live schema.
            for idx, batch in enumerate(batches(market_symbols, 10), start=1):
                await _observe(
                    client=client,
                    descriptor_by_name=descriptor_by_name,
                    observations=observations,
                    observation_id=f"get_equity_fundamentals:{idx}",
                    tool_name="get_equity_fundamentals",
                    arguments={"symbols": batch, "bounds": "regular"},
                )
                await _observe(
                    client=client,
                    descriptor_by_name=descriptor_by_name,
                    observations=observations,
                    observation_id=f"get_equity_historicals:{idx}",
                    tool_name="get_equity_historicals",
                    arguments={
                        "symbols": batch,
                        "start_time": history_start_time(history_days, capture_started_at),
                        "end_time": capture_started_at.isoformat().replace("+00:00", "Z"),
                        "interval": "day",
                        "bounds": "regular",
                        "adjustment_type": "split",
                    },
                )
                if selected_account is not None:
                    await _observe(
                        client=client,
                        descriptor_by_name=descriptor_by_name,
                        observations=observations,
                        observation_id=f"get_equity_tradability:{idx}",
                        tool_name="get_equity_tradability",
                        arguments={
                            "account_number": selected_account.account_number,
                            "symbols": batch,
                        },
                    )

            for idx, batch in enumerate(batches(market_symbols, 20), start=1):
                await _observe(
                    client=client,
                    descriptor_by_name=descriptor_by_name,
                    observations=observations,
                    observation_id=f"get_financials:{idx}",
                    tool_name="get_financials",
                    arguments={"symbols": batch, "period": "quarterly", "limit": 8},
                )

            # Earnings endpoint is explicitly one ticker per call.
            for symbol in market_symbols:
                await _observe(
                    client=client,
                    descriptor_by_name=descriptor_by_name,
                    observations=observations,
                    observation_id=f"get_earnings_results:{symbol}",
                    tool_name="get_earnings_results",
                    arguments={"symbol": symbol},
                )

    captured_at = datetime.now(timezone.utc)
    snapshot = RobinhoodSnapshot(
        snapshot_id=uuid4(),
        captured_at=captured_at,
        mcp_url=settings.robinhood_mcp_url,
        context=SnapshotContext(
            selected_account=selected_account,
            requested_symbols=requested_symbols,
            benchmark_symbols=benchmark_symbols_list,
            history_days=history_days if market_symbols else None,
        ),
        tool_catalog=catalog,
        observations=observations,
    )

    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
    stamp = captured_at.strftime("%Y%m%dT%H%M%S.%fZ")
    path = settings.snapshot_dir / f"{stamp}_{snapshot.snapshot_id}.json"

    # The in-memory snapshot may hold full account identifiers because MCP requires
    # them for account-scoped calls. Persistent research artifacts do not need them.
    persistent = redact_for_persistence(snapshot.model_dump(mode="json"))
    path.write_text(json.dumps(persistent, indent=2, sort_keys=True), encoding="utf-8")
    return snapshot, path
