from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import UUID

from .models import AccountDataArtifact, PortfolioState, PositionState

_PORTFOLIO_TOTAL_KEYS = ("portfolio_value", "total_value", "market_value")
_EQUITY_VALUE_KEYS = ("equity_value", "equity")
_CASH_KEYS = ("cash", "cash_value")
_BUYING_POWER_KEYS = ("buying_power", "available_buying_power")
_AVG_COST_KEYS = ("average_cost", "average_buy_price", "average_price")


def _first(mapping: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _structured_data(response: Any) -> Any:
    if not isinstance(response, dict):
        return None
    structured = response.get("structuredContent") or response.get("structured_content")
    if isinstance(structured, dict) and "data" in structured:
        return structured["data"]
    content = response.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                continue
            try:
                parsed = json.loads(item["text"])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and "data" in parsed:
                return parsed["data"]
    return None


def _observation_data(snapshot: dict[str, Any], tool_name: str) -> Any:
    observations = snapshot.get("observations", {})
    if not isinstance(observations, dict):
        return None
    for observation in observations.values():
        if not isinstance(observation, dict):
            continue
        if observation.get("tool_name") == tool_name and observation.get("status") == "ok":
            return _structured_data(observation.get("response"))
    return None


def _find_portfolio_dict(node: Any) -> dict[str, Any] | None:
    if isinstance(node, dict):
        keys = set(node)
        known = set(_PORTFOLIO_TOTAL_KEYS + _EQUITY_VALUE_KEYS + _CASH_KEYS + _BUYING_POWER_KEYS)
        if keys & known:
            return node
        for child in node.values():
            found = _find_portfolio_dict(child)
            if found is not None:
                return found
    elif isinstance(node, list):
        for child in node:
            found = _find_portfolio_dict(child)
            if found is not None:
                return found
    return None


def _collect_positions(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        symbol = node.get("symbol") or node.get("ticker")
        quantity = node.get("quantity")
        if symbol is not None and quantity is not None:
            found.append(node)
        else:
            for child in node.values():
                found.extend(_collect_positions(child))
    elif isinstance(node, list):
        for child in node:
            found.extend(_collect_positions(child))
    return found


def normalize_account_data(snapshot: dict[str, Any]) -> AccountDataArtifact:
    snapshot_id = snapshot.get("snapshot_id")
    if not snapshot_id:
        raise ValueError("Snapshot is missing snapshot_id.")
    diagnostics: list[str] = []

    portfolio_data = _observation_data(snapshot, "get_portfolio")
    portfolio = None
    if portfolio_data is not None:
        raw = _find_portfolio_dict(portfolio_data)
        if raw is not None:
            portfolio = PortfolioState(
                total_value=_to_float(_first(raw, _PORTFOLIO_TOTAL_KEYS)),
                equity_value=_to_float(_first(raw, _EQUITY_VALUE_KEYS)),
                cash=_to_float(_first(raw, _CASH_KEYS)),
                buying_power=_to_float(_first(raw, _BUYING_POWER_KEYS)),
                raw_data=raw,
            )
        else:
            diagnostics.append("get_portfolio succeeded but no recognized metric keys were found.")
    else:
        diagnostics.append("No successful get_portfolio observation.")

    position_data = _observation_data(snapshot, "get_equity_positions")
    positions: list[PositionState] = []
    if position_data is not None:
        for raw in _collect_positions(position_data):
            symbol = str(raw.get("symbol") or raw.get("ticker") or "").strip().upper()
            quantity = _to_float(raw.get("quantity"))
            if not symbol or quantity is None:
                continue
            positions.append(
                PositionState(
                    symbol=symbol,
                    quantity=quantity,
                    average_cost=_to_float(_first(raw, _AVG_COST_KEYS)),
                    raw_data=raw,
                )
            )
        positions.sort(key=lambda position: position.symbol)
        if not positions:
            diagnostics.append(
                "get_equity_positions succeeded but no symbol+quantity rows were recognized; "
                "an empty account is also possible."
            )
    else:
        diagnostics.append("No successful get_equity_positions observation.")

    return AccountDataArtifact(
        source_snapshot_id=UUID(str(snapshot_id)),
        generated_at=datetime.now(timezone.utc),
        portfolio=portfolio,
        positions=positions,
        diagnostics=diagnostics,
    )
