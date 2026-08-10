from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from .models import FeatureArtifact, QuoteMark

_SYMBOL_KEYS = ("symbol", "ticker")
_BID_KEYS = ("bid_price", "bid", "best_bid_price")
_ASK_KEYS = ("ask_price", "ask", "best_ask_price")
_LAST_KEYS = (
    "last_trade_price",
    "last_extended_hours_trade_price",
    "last_price",
    "price",
    "mark_price",
    "close",
    "close_price",
)
_TIME_KEYS = ("updated_at", "last_trade_price_timestamp", "timestamp", "time", "as_of")


def _first(mapping: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _to_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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


def _quote_payloads(snapshot: dict[str, Any]) -> list[Any]:
    observations = snapshot.get("observations", {})
    if not isinstance(observations, dict):
        return []
    payloads: list[Any] = []
    for observation in observations.values():
        if not isinstance(observation, dict):
            continue
        if observation.get("tool_name") != "get_equity_quotes" or observation.get("status") != "ok":
            continue
        data = _structured_data(observation.get("response"))
        if data is not None:
            payloads.append(data)
    return payloads


def _candidate_score(item: dict[str, Any]) -> int:
    score = 0
    if _to_float(_first(item, _BID_KEYS)) is not None:
        score += 4
    if _to_float(_first(item, _ASK_KEYS)) is not None:
        score += 4
    if _to_float(_first(item, _LAST_KEYS)) is not None:
        score += 2
    if _to_datetime(_first(item, _TIME_KEYS)) is not None:
        score += 1
    return score


def _collect_quote_candidates(node: Any) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def walk(value: Any, inherited_symbol: str | None = None) -> None:
        if isinstance(value, dict):
            explicit = _first(value, _SYMBOL_KEYS)
            symbol = str(explicit).strip().upper() if explicit else inherited_symbol
            if symbol and _candidate_score(value) > 0:
                found[symbol].append(value)
            for key, child in value.items():
                raw_key = str(key).strip()
                key_symbol = raw_key.upper()
                child_symbol = symbol
                if raw_key == key_symbol and key_symbol.isalpha() and 1 <= len(key_symbol) <= 6:
                    child_symbol = key_symbol
                if isinstance(child, (dict, list)):
                    walk(child, child_symbol)
        elif isinstance(value, list):
            for child in value:
                walk(child, inherited_symbol)

    walk(node)
    return found


def extract_quote_marks(
    snapshot: dict[str, Any],
    feature_artifact: FeatureArtifact | None = None,
) -> tuple[dict[str, QuoteMark], list[str]]:
    """Build a frozen point-in-time price book.

    Quote mid/last is preferred. If no parseable quote exists for a symbol but the
    same snapshot contains a parsed historical close, that close is used as an
    explicit fallback and the source is recorded.
    """
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for payload in _quote_payloads(snapshot):
        for symbol, rows in _collect_quote_candidates(payload).items():
            candidates[symbol].extend(rows)

    marks: dict[str, QuoteMark] = {}
    diagnostics: list[str] = []
    for symbol, rows in sorted(candidates.items()):
        row = max(rows, key=_candidate_score)
        bid = _to_float(_first(row, _BID_KEYS))
        ask = _to_float(_first(row, _ASK_KEYS))
        last = _to_float(_first(row, _LAST_KEYS))
        as_of = _to_datetime(_first(row, _TIME_KEYS))

        if bid is not None and ask is not None and ask >= bid:
            mark = (bid + ask) / 2.0
            source = "quote_mid"
        elif last is not None:
            mark = last
            source = "quote_last"
        elif bid is not None:
            mark = bid
            source = "quote_bid_only"
        elif ask is not None:
            mark = ask
            source = "quote_ask_only"
        else:
            continue
        marks[symbol] = QuoteMark(
            symbol=symbol,
            as_of=as_of,
            mark=mark,
            bid=bid,
            ask=ask,
            last_trade=last,
            source=source,
        )

    if feature_artifact is not None:
        for symbol, feature in feature_artifact.features.items():
            if symbol in marks:
                continue
            marks[symbol] = QuoteMark(
                symbol=symbol,
                as_of=feature.as_of,
                mark=feature.close,
                last_trade=feature.close,
                source="historical_close_fallback",
            )
            diagnostics.append(
                f"{symbol}: quote unavailable; using same-snapshot historical close fallback."
            )

    if not marks:
        diagnostics.append("No parseable quote or historical-close prices found.")
    return marks, diagnostics
