from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import UUID

from .models import (
    BaselinePosition,
    BaselineProposal,
    BaselineScore,
    EquityFeatures,
    FeatureArtifact,
    HistoricalBar,
)

_CLOSE_KEYS = ("close", "close_price", "adjusted_close", "c")
_OPEN_KEYS = ("open", "open_price", "o")
_HIGH_KEYS = ("high", "high_price", "h")
_LOW_KEYS = ("low", "low_price", "l")
_VOLUME_KEYS = ("volume", "v")
_TIME_KEYS = (
    "begins_at",
    "starts_at",
    "start_time",
    "timestamp",
    "time",
    "date",
    "session_date",
)
_SYMBOL_KEYS = ("symbol", "ticker")
_LIST_KEYS = ("historicals", "bars", "candles", "data_points", "prices", "results", "data")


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
    return result if math.isfinite(result) else None


def _to_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if numeric > 10_000_000_000:  # milliseconds
            numeric /= 1000.0
        try:
            dt = datetime.fromtimestamp(numeric, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            try:
                dt = datetime.strptime(raw, "%Y-%m-%d")
            except ValueError:
                return None
    else:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _looks_like_bar(item: Any) -> bool:
    return isinstance(item, dict) and _first(item, _CLOSE_KEYS) is not None and _first(
        item, _TIME_KEYS
    ) is not None


def _structured_data(response: Any) -> Any:
    if not isinstance(response, dict):
        return None
    structured = response.get("structuredContent") or response.get("structured_content")
    if isinstance(structured, dict) and "data" in structured:
        return structured["data"]

    # Defensive fallback for captured MCP results that only retain textual JSON.
    content = response.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if not isinstance(text, str):
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and "data" in parsed:
                return parsed["data"]
    return None


def _historical_observation_payloads(snapshot: dict[str, Any]) -> list[Any]:
    observations = snapshot.get("observations", {})
    if not isinstance(observations, dict):
        return []
    payloads: list[Any] = []
    for observation in observations.values():
        if not isinstance(observation, dict):
            continue
        if observation.get("tool_name") != "get_equity_historicals":
            continue
        if observation.get("status") != "ok":
            continue
        data = _structured_data(observation.get("response"))
        if data is not None:
            payloads.append(data)
    return payloads


def _collect_bar_dicts(
    node: Any,
    *,
    requested_symbols: set[str],
    inherited_symbol: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def walk(value: Any, symbol: str | None) -> None:
        if isinstance(value, dict):
            explicit = _first(value, _SYMBOL_KEYS)
            local_symbol = str(explicit).strip().upper() if explicit else symbol

            if _looks_like_bar(value) and local_symbol:
                found[local_symbol].append(value)
                return

            for key, child in value.items():
                child_symbol = local_symbol
                key_symbol = str(key).strip().upper()
                if key_symbol in requested_symbols:
                    child_symbol = key_symbol
                if key in _LIST_KEYS or key_symbol in requested_symbols or isinstance(child, (dict, list)):
                    walk(child, child_symbol)
            return

        if isinstance(value, list):
            if symbol and value and all(_looks_like_bar(item) for item in value if isinstance(item, dict)):
                for item in value:
                    if isinstance(item, dict) and _looks_like_bar(item):
                        found[symbol].append(item)
                return
            for child in value:
                walk(child, symbol)

    walk(node, inherited_symbol)
    return found


def parse_historical_bars(snapshot: dict[str, Any]) -> tuple[dict[str, list[HistoricalBar]], list[str]]:
    """Parse daily bars from a frozen v0.2+ snapshot without assuming one response shape."""
    context = snapshot.get("context", {}) if isinstance(snapshot.get("context"), dict) else {}
    requested = {
        str(symbol).strip().upper()
        for symbol in (
            list(context.get("requested_symbols", []))
            + list(context.get("benchmark_symbols", []))
        )
        if str(symbol).strip()
    }

    cutoff = _to_datetime(snapshot.get("captured_at"))

    raw_by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for payload in _historical_observation_payloads(snapshot):
        collected = _collect_bar_dicts(payload, requested_symbols=requested)
        for symbol, bars in collected.items():
            raw_by_symbol[symbol].extend(bars)

    parsed: dict[str, list[HistoricalBar]] = {}
    diagnostics: list[str] = []
    for symbol, raw_bars in sorted(raw_by_symbol.items()):
        by_time: dict[datetime, HistoricalBar] = {}
        dropped_interpolated = 0
        dropped_invalid = 0
        dropped_future = 0
        for raw in raw_bars:
            if raw.get("interpolated") is True:
                dropped_interpolated += 1
                continue
            timestamp = _to_datetime(_first(raw, _TIME_KEYS))
            close = _to_float(_first(raw, _CLOSE_KEYS))
            if timestamp is None or close is None or close <= 0:
                dropped_invalid += 1
                continue
            if cutoff is not None and timestamp > cutoff:
                dropped_future += 1
                continue
            bar = HistoricalBar(
                timestamp=timestamp,
                open=_to_float(_first(raw, _OPEN_KEYS)),
                high=_to_float(_first(raw, _HIGH_KEYS)),
                low=_to_float(_first(raw, _LOW_KEYS)),
                close=close,
                volume=_to_float(_first(raw, _VOLUME_KEYS)),
                interpolated=False,
            )
            by_time[timestamp] = bar
        bars = [by_time[key] for key in sorted(by_time)]
        if bars:
            parsed[symbol] = bars
        diagnostics.append(
            f"{symbol}: bars={len(bars)}, dropped_interpolated={dropped_interpolated}, "
            f"dropped_invalid={dropped_invalid}, dropped_future={dropped_future}"
        )

    missing = sorted(requested - set(parsed))
    if missing:
        diagnostics.append(f"No parseable historical bars for: {', '.join(missing)}")
    if not parsed:
        diagnostics.append(
            "No OHLCV series detected. Run an enriched snapshot with --symbols and inspect the raw "
            "get_equity_historicals payload before extending parser aliases."
        )
    return parsed, diagnostics


def _return_over(closes: list[float], periods: int) -> float | None:
    if len(closes) < periods + 1:
        return None
    base = closes[-periods - 1]
    return closes[-1] / base - 1.0 if base > 0 else None


def _sma(values: list[float], periods: int) -> float | None:
    if len(values) < periods:
        return None
    return statistics.fmean(values[-periods:])


def _annualized_volatility(closes: list[float], periods: int = 20) -> float | None:
    if len(closes) < periods + 1:
        return None
    window = closes[-(periods + 1) :]
    log_returns = [math.log(window[i] / window[i - 1]) for i in range(1, len(window))]
    if len(log_returns) < 2:
        return None
    return statistics.stdev(log_returns) * math.sqrt(252.0)


def _rsi_wilder(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(delta, 0.0) for delta in deltas]
    losses = [max(-delta, 0.0) for delta in deltas]
    avg_gain = statistics.fmean(gains[:period])
    avg_loss = statistics.fmean(losses[:period])
    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _volume_zscore(volumes: list[float | None], lookback: int = 20) -> float | None:
    if len(volumes) < lookback + 1 or volumes[-1] is None:
        return None
    history = volumes[-(lookback + 1) : -1]
    if any(value is None for value in history):
        return None
    numeric = [float(value) for value in history if value is not None]
    if len(numeric) != lookback:
        return None
    sigma = statistics.stdev(numeric) if len(numeric) > 1 else 0.0
    if sigma == 0:
        return 0.0
    return (float(volumes[-1]) - statistics.fmean(numeric)) / sigma


def compute_equity_features(symbol: str, bars: list[HistoricalBar]) -> EquityFeatures:
    closes = [bar.close for bar in bars]
    volumes = [bar.volume for bar in bars]
    warnings: list[str] = []
    if len(closes) < 61:
        warnings.append("Fewer than 61 non-interpolated bars; 60D momentum may be unavailable.")
    if any(volume is None for volume in volumes[-21:]):
        warnings.append("Recent volume is incomplete; volume_zscore_20d may be unavailable.")

    return EquityFeatures(
        symbol=symbol,
        as_of=bars[-1].timestamp,
        bar_count=len(bars),
        close=closes[-1],
        return_5d=_return_over(closes, 5),
        return_20d=_return_over(closes, 20),
        return_60d=_return_over(closes, 60),
        realized_vol_20d=_annualized_volatility(closes, 20),
        sma_20=_sma(closes, 20),
        sma_50=_sma(closes, 50),
        rsi_14=_rsi_wilder(closes, 14),
        volume_zscore_20d=_volume_zscore(volumes, 20),
        latest_volume=volumes[-1],
        warnings=warnings,
    )


def build_feature_artifact(snapshot: dict[str, Any], *, source_path: str | None = None) -> FeatureArtifact:
    bars_by_symbol, diagnostics = parse_historical_bars(snapshot)
    features = {
        symbol: compute_equity_features(symbol, bars)
        for symbol, bars in sorted(bars_by_symbol.items())
        if bars
    }
    snapshot_id = snapshot.get("snapshot_id")
    if not snapshot_id:
        raise ValueError("Snapshot is missing snapshot_id.")
    return FeatureArtifact(
        source_snapshot_id=UUID(str(snapshot_id)),
        source_snapshot_path=source_path,
        generated_at=datetime.now(timezone.utc),
        features=features,
        diagnostics=diagnostics,
    )


def _zscore_map(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = list(values.values())
    if len(ordered) == 1:
        return {next(iter(values)): 0.0}
    mu = statistics.fmean(ordered)
    sigma = statistics.pstdev(ordered)
    if sigma == 0:
        return {symbol: 0.0 for symbol in values}
    return {symbol: (value - mu) / sigma for symbol, value in values.items()}


def build_momentum_baseline(
    artifact: FeatureArtifact,
    *,
    top_k: int = 5,
    target_gross_exposure: float = 0.25,
    max_position_weight: float = 0.05,
    exclude_symbols: set[str] | None = None,
) -> BaselineProposal:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not 0 < target_gross_exposure <= 1:
        raise ValueError("target_gross_exposure must be in (0, 1]")
    if not 0 < max_position_weight <= 1:
        raise ValueError("max_position_weight must be in (0, 1]")

    excluded = {symbol.strip().upper() for symbol in (exclude_symbols or set()) if symbol.strip()}
    eligibility_diagnostics: dict[str, list[str]] = {}
    eligible: dict[str, EquityFeatures] = {}
    for symbol, feature in artifact.features.items():
        reasons: list[str] = []
        if symbol in excluded:
            reasons.append("explicitly_excluded")
        if feature.return_20d is None:
            reasons.append("missing_return_20d")
        if feature.return_60d is None:
            reasons.append("missing_return_60d")
        if feature.realized_vol_20d is None:
            reasons.append("missing_realized_vol_20d")
        eligibility_diagnostics[symbol] = reasons
        if not reasons:
            eligible[symbol] = feature
    if len(eligible) < 2:
        raise ValueError(
            "Need at least two symbols with 20D/60D return and 20D volatility for "
            "cross-sectional baseline scoring."
        )

    z20 = _zscore_map({s: f.return_20d for s, f in eligible.items() if f.return_20d is not None})
    z60 = _zscore_map({s: f.return_60d for s, f in eligible.items() if f.return_60d is not None})
    zvol = _zscore_map(
        {s: f.realized_vol_20d for s, f in eligible.items() if f.realized_vol_20d is not None}
    )

    scores: list[BaselineScore] = []
    for symbol in sorted(eligible):
        score = 0.50 * z20[symbol] + 0.30 * z60[symbol] - 0.20 * zvol[symbol]
        scores.append(
            BaselineScore(
                symbol=symbol,
                score=score,
                z_return_20d=z20[symbol],
                z_return_60d=z60[symbol],
                z_realized_vol_20d=zvol[symbol],
            )
        )
    scores.sort(key=lambda item: (-item.score, item.symbol))

    selected = scores[: min(top_k, len(scores))]
    actual_gross = min(target_gross_exposure, len(selected) * max_position_weight)
    per_position = actual_gross / len(selected) if selected else 0.0
    positions = [
        BaselinePosition(
            symbol=item.symbol,
            target_weight=per_position,
            rank=rank,
            score=item.score,
        )
        for rank, item in enumerate(selected, start=1)
    ]

    return BaselineProposal(
        source_snapshot_id=artifact.source_snapshot_id,
        source_feature_schema=artifact.schema_version,
        generated_at=datetime.now(timezone.utc),
        score_formula="0.50*z(return_20d) + 0.30*z(return_60d) - 0.20*z(realized_vol_20d)",
        top_k=top_k,
        requested_gross_exposure=target_gross_exposure,
        max_position_weight=max_position_weight,
        gross_exposure=actual_gross,
        cash_weight=1.0 - actual_gross,
        eligible_symbols=len(eligible),
        excluded_symbols=sorted(excluded),
        eligibility_diagnostics=eligibility_diagnostics,
        scores=scores,
        positions=positions,
    )


def load_snapshot(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Snapshot JSON root must be an object.")
    return payload


def save_json_model(model: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "model_dump"):
        payload = model.model_dump(mode="json")
    else:
        payload = model
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
