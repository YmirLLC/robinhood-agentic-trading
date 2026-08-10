from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from .quant import build_feature_artifact, parse_historical_bars


class HorizonOutcome(BaseModel):
    horizon_bars: int
    realized_at: datetime
    forward_return: float
    max_adverse_excursion: float
    max_favorable_excursion: float


class SymbolOutcome(BaseModel):
    symbol: str
    source_as_of: datetime
    entry_close: float
    horizons: dict[int, HorizonOutcome] = Field(default_factory=dict)


class ForwardOutcomeArtifact(BaseModel):
    schema_version: Literal["0.8-forward-outcomes"] = "0.8-forward-outcomes"
    source_snapshot_id: UUID
    future_snapshot_id: UUID
    generated_at: datetime
    horizons_requested: list[int]
    outcomes: dict[str, SymbolOutcome] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)


def build_forward_outcomes(
    source_snapshot: dict,
    future_snapshot: dict,
    *,
    horizons: list[int],
    symbols: list[str] | None = None,
) -> ForwardOutcomeArtifact:
    if not horizons or any(value < 1 for value in horizons):
        raise ValueError("horizons must contain positive trading-bar counts")
    horizons = sorted(set(horizons))

    source_id = source_snapshot.get("snapshot_id")
    future_id = future_snapshot.get("snapshot_id")
    if not source_id or not future_id:
        raise ValueError("Both snapshots must contain snapshot_id.")

    source_features = build_feature_artifact(source_snapshot)
    future_bars, parse_diagnostics = parse_historical_bars(future_snapshot)
    requested = [s.strip().upper() for s in symbols or sorted(source_features.features) if s.strip()]

    outcomes: dict[str, SymbolOutcome] = {}
    diagnostics = list(parse_diagnostics)
    max_horizon = max(horizons)
    for symbol in requested:
        feature = source_features.features.get(symbol)
        if feature is None:
            diagnostics.append(f"{symbol}: no source feature/entry close available.")
            continue
        later = [bar for bar in future_bars.get(symbol, []) if bar.timestamp > feature.as_of]
        if not later:
            diagnostics.append(f"{symbol}: no future trading bars after source as_of.")
            continue

        symbol_outcome = SymbolOutcome(
            symbol=symbol,
            source_as_of=feature.as_of,
            entry_close=feature.close,
        )
        for horizon in horizons:
            if len(later) < horizon:
                continue
            window = later[:horizon]
            terminal = window[-1]
            returns = [bar.close / feature.close - 1.0 for bar in window]
            symbol_outcome.horizons[horizon] = HorizonOutcome(
                horizon_bars=horizon,
                realized_at=terminal.timestamp,
                forward_return=terminal.close / feature.close - 1.0,
                max_adverse_excursion=min(returns),
                max_favorable_excursion=max(returns),
            )
        if symbol_outcome.horizons:
            outcomes[symbol] = symbol_outcome
        if len(later) < max_horizon:
            diagnostics.append(
                f"{symbol}: only {len(later)} future bars available; {max_horizon}D label not mature yet."
            )

    return ForwardOutcomeArtifact(
        source_snapshot_id=UUID(str(source_id)),
        future_snapshot_id=UUID(str(future_id)),
        generated_at=datetime.now(timezone.utc),
        horizons_requested=horizons,
        outcomes=outcomes,
        diagnostics=diagnostics,
    )
