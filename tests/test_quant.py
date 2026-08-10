from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from robinhood_agent.quant import (
    build_feature_artifact,
    build_momentum_baseline,
    compute_equity_features,
    parse_historical_bars,
)
from robinhood_agent.models import HistoricalBar


def _bars(symbol: str, count: int = 90, drift: float = 0.002, vol_scale: float = 1.0):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    price = 100.0
    for i in range(count):
        # deterministic, non-linear path to avoid zero volatility
        shock = ((i % 7) - 3) * 0.0007 * vol_scale
        price *= 1.0 + drift + shock
        rows.append(
            {
                "symbol": symbol,
                "begins_at": (start + timedelta(days=i)).isoformat().replace("+00:00", "Z"),
                "open_price": str(price * 0.998),
                "high_price": str(price * 1.004),
                "low_price": str(price * 0.996),
                "close_price": str(price),
                "volume": str(1_000_000 + i * 10_000),
                "interpolated": False,
            }
        )
    return rows


def _snapshot() -> dict:
    aapl = _bars("AAPL", drift=0.0030, vol_scale=1.0)
    msft = _bars("MSFT", drift=0.0020, vol_scale=0.8)
    nvda = _bars("NVDA", drift=0.0040, vol_scale=2.0)
    return {
        "schema_version": "0.2",
        "snapshot_id": str(uuid4()),
        "context": {"requested_symbols": ["AAPL", "MSFT", "NVDA"]},
        "observations": {
            "get_equity_historicals:1": {
                "tool_name": "get_equity_historicals",
                "status": "ok",
                "response": {
                    "structuredContent": {
                        "data": {
                            "results": [
                                {"symbol": "AAPL", "historicals": aapl},
                                {"symbol": "MSFT", "historicals": msft},
                                {"symbol": "NVDA", "historicals": nvda},
                            ]
                        }
                    }
                },
            }
        },
    }


def test_parser_accepts_nested_symbol_historicals_shape():
    parsed, diagnostics = parse_historical_bars(_snapshot())
    assert set(parsed) == {"AAPL", "MSFT", "NVDA"}
    assert len(parsed["AAPL"]) == 90
    assert parsed["AAPL"][-1].close > parsed["AAPL"][0].close
    assert any("AAPL: bars=90" in item for item in diagnostics)


def test_parser_accepts_symbol_keyed_shape_and_drops_interpolated():
    bars = _bars("AAPL", count=3)
    bars[1]["interpolated"] = True
    snapshot = {
        "snapshot_id": str(uuid4()),
        "context": {"requested_symbols": ["AAPL"]},
        "observations": {
            "h": {
                "tool_name": "get_equity_historicals",
                "status": "ok",
                "response": {"structuredContent": {"data": {"AAPL": bars}}},
            }
        },
    }
    parsed, _ = parse_historical_bars(snapshot)
    assert len(parsed["AAPL"]) == 2


def test_feature_math_has_expected_fields():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bars = [
        HistoricalBar(
            timestamp=start + timedelta(days=i),
            close=100.0 * (1.01**i),
            volume=float(1_000_000 + i * 10_000),
        )
        for i in range(90)
    ]
    f = compute_equity_features("TEST", bars)
    assert f.return_5d == pytest.approx(1.01**5 - 1.0)
    assert f.return_20d == pytest.approx(1.01**20 - 1.0)
    assert f.return_60d == pytest.approx(1.01**60 - 1.0)
    assert f.sma_20 is not None
    assert f.sma_50 is not None
    assert f.rsi_14 == pytest.approx(100.0)
    assert f.realized_vol_20d == pytest.approx(0.0, abs=1e-12)
    assert f.volume_zscore_20d is not None


def test_build_baseline_is_deterministic_and_research_only():
    artifact = build_feature_artifact(_snapshot())
    proposal = build_momentum_baseline(
        artifact,
        top_k=2,
        target_gross_exposure=0.20,
        max_position_weight=0.05,
    )
    assert proposal.execution_intent == "research_only"
    assert len(proposal.positions) == 2
    assert proposal.gross_exposure == pytest.approx(0.10)
    assert proposal.cash_weight == pytest.approx(0.90)
    assert proposal.positions == sorted(
        proposal.positions, key=lambda p: (p.rank, p.symbol)
    )
    assert all(math.isfinite(score.score) for score in proposal.scores)


def test_baseline_requires_cross_section():
    snapshot = _snapshot()
    snapshot["context"]["requested_symbols"] = ["AAPL"]
    data = snapshot["observations"]["get_equity_historicals:1"]["response"]["structuredContent"]["data"]
    data["results"] = data["results"][:1]
    artifact = build_feature_artifact(snapshot)
    with pytest.raises(ValueError, match="at least two symbols"):
        build_momentum_baseline(artifact)


def test_baseline_can_exclude_benchmark_symbol():
    artifact = build_feature_artifact(_snapshot())
    proposal = build_momentum_baseline(artifact, top_k=3, exclude_symbols={"NVDA"})
    assert "NVDA" in proposal.excluded_symbols
    assert all(position.symbol != "NVDA" for position in proposal.positions)


def test_parser_drops_bars_after_snapshot_capture_time():
    snapshot = _snapshot()
    snapshot["captured_at"] = "2026-01-20T00:00:00Z"
    parsed, diagnostics = parse_historical_bars(snapshot)
    assert parsed["AAPL"][-1].timestamp <= datetime(2026, 1, 20, tzinfo=timezone.utc)
    assert any("dropped_future=" in item for item in diagnostics)
