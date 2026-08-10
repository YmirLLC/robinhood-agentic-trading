from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from robinhood_agent.models import ShadowLedgerEntry
from robinhood_agent.performance import compare_shadow_ledgers


def _entry(snapshot_id, when, nav, period_return, *, name):
    return ShadowLedgerEntry(
        portfolio_name=name,
        source_snapshot_id=snapshot_id,
        observed_at=when,
        pre_trade_nav=100.0,
        post_trade_nav=nav,
        cash=75.0,
        gross_exposure=0.25,
        gross_traded_notional=0.0,
        turnover=0.0,
        one_way_turnover=0.0,
        spread_cost=0.0,
        slippage_cost=0.0,
        fees=0.0,
        fill_count=0,
        portfolio_period_return=period_return,
        benchmark_symbol="SPY",
        benchmark_price=600.0,
        benchmark_nav=100.0,
        benchmark_period_return=0.0,
    )


def test_compare_shadow_ledgers_uses_common_snapshot_ids():
    t0 = datetime(2026, 8, 10, tzinfo=timezone.utc)
    a, b, c = uuid4(), uuid4(), uuid4()
    left = [
        _entry(a, t0, 100.0, 0.0, name="Q"),
        _entry(b, t0 + timedelta(days=1), 101.0, 0.01, name="Q"),
    ]
    right = [
        _entry(a, t0, 100.0, 0.0, name="QF"),
        _entry(b, t0 + timedelta(days=1), 102.0, 0.02, name="QF"),
        _entry(c, t0 + timedelta(days=2), 103.0, 0.01, name="QF"),
    ]
    report = compare_shadow_ledgers("Q", left, "QF", right)
    assert report.common_snapshots == 2
    assert report.mean_paired_period_return_delta == pytest.approx(0.005)
    assert report.right_period_win_rate == pytest.approx(0.5)
    assert report.diagnostics
