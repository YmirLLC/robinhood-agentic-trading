from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from robinhood_agent.models import ShadowLedgerEntry
from robinhood_agent.performance import build_performance_report


def _entry(day, pre, post, period_return, benchmark_nav):
    return ShadowLedgerEntry(
        portfolio_name="p",
        source_snapshot_id=uuid4(),
        observed_at=datetime(2026, 8, 10, tzinfo=timezone.utc) + timedelta(days=day),
        pre_trade_nav=pre,
        post_trade_nav=post,
        cash=post,
        gross_exposure=0.0,
        gross_traded_notional=0.0,
        turnover=0.0,
        one_way_turnover=0.0,
        spread_cost=0.0,
        slippage_cost=0.0,
        fees=0.0,
        fill_count=0,
        portfolio_period_return=period_return,
        benchmark_symbol="SPY",
        benchmark_price=600 + day,
        benchmark_nav=benchmark_nav,
        benchmark_period_return=0.0,
    )


def test_report_uses_first_pretrade_nav_as_true_start():
    entries = [
        _entry(0, 100.0, 99.0, -0.01, 100.0),
        _entry(1, 99.0, 101.0, 101.0 / 99.0 - 1.0, 101.0),
        _entry(2, 101.0, 100.0, 100.0 / 101.0 - 1.0, 102.0),
    ]
    report = build_performance_report("p", entries)
    assert report.total_return == pytest.approx(0.0)
    assert report.benchmark_total_return == pytest.approx(0.02)
    assert report.excess_total_return == pytest.approx(-0.02)
    assert report.max_drawdown is not None
    assert report.sharpe is not None
