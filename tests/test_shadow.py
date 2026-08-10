from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from robinhood_agent.models import (
    BaselinePosition,
    BaselineProposal,
    QuoteMark,
)
from robinhood_agent.shadow import ShadowStore, ShadowTradingError, process_shadow_cycle


def _proposal(snapshot_id, weight=0.25):
    return BaselineProposal(
        source_snapshot_id=snapshot_id,
        source_feature_schema="0.3-features",
        generated_at=datetime.now(timezone.utc),
        score_formula="test",
        top_k=1,
        requested_gross_exposure=weight,
        max_position_weight=weight,
        gross_exposure=weight,
        cash_weight=1.0 - weight,
        eligible_symbols=2,
        excluded_symbols=["SPY"],
        positions=[BaselinePosition(symbol="AAPL", target_weight=weight, rank=1, score=1.0)],
    )


def _prices(aapl: float, spy: float):
    return {
        "AAPL": QuoteMark(
            symbol="AAPL",
            mark=aapl,
            bid=aapl - 0.05,
            ask=aapl + 0.05,
            source="quote_mid",
        ),
        "SPY": QuoteMark(
            symbol="SPY",
            mark=spy,
            bid=spy - 0.01,
            ask=spy + 0.01,
            source="quote_mid",
        ),
    }


def test_shadow_cycle_persists_state_fills_and_benchmark(tmp_path):
    store = ShadowStore(tmp_path, "momentum_v1")
    t0 = datetime(2026, 8, 10, 20, tzinfo=timezone.utc)
    first_id = uuid4()
    entry1, fills1, report1 = process_shadow_cycle(
        store,
        _proposal(first_id),
        _prices(200.0, 600.0),
        observed_at=t0,
        initial_cash=100_000.0,
        benchmark_symbol="SPY",
        slippage_bps=2.0,
        fee_bps=0.0,
        min_trade_notional=1.0,
    )
    assert entry1.fill_count == 1
    assert len(fills1) == 1
    assert entry1.post_trade_nav < 100_000.0
    assert entry1.turnover == pytest.approx(0.2501, rel=5e-3)
    assert entry1.one_way_turnover == pytest.approx(entry1.turnover)
    assert entry1.benchmark_nav == pytest.approx(100_000.0)
    assert report1.total_return < 0
    assert store.state_path.exists()
    assert store.ledger_path.exists()
    assert store.fills_path.exists()

    second_id = uuid4()
    entry2, _, report2 = process_shadow_cycle(
        store,
        _proposal(second_id),
        _prices(220.0, 606.0),
        observed_at=t0 + timedelta(days=1),
        initial_cash=100_000.0,
        benchmark_symbol="SPY",
        slippage_bps=2.0,
        fee_bps=0.0,
        min_trade_notional=1.0,
    )
    assert entry2.portfolio_period_return is not None
    assert entry2.benchmark_period_return == pytest.approx(0.01)
    assert report2.entries == 2
    assert report2.total_return is not None
    assert report2.benchmark_total_return == pytest.approx(0.01)


def test_duplicate_snapshot_fails_closed(tmp_path):
    store = ShadowStore(tmp_path, "momentum_v1")
    snapshot_id = uuid4()
    kwargs = dict(
        store=store,
        proposal=_proposal(snapshot_id),
        prices=_prices(200.0, 600.0),
        observed_at=datetime(2026, 8, 10, 20, tzinfo=timezone.utc),
        initial_cash=100_000.0,
        benchmark_symbol="SPY",
        slippage_bps=0.0,
        fee_bps=0.0,
        min_trade_notional=1.0,
    )
    process_shadow_cycle(**kwargs)
    with pytest.raises(ShadowTradingError, match="already"):
        process_shadow_cycle(**kwargs)


def test_missing_price_for_existing_or_benchmark_symbol_fails_closed(tmp_path):
    store = ShadowStore(tmp_path, "momentum_v1")
    with pytest.raises(ShadowTradingError, match="SPY"):
        process_shadow_cycle(
            store,
            _proposal(uuid4()),
            {"AAPL": QuoteMark(symbol="AAPL", mark=200.0, source="quote_last")},
            observed_at=datetime(2026, 8, 10, 20, tzinfo=timezone.utc),
            initial_cash=100_000.0,
            benchmark_symbol="SPY",
            slippage_bps=0.0,
            fee_bps=0.0,
            min_trade_notional=1.0,
        )


def test_shadow_accepts_qf_research_proposal(tmp_path):
    from robinhood_agent.models import FundamentalAugmentedProposal

    snapshot_id = uuid4()
    proposal = FundamentalAugmentedProposal(
        source_snapshot_id=snapshot_id,
        source_feature_schema="0.3-features",
        source_agent_schema="0.5-fundamental-agent",
        generated_at=datetime.now(timezone.utc),
        score_formula="QF test",
        prompt_version="test",
        prompt_hash="abc",
        provider="fake",
        model="fake",
        llm_input_tokens=10,
        llm_output_tokens=5,
        candidate_k=2,
        top_k=1,
        fundamental_weight=0.3,
        requested_gross_exposure=0.25,
        max_position_weight=0.25,
        gross_exposure=0.25,
        cash_weight=0.75,
        positions=[BaselinePosition(symbol="AAPL", target_weight=0.25, rank=1, score=1.2)],
    )
    store = ShadowStore(tmp_path, "qf_v1")
    entry, fills, report = process_shadow_cycle(
        store,
        proposal,
        _prices(200.0, 600.0),
        observed_at=datetime(2026, 8, 10, 20, tzinfo=timezone.utc),
        initial_cash=100_000.0,
        benchmark_symbol="SPY",
        slippage_bps=0.0,
        fee_bps=0.0,
        min_trade_notional=1.0,
    )
    assert entry.fill_count == 1
    assert fills[0].symbol == "AAPL"
    assert report.entries == 1
