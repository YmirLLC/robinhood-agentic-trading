from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from robinhood_agent.inference import (
    infer_paired_shadow_effect,
    moving_block_bootstrap_mean_ci,
    newey_west_mean_inference,
    spearman,
)
from robinhood_agent.models import ShadowLedgerEntry


def _entry(sid, when, ret, name):
    return ShadowLedgerEntry(
        portfolio_name=name, source_snapshot_id=sid, observed_at=when,
        pre_trade_nav=100, post_trade_nav=100*(1+ret), cash=80,
        gross_exposure=.2, gross_traded_notional=0, turnover=0, one_way_turnover=0,
        spread_cost=0, slippage_cost=0, fees=0, fill_count=0,
        portfolio_period_return=ret, benchmark_symbol="SPY", benchmark_price=600,
        benchmark_nav=100, benchmark_period_return=0,
    )


def test_spearman_handles_monotonic_and_reverse_rankings():
    assert spearman([1,2,3,4],[10,20,30,40]) == pytest.approx(1.0)
    assert spearman([1,2,3,4],[40,30,20,10]) == pytest.approx(-1.0)


def test_newey_west_mean_and_bootstrap_are_deterministic():
    values=[.01,.02,-.01,.03,.00,.02,.01,.01]
    mean,se,lo,hi=newey_west_mean_inference(values,lags=2)
    assert mean == pytest.approx(sum(values)/len(values))
    assert se is not None and lo < mean < hi
    assert moving_block_bootstrap_mean_ci(values,block_length=3,resamples=500,seed=7) == \
           moving_block_bootstrap_mean_ci(values,block_length=3,resamples=500,seed=7)


def test_paired_inference_aligns_by_snapshot_id_and_warns_small_sample():
    t0=datetime(2026,8,1,tzinfo=timezone.utc); ids=[uuid4() for _ in range(8)]
    left=[_entry(s,t0+timedelta(days=i),.001*i,"scaled") for i,s in enumerate(ids)]
    right=[_entry(s,t0+timedelta(days=i),.001*i+.0005,"critic") for i,s in enumerate(ids)]
    report=infer_paired_shadow_effect("scaled",left,"critic",right,hac_lags=2,bootstrap_resamples=200)
    assert report.common_snapshots == 8
    assert report.mean_period_return_delta == pytest.approx(.0005)
    assert report.right_win_rate == pytest.approx(1.0)
    assert report.diagnostics
