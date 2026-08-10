from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from robinhood_agent.outcomes import build_forward_outcomes


def _bars(symbol, count, start=datetime(2026,1,1,tzinfo=timezone.utc)):
    rows=[]
    for i in range(count):
        close=100+i
        rows.append({
            "symbol":symbol,
            "begins_at":(start+timedelta(days=i)).isoformat().replace("+00:00","Z"),
            "open_price":str(close), "high_price":str(close+1), "low_price":str(close-1),
            "close_price":str(close), "volume":"1000000", "interpolated":False,
        })
    return rows


def _snapshot(count, captured_day):
    return {
        "snapshot_id":str(uuid4()),
        "captured_at":datetime(2026,1,1,tzinfo=timezone.utc).replace(day=1).isoformat(),
        "context":{"requested_symbols":["AAPL","MSFT"]},
        "observations":{
            "h":{"tool_name":"get_equity_historicals","status":"ok","response":{
                "structuredContent":{"data":{"results":[
                    {"symbol":"AAPL","historicals":_bars("AAPL",count)},
                    {"symbol":"MSFT","historicals":_bars("MSFT",count)},
                ]}}
            }}
        },
    }


def test_forward_outcomes_only_use_bars_after_source_asof():
    source=_snapshot(65,65)
    future=_snapshot(90,90)
    # Set capture cutoffs after all bars so point-in-time parser retains them.
    source["captured_at"]="2026-03-10T00:00:00Z"
    future["captured_at"]="2026-04-10T00:00:00Z"
    artifact=build_forward_outcomes(source,future,horizons=[1,5,20],symbols=["AAPL"])
    row=artifact.outcomes["AAPL"]
    assert set(row.horizons)=={1,5,20}
    assert row.horizons[1].forward_return > 0
    assert row.horizons[20].forward_return > row.horizons[5].forward_return
    assert row.horizons[20].max_adverse_excursion >= 0


def test_forward_outcomes_leave_unmatured_horizon_absent():
    source=_snapshot(65,65); future=_snapshot(70,70)
    source["captured_at"]="2026-03-10T00:00:00Z"; future["captured_at"]="2026-03-20T00:00:00Z"
    artifact=build_forward_outcomes(source,future,horizons=[1,10],symbols=["AAPL"])
    assert 1 in artifact.outcomes["AAPL"].horizons
    assert 10 not in artifact.outcomes["AAPL"].horizons
    assert any("not mature" in item for item in artifact.diagnostics)
