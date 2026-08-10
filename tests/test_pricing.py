from datetime import datetime, timezone
from uuid import uuid4

from robinhood_agent.models import EquityFeatures, FeatureArtifact
from robinhood_agent.pricing import extract_quote_marks


def _artifact():
    return FeatureArtifact(
        source_snapshot_id=uuid4(),
        generated_at=datetime.now(timezone.utc),
        features={
            "AAPL": EquityFeatures(
                symbol="AAPL",
                as_of=datetime(2026, 8, 10, tzinfo=timezone.utc),
                bar_count=90,
                close=199.0,
            ),
            "MSFT": EquityFeatures(
                symbol="MSFT",
                as_of=datetime(2026, 8, 10, tzinfo=timezone.utc),
                bar_count=90,
                close=500.0,
            ),
        },
    )


def test_quote_parser_prefers_mid_and_falls_back_to_same_snapshot_close():
    snapshot = {
        "observations": {
            "q": {
                "tool_name": "get_equity_quotes",
                "status": "ok",
                "response": {
                    "structuredContent": {
                        "data": {
                            "quotes": [
                                {
                                    "symbol": "AAPL",
                                    "bid_price": "200.00",
                                    "ask_price": "200.20",
                                    "last_trade_price": "200.10",
                                    "updated_at": "2026-08-10T19:00:00Z",
                                }
                            ]
                        }
                    }
                },
            }
        }
    }
    marks, diagnostics = extract_quote_marks(snapshot, _artifact())
    assert marks["AAPL"].mark == 200.10
    assert marks["AAPL"].source == "quote_mid"
    assert marks["MSFT"].mark == 500.0
    assert marks["MSFT"].source == "historical_close_fallback"
    assert any("MSFT" in item for item in diagnostics)
