from uuid import uuid4

from robinhood_agent.normalization import normalize_account_data


def test_normalize_account_data_preserves_raw_and_extracts_known_fields():
    snapshot = {
        "snapshot_id": str(uuid4()),
        "observations": {
            "get_portfolio": {
                "tool_name": "get_portfolio",
                "status": "ok",
                "response": {
                    "structuredContent": {
                        "data": {
                            "portfolio": {
                                "portfolio_value": "1000.50",
                                "buying_power": "750.25",
                                "custom_future_field": "keep-me",
                            }
                        }
                    }
                },
            },
            "get_equity_positions": {
                "tool_name": "get_equity_positions",
                "status": "ok",
                "response": {
                    "structuredContent": {
                        "data": {
                            "positions": [
                                {
                                    "symbol": "AAPL",
                                    "quantity": "1.25",
                                    "average_cost": "190.00",
                                    "holds": {"foo": "bar"},
                                }
                            ]
                        }
                    }
                },
            },
        },
    }
    artifact = normalize_account_data(snapshot)
    assert artifact.portfolio is not None
    assert artifact.portfolio.total_value == 1000.50
    assert artifact.portfolio.raw_data["custom_future_field"] == "keep-me"
    assert artifact.positions[0].symbol == "AAPL"
    assert artifact.positions[0].quantity == 1.25
    assert artifact.positions[0].raw_data["holds"] == {"foo": "bar"}
