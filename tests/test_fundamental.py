from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from robinhood_agent.fundamental import (
    extract_blinded_fundamental_payload,
    run_fundamental_agent,
)
from robinhood_agent.models import (
    BaselinePosition,
    BaselineProposal,
    BaselineScore,
    FundamentalAssessment,
)


def _obs(tool_name: str, data):
    return {
        "tool_name": tool_name,
        "status": "ok",
        "response": {"structuredContent": {"data": data}},
    }


def _snapshot():
    snapshot_id = uuid4()
    return {
        "snapshot_id": str(snapshot_id),
        "observations": {
            "get_equity_fundamentals:1": _obs(
                "get_equity_fundamentals",
                {
                    "fundamentals": [
                        {
                            "symbol": "AAPL",
                            "company_name": "Apple Inc.",
                            "sector": "Technology",
                            "market_cap": "3000000000000",
                            "pe_ratio": "31.2",
                            "price_to_book": "45.0",
                            "open": "212.0",
                            "high": "220.0",
                            "low": "210.0",
                            "volume": "99999999",
                            "description": "A company profile that must not reach the model.",
                        },
                        {
                            "symbol": "MSFT",
                            "company_name": "Microsoft Corporation",
                            "market_cap": "2500000000000",
                            "pe_ratio": "29.0",
                        },
                    ]
                },
            ),
            "get_financials:1": _obs(
                "get_financials",
                {
                    "results": [
                        {
                            "symbol": "AAPL",
                            "period": "quarterly",
                            "financials": [
                                {"fiscal_date": "2026-06-30", "revenue": "100", "net_margin": "0.25"},
                                {"fiscal_date": "2026-03-31", "revenue": "90", "net_margin": "0.23"},
                            ],
                        }
                    ]
                },
            ),
            "get_earnings_results:AAPL": _obs(
                "get_earnings_results",
                {
                    "symbol": "AAPL",
                    "earnings": [
                        {
                            "report_date": "2026-07-30",
                            "estimated_eps": "1.40",
                            "actual_eps": "1.55",
                            "report_timing": "pm",
                        }
                    ],
                },
            ),
        },
    }


def test_extract_blinded_fundamental_payload_removes_identity_and_session_price():
    payload, diagnostics = extract_blinded_fundamental_payload(_snapshot(), "AAPL")
    assert diagnostics == []
    encoded = str(payload)
    assert "AAPL" not in encoded
    assert "Apple" not in encoded
    assert "Technology" not in encoded
    assert "company profile" not in encoded
    assert "212.0" not in encoded
    assert "99999999" not in encoded
    assert "31.2" in encoded
    assert "3000000000000" in encoded
    assert "estimated_eps" in encoded
    assert payload["asset_id"] == "ANON_ASSET"


def test_batch_payload_is_not_assigned_by_array_position():
    snapshot = {
        "snapshot_id": str(uuid4()),
        "observations": {
            "get_financials:1": _obs(
                "get_financials",
                {"results": [{"revenue": "123"}, {"revenue": "456"}]},
            )
        },
    }
    payload, diagnostics = extract_blinded_fundamental_payload(snapshot, "AAPL")
    assert payload == {}
    assert diagnostics


@dataclass
class _ProviderResult:
    assessment: FundamentalAssessment
    response_id: str | None = "resp_fake"
    input_tokens: int | None = 100
    output_tokens: int | None = 50


class _FakeProvider:
    provider_name = "fake"

    def __init__(self):
        self.calls = []

    def assess(self, *, blinded_payload, model, reasoning_effort):
        self.calls.append((blinded_payload, model, reasoning_effort))
        return _ProviderResult(
            FundamentalAssessment(
                growth_score=0.8,
                profitability_score=0.7,
                valuation_score=0.4,
                earnings_score=0.9,
                trend_score=0.75,
                confidence=0.8,
                data_sufficiency="high",
                positive_evidence=["Revenue and earnings evidence are positive."],
                negative_evidence=["Valuation evidence is less attractive."],
                missing_evidence=[],
                summary="Strong growth and earnings evidence with valuation offset.",
            )
        )


def _baseline(snapshot_id):
    scores = [
        BaselineScore(
            symbol=symbol,
            score=score,
            z_return_20d=score,
            z_return_60d=score,
            z_realized_vol_20d=0.0,
        )
        for symbol, score in [("AAPL", 1.0), ("MSFT", 0.5)]
    ]
    return BaselineProposal(
        source_snapshot_id=snapshot_id,
        source_feature_schema="0.3-features",
        generated_at=datetime.now(timezone.utc),
        score_formula="test",
        top_k=1,
        requested_gross_exposure=0.05,
        max_position_weight=0.05,
        gross_exposure=0.05,
        cash_weight=0.95,
        eligible_symbols=2,
        scores=scores,
        positions=[BaselinePosition(symbol="AAPL", target_weight=0.05, rank=1, score=1.0)],
    )


def test_run_fundamental_agent_calls_only_safely_attributable_candidate():
    snapshot = _snapshot()
    sid = next(iter([snapshot["snapshot_id"]]))
    from uuid import UUID

    provider = _FakeProvider()
    artifact = run_fundamental_agent(
        snapshot,
        _baseline(UUID(sid)),
        provider,
        model="fake-model",
        reasoning_effort="low",
        candidate_k=2,
    )
    assert artifact.candidate_symbols == ["AAPL", "MSFT"]
    assert artifact.observations[0].status == "ok"
    assert artifact.observations[1].status == "ok"  # MSFT has fundamentals in batch
    assert len(provider.calls) == 2
    assert all("AAPL" not in str(call[0]) and "MSFT" not in str(call[0]) for call in provider.calls)
