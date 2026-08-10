from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from robinhood_agent.models import (
    BaselinePosition,
    BaselineProposal,
    BaselineScore,
    EquityFeatures,
    FeatureArtifact,
    TechnicalAssessment,
)
from robinhood_agent.technical import extract_blinded_technical_payload, run_technical_agent


def _feature(symbol="AAPL"):
    return EquityFeatures(
        symbol=symbol,
        as_of=datetime(2026, 8, 11, tzinfo=timezone.utc),
        bar_count=120,
        close=212.0,
        return_5d=0.02,
        return_20d=0.08,
        return_60d=0.18,
        realized_vol_20d=0.31,
        sma_20=200.0,
        sma_50=190.0,
        rsi_14=67.0,
        volume_zscore_20d=1.7,
        latest_volume=99_999_999,
    )


def test_blinded_technical_payload_is_dimensionless_and_identity_free():
    payload, diagnostics = extract_blinded_technical_payload(_feature())
    assert diagnostics == []
    text = str(payload)
    assert "AAPL" not in text
    assert "2026" not in text
    assert "212.0" not in text
    assert "99999999" not in text
    assert payload["asset_id"] == "ANON_ASSET"
    evidence = payload["evidence"]
    assert evidence["return_20d"] == 0.08
    assert evidence["price_vs_sma20"] == 0.06
    assert evidence["price_vs_sma50"] == round(212 / 190 - 1, 6)


@dataclass
class _ProviderResult:
    assessment: TechnicalAssessment
    response_id: str | None = "resp_fake"
    input_tokens: int | None = 90
    output_tokens: int | None = 40


class _FakeProvider:
    provider_name = "fake"

    def __init__(self):
        self.calls = []

    def assess(self, *, blinded_payload, model, reasoning_effort):
        self.calls.append((blinded_payload, model, reasoning_effort))
        return _ProviderResult(
            TechnicalAssessment(
                trend_strength_score=0.8,
                momentum_consistency_score=0.7,
                participation_score=0.8,
                volatility_quality_score=0.6,
                extension_quality_score=0.65,
                confidence=0.8,
                data_sufficiency="high",
                positive_evidence=["Medium-term returns and MA distance are positive."],
                negative_evidence=["RSI suggests some extension."],
                missing_evidence=[],
                summary="Constructive but not unextended technical setup.",
            )
        )


def _baseline(sid):
    return BaselineProposal(
        source_snapshot_id=sid,
        source_feature_schema="0.3-features",
        generated_at=datetime.now(timezone.utc),
        score_formula="Q",
        top_k=1,
        requested_gross_exposure=0.05,
        max_position_weight=0.05,
        gross_exposure=0.05,
        cash_weight=0.95,
        eligible_symbols=2,
        scores=[
            BaselineScore(symbol="AAPL", score=1.0, z_return_20d=1, z_return_60d=1, z_realized_vol_20d=0),
            BaselineScore(symbol="MSFT", score=0.5, z_return_20d=0.5, z_return_60d=0.5, z_realized_vol_20d=0),
        ],
        positions=[BaselinePosition(symbol="AAPL", target_weight=0.05, rank=1, score=1.0)],
    )


def test_run_technical_agent_never_sends_symbol_to_provider():
    sid = uuid4()
    now = datetime.now(timezone.utc)
    features = FeatureArtifact(
        source_snapshot_id=sid,
        generated_at=now,
        features={"AAPL": _feature("AAPL"), "MSFT": _feature("MSFT")},
    )
    provider = _FakeProvider()
    artifact = run_technical_agent(
        features,
        _baseline(sid),
        provider,
        model="fake-model",
        reasoning_effort="low",
        candidate_k=2,
    )
    assert artifact.candidate_symbols == ["AAPL", "MSFT"]
    assert len(provider.calls) == 2
    assert all("AAPL" not in str(call[0]) and "MSFT" not in str(call[0]) for call in provider.calls)
    assert all("212" not in str(call[0]) for call in provider.calls)


def test_missing_dimensionless_features_use_neutral_without_llm_call():
    sid = uuid4()
    now = datetime.now(timezone.utc)
    empty = EquityFeatures(symbol="AAPL", as_of=now, bar_count=1, close=100)
    features = FeatureArtifact(source_snapshot_id=sid, generated_at=now, features={"AAPL": empty})
    baseline = BaselineProposal(
        source_snapshot_id=sid,
        source_feature_schema=features.schema_version,
        generated_at=now,
        score_formula="Q",
        top_k=1,
        requested_gross_exposure=0.05,
        max_position_weight=0.05,
        gross_exposure=0.05,
        cash_weight=0.95,
        eligible_symbols=1,
        scores=[BaselineScore(symbol="AAPL", score=1, z_return_20d=0, z_return_60d=0, z_realized_vol_20d=0)],
        positions=[BaselinePosition(symbol="AAPL", target_weight=0.05, rank=1, score=1)],
    )
    provider = _FakeProvider()
    artifact = run_technical_agent(features, baseline, provider, model="fake", reasoning_effort="low", candidate_k=1)
    assert provider.calls == []
    row = artifact.observations[0]
    assert row.status == "missing_data"
    assert row.assessment.confidence == 0
