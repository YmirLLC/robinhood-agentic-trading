from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from robinhood_agent.models import (
    BaselinePosition,
    BaselineProposal,
    BaselineScore,
    EquityFeatures,
    FeatureArtifact,
    FundamentalAgentArtifact,
    FundamentalAgentObservation,
    FundamentalAssessment,
)
from robinhood_agent.qf import assessment_composite, build_qf_proposal


def _assessment(value: float, confidence: float = 1.0) -> FundamentalAssessment:
    return FundamentalAssessment(
        growth_score=value,
        profitability_score=value,
        valuation_score=value,
        earnings_score=value,
        trend_score=value,
        confidence=confidence,
        data_sufficiency="high",
        positive_evidence=[],
        negative_evidence=[],
        missing_evidence=[],
        summary="test",
    )


def _fixture():
    sid = uuid4()
    now = datetime.now(timezone.utc)
    features = FeatureArtifact(
        source_snapshot_id=sid,
        generated_at=now,
        features={
            symbol: EquityFeatures(symbol=symbol, as_of=now, bar_count=100, close=100)
            for symbol in ["AAA", "BBB", "CCC"]
        },
    )
    baseline = BaselineProposal(
        source_snapshot_id=sid,
        source_feature_schema=features.schema_version,
        generated_at=now,
        score_formula="Q",
        top_k=2,
        requested_gross_exposure=0.10,
        max_position_weight=0.05,
        gross_exposure=0.10,
        cash_weight=0.90,
        eligible_symbols=3,
        scores=[
            BaselineScore(symbol="AAA", score=2.0, z_return_20d=0, z_return_60d=0, z_realized_vol_20d=0),
            BaselineScore(symbol="BBB", score=1.0, z_return_20d=0, z_return_60d=0, z_realized_vol_20d=0),
            BaselineScore(symbol="CCC", score=0.0, z_return_20d=0, z_return_60d=0, z_realized_vol_20d=0),
        ],
        positions=[
            BaselinePosition(symbol="AAA", target_weight=0.05, rank=1, score=2.0),
            BaselinePosition(symbol="BBB", target_weight=0.05, rank=2, score=1.0),
        ],
    )
    agent = FundamentalAgentArtifact(
        source_snapshot_id=sid,
        generated_at=now,
        provider="fake",
        model="fake-model",
        reasoning_effort="low",
        prompt_version="test",
        prompt_hash="deadbeef",
        candidate_k=3,
        candidate_symbols=["AAA", "BBB", "CCC"],
        observations=[
            FundamentalAgentObservation(
                symbol="AAA", status="ok", blinded_input_hash="a", assessment=_assessment(0.1)
            ),
            FundamentalAgentObservation(
                symbol="BBB", status="ok", blinded_input_hash="b", assessment=_assessment(0.9)
            ),
            FundamentalAgentObservation(
                symbol="CCC", status="ok", blinded_input_hash="c", assessment=_assessment(0.8)
            ),
        ],
    )
    return features, baseline, agent


def test_assessment_confidence_shrinks_to_neutral():
    assert assessment_composite(_assessment(1.0, confidence=0.0)) == pytest.approx(0.5)
    assert assessment_composite(_assessment(1.0, confidence=1.0)) == pytest.approx(1.0)


def test_qf_can_rerank_quant_candidates_deterministically():
    features, baseline, agent = _fixture()
    proposal = build_qf_proposal(
        features,
        baseline,
        agent,
        top_k=2,
        fundamental_weight=0.70,
        target_gross_exposure=0.10,
        max_position_weight=0.05,
    )
    assert proposal.execution_intent == "research_only"
    assert proposal.positions[0].symbol == "BBB"
    assert proposal.gross_exposure == pytest.approx(0.10)
    assert all(position.target_weight == pytest.approx(0.05) for position in proposal.positions)


def test_qf_rejects_snapshot_mismatch():
    features, baseline, agent = _fixture()
    agent.source_snapshot_id = uuid4()
    with pytest.raises(ValueError, match="snapshot IDs"):
        build_qf_proposal(features, baseline, agent)
