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
    TechnicalAgentArtifact,
    TechnicalAgentObservation,
    TechnicalAssessment,
)
from robinhood_agent.multifactor import build_qt_proposal, build_qtf_proposal, technical_composite


def _fa(v, c=1.0):
    return FundamentalAssessment(
        growth_score=v, profitability_score=v, valuation_score=v, earnings_score=v, trend_score=v,
        confidence=c, data_sufficiency="high", positive_evidence=[], negative_evidence=[],
        missing_evidence=[], summary="test",
    )


def _ta(v, c=1.0):
    return TechnicalAssessment(
        trend_strength_score=v, momentum_consistency_score=v, participation_score=v,
        volatility_quality_score=v, extension_quality_score=v, confidence=c,
        data_sufficiency="high", positive_evidence=[], negative_evidence=[], missing_evidence=[], summary="test",
    )


def _fixture():
    sid = uuid4()
    now = datetime.now(timezone.utc)
    symbols = ["AAA", "BBB", "CCC"]
    features = FeatureArtifact(
        source_snapshot_id=sid,
        generated_at=now,
        features={s: EquityFeatures(symbol=s, as_of=now, bar_count=100, close=100) for s in symbols},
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
            BaselinePosition(symbol="AAA", target_weight=0.05, rank=1, score=2),
            BaselinePosition(symbol="BBB", target_weight=0.05, rank=2, score=1),
        ],
    )
    fundamental = FundamentalAgentArtifact(
        source_snapshot_id=sid, generated_at=now, provider="fake", model="fake", reasoning_effort="low",
        prompt_version="f1", prompt_hash="f", candidate_k=3, candidate_symbols=symbols,
        observations=[
            FundamentalAgentObservation(symbol="AAA", status="ok", blinded_input_hash="a", assessment=_fa(0.1)),
            FundamentalAgentObservation(symbol="BBB", status="ok", blinded_input_hash="b", assessment=_fa(0.9)),
            FundamentalAgentObservation(symbol="CCC", status="ok", blinded_input_hash="c", assessment=_fa(0.8)),
        ],
    )
    technical = TechnicalAgentArtifact(
        source_snapshot_id=sid, generated_at=now, provider="fake", model="fake", reasoning_effort="low",
        prompt_version="t1", prompt_hash="t", candidate_k=3, candidate_symbols=symbols,
        observations=[
            TechnicalAgentObservation(symbol="AAA", status="ok", blinded_input_hash="a", assessment=_ta(0.1)),
            TechnicalAgentObservation(symbol="BBB", status="ok", blinded_input_hash="b", assessment=_ta(0.9)),
            TechnicalAgentObservation(symbol="CCC", status="ok", blinded_input_hash="c", assessment=_ta(0.95)),
        ],
    )
    return features, baseline, fundamental, technical


def test_technical_confidence_shrinks_to_neutral():
    assert technical_composite(_ta(1.0, 0.0)) == pytest.approx(0.5)
    assert technical_composite(_ta(1.0, 1.0)) == pytest.approx(1.0)


def test_qt_can_rerank_quant_candidates():
    features, baseline, _, technical = _fixture()
    proposal = build_qt_proposal(features, baseline, technical, top_k=2, technical_weight=0.8, target_gross_exposure=0.1, max_position_weight=0.05)
    assert proposal.execution_intent == "research_only"
    assert proposal.positions[0].symbol in {"BBB", "CCC"}
    assert "technical" in proposal.score_formula


def test_qtf_combines_three_frozen_factors_deterministically():
    features, baseline, fundamental, technical = _fixture()
    proposal = build_qtf_proposal(
        features, baseline, fundamental, technical, top_k=2,
        quant_weight=0.2, fundamental_weight=0.4, technical_weight=0.4,
        target_gross_exposure=0.1, max_position_weight=0.05,
    )
    assert proposal.execution_intent == "research_only"
    assert proposal.positions[0].symbol == "BBB"
    assert proposal.gross_exposure == pytest.approx(0.1)


def test_qtf_requires_weights_sum_to_one():
    features, baseline, fundamental, technical = _fixture()
    with pytest.raises(ValueError, match="sum"):
        build_qtf_proposal(features, baseline, fundamental, technical, quant_weight=0.5, fundamental_weight=0.4, technical_weight=0.4)


def test_qtf_requires_identical_candidate_order():
    features, baseline, fundamental, technical = _fixture()
    technical.candidate_symbols = list(reversed(technical.candidate_symbols))
    with pytest.raises(ValueError, match="candidate"):
        build_qtf_proposal(features, baseline, fundamental, technical)
