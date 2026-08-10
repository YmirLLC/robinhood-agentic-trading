from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from robinhood_agent.critic import (
    build_qtfc_proposal,
    critic_effective_risk,
    extract_blinded_critic_payload,
    run_critic_agent,
)
from robinhood_agent.models import (
    BaselinePosition,
    CriticAssessment,
    FundamentalAgentArtifact,
    FundamentalAgentObservation,
    FundamentalAssessment,
    MultiFactorProposal,
    QTFScore,
    TechnicalAgentArtifact,
    TechnicalAgentObservation,
    TechnicalAssessment,
)


def _fa():
    return FundamentalAssessment(
        growth_score=0.8, profitability_score=0.7, valuation_score=0.4,
        earnings_score=0.9, trend_score=0.75, confidence=0.8,
        data_sufficiency="high", positive_evidence=["generated prose"], negative_evidence=[],
        missing_evidence=[], summary="generated prose",
    )


def _ta():
    return TechnicalAssessment(
        trend_strength_score=0.8, momentum_consistency_score=0.7, participation_score=0.6,
        volatility_quality_score=0.5, extension_quality_score=0.4, confidence=0.7,
        data_sufficiency="high", positive_evidence=["generated prose"], negative_evidence=[],
        missing_evidence=[], summary="generated prose",
    )


def _fixture():
    sid = uuid4(); now = datetime.now(timezone.utc); symbols = ["AAPL", "MSFT"]
    f = FundamentalAgentArtifact(
        source_snapshot_id=sid, generated_at=now, provider="fake", model="fake", reasoning_effort="low",
        prompt_version="f1", prompt_hash="f", candidate_k=2, candidate_symbols=symbols,
        observations=[
            FundamentalAgentObservation(
                symbol=s, status="ok", blinded_input_hash=s,
                blinded_input={"asset_id":"ANON_ASSET", "evidence":{"valuation":{"pe_ratio": 30.0}}},
                assessment=_fa(),
            ) for s in symbols
        ],
    )
    t = TechnicalAgentArtifact(
        source_snapshot_id=sid, generated_at=now, provider="fake", model="fake", reasoning_effort="low",
        prompt_version="t1", prompt_hash="t", candidate_k=2, candidate_symbols=symbols,
        observations=[
            TechnicalAgentObservation(
                symbol=s, status="ok", blinded_input_hash=s,
                blinded_input={"asset_id":"ANON_ASSET", "evidence":{"return_20d": 0.08, "rsi_14": 70.0}},
                assessment=_ta(),
            ) for s in symbols
        ],
    )
    qtf = MultiFactorProposal(
        source_snapshot_id=sid, source_feature_schema="0.3-features",
        source_fundamental_agent_schema=f.schema_version, source_technical_agent_schema=t.schema_version,
        generated_at=now, score_formula="QTF", fundamental_prompt_version="f1", fundamental_prompt_hash="f",
        technical_prompt_version="t1", technical_prompt_hash="t", fundamental_provider="fake",
        technical_provider="fake", fundamental_model="fake", technical_model="fake", llm_input_tokens=1,
        llm_output_tokens=1, candidate_k=2, top_k=2, quant_weight=.5, fundamental_weight=.25,
        technical_weight=.25, requested_gross_exposure=.10, max_position_weight=.05,
        gross_exposure=.10, cash_weight=.90,
        scores=[
            QTFScore(symbol="AAPL", quant_score=1, fundamental_score=.668, technical_score=.57,
                     fundamental_confidence=.8, technical_confidence=.7, z_quant_score=1,
                     z_fundamental_score=.2, z_technical_score=.1, combined_score=.575),
            QTFScore(symbol="MSFT", quant_score=.8, fundamental_score=.668, technical_score=.57,
                     fundamental_confidence=.8, technical_confidence=.7, z_quant_score=.5,
                     z_fundamental_score=.2, z_technical_score=.1, combined_score=.325),
        ],
        positions=[
            BaselinePosition(symbol="AAPL", target_weight=.05, rank=1, score=.575),
            BaselinePosition(symbol="MSFT", target_weight=.05, rank=2, score=.325),
        ],
    )
    return qtf, f, t


def _critic(risk, confidence=1.0, veto=False):
    return CriticAssessment(
        contradiction_risk=risk, fragility_risk=risk, missing_evidence_risk=risk,
        confidence=confidence, veto_recommended=veto, concerns=[], counterevidence=[],
        missing_evidence=[], summary="risk review",
    )


def test_critic_payload_is_identity_free_and_does_not_chain_generated_prose():
    qtf, f, t = _fixture()
    payload = extract_blinded_critic_payload("AAPL", qtf, f, t)
    encoded = str(payload)
    assert "AAPL" not in encoded
    assert "MSFT" not in encoded
    assert "generated prose" not in encoded
    assert payload["asset_id"] == "ANON_ASSET"
    assert payload["fundamental_evidence"]["valuation"]["pe_ratio"] == 30.0
    assert payload["technical_evidence"]["return_20d"] == .08


@dataclass
class _ProviderResult:
    assessment: CriticAssessment
    response_id: str | None = "resp_critic"
    input_tokens: int | None = 50
    output_tokens: int | None = 20


class _FakeProvider:
    provider_name = "fake"
    def __init__(self, assessment): self.assessment=assessment; self.calls=[]
    def assess(self, *, blinded_payload, model, reasoning_effort):
        self.calls.append(blinded_payload); return _ProviderResult(self.assessment)


def test_run_critic_reviews_only_selected_qtf_positions_without_symbol_leakage():
    qtf, f, t = _fixture(); provider = _FakeProvider(_critic(.4, .8))
    artifact = run_critic_agent(qtf, f, t, provider, model="fake", reasoning_effort="low")
    assert artifact.candidate_symbols == ["AAPL", "MSFT"]
    assert len(provider.calls) == 2
    assert all("AAPL" not in str(x) and "MSFT" not in str(x) for x in provider.calls)


def test_effective_risk_is_confidence_gated():
    assert critic_effective_risk(_critic(1.0, 0.0)) == 0.0
    assert critic_effective_risk(_critic(1.0, 1.0)) == 1.0


def test_qtfc_can_only_reduce_exposure_and_never_redistributes_cash():
    qtf, f, t = _fixture(); provider = _FakeProvider(_critic(.6, 1.0))
    critic = run_critic_agent(qtf, f, t, provider, model="fake", reasoning_effort="low")
    proposal = build_qtfc_proposal(qtf, critic, max_reduction=.5, veto_threshold=.8)
    assert proposal.execution_intent == "research_only"
    assert proposal.gross_exposure < qtf.gross_exposure
    assert proposal.cash_weight > qtf.cash_weight
    assert all(p.adjusted_target_weight <= p.original_target_weight for p in proposal.critic_positions)
    assert sum(p.target_weight for p in proposal.positions) == pytest.approx(proposal.gross_exposure)


def test_qtfc_hard_veto_requires_recommendation_and_threshold():
    qtf, f, t = _fixture(); provider = _FakeProvider(_critic(.9, 1.0, veto=True))
    critic = run_critic_agent(qtf, f, t, provider, model="fake", reasoning_effort="low")
    proposal = build_qtfc_proposal(qtf, critic, max_reduction=.5, veto_threshold=.8)
    assert proposal.gross_exposure == 0.0
    assert proposal.cash_weight == 1.0
    assert all(p.vetoed for p in proposal.critic_positions)
    assert proposal.positions == []


def test_qtfc_fails_on_candidate_order_mismatch():
    qtf, f, t = _fixture(); provider = _FakeProvider(_critic(.2))
    critic = run_critic_agent(qtf, f, t, provider, model="fake", reasoning_effort="low")
    critic.candidate_symbols = list(reversed(critic.candidate_symbols))
    with pytest.raises(ValueError, match="candidate"):
        build_qtfc_proposal(qtf, critic)
