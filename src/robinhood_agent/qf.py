from __future__ import annotations

import statistics
from datetime import datetime, timezone

from .models import (
    BaselinePosition,
    BaselineProposal,
    FeatureArtifact,
    FundamentalAgentArtifact,
    FundamentalAugmentedProposal,
    QFScore,
)


def _zscore(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    if len(values) == 1:
        return {next(iter(values)): 0.0}
    ordered = list(values.values())
    mu = statistics.fmean(ordered)
    sigma = statistics.pstdev(ordered)
    if sigma == 0:
        return {symbol: 0.0 for symbol in values}
    return {symbol: (value - mu) / sigma for symbol, value in values.items()}


def assessment_composite(assessment) -> float:
    """Deterministic composite; LLM never supplies the final fundamental scalar directly."""
    dimension_mean = statistics.fmean(
        [
            assessment.growth_score,
            assessment.profitability_score,
            assessment.valuation_score,
            assessment.earnings_score,
            assessment.trend_score,
        ]
    )
    # Confidence shrinks the assessment toward neutral rather than turning uncertainty bearish.
    return 0.5 + (dimension_mean - 0.5) * assessment.confidence


def build_qf_proposal(
    feature_artifact: FeatureArtifact,
    baseline: BaselineProposal,
    agent_artifact: FundamentalAgentArtifact,
    *,
    top_k: int = 5,
    fundamental_weight: float = 0.30,
    target_gross_exposure: float = 0.25,
    max_position_weight: float = 0.05,
) -> FundamentalAugmentedProposal:
    if feature_artifact.source_snapshot_id != baseline.source_snapshot_id:
        raise ValueError("Feature artifact and baseline snapshot IDs do not match.")
    if agent_artifact.source_snapshot_id != baseline.source_snapshot_id:
        raise ValueError("Fundamental agent and baseline snapshot IDs do not match.")
    if agent_artifact.execution_intent != "research_only":
        raise ValueError("Fundamental agent artifact is not research_only.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not 0.0 <= fundamental_weight <= 1.0:
        raise ValueError("fundamental_weight must be in [0, 1]")
    if not 0 < target_gross_exposure <= 1:
        raise ValueError("target_gross_exposure must be in (0, 1]")
    if not 0 < max_position_weight <= 1:
        raise ValueError("max_position_weight must be in (0, 1]")

    quant_by_symbol = {row.symbol: row.score for row in baseline.scores}
    assessment_by_symbol = {
        row.symbol: row.assessment
        for row in agent_artifact.observations
        if row.assessment is not None and row.symbol in quant_by_symbol
    }
    candidates = [
        symbol for symbol in agent_artifact.candidate_symbols if symbol in assessment_by_symbol
    ]
    if len(candidates) < 2:
        raise ValueError("Need at least two QF candidates with fundamental assessments.")

    quant_raw = {symbol: quant_by_symbol[symbol] for symbol in candidates}
    fundamental_raw = {
        symbol: assessment_composite(assessment_by_symbol[symbol]) for symbol in candidates
    }
    z_quant = _zscore(quant_raw)
    z_fundamental = _zscore(fundamental_raw)

    scores: list[QFScore] = []
    for symbol in candidates:
        combined = (
            (1.0 - fundamental_weight) * z_quant[symbol]
            + fundamental_weight * z_fundamental[symbol]
        )
        assessment = assessment_by_symbol[symbol]
        scores.append(
            QFScore(
                symbol=symbol,
                quant_score=quant_raw[symbol],
                fundamental_score=fundamental_raw[symbol],
                fundamental_confidence=assessment.confidence,
                z_quant_score=z_quant[symbol],
                z_fundamental_score=z_fundamental[symbol],
                combined_score=combined,
            )
        )
    scores.sort(key=lambda row: (-row.combined_score, row.symbol))

    selected = scores[: min(top_k, len(scores))]
    actual_gross = min(target_gross_exposure, len(selected) * max_position_weight)
    per_position = actual_gross / len(selected) if selected else 0.0
    positions = [
        BaselinePosition(
            symbol=row.symbol,
            target_weight=per_position,
            rank=rank,
            score=row.combined_score,
        )
        for rank, row in enumerate(selected, start=1)
    ]

    diagnostics: list[str] = []
    missing = [
        row.symbol
        for row in agent_artifact.observations
        if row.status == "missing_data" and row.symbol in candidates
    ]
    if missing:
        diagnostics.append(
            "Neutral, zero-confidence fundamental assessment used for missing data: "
            + ", ".join(sorted(missing))
        )

    return FundamentalAugmentedProposal(
        source_snapshot_id=baseline.source_snapshot_id,
        source_feature_schema=feature_artifact.schema_version,
        source_agent_schema=agent_artifact.schema_version,
        generated_at=datetime.now(timezone.utc),
        score_formula=(
            f"{1.0 - fundamental_weight:.2f}*z(Q_momentum_score) + "
            f"{fundamental_weight:.2f}*z(confidence-shrunk fundamental composite)"
        ),
        prompt_version=agent_artifact.prompt_version,
        prompt_hash=agent_artifact.prompt_hash,
        provider=agent_artifact.provider,
        model=agent_artifact.model,
        llm_input_tokens=sum(row.input_tokens or 0 for row in agent_artifact.observations),
        llm_output_tokens=sum(row.output_tokens or 0 for row in agent_artifact.observations),
        candidate_k=agent_artifact.candidate_k,
        top_k=top_k,
        fundamental_weight=fundamental_weight,
        requested_gross_exposure=target_gross_exposure,
        max_position_weight=max_position_weight,
        gross_exposure=actual_gross,
        cash_weight=1.0 - actual_gross,
        scores=scores,
        positions=positions,
        diagnostics=diagnostics,
    )
