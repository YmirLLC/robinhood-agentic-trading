from __future__ import annotations

import statistics
from datetime import datetime, timezone

from .models import (
    BaselinePosition,
    BaselineProposal,
    FeatureArtifact,
    FundamentalAgentArtifact,
    MultiFactorProposal,
    QTFScore,
    QTScore,
    TechnicalAgentArtifact,
    TechnicalAugmentedProposal,
)
from .qf import assessment_composite as fundamental_composite


def _zscore(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    if len(values) == 1:
        return {next(iter(values)): 0.0}
    ordered = list(values.values())
    mean = statistics.fmean(ordered)
    sigma = statistics.pstdev(ordered)
    if sigma == 0:
        return {symbol: 0.0 for symbol in values}
    return {symbol: (value - mean) / sigma for symbol, value in values.items()}


def technical_composite(assessment) -> float:
    dimension_mean = statistics.fmean(
        [
            assessment.trend_strength_score,
            assessment.momentum_consistency_score,
            assessment.participation_score,
            assessment.volatility_quality_score,
            assessment.extension_quality_score,
        ]
    )
    return 0.5 + (dimension_mean - 0.5) * assessment.confidence


def _validate_common(
    feature_artifact: FeatureArtifact,
    baseline: BaselineProposal,
    technical: TechnicalAgentArtifact,
) -> None:
    if feature_artifact.source_snapshot_id != baseline.source_snapshot_id:
        raise ValueError("Feature artifact and baseline snapshot IDs do not match.")
    if technical.source_snapshot_id != baseline.source_snapshot_id:
        raise ValueError("Technical agent and baseline snapshot IDs do not match.")
    if technical.execution_intent != "research_only":
        raise ValueError("Technical agent artifact is not research_only.")


def _positions(selected, gross: float, max_position_weight: float) -> tuple[float, list[BaselinePosition]]:
    actual_gross = min(gross, len(selected) * max_position_weight)
    per_position = actual_gross / len(selected) if selected else 0.0
    return actual_gross, [
        BaselinePosition(
            symbol=row.symbol,
            target_weight=per_position,
            rank=rank,
            score=row.combined_score,
        )
        for rank, row in enumerate(selected, start=1)
    ]


def build_qt_proposal(
    feature_artifact: FeatureArtifact,
    baseline: BaselineProposal,
    agent_artifact: TechnicalAgentArtifact,
    *,
    top_k: int = 5,
    technical_weight: float = 0.30,
    target_gross_exposure: float = 0.25,
    max_position_weight: float = 0.05,
) -> TechnicalAugmentedProposal:
    _validate_common(feature_artifact, baseline, agent_artifact)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not 0.0 <= technical_weight <= 1.0:
        raise ValueError("technical_weight must be in [0, 1]")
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
    candidates = [s for s in agent_artifact.candidate_symbols if s in assessment_by_symbol]
    if len(candidates) < 2:
        raise ValueError("Need at least two QT candidates with technical assessments.")

    q_raw = {s: quant_by_symbol[s] for s in candidates}
    t_raw = {s: technical_composite(assessment_by_symbol[s]) for s in candidates}
    zq, zt = _zscore(q_raw), _zscore(t_raw)

    scores = [
        QTScore(
            symbol=s,
            quant_score=q_raw[s],
            technical_score=t_raw[s],
            technical_confidence=assessment_by_symbol[s].confidence,
            z_quant_score=zq[s],
            z_technical_score=zt[s],
            combined_score=(1.0 - technical_weight) * zq[s] + technical_weight * zt[s],
        )
        for s in candidates
    ]
    scores.sort(key=lambda row: (-row.combined_score, row.symbol))
    actual_gross, positions = _positions(
        scores[: min(top_k, len(scores))], target_gross_exposure, max_position_weight
    )

    return TechnicalAugmentedProposal(
        source_snapshot_id=baseline.source_snapshot_id,
        source_feature_schema=feature_artifact.schema_version,
        source_agent_schema=agent_artifact.schema_version,
        generated_at=datetime.now(timezone.utc),
        score_formula=(
            f"{1.0 - technical_weight:.2f}*z(Q_momentum_score) + "
            f"{technical_weight:.2f}*z(confidence-shrunk technical composite)"
        ),
        prompt_version=agent_artifact.prompt_version,
        prompt_hash=agent_artifact.prompt_hash,
        provider=agent_artifact.provider,
        model=agent_artifact.model,
        llm_input_tokens=sum(row.input_tokens or 0 for row in agent_artifact.observations),
        llm_output_tokens=sum(row.output_tokens or 0 for row in agent_artifact.observations),
        candidate_k=agent_artifact.candidate_k,
        top_k=top_k,
        technical_weight=technical_weight,
        requested_gross_exposure=target_gross_exposure,
        max_position_weight=max_position_weight,
        gross_exposure=actual_gross,
        cash_weight=1.0 - actual_gross,
        scores=scores,
        positions=positions,
        diagnostics=list(agent_artifact.diagnostics),
    )


def build_qtf_proposal(
    feature_artifact: FeatureArtifact,
    baseline: BaselineProposal,
    fundamental_artifact: FundamentalAgentArtifact,
    technical_artifact: TechnicalAgentArtifact,
    *,
    top_k: int = 5,
    quant_weight: float = 0.50,
    fundamental_weight: float = 0.25,
    technical_weight: float = 0.25,
    target_gross_exposure: float = 0.25,
    max_position_weight: float = 0.05,
) -> MultiFactorProposal:
    _validate_common(feature_artifact, baseline, technical_artifact)
    if fundamental_artifact.source_snapshot_id != baseline.source_snapshot_id:
        raise ValueError("Fundamental agent and baseline snapshot IDs do not match.")
    if fundamental_artifact.execution_intent != "research_only":
        raise ValueError("Fundamental agent artifact is not research_only.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not 0 < target_gross_exposure <= 1:
        raise ValueError("target_gross_exposure must be in (0, 1]")
    if not 0 < max_position_weight <= 1:
        raise ValueError("max_position_weight must be in (0, 1]")
    weights = [quant_weight, fundamental_weight, technical_weight]
    if any(weight < 0 or weight > 1 for weight in weights):
        raise ValueError("Q/F/T weights must each be in [0, 1].")
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError("Q/F/T weights must sum to exactly 1.0.")
    if fundamental_artifact.candidate_symbols != technical_artifact.candidate_symbols:
        raise ValueError("Fundamental and technical candidate sets/order must match for QTF.")

    quant_by_symbol = {row.symbol: row.score for row in baseline.scores}
    f_by_symbol = {row.symbol: row.assessment for row in fundamental_artifact.observations if row.assessment}
    t_by_symbol = {row.symbol: row.assessment for row in technical_artifact.observations if row.assessment}
    candidates = [
        s for s in fundamental_artifact.candidate_symbols
        if s in quant_by_symbol and s in f_by_symbol and s in t_by_symbol
    ]
    if len(candidates) < 2:
        raise ValueError("Need at least two QTF candidates with both F and T assessments.")

    q_raw = {s: quant_by_symbol[s] for s in candidates}
    f_raw = {s: fundamental_composite(f_by_symbol[s]) for s in candidates}
    t_raw = {s: technical_composite(t_by_symbol[s]) for s in candidates}
    zq, zf, zt = _zscore(q_raw), _zscore(f_raw), _zscore(t_raw)

    scores = [
        QTFScore(
            symbol=s,
            quant_score=q_raw[s],
            fundamental_score=f_raw[s],
            technical_score=t_raw[s],
            fundamental_confidence=f_by_symbol[s].confidence,
            technical_confidence=t_by_symbol[s].confidence,
            z_quant_score=zq[s],
            z_fundamental_score=zf[s],
            z_technical_score=zt[s],
            combined_score=(
                quant_weight * zq[s]
                + fundamental_weight * zf[s]
                + technical_weight * zt[s]
            ),
        )
        for s in candidates
    ]
    scores.sort(key=lambda row: (-row.combined_score, row.symbol))
    actual_gross, positions = _positions(
        scores[: min(top_k, len(scores))], target_gross_exposure, max_position_weight
    )

    return MultiFactorProposal(
        source_snapshot_id=baseline.source_snapshot_id,
        source_feature_schema=feature_artifact.schema_version,
        source_fundamental_agent_schema=fundamental_artifact.schema_version,
        source_technical_agent_schema=technical_artifact.schema_version,
        generated_at=datetime.now(timezone.utc),
        score_formula=(
            f"{quant_weight:.2f}*z(Q) + {fundamental_weight:.2f}*z(F) + "
            f"{technical_weight:.2f}*z(T)"
        ),
        fundamental_prompt_version=fundamental_artifact.prompt_version,
        fundamental_prompt_hash=fundamental_artifact.prompt_hash,
        technical_prompt_version=technical_artifact.prompt_version,
        technical_prompt_hash=technical_artifact.prompt_hash,
        fundamental_provider=fundamental_artifact.provider,
        technical_provider=technical_artifact.provider,
        fundamental_model=fundamental_artifact.model,
        technical_model=technical_artifact.model,
        llm_input_tokens=(
            sum(row.input_tokens or 0 for row in fundamental_artifact.observations)
            + sum(row.input_tokens or 0 for row in technical_artifact.observations)
        ),
        llm_output_tokens=(
            sum(row.output_tokens or 0 for row in fundamental_artifact.observations)
            + sum(row.output_tokens or 0 for row in technical_artifact.observations)
        ),
        candidate_k=fundamental_artifact.candidate_k,
        top_k=top_k,
        quant_weight=quant_weight,
        fundamental_weight=fundamental_weight,
        technical_weight=technical_weight,
        requested_gross_exposure=target_gross_exposure,
        max_position_weight=max_position_weight,
        gross_exposure=actual_gross,
        cash_weight=1.0 - actual_gross,
        scores=scores,
        positions=positions,
        diagnostics=list(fundamental_artifact.diagnostics) + list(technical_artifact.diagnostics),
    )
