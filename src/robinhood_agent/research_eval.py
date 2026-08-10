from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .critic import critic_effective_risk
from .inference import spearman
from .models import (
    BaselineProposal,
    CriticAgentArtifact,
    FundamentalAgentArtifact,
    FundamentalAugmentedProposal,
    MultiFactorProposal,
    TechnicalAgentArtifact,
    TechnicalAugmentedProposal,
)
from .multifactor import technical_composite
from .outcomes import ForwardOutcomeArtifact
from .qf import assessment_composite


class FactorICRow(BaseModel):
    horizon_bars: int
    observations: int
    q_ic: float | None = None
    f_ic: float | None = None
    t_ic: float | None = None
    qf_ic: float | None = None
    qt_ic: float | None = None
    qtf_ic: float | None = None


class CriticCalibrationRow(BaseModel):
    horizon_bars: int
    observations: int
    risk_vs_negative_return_spearman: float | None = None
    risk_vs_downside_excursion_spearman: float | None = None


class ResearchEvaluationReport(BaseModel):
    schema_version: Literal["0.8-research-evaluation"] = "0.8-research-evaluation"
    source_snapshot_id: str
    future_snapshot_id: str
    factor_ic: list[FactorICRow] = Field(default_factory=list)
    critic_calibration: list[CriticCalibrationRow] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


def _map_scores(rows, attr: str = "score") -> dict[str, float]:
    return {row.symbol: float(getattr(row, attr)) for row in rows}


def build_research_evaluation(
    baseline: BaselineProposal,
    fundamental: FundamentalAgentArtifact,
    technical: TechnicalAgentArtifact,
    qf: FundamentalAugmentedProposal,
    qt: TechnicalAugmentedProposal,
    qtf: MultiFactorProposal,
    critic: CriticAgentArtifact,
    outcomes: ForwardOutcomeArtifact,
) -> ResearchEvaluationReport:
    ids = {
        str(baseline.source_snapshot_id),
        str(fundamental.source_snapshot_id),
        str(technical.source_snapshot_id),
        str(qf.source_snapshot_id),
        str(qt.source_snapshot_id),
        str(qtf.source_snapshot_id),
        str(critic.source_snapshot_id),
        str(outcomes.source_snapshot_id),
    }
    if len(ids) != 1:
        raise ValueError("All research artifacts and outcomes must share the same source snapshot ID.")

    q_scores = _map_scores(baseline.scores)
    f_scores = {
        row.symbol: assessment_composite(row.assessment)
        for row in fundamental.observations
        if row.assessment is not None
    }
    t_scores = {
        row.symbol: technical_composite(row.assessment)
        for row in technical.observations
        if row.assessment is not None
    }
    qf_scores = {row.symbol: row.combined_score for row in qf.scores}
    qt_scores = {row.symbol: row.combined_score for row in qt.scores}
    qtf_scores = {row.symbol: row.combined_score for row in qtf.scores}
    critic_risk = {
        row.symbol: critic_effective_risk(row.assessment)
        for row in critic.observations
        if row.assessment is not None
    }

    factor_rows: list[FactorICRow] = []
    critic_rows: list[CriticCalibrationRow] = []
    diagnostics: list[str] = []
    for horizon in outcomes.horizons_requested:
        return_by_symbol = {
            symbol: outcome.horizons[horizon].forward_return
            for symbol, outcome in outcomes.outcomes.items()
            if horizon in outcome.horizons
        }
        if len(return_by_symbol) < 3:
            diagnostics.append(f"{horizon}D: fewer than 3 mature outcome labels; rank IC unavailable.")
            factor_rows.append(FactorICRow(horizon_bars=horizon, observations=len(return_by_symbol)))
            critic_rows.append(CriticCalibrationRow(horizon_bars=horizon, observations=0))
            continue

        def ic(scores: dict[str, float]) -> float | None:
            symbols = sorted(set(scores) & set(return_by_symbol))
            if len(symbols) < 3:
                return None
            return spearman([scores[s] for s in symbols], [return_by_symbol[s] for s in symbols])

        factor_rows.append(
            FactorICRow(
                horizon_bars=horizon,
                observations=len(return_by_symbol),
                q_ic=ic(q_scores),
                f_ic=ic(f_scores),
                t_ic=ic(t_scores),
                qf_ic=ic(qf_scores),
                qt_ic=ic(qt_scores),
                qtf_ic=ic(qtf_scores),
            )
        )

        critic_symbols = sorted(set(critic_risk) & set(return_by_symbol) & set(outcomes.outcomes))
        risks: list[float] = []
        negative_returns: list[float] = []
        downside_excursions: list[float] = []
        for symbol in critic_symbols:
            point = outcomes.outcomes[symbol].horizons.get(horizon)
            if point is None:
                continue
            risks.append(critic_risk[symbol])
            negative_returns.append(-point.forward_return)
            downside_excursions.append(max(0.0, -point.max_adverse_excursion))
        critic_rows.append(
            CriticCalibrationRow(
                horizon_bars=horizon,
                observations=len(risks),
                risk_vs_negative_return_spearman=spearman(risks, negative_returns),
                risk_vs_downside_excursion_spearman=spearman(risks, downside_excursions),
            )
        )

    return ResearchEvaluationReport(
        source_snapshot_id=str(outcomes.source_snapshot_id),
        future_snapshot_id=str(outcomes.future_snapshot_id),
        factor_ic=factor_rows,
        critic_calibration=critic_rows,
        diagnostics=diagnostics,
    )
