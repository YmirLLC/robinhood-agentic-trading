from __future__ import annotations

import hashlib
import json
import statistics
from datetime import datetime, timezone
from typing import Any, Protocol

from .models import (
    CriticAgentArtifact,
    CriticAgentObservation,
    CriticAssessment,
    CriticAugmentedPosition,
    CriticAugmentedProposal,
    FundamentalAgentArtifact,
    MultiFactorProposal,
    TechnicalAgentArtifact,
)

PROMPT_VERSION = "critic_blinded_v1"
DEVELOPER_PROMPT = f"""\
You are an adversarial evidence critic inside a research trading system.
Prompt version: {PROMPT_VERSION}.

You receive ONE anonymous asset that has already been selected by a deterministic Q+F+T portfolio.
Your job is not to find alpha. Your only job is to identify reasons the existing thesis may be fragile.
Rules:
- Use ONLY the supplied frozen JSON. Do not use model memory about any company, ticker, date, market event, or later outcome.
- Do not infer the asset's identity.
- You have no tools and must not request web, broker, news, or external data.
- Do not recommend BUY/SELL/HOLD, a replacement asset, target price, expected return, or portfolio weight.
- Score adverse risk from 0.0 (no concern supported by the supplied evidence) to 1.0 (severe concern).
- contradiction_risk: conflict among Q, F, and T evidence or internally inconsistent claims.
- fragility_risk: thesis depends on narrow/unstable evidence, stretched technicals, weak participation, or low-quality fundamentals.
- missing_evidence_risk: important evidence is absent or too sparse to support the thesis.
- confidence is confidence in YOUR adverse-risk assessment, not confidence in the investment thesis.
- veto_recommended may be true only when the supplied evidence supports a severe thesis-breaking problem.
- Every concern sentence must be supportable from the supplied JSON. Never invent numeric facts.
- Keep evidence concise. Expose conclusions/evidence only, not private chain-of-thought.
"""
PROMPT_HASH = hashlib.sha256(DEVELOPER_PROMPT.encode("utf-8")).hexdigest()


class CriticProviderResult(Protocol):
    assessment: CriticAssessment
    response_id: str | None
    input_tokens: int | None
    output_tokens: int | None


class CriticProvider(Protocol):
    provider_name: str

    def assess(
        self,
        *,
        blinded_payload: dict[str, Any],
        model: str,
        reasoning_effort: str,
    ) -> CriticProviderResult: ...


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _assessment_payload(assessment: Any) -> dict[str, Any]:
    data = assessment.model_dump(mode="json")
    # Critic receives structured scores/sufficiency only; generated prose is not chained forward.
    return {
        key: value
        for key, value in data.items()
        if key.endswith("_score") or key in {"confidence", "data_sufficiency"}
    }


def extract_blinded_critic_payload(
    symbol: str,
    qtf: MultiFactorProposal,
    fundamental: FundamentalAgentArtifact,
    technical: TechnicalAgentArtifact,
) -> dict[str, Any]:
    score = next((row for row in qtf.scores if row.symbol == symbol), None)
    f_obs = next((row for row in fundamental.observations if row.symbol == symbol), None)
    t_obs = next((row for row in technical.observations if row.symbol == symbol), None)
    if score is None or f_obs is None or t_obs is None or f_obs.assessment is None or t_obs.assessment is None:
        return {}

    return {
        "asset_id": "ANON_ASSET",
        "quant_context": {
            "z_quant_score": round(score.z_quant_score, 6),
        },
        "fundamental_evidence": f_obs.blinded_input.get("evidence", {}),
        "fundamental_assessment": _assessment_payload(f_obs.assessment),
        "technical_evidence": t_obs.blinded_input.get("evidence", {}),
        "technical_assessment": _assessment_payload(t_obs.assessment),
        "factor_context": {
            "z_fundamental_score": round(score.z_fundamental_score, 6),
            "z_technical_score": round(score.z_technical_score, 6),
            "combined_qtf_score": round(score.combined_score, 6),
        },
    }


def neutral_assessment() -> CriticAssessment:
    return CriticAssessment(
        contradiction_risk=0.0,
        fragility_risk=0.0,
        missing_evidence_risk=0.0,
        confidence=0.0,
        veto_recommended=False,
        concerns=[],
        counterevidence=[],
        missing_evidence=["No usable frozen Q/F/T evidence for critic review."],
        summary="Insufficient evidence for an adverse-risk judgment; no risk reduction is applied.",
    )


def run_critic_agent(
    qtf: MultiFactorProposal,
    fundamental: FundamentalAgentArtifact,
    technical: TechnicalAgentArtifact,
    provider: CriticProvider,
    *,
    model: str,
    reasoning_effort: str,
) -> CriticAgentArtifact:
    if fundamental.source_snapshot_id != qtf.source_snapshot_id or technical.source_snapshot_id != qtf.source_snapshot_id:
        raise ValueError("QTF/F/T snapshot IDs must match for critic review.")
    if fundamental.candidate_symbols != technical.candidate_symbols:
        raise ValueError("Fundamental and technical candidate sets/order must match for critic review.")
    if qtf.source_fundamental_agent_schema != fundamental.schema_version or qtf.source_technical_agent_schema != technical.schema_version:
        raise ValueError("QTF source agent schemas do not match supplied F/T artifacts.")
    if (qtf.fundamental_prompt_version, qtf.fundamental_prompt_hash, qtf.fundamental_provider, qtf.fundamental_model) != (fundamental.prompt_version, fundamental.prompt_hash, fundamental.provider, fundamental.model):
        raise ValueError("QTF fundamental provenance does not match supplied F artifact.")
    if (qtf.technical_prompt_version, qtf.technical_prompt_hash, qtf.technical_provider, qtf.technical_model) != (technical.prompt_version, technical.prompt_hash, technical.provider, technical.model):
        raise ValueError("QTF technical provenance does not match supplied T artifact.")

    from .qf import assessment_composite as fundamental_composite
    from .multifactor import technical_composite
    f_by_symbol = {row.symbol: row.assessment for row in fundamental.observations if row.assessment}
    t_by_symbol = {row.symbol: row.assessment for row in technical.observations if row.assessment}
    for row in qtf.scores:
        fa, ta = f_by_symbol.get(row.symbol), t_by_symbol.get(row.symbol)
        if fa is None or ta is None:
            continue
        if abs(fundamental_composite(fa) - row.fundamental_score) > 1e-9 or abs(technical_composite(ta) - row.technical_score) > 1e-9:
            raise ValueError("QTF factor scores do not match supplied F/T artifacts.")
        if abs(fa.confidence - row.fundamental_confidence) > 1e-9 or abs(ta.confidence - row.technical_confidence) > 1e-9:
            raise ValueError("QTF factor confidences do not match supplied F/T artifacts.")

    selected = [position.symbol for position in qtf.positions]
    if not selected:
        raise ValueError("QTF proposal has no selected positions for critic review.")

    observations: list[CriticAgentObservation] = []
    diagnostics: list[str] = []
    for symbol in selected:
        blinded = extract_blinded_critic_payload(symbol, qtf, fundamental, technical)
        input_hash = canonical_hash(blinded)
        if not blinded:
            diagnostics.append(f"Critic input unavailable for selected candidate {symbol}; neutral fallback used.")
            observations.append(
                CriticAgentObservation(
                    symbol=symbol,
                    status="missing_data",
                    blinded_input_hash=input_hash,
                    blinded_input={},
                    assessment=neutral_assessment(),
                )
            )
            continue
        try:
            result = provider.assess(
                blinded_payload=blinded,
                model=model,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Critic provider failed for blinded candidate {symbol}: {type(exc).__name__}: {exc}"
            ) from exc
        observations.append(
            CriticAgentObservation(
                symbol=symbol,
                status="ok",
                blinded_input_hash=input_hash,
                blinded_input=blinded,
                assessment=result.assessment,
                response_id=result.response_id,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
            )
        )

    return CriticAgentArtifact(
        source_snapshot_id=qtf.source_snapshot_id,
        generated_at=datetime.now(timezone.utc),
        provider=provider.provider_name,
        model=model,
        reasoning_effort=reasoning_effort,
        prompt_version=PROMPT_VERSION,
        prompt_hash=PROMPT_HASH,
        source_qtf_schema=qtf.schema_version,
        candidate_symbols=selected,
        observations=observations,
        diagnostics=diagnostics,
    )


def critic_effective_risk(assessment: CriticAssessment) -> float:
    raw = statistics.fmean(
        [assessment.contradiction_risk, assessment.fragility_risk, assessment.missing_evidence_risk]
    )
    return raw * assessment.confidence


def build_qtfc_proposal(
    qtf: MultiFactorProposal,
    critic: CriticAgentArtifact,
    *,
    max_reduction: float = 0.50,
    veto_threshold: float = 0.80,
) -> CriticAugmentedProposal:
    if critic.source_snapshot_id != qtf.source_snapshot_id:
        raise ValueError("Critic artifact and QTF proposal snapshot IDs do not match.")
    if critic.execution_intent != "research_only" or qtf.execution_intent != "research_only":
        raise ValueError("QTF and critic artifacts must be research_only.")
    if not 0.0 <= max_reduction <= 1.0:
        raise ValueError("max_reduction must be in [0, 1].")
    if not 0.0 <= veto_threshold <= 1.0:
        raise ValueError("veto_threshold must be in [0, 1].")
    qtf_symbols = [p.symbol for p in qtf.positions]
    if critic.candidate_symbols != qtf_symbols:
        raise ValueError("Critic candidate set/order must exactly match selected QTF positions.")

    by_symbol = {row.symbol: row.assessment for row in critic.observations if row.assessment is not None}
    positions: list[CriticAugmentedPosition] = []
    adjusted_positions = []
    total = 0.0
    for original in qtf.positions:
        assessment = by_symbol.get(original.symbol)
        if assessment is None:
            raise ValueError(f"Missing critic assessment for selected QTF position {original.symbol}.")
        effective = critic_effective_risk(assessment)
        veto = bool(assessment.veto_recommended and effective >= veto_threshold)
        multiplier = 0.0 if veto else max(0.0, min(1.0, 1.0 - max_reduction * effective))
        adjusted = original.target_weight * multiplier
        if adjusted > original.target_weight + 1e-12:
            raise AssertionError("Critic invariant violated: adjusted exposure exceeds original exposure.")
        total += adjusted
        positions.append(
            CriticAugmentedPosition(
                symbol=original.symbol,
                rank=original.rank,
                qtf_score=original.score,
                original_target_weight=original.target_weight,
                effective_risk=effective,
                exposure_multiplier=multiplier,
                vetoed=veto,
                adjusted_target_weight=adjusted,
            )
        )
        if adjusted > 0:
            adjusted_positions.append(
                original.model_copy(update={"target_weight": adjusted})
            )

    return CriticAugmentedProposal(
        source_snapshot_id=qtf.source_snapshot_id,
        source_qtf_schema=qtf.schema_version,
        source_critic_schema=critic.schema_version,
        source_qtf_artifact_hash=critic.source_qtf_artifact_hash,
        generated_at=datetime.now(timezone.utc),
        critic_prompt_version=critic.prompt_version,
        critic_prompt_hash=critic.prompt_hash,
        critic_provider=critic.provider,
        critic_model=critic.model,
        llm_input_tokens=sum(row.input_tokens or 0 for row in critic.observations),
        llm_output_tokens=sum(row.output_tokens or 0 for row in critic.observations),
        max_reduction=max_reduction,
        veto_threshold=veto_threshold,
        original_gross_exposure=qtf.gross_exposure,
        gross_exposure=total,
        cash_weight=1.0 - total,
        critic_positions=positions,
        positions=adjusted_positions,
        diagnostics=list(critic.diagnostics),
    )
