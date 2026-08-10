from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any, Protocol

from .models import (
    BaselineProposal,
    FeatureArtifact,
    TechnicalAgentArtifact,
    TechnicalAgentObservation,
    TechnicalAssessment,
)


PROMPT_VERSION = "technical_blinded_v1"
DEVELOPER_PROMPT = f"""\
You are a blinded technical-evidence analyst inside a research trading system.
Prompt version: {PROMPT_VERSION}.

You receive one anonymous US equity represented only by frozen, dimensionless numerical features.
Rules:
- Use ONLY the supplied JSON. Do not use model memory about any company, ticker, date, market event,
  price level, or later outcome.
- Do not infer the asset's identity.
- You have no tools and must not request web, broker, news, or external data.
- Do not make a BUY/SELL/HOLD recommendation, target price, expected return, or portfolio weight.
- Score five evidence dimensions from 0.0 (clearly weak) to 1.0 (clearly strong).
- 0.5 is neutral. If evidence for a dimension is missing or ambiguous, use 0.5 and lower confidence.
- trend_strength_score: alignment/strength of medium-term trend evidence.
- momentum_consistency_score: consistency across supplied return horizons; do not reward one isolated jump.
- participation_score: whether relative-volume evidence supports the move; missing volume evidence is neutral.
- volatility_quality_score: higher means the setup has more favorable risk/volatility quality, not simply lower volatility.
- extension_quality_score: higher means momentum is not excessively stretched or reversal-prone based on RSI and
  distance from moving averages; missing extension evidence is neutral.
- Every evidence sentence must be supportable from the supplied JSON. Never invent numeric facts.
- Keep evidence concise. Expose conclusions/evidence only, not private chain-of-thought.
"""
PROMPT_HASH = hashlib.sha256(DEVELOPER_PROMPT.encode("utf-8")).hexdigest()


class TechnicalProviderResult(Protocol):
    assessment: TechnicalAssessment
    response_id: str | None
    input_tokens: int | None
    output_tokens: int | None


class TechnicalProvider(Protocol):
    provider_name: str

    def assess(
        self,
        *,
        blinded_payload: dict[str, Any],
        model: str,
        reasoning_effort: str,
    ) -> TechnicalProviderResult: ...


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _rounded(value: float | None) -> float | None:
    value = _finite(value)
    return None if value is None else round(value, 6)


def extract_blinded_technical_payload(feature) -> tuple[dict[str, Any], list[str]]:
    """Create a dimensionless technical payload with no symbol, date, price, or raw volume."""
    diagnostics: list[str] = []
    evidence: dict[str, float] = {}

    fields = {
        "return_5d": feature.return_5d,
        "return_20d": feature.return_20d,
        "return_60d": feature.return_60d,
        "annualized_volatility_20d": feature.realized_vol_20d,
        "rsi_14": feature.rsi_14,
        "volume_zscore_20d": feature.volume_zscore_20d,
    }
    if feature.sma_20 not in (None, 0) and feature.close > 0:
        fields["price_vs_sma20"] = feature.close / feature.sma_20 - 1.0
    if feature.sma_50 not in (None, 0) and feature.close > 0:
        fields["price_vs_sma50"] = feature.close / feature.sma_50 - 1.0

    for key, value in fields.items():
        cleaned = _rounded(value)
        if cleaned is not None:
            evidence[key] = cleaned

    if not evidence:
        diagnostics.append(f"No blinded dimensionless technical features available for {feature.symbol}.")
        return {}, diagnostics

    return {"asset_id": "ANON_ASSET", "evidence": evidence}, diagnostics


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def neutral_assessment() -> TechnicalAssessment:
    return TechnicalAssessment(
        trend_strength_score=0.5,
        momentum_consistency_score=0.5,
        participation_score=0.5,
        volatility_quality_score=0.5,
        extension_quality_score=0.5,
        confidence=0.0,
        data_sufficiency="low",
        positive_evidence=[],
        negative_evidence=[],
        missing_evidence=["No usable blinded dimensionless technical features."],
        summary="Insufficient point-in-time evidence; neutral scores are used deterministically.",
    )


def run_technical_agent(
    feature_artifact: FeatureArtifact,
    baseline: BaselineProposal,
    provider: TechnicalProvider,
    *,
    model: str,
    reasoning_effort: str,
    candidate_k: int,
) -> TechnicalAgentArtifact:
    if candidate_k < 1:
        raise ValueError("candidate_k must be >= 1")
    if feature_artifact.source_snapshot_id != baseline.source_snapshot_id:
        raise ValueError("Feature artifact and baseline snapshot IDs do not match.")

    candidate_symbols = [item.symbol for item in baseline.scores[:candidate_k]]
    if not candidate_symbols:
        raise ValueError("No quant candidates are available for technical analysis.")

    rows: list[TechnicalAgentObservation] = []
    diagnostics: list[str] = []
    for symbol in candidate_symbols:
        feature = feature_artifact.features.get(symbol)
        if feature is None:
            blinded_payload: dict[str, Any] = {}
            extraction_diagnostics = [f"Feature row missing for {symbol}."]
        else:
            blinded_payload, extraction_diagnostics = extract_blinded_technical_payload(feature)
        diagnostics.extend(extraction_diagnostics)
        input_hash = canonical_hash(blinded_payload)

        if not blinded_payload:
            rows.append(
                TechnicalAgentObservation(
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
                blinded_payload=blinded_payload,
                model=model,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Technical provider failed for blinded candidate {symbol}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        rows.append(
            TechnicalAgentObservation(
                symbol=symbol,
                status="ok",
                blinded_input_hash=input_hash,
                blinded_input=blinded_payload,
                assessment=result.assessment,
                response_id=result.response_id,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
            )
        )

    return TechnicalAgentArtifact(
        source_snapshot_id=feature_artifact.source_snapshot_id,
        generated_at=datetime.now(timezone.utc),
        provider=provider.provider_name,
        model=model,
        reasoning_effort=reasoning_effort,
        prompt_version=PROMPT_VERSION,
        prompt_hash=PROMPT_HASH,
        candidate_k=candidate_k,
        candidate_symbols=candidate_symbols,
        observations=rows,
        diagnostics=diagnostics,
    )
