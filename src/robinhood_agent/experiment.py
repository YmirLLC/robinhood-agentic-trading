from __future__ import annotations

import hashlib
import json
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field, model_validator

from .models import (
    BaselinePosition,
    BaselineProposal,
    CriticAugmentedProposal,
    ExposureMatchedProposal,
    FeatureArtifact,
    MultiFactorProposal,
)


class DecisionTimeConfig(BaseModel):
    timezone: str = "America/New_York"
    local_time: str = "16:15"
    tolerance_minutes: int = Field(default=30, ge=0, le=180)


class PortfolioConfig(BaseModel):
    top_k: int = Field(default=5, ge=1)
    gross_exposure: float = Field(default=0.25, gt=0.0, le=1.0)
    max_position_weight: float = Field(default=0.05, gt=0.0, le=1.0)
    initial_cash: float = Field(default=100_000.0, gt=0.0)


class ExecutionConfig(BaseModel):
    slippage_bps: float = Field(default=2.0, ge=0.0)
    fee_bps: float = Field(default=0.0, ge=0.0)
    min_trade_notional: float = Field(default=1.0, ge=0.0)


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-5.6-terra"
    reasoning: Literal["none", "low", "medium", "high", "xhigh", "max"] = "low"


class FactorConfig(BaseModel):
    qf_fundamental_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    qt_technical_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    qtf_quant_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    qtf_fundamental_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    qtf_technical_weight: float = Field(default=0.25, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_qtf_sum(self) -> "FactorConfig":
        total = self.qtf_quant_weight + self.qtf_fundamental_weight + self.qtf_technical_weight
        if abs(total - 1.0) > 1e-9:
            raise ValueError("QTF weights must sum to exactly 1.0")
        return self


class CriticConfig(BaseModel):
    max_reduction: float = Field(default=0.50, ge=0.0, le=1.0)
    veto_threshold: float = Field(default=0.80, ge=0.0, le=1.0)


class OutcomeConfig(BaseModel):
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 10, 20])

    @model_validator(mode="after")
    def validate_horizons(self) -> "OutcomeConfig":
        cleaned = sorted(set(self.horizons))
        if not cleaned or any(value < 1 for value in cleaned):
            raise ValueError("outcome horizons must be positive trading-bar counts")
        self.horizons = cleaned
        return self


class StatisticsConfig(BaseModel):
    hac_lags: int = Field(default=5, ge=0, le=60)
    bootstrap_block_length: int = Field(default=5, ge=1, le=60)
    bootstrap_resamples: int = Field(default=2000, ge=100, le=100_000)
    bootstrap_seed: int = 20260811


class ArmNames(BaseModel):
    q: str = "momentum_v1"
    qf: str = "qf_v1"
    qt: str = "qt_v1"
    qtf: str = "qtf_v1"
    qtf_scaled: str = "qtf_scaled_v1"
    qtfc: str = "qtfc_v1"


class ExperimentManifest(BaseModel):
    schema_version: Literal["0.8-manifest"] = "0.8-manifest"
    experiment_id: str = "primary_v1"
    universe: list[str]
    benchmark: str = "SPY"
    history_days: int = Field(default=180, ge=61, le=3650)
    candidate_k: int = Field(default=10, ge=2)
    decision_time: DecisionTimeConfig = Field(default_factory=DecisionTimeConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    factors: FactorConfig = Field(default_factory=FactorConfig)
    critic: CriticConfig = Field(default_factory=CriticConfig)
    outcomes: OutcomeConfig = Field(default_factory=OutcomeConfig)
    statistics: StatisticsConfig = Field(default_factory=StatisticsConfig)
    arms: ArmNames = Field(default_factory=ArmNames)

    @model_validator(mode="after")
    def normalize_universe(self) -> "ExperimentManifest":
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in self.universe:
            symbol = str(raw).strip().upper()
            if symbol and symbol not in seen:
                normalized.append(symbol)
                seen.add(symbol)
        if len(normalized) < 2:
            raise ValueError("manifest universe must contain at least two unique symbols")
        benchmark = self.benchmark.strip().upper()
        if not benchmark:
            raise ValueError("benchmark must not be empty")
        if benchmark in seen:
            raise ValueError("benchmark must not appear in strategy universe")
        self.universe = normalized
        self.benchmark = benchmark
        if self.candidate_k > len(normalized):
            self.candidate_k = len(normalized)
        return self

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)

    @property
    def manifest_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_manifest(path: Path) -> ExperimentManifest:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Experiment manifest root must be a mapping.")
    return ExperimentManifest.model_validate(payload)


def save_manifest(manifest: ExperimentManifest, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(manifest.canonical_dict(), sort_keys=False),
        encoding="utf-8",
    )
    return path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_exposure_matched_proposal(
    qtf: MultiFactorProposal,
    qtfc: CriticAugmentedProposal,
    *,
    source_qtf_artifact_hash: str | None = None,
    source_qtfc_artifact_hash: str | None = None,
) -> ExposureMatchedProposal:
    if qtf.source_snapshot_id != qtfc.source_snapshot_id:
        raise ValueError("QTF and QTFC snapshot IDs must match for exposure matching.")
    if qtf.execution_intent != "research_only" or qtfc.execution_intent != "research_only":
        raise ValueError("Exposure matching only accepts research_only proposals.")
    if qtf.gross_exposure <= 0:
        raise ValueError("QTF gross exposure must be positive.")
    if qtfc.gross_exposure > qtf.gross_exposure + 1e-12:
        raise ValueError("QTFC gross exposure cannot exceed source QTF gross exposure.")

    scale = qtfc.gross_exposure / qtf.gross_exposure
    positions = [
        BaselinePosition(
            symbol=row.symbol,
            rank=row.rank,
            score=row.score,
            target_weight=row.target_weight * scale,
        )
        for row in qtf.positions
        if row.target_weight * scale > 0
    ]
    gross = sum(row.target_weight for row in positions)
    if abs(gross - qtfc.gross_exposure) > 1e-9:
        raise AssertionError("Exposure-matched proposal failed gross-exposure invariant.")

    return ExposureMatchedProposal(
        source_snapshot_id=qtf.source_snapshot_id,
        source_qtf_schema=qtf.schema_version,
        source_qtfc_schema=qtfc.schema_version,
        source_qtf_artifact_hash=source_qtf_artifact_hash,
        source_qtfc_artifact_hash=source_qtfc_artifact_hash,
        generated_at=datetime.now(timezone.utc),
        original_gross_exposure=qtf.gross_exposure,
        matched_gross_exposure=qtfc.gross_exposure,
        scale_factor=scale,
        gross_exposure=gross,
        cash_weight=1.0 - gross,
        positions=positions,
        diagnostics=[
            "All source QTF weights were multiplied by one common scale factor; no critic cross-sectional information was used."
        ],
    )


class UniverseCoverage(BaseModel):
    schema_version: Literal["0.8-universe-coverage"] = "0.8-universe-coverage"
    requested: list[str]
    observed_features: list[str]
    quant_eligible: list[str]
    candidates: list[str]
    excluded: dict[str, list[str]] = Field(default_factory=dict)


def build_universe_coverage(
    manifest: ExperimentManifest,
    features: FeatureArtifact,
    baseline: BaselineProposal,
    candidate_symbols: list[str],
) -> UniverseCoverage:
    observed = set(features.features)
    eligible = {
        symbol
        for symbol, reasons in baseline.eligibility_diagnostics.items()
        if not reasons and symbol not in baseline.excluded_symbols
    }
    excluded: dict[str, list[str]] = {}
    for symbol in manifest.universe:
        reasons: list[str] = []
        if symbol not in observed:
            reasons.append("no_parseable_historical_features")
        else:
            reasons.extend(baseline.eligibility_diagnostics.get(symbol, []))
        if symbol in eligible and symbol not in candidate_symbols:
            reasons.append("eligible_but_outside_candidate_k")
        if reasons:
            excluded[symbol] = reasons
    return UniverseCoverage(
        requested=list(manifest.universe),
        observed_features=sorted(observed & set(manifest.universe)),
        quant_eligible=sorted(eligible & set(manifest.universe)),
        candidates=list(candidate_symbols),
        excluded=excluded,
    )


def decision_window_diagnostic(captured_at: datetime, config: DecisionTimeConfig) -> str | None:
    try:
        tz = ZoneInfo(config.timezone)
        hours, minutes = [int(part) for part in config.local_time.split(":", 1)]
        target_clock = time(hours, minutes)
    except Exception as exc:
        raise ValueError(f"Invalid decision-time configuration: {exc}") from exc
    local = captured_at.astimezone(tz)
    target = local.replace(
        hour=target_clock.hour,
        minute=target_clock.minute,
        second=0,
        microsecond=0,
    )
    delta_minutes = abs((local - target).total_seconds()) / 60.0
    if delta_minutes <= config.tolerance_minutes:
        return None
    return (
        f"Snapshot captured at {local.isoformat()} is {delta_minutes:.1f} minutes from manifest "
        f"decision time {config.local_time} {config.timezone} (tolerance {config.tolerance_minutes}m)."
    )


class ResearchCycleArtifact(BaseModel):
    schema_version: Literal["0.8-research-cycle"] = "0.8-research-cycle"
    experiment_id: str
    manifest_hash: str
    manifest_path: str
    source_snapshot_id: str
    source_snapshot_path: str
    source_snapshot_hash: str
    generated_at: datetime
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    shadow_arms: dict[str, str] = Field(default_factory=dict)
    universe_coverage: UniverseCoverage
    diagnostics: list[str] = Field(default_factory=list)
