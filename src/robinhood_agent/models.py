from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, computed_field


class ToolDescriptor(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ToolObservation(BaseModel):
    tool_name: str
    status: Literal["ok", "error", "skipped_required_args", "unavailable"]
    request_args: dict[str, Any] = Field(default_factory=dict)
    response: Any | None = None
    error: str | None = None


class AccountState(BaseModel):
    """Normalized account identity and access state from get_accounts."""

    model_config = ConfigDict(extra="allow")

    account_number: str
    rhs_account_number: str | None = None
    brokerage_account_type: str | None = None
    type: str | None = None
    nickname: str | None = None
    is_default: bool = False
    agentic_allowed: bool = False
    management_type: str | None = None
    state: str | None = None
    deactivated: bool = False
    permanently_deactivated: bool = False

    @computed_field
    @property
    def masked_account_number(self) -> str:
        return mask_identifier(self.account_number)

    @computed_field
    @property
    def display_name(self) -> str:
        return self.nickname or self.brokerage_account_type or "brokerage"

    @property
    def is_active(self) -> bool:
        return self.state == "active" and not self.deactivated and not self.permanently_deactivated


def mask_identifier(value: str | None) -> str:
    if not value:
        return "N/A"
    if len(value) <= 4:
        return "•" * len(value)
    return "•" * (len(value) - 4) + value[-4:]


class SnapshotContext(BaseModel):
    selected_account: AccountState | None = None
    requested_symbols: list[str] = Field(default_factory=list)
    benchmark_symbols: list[str] = Field(default_factory=list)
    history_days: int | None = None


class RobinhoodSnapshot(BaseModel):
    schema_version: Literal["0.2"] = "0.2"
    snapshot_id: UUID
    captured_at: datetime
    mcp_url: str
    access_mode: Literal["read_only"] = "read_only"
    context: SnapshotContext = Field(default_factory=SnapshotContext)
    tool_catalog: list[ToolDescriptor]
    observations: dict[str, ToolObservation]


class PortfolioState(BaseModel):
    """Best-effort typed view of the frozen get_portfolio payload; raw_data is retained."""
    total_value: float | None = None
    equity_value: float | None = None
    cash: float | None = None
    buying_power: float | None = None
    raw_data: dict[str, Any] = Field(default_factory=dict)


class PositionState(BaseModel):
    """Best-effort typed view of one frozen get_equity_positions row."""
    symbol: str
    quantity: float
    average_cost: float | None = None
    raw_data: dict[str, Any] = Field(default_factory=dict)


class AccountDataArtifact(BaseModel):
    schema_version: Literal["0.4-account-data"] = "0.4-account-data"
    source_snapshot_id: UUID
    generated_at: datetime
    portfolio: PortfolioState | None = None
    positions: list[PositionState] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class HistoricalBar(BaseModel):
    timestamp: datetime
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float
    volume: float | None = None
    interpolated: bool = False


class EquityFeatures(BaseModel):
    symbol: str
    as_of: datetime
    bar_count: int
    close: float
    return_5d: float | None = None
    return_20d: float | None = None
    return_60d: float | None = None
    realized_vol_20d: float | None = None
    sma_20: float | None = None
    sma_50: float | None = None
    rsi_14: float | None = None
    volume_zscore_20d: float | None = None
    latest_volume: float | None = None
    warnings: list[str] = Field(default_factory=list)


class FeatureArtifact(BaseModel):
    schema_version: Literal["0.3-features"] = "0.3-features"
    source_snapshot_id: UUID
    source_snapshot_path: str | None = None
    generated_at: datetime
    methodology: dict[str, Any] = Field(
        default_factory=lambda: {
            "prices": "daily regular-hours split-adjusted OHLCV captured by v0.2",
            "returns": "close_t / close_(t-N) - 1 over trading bars",
            "realized_vol_20d": "sample stdev of 20 daily log returns * sqrt(252)",
            "rsi_14": "Wilder smoothing",
            "volume_zscore_20d": "latest volume vs prior 20 non-null daily volumes",
            "interpolated_bars": "excluded",
        }
    )
    features: dict[str, EquityFeatures] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)


class BaselineScore(BaseModel):
    symbol: str
    score: float
    z_return_20d: float
    z_return_60d: float
    z_realized_vol_20d: float


class BaselinePosition(BaseModel):
    symbol: str
    target_weight: float
    rank: int
    score: float


class BaselineProposal(BaseModel):
    schema_version: Literal["0.4-baseline"] = "0.4-baseline"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    source_feature_schema: str
    generated_at: datetime
    score_formula: str
    top_k: int
    requested_gross_exposure: float
    max_position_weight: float
    gross_exposure: float
    cash_weight: float
    eligible_symbols: int
    excluded_symbols: list[str] = Field(default_factory=list)
    eligibility_diagnostics: dict[str, list[str]] = Field(default_factory=dict)
    scores: list[BaselineScore] = Field(default_factory=list)
    positions: list[BaselinePosition] = Field(default_factory=list)


class FundamentalAssessment(BaseModel):
    """Structured, blinded LLM assessment of frozen fundamental evidence only."""

    growth_score: float = Field(ge=0.0, le=1.0)
    profitability_score: float = Field(ge=0.0, le=1.0)
    valuation_score: float = Field(ge=0.0, le=1.0)
    earnings_score: float = Field(ge=0.0, le=1.0)
    trend_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    data_sufficiency: Literal["low", "medium", "high"]
    positive_evidence: list[str] = Field(max_length=5)
    negative_evidence: list[str] = Field(max_length=5)
    missing_evidence: list[str] = Field(max_length=5)
    summary: str = Field(max_length=600)


class FundamentalAgentObservation(BaseModel):
    symbol: str
    status: Literal["ok", "missing_data", "error"]
    blinded_input_hash: str
    blinded_input: dict[str, Any] = Field(default_factory=dict)
    assessment: FundamentalAssessment | None = None
    response_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


class FundamentalAgentArtifact(BaseModel):
    schema_version: Literal["0.5-fundamental-agent"] = "0.5-fundamental-agent"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    generated_at: datetime
    provider: str
    model: str
    reasoning_effort: str
    prompt_version: str
    prompt_hash: str
    candidate_k: int
    candidate_symbols: list[str] = Field(default_factory=list)
    observations: list[FundamentalAgentObservation] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class QFScore(BaseModel):
    symbol: str
    quant_score: float
    fundamental_score: float
    fundamental_confidence: float
    z_quant_score: float
    z_fundamental_score: float
    combined_score: float


class FundamentalAugmentedProposal(BaseModel):
    schema_version: Literal["0.5-qf"] = "0.5-qf"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    source_feature_schema: str
    source_agent_schema: str
    generated_at: datetime
    score_formula: str
    prompt_version: str
    prompt_hash: str
    provider: str
    model: str
    llm_input_tokens: int
    llm_output_tokens: int
    candidate_k: int
    top_k: int
    fundamental_weight: float
    requested_gross_exposure: float
    max_position_weight: float
    gross_exposure: float
    cash_weight: float
    scores: list[QFScore] = Field(default_factory=list)
    positions: list[BaselinePosition] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class TechnicalAssessment(BaseModel):
    """Structured, blinded LLM assessment of dimensionless technical evidence only."""

    trend_strength_score: float = Field(ge=0.0, le=1.0)
    momentum_consistency_score: float = Field(ge=0.0, le=1.0)
    participation_score: float = Field(ge=0.0, le=1.0)
    volatility_quality_score: float = Field(ge=0.0, le=1.0)
    extension_quality_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    data_sufficiency: Literal["low", "medium", "high"]
    positive_evidence: list[str] = Field(max_length=5)
    negative_evidence: list[str] = Field(max_length=5)
    missing_evidence: list[str] = Field(max_length=5)
    summary: str = Field(max_length=600)


class TechnicalAgentObservation(BaseModel):
    symbol: str
    status: Literal["ok", "missing_data", "error"]
    blinded_input_hash: str
    blinded_input: dict[str, Any] = Field(default_factory=dict)
    assessment: TechnicalAssessment | None = None
    response_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


class TechnicalAgentArtifact(BaseModel):
    schema_version: Literal["0.6-technical-agent"] = "0.6-technical-agent"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    generated_at: datetime
    provider: str
    model: str
    reasoning_effort: str
    prompt_version: str
    prompt_hash: str
    candidate_k: int
    candidate_symbols: list[str] = Field(default_factory=list)
    observations: list[TechnicalAgentObservation] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class QTScore(BaseModel):
    symbol: str
    quant_score: float
    technical_score: float
    technical_confidence: float
    z_quant_score: float
    z_technical_score: float
    combined_score: float


class TechnicalAugmentedProposal(BaseModel):
    schema_version: Literal["0.6-qt"] = "0.6-qt"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    source_feature_schema: str
    source_agent_schema: str
    generated_at: datetime
    score_formula: str
    prompt_version: str
    prompt_hash: str
    provider: str
    model: str
    llm_input_tokens: int
    llm_output_tokens: int
    candidate_k: int
    top_k: int
    technical_weight: float
    requested_gross_exposure: float
    max_position_weight: float
    gross_exposure: float
    cash_weight: float
    scores: list[QTScore] = Field(default_factory=list)
    positions: list[BaselinePosition] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class QTFScore(BaseModel):
    symbol: str
    quant_score: float
    fundamental_score: float
    technical_score: float
    fundamental_confidence: float
    technical_confidence: float
    z_quant_score: float
    z_fundamental_score: float
    z_technical_score: float
    combined_score: float


class MultiFactorProposal(BaseModel):
    schema_version: Literal["0.6-qtf"] = "0.6-qtf"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    source_feature_schema: str
    source_fundamental_agent_schema: str
    source_technical_agent_schema: str
    generated_at: datetime
    score_formula: str
    fundamental_prompt_version: str
    fundamental_prompt_hash: str
    technical_prompt_version: str
    technical_prompt_hash: str
    fundamental_provider: str
    technical_provider: str
    fundamental_model: str
    technical_model: str
    llm_input_tokens: int
    llm_output_tokens: int
    candidate_k: int
    top_k: int
    quant_weight: float
    fundamental_weight: float
    technical_weight: float
    requested_gross_exposure: float
    max_position_weight: float
    gross_exposure: float
    cash_weight: float
    scores: list[QTFScore] = Field(default_factory=list)
    positions: list[BaselinePosition] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class CriticAssessment(BaseModel):
    """Adversarial adverse-risk assessment; it cannot create positive exposure."""

    contradiction_risk: float = Field(ge=0.0, le=1.0)
    fragility_risk: float = Field(ge=0.0, le=1.0)
    missing_evidence_risk: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    veto_recommended: bool
    concerns: list[str] = Field(max_length=5)
    counterevidence: list[str] = Field(max_length=5)
    missing_evidence: list[str] = Field(max_length=5)
    summary: str = Field(max_length=600)


class CriticAgentObservation(BaseModel):
    symbol: str
    status: Literal["ok", "missing_data", "error"]
    blinded_input_hash: str
    blinded_input: dict[str, Any] = Field(default_factory=dict)
    assessment: CriticAssessment | None = None
    response_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


class CriticAgentArtifact(BaseModel):
    schema_version: Literal["0.7-critic-agent"] = "0.7-critic-agent"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    generated_at: datetime
    provider: str
    model: str
    reasoning_effort: str
    prompt_version: str
    prompt_hash: str
    source_qtf_schema: str
    source_qtf_artifact_hash: str | None = None
    source_fundamental_artifact_hash: str | None = None
    source_technical_artifact_hash: str | None = None
    candidate_symbols: list[str] = Field(default_factory=list)
    observations: list[CriticAgentObservation] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class CriticAugmentedPosition(BaseModel):
    symbol: str
    rank: int
    qtf_score: float
    original_target_weight: float
    effective_risk: float = Field(ge=0.0, le=1.0)
    exposure_multiplier: float = Field(ge=0.0, le=1.0)
    vetoed: bool
    adjusted_target_weight: float = Field(ge=0.0, le=1.0)


class CriticAugmentedProposal(BaseModel):
    schema_version: Literal["0.7-qtfc"] = "0.7-qtfc"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    source_qtf_schema: str
    source_critic_schema: str
    source_qtf_artifact_hash: str | None = None
    generated_at: datetime
    critic_prompt_version: str
    critic_prompt_hash: str
    critic_provider: str
    critic_model: str
    llm_input_tokens: int
    llm_output_tokens: int
    max_reduction: float
    veto_threshold: float
    original_gross_exposure: float
    gross_exposure: float
    cash_weight: float
    critic_positions: list[CriticAugmentedPosition] = Field(default_factory=list)
    positions: list[BaselinePosition] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class ExposureMatchedProposal(BaseModel):
    """Deterministic exposure-matched QTF control with no critic cross-sectional information."""

    schema_version: Literal["0.8-qtf-scaled"] = "0.8-qtf-scaled"
    execution_intent: Literal["research_only"] = "research_only"
    source_snapshot_id: UUID
    source_qtf_schema: str
    source_qtfc_schema: str
    source_qtf_artifact_hash: str | None = None
    source_qtfc_artifact_hash: str | None = None
    generated_at: datetime
    original_gross_exposure: float
    matched_gross_exposure: float
    scale_factor: float = Field(ge=0.0, le=1.0)
    gross_exposure: float
    cash_weight: float
    positions: list[BaselinePosition] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class QuoteMark(BaseModel):
    symbol: str
    as_of: datetime | None = None
    mark: float
    bid: float | None = None
    ask: float | None = None
    last_trade: float | None = None
    source: str


class ShadowPosition(BaseModel):
    symbol: str
    quantity: float
    average_cost: float


class ShadowFill(BaseModel):
    schema_version: Literal["0.4-shadow-fill"] = "0.4-shadow-fill"
    fill_id: UUID
    source_snapshot_id: UUID
    timestamp: datetime
    symbol: str
    side: Literal["buy", "sell"]
    quantity: float
    mark_price: float
    reference_price: float
    fill_price: float
    price_source: str
    gross_notional: float
    spread_cost: float
    slippage_cost: float
    fee: float
    cash_change: float


class ShadowHoldingMark(BaseModel):
    symbol: str
    quantity: float
    average_cost: float
    mark_price: float
    price_source: str
    market_value: float
    weight: float


class ShadowState(BaseModel):
    schema_version: Literal["0.4-shadow-state"] = "0.4-shadow-state"
    portfolio_name: str
    created_at: datetime
    updated_at: datetime
    initial_cash: float
    cash: float
    positions: dict[str, ShadowPosition] = Field(default_factory=dict)
    benchmark_symbol: str = "SPY"
    benchmark_units: float | None = None
    last_snapshot_id: UUID | None = None
    last_nav: float | None = None


class ShadowLedgerEntry(BaseModel):
    schema_version: Literal["0.4-shadow-ledger"] = "0.4-shadow-ledger"
    portfolio_name: str
    source_snapshot_id: UUID
    observed_at: datetime
    pre_trade_nav: float
    post_trade_nav: float
    cash: float
    holdings: list[ShadowHoldingMark] = Field(default_factory=list)
    gross_exposure: float
    gross_traded_notional: float
    turnover: float
    one_way_turnover: float
    spread_cost: float
    slippage_cost: float
    fees: float
    fill_count: int
    portfolio_period_return: float | None = None
    benchmark_symbol: str | None = None
    benchmark_price: float | None = None
    benchmark_nav: float | None = None
    benchmark_period_return: float | None = None
    diagnostics: list[str] = Field(default_factory=list)


class ShadowComparisonReport(BaseModel):
    schema_version: Literal["0.5-shadow-comparison"] = "0.5-shadow-comparison"
    left_name: str
    right_name: str
    common_snapshots: int
    left_entries: int
    right_entries: int
    left_total_return: float | None = None
    right_total_return: float | None = None
    delta_total_return: float | None = None
    left_sharpe: float | None = None
    right_sharpe: float | None = None
    delta_sharpe: float | None = None
    left_max_drawdown: float | None = None
    right_max_drawdown: float | None = None
    delta_max_drawdown: float | None = None
    mean_paired_period_return_delta: float | None = None
    right_period_win_rate: float | None = None
    diagnostics: list[str] = Field(default_factory=list)


class PerformanceReport(BaseModel):
    schema_version: Literal["0.4-performance"] = "0.4-performance"
    portfolio_name: str
    benchmark_symbol: str | None = None
    entries: int
    start_at: datetime | None = None
    end_at: datetime | None = None
    total_return: float | None = None
    annualized_return: float | None = None
    annualized_volatility: float | None = None
    sharpe: float | None = None
    sortino: float | None = None
    max_drawdown: float | None = None
    benchmark_total_return: float | None = None
    excess_total_return: float | None = None
    total_turnover: float = 0.0
    average_turnover: float = 0.0
    total_spread_cost: float = 0.0
    total_slippage_cost: float = 0.0
    total_fees: float = 0.0
    diagnostics: list[str] = Field(default_factory=list)
