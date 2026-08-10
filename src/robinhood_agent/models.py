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
    """Normalized account identity and access state from get_accounts.

    Full account identifiers are needed in-memory for MCP calls, but snapshots are
    redacted before persistence. Do not print this model directly in user-facing CLI
    output; use masked_account_number.
    """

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
        return (
            self.state == "active"
            and not self.deactivated
            and not self.permanently_deactivated
        )


def mask_identifier(value: str | None) -> str:
    if not value:
        return "N/A"
    if len(value) <= 4:
        return "•" * len(value)
    return "•" * (len(value) - 4) + value[-4:]


class SnapshotContext(BaseModel):
    selected_account: AccountState | None = None
    requested_symbols: list[str] = Field(default_factory=list)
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
    schema_version: Literal["0.3-baseline"] = "0.3-baseline"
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
    scores: list[BaselineScore] = Field(default_factory=list)
    positions: list[BaselinePosition] = Field(default_factory=list)
