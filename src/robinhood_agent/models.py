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
