from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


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


class RobinhoodSnapshot(BaseModel):
    schema_version: Literal["0.1"] = "0.1"
    snapshot_id: UUID
    captured_at: datetime
    mcp_url: str
    access_mode: Literal["read_only"] = "read_only"
    tool_catalog: list[ToolDescriptor]
    observations: dict[str, ToolObservation]
