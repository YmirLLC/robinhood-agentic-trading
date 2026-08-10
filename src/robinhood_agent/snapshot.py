from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .config import Settings
from .mcp_client import RobinhoodMCPClient, _jsonable
from .models import RobinhoodSnapshot, ToolDescriptor, ToolObservation
from .permissions import DEFAULT_SNAPSHOT_TOOLS, READ_ONLY_ALLOWLIST


def _required_args(tool: ToolDescriptor) -> list[str]:
    required = tool.input_schema.get("required", [])
    return list(required) if isinstance(required, list) else []


async def capture_snapshot(settings: Settings) -> tuple[RobinhoodSnapshot, Path]:
    client_wrapper = RobinhoodMCPClient(settings)

    # Use one MCP session for the entire snapshot so all observations are captured
    # as close together in time as practical.
    async with client_wrapper.session() as client:
        tools_result = await client.list_tools()
        catalog: list[ToolDescriptor] = []
        for tool in tools_result.tools:
            raw = _jsonable(tool)
            schema = raw.get("inputSchema") or raw.get("input_schema") or {}
            descriptor = ToolDescriptor(
                name=raw["name"],
                description=raw.get("description"),
                input_schema=schema,
            )
            catalog.append(descriptor)

        descriptor_by_name = {tool.name: tool for tool in catalog}
        observations: dict[str, ToolObservation] = {}

        for name in DEFAULT_SNAPSHOT_TOOLS:
            if name not in READ_ONLY_ALLOWLIST:
                raise RuntimeError(f"Unsafe snapshot configuration: {name}")

            descriptor = descriptor_by_name.get(name)
            if descriptor is None:
                observations[name] = ToolObservation(tool_name=name, status="unavailable")
                continue

            required = _required_args(descriptor)
            if required:
                observations[name] = ToolObservation(
                    tool_name=name,
                    status="skipped_required_args",
                    error=f"Runtime tool schema requires arguments: {required}",
                )
                continue

            try:
                result = await client.call_tool(name, {})
                observations[name] = ToolObservation(
                    tool_name=name,
                    status="ok",
                    request_args={},
                    response=_jsonable(result),
                )
            except Exception as exc:  # fail-soft per observation; snapshot still records the failure
                observations[name] = ToolObservation(
                    tool_name=name,
                    status="error",
                    request_args={},
                    error=f"{type(exc).__name__}: {exc}",
                )

    captured_at = datetime.now(timezone.utc)
    snapshot = RobinhoodSnapshot(
        snapshot_id=uuid4(),
        captured_at=captured_at,
        mcp_url=settings.robinhood_mcp_url,
        tool_catalog=catalog,
        observations=observations,
    )

    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
    stamp = captured_at.strftime("%Y%m%dT%H%M%S.%fZ")
    path = settings.snapshot_dir / f"{stamp}_{snapshot.snapshot_id}.json"
    path.write_text(
        json.dumps(snapshot.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return snapshot, path
