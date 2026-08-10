from __future__ import annotations

import asyncio

import typer

from .config import load_settings
from .mcp_client import RobinhoodMCPClient
from .permissions import READ_ONLY_ALLOWLIST
from .snapshot import capture_snapshot

app = typer.Typer(
    no_args_is_help=True,
    help="Read-first Robinhood Agentic Trading research CLI.",
)


@app.command()
def doctor() -> None:
    """Show local configuration without contacting Robinhood."""
    settings = load_settings()
    typer.echo(f"MCP endpoint : {settings.robinhood_mcp_url}")
    typer.echo(f"OAuth store  : {settings.oauth_store}")
    typer.echo(f"Snapshot dir : {settings.snapshot_dir}")
    typer.echo("Execution    : DISABLED (v0.1 read-only)")


@app.command("tools")
def tools_command() -> None:
    """Authenticate and inspect Robinhood's live MCP tool schemas."""

    async def run() -> None:
        settings = load_settings()
        client = RobinhoodMCPClient(settings)
        tools = await client.list_tools()
        for tool in sorted(tools, key=lambda item: item.name):
            safety = "READ" if tool.name in READ_ONLY_ALLOWLIST else "BLOCKED"
            required = tool.input_schema.get("required", [])
            typer.echo(f"[{safety:7}] {tool.name:36} required={required}")

    asyncio.run(run())


@app.command()
def snapshot() -> None:
    """Capture a read-only portfolio/account snapshot from Robinhood MCP."""

    async def run() -> None:
        settings = load_settings()
        snapshot_obj, path = await capture_snapshot(settings)
        ok = sum(obs.status == "ok" for obs in snapshot_obj.observations.values())
        skipped = sum(obs.status == "skipped_required_args" for obs in snapshot_obj.observations.values())
        errors = sum(obs.status == "error" for obs in snapshot_obj.observations.values())
        typer.echo(f"Snapshot: {snapshot_obj.snapshot_id}")
        typer.echo(f"Saved   : {path}")
        typer.echo(f"Tools   : ok={ok}, skipped={skipped}, errors={errors}")
        typer.echo("Execution remains disabled.")

    asyncio.run(run())


if __name__ == "__main__":
    app()
