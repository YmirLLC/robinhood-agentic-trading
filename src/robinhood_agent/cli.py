from __future__ import annotations

import asyncio

import typer

from .account import parse_accounts
from .config import load_settings
from .market import normalize_symbols
from .mcp_client import RobinhoodMCPClient, _jsonable
from .models import mask_identifier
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
    configured = mask_identifier(settings.account_number) if settings.account_number else "auto"
    typer.echo(f"Account      : {configured}")
    typer.echo("Execution    : DISABLED (v0.2 read-only)")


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


@app.command("accounts")
def accounts_command() -> None:
    """Show brokerage accounts with identifiers masked in terminal output."""

    async def run() -> None:
        settings = load_settings()
        wrapper = RobinhoodMCPClient(settings)
        async with wrapper.session() as client:
            result = await client.call_tool("get_accounts", {})
        accounts = parse_accounts(_jsonable(result))
        if not accounts:
            typer.echo("No brokerage accounts returned.")
            raise typer.Exit(code=1)

        for account in accounts:
            access = "AGENTIC" if account.agentic_allowed else "READ-ONLY"
            default = " default" if account.is_default else ""
            typer.echo(
                f"[{access:9}] {account.display_name:20} "
                f"{account.masked_account_number} {account.type or '-'}{default}"
            )

    asyncio.run(run())


@app.command()
def snapshot(
    symbols: str | None = typer.Option(
        None,
        "--symbols",
        help="Optional comma-separated equities to enrich with quotes/history/fundamentals/earnings.",
    ),
    history_days: int = typer.Option(
        120,
        "--history-days",
        min=1,
        help="Calendar-day lookback for daily split-adjusted OHLCV when --symbols is used.",
    ),
) -> None:
    """Capture a read-only account snapshot and optional market-data slice."""

    async def run() -> None:
        settings = load_settings()
        requested_symbols = normalize_symbols(symbols)
        snapshot_obj, path = await capture_snapshot(
            settings,
            symbols=requested_symbols,
            history_days=history_days,
        )
        ok = sum(obs.status == "ok" for obs in snapshot_obj.observations.values())
        skipped = sum(
            obs.status == "skipped_required_args" for obs in snapshot_obj.observations.values()
        )
        errors = sum(obs.status == "error" for obs in snapshot_obj.observations.values())
        account = snapshot_obj.context.selected_account

        typer.echo(f"Snapshot: {snapshot_obj.snapshot_id}")
        typer.echo(f"Saved   : {path}")
        if account is not None:
            typer.echo(f"Account : {account.display_name} ({account.masked_account_number})")
        if requested_symbols:
            typer.echo(f"Symbols : {', '.join(requested_symbols)}")
        typer.echo(f"Tools   : ok={ok}, skipped={skipped}, errors={errors}")
        typer.echo("Execution remains disabled.")

    asyncio.run(run())


if __name__ == "__main__":
    app()
