from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from .account import parse_accounts
from .config import load_settings
from .market import normalize_symbols
from .mcp_client import RobinhoodMCPClient, _jsonable
from .models import mask_identifier
from .permissions import READ_ONLY_ALLOWLIST
from .quant import build_feature_artifact, build_momentum_baseline, load_snapshot, save_json_model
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
    typer.echo("Execution    : DISABLED (v0.3 research-only)")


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


@app.command("features")
def features_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
) -> None:
    """Compute deterministic technical features from a frozen enriched snapshot."""
    settings = load_settings()
    snapshot_payload = load_snapshot(snapshot_path)
    artifact = build_feature_artifact(snapshot_payload, source_path=str(snapshot_path.resolve()))
    output = settings.feature_dir / f"{artifact.source_snapshot_id}.features.json"
    save_json_model(artifact, output)

    typer.echo(f"Features: {artifact.source_snapshot_id}")
    typer.echo(f"Saved   : {output}")
    typer.echo(f"Symbols : {len(artifact.features)}")
    for symbol, feature in sorted(artifact.features.items()):
        r20 = "N/A" if feature.return_20d is None else f"{feature.return_20d:+.2%}"
        r60 = "N/A" if feature.return_60d is None else f"{feature.return_60d:+.2%}"
        vol = "N/A" if feature.realized_vol_20d is None else f"{feature.realized_vol_20d:.2%}"
        typer.echo(
            f"  {symbol:6} bars={feature.bar_count:4d} close={feature.close:10.4f} "
            f"r20={r20:>8} r60={r60:>8} vol20={vol:>8}"
        )
    if artifact.diagnostics:
        typer.echo("Diagnostics:")
        for item in artifact.diagnostics:
            typer.echo(f"  - {item}")
    typer.echo("No orders are generated by this command.")


@app.command("baseline")
def baseline_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    top_k: int = typer.Option(5, "--top-k", min=1),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
) -> None:
    """Create a non-executable deterministic cross-sectional momentum proposal."""
    settings = load_settings()
    snapshot_payload = load_snapshot(snapshot_path)
    artifact = build_feature_artifact(snapshot_payload, source_path=str(snapshot_path.resolve()))
    if not artifact.features:
        typer.echo("No parseable equity histories were found in this snapshot.", err=True)
        raise typer.Exit(code=2)
    try:
        proposal = build_momentum_baseline(
            artifact,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
    except ValueError as exc:
        typer.echo(f"Baseline unavailable: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    feature_output = settings.feature_dir / f"{artifact.source_snapshot_id}.features.json"
    proposal_output = settings.proposal_dir / f"{artifact.source_snapshot_id}.momentum.json"
    save_json_model(artifact, feature_output)
    save_json_model(proposal, proposal_output)

    typer.echo(f"Proposal: {proposal.source_snapshot_id}")
    typer.echo(f"Saved   : {proposal_output}")
    typer.echo(f"Formula : {proposal.score_formula}")
    typer.echo(
        f"Gross   : {proposal.gross_exposure:.1%} | Cash: {proposal.cash_weight:.1%} | "
        f"Eligible: {proposal.eligible_symbols}"
    )
    for position in proposal.positions:
        typer.echo(
            f"  #{position.rank:<2d} {position.symbol:6} "
            f"target={position.target_weight:.1%} score={position.score:+.4f}"
        )
    typer.echo("RESEARCH ONLY: this proposal is not connected to an execution path.")


if __name__ == "__main__":
    app()
