from __future__ import annotations

import hashlib

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import typer

from .account import parse_accounts
from .config import load_settings
from .fundamental import PROMPT_VERSION as FUNDAMENTAL_PROMPT_VERSION, run_fundamental_agent
from .llm import OpenAICriticProvider, OpenAIFundamentalProvider, OpenAITechnicalProvider
from .market import normalize_symbols
from .mcp_client import RobinhoodMCPClient, _jsonable
from .models import (
    BaselineProposal,
    CriticAgentArtifact,
    CriticAugmentedProposal,
    ExposureMatchedProposal,
    FundamentalAgentArtifact,
    FundamentalAugmentedProposal,
    MultiFactorProposal,
    TechnicalAgentArtifact,
    TechnicalAugmentedProposal,
    mask_identifier,
)
from .normalization import normalize_account_data
from .performance import build_performance_report, compare_shadow_ledgers
from .permissions import READ_ONLY_ALLOWLIST
from .pricing import extract_quote_marks
from .qf import build_qf_proposal
from .multifactor import build_qt_proposal, build_qtf_proposal
from .quant import build_feature_artifact, build_momentum_baseline, load_snapshot, save_json_model
from .shadow import ShadowStore, ShadowTradingError, process_shadow_cycle
from .technical import PROMPT_VERSION as TECHNICAL_PROMPT_VERSION, run_technical_agent
from .critic import PROMPT_VERSION as CRITIC_PROMPT_VERSION, build_qtfc_proposal, run_critic_agent
from .experiment import (
    ResearchCycleArtifact,
    build_exposure_matched_proposal,
    file_sha256,
    load_manifest,
)
from .inference import infer_paired_shadow_effect
from .outcomes import ForwardOutcomeArtifact, build_forward_outcomes
from .research_cycle import run_research_cycle
from .research_eval import build_research_evaluation
from .snapshot import capture_snapshot

app = typer.Typer(
    no_args_is_help=True,
    help="Read-first Robinhood Agentic Trading research CLI.",
)


def _snapshot_time(payload: dict) -> datetime:
    raw = payload.get("captured_at")
    if not isinstance(raw, str):
        return datetime.now(timezone.utc)
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _benchmark_symbols(payload: dict) -> set[str]:
    context = payload.get("context", {})
    if not isinstance(context, dict):
        return set()
    return {
        str(symbol).strip().upper()
        for symbol in context.get("benchmark_symbols", [])
        if str(symbol).strip()
    }


@app.command()
def doctor() -> None:
    """Show local configuration without contacting Robinhood."""
    settings = load_settings()
    typer.echo(f"MCP endpoint : {settings.robinhood_mcp_url}")
    typer.echo(f"OAuth store  : {settings.oauth_store}")
    typer.echo(f"Snapshot dir : {settings.snapshot_dir}")
    typer.echo(f"Shadow dir   : {settings.shadow_dir}")
    configured = mask_identifier(settings.account_number) if settings.account_number else "auto"
    typer.echo(f"Account      : {configured}")
    typer.echo(f"LLM provider : {settings.llm_provider}")
    typer.echo(f"LLM model    : {settings.llm_model}")
    typer.echo(f"LLM reasoning: {settings.llm_reasoning_effort}")
    typer.echo("Execution    : DISABLED (v0.8 hardened forward research + shadow only)")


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
        help="Comma-separated strategy universe to enrich with market data.",
    ),
    benchmark: str = typer.Option(
        "SPY",
        "--benchmark",
        help="Benchmark symbol captured alongside --symbols but excluded from baseline ranking.",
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
        benchmark_symbols = normalize_symbols(benchmark) if requested_symbols else []
        snapshot_obj, path = await capture_snapshot(
            settings,
            symbols=requested_symbols,
            benchmark_symbols=benchmark_symbols,
            history_days=history_days,
        )
        ok = sum(obs.status == "ok" for obs in snapshot_obj.observations.values())
        skipped = sum(
            obs.status == "skipped_required_args" for obs in snapshot_obj.observations.values()
        )
        errors = sum(obs.status == "error" for obs in snapshot_obj.observations.values())
        account = snapshot_obj.context.selected_account

        typer.echo(f"Snapshot : {snapshot_obj.snapshot_id}")
        typer.echo(f"Saved    : {path}")
        if account is not None:
            typer.echo(f"Account  : {account.display_name} ({account.masked_account_number})")
        if requested_symbols:
            typer.echo(f"Universe : {', '.join(requested_symbols)}")
            if benchmark_symbols:
                typer.echo(f"Benchmark: {', '.join(benchmark_symbols)}")
        typer.echo(f"Tools    : ok={ok}, skipped={skipped}, errors={errors}")
        typer.echo("Execution remains disabled.")

    asyncio.run(run())


@app.command("account-state")
def account_state_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
) -> None:
    """Normalize frozen portfolio/position observations without contacting Robinhood."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    artifact = normalize_account_data(payload)
    output = settings.normalized_dir / f"{artifact.source_snapshot_id}.account.json"
    save_json_model(artifact, output)
    typer.echo(f"Account data: {artifact.source_snapshot_id}")
    typer.echo(f"Saved       : {output}")
    if artifact.portfolio is not None:
        values = artifact.portfolio
        typer.echo(
            "Portfolio   : "
            f"total={values.total_value if values.total_value is not None else 'N/A'} "
            f"equity={values.equity_value if values.equity_value is not None else 'N/A'} "
            f"cash={values.cash if values.cash is not None else 'N/A'} "
            f"buying_power={values.buying_power if values.buying_power is not None else 'N/A'}"
        )
    typer.echo(f"Positions   : {len(artifact.positions)}")
    for position in artifact.positions:
        avg = "N/A" if position.average_cost is None else f"${position.average_cost:.4f}"
        typer.echo(f"  {position.symbol:6} qty={position.quantity:.6f} avg_cost={avg}")
    for item in artifact.diagnostics:
        typer.echo(f"  ! {item}")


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
    excluded = _benchmark_symbols(snapshot_payload)
    try:
        proposal = build_momentum_baseline(
            artifact,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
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
    if proposal.excluded_symbols:
        typer.echo(f"Excluded: {', '.join(proposal.excluded_symbols)}")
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


def _safe_model_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value).strip("-")


def _fundamental_artifact_path(
    settings, snapshot_id, provider: str, model: str, reasoning: str
) -> Path:
    slug = _safe_model_slug(model)
    return (
        settings.fundamental_agent_dir
        / f"{snapshot_id}.{provider}.{slug}.{reasoning}.{FUNDAMENTAL_PROMPT_VERSION}.json"
    )


def _load_fundamental_artifact(path: Path) -> FundamentalAgentArtifact:
    return FundamentalAgentArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def _qf_proposal_path(settings, proposal) -> Path:
    slug = _safe_model_slug(proposal.model)
    weight = f"{proposal.fundamental_weight:.3f}".replace(".", "p")
    return (
        settings.proposal_dir
        / f"{proposal.source_snapshot_id}.qf.{proposal.provider}.{slug}."
        f"{proposal.prompt_version}.fw{weight}.json"
    )


def _technical_artifact_path(
    settings, snapshot_id, provider: str, model: str, reasoning: str
) -> Path:
    slug = _safe_model_slug(model)
    return (
        settings.technical_agent_dir
        / f"{snapshot_id}.{provider}.{slug}.{reasoning}.{TECHNICAL_PROMPT_VERSION}.json"
    )


def _load_technical_artifact(path: Path) -> TechnicalAgentArtifact:
    return TechnicalAgentArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def _qt_proposal_path(settings, proposal) -> Path:
    slug = _safe_model_slug(proposal.model)
    weight = f"{proposal.technical_weight:.3f}".replace(".", "p")
    return (
        settings.proposal_dir
        / f"{proposal.source_snapshot_id}.qt.{proposal.provider}.{slug}."
        f"{proposal.prompt_version}.tw{weight}.json"
    )


def _qtf_proposal_path(settings, proposal) -> Path:
    fslug = _safe_model_slug(proposal.fundamental_model)
    tslug = _safe_model_slug(proposal.technical_model)
    qw = f"{proposal.quant_weight:.3f}".replace(".", "p")
    fw = f"{proposal.fundamental_weight:.3f}".replace(".", "p")
    tw = f"{proposal.technical_weight:.3f}".replace(".", "p")
    return (
        settings.proposal_dir
        / f"{proposal.source_snapshot_id}.qtf.{proposal.fundamental_provider}-{proposal.technical_provider}."
        f"f-{fslug}.t-{tslug}.qw{qw}.fw{fw}.tw{tw}.json"
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _critic_artifact_path(settings, snapshot_id, provider: str, model: str, reasoning: str, qtf_hash: str) -> Path:
    slug = _safe_model_slug(model)
    return (
        settings.critic_agent_dir
        / f"{snapshot_id}.{provider}.{slug}.{reasoning}.{CRITIC_PROMPT_VERSION}.qtf-{qtf_hash[:12]}.json"
    )


def _load_critic_artifact(path: Path) -> CriticAgentArtifact:
    return CriticAgentArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def _load_qtf_proposal(path: Path) -> MultiFactorProposal:
    return MultiFactorProposal.model_validate_json(path.read_text(encoding="utf-8"))


def _load_qtfc_proposal(path: Path) -> CriticAugmentedProposal:
    return CriticAugmentedProposal.model_validate_json(path.read_text(encoding="utf-8"))


def _qtfc_proposal_path(settings, proposal) -> Path:
    slug = _safe_model_slug(proposal.critic_model)
    mr = f"{proposal.max_reduction:.3f}".replace(".", "p")
    vt = f"{proposal.veto_threshold:.3f}".replace(".", "p")
    return (
        settings.proposal_dir
        / f"{proposal.source_snapshot_id}.qtfc.{proposal.critic_provider}.{slug}."
        f"{proposal.critic_prompt_version}.qtf-{(proposal.source_qtf_artifact_hash or 'unknown')[:12]}.mr{mr}.vt{vt}.json"
    )


@app.command("fundamental-agent")
def fundamental_agent_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    candidate_k: int = typer.Option(10, "--candidate-k", min=2),
    model: str | None = typer.Option(None, "--model"),
    reasoning: str | None = typer.Option(None, "--reasoning"),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite the exact same snapshot/provider/model artifact.",
    ),
) -> None:
    """Run the first blinded LLM agent over frozen fundamental evidence only."""
    settings = load_settings()
    if settings.llm_provider.lower() != "openai":
        typer.echo(
            f"Unsupported v0.8 provider: {settings.llm_provider}. Only 'openai' is implemented.",
            err=True,
        )
        raise typer.Exit(code=2)

    selected_model = model or settings.llm_model
    selected_reasoning = reasoning or settings.llm_reasoning_effort
    if selected_reasoning not in {"none", "low", "medium", "high", "xhigh", "max"}:
        typer.echo("--reasoning must be one of none, low, medium, high, xhigh, max.", err=True)
        raise typer.Exit(code=2)

    payload = load_snapshot(snapshot_path)
    artifact = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload)
    try:
        baseline = build_momentum_baseline(
            artifact,
            top_k=min(5, candidate_k),
            target_gross_exposure=0.25,
            max_position_weight=0.05,
            exclude_symbols=excluded,
        )
    except ValueError as exc:
        typer.echo(f"Fundamental agent unavailable: quant candidate set failed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    output = _fundamental_artifact_path(
        settings,
        baseline.source_snapshot_id,
        settings.llm_provider.lower(),
        selected_model,
        selected_reasoning,
    )
    if output.exists() and not force:
        typer.echo(f"Artifact already exists: {output}", err=True)
        typer.echo("Refusing to re-query a stochastic model. Use --force only intentionally.", err=True)
        raise typer.Exit(code=2)

    try:
        provider = OpenAIFundamentalProvider()
        agent = run_fundamental_agent(
            payload,
            baseline,
            provider,
            model=selected_model,
            reasoning_effort=selected_reasoning,
            candidate_k=candidate_k,
        )
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"Fundamental agent failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    save_json_model(agent, output)
    ok = sum(row.status == "ok" for row in agent.observations)
    missing = sum(row.status == "missing_data" for row in agent.observations)
    input_tokens = sum(row.input_tokens or 0 for row in agent.observations)
    output_tokens = sum(row.output_tokens or 0 for row in agent.observations)

    typer.echo(f"Agent     : fundamental / {agent.prompt_version}")
    typer.echo(f"Snapshot  : {agent.source_snapshot_id}")
    typer.echo(f"Model     : {agent.model} ({agent.reasoning_effort})")
    typer.echo(f"Saved     : {output}")
    typer.echo(f"Candidates: {len(agent.candidate_symbols)} | ok={ok} missing_data={missing}")
    typer.echo(f"Tokens    : input={input_tokens} output={output_tokens}")
    for row in agent.observations:
        if row.assessment is None:
            continue
        typer.echo(
            f"  {row.symbol:6} status={row.status:12} conf={row.assessment.confidence:.2f} "
            f"growth={row.assessment.growth_score:.2f} "
            f"profit={row.assessment.profitability_score:.2f} "
            f"value={row.assessment.valuation_score:.2f} "
            f"earnings={row.assessment.earnings_score:.2f} "
            f"trend={row.assessment.trend_score:.2f}"
        )
    typer.echo("RESEARCH ONLY: the LLM received no ticker/name and has no broker/web/tools.")


@app.command("technical-agent")
def technical_agent_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    candidate_k: int = typer.Option(10, "--candidate-k", min=2),
    model: str | None = typer.Option(None, "--model"),
    reasoning: str | None = typer.Option(None, "--reasoning"),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite the exact same snapshot/provider/model artifact.",
    ),
) -> None:
    """Run a blinded LLM agent over dimensionless frozen technical features only."""
    settings = load_settings()
    if settings.llm_provider.lower() != "openai":
        typer.echo(
            f"Unsupported v0.8 provider: {settings.llm_provider}. Only 'openai' is implemented.",
            err=True,
        )
        raise typer.Exit(code=2)

    selected_model = model or settings.llm_model
    selected_reasoning = reasoning or settings.llm_reasoning_effort
    if selected_reasoning not in {"none", "low", "medium", "high", "xhigh", "max"}:
        typer.echo("--reasoning must be one of none, low, medium, high, xhigh, max.", err=True)
        raise typer.Exit(code=2)

    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=min(5, candidate_k),
            target_gross_exposure=0.25,
            max_position_weight=0.05,
            exclude_symbols=excluded,
        )
    except ValueError as exc:
        typer.echo(f"Technical agent unavailable: quant candidate set failed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    output = _technical_artifact_path(
        settings,
        baseline.source_snapshot_id,
        settings.llm_provider.lower(),
        selected_model,
        selected_reasoning,
    )
    if output.exists() and not force:
        typer.echo(f"Artifact already exists: {output}", err=True)
        typer.echo("Refusing to re-query a stochastic model. Use --force only intentionally.", err=True)
        raise typer.Exit(code=2)

    try:
        provider = OpenAITechnicalProvider()
        agent = run_technical_agent(
            features,
            baseline,
            provider,
            model=selected_model,
            reasoning_effort=selected_reasoning,
            candidate_k=candidate_k,
        )
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"Technical agent failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    save_json_model(agent, output)
    ok = sum(row.status == "ok" for row in agent.observations)
    missing = sum(row.status == "missing_data" for row in agent.observations)
    input_tokens = sum(row.input_tokens or 0 for row in agent.observations)
    output_tokens = sum(row.output_tokens or 0 for row in agent.observations)

    typer.echo(f"Agent     : technical / {agent.prompt_version}")
    typer.echo(f"Snapshot  : {agent.source_snapshot_id}")
    typer.echo(f"Model     : {agent.model} ({agent.reasoning_effort})")
    typer.echo(f"Saved     : {output}")
    typer.echo(f"Candidates: {len(agent.candidate_symbols)} | ok={ok} missing_data={missing}")
    typer.echo(f"Tokens    : input={input_tokens} output={output_tokens}")
    for row in agent.observations:
        if row.assessment is None:
            continue
        a = row.assessment
        typer.echo(
            f"  {row.symbol:6} status={row.status:12} conf={a.confidence:.2f} "
            f"trend={a.trend_strength_score:.2f} "
            f"persist={a.momentum_consistency_score:.2f} "
            f"part={a.participation_score:.2f} "
            f"vol={a.volatility_quality_score:.2f} "
            f"extend={a.extension_quality_score:.2f}"
        )
    typer.echo(
        "RESEARCH ONLY: the LLM received no ticker/name/date/absolute price and has no broker/web/tools."
    )


@app.command("qf-proposal")
def qf_proposal_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    agent_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    top_k: int = typer.Option(5, "--top-k", min=1),
    fundamental_weight: float = typer.Option(0.30, "--fundamental-weight", min=0.0, max=1.0),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
) -> None:
    """Create a non-executable QF proposal from frozen quant + frozen LLM evidence."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload)
    agent = _load_fundamental_artifact(agent_artifact_path)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        proposal = build_qf_proposal(
            features,
            baseline,
            agent,
            top_k=top_k,
            fundamental_weight=fundamental_weight,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
    except ValueError as exc:
        typer.echo(f"QF proposal failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    output = _qf_proposal_path(settings, proposal)
    save_json_model(features, settings.feature_dir / f"{features.source_snapshot_id}.features.json")
    save_json_model(proposal, output)
    typer.echo(f"Proposal : QF / {proposal.source_snapshot_id}")
    typer.echo(f"Agent    : {proposal.provider}/{proposal.model} {proposal.prompt_version}")
    typer.echo(f"Saved    : {output}")
    typer.echo(f"Formula  : {proposal.score_formula}")
    typer.echo(
        f"LLM tokens: input={proposal.llm_input_tokens} output={proposal.llm_output_tokens}"
    )
    typer.echo(f"Gross    : {proposal.gross_exposure:.1%} | Cash: {proposal.cash_weight:.1%}")
    for position in proposal.positions:
        typer.echo(
            f"  #{position.rank:<2d} {position.symbol:6} "
            f"target={position.target_weight:.1%} qf={position.score:+.4f}"
        )
    typer.echo("RESEARCH ONLY: QF proposal is not an order intent.")


@app.command("qf-shadow-cycle")
def qf_shadow_cycle_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    agent_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str = typer.Option("qf_v1", "--name"),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash", min=1.0),
    benchmark: str = typer.Option("SPY", "--benchmark"),
    top_k: int = typer.Option(5, "--top-k", min=1),
    fundamental_weight: float = typer.Option(0.30, "--fundamental-weight", min=0.0, max=1.0),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", min=0.0),
    fee_bps: float = typer.Option(0.0, "--fee-bps", min=0.0),
    min_trade_notional: float = typer.Option(1.0, "--min-trade-notional", min=0.0),
) -> None:
    """Run one QF shadow rebalance using a previously frozen LLM artifact."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload) | {benchmark.strip().upper()}
    agent = _load_fundamental_artifact(agent_artifact_path)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        proposal = build_qf_proposal(
            features,
            baseline,
            agent,
            top_k=top_k,
            fundamental_weight=fundamental_weight,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
        prices, price_diagnostics = extract_quote_marks(payload, features)
        store = ShadowStore(settings.shadow_dir, name)
        entry, fills, report = process_shadow_cycle(
            store,
            proposal,
            prices,
            observed_at=_snapshot_time(payload),
            initial_cash=initial_cash,
            benchmark_symbol=benchmark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
    except (ValueError, ShadowTradingError) as exc:
        typer.echo(f"QF shadow cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    save_json_model(features, settings.feature_dir / f"{features.source_snapshot_id}.features.json")
    save_json_model(proposal, _qf_proposal_path(settings, proposal))
    typer.echo(f"Shadow   : {name} (QF)")
    typer.echo(f"Snapshot : {entry.source_snapshot_id}")
    typer.echo(f"Model    : {proposal.model} / {proposal.prompt_version}")
    typer.echo(f"NAV      : ${entry.post_trade_nav:,.2f}")
    typer.echo(f"Gross    : {entry.gross_exposure:.2%}")
    typer.echo(f"Turnover : {entry.turnover:.2%} (one-way {entry.one_way_turnover:.2%})")
    typer.echo(
        f"Costs    : spread=${entry.spread_cost:,.4f} "
        f"slippage=${entry.slippage_cost:,.4f} fees=${entry.fees:,.4f}"
    )
    typer.echo(f"Fills    : {len(fills)}")
    for fill in fills:
        typer.echo(
            f"  {fill.side.upper():4} {fill.symbol:6} qty={fill.quantity:.6f} "
            f"fill=${fill.fill_price:.4f} source={fill.price_source}"
        )
    for diagnostic in price_diagnostics + proposal.diagnostics + entry.diagnostics:
        typer.echo(f"  ! {diagnostic}")
    if report.total_return is not None:
        typer.echo(f"Return   : {report.total_return:+.2%}")
    typer.echo("SHADOW ONLY: the frozen LLM artifact cannot call Robinhood or any execution tool.")


@app.command("qt-proposal")
def qt_proposal_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    technical_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    top_k: int = typer.Option(5, "--top-k", min=1),
    technical_weight: float = typer.Option(0.30, "--technical-weight", min=0.0, max=1.0),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
) -> None:
    """Create a non-executable QT proposal from frozen quant + technical LLM evidence."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload)
    technical = _load_technical_artifact(technical_artifact_path)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        proposal = build_qt_proposal(
            features,
            baseline,
            technical,
            top_k=top_k,
            technical_weight=technical_weight,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
    except ValueError as exc:
        typer.echo(f"QT proposal failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    output = _qt_proposal_path(settings, proposal)
    save_json_model(features, settings.feature_dir / f"{features.source_snapshot_id}.features.json")
    save_json_model(proposal, output)
    typer.echo(f"Proposal : QT / {proposal.source_snapshot_id}")
    typer.echo(f"Agent    : {proposal.provider}/{proposal.model} {proposal.prompt_version}")
    typer.echo(f"Saved    : {output}")
    typer.echo(f"Formula  : {proposal.score_formula}")
    typer.echo(f"LLM tokens: input={proposal.llm_input_tokens} output={proposal.llm_output_tokens}")
    typer.echo(f"Gross    : {proposal.gross_exposure:.1%} | Cash: {proposal.cash_weight:.1%}")
    for position in proposal.positions:
        typer.echo(
            f"  #{position.rank:<2d} {position.symbol:6} "
            f"target={position.target_weight:.1%} qt={position.score:+.4f}"
        )
    typer.echo("RESEARCH ONLY: QT proposal is not an order intent.")


@app.command("qt-shadow-cycle")
def qt_shadow_cycle_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    technical_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str = typer.Option("qt_v1", "--name"),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash", min=1.0),
    benchmark: str = typer.Option("SPY", "--benchmark"),
    top_k: int = typer.Option(5, "--top-k", min=1),
    technical_weight: float = typer.Option(0.30, "--technical-weight", min=0.0, max=1.0),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", min=0.0),
    fee_bps: float = typer.Option(0.0, "--fee-bps", min=0.0),
    min_trade_notional: float = typer.Option(1.0, "--min-trade-notional", min=0.0),
) -> None:
    """Run one QT shadow rebalance using a previously frozen technical artifact."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload) | {benchmark.strip().upper()}
    technical = _load_technical_artifact(technical_artifact_path)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        proposal = build_qt_proposal(
            features,
            baseline,
            technical,
            top_k=top_k,
            technical_weight=technical_weight,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
        prices, price_diagnostics = extract_quote_marks(payload, features)
        store = ShadowStore(settings.shadow_dir, name)
        entry, fills, report = process_shadow_cycle(
            store,
            proposal,
            prices,
            observed_at=_snapshot_time(payload),
            initial_cash=initial_cash,
            benchmark_symbol=benchmark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
    except (ValueError, ShadowTradingError) as exc:
        typer.echo(f"QT shadow cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    save_json_model(features, settings.feature_dir / f"{features.source_snapshot_id}.features.json")
    save_json_model(proposal, _qt_proposal_path(settings, proposal))
    typer.echo(f"Shadow   : {name} (QT)")
    typer.echo(f"Snapshot : {entry.source_snapshot_id}")
    typer.echo(f"Model    : {proposal.model} / {proposal.prompt_version}")
    typer.echo(f"NAV      : ${entry.post_trade_nav:,.2f}")
    typer.echo(f"Turnover : {entry.turnover:.2%} (one-way {entry.one_way_turnover:.2%})")
    typer.echo(f"Fills    : {len(fills)}")
    for diagnostic in price_diagnostics + proposal.diagnostics + entry.diagnostics:
        typer.echo(f"  ! {diagnostic}")
    if report.total_return is not None:
        typer.echo(f"Return   : {report.total_return:+.2%}")
    typer.echo("SHADOW ONLY: the frozen technical LLM artifact cannot call Robinhood or tools.")


@app.command("qtf-proposal")
def qtf_proposal_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    fundamental_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    technical_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    top_k: int = typer.Option(5, "--top-k", min=1),
    quant_weight: float = typer.Option(0.50, "--quant-weight", min=0.0, max=1.0),
    fundamental_weight: float = typer.Option(0.25, "--fundamental-weight", min=0.0, max=1.0),
    technical_weight: float = typer.Option(0.25, "--technical-weight", min=0.0, max=1.0),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
) -> None:
    """Create a non-executable QTF proposal from frozen Q, F, and T artifacts."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload)
    fundamental = _load_fundamental_artifact(fundamental_artifact_path)
    technical = _load_technical_artifact(technical_artifact_path)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        proposal = build_qtf_proposal(
            features,
            baseline,
            fundamental,
            technical,
            top_k=top_k,
            quant_weight=quant_weight,
            fundamental_weight=fundamental_weight,
            technical_weight=technical_weight,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
    except ValueError as exc:
        typer.echo(f"QTF proposal failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    output = _qtf_proposal_path(settings, proposal)
    save_json_model(features, settings.feature_dir / f"{features.source_snapshot_id}.features.json")
    save_json_model(proposal, output)
    typer.echo(f"Proposal : QTF / {proposal.source_snapshot_id}")
    typer.echo(f"Saved    : {output}")
    typer.echo(f"Formula  : {proposal.score_formula}")
    typer.echo(f"LLM tokens: input={proposal.llm_input_tokens} output={proposal.llm_output_tokens}")
    typer.echo(f"Gross    : {proposal.gross_exposure:.1%} | Cash: {proposal.cash_weight:.1%}")
    for position in proposal.positions:
        typer.echo(
            f"  #{position.rank:<2d} {position.symbol:6} "
            f"target={position.target_weight:.1%} qtf={position.score:+.4f}"
        )
    typer.echo("RESEARCH ONLY: QTF proposal is not an order intent.")


@app.command("qtf-shadow-cycle")
def qtf_shadow_cycle_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    fundamental_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    technical_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str = typer.Option("qtf_v1", "--name"),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash", min=1.0),
    benchmark: str = typer.Option("SPY", "--benchmark"),
    top_k: int = typer.Option(5, "--top-k", min=1),
    quant_weight: float = typer.Option(0.50, "--quant-weight", min=0.0, max=1.0),
    fundamental_weight: float = typer.Option(0.25, "--fundamental-weight", min=0.0, max=1.0),
    technical_weight: float = typer.Option(0.25, "--technical-weight", min=0.0, max=1.0),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", min=0.0),
    fee_bps: float = typer.Option(0.0, "--fee-bps", min=0.0),
    min_trade_notional: float = typer.Option(1.0, "--min-trade-notional", min=0.0),
) -> None:
    """Run one QTF shadow rebalance using frozen F and T agent artifacts."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload) | {benchmark.strip().upper()}
    fundamental = _load_fundamental_artifact(fundamental_artifact_path)
    technical = _load_technical_artifact(technical_artifact_path)
    try:
        baseline = build_momentum_baseline(
            features,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        proposal = build_qtf_proposal(
            features,
            baseline,
            fundamental,
            technical,
            top_k=top_k,
            quant_weight=quant_weight,
            fundamental_weight=fundamental_weight,
            technical_weight=technical_weight,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
        )
        prices, price_diagnostics = extract_quote_marks(payload, features)
        store = ShadowStore(settings.shadow_dir, name)
        entry, fills, report = process_shadow_cycle(
            store,
            proposal,
            prices,
            observed_at=_snapshot_time(payload),
            initial_cash=initial_cash,
            benchmark_symbol=benchmark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
    except (ValueError, ShadowTradingError) as exc:
        typer.echo(f"QTF shadow cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    save_json_model(features, settings.feature_dir / f"{features.source_snapshot_id}.features.json")
    save_json_model(proposal, _qtf_proposal_path(settings, proposal))
    typer.echo(f"Shadow   : {name} (QTF)")
    typer.echo(f"Snapshot : {entry.source_snapshot_id}")
    typer.echo(f"F model  : {proposal.fundamental_model}")
    typer.echo(f"T model  : {proposal.technical_model}")
    typer.echo(f"NAV      : ${entry.post_trade_nav:,.2f}")
    typer.echo(f"Turnover : {entry.turnover:.2%} (one-way {entry.one_way_turnover:.2%})")
    typer.echo(f"Fills    : {len(fills)}")
    for diagnostic in price_diagnostics + proposal.diagnostics + entry.diagnostics:
        typer.echo(f"  ! {diagnostic}")
    if report.total_return is not None:
        typer.echo(f"Return   : {report.total_return:+.2%}")
    typer.echo("SHADOW ONLY: QTF is deterministic after the two frozen LLM artifacts are created.")


@app.command("critic-agent")
def critic_agent_command(
    qtf_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    fundamental_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    technical_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    model: str | None = typer.Option(None, "--model"),
    reasoning: str | None = typer.Option(None, "--reasoning"),
    force: bool = typer.Option(False, "--force", help="Overwrite the exact same critic artifact."),
) -> None:
    """Run a blinded adversarial critic over an already-frozen QTF proposal."""
    settings = load_settings()
    if settings.llm_provider.lower() != "openai":
        typer.echo(
            f"Unsupported v0.8 provider: {settings.llm_provider}. Only 'openai' is implemented.",
            err=True,
        )
        raise typer.Exit(code=2)
    selected_model = model or settings.llm_model
    selected_reasoning = reasoning or settings.llm_reasoning_effort
    if selected_reasoning not in {"none", "low", "medium", "high", "xhigh", "max"}:
        typer.echo("--reasoning must be one of none, low, medium, high, xhigh, max.", err=True)
        raise typer.Exit(code=2)

    qtf = _load_qtf_proposal(qtf_proposal_path)
    fundamental = _load_fundamental_artifact(fundamental_artifact_path)
    technical = _load_technical_artifact(technical_artifact_path)
    qtf_hash = _sha256_file(qtf_proposal_path)
    fundamental_hash = _sha256_file(fundamental_artifact_path)
    technical_hash = _sha256_file(technical_artifact_path)
    output = _critic_artifact_path(
        settings, qtf.source_snapshot_id, settings.llm_provider.lower(), selected_model, selected_reasoning, qtf_hash
    )
    if output.exists() and not force:
        typer.echo(f"Artifact already exists: {output}", err=True)
        typer.echo("Refusing to re-query a stochastic critic. Use --force only intentionally.", err=True)
        raise typer.Exit(code=2)
    try:
        critic = run_critic_agent(
            qtf,
            fundamental,
            technical,
            OpenAICriticProvider(),
            model=selected_model,
            reasoning_effort=selected_reasoning,
        ).model_copy(update={
            "source_qtf_artifact_hash": qtf_hash,
            "source_fundamental_artifact_hash": fundamental_hash,
            "source_technical_artifact_hash": technical_hash,
        })
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"Critic failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    save_json_model(critic, output)
    typer.echo(f"Agent     : critic / {critic.prompt_version}")
    typer.echo(f"Snapshot  : {critic.source_snapshot_id}")
    typer.echo(f"Model     : {critic.model} ({critic.reasoning_effort})")
    typer.echo(f"Saved     : {output}")
    typer.echo(f"Reviewed  : {len(critic.candidate_symbols)} selected QTF positions")
    for row in critic.observations:
        if row.assessment is None:
            continue
        a = row.assessment
        effective = (a.contradiction_risk + a.fragility_risk + a.missing_evidence_risk) / 3 * a.confidence
        typer.echo(
            f"  {row.symbol:6} conf={a.confidence:.2f} contradiction={a.contradiction_risk:.2f} "
            f"fragility={a.fragility_risk:.2f} missing={a.missing_evidence_risk:.2f} "
            f"effective={effective:.2f} veto_rec={a.veto_recommended}"
        )
    typer.echo("RESEARCH ONLY: critic can identify downside risk but cannot add exposure or select new assets.")


@app.command("qtfc-proposal")
def qtfc_proposal_command(
    qtf_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    critic_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    max_reduction: float = typer.Option(0.50, "--max-reduction", min=0.0, max=1.0),
    veto_threshold: float = typer.Option(0.80, "--veto-threshold", min=0.0, max=1.0),
) -> None:
    """Apply the deterministic asymmetric critic policy to a frozen QTF proposal."""
    settings = load_settings()
    qtf = _load_qtf_proposal(qtf_proposal_path)
    critic = _load_critic_artifact(critic_artifact_path)
    try:
        proposal = build_qtfc_proposal(
            qtf, critic, max_reduction=max_reduction, veto_threshold=veto_threshold
        )
    except ValueError as exc:
        typer.echo(f"QTFC proposal failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    output = _qtfc_proposal_path(settings, proposal)
    save_json_model(proposal, output)
    typer.echo(f"Proposal : QTFC / {proposal.source_snapshot_id}")
    typer.echo(f"Critic   : {proposal.critic_provider}/{proposal.critic_model}")
    typer.echo(f"Saved    : {output}")
    typer.echo(
        f"Gross    : {proposal.original_gross_exposure:.1%} -> {proposal.gross_exposure:.1%} "
        f"| Cash: {proposal.cash_weight:.1%}"
    )
    for row in proposal.critic_positions:
        typer.echo(
            f"  #{row.rank:<2d} {row.symbol:6} {row.original_target_weight:.2%} -> "
            f"{row.adjusted_target_weight:.2%} risk={row.effective_risk:.2f} "
            f"mult={row.exposure_multiplier:.2f} veto={row.vetoed}"
        )
    typer.echo("RESEARCH ONLY: the critic policy can only reduce QTF exposure; released weight stays cash.")


@app.command("qtfc-shadow-cycle")
def qtfc_shadow_cycle_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    qtf_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    critic_artifact_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str = typer.Option("qtfc_v1", "--name"),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash", min=1.0),
    benchmark: str = typer.Option("SPY", "--benchmark"),
    max_reduction: float = typer.Option(0.50, "--max-reduction", min=0.0, max=1.0),
    veto_threshold: float = typer.Option(0.80, "--veto-threshold", min=0.0, max=1.0),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", min=0.0),
    fee_bps: float = typer.Option(0.0, "--fee-bps", min=0.0),
    min_trade_notional: float = typer.Option(1.0, "--min-trade-notional", min=0.0),
) -> None:
    """Run one QTFC shadow rebalance from frozen QTF + critic artifacts."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    qtf = _load_qtf_proposal(qtf_proposal_path)
    critic = _load_critic_artifact(critic_artifact_path)
    try:
        if str(qtf.source_snapshot_id) != str(payload.get("snapshot_id")):
            raise ValueError("Snapshot and frozen QTF proposal IDs do not match.")
        proposal = build_qtfc_proposal(
            qtf, critic, max_reduction=max_reduction, veto_threshold=veto_threshold
        )
        features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
        prices, price_diagnostics = extract_quote_marks(payload, features)
        store = ShadowStore(settings.shadow_dir, name)
        entry, fills, report = process_shadow_cycle(
            store,
            proposal,
            prices,
            observed_at=_snapshot_time(payload),
            initial_cash=initial_cash,
            benchmark_symbol=benchmark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
    except (ValueError, ShadowTradingError) as exc:
        typer.echo(f"QTFC shadow cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    save_json_model(proposal, _qtfc_proposal_path(settings, proposal))
    typer.echo(f"Shadow   : {name} (QTFC)")
    typer.echo(f"Snapshot : {entry.source_snapshot_id}")
    typer.echo(f"Critic   : {proposal.critic_model} / {proposal.critic_prompt_version}")
    typer.echo(f"NAV      : ${entry.post_trade_nav:,.2f}")
    typer.echo(f"Gross    : {entry.gross_exposure:.2%}")
    typer.echo(f"Turnover : {entry.turnover:.2%} (one-way {entry.one_way_turnover:.2%})")
    typer.echo(f"Fills    : {len(fills)}")
    for diagnostic in price_diagnostics + proposal.diagnostics + entry.diagnostics:
        typer.echo(f"  ! {diagnostic}")
    if report.total_return is not None:
        typer.echo(f"Return   : {report.total_return:+.2%}")
    typer.echo("SHADOW ONLY: QTFC has no Robinhood write path; critic-released weight remains cash.")



@app.command("qtf-scaled-proposal")
def qtf_scaled_proposal_command(
    qtf_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    qtfc_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
) -> None:
    """Create the critic-exposure-matched QTF control without using critic cross-sectional information."""
    settings = load_settings()
    qtf = _load_qtf_proposal(qtf_proposal_path)
    qtfc = _load_qtfc_proposal(qtfc_proposal_path)
    try:
        proposal = build_exposure_matched_proposal(
            qtf,
            qtfc,
            source_qtf_artifact_hash=file_sha256(qtf_proposal_path),
            source_qtfc_artifact_hash=file_sha256(qtfc_proposal_path),
        )
    except ValueError as exc:
        typer.echo(f"QTF-SCALE proposal failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    output = settings.proposal_dir / f"{proposal.source_snapshot_id}.qtf-scaled.json"
    save_json_model(proposal, output)
    typer.echo(f"Proposal : QTF-SCALE / {proposal.source_snapshot_id}")
    typer.echo(f"Saved    : {output}")
    typer.echo(
        f"Gross    : QTF={proposal.original_gross_exposure:.2%} "
        f"matched={proposal.matched_gross_exposure:.2%} scale={proposal.scale_factor:.4f}"
    )
    for row in proposal.positions:
        typer.echo(f"  #{row.rank:<2d} {row.symbol:6} target={row.target_weight:.2%}")
    typer.echo("RESEARCH ONLY: all QTF positions are scaled by the same factor; critic ranking is not used.")


@app.command("qtf-scaled-shadow-cycle")
def qtf_scaled_shadow_cycle_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    qtf_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    qtfc_proposal_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str = typer.Option("qtf_scaled_v1", "--name"),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash", min=1.0),
    benchmark: str = typer.Option("SPY", "--benchmark"),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", min=0.0),
    fee_bps: float = typer.Option(0.0, "--fee-bps", min=0.0),
    min_trade_notional: float = typer.Option(1.0, "--min-trade-notional", min=0.0),
) -> None:
    """Run the exposure-matched QTF control through the same local ShadowBroker."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    qtf = _load_qtf_proposal(qtf_proposal_path)
    qtfc = _load_qtfc_proposal(qtfc_proposal_path)
    try:
        if str(qtf.source_snapshot_id) != str(payload.get("snapshot_id")):
            raise ValueError("Snapshot and QTF proposal IDs do not match.")
        proposal = build_exposure_matched_proposal(
            qtf,
            qtfc,
            source_qtf_artifact_hash=file_sha256(qtf_proposal_path),
            source_qtfc_artifact_hash=file_sha256(qtfc_proposal_path),
        )
        features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
        prices, price_diagnostics = extract_quote_marks(payload, features)
        entry, fills, report = process_shadow_cycle(
            ShadowStore(settings.shadow_dir, name),
            proposal,
            prices,
            observed_at=_snapshot_time(payload),
            initial_cash=initial_cash,
            benchmark_symbol=benchmark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
    except (ValueError, ShadowTradingError) as exc:
        typer.echo(f"QTF-SCALE shadow cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    save_json_model(proposal, settings.proposal_dir / f"{proposal.source_snapshot_id}.qtf-scaled.json")
    typer.echo(f"Shadow   : {name} (QTF-SCALE)")
    typer.echo(f"Snapshot : {entry.source_snapshot_id}")
    typer.echo(f"NAV      : ${entry.post_trade_nav:,.2f}")
    typer.echo(f"Gross    : {entry.gross_exposure:.2%}")
    typer.echo(f"Turnover : {entry.turnover:.2%} (one-way {entry.one_way_turnover:.2%})")
    typer.echo(f"Fills    : {len(fills)}")
    for diagnostic in price_diagnostics + proposal.diagnostics + entry.diagnostics:
        typer.echo(f"  ! {diagnostic}")
    if report.total_return is not None:
        typer.echo(f"Return   : {report.total_return:+.2%}")
    typer.echo("SHADOW ONLY: this arm matches QTFC gross exposure without critic cross-sectional information.")


@app.command("research-cycle")
def research_cycle_command(
    manifest_path: Path = typer.Option(
        Path("config/experiment.primary_v1.yaml"),
        "--manifest",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
    snapshot_path: Path | None = typer.Option(
        None,
        "--snapshot",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Reuse one frozen snapshot. Omit to capture a new read-only Robinhood snapshot from the manifest universe.",
    ),
    force_llm: bool = typer.Option(False, "--force-llm", help="Intentionally replace frozen F/T/C artifacts."),
) -> None:
    """Run or safely resume one six-arm primary forward-research cycle."""
    settings = load_settings()
    try:
        cycle, output = run_research_cycle(
            settings,
            manifest_path,
            snapshot_path=snapshot_path,
            force_llm=force_llm,
        )
    except (ValueError, RuntimeError, ShadowTradingError) as exc:
        typer.echo(f"Research cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    coverage = cycle.universe_coverage
    typer.echo(f"Experiment: {cycle.experiment_id}")
    typer.echo(f"Manifest  : {cycle.manifest_hash}")
    typer.echo(f"Snapshot  : {cycle.source_snapshot_id}")
    typer.echo(f"Saved     : {output}")
    typer.echo(
        f"Universe  : requested={len(coverage.requested)} observed={len(coverage.observed_features)} "
        f"eligible={len(coverage.quant_eligible)} candidates={len(coverage.candidates)}"
    )
    if coverage.excluded:
        typer.echo("Exclusions:")
        for symbol, reasons in coverage.excluded.items():
            typer.echo(f"  {symbol:6} {', '.join(reasons)}")
    typer.echo("Shadow arms:")
    for arm in cycle.shadow_arms:
        typer.echo(f"  ✓ {arm}")
    for item in cycle.diagnostics:
        typer.echo(f"  ! {item}")
    typer.echo("SHADOW ONLY: v0.8 research-cycle has no Robinhood write path.")


@app.command("label-outcomes")
def label_outcomes_command(
    source_snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    future_snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    manifest_path: Path = typer.Option(
        Path("config/experiment.primary_v1.yaml"),
        "--manifest",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
) -> None:
    """Create immutable forward-return/MAE/MFE labels after future bars actually exist."""
    settings = load_settings()
    manifest = load_manifest(manifest_path)
    source = load_snapshot(source_snapshot_path)
    future = load_snapshot(future_snapshot_path)
    try:
        artifact = build_forward_outcomes(
            source,
            future,
            horizons=manifest.outcomes.horizons,
            symbols=manifest.universe,
        )
    except ValueError as exc:
        typer.echo(f"Outcome labeling failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    output = settings.outcome_dir / f"{artifact.source_snapshot_id}__{artifact.future_snapshot_id}.json"
    save_json_model(artifact, output)
    typer.echo(f"Outcomes : {artifact.source_snapshot_id} -> {artifact.future_snapshot_id}")
    typer.echo(f"Saved    : {output}")
    typer.echo(f"Symbols  : {len(artifact.outcomes)}")
    for horizon in artifact.horizons_requested:
        mature = sum(horizon in row.horizons for row in artifact.outcomes.values())
        typer.echo(f"  {horizon:2d}D mature={mature}")
    for item in artifact.diagnostics:
        typer.echo(f"  ! {item}")


@app.command("research-eval")
def research_eval_command(
    cycle_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    outcome_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
) -> None:
    """Evaluate Q/F/T/QF/QT/QTF rank IC and Critic downside calibration for one frozen decision."""
    settings = load_settings()
    cycle = ResearchCycleArtifact.model_validate_json(cycle_path.read_text(encoding="utf-8"))
    for name, path_str in cycle.artifact_paths.items():
        path = Path(path_str)
        if not path.exists():
            typer.echo(f"Missing cycle artifact {name}: {path}", err=True)
            raise typer.Exit(code=2)
        expected = cycle.artifact_hashes.get(name)
        if expected and file_sha256(path) != expected:
            typer.echo(f"Artifact hash mismatch for {name}; refusing post-hoc mutation.", err=True)
            raise typer.Exit(code=2)
    try:
        baseline = BaselineProposal.model_validate_json(
            Path(cycle.artifact_paths["baseline"]).read_text(encoding="utf-8")
        )
        fundamental = _load_fundamental_artifact(Path(cycle.artifact_paths["fundamental"]))
        technical = _load_technical_artifact(Path(cycle.artifact_paths["technical"]))
        qf = FundamentalAugmentedProposal.model_validate_json(Path(cycle.artifact_paths["qf"]).read_text(encoding="utf-8"))
        qt = TechnicalAugmentedProposal.model_validate_json(Path(cycle.artifact_paths["qt"]).read_text(encoding="utf-8"))
        qtf = _load_qtf_proposal(Path(cycle.artifact_paths["qtf"]))
        critic = _load_critic_artifact(Path(cycle.artifact_paths["critic"]))
        outcomes = ForwardOutcomeArtifact.model_validate_json(outcome_path.read_text(encoding="utf-8"))
        report = build_research_evaluation(baseline, fundamental, technical, qf, qt, qtf, critic, outcomes)
    except ValueError as exc:
        typer.echo(f"Research evaluation failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    output = settings.research_report_dir / f"{cycle.source_snapshot_id}__{outcomes.future_snapshot_id}.research.json"
    save_json_model(report, output)
    typer.echo(f"Research eval: {report.source_snapshot_id} -> {report.future_snapshot_id}")
    typer.echo(f"Saved        : {output}")
    typer.echo("Rank IC:")
    for row in report.factor_ic:
        vals = [row.q_ic, row.f_ic, row.t_ic, row.qf_ic, row.qt_ic, row.qtf_ic]
        fmt = ["N/A" if value is None else f"{value:+.3f}" for value in vals]
        typer.echo(
            f"  {row.horizon_bars:2d}D n={row.observations:2d} "
            f"Q={fmt[0]} F={fmt[1]} T={fmt[2]} QF={fmt[3]} QT={fmt[4]} QTF={fmt[5]}"
        )
    typer.echo("Critic calibration:")
    for row in report.critic_calibration:
        ret = "N/A" if row.risk_vs_negative_return_spearman is None else f"{row.risk_vs_negative_return_spearman:+.3f}"
        mae = "N/A" if row.risk_vs_downside_excursion_spearman is None else f"{row.risk_vs_downside_excursion_spearman:+.3f}"
        typer.echo(f"  {row.horizon_bars:2d}D n={row.observations:2d} risk~(-return)={ret} risk~downside={mae}")
    for item in report.diagnostics:
        typer.echo(f"  ! {item}")


@app.command("shadow-inference")
def shadow_inference_command(
    left: str = typer.Option("qtf_scaled_v1", "--left"),
    right: str = typer.Option("qtfc_v1", "--right"),
    manifest_path: Path = typer.Option(
        Path("config/experiment.primary_v1.yaml"),
        "--manifest",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
) -> None:
    """Estimate paired active-return effects with Newey-West and moving-block bootstrap intervals."""
    settings = load_settings()
    manifest = load_manifest(manifest_path)
    try:
        left_entries = ShadowStore(settings.shadow_dir, left).load_ledger()
        right_entries = ShadowStore(settings.shadow_dir, right).load_ledger()
        report = infer_paired_shadow_effect(
            left,
            left_entries,
            right,
            right_entries,
            hac_lags=manifest.statistics.hac_lags,
            bootstrap_block_length=manifest.statistics.bootstrap_block_length,
            bootstrap_resamples=manifest.statistics.bootstrap_resamples,
            bootstrap_seed=manifest.statistics.bootstrap_seed,
        )
    except ShadowTradingError as exc:
        typer.echo(f"Shadow inference failed: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    output = settings.research_report_dir / f"paired.{left}__{right}.json"
    save_json_model(report, output)
    typer.echo(f"Inference : {left} -> {right}")
    typer.echo(f"Paired n  : {report.observations_used}")
    if report.mean_period_return_delta is not None:
        typer.echo(f"Mean Δ    : {report.mean_period_return_delta:+.5%}")
    if report.hac_ci95_low is not None:
        typer.echo(f"HAC 95% CI: [{report.hac_ci95_low:+.5%}, {report.hac_ci95_high:+.5%}]")
    if report.bootstrap_ci95_low is not None:
        typer.echo(
            f"Block bootstrap 95% CI: [{report.bootstrap_ci95_low:+.5%}, "
            f"{report.bootstrap_ci95_high:+.5%}]"
        )
    if report.right_win_rate is not None:
        typer.echo(f"Win rate  : {report.right_win_rate:.1%}")
    typer.echo(f"Saved     : {output}")
    for item in report.diagnostics:
        typer.echo(f"  ! {item}")


@app.command("shadow-cycle")
def shadow_cycle_command(
    snapshot_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str = typer.Option("momentum_v1", "--name"),
    initial_cash: float = typer.Option(100_000.0, "--initial-cash", min=1.0),
    benchmark: str = typer.Option("SPY", "--benchmark"),
    top_k: int = typer.Option(5, "--top-k", min=1),
    gross_exposure: float = typer.Option(0.25, "--gross-exposure", min=0.01, max=1.0),
    max_position_weight: float = typer.Option(0.05, "--max-position-weight", min=0.01, max=1.0),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", min=0.0),
    fee_bps: float = typer.Option(0.0, "--fee-bps", min=0.0),
    min_trade_notional: float = typer.Option(1.0, "--min-trade-notional", min=0.0),
) -> None:
    """Run one frozen-snapshot shadow rebalance and append the local NAV ledger."""
    settings = load_settings()
    payload = load_snapshot(snapshot_path)
    artifact = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
    excluded = _benchmark_symbols(payload) | {benchmark.strip().upper()}
    try:
        proposal = build_momentum_baseline(
            artifact,
            top_k=top_k,
            target_gross_exposure=gross_exposure,
            max_position_weight=max_position_weight,
            exclude_symbols=excluded,
        )
        prices, price_diagnostics = extract_quote_marks(payload, artifact)
        store = ShadowStore(settings.shadow_dir, name)
        entry, fills, report = process_shadow_cycle(
            store,
            proposal,
            prices,
            observed_at=_snapshot_time(payload),
            initial_cash=initial_cash,
            benchmark_symbol=benchmark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
    except (ValueError, ShadowTradingError) as exc:
        typer.echo(f"Shadow cycle failed closed: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    save_json_model(artifact, settings.feature_dir / f"{artifact.source_snapshot_id}.features.json")
    save_json_model(proposal, settings.proposal_dir / f"{artifact.source_snapshot_id}.momentum.json")

    typer.echo(f"Shadow  : {name}")
    typer.echo(f"Snapshot: {entry.source_snapshot_id}")
    typer.echo(f"NAV     : ${entry.post_trade_nav:,.2f}")
    typer.echo(f"Cash    : ${entry.cash:,.2f}")
    typer.echo(f"Gross   : {entry.gross_exposure:.2%}")
    typer.echo(f"Turnover: {entry.turnover:.2%} (one-way {entry.one_way_turnover:.2%})")
    typer.echo(
        f"Costs   : spread=${entry.spread_cost:,.4f} "
        f"slippage=${entry.slippage_cost:,.4f} fees=${entry.fees:,.4f}"
    )
    if entry.benchmark_nav is not None:
        typer.echo(f"{entry.benchmark_symbol:8}: ${entry.benchmark_nav:,.2f}")
    typer.echo(f"Fills   : {len(fills)}")
    for fill in fills:
        typer.echo(
            f"  {fill.side.upper():4} {fill.symbol:6} qty={fill.quantity:.6f} "
            f"fill=${fill.fill_price:.4f} source={fill.price_source}"
        )
    for diagnostic in price_diagnostics + entry.diagnostics:
        typer.echo(f"  ! {diagnostic}")
    if report.total_return is not None:
        typer.echo(f"Return  : {report.total_return:+.2%}")
    typer.echo("SHADOW ONLY: no Robinhood order/review tool is reachable from this command.")


@app.command("shadow-report")
def shadow_report_command(
    name: str = typer.Option("momentum_v1", "--name"),
) -> None:
    """Recompute and print performance metrics from the append-only shadow ledger."""
    settings = load_settings()
    try:
        store = ShadowStore(settings.shadow_dir, name)
        entries = store.load_ledger()
    except ShadowTradingError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    report = build_performance_report(name, entries)
    store.save_report(report)

    typer.echo(f"Shadow     : {name}")
    typer.echo(f"Observations: {report.entries}")
    if report.total_return is not None:
        typer.echo(f"Total return: {report.total_return:+.2%}")
    if report.benchmark_total_return is not None:
        typer.echo(f"{report.benchmark_symbol:11}: {report.benchmark_total_return:+.2%}")
    if report.excess_total_return is not None:
        typer.echo(f"Excess      : {report.excess_total_return:+.2%}")
    if report.annualized_return is not None:
        typer.echo(f"CAGR        : {report.annualized_return:+.2%}")
    if report.annualized_volatility is not None:
        typer.echo(f"Ann. vol    : {report.annualized_volatility:.2%}")
    if report.sharpe is not None:
        typer.echo(f"Sharpe      : {report.sharpe:.3f}")
    if report.sortino is not None:
        typer.echo(f"Sortino     : {report.sortino:.3f}")
    if report.max_drawdown is not None:
        typer.echo(f"Max DD      : {report.max_drawdown:.2%}")
    typer.echo(f"Turnover    : total={report.total_turnover:.2%} avg={report.average_turnover:.2%}")
    typer.echo(
        f"Costs       : spread=${report.total_spread_cost:,.4f} "
        f"slippage=${report.total_slippage_cost:,.4f} fees=${report.total_fees:,.4f}"
    )
    for item in report.diagnostics:
        typer.echo(f"  ! {item}")


@app.command("shadow-compare")
def shadow_compare_command(
    left: str = typer.Option("momentum_v1", "--left"),
    right: str = typer.Option("qf_v1", "--right"),
) -> None:
    """Compare paired Q/QF shadow ledgers using common frozen snapshot IDs."""
    settings = load_settings()
    try:
        left_entries = ShadowStore(settings.shadow_dir, left).load_ledger()
        right_entries = ShadowStore(settings.shadow_dir, right).load_ledger()
    except ShadowTradingError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    report = compare_shadow_ledgers(left, left_entries, right, right_entries)

    typer.echo(f"Compare     : {left} -> {right}")
    typer.echo(
        f"Observations: left={report.left_entries} right={report.right_entries} "
        f"common={report.common_snapshots}"
    )
    if report.left_total_return is not None and report.right_total_return is not None:
        typer.echo(
            f"Total return: {left}={report.left_total_return:+.2%} "
            f"{right}={report.right_total_return:+.2%}"
        )
    if report.delta_total_return is not None:
        typer.echo(f"Delta return: {report.delta_total_return:+.2%} ({right} - {left})")
    if report.left_sharpe is not None and report.right_sharpe is not None:
        typer.echo(f"Sharpe      : {left}={report.left_sharpe:.3f} {right}={report.right_sharpe:.3f}")
    if report.delta_sharpe is not None:
        typer.echo(f"Delta Sharpe: {report.delta_sharpe:+.3f}")
    if report.left_max_drawdown is not None and report.right_max_drawdown is not None:
        typer.echo(
            f"Max DD      : {left}={report.left_max_drawdown:.2%} "
            f"{right}={report.right_max_drawdown:.2%}"
        )
    if report.mean_paired_period_return_delta is not None:
        typer.echo(
            f"Mean paired Δ: {report.mean_paired_period_return_delta:+.4%} per observation"
        )
    if report.right_period_win_rate is not None:
        typer.echo(f"{right} period win rate: {report.right_period_win_rate:.1%}")
    for item in report.diagnostics:
        typer.echo(f"  ! {item}")


@app.command("shadow-matrix")
def shadow_matrix_command(
    arms: str = typer.Option("momentum_v1,qf_v1,qt_v1,qtf_v1,qtf_scaled_v1,qtfc_v1", "--arms"),
    allow_unpaired: bool = typer.Option(
        False,
        "--allow-unpaired",
        help="Restrict to the all-arm snapshot intersection instead of failing on missing arm observations.",
    ),
) -> None:
    """Compare Q/QF/QT/QTF/QTF-SCALE/QTFC on exact paired frozen snapshot IDs."""
    settings = load_settings()
    names = [item.strip() for item in arms.split(",") if item.strip()]
    if len(names) < 2:
        typer.echo("--arms must contain at least two comma-separated shadow portfolio names.", err=True)
        raise typer.Exit(code=2)

    ledgers = {}
    try:
        for name in names:
            ledgers[name] = ShadowStore(settings.shadow_dir, name).load_ledger()
    except ShadowTradingError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    id_sets = [{entry.source_snapshot_id for entry in ledgers[name]} for name in names]
    common = set.intersection(*id_sets) if id_sets else set()
    if not common:
        typer.echo("No snapshot IDs are common to every requested arm.", err=True)
        raise typer.Exit(code=2)
    perfectly_paired = all(ids == id_sets[0] for ids in id_sets[1:])
    if not perfectly_paired and not allow_unpaired:
        typer.echo(
            "Multi-arm matrix failed closed: ledger snapshot-ID sets differ. "
            "Fix the missing arm observation, or use --allow-unpaired for an exploratory intersection report.",
            err=True,
        )
        raise typer.Exit(code=2)

    aligned = {
        name: [entry for entry in ledgers[name] if entry.source_snapshot_id in common]
        for name in names
    }
    typer.echo(f"Matrix      : {', '.join(names)}")
    typer.echo(f"Common snaps: {len(common)}")
    if not perfectly_paired:
        typer.echo("  ! Exploratory mode: metrics are restricted to the exact all-arm snapshot intersection.")

    reports = {name: build_performance_report(name, aligned[name]) for name in names}
    typer.echo("Arm metrics:")
    for name in names:
        report = reports[name]
        total = "N/A" if report.total_return is None else f"{report.total_return:+.2%}"
        sharpe = "N/A" if report.sharpe is None else f"{report.sharpe:.3f}"
        drawdown = "N/A" if report.max_drawdown is None else f"{report.max_drawdown:.2%}"
        typer.echo(
            f"  {name:12} return={total:>8} sharpe={sharpe:>7} "
            f"maxDD={drawdown:>8} turnover={report.total_turnover:.2%}"
        )

    control = names[0]
    typer.echo(f"Paired deltas vs control ({control}):")
    for name in names[1:]:
        report = compare_shadow_ledgers(control, aligned[control], name, aligned[name])
        dret = "N/A" if report.delta_total_return is None else f"{report.delta_total_return:+.2%}"
        dsh = "N/A" if report.delta_sharpe is None else f"{report.delta_sharpe:+.3f}"
        mean = (
            "N/A"
            if report.mean_paired_period_return_delta is None
            else f"{report.mean_paired_period_return_delta:+.4%}"
        )
        win = "N/A" if report.right_period_win_rate is None else f"{report.right_period_win_rate:.1%}"
        typer.echo(
            f"  {name:12} Δreturn={dret:>8} ΔSharpe={dsh:>7} "
            f"mean-period-Δ={mean:>9} win={win:>6}"
        )


@app.command("shadow-state")
def shadow_state_command(
    name: str = typer.Option("momentum_v1", "--name"),
) -> None:
    """Show current local shadow holdings; this never contacts Robinhood."""
    settings = load_settings()
    store = ShadowStore(settings.shadow_dir, name)
    state = store.load_state()
    if state is None:
        typer.echo(f"No shadow state exists for {name}.")
        raise typer.Exit(code=1)
    typer.echo(f"Shadow : {name}")
    typer.echo(f"Cash   : ${state.cash:,.2f}")
    typer.echo(f"Last NAV: ${state.last_nav:,.2f}" if state.last_nav is not None else "Last NAV: N/A")
    typer.echo(f"Benchmark: {state.benchmark_symbol}")
    for symbol, position in sorted(state.positions.items()):
        typer.echo(
            f"  {symbol:6} qty={position.quantity:.6f} avg_cost=${position.average_cost:.4f}"
        )


if __name__ == "__main__":
    app()
