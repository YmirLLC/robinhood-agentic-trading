from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .critic import PROMPT_VERSION as CRITIC_PROMPT_VERSION, build_qtfc_proposal, run_critic_agent
from .experiment import (
    ExperimentManifest,
    ResearchCycleArtifact,
    build_exposure_matched_proposal,
    build_universe_coverage,
    decision_window_diagnostic,
    file_sha256,
    load_manifest,
)
from .fundamental import PROMPT_VERSION as FUNDAMENTAL_PROMPT_VERSION, run_fundamental_agent
from .llm import OpenAICriticProvider, OpenAIFundamentalProvider, OpenAITechnicalProvider
from .models import (
    BaselineProposal,
    CriticAgentArtifact,
    CriticAugmentedProposal,
    ExposureMatchedProposal,
    FeatureArtifact,
    FundamentalAgentArtifact,
    FundamentalAugmentedProposal,
    MultiFactorProposal,
    TechnicalAgentArtifact,
    TechnicalAugmentedProposal,
)
from .multifactor import build_qt_proposal, build_qtf_proposal
from .performance import build_performance_report
from .pricing import extract_quote_marks
from .qf import build_qf_proposal
from .quant import build_feature_artifact, build_momentum_baseline, load_snapshot, save_json_model
from .shadow import ShadowStore, ShadowTradingError, process_shadow_cycle
from .snapshot import capture_snapshot
from .technical import PROMPT_VERSION as TECHNICAL_PROMPT_VERSION, run_technical_agent


def _safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value).strip("-")


def _snapshot_time(payload: dict[str, Any]) -> datetime:
    raw = payload.get("captured_at")
    if not isinstance(raw, str):
        raise ValueError("Snapshot is missing captured_at.")
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _artifact_path(agent_dir: Path, snapshot_id: str, provider: str, model: str, reasoning: str, prompt_version: str) -> Path:
    return agent_dir / f"{snapshot_id}.{provider}.{_safe_slug(model)}.{reasoning}.{prompt_version}.json"


def _shadow_once(
    settings: Settings,
    name: str,
    proposal,
    prices,
    *,
    observed_at: datetime,
    manifest: ExperimentManifest,
):
    store = ShadowStore(settings.shadow_dir, name)
    try:
        return process_shadow_cycle(
            store,
            proposal,
            prices,
            observed_at=observed_at,
            initial_cash=manifest.portfolio.initial_cash,
            benchmark_symbol=manifest.benchmark,
            slippage_bps=manifest.execution.slippage_bps,
            fee_bps=manifest.execution.fee_bps,
            min_trade_notional=manifest.execution.min_trade_notional,
        )
    except ShadowTradingError as exc:
        if "already" not in str(exc).lower():
            raise
        ledger = store.load_ledger()
        match = next((row for row in ledger if str(row.source_snapshot_id) == str(proposal.source_snapshot_id)), None)
        if match is None:
            raise
        return match, [], build_performance_report(name, ledger)


def run_research_cycle(
    settings: Settings,
    manifest_path: Path,
    *,
    snapshot_path: Path | None = None,
    force_llm: bool = False,
) -> tuple[ResearchCycleArtifact, Path]:
    manifest = load_manifest(manifest_path)
    if manifest.llm.provider.lower() != "openai":
        raise ValueError("v0.8 research-cycle currently implements only the OpenAI LLM provider.")

    if snapshot_path is None:
        snapshot_obj, captured_path = asyncio.run(
            capture_snapshot(
                settings,
                symbols=manifest.universe,
                benchmark_symbols=[manifest.benchmark],
                history_days=manifest.history_days,
            )
        )
        snapshot_path = captured_path
        payload = snapshot_obj.model_dump(mode="json")
    else:
        payload = load_snapshot(snapshot_path)

    snapshot_id = str(payload.get("snapshot_id") or "")
    if not snapshot_id:
        raise ValueError("Snapshot is missing snapshot_id.")
    mh = manifest.manifest_hash[:12]
    cycle_path = settings.cycle_dir / manifest.experiment_id / f"{snapshot_id}.{mh}.json"
    if cycle_path.exists() and not force_llm:
        existing = ResearchCycleArtifact.model_validate_json(cycle_path.read_text(encoding="utf-8"))
        if existing.source_snapshot_hash != file_sha256(snapshot_path):
            raise ValueError("Existing cycle snapshot hash does not match current snapshot file.")
        return existing, cycle_path
    if force_llm:
        for arm_name in manifest.arms.model_dump().values():
            ledger = ShadowStore(settings.shadow_dir, arm_name).load_ledger()
            if any(str(row.source_snapshot_id) == snapshot_id for row in ledger):
                raise ValueError(
                    "--force-llm is forbidden after this snapshot has entered a shadow ledger; "
                    "create a new experiment/snapshot instead of mutating committed treatment data."
                )
    captured_at = _snapshot_time(payload)
    diagnostics: list[str] = []
    timing = decision_window_diagnostic(captured_at, manifest.decision_time)
    if timing:
        diagnostics.append(timing)

    context = payload.get("context", {}) if isinstance(payload.get("context"), dict) else {}
    requested = [str(s).strip().upper() for s in context.get("requested_symbols", []) if str(s).strip()]
    if requested and requested != manifest.universe:
        raise ValueError(
            f"Snapshot universe {requested} does not exactly match manifest universe {manifest.universe}."
        )

    feature_path = settings.feature_dir / f"{snapshot_id}.features.{manifest.experiment_id}.{mh}.json"
    baseline_path = settings.proposal_dir / f"{snapshot_id}.momentum.{manifest.experiment_id}.{mh}.json"
    if feature_path.exists() and baseline_path.exists() and not force_llm:
        features = FeatureArtifact.model_validate_json(feature_path.read_text(encoding="utf-8"))
        baseline = BaselineProposal.model_validate_json(baseline_path.read_text(encoding="utf-8"))
    else:
        features = build_feature_artifact(payload, source_path=str(snapshot_path.resolve()))
        baseline = build_momentum_baseline(
            features,
            top_k=manifest.portfolio.top_k,
            target_gross_exposure=manifest.portfolio.gross_exposure,
            max_position_weight=manifest.portfolio.max_position_weight,
            exclude_symbols={manifest.benchmark},
        )
        save_json_model(features, feature_path)
        save_json_model(baseline, baseline_path)

    candidate_symbols = [row.symbol for row in baseline.scores[: manifest.candidate_k]]
    coverage = build_universe_coverage(manifest, features, baseline, candidate_symbols)
    if len(coverage.quant_eligible) != len(manifest.universe):
        diagnostics.append(
            f"Universe coverage: requested={len(manifest.universe)} quant_eligible={len(coverage.quant_eligible)}."
        )

    f_path = _artifact_path(
        settings.fundamental_agent_dir,
        snapshot_id,
        manifest.llm.provider.lower(),
        manifest.llm.model,
        manifest.llm.reasoning,
        FUNDAMENTAL_PROMPT_VERSION,
    )
    f_path = f_path.with_name(f"{f_path.stem}.k{manifest.candidate_k}.{mh}.json")
    if f_path.exists() and not force_llm:
        fundamental = FundamentalAgentArtifact.model_validate_json(f_path.read_text(encoding="utf-8"))
    else:
        fundamental = run_fundamental_agent(
            payload,
            baseline,
            OpenAIFundamentalProvider(),
            model=manifest.llm.model,
            reasoning_effort=manifest.llm.reasoning,
            candidate_k=manifest.candidate_k,
        )
        save_json_model(fundamental, f_path)

    t_path = _artifact_path(
        settings.technical_agent_dir,
        snapshot_id,
        manifest.llm.provider.lower(),
        manifest.llm.model,
        manifest.llm.reasoning,
        TECHNICAL_PROMPT_VERSION,
    )
    t_path = t_path.with_name(f"{t_path.stem}.k{manifest.candidate_k}.{mh}.json")
    if t_path.exists() and not force_llm:
        technical = TechnicalAgentArtifact.model_validate_json(t_path.read_text(encoding="utf-8"))
    else:
        technical = run_technical_agent(
            features,
            baseline,
            OpenAITechnicalProvider(),
            model=manifest.llm.model,
            reasoning_effort=manifest.llm.reasoning,
            candidate_k=manifest.candidate_k,
        )
        save_json_model(technical, t_path)

    qf_path = settings.proposal_dir / f"{snapshot_id}.qf.{manifest.experiment_id}.{mh}.json"
    qt_path = settings.proposal_dir / f"{snapshot_id}.qt.{manifest.experiment_id}.{mh}.json"
    qtf_path = settings.proposal_dir / f"{snapshot_id}.qtf.{manifest.experiment_id}.{mh}.json"
    if qf_path.exists() and qt_path.exists() and qtf_path.exists() and not force_llm:
        qf = FundamentalAugmentedProposal.model_validate_json(qf_path.read_text(encoding="utf-8"))
        qt = TechnicalAugmentedProposal.model_validate_json(qt_path.read_text(encoding="utf-8"))
        qtf = MultiFactorProposal.model_validate_json(qtf_path.read_text(encoding="utf-8"))
    else:
        qf = build_qf_proposal(
            features, baseline, fundamental,
            top_k=manifest.portfolio.top_k,
            fundamental_weight=manifest.factors.qf_fundamental_weight,
            target_gross_exposure=manifest.portfolio.gross_exposure,
            max_position_weight=manifest.portfolio.max_position_weight,
        )
        qt = build_qt_proposal(
            features, baseline, technical,
            top_k=manifest.portfolio.top_k,
            technical_weight=manifest.factors.qt_technical_weight,
            target_gross_exposure=manifest.portfolio.gross_exposure,
            max_position_weight=manifest.portfolio.max_position_weight,
        )
        qtf = build_qtf_proposal(
            features, baseline, fundamental, technical,
            top_k=manifest.portfolio.top_k,
            quant_weight=manifest.factors.qtf_quant_weight,
            fundamental_weight=manifest.factors.qtf_fundamental_weight,
            technical_weight=manifest.factors.qtf_technical_weight,
            target_gross_exposure=manifest.portfolio.gross_exposure,
            max_position_weight=manifest.portfolio.max_position_weight,
        )
        save_json_model(qf, qf_path)
        save_json_model(qt, qt_path)
        save_json_model(qtf, qtf_path)

    qtf_hash = file_sha256(qtf_path)
    critic_path = (
        settings.critic_agent_dir
        / f"{snapshot_id}.{manifest.llm.provider.lower()}.{_safe_slug(manifest.llm.model)}."
        f"{manifest.llm.reasoning}.{CRITIC_PROMPT_VERSION}.{mh}.qtf-{qtf_hash[:12]}.json"
    )
    if critic_path.exists() and not force_llm:
        critic = CriticAgentArtifact.model_validate_json(critic_path.read_text(encoding="utf-8"))
    else:
        critic = run_critic_agent(
            qtf,
            fundamental,
            technical,
            OpenAICriticProvider(),
            model=manifest.llm.model,
            reasoning_effort=manifest.llm.reasoning,
        ).model_copy(
            update={
                "source_qtf_artifact_hash": qtf_hash,
                "source_fundamental_artifact_hash": file_sha256(f_path),
                "source_technical_artifact_hash": file_sha256(t_path),
            }
        )
        save_json_model(critic, critic_path)

    qtfc_path = settings.proposal_dir / f"{snapshot_id}.qtfc.{manifest.experiment_id}.{mh}.json"
    if qtfc_path.exists() and not force_llm:
        qtfc = CriticAugmentedProposal.model_validate_json(qtfc_path.read_text(encoding="utf-8"))
    else:
        qtfc = build_qtfc_proposal(
            qtf,
            critic,
            max_reduction=manifest.critic.max_reduction,
            veto_threshold=manifest.critic.veto_threshold,
        )
        save_json_model(qtfc, qtfc_path)

    scaled_path = settings.proposal_dir / f"{snapshot_id}.qtf-scaled.{manifest.experiment_id}.{mh}.json"
    if scaled_path.exists() and not force_llm:
        scaled = ExposureMatchedProposal.model_validate_json(scaled_path.read_text(encoding="utf-8"))
    else:
        scaled = build_exposure_matched_proposal(
            qtf,
            qtfc,
            source_qtf_artifact_hash=qtf_hash,
            source_qtfc_artifact_hash=file_sha256(qtfc_path),
        )
        save_json_model(scaled, scaled_path)

    prices, price_diagnostics = extract_quote_marks(payload, features)
    diagnostics.extend(price_diagnostics)
    arms_and_proposals = [
        (manifest.arms.q, baseline),
        (manifest.arms.qf, qf),
        (manifest.arms.qt, qt),
        (manifest.arms.qtf, qtf),
        (manifest.arms.qtf_scaled, scaled),
        (manifest.arms.qtfc, qtfc),
    ]
    shadow_arms: dict[str, str] = {}
    for arm_name, proposal in arms_and_proposals:
        entry, _, _ = _shadow_once(
            settings,
            arm_name,
            proposal,
            prices,
            observed_at=captured_at,
            manifest=manifest,
        )
        shadow_arms[arm_name] = str(entry.source_snapshot_id)

    artifact_paths = {
        "features": str(feature_path.resolve()),
        "baseline": str(baseline_path.resolve()),
        "fundamental": str(f_path.resolve()),
        "technical": str(t_path.resolve()),
        "qf": str(qf_path.resolve()),
        "qt": str(qt_path.resolve()),
        "qtf": str(qtf_path.resolve()),
        "critic": str(critic_path.resolve()),
        "qtfc": str(qtfc_path.resolve()),
        "qtf_scaled": str(scaled_path.resolve()),
    }
    artifact_hashes = {name: file_sha256(Path(path)) for name, path in artifact_paths.items()}

    cycle = ResearchCycleArtifact(
        experiment_id=manifest.experiment_id,
        manifest_hash=manifest.manifest_hash,
        manifest_path=str(manifest_path.resolve()),
        source_snapshot_id=snapshot_id,
        source_snapshot_path=str(snapshot_path.resolve()),
        source_snapshot_hash=file_sha256(snapshot_path),
        generated_at=datetime.now(timezone.utc),
        artifact_paths=artifact_paths,
        artifact_hashes=artifact_hashes,
        shadow_arms=shadow_arms,
        universe_coverage=coverage,
        diagnostics=diagnostics,
    )
    save_json_model(cycle, cycle_path)
    return cycle, cycle_path
