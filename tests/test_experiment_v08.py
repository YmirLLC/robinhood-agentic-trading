from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from robinhood_agent.experiment import (
    ExperimentManifest,
    build_exposure_matched_proposal,
    build_universe_coverage,
    decision_window_diagnostic,
    load_manifest,
)
from robinhood_agent.models import (
    BaselinePosition,
    BaselineProposal,
    CriticAugmentedPosition,
    CriticAugmentedProposal,
    EquityFeatures,
    FeatureArtifact,
    MultiFactorProposal,
    QTFScore,
)


def _manifest():
    return ExperimentManifest(universe=["AAPL", "MSFT", "XOM"], candidate_k=3)


def _qtf_and_qtfc():
    sid = uuid4(); now = datetime.now(timezone.utc)
    qtf = MultiFactorProposal(
        source_snapshot_id=sid, source_feature_schema="0.3-features",
        source_fundamental_agent_schema="f", source_technical_agent_schema="t",
        generated_at=now, score_formula="QTF", fundamental_prompt_version="f1",
        fundamental_prompt_hash="fh", technical_prompt_version="t1", technical_prompt_hash="th",
        fundamental_provider="fake", technical_provider="fake", fundamental_model="fake",
        technical_model="fake", llm_input_tokens=0, llm_output_tokens=0, candidate_k=3,
        top_k=2, quant_weight=.5, fundamental_weight=.25, technical_weight=.25,
        requested_gross_exposure=.10, max_position_weight=.05, gross_exposure=.10,
        cash_weight=.90,
        scores=[
            QTFScore(symbol="AAPL", quant_score=1, fundamental_score=.5, technical_score=.5,
                     fundamental_confidence=.8, technical_confidence=.8, z_quant_score=1,
                     z_fundamental_score=0, z_technical_score=0, combined_score=.5),
            QTFScore(symbol="MSFT", quant_score=.5, fundamental_score=.5, technical_score=.5,
                     fundamental_confidence=.8, technical_confidence=.8, z_quant_score=.5,
                     z_fundamental_score=0, z_technical_score=0, combined_score=.25),
        ],
        positions=[
            BaselinePosition(symbol="AAPL", target_weight=.05, rank=1, score=.5),
            BaselinePosition(symbol="MSFT", target_weight=.05, rank=2, score=.25),
        ],
    )
    qtfc = CriticAugmentedProposal(
        source_snapshot_id=sid, source_qtf_schema=qtf.schema_version, source_critic_schema="c",
        generated_at=now, critic_prompt_version="c1", critic_prompt_hash="ch",
        critic_provider="fake", critic_model="fake", llm_input_tokens=0, llm_output_tokens=0,
        max_reduction=.5, veto_threshold=.8, original_gross_exposure=.10,
        gross_exposure=.075, cash_weight=.925,
        critic_positions=[
            CriticAugmentedPosition(symbol="AAPL", rank=1, qtf_score=.5,
                original_target_weight=.05, effective_risk=.4, exposure_multiplier=.8,
                vetoed=False, adjusted_target_weight=.04),
            CriticAugmentedPosition(symbol="MSFT", rank=2, qtf_score=.25,
                original_target_weight=.05, effective_risk=.6, exposure_multiplier=.7,
                vetoed=False, adjusted_target_weight=.035),
        ],
        positions=[
            BaselinePosition(symbol="AAPL", target_weight=.04, rank=1, score=.5),
            BaselinePosition(symbol="MSFT", target_weight=.035, rank=2, score=.25),
        ],
    )
    return qtf, qtfc


def test_manifest_hash_is_stable_and_normalizes_symbols(tmp_path: Path):
    path = tmp_path / "manifest.yaml"
    path.write_text("experiment_id: x\nuniverse: [aapl, MSFT, aapl]\nbenchmark: spy\n", encoding="utf-8")
    one = load_manifest(path); two = load_manifest(path)
    assert one.universe == ["AAPL", "MSFT"]
    assert one.benchmark == "SPY"
    assert one.manifest_hash == two.manifest_hash
    assert len(one.manifest_hash) == 64


def test_manifest_rejects_qtf_weights_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum"):
        ExperimentManifest(
            universe=["AAPL", "MSFT"],
            factors={"qtf_quant_weight": .5, "qtf_fundamental_weight": .3, "qtf_technical_weight": .3},
        )


def test_exposure_matched_control_uses_one_common_scale_factor():
    qtf, qtfc = _qtf_and_qtfc()
    scaled = build_exposure_matched_proposal(qtf, qtfc)
    assert scaled.gross_exposure == pytest.approx(.075)
    assert scaled.scale_factor == pytest.approx(.75)
    assert [p.target_weight for p in scaled.positions] == pytest.approx([.0375, .0375])
    assert all(p.target_weight / .05 == pytest.approx(.75) for p in scaled.positions)


def test_exposure_matched_control_refuses_qtfc_more_exposed_than_qtf():
    qtf, qtfc = _qtf_and_qtfc()
    qtfc.gross_exposure = .11
    with pytest.raises(ValueError, match="cannot exceed"):
        build_exposure_matched_proposal(qtf, qtfc)


def test_universe_coverage_never_silently_drops_requested_symbols():
    manifest = _manifest(); sid = uuid4(); now = datetime.now(timezone.utc)
    features = FeatureArtifact(
        source_snapshot_id=sid, generated_at=now,
        features={
            "AAPL": EquityFeatures(symbol="AAPL", as_of=now, bar_count=90, close=100,
                return_20d=.1, return_60d=.2, realized_vol_20d=.3),
            "MSFT": EquityFeatures(symbol="MSFT", as_of=now, bar_count=30, close=100,
                return_20d=.1, return_60d=None, realized_vol_20d=.3),
        },
    )
    baseline = BaselineProposal(
        source_snapshot_id=sid, source_feature_schema=features.schema_version, generated_at=now,
        score_formula="x", top_k=1, requested_gross_exposure=.05, max_position_weight=.05,
        gross_exposure=.05, cash_weight=.95, eligible_symbols=1,
        eligibility_diagnostics={"AAPL": [], "MSFT": ["missing_return_60d"]},
        positions=[BaselinePosition(symbol="AAPL", target_weight=.05, rank=1, score=1)],
    )
    coverage = build_universe_coverage(manifest, features, baseline, ["AAPL"])
    assert coverage.excluded["MSFT"] == ["missing_return_60d"]
    assert coverage.excluded["XOM"] == ["no_parseable_historical_features"]


def test_decision_window_diagnostic_respects_new_york_clock():
    config = _manifest().decision_time
    # 2026-08-10 20:15 UTC == 16:15 America/New_York (EDT)
    assert decision_window_diagnostic(datetime(2026,8,10,20,15,tzinfo=timezone.utc), config) is None
    assert decision_window_diagnostic(datetime(2026,8,10,18,0,tzinfo=timezone.utc), config) is not None


def test_primary_manifest_declares_six_distinct_arms():
    manifest = load_manifest(Path("config/experiment.primary_v1.yaml"))
    arms = manifest.arms.model_dump()
    assert len(set(arms.values())) == 6
    assert arms["qtf_scaled"] == "qtf_scaled_v1"
