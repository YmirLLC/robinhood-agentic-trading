from __future__ import annotations

import math
import random
import statistics
from typing import Literal

from pydantic import BaseModel, Field

from .models import ShadowLedgerEntry


def _average_ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        avg = ((index + 1) + end) / 2.0
        for pos in range(index, end):
            ranks[ordered[pos][0]] = avg
        index = end
    return ranks


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    dx = [value - mx for value in x]
    dy = [value - my for value in y]
    sx = math.sqrt(sum(value * value for value in dx))
    sy = math.sqrt(sum(value * value for value in dy))
    if sx == 0 or sy == 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / (sx * sy)


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 3:
        return None
    return pearson(_average_ranks(x), _average_ranks(y))


def newey_west_mean_inference(values: list[float], *, lags: int) -> tuple[float | None, float | None, float | None, float | None]:
    if len(values) < 2:
        return (statistics.fmean(values) if values else None, None, None, None)
    n = len(values)
    mean = statistics.fmean(values)
    residuals = [value - mean for value in values]
    max_lag = min(max(lags, 0), n - 1)
    gamma0 = sum(value * value for value in residuals) / n
    long_run = gamma0
    for lag in range(1, max_lag + 1):
        covariance = sum(residuals[t] * residuals[t - lag] for t in range(lag, n)) / n
        weight = 1.0 - lag / (max_lag + 1.0)
        long_run += 2.0 * weight * covariance
    long_run = max(long_run, 0.0)
    se = math.sqrt(long_run / n)
    return mean, se, mean - 1.96 * se, mean + 1.96 * se


def moving_block_bootstrap_mean_ci(
    values: list[float],
    *,
    block_length: int,
    resamples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if len(values) < 2 or resamples < 1:
        return None, None
    n = len(values)
    block = max(1, min(block_length, n))
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample: list[float] = []
        while len(sample) < n:
            start = rng.randrange(n)
            for offset in range(block):
                sample.append(values[(start + offset) % n])
                if len(sample) == n:
                    break
        means.append(statistics.fmean(sample))
    means.sort()
    low_index = max(0, int(0.025 * (len(means) - 1)))
    high_index = min(len(means) - 1, int(0.975 * (len(means) - 1)))
    return means[low_index], means[high_index]


class PairedInferenceReport(BaseModel):
    schema_version: Literal["0.8-paired-inference"] = "0.8-paired-inference"
    left_name: str
    right_name: str
    common_snapshots: int
    observations_used: int
    mean_period_return_delta: float | None = None
    hac_lags: int
    hac_standard_error: float | None = None
    hac_ci95_low: float | None = None
    hac_ci95_high: float | None = None
    bootstrap_block_length: int
    bootstrap_resamples: int
    bootstrap_ci95_low: float | None = None
    bootstrap_ci95_high: float | None = None
    right_win_rate: float | None = None
    diagnostics: list[str] = Field(default_factory=list)


def infer_paired_shadow_effect(
    left_name: str,
    left_entries: list[ShadowLedgerEntry],
    right_name: str,
    right_entries: list[ShadowLedgerEntry],
    *,
    hac_lags: int = 5,
    bootstrap_block_length: int = 5,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 20260811,
) -> PairedInferenceReport:
    left_by_id = {str(entry.source_snapshot_id): entry for entry in left_entries}
    right_by_id = {str(entry.source_snapshot_id): entry for entry in right_entries}
    common = sorted(
        set(left_by_id) & set(right_by_id),
        key=lambda key: left_by_id[key].observed_at,
    )
    deltas: list[float] = []
    wins = 0
    diagnostics: list[str] = []
    for snapshot_id in common:
        left = left_by_id[snapshot_id]
        right = right_by_id[snapshot_id]
        if left.portfolio_period_return is None or right.portfolio_period_return is None:
            continue
        delta = right.portfolio_period_return - left.portfolio_period_return
        deltas.append(delta)
        if delta > 0:
            wins += 1

    mean, se, hac_low, hac_high = newey_west_mean_inference(deltas, lags=hac_lags)
    boot_low, boot_high = moving_block_bootstrap_mean_ci(
        deltas,
        block_length=bootstrap_block_length,
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    if len(deltas) < 20:
        diagnostics.append(
            "Fewer than 20 paired observations: HAC/bootstrap intervals are exploratory only."
        )
    if len(common) != len(left_entries) or len(common) != len(right_entries):
        diagnostics.append("Ledgers are not perfectly paired; inference uses common snapshot IDs only.")

    return PairedInferenceReport(
        left_name=left_name,
        right_name=right_name,
        common_snapshots=len(common),
        observations_used=len(deltas),
        mean_period_return_delta=mean,
        hac_lags=hac_lags,
        hac_standard_error=se,
        hac_ci95_low=hac_low,
        hac_ci95_high=hac_high,
        bootstrap_block_length=bootstrap_block_length,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_ci95_low=boot_low,
        bootstrap_ci95_high=boot_high,
        right_win_rate=(wins / len(deltas) if deltas else None),
        diagnostics=diagnostics,
    )
