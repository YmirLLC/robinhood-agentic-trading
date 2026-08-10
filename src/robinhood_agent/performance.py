from __future__ import annotations

import math
import statistics
from datetime import datetime

from .models import PerformanceReport, ShadowComparisonReport, ShadowLedgerEntry


def _max_drawdown(values: list[float]) -> float | None:
    if not values:
        return None
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        if peak > 0:
            worst = min(worst, value / peak - 1.0)
    return worst


def _annualized_return(start: float, end: float, start_at: datetime, end_at: datetime) -> float | None:
    if start <= 0 or end <= 0 or end_at <= start_at:
        return None
    days = (end_at - start_at).total_seconds() / 86400.0
    if days < 1.0:
        return None
    return (end / start) ** (365.25 / days) - 1.0


def build_performance_report(
    portfolio_name: str,
    entries: list[ShadowLedgerEntry],
) -> PerformanceReport:
    if not entries:
        return PerformanceReport(portfolio_name=portfolio_name, entries=0)

    ordered = sorted(entries, key=lambda entry: entry.observed_at)
    diagnostics: list[str] = []
    navs = [ordered[0].pre_trade_nav] + [entry.post_trade_nav for entry in ordered]
    returns = [
        entry.portfolio_period_return
        for entry in ordered
        if entry.portfolio_period_return is not None
    ]

    total_return = navs[-1] / navs[0] - 1.0 if navs[0] > 0 else None
    annualized = _annualized_return(navs[0], navs[-1], ordered[0].observed_at, ordered[-1].observed_at)

    annualized_volatility = None
    sharpe = None
    sortino = None
    if len(returns) >= 2:
        sigma = statistics.stdev(returns)
        mean_return = statistics.fmean(returns)
        annualized_volatility = sigma * math.sqrt(252.0)
        if sigma > 0:
            sharpe = mean_return / sigma * math.sqrt(252.0)
        downside = [min(value, 0.0) for value in returns]
        downside_dev = math.sqrt(statistics.fmean([value * value for value in downside]))
        if downside_dev > 0:
            sortino = mean_return / downside_dev * math.sqrt(252.0)
    else:
        diagnostics.append("Need at least 3 ledger observations for volatility/Sharpe/Sortino.")

    unique_dates = {entry.observed_at.date() for entry in ordered}
    if len(unique_dates) != len(ordered):
        diagnostics.append(
            "Multiple observations share a calendar date; Sharpe/Sortino still use sqrt(252) and "
            "should not be interpreted as daily until the ledger is sampled once per trading day."
        )

    benchmark_values = [entry.benchmark_nav for entry in ordered if entry.benchmark_nav is not None]
    benchmark_total_return = None
    benchmark_symbol = ordered[-1].benchmark_symbol
    if len(benchmark_values) >= 2 and benchmark_values[0] > 0:
        benchmark_total_return = benchmark_values[-1] / benchmark_values[0] - 1.0
    elif benchmark_symbol:
        diagnostics.append("Benchmark history is incomplete for total-return comparison.")

    excess = None
    if total_return is not None and benchmark_total_return is not None:
        excess = total_return - benchmark_total_return

    return PerformanceReport(
        portfolio_name=portfolio_name,
        benchmark_symbol=benchmark_symbol,
        entries=len(ordered),
        start_at=ordered[0].observed_at,
        end_at=ordered[-1].observed_at,
        total_return=total_return,
        annualized_return=annualized,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=_max_drawdown(navs),
        benchmark_total_return=benchmark_total_return,
        excess_total_return=excess,
        total_turnover=sum(entry.turnover for entry in ordered),
        average_turnover=statistics.fmean([entry.turnover for entry in ordered]),
        total_spread_cost=sum(entry.spread_cost for entry in ordered),
        total_slippage_cost=sum(entry.slippage_cost for entry in ordered),
        total_fees=sum(entry.fees for entry in ordered),
        diagnostics=diagnostics,
    )


def compare_shadow_ledgers(
    left_name: str,
    left_entries: list[ShadowLedgerEntry],
    right_name: str,
    right_entries: list[ShadowLedgerEntry],
) -> ShadowComparisonReport:
    left_report = build_performance_report(left_name, left_entries)
    right_report = build_performance_report(right_name, right_entries)
    diagnostics: list[str] = []

    left_by_id = {entry.source_snapshot_id: entry for entry in left_entries}
    right_by_id = {entry.source_snapshot_id: entry for entry in right_entries}
    common_ids = sorted(
        set(left_by_id) & set(right_by_id),
        key=lambda sid: left_by_id[sid].observed_at,
    )
    if len(common_ids) != len(left_entries) or len(common_ids) != len(right_entries):
        diagnostics.append(
            "Ledgers are not perfectly paired; paired-return statistics use only common snapshot IDs."
        )

    paired_deltas: list[float] = []
    right_wins = 0
    for snapshot_id in common_ids:
        left = left_by_id[snapshot_id]
        right = right_by_id[snapshot_id]
        if left.observed_at != right.observed_at:
            diagnostics.append(f"Observation timestamp differs for snapshot {snapshot_id}.")
        if left.benchmark_symbol != right.benchmark_symbol:
            diagnostics.append(f"Benchmark differs for snapshot {snapshot_id}.")
        if left.portfolio_period_return is None or right.portfolio_period_return is None:
            continue
        delta = right.portfolio_period_return - left.portfolio_period_return
        paired_deltas.append(delta)
        if delta > 0:
            right_wins += 1

    def delta_or_none(right_value, left_value):
        if right_value is None or left_value is None:
            return None
        return right_value - left_value

    return ShadowComparisonReport(
        left_name=left_name,
        right_name=right_name,
        common_snapshots=len(common_ids),
        left_entries=len(left_entries),
        right_entries=len(right_entries),
        left_total_return=left_report.total_return,
        right_total_return=right_report.total_return,
        delta_total_return=delta_or_none(right_report.total_return, left_report.total_return),
        left_sharpe=left_report.sharpe,
        right_sharpe=right_report.sharpe,
        delta_sharpe=delta_or_none(right_report.sharpe, left_report.sharpe),
        left_max_drawdown=left_report.max_drawdown,
        right_max_drawdown=right_report.max_drawdown,
        delta_max_drawdown=delta_or_none(right_report.max_drawdown, left_report.max_drawdown),
        mean_paired_period_return_delta=(
            statistics.fmean(paired_deltas) if paired_deltas else None
        ),
        right_period_win_rate=(right_wins / len(paired_deltas) if paired_deltas else None),
        diagnostics=diagnostics,
    )
