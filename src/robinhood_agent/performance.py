from __future__ import annotations

import math
import statistics
from datetime import datetime

from .models import PerformanceReport, ShadowLedgerEntry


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
