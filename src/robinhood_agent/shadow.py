from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import UUID, uuid4

from .models import (
    BaselineProposal,
    CriticAugmentedProposal,
    ExposureMatchedProposal,
    FundamentalAugmentedProposal,
    MultiFactorProposal,
    TechnicalAugmentedProposal,
    PerformanceReport,
    QuoteMark,
    ShadowFill,
    ShadowHoldingMark,
    ShadowLedgerEntry,
    ShadowPosition,
    ShadowState,
)
from .performance import build_performance_report


class ShadowTradingError(RuntimeError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _json_dump(model: object) -> str:
    if hasattr(model, "model_dump"):
        payload = model.model_dump(mode="json")
    else:
        payload = model
    return json.dumps(payload, sort_keys=True)


class ShadowStore:
    def __init__(self, root: Path, portfolio_name: str) -> None:
        safe = "".join(ch for ch in portfolio_name if ch.isalnum() or ch in {"-", "_"}).strip()
        if not safe or safe != portfolio_name:
            raise ShadowTradingError(
                "portfolio_name may contain only letters, numbers, '-' and '_' characters."
            )
        self.root = root / safe
        self.portfolio_name = portfolio_name
        self.state_path = self.root / "state.json"
        self.ledger_path = self.root / "ledger.jsonl"
        self.fills_path = self.root / "fills.jsonl"
        self.report_path = self.root / "report.json"
        self.lock_path = self.root / ".lock"

    @contextmanager
    def locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
        except ImportError as exc:  # pragma: no cover - macOS/Linux supported target
            raise ShadowTradingError("ShadowStore requires fcntl on this platform.") from exc
        with self.lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def load_state(self) -> ShadowState | None:
        if not self.state_path.exists():
            return None
        return ShadowState.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def save_state(self, state: ShadowState) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, self.state_path)

    def load_ledger(self) -> list[ShadowLedgerEntry]:
        if not self.ledger_path.exists():
            return []
        entries: list[ShadowLedgerEntry] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(ShadowLedgerEntry.model_validate_json(line))
        return entries

    def append_ledger(self, entry: ShadowLedgerEntry) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(_json_dump(entry) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def append_fills(self, fills: list[ShadowFill]) -> None:
        if not fills:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self.fills_path.open("a", encoding="utf-8") as handle:
            for fill in fills:
                handle.write(_json_dump(fill) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def save_report(self, report: PerformanceReport) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.report_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, self.report_path)


def initialize_state(
    portfolio_name: str,
    *,
    initial_cash: float,
    benchmark_symbol: str,
) -> ShadowState:
    if initial_cash <= 0:
        raise ShadowTradingError("initial_cash must be positive.")
    benchmark = benchmark_symbol.strip().upper()
    if not benchmark:
        raise ShadowTradingError("benchmark_symbol must not be empty.")
    now = _now()
    return ShadowState(
        portfolio_name=portfolio_name,
        created_at=now,
        updated_at=now,
        initial_cash=initial_cash,
        cash=initial_cash,
        benchmark_symbol=benchmark,
    )


def _require_mark(symbol: str, prices: dict[str, QuoteMark]) -> QuoteMark:
    mark = prices.get(symbol)
    if mark is None or mark.mark <= 0:
        raise ShadowTradingError(f"No frozen price available for required symbol {symbol}.")
    return mark


def _portfolio_nav(state: ShadowState, prices: dict[str, QuoteMark]) -> float:
    nav = state.cash
    for symbol, position in state.positions.items():
        nav += position.quantity * _require_mark(symbol, prices).mark
    if nav <= 0:
        raise ShadowTradingError("Shadow portfolio NAV is non-positive; refusing to rebalance.")
    return nav


def _actionable_reference(mark: QuoteMark, side: str) -> float:
    if side == "buy" and mark.ask is not None:
        return mark.ask
    if side == "sell" and mark.bid is not None:
        return mark.bid
    return mark.mark


def _make_fill(
    *,
    snapshot_id: UUID,
    timestamp: datetime,
    symbol: str,
    side: str,
    quantity: float,
    mark: QuoteMark,
    slippage_bps: float,
    fee_bps: float,
) -> ShadowFill:
    reference = _actionable_reference(mark, side)
    direction = 1.0 if side == "buy" else -1.0
    fill_price = reference * (1.0 + direction * slippage_bps / 10_000.0)
    gross = quantity * fill_price
    fee = gross * fee_bps / 10_000.0
    spread_cost = quantity * abs(reference - mark.mark)
    slippage_cost = quantity * abs(fill_price - reference)
    cash_change = -(gross + fee) if side == "buy" else gross - fee
    return ShadowFill(
        fill_id=uuid4(),
        source_snapshot_id=snapshot_id,
        timestamp=timestamp,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        quantity=quantity,
        mark_price=mark.mark,
        reference_price=reference,
        fill_price=fill_price,
        price_source=mark.source,
        gross_notional=gross,
        spread_cost=spread_cost,
        slippage_cost=slippage_cost,
        fee=fee,
        cash_change=cash_change,
    )


def _apply_fill(state: ShadowState, fill: ShadowFill) -> None:
    current = state.positions.get(fill.symbol)
    if fill.side == "buy":
        old_qty = current.quantity if current else 0.0
        old_cost = current.average_cost if current else 0.0
        new_qty = old_qty + fill.quantity
        if new_qty <= 0:
            raise ShadowTradingError("Invalid buy quantity transition.")
        average_cost = (old_qty * old_cost + fill.quantity * fill.fill_price) / new_qty
        state.positions[fill.symbol] = ShadowPosition(
            symbol=fill.symbol,
            quantity=new_qty,
            average_cost=average_cost,
        )
    else:
        if current is None or current.quantity + 1e-12 < fill.quantity:
            raise ShadowTradingError(f"Shadow sell would create a short position in {fill.symbol}.")
        remaining = current.quantity - fill.quantity
        if remaining <= 1e-10:
            state.positions.pop(fill.symbol, None)
        else:
            state.positions[fill.symbol] = ShadowPosition(
                symbol=fill.symbol,
                quantity=remaining,
                average_cost=current.average_cost,
            )
    state.cash += fill.cash_change


def _mark_holdings(state: ShadowState, prices: dict[str, QuoteMark], nav: float) -> list[ShadowHoldingMark]:
    holdings: list[ShadowHoldingMark] = []
    for symbol, position in sorted(state.positions.items()):
        quote = _require_mark(symbol, prices)
        value = position.quantity * quote.mark
        holdings.append(
            ShadowHoldingMark(
                symbol=symbol,
                quantity=position.quantity,
                average_cost=position.average_cost,
                mark_price=quote.mark,
                price_source=quote.source,
                market_value=value,
                weight=value / nav if nav > 0 else 0.0,
            )
        )
    return holdings


def rebalance_shadow_portfolio(
    state: ShadowState,
    proposal: BaselineProposal | FundamentalAugmentedProposal | TechnicalAugmentedProposal | MultiFactorProposal | CriticAugmentedProposal | ExposureMatchedProposal,
    prices: dict[str, QuoteMark],
    *,
    observed_at: datetime,
    previous_entry: ShadowLedgerEntry | None = None,
    slippage_bps: float = 2.0,
    fee_bps: float = 0.0,
    min_trade_notional: float = 1.0,
) -> tuple[ShadowState, ShadowLedgerEntry, list[ShadowFill]]:
    """Rebalance one shadow portfolio against one frozen snapshot.

    This is a local simulator only. It has no broker imports and no MCP write tools.
    Fractional quantities are allowed so target weights can be represented without
    introducing an unrelated round-lot sizing effect.
    """
    if proposal.execution_intent != "research_only":
        raise ShadowTradingError("Only research_only proposals are accepted by ShadowBroker.")
    if state.last_snapshot_id == proposal.source_snapshot_id:
        raise ShadowTradingError("This snapshot has already been processed by the shadow portfolio.")
    if slippage_bps < 0 or fee_bps < 0 or min_trade_notional < 0:
        raise ShadowTradingError("slippage_bps, fee_bps, and min_trade_notional must be non-negative.")

    pre_trade_nav = _portfolio_nav(state, prices)
    target_weights = {position.symbol: position.target_weight for position in proposal.positions}
    required = set(state.positions) | set(target_weights) | {state.benchmark_symbol}
    for symbol in sorted(required):
        _require_mark(symbol, prices)

    desired_qty: dict[str, float] = {}
    for symbol, weight in target_weights.items():
        mark = _require_mark(symbol, prices)
        desired_qty[symbol] = pre_trade_nav * weight / mark.mark
    for symbol in state.positions:
        desired_qty.setdefault(symbol, 0.0)

    fills: list[ShadowFill] = []

    # Sells first so simulated cash is available before buys. No shorting is allowed.
    for symbol in sorted(desired_qty):
        current_qty = state.positions.get(symbol).quantity if symbol in state.positions else 0.0
        delta = desired_qty[symbol] - current_qty
        if delta >= -1e-12:
            continue
        mark = _require_mark(symbol, prices)
        qty = min(-delta, current_qty)
        if qty * mark.mark < min_trade_notional:
            continue
        fill = _make_fill(
            snapshot_id=proposal.source_snapshot_id,
            timestamp=observed_at,
            symbol=symbol,
            side="sell",
            quantity=qty,
            mark=mark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
        )
        _apply_fill(state, fill)
        fills.append(fill)

    for symbol in sorted(desired_qty):
        current_qty = state.positions.get(symbol).quantity if symbol in state.positions else 0.0
        delta = desired_qty[symbol] - current_qty
        if delta <= 1e-12:
            continue
        mark = _require_mark(symbol, prices)
        if delta * mark.mark < min_trade_notional:
            continue
        fill = _make_fill(
            snapshot_id=proposal.source_snapshot_id,
            timestamp=observed_at,
            symbol=symbol,
            side="buy",
            quantity=delta,
            mark=mark,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
        )
        if -(fill.cash_change) > state.cash + 1e-9:
            affordable = max(
                state.cash / (fill.fill_price * (1.0 + fee_bps / 10_000.0)),
                0.0,
            )
            if affordable * mark.mark < min_trade_notional:
                continue
            fill = _make_fill(
                snapshot_id=proposal.source_snapshot_id,
                timestamp=observed_at,
                symbol=symbol,
                side="buy",
                quantity=affordable,
                mark=mark,
                slippage_bps=slippage_bps,
                fee_bps=fee_bps,
            )
        _apply_fill(state, fill)
        fills.append(fill)

    post_trade_nav = _portfolio_nav(state, prices)
    holdings = _mark_holdings(state, prices, post_trade_nav)
    gross_exposure = sum(item.market_value for item in holdings) / post_trade_nav
    gross_traded = sum(fill.gross_notional for fill in fills)
    buy_notional = sum(fill.gross_notional for fill in fills if fill.side == "buy")
    sell_notional = sum(fill.gross_notional for fill in fills if fill.side == "sell")
    turnover = gross_traded / pre_trade_nav
    one_way_turnover = max(buy_notional, sell_notional) / pre_trade_nav

    benchmark_mark = _require_mark(state.benchmark_symbol, prices)
    if state.benchmark_units is None:
        state.benchmark_units = state.initial_cash / benchmark_mark.mark
    benchmark_nav = state.benchmark_units * benchmark_mark.mark

    period_return = post_trade_nav / pre_trade_nav - 1.0
    benchmark_period_return = 0.0
    if previous_entry is not None:
        if previous_entry.post_trade_nav > 0:
            period_return = post_trade_nav / previous_entry.post_trade_nav - 1.0
        if previous_entry.benchmark_nav is not None and previous_entry.benchmark_nav > 0:
            benchmark_period_return = benchmark_nav / previous_entry.benchmark_nav - 1.0

    diagnostics: list[str] = []
    fallback_symbols = sorted(
        symbol for symbol in required if prices[symbol].source == "historical_close_fallback"
    )
    if fallback_symbols:
        diagnostics.append(
            "Historical-close fallback used for: " + ", ".join(fallback_symbols)
        )

    entry = ShadowLedgerEntry(
        portfolio_name=state.portfolio_name,
        source_snapshot_id=proposal.source_snapshot_id,
        observed_at=observed_at,
        pre_trade_nav=pre_trade_nav,
        post_trade_nav=post_trade_nav,
        cash=state.cash,
        holdings=holdings,
        gross_exposure=gross_exposure,
        gross_traded_notional=gross_traded,
        turnover=turnover,
        one_way_turnover=one_way_turnover,
        spread_cost=sum(fill.spread_cost for fill in fills),
        slippage_cost=sum(fill.slippage_cost for fill in fills),
        fees=sum(fill.fee for fill in fills),
        fill_count=len(fills),
        portfolio_period_return=period_return,
        benchmark_symbol=state.benchmark_symbol,
        benchmark_price=benchmark_mark.mark,
        benchmark_nav=benchmark_nav,
        benchmark_period_return=benchmark_period_return,
        diagnostics=diagnostics,
    )

    state.updated_at = observed_at
    state.last_snapshot_id = proposal.source_snapshot_id
    state.last_nav = post_trade_nav
    return state, entry, fills


def process_shadow_cycle(
    store: ShadowStore,
    proposal: BaselineProposal | FundamentalAugmentedProposal | TechnicalAugmentedProposal | MultiFactorProposal | CriticAugmentedProposal | ExposureMatchedProposal,
    prices: dict[str, QuoteMark],
    *,
    observed_at: datetime,
    initial_cash: float,
    benchmark_symbol: str,
    slippage_bps: float,
    fee_bps: float,
    min_trade_notional: float,
) -> tuple[ShadowLedgerEntry, list[ShadowFill], PerformanceReport]:
    with store.locked():
        state = store.load_state()
        if state is None:
            state = initialize_state(
                store.portfolio_name,
                initial_cash=initial_cash,
                benchmark_symbol=benchmark_symbol,
            )
        elif state.benchmark_symbol != benchmark_symbol.strip().upper():
            raise ShadowTradingError(
                f"Existing portfolio benchmark is {state.benchmark_symbol}; refusing to change it."
            )

        ledger = store.load_ledger()
        if any(entry.source_snapshot_id == proposal.source_snapshot_id for entry in ledger):
            raise ShadowTradingError("This snapshot already exists in the shadow ledger.")
        previous = ledger[-1] if ledger else None
        state, entry, fills = rebalance_shadow_portfolio(
            state,
            proposal,
            prices,
            observed_at=observed_at,
            previous_entry=previous,
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            min_trade_notional=min_trade_notional,
        )
        store.append_fills(fills)
        store.append_ledger(entry)
        store.save_state(state)
        report = build_performance_report(store.portfolio_name, ledger + [entry])
        store.save_report(report)
        return entry, fills, report
