from __future__ import annotations

from datetime import datetime, timedelta, timezone


MAX_V02_SYMBOLS = 20


def normalize_symbols(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        candidates = raw.split(",")
    else:
        candidates = list(raw)

    result: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        symbol = str(value).strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        result.append(symbol)

    if len(result) > MAX_V02_SYMBOLS:
        raise ValueError(
            f"v0.2 accepts at most {MAX_V02_SYMBOLS} explicit symbols per snapshot; got {len(result)}."
        )
    return result


def history_start_time(history_days: int, now: datetime | None = None) -> str:
    if history_days < 1:
        raise ValueError("history_days must be >= 1")
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    start = current.astimezone(timezone.utc) - timedelta(days=history_days)
    return start.isoformat().replace("+00:00", "Z")


def batches(symbols: list[str], size: int) -> list[list[str]]:
    if size < 1:
        raise ValueError("batch size must be >= 1")
    return [symbols[i : i + size] for i in range(0, len(symbols), size)]
