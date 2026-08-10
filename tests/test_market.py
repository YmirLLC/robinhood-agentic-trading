from datetime import datetime, timezone

import pytest

from robinhood_agent.market import history_start_time, normalize_symbols


def test_normalize_symbols_is_ordered_unique_uppercase():
    assert normalize_symbols(" nvda, AAPL,nvda , msft ") == ["NVDA", "AAPL", "MSFT"]


def test_too_many_explicit_symbols_is_rejected():
    raw = ",".join(f"S{i}" for i in range(21))
    with pytest.raises(ValueError, match="at most 20"):
        normalize_symbols(raw)


def test_history_start_time_is_utc_rfc3339():
    now = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    assert history_start_time(10, now) == "2026-08-01T12:00:00Z"
