"""Broker capability boundaries for v0.1.

Keep this module dependency-free so safety policy can be unit-tested even when
MCP transport dependencies are unavailable.
"""

READ_ONLY_ALLOWLIST = frozenset(
    {
        "get_accounts",
        "get_portfolio",
        "get_realized_pnl",
        "get_pnl_trade_history",
        "search",
        "get_watchlists",
        "get_watchlist_items",
        "get_option_watchlist",
        "get_popular_watchlists",
        "get_equity_historicals",
        "get_equity_fundamentals",
        "get_financials",
        "get_equity_price_book",
        "get_equity_technical_indicators",
        "get_earnings_results",
        "get_earnings_calendar",
        "get_indexes",
        "get_index_quotes",
        "get_equity_positions",
        "get_equity_tax_lots",
        "get_equity_quotes",
        "get_equity_orders",
        "get_equity_tradability",
        "get_option_historicals",
        "get_option_chains",
        "get_option_instruments",
        "get_option_quotes",
        "get_option_positions",
        "get_option_orders",
        "get_scans",
        "get_scanner_filter_specs",
        "run_scan",
    }
)

DEFAULT_SNAPSHOT_TOOLS = (
    "get_accounts",
    "get_portfolio",
    "get_equity_positions",
    "get_equity_orders",
    "get_watchlists",
    "get_scans",
)
