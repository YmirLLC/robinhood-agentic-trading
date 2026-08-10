from robinhood_agent.permissions import READ_ONLY_ALLOWLIST


def test_order_mutation_tools_are_not_allowed():
    forbidden = {
        "review_equity_order",
        "place_equity_order",
        "cancel_equity_order",
        "review_option_order",
        "place_option_order",
        "cancel_option_order",
    }
    assert forbidden.isdisjoint(READ_ONLY_ALLOWLIST)
