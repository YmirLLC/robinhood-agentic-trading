import pytest

from robinhood_agent.account import AccountSelectionError, parse_accounts, select_agentic_account


def _response(accounts):
    return {"structuredContent": {"data": {"accounts": accounts}}}


def test_parse_and_auto_select_single_agentic_account():
    accounts = parse_accounts(
        _response(
            [
                {
                    "account_number": "111111111",
                    "type": "margin",
                    "brokerage_account_type": "individual",
                    "state": "active",
                    "agentic_allowed": False,
                },
                {
                    "account_number": "222222222",
                    "type": "cash",
                    "brokerage_account_type": "individual",
                    "nickname": "Agentic",
                    "state": "active",
                    "agentic_allowed": True,
                },
            ]
        )
    )
    selected = select_agentic_account(accounts)
    assert selected.account_number == "222222222"
    assert selected.masked_account_number.endswith("2222")
    assert selected.display_name == "Agentic"


def test_multiple_agentic_accounts_requires_explicit_selection():
    accounts = parse_accounts(
        _response(
            [
                {"account_number": "111111111", "state": "active", "agentic_allowed": True},
                {"account_number": "222222222", "state": "active", "agentic_allowed": True},
            ]
        )
    )
    with pytest.raises(AccountSelectionError, match="Multiple active"):
        select_agentic_account(accounts)


def test_explicit_non_agentic_account_is_rejected():
    accounts = parse_accounts(
        _response(
            [
                {"account_number": "111111111", "state": "active", "agentic_allowed": False},
                {"account_number": "222222222", "state": "active", "agentic_allowed": True},
            ]
        )
    )
    with pytest.raises(AccountSelectionError, match="not accessible"):
        select_agentic_account(accounts, "111111111")
