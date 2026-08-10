from __future__ import annotations

from typing import Any

from .models import AccountState


class AccountSelectionError(RuntimeError):
    pass


def structured_data(response: Any) -> dict[str, Any]:
    """Extract structuredContent.data from an MCP tool result serialized by _jsonable."""
    if not isinstance(response, dict):
        return {}
    structured = response.get("structuredContent") or response.get("structured_content")
    if not isinstance(structured, dict):
        return {}
    data = structured.get("data")
    return data if isinstance(data, dict) else {}


def parse_accounts(response: Any) -> list[AccountState]:
    raw_accounts = structured_data(response).get("accounts", [])
    if not isinstance(raw_accounts, list):
        return []

    accounts: list[AccountState] = []
    for item in raw_accounts:
        if isinstance(item, dict) and item.get("account_number"):
            accounts.append(AccountState.model_validate(item))
    return accounts


def select_agentic_account(
    accounts: list[AccountState],
    preferred_account_number: str | None = None,
) -> AccountState:
    """Select the broker account that this MCP agent may act on.

    Safety behavior:
    - An explicit configured account must exist, be active, and agentic_allowed.
    - Without configuration, auto-select only when exactly one active account is
      agentic_allowed. Multiple eligible accounts are an error, never a guess.
    """
    if preferred_account_number:
        match = next(
            (a for a in accounts if a.account_number == preferred_account_number),
            None,
        )
        if match is None:
            raise AccountSelectionError("Configured account was not returned by get_accounts.")
        if not match.agentic_allowed:
            raise AccountSelectionError(
                "Configured account is not accessible to this MCP agent (agentic_allowed=false)."
            )
        if not match.is_active:
            raise AccountSelectionError("Configured account is not active.")
        return match

    eligible = [a for a in accounts if a.agentic_allowed and a.is_active]
    if not eligible:
        raise AccountSelectionError("No active agentic_allowed account is available to this agent.")
    if len(eligible) > 1:
        raise AccountSelectionError(
            "Multiple active agentic_allowed accounts are available; set "
            "TRADING_AGENT_ACCOUNT_NUMBER explicitly."
        )
    return eligible[0]
