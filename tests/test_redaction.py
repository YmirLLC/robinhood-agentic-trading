from robinhood_agent.redaction import redact_for_persistence


def test_redacts_account_identifiers_recursively():
    payload = {
        "account_number": "123456789",
        "nested": {
            "rhs_account_number": "987654321",
            "other": "keep-me",
        },
        "request_args": {"account_number": "555556666"},
    }
    redacted = redact_for_persistence(payload)
    assert redacted["account_number"].endswith("6789")
    assert redacted["account_number"] != "123456789"
    assert redacted["nested"]["rhs_account_number"].endswith("4321")
    assert redacted["nested"]["other"] == "keep-me"
    assert redacted["request_args"]["account_number"].endswith("6666")
