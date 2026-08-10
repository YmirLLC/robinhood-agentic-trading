from robinhood_agent.config import DEFAULT_MCP_URL, load_settings


def test_default_mcp_url(monkeypatch, tmp_path):
    monkeypatch.delenv("ROBINHOOD_MCP_URL", raising=False)
    monkeypatch.setenv("TRADING_AGENT_DATA_DIR", str(tmp_path))
    settings = load_settings()
    assert settings.robinhood_mcp_url == DEFAULT_MCP_URL
    assert settings.snapshot_dir == tmp_path / "snapshots"
    assert settings.account_number is None
