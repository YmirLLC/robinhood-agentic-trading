from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MCP_URL = "https://agent.robinhood.com/mcp/trading"
DEFAULT_CALLBACK = "http://localhost:3030/callback"


@dataclass(frozen=True)
class Settings:
    robinhood_mcp_url: str
    oauth_callback: str
    oauth_scope: str | None
    oauth_store: Path
    data_dir: Path
    account_number: str | None

    @property
    def snapshot_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def normalized_dir(self) -> Path:
        return self.data_dir / "normalized"

    @property
    def feature_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def proposal_dir(self) -> Path:
        return self.data_dir / "proposals"

    @property
    def shadow_dir(self) -> Path:
        return self.data_dir / "shadow"


def load_settings() -> Settings:
    data_dir = Path(os.getenv("TRADING_AGENT_DATA_DIR", "./data")).expanduser().resolve()
    default_oauth_store = Path("~/.config/robinhood-agentic-trading/oauth.json").expanduser()
    oauth_store = Path(
        os.getenv("TRADING_AGENT_OAUTH_STORE", str(default_oauth_store))
    ).expanduser().resolve()

    scope = os.getenv("TRADING_AGENT_OAUTH_SCOPE")
    if scope is not None and not scope.strip():
        scope = None

    return Settings(
        robinhood_mcp_url=os.getenv("ROBINHOOD_MCP_URL", DEFAULT_MCP_URL),
        oauth_callback=os.getenv("TRADING_AGENT_OAUTH_CALLBACK", DEFAULT_CALLBACK),
        oauth_scope=scope,
        oauth_store=oauth_store,
        data_dir=data_dir,
        account_number=(os.getenv("TRADING_AGENT_ACCOUNT_NUMBER") or None),
    )
