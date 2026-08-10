from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mcp.shared.auth import OAuthClientInformationFull, OAuthToken


class FileTokenStorage:
    """Minimal persistent MCP OAuth storage.

    The file contains OAuth tokens and dynamic client-registration information.
    It is created with user-only permissions (0600). Never commit it.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)
        os.chmod(self.path, 0o600)

    async def get_tokens(self) -> OAuthToken | None:
        payload = self._read().get("tokens")
        return OAuthToken.model_validate(payload) if payload else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        data = self._read()
        data["tokens"] = tokens.model_dump(mode="json", by_alias=True)
        self._write(data)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        payload = self._read().get("client_info")
        return OAuthClientInformationFull.model_validate(payload) if payload else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = self._read()
        data["client_info"] = client_info.model_dump(mode="json", by_alias=True)
        self._write(data)
