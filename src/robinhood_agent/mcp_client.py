from __future__ import annotations

import json
import webbrowser
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import parse_qs, urlparse

import httpx2
from mcp import Client
from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientMetadata
from pydantic import AnyUrl

from .config import Settings
from .models import ToolDescriptor
from .oauth_store import FileTokenStorage
from .permissions import READ_ONLY_ALLOWLIST


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True)
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


class RobinhoodMCPClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def _open_browser(self, authorization_url: str) -> None:
        print("\nRobinhood authorization required.")
        print(f"Open this URL if your browser does not open automatically:\n{authorization_url}\n")
        webbrowser.open(authorization_url)

    async def _wait_for_callback(self) -> AuthorizationCodeResult:
        redirected = input(
            "After Robinhood redirects you, paste the FULL redirected URL here:\n> "
        ).strip()
        params = parse_qs(urlparse(redirected).query)
        if "code" not in params or "state" not in params:
            raise ValueError("Redirect URL is missing OAuth code/state parameters.")
        return AuthorizationCodeResult(
            code=params["code"][0],
            state=params["state"][0],
            iss=params["iss"][0] if "iss" in params else None,
        )

    def _oauth_provider(self) -> OAuthClientProvider:
        metadata_kwargs: dict[str, Any] = {
            "client_name": "Robinhood Agentic Trading Research Client",
            "redirect_uris": [AnyUrl(self.settings.oauth_callback)],
        }
        if self.settings.oauth_scope:
            metadata_kwargs["scope"] = self.settings.oauth_scope

        return OAuthClientProvider(
            server_url=self.settings.robinhood_mcp_url,
            client_metadata=OAuthClientMetadata(**metadata_kwargs),
            storage=FileTokenStorage(self.settings.oauth_store),
            redirect_handler=self._open_browser,
            callback_handler=self._wait_for_callback,
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Client]:
        oauth = self._oauth_provider()
        async with httpx2.AsyncClient(auth=oauth, follow_redirects=True) as http_client:
            transport = streamable_http_client(
                self.settings.robinhood_mcp_url,
                http_client=http_client,
                # Robinhood currently returns HTTP 400 to the optional MCP
                # session-termination request. Closing the local transport is
                # sufficient for this short-lived CLI, so skip remote DELETE.
                terminate_on_close=False,
            )
            async with Client(transport) as client:
                yield client

    async def list_tools(self) -> list[ToolDescriptor]:
        async with self.session() as client:
            result = await client.list_tools()
            descriptors: list[ToolDescriptor] = []
            for tool in result.tools:
                raw = _jsonable(tool)
                schema = raw.get("inputSchema") or raw.get("input_schema") or {}
                descriptors.append(
                    ToolDescriptor(
                        name=raw["name"],
                        description=raw.get("description"),
                        input_schema=schema,
                    )
                )
            return descriptors

    async def call_read_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        if name not in READ_ONLY_ALLOWLIST:
            raise PermissionError(
                f"Tool {name!r} is not in the v0.1 read-only allowlist. "
                "Order-changing tools are intentionally unavailable."
            )
        async with self.session() as client:
            result = await client.call_tool(name, arguments or {})
            return _jsonable(result)
