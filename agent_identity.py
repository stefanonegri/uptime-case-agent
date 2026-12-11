"""AgentID bearer tokens for an OAuth-secured MCP proxy.

Adapted from WSO2's it-helpdesk-agent sample (Apache License 2.0,
https://github.com/wso2/agent-manager/tree/main/samples/it-helpdesk-agent).

Agent Manager injects AMP_AGENTID_* env vars into every platform-hosted agent.
With MCP_OAUTH=true this turns them into an OAuth 2.0 client_credentials token
and attaches it to every MCP request as ``Authorization: Bearer``. The token is
requested with the proxy URL as its ``resource`` (RFC 8707), so it is valid
for that one proxy only.

Demo change: tokens are re-minted after AGENTID_TOKEN_MAX_AGE_SECONDS (default
60) even if they live longer, so a role change made live in the console takes
effect quickly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator

import httpx

from config import Config

log = logging.getLogger("uptime-case-agent")


class AgentIdentityNotProvisionedError(Exception):
    """AgentID has not finished provisioning for this environment yet."""


class AgentIdentityAuth(httpx.Auth):
    def __init__(self, cfg: Config, resource: str) -> None:
        self._cfg = cfg
        self._resource = resource
        self._token: str | None = None
        self._expiry = 0.0
        self._lock = asyncio.Lock()

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        request.headers["Authorization"] = f"Bearer {await self._get_token()}"
        yield request

    async def _get_token(self) -> str:
        async with self._lock:
            if self._token and time.monotonic() < self._expiry:
                return self._token
            if not self._cfg.agentid_ready:
                raise AgentIdentityNotProvisionedError(
                    "AMP_AGENTID_CLIENT_ID / AMP_AGENTID_CLIENT_SECRET / "
                    "AMP_AGENTID_TOKEN_ENDPOINT are not set"
                )
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.post(
                    self._cfg.agentid_token_endpoint,
                    data={
                        "grant_type": "client_credentials",
                        "scope": self._cfg.agentid_scopes,
                        "resource": self._resource,
                    },
                    auth=(self._cfg.agentid_client_id, self._cfg.agentid_client_secret),
                )
                response.raise_for_status()
                token_data = response.json()
            self._token = token_data["access_token"]
            lifetime = min(token_data["expires_in"] * 0.75, self._cfg.agentid_token_max_age)
            self._expiry = time.monotonic() + lifetime
            log.info(
                "Minted AgentID token (expires_in=%s, scope=%s)",
                token_data["expires_in"],
                token_data.get("scope", "?"),
            )
            return self._token


# One auth object per process, so the token cache survives across requests.
_AUTH: AgentIdentityAuth | None = None


def shared_auth(cfg: Config) -> AgentIdentityAuth:
    global _AUTH
    if _AUTH is None:
        _AUTH = AgentIdentityAuth(cfg, resource=cfg.mcp_url)
    return _AUTH
