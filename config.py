"""Configuration from environment variables.

Follows the conventions of WSO2's it-helpdesk-agent sample, so the Agent Manager
tutorials apply unchanged:

- USE_LLM_PROVIDER=true routes model calls through an Agent Manager LLM service
  provider (LLM_PROVIDER_URL / LLM_PROVIDER_KEY, injected by the platform).
  Otherwise OPENAI_API_KEY is used directly.
- UPTIME_MCP_URL points at the Uptime Tools MCP server: the Agent Manager
  gateway URL in the demo, or http://localhost:9000/mcp when run locally.
- MCP_OAUTH=true authenticates to that proxy with the agent's AgentID
  (AMP_AGENTID_* vars, injected by the platform). Otherwise UPTIME_MCP_API_KEY
  is sent as X-API-Key, or nothing at all when it is empty (local mode).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _flag(name: str, default: str = "false") -> bool:
    return _env(name, default).strip().lower() == "true"


@dataclass(frozen=True)
class Config:
    agent_version: str
    llm_model: str
    use_llm_provider: bool
    llm_provider_url: str
    llm_provider_key: str
    llm_provider_key_header: str
    mcp_url: str
    mcp_api_key: str
    mcp_api_key_header: str
    mcp_oauth: bool
    agentid_client_id: str
    agentid_client_secret: str
    agentid_token_endpoint: str
    agentid_scopes: str
    agentid_token_max_age: int

    @property
    def agentid_ready(self) -> bool:
        return bool(
            self.agentid_client_id and self.agentid_client_secret and self.agentid_token_endpoint
        )

    @classmethod
    def from_env(cls) -> "Config":
        use_llm_provider = _flag("USE_LLM_PROVIDER")
        llm_provider_url = _env("LLM_PROVIDER_URL")
        llm_provider_key = _env("LLM_PROVIDER_KEY")
        if use_llm_provider and not (llm_provider_url and llm_provider_key):
            raise RuntimeError(
                "USE_LLM_PROVIDER is true but LLM_PROVIDER_URL / LLM_PROVIDER_KEY are not set"
            )
        if not use_llm_provider and not _env("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY, or USE_LLM_PROVIDER=true with an LLM binding")

        mcp_url = _env("UPTIME_MCP_URL")
        if not mcp_url:
            raise RuntimeError(
                "UPTIME_MCP_URL is not set (e.g. http://localhost:9000/mcp, or the gateway URL "
                "from the agent's Tool Configuration)"
            )

        return cls(
            agent_version=_env("AGENT_VERSION", "dev"),
            llm_model=_env("LLM_MODEL", "gpt-4o-mini"),
            use_llm_provider=use_llm_provider,
            llm_provider_url=llm_provider_url,
            llm_provider_key=llm_provider_key,
            llm_provider_key_header=_env("LLM_PROVIDER_KEY_HEADER", "API-Key"),
            mcp_url=mcp_url,
            mcp_api_key=_env("UPTIME_MCP_API_KEY"),
            mcp_api_key_header=_env("UPTIME_MCP_API_KEY_HEADER", "X-API-Key"),
            mcp_oauth=_flag("MCP_OAUTH"),
            agentid_client_id=_env("AMP_AGENTID_CLIENT_ID"),
            agentid_client_secret=_env("AMP_AGENTID_CLIENT_SECRET"),
            agentid_token_endpoint=_env("AMP_AGENTID_TOKEN_ENDPOINT"),
            agentid_scopes=_env("AMP_AGENTID_SCOPES"),
            # Short on purpose: a role change in the console shows up in the demo
            # within a minute instead of at token expiry.
            agentid_token_max_age=int(_env("AGENTID_TOKEN_MAX_AGE_SECONDS", "60")),
        )
