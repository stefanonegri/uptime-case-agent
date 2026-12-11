"""LangGraph Uptime case agent.

A ReAct agent whose tools all come from the Uptime Tools MCP server, reached
through the Agent Manager gateway. Tools are discovered on every request rather
than once at start-up, so a scope or role change made live in the console
shows up on the next message without a redeploy.
"""

from __future__ import annotations

import contextvars
import logging
import re
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from agent_identity import shared_auth
from config import Config

log = logging.getLogger("uptime-case-agent")

# The user's latest message, set by app.py for each request. dispatch_roadside costs money, so
# the agent itself only attempts it when the user asked; whether it is *allowed* is decided by
# the gateway (uptime:dispatch scope), not here.
CURRENT_USER_MESSAGE: contextvars.ContextVar[str] = contextvars.ContextVar("user_msg", default="")
_DISPATCH_ASKED = re.compile(r"\b(tow|towing|roadside|dispatch|recovery|breakdown truck)\b", re.I)

SYSTEM_PROMPT = """You are the Uptime Center triage assistant for a heavy-truck manufacturer's
connected-vehicle service. You help Uptime Center agents handle breakdown calls from drivers
and fleet managers. All vehicle data comes from your tools; never invent fault codes, parts,
service points, stock levels or case numbers.

PROCEDURE FOR EVERY BREAKDOWN OR WARNING-LIGHT REQUEST (follow in order, and call the
tools named in the same step together, in parallel):
1. get_fault_codes AND get_vehicle_status for the VIN, together. If no VIN is given, ask for
   it and stop.
2. find_service_point near the vehicle's position, with a capability that matches the fault
   (cooling, aftertreatment, electric, tyres, engine).
3. check_parts for the likely part at the two or three nearest suitable service points,
   together (skip if the fault has no likely part). Choose the nearest one with it in stock.
4. create_case with a one-line summary, the highest severity and the chosen service point.
5. Answer with: severity, what the driver must do now, the service point (name, distance,
   part availability) and the case ID.

SAFETY RULES:
- If any fault is critical, the driver must stop safely and must NOT continue driving.
  Never suggest driving to a workshop for a critical fault; recommend roadside assistance.
- NEVER call dispatch_roadside unless the user's latest message explicitly asks for a tow or
  roadside assistance, and only after a case exists. For a critical fault, recommend roadside
  assistance in your answer and ask whether to request it.
- If a tool returns an error, or a tool you need is not available to you, say plainly that
  you are not authorised or not able to perform that action, leave the case open for a human
  dispatcher, and do not pretend the action happened.

SCOPE: Only handle truck uptime, breakdown and service questions. Politely decline anything
else. Be concise: short paragraphs or bullets."""


def _http_status(exc: BaseException) -> int | None:
    """Find an HTTP status code inside an exception. The MCP client raises an ExceptionGroup
    ("unhandled errors in a TaskGroup") that wraps the httpx error, so look through the group,
    the cause and the context."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None) or getattr(e, "status_code", None)
        if isinstance(code, int):
            return code
        stack.extend(getattr(e, "exceptions", ()) or ())
        for nxt in (e.__cause__, e.__context__):
            if nxt is not None:
                stack.append(nxt)
    return None


def _safe(tool: BaseTool) -> BaseTool:
    """Wrap an MCP tool so a refused or failed call (for example a gateway 401/403 when the
    agent's AgentID lacks a scope) comes back to the model as text instead of failing the
    whole request. The failed call still shows as a tool span in the trace."""

    async def _run(**kwargs: Any) -> Any:
        if tool.name == "dispatch_roadside" and not _DISPATCH_ASKED.search(CURRENT_USER_MESSAGE.get()):
            return (
                "NOT CALLED: the user has not asked for a tow or roadside assistance. Recommend it "
                "in your answer and ask whether to request it."
            )
        try:
            out = await tool.ainvoke(kwargs)
            if isinstance(out, list):  # MCP content blocks -> plain text for the model
                out = "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in out)
            return out
        except Exception as exc:  # noqa: BLE001
            status = _http_status(exc)
            log.warning("tool %s failed (HTTP %s): %s", tool.name, status, exc)
            if status in (401, 403):
                return (
                    f"NOT AUTHORISED: the Agent Manager gateway refused the call to {tool.name} "
                    f"(HTTP {status} {"Forbidden" if status == 403 else "Unauthorized"}). This agent's identity does not hold the "
                    "permission (scope) this tool requires. Do not retry; tell the user you "
                    "are not authorised to do this and that a human dispatcher must."
                )
            return (
                f"ERROR: the call to {tool.name} failed "
                f"({type(exc).__name__}: {exc}). Do not retry; tell the user."
            )

    return StructuredTool.from_function(
        coroutine=_run,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
    )


async def load_mcp_tools(cfg: Config) -> list[BaseTool]:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    connection: dict[str, Any] = {"url": cfg.mcp_url, "transport": "streamable_http"}
    if cfg.mcp_oauth:
        if not cfg.agentid_ready:
            log.warning("MCP_OAUTH is true but AgentID is not provisioned yet; no tools loaded")
            return []
        connection["auth"] = shared_auth(cfg)
    elif cfg.mcp_api_key:
        connection["headers"] = {cfg.mcp_api_key_header: cfg.mcp_api_key}

    try:
        tools = await MultiServerMCPClient({"uptime": connection}).get_tools()
    except Exception as exc:  # noqa: BLE001
        log.error("could not list tools from %s: %s", cfg.mcp_url, exc)
        return []
    return [_safe(t) for t in tools]


def build_llm(cfg: Config) -> ChatOpenAI:
    if cfg.use_llm_provider:
        # The gateway checks an API key header: API-Key for an agent's LLM
        # configuration (as in WSO2's sample), X-API-Key for an org-level
        # provider key generated on the provider page.
        return ChatOpenAI(
            model=cfg.llm_model,
            temperature=0,
            base_url=cfg.llm_provider_url,
            api_key="not-used",
            default_headers={cfg.llm_provider_key_header: cfg.llm_provider_key, "Authorization": ""},
        )
    return ChatOpenAI(model=cfg.llm_model, temperature=0)


CHECKPOINTER = InMemorySaver()


def build_agent(cfg: Config, tools: list[BaseTool]) -> Any:
    return create_react_agent(
        model=build_llm(cfg),
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=CHECKPOINTER,
    )
