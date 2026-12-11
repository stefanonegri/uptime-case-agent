from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from agent import CURRENT_USER_MESSAGE, build_agent, load_mcp_tools
from config import Config

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("uptime-case-agent")

CONFIG = Config.from_env()
log.info(
    "Uptime case agent ready (version=%s, llm=%s, mcp=%s, mcp_auth=%s)",
    CONFIG.agent_version,
    "agent-manager" if CONFIG.use_llm_provider else "openai-direct",
    CONFIG.mcp_url,
    "oauth" if CONFIG.mcp_oauth else ("api-key" if CONFIG.mcp_api_key else "none"),
)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    context: dict[str, Any] | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str | None = None
    agent_version: str | None = None
    tools_available: list[str] | None = None


BUDGET_MESSAGE = (
    "The LLM gateway refused the call (HTTP 429): this agent's model budget or "
    "rate limit in Agent Manager is used up. Try again after the limit resets."
)


def is_rate_limited(exc: BaseException) -> bool:
    """True if the LLM gateway answered 429 (budget, token or request limit)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "status_code", None) == 429 or "RateLimit" in type(exc).__name__:
            return True
        if "429" in str(exc) and "Too Many Requests" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


app = FastAPI(title="Uptime Case Agent", version="1.0.0")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "agent_version": CONFIG.agent_version}


@app.get("/tools")
async def tools() -> dict[str, Any]:
    """Which MCP tools this agent can see right now. Handy in the demo after a role change."""
    names = [t.name for t in await load_mcp_tools(CONFIG)]
    return {"mcp_url": CONFIG.mcp_url, "tools": names}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or str(uuid.uuid4())
    CURRENT_USER_MESSAGE.set(req.message)
    tools = await load_mcp_tools(CONFIG)
    agent = build_agent(CONFIG, tools)
    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=req.message)]},
            config={"configurable": {"thread_id": session_id}},
        )
    except Exception as exc:  # noqa: BLE001
        if is_rate_limited(exc):
            log.warning("LLM gateway refused the call (429): budget or rate limit reached")
            raise HTTPException(status_code=429, detail=BUDGET_MESSAGE) from exc
        log.exception("agent invocation failed")
        raise HTTPException(status_code=500, detail="agent invocation failed") from exc

    final: Any = next(
        (m.content for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage)),
        "(no response)",
    )
    if isinstance(final, list):
        final = "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in final)
    return ChatResponse(
        response=str(final),
        session_id=session_id,
        agent_version=CONFIG.agent_version,
        tools_available=[t.name for t in tools],
    )
