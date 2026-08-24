"""Web client for the shared LangGraph Agent Server."""

import os
from typing import Any, Dict

from dotenv import load_dotenv
from langgraph_sdk import get_client

from customer_support_chat.app.core.logger import logger
from web_app.app.core.user_data_manager import (
    add_operation_log, clear_pending_action, clear_user_decision,
    get_pending_action, set_pending_action,
)

load_dotenv()

LANGGRAPH_API_URL = os.getenv("LANGGRAPH_API_URL", "http://127.0.0.1:2024")
LANGGRAPH_GRAPH_ID = os.getenv("LANGGRAPH_GRAPH_ID", "customer_support")


async def _ensure_thread(client: Any, thread_id: str) -> None:
    try:
        await client.threads.get(thread_id)
    except Exception:
        await client.threads.create(
            thread_id=thread_id, graph_id=LANGGRAPH_GRAPH_ID,
            if_exists="do_nothing",
        )


def _state_values(state: Any) -> dict[str, Any]:
    if isinstance(state, dict):
        return state.get("values", {})
    return getattr(state, "values", {}) or {}


def _has_next(state: Any) -> bool:
    return bool(state.get("next")) if isinstance(state, dict) else bool(getattr(state, "next", None))


def _messages(values: Any) -> list[dict[str, Any]]:
    result = values.get("messages", []) if isinstance(values, dict) else []
    return result if isinstance(result, list) else []


def _latest_ai_text(values: Any) -> str | None:
    for message in reversed(_messages(values)):
        if not isinstance(message, dict) or message.get("type") not in {"ai", "assistant"}:
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            text = "".join(
                part.get("text", "") for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ).strip()
            if text:
                return text
    return None


def _pending_tool_calls(values: Any) -> list[dict[str, Any]]:
    for message in reversed(_messages(values)):
        if isinstance(message, dict) and message.get("tool_calls"):
            return [
                {"id": call["id"], "name": call["name"], "args": call.get("args", {})}
                for call in message["tool_calls"]
            ]
    return []


def _pending_interrupt(state: Any) -> dict[str, Any] | None:
    """Extract the explicit interrupt payload returned by the new WRITE branch."""
    tasks = state.get("tasks", []) if isinstance(state, dict) else getattr(state, "tasks", [])
    for task in tasks or []:
        interrupts = task.get("interrupts", []) if isinstance(task, dict) else getattr(task, "interrupts", [])
        for item in interrupts or []:
            value = item.get("value") if isinstance(item, dict) else getattr(item, "value", None)
            if isinstance(value, dict):
                return value
    return None


async def process_user_message(session_data: Dict[str, Any], user_message: str) -> str:
    """Submit a message to the Agent Server thread used by Studio."""
    thread_id = session_data["session_id"]
    passenger_id = session_data.get("config", {}).get("passenger_id", "5102 899977")
    client = get_client(url=LANGGRAPH_API_URL)
    try:
        await _ensure_thread(client, thread_id)
        add_operation_log(thread_id, {"type": "user_input", "title": "User Message", "content": user_message})
        values = await client.runs.wait(
            thread_id, LANGGRAPH_GRAPH_ID,
            input={"messages": [{"type": "human", "content": user_message}]},
            config={"configurable": {"passenger_id": passenger_id}},
        )
        state = await client.threads.get_state(thread_id)
        state_values = _state_values(state) or values
        response = _latest_ai_text(state_values)
        if _has_next(state):
            interrupt_value = _pending_interrupt(state)
            tool_calls = _pending_tool_calls(state_values)
            pending = interrupt_value or {"tool_calls": tool_calls}
            set_pending_action(thread_id, pending)
            add_operation_log(thread_id, {
                "type": "system_message", "title": "HITL Interrupt",
                "content": "Sensitive action requires user approval",
                "details": pending,
            })
            notice = "[敏感操作需要确认，请在页面中批准或拒绝。]"
            return f"{response}\n\n{notice}" if response else notice
        if response:
            add_operation_log(thread_id, {"type": "ai_response", "title": "AI Response", "content": response})
            return response
        return "抱歉，我暂时无法生成回答，请换一种方式描述。"
    except Exception as exc:
        logger.exception("Agent Server request failed: %s", exc)
        add_operation_log(thread_id, {"type": "error", "title": "Agent Server Error", "content": str(exc)})
        if "AuthenticationError" in str(exc) or "401" in str(exc):
            return "DeepSeek API Key 无效或尚未替换，请修改 .env 后重启完整项目。"
        return "无法连接或调用 LangGraph 服务，请确认 2024 端口的服务已启动。"


async def process_user_decision(
    session_data: Dict[str, Any], decision: str, parameters: dict[str, Any] | None = None
) -> str:
    """Approve or reject the graph paused before sensitive tool execution."""
    thread_id = session_data["session_id"]
    pending = get_pending_action(thread_id)
    if not pending:
        return "当前没有等待确认的操作。"
    client = get_client(url=LANGGRAPH_API_URL)
    try:
        resume = {"decision": decision.lower()}
        if parameters:
            resume["parameters"] = parameters
        values = await client.runs.wait(
            thread_id, LANGGRAPH_GRAPH_ID, command={"resume": resume},
        )
        state = await client.threads.get_state(thread_id)
        response = _latest_ai_text(_state_values(state) or values)
        if _has_next(state):
            next_pending = _pending_interrupt(state)
            if next_pending:
                set_pending_action(thread_id, next_pending)
            return "参数已更新，请核对新的操作摘要并再次确认。"
        clear_pending_action(thread_id)
        clear_user_decision(thread_id)
        add_operation_log(thread_id, {
            "type": "user_input", "title": "User Decision",
            "content": f"User {decision.lower()}d the action",
        })
        return response or ("操作已执行。" if decision.lower() == "approve" else "操作已取消。")
    except Exception as exc:
        logger.exception("Failed to resume Agent Server run: %s", exc)
        return "处理确认操作时发生错误，请检查 LangGraph 服务日志。"
