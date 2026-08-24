"""Adaptive RAG customer-support graph.

The runtime has one graph and three explicit branches: direct conversation,
knowledge retrieval, and allow-listed structured database operations.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from customer_support_chat.app.core.logger import logger
from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings
from customer_support_chat.app.core.state import State
from customer_support_chat.app.services.adaptive_rag import adaptive_rag_service
from customer_support_chat.app.services.database_service import database_service
from customer_support_chat.app.services.routing import route_user_request


settings = get_settings()
llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    openai_api_key=settings.OPENAI_API_KEY,
    openai_api_base=settings.OPENAI_BASE_URL or None,
    extra_body=chat_model_extra_body(),
    temperature=0,
    max_tokens=settings.MAX_TOKENS,
)


def _latest_query(state: State) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content).strip()
    return ""


def prepare_request(state: State) -> dict:
    return {
        "query": _latest_query(state),
        "retrieval_query": "",
        "retrieved_documents": [],
        "rewrite_count": 0,
        "database_plan": {},
        "database_result": {},
    }


def query_router(state: State) -> dict:
    try:
        decision = route_user_request(state["query"])
        payload = decision.model_dump()
    except Exception as exc:
        logger.exception("query router failed: %s", exc)
        payload = {
            "route": "direct", "domain": "general", "intent": "unknown",
            "complexity": "simple", "confidence": 0.0, "reason": "路由服务不可用",
        }
    logger.info(
        "route=%s domain=%s intent=%s confidence=%.2f reason=%s",
        payload["route"], payload["domain"], payload["intent"],
        payload["confidence"], payload["reason"],
    )
    return {"route_decision": payload}


def choose_route(state: State) -> Literal["clarify", "direct", "knowledge_retrieve", "database_planner"]:
    decision = state["route_decision"]
    if decision["confidence"] < settings.ROUTER_CONFIDENCE_THRESHOLD:
        return "clarify"
    return {
        "direct": "direct",
        "knowledge": "knowledge_retrieve",
        "database": "database_planner",
    }[decision["route"]]


def clarify(state: State) -> dict:
    decision = state.get("route_decision", {})
    domain = decision.get("domain", "general")
    return {"messages": [AIMessage(content=(
        f"我还不能安全地判断你的请求（当前识别领域：{domain}）。"
        "请说明你是想了解规则、查询现有记录，还是修改/取消一项业务，并补充相关编号。"
    ))]}


def direct_answer(state: State) -> dict:
    response = llm.invoke([
        SystemMessage(content=(
            "你是旅行客服助手。这里只处理不依赖知识库和业务数据库的一般对话。"
            "简洁回答；如果用户开始询问政策或个人订单，引导其明确具体问题。"
        )),
        HumanMessage(content=state["query"]),
    ])
    return {"messages": [AIMessage(content=response.content)]}


def knowledge_retrieve(state: State) -> dict:
    decision = state["route_decision"]
    retrieval_query = state.get("retrieval_query") or state["query"]
    complexity = "complex" if state.get("rewrite_count", 0) else decision.get("complexity", "simple")
    try:
        strategy, documents = adaptive_rag_service.retrieve(
            retrieval_query, decision["domain"], complexity
        )
        grade = adaptive_rag_service.grade(state["query"], documents)
    except Exception as exc:
        logger.exception("knowledge retrieval failed: %s", exc)
        strategy, documents = ("hybrid" if complexity == "complex" else "dense"), []
        grade_reason = "知识库连接或检索失败"
        logger.info("strategy=%s documents=0 evidence=false reason=%s", strategy, grade_reason)
        return {
            "retrieval_query": retrieval_query,
            "retrieval_strategy": strategy,
            "retrieved_documents": [],
            "evidence_sufficient": False,
            "evidence_reason": grade_reason,
        }
    logger.info(
        "strategy=%s documents=%d evidence=%s reason=%s",
        strategy, len(documents), grade.sufficient, grade.reason,
    )
    return {
        "retrieval_query": retrieval_query,
        "retrieval_strategy": strategy,
        "retrieved_documents": documents,
        "evidence_sufficient": grade.sufficient,
        "evidence_reason": grade.reason,
    }


def after_evidence(state: State) -> Literal["knowledge_answer", "rewrite_query", "insufficient_evidence"]:
    if state.get("evidence_sufficient"):
        return "knowledge_answer"
    return "rewrite_query" if state.get("rewrite_count", 0) < 1 else "insufficient_evidence"


def rewrite_query(state: State) -> dict:
    try:
        rewritten = adaptive_rag_service.rewrite(state["query"], state["route_decision"]["domain"])
    except Exception as exc:
        logger.warning("query rewrite failed; retrying original query with hybrid retrieval: %s", exc)
        rewritten = state["query"]
    logger.info("query_rewrite original=%r rewritten=%r", state["query"], rewritten)
    return {"retrieval_query": rewritten, "rewrite_count": state.get("rewrite_count", 0) + 1}


def knowledge_answer(state: State) -> dict:
    documents = state["retrieved_documents"]
    evidence = "\n\n".join(
        f"[{index}] {doc['title']} | v{doc.get('version', '')} | {doc.get('section_title', '')}\n"
        f"{doc.get('content', '')}"
        for index, doc in enumerate(documents, 1)
    )
    response = llm.invoke([
        SystemMessage(content=(
            "你是旅行客服知识问答助手。只能依据给定证据回答，不得用常识补全事实。"
            "注意适用范围、版本、日期和例外。结尾用“依据：”列出实际使用的编号和来源。"
        )),
        HumanMessage(content=f"问题：{state['query']}\n\n证据：\n{evidence}"),
    ])
    return {"messages": [AIMessage(content=response.content)]}


def insufficient_evidence(state: State) -> dict:
    return {"messages": [AIMessage(content=(
        "我已尝试检索并改写查询，但当前知识库仍没有足够证据可靠回答这个问题。"
        f"证据评估：{state.get('evidence_reason', '证据不足')}。请补充条件或联系人工客服。"
    ))]}


def database_plan(state: State) -> dict:
    try:
        plan = database_service.plan(state["query"], state["route_decision"]["domain"])
        payload = plan.model_dump()
    except Exception as exc:
        logger.exception("database planning failed: %s", exc)
        payload = {
            "operation": "read", "action": "list_user_flights", "domain": "flight",
            "parameters": {}, "summary": "数据库请求解析失败", "confidence": 0.0,
            "missing_fields": ["明确的操作和业务参数"],
        }
    logger.info(
        "database operation=%s action=%s confidence=%.2f missing=%s",
        payload["operation"], payload["action"], payload["confidence"], payload["missing_fields"],
    )
    return {"database_plan": payload}


def choose_database_path(state: State) -> Literal["database_clarify", "database_read", "database_confirm"]:
    plan = state["database_plan"]
    if plan["confidence"] < settings.ROUTER_CONFIDENCE_THRESHOLD or plan.get("missing_fields"):
        return "database_clarify"
    return "database_read" if plan["operation"] == "read" else "database_confirm"


def database_clarify(state: State) -> dict:
    missing = "、".join(state["database_plan"].get("missing_fields", [])) or "更具体的业务信息"
    return {"messages": [AIMessage(content=f"执行这项请求前还需要：{missing}。请补充后再试。")]}


def _passenger_id(config: RunnableConfig) -> str:
    passenger_id = config.get("configurable", {}).get("passenger_id")
    if not passenger_id:
        raise ValueError("No passenger_id configured")
    return str(passenger_id)


def database_read(state: State, config: RunnableConfig) -> dict:
    try:
        result = database_service.execute_read(state["database_plan"], _passenger_id(config))
        logger.info("database_read action=%s count=%s", result["action"], result["count"])
    except Exception as exc:
        logger.exception("database read failed: %s", exc)
        result = {"ok": False, "error": "数据库查询失败，请稍后重试。", "rows": []}
    return {"database_result": result}


def database_read_answer(state: State) -> dict:
    result = state["database_result"]
    if not result.get("ok"):
        return {"messages": [AIMessage(content=result.get("error", "数据库查询失败。"))]}
    if not result.get("rows"):
        return {"messages": [AIMessage(content="没有查到符合条件的业务记录。")]}
    response = llm.invoke([
        SystemMessage(content="将数据库查询结果整理成简洁中文客服答复。不得编造字段或记录。"),
        HumanMessage(content=f"用户问题：{state['query']}\n查询结果：{json.dumps(result, ensure_ascii=False, default=str)}"),
    ])
    return {"messages": [AIMessage(content=response.content)]}


def database_confirm(state: State, config: RunnableConfig) -> dict:
    plan = {**state["database_plan"], "parameters": dict(state["database_plan"].get("parameters", {}))}
    passenger_id = _passenger_id(config)
    for _ in range(3):
        operation_id = database_service.operation_id(plan, passenger_id)
        decision = interrupt({
            "type": "database_write_confirmation",
            "operation_id": operation_id,
            "summary": plan["summary"],
            "action": plan["action"],
            "parameters": plan["parameters"],
            "warning": "确认内容与这些参数绑定；参数变化后必须重新确认。",
        })
        if isinstance(decision, str):
            decision = {"decision": decision}
        choice = str((decision or {}).get("decision", "reject")).lower()
        if choice in {"reject", "cancel", "denied"}:
            logger.info("database_write action=%s confirmation=rejected", plan["action"])
            return {
                "confirmation_result": {"decision": "reject", "operation_id": operation_id},
                "messages": [AIMessage(content="操作已取消，数据库未发生修改。")],
            }
        if choice in {"modify", "change"}:
            changed = (decision or {}).get("parameters")
            if not isinstance(changed, dict) or not changed:
                return {"messages": [AIMessage(content="没有收到有效的新参数，操作已取消。")]}
            plan["parameters"].update(changed)
            plan["summary"] = f"待执行：{plan['action']}；参数：{json.dumps(plan['parameters'], ensure_ascii=False)}"
            continue
        if choice in {"approve", "confirm", "approved"}:
            try:
                result = database_service.execute_write(plan, passenger_id)
            except Exception as exc:
                logger.exception("database write failed after confirmation: %s", exc)
                return {
                    "confirmation_result": {"decision": "approve", "operation_id": operation_id},
                    "database_result": {"ok": False, "error": str(exc)},
                    "messages": [AIMessage(content=f"已确认，但操作执行失败：{exc}")],
                }
            logger.info(
                "database_write action=%s confirmation=approved operation_id=%s duplicate=%s",
                plan["action"], operation_id, result.get("duplicate"),
            )
            return {
                "database_plan": plan,
                "database_result": result,
                "confirmation_result": {"decision": "approve", "operation_id": operation_id},
                "messages": [AIMessage(content=result["message"])],
            }
        return {"messages": [AIMessage(content="无法识别确认结果，操作已取消。")]}
    return {"messages": [AIMessage(content="参数修改次数过多，请重新发起请求。")]}


builder = StateGraph(State)
builder.add_node("prepare_request", prepare_request)
builder.add_node("query_router", query_router)
builder.add_node("clarify", clarify)
builder.add_node("direct", direct_answer)
builder.add_node("knowledge_retrieve", knowledge_retrieve)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("knowledge_answer", knowledge_answer)
builder.add_node("insufficient_evidence", insufficient_evidence)
builder.add_node("database_planner", database_plan)
builder.add_node("database_clarify", database_clarify)
builder.add_node("database_read", database_read)
builder.add_node("database_read_answer", database_read_answer)
builder.add_node("database_confirm", database_confirm)

builder.add_edge(START, "prepare_request")
builder.add_edge("prepare_request", "query_router")
builder.add_conditional_edges("query_router", choose_route)
builder.add_edge("clarify", END)
builder.add_edge("direct", END)
builder.add_conditional_edges("knowledge_retrieve", after_evidence)
builder.add_edge("rewrite_query", "knowledge_retrieve")
builder.add_edge("knowledge_answer", END)
builder.add_edge("insufficient_evidence", END)
builder.add_conditional_edges("database_planner", choose_database_path)
builder.add_edge("database_clarify", END)
builder.add_edge("database_read", "database_read_answer")
builder.add_edge("database_read_answer", END)
builder.add_edge("database_confirm", END)

# Local Python users get an in-memory checkpointer. Agent Server injects its own.
adaptive_rag_graph = builder.compile(checkpointer=MemorySaver())
multi_agentic_graph = adaptive_rag_graph  # backwards-compatible import name
langgraph_app = builder.compile()
