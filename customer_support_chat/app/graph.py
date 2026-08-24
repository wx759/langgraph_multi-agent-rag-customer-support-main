"""Adaptive RAG customer support with human-approved knowledge governance."""

from __future__ import annotations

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
from customer_support_chat.app.services.knowledge_admin import knowledge_admin_service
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
        "admin_authorized": False,
        "knowledge_change_plan": {},
        "knowledge_change_result": {},
    }


def query_router(state: State) -> dict:
    try:
        payload = route_user_request(state["query"]).model_dump()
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


def choose_route(state: State) -> Literal["clarify", "direct", "knowledge_retrieve", "admin_authorize"]:
    decision = state["route_decision"]
    if decision["confidence"] < settings.ROUTER_CONFIDENCE_THRESHOLD:
        return "clarify"
    return {
        "direct": "direct",
        "knowledge": "knowledge_retrieve",
        "admin": "admin_authorize",
    }[decision["route"]]


def clarify(state: State) -> dict:
    return {"messages": [AIMessage(content=(
        "我还不能可靠判断你的请求。请说明你是想咨询旅行政策，"
        "还是以管理员身份发布、下线或删除知识库文档。"
    ))]}


def direct_answer(state: State) -> dict:
    response = llm.invoke([
        SystemMessage(content=(
            "你是旅行政策客服助手。回答一般对话，但明确说明当前系统不连接订单、航班或预订数据库，"
            "因此不能查询或修改个人订单。政策规则问题应引导用户直接提问。"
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
        return {
            "retrieval_query": retrieval_query,
            "retrieval_strategy": strategy,
            "retrieved_documents": [],
            "evidence_sufficient": False,
            "evidence_reason": "知识库连接或检索失败",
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
    evidence = "\n\n".join(
        f"[{index}] {doc['title']} | v{doc.get('version', '')} | {doc.get('section_title', '')}\n"
        f"{doc.get('content', '')}"
        for index, doc in enumerate(state["retrieved_documents"], 1)
    )
    response = llm.invoke([
        SystemMessage(content=(
            "你是旅行政策问答助手。只能依据给定证据回答，不得用常识补全事实。"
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


def admin_authorize(state: State, config: RunnableConfig) -> dict:
    role = str(config.get("configurable", {}).get("role", "customer"))
    authorized = role == "admin"
    logger.info("knowledge_admin authorized=%s", authorized)
    return {"admin_authorized": authorized}


def after_admin_authorize(state: State) -> Literal["admin_plan", "admin_denied"]:
    return "admin_plan" if state.get("admin_authorized") else "admin_denied"


def admin_denied(state: State) -> dict:
    return {"messages": [AIMessage(content="该请求会修改远端知识库，仅管理员入口可以执行。普通客服对话未获得写权限。")]}


def admin_plan(state: State) -> dict:
    try:
        plan = knowledge_admin_service.plan(state["query"])
    except Exception as exc:
        logger.exception("knowledge change planning failed: %s", exc)
        plan = {
            "action": "publish", "source_path": None, "document_id": None,
            "version": None, "parameters": {}, "confidence": 0.0,
            "missing_fields": ["有效的知识库操作参数"],
            "summary": "知识库变更计划生成失败",
        }
    logger.info(
        "knowledge_change action=%s document_id=%s confidence=%.2f missing=%s",
        plan.get("action"), plan.get("document_id"), plan.get("confidence", 0.0),
        plan.get("missing_fields"),
    )
    return {"knowledge_change_plan": plan}


def after_admin_plan(state: State) -> Literal["admin_clarify", "admin_confirm"]:
    plan = state["knowledge_change_plan"]
    if plan.get("confidence", 0.0) < settings.ROUTER_CONFIDENCE_THRESHOLD or plan.get("missing_fields"):
        return "admin_clarify"
    return "admin_confirm"


def admin_clarify(state: State) -> dict:
    missing = "、".join(state["knowledge_change_plan"].get("missing_fields", [])) or "完整变更参数"
    return {"messages": [AIMessage(content=f"生成知识库变更计划前还需要：{missing}。请补充后重新提交。")]}


def admin_confirm(state: State, config: RunnableConfig) -> dict:
    if str(config.get("configurable", {}).get("role", "customer")) != "admin":
        return {"messages": [AIMessage(content="管理员权限已失效，知识库未发生修改。")]}
    plan = dict(state["knowledge_change_plan"])
    for _ in range(3):
        decision = interrupt({
            "type": "knowledge_change_confirmation",
            "operation_id": plan.get("operation_id"),
            "summary": plan.get("summary"),
            "action": plan.get("action"),
            "parameters": {
                "source_path": plan.get("source_path"),
                "document_id": plan.get("document_id"),
                "version": plan.get("version"),
                **dict(plan.get("parameters") or {}),
            },
            "metadata_preview": plan.get("metadata_preview", {}),
            "chunk_count": plan.get("chunk_count"),
            "warning": "批准后将修改远端 Qdrant；参数变化后必须重新确认。",
        })
        if isinstance(decision, str):
            decision = {"decision": decision}
        choice = str((decision or {}).get("decision", "reject")).lower()
        if choice in {"reject", "cancel", "denied"}:
            logger.info("knowledge_change action=%s confirmation=rejected", plan.get("action"))
            return {
                "confirmation_result": {"decision": "reject", "operation_id": plan.get("operation_id")},
                "messages": [AIMessage(content="知识库变更已取消，远端 Qdrant 未发生修改。")],
            }
        if choice in {"modify", "change"}:
            changes = (decision or {}).get("parameters")
            if not isinstance(changes, dict) or not changes:
                return {"messages": [AIMessage(content="没有收到有效的新参数，知识库变更已取消。")]}
            try:
                plan = knowledge_admin_service.modify(plan, changes)
            except Exception as exc:
                return {"messages": [AIMessage(content=f"新参数校验失败，知识库未修改：{exc}")]}
            continue
        if choice in {"approve", "confirm", "approved"}:
            try:
                result = knowledge_admin_service.execute(plan)
            except Exception as exc:
                logger.exception("knowledge change failed after confirmation: %s", exc)
                return {
                    "confirmation_result": {"decision": "approve", "operation_id": plan.get("operation_id")},
                    "knowledge_change_result": {"ok": False, "error": str(exc)},
                    "messages": [AIMessage(content=f"审批已通过，但知识库变更执行失败：{exc}")],
                }
            logger.info(
                "knowledge_change action=%s confirmation=approved operation_id=%s duplicate=%s",
                plan.get("action"), plan.get("operation_id"), result.get("duplicate"),
            )
            return {
                "knowledge_change_plan": plan,
                "knowledge_change_result": result,
                "confirmation_result": {"decision": "approve", "operation_id": plan.get("operation_id")},
                "messages": [AIMessage(content=result["message"])],
            }
        return {"messages": [AIMessage(content="无法识别确认结果，知识库未发生修改。")]}
    return {"messages": [AIMessage(content="参数修改次数过多，请重新发起知识库变更请求。")]}


builder = StateGraph(State)
builder.add_node("prepare_request", prepare_request)
builder.add_node("query_router", query_router)
builder.add_node("clarify", clarify)
builder.add_node("direct", direct_answer)
builder.add_node("knowledge_retrieve", knowledge_retrieve)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("knowledge_answer", knowledge_answer)
builder.add_node("insufficient_evidence", insufficient_evidence)
builder.add_node("admin_authorize", admin_authorize)
builder.add_node("admin_denied", admin_denied)
builder.add_node("admin_plan", admin_plan)
builder.add_node("admin_clarify", admin_clarify)
builder.add_node("admin_confirm", admin_confirm)

builder.add_edge(START, "prepare_request")
builder.add_edge("prepare_request", "query_router")
builder.add_conditional_edges("query_router", choose_route)
builder.add_edge("clarify", END)
builder.add_edge("direct", END)
builder.add_conditional_edges("knowledge_retrieve", after_evidence)
builder.add_edge("rewrite_query", "knowledge_retrieve")
builder.add_edge("knowledge_answer", END)
builder.add_edge("insufficient_evidence", END)
builder.add_conditional_edges("admin_authorize", after_admin_authorize)
builder.add_edge("admin_denied", END)
builder.add_conditional_edges("admin_plan", after_admin_plan)
builder.add_edge("admin_clarify", END)
builder.add_edge("admin_confirm", END)

adaptive_rag_graph = builder.compile(checkpointer=MemorySaver())
multi_agentic_graph = adaptive_rag_graph  # backwards-compatible import name
langgraph_app = builder.compile()
