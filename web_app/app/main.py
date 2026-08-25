"""FastAPI web client for customer chat and authenticated knowledge governance."""

import hmac
import os
import re
import uuid
from datetime import date

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from customer_support_chat.app.core.settings import get_settings
from customer_support_chat.app.services.chat_service import (
    process_user_decision,
    process_user_message,
)
from customer_support_chat.app.services.knowledge_admin import knowledge_admin_service
from .core.user_data_manager import (
    get_operation_log,
    get_pending_action,
    get_user_session,
    save_user_data,
    update_user_chat_history,
)


app = FastAPI(title="Adaptive RAG Customer Support")
static_directory = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(static_directory):
    app.mount("/static", StaticFiles(directory=static_directory), name="static")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))


class ChatMessage(BaseModel):
    message: str


class ModificationRequest(BaseModel):
    parameters: dict


class LoginRequest(BaseModel):
    display_name: str = ""
    role: str = "customer"
    admin_token: str = ""


class PolicyDraftRequest(BaseModel):
    document_id: str = Field(min_length=3, max_length=80)
    title: str = Field(min_length=2, max_length=120)
    category: str = Field(min_length=2, max_length=60)
    version: str = Field(min_length=1, max_length=30)
    effective_date: date
    expiry_date: date | None = None
    source: str = Field(default="internal-policy-center", min_length=2, max_length=100)
    body: str = Field(min_length=10, max_length=100_000)


class PolicyActionRequest(BaseModel):
    action: str
    document_id: str = Field(min_length=3, max_length=80)
    version: str | None = Field(default=None, max_length=30)


def _question_history(history: list[dict], is_admin: bool) -> list[dict]:
    """Keep governance commands out of the question-and-answer transcript."""
    if not is_admin:
        return history
    governance_markers = (
        "知识库变更", "待审批操作", "需要管理员确认", "生成知识库变更计划",
    )
    return [
        item for item in history
        if not any(marker in str(item.get("ai_response", "")) for marker in governance_markers)
        and not str(item.get("user_message", "")).startswith("[Admin ")
    ]


def _session_id_from_request(request: Request) -> str:
    raw_session_id = request.cookies.get("session_id", "")
    try:
        return str(uuid.UUID(raw_session_id))
    except (ValueError, AttributeError):
        return str(uuid.uuid4())


def get_session_data(request: Request) -> dict:
    session_id = _session_id_from_request(request)
    user_data = get_user_session(session_id)
    profile = dict(user_data.get("profile") or {})
    config = dict(user_data.get("config") or {})
    config.update({"thread_id": session_id, "role": profile.get("role", "customer")})
    return {
        "session_id": session_id,
        "config": config,
        "profile": profile,
        "user_data": user_data,
    }


def _set_session_cookie(response: JSONResponse | RedirectResponse, session_id: str) -> None:
    response.set_cookie(
        key="session_id",
        value=session_id,
        httponly=True,
        samesite="strict",
        max_age=60 * 60 * 12,
    )


def require_login(session_data: dict) -> None:
    if not session_data["profile"].get("authenticated"):
        raise HTTPException(status_code=401, detail="请先登录")


def require_admin(session_data: dict) -> None:
    require_login(session_data)
    if session_data["profile"].get("role") != "admin":
        raise HTTPException(status_code=403, detail="当前会话不是管理员")


@app.get("/login", response_class=HTMLResponse)
async def get_login_page(request: Request, session_data: dict = Depends(get_session_data)):
    if session_data["profile"].get("authenticated"):
        return RedirectResponse(url="/", status_code=303)
    response = templates.TemplateResponse(request, "login.html")
    _set_session_cookie(response, session_data["session_id"])
    return response


@app.post("/auth/login")
async def login(payload: LoginRequest, session_data: dict = Depends(get_session_data)):
    role = payload.role.strip().lower()
    if role not in {"customer", "admin"}:
        raise HTTPException(status_code=422, detail="不支持的登录角色")
    if role == "admin":
        configured = get_settings().KNOWLEDGE_ADMIN_TOKEN
        if not configured:
            raise HTTPException(status_code=503, detail="KNOWLEDGE_ADMIN_TOKEN 尚未配置")
        if not hmac.compare_digest(
            configured.encode("utf-8"), payload.admin_token.encode("utf-8")
        ):
            raise HTTPException(status_code=403, detail="管理员令牌无效")

    display_name = "知识管理员" if role == "admin" else "访客"

    user_data = session_data["user_data"]
    user_data["profile"] = {
        "display_name": display_name,
        "role": role,
        "authenticated": True,
    }
    save_user_data(session_data["session_id"], user_data)
    response = JSONResponse(content={"ok": True, "role": role})
    _set_session_cookie(response, session_data["session_id"])
    return response


@app.post("/auth/logout")
async def logout(session_data: dict = Depends(get_session_data)):
    user_data = session_data["user_data"]
    user_data.pop("profile", None)
    user_data["pending_action"] = None
    save_user_data(session_data["session_id"], user_data)
    response = JSONResponse(content={"ok": True})
    response.delete_cookie("session_id")
    return response


@app.get("/", response_class=HTMLResponse)
async def get_chat_page(request: Request, session_data: dict = Depends(get_session_data)):
    if not session_data["profile"].get("authenticated"):
        return RedirectResponse(url="/login", status_code=303)
    profile = session_data["profile"]
    response = templates.TemplateResponse(request, "chat.html", {
        "session_id": session_data["session_id"],
        "profile": profile,
        "chat_history": _question_history(
            session_data["user_data"].get("chat_history", []),
            profile.get("role") == "admin",
        ),
    })
    _set_session_cookie(response, session_data["session_id"])
    return response


@app.post("/chat")
async def chat(chat_message: ChatMessage, session_data: dict = Depends(get_session_data)):
    require_login(session_data)
    ai_response = await process_user_message(session_data, chat_message.message)
    update_user_chat_history(session_data["session_id"], chat_message.message, ai_response)
    response = JSONResponse(content={"response": ai_response})
    _set_session_cookie(response, session_data["session_id"])
    return response


@app.post("/admin/chat")
async def admin_chat(
    request: Request,
    chat_message: ChatMessage,
    session_data: dict = Depends(get_session_data),
):
    require_admin(session_data)
    admin_session = {**session_data, "config": {**session_data["config"], "role": "admin"}}
    ai_response = await process_user_message(admin_session, chat_message.message)
    response = JSONResponse(content={"response": ai_response})
    response.set_cookie(key="session_id", value=session_data["session_id"], httponly=True, samesite="strict")
    return response


@app.get("/admin/policies")
async def list_policies(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(session_data)
    return JSONResponse(content={"policies": knowledge_admin_service.list_local_policies()})


@app.post("/admin/policies/preview")
async def preview_policy_publish(
    request: Request,
    policy: PolicyDraftRequest,
    session_data: dict = Depends(get_session_data),
):
    require_admin(session_data)
    if policy.expiry_date and policy.expiry_date < policy.effective_date:
        raise HTTPException(status_code=422, detail="失效日期不能早于生效日期")
    try:
        source = knowledge_admin_service.save_policy_document(
            policy.model_dump(mode="json")
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    admin_session = {**session_data, "config": {**session_data["config"], "role": "admin"}}
    command = f"发布知识库文档 {source.name}"
    ai_response = await process_user_message(admin_session, command)
    return JSONResponse(content={
        "response": ai_response,
        "filename": source.name,
        "pending_action": get_pending_action(session_data["session_id"]),
    })


@app.post("/admin/policies/action-preview")
async def preview_policy_action(
    payload: PolicyActionRequest,
    session_data: dict = Depends(get_session_data),
):
    """Create an archive/delete approval without adding a chat message."""
    require_admin(session_data)
    action = payload.action.strip().lower()
    if action not in {"archive", "delete"}:
        raise HTTPException(status_code=422, detail="仅支持下线或永久删除")
    document_id = payload.document_id.strip()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,79}", document_id):
        raise HTTPException(status_code=422, detail="文档 ID 格式不正确")
    version = (payload.version or "").strip()
    verb = "下线" if action == "archive" else "删除"
    command = f"{verb}知识库文档 {document_id}"
    if version:
        command += f" 的 {version} 版本"
    admin_session = {**session_data, "config": {**session_data["config"], "role": "admin"}}
    ai_response = await process_user_message(admin_session, command)
    pending = get_pending_action(session_data["session_id"])
    if not pending:
        raise HTTPException(status_code=422, detail=ai_response)
    return JSONResponse(content={"response": ai_response, "pending_action": pending})


@app.get("/pending-action")
async def pending_action(session_data: dict = Depends(get_session_data)):
    require_login(session_data)
    if session_data["profile"].get("role") != "admin":
        return JSONResponse(content={"pending_action": None})
    return JSONResponse(content={"pending_action": get_pending_action(session_data["session_id"])})


@app.post("/approve-action")
async def approve_action(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(session_data)
    ai_response = await process_user_decision(session_data, "approve")
    return JSONResponse(content={"response": ai_response})


@app.post("/reject-action")
async def reject_action(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(session_data)
    ai_response = await process_user_decision(session_data, "reject")
    return JSONResponse(content={"response": ai_response})


@app.post("/modify-action")
async def modify_action(
    request: Request,
    modification: ModificationRequest,
    session_data: dict = Depends(get_session_data),
):
    require_admin(session_data)
    ai_response = await process_user_decision(
        session_data, "modify", parameters=modification.parameters
    )
    return JSONResponse(content={"response": ai_response})


@app.get("/operation-log")
async def operation_log(session_data: dict = Depends(get_session_data)):
    require_login(session_data)
    return JSONResponse(content={
        "operation_log": get_operation_log(session_data["session_id"], limit=20)
    })
