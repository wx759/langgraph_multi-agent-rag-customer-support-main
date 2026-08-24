"""FastAPI web client for customer chat and authenticated knowledge governance."""

import hmac
import os
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from customer_support_chat.app.core.settings import get_settings
from customer_support_chat.app.services.chat_service import (
    process_user_decision,
    process_user_message,
)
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
    display_name: str
    role: str = "customer"
    admin_token: str = ""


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


def require_admin(request: Request, session_data: dict) -> None:
    require_login(session_data)
    if session_data["profile"].get("role") != "admin":
        raise HTTPException(status_code=403, detail="当前会话不是管理员")
    configured = get_settings().KNOWLEDGE_ADMIN_TOKEN
    supplied = request.headers.get("X-Admin-Token", "")
    if not configured:
        raise HTTPException(status_code=503, detail="KNOWLEDGE_ADMIN_TOKEN 尚未配置")
    if not hmac.compare_digest(configured, supplied):
        raise HTTPException(status_code=403, detail="管理员令牌无效")


@app.get("/login", response_class=HTMLResponse)
async def get_login_page(request: Request, session_data: dict = Depends(get_session_data)):
    if session_data["profile"].get("authenticated"):
        return RedirectResponse(url="/", status_code=303)
    response = templates.TemplateResponse(request, "login.html")
    _set_session_cookie(response, session_data["session_id"])
    return response


@app.post("/auth/login")
async def login(payload: LoginRequest, session_data: dict = Depends(get_session_data)):
    display_name = payload.display_name.strip()
    role = payload.role.strip().lower()
    if not display_name or len(display_name) > 40:
        raise HTTPException(status_code=422, detail="请输入 1 至 40 个字符的名称")
    if role not in {"customer", "admin"}:
        raise HTTPException(status_code=422, detail="不支持的登录角色")
    if role == "admin":
        configured = get_settings().KNOWLEDGE_ADMIN_TOKEN
        if not configured:
            raise HTTPException(status_code=503, detail="KNOWLEDGE_ADMIN_TOKEN 尚未配置")
        if not hmac.compare_digest(configured, payload.admin_token):
            raise HTTPException(status_code=403, detail="管理员令牌无效")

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
    response = templates.TemplateResponse(request, "chat.html", {
        "session_id": session_data["session_id"],
        "profile": session_data["profile"],
        "chat_history": session_data["user_data"].get("chat_history", []),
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
    require_admin(request, session_data)
    admin_session = {**session_data, "config": {**session_data["config"], "role": "admin"}}
    ai_response = await process_user_message(admin_session, chat_message.message)
    update_user_chat_history(session_data["session_id"], chat_message.message, ai_response)
    response = JSONResponse(content={"response": ai_response})
    response.set_cookie(key="session_id", value=session_data["session_id"], httponly=True, samesite="strict")
    return response


@app.get("/pending-action")
async def pending_action(session_data: dict = Depends(get_session_data)):
    require_login(session_data)
    if session_data["profile"].get("role") != "admin":
        return JSONResponse(content={"pending_action": None})
    return JSONResponse(content={"pending_action": get_pending_action(session_data["session_id"])})


@app.post("/approve-action")
async def approve_action(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(request, session_data)
    ai_response = await process_user_decision(session_data, "approve")
    update_user_chat_history(session_data["session_id"], "[Admin approved knowledge change]", ai_response)
    return JSONResponse(content={"response": ai_response})


@app.post("/reject-action")
async def reject_action(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(request, session_data)
    ai_response = await process_user_decision(session_data, "reject")
    update_user_chat_history(session_data["session_id"], "[Admin rejected knowledge change]", ai_response)
    return JSONResponse(content={"response": ai_response})


@app.post("/modify-action")
async def modify_action(
    request: Request,
    modification: ModificationRequest,
    session_data: dict = Depends(get_session_data),
):
    require_admin(request, session_data)
    ai_response = await process_user_decision(
        session_data, "modify", parameters=modification.parameters
    )
    update_user_chat_history(session_data["session_id"], "[Admin modified knowledge change]", ai_response)
    return JSONResponse(content={"response": ai_response})


@app.get("/operation-log")
async def operation_log(session_data: dict = Depends(get_session_data)):
    require_login(session_data)
    return JSONResponse(content={
        "operation_log": get_operation_log(session_data["session_id"], limit=20)
    })
