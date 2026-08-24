"""FastAPI web client for customer chat and authenticated knowledge governance."""

import hmac
import os
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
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


def get_session_data(request: Request) -> dict:
    session_id = request.cookies.get("session_id") or str(uuid.uuid4())
    user_data = get_user_session(session_id)
    config = dict(user_data.get("config") or {})
    config.update({"thread_id": session_id, "role": "customer"})
    return {"session_id": session_id, "config": config, "user_data": user_data}


def require_admin(request: Request) -> None:
    configured = get_settings().KNOWLEDGE_ADMIN_TOKEN
    supplied = request.headers.get("X-Admin-Token", "")
    if not configured:
        raise HTTPException(status_code=503, detail="KNOWLEDGE_ADMIN_TOKEN 尚未配置")
    if not hmac.compare_digest(configured, supplied):
        raise HTTPException(status_code=403, detail="管理员令牌无效")


@app.get("/", response_class=HTMLResponse)
async def get_chat_page(request: Request, session_data: dict = Depends(get_session_data)):
    response = templates.TemplateResponse("chat.html", {
        "request": request,
        "session_id": session_data["session_id"],
        "chat_history": session_data["user_data"].get("chat_history", []),
    })
    response.set_cookie(key="session_id", value=session_data["session_id"], httponly=True, samesite="strict")
    return response


@app.post("/chat")
async def chat(chat_message: ChatMessage, session_data: dict = Depends(get_session_data)):
    ai_response = await process_user_message(session_data, chat_message.message)
    update_user_chat_history(session_data["session_id"], chat_message.message, ai_response)
    response = JSONResponse(content={"response": ai_response})
    response.set_cookie(key="session_id", value=session_data["session_id"], httponly=True, samesite="strict")
    return response


@app.post("/admin/chat")
async def admin_chat(
    request: Request,
    chat_message: ChatMessage,
    session_data: dict = Depends(get_session_data),
):
    require_admin(request)
    admin_session = {**session_data, "config": {**session_data["config"], "role": "admin"}}
    ai_response = await process_user_message(admin_session, chat_message.message)
    update_user_chat_history(session_data["session_id"], chat_message.message, ai_response)
    response = JSONResponse(content={"response": ai_response})
    response.set_cookie(key="session_id", value=session_data["session_id"], httponly=True, samesite="strict")
    return response


@app.get("/pending-action")
async def pending_action(session_data: dict = Depends(get_session_data)):
    return JSONResponse(content={"pending_action": get_pending_action(session_data["session_id"])})


@app.post("/approve-action")
async def approve_action(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(request)
    ai_response = await process_user_decision(session_data, "approve")
    update_user_chat_history(session_data["session_id"], "[Admin approved knowledge change]", ai_response)
    return JSONResponse(content={"response": ai_response})


@app.post("/reject-action")
async def reject_action(request: Request, session_data: dict = Depends(get_session_data)):
    require_admin(request)
    ai_response = await process_user_decision(session_data, "reject")
    update_user_chat_history(session_data["session_id"], "[Admin rejected knowledge change]", ai_response)
    return JSONResponse(content={"response": ai_response})


@app.post("/modify-action")
async def modify_action(
    request: Request,
    modification: ModificationRequest,
    session_data: dict = Depends(get_session_data),
):
    require_admin(request)
    ai_response = await process_user_decision(
        session_data, "modify", parameters=modification.parameters
    )
    update_user_chat_history(session_data["session_id"], "[Admin modified knowledge change]", ai_response)
    return JSONResponse(content={"response": ai_response})


@app.get("/operation-log")
async def operation_log(session_data: dict = Depends(get_session_data)):
    return JSONResponse(content={
        "operation_log": get_operation_log(session_data["session_id"], limit=20)
    })
