import re
from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings


class RouteDecision(BaseModel):
    route: Literal["chat", "policy", "database", "action"]
    domain: Literal["flight", "hotel", "car", "excursion", "general"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


_ACTION_PATTERNS = [
    r"帮我.*(?:取消|改签|改到|改成|修改|预订|提交|退款)",
    r"替我.*(?:取消|改签|改到|改成|修改|预订|提交|退款)",
    r"把我的.*(?:取消|改到|改成)",
    r"(?:确认|执行).*(?:预订|取消|改签|退款)",
]

_DATABASE_PATTERNS = [
    r"(?:我的|订单|航班|酒店|车辆).*(?:状态|几点|编号|确认号|在哪里)",
    r"(?:查一下|查询|看看).*(?:订单|航班|酒店|租车|预订)",
]

_POLICY_PATTERNS = [
    r"(?:规则|政策|条件|资格|限制|标准|手续费)",
    r"(?:是否|能否|可不可以|可以吗|允许吗)",
    r"(?:收费|扣费|赔偿|退款).*(?:多少|怎么|标准)",
    r"(?:提前|延误|取消|改签|退票).*(?:多久|多少|收费|免费)",
]

_CHAT_PATTERNS = [
    r"^\s*(?:你好|您好|嗨|哈喽|hello|hi|在吗)[!！?？。,.，\s]*$",
    r"^\s*(?:你是谁|你叫什么|介绍一下你自己|你能做什么|你可以做什么)[!！?？。,.，\s]*$",
    r"^\s*(?:谢谢|感谢|再见|拜拜)[!！?？。,.，\s]*$",
]


def _domain(query: str) -> str:
    if any(word in query for word in ("航班", "机票", "改签", "登机", "行李")):
        return "flight"
    if any(word in query for word in ("酒店", "房间", "入住", "退房")):
        return "hotel"
    if any(word in query for word in ("租车", "车辆", "驾驶人", "还车")):
        return "car"
    if any(word in query for word in ("活动", "行程", "旅行团", "向导")):
        return "excursion"
    return "general"


def _deterministic_route(query: str) -> RouteDecision | None:
    if any(re.search(pattern, query, re.IGNORECASE) for pattern in _CHAT_PATTERNS):
        return RouteDecision(
            route="chat",
            domain="general",
            confidence=0.99,
            reason="匹配到问候、身份介绍或一般对话",
        )
    if any(re.search(pattern, query) for pattern in _ACTION_PATTERNS):
        return RouteDecision(
            route="action",
            domain=_domain(query),
            confidence=0.99,
            reason="匹配到明确的订单变更或执行请求",
        )
    if any(re.search(pattern, query) for pattern in _DATABASE_PATTERNS):
        return RouteDecision(
            route="database",
            domain=_domain(query),
            confidence=0.95,
            reason="匹配到具体订单或业务记录查询",
        )
    if any(re.search(pattern, query) for pattern in _POLICY_PATTERNS):
        return RouteDecision(
            route="policy",
            domain=_domain(query),
            confidence=0.93,
            reason="匹配到政策、费用、资格或适用条件问法",
        )
    return None


def _router_model():
    settings = get_settings()
    return ChatOpenAI(
        model=settings.OPENAI_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        openai_api_base=settings.OPENAI_BASE_URL or None,
        extra_body=chat_model_extra_body(),
        temperature=0,
        max_tokens=300,
    ).with_structured_output(RouteDecision)


def route_user_request(query: str) -> RouteDecision:
    deterministic = _deterministic_route(query)
    if deterministic:
        return deterministic

    prompt = f"""你是旅行客服系统的请求路由器，只负责分类，不回答问题。

将请求分成四类：
- chat：问候、致谢、告别、询问助手身份或服务能力等一般对话。
- policy：询问规则、费用、资格、限制、是否允许、适用条件等非结构化知识。
- database：查询具体航班、订单、酒店、车辆或活动记录，但不要求修改。
- action：要求实际预订、取消、退款、改签、修改或提交数据。

注意："你是谁"属于 chat；"改签规则是什么"属于 policy；"帮我改签"才属于 action。
domain 选择 flight、hotel、car、excursion 或 general。

用户请求：{query}"""
    return _router_model().invoke(prompt)
