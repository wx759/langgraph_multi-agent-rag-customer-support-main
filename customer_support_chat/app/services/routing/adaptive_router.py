import re
from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings


class RouteDecision(BaseModel):
    route: Literal["direct", "knowledge", "admin"]
    domain: Literal["flight", "hotel", "car", "excursion", "general"]
    intent: str
    complexity: Literal["simple", "complex"] = "simple"
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


_ADMIN_PATTERNS = [
    r"(?:发布|上线|更新|替换|下线|归档|删除).*(?:政策|文档|知识库)",
    r"(?:政策|文档|知识库).*(?:发布|上线|更新|替换|下线|归档|删除)",
]

_UNSUPPORTED_BUSINESS_PATTERNS = [
    r"帮我.*(?:取消|改签|改到|改成|修改|预订|提交|退款)",
    r"替我.*(?:取消|改签|改到|改成|修改|预订|提交|退款)",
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
            route="direct",
            domain="general",
            intent="general_conversation",
            confidence=0.99,
            reason="匹配到问候、身份介绍或一般对话",
        )
    if any(re.search(pattern, query) for pattern in _ADMIN_PATTERNS):
        return RouteDecision(
            route="admin",
            domain=_domain(query),
            intent="knowledge_change",
            confidence=0.99,
            reason="匹配到知识库发布、更新、归档或删除请求",
        )
    if any(re.search(pattern, query) for pattern in _UNSUPPORTED_BUSINESS_PATTERNS):
        return RouteDecision(
            route="direct",
            domain=_domain(query),
            intent="unsupported_live_business_operation",
            confidence=0.95,
            reason="当前系统不连接订单或预订数据库",
        )
    if any(re.search(pattern, query) for pattern in _POLICY_PATTERNS):
        return RouteDecision(
            route="knowledge",
            domain=_domain(query),
            intent="policy_question",
            complexity=(
                "complex"
                if len(query) >= 35 or len(re.findall(r"(?:并且|同时|以及|如果|但是|分别|和)", query)) >= 2
                else "simple"
            ),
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

将请求分成三类：
- direct：问候、致谢、告别、身份或能力等无需外部数据的一般对话。
- knowledge：规则、费用、资格、限制、适用条件等非结构化知识。
- admin：管理员要求发布、更新、归档或删除知识库政策文档。

intent 用简短英文描述。订单查询、预订、取消、退款和改签属于 direct，系统只说明不支持实时业务操作。
complexity 判断知识问题是否包含多个条件、编号、数字或需要综合多份政策。
注意："你是谁"属于 direct；"改签规则是什么"属于 knowledge；"帮我改签"属于 direct；"
发布 flight_change_policy.md"属于 admin。admin 只表示操作意图，后续仍必须检查管理员身份。
domain 选择 flight、hotel、car、excursion 或 general。

用户请求：{query}"""
    return _router_model().invoke(prompt)
