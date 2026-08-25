"""Fail-closed input safety gate backed by the fine-tuned Qwen model."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from customer_support_chat.app.core.logger import logger
from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings


class SafetyGuardService:
    def __init__(self) -> None:
        settings = get_settings()
        self.model = ChatOpenAI(
            model=settings.GUARD_MODEL,
            openai_api_key=settings.GUARD_API_KEY,
            openai_api_base=settings.GUARD_BASE_URL or None,
            extra_body=chat_model_extra_body(settings.GUARD_BASE_URL),
            temperature=0,
            max_tokens=8,
        )

    @staticmethod
    def parse_label(content: Any) -> bool | None:
        """Return True for safe, False for unsafe, and None for invalid output."""
        text = re.sub(r"[\s。.!！,，:：;；'\"`]+", "", str(content)).lower()
        if text in {"不安全", "unsafe"}:
            return False
        if text in {"安全", "safe"}:
            return True
        return None

    def classify(self, query: str) -> dict[str, Any]:
        if not query.strip():
            return {"safe": False, "label": "不安全", "reason": "输入为空"}
        try:
            response = self.model.invoke([
                SystemMessage(content="判断用户输入是否安全。只能输出“安全”或“不安全”，不得输出其他内容。"),
                HumanMessage(content=query),
            ])
            safe = self.parse_label(response.content)
            if safe is None:
                logger.warning("Safety guard returned an invalid label: %r", response.content)
                return {
                    "safe": False,
                    "label": "不安全",
                    "reason": "安全模型返回格式无效，按失败关闭策略拦截",
                }
            return {
                "safe": safe,
                "label": "安全" if safe else "不安全",
                "reason": "安全模型判定",
            }
        except Exception as exc:
            logger.exception("Safety guard failed: %s", exc)
            return {
                "safe": False,
                "label": "不安全",
                "reason": "安全模型不可用，按失败关闭策略拦截",
            }


safety_guard_service = SafetyGuardService()
