"""Adaptive policy retrieval: dense retrieval, rerank, grade, and rewrite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from qdrant_client.models import FieldCondition, Filter, MatchValue

from customer_support_chat.app.core.logger import logger
from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings
from rag_baseline.clients import embedding_client, qdrant_client
from rag_baseline.corpus import chunk_documents, load_documents
from rag_baseline.reranker import LLMReranker


class EvidenceGrade(BaseModel):
    sufficient: bool
    reason: str


class RequirementSpec(BaseModel):
    id: str
    question: str
    required: bool = True


class QueryAnalysis(BaseModel):
    requirements: list[RequirementSpec]
    constraints: dict[str, str] = Field(default_factory=dict)


class RequirementEvidence(BaseModel):
    requirement_id: str
    status: Literal["supported", "partially_supported", "unsupported", "contradicted"]
    citation_ids: list[str] = Field(default_factory=list)
    explanation: str


class EvidenceCoverage(BaseModel):
    requirements: list[RequirementEvidence]
    metadata_valid: bool = True
    contradictions: list[str] = Field(default_factory=list)


class AnswerVerification(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str


class AdaptiveRAGService:
    """One knowledge service shared by every business domain."""

    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.embedder = embedding_client()
        self.qdrant = qdrant_client()
        self.reranker = LLMReranker(
            Path("customer_support_chat/data/policy_rerank_cache.jsonl"),
            settings.OPENAI_MODEL,
        )
        self.chunk_lookup = {
            (chunk.document_id, chunk.chunk_index): chunk
            for chunk in chunk_documents(load_documents())
        }
        base_model = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL or None,
            extra_body=chat_model_extra_body(),
            temperature=0,
            max_tokens=500,
        )
        self.grader = base_model.with_structured_output(EvidenceGrade)
        self.query_analyzer = base_model.with_structured_output(QueryAnalysis)
        self.coverage_grader = base_model.with_structured_output(EvidenceCoverage)
        self.answer_verifier = base_model.with_structured_output(AnswerVerification)
        self.llm = base_model

    def analyze_requirements(self, query: str, domain: str) -> dict[str, Any]:
        """Split a user question into independently verifiable requirements."""
        try:
            analysis = self.query_analyzer.invoke(
                "把用户问题拆成 1 至 6 个可由政策证据独立验证的最小问题。"
                "不要回答问题，不要增加用户没有询问的事项。每个必要条件 required=true。"
                "constraints 只记录用户明确给出的地区、票种、日期、时间、渠道、对象等限制。\n"
                f"业务领域：{domain}\n用户问题：{query}"
            )
            requirements = [item.model_dump() for item in analysis.requirements if item.question.strip()]
            if requirements:
                for index, item in enumerate(requirements, 1):
                    item["id"] = f"r{index}"
                return {"requirements": requirements[:6], "constraints": analysis.constraints}
        except Exception as exc:
            logger.warning("Requirement analysis failed; using the original question: %s", exc)
        return {
            "requirements": [{"id": "r1", "question": query, "required": True}],
            "constraints": {},
        }

    @staticmethod
    def _domain_matches(category: str, domain: str) -> bool:
        if domain == "general":
            return True
        if domain == "flight":
            return category.startswith(("flight", "baggage"))
        return category.startswith(domain)

    @staticmethod
    def _temporally_valid(payload: dict) -> bool:
        today = date.today()
        try:
            effective = payload.get("effective_date")
            if effective and date.fromisoformat(str(effective)) > today:
                return False
            expiry = payload.get("expiry_date")
            if expiry and date.fromisoformat(str(expiry)) < today:
                return False
        except ValueError:
            return False
        return True

    def _dense(self, query: str, domain: str, limit: int = 30) -> list[dict]:
        vector = self.embedder.embed_query(query)
        points = self.qdrant.query_points(
            collection_name=self.settings.QDRANT_COLLECTION,
            query=vector,
            query_filter=Filter(
                must=[FieldCondition(key="status", match=MatchValue(value="active"))]
            ),
            limit=limit,
            with_payload=True,
        ).points
        results = []
        for point in points:
            if float(point.score) < self.settings.RAG_DENSE_SCORE_THRESHOLD:
                continue
            payload = point.payload or {}
            category = str(payload.get("category", ""))
            if not self._domain_matches(category, domain) or not self._temporally_valid(payload):
                continue
            results.append({
                "document_id": str(payload.get("document_id", point.id)),
                "chunk_index": int(payload.get("chunk_index", 0)),
                "score": float(point.score),
                "title": payload.get("title", ""),
                "category": category,
                "domain": payload.get("domain", domain),
                "document_type": payload.get("document_type", "policy"),
                "version": payload.get("version", ""),
                "status": payload.get("status", "active"),
                "effective_date": payload.get("effective_date", ""),
                "expiry_date": payload.get("expiry_date"),
                "source": payload.get("source") or payload.get("source_path", ""),
                "source_path": payload.get("source_path", ""),
                "section_title": payload.get("section_title", ""),
                "content": payload.get("content", ""),
            })
        return results

    @staticmethod
    def _latest_unique(items: list[dict], limit: int) -> list[dict]:
        ordered = sorted(
            items,
            key=lambda item: (item.get("score", 0.0), item.get("version", "")),
            reverse=True,
        )
        latest_versions: dict[str, str] = {}
        for item in items:
            document_id = item["document_id"]
            version = str(item.get("version", ""))
            latest_versions[document_id] = max(latest_versions.get(document_id, version), version)
        result, seen = [], set()
        for item in ordered:
            document_id = item["document_id"]
            if str(item.get("version", "")) != latest_versions[document_id]:
                continue
            key = (document_id, item["chunk_index"])
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
            if len(result) >= limit:
                break
        return result

    def retrieve(self, query: str, domain: str) -> tuple[str, list[dict]]:
        candidates = self._dense(query, domain)
        candidates = self._latest_unique(candidates, 10)
        if self.settings.RAG_RERANK_ENABLED and candidates:
            try:
                candidates = self.reranker.rerank(query, candidates)
            except Exception as exc:
                logger.warning("Rerank failed; using dense order: %s", exc)
        return "dense+rerank" if self.settings.RAG_RERANK_ENABLED else "dense", candidates[: self.settings.RAG_TOP_K]

    def grade(self, query: str, documents: list[dict]) -> EvidenceGrade:
        if not documents:
            return EvidenceGrade(sufficient=False, reason="未检索到有效文档")
        evidence = "\n\n".join(
            f"[{i}] {doc['title']} / {doc.get('section_title', '')}: {doc.get('content', '')}"
            for i, doc in enumerate(documents, 1)
        )
        try:
            return self.grader.invoke(
                "判断证据是否足以可靠回答问题。证据必须直接覆盖问题中的关键条件；"
                "仅有主题相关但缺少结论时判定为不足。\n\n"
                f"问题：{query}\n\n证据：\n{evidence}"
            )
        except Exception as exc:
            logger.warning("Evidence grader failed: %s", exc)
            return EvidenceGrade(sufficient=False, reason="证据评分器不可用，按安全策略拒绝生成")

    def assess_coverage(
        self,
        query: str,
        requirements: list[dict[str, Any]],
        documents: list[dict],
    ) -> dict[str, Any]:
        """Check each required part of the question against explicit citations."""
        required_ids = {item["id"] for item in requirements if item.get("required", True)}
        if not documents:
            items = [{
                "requirement_id": item["id"],
                "status": "unsupported",
                "citation_ids": [],
                "explanation": "没有检索到可用于验证该条件的有效证据",
            } for item in requirements]
            return self._normalize_coverage(items, required_ids, True, [])

        evidence_rows = []
        valid_citations = set()
        for index, document in enumerate(documents, 1):
            citation_id = f"e{index}"
            valid_citations.add(citation_id)
            evidence_rows.append(
                f"[{citation_id}] {document.get('title', '')} | "
                f"v{document.get('version', '')} | {document.get('section_title', '')} | "
                f"生效 {document.get('effective_date', '')} | 失效 {document.get('expiry_date') or '无'}\n"
                f"{document.get('content', '')}"
            )
        requirement_rows = "\n".join(
            f"- {item['id']}: {item['question']}" for item in requirements
        )
        try:
            assessment = self.coverage_grader.invoke(
                "逐项判断每个最小问题是否被证据直接支持。"
                "主题相关但没有明确结论只能是 partially_supported 或 unsupported。"
                "只有证据能直接推出完整结论时才是 supported。"
                "不同有效证据结论冲突时标记 contradicted。"
                "citation_ids 只能填写实际支持判断的 e 编号；supported 必须至少有一个引用。"
                "不得使用常识补全。\n\n"
                f"原问题：{query}\n待验证条件：\n{requirement_rows}\n\n证据：\n"
                + "\n\n".join(evidence_rows)
            )
            items = []
            by_id = {item.requirement_id: item for item in assessment.requirements}
            for requirement in requirements:
                item = by_id.get(requirement["id"])
                if item is None:
                    items.append({
                        "requirement_id": requirement["id"], "status": "unsupported",
                        "citation_ids": [], "explanation": "评分结果缺少该条件",
                    })
                    continue
                payload = item.model_dump()
                payload["citation_ids"] = [
                    citation for citation in payload["citation_ids"] if citation in valid_citations
                ]
                if payload["status"] == "supported" and not payload["citation_ids"]:
                    payload["status"] = "unsupported"
                    payload["explanation"] = "没有提供有效证据引用"
                items.append(payload)
            return self._normalize_coverage(
                items, required_ids, assessment.metadata_valid, assessment.contradictions
            )
        except Exception as exc:
            logger.warning("Evidence coverage assessment failed: %s", exc)
            items = [{
                "requirement_id": item["id"], "status": "unsupported",
                "citation_ids": [], "explanation": "证据覆盖评分器不可用",
            } for item in requirements]
            return self._normalize_coverage(items, required_ids, False, [])

    @staticmethod
    def _normalize_coverage(
        items: list[dict[str, Any]],
        required_ids: set[str],
        metadata_valid: bool,
        contradictions: list[str],
    ) -> dict[str, Any]:
        statuses = {item["requirement_id"]: item["status"] for item in items}
        supported = sorted(
            requirement_id for requirement_id in required_ids
            if statuses.get(requirement_id) == "supported"
        )
        missing = sorted(required_ids - set(supported))
        has_conflict = bool(contradictions) or any(
            statuses.get(requirement_id) == "contradicted" for requirement_id in required_ids
        )
        sufficient = bool(required_ids) and not missing and metadata_valid and not has_conflict
        return {
            "requirements": items,
            "metadata_valid": metadata_valid,
            "contradictions": contradictions,
            "supported_requirements": supported,
            "missing_requirements": missing,
            "coverage_score": len(supported) / len(required_ids) if required_ids else 0.0,
            "sufficient": sufficient,
        }

    @staticmethod
    def targeted_query(requirements: list[dict[str, Any]], missing_ids: list[str]) -> str:
        missing = set(missing_ids)
        return "；".join(item["question"] for item in requirements if item["id"] in missing)

    def verify_answer(self, query: str, answer: str, documents: list[dict]) -> dict[str, Any]:
        evidence = "\n\n".join(
            f"[{index}] {doc.get('title', '')} / {doc.get('section_title', '')}: "
            f"{doc.get('content', '')}"
            for index, doc in enumerate(documents, 1)
        )
        try:
            result = self.answer_verifier.invoke(
                "核验回答中的每一条事实声明是否能从给定证据直接推出。"
                "说明没有证据的声明；仅仅看起来合理不算有依据。"
                "回答明确说明某项缺少证据，不算无依据声明。\n\n"
                f"问题：{query}\n回答：{answer}\n\n证据：\n{evidence}"
            )
            return result.model_dump()
        except Exception as exc:
            logger.warning("Answer verification failed: %s", exc)
            return {
                "grounded": False,
                "unsupported_claims": [],
                "reason": "答案事实核验器不可用",
            }

    def rewrite(self, query: str, domain: str) -> str:
        response = self.llm.invoke(
            "将下面的客服知识问题改写为更适合检索的单句查询。保留所有数字、编号、日期和限制条件；"
            "不要回答问题，只输出改写后的查询。\n"
            f"业务领域：{domain}\n原问题：{query}"
        )
        return str(response.content).strip() or query


adaptive_rag_service = AdaptiveRAGService()
