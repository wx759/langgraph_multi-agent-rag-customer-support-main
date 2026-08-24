"""Adaptive policy retrieval: dense or hybrid, rerank, grade, and rewrite."""

from __future__ import annotations

from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from qdrant_client.models import FieldCondition, Filter, MatchValue

from customer_support_chat.app.core.logger import logger
from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings
from rag_baseline.bm25 import BM25Retriever
from rag_baseline.clients import embedding_client, qdrant_client
from rag_baseline.corpus import chunk_documents, load_documents
from rag_baseline.reranker import LLMReranker


class EvidenceGrade(BaseModel):
    sufficient: bool
    reason: str


class AdaptiveRAGService:
    """One knowledge service shared by every business domain."""

    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.embedder = embedding_client()
        self.qdrant = qdrant_client()
        self.bm25 = BM25Retriever()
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
        self.llm = base_model

    @staticmethod
    def _domain_matches(category: str, domain: str) -> bool:
        return domain == "general" or category.startswith(domain)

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
            payload = point.payload or {}
            category = str(payload.get("category", ""))
            if not self._domain_matches(category, domain):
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

    def _sparse(self, query: str, domain: str, limit: int = 30) -> list[dict]:
        results = []
        for item in self.bm25.search_chunks(query, limit=limit):
            chunk = item.chunk
            if chunk.status != "active" or not self._domain_matches(chunk.category, domain):
                continue
            results.append({
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "score": item.score,
                "title": chunk.title,
                "category": chunk.category,
                "domain": domain,
                "document_type": chunk.document_type,
                "version": chunk.version,
                "status": chunk.status,
                "effective_date": chunk.effective_date,
                "expiry_date": chunk.expiry_date,
                "source": chunk.source,
                "source_path": chunk.source_path,
                "section_title": chunk.section_title,
                "content": chunk.content,
            })
        return results

    def _rrf(self, dense: list[dict], sparse: list[dict]) -> list[dict]:
        fused: dict[tuple[str, int], dict] = {}
        for weight, items in (
            (self.settings.RAG_DENSE_WEIGHT, dense),
            (self.settings.RAG_BM25_WEIGHT, sparse),
        ):
            for rank, item in enumerate(items, 1):
                key = (item["document_id"], item["chunk_index"])
                current = fused.setdefault(key, {**item, "score": 0.0})
                current["score"] += weight / (60 + rank)
        return sorted(fused.values(), key=lambda item: item["score"], reverse=True)

    @staticmethod
    def _latest_unique(items: list[dict], limit: int) -> list[dict]:
        ordered = sorted(
            items,
            key=lambda item: (item.get("score", 0.0), item.get("version", "")),
            reverse=True,
        )
        result, seen = [], set()
        for item in ordered:
            if item["document_id"] in seen:
                continue
            seen.add(item["document_id"])
            result.append(item)
            if len(result) >= limit:
                break
        return result

    def retrieve(self, query: str, domain: str, complexity: str) -> tuple[str, list[dict]]:
        dense = self._dense(query, domain)
        strategy = "dense" if complexity == "simple" else "hybrid"
        candidates = dense if strategy == "dense" else self._rrf(dense, self._sparse(query, domain))
        candidates = self._latest_unique(candidates, 10)
        if strategy == "hybrid" and self.settings.RAG_RERANK_ENABLED and candidates:
            try:
                candidates = self.reranker.rerank(query, candidates)
            except Exception as exc:
                logger.warning("Rerank failed; using fused order: %s", exc)
        return strategy, candidates[: self.settings.RAG_TOP_K]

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

    def rewrite(self, query: str, domain: str) -> str:
        response = self.llm.invoke(
            "将下面的客服知识问题改写为更适合检索的单句查询。保留所有数字、编号、日期和限制条件；"
            "不要回答问题，只输出改写后的查询。\n"
            f"业务领域：{domain}\n原问题：{query}"
        )
        return str(response.content).strip() or query


adaptive_rag_service = AdaptiveRAGService()
