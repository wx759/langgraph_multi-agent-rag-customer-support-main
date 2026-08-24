from pathlib import Path

from customer_support_chat.app.core.settings import get_settings
from rag_baseline.clients import embedding_client, qdrant_client
from rag_baseline.config import COLLECTION_NAME, RETRIEVAL_CANDIDATE_CHUNKS
from rag_baseline.reranker import LLMReranker


class PolicyRAGService:
    def __init__(self) -> None:
        settings = get_settings()
        self.embedder = embedding_client()
        self.qdrant = qdrant_client()
        self.reranker = LLMReranker(
            Path("customer_support_chat/data/policy_rerank_cache.jsonl"),
            settings.OPENAI_MODEL,
        )

    def retrieve(
        self,
        query: str,
        candidate_documents: int = 10,
        final_documents: int = 2,
    ) -> list[dict]:
        vector = self.embedder.embed_query(query)
        points = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=RETRIEVAL_CANDIDATE_CHUNKS,
            with_payload=True,
        ).points

        documents = []
        seen = set()
        for point in points:
            payload = point.payload
            document_id = payload["document_id"]
            if document_id in seen:
                continue
            seen.add(document_id)
            documents.append(
                {
                    "document_id": document_id,
                    "score": point.score,
                    "title": payload.get("title"),
                    "version": payload.get("version"),
                    "section_title": payload.get("section_title"),
                    "chunk_index": payload.get("chunk_index"),
                    "content": payload.get("content", ""),
                    "source_path": payload.get("source_path"),
                }
            )
            if len(documents) == candidate_documents:
                break

        if not documents:
            return []
        try:
            return self.reranker.rerank(query, documents)[:final_documents]
        except Exception:
            return documents[:final_documents]


policy_rag_service = PolicyRAGService()
