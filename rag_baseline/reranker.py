import hashlib
import json
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings

from .corpus import chunk_documents, load_documents


class RerankResponse(BaseModel):
    ranked_candidate_ids: list[str] = Field(
        description="All candidate IDs ordered from most to least relevant"
    )


class LLMReranker:
    def __init__(self, cache_file: Path, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.OPENAI_MODEL
        self.llm = ChatOpenAI(
            model=self.model_name,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL or None,
            extra_body=chat_model_extra_body(),
            temperature=0,
            max_tokens=500,
        ).with_structured_output(RerankResponse)
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self.cache_hits = 0
        self.model_calls = 0
        self.chunk_lookup = {
            (chunk.document_id, chunk.chunk_index): chunk
            for chunk in chunk_documents(load_documents())
        }

    def _load_cache(self) -> dict[str, list[str]]:
        if not self.cache_file.exists():
            return {}
        cache = {}
        for line in self.cache_file.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            cache[item["key"]] = item["ranked_document_ids"]
        return cache

    def _key(self, question: str, documents: list[dict]) -> str:
        payload = {
            "model": self.model_name,
            "question": question,
            "candidates": [
                [item["document_id"], item.get("version"), item.get("chunk_index")]
                for item in documents
            ],
            "prompt_version": 2,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def rerank(self, question: str, documents: list[dict]) -> list[dict]:
        key = self._key(question, documents)
        if key in self.cache:
            self.cache_hits += 1
            return self._ordered_documents(documents, self.cache[key])

        labels = {f"c{index}": item for index, item in enumerate(documents, 1)}
        candidates = []
        for label, item in labels.items():
            chunk = self.chunk_lookup.get((item["document_id"], item.get("chunk_index")))
            content = chunk.content if chunk else ""
            candidates.append(
                f"[{label}] 标题：{item.get('title', '')}\n"
                f"章节：{item.get('section_title', '')}\n正文：{content}"
            )

        prompt = (
            "你是旅行客服知识库的检索重排器。根据用户问题，对全部候选政策按相关性排序。\n"
            "优先判断政策的适用范围、时间版本、渠道、地区、票种和例外条件；不要仅按关键词重合排序。\n"
            "如果问题需要多个政策共同回答，应把所有必要政策排在前面。\n"
            "必须且只能返回给定的全部候选ID，每个ID恰好一次。\n\n"
            f"用户问题：{question}\n\n候选政策：\n" + "\n\n".join(candidates)
        )
        response = self.llm.invoke(prompt)
        self.model_calls += 1
        valid_labels = set(labels)
        ranked_labels = []
        for label in response.ranked_candidate_ids:
            if label in valid_labels and label not in ranked_labels:
                ranked_labels.append(label)
        ranked_labels.extend(label for label in labels if label not in ranked_labels)
        ranked_ids = [self._candidate_id(labels[label]) for label in ranked_labels]

        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_file.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"key": key, "ranked_document_ids": ranked_ids}, ensure_ascii=False
                )
                + "\n"
            )
        self.cache[key] = ranked_ids
        return self._ordered_documents(documents, ranked_ids)

    @staticmethod
    def _candidate_id(item: dict) -> str:
        return json.dumps(
            [item["document_id"], item.get("version", ""), item.get("chunk_index")],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @classmethod
    def _ordered_documents(cls, documents: list[dict], ranked_ids: list[str]) -> list[dict]:
        by_id = {cls._candidate_id(item): item for item in documents}
        ordered_ids = [candidate_id for candidate_id in ranked_ids if candidate_id in by_id]
        ordered_ids.extend(candidate_id for candidate_id in by_id if candidate_id not in ordered_ids)
        return [
            {
                **by_id[candidate_id],
                "score": by_id[candidate_id]["score"],
                "rerank_score": 1.0 / rank,
            }
            for rank, candidate_id in enumerate(ordered_ids, 1)
        ]
