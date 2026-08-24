import re
from dataclasses import dataclass

import jieba
from rank_bm25 import BM25Okapi

from .corpus import PolicyChunk, chunk_documents, load_documents


jieba.setLogLevel(jieba.logging.WARN)


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese policy text while preserving codes, code prefixes and short phrases."""
    normalized = text.lower().replace("％", "%")
    words = [token.strip() for token in jieba.cut_for_search(normalized) if token.strip()]
    exact_tokens = re.findall(r"[a-z]+\d+[a-z\d]*|\d+(?:\.\d+)?%?|[a-z]+", normalized)
    code_prefixes = []
    for token in re.findall(r"[a-z]+\d+[a-z\d]*", normalized):
        letter_count = len(re.match(r"[a-z]+", token).group())
        code_prefixes.extend(token[:end] for end in range(letter_count + 1, len(token)))
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", normalized)
    bigrams = [run[index : index + 2] for run in chinese_runs for index in range(len(run) - 1)]
    return words + exact_tokens + code_prefixes + bigrams


@dataclass(frozen=True)
class BM25Result:
    chunk: PolicyChunk
    score: float


class BM25Retriever:
    def __init__(self) -> None:
        self.chunks = chunk_documents(load_documents())
        self.index = BM25Okapi([tokenize(chunk.embedding_text) for chunk in self.chunks])

    def search_chunks(self, query: str, limit: int = 40) -> list[BM25Result]:
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        return [BM25Result(self.chunks[index], float(scores[index])) for index in ranked[:limit]]

    def search_documents(self, query: str, limit: int = 10, chunk_limit: int = 40) -> list[dict]:
        documents = []
        seen = set()
        for result in self.search_chunks(query, chunk_limit):
            chunk = result.chunk
            if chunk.document_id in seen:
                continue
            seen.add(chunk.document_id)
            documents.append(
                {
                    "document_id": chunk.document_id,
                    "score": result.score,
                    "title": chunk.title,
                    "section_title": chunk.section_title,
                    "chunk_index": chunk.chunk_index,
                }
            )
            if len(documents) == limit:
                break
        return documents
