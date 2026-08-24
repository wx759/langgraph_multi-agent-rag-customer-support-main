import argparse
from pathlib import Path

from customer_support_chat.app.core.settings import get_settings

from .bm25 import BM25Retriever
from .clients import embedding_client, qdrant_client
from .config import COLLECTION_NAME, DEFAULT_REPORT_DIR, EVALUATION_FILE, MAX_DOCUMENTS, RETRIEVAL_CANDIDATE_CHUNKS
from .evaluation import evaluate_retriever, load_examples, markdown_report, save_results


def rrf_documents(
    dense_points,
    bm25_results,
    limit: int,
    rrf_k: int = 60,
    dense_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict]:
    scores: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], dict] = {}

    for rank, point in enumerate(dense_points, 1):
        payload = point.payload
        key = (payload["document_id"], payload["chunk_index"])
        scores[key] = scores.get(key, 0.0) + dense_weight / (rrf_k + rank)
        chunks[key] = payload

    for rank, result in enumerate(bm25_results, 1):
        chunk = result.chunk
        key = (chunk.document_id, chunk.chunk_index)
        scores[key] = scores.get(key, 0.0) + bm25_weight / (rrf_k + rank)
        chunks[key] = {
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "title": chunk.title,
            "section_title": chunk.section_title,
        }

    documents = []
    seen = set()
    for key in sorted(scores, key=scores.get, reverse=True):
        payload = chunks[key]
        document_id = payload["document_id"]
        if document_id in seen:
            continue
        seen.add(document_id)
        documents.append(
            {
                "document_id": document_id,
                "score": scores[key],
                "title": payload.get("title"),
                "section_title": payload.get("section_title"),
                "chunk_index": payload.get("chunk_index"),
            }
        )
        if len(documents) == limit:
            break
    return documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--evaluation-file", type=Path, default=EVALUATION_FILE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--report-name", default="hybrid_rrf")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-weight", type=float, default=0.7)
    parser.add_argument("--bm25-weight", type=float, default=0.3)
    args = parser.parse_args()
    if args.dense_weight < 0 or args.bm25_weight < 0:
        parser.error("retrieval weights must be non-negative")
    if args.dense_weight + args.bm25_weight == 0:
        parser.error("at least one retrieval weight must be positive")

    settings = get_settings()
    examples = load_examples(args.evaluation_file)
    bm25 = BM25Retriever()
    qdrant = qdrant_client()
    vectors = embedding_client().embed_documents([item["question"] for item in examples])
    vector_by_id = {item["id"]: vector for item, vector in zip(examples, vectors)}

    def retrieve(example: dict) -> list[dict]:
        dense = qdrant.query_points(
            collection_name=args.collection,
            query=vector_by_id[example["id"]],
            limit=RETRIEVAL_CANDIDATE_CHUNKS,
            with_payload=True,
        ).points
        sparse = bm25.search_chunks(example["question"], RETRIEVAL_CANDIDATE_CHUNKS)
        return rrf_documents(
            dense,
            sparse,
            MAX_DOCUMENTS,
            args.rrf_k,
            args.dense_weight,
            args.bm25_weight,
        )

    report, predictions = evaluate_retriever(
        examples,
        retrieve,
        args.report_name,
        args.evaluation_file,
        {
            "method": "Dense+BM25+WeightedRRF",
            "collection": args.collection,
            "embedding_model": settings.EMBEDDING_MODEL,
            "tokenizer": "jieba_search+exact_tokens+character_bigrams",
            "rrf_k": args.rrf_k,
            "dense_weight": args.dense_weight,
            "bm25_weight": args.bm25_weight,
            "candidate_chunks_per_channel": RETRIEVAL_CANDIDATE_CHUNKS,
            "max_documents": MAX_DOCUMENTS,
        },
    )
    save_results(report, predictions, args.report_dir, args.report_name)
    print(markdown_report(report))


if __name__ == "__main__":
    main()
