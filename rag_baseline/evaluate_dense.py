import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from customer_support_chat.app.core.settings import get_settings

from .clients import embedding_client, qdrant_client
from .config import (
    COLLECTION_NAME,
    DEFAULT_REPORT_DIR,
    EVALUATION_FILE,
    MAX_DOCUMENTS,
    RETRIEVAL_CANDIDATE_CHUNKS,
)
from .metrics import K_VALUES, ndcg_at_k, reciprocal_rank, recall_at_k, summarize


def load_examples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def deduplicate_documents(points, limit: int) -> list[dict]:
    documents = []
    seen = set()
    for point in points:
        document_id = point.payload["document_id"]
        if document_id in seen:
            continue
        seen.add(document_id)
        documents.append(
            {
                "document_id": document_id,
                "score": point.score,
                "title": point.payload.get("title"),
                "section_title": point.payload.get("section_title"),
                "chunk_index": point.payload.get("chunk_index"),
            }
        )
        if len(documents) == limit:
            break
    return documents


def markdown_report(report: dict) -> str:
    retrieval = report["retrieval"]
    latency = report["latency_ms"]
    scores = report["top1_score"]
    lines = [
        f"# {report['name']}",
        "",
        f"- Collection: `{report['config']['collection']}`",
        f"- Embedding model: `{report['config']['embedding_model']}`",
        f"- Evaluation file: `{report['dataset']['file']}`",
        f"- Evaluation examples: {report['dataset']['examples']}",
        f"- Answerable: {report['dataset']['answerable']}",
        f"- Abstention/negative: {report['dataset']['abstain']}",
        "",
        "## Retrieval metrics (answerable queries)",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    for k in K_VALUES:
        lines.append(f"| Recall@{k} | {retrieval[f'recall@{k}']:.4f} |")
    lines.extend(
        [
            f"| MRR | {retrieval['mrr']:.4f} |",
            f"| NDCG@10 | {retrieval['ndcg@10']:.4f} |",
            f"| Hit@1 | {retrieval['hit@1']:.4f} |",
            f"| Hit@2 | {retrieval['hit@2']:.4f} |",
            f"| Hit@5 | {retrieval['hit@5']:.4f} |",
            "",
            "## Latency",
            "",
            f"- Mean: {latency['mean']:.2f} ms",
            f"- P50: {latency['p50']:.2f} ms",
            f"- P95: {latency['p95']:.2f} ms",
            "",
            "## Top-1 score distribution",
            "",
            f"- Answerable mean: {scores['answerable']['mean']:.4f}",
            f"- Negative mean: {scores['negative']['mean']:.4f}",
            "",
            "> Negative score distribution is descriptive only. A rejection threshold must be calibrated on a separate development split.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate(
    collection_name: str,
    report_dir: Path,
    evaluation_file: Path = EVALUATION_FILE,
    report_name: str = "dense_baseline",
) -> dict:
    settings = get_settings()
    examples = load_examples(evaluation_file)
    embedder = embedding_client()
    qdrant = qdrant_client()
    questions = [item["question"] for item in examples]

    embedding_started = time.perf_counter()
    query_vectors = embedder.embed_documents(questions)
    embedding_ms = (time.perf_counter() - embedding_started) * 1000

    predictions = []
    retrieval_values = defaultdict(list)
    latencies = []
    answerable_scores = []
    negative_scores = []

    for example, vector in zip(examples, query_vectors):
        started = time.perf_counter()
        points = qdrant.query_points(
            collection_name=collection_name,
            query=vector,
            limit=RETRIEVAL_CANDIDATE_CHUNKS,
            with_payload=True,
        ).points
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)
        documents = deduplicate_documents(points, MAX_DOCUMENTS)
        ranked_ids = [item["document_id"] for item in documents]
        relevant = set(example["relevant_doc_ids"])
        top1_score = documents[0]["score"] if documents else 0.0

        if relevant:
            for k in K_VALUES:
                retrieval_values[f"recall@{k}"].append(recall_at_k(ranked_ids, relevant, k))
                retrieval_values[f"hit@{k}"].append(float(bool(set(ranked_ids[:k]) & relevant)))
            retrieval_values["mrr"].append(reciprocal_rank(ranked_ids, relevant))
            retrieval_values["ndcg@10"].append(ndcg_at_k(ranked_ids, relevant, 10))
            answerable_scores.append(top1_score)
        else:
            negative_scores.append(top1_score)

        predictions.append(
            {
                **example,
                "ranked_documents": documents,
                "latency_ms": latency_ms,
                "first_relevant_rank": next(
                    (rank for rank, doc_id in enumerate(ranked_ids, 1) if doc_id in relevant),
                    None,
                ),
            }
        )

    retrieval = {
        key: sum(values) / len(values) if values else 0.0
        for key, values in retrieval_values.items()
    }
    report = {
        "name": report_name.replace("_", " ").title(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "collection": collection_name,
            "embedding_model": settings.EMBEDDING_MODEL,
            "embedding_dimensions": settings.EMBEDDING_DIMENSIONS,
            "candidate_chunks": RETRIEVAL_CANDIDATE_CHUNKS,
            "max_documents": MAX_DOCUMENTS,
        },
        "dataset": {
            "file": str(evaluation_file),
            "examples": len(examples),
            "answerable": sum(not item["should_abstain"] for item in examples),
            "abstain": sum(item["should_abstain"] for item in examples),
        },
        "embedding_batch_ms": embedding_ms,
        "retrieval": retrieval,
        "latency_ms": summarize(latencies),
        "top1_score": {
            "answerable": summarize(answerable_scores),
            "negative": summarize(negative_scores),
        },
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{report_name}_predictions.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
        encoding="utf-8",
    )
    (report_dir / f"{report_name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (report_dir / f"{report_name}.md").write_text(markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--evaluation-file", type=Path, default=EVALUATION_FILE)
    parser.add_argument("--report-name", default="dense_baseline")
    args = parser.parse_args()
    report = evaluate(
        args.collection,
        args.report_dir,
        args.evaluation_file,
        args.report_name,
    )
    print(markdown_report(report))


if __name__ == "__main__":
    main()
