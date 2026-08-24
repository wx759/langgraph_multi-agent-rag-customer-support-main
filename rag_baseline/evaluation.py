import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .metrics import K_VALUES, ndcg_at_k, reciprocal_rank, recall_at_k, summarize


def load_examples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def evaluate_retriever(
    examples: list[dict],
    retrieve: Callable[[dict], list[dict]],
    name: str,
    evaluation_file: Path,
    config: dict,
) -> tuple[dict, list[dict]]:
    values = defaultdict(list)
    latencies = []
    answerable_scores = []
    negative_scores = []
    predictions = []

    for example in examples:
        started = time.perf_counter()
        documents = retrieve(example)
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)
        ranked_ids = [item["document_id"] for item in documents]
        relevant = set(example["relevant_doc_ids"])
        top1_score = documents[0]["score"] if documents else 0.0

        if relevant:
            for k in K_VALUES:
                values[f"recall@{k}"].append(recall_at_k(ranked_ids, relevant, k))
                values[f"hit@{k}"].append(float(bool(set(ranked_ids[:k]) & relevant)))
            values["mrr"].append(reciprocal_rank(ranked_ids, relevant))
            values["ndcg@10"].append(ndcg_at_k(ranked_ids, relevant, 10))
            answerable_scores.append(top1_score)
        else:
            negative_scores.append(top1_score)

        predictions.append(
            {
                **example,
                "ranked_documents": documents,
                "latency_ms": latency_ms,
                "first_relevant_rank": next(
                    (rank for rank, doc_id in enumerate(ranked_ids, 1) if doc_id in relevant), None
                ),
            }
        )

    report = {
        "name": name.replace("_", " ").title(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "dataset": {
            "file": str(evaluation_file),
            "examples": len(examples),
            "answerable": sum(not item["should_abstain"] for item in examples),
            "abstain": sum(item["should_abstain"] for item in examples),
        },
        "retrieval": {key: sum(items) / len(items) if items else 0.0 for key, items in values.items()},
        "latency_ms": summarize(latencies),
        "top1_score": {
            "answerable": summarize(answerable_scores),
            "negative": summarize(negative_scores),
        },
    }
    return report, predictions


def markdown_report(report: dict) -> str:
    retrieval = report["retrieval"]
    lines = [f"# {report['name']}", ""]
    for key, value in report["config"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: `{value}`")
    lines.extend(
        [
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
    )
    for k in K_VALUES:
        lines.append(f"| Recall@{k} | {retrieval[f'recall@{k}']:.4f} |")
    for key, label in (("mrr", "MRR"), ("ndcg@10", "NDCG@10"), ("hit@1", "Hit@1"), ("hit@2", "Hit@2"), ("hit@5", "Hit@5")):
        lines.append(f"| {label} | {retrieval[key]:.4f} |")
    latency = report["latency_ms"]
    scores = report["top1_score"]
    lines.extend(
        [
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
            "> Scores from Dense, BM25 and RRF use different scales and must not be compared directly.",
            "",
        ]
    )
    return "\n".join(lines)


def save_results(report: dict, predictions: list[dict], report_dir: Path, name: str) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{name}_predictions.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
        encoding="utf-8",
    )
    (report_dir / f"{name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (report_dir / f"{name}.md").write_text(markdown_report(report), encoding="utf-8")
