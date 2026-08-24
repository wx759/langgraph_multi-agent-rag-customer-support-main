import argparse
import json
from pathlib import Path

from .config import DEFAULT_REPORT_DIR
from .evaluation import evaluate_retriever, markdown_report, save_results
from .reranker import LLMReranker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-predictions", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--report-name", default="weighted_hybrid_reranked")
    parser.add_argument("--reranker-model")
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=DEFAULT_REPORT_DIR / "rerank_cache.jsonl",
    )
    args = parser.parse_args()

    source = [
        json.loads(line)
        for line in args.input_predictions.read_text(encoding="utf-8").splitlines()
    ]
    candidate_method = (
        "Dense" if args.input_predictions.name.startswith("dense_") else "WeightedHybrid"
    )
    candidates_by_id = {item["id"]: item["ranked_documents"] for item in source}
    reranker = LLMReranker(args.cache_file, args.reranker_model)
    report, predictions = evaluate_retriever(
        source,
        lambda example: reranker.rerank(
            example["question"], candidates_by_id[example["id"]]
        ),
        args.report_name,
        args.input_predictions,
        {
            "method": f"{candidate_method}+ListwiseLLMReranker",
            "reranker_model": reranker.model_name,
            "candidate_documents": 10,
            "source_predictions": str(args.input_predictions),
        },
    )
    report["config"]["model_calls"] = reranker.model_calls
    report["config"]["cache_hits"] = reranker.cache_hits
    report["config"]["latency_scope"] = (
        "model_inference" if reranker.model_calls else "cache_lookup"
    )
    save_results(report, predictions, args.report_dir, args.report_name)
    print(markdown_report(report))


if __name__ == "__main__":
    main()
