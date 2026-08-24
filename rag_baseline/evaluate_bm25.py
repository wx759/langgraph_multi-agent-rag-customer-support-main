import argparse
from pathlib import Path

from .bm25 import BM25Retriever
from .config import DEFAULT_REPORT_DIR, EVALUATION_FILE, MAX_DOCUMENTS, RETRIEVAL_CANDIDATE_CHUNKS
from .evaluation import evaluate_retriever, load_examples, markdown_report, save_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-file", type=Path, default=EVALUATION_FILE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--report-name", default="bm25_baseline")
    args = parser.parse_args()

    retriever = BM25Retriever()
    examples = load_examples(args.evaluation_file)
    report, predictions = evaluate_retriever(
        examples,
        lambda example: retriever.search_documents(
            example["question"], MAX_DOCUMENTS, RETRIEVAL_CANDIDATE_CHUNKS
        ),
        args.report_name,
        args.evaluation_file,
        {
            "method": "BM25Okapi",
            "tokenizer": "jieba_search+exact_tokens+character_bigrams",
            "chunks": len(retriever.chunks),
            "candidate_chunks": RETRIEVAL_CANDIDATE_CHUNKS,
            "max_documents": MAX_DOCUMENTS,
        },
    )
    save_results(report, predictions, args.report_dir, args.report_name)
    print(markdown_report(report))


if __name__ == "__main__":
    main()
