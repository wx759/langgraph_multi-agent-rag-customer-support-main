import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).parent
DOCUMENTS = ROOT / "documents"
EVALUATION_DIR = ROOT / "evaluation"


def document_ids() -> set[str]:
    ids = set()
    for path in sorted(DOCUMENTS.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^document_id:\s*([^\n]+)$", text, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing document_id: {path}")
        document_id = match.group(1).strip().strip('"')
        if document_id in ids:
            raise ValueError(f"Duplicate document_id: {document_id}")
        ids.add(document_id)
    return ids


def load_examples() -> list[dict]:
    examples = []
    for path in sorted(EVALUATION_DIR.glob("*.jsonl")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path.name} on line {line_number}: {exc}") from exc
    return examples


def main() -> None:
    docs = document_ids()
    examples = load_examples()
    sample_ids = [item["id"] for item in examples]
    duplicates = [key for key, count in Counter(sample_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate sample IDs: {duplicates}")

    unknown = sorted({doc_id for item in examples for doc_id in item["relevant_doc_ids"] if doc_id not in docs})
    if unknown:
        raise ValueError(f"Unknown relevant document IDs: {unknown}")

    for item in examples:
        if item["should_abstain"] != (not item["relevant_doc_ids"]):
            raise ValueError(f"Inconsistent abstention label: {item['id']}")

    categories = Counter(item["category"] for item in examples)
    difficulties = Counter(item["difficulty"] for item in examples)
    print(f"documents={len(docs)}")
    print(f"examples={len(examples)}")
    print(f"answerable={sum(not item['should_abstain'] for item in examples)}")
    print(f"abstain={sum(item['should_abstain'] for item in examples)}")
    print(f"categories={dict(sorted(categories.items()))}")
    print(f"difficulties={dict(sorted(difficulties.items()))}")
    print("dataset_valid=true")


if __name__ == "__main__":
    main()
