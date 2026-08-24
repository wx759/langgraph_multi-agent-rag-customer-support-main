from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "synthetic_travel"
DOCUMENTS_DIR = DATASET_ROOT / "documents"
EVALUATION_FILE = DATASET_ROOT / "evaluation" / "retrieval_eval.jsonl"
CHALLENGE_EVALUATION_FILE = DATASET_ROOT / "evaluation" / "retrieval_challenge.jsonl"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parent / "reports"
COLLECTION_NAME = "synthetic_travel_policies_dense_v1"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 20
RETRIEVAL_CANDIDATE_CHUNKS = 40
MAX_DOCUMENTS = 10
