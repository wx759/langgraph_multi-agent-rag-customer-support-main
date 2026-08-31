from os import environ
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY: str = environ.get("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = environ.get("OPENAI_BASE_URL", "")
    
    # Model configuration for cost optimization
    OPENAI_MODEL: str = environ.get("OPENAI_MODEL", "gpt-3.5-turbo")
    EMBEDDING_API_KEY: str = environ.get("EMBEDDING_API_KEY", "")
    EMBEDDING_BASE_URL: str = environ.get(
        "EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    EMBEDDING_MODEL: str = environ.get("EMBEDDING_MODEL", "text-embedding-v4")
    EMBEDDING_DIMENSIONS: int = int(environ.get("EMBEDDING_DIMENSIONS", "1024"))
    GUARD_API_KEY: str = environ.get("GUARD_API_KEY", "") or EMBEDDING_API_KEY
    GUARD_BASE_URL: str = environ.get("GUARD_BASE_URL", "") or EMBEDDING_BASE_URL
    GUARD_MODEL: str = environ.get("GUARD_MODEL", "qwen3-8b-c63b20bff226")
    MAX_TOKENS: int = int(environ.get("MAX_TOKENS", "1000"))  # Limit tokens to control costs
    
    LOG_LEVEL: str = environ.get("LOG_LEVEL", "DEBUG")
    QDRANT_URL: str = environ.get("QDRANT_URL", "http://localhost:6333")
    QDRANT_KEY: str = environ.get("QDRANT_KEY", "")
    QDRANT_COLLECTION: str = environ.get(
        "QDRANT_COLLECTION", "synthetic_travel_policies_dense_v1"
    )
    ROUTER_CONFIDENCE_THRESHOLD: float = float(
        environ.get("ROUTER_CONFIDENCE_THRESHOLD", "0.65")
    )
    RAG_DENSE_SCORE_THRESHOLD: float = float(
        environ.get("RAG_DENSE_SCORE_THRESHOLD", "0.45")
    )
    RAG_TOP_K: int = int(environ.get("RAG_TOP_K", "4"))
    RAG_RERANK_ENABLED: bool = environ.get("RAG_RERANK_ENABLED", "true").lower() == "true"
    RAG_RRF_DENSE_WEIGHT: float = float(environ.get("RAG_RRF_DENSE_WEIGHT", "0.6"))
    RAG_RRF_BM25_WEIGHT: float = float(environ.get("RAG_RRF_BM25_WEIGHT", "0.4"))
    RAG_RRF_K: int = int(environ.get("RAG_RRF_K", "60"))
    RAG_MAX_REWRITE_COUNT: int = int(environ.get("RAG_MAX_REWRITE_COUNT", "1"))
    KNOWLEDGE_ADMIN_TOKEN: str = environ.get("KNOWLEDGE_ADMIN_TOKEN", "")
    KNOWLEDGE_AUDIT_PATH: str = environ.get(
        "KNOWLEDGE_AUDIT_PATH", "./user_data/knowledge_operation_audit.jsonl"
    )

def get_settings():
    return Config()


def chat_model_extra_body(base_url: str | None = None) -> dict:
    """Disable thinking for every supported OpenAI-compatible chat provider."""
    provider_url = base_url if base_url is not None else get_settings().OPENAI_BASE_URL
    if "deepseek.com" in provider_url:
        # DeepSeek V4 enables thinking by default. Its thinking mode rejects
        # the forced tool_choice used by LangChain structured output and some
        # of this graph's tool-bound agents, so run this application in the
        # non-thinking mode.
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False}
