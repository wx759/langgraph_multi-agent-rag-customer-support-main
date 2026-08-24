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
    MAX_TOKENS: int = int(environ.get("MAX_TOKENS", "1000"))  # Limit tokens to control costs
    
    DATA_PATH: str = "./customer_support_chat/data"
    LOG_LEVEL: str = environ.get("LOG_LEVEL", "DEBUG")
    SQLITE_DB_PATH: str = environ.get(
        "SQLITE_DB_PATH", "./customer_support_chat/data/travel2.sqlite"
    )
    QDRANT_URL: str = environ.get("QDRANT_URL", "http://localhost:6333")
    QDRANT_KEY: str = environ.get("QDRANT_KEY", "")
    QDRANT_COLLECTION: str = environ.get(
        "QDRANT_COLLECTION", "synthetic_travel_policies_dense_v1"
    )
    ROUTER_CONFIDENCE_THRESHOLD: float = float(
        environ.get("ROUTER_CONFIDENCE_THRESHOLD", "0.65")
    )
    RAG_DENSE_WEIGHT: float = float(environ.get("RAG_DENSE_WEIGHT", "0.65"))
    RAG_BM25_WEIGHT: float = float(environ.get("RAG_BM25_WEIGHT", "0.35"))
    RAG_TOP_K: int = int(environ.get("RAG_TOP_K", "4"))
    RAG_RERANK_ENABLED: bool = environ.get("RAG_RERANK_ENABLED", "true").lower() == "true"
    RECREATE_COLLECTIONS: bool = environ.get("RECREATE_COLLECTIONS", "False")
    LIMIT_ROWS: int = environ.get("LIMIT_ROWS", "100")
    
    # WooCommerce API Settings
    # WOOCOMMERCE_API_URL should be the WordPress base URL (e.g., "https://yourstore.com")
    # The system will automatically append "/wp-json/wc/v3" to create the full API endpoint
    WOOCOMMERCE_CONSUMER_KEY: str = environ.get("WOOCOMMERCE_CONSUMER_KEY", "")
    WOOCOMMERCE_CONSUMER_SECRET: str = environ.get("WOOCOMMERCE_CONSUMER_SECRET", "")
    WOOCOMMERCE_API_URL: str = environ.get("WOOCOMMERCE_API_URL", "")
    
    # Form Submission API Settings
    FORM_SUBMISSION_API_URL: str = environ.get("FORM_SUBMISSION_API_URL", "")
    
    # Blog Search API Settings
    BLOG_SEARCH_API_URL: str = environ.get("BLOG_SEARCH_API_URL", "")

def get_settings():
    return Config()


def chat_model_extra_body() -> dict:
    """Return provider-specific OpenAI-compatible request options."""
    settings = get_settings()
    if "deepseek.com" in settings.OPENAI_BASE_URL:
        # DeepSeek V4 enables thinking by default. Its thinking mode rejects
        # the forced tool_choice used by LangChain structured output and some
        # of this graph's tool-bound agents, so run this application in the
        # non-thinking mode.
        return {"thinking": {"type": "disabled"}}
    return {"enable_thinking": False}
