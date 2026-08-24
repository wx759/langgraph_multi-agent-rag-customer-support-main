from os import environ
from dotenv import load_dotenv


load_dotenv()

class Config:
    OPENAI_API_KEY: str = environ.get("OPENAI_API_KEY")
    OPENAI_BASE_URL: str = environ.get("OPENAI_BASE_URL", "")
    
    # Separate embedding API configuration
    # Embeddings use a separate provider from the DeepSeek chat model. Never
    # fall back to OPENAI_* here: DeepSeek does not expose an embeddings API.
    EMBEDDING_API_KEY: str = environ.get("EMBEDDING_API_KEY", "")
    EMBEDDING_BASE_URL: str = environ.get("EMBEDDING_BASE_URL", "")
    EMBEDDING_MODEL: str = environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIMENSIONS: int = int(environ.get("EMBEDDING_DIMENSIONS", "1536"))
    
    # Local embedding configuration
    USE_LOCAL_EMBEDDINGS: bool = environ.get("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"
    LOCAL_EMBEDDING_MODEL: str = environ.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    
    SQLITE_DB_PATH: str = environ.get("SQLITE_DB_PATH", "./customer_support_chat/data/travel2.sqlite")
    QDRANT_URL: str = environ.get("QDRANT_URL", "http://localhost:6333")
    QDRANT_PATH: str = environ.get("QDRANT_PATH", "")
    QDRANT_KEY: str = environ.get("QDRANT_KEY", "")
    RECREATE_COLLECTIONS: bool = environ.get("RECREATE_COLLECTIONS", "False")

def get_settings():
    return Config()
