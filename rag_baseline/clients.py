from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient

from vectorizer.app.core.settings import get_settings


def embedding_client() -> OpenAIEmbeddings:
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        openai_api_key=settings.EMBEDDING_API_KEY,
        openai_api_base=settings.EMBEDDING_BASE_URL,
        check_embedding_ctx_length=False,
    )


def qdrant_client() -> QdrantClient:
    settings = get_settings()
    kwargs = {
        "url": settings.QDRANT_URL,
        "timeout": 60,
        "check_compatibility": False,
    }
    if settings.QDRANT_KEY:
        kwargs["api_key"] = settings.QDRANT_KEY
    return QdrantClient(**kwargs)
