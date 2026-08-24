import argparse
import uuid

from qdrant_client.models import Distance, PointStruct, VectorParams

from customer_support_chat.app.core.settings import get_settings

from .clients import embedding_client, qdrant_client
from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .corpus import chunk_documents, load_documents


POINT_NAMESPACE = uuid.UUID("e88ecf38-3be2-47a4-8497-53b22eac2c7d")


def index_collection(collection_name: str, recreate: bool) -> dict:
    settings = get_settings()
    documents = load_documents()
    chunks = chunk_documents(documents)
    qdrant = qdrant_client()

    exists = qdrant.collection_exists(collection_name)
    if exists and not recreate:
        raise RuntimeError(
            f"Collection {collection_name} already exists; pass --recreate to replace it"
        )
    if exists:
        qdrant.delete_collection(collection_name)
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=settings.EMBEDDING_DIMENSIONS,
            distance=Distance.COSINE,
        ),
    )

    embeddings = embedding_client().embed_documents(
        [chunk.embedding_text for chunk in chunks]
    )
    points = []
    for chunk, vector in zip(chunks, embeddings):
        point_key = f"{chunk.document_id}:{chunk.chunk_index}:{chunk.version}"
        points.append(
            PointStruct(
                id=str(uuid.uuid5(POINT_NAMESPACE, point_key)),
                vector=vector,
                payload={
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "category": chunk.category,
                    "domain": chunk.category.split("_", 1)[0],
                    "document_type": chunk.document_type,
                    "version": chunk.version,
                    "status": chunk.status,
                    "effective_date": chunk.effective_date,
                    "expiry_date": chunk.expiry_date,
                    "source": chunk.source,
                    "source_path": chunk.source_path,
                    "section_title": chunk.section_title,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "synthetic": True,
                },
            )
        )
    qdrant.upsert(collection_name=collection_name, points=points, wait=True)
    info = qdrant.get_collection(collection_name)
    return {
        "collection": collection_name,
        "documents": len(documents),
        "chunks": len(chunks),
        "points": info.points_count,
        "embedding_model": settings.EMBEDDING_MODEL,
        "dimensions": settings.EMBEDDING_DIMENSIONS,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=settings.QDRANT_COLLECTION)
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()
    result = index_collection(args.collection, args.recreate)
    for key, value in result.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
