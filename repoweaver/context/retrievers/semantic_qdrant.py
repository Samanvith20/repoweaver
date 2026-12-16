from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ...config.config import config
from ..qdrant_connection import get_qdrant_connection_settings
from ...llm.factory import get_embedder
from ...observability.logger import get_logger

logger = get_logger(__name__)


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Return the k most similar indexed chunks from Qdrant."""
    url, api_key, collection_name = get_qdrant_connection_settings()

    embedder = get_embedder()
    if embedder is None:
        logger.warning("Qdrant retrieval unavailable: embeddings are not configured")
        return []

    client = QdrantClient(url=url, api_key=api_key)
    collection_names = {
        collection.name for collection in client.get_collections().collections
    }
    if collection_name not in collection_names:
        logger.warning(f"Qdrant collection '{collection_name}' does not exist")
        return []

    vector_store = QdrantVectorStore.from_existing_collection(
        collection_name=collection_name,
        embedding=embedder,
        url=url,
        api_key=api_key,
    )
    matches = vector_store.similarity_search_with_score(query, k=k)

    chunks = []
    for document, score in matches:
        metadata = document.metadata
        chunks.append({
            "content": document.page_content,
            "source": metadata.get("source", "unknown"),
            "name": metadata.get("name", "unnamed"),
            "type": metadata.get("type", "block"),
            "start_line": metadata.get("start_line", 0),
            "end_line": metadata.get("end_line", 0),
            "distance": 1.0 - float(score),
            "score": float(score),
        })

    logger.info(f"Retrieved {len(chunks)} chunks from Qdrant")
    return chunks
