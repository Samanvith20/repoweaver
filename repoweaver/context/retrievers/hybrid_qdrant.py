from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from ...config.config import config
from ...context.qdrant_connection import get_qdrant_connection_settings
from ...llm.factory import get_embedder
from ...observability.logger import get_logger

logger = get_logger(__name__)

RETRIEVAL_MODE_MAP = {
    "dense": RetrievalMode.DENSE,
    "sparse": RetrievalMode.SPARSE,
    "hybrid": RetrievalMode.HYBRID,
}
SPARSE_MODEL_NAME = "Qdrant/bm25"


def _get_retrieval_mode() -> tuple[str, RetrievalMode]:
    mode = config["vector_store"].get("retrieval_mode", "hybrid")
    try:
        return mode, RETRIEVAL_MODE_MAP[mode]
    except KeyError as error:
        supported = ", ".join(RETRIEVAL_MODE_MAP)
        raise ValueError(
            f"Unsupported Qdrant retrieval mode {mode!r}; choose {supported}"
        ) from error


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Retrieve chunks using configured dense, sparse, or hybrid Qdrant search."""
    if not query.strip():
        return []
    if k <= 0:
        raise ValueError("k must be a positive integer")

    embedder = get_embedder()
    if embedder is None:
        raise RuntimeError("Embeddings are unavailable; configure the embedding provider")

    url, api_key, collection_name = get_qdrant_connection_settings()
    mode, retrieval_mode = _get_retrieval_mode()
    sparse_embedding = FastEmbedSparse(model_name=SPARSE_MODEL_NAME)
    client = QdrantClient(url=url, api_key=api_key)
    collections = {
        collection.name for collection in client.get_collections().collections
    }
    if collection_name not in collections:
        logger.info(f"Qdrant collection '{collection_name}' does not exist yet")
        return []

    vector_store = QdrantVectorStore.from_existing_collection(
        collection_name=collection_name,
        embedding=embedder,
        sparse_embedding=sparse_embedding,
        retrieval_mode=retrieval_mode,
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
            "parent_id": metadata.get("parent_id", ""),
            "parent_name": metadata.get("parent_name", ""),
            "parent_type": metadata.get("parent_type", ""),
            "score": float(score),
            "distance": float(score),
        })

    logger.info(
        f"Retrieved {len(chunks)} chunks from Qdrant using {mode} mode"
    )
    return chunks
