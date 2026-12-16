import chromadb

from ...config.config import config
from ...llm.factory import get_embedder
from ...observability.logger import get_logger

logger = get_logger(__name__)


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Embed a query and return the k most similar indexed chunks."""
    chroma_config = config["vector_store"]["chromadb"]
    chroma_client = chromadb.PersistentClient(
        path=chroma_config["persist_directory"]
    )
    collection = chroma_client.get_or_create_collection(
        name=chroma_config["collection_name"]
    )

    logger.info(f"Retrieving top {k} chunks for query: {query}")
    if collection.count() == 0:
        logger.info("Chroma collection is empty; nothing to retrieve")
        return []

    embedder = get_embedder()
    if embedder is None:
        logger.warning("Retrieval unavailable because embeddings are not configured")
        return []

    query_embedding = embedder.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    result_documents = results["documents"][0]
    result_metadata = results["metadatas"][0]
    result_distances = results["distances"][0]

    for document, metadata, distance in zip(
        result_documents,
        result_metadata,
        result_distances,
    ):
        chunks.append({
            "content": document,
            "source": metadata["source"],
            "name": metadata["name"],
            "type": metadata["type"],
            "start_line": metadata["start_line"],
            "end_line": metadata["end_line"],
            "distance": distance,
        })

        logger.debug(
            f"Retrieved {metadata['type']} '{metadata['name']}' "
            f"from {metadata['source']} (distance: {distance:.4f})"
        )

    logger.info(f"Retrieved {len(chunks)} chunks")
    return chunks