from ...config.config import config


def get_retriever():
    """Return the retrieval function for the configured vector store."""
    provider = config["vector_store"]["provider"]

    if provider == "qdrant":
        from .semantic_qdrant import retrieve

        return retrieve
    if provider == "chromadb":
        from .semantic_chroma import retrieve

        return retrieve

    raise ValueError(f"Unsupported vector-store provider: {provider}")
