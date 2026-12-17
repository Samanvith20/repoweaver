from ...config.config import config


_VALID_MODES = {"semantic", "hybrid"}
_VALID_PROVIDERS = {"chromadb", "qdrant"}


def _get_selection() -> tuple[str, str]:
    rag_mode = config.get("rag", {}).get("mode", "semantic")
    provider = config.get("vector_store", {}).get("provider", "chromadb")

    if rag_mode not in _VALID_MODES:
        raise ValueError(f"Unsupported RAG mode: {rag_mode}")
    if provider not in _VALID_PROVIDERS:
        raise ValueError(f"Unsupported vector-store provider: {provider}")
    if rag_mode == "hybrid" and provider != "qdrant":
        raise ValueError("Hybrid retrieval currently requires the Qdrant provider")

    return rag_mode, provider


def get_retriever():
    """Return the configured semantic or hybrid retrieval function."""
    rag_mode, provider = _get_selection()

    if rag_mode == "hybrid":
        from .hybrid_qdrant import retrieve

        return retrieve
    if provider == "qdrant":
        from .semantic_qdrant import retrieve

        return retrieve

    from .semantic_chroma import retrieve

    return retrieve
