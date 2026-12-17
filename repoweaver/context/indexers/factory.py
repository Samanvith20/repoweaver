from ...config.config import config
from ...observability.logger import get_logger

logger = get_logger(__name__)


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


def get_indexer():
    """Return the configured semantic or hybrid indexing function."""
    rag_mode, provider = _get_selection()
    logger.info(f"Using {rag_mode} indexing with {provider}")

    if rag_mode == "hybrid":
        from .hybrid_qdrant import index_codebase

        return index_codebase
    if provider == "qdrant":
        from .semantic_qdrant import index_codebase

        return index_codebase

    from .semantic_chroma import index_codebase

    return index_codebase


def get_index_inspector():
    """Return the configured vector-store index inspection function."""
    rag_mode, provider = _get_selection()

    if rag_mode == "hybrid":
        from .hybrid_qdrant import show_index

        return show_index
    if provider == "qdrant":
        from .semantic_qdrant import show_index

        return show_index

    from .semantic_chroma import show_index

    return show_index
