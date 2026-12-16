from ...config.config import config
from ...observability.logger import get_logger

logger = get_logger(__name__)


def get_indexer():
	"""Return the configured vector-store indexing function."""
	provider = config["vector_store"]["provider"]
	logger.info(f"Using vector store: {provider}")

	if provider == "qdrant":
		from .semantic_qdrant import index_codebase

		return index_codebase
	if provider == "chromadb":
		from .semantic_chroma import index_codebase

		return index_codebase

	raise ValueError(f"Unsupported vector-store provider: {provider}")


def get_index_inspector():
	"""Return the configured vector-store inspection function."""
	provider = config["vector_store"]["provider"]

	if provider == "qdrant":
		from .semantic_qdrant import show_index

		return show_index
	if provider == "chromadb":
		from .semantic_chroma import show_index

		return show_index

	raise ValueError(f"Unsupported vector-store provider: {provider}")