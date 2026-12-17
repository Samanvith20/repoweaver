from langchain_core.documents import Document
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from rich.console import Console

from ...config.config import config
from ...context.qdrant_connection import get_qdrant_connection_settings
from ...llm.factory import get_embedder
from ...observability.logger import get_logger
from .code_parser import get_source_files, parse_file

logger = get_logger(__name__)

RETRIEVAL_MODE_MAP = {
    "dense": RetrievalMode.DENSE,
    "sparse": RetrievalMode.SPARSE,
    "hybrid": RetrievalMode.HYBRID,
}
SPARSE_MODEL_NAME = "Qdrant/bm25"


def _get_retrieval_mode() -> RetrievalMode:
    mode = config["vector_store"].get("retrieval_mode", "hybrid")
    try:
        return RETRIEVAL_MODE_MAP[mode]
    except KeyError as error:
        supported = ", ".join(RETRIEVAL_MODE_MAP)
        raise ValueError(
            f"Unsupported Qdrant retrieval mode {mode!r}; choose {supported}"
        ) from error


def _make_sparse_embedding() -> FastEmbedSparse:
    return FastEmbedSparse(model_name=SPARSE_MODEL_NAME)


def index_codebase(repo_path: str) -> QdrantVectorStore:
    """Parse source files and store dense/sparse vectors in Qdrant."""
    embedder = get_embedder()
    if embedder is None:
        raise RuntimeError("Embeddings are unavailable; configure the embedding provider")

    url, api_key, collection_name = get_qdrant_connection_settings()
    retrieval_mode = _get_retrieval_mode()
    sparse_embedding = _make_sparse_embedding()
    client = QdrantClient(url=url, api_key=api_key)
    collection_names = {
        collection.name for collection in client.get_collections().collections
    }

    vector_store = None
    if collection_name in collection_names:
        info = client.get_collection(collection_name)
        vector_store = QdrantVectorStore.from_existing_collection(
            collection_name=collection_name,
            embedding=embedder,
            sparse_embedding=sparse_embedding,
            retrieval_mode=retrieval_mode,
            url=url,
            api_key=api_key,
        )
        if info.points_count:
            logger.info(
                f"Loaded existing hybrid index with {info.points_count} chunks"
            )
            return vector_store

    logger.info(f"Starting hybrid indexing of {repo_path}")
    documents = []

    for filepath in get_source_files(repo_path):
        try:
            chunks, _symbols = parse_file(filepath)
        except (OSError, SyntaxError, ValueError) as error:
            logger.error(f"Skipping {filepath}: {error}")
            continue

        for chunk in chunks:
            documents.append(Document(
                page_content=chunk.content,
                metadata={
                    "source": chunk.source,
                    "name": chunk.name,
                    "type": chunk.type,
                    "language": chunk.language,
                    "node_type": chunk.node_type,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "start_byte": chunk.start_byte,
                    "end_byte": chunk.end_byte,
                    "parent_id": chunk.parent_id or "",
                    "parent_name": chunk.parent_name or "",
                    "parent_type": chunk.parent_type or "",
                },
            ))
            logger.debug(
                f"Indexed {chunk.type} '{chunk.name}' from {filepath}"
            )

    if not documents:
        if vector_store is not None:
            logger.warning("No chunks found for the empty Qdrant collection")
            return vector_store
        raise ValueError(f"No indexable chunks found under {repo_path}")

    if vector_store is None:
        vector_store = QdrantVectorStore.from_documents(
            documents=documents,
            embedding=embedder,
            sparse_embedding=sparse_embedding,
            retrieval_mode=retrieval_mode,
            url=url,
            api_key=api_key,
            collection_name=collection_name,
            batch_size=config.get("embeddings", {}).get("batch_size", 64),
        )
    else:
        vector_store.add_documents(documents=documents)

    logger.info(f"Hybrid indexing complete. Total chunks: {len(documents)}")
    return vector_store


def show_index(vector_store: QdrantVectorStore) -> None:
    """Display indexed hybrid Qdrant documents and hierarchy metadata."""
    _, _, collection_name = get_qdrant_connection_settings()
    points, _ = vector_store.client.scroll(
        collection_name=collection_name,
        with_payload=True,
        with_vectors=False,
        limit=100,
    )

    console = Console()
    console.print(f"\n[bold]Hybrid Index — {len(points)} chunks[/bold]\n")

    for index, point in enumerate(points):
        payload = point.payload or {}
        content = payload.get("page_content", "")
        metadata = payload.get("metadata", {})
        parent = metadata.get("parent_name")
        console.print(
            f"[bold cyan]── Chunk {index + 1} ──────────────────────────[/bold cyan]"
        )
        console.print(f" File: {metadata.get('source', 'unknown')}")
        console.print(
            f" Name: {metadata.get('name', 'unknown')} "
            f"({metadata.get('type', 'unknown')})"
        )
        if parent:
            console.print(
                f" Parent: {parent} ({metadata.get('parent_type', 'unknown')})"
            )
        console.print(
            f" Lines: {metadata.get('start_line', '?')} - "
            f"{metadata.get('end_line', '?')}"
        )
        console.print(f" Code:\n[dim]{content[:300]}[/dim]\n")
