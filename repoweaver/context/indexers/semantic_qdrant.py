import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from rich.console import Console

from ...config.config import config
from ...llm.factory import get_embedder
from ...observability.logger import get_logger
from ..qdrant_connection import get_qdrant_connection_settings
from .code_parser import get_source_files, parse_file

logger = get_logger(__name__)


def index_codebase(repo_path: str) -> QdrantVectorStore:
    """Parse source files and upsert their chunks into the configured Qdrant collection."""
    embedder = get_embedder()
    if embedder is None:
        raise RuntimeError("Embeddings are unavailable; configure the embedding provider")

    url, api_key, collection_name = get_qdrant_connection_settings()
    client = QdrantClient(url=url, api_key=api_key)
    collection_names = {
        collection.name for collection in client.get_collections().collections
    }
    collection_exists = collection_name in collection_names

    vector_store = None
    if collection_exists:
        vector_store = QdrantVectorStore.from_existing_collection(
            collection_name=collection_name,
            embedding=embedder,
            url=url,
            api_key=api_key,
        )

    documents = []
    document_ids = []
    repo_root = Path(repo_path).resolve()

    for filepath in get_source_files(str(repo_root)):
        try:
            chunks, _symbols = parse_file(filepath)
        except (OSError, SyntaxError, ValueError) as error:
            logger.error(f"Skipping {filepath}: {error}")
            continue

        source_path = Path(filepath).resolve()
        relative_path = source_path.relative_to(repo_root).as_posix()
        for chunk in chunks:
            documents.append(Document(
                page_content=chunk.content,
                metadata={
                    "source": str(source_path),
                    "relative_path": relative_path,
                    "name": chunk.name,
                    "type": chunk.type,
                    "language": chunk.language,
                    "node_type": chunk.node_type,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "start_byte": chunk.start_byte,
                    "end_byte": chunk.end_byte,
                    "parent_name": chunk.parent_name or "",
                    "parent_type": chunk.parent_type or "",
                },
            ))
            document_ids.append(str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{repo_root}:{relative_path}:{chunk.id}",
            )))

    if not documents:
        if vector_store is not None:
            logger.info("No chunks found; existing Qdrant collection was left unchanged")
            return vector_store
        raise ValueError(f"No indexable chunks found under {repo_root}")

    batch_size = int(config.get("embeddings", {}).get("batch_size", 64))
    if batch_size <= 0:
        raise ValueError("embeddings.batch_size must be greater than zero")

    for start in range(0, len(documents), batch_size):
        document_batch = documents[start:start + batch_size]
        id_batch = document_ids[start:start + batch_size]
        if vector_store is None:
            vector_store = QdrantVectorStore.from_documents(
                documents=document_batch,
                embedding=embedder,
                ids=id_batch,
                url=url,
                api_key=api_key,
                collection_name=collection_name,
                batch_size=batch_size,
            )
        else:
            vector_store.add_documents(
                documents=document_batch,
                ids=id_batch,
            )

    logger.info(
        f"Upserted {len(documents)} chunks from {repo_root} into Qdrant"
    )
    return vector_store


def show_index(vector_store: QdrantVectorStore) -> None:
    """Display up to 100 indexed documents and their source metadata."""
    _, _, collection_name = get_qdrant_connection_settings()
    points, _ = vector_store.client.scroll(
        collection_name=collection_name,
        with_payload=True,
        with_vectors=False,
        limit=100,
    )

    console = Console()
    console.print(f"\n[bold]Qdrant Index — {len(points)} chunks[/bold]\n")

    for index, point in enumerate(points):
        payload = point.payload or {}
        metadata = payload.get("metadata", payload)
        content = payload.get("page_content", "")
        console.print(
            f"[bold cyan]── Chunk {index + 1} ──────────────────────────[/bold cyan]"
        )
        console.print(f" File: {metadata.get('source', 'unknown')}")
        console.print(
            f" Name: {metadata.get('name', 'unnamed')} "
            f"({metadata.get('type', 'block')})"
        )
        console.print(
            f" Lines: {metadata.get('start_line', '?')} - "
            f"{metadata.get('end_line', '?')}"
        )
        console.print(f" Code:\n[dim]{content[:300]}[/dim]\n")
