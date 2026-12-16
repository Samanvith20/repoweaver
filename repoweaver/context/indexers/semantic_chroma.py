import chromadb
from rich.console import Console

from ...config.config import config
from ...llm.factory import get_embedder
from ...observability.logger import get_logger
from .code_parser import get_source_files, parse_file

logger = get_logger(__name__)


def index_codebase(repo_path: str) -> chromadb.Collection:
    """
    Parse supported repository files, embed each chunk, and store it in ChromaDB.

    Returns the collection used for retrieval.
    """
    embedder = get_embedder()
    if embedder is None:
        raise RuntimeError("Embeddings are unavailable; configure the embedding provider")

    chroma_config = config["vector_store"]["chromadb"]
    chroma_client = chromadb.PersistentClient(
        path=chroma_config["persist_directory"]
    )
    collection = chroma_client.get_or_create_collection(
        name=chroma_config["collection_name"]
    )

    logger.info(f"Starting semantic indexing of {repo_path}")

    for filepath in get_source_files(repo_path):
        try:
            chunks, _symbols = parse_file(filepath)
        except (OSError, SyntaxError, ValueError) as error:
            logger.error(f"Skipping {filepath}: {error}")
            continue

        for chunk in chunks:
            embedding = embedder.embed_documents([chunk.content])[0]

            # Stable parser IDs are used for source symbols; text chunks also have IDs.
            document_id = chunk.id

            collection.upsert(
                ids=[document_id],
                embeddings=[embedding],
                documents=[chunk.content],
                metadatas=[{
                    "source": chunk.source,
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
                }],
            )

            logger.debug(
                f"Indexed {chunk.type} '{chunk.name}' from {filepath}"
            )

    logger.info(
        f"Semantic indexing complete. Total chunks: {collection.count()}"
    )
    return collection


def show_index(collection: chromadb.Collection) -> None:
    """Display indexed documents and their source metadata."""
    console = Console()
    results = collection.get(include=["documents", "metadatas"])
    console.print(
        f"\n[bold]Semantic Index — {collection.count()} chunks[/bold]\n"
    )

    for index, (document, metadata) in enumerate(zip(
        results["documents"] or [],
        results["metadatas"] or [],
    )):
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
        console.print(f" Code:\n[dim]{(document or '')[:300]}[/dim]\n")
