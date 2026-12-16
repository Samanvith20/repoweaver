from pathlib import Path

import chromadb
from dotenv import load_dotenv
from rich.console import Console
from rich.prompt import Prompt

from .config.config import config
from .context.indexers.semantic_chroma import index_codebase
from .llm.factory import get_embedder, get_llm
from .observability.logger import get_logger
from .agent.orchestrator import handle_query

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)

console = Console()
logger = get_logger(__name__)


def get_or_create_index() -> chromadb.Collection:
    """Load the existing index or create it by indexing the current directory."""
    chroma_config = config["vector_store"]["chromadb"]
    chroma_client = chromadb.PersistentClient(
        path=chroma_config["persist_directory"]
    )
    collection = chroma_client.get_or_create_collection(
        name=chroma_config["collection_name"]
    )

    if collection.count() > 0:
        logger.info(f"Loaded existing index with {collection.count()} chunks")
        console.print(
            f"[dim]Loaded existing index — {collection.count()} chunks[/dim]"
        )
        return collection

    repo_path = str(Path.cwd())
    logger.info(f"Indexing repo: {repo_path}")
    console.print(f"[dim]Indexing {repo_path}...[/dim]")
    return index_codebase(repo_path)


def show_semantic_index(collection: chromadb.Collection) -> None:
    """Display documents and metadata stored in the ChromaDB collection."""
    results = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )
    console.print(
        f"\n[bold]Semantic Index — {collection.count()} chunks[/bold]\n"
    )

    for index, (document, metadata, embedding) in enumerate(zip(
        results["documents"],
        results["metadatas"],
        results["embeddings"],
    )):
        preview = ", ".join(f"{value:.4f}" for value in embedding[:5])
        console.print(
            f"[bold cyan]── Chunk {index + 1} ──────────────────────────[/bold cyan]"
        )
        console.print(f" File: {metadata['source']}")
        console.print(
            f" Name: {metadata['name']} ({metadata['type']})"
        )
        console.print(
            f" Lines: {metadata['start_line']} - {metadata['end_line']}"
        )
        console.print(
            f" Embedding: [{preview}...] ({len(embedding)} dims)"
        )
        console.print(f" Code:\n[dim]{document[:300]}[/dim]\n")


def initialize():
    """Bootstrap the LLM, embedder, and semantic index."""
    llm = get_llm()
    embedder = get_embedder()

    console.print(
        f"[dim]LLM: {config['llm']['provider']} / "
        f"{config['llm']['model']}[/dim]"
    )
    console.print(
        f"[dim]Embedder: {config['embeddings']['provider']} / "
        f"{config['embeddings']['model']}[/dim]"
    )

    collection = get_or_create_index()
    console.print(
        f"[green]✓ Ready — {collection.count()} chunks indexed[/green]\n"
    )
    return llm, embedder, collection


def run():
    logger.info("Starting RepoWeaver")
    console.print(
        "\n[bold blue]RepoWeaver[/bold blue] — RAG-powered code assistant"
    )

    _llm, _embedder, collection = initialize()
    console.print("Type [bold]'exit'[/bold] or [bold]'quit'[/bold] to stop\n")

    while True:
        user_input = Prompt.ask("[bold green]>[/bold green]")

        if not user_input.strip():
            continue

        if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
            logger.info("Shutting down")
            console.print("[dim]Goodbye![/dim]")
            break

        if user_input.startswith("/ask "):
            question = user_input.removeprefix("/ask ").strip()
            if not question:
                console.print("[yellow]Usage: /ask <question>[/yellow]")
                continue

            logger.info(f"Ask command received: {question}")
            console.print(f"[dim]Searching for: {question}...[/dim]")
            try:
                answer = handle_query(question)
                console.print(answer)
            except RuntimeError as error:
                console.print(f"[yellow]{error}[/yellow]")
            continue

        if user_input == "/show_semantic_index":
            logger.info("Showing semantic index")
            show_semantic_index(collection)
            continue

        logger.warning(f"Unknown command received: {user_input}")
        console.print("[yellow]Unknown command. Try:[/yellow]")
        console.print(" [bold]/ask <question>[/bold] — ask a question about the codebase")
        console.print(
            " [bold]/show_semantic_index[/bold] — show all indexed chunks"
        )


if __name__ == "__main__":
    run()