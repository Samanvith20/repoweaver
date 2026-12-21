from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.prompt import Prompt

from .agent.orchestrator import handle_query
from .config.config import config
from .context.indexers.factory import get_index_inspector, get_indexer
from .llm.factory import get_embedder, get_llm
from .memory.session import get_current_session, new_session
from .observability.logger import get_logger

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)

console = Console()
logger = get_logger(__name__)


def get_or_create_index():
    """Use the configured vector-store indexer for the current repository."""
    repo_path = str(Path.cwd())
    logger.info(f"Indexing/checking repository: {repo_path}")
    console.print(f"[dim]Checking index for {repo_path}...[/dim]")
    return get_indexer()(repo_path)


def initialize():
    """Load provider clients and initialize the configured vector index."""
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

    index = get_or_create_index()
    console.print("[green]Ready[/green]\n")
    return llm, embedder, index


def run():
    logger.info("Starting RepoWeaver")
    console.print("\n[bold blue]RepoWeaver[/bold blue] — RAG-powered code assistant")

    _llm, _embedder, index = initialize()
    console.print("Type [bold]/exit[/bold] or [bold]/quit[/bold] to stop\n")
    if config.get("memory", {}).get("enabled", True):
        console.print(f"[dim]Memory session: {get_current_session()}[/dim]")

    while True:
        user_input = Prompt.ask("[bold green]>[/bold green]").strip()
        if not user_input:
            continue

        if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
            logger.info("Shutting down")
            console.print("[dim]Goodbye![/dim]")
            break

        if user_input == "/session":
            console.print(f"[dim]Memory session: {get_current_session()}[/dim]")
            continue

        if user_input == "/new_session":
            session_id = new_session()
            console.print(f"[green]Started fresh memory session: {session_id}[/green]")
            continue

        if user_input.startswith("/ask "):
            question = user_input.removeprefix("/ask ").strip()
            if not question:
                console.print("[yellow]Usage: /ask <question>[/yellow]")
                continue

            logger.info(f"Ask command received: {question}")
            console.print(f"[dim]Searching for: {question}...[/dim]")
            try:
                console.print(handle_query(question))
            except (RuntimeError, ValueError) as error:
                logger.exception("Question handling failed")
                console.print(f"[red]{error}[/red]")
            continue

        if user_input == "/show_semantic_index":
            get_index_inspector()(index)
            continue

        console.print(
            "[yellow]Commands: /ask <question>, /show_semantic_index, "
            "/session, /new_session, /exit[/yellow]"
        )


if __name__ == "__main__":
    run()
