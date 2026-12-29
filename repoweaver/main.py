import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from .agent.factory import build_agent
from .agent.orchestrator import handle_query
from .config.config import config
from .context.indexers.factory import get_index_inspector, get_indexer
from .llm.factory import get_embedder, get_llm
from .memory.session import get_current_session, new_session, switch_session
from .observability.logger import get_logger
from .planner.orchestrator import handle_plan_command
from .planner.status import show_task_status

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)

console = Console()
logger = get_logger(__name__)

COMMANDS = [
    ("/ask <question>", "Ask about code, debug, or make quick single-step edits"),
    ("/plan <goal>", "Break a larger feature into tasks, approve, and execute step-by-step"),
    ("/task_status", "Show progress, retries, and errors for the current /plan project"),
    ("/show_index", "Inspect indexed code chunks stored in the vector database"),
    ("/new_session", "Start a fresh conversation memory thread"),
    ("/switch <id>", "Resume an earlier conversation thread by session ID"),
    ("/session", "Display the current active session ID"),
    ("/help", "Show this command reference"),
    ("/exit, /quit", "Exit RepoWeaver"),
]


def print_commands_help() -> None:
    """Display available REPL commands and when to use each one."""
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Command", style="bold", width=18)
    table.add_column("When to use")
    for cmd, desc in COMMANDS:
        table.add_row(cmd, desc)
    console.print(table)
    console.print()


def get_or_create_index():
    """Use the configured indexer to prepare the current repository."""
    repo_path = str(Path.cwd())
    logger.info(f"Checking index for: {repo_path}")
    console.print(f"[dim]Checking index for {repo_path}...[/dim]")
    return get_indexer()(repo_path)


async def initialize(checkpointer):
    """Initialize provider clients, index, agent, and active session."""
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
    agent = await build_agent(checkpointer=checkpointer)
    session_id = get_current_session()
    console.print(f"[dim]Session: {session_id}[/dim]")
    console.print("[green]Ready[/green]\n")
    return llm, embedder, index, agent, session_id


async def _run_async():
    logger.info("Starting RepoWeaver")
    console.print("\n[bold blue]RepoWeaver[/bold blue] — RAG-powered code assistant")

    db_path = Path(config["memory"]["db_path"]).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        await checkpointer.setup()
        _, _, index, agent, session_id = await initialize(checkpointer)
        print_commands_help()

        while True:
            user_input = Prompt.ask("[bold green]>[/bold green]").strip()
            if not user_input:
                continue

            if user_input.lower() in ("/exit", "/quit"):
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
                    response = await handle_query(agent, question, session_id)
                    console.print(response)
                except Exception as error:
                    logger.exception("Question handling failed")
                    console.print(f"[red]{error}[/red]")
                continue

            if user_input == "/new_session":
                session_id = new_session()
                console.print(f"[green]New session started: {session_id}[/green]")
                continue

            if user_input.startswith("/switch "):
                target_session = user_input.removeprefix("/switch ").strip()
                try:
                    session_id = switch_session(target_session)
                    console.print(f"[green]Switched to session: {session_id}[/green]")
                except ValueError as error:
                    console.print(f"[red]{error}[/red]")
                continue

            if user_input == "/session":
                console.print(f"[dim]Current session: {session_id}[/dim]")
                continue

            if user_input.startswith("/plan"):
                goal = user_input.removeprefix("/plan").strip()
                if not goal:
                    console.print("[yellow]Usage: /plan <goal>[/yellow]")
                    continue

                logger.info(f"Plan command received: {goal}")
                try:
                    await handle_plan_command(goal)
                except Exception as error:
                    logger.exception("Plan execution failed")
                    console.print(f"[red]{error}[/red]")
                continue

            if user_input == "/task_status":
                show_task_status()
                continue

            if user_input == "/show_index":
                get_index_inspector()(index)
                continue

            if user_input == "/help":
                print_commands_help()
                continue

            console.print("[yellow]Unknown command. Available commands:[/yellow]")
            print_commands_help()


def run():
    asyncio.run(_run_async())


if __name__ == "__main__":
    run()
