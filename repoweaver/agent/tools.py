import subprocess
from pathlib import Path

from langchain.tools import tool

from ..context.retrievers.factory import get_retriever
from ..observability.logger import get_logger
from ..safety.command_guard import authorize_command

logger = get_logger(__name__)

MAX_COMMAND_OUTPUT_CHARS = 8000
DEFAULT_COMMAND_TIMEOUT_SECONDS = 60


@tool
def search_codebase(query: str) -> str:
    """Search the codebase for relevant classes, functions, or logic."""
    logger.info(f"Tool called: search_codebase with query: {query}")

    chunks = get_retriever()(query, k=5)
    if not chunks:
        return "No relevant code found."

    results = []
    for chunk in chunks:
        parent = chunk.get("parent_name")
        parent_line = f"Parent: {parent}\n" if parent else ""
        results.append(
            f"File: {chunk['source']} "
            f"(lines {chunk['start_line']}-{chunk['end_line']})\n"
            f"Type: {chunk['type']} - {chunk['name']}\n"
            f"{parent_line}"
            f"Distance: {chunk['distance']:.4f}\n"
            f"Code:\n{chunk['content']}\n"
        )

    return "\n---\n".join(results)


def _truncate_output(text: str, limit: int = MAX_COMMAND_OUTPUT_CHARS) -> str:
    """Trim oversized command output so it fits comfortably in model context."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [truncated {len(text) - limit} characters]"


@tool
def run_command(command: str) -> str:
    """Execute a shell command in the current project directory.

    Use this tool when you need to run code, tests, linters, git commands,
    package/build tools, or scripts (for example: pytest, python script.py,
    git diff, npm test, or generating PDF/DOCX files via Python libraries).
    Do NOT use this for searching code when search_codebase or MCP file tools
    are sufficient. Every command requires user confirmation before running.
    """
    logger.info(f"Tool called: run_command with command: {command}")

    allowed, reason = authorize_command(command)
    if not allowed:
        return f"Command not executed: {reason}"

    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(Path.cwd()),
            capture_output=True,
            text=True,
            timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return (
            f"Command timed out after {DEFAULT_COMMAND_TIMEOUT_SECONDS} seconds: "
            f"{command}"
        )
    except OSError as error:
        return f"Failed to execute command: {error}"

    stdout = _truncate_output(completed.stdout.strip())
    stderr = _truncate_output(completed.stderr.strip())
    parts = [f"Exit code: {completed.returncode}"]
    if stdout:
        parts.append(f"STDOUT:\n{stdout}")
    if stderr:
        parts.append(f"STDERR:\n{stderr}")
    if not stdout and not stderr:
        parts.append("(no output)")

    return "\n\n".join(parts)