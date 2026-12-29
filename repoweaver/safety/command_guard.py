import re

from rich.console import Console
from rich.prompt import Prompt

from ..observability.logger import get_logger

logger = get_logger(__name__)
console = Console()

# Patterns that should never be executed automatically or via confirmation.
BLOCKED_PATTERNS = [
    re.compile(r"\brm\s+-[^\n]*([rR][^\n]*f|f[^\n]*[rR])[^\n]*\s+(/\*?|~|\$HOME)(?=\s|$)"),
    re.compile(r"\bmkfs(\.\w+)?\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;"),
    re.compile(r"\b(shutdown|reboot|poweroff|halt)\b"),
]

_always_allow_session = False


def is_blocked_command(command: str) -> str | None:
    """Return a reason string if the command matches a dangerous pattern."""
    for pattern in BLOCKED_PATTERNS:
        if pattern.search(command):
            return f"Blocked dangerous command pattern: {pattern.pattern}"
    return None


def authorize_command(command: str) -> tuple[bool, str]:
    """Validate a shell command and ask the user for confirmation."""
    global _always_allow_session

    stripped = command.strip()
    if not stripped:
        return False, "Command cannot be empty."

    blocked_reason = is_blocked_command(stripped)
    if blocked_reason:
        logger.warning(f"Command blocked: {stripped} ({blocked_reason})")
        return False, blocked_reason

    if _always_allow_session:
        return True, "Approved (session)"

    console.print(f"\n[bold yellow]Run command?[/bold yellow] [cyan]{stripped}[/cyan]")
    choice = Prompt.ask(
        "Allow? ([bold]y[/bold]=yes, [bold]n[/bold]=no, [bold]a[/bold]=always this session)",
        choices=["y", "n", "a"],
        default="n",
    ).lower()

    if choice == "a":
        _always_allow_session = True
        logger.info("User enabled always-allow for shell commands this session")
        return True, "Approved (session)"
    if choice == "y":
        return True, "Approved"

    logger.info(f"User denied command: {stripped}")
    return False, "Denied by user."
