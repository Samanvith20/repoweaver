import uuid
from pathlib import Path

from ..config.config import config
from ..observability.logger import get_logger

logger = get_logger(__name__)


def _session_file() -> Path:
    """Return the file that stores the active conversation thread ID."""
    database_path = Path(config["memory"]["db_path"])
    return database_path.parent / "current_session"


def get_current_session() -> str:
    """Return the active thread ID, creating a new one when none is saved."""
    session_file = _session_file()
    if session_file.exists():
        session_id = session_file.read_text(encoding="utf-8").strip()
        if session_id:
            logger.info(f"Resuming session: {session_id}")
            return session_id

    return new_session()


def new_session() -> str:
    """Create and persist a new conversation thread ID."""
    session_id = str(uuid.uuid4())
    session_file = _session_file()
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text(session_id, encoding="utf-8")
    logger.info(f"Started new session: {session_id}")
    return session_id


def switch_session(session_id: str) -> str:
    """Set the active conversation thread ID."""
    session_id = session_id.strip()
    if not session_id:
        raise ValueError("session_id cannot be empty")

    session_file = _session_file()
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text(session_id, encoding="utf-8")
    logger.info(f"Switched to session: {session_id}")
    return session_id
