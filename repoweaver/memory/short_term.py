from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver

from ..config.config import config
from ..observability.logger import get_logger

logger = get_logger(__name__)
 

@contextmanager
def get_checkpointer() -> Iterator[SqliteSaver]:
    """Open and initialize the SQLite saver for one agent invocation."""
    memory_config = config.get("memory", {})
    if not memory_config.get("enabled", True):
        raise RuntimeError("Short-term memory is disabled in config.yaml")

    db_path = Path(memory_config["db_path"]).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Opening SQLite checkpointer at {db_path}")

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        checkpointer.setup()
        yield checkpointer


def get_summarization_middleware(model) -> SummarizationMiddleware:
    """Build token-triggered conversation summarization from YAML settings."""
    memory_config = config.get("memory", {})
    summarize_at_tokens = int(memory_config.get("summarize_at_tokens", 4000))
    keep_last_messages = int(memory_config.get("keep_last_messages", 20))
    if summarize_at_tokens <= 0:
        raise ValueError("memory.summarize_at_tokens must be positive")
    if keep_last_messages < 0:
        raise ValueError("memory.keep_last_messages cannot be negative")

    return SummarizationMiddleware(
        model=model,
        trigger=("tokens", summarize_at_tokens),
        keep=("messages", keep_last_messages),
    )
