from ..config.config import config
from ..memory.session import get_current_session
from ..memory.short_term import get_checkpointer
from ..observability.logger import get_logger
from .factory import build_agent

logger = get_logger(__name__)


def handle_query(question: str) -> str:
    """Run one query, resuming the configured short-term conversation."""
    logger.info(f"Handling query: {question}")

    if config.get("memory", {}).get("enabled", True):
        session_id = get_current_session()
        with get_checkpointer() as checkpointer:
            agent = build_agent(checkpointer=checkpointer)
            response = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={"configurable": {"thread_id": session_id}},
            )
    else:
        agent = build_agent()
        response = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}
        )

    messages = response.get("messages", [])
    if messages:
        content = messages[-1].content
        if isinstance(content, str):
            return content

    return str(response)
