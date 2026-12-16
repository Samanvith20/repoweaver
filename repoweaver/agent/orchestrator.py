from ..observability.logger import get_logger
from .factory import build_agent

logger = get_logger(__name__)


def handle_query(question: str) -> str:
    """Build the agent and handle one user question(How a query is handled)."""
    logger.info(f"Handling query: {question}")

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
