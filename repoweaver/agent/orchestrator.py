from ..observability.logger import get_logger

logger = get_logger(__name__)


async def handle_query(agent, question: str, session_id: str) -> str:
    """Run a question through the prepared agent in the selected session."""
    logger.info(f"Handling query: {question}")
    response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": session_id}},
    )

    messages = response.get("messages", [])
    if messages:
        content = messages[-1].content
        if isinstance(content, str):
            return content

    return str(response)
