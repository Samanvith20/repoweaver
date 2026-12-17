from langchain.tools import tool

from ..context.retrievers.factory import get_retriever
from ..observability.logger import get_logger

logger = get_logger(__name__)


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