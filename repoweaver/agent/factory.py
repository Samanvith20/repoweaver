from langchain.agents import create_agent

from ..llm.factory import get_llm
from ..observability.logger import get_logger
from .tools import search_codebase

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a senior software engineer with deep knowledge of the codebase.
Always use the search_codebase tool before answering any question.
Reference specific file names, function names and line numbers in your answers.
If you cannot find the answer in the codebase, say so explicitly."""


def build_agent():
    """Create and return a LangChain agent."""
    llm = get_llm()
    if llm is None:
        raise RuntimeError("LLM is unavailable; set the provider API key")

    tools = [search_codebase]
    logger.info("Creating agent")

    return create_agent(
        llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )