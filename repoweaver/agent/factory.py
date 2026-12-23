from langchain.agents import create_agent

from ..config.config import config
from ..llm.factory import get_llm
from ..mcp.client import get_mcp_tools
from ..memory.short_term import get_summarization_middleware
from ..observability.logger import get_logger
from ..skills.skill_tool import build_skills_prompt, load_skill
from .tools import search_codebase

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a senior software engineer with deep knowledge of the codebase.
For codebase questions, use search_codebase before answering. Use any other
available tools when they are relevant to the user's request.
Reference specific file names, function names and line numbers in your answers.
If you cannot find the answer in the codebase, say so explicitly."""


async def build_agent(checkpointer=None):
    """Create the LangChain agent, optionally with persistent short-term memory."""
    llm = get_llm()
    mcp_tools=await get_mcp_tools() if config.get("mcp", {}).get("enabled", True) else []
    if llm is None:
        raise RuntimeError("LLM is unavailable; set the provider API key")

    skills_enabled = config.get("skills", {}).get("enabled", True)
    system_prompt = SYSTEM_PROMPT
    tools = [search_codebase, *mcp_tools]
    if skills_enabled:
        skills_prompt = build_skills_prompt()
        if skills_prompt:
            system_prompt = f"{SYSTEM_PROMPT}\n\n{skills_prompt}"
        tools = [search_codebase, load_skill, *mcp_tools]

    tool_names = [tool.name for tool in tools]
    if len(tool_names) != len(set(tool_names)):
        raise ValueError("Tool names must be unique; check configured MCP servers")
    middleware = []
    if config.get("memory", {}).get("enabled", True):
        middleware.append(get_summarization_middleware(llm))

    logger.info("Creating agent")

    return create_agent(
        llm,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware,
        checkpointer=checkpointer,
    )