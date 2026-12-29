from langchain.agents import create_agent

from ..config.config import config
from ..llm.factory import get_llm
from ..mcp.client import get_mcp_tools
from ..memory.short_term import get_summarization_middleware
from ..observability.logger import get_logger
from ..skills.skill_tool import build_skills_prompt, load_skill
from .tools import run_command, search_codebase

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are RepoWeaver, an autonomous software engineering agent working in the user's local workspace.

Core principles:
- Use your tools purposefully: rely on the descriptions of all available tools and skills to pick the right one for each step. Prefer local workspace tools for local code and files, and use external integrations only when the task calls for them.
- Act rather than just advise: when the user asks you to build, implement, fix, or refactor something, inspect the existing project and directly create or update the files instead of only pasting code snippets.
- Ground every response in observed facts: read relevant code before explaining or changing it, reference exact file paths, symbol names, and line numbers, and state clearly when something is missing or unverified.
- Debug and verify iteratively: when troubleshooting or after making changes, run relevant checks, tests, or commands to confirm everything works and resolve any errors you observe.
- Keep work clean and concise: follow existing codebase conventions, make minimal well-structured changes, and summarize what you did clearly."""


async def build_agent(checkpointer=None):
    """Create the LangChain agent, optionally with persistent short-term memory."""
    llm = get_llm()
    mcp_tools=await get_mcp_tools() if config.get("mcp", {}).get("enabled", True) else []
    if llm is None:
        raise RuntimeError("LLM is unavailable; set the provider API key")

    skills_enabled = config.get("skills", {}).get("enabled", True)
    system_prompt = SYSTEM_PROMPT
    tools = [search_codebase, run_command, *mcp_tools]
    if skills_enabled:
        skills_prompt = build_skills_prompt()
        if skills_prompt:
            system_prompt = f"{SYSTEM_PROMPT}\n\n{skills_prompt}"
        tools = [search_codebase, run_command, load_skill, *mcp_tools]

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