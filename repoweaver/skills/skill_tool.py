from __future__ import annotations

from pathlib import Path

from langchain.tools import tool

from repoweaver.config.config import config
from repoweaver.observability.logger import get_logger
from repoweaver.skills.registry import SkillNotFoundError, SkillRegistry

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Singleton registry
# ---------------------------------------------------------------------------
# One SkillRegistry instance is shared for the entire process lifetime.
# It is created lazily on the first call to get_registry() - not at import time -
# so that Path.cwd() resolves to the target project directory, not the
# repoweaver package directory.
#
# State transitions:
#   None --(first call to get_registry())--> SkillRegistry (loaded)
#                                                |
#                     all subsequent calls return this same instance
# ---------------------------------------------------------------------------
_registry: SkillRegistry | None = None


def get_registry() -> SkillRegistry:
    """
    Return the process-wide SkillRegistry, building it on first call.

    skills_dir resolution order:
        1. Read "skills.skills_dir" from config.yaml -> e.g. ".repoweaver/skills"
        2. Resolve relative to Path.cwd() -> the target project root
    """
    global _registry
    if _registry is None:
        skills_dir = Path.cwd() / config.get("skills", {}).get(
            "skills_dir",
            ".repoweaver/skills",
        )
        _registry = SkillRegistry(skills_dir)
        _registry.load()
        logger.info(f"SkillRegistry initialized from: {skills_dir}")
    return _registry


# ---------------------------------------------------------------------------
# Called by factory.py at agent build time (not a tool - plain function)
# ---------------------------------------------------------------------------
def build_skills_prompt() -> str:
    """
    Trigger registry initialization and return the metadata-only prompt snippet.
    This is called once inside build_agent() in factory.py and its return value
    is appended to SYSTEM_PROMPT before the agent is created.
    """
    return get_registry().build_skills_prompt()


# ---------------------------------------------------------------------------
# The agent-callable tool (registered in factory.py tools list)
# ---------------------------------------------------------------------------
@tool
def load_skill(name: str) -> str:
    """
    Load the full instructions for a skill by name.
    Call this when the user's request matches one of the skills listed in your system prompt.
    Returns the skill's step-by-step instructions and lists any available support files
    (scripts, templates, resources) that you can read using the read_file tool.
    """
    # Three-tier disclosure for a single query:
    #   Tier 1 - system prompt: name + description (always present, ~5 tokens/skill)
    #   Tier 2 - this tool call: full SKILL.md body (loaded on demand)
    #   Tier 3 - read_file(): individual support files (only if skill instructions say to)
    logger.info(f"Tool called: load_skill('{name}')")
    try:
        return get_registry().load_skill(name)
    except SkillNotFoundError as e:
        return str(e)
