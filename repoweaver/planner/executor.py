from __future__ import annotations

import json

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from repoweaver.agent.tools import run_command, search_codebase
from repoweaver.config.config import config
from repoweaver.mcp.client import get_mcp_tools
from repoweaver.observability.logger import get_logger

logger = get_logger(__name__)

# Minimal tool capabilities per task type (least privilege per task).
_FS_TOOLS_BY_TYPE: dict[str, set[str]] = {
    "design": {"read_file", "write_file", "list_directory"},
    "implement": {"read_file", "write_file", "edit_file", "list_directory", "create_directory"},
    "test": {"read_file", "write_file", "edit_file", "list_directory"},
    "review": {"read_file", "write_file", "list_directory"},
    "integrate": {"read_file", "write_file", "edit_file", "list_directory", "create_directory"},
    "configure": {"read_file", "write_file", "list_directory", "get_file_info"},
}
_DEFAULT_FS_TOOLS = {"read_file", "write_file", "list_directory"}
_SHELL_TASK_TYPES = {"test", "integrate"}


def _select_tools_for_task(task_type: str, mcp_tools: list) -> list:
    """Pick the subset of workspace tools appropriate for a task type."""
    allowed_suffixes = _FS_TOOLS_BY_TYPE.get(task_type, _DEFAULT_FS_TOOLS)
    tools = [search_codebase]

    for tool in mcp_tools:
        if any(
            tool.name == suffix or tool.name.endswith(f"_{suffix}")
            for suffix in allowed_suffixes
        ):
            tools.append(tool)

    if task_type in _SHELL_TASK_TYPES:
        tools.append(run_command)

    return tools


def _parse_json_field(val) -> list:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return []
    return val or []


def _build_system_prompt(task: dict, dep_outputs: list[dict]) -> str:
    """
    Build a task-specific system prompt.
    dep_outputs — results from completed dependency tasks — are injected as
    "PRIOR TASK OUTPUTS" so the agent has memory of what was already built,
    without needing a shared checkpointer across tasks.
    """
    criteria_lines = "\n".join(
        f" - {c}" for c in _parse_json_field(task.get("acceptance_criteria"))
    )
    output_files = "\n".join(
        f" - {f}" for f in _parse_json_field(task.get("output_files"))
    )

    prior_context = ""
    if dep_outputs:
        parts = [
            f"[{dep['id']}] {dep['title']}\n{dep['result'] or '(no output recorded)'}"
            for dep in dep_outputs
        ]
        prior_context = (
            "\n\nPRIOR TASK OUTPUTS (from your dependencies):\n"
            + "\n\n".join(parts)
        )

    return f"""You are an expert software engineer executing a single well-defined task.
Be thorough and complete. Always write all files to disk before finishing.

TASK ID: {task['id']}
TASK TYPE: {task['task_type']}
TITLE: {task['title']}
DESCRIPTION:
{task['description']}

FILES TO PRODUCE:
{output_files or ' (none specified)'}

ACCEPTANCE CRITERIA (your output must satisfy ALL of these):
{criteria_lines or ' (none specified)'}{prior_context}

When done, summarise what you implemented in 3-5 bullet points.
Do NOT leave any implementation incomplete."""


# ------------------------------------------------------------------
# LLM-as-judge
# ------------------------------------------------------------------
class _JudgeVerdict(BaseModel):
    passed: bool
    score: int  # 0-10
    reason: str  # one sentence


_JUDGE_SYSTEM_PROMPT = """\
You are a code review judge. Given a task description, its acceptance criteria,
and the AI agent's output, decide whether the task was completed satisfactorily.

Score 0-10:
8-10 -> passed (all acceptance criteria met)
5-7  -> borderline (minor gaps, still usable)
0-4  -> failed (criteria not met, re-execution needed)

Set passed=true if score >= 6. One short sentence for reason."""


async def _judge_task(task: dict, agent_output: str) -> _JudgeVerdict:
    """
    Lightweight LLM-as-judge. Uses judge_model (cheaper) from config.
    Returns a structured verdict with passed/score/reason.
    """
    provider = config["llm"]["provider"]
    judge_model = config.get("llm", {}).get("judge_model", config["llm"]["model"])

    llm = init_chat_model(
        f"{provider}:{judge_model}",
        temperature=0,
        max_tokens=1000,
    )
    judge_agent = create_agent(
        llm,
        tools=[],
        system_prompt=_JUDGE_SYSTEM_PROMPT,
        response_format=_JudgeVerdict,
    )

    criteria = _parse_json_field(task.get("acceptance_criteria"))
    user_message = (
        f"TASK: {task['title']}\n"
        f"DESCRIPTION: {task['description']}\n"
        f"ACCEPTANCE CRITERIA: {json.dumps(criteria, indent=2)}\n"
        f"AGENT OUTPUT:\n{agent_output[:2000]}"
    )
    result = await judge_agent.ainvoke(
        {"messages": [{"role": "user", "content": user_message}]}
    )
    return result["structured_response"]


# ------------------------------------------------------------------
# Main entry point — called by orchestrator._execute()
# ------------------------------------------------------------------
async def run_subtask_agent(
    task: dict,
    dep_outputs: list[dict] | None = None,
    mcp_tools: list | None = None,
) -> str:
    """
    Build a fresh agent for a single task and invoke it.
    After the agent returns, an LLM judge verifies the output against
    acceptance_criteria. If it fails (score < 6), raises ValueError so
    the orchestrator's existing retry logic kicks in automatically.
    """
    provider = config["llm"]["provider"]
    model = config["llm"]["model"]

    llm = init_chat_model(f"{provider}:{model}", temperature=0, max_tokens=3000)
    if mcp_tools is None:
        mcp_tools = (
            await get_mcp_tools()
            if config.get("mcp", {}).get("enabled", True)
            else []
        )

    tools = _select_tools_for_task(task.get("task_type", ""), mcp_tools)
    system_prompt = _build_system_prompt(task, dep_outputs or [])

    logger.info(
        f"Building agent for task {task['id']} "
        f"(type={task['task_type']}, tools={[t.name for t in tools]})"
    )
    agent = create_agent(llm, tools=tools, system_prompt=system_prompt)

    user_message = (
        f"{task['description']}\n"
        "The project directory may be empty — there may be no existing code to read.\n"
        "Create all required output files on disk using your file-writing tools.\n"
        "Do not spend time listing directories unnecessarily; write the output files directly."
    )

    final_state = None
    async for step in agent.astream(
        {"messages": [{"role": "user", "content": user_message}]},
        stream_mode="values",
    ):
        last_msg = step["messages"][-1]
        kind = type(last_msg).__name__
        tool_calls = getattr(last_msg, "tool_calls", None)
        if tool_calls:
            logger.info(
                f"Task {task['id']} -> {kind} calling tools: "
                f"{[tc['name'] for tc in tool_calls]}"
            )
        else:
            preview = str(getattr(last_msg, "content", ""))[:200]
            logger.info(f"Task {task['id']} -> {kind}: {preview}")
        final_state = step

    output = ""
    if final_state:
        for msg in reversed(final_state["messages"]):
            if type(msg).__name__ == "AIMessage":
                content = getattr(msg, "content", "")
                if isinstance(content, list):
                    content = " ".join(
                        b.get("text", "") for b in content if isinstance(b, dict)
                    )
                if content.strip():
                    output = content
                    break

    if not output.strip():
        raise ValueError(
            "Agent returned empty output — it did not write any files or produce a summary"
        )

    logger.info(f"Task {task['id']} agent returned {len(output)} chars")

    # LLM-as-judge
    verdict = await _judge_task(task, output)
    logger.info(
        f"Judge verdict for {task['id']}: score={verdict.score}, "
        f"passed={verdict.passed}, reason={verdict.reason}"
    )
    if not verdict.passed:
        raise ValueError(
            f"Judge rejected output (score={verdict.score}/10): {verdict.reason}"
        )

    return output
