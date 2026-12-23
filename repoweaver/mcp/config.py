import json
import os
import re
from typing import Any
from pathlib import Path

from ..config.config import config

_ENV_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve_environment(value: Any) -> Any:
    builtin_vars = {"CWD": str(Path.cwd())}

    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            variable = match.group(1)
            resolved = os.getenv(variable)
            if resolved is None:
                resolved = builtin_vars.get(variable)
            if resolved is None:
                raise ValueError(
                    f"MCP configuration requires environment variable {variable}"
                )
            return resolved

        return _ENV_VARIABLE.sub(replace, value)
    if isinstance(value, list):
        return [_resolve_environment(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _resolve_environment(item)
            for key, item in value.items()
        }
    return value


def load_mcp_server_configs() -> dict[str, dict[str, Any]]:
    """Load enabled MCP server settings and resolve environment placeholders."""
    mcp_config = config.get("mcp", {})
    if not mcp_config.get("enabled", False):
        return {}

    config_file = mcp_config.get("config_file")
    if config_file:
        path = Path(config_file)
        if not path.is_absolute():
            path = Path(__file__).parent.parent / path
        raw_config = json.loads(path.read_text(encoding="utf-8"))
        servers = raw_config.get("mcp_servers", raw_config.get("servers", {}))
    else:
        servers = mcp_config.get("servers", {})

    if not isinstance(servers, dict):
        raise ValueError("mcp.servers must be a mapping of server names to settings")

    return _resolve_environment(servers)
