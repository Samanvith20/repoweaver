from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent

from ..observability.logger import get_logger
from .config import load_mcp_server_configs

logger = get_logger(__name__)


async def _handle_mcp_tool_error(request, handler):
	"""Return MCP errors to the agent as tool results instead of crashing."""
	try:
		return await handler(request)
	except McpError as error:
		logger.warning(
			f"MCP tool '{request.name}' on server '{request.server_name}' "
			f"failed: {error}"
		)
		return CallToolResult(
			content=[
				TextContent(
					type="text",
					text=f"MCP tool '{request.name}' error: {error}",
				)
			],
			isError=True,
		)


async def get_mcp_tools() -> list:
	"""Connect to configured MCP servers and return their tools."""
	configs = load_mcp_server_configs()
	logger.info(f"Connecting to MCP servers: {list(configs.keys())}")
	client = MultiServerMCPClient(
		configs,
		tool_interceptors=[_handle_mcp_tool_error],
		tool_name_prefix=True,
	)
	tools = await client.get_tools()
	logger.info(f"Loaded {len(tools)} tools from MCP servers")
	return tools
