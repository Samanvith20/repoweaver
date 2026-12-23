from langchain_mcp_adapters.client import MultiServerMCPClient
from ..observability.logger import get_logger
from .config import load_mcp_server_configs

logger = get_logger(__name__)


async def get_mcp_tools() -> list:
	"""Connect to configured MCP servers and return their tools."""
	configs = load_mcp_server_configs()
	logger.info(f"Connecting to MCP servers: {list(configs.keys())}")
	client = MultiServerMCPClient(configs)
	tools = await client.get_tools()
	logger.info(f"Loaded {len(tools)} tools from MCP servers")
	return tools