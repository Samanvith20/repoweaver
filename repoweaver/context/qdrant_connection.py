import os
from urllib.parse import urlparse

from ..config.config import config


def get_qdrant_connection_settings() -> tuple[str, str | None, str]:
    """Return the Qdrant URL, applicable API key, and collection name.

    Loopback Qdrant is treated as local and never receives an API key. Remote
    Qdrant endpoints require the environment variable configured in YAML.
    """
    qdrant_config = config["vector_store"]["qdrant"]
    url = os.getenv("QDRANT_URL") or qdrant_config["url"]
    collection_name = qdrant_config["collection_name"]
    hostname = (urlparse(url).hostname or "").lower()

    if hostname in {"localhost", "127.0.0.1", "::1"}:
        return url, None, collection_name

    api_key_env = qdrant_config.get("api_key_env", "QDRANT_API_KEY")
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(
            f"{api_key_env} is required when connecting to non-local Qdrant"
        )

    return url, api_key, collection_name
