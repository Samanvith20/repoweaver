import os

from ..config.config import config
from ..observability.logger import get_logger


logger = get_logger(__name__)


def get_llm():
	"""Return the right LangChain LLM based on config."""
	provider = config["llm"]["provider"]
	model = config["llm"]["model"]
	temperature = config["llm"].get("temperature", 0.1)
	logger.info(f"Using LLM provider: {provider}, model: {model}")
	if provider == "anthropic":
		if not os.getenv("ANTHROPIC_API_KEY"):
			logger.warning("ANTHROPIC_API_KEY is not set; LLM is unavailable")
			return None

		from langchain_anthropic import ChatAnthropic

		return ChatAnthropic(model=model, temperature=temperature)
	if not os.getenv("OPENAI_API_KEY"):
		logger.warning("OPENAI_API_KEY is not set; LLM is unavailable")
		return None

	from langchain_openai import ChatOpenAI

	return ChatOpenAI(model=model, temperature=temperature)


def get_embedder():
	"""Return the right LangChain embedder based on config."""
	provider = config["embeddings"]["provider"]
	model = config["embeddings"]["model"]
	logger.info(f"Using embeddings provider: {provider}, model: {model}")
	if provider == "huggingface":
		from langchain_huggingface import HuggingFaceEmbeddings

		return HuggingFaceEmbeddings(model_name=model)
	if not os.getenv("OPENAI_API_KEY"):
		logger.warning("OPENAI_API_KEY is not set; embeddings are unavailable")
		return None

	from langchain_openai import OpenAIEmbeddings

	return OpenAIEmbeddings(model=model)