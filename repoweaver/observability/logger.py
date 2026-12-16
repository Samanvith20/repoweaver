import logging


# Suppress noisy third-party library logs while preserving application debug logs.
logging.basicConfig(
	level=logging.WARNING,
	format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def get_logger(name: str) -> logging.Logger:
	logger = logging.getLogger(name)
	logger.setLevel(logging.DEBUG)
	return logger