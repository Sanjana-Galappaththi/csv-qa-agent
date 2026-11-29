"""CSV question-answering agent: an LLM writes pandas code, we run it safely and check it."""

from .agent import AgentAnswer, CSVAgent
from .llm import AnthropicClient, DemoClient, LLMClient, OllamaClient, make_client

__all__ = ["CSVAgent", "AgentAnswer", "AnthropicClient", "OllamaClient", "DemoClient", "LLMClient", "make_client"]
__version__ = "1.0.0"
