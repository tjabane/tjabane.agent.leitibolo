"""Async interface implemented by each LLM provider client."""

from abc import ABC, abstractmethod

from .types import ModelRequest, ModelResponse


class ModelClient(ABC):
    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response without executing tools or modifying context."""
        ...
