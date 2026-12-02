"""Async interface implemented by each LLM provider client."""

from abc import ABC, abstractmethod

from agent_harness.library.result import Result

from ..types import ModelRequest, ModelResponse


class ModelClient(ABC):
    @abstractmethod
    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        """Generate a response without executing tools or modifying context."""
        ...
