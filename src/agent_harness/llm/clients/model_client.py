"""Async interface implemented by each LLM provider client."""

from abc import ABC, abstractmethod

from agent_harness.agent.messages import ModelMessage, ToolCall
from agent_harness.library.result import Err, Ok, Result

from ..types import ImageRequest, ModelRequest, ModelResponse, StopReason


class ModelClient(ABC):
    async def read_image(self, request: ImageRequest) -> Result[str, str]:
        """Describe an image using the configured provider's vision model.

        Args:
            request: Image bytes, MIME type, and description instructions.

        Returns:
            Description text or an error. Text-only clients return an unsupported
            operation error unless they override this method.
        """
        return Err("This model client does not support image input.")

    @abstractmethod
    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        """Generate a response without executing tools or modifying context."""
        ...


def image_description(result: Result[ModelResponse, str]) -> Result[str, str]:
    """Extract the description from an isolated vision response.

    Args:
        result: Normalized provider response or request error.

    Returns:
        Description text or a provider, stop-reason, or empty-response error.
    """
    if isinstance(result, Err):
        return result
    response: ModelResponse = result.value
    if response.stop_reason not in (StopReason.COMPLETED, StopReason.STOP_SEQUENCE):
        return Err(response.stop_reason.error_message)
    message: ModelMessage | ToolCall
    parts: list[str] = []
    for message in response.messages:
        if isinstance(message, ModelMessage) and message.content.strip():
            parts.append(message.content.strip())
    description: str = "\n".join(parts)
    if not description:
        return Err("The model returned no image description.")
    return Ok(description)
