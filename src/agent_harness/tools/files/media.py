"""Describe local images using an online vision model."""

import asyncio
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from agent_harness.agent.policy import IMAGE_DESCRIPTION_PROMPT
from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.library.result import Err, Result
from agent_harness.llm import ImageRequest, ModelClient


class ImageReaderTool(Tool):
    """Convert images to PNG and describe them through an injected model client."""

    def __init__(
        self,
        model_client: ModelClient,
    ) -> None:
        """Configure the image description dependency.

        Args:
            model_client: Caller-owned client configured with an image-capable model.
        """
        self._model_client: ModelClient = model_client

    @property
    def definition(self) -> ToolDefinition:
        """Return the media reader's tool definition.

        Returns:
            The image reader's name, description, and arguments.
        """
        return ToolDefinition(
            name="media_reader",
            description=(
                "Read a local image and return an online model's description, "
                "including visible text. Supports formats decodable by Pillow, "
                "regardless of file extension. Uses the first frame/page only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Path to the local image file.",
                    },
                },
                "required": ["file_path"],
                "additionalProperties": False,
            },
        )

    async def execute(self, **kwargs: Any) -> str:
        """Send the image's first frame to the model and return its description.

        Args:
            **kwargs: Tool arguments containing exactly one file_path string.

        Returns:
            The model's description of the image.

        Raises:
            TypeError: If required arguments are missing or extra arguments supplied.
            FileNotFoundError: If file_path does not point to a file.
            ValueError: If the path is invalid or the image cannot be decoded.
            RuntimeError: If the model request fails or returns no description.
        """
        if set(kwargs) != {"file_path"}:
            raise TypeError("media_reader expects exactly one argument: file_path.")
        file_path: object = kwargs["file_path"]
        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("File path must be nonempty text.")
        path: Path = Path(file_path)
        request: ImageRequest = await asyncio.to_thread(self._read_image, path)
        result: Result[str, str] = await self._model_client.read_image(request)
        if isinstance(result, Err):
            raise RuntimeError(f"Image description failed: {result.error}")
        return result.value

    @staticmethod
    def _read_image(path: Path) -> ImageRequest:
        """Decode an image's first frame and encode it as PNG.

        Args:
            path: Local image file to read.

        Returns:
            Normalized PNG bytes ready for an image-capable model.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the image cannot be decoded.
        """
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        try:
            image: Image.Image
            with Image.open(path) as image:
                normalized: Image.Image = ImageOps.exif_transpose(image).convert("RGBA")
                with normalized, BytesIO() as buffer:
                    normalized.save(buffer, format="PNG")
                    return ImageRequest(
                        data=buffer.getvalue(),
                        prompt=IMAGE_DESCRIPTION_PROMPT,
                    )
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f"Cannot decode image: {path}") from error
