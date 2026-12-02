"""Test media reading through an injected provider-independent client."""

import asyncio
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from agent_harness.agent.agent import Agent
from agent_harness.agent.messages import (
    ToolCall,
    ToolResult,
)
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import (
    ImageRequest,
    ModelClient,
    ModelRequest,
    ModelResponse,
)
from agent_harness.tools.files import MediaReaderTool


class FakeModelClient(ModelClient):
    """Record model requests and provide deterministic responses."""

    def __init__(self) -> None:
        self.requests: list[ImageRequest] = []
        self.result: Result[str, str] = Ok("A red image.")
        self.loop: asyncio.AbstractEventLoop | None = None

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        raise AssertionError("Image reading must not call conversation generation.")

    async def read_image(self, request: ImageRequest) -> Result[str, str]:
        self.requests.append(request)
        self.loop = asyncio.get_running_loop()
        return self.result


class MediaReaderToolTests(unittest.IsolatedAsyncioTestCase):
    """Verify image decoding and the shared model contract without SDK mocks."""

    async def test_formats_are_sent_as_png_regardless_of_extension(self) -> None:
        image_format: str
        directory: str
        for image_format in ("PNG", "JPEG", "BMP", "TIFF", "GIF", "WEBP"):
            with (
                self.subTest(image_format=image_format),
                TemporaryDirectory() as directory,
            ):
                path: Path = Path(directory) / "image.unknown"
                image: Image.Image
                with Image.new("RGB", (8, 6), "red") as image:
                    image.save(path, format=image_format)
                client: FakeModelClient = FakeModelClient()
                tool: MediaReaderTool = MediaReaderTool(client)
                self.assertEqual(
                    await tool.execute(file_path=str(path)), "A red image."
                )
                self.assertEqual(len(client.requests), 1)
                request: ImageRequest = client.requests[0]
                self.assertEqual(request.media_type, "image/png")
                self.assertIn("visible text", request.prompt)
                with Image.open(BytesIO(request.data)) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertEqual(image.size, (8, 6))

    async def test_invalid_image_does_not_contact_model(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "invalid.png"
            path.write_text("not an image", encoding="utf-8")
            client: FakeModelClient = FakeModelClient()
            with self.assertRaisesRegex(ValueError, "Cannot decode image"):
                await MediaReaderTool(client).execute(file_path=str(path))
            self.assertEqual(client.requests, [])

    async def test_missing_file_and_invalid_arguments(self) -> None:
        directory: str
        tool: MediaReaderTool = MediaReaderTool(FakeModelClient())
        with self.assertRaises(TypeError):
            await tool.execute()
        with self.assertRaises(TypeError):
            await tool.execute(file_path="image.png", extra=True)
        with self.assertRaises(ValueError):
            await tool.execute(file_path=" ")
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                await tool.execute(file_path=str(Path(directory) / "missing.png"))

    async def test_model_errors_are_reported(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "image.png"
            image: Image.Image
            with Image.new("RGB", (2, 2)) as image:
                image.save(path)
            client: FakeModelClient = FakeModelClient()
            tool: MediaReaderTool = MediaReaderTool(client)
            client.result = Err("Provider unavailable")
            with self.assertRaisesRegex(RuntimeError, "Provider unavailable"):
                await tool.execute(file_path=str(path))

    async def test_agent_awaits_media_tool_on_its_own_loop(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "image.png"
            image: Image.Image
            with Image.new("RGB", (2, 2)) as image:
                image.save(path)
            vision: FakeModelClient = FakeModelClient()
            agent: Agent = Agent("", FakeModelClient(), [MediaReaderTool(vision)])
            outcomes: list[ToolResult] = await agent._execute_tool_calls(
                [ToolCall("image", "media_reader", {"file_path": str(path)})]
            )
            self.assertEqual(outcomes[0].outcome, Ok("A red image."))
            self.assertIs(vision.loop, asyncio.get_running_loop())
