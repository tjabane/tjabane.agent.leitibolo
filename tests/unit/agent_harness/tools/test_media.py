"""Test media reading through an injected provider-independent client."""

import asyncio
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from agent_harness.agent import ToolLoopAgent as Agent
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
from agent_harness.tools.files import ImageReaderTool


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


class ImageReaderToolTests(unittest.IsolatedAsyncioTestCase):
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
                tool: ImageReaderTool = ImageReaderTool(client)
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
                await ImageReaderTool(client).execute(file_path=str(path))
            self.assertEqual(client.requests, [])

    async def test_missing_file_and_invalid_arguments(self) -> None:
        directory: str
        tool: ImageReaderTool = ImageReaderTool(FakeModelClient())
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
            tool: ImageReaderTool = ImageReaderTool(client)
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
            agent: Agent = Agent("", FakeModelClient(), [ImageReaderTool(vision)])
            outcomes: list[ToolResult] = await agent._execute_tool_calls(
                [ToolCall("image", "media_reader", {"file_path": str(path)})]
            )
            self.assertEqual(outcomes[0].outcome, Ok("A red image."))
            self.assertIs(vision.loop, asyncio.get_running_loop())

    async def test_custom_prompt_overrides_default_and_rejects_blank(self) -> None:
        """Forward a caller-supplied prompt and reject blank prompt strings."""
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "board.png"
            image: Image.Image
            with Image.new("RGB", (4, 4), "blue") as image:
                image.save(path)
            client: FakeModelClient = FakeModelClient()
            tool: ImageReaderTool = ImageReaderTool(client)
            await tool.execute(file_path=str(path), prompt="List chess pieces.")
            self.assertEqual(client.requests[0].prompt, "List chess pieces.")
            with self.assertRaises(ValueError):
                await tool.execute(file_path=str(path), prompt="   ")

    async def test_reads_image_from_stateful_sandbox_session(self) -> None:
        """Fall back to the stateful E2B sandbox when the path is not local."""
        from collections.abc import Iterator
        from contextlib import contextmanager
        from unittest.mock import MagicMock

        buffer: BytesIO = BytesIO()
        image: Image.Image
        with Image.new("RGB", (6, 4), "green") as image:
            image.save(buffer, format="PNG")
        png_bytes: bytes = buffer.getvalue()

        fake_sandbox: MagicMock = MagicMock()
        fake_sandbox.files.read.return_value = png_bytes

        class FakeSession:
            stateful: bool = True

            @contextmanager
            def acquire(self) -> Iterator[MagicMock]:
                yield fake_sandbox

        client: FakeModelClient = FakeModelClient()
        tool: ImageReaderTool = ImageReaderTool(
            client, session=FakeSession()  # type: ignore[arg-type]
        )
        result: str = await tool.execute(
            file_path="/home/user/crop.png", prompt="Read cropped fraction."
        )
        self.assertEqual(result, "A red image.")
        fake_sandbox.files.read.assert_called_once_with(
            "/home/user/crop.png", format="bytes"
        )
        self.assertEqual(client.requests[0].prompt, "Read cropped fraction.")
        self.assertIn("sandbox", tool.definition.description)
