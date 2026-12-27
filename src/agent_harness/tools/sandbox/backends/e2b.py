"""E2B cloud sandbox backend implementing the SandboxSession contract."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from e2b import SandboxUnreachableException, TimeoutException
from e2b_code_interpreter import Execution, OutputMessage, Result, Sandbox

from ..sandbox_session import CodeError, CodeResult, SandboxSession


class E2BSandboxSession(SandboxSession):
    """Manage a remote E2B cloud sandbox behind the ``SandboxSession`` contract."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure E2B sandbox persistence and outbound network policy.

        Args:
            stateful: Keep one E2B sandbox alive until ``close()`` is called.
            internet: Allow outbound internet access from the sandbox.
        """
        super().__init__(stateful=stateful, internet=internet)
        self._sandbox: Sandbox | None = None

    @contextmanager
    def _acquire(self) -> Iterator[Sandbox]:
        """Yield the shared stateful sandbox or a temporary one for one call.

        Yields:
            Active E2B ``Sandbox`` instance.

        Raises:
            ValueError: If ``E2B_API_KEY`` is not set.
        """
        if not os.getenv("E2B_API_KEY"):
            raise ValueError("Set E2B_API_KEY to use E2BSandboxSession.")
        if self.stateful:
            if self._sandbox is None:
                self._sandbox = Sandbox.create(
                    timeout=300, allow_internet_access=self.internet
                )
            yield self._sandbox
        else:
            sandbox: Sandbox
            with Sandbox.create(
                timeout=60, allow_internet_access=self.internet
            ) as sandbox:
                yield sandbox

    def run_python(
        self,
        code: str,
        *,
        timeout: float = 20.0,
        on_stdout: Callable[[str], None] | None = None,
    ) -> CodeResult:
        """Execute Python code in E2B and normalize the result.

        Args:
            code: Python source code to execute.
            timeout: Maximum execution time in seconds.
            on_stdout: Optional callback invoked for each streamed stdout chunk.

        Returns:
            Normalized ``CodeResult``.
        """
        kwargs: dict[str, Any] = {"timeout": timeout}
        if on_stdout is not None:

            def _forward(chunk: OutputMessage) -> None:
                on_stdout(chunk.line)

            kwargs["on_stdout"] = _forward

        sandbox: Sandbox
        with self._acquire() as sandbox:
            execution: Execution = sandbox.run_code(code, **kwargs)

        results: list[str] = []
        item: Result
        for item in execution.results:
            if item.text:
                results.append(item.text)
        error: CodeError | None = (
            CodeError(
                name=execution.error.name,
                value=execution.error.value,
                traceback=getattr(execution.error, "traceback", "") or "",
            )
            if execution.error is not None
            else None
        )
        return CodeResult(
            stdout="".join(execution.logs.stdout),
            stderr="".join(execution.logs.stderr),
            results=tuple(results),
            error=error,
        )

    def read_file(self, path: str) -> bytes:
        """Read raw bytes from a file inside the persistent E2B sandbox.

        Args:
            path: Sandbox file path.

        Returns:
            Raw file bytes.

        Raises:
            ValueError: If the session is not stateful.
            FileNotFoundError: If the file does not exist in E2B.
        """
        if not self.stateful:
            raise ValueError("Reading sandbox files requires a stateful session.")
        sandbox: Sandbox
        try:
            with self._acquire() as sandbox:
                data: bytes | bytearray = sandbox.files.read(path, format="bytes")
                return bytes(data)
        except FileNotFoundError:
            raise
        except Exception as error:
            message: str = str(error).lower()
            if (
                "not found" in message
                or "no such file" in message
                or "does not exist" in message
            ):
                raise FileNotFoundError(f"File not found: {path}") from error
            raise

    def write_file(self, path: str, data: bytes | str) -> None:
        """Write raw bytes or UTF-8 text into the persistent E2B sandbox.

        Args:
            path: Sandbox file path.
            data: Content to write.

        Raises:
            ValueError: If the session is not stateful.
        """
        if not self.stateful:
            raise ValueError("Writing sandbox files requires a stateful session.")
        sandbox: Sandbox
        with self._acquire() as sandbox:
            sandbox.files.write(path, data)

    def stage_file(self, path: Path) -> str:
        """Upload a local attachment into the persistent E2B sandbox.

        Args:
            path: Local attachment path to upload.

        Returns:
            Absolute sandbox path under ``/home/user/``.

        Raises:
            ValueError: If the session is not stateful.
            OSError: If reading or verifying the attachment fails.
        """
        if not self.stateful:
            raise ValueError("Attachments require a persistent sandbox.")
        remote: str = f"/home/user/{path.name}"
        content: bytes = path.read_bytes()
        sandbox: Sandbox
        attempt: int
        for attempt in range(2):
            try:
                with self._acquire() as sandbox:
                    sandbox.files.write(remote, content)
                    if sandbox.files.read(remote, format="bytes") != content:
                        raise OSError("Sandbox attachment verification failed.")
                break
            except (SandboxUnreachableException, TimeoutException):
                if attempt:
                    raise
                self.close()
        return remote

    def close(self) -> None:
        """Terminate the active E2B sandbox and discard its state."""
        if self._sandbox is not None:
            sandbox: Sandbox = self._sandbox
            self._sandbox = None
            try:
                sandbox.kill()
            except Exception:
                # Best-effort teardown; sandboxes auto-expire on E2B if kill times out.
                pass
