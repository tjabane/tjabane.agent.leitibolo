"""E2B cloud sandbox session implementation."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from e2b import SandboxUnreachableException, TimeoutException
from e2b_code_interpreter import Sandbox

from .base import BaseSandboxSession


class SandboxSession(BaseSandboxSession):
    """Own the E2B sandbox used by sequential tool calls."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure sandbox reuse.

        Args:
            stateful: Keep a sandbox until ``close()`` is called.
            internet: Allow outbound internet access from the sandbox.
        """
        super().__init__(stateful=stateful, internet=internet)
        self._sandbox: Sandbox | None = None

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
                with self.acquire() as sandbox:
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
        """Terminate the current session and discard its state."""
        if self._sandbox is not None:
            sandbox: Sandbox = self._sandbox
            self._sandbox = None
            try:
                sandbox.kill()
            except Exception:
                # Best-effort teardown; sandboxes auto-expire on E2B if kill times out.
                pass

    @contextmanager
    def acquire(self) -> Iterator[Sandbox]:
        """Provide a shared sandbox or a temporary one for a single call.

        Yields:
            A sandbox with the configured network policy.

        Raises:
            ValueError: If E2B credentials are missing.
        """
        if not os.getenv("E2B_API_KEY"):
            raise ValueError("Set E2B_API_KEY to use E2B tools.")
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
