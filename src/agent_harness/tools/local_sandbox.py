"""Local Python subprocess sandbox implementing the SandboxSession contract."""

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from .sandbox import BaseSandboxSession

_WORKER_SCRIPT: str = r"""
import ast
import io
import json
import sys
import traceback

_REAL_OUT = sys.stdout
_REAL_IN = sys.stdin


class _StreamWriter(io.TextIOBase):
    def __init__(self, req_id: str, tag: str) -> None:
        self._req_id = req_id
        self._tag = tag
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line + "\n")
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._emit(self._buf)
            self._buf = ""

    def _emit(self, chunk: str) -> None:
        _REAL_OUT.write(f"{self._tag}:{self._req_id}:{json.dumps(chunk)}\n")
        _REAL_OUT.flush()


_GLOBALS: dict = {"__name__": "__main__"}

for _raw_line in _REAL_IN:
    _raw_line = _raw_line.strip()
    if not _raw_line:
        continue
    _req = json.loads(_raw_line)
    _req_id = _req["id"]
    _code = _req["code"]
    _out = _StreamWriter(_req_id, "OUT")
    _err = _StreamWriter(_req_id, "ERR")
    sys.stdout = _out
    sys.stderr = _err
    _result_text = None
    _error_info = None
    try:
        _tree = ast.parse(_code, mode="exec")
        if _tree.body and isinstance(_tree.body[-1], ast.Expr):
            _last_expr = ast.Expression(_tree.body.pop().value)
            if _tree.body:
                exec(compile(_tree, "<sandbox>", "exec"), _GLOBALS)
            _val = eval(compile(_last_expr, "<sandbox>", "eval"), _GLOBALS)
            if _val is not None:
                _result_text = repr(_val)
        else:
            exec(compile(_tree, "<sandbox>", "exec"), _GLOBALS)
    except BaseException as _exc:
        _error_info = {
            "name": type(_exc).__name__,
            "value": str(_exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        _out.flush()
        _err.flush()
        sys.stdout = _REAL_OUT
        sys.stderr = sys.__stderr__
    _payload = json.dumps({"result": _result_text, "error": _error_info})
    _REAL_OUT.write(f"DONE:{_req_id}:{_payload}\n")
    _REAL_OUT.flush()
"""


@dataclass
class LocalOutputMessage:
    """One streamed stdout chunk compatible with E2B's OutputMessage."""

    line: str


@dataclass
class LocalLogs:
    """Collected stdout and stderr chunks from one execution."""

    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)


@dataclass
class LocalResult:
    """Expression evaluation result compatible with E2B's Result."""

    text: str | None = None


@dataclass
class LocalError:
    """Exception metadata compatible with E2B's ExecutionError."""

    name: str
    value: str
    traceback: str = ""


@dataclass
class LocalExecution:
    """Execution outcome compatible with E2B's Execution."""

    logs: LocalLogs = field(default_factory=LocalLogs)
    results: list[LocalResult] = field(default_factory=list)
    error: LocalError | None = None


@dataclass
class LocalCommandResult:
    """Shell command outcome compatible with E2B's CommandResult."""

    exit_code: int
    stdout: str
    stderr: str


class _LocalFiles:
    """Map sandbox virtual paths (/home/user, /tmp) to local temp directories."""

    def __init__(self, home_dir: Path, tmp_dir: Path) -> None:
        self._home_dir: Path = home_dir
        self._tmp_dir: Path = tmp_dir

    def resolve(self, path: str) -> Path:
        """Resolve a sandbox path or local path into a concrete filesystem Path.

        Args:
            path: Virtual sandbox path (e.g. ``/home/user/a.txt`` or
                ``/tmp/key.json``), relative path, or concrete host path.

        Returns:
            Concrete ``Path`` inside the sandbox temp tree or existing host path.
        """
        normalized: str = path.replace("\\", "/")
        if normalized.startswith("/tmp/"):
            return self._tmp_dir / normalized[len("/tmp/") :]
        if normalized == "/tmp":
            return self._tmp_dir
        if normalized.startswith("/home/user/"):
            return self._home_dir / normalized[len("/home/user/") :]
        if normalized == "/home/user":
            return self._home_dir
        candidate: Path = Path(path)
        if candidate.is_absolute():
            return candidate
        return self._home_dir / candidate

    def read(self, path: str, format: str = "text") -> bytes | str:
        """Read bytes or UTF-8 text from the sandbox filesystem.

        Args:
            path: Sandbox file path.
            format: ``"bytes"`` for raw bytes, otherwise UTF-8 text.

        Returns:
            File contents as bytes or str.

        Raises:
            FileNotFoundError: If the target file does not exist.
        """
        target: Path = self.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        if format == "bytes":
            return target.read_bytes()
        return target.read_text(encoding="utf-8")

    def write(self, path: str, data: bytes | str) -> None:
        """Write bytes or UTF-8 text into the sandbox filesystem.

        Args:
            path: Sandbox file path.
            data: Content to write.
        """
        target: Path = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            target.write_text(data, encoding="utf-8")


class _LocalCommands:
    """Execute shell commands inside the local sandbox working directory."""

    def __init__(self, home_dir: Path, tmp_dir: Path) -> None:
        self._home_dir: Path = home_dir
        self._tmp_dir: Path = tmp_dir

    def run(self, command: str, *, timeout: float = 20.0) -> LocalCommandResult:
        """Run a shell command in the sandbox working directory.

        Args:
            command: Command string to execute.
            timeout: Per-command timeout in seconds.

        Returns:
            Exit code, stdout, and stderr.
        """
        env: dict[str, str] = {
            **os.environ,
            "PYTHONUTF8": "1",
            "SANDBOX_TMP_DIR": str(self._tmp_dir),
        }
        try:
            completed: subprocess.CompletedProcess[str] = subprocess.run(
                command,
                shell=True,
                cwd=str(self._home_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return LocalCommandResult(
                exit_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        except subprocess.TimeoutExpired as error:
            stdout_text: str = (
                error.stdout.decode("utf-8", errors="replace")
                if isinstance(error.stdout, bytes)
                else (error.stdout or "")
            )
            stderr_text: str = (
                error.stderr.decode("utf-8", errors="replace")
                if isinstance(error.stderr, bytes)
                else (error.stderr or "")
            )
            return LocalCommandResult(
                exit_code=-1,
                stdout=stdout_text,
                stderr=(f"{stderr_text}\nCommand timed out after {timeout}s.").strip(),
            )


class LocalSandbox:
    """Persistent local Python subprocess with E2B-compatible methods."""

    def __init__(self) -> None:
        """Create temporary home/tmp directories and start the Python worker."""
        self._temp_dir: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(
            prefix="agent-sandbox-"
        )
        root: Path = Path(self._temp_dir.name)
        self.home_dir: Path = root / "home" / "user"
        self.tmp_dir: Path = root / "tmp"
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.files: _LocalFiles = _LocalFiles(self.home_dir, self.tmp_dir)
        self.commands: _LocalCommands = _LocalCommands(self.home_dir, self.tmp_dir)
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._lock: threading.Lock = threading.Lock()
        self._start_worker()

    def _start_worker(self) -> None:
        """Launch the persistent Python worker subprocess and stdout reader."""
        self._lines = queue.Queue()
        env: dict[str, str] = {
            **os.environ,
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
            "SANDBOX_TMP_DIR": str(self.tmp_dir),
        }
        proc: subprocess.Popen[str] = subprocess.Popen(
            [sys.executable, "-u", "-c", _WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(self.home_dir),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._proc = proc
        lines_queue: queue.Queue[str | None] = self._lines

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                line: str
                for line in proc.stdout:
                    lines_queue.put(line)
            finally:
                lines_queue.put(None)

        self._reader = threading.Thread(target=_pump, daemon=True)
        self._reader.start()

    def _stop_worker(self) -> None:
        """Terminate the active Python worker subprocess if running."""
        proc: subprocess.Popen[str] | None = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

    def stage_local_file(self, path: Path) -> str:
        """Copy a local attachment into the sandbox home directory (zero upload).

        Args:
            path: Existing host file path.

        Returns:
            Concrete local path inside the sandbox home directory.
        """
        dest: Path = self.home_dir / path.name
        shutil.copy2(path, dest)
        return str(dest)

    def run_code(
        self,
        code: str,
        *,
        on_stdout: Callable[[LocalOutputMessage], None] | None = None,
        timeout: float = 20.0,
    ) -> LocalExecution:
        """Execute Python code in the persistent worker with streaming stdout.

        Args:
            code: Python source code to execute.
            on_stdout: Optional callback invoked for each streamed stdout chunk.
            timeout: Maximum execution time in seconds.

        Returns:
            ``LocalExecution`` with stdout/stderr logs, expression result, and
            optional error.
        """
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_worker()
            assert self._proc is not None and self._proc.stdin is not None
            req_id: str = uuid4().hex
            request_line: str = json.dumps({"id": req_id, "code": code}) + "\n"
            try:
                self._proc.stdin.write(request_line)
                self._proc.stdin.flush()
            except OSError:
                self._stop_worker()
                self._start_worker()
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(request_line)
                self._proc.stdin.flush()

            logs: LocalLogs = LocalLogs()
            out_prefix: str = f"OUT:{req_id}:"
            err_prefix: str = f"ERR:{req_id}:"
            done_prefix: str = f"DONE:{req_id}:"
            deadline: float = time.monotonic() + timeout

            while True:
                remaining: float = deadline - time.monotonic()
                if remaining <= 0:
                    self._stop_worker()
                    return LocalExecution(
                        logs=logs,
                        error=LocalError(
                            name="TimeoutError",
                            value=f"Execution timed out after {timeout}s.",
                        ),
                    )
                try:
                    raw: str | None = self._lines.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    continue
                if raw is None:
                    self._stop_worker()
                    return LocalExecution(
                        logs=logs,
                        error=LocalError(
                            name="RuntimeError",
                            value="Local Python worker exited unexpectedly.",
                        ),
                    )
                if raw.startswith(out_prefix):
                    chunk: str = json.loads(raw[len(out_prefix) :])
                    logs.stdout.append(chunk)
                    if on_stdout is not None:
                        on_stdout(LocalOutputMessage(line=chunk))
                elif raw.startswith(err_prefix):
                    err_chunk: str = json.loads(raw[len(err_prefix) :])
                    logs.stderr.append(err_chunk)
                elif raw.startswith(done_prefix):
                    payload: dict[str, Any] = json.loads(raw[len(done_prefix) :])
                    results: list[LocalResult] = []
                    if payload.get("result") is not None:
                        results.append(LocalResult(text=str(payload["result"])))
                    error_data: dict[str, str] | None = payload.get("error")
                    error: LocalError | None = (
                        LocalError(
                            name=error_data["name"],
                            value=error_data["value"],
                            traceback=error_data.get("traceback", ""),
                        )
                        if error_data is not None
                        else None
                    )
                    return LocalExecution(logs=logs, results=results, error=error)

    def kill(self) -> None:
        """Stop the worker subprocess and remove the temporary directory."""
        self._stop_worker()
        try:
            self._temp_dir.cleanup()
        except OSError:
            pass


class LocalSandboxSession(BaseSandboxSession):
    """Drop-in local subprocess replacement for E2B's SandboxSession."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure local sandbox reuse.

        Args:
            stateful: Keep a single local Python worker until ``close()`` is called.
            internet: Preserved for interface parity with ``BaseSandboxSession``.
        """
        super().__init__(stateful=stateful, internet=internet)
        self._local_sandbox: LocalSandbox | None = None

    def stage_file(self, path: Path) -> str:
        """Copy a local attachment into the persistent local sandbox home directory.

        Args:
            path: Existing host file path to copy.

        Returns:
            Concrete local path inside the sandbox home directory.

        Raises:
            ValueError: If the session is not stateful.
            OSError: If copying the file fails.
        """
        if not self.stateful:
            raise ValueError("Attachments require a persistent sandbox.")
        sandbox: LocalSandbox
        with self.acquire() as sandbox:
            return sandbox.stage_local_file(path)

    def close(self) -> None:
        """Terminate the local worker and clean up its temporary directory."""
        if self._local_sandbox is not None:
            sandbox: LocalSandbox = self._local_sandbox
            self._local_sandbox = None
            sandbox.kill()

    @contextmanager
    def acquire(self) -> Iterator[Any]:
        """Yield a shared local sandbox or a temporary one for a single call.

        Yields:
            A ``LocalSandbox`` implementing the E2B sandbox interface.
        """
        if self.stateful:
            if self._local_sandbox is None:
                self._local_sandbox = LocalSandbox()
            yield self._local_sandbox
        else:
            sandbox: LocalSandbox = LocalSandbox()
            try:
                yield sandbox
            finally:
                sandbox.kill()
