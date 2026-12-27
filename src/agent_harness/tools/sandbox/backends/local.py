"""Local Python subprocess sandbox backend implementing SandboxSession."""

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..sandbox_session import CodeError, CodeResult, SandboxSession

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


class _LocalWorker:
    """Persistent local Python subprocess with temp home/tmp directories."""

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

    def resolve_path(self, path: str) -> Path:
        """Map virtual sandbox paths (/home/user, /tmp) to local temp paths."""
        normalized: str = path.replace("\\", "/")
        if normalized.startswith("/tmp/"):
            return self.tmp_dir / normalized[len("/tmp/") :]
        if normalized == "/tmp":
            return self.tmp_dir
        if normalized.startswith("/home/user/"):
            return self.home_dir / normalized[len("/home/user/") :]
        if normalized == "/home/user":
            return self.home_dir
        candidate: Path = Path(path)
        if candidate.is_absolute():
            return candidate
        return self.home_dir / candidate

    def read_file(self, path: str) -> bytes:
        """Read raw bytes from the sandbox filesystem."""
        target: Path = self.resolve_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return target.read_bytes()

    def write_file(self, path: str, data: bytes | str) -> None:
        """Write bytes or UTF-8 text into the sandbox filesystem."""
        target: Path = self.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            target.write_text(data, encoding="utf-8")

    def stage_local_file(self, path: Path) -> str:
        """Copy a local attachment into the sandbox home directory."""
        dest: Path = self.home_dir / path.name
        shutil.copy2(path, dest)
        return str(dest)

    def run_python(
        self,
        code: str,
        *,
        timeout: float = 20.0,
        on_stdout: Callable[[str], None] | None = None,
    ) -> CodeResult:
        """Execute Python code in the persistent worker with streaming stdout."""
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

            stdout_chunks: list[str] = []
            stderr_chunks: list[str] = []
            out_prefix: str = f"OUT:{req_id}:"
            err_prefix: str = f"ERR:{req_id}:"
            done_prefix: str = f"DONE:{req_id}:"
            deadline: float = time.monotonic() + timeout

            while True:
                remaining: float = deadline - time.monotonic()
                if remaining <= 0:
                    self._stop_worker()
                    return CodeResult(
                        stdout="".join(stdout_chunks),
                        stderr="".join(stderr_chunks),
                        error=CodeError(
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
                    return CodeResult(
                        stdout="".join(stdout_chunks),
                        stderr="".join(stderr_chunks),
                        error=CodeError(
                            name="RuntimeError",
                            value="Local Python worker exited unexpectedly.",
                        ),
                    )
                if raw.startswith(out_prefix):
                    chunk: str = json.loads(raw[len(out_prefix) :])
                    stdout_chunks.append(chunk)
                    if on_stdout is not None:
                        on_stdout(chunk)
                elif raw.startswith(err_prefix):
                    stderr_chunks.append(json.loads(raw[len(err_prefix) :]))
                elif raw.startswith(done_prefix):
                    payload: dict[str, Any] = json.loads(raw[len(done_prefix) :])
                    results: tuple[str, ...] = (
                        (str(payload["result"]),)
                        if payload.get("result") is not None
                        else ()
                    )
                    error_data: dict[str, str] | None = payload.get("error")
                    error: CodeError | None = (
                        CodeError(
                            name=error_data["name"],
                            value=error_data["value"],
                            traceback=error_data.get("traceback", ""),
                        )
                        if error_data is not None
                        else None
                    )
                    return CodeResult(
                        stdout="".join(stdout_chunks),
                        stderr="".join(stderr_chunks),
                        results=results,
                        error=error,
                    )

    def kill(self) -> None:
        """Stop the worker subprocess and remove its temporary directory."""
        self._stop_worker()
        try:
            self._temp_dir.cleanup()
        except OSError:
            pass


class LocalSandboxSession(SandboxSession):
    """Local Python subprocess implementation of ``SandboxSession``."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure local sandbox reuse.

        Args:
            stateful: Keep one local Python worker until ``close()`` is called.
            internet: Preserved for interface parity with ``SandboxSession``.
        """
        super().__init__(stateful=stateful, internet=internet)
        self._worker: _LocalWorker | None = None

    def _ensure_worker(self) -> _LocalWorker:
        """Return the active stateful worker, creating it on first use."""
        if self._worker is None:
            self._worker = _LocalWorker()
        return self._worker

    def run_python(
        self,
        code: str,
        *,
        timeout: float = 20.0,
        on_stdout: Callable[[str], None] | None = None,
    ) -> CodeResult:
        """Execute Python code in the local worker and return a ``CodeResult``."""
        if self.stateful:
            return self._ensure_worker().run_python(
                code, timeout=timeout, on_stdout=on_stdout
            )
        worker: _LocalWorker = _LocalWorker()
        try:
            return worker.run_python(code, timeout=timeout, on_stdout=on_stdout)
        finally:
            worker.kill()

    def read_file(self, path: str) -> bytes:
        """Read raw bytes from a file inside the persistent local sandbox."""
        if not self.stateful:
            raise ValueError("Reading sandbox files requires a stateful session.")
        return self._ensure_worker().read_file(path)

    def write_file(self, path: str, data: bytes | str) -> None:
        """Write raw bytes or UTF-8 text into the persistent local sandbox."""
        if not self.stateful:
            raise ValueError("Writing sandbox files requires a stateful session.")
        self._ensure_worker().write_file(path, data)

    def stage_file(self, path: Path) -> str:
        """Copy a local attachment into the persistent local sandbox home directory."""
        if not self.stateful:
            raise ValueError("Attachments require a persistent sandbox.")
        return self._ensure_worker().stage_local_file(path)

    def close(self) -> None:
        """Terminate the local worker and clean up its temporary directory."""
        if self._worker is not None:
            worker: _LocalWorker = self._worker
            self._worker = None
            worker.kill()
