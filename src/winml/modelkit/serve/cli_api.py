# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Phase 0: CLI-as-API FastAPI application.

Wraps every winml CLI command as a REST endpoint using Click's CliRunner.
Each request is stateless — the model loads, runs, and unloads within a
single CliRunner.invoke() call.

Response always includes a structured ``result`` field (parsed JSON) when
the command supports JSON output, in addition to raw ``stdout`` for debugging.

Usage:
    winml serve                   # launches this app on port 8000
    GET  http://localhost:8000/docs        # Swagger UI
    GET  http://localhost:8000/v1/health
    POST http://localhost:8000/v1/cli/sys
    POST http://localhost:8000/v1/cli/perf
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from threading import Lock
from typing import Any, cast

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import __version__
from ..cli import main as winml_cli
from ..utils._security import _disable_remote_code_execution
from ._security import SameOriginMiddleware


logger = logging.getLogger(__name__)


class _CliSlot:
    """Serialize CliRunner's process-wide stream swaps across event loops."""

    def __init__(self) -> None:
        self._guard = Lock()
        # None marks a claimed slot. Only unclaimed tickets depend on a live loop.
        self._queue: deque[tuple[asyncio.AbstractEventLoop, Future[None]] | None] = deque()

    def _next_waiter(self, *, released: bool) -> Future[None] | None:
        """Skip closed waiters under the guard, including an unclaimed handoff."""
        while self._queue and (head := self._queue[0]) is not None:
            loop, signal = head
            if not loop.is_closed():
                return signal if released else None
            self._queue.popleft()
            released = True
        return None

    async def acquire(self) -> None:
        with self._guard:
            following = self._next_waiter(released=False)
            if not self._queue:
                self._queue.append(None)
                return
            ticket = (asyncio.get_running_loop(), Future[None]())
            self._queue.append(ticket)
        if following is not None:
            following.set_result(None)
        try:
            # Only the wrapper belongs to this loop. Cancelling the waiter must
            # not cancel a handoff that a worker thread is about to signal.
            await asyncio.wait({asyncio.wrap_future(ticket[1])})
        except asyncio.CancelledError:
            with self._guard:
                if self._queue[0] is not ticket:
                    self._queue.remove(ticket)
                    raise
            # The slot was handed off before this task resumed.
            self.release()
            raise
        with self._guard:
            self._queue[0] = None

    def release(self) -> None:
        with self._guard:
            self._queue.popleft()
            following = self._next_waiter(released=True)
        if following is not None:
            following.set_result(None)

    def locked(self) -> bool:
        with self._guard:
            return any(item is None or not item[0].is_closed() for item in self._queue)


_cli_semaphore = _CliSlot()
_SEMAPHORE_TIMEOUT_SEC = 120
_EXEC_TIMEOUT_SEC = 600  # max time for a single CLI command execution

_start_time = time.time()

# ---------------------------------------------------------------------------
# JSON extraction strategies
#
# Only these commands are available over HTTP. Each value selects how to extract JSON.
#
#   "format_flag"  — inject --format json (if user didn't already set it)
#   "stdout"       — stdout is always JSON; parse directly
#   "output_file"  — inject --output <tempfile>; read file after invocation
#   None           — no JSON output; result will be null
# ---------------------------------------------------------------------------
_ALLOWED_COMMANDS: dict[str, str | None] = {
    "sys": "format_flag",  # --format [text|json|compact]
    "inspect": "format_flag",  # --format [table|json]
    "config": "stdout",  # always prints JSON to stdout
    "analyze": "output_file",  # --output PATH writes JSON
    "perf": "output_file",  # --output PATH writes JSON
    "build": None,
    "compile": None,
    "export": None,
    "optimize": None,
    "quantize": None,
}


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class CliRequest(BaseModel):
    """Generic CLI invocation request.

    Pass CLI options as a flat dict. Keys use underscores (converted to
    ``--kebab-case`` flags automatically). Boolean ``True`` adds the flag;
    ``False`` omits it.

    Examples::

        {"model": "model.onnx", "ep": "qnn", "verbose": True}
        → winml analyze --model model.onnx --ep qnn --verbose

        {"model": "m.onnx", "no_quant": True, "output_dir": "out"}
        → winml build --model m.onnx --no-quant --output-dir out
    """

    args: dict[str, Any] = {}


class CliResponse(BaseModel):
    """Result of a CLI command invocation.

    ``result`` contains the parsed JSON output when the command supports it
    (sys, inspect, config, analyze, perf). For other commands it is ``null``.
    ``stdout`` always contains the raw text output for debugging.
    """

    command: str
    exit_code: int
    result: dict[str, Any] | list[Any] | None
    stdout: str
    stderr: str
    duration_ms: float


class HealthResponse(BaseModel):
    """Server health and capability information."""

    status: str
    version: str
    mode: str
    uptime_sec: float
    commands: list[str]


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="WinML CLI API",
    description=(
        "Phase 0 — CLI Wrapper. Each endpoint invokes a `winml` CLI command and "
        "returns structured JSON in `result` (where supported) plus raw "
        "`stdout`/`stderr`. Use `POST /v1/cli/{command}` with a JSON body "
        '`{"args": {"option": "value", ...}}`.'
    ),
    version=__version__,
)

app.add_middleware(
    SameOriginMiddleware,
    loopback_only_routes={"/v1/cli": None},
)

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

    @app.get("/demo", include_in_schema=False)
    async def demo_ui() -> FileResponse:
        """Serve the demo UI."""
        return FileResponse(str(_static_dir / "index.html"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _args_to_flags(args: dict[str, Any]) -> list[str]:
    """Convert a JSON args dict to a Click-compatible CLI flag list.

    Rules:
    - Keys are converted from snake_case to --kebab-case.
    - bool True  → adds the flag (e.g. ``--verbose``)
    - bool False → omits the flag entirely
    - None       → omits the flag entirely
    - Other      → ``--flag value``
    """
    if any(
        key.replace("-", "_") == "trust_remote_code" and value is True
        for key, value in args.items()
    ):
        raise HTTPException(
            status_code=400,
            detail="trust_remote_code cannot be enabled through the HTTP API.",
        )

    flags: list[str] = []
    for key, value in args.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                flags.append(flag)
        elif value is not None:
            flags.extend([flag, str(value)])
    return flags


def _extract_json_from_stdout(stdout: str) -> dict[str, Any] | list[Any] | None:
    """Try to parse the last JSON object/array from stdout.

    Some commands print rich text before JSON.  We search backwards for
    the outermost ``{``/``[`` that, together with a matching closing
    delimiter at or after it, forms valid JSON.  This avoids the edge
    case where ``rfind('{')`` and ``rfind('}')`` pick delimiters from
    different JSON fragments.
    """
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        # Walk backwards through every occurrence of end_char
        pos = len(stdout)
        while True:
            end = stdout.rfind(end_char, 0, pos)
            if end == -1:
                break
            # Try every start_char from rightmost to leftmost up to `end`
            start = end
            while True:
                start = stdout.rfind(start_char, 0, start)
                if start == -1:
                    break
                try:
                    # Reached only after matching a {...} / [...] pair, so the
                    # parse yields a dict or list — never None.
                    return cast(
                        "dict[str, Any] | list[Any]",
                        json.loads(stdout[start : end + 1]),
                    )
                except json.JSONDecodeError:
                    continue
            pos = end  # try next (earlier) end_char
    return None


def _invoke(command: str, args: dict[str, Any]) -> CliResponse:
    """Invoke a winml CLI command via CliRunner and return a CliResponse.

    Applies the per-command JSON extraction strategy to populate ``result``.
    """
    from click.testing import CliRunner

    strategy = _ALLOWED_COMMANDS.get(command)
    effective_args = dict(args)
    tmp_output: Path | None = None

    # Prepare args based on strategy
    if strategy == "format_flag" and "format" not in effective_args:
        effective_args["format"] = "json"

    elif strategy == "output_file" and "output" not in effective_args:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_file:
            tmp_output = Path(tmp_file.name)
        effective_args["output"] = str(tmp_output)

    runner = CliRunner()
    cli_args = [command, *_args_to_flags(effective_args)]

    t0 = time.perf_counter()
    with _disable_remote_code_execution():
        result = runner.invoke(winml_cli, cli_args, catch_exceptions=True)
    duration_ms = (time.perf_counter() - t0) * 1000

    # Build stderr from unhandled exceptions
    stderr = ""
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        import traceback

        stderr = "".join(
            traceback.format_exception(
                type(result.exception),
                result.exception,
                result.exception.__traceback__,
            )
        )

    # Extract structured JSON result
    parsed: dict[str, Any] | list[Any] | None = None
    if result.exit_code == 0:
        if strategy in ("format_flag", "stdout"):
            parsed = _extract_json_from_stdout(result.output or "")
        elif strategy == "output_file" and tmp_output is not None and tmp_output.exists():
            try:
                parsed = json.loads(tmp_output.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                parsed = None

    # Clean up temp file
    if tmp_output is not None and tmp_output.exists():
        tmp_output.unlink(missing_ok=True)

    return CliResponse(
        command=command,
        exit_code=result.exit_code,
        result=parsed,
        stdout=result.output or "",
        stderr=stderr,
        duration_ms=round(duration_ms, 2),
    )


async def _run_with_semaphore(command: str, args: dict[str, Any]) -> CliResponse:
    """Reserve the CLI slot until the command finishes."""
    if command not in _ALLOWED_COMMANDS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown command '{command}'. Valid commands: {sorted(_ALLOWED_COMMANDS)}",
        )
    _args_to_flags(args)

    sem = _cli_semaphore
    try:
        await asyncio.wait_for(sem.acquire(), timeout=_SEMAPHORE_TIMEOUT_SEC)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Server busy. Command '{command}' is waiting for a slot. Try again later.",
        ) from exc

    start_lock = Lock()
    started = False
    abandoned = False

    def invoke_if_requested() -> CliResponse:
        nonlocal started
        with start_lock:
            if abandoned:
                raise asyncio.CancelledError
            started = True
        try:
            return _invoke(command, args)
        finally:
            # The requesting loop may have closed while the command was running.
            sem.release()

    def log_late_failure(done: asyncio.Future[CliResponse]) -> None:
        if done.cancelled():
            return
        error = done.exception()
        if isinstance(error, asyncio.CancelledError):
            return
        if error is not None:
            logger.error("CLI command '%s' failed after the request ended", command)
        elif exit_code := done.result().exit_code:
            logger.error(
                "CLI command '%s' failed after the request ended with exit code %d",
                command,
                exit_code,
            )

    try:
        # The executor can queue work before failing to start a thread.
        with start_lock:
            try:
                worker = asyncio.get_running_loop().run_in_executor(None, invoke_if_requested)
            except BaseException:
                abandoned = True
                sem.release()
                raise

        # Bound the waiter so an overdue result cannot win on a busy event loop.
        # wait() leaves the worker alive without shield() logging late tracebacks.
        try:
            async with asyncio.timeout(_EXEC_TIMEOUT_SEC):
                await asyncio.wait({worker})
        except (TimeoutError, asyncio.CancelledError):
            worker.add_done_callback(log_late_failure)
            raise
        finally:
            # A command that never started cannot release its own slot.
            with start_lock:
                if not started:
                    abandoned = True
                    worker.cancel()
                    sem.release()
        return worker.result()
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Command '{command}' timed out after {_EXEC_TIMEOUT_SEC}s.",
        ) from exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/v1/health", response_model=HealthResponse, tags=["Meta"])
async def health() -> HealthResponse:
    """Server health check."""
    return HealthResponse(
        status="ok",
        version=__version__,
        mode="cli-wrapper",
        uptime_sec=round(time.time() - _start_time, 1),
        commands=sorted(_ALLOWED_COMMANDS),
    )


@app.post(
    "/v1/cli/{command}",
    response_model=CliResponse,
    tags=["CLI"],
    summary="Invoke a winml CLI command",
    responses={
        200: {"description": "Command invoked (check exit_code for success/failure)"},
        404: {"description": "Unknown command name"},
        503: {"description": "Server busy — CLI slot is occupied"},
        504: {"description": "CLI command timed out"},
    },
)
async def run_cli_command(command: str, body: CliRequest) -> CliResponse:
    """Invoke any `winml` CLI command over HTTP.

    The `args` dict maps directly to CLI options:

    ```json
    POST /v1/cli/analyze
    {"args": {"model": "./model.onnx", "ep": "qnn", "verbose": true}}
    ```

    is equivalent to `winml analyze --model ./model.onnx --ep qnn --verbose`.

    **Structured result**: Commands that produce JSON output (sys, inspect,
    config, analyze, perf) automatically return parsed data in ``result``.
    All other commands return ``result: null`` with raw text in ``stdout``.

    **HTTP status**: 503 when the CLI slot stays busy, 504 on execution timeout.
    For completed commands (200), check ``exit_code`` (0 = success) and ``stderr``.
    """
    return await _run_with_semaphore(command, body.args)


# ---------------------------------------------------------------------------
# Startup banner (called from winml serve)
# ---------------------------------------------------------------------------


def print_startup_banner(host: str, port: int) -> None:  # noqa: D103
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    console.print()
    console.print(
        Panel.fit(
            f"[bold]WinML CLI API Server[/bold]\n"
            f"[dim]Mode:[/dim]    CLI Wrapper (Phase 0)\n"
            f"[dim]Version:[/dim] {__version__}\n\n"
            f"[dim]API:[/dim]     [link]http://{host}:{port}[/link]\n"
            f"[dim]Docs:[/dim]    [link]http://{host}:{port}/docs[/link]\n\n"
            f"[dim]Commands:[/dim] {', '.join(sorted(_ALLOWED_COMMANDS))}\n\n"
            f"[dim]Ready. Press Ctrl+C to stop.[/dim]",
            border_style="blue",
        )
    )
    console.print()
