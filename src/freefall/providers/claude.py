"""Claude plan provider: plans through the user's own Claude Code CLI.

`claude-code:` runs the Claude Code CLI the user already installed and signed in
with (`claude auth login`), in print mode over stream-json on stdio. People
with a Claude subscription can then run Freefall without an API key. The
existing `anthropic:` provider still uses an Anthropic API key.

What Freefall does and does not do here:

- It finds `claude` in the usual install folders only (never PATH), or takes an
  absolute `claude_bin` / FREEFALL_CLAUDE_BIN. The file and its folder must be owned by
  root or the user and not writable by others. It never installs or downloads
  it, and every Claude command runs with that one path, a trimmed environment
  (no API keys, so ANTHROPIC_API_KEY cannot override the subscription) and an
  empty private working folder.
- It never reads, copies or forwards the user's Claude credentials. It only
  runs the CLI, which signs in by itself; sign-in state comes from
  `claude auth status`, whose JSON is reduced to a category and dropped. The
  provider checks for a Claude subscription login before it sends any input.
- Claude runs locked down as a pure text and vision model: `--tools ""`,
  `--strict-mcp-config`, `--setting-sources ""`, `--safe-mode`,
  `--disable-slash-commands` and no session persistence. `--bare` is never
  used (it disables subscription sign-in). The init event must report no
  tools and no MCP servers, and any tool block or tool result stops the step
  (fail closed).
- Each `stream()` call starts one fresh CLI process with this turn's system
  prompt and context, so no conversation history is kept in Claude.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import signal
import subprocess
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from ..types import Frame, Message, ToolSpec
from . import chatgpt
from .base import ProviderError, StreamTiming

# Alias used when Freefall asks for no particular model.
DEFAULT_MODEL = "haiku"
# Content block types a pure text/vision turn may contain; anything else is a
# tool use or something Freefall did not ask for, so the step fails closed.
ALLOWED_BLOCKS = {"text", "thinking", "redacted_thinking"}
# Metadata the CLI can print around a turn. It is ignored and never satisfies system/init.
_METADATA_EVENTS = {"rate_limit_event", "auth_status", "api_retry"}
_METADATA_SUBTYPES = {"hook_started", "hook_progress", "hook_response", "status", "compact_boundary", "api_retry"}
_LINE_LIMIT = 32 * 1024 * 1024

SIGN_IN_HINT = "Run `claude auth login` in Terminal, choose your Claude subscription, then try again."
INSTALL_HINT = (
    "Freefall could not find a trusted Claude Code CLI. Install it yourself (see docs.claude.com/en/docs/claude-code), "
    "run `claude auth login`, or set claude_bin / FREEFALL_CLAUDE_BIN to its absolute path."
)

# Environment the Claude CLI gets: what it needs to run, reach the network and
# find its own login, never the brain's API keys or anything that could make
# an API key take the place of the user's subscription.
_ENV_KEEP = {
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TERM",
    "CLAUDE_CONFIG_DIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "all_proxy",
    "__CF_USER_TEXT_ENCODING",
}


def child_env(claude: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """A trimmed environment for Claude: no API keys, PATH of trusted folders
    only. CLAUDE_CONFIG_DIR is kept when the user set it, like `accounts.py`
    does for its status probe, so the CLI finds the login it already saved."""
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _ENV_KEEP or k.startswith("LC_")}
    folders = [
        os.path.dirname(claude),
        os.path.dirname(os.path.realpath(claude)),
        *chatgpt._candidate_dirs(home or Path.home()),
        *chatgpt._SYSTEM_PATH,
    ]
    path: list[str] = []
    for f in folders:
        if f not in path and os.path.isdir(f) and chatgpt._safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


# ------------------------------------------------------------------ finding the CLI
def ownership_issue() -> str | None:
    """Windows needs a native ownership check before we can trust a CLI."""
    if not hasattr(os, "getuid"):
        return (
            "Freefall could not find a trusted Claude Code CLI because file ownership checks "
            "are unavailable on this platform. Choose another provider."
        )
    return None


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's Claude Code CLI, or None. Looks only; never installs.

    An explicit `claude_bin` / FREEFALL_CLAUDE_BIN must be an absolute path to
    a trusted executable, and nothing else is tried. Otherwise only the usual
    install folders are searched; PATH is ignored. Every candidate must pass
    `chatgpt.trusted_executable`."""
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in chatgpt._candidate_dirs(home or Path.home()):
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def _run(argv: list[str], timeout: float = 15, env: dict[str, str] | None = None) -> subprocess.CompletedProcess | None:
    """Run a Claude CLI command: trimmed environment, home folder as the
    working folder (no project config from wherever the brain was started)."""
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env=child_env(argv[0]) if env is None else env,
            cwd=str(Path.home()),
        )
    except (OSError, subprocess.SubprocessError):
        return None


def classify_auth(code: int, text: str) -> str:
    """`claude auth status` JSON -> "claude", "api-key", "signed-out" or "unknown".

    Only the login boolean and the method/subscription names are read; the
    email, org and tokens some versions print are never kept."""
    if code != 0:
        return "signed-out"
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except ValueError:
        return "unknown"
    if not isinstance(data, dict):
        return "unknown"
    logged_in = data.get("loggedIn")
    if not isinstance(logged_in, bool):
        return "unknown"
    if not logged_in:
        return "signed-out"
    method = str(data.get("authMethod") or "").strip().lower()
    subscription = str(data.get("subscriptionType") or "").strip().lower()
    if "api" in method or "console" in method:
        return "api-key"
    if method in ("claude.ai", "claudeai", "oauth") or subscription not in ("", "none") or data.get("planTier"):
        return "claude"
    return "unknown"


def login_status(claude: str, run: Callable[..., Any] = _run, env: dict[str, str] | None = None) -> str:
    """ "claude", "api-key", "signed-out" or "unknown". Runs `claude auth status`
    and classifies its JSON; the output itself is never returned or printed."""
    r = run([claude, "auth", "status"]) if env is None else run([claude, "auth", "status"], env=env)
    if r is None:
        return "unknown"
    text = f"{r.stdout or ''}\n{r.stderr or ''}"
    return classify_auth(r.returncode, text)


_LOGIN_ERROR = {
    "api-key": "Claude Code is signed in with an Anthropic API key or Console account, not a Claude subscription.",
    "signed-out": "Claude Code is not signed in to a Claude subscription.",
    "unknown": "Freefall could not confirm that Claude Code is signed in with a Claude subscription.",
}
_LOGIN_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], str] = {}


def _login_state(claude: str, env: dict[str, str]) -> str:
    """The login category, probed once per process for this binary and environment."""
    key = (claude, tuple(sorted(env.items())))
    state = _LOGIN_CACHE.get(key)
    if state is None:
        state = login_status(claude, env=env)
        _LOGIN_CACHE[key] = state
    return state


# ------------------------------------------------------------------ launching Claude
def launch_argv(claude: str, instructions: str, model: str = "", effort: str = "") -> list[str]:
    """The locked-down `claude --print` command line: pure text/vision model,
    no tools, no MCP, no user/project settings, hooks, skills or saved sessions.
    `--bare` is never passed: it disables subscription sign-in.
    Admin-managed policy settings remain trusted; `--safe-mode` does not disable them."""
    argv = [
        claude,
        "--print",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--include-partial-messages",
        "--verbose",
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--safe-mode",
        "--system-prompt",
        instructions,
    ]
    if model:
        argv += ["--model", model]
    if effort:
        argv += ["--effort", effort]
    return argv


def claude_error(prefix: str, text: Any) -> str:
    """Claude's error in plain words, capped so a raw JSON body cannot flood a log."""
    raw = " ".join(str(text or "unknown").split())
    return f"{prefix}: {raw[:300]}"


def build_input(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, list[dict]]:
    """(system prompt, content blocks for the user message). Images go inline as
    base64 blocks, never to disk."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    blocks: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    blocks.append({"type": "text", "text": text or "Look at the screen and choose the next commands."})
    return system, blocks


def user_message(blocks: list[dict]) -> dict:
    return {"type": "user", "message": {"role": "user", "content": blocks}}


_LIVE_PIDS: set[int] = set()


@atexit.register
def _kill_leftovers() -> None:
    for pid in list(_LIVE_PIDS):
        _signal(pid, signal.SIGTERM)


def _signal(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except OSError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


async def _reap(
    proc: asyncio.subprocess.Process, graceful: bool, deadline: float | None = None, kill_now: bool = False
) -> bool:
    """Close a finished CLI: stdin closed first, then SIGTERM/SIGKILL if it lingers.
    Returns False when a graceful exit did not happen before `deadline`."""
    loop = asyncio.get_running_loop()
    in_time = True
    try:
        if graceful and proc.returncode is None and not kill_now:
            try:
                if proc.stdin and not proc.stdin.is_closing():
                    proc.stdin.close()
            except (ProcessLookupError, OSError):
                pass
            wait_until = loop.time() + 1.5
            if deadline is not None:
                wait_until = min(wait_until, deadline)
            try:
                async with asyncio.timeout_at(wait_until):
                    await proc.wait()
            except TimeoutError:
                if deadline is not None and loop.time() >= deadline:
                    in_time = False
        if not kill_now and proc.returncode is None:
            _signal(proc.pid, signal.SIGTERM)
            wait_until = loop.time() + 2
            if deadline is not None:
                wait_until = min(wait_until, deadline)
            if deadline is None or wait_until > loop.time():
                try:
                    async with asyncio.timeout_at(wait_until):
                        await proc.wait()
                except TimeoutError:
                    if deadline is not None and loop.time() >= deadline:
                        in_time = False
            elif deadline is not None:
                in_time = False
        if proc.returncode is None:
            _signal(proc.pid, signal.SIGKILL)
            try:
                await proc.wait()
            except ProcessLookupError:
                pass
    except asyncio.CancelledError:
        if proc.returncode is None:
            _signal(proc.pid, signal.SIGKILL)
            while proc.returncode is None:
                try:
                    await proc.wait()
                except asyncio.CancelledError:
                    continue
        raise
    finally:
        if proc.returncode is not None:
            _LIVE_PIDS.discard(proc.pid)
    return in_time


class ClaudeProvider:
    """Plans with the user's Claude subscription through their own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        claude_bin: str | None = None,
        workdir: str | None = None,
        effort: str = "low",
        turn_timeout_s: float = 90.0,
    ):
        self.model = DEFAULT_MODEL if model in ("", "default") else model
        self.name = f"claude-code:{self.model}"
        self.claude_bin = claude_bin
        self.workdir = workdir
        self.effort = effort
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        # One fresh process per turn: the brain sends a new system prompt and
        # full context every turn, and a kept-alive CLI would keep old history
        # and the first system prompt (measured: no faster than a cold start).
        self.timing = StreamTiming()
        if not self.claude_bin:
            raise ProviderError(ownership_issue() or INSTALL_HINT)
        env = child_env(self.claude_bin)
        state = _login_state(self.claude_bin, env)
        if state != "claude":
            raise ProviderError(f"{_LOGIN_ERROR.get(state, _LOGIN_ERROR['unknown'])} {SIGN_IN_HINT}")
        instructions, blocks = build_input(messages, images)
        argv = launch_argv(self.claude_bin, instructions, self.model, self.effort)
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.workdir,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_LINE_LIMIT,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Claude CLI ({exc.strerror or exc})") from exc
        _LIVE_PIDS.add(proc.pid)
        err: deque[str] = deque(maxlen=20)
        err_task = asyncio.create_task(_drain_stderr(proc, err))
        reaped = False
        timed_out = False
        finished = False
        yielded = False
        assistant_text: list[str] = []

        def fail_tool(what: str) -> ProviderError:
            return ProviderError(f"Claude tried to use {what}, which Freefall does not allow; the step was stopped")

        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.turn_timeout_s
            try:
                assert proc.stdin and proc.stdout
                async with asyncio.timeout_at(deadline):
                    proc.stdin.write((json.dumps(user_message(blocks), separators=(",", ":")) + "\n").encode())
                    await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise ProviderError("the Claude CLI closed its input") from exc
            init_ok = False
            while True:
                if deadline - loop.time() <= 0:
                    raise TimeoutError
                try:
                    async with asyncio.timeout_at(deadline):
                        line = await proc.stdout.readline()
                except (ValueError, asyncio.LimitOverrunError) as exc:
                    raise ProviderError("the Claude CLI sent an oversized line; the step was stopped") from exc
                if not line:
                    try:
                        async with asyncio.timeout_at(deadline):
                            rc = await proc.wait()
                            await asyncio.gather(err_task, return_exceptions=True)
                    except TimeoutError:
                        raise
                    tail = " | ".join(list(err)[-3:])[-400:]
                    raise ProviderError(
                        f"the Claude CLI stopped before finishing the turn (exit {rc})" + (f": {tail}" if tail else "")
                    )
                try:
                    ev = json.loads(line)
                except ValueError as exc:
                    raise ProviderError("the Claude CLI sent a malformed line; the step was stopped") from exc
                if not isinstance(ev, dict):
                    raise ProviderError("the Claude CLI sent a malformed event; the step was stopped")
                kind = ev.get("type")
                subtype = ev.get("subtype")
                if kind == "system" and subtype == "init":
                    tools = ev.get("tools")
                    mcp = ev.get("mcp_servers")
                    if not isinstance(tools, list) or not isinstance(mcp, list):
                        raise ProviderError(
                            "the Claude CLI did not report its tools and MCP servers; the step was stopped"
                        )
                    if tools:
                        raise ProviderError(
                            "the Claude CLI started with tools enabled, which Freefall does not allow; the step was stopped"
                        )
                    if mcp:
                        raise ProviderError(
                            "the Claude CLI started with MCP servers, which Freefall does not allow; the step was stopped"
                        )
                    if not init_ok:
                        init_ok = True
                        self.timing.mark_headers()
                elif (isinstance(kind, str) and kind in _METADATA_EVENTS) or (
                    kind == "system" and isinstance(subtype, str) and subtype in _METADATA_SUBTYPES
                ):
                    continue
                elif not init_ok:
                    raise ProviderError(
                        "the Claude CLI did not start with a valid system/init reporting its tools and MCP servers; the step was stopped"
                    )
                elif kind == "stream_event":
                    event = ev.get("event") or {}
                    if not isinstance(event, dict):
                        continue
                    et = event.get("type")
                    if et == "message_start":
                        usage = ((event.get("message") or {}).get("usage") or {})
                        if isinstance(usage, dict) and usage.get("input_tokens") is not None:
                            self.timing.input_tokens = usage["input_tokens"]
                    elif et == "content_block_start":
                        block = event.get("content_block") or {}
                        bkind = block.get("type") if isinstance(block, dict) else None
                        if bkind not in ALLOWED_BLOCKS:
                            raise fail_tool(f"a {bkind or 'unknown'} block")
                    elif et == "content_block_delta":
                        delta = event.get("delta") or {}
                        if not isinstance(delta, dict):
                            continue
                        dkind = delta.get("type")
                        if dkind == "text_delta":
                            text = delta.get("text")
                            if isinstance(text, str) and text:
                                self.timing.mark_token()
                                yielded = True
                                yield text
                        elif dkind == "input_json_delta":
                            raise fail_tool("a tool")
                    elif et == "message_delta":
                        usage = event.get("usage") or {}
                        if isinstance(usage, dict) and usage.get("output_tokens") is not None:
                            self.timing.output_tokens = usage["output_tokens"]
                        if (event.get("delta") or {}).get("stop_reason") == "max_tokens":
                            self.timing.truncated = True
                    elif et == "error":
                        error = event.get("error") or {}
                        msg = error.get("message") if isinstance(error, dict) else None
                        raise ProviderError(claude_error("Claude error", msg or error))
                elif kind == "assistant":
                    msg = ev.get("message") or {}
                    content = msg.get("content") if isinstance(msg, dict) else None
                    if isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            bkind = block.get("type")
                            if bkind not in ALLOWED_BLOCKS:
                                raise fail_tool(f"a {bkind or 'unknown'} block")
                            if bkind == "text" and isinstance(block.get("text"), str):
                                assistant_text.append(block["text"])
                    usage = msg.get("usage") if isinstance(msg, dict) else None
                    if isinstance(usage, dict):
                        if usage.get("input_tokens") is not None:
                            self.timing.input_tokens = usage["input_tokens"]
                        if usage.get("output_tokens") is not None:
                            self.timing.output_tokens = usage["output_tokens"]
                elif kind == "user":
                    msg = ev.get("message") or {}
                    content = msg.get("content") if isinstance(msg, dict) else None
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") not in ("text", "image"):
                                raise fail_tool(f"a {block.get('type') or 'unknown'} block")
                elif kind == "result":
                    usage = ev.get("usage") or {}
                    if isinstance(usage, dict):
                        if usage.get("input_tokens") is not None:
                            self.timing.input_tokens = usage["input_tokens"]
                        if usage.get("output_tokens") is not None:
                            self.timing.output_tokens = usage["output_tokens"]
                    if ev.get("stop_reason") == "max_tokens":
                        self.timing.truncated = True
                    result_text = ev.get("result") if isinstance(ev.get("result"), str) else ""
                    if ev.get("is_error") or ev.get("subtype") != "success":
                        raise ProviderError(claude_error("Claude error", result_text or ev.get("subtype")))
                    finished = True
                    if not yielded:
                        text = result_text or "".join(assistant_text)
                        if text.strip():
                            self.timing.mark_token()
                            yielded = True
                            yield text
                    break
                elif kind == "error":
                    error = ev.get("error") or {}
                    msg = error.get("message") if isinstance(error, dict) else None
                    raise ProviderError(claude_error("Claude error", msg or error))
            if not finished:
                raise ProviderError("the Claude CLI stopped before finishing the turn")
            if not await _reap(proc, graceful=True, deadline=deadline):
                raise TimeoutError
            reaped = True
        except TimeoutError as exc:
            timed_out = True
            raise ProviderError(f"the Claude turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            try:
                if not reaped:
                    await _reap(proc, graceful=False, kill_now=timed_out)
            finally:
                if err_task:
                    err_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await err_task
                self.timing.mark_done()


async def _drain_stderr(proc: asyncio.subprocess.Process, err: deque[str]) -> None:
    assert proc.stderr
    while line := await proc.stderr.readline():
        err.append(line.decode("utf-8", "replace").rstrip())


def create(model: str, config: Any) -> ClaudeProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ClaudeProvider(
        model,
        claude_bin=find_claude(config),
        workdir=str(data_dir / "claude-workdir"),
        effort=getattr(config, "claude_effort", "low"),
    )
