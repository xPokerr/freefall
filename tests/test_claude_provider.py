"""`claude-code:` provider: the user's own Claude Code CLI in print stream-json mode.

Never runs the real Claude CLI or a model. Integration tests start
tests/claude_stub.py as the "Claude CLI" (a real child process speaking
stream-json over stdio).
"""

import asyncio
import json
import os
import signal
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from freefall.cli import _key_vendor, claude_plan_check
from freefall.config import Config, ConfigError
from freefall.providers import VENDORS, claude, get_provider
from freefall.providers.anthropic import AnthropicProvider
from freefall.providers.base import Message, ProviderError
from freefall.providers.claude import ClaudeProvider
from freefall.types import Frame

STUB = Path(__file__).with_name("claude_stub.py")
MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new Safari tab")]
FRAME = Frame(b"\xff\xd8jpeg", 64, 40, 0.0)
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="no Claude CLI is trusted on Windows yet")


@pytest.fixture(autouse=True)
def _ignore_real_claude_install(monkeypatch):
    """Keep the real system install folders (such as ~/.local/bin) out of the
    search, or a machine with Claude installed finds it in "not found" tests."""
    real = claude.chatgpt._candidate_dirs
    monkeypatch.setattr(claude.chatgpt, "_candidate_dirs", lambda home: [d for d in real(home) if d.startswith(str(home))])


@pytest.fixture(autouse=True)
def _clear_login_cache():
    """Each test gets a fresh fake process environment and its own probe."""
    claude._LOGIN_CACHE.clear()
    yield
    claude._LOGIN_CACHE.clear()


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """A `claude` executable that is the stub, plus its JSONL log. Freefall gives
    Claude a trimmed environment, so the stub's settings travel in the wrapper."""
    if sys.platform == "win32":
        pytest.skip("no Claude CLI is trusted on Windows yet")
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    settings = tmp_path / "stub-settings.json"
    log = tmp_path / "claude.jsonl"
    exe.write_text(
        f"#!{sys.executable}\nimport json, os, runpy\n"
        f"os.environ.update(json.load(open({str(settings)!r}, encoding='utf-8')))\n"
        f"runpy.run_path({str(STUB)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

    def mode(value, **extra):
        settings.write_text(json.dumps({"CLAUDE_STUB_LOG": str(log), "CLAUDE_STUB_MODE": value, **extra}), encoding="utf-8")

    mode("lines")

    def entries():
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    return SimpleNamespace(exe=str(exe), log=log, entries=entries, home=tmp_path, mode=mode)


def provider_for(stub, **kw):
    cfg = Config(provider="claude-code:haiku", claude_bin=stub.exe, data_dir=str(stub.home / "data"))
    p = get_provider("claude-code:haiku", cfg)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def collect(provider, messages=MSGS, images=(FRAME,)):
    async def go():
        return "".join([c async for c in provider.stream(messages, images=images)])

    return asyncio.run(go())


def assert_dead(pid: int) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        pytest.fail(f"the Claude CLI process {pid} was not stopped")
    assert pid not in claude._LIVE_PIDS


# ------------------------------------------------------------------ finding and sign-in
def make_exe(path: Path, mode=0o755) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(mode)
    return path


def unexpected_status(_):
    pytest.fail("doctor must not probe Claude auth status when the CLI was not found")


@posix_only
def test_find_claude_uses_trusted_folders_and_never_installs(tmp_path):
    home = tmp_path / "home"
    exe = make_exe(home / ".local/bin/claude")
    assert claude.find_claude(None, env={"PATH": "/usr/bin:/bin"}, home=home) == str(exe)
    assert claude.find_claude(None, env={"PATH": "/usr/bin"}, home=tmp_path / "nobody") is None
    assert claude.find_claude(SimpleNamespace(claude_bin=str(exe)), env={}, home=home) == str(exe)
    assert claude.find_claude(SimpleNamespace(claude_bin=str(tmp_path / "missing")), env={}, home=home) is None
    assert claude.find_claude(None, env={"FREEFALL_CLAUDE_BIN": str(exe)}, home=tmp_path / "x") == str(exe)
    # Relative, empty or current-folder PATH entries never run ./claude.
    assert claude.find_claude(SimpleNamespace(claude_bin="claude"), env={}, home=home) is None
    assert claude.find_claude(SimpleNamespace(claude_bin="./claude"), env={}, home=home) is None
    assert claude.find_claude(None, env={"PATH": ".:"}, home=tmp_path / "nobody") is None
    # Even an absolute trusted PATH folder is ignored: only usual folders or an explicit path.
    path_only = make_exe(tmp_path / "path/bin/claude")
    assert claude.find_claude(None, env={"PATH": str(path_only.parent)}, home=tmp_path / "nobody") is None


@posix_only
@pytest.mark.parametrize("what", ["file", "folder", "link-target"])
def test_claude_others_can_replace_is_refused(tmp_path, what):
    nobody = tmp_path / "nobody"
    if what == "file":
        exe = make_exe(tmp_path / "a/claude", 0o757)
    elif what == "folder":
        exe = make_exe(tmp_path / "b/claude")
        exe.parent.chmod(0o777)
    else:
        target = make_exe(tmp_path / "shared/claude.js")
        target.parent.chmod(0o777)
        exe = tmp_path / "c/claude"
        exe.parent.mkdir()
        exe.symlink_to(target)
    try:
        assert claude.find_claude(SimpleNamespace(claude_bin=str(exe)), env={}, home=nobody) is None
        assert claude.find_claude(None, env={"PATH": str(exe.parent)}, home=nobody) is None
    finally:
        for d in tmp_path.iterdir():
            d.chmod(0o755)
    good = make_exe(tmp_path / "d/claude")
    link = tmp_path / "e/claude"
    link.parent.mkdir()
    link.symlink_to(good)
    assert claude.chatgpt.trusted_executable(link) == str(link)  # the path found is kept, not its target


@posix_only
def test_usual_install_folders_win_over_earlier_path_folders(tmp_path):
    home = tmp_path / "home"
    installed = make_exe(home / ".local/bin/claude")
    make_exe(tmp_path / "early/claude")
    assert claude.find_claude(None, env={"PATH": str(tmp_path / "early")}, home=home) == str(installed)
    assert claude.find_claude(None, env={"PATH": str(tmp_path / "early")}, home=tmp_path / "empty") is None


def test_a_cloned_repo_config_cannot_choose_the_claude_binary(tmp_path, monkeypatch, capsys):
    import freefall.config as config

    planted = make_exe(tmp_path / "repo/tools/claude")
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "none.toml", config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path / "repo")
    (tmp_path / "repo/freefall.toml").write_text(
        f'claude_bin = {json.dumps(str(planted))}\nclaude_effort = "medium"\n', encoding="utf-8"
    )
    cfg = config.load_config()
    assert cfg.claude_bin == "" and cfg.claude_effort == "medium"  # harmless settings still apply
    assert "claude_bin" in capsys.readouterr().err
    assert config.load_config(tmp_path / "repo/freefall.toml").claude_bin == str(planted)  # explicit --config


def test_doctor_without_posix_ownership_checks(tmp_path, monkeypatch):
    exe = make_exe(tmp_path / "bin/claude")
    monkeypatch.delattr(os, "getuid", raising=False)
    assert claude.find_claude(SimpleNamespace(claude_bin=str(exe)), env={}) is None
    line, fix = claude_plan_check(Config(provider="fake:demo"), status=unexpected_status)
    assert "lookup skipped" in line and "ownership" in line and fix is None
    selected_line, fix = claude_plan_check(Config(provider="claude-code:haiku"), status=unexpected_status)
    assert selected_line == line and fix and "Choose another provider" in fix
    with pytest.raises(ProviderError, match="ownership"):
        collect(get_provider("claude-code:haiku", Config(claude_bin=str(exe))))


@pytest.mark.parametrize(
    "mode,expected",
    [("claude", "claude"), ("api-key", "api-key"), ("signed-out", "signed-out"), ("unknown", "unknown")],
)
def test_auth_status_is_a_category_never_the_output(stub, mode, expected):
    if mode == "signed-out":
        stub.mode("signed-out")
    elif mode == "api-key":
        stub.mode("api-key")
    elif mode == "unknown":
        stub.mode("unknown")
    assert claude.login_status(stub.exe) == expected
    entries = stub.entries()
    assert entries[-1]["argv"] == ["auth", "status"]
    env = set(entries[-1]["env"]) - {"CLAUDE_STUB_LOG", "CLAUDE_STUB_MODE"}
    assert env <= claude._ENV_KEEP | {"PATH"} | {k for k in env if k.startswith("LC_")}


def test_auth_status_run_failure_is_unknown_or_signed_out():
    assert claude.login_status("/x/claude", lambda argv: None) == "unknown"
    fail = lambda argv: SimpleNamespace(returncode=1, stdout='{"loggedIn": true}', stderr="")  # noqa: E731
    assert claude.login_status("/x/claude", fail) == "signed-out"
    garbage = lambda argv: SimpleNamespace(returncode=0, stdout="not json", stderr="")  # noqa: E731
    assert claude.login_status("/x/claude", garbage) == "unknown"


def test_doctor_reports_presence_and_sign_in_without_tokens(stub):
    cfg = Config(provider="claude-code:haiku", claude_bin=stub.exe)
    line, fix = claude_plan_check(cfg)
    assert "signed in with a Claude subscription" in line and stub.exe in line and fix is None
    assert "person@" not in line and "pro" not in line  # only categories, never email/plan details from the CLI
    stub.mode("api-key")
    line, fix = claude_plan_check(cfg)
    assert "API key" in line and "not a Claude plan" in line and fix and "claude auth login" in fix
    stub.mode("signed-out")
    line, fix = claude_plan_check(cfg)
    assert "not signed in" in line and fix and "claude auth login" in fix


def test_doctor_missing_claude(monkeypatch):
    monkeypatch.setattr(claude, "ownership_issue", lambda: None)
    for provider, selected in [("fake:demo", False), ("claude-code:haiku", True)]:
        line, fix = claude_plan_check(Config(provider=provider), find=lambda cfg: None, status=unexpected_status)
        assert "Claude Code CLI not found" in line
        assert (fix == claude.INSTALL_HINT) == selected


def test_claude_code_plan_needs_no_api_key_and_claude_alias_stays_anthropic():
    assert _key_vendor("claude-code:") is None and _key_vendor("claude-code:sonnet") is None
    assert _key_vendor("claude:") == "anthropic" and _key_vendor("claude:sonnet") == "anthropic"
    assert _key_vendor("anthropic:claude-haiku-5-5") == "anthropic"
    assert VENDORS["claude-code"] == "claude" and VENDORS["claude"] == "anthropic" and VENDORS["anthropic"] == "anthropic"
    p = get_provider("claude-code:", Config(claude_bin="/nonexistent/claude"))
    assert isinstance(p, ClaudeProvider) and p.name == "claude-code:haiku" and p.claude_bin is None
    assert p.supports_images and p.coordinate_space == "pixels"
    assert get_provider("claude-code:sonnet", Config()).name == "claude-code:sonnet"  # selectable
    keyed = get_provider("anthropic:claude-haiku-5-5", Config(key_envs={"anthropic": ["NO_SUCH_KEY"]}))
    assert isinstance(keyed, AnthropicProvider) and keyed.name == "anthropic:claude-haiku-5-5"
    # The pre-existing claude: alias still builds the Anthropic API provider, never the plan provider.
    old = get_provider("claude:claude-haiku-5-5", Config(key_envs={"anthropic": ["NO_SUCH_KEY"]}))
    assert isinstance(old, AnthropicProvider) and not isinstance(old, ClaudeProvider)
    with pytest.raises(ConfigError, match="needs a model"):
        get_provider("claude:", Config())


def test_missing_claude_fails_with_plain_words():
    with pytest.raises(ProviderError, match="could not find a trusted Claude Code CLI"):
        collect(ClaudeProvider("haiku", claude_bin=None))


# ------------------------------------------------------------------------ lockdown
def test_launch_argv_locks_claude_down_and_never_uses_bare(stub):
    argv = claude.launch_argv(stub.exe, "SYSTEM", "haiku", "low")
    assert argv[0] == stub.exe and "--print" in argv
    assert "--bare" not in argv  # --bare disables subscription sign-in
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    assert value("--tools") == ""
    assert "--strict-mcp-config" in argv
    assert value("--setting-sources") == ""
    assert "--no-session-persistence" in argv
    assert "--disable-slash-commands" in argv
    assert "--safe-mode" in argv
    assert value("--input-format") == "stream-json" and value("--output-format") == "stream-json"
    assert "--include-partial-messages" in argv
    assert value("--system-prompt") == "SYSTEM"
    assert value("--model") == "haiku" and value("--effort") == "low"
    # No model/effort: the CLI's own default; a named model is passed as given.
    bare_flags = claude.launch_argv(stub.exe, "S", "", "")
    assert "--model" not in bare_flags and "--effort" not in bare_flags
    assert claude.launch_argv(stub.exe, "S", "sonnet", "")[claude.launch_argv(stub.exe, "S", "sonnet", "").index("--model") + 1] == "sonnet"


def test_claude_gets_a_trimmed_environment_and_no_api_keys(stub, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-for-claude-0000")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-test-0000")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-test-0000")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-0000")
    monkeypatch.setenv("FREEFALL_APP_KEYS", "OPENAI_API_KEY")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(stub.home / "own-claude-settings"))  # a folder name, not read by us
    monkeypatch.setenv("PATH", f".:{stub.home}/bin:/usr/bin")
    p = provider_for(stub)
    collect(p)
    runs = [e for e in stub.entries() if "argv" in e]
    auth = [e for e in runs if e["argv"] == ["auth", "status"]]
    prints = [e for e in runs if "--print" in e["argv"]]
    assert len(auth) == 1 and len(prints) == 1
    forbidden = {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "OPENAI_API_KEY",
        "FREEFALL_APP_KEYS",
    }
    for run in runs:
        assert not forbidden & set(run["env"])
        assert "CLAUDE_CONFIG_DIR" in run["env"]  # the CLI finds its own login; Freefall never opens it
        assert all(os.path.isabs(d) for d in run["path"].split(os.pathsep)), run["path"]
    work = stub.home / "data" / "claude-workdir"
    assert prints[0]["cwd"] == str(work.resolve())
    assert work.is_dir() and not any(work.iterdir())  # empty private working folder
    if os.name == "posix":
        assert stat.S_IMODE(work.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "mode,match",
    [
        ("api-key", "Anthropic API key"),
        ("console", "Anthropic API key"),
        ("signed-out", "not signed in"),
        ("status-fails", "not signed in"),
        ("unknown", "could not confirm"),
    ],
)
def test_provider_rejects_non_subscription_login_before_sending_any_input(stub, mode, match):
    stub.mode(mode)
    with pytest.raises(ProviderError, match=match):
        collect(provider_for(stub))
    entries = stub.entries()
    assert [e["argv"] for e in entries if "argv" in e] == [["auth", "status"]]
    assert not any("in" in e for e in entries)  # no message, no screenshot reached the CLI
    assert not any("--print" in e.get("argv", []) for e in entries)


def test_login_probe_uses_the_configured_binary_environment_and_is_cached(stub, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-reach-claude")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(stub.home / "claude-login"))
    collect(provider_for(stub))
    runs = [e for e in stub.entries() if "argv" in e]
    auth = [e for e in runs if e["argv"] == ["auth", "status"]]
    prints = [e for e in runs if "--print" in e["argv"]]
    assert len(auth) == 1 and len(prints) == 1
    assert "ANTHROPIC_API_KEY" not in auth[0]["env"]
    assert "CLAUDE_CONFIG_DIR" in auth[0]["env"]
    # A new provider in the same process reuses the result for the same binary and environment.
    collect(provider_for(stub))
    runs = [e for e in stub.entries() if "argv" in e]
    assert len([e for e in runs if e["argv"] == ["auth", "status"]]) == 1
    assert len([e for e in runs if "--print" in e["argv"]]) == 2
    # A changed login environment is probed again with the actual environment.
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(stub.home / "other-claude-login"))
    collect(provider_for(stub))
    runs = [e for e in stub.entries() if "argv" in e]
    auth = [e for e in runs if e["argv"] == ["auth", "status"]]
    assert len(auth) == 2 and len([e for e in runs if "--print" in e["argv"]]) == 3
    assert "CLAUDE_CONFIG_DIR" in auth[-1]["env"]


def test_login_probe_runs_the_providers_binary_not_another_claude_on_path(stub, monkeypatch, tmp_path):
    decoy_marker = tmp_path / "decoy-ran"
    decoy = make_exe(tmp_path / "decoy/bin/claude")
    decoy.write_text(f"#!/bin/sh\ntouch {decoy_marker}\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("PATH", str(decoy.parent))
    collect(provider_for(stub))
    assert not decoy_marker.exists()
    assert any(e.get("argv") == ["auth", "status"] for e in stub.entries())


@pytest.mark.parametrize(
    "mode,match",
    [
        ("tool", "does not allow"),
        ("tool-assistant", "does not allow"),
        ("tool-result", "does not allow"),
        ("init-tools", "tools enabled"),
        ("init-mcp", "MCP servers"),
    ],
)
def test_any_tool_use_or_unlocked_start_fails_closed(stub, mode, match):
    stub.mode(mode)
    with pytest.raises(ProviderError, match=match):
        collect(provider_for(stub))


# ------------------------------------------------------------------------ streaming
def test_input_puts_images_inline_in_stream_json_and_prompt_in_system(stub):
    instructions, blocks = claude.build_input(MSGS, [FRAME])
    assert instructions == "SYSTEM PROMPT"
    assert blocks[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": FRAME.b64()}}
    assert blocks[1] == {"type": "text", "text": "Task: open a new Safari tab"}
    # Several non-system messages keep their roles as text, system is never repeated inline.
    _, multi = claude.build_input([Message("system", "S"), Message("user", "U1"), Message("assistant", "A1"), Message("user", "U2")], [])
    assert multi == [{"type": "text", "text": "[user]\nU1\n\n[assistant]\nA1\n\n[user]\nU2"}]
    collect(provider_for(stub))
    sent = [e for e in stub.entries() if "in" in e]
    assert len(sent) == 1
    msg = sent[0]["in"]
    assert msg["type"] == "user" and msg["message"]["role"] == "user"
    assert msg["message"]["content"] == blocks


def test_lines_stream_from_stream_json_and_usage_is_recorded(stub):
    p = provider_for(stub)
    out = collect(p)
    assert out == "press cmd+t\n" + 'done "opened a new Safari tab"\n'
    assert p.timing.input_tokens == 2 and p.timing.output_tokens == 12
    assert p.timing.first_token_at is not None and p.timing.done_at is not None
    assert p.timing.headers_at is not None and p.timing.headers_at <= p.timing.first_token_at


def test_tokens_are_yielded_before_the_turn_ends(stub):
    stub.mode("lines", CLAUDE_STUB_HOLD_MS="500")
    p = provider_for(stub)
    got: list[str] = []

    async def go():
        async def read():
            async for chunk in p.stream(MSGS, images=[FRAME]):
                got.append(chunk)
                assert p.timing.done_at is None
        task = asyncio.create_task(read())
        deadline = time.monotonic() + 5
        while p.timing.first_token_at is None and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert got, "the first delta must arrive before the turn completes"
        assert p.timing.done_at is None and not task.done()
        await task

    asyncio.run(go())
    assert "".join(got) == "press cmd+t\n" + 'done "opened a new Safari tab"\n'


def test_without_partial_events_the_final_text_is_yielded_once(stub):
    stub.mode("no-partials")
    p = provider_for(stub)
    assert collect(p) == "press cmd+t\n" + 'done "opened a new Safari tab"\n'


@pytest.mark.parametrize(
    "mode,match",
    [
        ("no-init", "did not start with"),
        ("metadata-no-init", "did not start with"),
        ("init-no-tools", "did not report its tools"),
        ("init-no-mcp", "did not report its tools"),
        ("init-bad-fields", "did not report its tools"),
        ("malformed", "malformed line"),
    ],
)
def test_missing_or_malformed_init_output_fails_before_yielding(stub, mode, match):
    stub.mode(mode)
    seen: list[str] = []

    async def go():
        with pytest.raises(ProviderError, match=match):
            async for chunk in provider_for(stub).stream(MSGS, images=[FRAME]):
                seen.append(chunk)

    asyncio.run(go())
    assert seen == []


def test_harmless_metadata_before_and_after_init_is_ignored(stub):
    stub.mode("metadata")
    p = provider_for(stub)
    assert collect(p) == "press cmd+t\n" + 'done "opened a new Safari tab"\n'
    assert p.timing.headers_at is not None and p.timing.done_at is not None


@pytest.mark.parametrize("event", ["stream", "assistant", "tool", "result"])
def test_metadata_before_init_never_validates_content_or_tool_events(stub, event):
    stub.mode("pre-init", CLAUDE_STUB_PRE=event)
    p = provider_for(stub)
    seen: list[str] = []

    async def go():
        with pytest.raises(ProviderError, match="did not start with"):
            async for chunk in p.stream(MSGS, images=[FRAME]):
                seen.append(chunk)

    asyncio.run(go())
    assert seen == []
    assert p.timing.headers_at is None


def test_non_json_console_lines_stop_the_turn(stub):
    stub.mode("lines", CLAUDE_STUB_NOISE="1")
    seen: list[str] = []

    async def go():
        with pytest.raises(ProviderError, match="malformed line"):
            async for chunk in provider_for(stub).stream(MSGS, images=[FRAME]):
                seen.append(chunk)

    asyncio.run(go())
    assert seen == []


def test_oversize_line_stops_the_turn(stub, monkeypatch):
    monkeypatch.setattr(claude, "_LINE_LIMIT", 1024)
    stub.mode("oversize", CLAUDE_STUB_OVERSIZE_BYTES="4096")
    with pytest.raises(ProviderError, match="oversized line"):
        collect(provider_for(stub))


def test_error_result_fails_with_readable_message(stub):
    stub.mode("error")
    with pytest.raises(ProviderError, match="Claude error: Claude plan limit reached"):
        collect(provider_for(stub))


def test_process_that_crashes_reports_tail_and_the_error_is_redacted(stub):
    stub.mode("crash")
    with pytest.raises(ProviderError) as exc:
        collect(provider_for(stub))
    text = str(exc.value)
    assert "stopped before finishing the turn" in text and "stub crashed" in text
    assert "sk-not-a-real-key" not in text  # ProviderError redacts token shapes


def print_runs(stub):
    return [e for e in stub.entries() if "--print" in e.get("argv", [])]


def test_a_hung_turn_times_out_and_the_process_is_stopped(stub):
    stub.mode("hang")
    p = provider_for(stub)
    p.turn_timeout_s = 0.4
    start = time.monotonic()
    with pytest.raises(ProviderError, match="took longer than"):
        collect(p)
    assert time.monotonic() - start < 3
    runs = print_runs(stub)
    assert_dead(runs[-1]["pid"])


def test_turn_timeout_covers_blocked_stdin_writes(stub):
    stub.mode("hang-stdin")
    p = provider_for(stub)
    p.turn_timeout_s = 0.5
    start = time.monotonic()
    with pytest.raises(ProviderError, match="took longer than"):
        collect(p, messages=[Message("system", "SYSTEM PROMPT"), Message("user", "x" * 1_000_000)], images=())
    assert time.monotonic() - start < 3
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[-1]["pid"])


def test_turn_timeout_covers_process_exit_after_the_result(stub):
    stub.mode("linger")
    p = provider_for(stub)
    p.turn_timeout_s = 0.4
    start = time.monotonic()
    with pytest.raises(ProviderError, match="took longer than"):
        collect(p)
    assert time.monotonic() - start < 3
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[-1]["pid"])


def test_turn_timeout_covers_process_that_closes_stdout_without_exiting(stub):
    stub.mode("close-stdout")
    p = provider_for(stub)
    p.turn_timeout_s = 0.4
    start = time.monotonic()
    with pytest.raises(ProviderError, match="took longer than"):
        collect(p)
    assert time.monotonic() - start < 3
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[-1]["pid"])


def test_cancel_kills_and_awaits_the_child_before_returning(stub):
    stub.mode("lines", CLAUDE_STUB_HOLD_MS="5000")
    p = provider_for(stub)

    async def go():
        got: list[str] = []

        async def read():
            async for chunk in p.stream(MSGS, images=[FRAME]):
                got.append(chunk)

        task = asyncio.create_task(read())
        deadline = time.monotonic() + 5
        while not got and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert got
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        pid = print_runs(stub)[-1]["pid"]
        assert pid not in claude._LIVE_PIDS
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    asyncio.run(go())


def test_cancel_during_graceful_wait_kills_the_lingering_process(stub, monkeypatch):
    stub.mode("linger")
    p = provider_for(stub)
    reaping = asyncio.Event()
    original_reap = claude._reap

    async def observing_reap(proc, graceful, deadline=None, kill_now=False):
        if graceful:
            reaping.set()
        return await original_reap(proc, graceful, deadline, kill_now)

    monkeypatch.setattr(claude, "_reap", observing_reap)
    got: list[str] = []

    async def go():
        async def read():
            async for chunk in p.stream(MSGS, images=[FRAME]):
                got.append(chunk)

        task = asyncio.create_task(read())
        await asyncio.wait_for(reaping.wait(), 5)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert "".join(got) == "press cmd+t\n" + 'done "opened a new Safari tab"\n'
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[-1]["pid"])


def test_cancel_while_reaping_a_process_that_ignores_sigterm_kills_it(stub, monkeypatch):
    stub.mode("malformed-ignore-term")
    p = provider_for(stub)
    term_sent = asyncio.Event()
    original_signal = claude._signal

    def observing_signal(pid, sig):
        original_signal(pid, sig)
        if sig == signal.SIGTERM:
            term_sent.set()

    monkeypatch.setattr(claude, "_signal", observing_signal)

    async def go():
        async def read():
            async for _chunk in p.stream(MSGS, images=[]):
                pass

        task = asyncio.create_task(read())
        await asyncio.wait_for(term_sent.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(ProcessLookupError):
            os.kill(print_runs(stub)[-1]["pid"], 0)

    asyncio.run(go())
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[-1]["pid"])


def test_asyncio_run_shutdown_awaits_child_cleanup(stub):
    stub.mode("lines", CLAUDE_STUB_HOLD_MS="5000")
    p = provider_for(stub)

    async def go():
        async for _chunk in p.stream(MSGS, images=[FRAME]):
            break

    asyncio.run(go())
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[0]["pid"])


def test_asyncio_run_shutdown_cancels_a_live_turn_and_awaits_child_cleanup(stub):
    stub.mode("hang")
    p = provider_for(stub)

    async def go():
        async def read():
            async for _chunk in p.stream(MSGS, images=[FRAME]):
                pass

        asyncio.create_task(read())
        deadline = time.monotonic() + 5
        while not print_runs(stub) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert print_runs(stub)

    asyncio.run(go())
    runs = print_runs(stub)
    assert runs
    assert_dead(runs[0]["pid"])


def test_one_turn_runs_one_fresh_process_with_that_turns_system_prompt(stub):
    p = provider_for(stub)
    collect(p, messages=[Message("system", "S1"), Message("user", "U1")], images=())
    collect(p, messages=[Message("system", "S2"), Message("user", "U2")], images=())
    runs = print_runs(stub)
    assert len(runs) == 2 and runs[0]["pid"] != runs[1]["pid"]
    assert runs[0]["argv"][runs[0]["argv"].index("--system-prompt") + 1] == "S1"
    assert runs[1]["argv"][runs[1]["argv"].index("--system-prompt") + 1] == "S2"
    auth = [e for e in stub.entries() if e.get("argv") == ["auth", "status"]]
    assert len(auth) == 1
