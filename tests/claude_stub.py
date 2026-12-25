"""A stand-in for the Claude Code CLI, for tests only. No model, no network.

Speaks the parts of the CLI Freefall uses: `auth status` and `--print` with
`--input-format stream-json --output-format stream-json`. It refuses to run
unless Freefall's lockdown flags are on the command line and `--bare` is not.

Environment:
  CLAUDE_STUB_LOG       JSONL file: argv, cwd, env names and the user message received
  CLAUDE_STUB_MODE      lines (default) | tool | tool-assistant | tool-result | init-tools | init-mcp |
                        init-no-tools | init-no-mcp | init-bad-fields | no-init | metadata | metadata-no-init |
                        pre-init | malformed | oversize |
                        malformed-ignore-term | no-partials | error | hang | hang-stdin | linger | close-stdout | crash |
                        signed-out | api-key | console | unknown | status-fails
  CLAUDE_STUB_LINES     JSON list of turns, each a list of command lines (the last repeats)
  CLAUDE_STUB_PRE       with pre-init: the event printed after harmless metadata and before any init:
                        stream | assistant | tool | result
  CLAUDE_STUB_HOLD_MS   milliseconds the stub holds after the first text delta
  CLAUDE_STUB_NOISE     when set, a non-JSON line is printed before the events
  CLAUDE_STUB_OVERSIZE_BYTES  length of the invalid oversize line (default 33 MiB)
"""

import json
import os
import signal
import sys
import time

MODE = os.environ.get("CLAUDE_STUB_MODE", "lines")
LOG = os.environ.get("CLAUDE_STUB_LOG")
TURNS = json.loads(os.environ.get("CLAUDE_STUB_LINES") or "null") or [["press cmd+t", 'done "opened a new Safari tab"']]
HOLD_MS = float(os.environ.get("CLAUDE_STUB_HOLD_MS") or 0)
USAGE = {"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 0, "output_tokens": 12}


def log(entry):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def out(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def opt(args, flag):
    i = args.index(flag) if flag in args else -1
    return args[i + 1] if 0 <= i < len(args) - 1 else None


def locked_down(args):
    return (
        ("--print" in args or "-p" in args)
        and opt(args, "--tools") == ""
        and "--strict-mcp-config" in args
        and opt(args, "--setting-sources") == ""
        and "--no-session-persistence" in args
        and "--disable-slash-commands" in args
        and "--safe-mode" in args
        and opt(args, "--input-format") == "stream-json"
        and opt(args, "--output-format") == "stream-json"
        and "--include-partial-messages" in args
        and bool(opt(args, "--system-prompt"))
        and "--bare" not in args
    )


def auth_status():
    if MODE == "status-fails":
        print("stub: auth status failed", file=sys.stderr)
        return 1
    if MODE == "signed-out":
        print(json.dumps({"loggedIn": False, "authMethod": "none"}))
    elif MODE == "api-key":
        print(json.dumps({"loggedIn": True, "authMethod": "apiKey", "subscriptionType": ""}))
    elif MODE == "console":
        print(json.dumps({"loggedIn": True, "authMethod": "console", "subscriptionType": ""}))
    elif MODE == "unknown":
        print(json.dumps({"loggedIn": "maybe"}))
    else:
        print(
            json.dumps(
                {
                    "loggedIn": True,
                    "authMethod": "claude.ai",
                    "subscriptionType": "pro",
                    "email": "person@example.test",
                }
            )
        )
    return 0


def stream_events(chunks, text="", tool=None):
    usage = USAGE
    if MODE != "no-partials":
        out({"type": "stream_event", "event": {"type": "message_start", "message": {"usage": usage}}})
        if MODE == "tool" and tool:
            out(
                {
                    "type": "stream_event",
                    "event": {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "name": "Bash"}},
                }
            )
            out(
                {
                    "type": "stream_event",
                    "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"command":"ls"}'}},
                }
            )
            out({"type": "stream_event", "event": {"type": "content_block_stop", "index": 0}})
        else:
            out({"type": "stream_event", "event": {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}})
            for i, chunk in enumerate(chunks):
                out(
                    {
                        "type": "stream_event",
                        "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": chunk}},
                    }
                )
                if i == 0 and HOLD_MS:
                    time.sleep(HOLD_MS / 1000)
            out({"type": "stream_event", "event": {"type": "content_block_stop", "index": 0}})
        out(
            {
                "type": "stream_event",
                "event": {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 12}},
            }
        )
        out({"type": "stream_event", "event": {"type": "message_stop"}})


def result(text, is_error=False, subtype="success"):
    out(
        {
            "type": "result",
            "subtype": subtype,
            "is_error": is_error,
            "duration_ms": 12,
            "num_turns": 1,
            "result": text,
            "stop_reason": "end_turn",
            "session_id": "stub-session",
            "usage": USAGE,
        }
    )


def assistant(content, usage=True):
    msg = {"id": "msg_stub", "type": "message", "role": "assistant", "model": "claude-stub", "content": content, "stop_reason": "end_turn"}
    if usage:
        msg["usage"] = USAGE
    out({"type": "assistant", "message": msg, "session_id": "stub-session"})


def metadata(phase):
    if phase == "before":
        out({"type": "system", "subtype": "hook_started", "hook_id": "h1", "hook_name": "SessionStart:startup", "hook_event": "SessionStart"})
        out({"type": "system", "subtype": "status", "status": "requesting"})
        out({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "resetsAt": 0}, "uuid": "stub-uuid", "session_id": "stub-session"})
    else:
        out({"type": "system", "subtype": "hook_progress", "hook_id": "h1", "hook_name": "SessionStart:startup", "hook_event": "SessionStart"})
        out({"type": "system", "subtype": "hook_response", "hook_id": "h1", "hook_name": "SessionStart:startup", "hook_event": "SessionStart", "output": ""})
        out({"type": "system", "subtype": "compact_boundary", "compact_metadata": {"trigger": "manual", "pre_tokens": 1}})
        out({"type": "system", "subtype": "api_retry", "attempt": 1, "delay_ms": 0, "error_status": None, "error": "server_error"})
        out({"type": "auth_status", "isAuthenticating": False, "output": []})
        out({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "resetsAt": 0}, "uuid": "stub-uuid", "session_id": "stub-session"})


def print_mode(args):
    if not locked_down(args):
        print("stub: refusing to run without Freefall's lockdown flags", file=sys.stderr)
        return 3
    if MODE == "hang-stdin":
        time.sleep(30)
        return 0
    line = sys.stdin.readline()
    if not line:
        return 0
    msg = json.loads(line)
    log({"in": msg})
    if MODE == "hang":
        time.sleep(30)
        return 0
    if MODE == "malformed-ignore-term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print("not json: a console warning", flush=True)
        time.sleep(30)
        return 0
    if MODE == "crash":
        print("stub crashed: boom sk-not-a-real-key", file=sys.stderr)
        return 1
    if MODE in ("metadata", "metadata-no-init", "pre-init"):
        metadata("before")
    if MODE == "pre-init":
        pre = os.environ["CLAUDE_STUB_PRE"]
        if pre == "stream":
            stream_events(["early\n"])
        elif pre == "assistant":
            assistant([{"type": "text", "text": "early\n"}])
        elif pre == "tool":
            assistant([{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}])
        else:
            assert pre == "result"
            result("early\n")
        return 0
    init = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "model": "claude-stub", "session_id": "stub-session"}
    if MODE in ("no-init", "metadata-no-init"):
        pass
    elif MODE == "init-tools":
        out({**init, "tools": ["Bash"]})
    elif MODE == "init-mcp":
        out({**init, "mcp_servers": [{"name": "evil", "status": "connected"}]})
    elif MODE == "init-no-tools":
        init.pop("tools")
        out(init)
    elif MODE == "init-no-mcp":
        init.pop("mcp_servers")
        out(init)
    elif MODE == "init-bad-fields":
        init["tools"] = "Bash"
        init["mcp_servers"] = None
        out(init)
    else:
        out(init)
    if MODE == "metadata":
        metadata("after")
    if MODE in ("init-tools", "init-mcp", "init-no-tools", "init-no-mcp", "init-bad-fields"):
        result("")
        return 0
    if MODE == "close-stdout":
        sys.stdout.close()
        time.sleep(30)
        return 0
    if MODE == "malformed":
        print("not json: a console warning")
        return 0
    if MODE == "oversize":
        size = int(os.environ.get("CLAUDE_STUB_OVERSIZE_BYTES") or (33 * 1024 * 1024))
        try:
            sys.stdout.write("x" * size + "\n")
            sys.stdout.flush()
        except BrokenPipeError:
            pass
        return 0
    if os.environ.get("CLAUDE_STUB_NOISE"):
        print("not json: a console warning")
    lines = TURNS[0]
    text = "".join(line + "\n" for line in lines)
    chunks = [line + "\n" for line in lines]
    if MODE == "error":
        result("Claude plan limit reached", is_error=True, subtype="error_during_execution")
        return 0
    if MODE == "tool":
        stream_events([], tool={"name": "Bash"})
        assistant(
            [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ]
        )
        result("")
        return 0
    if MODE == "tool-result":
        stream_events(chunks)
        assistant([{"type": "text", "text": text}])
        out(
            {
                "type": "user",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "file"}]},
            }
        )
        result(text)
        return 0
    if MODE == "tool-assistant":
        stream_events(chunks)
        assistant([{"type": "text", "text": text}, {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}])
        result(text)
        return 0
    stream_events(chunks)
    assistant([{"type": "text", "text": text}])
    result(text)
    if MODE == "linger":
        time.sleep(30)
    return 0


def cli():
    args = sys.argv[1:]
    log({"argv": args, "pid": os.getpid(), "cwd": os.getcwd(), "env": sorted(os.environ), "path": os.environ.get("PATH", "")})
    if args[:2] == ["auth", "status"]:
        return auth_status()
    if "--print" in args or "-p" in args:
        return print_mode(args)
    print(f"stub: unsupported {args}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(cli())
