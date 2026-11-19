"""Claude Code route adapter: Claude through ``claude -p`` on a Claude subscription, with the agent's own loop kept.

**What is kept.** The agent (mini-swe-agent, hosted by Taste) runs its own loop, prompts, tool and parser, and its
commands still run in the task's container through the host. Claude Code only carries each model call: it is given
the agent's system prompt in place of its own (``--system-prompt-file``), none of its own tools (``--tools ""``), and
one tool through a tool server of ours (``taste.providers.claude_code_mcp``): the agent's own tool, with its own
description and schema, which runs nothing. When the model calls it, the call is handed back to the agent as this
adapter's reply, exactly as the Anthropic route hands back a ``tool_use`` block; the agent runs the command; the next
request carries the observation as the call's result, and this adapter answers the waiting call with it, word for
word. One ``claude`` process serves an attempt for as long as the conversation only grows, so each step is one model
call, with no process start and Claude Code's own prompt caching.

**What Claude Code adds**, measured with the real binary against a local stand-in for the Messages API (tests): two
fixed system blocks before the agent's prompt (a billing header and "You are a Claude agent, built on Anthropic's
Claude Agent SDK."); an environment note, as a system message, once per process (its working folder "/", "Is a git
repository: false", the host's platform, shell and OS, the date, the model's name and knowledge cutoff, and a line
about running Python with ``-I`` on downloaded files): after the first message of a new process, or after the answer
of a waiting call on resume; the line "Continue from where you left off." after the result of a call answered on
resume; in its own copy of a call (and so in its later requests), a ``\\uXXXX`` written as text turned into its
character, while the agent runs the call as the model wrote it (``cc_inputs_reformatted``); on a resumed session,
a system message with no text and the request's own effort
(``output_config``) right after the first message; the tool's name with its server's prefix (``mcp__msw__bash`` for ``bash``; the reply here gives the agent its
own name back); a tool result sent as one text block rather than a string; and its own thinking blocks kept in the
turns it made in the running process (a conversation this adapter writes has none, as on the Anthropic route). Where
the note and the "Continue" line fall depends on how the attempt started (``cc_start``): a restart starts new, a
resumed episode resumes a waiting call; within a condition it is the same at every budget. Each reply records how its
process started, the request shape Claude Code sent and every request it made.

**After a reply the agent drops.** mini-swe-agent drops a reply with no call and puts its own message after the last
observation. Claude Code's own session is then resumed at the entry before that reply (``--resume-session-at``) with
the agent's message (``rewound_with_message``), so every earlier block, thinking included, is unchanged and the cache
holds. Right after keep going's rejection the cache misses once (``rewound_after_continue``: Claude Code moves its
environment note after the new message and adds a newline to its "Continue" line).

**Where an earlier conversation comes from.** A conversation the running process did not make itself (a branch's
replayed steps, a first live call of a resumed episode, a call after a lost reply) is written by this adapter as a
session file in Claude Code's own line format and resumed. If its last turn ends with one tool call whose result is
the request's last message (keep going: the rejection as the output of the submit command), that call is marked
waiting ("deferred", Claude Code's documented mechanism for a host that answers a call later), and resuming answers
it with that result. Otherwise the request's last message is the resumed session's prompt. A conversation with no
reply yet is a new session whose first message is the request's.

**Prices and limits.** Usage is read from the reply's own stream (``--include-partial-messages``: the Messages API's
events) and priced by the table as on the Anthropic route (a cache write at the 5-minute rate, which Claude Code is
told to use: ``FORCE_PROMPT_CACHING_5M``), so a budget means what it means there. Claude Code's own extra calls
(a non-streaming retry, a refusal retry or fallback, another model) are switched off; its recovery calls after a reply
cut short or empty are prevented by ending the process as soon as the stream shows such a reply, and every request
it records is counted against the replies seen (``cc_unseen_requests``). The subscription's own limit reports are recorded with each reply. A usage-limit refusal, a login
failure or a refused request is not transient; a process that died, a timeout or a dropped stream is.

**The token** is the route's key: passed to ``claude`` only through its environment (``CLAUDE_CODE_OAUTH_TOKEN``),
never on a command line, in a file or in a log. The child's environment is built from an allowlist.

The route is ``https://claude-code.invalid/<version>/``: the binary is ``/opt/claude-code/<version>/claude``.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from taste.providers._anthropic_route import AnthropicRouteProvider, _to_messages, _to_tool, _to_usage
from taste.providers.azure_openai import AzureOpenAIConfig, claude_code_version
from taste.providers.base import Completion, CompletionRequest, ProtocolFailure

BINARY_ROOT = Path("/opt/claude-code")
SERVER = "msw"
PREFIX = f"mcp__{SERVER}__"
MCP_SCRIPT = Path(__file__).with_name("claude_code_mcp.py")
# How long a new process may take to reach its first event.
START_SECONDS = 120.0
# How long the request shape may take to appear in the session file after the first reply.
AUDIT_SECONDS = 10.0
# Claude Code's own resends of a declined request (the Anthropic route resends up to five).
CLI_RETRIES = 5
# The environment passed through from the caller's, if set; everything else is set here.
PASSED = ("PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS")
SETTINGS = {"attribution": {"commit": "", "pr": ""}, "includeCoAuthoredBy": False}
CONTINUE_LINE = "Continue from where you left off."
# The one line Claude Code puts before a replaced system prompt, as measured; any other is refused (see _audit).
FINE_STOPS = ("end_turn", "tool_use")
# Written in the process's home when the subscription refuses for its limit, for the run's limit guard to see.
USAGE_MARK = "USAGE_LIMIT"
# The additions Claude Code may send the model (rendered attachments): its environment note's three parts. Any other
# (a reminder, a nudge, a budget note) ends the attempt: the agent would not be the study's.
SENT_ADDITIONS = frozenset({"environment", "model", "date"})
IDENTITY_LINES = frozenset({"You are a Claude agent, built on Anthropic's Claude Agent SDK.",
                            "You are Claude Code, Anthropic's official CLI for Claude."})


class ClaudeCodeError(RuntimeError):
    """Claude Code could not give a reply: its kind, whether asking again could help, and what it said."""

    def __init__(self, kind: str, message: str, *, transient: bool) -> None:
        super().__init__(f"claude_code {kind}: {message[:500]}")
        self.kind, self.transient = kind, transient


def binary_for(version: str, root: Path = BINARY_ROOT) -> Path:
    return root / version / "claude"


def child_environment(token: str, *, home: Path, max_tokens: int, environ=None) -> dict[str, str]:
    """The child's whole environment: an allowlist, the token, and Claude Code's switches."""
    source = os.environ if environ is None else environ
    env = {name: source[name] for name in PASSED if source.get(name)}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("LANG", "C.UTF-8")
    env.update({
        "HOME": str(home), "CLAUDE_CONFIG_DIR": str(home / "config"), "TMPDIR": str(home / "tmp"),
        "CLAUDE_CODE_OAUTH_TOKEN": token,
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_tokens), "CLAUDE_CODE_MAX_RETRIES": str(CLI_RETRIES),
        "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "DISABLE_AUTO_COMPACT": "1",
        # The agent's tool is offered at once, never behind a tool search.
        "ENABLE_TOOL_SEARCH": "false",
        # No call Claude Code would make on its own: no non-streaming resend, no refusal retry or fallback, no other
        # model; and cache writes of 5 minutes, the rate the table prices (the subscription's default is 1 hour).
        "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1", "CLAUDE_CODE_DISABLE_REFUSAL_RETRY": "1",
        "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1", "CLAUDE_CODE_NO_MODEL_FALLBACK": "1",
        "FORCE_PROMPT_CACHING_5M": "1",
        # No nudge to report progress to a user ("The user hasn't heard from you in a while..."), which Claude Code
        # otherwise adds after a quiet stretch (found in the paid sample, Nov 19; off: tested with its thresholds forced).
        "CLAUDE_CODE_SILENT_TURN_REMINDER": "0",
        # Two more notes the service can switch on for this model (a tokens-left count, the elapsed time): off.
        "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
        # No @-mention in a message read as a file or folder of the host (a task's "@etc/hosts" was, in a test), and
        # none of Claude Code's per-turn additions (with mentions off it still added "The user @-mentioned ..."):
        # its environment note stays (tested), and the check below refuses anything else that reaches the model.
        "CLAUDE_CODE_DISABLE_FILE_MENTIONS": "1", "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
        "CLAUDE_CODE_MODEL_CAPABILITIES": "-elapsed_time_reminder,-total_tokens_reminder,-timed_silent_turn_reminder",
        # The child's clock reads US Eastern standard time (UTC-5, no daylight saving), never the machine's zone:
        # every episode's environment note gives that date, and Claude Code's "The date has changed" note (refused
        # below, after its call is paid) can come only at 00:00 ET, not at a UTC machine's midnight (7 pm ET). Batches
        # end before 00:00 ET. A whole-hour Etc zone is honoured; POSIX and GMT+hh:mm offsets are not (review, Nov 19).
        "TZ": "Etc/GMT+5",
        # A call waits for the agent's command; an observation is never cut by Claude Code.
        "MCP_TOOL_TIMEOUT": "3600000", "MCP_TIMEOUT": "60000", "MAX_MCP_OUTPUT_TOKENS": "1000000",
    })
    return env


def project_dir(config: Path, cwd: str) -> Path:
    """Where Claude Code keeps the sessions of a working folder (each character not a letter or digit becomes '-')."""
    return config / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd)


def session_lines(session: str, cwd: str, version: str, model: str, turns: list[dict[str, Any]], *,
                  deferred: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """A conversation as Claude Code's session file, one line a turn; ``deferred``: the last turn's call left waiting."""
    base = {"sessionId": session, "cwd": cwd, "isSidechain": False, "userType": "external", "version": version,
            "timestamp": "2026-01-01T00:00:00.000Z"}
    lines, parent = [], None
    for turn in turns:
        ident = str(uuid.uuid4())
        message = {"role": turn["role"], "content": turn["content"]}
        if turn["role"] == "assistant":
            calls = any(block.get("type") == "tool_use" for block in turn["content"])
            message.update({"id": "msg_taste_" + ident.replace("-", "")[:20], "type": "message", "model": model,
                            "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
                            "usage": {"input_tokens": 0, "output_tokens": 0}})
        lines.append({**base, "type": turn["role"], "uuid": ident, "parentUuid": parent, "message": message})
        parent = ident
    if deferred is not None:
        lines.append({**base, "type": "attachment", "uuid": str(uuid.uuid4()), "parentUuid": parent,
                      "entrypoint": "sdk-cli", "attachment": {
                          "type": "hook_deferred_tool", "toolUseID": deferred["id"], "toolName": deferred["name"],
                          "toolInput": deferred["input"], "hookName": "settings", "hookEvent": "PreToolUse",
                          "permissionMode": "default"}})
    return lines


def _named(turns: list[dict[str, Any]], tool: str) -> list[dict[str, Any]]:
    """The agent's conversation with its tool under the name Claude Code gives it (``bash`` -> ``mcp__msw__bash``)."""
    out = []
    for turn in turns:
        content = []
        for block in turn["content"]:
            if block.get("type") == "tool_use":
                if block.get("name") != tool:
                    raise ProtocolFailure(f"the conversation calls {block.get('name')!r}, not the agent's one tool")
                block = {**block, "name": PREFIX + tool}
            content.append(block)
        out.append({"role": turn["role"], "content": content})
    return out


_BS = chr(92)
# Claude Code's own repair of escapes a model wrote as text in a tool call (2.1.327: its tengu_repair_double_escaped_unicode;
# ported rule for rule and matched to the binary on 18 cases by the independent review, Nov 19): a surrogate pair first;
# an escape after an odd number of backslashes, a lone surrogate and a control character (0-31, 127-159) left as they
# are; a string that holds a Windows-style path left whole; __proto__ keys dropped; keys never decoded.
_ESCAPED = re.compile(_BS * 2 + "u([dD][89aAbB][0-9a-fA-F]{2})" + _BS * 2 + "u([dD][c-fC-F][0-9a-fA-F]{2})|"
                      + _BS * 2 + "u([0-9a-fA-F]{4})")
_WINDOWS_PATH = re.compile(r"""(?:^|[^A-Za-z])[A-Za-z]:[\\/]|(?:^|[\s"'=])\\\\[^\s\\/]+[\\/](?!\\)""")


def unescaped_as_claude_code(value):
    """A tool call's arguments as Claude Code passes them on (see _ESCAPED above)."""
    if isinstance(value, str):
        if _BS + "u" not in value or not _ESCAPED.search(value) or _WINDOWS_PATH.search(value):
            return value

        def one(match):
            start = before = match.start()
            while before > 0 and value[before - 1] == _BS:
                before -= 1
            if (start - before) & 1:
                return match.group(0)
            if match.group(1) is not None:
                return chr(int(match.group(1), 16)) + chr(int(match.group(2), 16))
            code = int(match.group(3), 16)
            if 0xD800 <= code <= 0xDFFF or code <= 31 or 127 <= code <= 159:
                return match.group(0)
            return chr(code)
        return _ESCAPED.sub(one, value).encode("utf-16", "surrogatepass").decode("utf-16")
    if isinstance(value, list):
        return [unescaped_as_claude_code(inner) for inner in value]
    if isinstance(value, dict):
        return {key: unescaped_as_claude_code(inner) for key, inner in value.items() if key != "__proto__"}
    return value


def result_text(block: dict[str, Any]) -> str:
    """A tool result's text, as the agent wrote it."""
    content = block.get("content", "")
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if part.get("type") != "text":
            raise ProtocolFailure("a tool result the agent wrote holds more than text")
        parts.append(part.get("text", ""))
    return "".join(parts)


class StreamReader:
    """Claude Code's stream-json output, read into whole replies: the Messages API's events of each reply put back
    together (``message_start`` ... ``message_stop``), its limit reports, its retries and its end."""

    def __init__(self) -> None:
        self.current: dict[str, Any] | None = None
        self.blocks: dict[int, dict[str, Any]] = {}
        self.partial: dict[int, str] = {}
        self.limits: dict[str, Any] = {}
        self.retries = 0
        self.dropped = 0           # replies whose stream ended without a stop reason (Claude Code resends them)
        self.stop_now = False      # a reply cut short or empty: the process must end before Claude Code goes on
        self.notes: list[str] = []

    def feed(self, line: str):
        """One line of output: None, ("message", payload) or ("result", event)."""
        try:
            event = json.loads(line)
        except ValueError:
            self.notes.append(line[:200])
            return None
        if not isinstance(event, dict) or event.get("parent_tool_use_id"):
            return None
        kind = event.get("type")
        if kind == "stream_event":
            return self._api(event.get("event") or {})
        if kind == "rate_limit_event":
            self.limits = dict(event.get("rate_limit_info") or {})
        elif kind == "system" and event.get("subtype") == "api_retry":
            self.retries += 1
        elif kind == "result":
            return ("result", event)
        elif kind == "assistant" and (event.get("message") or {}).get("model") == "<synthetic>":
            texts = [b.get("text", "") for b in (event.get("message") or {}).get("content") or [] if isinstance(b, dict)]
            self.notes.append(" ".join(texts)[:500])
        return None

    def _api(self, event: dict[str, Any]):
        kind = event.get("type")
        if kind == "message_start":
            message = dict(event.get("message") or {})
            self.current = {"id": message.get("id"), "type": "message", "role": message.get("role"),
                            "model": message.get("model"), "content": [], "stop_reason": None,
                            "usage": dict(message.get("usage") or {})}
            self.blocks, self.partial = {}, {}
        elif self.current is None:
            return None
        elif kind == "content_block_start":
            index = event.get("index")
            block = dict(event.get("content_block") or {})
            if block.get("type") == "tool_use":
                block["input"] = {}
                self.partial[index] = ""
            self.blocks[index] = block
        elif kind == "content_block_delta":
            index, delta = event.get("index"), event.get("delta") or {}
            block = self.blocks.get(index)
            if block is None:
                return None
            if delta.get("type") == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif delta.get("type") == "input_json_delta":
                self.partial[index] = self.partial.get(index, "") + delta.get("partial_json", "")
            elif delta.get("type") == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
            elif delta.get("type") == "signature_delta":
                block["signature"] = block.get("signature", "") + delta.get("signature", "")
        elif kind == "content_block_stop":
            index = event.get("index")
            if index in self.partial:
                text = self.partial.pop(index)
                try:
                    self.blocks[index]["input"] = json.loads(text) if text.strip() else {}
                except ValueError as exc:
                    raise ProtocolFailure("a tool call's arguments in the stream are not JSON") from exc
        elif kind == "message_delta":
            delta = event.get("delta") or {}
            if delta.get("stop_reason") is not None:
                self.current["stop_reason"] = delta.get("stop_reason")
            for name, value in (event.get("usage") or {}).items():
                if value is not None:
                    self.current["usage"][name] = value
            stop = self.current.get("stop_reason")
            blocks = [self.blocks[index] for index in sorted(self.blocks)]
            visible = any(block.get("type") == "tool_use" or (block.get("type") == "text" and block.get("text"))
                          for block in blocks)
            if stop is not None and (stop not in FINE_STOPS or not visible):
                # A reply cut short, refused or with nothing visible: whole now (every block has ended), and the
                # process must end before Claude Code answers it by itself with a call of its own.
                message = self.current
                message["content"] = blocks
                self.current, self.blocks, self.partial = None, {}, {}
                self.stop_now = True
                return ("message", message)
        elif kind == "message_stop":
            message = self.current
            message["content"] = [self.blocks[index] for index in sorted(self.blocks)]
            self.current, self.blocks, self.partial = None, {}, {}
            if message.get("stop_reason") is None:
                # A stream that broke: Claude Code closes the partial reply and sends the request again.
                self.dropped += 1
                return None
            return ("message", message)
        return None


class _Process:
    """One running ``claude -p``: its output read into a queue, and the tool server's calls into the same queue."""

    def __init__(self, argv, env, cwd, stdin_text, sock_path):
        self.events: queue.Queue = queue.Queue()
        # Tool calls that came in before the reply's last stream event was read (the two travel on different
        # channels, so either can be first): kept, in order, for the next answer.
        self.held: list = []
        self.reader = StreamReader()
        self.sock_path = sock_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(sock_path)
        os.chmod(sock_path, 0o600)
        self.server.listen(8)
        self.stderr = b""
        self.stopped_early = False
        self.proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.PIPE if stdin_text is not None else
                                     subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     start_new_session=True)
        threading.Thread(target=self._accept, daemon=True).start()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        if stdin_text is not None:
            try:
                self.proc.stdin.write(stdin_text.encode())
                self.proc.stdin.close()
            except OSError:
                pass

    def _accept(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            data = b""
            try:
                while not data.endswith(b"\n"):
                    chunk = conn.recv(1 << 16)
                    if not chunk:
                        break
                    data += chunk
                self.events.put(("call", conn, json.loads(data.decode() or "{}")))
            except (OSError, ValueError):
                conn.close()

    def _read(self):
        for raw in self.proc.stdout:
            try:
                found = self.reader.feed(raw.decode("utf-8", errors="replace"))
            except ProtocolFailure as failure:
                self.events.put(("broken", str(failure)))
                continue
            if self.reader.stop_now and not self.stopped_early:
                # Ended here, on the reader's own thread, before Claude Code can send a recovery call of its own.
                self.stopped_early = True
                self._signal(signal.SIGKILL)
            if found is not None:
                self.events.put(found)
        self.events.put(("eof", self.proc.wait()))

    def _signal(self, number):
        try:
            os.killpg(self.proc.pid, number)
        except (ProcessLookupError, PermissionError):
            pass

    def _drain_stderr(self):
        for raw in self.proc.stderr:
            self.stderr = (self.stderr + raw)[-8192:]

    def alive(self):
        return self.proc.poll() is None

    def kill(self):
        # The process first: a held call closed before it would reach Claude Code as an error it could answer with
        # a model call of its own.
        held, self.held = self.held, []
        if self.proc.poll() is None:
            self._signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
        else:
            self._signal(signal.SIGKILL)  # the tool server may outlive claude in the same group
        for event in held:
            event[1].close()
        try:
            self.server.shutdown(socket.SHUT_RDWR)  # wakes the accepting thread (Linux)
        except OSError:
            pass
        try:
            self.server.close()
        finally:
            if os.path.exists(self.sock_path):
                os.unlink(self.sock_path)

    def next(self, deadline):
        left = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            return self.events.get(timeout=left)
        except queue.Empty:
            return ("timeout",)


# Where each process's home is made when the machine provides it: on the kept data disk, so that the session files,
# FAILURES.jsonl and USAGE_LIMIT markers outlive a machine stop (a stop empties /tmp). Made by root, mode 1733: any
# worker account may make its own private home there, none may list another's.
PERSISTENT_HOMES = Path("/data/taste-claude-code")


def _short_dir() -> Path:
    """A private directory (0700) short enough for a Unix socket's path: TASTE_CLAUDE_CODE_HOME, else the machine's
    persistent folder if it is there and writable, else /tmp."""
    base = os.environ.get("TASTE_CLAUDE_CODE_HOME") or (
        str(PERSISTENT_HOMES) if PERSISTENT_HOMES.is_dir() and os.access(PERSISTENT_HOMES, os.W_OK | os.X_OK) else "/tmp")
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="tcc-", dir=base))


class ClaudeCodeProvider:
    name = "claude_code"
    _client = None  # the session closes a provider's HTTP client; this one has none (it closes its process: close())

    def __init__(self, *, route: AzureOpenAIConfig, binary: str | os.PathLike | None = None,
                 environ: dict[str, str] | None = None, home: str | os.PathLike | None = None,
                 cwd: str = "/") -> None:
        if not isinstance(route, AzureOpenAIConfig) or route.route != "claude_code":
            raise ProtocolFailure("the Claude Code adapter serves only an explicit Claude Code route")
        self._route = route
        self.version = claude_code_version(route.base_url)
        self.binary = Path(binary) if binary is not None else binary_for(self.version)
        self._environ = environ
        self._home = Path(home) if home is not None else None
        self.cwd = cwd
        self._process: _Process | None = None
        self._session: str | None = None
        self._key: tuple | None = None
        self._asked: list[dict[str, Any]] | None = None     # the last request's turns, as sent
        self._reply: dict[str, Any] | None = None           # the last reply's turn, as the agent will send it back
        self._pending: list[dict[str, Any]] = []            # the last reply's calls, waiting for their results
        self._ended = False                                 # the last reply had no call: its turn ended
        self._last_reply_id = None
        self._reformatted = 0                               # calls whose text escapes Claude Code decoded (its copy)
        self._first_line = 0
        self._parsed_session, self._parsed, self._read_to = None, [], 0
        self._replies = 0                                   # replies this process gave
        self._retries_before = 0
        self._shape: dict[str, str] = {}
        self.starts: list[str] = []
        atexit.register(self.close)

    # ------------------------------------------------------------ set-up

    def ensure_ready(self) -> None:
        if not (self.binary.is_file() and os.access(self.binary, os.X_OK)):
            raise ProtocolFailure(f"Claude Code {self.version} is not installed at {self.binary}")
        found = subprocess.run([str(self.binary), "--version"], capture_output=True, text=True, timeout=60,
                               env={"PATH": "/usr/bin:/bin", "HOME": str(self._ensure_home())})
        if not found.stdout.startswith(self.version + " "):
            raise ProtocolFailure(f"the binary at {self.binary} is not Claude Code {self.version}")

    def _ensure_home(self) -> Path:
        if self._home is None:
            self._home = _short_dir()
        for sub in ("config", "tmp"):
            (self._home / sub).mkdir(parents=True, exist_ok=True)
        os.chmod(self._home, 0o700)
        return self._home

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process = None

    def _forget(self) -> None:
        """End the process and forget the conversation: the next call starts again from the agent's."""
        self.close()
        self._pending, self._reply, self._asked, self._ended = [], None, None, False

    def is_retryable(self, exc: Exception) -> bool:
        return False  # whether to ask again is the caller's settled decision, as on the other routes

    def is_transient(self, exc: Exception) -> bool:
        return bool(getattr(exc, "transient", False))

    # ------------------------------------------------------------ the call

    def complete(self, request: CompletionRequest) -> Completion:
        """One model call. A request this route cannot carry is refused typed (``protocol``, not transient): the
        hosted worker then stops the run as the model service's failure, never as the agent's."""
        try:
            return self._complete(request)
        except ProtocolFailure as failure:
            self._forget()
            error = ClaudeCodeError("protocol", str(failure), transient=False)
            self._note_failure(request, error)
            raise error from failure
        except ClaudeCodeError as error:
            self._note_failure(request, error)
            raise

    def _note_failure(self, request, error):
        """One line in the home's FAILURES.jsonl: the trial's run id, the kind and what was said (no token, no
        conversation). The hosted worker reports every failure that is not transient as the model service's
        (model_unavailable); this line tells a fidelity stop (protocol, shape) from an outage or a limit."""
        try:
            with (self._ensure_home() / "FAILURES.jsonl").open("a") as handle:
                handle.write(json.dumps({"at_unix": time.time(), "run_id": request.run_id, "kind": error.kind,
                                         "transient": error.transient, "session": self._session or "",
                                         "said": str(error)[:300]}) + "\n")
        except OSError:
            pass

    def _complete(self, request: CompletionRequest) -> Completion:
        if type(request.max_tokens) is not int or request.max_tokens < 1:
            raise ProtocolFailure("max_tokens must be a positive integer")
        if request.sampling.json_output:
            raise ProtocolFailure("the Claude Code route has no JSON reply mode")
        binding = self._route.deployment_for(request.model)
        system, turns, dropped_items = _to_messages(request.system, request.messages)
        if len(request.tools or ()) != 1:
            raise ProtocolFailure("the Claude Code route carries exactly one tool, the agent's own")
        tool = _to_tool(request.tools[0])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", tool["name"]):
            raise ProtocolFailure("the agent's tool name cannot be offered through a tool server")
        if not turns or turns[-1]["role"] != "user":
            raise ProtocolFailure("a request ends with the user's turn")
        key = ("\n\n".join(block["text"] for block in system), json.dumps(tool, sort_keys=True),
               request.sampling.effort or "", request.max_tokens, binding.deployment)
        dropped = ["temperature"] if request.sampling.temperature is not None else []
        # Every wait has a limit: the call's own, else an hour.
        bound = [v for v in (request.timeout_seconds, request.request_seconds) if v is not None] or [3600.0]
        deadline = time.monotonic() + min(bound)

        how = self._continue(key, turns, deadline)
        if how is None:
            how = self._start(key, system, tool, turns, deadline)
        payload = self._wait_reply(deadline)
        if payload.get("role") != "assistant" or payload.get("model") != binding.deployment:
            self._forget()
            raise ClaudeCodeError("protocol", f"a reply from {payload.get('model')!r} as {payload.get('role')!r}",
                                  transient=False)
        self._replies += 1
        self._last_reply_id = payload.get("id")
        requests = self._check_requests(system, tool, request, binding.deployment)
        try:
            reply_turn, calls = self._agent_turn(payload, tool["name"])
        except ClaudeCodeError:
            self._forget()
            raise
        reader = self._process.reader
        limits, retries = dict(reader.limits), reader.retries - self._retries_before
        self._retries_before = reader.retries
        self._asked, self._reply, self._pending, self._ended = turns, reply_turn, calls, not calls
        if payload.get("stop_reason") not in FINE_STOPS or not reply_turn["content"]:
            # A reply cut short or empty: the process was ended as the stream showed it (before Claude Code could go
            # on by itself); the next call starts again from the conversation as the agent holds it.
            self._forget()
        completion = AnthropicRouteProvider._to_completion(self, payload, request, dropped, dropped_items,
                                                          thinking=bool(request.sampling.effort))
        windows = limits.get("unifiedWindows") or {}
        provenance = {
            "route": "claude_code", "endpoint": self._route.base_url, "deployment": binding.deployment,
            "deployment_type": binding.deployment_type, "served_model": binding.model,
            "request_id": str(payload.get("id") or ""), "claude_code_version": self.version,
            "cc_session": self._session or "", "cc_start": how, "cc_starts": str(len(self.starts)),
            "cc_api_retries": str(retries), "cc_dropped_streams": str(reader.dropped),
            # Requests this process recorded beyond its replies and Claude Code's own resends (a 529 resent, a broken
            # stream resent): calls the agent never saw. Counted for the process so far, so a late record still nets.
            "cc_inputs_reformatted": str(self._reformatted),
            "cc_requests": str(requests),
            "cc_unseen_requests": str(max(0, requests - self._replies - reader.retries)),
            # The cache-write tokens this reply wrote at the 1-hour life (must be 0: the table prices 5 minutes).
            "cc_cache_1h": str(((payload.get("usage") or {}).get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0)),
            "cc_limit_status": str(limits.get("status", "")),
            "cc_five_hour": str((windows.get("five_hour") or {}).get("utilization", "")),
            "cc_seven_day": str((windows.get("seven_day") or {}).get("utilization", "")),
            "cc_five_hour_resets": str((windows.get("five_hour") or {}).get("resetsAt", "")),
            "cc_seven_day_resets": str((windows.get("seven_day") or {}).get("resetsAt", "")),
            **self._shape,
        }
        return replace(completion, provenance=provenance)

    def _lines(self):
        """Claude Code's session file, line by line, read on from where the last reading stopped (whole lines only)."""
        path = project_dir(self._ensure_home() / "config", self.cwd) / f"{self._session}.jsonl"
        if self._parsed_session != self._session:
            self._parsed_session, self._parsed, self._read_to = self._session, [], 0
        try:
            with path.open("rb") as handle:
                handle.seek(self._read_to)
                raw = handle.read()
        except OSError:
            return self._parsed
        complete = raw[: raw.rfind(b"\n") + 1]
        self._read_to += len(complete)
        for line in complete.decode("utf-8", errors="replace").splitlines():
            try:
                found = json.loads(line)
            except ValueError:
                continue
            if isinstance(found, dict):
                self._parsed.append(found)
        return self._parsed

    def _check_requests(self, system, tool, request, deployment):
        """What Claude Code sent, from its own record in the session file: each request of this process (its model,
        output cap, effort, thinking and cache life must be the agent's), and the request shape it names (one identity
        line and the agent's system prompt; the agent's one tool under its server's name, offered directly, with no
        tool search). Anything else ends the attempt: the agent would not be the study's. Returns how many requests
        the process made (more than its replies: calls the agent never saw)."""
        # Claude Code writes its lines a moment after the reply's stream ends (about 0.08 s, measured); a process
        # ended at a reply cut short writes none, and is not waited for.
        give_up = time.monotonic() + AUDIT_SECONDS
        while True:
            lines = self._lines()
            mine = [line for line in lines[self._first_line:] if line.get("type") == "api-request"]
            shapes = {line.get("shapeHash"): line.get("shape") for line in lines
                      if line.get("type") == "api-request-shape"}
            ready = len(mine) >= self._replies and all(line.get("shapeHash") in shapes for line in mine)
            stopped = self._process is not None and self._process.stopped_early
            if ready or stopped or time.monotonic() >= give_up:
                break
            time.sleep(0.02)
        problem = None
        sent = set()
        for line in lines[self._first_line:]:
            if line.get("type") == "attachment" and (line.get("rendered") or line.get("renderedRole")):
                kind = (line.get("attachment") or {}).get("type")
                if kind not in SENT_ADDITIONS or (line.get("attachment") or {}).get("changed"):
                    sent.add(f"{kind} (changed)" if kind == "date" else str(kind))  # a date-change note too
            elif line.get("type") == "user" and line.get("isMeta") and not self._continue_line(line):
                sent.add("meta user line")
        sent = sorted(sent)
        if sent:
            self._forget()
            raise ClaudeCodeError("shape", f"Claude Code sent additions beyond its environment note: {sent}",
                                  transient=False)
        if not mine and self._process is not None and self._process.stopped_early:
            # Ended as its stream showed a reply cut short, before writing its record: nothing to check here, and
            # the next call starts a new process, which is checked.
            self._shape = {**self._shape, "cc_checked": "no (process ended at a reply cut short)"}
            return 0
        if not mine:
            problem = "no request of this process in the session file"
        for line in mine:
            params = line.get("params") or {}
            wrong = []
            if params.get("model") != deployment:
                wrong.append("model")
            if params.get("max_tokens") != request.max_tokens:
                wrong.append("max_tokens")
            if request.sampling.effort and ((params.get("output_config") or {}).get("effort") != request.sampling.effort
                                            or (params.get("thinking") or {}).get("type") != "adaptive"):
                wrong.append("effort")
            if any((entry.get("value") or {}).get("ttl") not in (None, "5m") for entry in line.get("cacheControl") or ()):
                wrong.append("cache life")
            if request.sampling.effort and (params.get("thinking") or {}).get("display") not in (None, "updates", "omitted"):
                wrong.append("thinking display")
            if params.get("context_management") not in (None, {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}):
                wrong.append("context management")
            shape = shapes.get(line.get("shapeHash"))
            if not isinstance(shape, dict):
                wrong.append("no shape")
            else:
                texts = [block.get("text") for block in shape.get("system") or []]
                expected_tool = {"name": PREFIX + tool["name"], "input_schema": tool["input_schema"]}
                if tool.get("description"):
                    expected_tool["description"] = tool["description"]
                if (len(texts) != 2 or texts[0] not in IDENTITY_LINES
                        or texts[1] != "\n\n".join(b["text"] for b in system)):
                    wrong.append("system prompt")
                elif shape.get("tools") != [expected_tool]:
                    wrong.append("tools")
                else:
                    digest = hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()
                    self._shape = {"cc_identity": texts[0], "cc_shape_sha256": digest, "cc_checked": "yes"}
            if wrong:
                problem = f"a request Claude Code sent differs in {wrong}"
                break
        if problem:
            self._forget()
            raise ClaudeCodeError("shape", problem, transient=False)
        return len(mine)

    def _agent_turn(self, payload, tool):
        """The reply as the agent's next request will carry it, and its calls (named as the agent knows them)."""
        content, calls = [], []
        for block in payload.get("content") or []:
            if block.get("type") == "tool_use":
                if block.get("name") != PREFIX + tool:
                    raise ClaudeCodeError("protocol", f"the model called {block.get('name')!r}", transient=False)
                block["name"] = tool
                calls.append(block)
                content.append({"type": "tool_use", "id": block["id"], "name": tool, "input": block.get("input") or {}})
            elif block.get("type") == "text" and block.get("text"):
                content.append({"type": "text", "text": block["text"]})
        if payload.get("stop_reason") not in FINE_STOPS:
            calls = []  # a reply cut short authorizes no call (as the Anthropic route reads it)
        return {"role": "assistant", "content": content}, calls

    def _continue(self, key, turns, deadline):
        """Answer the running process if the request only adds to its conversation; else None."""
        if self._key != key or self._asked is None or self._reply is None:
            return None
        rewound = self._rewind(key, turns)
        if rewound:
            return rewound
        if turns[:-2] != self._asked or turns[-2] != self._reply:
            return None
        last = turns[-1]["content"]
        results = [block for block in last if block.get("type") == "tool_result"]
        others = [block for block in last if block.get("type") != "tool_result"]
        if self._pending and self._process is not None and self._process.alive():
            if others or [block["tool_use_id"] for block in results] != [call["id"] for call in self._pending]:
                return None
            for call, block in zip(self._pending, results):
                self._answer(call, result_text(block), deadline)
            return "continued"
        if self._ended and not results and others and all(block.get("type") == "text" for block in others):
            # An agent that sends a reply with no call back, then its own message: the session goes on with it.
            self._finish_process()
            self._launch(key, resume=True, prompt="\n\n".join(block["text"] for block in others))
            return "resumed_with_message"
        return None

    def _rewind(self, key, turns):
        """After a reply with no call, which the agent drops (mini-swe-agent puts its own message after the last
        observation instead): Claude Code's own session is resumed at the entry before that reply, with the agent's
        message. Everything up to there is the live conversation (its thinking and notes kept), so its cached prefix
        holds, except right after a waiting call's answer (``rewound_after_continue``, below); only the dropped reply
        is gone, as it is from the agent's own history. (Written
        from the agent's history instead, the conversation lacks the live turns' thinking, the cache misses after the
        system prompt and the whole conversation is written again: measured in the paid sample, Nov 19.)"""
        if not self._ended or self._session is None or self._asked is None:
            return None
        before, last, prev = turns[:-1], turns[-1]["content"], self._asked[-1]["content"]
        if before != self._asked[:-1] or len(last) != len(prev) + 1 or last[:len(prev)] != prev:
            return None
        if not any(block.get("type") == "tool_result" for block in prev):
            return None  # a first message: started new from the agent's two blocks exactly (nothing cached to keep)
        extra = last[-1]
        if extra.get("type") != "text" or not extra.get("text"):
            return None
        self._finish_process()
        found = self._rewind_point(prev)
        if found is None:
            return None
        at, after_continue = found
        self._launch(key, resume=True, prompt=extra["text"], at=at)
        # Where Claude Code's environment note (or its "Continue" line after keep going's rejection) is in the earlier
        # request's last turn, the note moves after the message (and the line gains a newline), so that cache misses
        # once (measured by the reviews of 18ac562, 11e0a3e and 29533da): labelled apart, priced as it comes. (A text
        # that closed the last turn, the agent's earlier format error, also gains a newline: only it is written again.)
        return "rewound_after_continue" if after_continue else "rewound_with_message"

    def _rewind_point(self, prev):
        """The session file's entry just before the dropped reply, if the nearest turn at or above it is the agent's
        last turn before that reply (its last result, or its text); else None."""
        if not self._last_reply_id or not prev:
            return None
        lines = self._lines()
        by_uuid = {line.get("uuid"): line for line in lines if line.get("uuid")}
        replies = [line for line in lines if line.get("type") == "assistant"
                   and (line.get("message") or {}).get("id") == self._last_reply_id]
        if not replies:
            return None
        parent = replies[0].get("parentUuid")
        node = by_uuid.get(parent)
        after_continue = False
        while node is not None and (node.get("type") not in ("user", "assistant") or self._continue_line(node)):
            # Claude Code's own lines are passed over: notes, and its "Continue" after a waiting call's answer.
            after_continue = (after_continue or self._continue_line(node)
                              or (node.get("attachment") or {}).get("type") == "environment")
            node = by_uuid.get(node.get("parentUuid"))
        if node is None or node.get("type") != "user":
            return None
        above = by_uuid.get(node.get("parentUuid"))
        while above is not None and above.get("type") != "assistant":
            # The same turn's lines above the agent's last message: a note or Continue line there also moves after
            # the new message (keep going's rejection, then two drops: review of 29533da, M1).
            after_continue = (after_continue or self._continue_line(above)
                              or (above.get("attachment") or {}).get("type") == "environment")
            above = by_uuid.get(above.get("parentUuid"))
        content = (node.get("message") or {}).get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        if not blocks:
            return None
        found, wanted = blocks[-1], prev[-1]
        if wanted.get("type") == "tool_result":
            same = found.get("type") == "tool_result" and found.get("tool_use_id") == wanted.get("tool_use_id")
        else:
            same = found.get("type") == "text" and (found.get("text") or "").strip() == (wanted.get("text") or "").strip()
        return (parent, after_continue) if same else None

    @staticmethod
    def _continue_line(node):
        content = (node.get("message") or {}).get("content") if node.get("type") == "user" else None
        if isinstance(content, list) and len(content) == 1 and content[0].get("type") == "text":
            content = content[0].get("text")
        return isinstance(content, str) and content.strip() == CONTINUE_LINE

    def _answer(self, call, text, deadline=None):
        """Answer the tool server's call for ``call`` (the next in order) with the agent's observation."""
        while True:
            event = self._process.held.pop(0) if self._process.held else self._process.next(deadline)
            if event[0] == "call":
                _, conn, asked = event
                if asked.get("arguments") != call.get("input"):
                    try:
                        decoded = unescaped_as_claude_code(call.get("input"))
                    except Exception:  # noqa: BLE001 - an input Claude Code's repair cannot be matched to
                        decoded = None
                    if asked.get("arguments") != decoded:
                        self._forget()
                        conn.close()
                        raise ClaudeCodeError("protocol", "the tool server's call is not the reply's call",
                                              transient=True)
                    # Claude Code turned a \uXXXX written as text into its character (its own copy only): the agent
                    # ran the call as the model wrote it, as on the API route; counted and disclosed.
                    self._reformatted += 1
                try:
                    conn.sendall((json.dumps({"text": text}, ensure_ascii=False) + "\n").encode())
                finally:
                    conn.close()
                return
            self._fail(event)

    def _start(self, key, system, tool, turns, deadline):
        """A fresh process for a conversation the running one did not make: written as a session file and resumed.

        The request's last turn is the user's. After a reply with calls it holds their results, then perhaps the
        agent's own text (mini-swe-agent's message after a reply it could not parse goes after the last observation):
        with text, everything but the last text block is written and the last block is the resumed session's prompt
        (resumed at the written turn, so that the prompt joins it);
        without, every result but the last is written and the last call is left waiting, then answered."""
        self._forget()
        home = self._ensure_home()
        session = str(uuid.uuid4())
        self._session = session
        self._write_config(home, system, tool)
        earlier, last = turns[:-1], turns[-1]
        results = [block for block in last["content"] if block.get("type") == "tool_result"]
        others = [block for block in last["content"] if block.get("type") != "tool_result"]
        if any(block.get("type") != "text" for block in others):
            raise ProtocolFailure("the request's last turn holds more than results and text")
        if not earlier:
            if results or not others:
                raise ProtocolFailure("a first turn holds the agent's text only")
            if len(others) == 1:
                self._launch(key, resume=False, prompt=others[0]["text"])
                return "new"
            # A first message of several blocks (the task, then the agent's message after a reply it could not
            # parse) is sent whole, as one typed message.
            self._launch(key, resume=False, prompt=None, content=others)
            return "new"
        if earlier[-1]["role"] != "assistant":
            raise ProtocolFailure("the turn before the request's last is the model's")
        named = _named(earlier, tool["name"])
        waiting = [block for block in named[-1]["content"] if block.get("type") == "tool_use"]
        if [block["tool_use_id"] for block in results] != [block["id"] for block in waiting]:
            raise ProtocolFailure("the request's results do not answer the last reply's calls, in order")
        if others:
            tail = results + others[:-1]
            at = self._write_session(session, named + ([{"role": "user", "content": tail}] if tail else []))
            self._launch(key, resume=True, prompt=others[-1]["text"], at=at)
            return "resumed_with_message"
        if not waiting:
            raise ProtocolFailure("the request's last turn is empty")
        written = named + ([{"role": "user", "content": results[:-1]}] if len(results) > 1 else [])
        self._write_session(session, written, deferred=waiting[-1])
        self._launch(key, resume=True, prompt=None)
        started = time.monotonic() + START_SECONDS
        call = dict(waiting[-1], input=waiting[-1].get("input") or {})
        self._answer(call, result_text(results[-1]), started if deadline is None else min(deadline, started))
        return "resumed_waiting_call"

    def _write_session(self, session, turns, *, deferred=None):
        directory = project_dir(self._ensure_home() / "config", self.cwd)
        directory.mkdir(parents=True, exist_ok=True)
        lines = session_lines(session, self.cwd, self.version, self._key_model, turns, deferred=deferred)
        (directory / f"{session}.jsonl").write_text("".join(json.dumps(line, ensure_ascii=False) + "\n"
                                                            for line in lines))
        return [line for line in lines if line["type"] in ("user", "assistant")][-1]["uuid"]

    def _write_config(self, home, system, tool):
        (home / "system.txt").write_text("\n\n".join(block["text"] for block in system))
        # The tool's results are passed whole: Claude Code otherwise swaps a result over about 50,000 characters for
        # a file path and a preview (measured); this server's own limit is set far above any observation.
        spec = {"socket": str(home / "s"), "tool": {"name": tool["name"], "description": tool.get("description", ""),
                                                   "inputSchema": tool["input_schema"],
                                                   "_meta": {"anthropic/maxResultSizeChars": 2_000_000}}}
        (home / "tool.json").write_text(json.dumps(spec, ensure_ascii=False))
        # The tool server needs the standard library only; the caller's own interpreter is always there.
        python = os.environ.get("TASTE_CLAUDE_CODE_PYTHON") or sys.executable or shutil.which("python3")
        mcp = {"mcpServers": {SERVER: {"type": "stdio", "command": python,
                                       "args": ["-I", str(MCP_SCRIPT), str(home / "tool.json")]}}}
        (home / "mcp.json").write_text(json.dumps(mcp))
        (home / "settings.json").write_text(json.dumps(SETTINGS))
        self._tool_name = tool["name"]

    @property
    def _key_model(self):
        return self._route.deployments[0].deployment

    def _launch(self, key, *, resume, prompt, at=None, content=None):
        home = self._ensure_home()
        model, effort, max_tokens = key[4], key[2], key[3]
        argv = [str(self.binary), "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                "--model", model, "--system-prompt-file", str(home / "system.txt"),
                "--tools", "", "--mcp-config", str(home / "mcp.json"), "--strict-mcp-config",
                "--allowedTools", PREFIX + self._tool_name, "--permission-prompts", "none",
                "--setting-sources", "", "--settings", str(home / "settings.json"), "--disable-slash-commands"]
        if effort:
            argv += ["--effort", effort]
        argv += ["--resume", self._session] if resume else ["--session-id", self._session]
        if content is not None:
            argv += ["--input-format", "stream-json"]
            prompt = json.dumps({"type": "user", "message": {"role": "user", "content": content}}, ensure_ascii=False) + "\n"
        if at is not None:
            # Resuming at the written file's last turn makes the prompt part of that turn, as the agent sent it;
            # a plain resume would put a turn of its own ("No response requested.") between them (measured).
            argv += ["--resume-session-at", at]
        env = child_environment(self._route.api_key, home=home, max_tokens=max_tokens, environ=self._environ)
        sock = home / "s"
        if sock.exists():
            sock.unlink()
        path = project_dir(home / "config", self.cwd) / f"{self._session}.jsonl"
        self._first_line = len(self._lines()) if path.exists() else 0
        self._process = _Process(argv, env, self.cwd, prompt, str(sock))
        self._key = key
        self._replies, self._retries_before = 0, 0
        self.starts.append("resume" if resume else "new")

    def _finish_process(self):
        """Let a process whose turn ended exit; kill it if it does not."""
        if self._process is None:
            return
        deadline = time.monotonic() + 30
        while self._process.alive() and time.monotonic() < deadline:
            event = self._process.next(deadline)
            if event[0] in ("eof", "timeout"):
                break
        self.close()

    def _wait_reply(self, deadline):
        while True:
            event = self._process.next(deadline)
            if event[0] == "message":
                return event[1]
            if event[0] == "call":
                self._process.held.append(event)
                continue
            self._fail(event)

    def _fail(self, event):
        """Any event but the one waited for: the process is ended, and the reason typed (by the HTTP status Claude
        Code reports when there is one, by its words only when there is none)."""
        process = self._process
        reader = process.reader if process else StreamReader()
        self._forget()
        kind = event[0]
        if kind == "timeout":
            raise ClaudeCodeError("timeout", "no reply before the deadline", transient=True)
        if kind == "broken":
            raise ClaudeCodeError("stream", event[1], transient=True)
        if kind == "call":
            event[1].close()
            raise ClaudeCodeError("protocol", "an unexpected tool call", transient=True)
        detail, status = "", None
        if kind == "result":
            detail = str(event[1].get("result") or event[1].get("subtype") or "")
            status = event[1].get("api_error_status")
        text = " ".join([detail, *reader.notes]).strip()[:1000]
        lowered = text.lower()
        limited = reader.limits.get("status") == "rejected" or "usage limit" in lowered or "hit your limit" in lowered
        if (status == 429 and limited) or (status is None and limited and kind == "result"):
            self._mark_usage_limit(reader.limits, text)
            raise ClaudeCodeError("usage_limit", text or "the subscription's limit was reached", transient=False)
        if status in (401, 403) or (status is None and any(word in lowered for word in (
                "invalid api key", "please run /login", "oauth token", "authentication_error"))):
            raise ClaudeCodeError("login", text or "the token was refused", transient=False)
        if status in (400, 404, 413) or (status is None and "invalid_request" in lowered):
            raise ClaudeCodeError("refused", text, transient=False)
        raise ClaudeCodeError("ended", text or f"the process ended ({kind})", transient=True)

    def _mark_usage_limit(self, limits, text):
        """A file the run's limit guard sees: the subscription refused for its limit (no token, no conversation)."""
        try:
            windows = limits.get("unifiedWindows") or {}
            (self._ensure_home() / USAGE_MARK).write_text(json.dumps({
                "at_unix": time.time(), "status": limits.get("status"), "type": limits.get("rateLimitType"),
                "resets": {name: (value or {}).get("resetsAt") for name, value in windows.items()},
                "said": text[:300]}))
        except OSError:
            pass
