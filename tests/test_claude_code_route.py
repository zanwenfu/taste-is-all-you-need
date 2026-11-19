"""The Claude Code route: admission, the stream reader, the session file, and (opt-in) the real ``claude`` binary.

    nice -n 10 python -m pytest tests/test_claude_code_route.py
    TASTE_CC_LOCAL_CLAUDE=1 nice -n 10 python -m pytest tests/test_claude_code_route.py

The opt-in part runs the real binary against a local stand-in for the Messages API (``tests.cc_route_mock_api``)
in the subscription's own mode (a dummy subscription token that is not one, as the run passes the real one); on
macOS under ``sandbox-exec`` with outbound network allowed only to this machine. The subscription's real token is
never read. The tests read every request the binary sent.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from taste.benchmarks.harbor_settings import model_route
from taste.llm import LLM
from taste.providers._claude_code import (
    PREFIX,
    ClaudeCodeError,
    ClaudeCodeProvider,
    StreamReader,
    _named,
    child_environment,
    session_lines,
)
from taste.providers._openai import _NATIVE
from taste.providers.azure_openai import AzureDeployment, AzureOpenAIConfig, claude_code_version, route_of
from taste.providers.base import CompletionRequest, ProtocolFailure, SamplingConfig

VERSION = "2.1.327"
# The pinned version the run uses (the laptop's own Claude Code updates itself; the machine's is pinned).
_PINNED = Path.home() / ".local/share/claude/versions" / VERSION
REAL = str(_PINNED) if _PINNED.is_file() else shutil.which("claude")
MODEL = "claude-sonnet-5-5"
TOKEN = "sk-ant-oat01-not-a-token-0123456789"
BASH = {"type": "function", "name": "bash", "description": "Execute a bash command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string",
                                                                    "description": "The bash command to execute"}},
                       "required": ["command"]}}
SYSTEM = "You are a helpful assistant that can interact with a computer.\n\nUse the bash tool."
TASK = "Please solve this issue: add() must return the sum.\n\nWhen done, run echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT."


def route(version=VERSION):
    return AzureOpenAIConfig(base_url=f"https://claude-code.invalid/{version}/", api_key=TOKEN,
                             deployments=(AzureDeployment(MODEL, MODEL),))


# ---------------------------------------------------------------- admission


def test_the_route_is_admitted_only_in_its_own_form():
    assert route().route == "claude_code" and claude_code_version(route().base_url) == VERSION
    assert route_of("https://claude-code.invalid/2.1.327/") == "claude_code"
    for bad in ("https://claude-code.invalid/", "https://claude-code.invalid/2.1/", "http://claude-code.invalid/2.1.327/",
                "https://claude-code.invalid/2.1.327/x/", "https://claude-code.invalid/2.1.327/?a=1"):
        with pytest.raises(ProtocolFailure):
            AzureOpenAIConfig(base_url=bad, api_key=TOKEN, deployments=(AzureDeployment(MODEL, MODEL),))
    with pytest.raises(ProtocolFailure):  # only Sonnet 5.5, under its own id
        AzureOpenAIConfig(base_url="https://claude-code.invalid/2.1.327/", api_key=TOKEN,
                          deployments=(AzureDeployment("claude-opus-5-5", "claude-opus-5-5"),))


def test_the_host_names_the_route_before_the_others_and_only_for_its_model():
    env = {"TASTE_CLAUDE_CODE_URL": "https://claude-code.invalid/2.1.327", "CLAUDE_CODE_OAUTH_TOKEN": TOKEN,
           "TASTE_BEDROCK_URL": "https://bedrock-runtime.us-east-1.amazonaws.com/", "AWS_BEARER_TOKEN_BEDROCK": "b",
           "TASTE_ANTHROPIC_URL": "https://api.anthropic.com/", "ANTHROPIC_API_KEY": "a"}
    assert model_route(env, model=MODEL) == ("https://claude-code.invalid/2.1.327/", TOKEN)
    assert model_route(env, model="gpt-6-luna-2026-09-22")[0].startswith("https://bedrock-runtime")
    with pytest.raises(RuntimeError):
        model_route({**env, "CLAUDE_CODE_OAUTH_TOKEN": ""}, model=MODEL)
    llm = LLM(azure_openai=route(), max_attempts=1, load_env_file=False)
    assert isinstance(llm.provider_for(MODEL), ClaudeCodeProvider)


def test_the_child_environment_is_an_allowlist():
    env = child_environment(TOKEN, home=Path("/tmp/x"), max_tokens=16384,
                            environ={"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "leak", "AWS_SECRET_ACCESS_KEY": "leak",
                                     "AWS_BEARER_TOKEN_BEDROCK": "leak", "AZURE_OPENAI_API_KEY": "leak"})
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == TOKEN and "leak" not in env.values()
    assert env["ENABLE_TOOL_SEARCH"] == "false" and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "16384"
    assert not any(name.startswith(("ANTHROPIC_", "AWS_", "AZURE_")) for name in env)


def test_the_childs_clock_is_eastern_standard_time_whatever_the_machines_zone():
    env = child_environment(TOKEN, home=Path("/tmp/x"), max_tokens=16384, environ={"PATH": "/usr/bin", "TZ": "UTC"})
    assert env["TZ"] == "Etc/GMT+5"  # UTC-5: its midnight is 00:00 ET, outside the batch window


# ---------------------------------------------------------------- the stream


def _events(message_id, blocks, *, stop="tool_use", usage=None):
    usage = usage or {"input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 900,
                      "output_tokens": 1}
    yield {"type": "stream_event", "event": {"type": "message_start", "message": {
        "id": message_id, "type": "message", "role": "assistant", "model": MODEL, "content": [], "usage": usage}}}
    for index, block in enumerate(blocks):
        if block["type"] == "tool_use":
            yield {"type": "stream_event", "event": {"type": "content_block_start", "index": index, "content_block": {
                "type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}}}
            text = json.dumps(block["input"])
            for part in (text[: len(text) // 2], text[len(text) // 2:]):
                yield {"type": "stream_event", "event": {"type": "content_block_delta", "index": index,
                                                         "delta": {"type": "input_json_delta", "partial_json": part}}}
        elif block["type"] == "thinking":
            yield {"type": "stream_event", "event": {"type": "content_block_start", "index": index,
                                                     "content_block": {"type": "thinking", "thinking": ""}}}
        else:
            yield {"type": "stream_event", "event": {"type": "content_block_start", "index": index,
                                                     "content_block": {"type": "text", "text": ""}}}
            yield {"type": "stream_event", "event": {"type": "content_block_delta", "index": index,
                                                     "delta": {"type": "text_delta", "text": block["text"]}}}
        yield {"type": "stream_event", "event": {"type": "content_block_stop", "index": index}}
    yield {"type": "stream_event", "event": {"type": "message_delta", "delta": {"stop_reason": stop},
                                             "usage": {"output_tokens": 57}}}
    yield {"type": "stream_event", "event": {"type": "message_stop"}}


def test_the_stream_reader_puts_a_reply_back_together():
    reader = StreamReader()
    blocks = [{"type": "thinking"}, {"type": "text", "text": "Two."},
              {"type": "tool_use", "id": "t1", "name": PREFIX + "bash", "input": {"command": "ls -la"}},
              {"type": "tool_use", "id": "t2", "name": PREFIX + "bash", "input": {"command": "pwd"}}]
    found = [reader.feed(json.dumps(event)) for event in _events("m1", blocks)]
    message = [f for f in found if f][-1][1]
    assert [b["type"] for b in message["content"]] == ["thinking", "text", "tool_use", "tool_use"]
    assert message["content"][2]["input"] == {"command": "ls -la"} and message["stop_reason"] == "tool_use"
    assert message["usage"] == {"input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 900,
                                "output_tokens": 57}
    reader.feed(json.dumps({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "unifiedWindows": {
        "five_hour": {"utilization": 0.31}}}}))
    assert reader.limits["unifiedWindows"]["five_hour"]["utilization"] == 0.31
    # A reply begun again (Claude Code's own resend) replaces the broken one; a subagent's events are not ours.
    reader2 = StreamReader()
    events = list(_events("m2", [{"type": "text", "text": "x"}]))
    for event in events[:3]:
        reader2.feed(json.dumps(event))
    out = [reader2.feed(json.dumps(event)) for event in _events("m3", [{"type": "text", "text": "y"}])]
    assert [f for f in out if f][-1][1]["id"] == "m3"
    assert reader2.feed(json.dumps({**events[0], "parent_tool_use_id": "t9"})) is None


def test_the_session_file_holds_the_conversation_and_the_waiting_call():
    turns = [{"role": "user", "content": [{"type": "text", "text": TASK}]},
             {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "bash", "input": {"command": "ls"}}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "out"}]},
             {"role": "assistant", "content": [{"type": "tool_use", "id": "b", "name": "bash",
                                                "input": {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}}]}]
    named = _named(turns, "bash")
    assert named[1]["content"][0]["name"] == PREFIX + "bash" and turns[1]["content"][0]["name"] == "bash"
    lines = session_lines("s", "/", VERSION, MODEL, named, deferred=named[-1]["content"][0])
    assert [line["type"] for line in lines] == ["user", "assistant", "user", "assistant", "attachment"]
    assert [line["parentUuid"] for line in lines[1:]] == [line["uuid"] for line in lines[:-1]]
    assert lines[-1]["attachment"]["type"] == "hook_deferred_tool" and lines[-1]["attachment"]["toolUseID"] == "b"
    with pytest.raises(ProtocolFailure):
        _named([{"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "rewind", "input": {}}]}], "bash")


def test_a_failure_is_typed_by_what_claude_code_said():
    provider = ClaudeCodeProvider(route=route(), binary="/nonexistent")
    cases = [({"type": "result", "result": "Claude AI usage limit reached|1795053000", "api_error_status": 429},
              {}, "usage_limit", False),
             ({"type": "result", "result": "x"}, {"status": "rejected"}, "usage_limit", False),
             ({"type": "result", "result": "Invalid API key · Please run /login", "api_error_status": 401}, {},
              "login", False),
             ({"type": "result", "result": "API Error: 400 invalid_request_error", "api_error_status": 400}, {},
              "refused", False),
             ({"type": "result", "result": "API Error: 529 overloaded", "api_error_status": 529}, {}, "ended", True)]
    for result, limits, kind, transient in cases:
        class P:
            reader = StreamReader()
            stderr = b""

            def kill(self):
                pass
        P.reader.limits = limits
        provider._process = P()
        with pytest.raises(ClaudeCodeError) as caught:
            provider._fail(("result", result))
        assert (caught.value.kind, caught.value.transient, provider.is_transient(caught.value)) == (kind, transient, transient)
    provider._process = None
    with pytest.raises(ClaudeCodeError) as caught:
        provider._process = type("P", (), {"reader": StreamReader(), "stderr": b"", "kill": lambda self: None})()
        provider._fail(("timeout",))
    assert caught.value.transient and caught.value.kind == "timeout"


def test_requests_the_route_cannot_carry_are_refused_before_anything_starts():
    provider = ClaudeCodeProvider(route=route(), binary="/nonexistent")
    base = dict(model=MODEL, system=[], max_tokens=16384, sampling=SamplingConfig(effort="low"), role="worker")
    # Refused typed, not transient: the hosted worker stops the run as the service's failure, never crashes.
    with pytest.raises(ClaudeCodeError) as caught:  # two tools
        provider.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}], tools=[BASH, BASH], **base))
    assert caught.value.kind == "protocol" and not caught.value.transient
    with pytest.raises(ClaudeCodeError):  # JSON mode
        provider.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}], tools=[BASH],
                                            **{**base, "sampling": SamplingConfig(effort="low", json_output=True)}))
    with pytest.raises(ClaudeCodeError):  # results that answer no call
        provider.complete(CompletionRequest(messages=[{"role": "user", "content": "x"},
                                                      {"role": "assistant", "content": "y"},
                                                      observation("nowhere", "z")], tools=[BASH], **base))
    assert provider._process is None


# ---------------------------------------------------------------- the real binary (opt-in)

local = pytest.mark.skipif(os.environ.get("TASTE_CC_LOCAL_CLAUDE") != "1" or REAL is None,
                           reason="opt-in: TASTE_CC_LOCAL_CLAUDE=1 and claude on PATH")


def native(item):
    return {"role": "user", "content": [{"type": _NATIVE, "item": item}]}


def agent_messages(history):
    """The agent's request as mini-swe-agent's model class sends it: the system prompt, the task, and each earlier
    reply's output items and observations as canonical items (taste.agents.mini_swe_agent.canonical_messages)."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}, *history]


def reply_items(completion):
    return [native(block["item"]) for block in completion.transcript_blocks if block.get("type") == _NATIVE]


def observation(call_id, text):
    return native({"type": "function_call_output", "call_id": call_id, "output": text})


@pytest.fixture
def stand_in(tmp_path):
    profile = tmp_path / "net.sb"
    profile.write_text('(version 1)\n(allow default)\n(deny network-outbound)\n'
                       '(allow network-outbound (remote ip "localhost:*"))\n'
                       '(allow network-outbound (remote unix-socket))\n')
    servers, made = [], []

    logs = {}

    def start(script, *, delay=0.0):
        folder = tmp_path / f"stand-in-{len(made)}"  # each provider its own stand-in, so two can run at once
        folder.mkdir()
        (folder / "script.json").write_text(json.dumps(script))
        port_file = folder / "port"
        log = folder / "api.jsonl"
        server = subprocess.Popen([sys.executable, "-I", str(Path(__file__).with_name("cc_route_mock_api.py")),
                                   "--script", str(folder / "script.json"), "--log", str(log),
                                   "--port-file", str(port_file)] + (["--delay", str(delay)] if delay else []))
        servers.append(server)
        for _ in range(200):
            if port_file.exists() and port_file.read_text():
                break
            time.sleep(0.05)
        sandbox = f"sandbox-exec -f {shlex.quote(str(profile))} " if shutil.which("sandbox-exec") else ""
        wrapper = tmp_path / "claude-local"
        # The subscription's mode: the dummy token the provider passes stays; only the service is the stand-in.
        wrapper.write_text("#!/bin/sh\nunset ANTHROPIC_API_KEY\n"
                           f"export ANTHROPIC_BASE_URL=http://127.0.0.1:{port_file.read_text()}\n"
                           f"exec {sandbox}{shlex.quote(os.path.realpath(REAL))} \"$@\"\n")
        wrapper.chmod(0o755)
        home = Path(f"/tmp/tcct-{os.getpid()}-{len(made)}")
        shutil.rmtree(home, ignore_errors=True)
        provider = ClaudeCodeProvider(route=route(), binary=wrapper, home=home,
                                      environ={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8"})
        made.append(provider)
        logs[id(provider)] = log
        return provider

    class StandIn:
        def provider(self, script, **kw):
            return start(script, **kw)

        def requests(self, provider=None):
            """The agent loop's requests (those offering a tool), to the given provider's stand-in or the latest."""
            return [body for body in self.all(provider) if body.get("tools")]

        def all(self, provider=None):
            path = logs[id(provider if provider is not None else made[-1])]
            lines = path.read_text().splitlines() if path.exists() else []
            return [json.loads(line) for line in lines if "_path" not in line]

    yield StandIn()
    for provider in made:
        provider.close()
        if provider._home:
            shutil.rmtree(provider._home, ignore_errors=True)
    for server in servers:
        server.terminate()


def ask(provider, messages, **kw):
    return provider.complete(CompletionRequest(model=MODEL, system=[], messages=messages, tools=[BASH], max_tokens=16384,
                                               sampling=SamplingConfig(effort="low"), role="worker", **kw))


def tool_use(command, ident=None):
    block = {"type": "tool_use", "name": PREFIX + "bash", "input": {"command": command}}
    if ident:
        block["id"] = ident
    return block


def plain(request):
    """A request's conversation without Claude Code's environment note (a system message it adds)."""
    return [m for m in request["messages"] if m["role"] != "system"]


def merged(turns):
    """Turns as the Messages API reads them: consecutive turns of one role are one turn (a string is one text block)."""
    out = []
    for turn in turns:
        content = turn["content"] if isinstance(turn["content"], list) else [{"type": "text", "text": turn["content"]}]
        content = [{k: v for k, v in block.items() if k != "cache_control"} for block in content]
        if out and out[-1]["role"] == turn["role"]:
            out[-1]["content"] += content
        else:
            out.append({"role": turn["role"], "content": content})
    return out


@local
def test_restart_runs_the_agents_loop_through_one_process(stand_in):
    provider = stand_in.provider([[{"type": "text", "text": "Look first."}, tool_use("ls")],
                                  [tool_use("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")]])
    provider.ensure_ready()
    first = ask(provider, agent_messages([]))
    assert [(c.name, c.arguments) for c in first.tool_calls] == [("bash", {"command": "ls"})]
    assert first.provenance["cc_start"] == "new" and first.provenance["route"] == "claude_code"
    assert first.provenance["cc_identity"] == "You are a Claude agent, built on Anthropic's Claude Agent SDK."
    assert first.usage.input_tokens == 10 and first.usage.output_tokens == 5
    history = reply_items(first) + [observation(first.tool_calls[0].id, "<returncode>0</returncode>\n<output>\ncalc.py\n</output>")]
    second = ask(provider, agent_messages(history))
    assert second.tool_calls[0].arguments == {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}
    assert second.provenance["cc_start"] == "continued" and provider.starts == ["new"]  # one process for both calls
    requests = stand_in.requests()
    assert len(requests) == 2 and len(stand_in.all()) == 2  # one model call a step, nothing else
    assert second.provenance["cc_requests"] == "2" and second.provenance["cc_unseen_requests"] == "0"
    assert second.provenance["cc_cache_1h"] == "0" and second.provenance["cc_checked"] == "yes"
    assert all("1h" not in json.dumps(r.get("system")) + json.dumps(r["messages"]) for r in requests)  # 5-minute cache
    one = requests[0]
    assert [b["text"] for b in one["system"]][1:] == ["You are a Claude agent, built on Anthropic's Claude Agent SDK.", SYSTEM]
    assert one["system"][0]["text"].startswith("x-anthropic-billing-header")
    assert one["tools"] == [{"name": PREFIX + "bash", "description": BASH["description"], "input_schema": BASH["parameters"]}]
    assert one["max_tokens"] == 16384 and one["output_config"] == {"effort": "low"} and one["thinking"]["type"] == "adaptive"
    assert plain(one) == [{"role": "user", "content": TASK}]
    last = plain(requests[1])
    assert last[1]["content"] == [{"type": "text", "text": "Look first."},
                                  {"type": "tool_use", "id": first.tool_calls[0].id, "name": PREFIX + "bash",
                                   "input": {"command": "ls"}}]
    result = last[2]["content"][0]
    assert result["tool_use_id"] == first.tool_calls[0].id
    assert result["content"] == [{"type": "text", "text": "<returncode>0</returncode>\n<output>\ncalc.py\n</output>"}]
    assert len(last) == 3 and len(last[2]["content"]) == 1  # nothing added to an observation
    for path in provider._home.rglob("*"):
        if path.is_file():
            assert TOKEN not in path.read_text(errors="replace")


@local
def test_resume_answers_the_waiting_submit_with_the_rejection(stand_in):
    provider = stand_in.provider([[{"type": "text", "text": "Fixing."}, tool_use("cat calc.py")]])
    history = [native({"type": "function_call", "call_id": "toolu_o1", "name": "bash",
                       "arguments": json.dumps({"command": "ls"}), "status": "completed"}),
               observation("toolu_o1", "calc.py"),
               native({"type": "message", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}),
               native({"type": "function_call", "call_id": "toolu_o2", "name": "bash",
                       "arguments": json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}),
                       "status": "completed"}),
               observation("toolu_o2", "A reviewer rejected the submission: add() returns the difference.")]
    reply = ask(provider, agent_messages(history))
    assert reply.tool_calls[0].arguments == {"command": "cat calc.py"} and reply.provenance["cc_start"] == "resumed_waiting_call"
    (one,) = stand_in.requests()
    turns = plain(one)
    assert turns[0] == {"role": "user", "content": [{"type": "text", "text": TASK}]}  # as the Anthropic route sends it
    assert turns[1]["content"] == [{"type": "tool_use", "id": "toolu_o1", "name": PREFIX + "bash", "input": {"command": "ls"}}]
    assert turns[2]["content"] == [{"type": "tool_result", "tool_use_id": "toolu_o1", "content": "calc.py"}]
    assert turns[3]["content"][0] == {"type": "text", "text": "Done."}
    answered = dict(turns[4]["content"][0])
    assert answered.pop("is_error", False) is False
    assert answered == {"tool_use_id": "toolu_o2", "type": "tool_result", "content": [
        {"type": "text", "text": "A reviewer rejected the submission: add() returns the difference."}]}
    assert turns[4]["content"][1] == {"type": "text", "text": "Continue from where you left off."}
    assert len(turns) == 5 and len(turns[4]["content"]) == 2


@local
def test_two_calls_in_one_reply_are_one_step_with_two_actions(stand_in):
    provider = stand_in.provider([[tool_use("ls"), tool_use("pwd")], [{"type": "text", "text": "ok"}, tool_use("id")]])
    first = ask(provider, agent_messages([]))
    assert [c.arguments["command"] for c in first.tool_calls] == ["ls", "pwd"]
    history = reply_items(first) + [observation(first.tool_calls[0].id, "A"), observation(first.tool_calls[1].id, "B")]
    second = ask(provider, agent_messages(history))
    assert second.tool_calls[0].arguments == {"command": "id"} and provider.starts == ["new"]
    results = plain(stand_in.requests()[1])[2]["content"]
    assert [(r["tool_use_id"], r["content"][0]["text"]) for r in results] == [(first.tool_calls[0].id, "A"),
                                                                               (first.tool_calls[1].id, "B")]


@local
def test_a_reply_without_a_call_gets_the_agents_own_next_message(stand_in):
    provider = stand_in.provider([[{"type": "text", "text": "I think it is fixed."}], [tool_use("ls")]])
    first = ask(provider, agent_messages([]))
    assert not first.tool_calls and first.stop_reason == "end_turn"
    history = reply_items(first) + [{"role": "user", "content": "Please always provide EXACTLY ONE action."}]
    second = ask(provider, agent_messages(history))
    assert second.tool_calls[0].arguments == {"command": "ls"} and second.provenance["cc_start"] == "resumed_with_message"
    assert provider.starts == ["new", "resume"]
    turns = plain(stand_in.requests()[1])
    assert turns[-1]["content"][-1]["text"] == "Please always provide EXACTLY ONE action." and len(turns) == 3


@local
def test_a_request_that_does_not_extend_the_conversation_starts_again_from_it(stand_in):
    provider = stand_in.provider([[tool_use("ls")], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    history = reply_items(first) + [observation(first.tool_calls[0].id, "A")]
    provider.close()  # as after a lost reply: the process is gone
    second = ask(provider, agent_messages(history))
    assert second.provenance["cc_start"] == "resumed_waiting_call" and provider.starts == ["new", "resume"]


@local
def test_no_reply_by_the_deadline_is_a_transient_failure_and_ends_the_process(stand_in):
    provider = stand_in.provider([[tool_use("ls")]], delay=8)
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages([]), timeout_seconds=3)
    assert caught.value.kind == "timeout" and caught.value.transient and provider._process is None


@local
def test_the_shape_audit_catches_a_tool_offered_behind_tool_search(stand_in, monkeypatch):
    """Broken on purpose: without ENABLE_TOOL_SEARCH=false Claude Code adds a placeholder tool, and the audit stops."""
    import taste.providers._claude_code as module
    original = module.child_environment

    def without(*args, **kwargs):
        env = original(*args, **kwargs)
        env.pop("ENABLE_TOOL_SEARCH")
        env.pop("CLAUDE_CODE_DISABLE_ATTACHMENTS")  # the second layer too, so that the check itself is tested
        return env
    monkeypatch.setattr(module, "child_environment", without)
    provider = stand_in.provider([[tool_use("ls")]])
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages([]))
    assert caught.value.kind == "shape" and not caught.value.transient


@local
def test_the_shape_audit_catches_another_system_prompt(stand_in, monkeypatch):
    """Broken on purpose: a system prompt file that is not the agent's prompt is caught by the audit."""
    import taste.providers._claude_code as module
    original = module.ClaudeCodeProvider._write_config

    def altered(self, home, system, tool):
        original(self, home, system, tool)
        (home / "system.txt").write_text("another prompt")
    monkeypatch.setattr(module.ClaudeCodeProvider, "_write_config", altered)
    provider = stand_in.provider([[tool_use("ls")]])
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages([]))
    assert caught.value.kind == "shape"


# mini-swe-agent's own message after a reply it cannot parse (its "mini" configuration's format error, in part).
FORMAT_ERROR = ("Tool call error:\n\n<error>\nNo tool calls found in the response. Every response MUST include at least one "
                "tool call.\n</error>\n\nHere is general guidance on how to submit correct toolcalls:")


def wait_quiet(stand_in, seconds=1.5):
    time.sleep(seconds)
    return stand_in.all()


@local
def test_a_reply_without_a_call_after_a_step_resumes_with_the_agents_message_after_the_observation(stand_in):
    """Review B1: mini drops a reply it cannot parse and puts its message after the last observation."""
    provider = stand_in.provider([[tool_use("ls")], [{"type": "text", "text": "All fixed, I think."}], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    history = reply_items(first) + [observation(first.tool_calls[0].id, "calc.py")]
    second = ask(provider, agent_messages(history))
    assert not second.tool_calls
    third = ask(provider, agent_messages(history + [{"role": "user", "content": FORMAT_ERROR}]))
    assert third.tool_calls[0].arguments == {"command": "pwd"} and third.provenance["cc_start"] == "rewound_with_message"
    turns = merged(plain(stand_in.requests()[-1]))
    assert len(turns) == 3 and turns[1]["content"][-1]["name"] == PREFIX + "bash", json.dumps(turns)[:1500]
    assert [b["type"] for b in turns[2]["content"]] == ["tool_result", "text"]
    assert turns[2]["content"][1]["text"] == FORMAT_ERROR  # no "Continue" line, no text reply kept
    assert "All fixed" not in json.dumps(turns)


@local
def test_a_reply_without_a_call_after_the_rejection_resumes_the_same_way(stand_in):
    provider = stand_in.provider([[{"type": "text", "text": "The reviewer is wrong."}], [tool_use("cat calc.py")]])
    history = [native({"type": "function_call", "call_id": "toolu_s", "name": "bash",
                       "arguments": json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}),
                       "status": "completed"}),
               observation("toolu_s", "A reviewer rejected the submission: add() returns the difference.")]
    first = ask(provider, agent_messages(history))
    assert not first.tool_calls and first.provenance["cc_start"] == "resumed_waiting_call"
    second = ask(provider, agent_messages(history + [{"role": "user", "content": FORMAT_ERROR}]))
    assert second.tool_calls and second.provenance["cc_start"] == "rewound_after_continue"
    last = merged(plain(stand_in.requests()[-1]))[-1]["content"]
    # The live session is rewound: its "Continue" line after the rejection (already seen by the model) stays.
    assert [b["type"] for b in last] == ["tool_result", "text", "text"], json.dumps(last)[:800]
    # Exactly as Claude Code merges it: its Continue line gains a newline (the reason this case misses the cache once).
    assert last[1]["text"] == "Continue from where you left off.\n" and last[2]["text"] == FORMAT_ERROR


@local
def test_a_first_step_format_error_keeps_two_text_blocks(stand_in):
    provider = stand_in.provider([[{"type": "text", "text": "Hmm."}], [tool_use("ls")], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    second = ask(provider, agent_messages([{"role": "user", "content": FORMAT_ERROR}]))
    assert not first.tool_calls and second.tool_calls
    turns = merged(plain(stand_in.requests()[-1]))
    assert turns == [{"role": "user", "content": [{"type": "text", "text": TASK}, {"type": "text", "text": FORMAT_ERROR}]}]
    # The process started from a typed message serves the next step too.
    history = [{"role": "user", "content": FORMAT_ERROR}] + reply_items(second) + [observation(second.tool_calls[0].id, "A")]
    third = ask(provider, agent_messages(history))
    assert third.tool_calls[0].arguments == {"command": "pwd"} and third.provenance["cc_start"] == "continued"


@local
def test_a_broken_stream_is_resent_by_claude_code_and_the_agent_gets_the_whole_reply(stand_in):
    """Review S1: a stream cut after its first events is not a reply; Claude Code's resend is."""
    provider = stand_in.provider([{"blocks": [tool_use("ls")], "fault": "cut_after_start"}, [tool_use("ls -la")]])
    first = ask(provider, agent_messages([]), timeout_seconds=120)
    assert first.tool_calls[0].arguments == {"command": "ls -la"} and first.stop_reason == "tool_use"
    assert first.provenance["cc_dropped_streams"] == "1"


@local
def test_a_long_observation_reaches_the_model_whole(stand_in):
    """Review S2: Claude Code swapped results over about 50,000 characters for a path; the tool's _meta stops it."""
    provider = stand_in.provider([[tool_use("cat big")], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    big = "<output>" + "&é" * 150_000 + "</output>"
    ask(provider, agent_messages(reply_items(first) + [observation(first.tool_calls[0].id, big)]))
    sent = plain(stand_in.requests()[-1])[-1]["content"][0]["content"]
    assert "".join(part["text"] for part in sent) == big


@local
def test_a_reply_cut_short_is_returned_and_claude_code_asks_nothing_more(stand_in):
    """Review S3: on max_tokens Claude Code would ask the model to go on by itself; the process ends first."""
    provider = stand_in.provider([{"blocks": [{"type": "text", "text": "partial"}], "stop": "max_tokens"},
                                  [tool_use("never")]])
    started = time.monotonic()
    first = ask(provider, agent_messages([]))
    assert first.stop_reason == "max_tokens" and not first.tool_calls and provider._process is None
    assert time.monotonic() - started < 5  # not held by the request check
    assert len(wait_quiet(stand_in)) == 1


@local
def test_a_reply_with_nothing_visible_is_returned_and_claude_code_asks_nothing_more(stand_in):
    provider = stand_in.provider([[{"type": "thinking", "thinking": "..."}], [tool_use("never")]])
    first = ask(provider, agent_messages([]))
    assert not first.tool_calls and not first.text_blocks and provider._process is None
    assert len(wait_quiet(stand_in)) == 1


@local
def test_a_refusal_is_returned_and_claude_code_asks_nothing_more(stand_in):
    provider = stand_in.provider([{"blocks": [{"type": "text", "text": "I can't help."}], "stop": "refusal"},
                                  [tool_use("never")]])
    first = ask(provider, agent_messages([]))
    assert first.stop_reason == "refusal" and provider._process is None
    assert len(wait_quiet(stand_in)) == 1


@local
def test_two_waiting_calls_after_a_lost_process_resume_with_the_first_result_written(stand_in):
    """Review S6: the first result goes into the session file, the last call is left waiting and answered."""
    provider = stand_in.provider([[tool_use("ls"), tool_use("pwd")], [tool_use("id")]])
    first = ask(provider, agent_messages([]))
    provider.close()
    history = reply_items(first) + [observation(first.tool_calls[0].id, "A"), observation(first.tool_calls[1].id, "B")]
    second = ask(provider, agent_messages(history))
    assert second.tool_calls[0].arguments == {"command": "id"} and second.provenance["cc_start"] == "resumed_waiting_call"
    results = [b for b in merged(plain(stand_in.requests()[-1]))[-1]["content"] if b["type"] == "tool_result"]
    texts = [r["content"] if isinstance(r["content"], str) else r["content"][0]["text"] for r in results]
    assert [r["tool_use_id"] for r in results] == [c.id for c in first.tool_calls] and texts == ["A", "B"]


@local
def test_the_subscriptions_limit_is_typed_and_marked_for_the_guard(stand_in):
    provider = stand_in.provider([{"blocks": [], "fault": "http429_usage"}] * 12)
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages([]), timeout_seconds=120)
    assert caught.value.kind == "usage_limit" and not caught.value.transient
    mark = json.loads((provider._home / "USAGE_LIMIT").read_text())
    assert TOKEN not in json.dumps(mark) and provider._process is None


@local
def test_a_refused_login_is_not_transient(stand_in):
    provider = stand_in.provider([{"blocks": [], "fault": "http401"}] * 12)
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages([]), timeout_seconds=180)
    assert caught.value.kind == "login" and not caught.value.transient


@local
def test_the_request_audit_catches_another_output_cap(stand_in, monkeypatch):
    """Broken on purpose: Claude Code told another output cap than the agent's is caught from its request record."""
    import taste.providers._claude_code as module
    original = module.child_environment
    monkeypatch.setattr(module, "child_environment",
                        lambda *a, **k: {**original(*a, **k), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8000"})
    provider = stand_in.provider([[tool_use("ls")]])
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages([]))
    assert caught.value.kind == "shape" and "max_tokens" in str(caught.value)


@local
def test_the_session_closes_the_process(stand_in):
    """Review B2: the response session closes providers; this one has no HTTP client and ends its process."""
    provider = stand_in.provider([[tool_use("ls")]])
    assert provider._client is None
    ask(provider, agent_messages([]))
    process = provider._process.proc
    llm = LLM(azure_openai=route(), max_attempts=1, load_env_file=False)
    llm._providers["claude_code"] = provider
    for item in llm._providers.values():  # the loop ResponsesSession.close runs
        if getattr(item, "name", "") == "claude_code":
            item.close()
    assert process.poll() is not None and provider._process is None



@local
def test_claude_codes_own_resend_is_not_an_unseen_request(stand_in):
    """Re-review A: a 529 resent by Claude Code is a request with no reply of its own, not a call the agent missed."""
    provider = stand_in.provider([{"blocks": [], "fault": "http529"}, [tool_use("ls")], [tool_use("pwd")], [tool_use("id")]])
    first = ask(provider, agent_messages([]), timeout_seconds=120)
    history = reply_items(first) + [observation(first.tool_calls[0].id, "A")]
    second = ask(provider, agent_messages(history))
    history += reply_items(second) + [observation(second.tool_calls[0].id, "B")]
    third = ask(provider, agent_messages(history))
    assert [c.provenance["cc_unseen_requests"] for c in (first, second, third)] == ["0", "0", "0"]
    assert int(third.provenance["cc_api_retries"]) + int(second.provenance["cc_api_retries"]) + \
        int(first.provenance["cc_api_retries"]) >= 1


@local
def test_a_stop_leaves_its_kind_for_the_runs_reader(stand_in, monkeypatch):
    """Re-review B: a fidelity stop is told apart from an outage by the home's FAILURES.jsonl (run id, kind)."""
    import taste.providers._claude_code as module
    original = module.child_environment
    monkeypatch.setattr(module, "child_environment",
                        lambda *a, **k: {**original(*a, **k), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8000"})
    provider = stand_in.provider([[tool_use("ls")]])
    with pytest.raises(ClaudeCodeError):
        provider.complete(CompletionRequest(model=MODEL, system=[], messages=agent_messages([]), tools=[BASH],
                                            max_tokens=16384, sampling=SamplingConfig(effort="low"), role="worker",
                                            run_id="trial-run-7"))
    (line,) = [json.loads(x) for x in (provider._home / "FAILURES.jsonl").read_text().splitlines()]
    assert (line["run_id"], line["kind"], line["transient"]) == ("trial-run-7", "shape", False)
    assert TOKEN not in json.dumps(line)



def test_homes_go_to_the_persistent_folder_when_the_machine_has_one(tmp_path, monkeypatch):
    import taste.providers._claude_code as module
    monkeypatch.delenv("TASTE_CLAUDE_CODE_HOME", raising=False)
    persistent = tmp_path / "homes"
    monkeypatch.setattr(module, "PERSISTENT_HOMES", persistent)
    assert str(module._short_dir()).startswith("/tmp/tcc-")  # not there: /tmp
    persistent.mkdir(mode=0o1733)
    made = module._short_dir()
    assert made.parent == persistent and (made.stat().st_mode & 0o777) == 0o700
    monkeypatch.setenv("TASTE_CLAUDE_CODE_HOME", str(tmp_path / "chosen"))
    assert module._short_dir().parent == tmp_path / "chosen"



def _without_cache_marks(messages):
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [{k: v for k, v in block.items() if k != "cache_control"} for block in content]
        out.append({**message, "content": content})
    return out


@local
def test_a_dropped_reply_rewinds_claude_codes_own_session_so_the_cached_prefix_holds(stand_in):
    """Paid sample, Nov 19: a restart written from the agent's history missed the cache (no thinking); rewinding the
    live session keeps every earlier request byte for byte, thinking included, and drops only the call-less reply."""
    provider = stand_in.provider([[{"type": "thinking", "thinking": "plan"}, tool_use("ls")],
                                  [{"type": "thinking", "thinking": "done?"}, {"type": "text", "text": "All fixed, I think."}],
                                  [tool_use("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")]])
    first = ask(provider, agent_messages([]))
    history = reply_items(first) + [observation(first.tool_calls[0].id, "calc.py")]
    second = ask(provider, agent_messages(history))
    assert not second.tool_calls
    third = ask(provider, agent_messages(history + [{"role": "user", "content": FORMAT_ERROR}]))
    assert third.provenance["cc_start"] == "rewound_with_message" and third.tool_calls
    before, after = stand_in.requests()[-2], stand_in.requests()[-1]

    def blocks(request):
        return [(m["role"], json.dumps(b, sort_keys=True)) for m in _without_cache_marks(request["messages"])
                for b in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}])]
    kept = blocks(before)
    assert blocks(after)[:len(kept)] == kept  # every block the cache holds is unchanged, in order
    text = json.dumps(after["messages"])
    assert "All fixed" not in text and '"plan"' in text and FORMAT_ERROR.split("\n")[0] in text
    assert merged(plain(after))[-1]["content"][-1]["text"] == FORMAT_ERROR



@local
def test_two_dropped_replies_in_a_row_both_rewind(stand_in):
    """Review of 18ac562, finding 2: the second dropped reply follows [result, format error], and still rewinds."""
    provider = stand_in.provider([[tool_use("ls")], [{"type": "text", "text": "Done."}],
                                  [{"type": "text", "text": "Really done."}], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    history = reply_items(first) + [observation(first.tool_calls[0].id, "calc.py")]
    assert not ask(provider, agent_messages(history)).tool_calls
    third = ask(provider, agent_messages(history + [{"role": "user", "content": FORMAT_ERROR}]))
    assert not third.tool_calls and third.provenance["cc_start"] == "rewound_with_message"
    fourth = ask(provider, agent_messages(history + [{"role": "user", "content": FORMAT_ERROR},
                                                     {"role": "user", "content": FORMAT_ERROR}]))
    assert fourth.tool_calls and fourth.provenance["cc_start"] == "rewound_with_message"
    assert "Done." not in json.dumps(stand_in.requests()[-1]["messages"])
    earlier, last = ([(m["role"], json.dumps(b, sort_keys=True)) for m in _without_cache_marks(r["messages"])
                      for b in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}])]
                     for r in stand_in.requests()[-2:])
    # The label is true up to the agent's earlier message: every block before it is kept, and it gains a newline (as
    # Claude Code joins two texts in a turn), so only it and the new message are written to the cache again.
    assert last[:len(earlier) - 1] == earlier[:-1]
    assert last[len(earlier) - 1] == ("user", json.dumps({"text": FORMAT_ERROR + "\n", "type": "text"}, sort_keys=True))



@local
def test_claude_codes_progress_nudge_is_off_and_any_other_addition_is_refused(stand_in, monkeypatch):
    """Paid sample, Nov 19: Claude Code added "The user hasn't heard from you in a while..." after a quiet stretch.
    Its thresholds forced low, the route's switch keeps it out; broken on purpose (switch removed), the check refuses."""
    import taste.providers._claude_code as module
    original = module.child_environment
    forced = {"CLAUDE_CODE_SILENT_TURN_REMINDER_SECONDS": "1", "CLAUDE_CODE_SILENT_TURN_REMINDER_TURNS": "1"}
    monkeypatch.setattr(module, "child_environment", lambda *a, **k: {**original(*a, **k), **forced})
    provider = stand_in.provider([[tool_use(f"echo {i}")] for i in range(4)], delay=1.2)
    history = []
    for index in range(3):
        reply = ask(provider, agent_messages(history))
        history += reply_items(reply) + [observation(reply.tool_calls[0].id, f"out {index}")]
        time.sleep(1.5)
    assert not any("heard from you" in json.dumps(r["messages"]) for r in stand_in.requests())
    provider.close()

    def without_switch(*a, **k):
        env = {**original(*a, **k), **forced}
        env.pop("CLAUDE_CODE_SILENT_TURN_REMINDER")
        env.pop("CLAUDE_CODE_DISABLE_ATTACHMENTS")  # the second layer too, so that the check itself is tested
        return env
    monkeypatch.setattr(module, "child_environment", without_switch)
    broken = stand_in.provider([[tool_use(f"echo {i}")] for i in range(6)], delay=1.2)
    history = []
    with pytest.raises(ClaudeCodeError) as caught:
        for index in range(5):
            reply = ask(broken, agent_messages(history))
            history += reply_items(reply) + [observation(reply.tool_calls[0].id, f"out {index}")]
            time.sleep(1.5)
    assert caught.value.kind == "shape" and "silent_turn_reminder" in str(caught.value)



@local
@pytest.mark.parametrize("command", ["echo \" \u00b7 \" # a middle dot", "printf \"caf\u00e9 \U0001F600\"", "printf \"tab\\there\"", "echo \"\\u00b7\" # a JS escape written as text", "echo \"a\\\\nb\"", "printf \"\\ud83d\\ude00 \\u00e9\" # escapes written as text", "printf \"\\u00e9\\ud83d\\ude00\" # an escape then a pair", "printf \"\\ud83d x \\u00e9\" # a lone surrogate", "printf \"\\u001b[31m \\u00e9\" # a control escape", "printf \"\\\\u00b7 \\u00e9\" # an escaped backslash", "echo \"\\u00e9\" > C:/x # a Windows path"])
def test_a_command_with_non_ascii_reaches_the_agent_and_the_tool_server_alike(stand_in, command):
    """Re-run, Nov 19: a command holding a middle dot reached the tool server unlike the reply's call (protocol stop)."""
    provider = stand_in.provider([[tool_use(command)], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    assert first.tool_calls[0].arguments == {"command": command}  # the agent runs what the model wrote
    second = ask(provider, agent_messages(reply_items(first) + [observation(first.tool_calls[0].id, "out")]))
    assert second.tool_calls[0].arguments == {"command": "pwd"}
    # Claude Code decodes a \uXXXX written as text in its own copy only; counted, never a stop.
    from taste.providers._claude_code import unescaped_as_claude_code
    written_escape = unescaped_as_claude_code(command) != command  # what Claude Code's repair changes
    assert second.provenance["cc_inputs_reformatted"] == ("1" if written_escape else "0")



def test_claude_codes_decoding_is_matched_exactly():
    from taste.providers._claude_code import unescaped_as_claude_code
    assert unescaped_as_claude_code({"command": 'echo "\\u00b7 \\ud83d\\ude00 \\n"'}) == {"command": 'echo "· \U0001F600 \\n"'}
    assert unescaped_as_claude_code({"command": "plain \\t"}) == {"command": "plain \\t"}



@local
def test_a_call_that_differs_in_any_other_way_still_stops(stand_in):
    """Broken on purpose: the tool server's call is not the reply's call (beyond Claude Code's own repair)."""
    provider = stand_in.provider([[tool_use("ls")], [tool_use("pwd")]])
    first = ask(provider, agent_messages([]))
    provider._pending[0]["input"] = {"command": "ls -la"}  # as if the reply had said another command
    with pytest.raises(ClaudeCodeError) as caught:
        ask(provider, agent_messages(reply_items(first) + [observation(first.tool_calls[0].id, "out")]))
    assert caught.value.kind == "protocol" and provider._process is None



@local
def test_an_at_mention_in_the_task_reads_nothing_and_adds_nothing(stand_in):
    """Review of 11e0a3e, F5: a task's "@etc/hosts" was read from the host and attached; with the route's switches the
    message reaches the model exactly as written, and nothing is added."""
    provider = stand_in.provider([[tool_use("ls")]])
    task = "Please see @etc/hosts and the folder @tmp, the decorator @property and @types/node; mail a@b.com."
    reply = provider.complete(CompletionRequest(model=MODEL, system=[], messages=[{"role": "system", "content": SYSTEM},
                                                                                 {"role": "user", "content": task}],
                                                tools=[BASH], max_tokens=16384, sampling=SamplingConfig(effort="low"),
                                                role="worker"))
    assert reply.provenance["cc_checked"] == "yes"
    (request,) = stand_in.requests()
    assert merged(plain(request)) == [{"role": "user", "content": [{"type": "text", "text": task}]}]
    assert "localhost" not in json.dumps(request) and "@-mentioned" not in json.dumps(request)


def _note_date(request):
    """The date in Claude Code's environment note ("Today's date is ..."), as the model sees it."""
    import re
    found = re.findall(r"Today's date is (\d{4}-\d{2}-\d{2})", json.dumps(request["messages"]))
    return found[0] if found else None


def _date_in(zone):
    import datetime as dt
    from zoneinfo import ZoneInfo
    return dt.datetime.now(ZoneInfo(zone)).date().isoformat()


def _with_zone(monkeypatch, zone):
    import taste.providers._claude_code as module
    original = getattr(module.child_environment, "original", module.child_environment)

    def zoned(*a, **k):
        return {**original(*a, **k), "TZ": zone}
    zoned.original = original
    monkeypatch.setattr(module, "child_environment", zoned)
    return original


@local
def test_the_environment_note_gives_the_date_on_the_childs_clock(stand_in, monkeypatch):
    """Review of 29533da: the note's date follows the child's TZ, not the host's zone (this laptop's is US Eastern
    with daylight saving, the machine's UTC). Etc/GMT-14 and Etc/GMT+12 are 26 hours apart: their dates always differ."""
    provider = stand_in.provider([[tool_use("ls")]])
    ask(provider, agent_messages([]))
    assert _note_date(stand_in.requests(provider)[0]) == _date_in("Etc/GMT+5")
    for zone in ("Etc/GMT-14", "Etc/GMT+12"):
        _with_zone(monkeypatch, zone)
        other = stand_in.provider([[tool_use("ls")]])
        ask(other, agent_messages([]))
        assert _note_date(stand_in.requests(other)[0]) == _date_in(zone), zone


def _next_midnight(lead=90, now=None):
    """The zone (of the tz database) whose next local midnight is the soonest at least ``lead`` seconds away."""
    import datetime as dt
    from zoneinfo import ZoneInfo, available_timezones
    now = now or dt.datetime.now(dt.timezone.utc)
    best = None
    for name in sorted(available_timezones()):
        if not name.startswith(("Etc/GMT", "Pacific/", "Asia/", "America/", "Australia/", "Atlantic/", "Indian/")):
            continue
        local = now.astimezone(ZoneInfo(name))
        midnight = (local + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        if (midnight.utcoffset() != local.utcoffset()) or "/" not in name:
            continue  # a change of offset before midnight: not a clean test
        wait = (midnight - local).total_seconds()
        if wait >= lead and (best is None or wait < best[1]):
            best = (name, wait)
    return best


midnight = pytest.mark.skipif(os.environ.get("TASTE_CC_MIDNIGHT") != "1",
                              reason="opt-in, waits up to 30 minutes for a zone's midnight: TASTE_CC_MIDNIGHT=1")


@local
@midnight
def test_a_midnight_on_another_clock_adds_nothing_and_one_on_the_childs_own_is_refused(stand_in, monkeypatch):
    """Review of 29533da (adapted from its live midnight scenario): two episodes run across a zone's midnight. One has
    the route's own clock (UTC-5), as a batch on a machine whose zone is the one crossing midnight: its next call carries
    no date-change note and goes on. The other's child is set to the crossing zone: its next call carries "The date has
    changed", and the check refuses it."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    zone, wait = _next_midnight()
    assert wait < 1800, f"the next midnight ({zone}) is {wait:.0f} s away"
    if dt.datetime.now(ZoneInfo("Etc/GMT+5")).date() != (dt.datetime.now(ZoneInfo("Etc/GMT+5"))
                                                         + dt.timedelta(seconds=wait + 60)).date():
        pytest.skip("the route's own midnight falls inside the wait")
    deadline = time.time() + wait
    route_clock = stand_in.provider([[tool_use("ls")], [tool_use("pwd")]])
    first_route = ask(route_clock, agent_messages([]))
    original = _with_zone(monkeypatch, zone)
    crossing = stand_in.provider([[tool_use("ls")], [tool_use("pwd")]])
    first_crossing = ask(crossing, agent_messages([]))
    monkeypatch.setattr("taste.providers._claude_code.child_environment", original)
    before = _note_date(stand_in.requests(crossing)[0])
    assert before == dt.datetime.fromtimestamp(time.time(), ZoneInfo(zone)).date().isoformat()  # TZ honoured
    assert time.time() < deadline - 5, "the first calls ran past the zone's midnight"
    time.sleep(deadline - time.time() + 3)
    second = ask(route_clock, agent_messages(reply_items(first_route) + [observation(first_route.tool_calls[0].id, "A")]))
    assert second.provenance["cc_checked"] == "yes" and second.tool_calls
    assert not any("date has changed" in json.dumps(r["messages"]) for r in stand_in.requests(route_clock))
    with pytest.raises(ClaudeCodeError) as caught:
        ask(crossing, agent_messages(reply_items(first_crossing) + [observation(first_crossing.tool_calls[0].id, "B")]))
    assert caught.value.kind == "shape" and "date (changed)" in str(caught.value)
    assert "date has changed" in json.dumps(stand_in.requests(crossing)[-1]["messages"])


@local
def test_after_the_rejection_a_second_dropped_reply_is_labelled_by_what_the_cache_keeps(stand_in):
    """Review of 29533da, M1: keep going's rejection, then two replies with no call. Both rewinds move Claude Code's
    environment note after the new message, so both break the cached prefix once and both carry that label; after a
    plain step the second rewind keeps the prefix (test above) and keeps its own label."""
    provider = stand_in.provider([[{"type": "text", "text": "The reviewer is wrong."}],
                                  [{"type": "text", "text": "Still wrong."}], [tool_use("cat calc.py")]])
    history = [native({"type": "function_call", "call_id": "toolu_s", "name": "bash",
                       "arguments": json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}),
                       "status": "completed"}),
               observation("toolu_s", "A reviewer rejected the submission.")]
    ask(provider, agent_messages(history))
    history.append({"role": "user", "content": FORMAT_ERROR})
    second = ask(provider, agent_messages(history))
    history.append({"role": "user", "content": FORMAT_ERROR})
    third = ask(provider, agent_messages(history))
    assert [second.provenance["cc_start"], third.provenance["cc_start"]] == ["rewound_after_continue"] * 2
    assert third.tool_calls and "wrong" not in json.dumps(stand_in.requests()[-1]["messages"])

    def blocks(request):
        return [(m["role"], json.dumps(b, sort_keys=True)) for m in _without_cache_marks(request["messages"])
                for b in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}])]
    earlier, last = (blocks(r) for r in stand_in.requests()[-2:])
    assert last[:len(earlier)] != earlier  # the label is true: this request does not extend the one before
