"""The Claude Code route: admission, the stream reader, the session file, and (opt-in) the real ``claude`` binary.

    nice -n 10 python -m pytest tests/test_claude_code_route.py
    TASTE_CC_LOCAL_CLAUDE=1 nice -n 10 python -m pytest tests/test_claude_code_route.py

The opt-in part runs the real binary against a local stand-in for the Messages API (``tests.cc_route_mock_api``)
with a dummy key that is not a key; on macOS under ``sandbox-exec`` with outbound network allowed only to this
machine. The subscription's token is never read. The tests read every request the binary sent.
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

REAL = shutil.which("claude")
VERSION = "2.1.327"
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
    with pytest.raises(ProtocolFailure):  # two tools
        provider.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}], tools=[BASH, BASH], **base))
    with pytest.raises(ProtocolFailure):  # JSON mode
        provider.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}], tools=[BASH],
                                            **{**base, "sampling": SamplingConfig(effort="low", json_output=True)}))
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

    def start(script, *, delay=0.0):
        (tmp_path / "script.json").write_text(json.dumps(script))
        port_file = tmp_path / "port"
        if port_file.exists():
            port_file.unlink()
        log = tmp_path / "api.jsonl"
        if log.exists():
            log.unlink()
        server = subprocess.Popen([sys.executable, "-I", str(Path(__file__).with_name("cc_route_mock_api.py")),
                                   "--script", str(tmp_path / "script.json"), "--log", str(log),
                                   "--port-file", str(port_file)] + (["--delay", str(delay)] if delay else []))
        servers.append(server)
        for _ in range(200):
            if port_file.exists() and port_file.read_text():
                break
            time.sleep(0.05)
        sandbox = f"sandbox-exec -f {shlex.quote(str(profile))} " if shutil.which("sandbox-exec") else ""
        wrapper = tmp_path / "claude-local"
        wrapper.write_text("#!/bin/sh\nunset CLAUDE_CODE_OAUTH_TOKEN\n"
                           f"export ANTHROPIC_BASE_URL=http://127.0.0.1:{port_file.read_text()}\n"
                           "export ANTHROPIC_API_KEY=mock-not-a-key\n"
                           f"exec {sandbox}{shlex.quote(os.path.realpath(REAL))} \"$@\"\n")
        wrapper.chmod(0o755)
        home = Path(f"/tmp/tcct-{os.getpid()}-{len(made)}")
        shutil.rmtree(home, ignore_errors=True)
        provider = ClaudeCodeProvider(route=route(), binary=wrapper, home=home,
                                      environ={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8"})
        made.append(provider)
        return provider

    class StandIn:
        def provider(self, script, **kw):
            return start(script, **kw)

        def requests(self):
            lines = (tmp_path / "api.jsonl").read_text().splitlines()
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
    assert len(requests) == 2  # one model call a step, nothing else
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
