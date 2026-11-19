"""The agent's one tool, offered to Claude Code over MCP's stdio transport and answered by the provider that started it.

Claude Code is the transport of the ``claude_code`` route (``taste.providers._claude_code``): the agent's own loop runs
in Taste, and Claude Code only carries each model call. The model must still see the agent's own tool, with its own
name, description and schema, so this server offers exactly that tool and nothing else. It runs nothing: every call is
passed, as one JSON line, to the provider's Unix socket, and the provider's answer, which is the observation the
agent's own loop produced for that call, is returned as the call's text, unchanged.

    python3 -I claude_code_mcp.py <spec.json>
        spec.json: {"socket": <path>, "tool": {"name", "description", "inputSchema"}}

Standard library only, so that ``-I`` (no site, no environment, no current directory) is safe. One call is passed at a
time, in the order Claude Code sends them; a provider that is gone ends the process group (claude with it), so that no
model call follows that nobody reads.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys

PROTOCOL = "2025-06-18"
SERVER = {"name": "msw", "version": "1"}


def _send(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _ask_provider(path, name, arguments):
    """One call to the provider: a JSON line out, a JSON line back ({"text": ...} or {"error": ...})."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(path)
        conn.sendall((json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n").encode())
        chunks = []
        while True:
            chunk = conn.recv(1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
            if chunk.endswith(b"\n"):
                break
    return json.loads(b"".join(chunks).decode() or "{}")


def serve(spec, stdin=sys.stdin):
    tool = spec["tool"]
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        method, ident = message.get("method"), message.get("id")
        if ident is None:  # a notification: nothing to answer
            continue
        if method == "initialize":
            asked = (message.get("params") or {}).get("protocolVersion") or PROTOCOL
            _send({"jsonrpc": "2.0", "id": ident, "result": {
                "protocolVersion": asked, "capabilities": {"tools": {"listChanged": False}}, "serverInfo": SERVER}})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": ident, "result": {"tools": [tool]}})
        elif method == "tools/call":
            params = message.get("params") or {}
            if params.get("name") != tool["name"]:
                _send({"jsonrpc": "2.0", "id": ident, "result": {
                    "content": [{"type": "text", "text": f"no tool {params.get('name')!r}"}], "isError": True}})
                continue
            try:
                answer = _ask_provider(spec["socket"], params.get("name"), params.get("arguments") or {})
                if "text" not in answer:
                    raise OSError("no answer")  # an empty answer: the provider is gone
            except (OSError, ValueError):
                # The provider is gone: an error here would only make Claude Code ask the model again, a call nobody
                # reads. Claude Code (this server's parent) ends instead, then its group and this server.
                for end in (lambda: os.kill(os.getppid(), signal.SIGKILL), lambda: os.killpg(os.getpgrp(), signal.SIGKILL)):
                    try:
                        end()
                    except OSError:
                        pass
                return
            if "text" in answer:
                _send({"jsonrpc": "2.0", "id": ident, "result": {
                    "content": [{"type": "text", "text": answer["text"]}], "isError": False}})
            else:
                _send({"jsonrpc": "2.0", "id": ident, "result": {
                    "content": [{"type": "text", "text": str(answer.get("error", "no answer"))}], "isError": True}})
        elif method == "ping":
            _send({"jsonrpc": "2.0", "id": ident, "result": {}})
        else:
            _send({"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"no method {method}"}})


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        serve(json.load(handle))
