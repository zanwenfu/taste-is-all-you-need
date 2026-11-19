"""A local stand-in for the Messages API, so that the real ``claude`` binary can be tested with no model and no network.

Claude Code is pointed at it with ``ANTHROPIC_BASE_URL=http://127.0.0.1:<port>`` (and a token or key that is not
one). Each request that offers a tool (the agent loop) gets the next reply of a script, as a stream of server-sent
events or as one JSON body, whichever the request asks for; any other request gets a short text. Every request body is
logged, one JSON line each, with its order (``_n``) and time (``_t``), so a test can read what Claude Code sent.

    python3 -I tests/cc_route_mock_api.py --script turns.json --log requests.jsonl --port-file port.txt [--delay S]
    python3 -I tests/cc_route_mock_api.py --auto --log requests.jsonl --port-file port.txt [--port P]

The script is a JSON list; each entry is a list of content blocks ({"type": "text", "text"}, {"type": "tool_use",
"name", "input"[, "id"]} or {"type": "thinking", "thinking"}), or {"blocks": [...], "stop": <stop reason>, "fault":
<fault>}. Faults: "cut_after_start" (the stream breaks after its first events), "http429_usage" (the subscription's
limit, with its rate-limit headers), "http529", "http401", "http400_long". Past the script's end every reply is a
short text. ``--auto``: one harmless command, then the submission, for any agent request (a free run of the whole
path). Adapted from the reviewer tool's stand-in and the independent review's (Nov 18).
"""

from __future__ import annotations

import argparse
import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_IDS = itertools.count(1)
FAULTS = {"http429_usage": (429, "rate_limit_error"), "http529": (529, "overloaded_error"),
          "http401": (401, "authentication_error"), "http400_long": (400, "invalid_request_error")}


def _usage():
    return {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def _blocks(reply):
    out = []
    for block in reply:
        if block["type"] == "tool_use":
            out.append({"type": "tool_use", "id": block.get("id") or f"toolu_mock{next(_IDS):04d}", "name": block["name"],
                        "input": block["input"]})
        elif block["type"] == "thinking":
            out.append({"type": "thinking", "thinking": block.get("thinking", ""), "signature": "mock-signature"})
        else:
            out.append({"type": "text", "text": block["text"]})
    return out


def _events(message):
    """The message as the streaming API sends it."""
    head = {**message, "content": [], "stop_reason": None}
    yield "message_start", {"type": "message_start", "message": head}
    for index, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            yield "content_block_start", {"type": "content_block_start", "index": index,
                                          "content_block": {**block, "input": {}}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}}
        elif block["type"] == "thinking":
            yield "content_block_start", {"type": "content_block_start", "index": index,
                                          "content_block": {"type": "thinking", "thinking": "", "signature": ""}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "thinking_delta", "thinking": block["thinking"]}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "signature_delta", "signature": block["signature"]}}
        else:
            yield "content_block_start", {"type": "content_block_start", "index": index,
                                          "content_block": {"type": "text", "text": ""}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "text_delta", "text": block["text"]}}
        yield "content_block_stop", {"type": "content_block_stop", "index": index}
    yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": message["stop_reason"],
                                                               "stop_sequence": None}, "usage": {"output_tokens": 5}}
    yield "message_stop", {"type": "message_stop"}


def _auto_reply(body):
    """--auto: for any agent request, one harmless command and then the submission."""
    tools = [tool.get("name") for tool in body.get("tools") or () if not tool.get("defer_loading")]
    results = sum(1 for message in body.get("messages") or () if isinstance(message.get("content"), list)
                  for block in message["content"] if block.get("type") == "tool_result")
    command = "git status --short | head -5" if results == 0 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    return {"blocks": [{"type": "text", "text": "(stand-in reply)"},
                       {"type": "tool_use", "name": tools[0], "input": {"command": command}}]}


class Script:
    def __init__(self, replies, log, delay=0.0, auto=False):
        self.replies, self.log, self.lock, self.turn = list(replies), Path(log), threading.Lock(), 0
        self.delay, self.auto, self.n = delay, auto, 0

    def next(self, body):
        with self.lock:
            self.n += 1
            with self.log.open("a") as handle:
                handle.write(json.dumps({"_n": self.n, "_t": time.time(), **body}) + "\n")
            tools = [tool.get("name") for tool in body.get("tools") or () if not tool.get("defer_loading")]
            if not tools:
                return {"blocks": [{"type": "text", "text": "ok"}]}
            if self.auto:
                return _auto_reply(body)
            reply = self.replies[self.turn] if self.turn < len(self.replies) else [{"type": "text", "text": "done"}]
            self.turn += 1
            return reply if isinstance(reply, dict) else {"blocks": reply}


def handler(script):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            size = int(self.headers.get("content-length") or 0)
            body = json.loads(self.rfile.read(size) or b"{}")
            if not self.path.split("?")[0].endswith("/v1/messages"):
                with script.lock, script.log.open("a") as handle:
                    handle.write(json.dumps({"_path": self.path}) + "\n")
                self.send_response(404)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"type":"error","error":{"type":"not_found_error","message":"mock"}}')
                return
            spec = script.next(body)
            if script.delay and body.get("tools"):
                time.sleep(script.delay)
            blocks = _blocks(spec["blocks"])
            stop = spec.get("stop") or ("tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn")
            message = {"id": f"msg_mock{next(_IDS):04d}", "type": "message", "role": "assistant",
                       "model": body.get("model", "mock"), "content": blocks, "stop_reason": stop,
                       "stop_sequence": None, "usage": _usage()}
            fault = spec.get("fault")
            if fault in FAULTS:
                status, kind = FAULTS[fault]
                text = ("prompt is too long: 1050000 tokens > 1000000 maximum" if fault == "http400_long"
                        else f"mock {kind}")
                raw = json.dumps({"type": "error", "error": {"type": kind, "message": text}}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                if fault == "http429_usage":
                    reset = int(time.time()) + 3 * 3600
                    for name, value in (("retry-after", 3 * 3600), ("anthropic-ratelimit-unified-status", "rejected"),
                                        ("anthropic-ratelimit-unified-reset", reset),
                                        ("anthropic-ratelimit-unified-5h-status", "rejected"),
                                        ("anthropic-ratelimit-unified-5h-reset", reset),
                                        ("anthropic-ratelimit-unified-5h-utilization", "1.0"),
                                        ("anthropic-ratelimit-unified-representative-claim", "five_hour")):
                        self.send_header(name, str(value))
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for index, (name, data) in enumerate(_events(message)):
                    if fault == "cut_after_start" and index == 2:
                        self.wfile.flush()
                        self.connection.shutdown(2)
                        return
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                    self.wfile.flush()
            else:
                raw = json.dumps(message).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
    return Handler


def serve(script_path, log, port_file, delay=0.0, auto=False, port=0):
    script = Script(json.loads(Path(script_path).read_text()) if script_path else [], log, delay, auto)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(script))
    Path(port_file).write_text(str(server.server_address[1]))
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="")
    parser.add_argument("--log", required=True)
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    serve(args.script, args.log, args.port_file, args.delay, args.auto, args.port)
