"""Claude Code hooks for the memory stress test's push setup (studies.claude_code.bench_memory, Dec 15 2026): the git memory hands
its entries to Claude when they apply. Standard library only: the hooks run inside the task container, whose Python may be 3.8,
and reach the memory service on the machine through the socket in the mounted memory folder.

    prompt   UserPromptSubmit (each task's message): the whole-project entries that best match the task, as the service ranks
             them (the store's own BM25 over the whole-project entries, the top bench_memory.PUSH_TOP_K), and a line pointing to
             memory_search and memory_fetch for the rest
    post     PostToolUse: the scoped entries whose scope covers a path the call touched (a file, or a folder that can hold such
             files), on the first such call in this context
    compact  SessionStart, matcher "compact": the current task's whole-project entries again; scoped entries come again on their
             next touch

Every delivery is logged to deliveries.jsonl in the memory folder with the entry ids it carried and its characters, so the
offline scorer can tell which entries were in front of Claude in each task. The hook never blocks Claude: if the service does not
answer, it logs the error and gives nothing.

    python3 -B bench_push_hook.py prompt --memory /cc/memory < hook-input.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from git_memory_hook import PROJECT, ask, touched_paths_any

PUSH_HEADER = "From the project memory, the entries for the whole project that best match this task:"
PUSH_POINTER = ("More of the project memory arrives when you open or change the files it covers; search all of it with memory_search "
                "and read a result in full with memory_fetch.")
SCOPED_HEADER = "From the project memory, for the files you just touched:"
STATE = "bench-push.json"


def top_text(rows: list) -> str:
    """What comes with a task's message and again after a compaction."""
    listed = PUSH_HEADER + "\n" + "".join(f"- {r['text']}\n" for r in rows) + "\n" if rows else ""
    return listed + PUSH_POINTER


def scoped_text(rows: list) -> str:
    return SCOPED_HEADER + "\n" + "".join(f"- {r['text']}\n" for r in rows)


def _load(memory: Path) -> dict:
    try:
        return json.loads((memory / STATE).read_text())
    except (OSError, ValueError):
        return {}


def _save(memory: Path, data: dict) -> None:
    (memory / STATE).write_text(json.dumps(data))


def _log(memory: Path, record: dict) -> None:
    try:
        with (memory / "deliveries.jsonl").open("a") as log:
            log.write(json.dumps({"time": time.time(), **record}) + "\n")
    except OSError:
        pass


def _output(event_name: str, text: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": event_name, "additionalContext": text}})


def run(mode: str, event: dict, memory: Path) -> str:
    session = str(event.get("session_id") or "")
    try:
        data = _load(memory)
        state = data.get(session) or {"top": [], "sent": [], "cwd": PROJECT}
        if mode == "prompt":  # a new task: its best whole-project entries; each task starts with the shell at /app
            rows = ask(memory, {"op": "bench_top", "text": str(event.get("prompt") or "")}).get("entries") or []
            state.update(top=rows, cwd=PROJECT)
            data[session] = state
            _save(memory, data)
            text = top_text(rows)
            _log(memory, {"mode": mode, "session": session, "entry_ids": [r["id"] for r in rows], "chars": len(text)})
            return _output("UserPromptSubmit", text)
        if mode == "compact":
            if event.get("source", "compact") != "compact":
                return ""
            state["sent"] = []  # scoped entries come again on their next touch
            data[session] = state
            _save(memory, data)
            rows = state.get("top") or []
            text = top_text(rows)
            _log(memory, {"mode": mode, "session": session, "entry_ids": [r["id"] for r in rows], "chars": len(text)})
            return _output("SessionStart", text)
        if mode != "post":
            return ""
        paths, cwd = touched_paths_any(event, state.get("cwd") or PROJECT)
        state["cwd"] = cwd
        rows = []
        if paths:
            sent = list(state.get("sent") or [])
            rows = [r for r in ask(memory, {"op": "bench_for", "paths": paths}).get("entries") or [] if r["id"] not in sent]
            state["sent"] = sent + [r["id"] for r in rows]
        data[session] = state
        _save(memory, data)
        if not rows:
            return ""
        text = scoped_text(rows)
        _log(memory, {"mode": mode, "session": session, "tool": event.get("tool_name"), "paths": paths[:5],
                      "entry_ids": [r["id"] for r in rows], "chars": len(text)})
        return _output("PostToolUse", text)
    except Exception as error:  # the memory being down must never stop Claude: log it and give nothing
        _log(memory, {"mode": mode, "session": session, "error": f"{type(error).__name__}: {error}"[:300]})
        return ""


def main(argv=None, stdin=None, stdout=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("prompt", "post", "compact"))
    parser.add_argument("--memory", type=Path, default=Path("/cc/memory"))
    args = parser.parse_args(argv)
    raw = (stdin or sys.stdin).read()
    try:
        event = json.loads(raw) if raw.strip() else {}
    except ValueError:
        event = {}
    output = run(args.mode, event, args.memory)
    if output:
        (stdout or sys.stdout).write(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
