"""Claude Code hooks for the memory stress test's push setup (studies.claude_code.bench_memory, Dec 15 2026): the git memory hands
its entries to Claude when they apply, and chooses which. Standard library only: the hooks run inside the task container, whose
Python may be 3.8, and reach the memory service on the machine through the socket in the mounted memory folder.

    prompt   UserPromptSubmit (each task's message): the whole-project entries that best match the task (the store's own BM25 over
             the whole-project entries, the top PUSH_TOP_K, ranked by the service), and a line pointing to memory_search and
             memory_fetch for the rest
    post     PostToolUse: on the first touch of a path in this task, the top PUSH_SCOPED_K scoped entries whose scope covers that
             path, ranked by the service with BM25 against the task's text and the path; entries already in view are left out
    compact  SessionStart, matcher "compact": the same selection again, the task's whole-project entries and every scoped entry
             chosen so far in this task

Every printed output, its JSON included, stays at or under HOOK_OUTPUT_MAX characters (Claude Code 2.1.325 replaces a hook output
over 10,000 characters with a file path and a short preview): the lowest-ranked entries are dropped until it fits, and the log says
how many. Every delivery is logged to deliveries.jsonl in the memory folder with the entry ids it carried and its characters, so
the offline scorer can tell which entries were in front of Claude in each task. The hook never blocks Claude: if the service does
not answer, it logs the error and gives nothing.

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

PUSH_TOP_K = 10  # the whole-project entries added with each task's message
PUSH_SCOPED_K = 8  # the scoped entries added on the first touch of a path in a task
HOOK_OUTPUT_MAX = 9000  # characters of one printed hook output; Claude Code's cap is 10,000
PUSH_HEADER = "From the project memory, the entries for the whole project that best match this task:"
PUSH_POINTER = ("More of the project memory arrives when you open or change the files it covers; search all of it with memory_search "
                "and read a result in full with memory_fetch.")
SCOPED_HEADER = "From the project memory, for the files you just touched:"
STATE = "bench-push.json"
EVENTS = {"prompt": "UserPromptSubmit", "post": "PostToolUse", "compact": "SessionStart"}


def top_text(rows: list) -> str:
    """What comes with a task's message."""
    listed = PUSH_HEADER + "\n" + "".join(f"- {r['text']}\n" for r in rows) + "\n" if rows else ""
    return listed + PUSH_POINTER


def scoped_text(rows: list) -> str:
    return SCOPED_HEADER + "\n" + "".join(f"- {r['text']}\n" for r in rows)


def compact_text(top: list, scoped: list) -> str:
    """After a compaction: the task's whole-project entries, then the scoped entries chosen so far in the task."""
    return top_text(top) + ("\n\n" + scoped_text(scoped) if scoped else "")


def output(mode: str, text: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": EVENTS[mode], "additionalContext": text}})


def fit_rows(build, rows: list, limit: int = HOOK_OUTPUT_MAX) -> tuple:
    """(the rows kept, how many were dropped): the lowest-ranked rows (the last) are dropped until build(rows) fits in ``limit``."""
    kept = list(rows)
    while kept and len(build(kept)) > limit:
        kept.pop()
    return kept, len(rows) - len(kept)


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


def _deliver(memory: Path, mode: str, session: str, build, rows: list, extra: dict) -> tuple:
    """The printed output for ``rows`` (fitted under the cap), logged; returns (output, the rows delivered)."""
    kept, dropped = fit_rows(lambda r: output(mode, build(r)), rows)
    text = build(kept)
    _log(memory, {"mode": mode, "session": session, **extra, "entry_ids": [r["id"] for r in kept], "chars": len(text),
                  **({"dropped": dropped} if dropped else {})})
    return output(mode, text), kept


def run(mode: str, event: dict, memory: Path, asker=None) -> str:
    """One hook call; ``asker`` stands in for the memory service (the dry run answers from the entries themselves)."""
    session = str(event.get("session_id") or "")
    query = asker if asker is not None else ask
    try:
        data = _load(memory)
        state = data.get(session) or {"task": "", "top": [], "chosen": [], "paths": [], "sent": [], "cwd": PROJECT}
        if mode == "prompt":  # a new task: its best whole-project entries; each task starts with the shell at /app
            task = str(event.get("prompt") or "")
            top = query(memory, {"op": "bench_top", "text": task}).get("entries") or []
            printed, kept = _deliver(memory, mode, session, top_text, top, {})
            sent = list(dict.fromkeys(list(state.get("sent") or []) + [r["id"] for r in kept]))
            state.update(task=task, top=top, chosen=[], paths=[], sent=sent, cwd=PROJECT)
            data[session] = state
            _save(memory, data)
            return printed
        if mode == "compact":
            if event.get("source", "compact") != "compact":
                return ""
            top = state.get("top") or []
            ids = {r["id"] for r in top}
            chosen = [r for r in state.get("chosen") or [] if r["id"] not in ids]
            printed, kept = _deliver(memory, mode, session, lambda rows: compact_text([r for r in rows if r["id"] in ids],
                                                                                        [r for r in rows if r["id"] not in ids]),
                                     top + chosen, {})
            state["sent"] = [r["id"] for r in kept]
            data[session] = state
            _save(memory, data)
            return printed
        if mode != "post":
            return ""
        paths, cwd = touched_paths_any(event, state.get("cwd") or PROJECT)
        state["cwd"] = cwd
        new = [p for p in paths if p not in (state.get("paths") or [])]
        printed = ""
        if new:
            state["paths"] = list(state.get("paths") or []) + new
            rows = query(memory, {"op": "bench_for", "paths": new, "text": state.get("task") or "", "k": PUSH_SCOPED_K}).get("entries") or []
            known = {r["id"] for r in state.get("chosen") or []}
            state["chosen"] = list(state.get("chosen") or []) + [r for r in rows if r["id"] not in known]
            sent = set(state.get("sent") or [])
            fresh = [r for r in rows if r["id"] not in sent]
            if fresh:
                printed, kept = _deliver(memory, mode, session, scoped_text, fresh,
                                         {"tool": event.get("tool_name"), "paths": new[:5]})
                state["sent"] = list(state.get("sent") or []) + [r["id"] for r in kept]
        data[session] = state
        _save(memory, data)
        return printed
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
    printed = run(args.mode, event, args.memory)
    if printed:
        (stdout or sys.stdout).write(printed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
