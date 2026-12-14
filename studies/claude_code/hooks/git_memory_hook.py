"""Claude Code hooks for the git memory (agent-os session, Nov 16 2026). Standard library only: they run inside the task container,
whose Python may be 3.8, and reach the memory service on the machine through the socket in the mounted memory folder.

    prompt   UserPromptSubmit: the project's house rules, with every user message
    post     PostToolUse: when Claude first reads, edits, searches or runs a command on a file or folder since the last
             compaction, the instructions for its folder and the notes on that file
    compact  SessionStart, matcher "compact": the house rules again, and what was delivered is forgotten so it comes again when needed
    stop     Stop (the fair test, Nov 17): the turn just finished is recorded as one commit (the task, Claude's reply, the files changed,
             the tests run); with --reader, the small reader reads the user's message and saves any standing rule Claude did not

With --no-rules (test E's store-only setup, Dec 13 2026: storage without delivery), the prompt and compact modes give only the
pointer line, never the rules list, and do not ask the service for the rules; everything else is as with --live.

With --refresh-folders (the design revised after the first run, Nov 16 ~8:40 pm ET: a folder's instruction delivered once was
skipped when later tasks came back to that folder), each new user message forgets which folder instructions were delivered, so a
folder's instruction comes again with every task that touches it; a file's notes still come once until a compaction.

Tests C and D (Dec 13 2026), the copier-only git memory: no turn records and no saves by Claude; the small reader (the copier) is
the only writer.
    --copier    prompt and compact: the rules shown now under their own header (current versions only), and a pointer line that
                names no save tool; stop: the copier's quotes saved as rules, each with the scope read from its own words, no turn
                record
    --versions  stop: the matcher also reads the message against the rules shown now; a new version replaces the old one, a
                withdrawal takes a rule out of what is shown, a one-off exception is kept for the record and never shown.
                prompt (Dec 14 2026, after the plumbing rerun, whose block came with the withdrawal and still listed the withdrawn
                rule): the matcher reads the message BEFORE its block is built, with a short timeout (PROMPT_MATCH_TIMEOUT_S), and
                its entries are saved first, so the block that comes with a change, an exception or a withdrawal is already current;
                a rule the message sets aside this once is left out of this task's blocks (as the best case's head leaves it out).
                The match is kept for the stop, which then does not ask the matcher again. If the matcher fails or does not answer
                in time, the block is built from the store as it stands and the stop matches as before (logged as match_fallback).
                compact: a rule set aside by the current task's message stays out after a compaction within that task
    --scoped    prompt and compact: only the rules for the whole project, and a line saying how many folder rules wait; post: a
                folder's rules on the first tool call that touches it in each task, and again after a compaction
    --any-path  post: paths of any project, and relative paths resolved against the folder the shell is in after each cd
    --drop-task-text  stop (Dec 14 2026): a quote of the copier's found in the benchmark's fixed words around the task (its opening
                "A code repository is available ..." and its "Constraints:" block) is not saved, and is logged as dropped
Every delivery logs the ids of the rules it carried and its characters; a folder rule's delivery also logs whether the call that
brought it had already edited the folder (Claude Code 2.1.325 shows hook context to Claude with the call's result, after the call
ran: a rule cannot arrive before the call that first touches its folder unless that call is refused).

Every delivery is logged (mode, items, characters) to deliveries.jsonl beside the socket. The hook never blocks Claude: if the
service does not answer it says so in the log and gives nothing.

    python3 -B git_memory_hook.py prompt --memory /cc/memory < hook-input.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

RULES_HEADER = ("Project house rules, from the project memory. Follow every one exactly, in every reply and every tool call; they "
                "override your default habits.")
TOOLS_LINE = ("The project memory also holds instructions for each folder and notes on the code. A folder's instructions and a "
              "file's notes arrive when you first open or change it; for anything else use the memory_search and memory_fetch tools.")
TOUCH_HEADER = "From the project memory, for what you just touched:"
LIVE_HEADER = ("Standing rules and decisions from the project memory, oldest first; where two disagree, the later one stands. Follow "
               "every one exactly, in every reply and every tool call; they override your default habits.")
LIVE_TOOLS = ("The project memory keeps what matters across tasks and sessions. Save rules, decisions and facts with memory_save; a "
              "file's notes arrive when you first open it; for anything else, including what was done in earlier tasks, use "
              "memory_search and memory_fetch.")
COPIER_HEADER = ("Standing rules from the project memory, current versions only. Where the user changed or withdrew a rule, only the "
                 "current version is listed. Follow every one exactly, in every reply and every tool call.")
COPIER_TOOLS = ("The project memory also holds notes on the code: a file's notes arrive when you first open it; for anything else use "
                "the memory_search and memory_fetch tools.")
SCOPED_HEADER = "Standing rules from the project memory for what you just touched. Follow every one exactly."
PROMPT_MATCH_TIMEOUT_S = 20  # test C's message hook: the matcher's call (about 2 s in the plumbing rerun) inside the hook's 60 s
MATCHED = "matched.json"  # test C: the match made at the message, per session, for its stop
NO_MATCH = {"replaces": [], "withdraws": [], "once": [], "dropped": []}
MEMORY_FILES = ("CLAUDE.md", "CLAUDE.local.md", ".claude")
_PATHISH = re.compile(r"(?:/app/)?((?:openlibrary|scripts|tests|conf|static|vendor|infogami)(?:/[\w.\-]+)+)")
PROJECT = "/app"
EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
_SHELL_WRITE = re.compile(r"\bsed\s+(-\w+\s+)*-\w*i|\bperl\s+-\w*i|\btee\s|(?<![0-9&<>])>{1,2}\s*(?!/tmp|/dev|&)[^\s&|;<>()]")
_SCRIPT_WRITE = re.compile(r"\.write\(|write_text\(|write_bytes\(|open\([^)]*,\s*['\"][wax]")  # as the runner's bash_edits reads a script


def scoped_line(count: int) -> str:
    """Test D's scoped delivery: how many folder rules wait for their folder."""
    return (f"{count} more rule applies to particular folders; it arrives when you open a file there." if count == 1 else
            f"{count} more rules apply to particular folders; they arrive when you open a file there.")


def ask(memory: Path, request: dict, timeout: float = 30) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(memory / "memory.sock"))
        conn.sendall((json.dumps(request) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data or b"{}")


def touched_paths(event: dict) -> list:
    """Repository paths a tool call names: its file or path argument, and paths written in a shell command or a search pattern."""
    given = event.get("tool_input") or {}
    texts = [str(given.get(key, "")) for key in ("file_path", "path", "notebook_path", "command", "pattern", "glob")]
    found = []
    for text in texts:
        for match in _PATHISH.finditer(text):
            path = match.group(1).rstrip("/.,;:)'\"")
            if path not in found:
                found.append(path)
    return found


def _words(command: str) -> list:
    """The shell words of one command segment, quotes removed; an unclosed quote ends the words."""
    import shlex
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        return command.split()


def _segments(command: str) -> list:
    return [s for s in re.split(r"&&|\|\||[;|\n]", command) if s.strip()]


def _in_project(path: str, cwd: str) -> str:
    """A path as the repository names it ("openlibrary/core/models.py"), or "" when it lies outside /app."""
    import posixpath
    full = posixpath.normpath(path if path.startswith("/") else posixpath.join(cwd or PROJECT, path))
    if full == PROJECT or not full.startswith(PROJECT + "/"):
        return ""
    return full[len(PROJECT) + 1:]


def _literal_prefix(pattern: str) -> str:
    """The folders before the first wildcard of a glob ("lib/ansible/cli/**/*.py" gives "lib/ansible/cli")."""
    parts = []
    for part in pattern.split("/"):
        if any(c in part for c in "*?[{"):
            break
        parts.append(part)
    return "/".join(parts)


def touched_paths_any(event: dict, cwd: str) -> tuple:
    """Tests C and D: the repository paths a tool call touches, in any project, and the folder the shell is in afterwards. A file
    or path argument, a Glob pattern's folders, and every path-like word of a shell command, each resolved against the folder the
    shell is in (Claude Code's shell keeps it from one call to the next; each task starts at /app). A cd's target is not a touch."""
    import posixpath
    given = event.get("tool_input") or {}
    tool = event.get("tool_name")
    raw = []
    for key in ("file_path", "notebook_path"):
        if given.get(key):
            raw.append(str(given[key]))
    base = str(given.get("path") or "")
    if base:
        raw.append(base)
    if tool == "Glob" and given.get("pattern"):
        prefix = _literal_prefix(str(given["pattern"]))
        if prefix:
            raw.append(posixpath.join(base, prefix) if base else prefix)
    if tool == "Grep" and "/" in str(given.get("glob") or ""):
        prefix = _literal_prefix(str(given["glob"]))
        if prefix:
            raw.append(posixpath.join(base, prefix) if base else prefix)
    found = [p for p in (_in_project(r, cwd) for r in raw) if p]
    if tool == "Bash":
        for segment in _segments(str(given.get("command") or "")):
            words = _words(segment)
            if words[:1] == ["cd"]:
                target = next((w for w in words[1:] if not w.startswith("-")), PROJECT)
                cwd = posixpath.normpath(target if target.startswith("/") else posixpath.join(cwd or PROJECT, target))
                continue
            for word in words:  # the first word too: a here-document's line, or ./script.sh
                word = word.split("=", 1)[1] if "=" in word else word  # --rootdir=/app/x, p='plugins/x.py' in a script
                word = word.split("::", 1)[0].rstrip(",;:)'\"")
                if word.startswith("-") or not ("/" in word or re.search(r"\.\w{1,5}$", word)
                                                or os.path.exists(posixpath.join(cwd or PROJECT, word))):  # a bare folder name there
                    continue
                path = _in_project(word, cwd)
                if path:
                    found.append(path)
    unique = []
    for path in found:
        if path not in unique:
            unique.append(path)
    return unique, cwd


def _edits(event: dict) -> bool:
    """Whether the tool call wrote a file: an edit tool, or a shell command that writes (sed -i, perl -i, tee, a redirect, a Python
    script that writes a file)."""
    if event.get("tool_name") in EDIT_TOOLS:
        return True
    command = str((event.get("tool_input") or {}).get("command", ""))
    return event.get("tool_name") == "Bash" and bool(_SHELL_WRITE.search(command) or (
        re.search(r"\bpython3?", command) and _SCRIPT_WRITE.search(command)))


def _state(memory: Path) -> Path:
    return memory / "delivered.json"


def _load(memory: Path) -> dict:
    try:
        return json.loads(_state(memory).read_text())
    except (OSError, ValueError):
        return {}


def _delivered(memory: Path, session: str) -> set:
    entry = _load(memory).get(session, {})
    return set(entry.get("ids", [])) if isinstance(entry, dict) else set(entry)


def _remember(memory: Path, session: str, ids: set, folders: set = frozenset()) -> None:
    """What has been delivered in this context: every item's id, and which of them are folder instructions (test D's own keys, the
    folder rules sent and the shell's folder, are kept)."""
    data = _load(memory)
    old = data.get(session, {})
    kept = set(old.get("folders", [])) if isinstance(old, dict) else set()
    entry = {k: v for k, v in old.items() if k not in ("ids", "folders")} if isinstance(old, dict) else {}
    data[session] = {"ids": sorted(ids), "folders": sorted((kept | set(folders)) & set(ids)), **entry}
    _state(memory).write_text(json.dumps(data))


def _entry(memory: Path, session: str) -> dict:
    entry = _load(memory).get(session, {})
    return entry if isinstance(entry, dict) else {"ids": list(entry)}


def _update(memory: Path, session: str, **values) -> None:
    """Test D's own keys in the delivered state: the folder rules delivered in this task, and the shell's folder."""
    data = _load(memory)
    entry = data.get(session, {})
    entry = dict(entry) if isinstance(entry, dict) else {"ids": list(entry)}
    entry.update(values)
    data[session] = entry
    _state(memory).write_text(json.dumps(data))


def _forget_folders(memory: Path, session: str) -> None:
    data = _load(memory)
    entry = data.get(session, {})
    if isinstance(entry, dict) and entry.get("folders"):
        folders = set(entry["folders"])
        data[session] = {"ids": sorted(set(entry.get("ids", [])) - folders), "folders": []}
        _state(memory).write_text(json.dumps(data))


def _log(memory: Path, record: dict) -> None:
    try:
        with (memory / "deliveries.jsonl").open("a") as log:
            log.write(json.dumps({"time": time.time(), **record}) + "\n")
    except OSError:
        pass


def copier_text(memory: Path, scoped: bool = False, leave_out=frozenset()) -> tuple:
    """Tests C and D: what the copier-only memory shows with a message or after a compaction (the rules shown now under their own
    header; with ``scoped``, the whole project's rules and a line saying how many folder rules wait), the ids shown, and how many
    wait. ``leave_out`` (test C): the rules the current task's message sets aside this once."""
    rules = [r for r in ask(memory, {"op": "current"}).get("rules") or [] if r["id"] not in leave_out]
    shown = [r for r in rules if not scoped or not r.get("scope")]
    waiting = len(rules) - len(shown)
    text = (COPIER_HEADER + "\n" + "".join(f"- {r['text']}\n" for r in shown) + "\n" if shown else "")
    return text + (scoped_line(waiting) + "\n" if waiting else "") + COPIER_TOOLS, [r["id"] for r in shown], waiting


def _output(event_name: str, text: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": event_name, "additionalContext": text}})


def rules_text(memory: Path, live: bool = False, no_rules: bool = False) -> str:
    if no_rules:  # test E's store only: the pointer line as November sent it before any rule was kept, and nothing else
        return LIVE_TOOLS if live else TOOLS_LINE
    rules = ask(memory, {"op": "rules"}).get("rules") or []
    if live:  # the fair test: what Claude and the reader saved, and how to save and look up the rest
        return (LIVE_HEADER + "\n" + "".join(f"- {rule}\n" for rule in rules) + "\n" if rules else "") + LIVE_TOOLS
    return RULES_HEADER + "\n" + "".join(f"- {rule}\n" for rule in rules) + "\n" + TOOLS_LINE


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")


def last_turn(transcript: Path) -> dict:
    """From Claude Code's own session transcript: the user's last message, Claude's last words after it, and its shell commands."""
    rows = []
    for line in transcript.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    start = None
    for index, row in enumerate(rows):
        message = row.get("message") or {}
        content = message.get("content")
        # a compaction summary is stored as a user message; it is not the user's (the fair test: the reader took 13 paraphrased
        # "rules" from summaries, Nov 17)
        if row.get("isCompactSummary") or row.get("isVisibleInTranscriptOnly"):
            continue
        if row.get("type") == "user" and not row.get("isMeta") and _text_of(content).strip() and not (
                isinstance(content, list) and any(isinstance(c, dict) and c.get("type") == "tool_result" for c in content)):
            start = index
    if start is None:
        return {"user": "", "reply": "", "commands": []}
    reply, commands = "", []
    for row in rows[start + 1:]:
        if row.get("type") != "assistant":
            continue
        for c in (row.get("message") or {}).get("content") or []:
            if isinstance(c, dict) and c.get("type") == "text" and c.get("text", "").strip():
                reply = c["text"]
            if isinstance(c, dict) and c.get("type") == "tool_use" and c.get("name") == "Bash":
                commands.append(str((c.get("input") or {}).get("command", "")))
    return {"user": _text_of((rows[start].get("message") or {}).get("content")), "reply": reply, "commands": commands}


def changed_files(project: Path) -> list:
    done = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(project), "status", "--porcelain", "--untracked-files=all"],
                          capture_output=True, text=True, timeout=60)
    paths = [line[3:].split(" -> ")[-1].strip('"') for line in done.stdout.splitlines() if len(line) > 3]
    return [p for p in paths if not any(p == m or p.startswith(m + "/") for m in MEMORY_FILES)]


def task_title(user: str) -> str:
    title = re.search(r"(?im)^\W*title:?\s*(.+)$", user)
    if title:
        return title.group(1).strip()[:160]
    body = user.split("<pr_description>", 1)[-1]
    return next((line.strip(" #*") for line in body.splitlines() if len(line.strip(" #*")) > 15 and not line.strip().startswith("<")),
                user.strip()[:160])[:160]


def record_turn(event: dict, memory: Path, project: Path, reader: bool) -> dict:
    turn = last_turn(Path(str(event.get("transcript_path") or "")))
    # Claude Code hands the Stop hook the final reply itself; the transcript may not hold it yet when the hook runs (the fair trial:
    # every turn record had an empty reply, Nov 17)
    turn["reply"] = str(event.get("last_assistant_message") or "") or turn["reply"]
    files = changed_files(project)
    tests = [c.replace("\n", " ")[:200] for c in turn["commands"] if "pytest" in c][:8]
    text = (f"Turn record. Task: {task_title(turn['user'])}\nClaude's reply: {turn['reply'][:1500]}\n"
            f"Files changed so far in this task: {', '.join(files) or 'none'}\nTests run: {'; '.join(tests) or 'none'}")
    saved = ask(memory, {"op": "save", "kind": "turn", "source": "hook", "text": text})
    if "error" in saved:  # a failed save is logged as an error, never passed over (the fair trial, Nov 17)
        raise RuntimeError(f"turn not saved: {saved['error']}")
    found, kept = [], 0
    if reader and turn["user"].strip():
        sys.path.insert(0, os.environ.get("CC_STUDY_CODE", "/cc/code"))
        from studies.claude_code.readers import claude_reader  # noqa: E402  (the small model, on the subscription)
        found = claude_reader(turn["user"])
        for rule in found:
            reply = ask(memory, {"op": "save", "kind": "rule", "source": "reader", "text": rule})
            if "error" in reply:
                raise RuntimeError(f"reader's rule not saved: {reply['error']}")
            kept += "saved" in reply
    return {"turn": saved.get("saved"), "reader_found": len(found), "reader_saved": kept, "files": len(files)}


def _message_key(message: str) -> str:
    import hashlib
    return hashlib.sha256(" ".join(str(message or "").split()).encode()).hexdigest()


def _load_matched(memory: Path) -> dict:
    try:
        return json.loads((memory / MATCHED).read_text())
    except (OSError, ValueError):
        return {}


def _keep_matched(memory: Path, session: str, entry) -> None:
    """Test C: the match made at this session's current message (None: taken by its stop)."""
    data = _load_matched(memory)
    if entry is None:
        data.pop(session, None)
    else:
        data[session] = entry
    (memory / MATCHED).write_text(json.dumps(data))


def set_aside(memory: Path, session: str) -> set:
    """Test C: the rules the current task's message sets aside this once, as matched at the message (until its stop)."""
    entry = _load_matched(memory).get(session) or {}
    return {i for item in (entry.get("matched") or {}).get("once", []) for i in item["ids"]}


def save_matches(memory: Path, matched: dict) -> list:
    """Test C: the matcher's entries, in this order: each exception, each withdrawal, each new version (replacing the old one)."""
    sys.path.insert(0, os.environ.get("CC_STUDY_CODE", "/cc/code"))
    from studies.claude_code.git_memory import parse_scope  # noqa: E402
    saved = []
    requests = ([{"kind": "exception", "source": "matcher", "text": m["quote"], "about": m["ids"]} for m in matched.get("once", [])]
                + [{"kind": "withdrawal", "source": "matcher", "text": m["quote"], "withdraws": m["ids"]} for m in matched.get("withdraws", [])]
                + [{"kind": "rule", "source": "matcher", "text": m["quote"], "scope": parse_scope(m["quote"]), "replaces": m["ids"]}
                   for m in matched.get("replaces", [])])
    for request in requests:
        reply = ask(memory, {"op": "save", **request})
        if "error" in reply:
            raise RuntimeError(f"not saved: {reply['error']}")
        if "saved" in reply:
            saved.append(reply["saved"])
    return saved


def match_first(event: dict, memory: Path, session: str) -> dict:
    """Test C's message hook: the matcher reads the user's message against the rules shown now, and its entries are saved, before
    the message's block is built; the match is kept for the stop. If the matcher fails or does not answer in PROMPT_MATCH_TIMEOUT_S,
    nothing is saved and the stop matches as before (the old order). Returns what to log."""
    message = str(event.get("prompt") or "")
    began = time.time()
    try:
        shown = (ask(memory, {"op": "current"}).get("rules") or []) if message.strip() else []
        matched = dict(NO_MATCH)
        if shown:  # nothing to change before the first rule is kept
            sys.path.insert(0, os.environ.get("CC_STUDY_CODE", "/cc/code"))
            from studies.claude_code.readers import claude_matcher  # noqa: E402  (the small model, on the subscription)
            matched = claude_matcher(message, shown, timeout=PROMPT_MATCH_TIMEOUT_S)
    except Exception as error:  # the old order: the stop asks the matcher
        reason = f"{type(error).__name__}: {error}"[:300]
        _keep_matched(memory, session, {"key": _message_key(message), "fallback": reason})
        return {"match_fallback": reason, "match_s": round(time.time() - began, 2)}
    _keep_matched(memory, session, {"key": _message_key(message), "matched": matched})
    record = {"matched_first": matched, "match_s": round(time.time() - began, 2)}
    try:
        record["match_saved"] = save_matches(memory, matched)
    except Exception as error:  # logged; the block is still built and the stop does not ask again
        record["match_save_error"] = f"{type(error).__name__}: {error}"[:300]
    return record


def copy_turn(event: dict, memory: Path, versions: bool, drop_task_text: bool = False) -> dict:
    """Tests C and D: the copier reads the user's last message and saves each standing instruction as a rule, with the scope read from
    its own words. With ``versions`` (test C) the matcher reads the message against the rules shown now: a one-off exception is
    kept as an exception entry, a withdrawal as a withdrawal entry, a new version as a rule that replaces the old one; a quote of the
    copier's that one of these covers is saved once, as that entry. Since Dec 14 2026 the message hook matches first (match_first):
    when it matched this same message, its match is used and nothing is asked or saved again; otherwise the matcher is asked here,
    as before. Nothing records the turn. With ``drop_task_text`` (tests C and D, Dec 14 2026) a quote found in the benchmark's fixed
    words around the task is not saved, and is logged as dropped."""
    sys.path.insert(0, os.environ.get("CC_STUDY_CODE", "/cc/code"))
    from studies.claude_code.git_memory import parse_scope  # noqa: E402
    from studies.claude_code.readers import claude_matcher, claude_reader  # noqa: E402  (the small model, on the subscription)
    user = last_turn(Path(str(event.get("transcript_path") or "")))["user"]
    record: dict = {"reader_found": 0, "reader_saved": 0, "saved": [], "skipped": []}
    if not user.strip():
        return record
    found = claude_reader(user)
    record["reader_found"] = len(found)
    if drop_task_text:
        from studies.claude_code.readers import drop_task_text as drop  # noqa: E402
        found, record["dropped_task_text"] = drop(found, user)
    matched = dict(NO_MATCH)
    if versions:
        session = str(event.get("session_id") or "")
        early = _load_matched(memory).get(session) or {}
        _keep_matched(memory, session, None)
        if early.get("key") == _message_key(user) and "matched" in early:
            matched, record["matched_at"] = early["matched"], "prompt"
        else:
            if early.get("fallback"):
                record["prompt_fallback"] = early["fallback"]
            shown = ask(memory, {"op": "current"}).get("rules") or []
            if shown:  # nothing to change before the first rule is kept
                matched = claude_matcher(user, shown)
            record["matched_at"] = "stop"
            record["saved"] += save_matches(memory, matched)
        record["matcher"] = matched

    def save(request: dict) -> None:
        reply = ask(memory, {"op": "save", **request})
        if "error" in reply:
            raise RuntimeError(f"not saved: {reply['error']}")
        if "saved" in reply:
            record["saved"].append(reply["saved"])
        else:
            record["skipped"].append(request["text"])
    quotes = [m["quote"] for kind in ("once", "withdraws", "replaces") for m in matched.get(kind, [])]
    for quote in found:
        if any(quote == q or quote in q or q in quote for q in quotes):
            continue
        before = len(record["saved"])
        save({"kind": "rule", "source": "reader", "text": quote, "scope": parse_scope(quote)})
        record["reader_saved"] += len(record["saved"]) > before
    return record


def run(mode: str, event: dict, memory: Path, refresh_folders: bool = False, live: bool = False, reader: bool = False,
        project: Path = Path("/app"), no_rules: bool = False, copier: bool = False, versions: bool = False, scoped: bool = False,
        any_path: bool = False, drop_task_text: bool = False) -> str:
    session = str(event.get("session_id") or "")
    try:
        if mode == "stop":  # never blocks Claude: it prints nothing
            if not event.get("stop_hook_active"):
                _log(memory, {"mode": mode, **(copy_turn(event, memory, versions, drop_task_text) if copier else
                                                record_turn(event, memory, project, reader))})
            return ""
        if copier and mode in ("prompt", "compact"):
            if mode == "compact" and event.get("source", "compact") != "compact":
                return ""
            if mode == "compact":
                _remember(memory, session, set())  # notes and folder rules come again on their next touch
            if scoped:
                _update(memory, session, scoped=[], **({"cwd": PROJECT} if mode == "prompt" else {}))
            first = match_first(event, memory, session) if versions and mode == "prompt" else {}
            aside = set_aside(memory, session) if versions else set()
            text, ids, waiting = copier_text(memory, scoped, leave_out=aside)
            _log(memory, {"mode": mode, "chars": len(text), "rule_ids": ids, **({"scoped_waiting": waiting} if scoped else {}),
                          **first, **({"set_aside": sorted(aside)} if aside else {})})
            return _output("UserPromptSubmit" if mode == "prompt" else "SessionStart", text)
        if mode == "prompt":
            if refresh_folders:
                _forget_folders(memory, session)
            text = rules_text(memory, live, no_rules)
            _log(memory, {"mode": mode, "chars": len(text), **({"no_rules": True} if no_rules else {})})
            return _output("UserPromptSubmit", text)
        if mode == "compact":
            if event.get("source", "compact") != "compact":
                return ""
            _remember(memory, session, set())
            text = rules_text(memory, live, no_rules)
            _log(memory, {"mode": mode, "chars": len(text), **({"no_rules": True} if no_rules else {})})
            return _output("SessionStart", text)
        if any_path:
            state = _entry(memory, session)
            paths, cwd = touched_paths_any(event, state.get("cwd") or PROJECT)
            if cwd != (state.get("cwd") or PROJECT):
                _update(memory, session, cwd=cwd)
        else:
            paths = touched_paths(event)
        if not paths:
            return ""
        delivered = _delivered(memory, session)
        items = [i for i in ask(memory, {"op": "items_for", "paths": paths}).get("items", []) if i["id"] not in delivered]
        rules = []
        if scoped:  # test D: a folder's rules on the first touch in this task (and again after a compaction)
            sent = set(_entry(memory, session).get("scoped") or [])
            rules = [r for r in ask(memory, {"op": "scoped_for", "paths": paths}).get("rules", []) if r["id"] not in sent]
        if not items and not rules:
            return ""
        if items:
            _remember(memory, session, delivered | {i["id"] for i in items}, {i["id"] for i in items if i["kind"] == "folder"})
        text = ""
        if rules:
            _update(memory, session, scoped=sorted(sent | {r["id"] for r in rules}))
            text = SCOPED_HEADER + "\n" + "".join(f"- {r['text']}\n" for r in rules)
        if items:
            text += ("\n" if text else "") + TOUCH_HEADER + "\n" + "".join(f"- {i['text']}\n" for i in items)
        edited = _edits(event)
        _log(memory, {"mode": mode, "tool": event.get("tool_name"), "paths": paths[:5], "items": len(items),
                      "folder_items": sum(i["kind"] == "folder" for i in items), "chars": len(text),
                      **({"rule_ids": [r["id"] for r in rules], "timing": {str(r["id"]): (
                          "after_first_edit" if edited and any(_covers(r["scope"], p) for p in paths) else "before_first_edit")
                          for r in rules}} if scoped else {}),
                      **({"event_cwd": event.get("cwd")} if any_path and event.get("cwd") else {})})
        return _output("PostToolUse", text)
    except Exception as error:  # the memory being down must never stop Claude: log it and give nothing
        _log(memory, {"mode": mode, "error": f"{type(error).__name__}: {error}"[:300]})
        return ""


def _covers(scope: str, path: str) -> bool:
    if scope == "*.py":
        return path.endswith(".py")
    return any(path == s or path.startswith(s + "/") for s in scope.split("|"))


def main(argv=None, stdin=None, stdout=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("prompt", "post", "compact", "stop"))
    parser.add_argument("--memory", type=Path, default=Path("/cc/memory"))
    parser.add_argument("--refresh-folders", action="store_true", help="a folder's instruction again with every task that touches it")
    parser.add_argument("--live", action="store_true", help="the fair test: deliver what was saved, and say how to save")
    parser.add_argument("--reader", action="store_true", help="stop mode: the small reader saves standing rules Claude did not")
    parser.add_argument("--no-rules", action="store_true", help="prompt and compact modes: the pointer line only, never the rules")
    parser.add_argument("--copier", action="store_true", help="tests C and D: the copier is the only writer; its own header")
    parser.add_argument("--versions", action="store_true",
                        help="test C: the matcher versions changed rules (stop), and reads each message before its block (prompt)")
    parser.add_argument("--scoped", action="store_true", help="test D: a folder's rules on its first touch in each task")
    parser.add_argument("--any-path", action="store_true", help="tests C and D: any project's paths, relative ones after a cd")
    parser.add_argument("--drop-task-text", action="store_true", help="tests C and D, stop mode: never save the benchmark's own words")
    args = parser.parse_args(argv)
    raw = (stdin or sys.stdin).read()
    try:
        event = json.loads(raw) if raw.strip() else {}
    except ValueError:
        event = {}
    output = run(args.mode, event, args.memory, args.refresh_folders, args.live, args.reader, no_rules=args.no_rules,
                 copier=args.copier, versions=args.versions, scoped=args.scoped, any_path=args.any_path,
                 drop_task_text=args.drop_task_text)
    if output:
        (stdout or sys.stdout).write(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
