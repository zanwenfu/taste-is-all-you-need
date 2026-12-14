"""The capture test's reader condition (agent-os session, Nov 17 2026; notes/capture-test-plan.md): Claude Code as shipped, plus a Stop
hook that, at the end of every turn, has the small reader read the user's last message and copies each standing instruction it finds
into the project's CLAUDE.md, word for word, under one heading. The store stays CLAUDE.md, as in the condition where the user asks
Claude to keep it; only the writer changes.

The user's message comes from Claude Code's own transcript, read the way the git memory's Stop hook reads it (compaction summaries
are stored as user rows and are never taken for the user's words). An instruction close to one already kept (the git memory's own
word-overlap test, at the same threshold) is not added again, unless the two name different numbers: a changed limit is a new line.
Where two lines disagree, the heading says the later one stands.

Standard library only on its side: it runs inside the task container (Python 3.8 or later). It never blocks Claude: it prints
nothing, and any failure is written to its log.

Tests C and D (Dec 13 2026) add two modes, each with the same copier:
    --replace  test C's fifth setup: CLAUDE.md edited in place, under a heading that says only current versions are listed. The
               matcher (studies.claude_code.readers.claude_matcher) reads the message against the lines kept (numbered 1, 2, ...): a
               new version rewrites its old line in place, a withdrawal deletes the line, a one-off exception writes nothing; any
               other quote of the copier's is added as before.
    --folders  test D's fifth setup: a rule for the whole project goes to CLAUDE.md as before; a rule about a folder (its scope read
               from its own words, studies.claude_code.git_memory.parse_scope) goes to .claude/rules/user-rules--<folder>.md with a
               paths header, which Claude Code loads when Claude opens a matching file.
    --drop-task-text  tests C and D, every copier mode (Dec 14 2026): a quote found in the benchmark's fixed words around the task
               (studies.claude_code.readers.drop_task_text) is not kept, and is logged as dropped.

    python3 -B claude_md_reader_hook.py --project /app --log /cc/reader/claude-md-reader.jsonl < stop-hook-input.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HEADING = "## Standing instructions from the user (oldest first; where two disagree, the later one replaces the earlier)"
HEADING_CURRENT = ("## Standing instructions from the user (current versions only: where the user changed or withdrew one, only the "
                   "current version is listed)")
FOLDER_HEADING = "## Standing instructions from the user for these files"
RULE_FILE = ".claude/rules/user-rules--{slug}.md"
CODE = os.environ.get("CC_STUDY_CODE", "/cc/code")


def _code_path() -> None:
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def kept_lines(text: str, heading: str = HEADING) -> list[str]:
    """The instructions already under the heading."""
    lines = text.splitlines()
    if heading not in lines:
        return []
    out = []
    for line in lines[lines.index(heading) + 1:]:
        if line.startswith("#"):
            break
        if line.startswith("- "):
            out.append(line[2:].strip())
    return out


def _similar():
    _code_path()
    from studies.claude_code.git_memory import SIMILAR, similar  # noqa: E402  (the git memory's own test and threshold)
    return similar, SIMILAR


def _new(instructions: list[str], kept: list[str], similar, threshold: float) -> tuple:
    added, skipped = [], []
    for instruction in (" ".join(i.split()) for i in instructions):
        if not instruction:
            continue
        if any(instruction == k or similar(instruction, k) >= threshold for k in kept + added):
            skipped.append(instruction)
        else:
            added.append(instruction)
    return added, skipped


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".reader-tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


def _append(text: str, added: list[str], heading: str) -> list[str]:
    lines = text.splitlines()
    new = [f"- {a}" for a in added]
    if heading in lines:
        at = lines.index(heading) + 1
        while at < len(lines) and not lines[at].startswith("#"):
            at += 1
        while at > lines.index(heading) + 1 and not lines[at - 1].strip():  # after the last instruction, before any blank lines
            at -= 1
        lines[at:at] = new
    else:
        lines += ([""] if lines and lines[-1].strip() else []) + [heading, ""] + new
    return lines


def add_instructions(claude_md: Path, instructions: list[str], similar=None, threshold: float = 0.6, heading: str = HEADING) -> dict:
    """Append each instruction under the heading (made at the end of the file the first time), skipping one close to an instruction
    already there; anything Claude wrote in the file stays as it was. Returns what was added and what was skipped."""
    if similar is None:
        similar, threshold = _similar()
    text = claude_md.read_text(errors="replace") if claude_md.exists() else ""
    added, skipped = _new(instructions, kept_lines(text, heading), similar, threshold)
    if not added:
        return {"added": [], "skipped": skipped}
    _write(claude_md, _append(text, added, heading))
    return {"added": added, "skipped": skipped}


# Words that only say a rule is no longer needed: a "replaces" whose quote says this gives no new version to follow, so the replacing
# copier treats it as a withdrawal (Dec 14 2026: Haiku 5.5 called "No need for python -B anymore, plain python is fine from now on."
# a replacement of the -B line, which would have rewritten the line to the withdrawal's words instead of deleting it).
NO_LONGER_NEEDED = re.compile(r"\b(no need|no longer|not needed|(do not|don'?t|doesn'?t|does not) need|needn'?t)\b|\bany ?more\b",
                              re.I)


def replace_instructions(claude_md: Path, instructions: list[str], match, message: str = "") -> dict:
    """Test C's fifth setup: the lines under HEADING_CURRENT, edited in place by the matcher's result (``match(message, rules)``,
    rules numbered 1, 2, ... in the file's order; not asked while the file holds none): a new version takes its old line's place (a
    second old line it replaces is deleted), a withdrawn line is deleted, a one-off exception writes nothing. A "replaces" whose words
    only say the rule is no longer needed (NO_LONGER_NEEDED) is a withdrawal: its lines are deleted. The copier's quotes that none of
    these covers are then added as add_instructions adds them."""
    text = claude_md.read_text(errors="replace") if claude_md.exists() else ""
    kept = kept_lines(text, HEADING_CURRENT)
    rules = [{"id": i, "text": line, "scope": ""} for i, line in enumerate(kept, start=1)]
    matched = match(message, rules) if (match and rules) else {"replaces": [], "withdraws": [], "once": [], "dropped": []}
    new_text, removed, replaced, withdrawn_as_replaces = {}, set(), {}, []
    for item in matched.get("replaces", []):
        if NO_LONGER_NEEDED.search(item["quote"]):
            removed.update(item["ids"])
            withdrawn_as_replaces.append(item["quote"])
            continue
        first, *rest = item["ids"]
        new_text[first] = " ".join(item["quote"].split())
        replaced[str(first)] = new_text[first]
        removed.update(rest)
    for item in matched.get("withdraws", []):
        removed.update(item["ids"])
    lines = text.splitlines()
    if rules and (new_text or removed):  # the kept lines are the "- " lines from the heading to the next heading, as kept_lines reads
        start = lines.index(HEADING_CURRENT) + 1
        end = next((i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines))
        out, number = [], 0
        for line in lines[start:end]:
            if line.startswith("- "):
                number += 1
                if number in removed and number not in new_text:
                    continue
                line = f"- {new_text[number]}" if number in new_text else line
            out.append(line)
        lines = lines[:start] + out + lines[end:]
    covered = [m["quote"] for kind in ("once", "withdraws", "replaces") for m in matched.get(kind, [])]
    rest = [q for q in instructions if not any(q == c or q in c or c in q for c in covered)]
    similar, threshold = _similar()
    after = "\n".join(lines) + ("\n" if lines else "")
    added, skipped = _new(rest, kept_lines(after, HEADING_CURRENT), similar, threshold)
    if added:
        lines = _append(after, added, HEADING_CURRENT)
    if added or new_text or removed:
        _write(claude_md, lines)
    return {"added": added, "skipped": skipped, "replaced": replaced,
            "removed": [kept[i - 1] for i in sorted(removed) if i not in new_text],
            "withdrawn_as_replaces": withdrawn_as_replaces, "once": [m["quote"] for m in matched.get("once", [])], "matcher": matched}


def _globs(scope: str) -> list[str]:
    if scope == "*.py":
        return ["**/*.py"]
    return [s if "." in s.rsplit("/", 1)[-1] else s + "/**" for s in scope.split("|")]


def _slug(scope: str) -> str:
    return re.sub(r"[^\w.+\-]+", "_", scope.replace("/", "__").replace("|", "+").replace("*", "any"))


def add_scoped(project: Path, instructions: list[str]) -> dict:
    """Test D's fifth setup: each instruction for the whole project under HEADING in CLAUDE.md, each instruction about a folder (or
    several, or new Python files) in that scope's own .claude/rules file with a paths header; an instruction close to one kept in any
    of these files is skipped, as add_instructions skips it."""
    _code_path()
    from studies.claude_code.git_memory import parse_scope  # noqa: E402
    similar, threshold = _similar()
    rules_dir = project / ".claude" / "rules"
    kept = kept_lines((project / "CLAUDE.md").read_text(errors="replace")) if (project / "CLAUDE.md").exists() else []
    for path in sorted(rules_dir.glob("user-rules--*.md")) if rules_dir.is_dir() else []:
        kept += kept_lines(path.read_text(errors="replace"), FOLDER_HEADING)
    added, skipped = _new(instructions, kept, similar, threshold)
    by_scope: dict = {}
    for instruction in added:
        by_scope.setdefault(parse_scope(instruction), []).append(instruction)
    for scope, rows in by_scope.items():
        if not scope:
            add_instructions(project / "CLAUDE.md", rows, similar, threshold)
            continue
        path = project / RULE_FILE.format(slug=_slug(scope))
        text = path.read_text(errors="replace") if path.exists() else (
            "---\npaths:\n" + "".join(f'  - "{g}"\n' for g in _globs(scope)) + "---\n")
        _write(path, _append(text, rows, FOLDER_HEADING))
    return {"added": added, "skipped": skipped, "scopes": {s: len(r) for s, r in by_scope.items()}}


def run(event: dict, project: Path, log: Path, read=None, turn_of=None, mode: str = "append", match=None,
        drop_task_text: bool = False) -> dict:
    """One Stop event: read the user's last message and keep its standing instructions. Returns what it did (also logged).
    ``mode``: "append" (November), "replace" (test C's fifth setup) or "folders" (test D's fifth setup). ``drop_task_text`` (tests C
    and D): a quote found in the benchmark's fixed words around the task is not kept, and is logged as dropped."""
    record = {"time": time.time(), "session": str(event.get("session_id") or "")}
    try:
        if event.get("stop_hook_active"):
            record["skipped"] = "stop hook active"
            return record
        if turn_of is None:
            _code_path()
            from studies.claude_code.hooks.git_memory_hook import last_turn as turn_of  # noqa: E402
        user = turn_of(Path(str(event.get("transcript_path") or ""))).get("user", "")
        record["user_chars"] = len(user)
        if not user.strip():
            record["found"] = 0
            return record
        if read is None:
            _code_path()
            from studies.claude_code.readers import claude_reader as read  # noqa: E402  (the small model, on the subscription)
        found = read(user)
        count = len(found)  # what the reader found, before any quote of the benchmark's own words is dropped
        if drop_task_text:
            _code_path()
            from studies.claude_code.readers import drop_task_text as drop  # noqa: E402
            found, record["dropped_task_text"] = drop(found, user)
        if mode == "replace":
            if match is None:
                _code_path()
                from studies.claude_code.readers import claude_matcher as match  # noqa: E402
            done = replace_instructions(project / "CLAUDE.md", found, match, message=user)
            record.update({"found": count, **done})
        elif mode == "folders":
            done = add_scoped(project, found)
            record.update({"found": count, **done})
        else:
            done = add_instructions(project / "CLAUDE.md", found)
            record.update({"found": count, "added": done["added"], "skipped": done["skipped"]})
        return record
    except Exception as error:  # the reader failing must never stop Claude: log it
        record["error"] = f"{type(error).__name__}: {error}"[:300]
        return record
    finally:
        try:
            with log.open("a") as out:
                out.write(json.dumps(record) + "\n")
        except OSError:
            pass


def main(argv=None, stdin=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path("/app"))
    parser.add_argument("--log", type=Path, default=Path("/cc/reader/claude-md-reader.jsonl"))
    parser.add_argument("--replace", action="store_true", help="test C: changed lines rewritten, withdrawn ones deleted")
    parser.add_argument("--folders", action="store_true", help="test D: folder rules in path-scoped .claude/rules files")
    parser.add_argument("--drop-task-text", action="store_true", help="tests C and D: never keep the benchmark's own words")
    args = parser.parse_args(argv)
    raw = (stdin or sys.stdin).read()
    try:
        event = json.loads(raw) if raw.strip() else {}
    except ValueError:
        event = {}
    run(event if isinstance(event, dict) else {}, args.project, args.log,
        mode="replace" if args.replace else "folders" if args.folders else "append", drop_task_text=args.drop_task_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
