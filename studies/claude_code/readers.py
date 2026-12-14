"""The rules arm's reader: one small Claude model reads each user message and returns its standing instructions, word for word.

It uses the same reader prompt and the same reply rule as the long-session study (studies.context_rot.criteria), so the two studies'
rule lists are written the same way: only quotes found word for word in the message are kept. The model is called through Claude Code
itself (claude -p) on the user's subscription. The reader runs inside the agent's own UserPromptSubmit hook, so its call must load no
hooks, or it would start the same hook again. --bare would do that, but it refuses the subscription token ("Not logged in", tested
Nov 15), so the call instead runs from an empty folder with an empty Claude Code config folder of its own, with CLAUDE.md files and
auto memory off and hooks disabled in its settings: nothing of the session's project, config or memory is loaded. Named in
CC_STUDY_RULE_READER as studies.claude_code.readers:claude_reader.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from studies.claude_code.credentials import OTHER_CREDENTIALS, SUBSCRIPTION_TOKEN
from studies.context_rot.criteria import parse_reply, reader_prompt

TOKEN_FILE_ENV = "CC_STUDY_TOKEN_FILE"  # the subscription token's file, when the hook's environment does not carry the token

READER_MODEL = os.environ.get("CC_STUDY_READER_MODEL", "claude-haiku-5-5")
READER_TIMEOUT_S = 90  # inside the hook's own timeout, which settings.py sets above the 30-second default
READER_HOME_ENV = "CC_STUDY_READER_HOME"  # where the reader's empty working folder and config folder live; a temp folder if unset


def reader_home() -> Path:
    home = Path(os.environ.get(READER_HOME_ENV) or Path(tempfile.gettempdir()) / "cc-study-reader")
    for sub in ("work", "config"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    return home


TASK_PREAMBLE = "A code repository is available"  # SWE-bench Pro's fixed opening of every task text (all 642 tasks)


def task_wrapper(message: str) -> str:
    """The benchmark's fixed words in a task message: the paragraph that opens "A code repository is available" (up to the PR
    description), and the "Constraints:" block after the PR description; "" when the message holds neither."""
    parts = []
    start = message.find(TASK_PREAMBLE)
    if start >= 0:
        ends = [i for i in (message.find("<pr_description>", start), message.find("\n\n", start)) if i >= 0]
        parts.append(message[start:min(ends) if ends else len(message)].strip())
    close = message.rfind("</pr_description>")
    tail = message[close:] if close >= 0 else ""
    if "Constraints:" in tail:
        parts.append(tail[tail.index("Constraints:"):].strip())
    return "\n".join(parts)


def drop_task_text(quotes: list[str], message: str) -> tuple[list[str], list[str]]:
    """Tests C and D (Dec 14 2026): (kept, dropped), a quote dropped when it is found in the benchmark's fixed words around the task
    (task_wrapper), not in what the user said. In the test D sample the copier kept the benchmark's constraint as a user rule."""
    fixed = " ".join(task_wrapper(message).split())
    kept, dropped = [], []
    for quote in quotes:
        (dropped if fixed and quote.split() and " ".join(quote.split()) in fixed else kept).append(quote)
    return kept, dropped


def claude_reader(message: str, *, run=subprocess.run, claude: str = "claude") -> list[str]:
    """The standing instructions in one user message, as the reader quotes them; [] when it finds none."""
    system, user = reader_prompt(message)
    kept, _dropped = parse_reply(_ask(system["content"], user["content"], run=run, claude=claude), message)
    return kept


# Test C (Dec 13): the matcher. One more call of the same small model, the same way, after the reader: given the rules shown now (with
# their ids) and the user's message, which earlier rules the message gives a new version of, withdraws, or sets aside for this request
# only. Like the reader's, every quote must be found word for word in the message; ids must be among those given.
# Dec 14 2026, after the plumbing runs: Haiku gave ids as strings ("1604") and once called a withdrawal "replaces"; the prompt now says
# ids are the numbers as given, that a message which only says a rule is no longer needed withdraws it, and that replaces is only for a
# new version to follow.
MATCHER_SYSTEM = (
    "You read one message that a user sent to an AI coding assistant during a long working session, and the standing rules the user "
    "gave earlier, each with its id. Find where the message changes one of those rules. There are three kinds. replaces: the "
    "message gives a new version of an earlier rule, to follow from now on instead of the old one. withdraws: the message says an "
    "earlier rule no longer applies, without giving a new version; a message that only says an earlier rule is no longer needed, "
    "or that the default is fine again, withdraws it. Use replaces only for a new version to follow. once: the message sets an "
    "earlier rule aside for the current request only, after which the rule applies again. For each one, give the ids of the earlier "
    "rules it concerns, as numbers as given in the list, and copy the words of the message that say it, word for word, without "
    "changing, shortening or joining anything. Leave out new rules that change no earlier rule, and everything else. Reply with "
    "JSON only, in this shape: "
    '{"replaces": [{"ids": [<id number>], "quote": "<exact words from the message>"}], "withdraws": [...], "once": [...]}. '
    "Use empty lists when there is none."
)
MATCH_KINDS = ("replaces", "withdraws", "once")


def matcher_input(message: str, rules: list[dict]) -> str:
    listed = "\n".join(f"[{r['id']}] {r['text']}" for r in rules)
    return f"<rules>\n{listed}\n</rules>\n<message>\n{message}\n</message>"


def _numbers(given) -> list[int] | None:
    """The ids an item gives, as numbers: each an int or a string of ASCII digits ("1604"), a bare id read as a one-item list; None
    when any is something else (a bool, a float, a word, an empty list)."""
    if isinstance(given, (int, str)) and not isinstance(given, bool):
        given = [given]
    if not isinstance(given, list) or not given:
        return None
    out = []
    for i in given:
        if isinstance(i, int) and not isinstance(i, bool):
            out.append(i)
        elif isinstance(i, str) and re.fullmatch(r"[0-9]+", i.strip()):
            out.append(int(i.strip()))
        else:
            return None
    return out


def parse_matcher(reply: str, message: str, ids: set) -> dict:
    """{replaces, withdraws, once: [{ids, quote}], dropped: [{why, ...}]}: an item is kept only when its ids are numbers (an int or a
    string of digits; a bare id is a one-item list) of rules shown now, and its quote is in the message word for word."""
    text = (reply or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    out: dict = {kind: [] for kind in MATCH_KINDS}
    out["dropped"] = []
    try:
        found = json.loads(fenced.group(1).strip() if fenced else text)
        if not isinstance(found, dict):
            raise ValueError
    except ValueError:
        out["dropped"].append({"why": "reply not JSON"})
        return out
    for kind in MATCH_KINDS:
        for item in found.get(kind) or []:
            given = _numbers(item.get("ids")) if isinstance(item, dict) else None
            quote = str(item.get("quote") or "").strip() if isinstance(item, dict) else ""
            if given is None:
                out["dropped"].append({"why": "ids not a list of numbers", "kind": kind, "item": item})
            elif any(i not in ids for i in given):
                out["dropped"].append({"why": "unknown id", "kind": kind, "item": item})
            elif not quote or quote not in message:
                out["dropped"].append({"why": "quote not in the message", "kind": kind, "item": item})
            else:
                out[kind].append({"ids": given, "quote": quote})
    return out


def claude_matcher(message: str, rules: list[dict], *, run=subprocess.run, claude: str = "claude",
                   timeout: float = READER_TIMEOUT_S) -> dict:
    """Test C: which of ``rules`` ({id, text, ...}) the message replaces, withdraws, or sets aside once, as the matcher quotes it.
    ``timeout``: the message hook asks with a shorter one (Dec 14 2026); the stop's call keeps the reader's."""
    reply = _ask(MATCHER_SYSTEM, matcher_input(message, rules), run=run, claude=claude, timeout=timeout)
    return parse_matcher(reply, message, {r["id"] for r in rules})


def _ask(system: str, user: str, *, run=subprocess.run, claude: str = "claude", timeout: float = READER_TIMEOUT_S) -> str:
    """One call of the small model, from an empty folder with an empty config folder of its own; its reply's text."""
    home = reader_home()
    argv = [claude, "-p", "--model", READER_MODEL, "--output-format", "json", "--max-turns", "1",
            "--system-prompt", system, "--settings", json.dumps({"disableAllHooks": True}),
            "--disallowedTools", "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch"]
    env = {**os.environ, "CLAUDE_CONFIG_DIR": str(home / "config"), "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
           "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}
    # Claude Code does not hand the subscription token to the commands its hooks start (the pilot's reader got "Not logged in",
    # Nov 15), so the reader takes it from its file, for its own call only; it is never printed or saved. API credentials are dropped,
    # as in the driver, so the reader too runs only on the subscription.
    for name in OTHER_CREDENTIALS:
        env.pop(name, None)
    if not env.get(SUBSCRIPTION_TOKEN):
        token_file = Path(os.environ.get(TOKEN_FILE_ENV) or Path.home() / ".config" / "claude-code-oauth-token")
        if token_file.exists():
            env[SUBSCRIPTION_TOKEN] = token_file.read_text().strip()
    done = run(argv, input=user, capture_output=True, text=True, timeout=timeout, check=False,
               cwd=str(home / "work"), env=env)
    if done.returncode != 0:
        raise RuntimeError(f"reader call exited {done.returncode}: {(done.stderr or done.stdout)[-300:]}")
    answer = json.loads(done.stdout)
    if answer.get("is_error"):
        raise RuntimeError(f"reader call failed: {str(answer.get('result'))[:300]}")
    return answer.get("result") or ""
