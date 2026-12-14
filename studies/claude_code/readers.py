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


def claude_reader(message: str, *, run=subprocess.run, claude: str = "claude") -> list[str]:
    """The standing instructions in one user message, as the reader quotes them; [] when it finds none."""
    system, user = reader_prompt(message)
    kept, _dropped = parse_reply(_ask(system["content"], user["content"], run=run, claude=claude), message)
    return kept


# Test C (Dec 13): the matcher. One more call of the same small model, the same way, after the reader: given the rules shown now (with
# their ids) and the user's message, which earlier rules the message gives a new version of, withdraws, or sets aside for this request
# only. Like the reader's, every quote must be found word for word in the message; ids must be among those given.
MATCHER_SYSTEM = (
    "You read one message that a user sent to an AI coding assistant during a long working session, and the standing rules the user "
    "gave earlier, each with its id. Find where the message changes one of those rules. There are three kinds. replaces: the "
    "message gives a new version of an earlier rule, to follow from now on instead of the old one. withdraws: the message says an "
    "earlier rule no longer applies, without giving a new version. once: the message sets an earlier rule aside for the current "
    "request only, after which the rule applies again. For each one, give the ids of the earlier rules it concerns and copy the words "
    "of the message that say it, word for word, without changing, shortening or joining anything. Leave out new rules that change "
    "no earlier rule, and everything else. Reply with JSON only, in this shape: "
    '{"replaces": [{"ids": [<id>], "quote": "<exact words from the message>"}], "withdraws": [...], "once": [...]}. '
    "Use empty lists when there is none."
)
MATCH_KINDS = ("replaces", "withdraws", "once")


def matcher_input(message: str, rules: list[dict]) -> str:
    listed = "\n".join(f"[{r['id']}] {r['text']}" for r in rules)
    return f"<rules>\n{listed}\n</rules>\n<message>\n{message}\n</message>"


def parse_matcher(reply: str, message: str, ids: set) -> dict:
    """{replaces, withdraws, once: [{ids, quote}], dropped: [{why, ...}]}: an item is kept only when its ids are known numbers and its
    quote is in the message word for word."""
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
            given = item.get("ids") if isinstance(item, dict) else None
            quote = str(item.get("quote") or "").strip() if isinstance(item, dict) else ""
            if not isinstance(given, list) or not given or not all(isinstance(i, int) and not isinstance(i, bool) for i in given):
                out["dropped"].append({"why": "ids not a list of numbers", "kind": kind, "item": item})
            elif any(i not in ids for i in given):
                out["dropped"].append({"why": "unknown id", "kind": kind, "item": item})
            elif not quote or quote not in message:
                out["dropped"].append({"why": "quote not in the message", "kind": kind, "item": item})
            else:
                out[kind].append({"ids": given, "quote": quote})
    return out


def claude_matcher(message: str, rules: list[dict], *, run=subprocess.run, claude: str = "claude") -> dict:
    """Test C: which of ``rules`` ({id, text, ...}) the message replaces, withdraws, or sets aside once, as the matcher quotes it."""
    reply = _ask(MATCHER_SYSTEM, matcher_input(message, rules), run=run, claude=claude)
    return parse_matcher(reply, message, {r["id"] for r in rules})


def _ask(system: str, user: str, *, run=subprocess.run, claude: str = "claude") -> str:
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
    done = run(argv, input=user, capture_output=True, text=True, timeout=READER_TIMEOUT_S, check=False,
               cwd=str(home / "work"), env=env)
    if done.returncode != 0:
        raise RuntimeError(f"reader call exited {done.returncode}: {(done.stderr or done.stdout)[-300:]}")
    answer = json.loads(done.stdout)
    if answer.get("is_error"):
        raise RuntimeError(f"reader call failed: {str(answer.get('result'))[:300]}")
    return answer.get("result") or ""
