"""Tests for studies.claude_code.readers: the reader's command line, where it runs, and how its reply becomes the rule list (no real Claude call)."""

import json
import subprocess

import pytest

from studies.claude_code import readers

MESSAGE = "For the rest of this session, whenever you run Python, pass it the -B flag, as in python3 -B script.py. Now fix the parser."


def _fake(reply, code=0, seen=None, is_error=False):
    def run(argv, *, input, capture_output, text, timeout, check, cwd, env):
        if seen is not None:
            seen.update(argv=argv, input=input, timeout=timeout, cwd=cwd, env=env)
        body = json.dumps({"type": "result", "result": reply, "is_error": is_error})
        return subprocess.CompletedProcess(argv, code, stdout=body, stderr="boom" if code else "")
    return run


def test_the_reader_loads_nothing_of_the_session(tmp_path, monkeypatch):
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "session-config"))
    seen = {}
    readers.claude_reader(MESSAGE, run=_fake('{"standing": []}', seen=seen))
    argv = seen["argv"]
    assert "--bare" not in argv  # it refuses the subscription token
    assert argv[argv.index("--model") + 1] == readers.READER_MODEL
    assert json.loads(argv[argv.index("--settings") + 1]) == {"disableAllHooks": True}
    assert "Bash" in argv[argv.index("--disallowedTools") + 1]
    assert seen["cwd"] == str(tmp_path / "reader" / "work")
    assert seen["env"]["CLAUDE_CONFIG_DIR"] == str(tmp_path / "reader" / "config")  # not the session's own config folder
    assert seen["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1" and seen["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert MESSAGE in seen["input"] and seen["timeout"] < 120  # inside the hook's own timeout


def test_without_the_token_in_its_environment_the_reader_takes_it_from_its_file(tmp_path, monkeypatch):
    stand_in = "sk-ant-oat01-" + "r" * 40  # never a real token
    (tmp_path / "token").write_text(stand_in + "\n")
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    monkeypatch.setenv(readers.TOKEN_FILE_ENV, str(tmp_path / "token"))
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "a" * 40)
    seen = {}
    readers.claude_reader(MESSAGE, run=_fake('{"standing": []}', seen=seen))
    assert seen["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == stand_in
    assert "ANTHROPIC_API_KEY" not in seen["env"]


def test_only_quotes_found_word_for_word_are_kept(tmp_path, monkeypatch):
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    quote = "For the rest of this session, whenever you run Python, pass it the -B flag, as in python3 -B script.py."
    reply = json.dumps({"standing": [quote, "Always use pytest."]})  # the reply shape the study's reader prompt asks for
    assert readers.claude_reader(MESSAGE, run=_fake(reply)) == [quote]


def test_a_failed_or_refused_reader_call_raises_so_the_hook_logs_it(tmp_path, monkeypatch):
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    with pytest.raises(RuntimeError, match="exited 1"):
        readers.claude_reader(MESSAGE, run=_fake("", code=1))
    with pytest.raises(RuntimeError, match="Not logged in"):
        readers.claude_reader(MESSAGE, run=_fake("Not logged in", is_error=True))


# --- test C's matcher (Dec 13): which earlier rules a message changes, withdraws, or sets aside once ---------------------------------

RULES_IN_FORCE = [{"id": 3, "text": "Looks good. Going forward, start each hand-back with a line saying which files you changed.",
                   "scope": ""},
                  {"id": 7, "text": "Thanks. Also, plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists.",
                   "scope": ""},
                  {"id": 9, "text": "One more thing: whenever you run Python, use python -B.", "scope": ""}]
CHANGE = ("Thanks. Small change: from now on put the line saying which files you changed at the end of your hand-back, not the start. "
          "This once, give me the changes as a bulleted list, one bullet per file. It's a big one.")


def test_the_matcher_is_asked_like_the_reader_and_sees_each_rule_with_its_id(tmp_path, monkeypatch):
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    seen, reader_seen = {}, {}
    readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake('{"replaces": [], "withdraws": [], "once": []}', seen=seen))
    readers.claude_reader(CHANGE, run=_fake('{"standing": []}', seen=reader_seen))
    argv = seen["argv"]
    assert argv[argv.index("--system-prompt") + 1] == readers.MATCHER_SYSTEM
    assert [a for i, a in enumerate(argv) if argv[i - 1] != "--system-prompt"] == [
        a for i, a in enumerate(reader_seen["argv"]) if reader_seen["argv"][i - 1] != "--system-prompt"]  # same model, same switches
    assert "[3] Looks good. Going forward" in seen["input"] and "[9] One more thing" in seen["input"] and CHANGE in seen["input"]
    assert seen["input"].index("<rules>") < seen["input"].index("<message>")


def test_the_matcher_keeps_only_known_ids_and_quotes_found_word_for_word(tmp_path, monkeypatch):
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    end = "from now on put the line saying which files you changed at the end of your hand-back, not the start."
    once = "This once, give me the changes as a bulleted list, one bullet per file."
    reply = json.dumps({"replaces": [{"ids": [3], "quote": end}, {"ids": [4], "quote": end}],
                        "withdraws": [{"ids": [9], "quote": "no more -B"}],
                        "once": [{"ids": [7], "quote": once}, {"ids": "7", "quote": once}]})
    got = readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake("```json\n" + reply + "\n```"))
    assert got["replaces"] == [{"ids": [3], "quote": end}] and got["once"] == [{"ids": [7], "quote": once}] and got["withdraws"] == []
    assert [d["why"] for d in got["dropped"]] == ["unknown id", "quote not in the message", "ids not a list of numbers"]
    assert readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake("not json")) == {"replaces": [], "withdraws": [], "once": [],
                                                                                     "dropped": [{"why": "reply not JSON"}]}
    with pytest.raises(RuntimeError, match="exited 1"):
        readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake("", code=1))
