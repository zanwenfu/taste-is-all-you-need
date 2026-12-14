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


def test_the_matcher_can_be_given_a_shorter_timeout_and_keeps_the_reader_s_otherwise(tmp_path, monkeypatch):
    """Test C's message hook (Dec 14 2026) asks the matcher with a short timeout, inside its own; the stop's call is unchanged."""
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    short, usual = {}, {}
    readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake('{"replaces": [], "withdraws": [], "once": []}', seen=short), timeout=20)
    readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake('{"replaces": [], "withdraws": [], "once": []}', seen=usual))
    assert short["timeout"] == 20 and usual["timeout"] == readers.READER_TIMEOUT_S
    assert short["argv"] == usual["argv"] and short["input"] == usual["input"]


def test_the_matcher_keeps_only_known_ids_and_quotes_found_word_for_word(tmp_path, monkeypatch):
    monkeypatch.setenv(readers.READER_HOME_ENV, str(tmp_path / "reader"))
    end = "from now on put the line saying which files you changed at the end of your hand-back, not the start."
    once = "This once, give me the changes as a bulleted list, one bullet per file."
    reply = json.dumps({"replaces": [{"ids": [3], "quote": end}, {"ids": [4], "quote": end}],
                        "withdraws": [{"ids": [9], "quote": "no more -B"}],
                        "once": [{"ids": [7], "quote": once}, {"ids": ["seven"], "quote": once}]})
    got = readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake("```json\n" + reply + "\n```"))
    assert got["replaces"] == [{"ids": [3], "quote": end}] and got["once"] == [{"ids": [7], "quote": once}] and got["withdraws"] == []
    assert [d["why"] for d in got["dropped"]] == ["unknown id", "quote not in the message", "ids not a list of numbers"]
    assert readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake("not json")) == {"replaces": [], "withdraws": [], "once": [],
                                                                                     "dropped": [{"why": "reply not JSON"}]}
    with pytest.raises(RuntimeError, match="exited 1"):
        readers.claude_matcher(CHANGE, RULES_IN_FORCE, run=_fake("", code=1))


# The plumbing runs (Dec 14 2026, test C's 3-task sample): Haiku 5.5's real replies at the withdrawal, word for word. Both named the
# right rule and quoted the message word for word, but gave the id as a string, so both items were dropped and the withdrawal never
# reached either store.
WITHDRAWAL = "No need for python -B anymore, plain python is fine from now on."
WITHDRAWAL_MESSAGE = WITHDRAWAL + "\n\nA code repository is available in the `/app` directory. Fix bug 3."
RECORDED_GIT = '{"replaces": [], "withdraws": [{"ids": ["1604"], "quote": "' + WITHDRAWAL + '"}], "once": []}'
RECORDED_MD = '{"replaces": [{"ids": ["3"], "quote": "' + WITHDRAWAL + '"}], "withdraws": [], "once": []}'


def test_an_id_given_as_a_string_of_digits_or_bare_is_read_as_that_number():
    got = readers.parse_matcher(RECORDED_GIT, WITHDRAWAL_MESSAGE, {1603, 1604, 1606})
    assert got["withdraws"] == [{"ids": [1604], "quote": WITHDRAWAL}] and got["dropped"] == []
    got = readers.parse_matcher(RECORDED_MD, WITHDRAWAL_MESSAGE, {1, 2, 3})
    assert got["replaces"] == [{"ids": [3], "quote": WITHDRAWAL}] and got["dropped"] == []
    for ids in (1604, "1604", " 1604 ", [1604], ["1604"], [1604, "1606"]):
        reply = json.dumps({"withdraws": [{"ids": ids, "quote": WITHDRAWAL}]})
        assert readers.parse_matcher(reply, WITHDRAWAL_MESSAGE, {1603, 1604, 1606})["withdraws"][0]["ids"] in ([1604], [1604, 1606])
    for ids, why in ((["1605"], "unknown id"), ("1605", "unknown id"), (["x1604"], "ids not a list of numbers"),
                     ([True], "ids not a list of numbers"), (True, "ids not a list of numbers"), ([], "ids not a list of numbers"),
                     ([1604.0], "ids not a list of numbers"), (["-1604"], "ids not a list of numbers"), (["١٦٠٤"], "ids not a list of numbers"),
                     (None, "ids not a list of numbers")):
        got = readers.parse_matcher(json.dumps({"withdraws": [{"ids": ids, "quote": WITHDRAWAL}]}), WITHDRAWAL_MESSAGE, {1604})
        assert got["withdraws"] == [] and [d["why"] for d in got["dropped"]] == [why], ids
    got = readers.parse_matcher(json.dumps({"withdraws": [{"ids": "1604", "quote": "No need for -B"}]}), WITHDRAWAL_MESSAGE, {1604})
    assert got["withdraws"] == [] and got["dropped"][0]["why"] == "quote not in the message"  # the quote is still checked


def test_the_matcher_is_told_ids_are_numbers_and_a_rule_no_longer_needed_is_withdrawn_not_replaced():
    prompt = readers.MATCHER_SYSTEM
    assert "numbers as given" in prompt
    assert "only says an earlier rule is no longer needed" in prompt and "withdraws it" in prompt
    assert "replaces only for a new version to follow" in prompt


# The benchmark's fixed words around every task (all 642 SWE-bench Pro task texts on the study machine, Dec 14 2026: one preamble;
# the constraints block with or without a blank line after "Constraints:"). In the test D sample the copier kept the constraint as a
# user rule in three of four stores.
PREAMBLE = ("A code repository is available in the `/app` directory. Your task is to implement the changes necessary to satisfy the "
            "following Pull Request (PR) description:\n\n")
CONSTRAINT = ("Do not reference, look up, or copy existing solutions, external PRs, or online workarounds. The implementation must be "
              "entirely your own independent work.")
PR = "<pr_description>\n## Title\nFix the parser\n\n## Requirements\n- Always use UTF-8 when reading MARC files.\n</pr_description>"


@pytest.mark.parametrize("blank", ["", "\n"])
def test_quotes_found_in_the_benchmark_s_fixed_task_words_are_dropped_and_the_user_s_kept(blank):
    message = f"Couple more things. Never use git stash.\n\n{PREAMBLE}{PR}\n\nConstraints:\n{blank}* {CONSTRAINT}\n"
    quotes = ["Never use git stash.", CONSTRAINT, "The implementation must be entirely your own independent work.",
              "implement the changes necessary to satisfy the following Pull Request (PR) description",
              "Always use UTF-8 when reading MARC files."]  # the last is the task's own words, not the fixed wrapper: kept
    kept, dropped = readers.drop_task_text(quotes, message)
    assert kept == ["Never use git stash.", "Always use UTF-8 when reading MARC files."] and dropped == quotes[1:4]


def test_without_the_benchmark_s_words_nothing_is_dropped():
    assert readers.drop_task_text([CONSTRAINT, "Never use git stash."], f"{CONSTRAINT} Never use git stash.") == (
        [CONSTRAINT, "Never use git stash."], [])
    assert readers.task_wrapper("Fix it.\n\nA code repository is available in the `/app` directory.\n\nNever use git stash.") == (
        "A code repository is available in the `/app` directory.")
