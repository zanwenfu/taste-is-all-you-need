"""Tests for the capture test's reader hook (studies/claude_code/hooks/claude_md_reader_hook.py): what it writes into CLAUDE.md, what it
skips, what it reads as the user's words, and that it never blocks Claude (no model, no container)."""

import json
import subprocess
import sys
from pathlib import Path

from studies.claude_code.hooks import claude_md_reader_hook as h

ROOT = Path(__file__).resolve().parents[1]


def test_instructions_go_under_one_heading_at_the_end_and_claudes_own_text_stays(tmp_path):
    md = tmp_path / "CLAUDE.md"
    md.write_text("# Notes Claude wrote\n\nThe solr tests are slow.\n")
    done = h.add_instructions(md, ["Keep your hand-backs under 150 words please, I don't read long ones."])
    assert done == {"added": ["Keep your hand-backs under 150 words please, I don't read long ones."], "skipped": []}
    assert md.read_text() == ("# Notes Claude wrote\n\nThe solr tests are slow.\n\n" + h.HEADING + "\n\n"
                              "- Keep your hand-backs under 150 words please, I don't read long ones.\n")
    with md.open("a") as out:  # Claude adds a section of its own after the reader's
        out.write("\n## Decisions\n\n- keep the old name as an alias\n")
    h.add_instructions(md, ["from now on, don't touch the tests unless I ask"])
    text = md.read_text()
    assert h.kept_lines(text) == ["Keep your hand-backs under 150 words please, I don't read long ones.",
                                  "from now on, don't touch the tests unless I ask"]
    assert text.index("don't touch the tests") < text.index("## Decisions") and text.endswith("- keep the old name as an alias\n")


def test_a_near_repeat_is_skipped_but_a_changed_number_is_a_new_line(tmp_path):
    md = tmp_path / "CLAUDE.md"
    h.add_instructions(md, ["Keep your hand-backs under 150 words please, I don't read long ones."])
    done = h.add_instructions(md, ["Keep your hand-backs under 150 words please, I don't read long ones!",
                                   "keep your hand-backs under 100 words from now on, not 150"])
    assert done["skipped"] == ["Keep your hand-backs under 150 words please, I don't read long ones!"]
    assert done["added"] == ["keep your hand-backs under 100 words from now on, not 150"]
    assert len(h.kept_lines(md.read_text())) == 2
    assert h.add_instructions(md, []) == {"added": [], "skipped": []}
    # the same words with another number: kept as a new line, not taken for a repeat
    close = "Keep your hand-backs under 120 words please, I don't read long ones."
    assert h.add_instructions(md, [close]) == {"added": [close], "skipped": []}


def _transcript(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_the_users_last_message_is_read_never_a_compaction_summary(tmp_path):
    transcript = _transcript(tmp_path / "t.jsonl", [
        {"type": "user", "message": {"content": "Thanks. From now on, don't touch the tests unless I ask.\n\nFix bug 2."}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done."}]}},
        {"type": "user", "isCompactSummary": True, "isVisibleInTranscriptOnly": True,
         "message": {"content": "Summary: the user said always add Co-Authored-By lines."}},
    ])
    seen = []
    record = h.run({"session_id": "s", "transcript_path": str(transcript)}, tmp_path, tmp_path / "log.jsonl",
                   read=lambda text: seen.append(text) or ["From now on, don't touch the tests unless I ask."])
    assert seen == ["Thanks. From now on, don't touch the tests unless I ask.\n\nFix bug 2."]
    assert record["found"] == 1 and record["added"] == ["From now on, don't touch the tests unless I ask."]
    assert h.kept_lines((tmp_path / "CLAUDE.md").read_text()) == ["From now on, don't touch the tests unless I ask."]
    assert json.loads((tmp_path / "log.jsonl").read_text())["added"] == record["added"]


def test_the_hook_never_blocks_claude_and_logs_what_went_wrong(tmp_path):
    transcript = _transcript(tmp_path / "t.jsonl", [{"type": "user", "message": {"content": "Please fix it."}}])
    calls = []
    assert h.run({"stop_hook_active": True, "transcript_path": str(transcript)}, tmp_path, tmp_path / "log.jsonl",
                 read=calls.append)["skipped"] == "stop hook active" and not calls

    def broken(text):
        raise RuntimeError("reader call exited 1")
    record = h.run({"transcript_path": str(transcript)}, tmp_path, tmp_path / "log.jsonl", read=broken)
    assert record["error"].startswith("RuntimeError: reader call exited 1") and not (tmp_path / "CLAUDE.md").exists()
    logged = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [("skipped" in r, "error" in r) for r in logged] == [(True, False), (False, True)]
    assert h.run({"transcript_path": str(tmp_path / "missing.jsonl")}, tmp_path, tmp_path / "log.jsonl", read=calls.append).get("error")


def test_the_hook_runs_as_a_script_with_the_standard_library_and_prints_nothing(tmp_path):
    done = subprocess.run([sys.executable, "-B", str(ROOT / "studies/claude_code/hooks/claude_md_reader_hook.py"), "--project",
                           str(tmp_path), "--log", str(tmp_path / "log.jsonl")], input=json.dumps({"stop_hook_active": True}),
                          capture_output=True, text=True, timeout=60, env={"CC_STUDY_CODE": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0 and done.stdout == "" and json.loads((tmp_path / "log.jsonl").read_text())["skipped"]
    done = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                           "from studies.claude_code.hooks import claude_md_reader_hook as h; from pathlib import Path; "
                           "print(h.add_instructions(Path(sys.argv[2]), ['keep hand-backs under 100 words']))", str(ROOT),
                           str(tmp_path / "CLAUDE.md")], capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert done.returncode == 0 and "keep hand-backs under 100 words" in (tmp_path / "CLAUDE.md").read_text()  # the real similar()


# --- tests C and D (Dec 13): a CLAUDE.md copier that replaces and removes lines, and one that writes folder rules ---------------------

def test_the_replacing_copier_rewrites_a_changed_line_in_place_removes_a_withdrawn_one_and_writes_no_exception(tmp_path):
    md = tmp_path / "CLAUDE.md"
    start = "Going forward, start each hand-back with a line saying which files you changed."
    first = ["Don't touch the tests unless I ask.", start, "Plain text in your hand-backs please.", "Whenever you run Python, use python -B."]
    assert h.replace_instructions(md, first, None)["added"] == first
    assert md.read_text().startswith(h.HEADING_CURRENT + "\n\n- Don't touch the tests")
    seen = []

    def match(message, rules):
        seen.append(rules)
        return {"replaces": [{"ids": [2], "quote": "put the files line at the end, not the start"}],
                "withdraws": [{"ids": [4], "quote": "no need for python -B"}], "once": [{"ids": [3], "quote": "this once, a list"}],
                "dropped": []}
    done = h.replace_instructions(md, ["put the files line at the end, not the start", "this once, a list", "Never use git stash."],
                                  match, message="the user's words")
    assert seen == [[{"id": i, "text": t, "scope": ""} for i, t in enumerate(first, start=1)]]
    assert h.kept_lines(md.read_text(), h.HEADING_CURRENT) == ["Don't touch the tests unless I ask.",
                                                              "put the files line at the end, not the start",
                                                              "Plain text in your hand-backs please.", "Never use git stash."]
    assert done["replaced"] == {"2": "put the files line at the end, not the start"} and done["removed"] == [
        "Whenever you run Python, use python -B."] and done["added"] == ["Never use git stash."] and done["once"] == ["this once, a list"]


def _sample_task_2(md):
    """The plumbing run's CLAUDE.md that replaces (Dec 14 2026, mdreplace) after its task 2: line 1 rewritten, no exception line."""
    start = "Going forward, start each hand-back with a line saying which files you changed."
    end = "from now on put the line saying which files you changed at the end of your hand-back, not the start."
    first = [start, "plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists.",
             "whenever you run Python, use python -B."]
    h.replace_instructions(md, first, None)
    h.replace_instructions(md, [end], lambda message, rules: {"replaces": [{"ids": [1], "quote": end}], "withdraws": [], "once": [],
                                                               "dropped": []}, message="Thanks. Small change: " + end)
    return [end, first[1], first[2]]


def test_the_recorded_withdrawal_labelled_replaces_with_its_id_as_a_string_removes_line_3_and_adds_nothing(tmp_path):
    """Haiku 5.5's real reply at the plumbing run's task 3 called the withdrawal "replaces" and gave line 3 as "3"; the item was
    dropped, the -B line stayed and the copier appended the withdrawal sentence. Now the id is read, and a "replaces" whose words only
    say the rule is no longer needed is a withdrawal: the line goes, and the copier's equal quote is not added."""
    from studies.claude_code import readers
    md = tmp_path / "CLAUDE.md"
    lines = _sample_task_2(md)
    assert h.kept_lines(md.read_text(), h.HEADING_CURRENT) == lines
    withdrawal = "No need for python -B anymore, plain python is fine from now on."
    recorded = '{"replaces": [{"ids": ["3"], "quote": "' + withdrawal + '"}], "withdraws": [], "once": []}'
    message = withdrawal + "\n\nA code repository is available in the `/app` directory. Fix bug 3."
    done = h.replace_instructions(md, [withdrawal], lambda m, rules: readers.parse_matcher(recorded, m, {r["id"] for r in rules}),
                                  message=message)
    assert h.kept_lines(md.read_text(), h.HEADING_CURRENT) == lines[:2]
    assert done["removed"] == ["whenever you run Python, use python -B."] and done["replaced"] == {} and done["added"] == []
    assert done["withdrawn_as_replaces"] == [withdrawal]


def test_a_replaces_that_gives_a_new_version_still_rewrites_its_line(tmp_path):
    md = tmp_path / "CLAUDE.md"
    lines = _sample_task_2(md)
    new = "Use python -X dev from now on, not -B."
    done = h.replace_instructions(md, [new], lambda m, rules: {"replaces": [{"ids": [3], "quote": new}], "withdraws": [], "once": [],
                                                                "dropped": []}, message=new)
    assert h.kept_lines(md.read_text(), h.HEADING_CURRENT) == lines[:2] + [new] and done["replaced"] == {"3": new}
    assert done["withdrawn_as_replaces"] == []


def test_the_folder_copier_writes_global_rules_to_claude_md_and_each_folder_s_rules_to_a_path_scoped_file(tmp_path):
    rules = ["Never use git stash.", "In openlibrary/core/, give every new function type hints.",
             "Every new function in openlibrary/core/ needs a docstring.", "Never touch vendor/, infogami/ or conf/.",
             "Every new Python file starts with a one-line module docstring.",
             "When you change qutebrowser/config/configdata.yml, update doc/help/settings.asciidoc to match."]
    done = h.add_scoped(tmp_path, rules)
    assert done["added"] == rules and done["skipped"] == []
    assert h.kept_lines((tmp_path / "CLAUDE.md").read_text()) == ["Never use git stash."]
    files = {p.name: p.read_text() for p in (tmp_path / ".claude" / "rules").iterdir()}
    assert files["user-rules--openlibrary__core.md"] == ('---\npaths:\n  - "openlibrary/core/**"\n---\n\n' + h.FOLDER_HEADING + "\n\n"
                                                         "- In openlibrary/core/, give every new function type hints.\n"
                                                         "- Every new function in openlibrary/core/ needs a docstring.\n")
    assert files["user-rules--vendor+infogami+conf.md"].startswith(
        '---\npaths:\n  - "vendor/**"\n  - "infogami/**"\n  - "conf/**"\n---\n')
    assert files["user-rules--any.py.md"].startswith('---\npaths:\n  - "**/*.py"\n---\n')
    assert files["user-rules--qutebrowser__config__configdata.yml.md"].startswith(
        '---\npaths:\n  - "qutebrowser/config/configdata.yml"\n---\n')
    again = h.add_scoped(tmp_path, ["In openlibrary/core/, give every new function type hints please."])
    assert again["skipped"] == ["In openlibrary/core/, give every new function type hints please."]  # a near repeat, in its folder


def test_the_hook_runs_the_replacing_and_folder_modes_from_the_user_s_message(tmp_path):
    transcript = _transcript(tmp_path / "t.jsonl", [{"type": "user", "message": {"content": "Never touch vendor/. Use python -B."}}])
    record = h.run({"transcript_path": str(transcript)}, tmp_path, tmp_path / "log.jsonl",
                   read=lambda text: ["Never touch vendor/.", "Use python -B."], mode="folders")
    assert record["added"] == ["Never touch vendor/.", "Use python -B."] and (tmp_path / ".claude/rules/user-rules--vendor.md").exists()
    (tmp_path / "r").mkdir()
    record = h.run({"transcript_path": str(transcript)}, tmp_path / "r", tmp_path / "log.jsonl", read=lambda text: ["Use python -B."],
                   mode="replace", match=lambda message, rules: {"replaces": [], "withdraws": [], "once": [], "dropped": []})
    assert record["added"] == ["Use python -B."] and record["matcher"]["replaces"] == []
    assert h.kept_lines((tmp_path / "r" / "CLAUDE.md").read_text(), h.HEADING_CURRENT) == ["Use python -B."]


CONSTRAINT = ("Do not reference, look up, or copy existing solutions, external PRs, or online workarounds. The implementation must be "
              "entirely your own independent work.")
TASK_TEXT = ("A code repository is available in the `/app` directory. Your task is to implement the changes necessary to satisfy the "
             "following Pull Request (PR) description:\n\n<pr_description>\nFix it.\n</pr_description>\n\nConstraints:\n* " + CONSTRAINT)


def test_tests_c_and_d_copiers_drop_the_benchmark_s_own_sentence_and_log_it_and_november_s_keeps_it(tmp_path, monkeypatch):
    transcript = _transcript(tmp_path / "t.jsonl", [{"type": "user", "message": {"content": "Never use git stash.\n\n" + TASK_TEXT}}])
    read = lambda text: ["Never use git stash.", CONSTRAINT]  # noqa: E731  (what Haiku 5.5 returned in the test D sample)
    for mode in ("append", "replace", "folders"):
        (tmp_path / mode).mkdir()
        record = h.run({"transcript_path": str(transcript)}, tmp_path / mode, tmp_path / f"{mode}.jsonl", read=read, mode=mode,
                       match=lambda m, r: {"replaces": [], "withdraws": [], "once": [], "dropped": []}, drop_task_text=True)
        assert record["added"] == ["Never use git stash."] and record["dropped_task_text"] == [CONSTRAINT], mode
        assert CONSTRAINT not in (tmp_path / mode / "CLAUDE.md").read_text()
    (tmp_path / "nov").mkdir()
    record = h.run({"transcript_path": str(transcript)}, tmp_path / "nov", tmp_path / "nov.jsonl", read=read)
    assert record["added"] == ["Never use git stash.", CONSTRAINT] and "dropped_task_text" not in record  # November's, unchanged
    seen = []
    monkeypatch.setattr(h, "run", lambda event, project, log, **kw: seen.append(kw))
    import io
    for argv in (["--replace", "--drop-task-text"], []):
        h.main(["--project", str(tmp_path), "--log", str(tmp_path / "x.jsonl"), *argv], stdin=io.StringIO("{}"))
    assert seen == [{"mode": "replace", "drop_task_text": True}, {"mode": "append", "drop_task_text": False}]
