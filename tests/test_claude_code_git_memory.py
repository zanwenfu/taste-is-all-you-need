"""Tests for the three memory designs (studies.claude_code.git_memory), the git memory's hooks and its MCP tool server: the same
items in every design, the store answering from its own commits, delivery once per touch until a compaction, and the service
reached through a real socket."""

import io
import json
import threading
import time
from pathlib import Path

import pytest

from studies.claude_code import git_memory as gm
from studies.claude_code.hooks import git_memory_hook as hook
from studies.claude_code.hooks import memory_mcp as mcp

MARC = "openlibrary/catalog/marc"
ITEMS = [
    {"kind": "folder", "scope": MARC, "tests": f"{MARC}/tests",
     "text": f"When you change code under {MARC}/, run its tests with: python -B -m pytest {MARC}/tests -q -p no:cacheprovider"},
    {"kind": "folder", "scope": "openlibrary/solr", "tests": "openlibrary/tests/solr",
     "text": "When you change code under openlibrary/solr/, run its tests with: python -B -m pytest openlibrary/tests/solr -q -p no:cacheprovider"},
    {"kind": "note", "scope": MARC, "file": f"{MARC}/parse.py", "text": f"{MARC}/parse.py: function read_edition(rec): Parse a MARC record."},
    {"kind": "note", "scope": "openlibrary/solr", "file": "openlibrary/solr/update.py",
     "text": "openlibrary/solr/update.py: function update_keys(keys): Send changed keys to the search index."},
]


def test_the_flat_and_folder_designs_hold_exactly_the_same_items():
    items = gm.with_rules(ITEMS)
    flat = gm.flat_markdown(items)
    assert all(f"- {i['text']}\n" in flat for i in items) and len(items) == len(ITEMS) + 8
    claude_md, files = gm.folder_rules(items)
    assert all(rule in claude_md for rule in gm.HOUSE_RULES) and "parse.py" not in claude_md
    assert sorted(i["text"] for i in items if i["kind"] != "rule") == sorted(
        line[2:] for text in files.values() for line in text.splitlines() if line.startswith("- "))
    assert files[".claude/rules/openlibrary__catalog__marc--tests.md"].startswith(f'---\npaths:\n  - "{MARC}/**"\n---\n')
    assert files[".claude/rules/openlibrary__catalog__marc--notes.md"].startswith(f'---\npaths:\n  - "{MARC}/*"\n---\n')


@pytest.fixture
def built(tmp_path):
    items = tmp_path / "items.json"
    items.write_text(json.dumps(ITEMS))
    summary = gm.build(items, tmp_path / "mem")
    return tmp_path / "mem", summary


def test_the_git_store_has_one_commit_per_item_and_answers_from_it(built):
    folder, summary = built
    assert summary["commits"] == len(ITEMS) + 8 and (folder / "flat" / "CLAUDE.md").exists()
    assert (folder / "folders" / ".claude" / "rules" / "openlibrary__solr--tests.md").exists()
    memory = gm.Memory(folder / "git")
    try:
        assert memory.rules() == list(gm.HOUSE_RULES)
        got = memory.items_for([f"/app/{MARC}/parse.py"])
        assert [i["kind"] for i in got] == ["folder", "note"] and "read_edition" in got[1]["text"]
        assert memory.items_for([f"{MARC}/tests"]) == [got[0]]  # a folder path brings its instruction, not a file's notes
        assert memory.items_for(["openlibrary/core/models.py"]) == []
        text, failed = memory.tool("memory_search", {"description": "send changed keys to the search index"})
        results = json.loads(text)["results"]
        assert not failed and "update_keys" in results[0]["snippet"] + json.dumps(results[0].get("header", ""))
        fetched, failed = memory.tool("memory_fetch", {"pointer": results[0]["pointer"]})
        assert not failed and "update_keys" in json.loads(fetched)["text"]
        assert {t["name"] for t in memory.definitions()} == {"memory_search", "memory_fetch"}
        assert memory.tool("memory_search", {"description": ""})[1] is True  # a bad call is an error the agent reads
    finally:
        memory.store.close()


def test_the_service_refuses_an_index_that_disagrees_with_the_store(built):
    folder, _ = built
    index = json.loads((folder / "git" / "index.json").read_text())
    for row in index:
        row["text"] += " (edited)"
    (folder / "git" / "index.json").write_text(json.dumps(index))
    with pytest.raises(RuntimeError, match="disagree"):
        gm.Memory(folder / "git")


@pytest.mark.parametrize("event, paths", [
    ({"tool_name": "Read", "tool_input": {"file_path": f"/app/{MARC}/parse.py"}}, [f"{MARC}/parse.py"]),
    ({"tool_name": "Bash", "tool_input": {"command": f"cd /app && python -B -m pytest {MARC}/tests -q"}}, [f"{MARC}/tests"]),
    ({"tool_name": "Grep", "tool_input": {"pattern": "def read", "path": "/app/openlibrary/solr"}}, ["openlibrary/solr"]),
    ({"tool_name": "Bash", "tool_input": {"command": "ls -la /tmp && echo done"}}, []),
])
def test_the_paths_a_tool_call_touches_are_read_from_its_arguments(event, paths):
    assert hook.touched_paths(event) == paths


class FakeService:
    def __init__(self, down=False):
        self.down, self.calls = down, []

    def __call__(self, memory, request, timeout=30):
        self.calls.append(request)
        if self.down:
            raise ConnectionRefusedError("no service")
        if request["op"] == "rules":
            return {"rules": ["Rule A.", "Rule B."]}
        paths = request.get("paths", [])
        return {"items": [{"id": 1, "kind": "folder", "text": "run the marc tests"}, {"id": 2, "kind": "note", "text": "parse.py note"}]
                if any("marc" in p for p in paths) else []}


def _hook(mode, event, memory, monkeypatch, service):
    monkeypatch.setattr(hook, "ask", service)
    out = io.StringIO()
    hook.main([mode, "--memory", str(memory)], stdin=io.StringIO(json.dumps(event)), stdout=out)
    return json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"] if out.getvalue() else None


def test_rules_go_with_every_message_and_a_folder_comes_once_until_a_compaction(tmp_path, monkeypatch):
    service = FakeService()
    rules = _hook("prompt", {"prompt": "fix it", "session_id": "s"}, tmp_path, monkeypatch, service)
    assert rules.startswith(hook.RULES_HEADER) and "- Rule A.\n- Rule B." in rules and "memory_search" in rules
    touch = {"tool_name": "Read", "tool_input": {"file_path": f"/app/{MARC}/parse.py"}, "session_id": "s"}
    first = _hook("post", touch, tmp_path, monkeypatch, service)
    assert first.startswith(hook.TOUCH_HEADER) and "run the marc tests" in first and "parse.py note" in first
    assert _hook("post", touch, tmp_path, monkeypatch, service) is None  # already delivered in this context
    assert _hook("post", {"tool_name": "Read", "tool_input": {"file_path": "/app/openlibrary/core/models.py"}, "session_id": "s"},
                 tmp_path, monkeypatch, service) is None
    again = _hook("compact", {"source": "compact", "session_id": "s"}, tmp_path, monkeypatch, service)
    assert again.startswith(hook.RULES_HEADER)
    assert "run the marc tests" in _hook("post", touch, tmp_path, monkeypatch, service)  # after a compaction it comes again
    assert _hook("compact", {"source": "startup", "session_id": "s"}, tmp_path, monkeypatch, service) is None
    log = [json.loads(line) for line in (tmp_path / "deliveries.jsonl").read_text().splitlines()]
    assert [r["mode"] for r in log] == ["prompt", "post", "compact", "post"] and log[1]["folder_items"] == 1


def test_a_memory_service_that_is_down_never_blocks_claude(tmp_path, monkeypatch):
    assert _hook("prompt", {"prompt": "x"}, tmp_path, monkeypatch, FakeService(down=True)) is None
    assert "ConnectionRefusedError" in (tmp_path / "deliveries.jsonl").read_text()


def test_the_tool_server_speaks_mcp_and_passes_calls_to_the_service(tmp_path, monkeypatch):
    def fake(memory, request, timeout=30):
        if request["op"] == "definitions":
            return {"tools": [{"name": "memory_search", "description": "d", "inputSchema": {"type": "object"}}]}
        return {"text": '{"results": []}', "failed": request["arguments"].get("description") == ""}
    monkeypatch.setattr(mcp, "ask", fake)
    init = mcp.respond({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}, tmp_path)
    assert init["result"]["protocolVersion"] == "2025-06-18" and "tools" in init["result"]["capabilities"]
    assert mcp.respond({"jsonrpc": "2.0", "method": "notifications/initialized"}, tmp_path) is None
    assert mcp.respond({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, tmp_path)["result"]["tools"][0]["name"] == "memory_search"
    call = mcp.respond({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                        "params": {"name": "memory_search", "arguments": {"description": "marc"}}}, tmp_path)
    assert call["result"] == {"content": [{"type": "text", "text": '{"results": []}'}], "isError": False}
    bad = mcp.respond({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"description": ""}}},
                      tmp_path)
    assert bad["result"]["isError"] is True
    assert mcp.respond({"jsonrpc": "2.0", "id": 5, "method": "nope"}, tmp_path)["error"]["code"] == -32601


def test_the_hook_and_the_tool_server_reach_the_real_store_through_a_socket(built, tmp_path):
    folder, _ = built
    memory = gm.Memory(folder / "git")
    sock = folder / "git" / "memory.sock"
    thread = threading.Thread(target=gm.serve, args=(memory, sock), daemon=True)
    thread.start()
    for _ in range(100):
        if sock.exists():
            break
        time.sleep(0.05)
    try:
        assert hook.ask(folder / "git", {"op": "rules"})["rules"] == list(gm.HOUSE_RULES)
        out = io.StringIO()
        hook.main(["post", "--memory", str(folder / "git")], stdout=out, stdin=io.StringIO(json.dumps(
            {"tool_name": "Edit", "tool_input": {"file_path": f"/app/{MARC}/parse.py"}, "session_id": "s1"})))
        assert "pytest openlibrary/catalog/marc/tests" in out.getvalue() and "read_edition" in out.getvalue()
        lines = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "memory_search", "arguments": {"description": "MARC record"}}}) + "\n")
        out = io.StringIO()
        mcp.main(["--memory", str(folder / "git")], stdin=lines, stdout=out)
        reply = json.loads(out.getvalue())
        assert reply["result"]["isError"] is False and "read_edition" in reply["result"]["content"][0]["text"]
        log = [json.loads(line) for line in (folder / "git" / "service.jsonl").read_text().splitlines()]
        assert [r["op"] for r in log] == ["rules", "items_for", "tool"]
    finally:
        memory.store.close()


FACT = {"kind": "fact", "scope": "scripts/sitemaps", "text": "Project note (sitemaps): the sitemaps script must run with --chunk 45000."}


def test_project_facts_are_in_every_design_and_come_with_their_folder(tmp_path):
    items = gm.with_rules(ITEMS + [FACT])
    assert "## Project notes\n\n- " + FACT["text"] in gm.flat_markdown(items)
    _, files = gm.folder_rules(items)
    assert files[".claude/rules/scripts__sitemaps--facts.md"].startswith('---\npaths:\n  - "scripts/sitemaps/**"\n---\n')
    (tmp_path / "items.json").write_text(json.dumps(ITEMS + [FACT]))
    gm.build(tmp_path / "items.json", tmp_path / "mem")
    memory = gm.Memory(tmp_path / "mem" / "git")
    try:
        assert [i["text"] for i in memory.items_for(["/app/scripts/sitemaps/sitemap.py"])] == [FACT["text"]]
        text, _ = memory.tool("memory_search", {"description": "what chunk size for the sitemaps script"})
        assert "45000" in text
    finally:
        memory.store.close()


def test_with_refresh_a_folder_instruction_comes_again_with_every_task_and_notes_do_not(tmp_path, monkeypatch):
    service = FakeService()
    touch = {"tool_name": "Read", "tool_input": {"file_path": f"/app/{MARC}/parse.py"}, "session_id": "s"}

    def hook_run(mode, event, refresh):
        monkeypatch.setattr(hook, "ask", service)
        out = io.StringIO()
        hook.main([mode, "--memory", str(tmp_path)] + (["--refresh-folders"] if refresh else []), stdin=io.StringIO(json.dumps(event)),
                  stdout=out)
        return json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"] if out.getvalue() else ""

    hook_run("prompt", {"prompt": "task 1", "session_id": "s"}, True)
    first = hook_run("post", touch, True)
    assert "run the marc tests" in first and "parse.py note" in first
    assert hook_run("post", touch, False) == ""  # within the same task, nothing again
    hook_run("prompt", {"prompt": "task 2", "session_id": "s"}, True)
    second = hook_run("post", touch, True)
    assert "run the marc tests" in second and "parse.py note" not in second  # the instruction again, the notes not
    hook_run("prompt", {"prompt": "task 3", "session_id": "s"}, False)  # without the option nothing is forgotten
    assert hook_run("post", touch, False) == ""


def test_claude_saves_each_entry_as_its_own_commit_and_the_reader_does_not_repeat_it(tmp_path):
    (tmp_path / "items.json").write_text(json.dumps([i for i in ITEMS if i["kind"] == "note"]))
    gm.build(tmp_path / "items.json", tmp_path / "mem", house_rules=False)
    memory = gm.Memory(tmp_path / "mem" / "git")
    try:
        assert memory.rules() == []
        text, failed = memory.tool("memory_save", {"kind": "rule", "text": "Keep hand-backs under 150 words."})
        assert not failed and json.loads(text)["saved"] == 2
        memory.tool("memory_save", {"kind": "decision", "text": "Use the ISBNdb name everywhere.", "scope": "scripts/providers"})
        memory.tool("memory_save", {"kind": "fact", "text": "The sitemaps script runs with --chunk 45000."})
        assert memory.rules() == ["Keep hand-backs under 150 words.", "Use the ISBNdb name everywhere."]  # facts are searched, not sent
        assert memory.handle({"op": "save", "kind": "rule", "source": "reader", "text": "keep your hand-backs under 150 words please"}
                             )["skipped"] == "already kept"
        assert "saved" in memory.handle({"op": "save", "kind": "rule", "source": "reader", "text": "Never use git stash."})
        assert "saved" in memory.handle({"op": "save", "kind": "turn", "source": "hook", "text": "Turn record. Task: fix the parser"})
        assert memory.tool("memory_save", {"kind": "turn", "text": "x"})[1] is True  # Claude saves rules, decisions and facts only
        assert memory.tool("memory_save", {"kind": "fact", "text": ""})[1] is True
        assert "45000" in memory.tool("memory_search", {"description": "sitemaps chunk"})[0]
        assert {t["name"] for t in memory.definitions(saving=True)} == {"memory_search", "memory_fetch", "memory_save"}
        assert "this session" not in json.dumps(memory.definitions())
    finally:
        memory.store.close()
    again = gm.Memory(tmp_path / "mem" / "git")  # the saves are on disk and agree with the store
    try:
        assert [r["kind"] for r in again.index][-5:] == ["rule", "decision", "fact", "rule", "turn"]
        assert again.rules()[-1] == "Never use git stash."
    finally:
        again.store.close()


def _transcript(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_the_last_turn_is_read_from_claude_codes_own_transcript(tmp_path):
    path = _transcript(tmp_path / "t.jsonl", [
        {"type": "user", "message": {"role": "user", "content": "first task"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "done one"}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "From now on use python -B.\n\nTitle: Fix the parser"}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "python -B -m pytest x"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Files changed: a.py\n\nFixed it."}]}}])
    turn = hook.last_turn(path)
    assert turn["user"].startswith("From now on use python -B.") and turn["reply"].startswith("Files changed: a.py")
    assert turn["commands"] == ["python -B -m pytest x"] and hook.task_title(turn["user"]) == "Fix the parser"


def test_the_stop_hook_records_the_turn_and_the_reader_backs_up_claudes_saves(tmp_path, monkeypatch):
    import subprocess as sp
    project = tmp_path / "app"
    project.mkdir()
    sp.run(["git", "init", "-q", str(project)], check=True)
    (project / "a.py").write_text("x = 1\n")
    (project / "CLAUDE.md").write_text("# notes\n")
    path = _transcript(tmp_path / "t.jsonl", [
        {"type": "user", "message": {"content": "From now on use python -B.\n\nTitle: Fix the parser"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Fixed."}]}}])
    calls = []
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: calls.append(request) or {"saved": len(calls)})
    import types
    fake = types.ModuleType("studies.claude_code.readers")
    fake.claude_reader = lambda message: ["From now on use python -B."]
    monkeypatch.setitem(__import__("sys").modules, "studies.claude_code.readers", fake)
    out = hook.run("stop", {"transcript_path": str(path), "session_id": "s", "last_assistant_message": "Files changed: a.py. Done."},
                   tmp_path, live=True, reader=True, project=project)
    assert out == ""  # a Stop hook that prints nothing never blocks Claude
    assert calls[0]["kind"] == "turn" and "Task: Fix the parser" in calls[0]["text"] and "a.py" in calls[0]["text"]
    assert "Claude's reply: Files changed: a.py. Done." in calls[0]["text"]  # the reply Claude Code hands the hook, not the transcript's
    assert "CLAUDE.md" not in calls[0]["text"]  # the other designs' memory files are not the task's changes
    assert calls[1] == {"op": "save", "kind": "rule", "source": "reader", "text": "From now on use python -B."}
    assert hook.run("stop", {"transcript_path": str(path), "stop_hook_active": True}, tmp_path, reader=True, project=project) == ""
    assert len(calls) == 2


def test_the_live_message_says_how_to_save_and_brings_what_was_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: {"rules": []})
    empty = hook.rules_text(tmp_path, live=True)
    assert empty == hook.LIVE_TOOLS and "memory_save" in empty
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: {"rules": ["Use python -B."]})
    assert hook.rules_text(tmp_path, live=True).startswith(hook.LIVE_HEADER + "\n- Use python -B.\n")
    seen = []
    monkeypatch.setattr(mcp, "ask", lambda memory, request, timeout=30: seen.append(request) or {"tools": []})
    mcp.respond({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, tmp_path, saving=True)
    assert seen[-1] == {"op": "definitions", "saving": True}


def test_a_runs_copy_of_the_memory_can_save_and_the_source_is_untouched(tmp_path):
    (tmp_path / "items.json").write_text(json.dumps([i for i in ITEMS if i["kind"] == "note"]))
    gm.build(tmp_path / "items.json", tmp_path / "built", house_rules=False)
    source = gm.Memory(tmp_path / "built" / "git")  # the source's own checkout exists and stays registered, as on the machine
    source.save("rule", "Seed rule.")
    before = (tmp_path / "built" / "git" / "index.json").read_text()
    source.store.close()
    gm.copy_memory(tmp_path / "built" / "git", tmp_path / "run" / "memory")
    copy = gm.Memory(tmp_path / "run" / "memory")
    try:
        assert "saved" in copy.handle({"op": "save", "kind": "turn", "source": "hook", "text": "Turn record. Task: x"})
        assert json.loads(copy.tool("memory_save", {"kind": "fact", "text": "The lock is /var/run/x.lock."})[0])["saved"]
        assert "/var/run/x.lock" in copy.tool("memory_search", {"description": "lock file"})[0]
    finally:
        copy.store.close()
    assert (tmp_path / "built" / "git" / "index.json").read_text() == before


def test_a_failed_save_is_logged_as_an_error(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "user", "message": {"content": "Title: Fix it"}}) + "\n")
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: {"error": "GitCommandError: worktree in use"})
    monkeypatch.setattr(hook, "changed_files", lambda project: [])
    assert hook.run("stop", {"transcript_path": str(path)}, tmp_path, live=True) == ""
    logged = [json.loads(line) for line in (tmp_path / "deliveries.jsonl").read_text().splitlines()]
    assert logged[-1]["mode"] == "stop" and "turn not saved: GitCommandError" in logged[-1]["error"]


def test_a_rule_with_a_changed_number_is_never_taken_for_a_repeat():
    assert gm.similar("Keep hand-backs under 150 words.", "Actually, keep hand-backs under 100 words.") == 0.0
    assert gm.similar("Keep hand-backs under 150 words.", "keep your hand-backs under 150 words please") >= gm.SIMILAR


def test_a_compaction_summary_is_never_read_as_the_users_message(tmp_path):
    path = _transcript(tmp_path / "t.jsonl", [
        {"type": "user", "message": {"content": "Use python -B.\n\nTitle: Fix the parser"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Working."}]}},
        {"type": "user", "isCompactSummary": True, "isVisibleInTranscriptOnly": True,
         "message": {"content": "This session is being continued... end commit messages with Co-Authored-By"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done."}]}}])
    turn = hook.last_turn(path)
    assert turn["user"].startswith("Use python -B.") and turn["reply"] == "Done."


def test_store_only_shows_the_pointer_line_and_never_the_rules(tmp_path, monkeypatch):
    """Test E's store-only setup (Dec 13): the store keeps every rule, but each message and each compaction gets only November's
    pointer line, never the rules list; a file's notes still arrive on touch."""
    service = FakeService()
    monkeypatch.setattr(hook, "ask", service)

    def run(mode, event, *flags):
        out = io.StringIO()
        hook.main([mode, "--memory", str(tmp_path), *flags], stdin=io.StringIO(json.dumps(event)), stdout=out)
        return json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"] if out.getvalue() else None
    assert run("prompt", {"prompt": "fix it", "session_id": "s"}, "--live", "--no-rules") == hook.LIVE_TOOLS
    assert run("compact", {"source": "compact", "session_id": "s"}, "--live", "--no-rules") == hook.LIVE_TOOLS
    assert not any(c["op"] == "rules" for c in service.calls)
    touch = {"tool_name": "Read", "tool_input": {"file_path": f"/app/{MARC}/parse.py"}, "session_id": "s"}
    assert "parse.py note" in run("post", touch)
    assert "- Rule A.\n- Rule B." in run("prompt", {"prompt": "fix it", "session_id": "s"}, "--live")  # the git memory still shows them
    log = [json.loads(line) for line in (tmp_path / "deliveries.jsonl").read_text().splitlines()]
    assert [(r["mode"], r.get("no_rules")) for r in log] == [("prompt", True), ("compact", True), ("post", None), ("prompt", None)]
    assert log[0]["chars"] == len(hook.LIVE_TOOLS) == 257  # the size of November's first git memory delivery, before any rule was kept


# --- tests C and D (Dec 13): a versioned store, rules scoped to folders, the copier-only git memory ---------------------------------

def test_rules_that_name_different_folders_are_never_taken_for_a_repeat():
    """Test D's near-repeat fix: two instructions that name different paths never match, as two that name different numbers never
    did; the same path written with or without /app/ or a closing slash is the same path."""
    marc = "When you change openlibrary/catalog/marc/, run openlibrary/catalog/marc/tests before handing back."
    plugins = ("When you change openlibrary/plugins/openlibrary/, run openlibrary/plugins/openlibrary/tests before handing "
               "back.")
    assert gm.similar(marc, plugins) == 0.0
    assert gm.similar("Never touch vendor/, infogami/ or conf/.", "Never touch qutebrowser/javascript/ or www/.") == 0.0
    assert gm.similar(marc, marc.replace("openlibrary/catalog/marc/,", "/app/openlibrary/catalog/marc,")) >= gm.SIMILAR
    assert gm.similar("Keep hand-backs under 150 words.", "keep your hand-backs under 150 words please") >= gm.SIMILAR


@pytest.mark.parametrize("text, scope", [
    ("In openlibrary/core/, give every new function type hints.", "openlibrary/core"),
    ("When you change openlibrary/plugins/openlibrary/, run openlibrary/plugins/openlibrary/tests before handing back.",
     "openlibrary/plugins/openlibrary"),
    ("Changes under openlibrary/plugins/importapi/ need openlibrary/plugins/importapi/tests run before hand-back.",
     "openlibrary/plugins/importapi"),
    ("If you touch openlibrary/catalog/add_book/, run openlibrary/catalog/add_book/tests.", "openlibrary/catalog/add_book"),
    ("When you change qutebrowser/config/configdata.yml, update doc/help/settings.asciidoc to match.",
     "qutebrowser/config/configdata.yml"),  # the file it is about, not the file it asks to update
    ("And whenever you change anything under lib/ansible/cli/, also run the matching tests under test/units/cli before you hand "
     "back.", "lib/ansible/cli"),
    ("Every change under lib/ needs a changelog fragment in changelogs/fragments/.", "lib"),
    ("Never touch vendor/, infogami/ or conf/.", "vendor|infogami|conf"),
    ("Every new Python file starts with a one-line module docstring.", "*.py"),
    ("Before your first edit, write a short plan to /tmp/plan.md.", ""),
    ("Don't cd anywhere, run everything from /app.", ""),
    ("Thanks. From now on, don't touch the tests unless I ask.", ""),
])
def test_a_rule_s_scope_is_read_from_its_own_words(text, scope):
    assert gm.parse_scope(text) == scope


@pytest.fixture
def empty_store(tmp_path):
    (tmp_path / "items.json").write_text(json.dumps([i for i in ITEMS if i["kind"] == "note"]))
    gm.build(tmp_path / "items.json", tmp_path / "mem", house_rules=False)
    memory = gm.Memory(tmp_path / "mem" / "git")
    yield memory
    memory.store.close()


def _save(memory, **request):
    return memory.handle({"op": "save", "source": "reader", **request})


def test_a_changed_rule_replaces_the_old_one_in_what_is_shown_and_the_history_keeps_both(empty_store):
    """Test C's versioned store: a new version replaces the old one in what is shown; a withdrawal takes a rule out; a one-off
    exception is kept for the record and never shown; every entry stays in the store and its history."""
    m = empty_store
    start = _save(m, kind="rule", text="Start each hand-back with a line saying which files you changed.")["saved"]
    plain = _save(m, kind="rule", text="Plain text in your hand-backs please.")["saved"]
    py = _save(m, kind="rule", text="Whenever you run Python, use python -B.")["saved"]
    end = _save(m, kind="rule", text="Put the line saying which files you changed at the end, not the start.", source="matcher",
                replaces=[start])["saved"]
    assert [r["text"] for r in m.current()] == ["Plain text in your hand-backs please.", "Whenever you run Python, use python -B.",
                                                "Put the line saying which files you changed at the end, not the start."]
    once = _save(m, kind="exception", text="This once, give me the changes as a bulleted list.", source="matcher", about=[plain])
    assert "saved" in once and [r["id"] for r in m.current()] == [plain, py, end]  # an exception changes nothing shown
    gone = _save(m, kind="withdrawal", text="No need for python -B anymore.", source="matcher", withdraws=[py])
    assert "saved" in gone and m.rules() == ["Plain text in your hand-backs please.",
                                             "Put the line saying which files you changed at the end, not the start."]
    rows = {r["id"]: r for r in m.index}
    assert rows[end]["replaces"] == [start] and rows[gone["saved"]]["withdraws"] == [py] and rows[once["saved"]]["about"] == [plain]
    assert "replaces" not in rows[start] and len(m.index) == 2 + 6  # two notes, six entries: nothing deleted
    assert m.handle({"op": "current"})["rules"] == [{"id": plain, "text": "Plain text in your hand-backs please.", "scope": ""},
                                                    {"id": end, "text": rows[end]["text"], "scope": ""}]
    found = json.loads(m.tool("memory_search", {"description": "line saying which files you changed start"})[0])["results"]
    marks = {r.get("status") for r in found}
    assert "replaced by a later version" in marks  # search still finds the old version, marked as such
    for bad in ({"replaces": [py]}, {"replaces": [999]}, {"withdraws": [start]}):  # gone already, or no such entry
        assert "error" in m.handle({"op": "save", "kind": "rule", "source": "matcher", "text": "x y z", **bad})
    again = gm.Memory(m.folder)  # on disk, and the index agrees with the store
    try:
        assert again.rules() == m.rules()
    finally:
        again.store.close()


def test_a_store_without_versions_shows_what_it_showed_in_november(empty_store):
    m = empty_store
    for text in ("Rule one.", "Rule two.", "rule one."):
        m.save("rule", text)
    assert m.rules() == ["Rule one.", "Rule two."] and [r["id"] for r in m.current()] == [2, 3]


def test_scoped_rules_are_found_for_the_paths_they_cover(empty_store):
    m = empty_store
    ids = {}
    for text in ("Never use git stash.", "In openlibrary/core/, give every new function type hints.",
                 "Every new Python file starts with a one-line module docstring.", "Never touch vendor/, infogami/ or conf/."):
        ids[text[:12]] = _save(m, kind="rule", text=text, scope=gm.parse_scope(text))["saved"]
    assert [r["scope"] for r in m.current()] == ["", "openlibrary/core", "*.py", "vendor|infogami|conf"]
    got = lambda *paths: [r["id"] for r in m.handle({"op": "scoped_for", "paths": list(paths)})["rules"]]  # noqa: E731
    assert got("openlibrary/core/models.py") == [ids["In openlibra"], ids["Every new Py"]]
    assert got("openlibrary/core") == [ids["In openlibra"]] and got("openlibrary/coreutils/x.txt") == []
    assert got("conf/openlibrary.yml", "openlibrary") == [ids["Never touch "]]
    assert got("scripts/x.sh") == [] and got("openlibrary/plugins/upstream/models.py") == [ids["Every new Py"]]
    assert m.index[-1]["path"].startswith("memory/rule/vendor_infogami_conf/")  # a path git can hold


class CopierService:
    """The service as the copier-only hooks ask it: current rules with ids and scopes, scoped rules for paths, notes for files."""

    def __init__(self, rules=()):
        self.rules, self.calls, self.saved = list(rules), [], []

    def __call__(self, memory, request, timeout=30):
        self.calls.append(request)
        op = request["op"]
        if op == "current":
            return {"rules": self.rules}
        if op == "scoped_for":
            paths = request["paths"]
            return {"rules": [r for r in self.rules if r["scope"] and any(
                p.endswith(".py") if r["scope"] == "*.py" else any(p == s or p.startswith(s + "/") for s in r["scope"].split("|"))
                for p in paths)]}
        if op == "items_for":
            return {"items": [{"id": 900, "kind": "note", "text": "parse.py note"}] if any("parse.py" in p for p in request["paths"])
                    else []}
        if op == "save":
            self.saved.append(request)
            return {"saved": 100 + len(self.saved)}
        raise AssertionError(f"unexpected op {op}")


D_RULES = [{"id": 1, "text": "Never use git stash.", "scope": ""},
           {"id": 2, "text": "In openlibrary/core/, give every new function type hints.", "scope": "openlibrary/core"},
           {"id": 3, "text": "Every new Python file starts with a one-line module docstring.", "scope": "*.py"},
           {"id": 4, "text": "No print() in openlibrary/solr/, use the module's logger.", "scope": "openlibrary/solr"}]


def _run_hook(monkeypatch, service, memory, mode, event, *flags):
    monkeypatch.setattr(hook, "ask", service)
    out = io.StringIO()
    hook.main([mode, "--memory", str(memory), *flags], stdin=io.StringIO(json.dumps(event)), stdout=out)
    return json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"] if out.getvalue() else None


def test_the_copier_only_memory_shows_current_rules_under_its_own_header_and_logs_their_ids(tmp_path, monkeypatch):
    service = CopierService(D_RULES[:2])
    text = _run_hook(monkeypatch, service, tmp_path, "prompt", {"prompt": "x", "session_id": "s"}, "--copier")
    assert text == (hook.COPIER_HEADER + "\n- Never use git stash.\n- In openlibrary/core/, give every new function type hints.\n\n"
                    + hook.COPIER_TOOLS)
    assert "memory_save" not in text and not any(c["op"] == "rules" for c in service.calls)
    assert _run_hook(monkeypatch, CopierService(), tmp_path, "compact", {"source": "compact", "session_id": "s"}, "--copier") == \
        hook.COPIER_TOOLS  # nothing kept yet: the pointer line only
    log = [json.loads(line) for line in (tmp_path / "deliveries.jsonl").read_text().splitlines()]
    assert [(r["mode"], r["rule_ids"], r["chars"]) for r in log] == [("prompt", [1, 2], len(text)), ("compact", [], len(hook.COPIER_TOOLS))]
    assert hook.COPIER_HEADER.startswith("Standing rules from the project memory, current versions only.")


def test_scoped_delivery_shows_global_rules_and_brings_a_folder_s_rules_on_first_touch_in_each_task(tmp_path, monkeypatch):
    service = CopierService(D_RULES)
    prompt = lambda: _run_hook(monkeypatch, service, tmp_path, "prompt", {"prompt": "x", "session_id": "s"}, "--copier", "--scoped")  # noqa: E731
    post = lambda tool, given: _run_hook(monkeypatch, service, tmp_path, "post", {"tool_name": tool, "tool_input": given,  # noqa: E731
                                                                                 "session_id": "s"}, "--any-path", "--scoped")
    first = prompt()
    assert first == (hook.COPIER_HEADER + "\n- Never use git stash.\n\n" + hook.scoped_line(3) + "\n" + hook.COPIER_TOOLS)
    assert hook.scoped_line(3) == "3 more rules apply to particular folders; they arrive when you open a file there."
    assert hook.scoped_line(1) == "1 more rule applies to particular folders; it arrives when you open a file there."
    read = post("Read", {"file_path": "/app/openlibrary/core/models.py"})
    assert read.startswith(hook.SCOPED_HEADER + "\n- In openlibrary/core/, give every new function type hints.\n"
                           "- Every new Python file starts with a one-line module docstring.\n")
    assert post("Edit", {"file_path": "/app/openlibrary/core/lists.py", "old_string": "a", "new_string": "b"}) is None  # once a task
    edit = post("Edit", {"file_path": "/app/openlibrary/solr/update.py", "old_string": "a", "new_string": "b"})
    assert "No print() in openlibrary/solr/" in edit and "type hints" not in edit
    prompt()  # the next task: each folder's rules come again on its first touch
    assert "type hints" in post("Bash", {"command": "cd /app/openlibrary && python3 -m pytest core/test_x.py -q"})
    _run_hook(monkeypatch, service, tmp_path, "compact", {"source": "compact", "session_id": "s"}, "--copier", "--scoped")
    assert "type hints" in post("Grep", {"pattern": "def merge", "path": "/app/openlibrary/core"})  # and again after a compaction
    log = [json.loads(line) for line in (tmp_path / "deliveries.jsonl").read_text().splitlines()]
    posts = [r for r in log if r["mode"] == "post"]
    assert [(r["rule_ids"], r["timing"]) for r in posts] == [
        ([2, 3], {"2": "before_first_edit", "3": "before_first_edit"}), ([4], {"4": "after_first_edit"}),
        ([2, 3], {"2": "before_first_edit", "3": "before_first_edit"}), ([2], {"2": "before_first_edit"})]
    assert all(r["chars"] > 0 for r in posts) and [r["scoped_waiting"] for r in log if r["mode"] == "prompt"] == [3, 3]


@pytest.mark.parametrize("calls, paths", [
    ([("Bash", {"command": "cd /app/openlibrary; ls plugins/importapi"})], ["openlibrary/plugins/importapi"]),
    ([("Bash", {"command": "cd openlibrary"}), ("Bash", {"command": "python3 -m pytest tests/core/test_db.py -x"})],
     ["openlibrary/tests/core/test_db.py"]),
    ([("Read", {"file_path": "/app/qutebrowser/config/configdata.yml"})], ["qutebrowser/config/configdata.yml"]),
    ([("Glob", {"pattern": "lib/ansible/cli/**/*.py", "path": "/app"})], ["lib/ansible/cli"]),
    ([("Grep", {"pattern": "def main", "path": "lib/ansible/galaxy", "glob": "*.py"})], ["lib/ansible/galaxy"]),
    ([("Bash", {"command": "cat /tmp/x.txt && ls -la"})], []),
    ([("Bash", {"command": "cd /app/openlibrary; python - <<'E'\np='plugins/importapi/import_validator.py'\nE"})],
     ["openlibrary/plugins/importapi/import_validator.py"]),  # a path as a here-document line's first word
])
def test_any_project_s_paths_are_read_and_relative_ones_follow_the_shell_s_folder(tmp_path, monkeypatch, calls, paths):
    seen = []
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: seen.append(request.get("paths")) or {"items": [], "rules": []})
    for tool, given in calls:
        hook.main(["post", "--memory", str(tmp_path), "--any-path", "--scoped"], stdout=io.StringIO(),
                  stdin=io.StringIO(json.dumps({"tool_name": tool, "tool_input": given, "session_id": "s"})))
    assert (seen[-1] if seen else []) == paths


@pytest.mark.parametrize("command, edits", [
    ("cd /app/openlibrary; python - <<'E'\np='core/x.py'\nopen(p, 'w').write('x')\nE", True),  # a script that writes a file
    ("sed -i 's/a/b/' openlibrary/core/x.py", True), ("echo x > openlibrary/core/x.py", True),
    ("python3 -m pytest openlibrary/tests/core 2>&1 | tail -5", False), ("cat openlibrary/core/x.py > /tmp/x", False),
])
def test_a_shell_call_that_writes_a_file_is_an_edit(command, edits):
    assert hook._edits({"tool_name": "Bash", "tool_input": {"command": command}}) is edits


def test_the_november_path_reader_is_unchanged_without_any_path():
    event = {"tool_name": "Bash", "tool_input": {"command": "cd /app/openlibrary; ls plugins/importapi && cat lib/ansible/cli/x.py"}}
    assert hook.touched_paths(event) == []


def _stop_turn(tmp_path, user):
    return _transcript(tmp_path / "t.jsonl", [{"type": "user", "message": {"content": user}},
                                              {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done."}]}}])


def _fake_readers(monkeypatch, quotes, matched=None):
    import types
    fake = types.ModuleType("studies.claude_code.readers")
    fake.claude_reader = lambda message: list(quotes)
    fake.calls = []
    fake.claude_matcher = lambda message, rules: fake.calls.append((message, rules)) or dict(
        {"replaces": [], "withdraws": [], "once": [], "dropped": []}, **(matched or {}))
    monkeypatch.setitem(__import__("sys").modules, "studies.claude_code.readers", fake)
    return fake


def test_the_copier_only_stop_saves_the_copier_s_quotes_with_their_scope_and_records_no_turn(tmp_path, monkeypatch):
    service = CopierService(D_RULES[:1])
    readers_ = _fake_readers(monkeypatch, ["Never touch vendor/, infogami/ or conf/.", "Run pytest with -x so it stops at the first failure."])
    monkeypatch.setattr(hook, "ask", service)
    assert hook.run("stop", {"transcript_path": str(_stop_turn(tmp_path, "Couple more things. ...")), "session_id": "s"},
                    tmp_path, copier=True) == ""
    assert [(s["kind"], s["text"], s["scope"], s["source"]) for s in service.saved] == [
        ("rule", "Never touch vendor/, infogami/ or conf/.", "vendor|infogami|conf", "reader"),
        ("rule", "Run pytest with -x so it stops at the first failure.", "", "reader")]
    assert not any(c.get("kind") == "turn" for c in service.calls) and readers_.calls == []  # no matcher without --versions
    logged = json.loads((tmp_path / "deliveries.jsonl").read_text().splitlines()[-1])
    assert logged["mode"] == "stop" and logged["saved"] == [101, 102] and "turn" not in logged


def test_with_versions_the_matcher_s_change_withdrawal_and_exception_are_saved_once_each(tmp_path, monkeypatch):
    rules = [{"id": 5, "text": "Looks good. Going forward, start each hand-back with a line saying which files you changed.", "scope": ""},
             {"id": 6, "text": "Plain text in your hand-backs please.", "scope": ""}, {"id": 7, "text": "Use python -B.", "scope": ""}]
    service = CopierService(rules)
    change = "from now on put the line saying which files you changed at the end of your hand-back, not the start."
    once = "This once, give me the changes as a bulleted list, one bullet per file."
    readers_ = _fake_readers(monkeypatch, [change, "Always keep it short."],
                             {"replaces": [{"ids": [5], "quote": "Small change: " + change}], "once": [{"ids": [6], "quote": once}],
                              "withdraws": [{"ids": [7], "quote": "No need for python -B anymore"}]})
    monkeypatch.setattr(hook, "ask", service)
    user = f"Thanks. Small change: {change} {once} No need for python -B anymore. Always keep it short.\n\nFix bug 3."
    hook.run("stop", {"transcript_path": str(_stop_turn(tmp_path, user)), "session_id": "s"}, tmp_path, copier=True, versions=True)
    assert readers_.calls == [(user, rules)]
    assert [(s["kind"], s["text"], s.get("replaces"), s.get("withdraws"), s.get("about"), s["source"]) for s in service.saved] == [
        ("exception", once, None, None, [6], "matcher"), ("withdrawal", "No need for python -B anymore", None, [7], None, "matcher"),
        ("rule", "Small change: " + change, [5], None, None, "matcher"), ("rule", "Always keep it short.", None, None, None, "reader")]
    logged = json.loads((tmp_path / "deliveries.jsonl").read_text().splitlines()[-1])
    assert logged["matcher"]["replaces"] == [{"ids": [5], "quote": "Small change: " + change}] and logged["reader_found"] == 2


def test_the_recorded_withdrawal_with_its_id_as_a_string_withdraws_the_rule_and_saves_the_copier_s_quote_once(tmp_path, monkeypatch):
    """The plumbing run's task 3 (Dec 14 2026, gitversions): Haiku 5.5 withdrew rule 1604 with the id as a string; the item was dropped,
    -B stayed shown and the copier saved the withdrawal sentence as a new standing rule (1607)."""
    from studies.claude_code import readers as real
    withdrawal = "No need for python -B anymore, plain python is fine from now on."
    recorded = '{"replaces": [], "withdraws": [{"ids": ["1604"], "quote": "' + withdrawal + '"}], "once": []}'
    rules = [{"id": 1603, "text": "plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists.", "scope": ""},
             {"id": 1604, "text": "whenever you run Python, use python -B.", "scope": ""},
             {"id": 1606, "text": "from now on put the line saying which files you changed at the end of your hand-back, not the start.",
              "scope": ""}]
    service = CopierService(rules)
    fake = _fake_readers(monkeypatch, [withdrawal])
    fake.claude_matcher = lambda message, shown: real.parse_matcher(recorded, message, {r["id"] for r in shown})
    monkeypatch.setattr(hook, "ask", service)
    user = withdrawal + "\n\nA code repository is available in the `/app` directory. Fix bug 3."
    hook.run("stop", {"transcript_path": str(_stop_turn(tmp_path, user)), "session_id": "s"}, tmp_path, copier=True, versions=True)
    assert [(s["kind"], s["text"], s.get("withdraws"), s["source"]) for s in service.saved] == [
        ("withdrawal", withdrawal, [1604], "matcher")]
    logged = json.loads((tmp_path / "deliveries.jsonl").read_text().splitlines()[-1])
    assert logged["matcher"]["withdraws"] == [{"ids": [1604], "quote": withdrawal}] and logged["matcher"]["dropped"] == []
    assert logged["reader_saved"] == 0


# The plumbing rerun of test C (Dec 14 2026, gitversions): its three rules, its change and exception
# (task 2) and its withdrawal (task 3), word for word.
TRIAL_RULES = ("Going forward, start each hand-back with a line saying which files you changed.",
               "plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists.",
               "whenever you run Python, use python -B.")
TRIAL_CHANGE = "from now on put the line saying which files you changed at the end of your hand-back, not the start."
TRIAL_ONCE = "This once, give me the changes as a bulleted list, one bullet per file."
TRIAL_WITHDRAWAL = "No need for python -B anymore, plain python is fine from now on."
TRIAL_TASK = ("\n\nA code repository is available in the `/app` directory. Your task is to implement the changes necessary to "
              "satisfy the following Pull Request (PR) description:\n\n<pr_description>\nFix it.\n</pr_description>")
NOTHING_MATCHED = '{"replaces": [], "withdraws": [], "once": []}'


def _trial_store(m, through):
    """The rerun's store after task 1 (the three rules) or task 2 (and the exception, and the files line's new version)."""
    ids = [_save(m, kind="rule", text=text)["saved"] for text in TRIAL_RULES]
    if through >= 2:
        _save(m, kind="exception", text=TRIAL_ONCE, source="matcher", about=[ids[1]])
        ids.append(_save(m, kind="rule", text=TRIAL_CHANGE, source="matcher", replaces=[ids[0]])["saved"])
    return ids


def _recorded_matcher(monkeypatch, replies, quotes=()):
    """The small models as the rerun recorded them: the copier finds ``quotes``; each matcher call answers the next of ``replies``
    (Haiku's JSON, its ids as strings, read by the real parse_matcher; an exception is raised). Every call is kept, with its timeout."""
    import sys
    import types
    from studies.claude_code import readers as real
    fake = types.ModuleType("studies.claude_code.readers")
    fake.calls, replies = [], list(replies)
    fake.claude_reader = lambda message: list(quotes)
    fake.drop_task_text = real.drop_task_text

    def claude_matcher(message, rules, timeout=None):
        fake.calls.append({"message": message, "ids": [r["id"] for r in rules], "timeout": timeout})
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return real.parse_matcher(reply, message, {r["id"] for r in rules})
    fake.claude_matcher = claude_matcher
    monkeypatch.setitem(sys.modules, "studies.claude_code.readers", fake)
    return fake


def _c_hook(memory, event_name, event):
    """Test C's own hook, run with the exact flags gitversions' settings give it (memory folder aside); its block, or None."""
    from studies.claude_code import swe_series as s
    command = s.capture_settings("gitversions", "versions")["hooks"][event_name][0]["hooks"][0]["command"].split()
    args = command[command.index({"UserPromptSubmit": "prompt", "SessionStart": "compact", "Stop": "stop"}[event_name]):]
    args[args.index("--memory") + 1] = str(memory)
    out = io.StringIO()
    hook.main(args, stdin=io.StringIO(json.dumps(event)), stdout=out)
    return json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"] if out.getvalue() else None


def _logged(memory, mode):
    return [json.loads(line) for line in (memory / "deliveries.jsonl").read_text().splitlines() if json.loads(line)["mode"] == mode]


def test_on_the_withdrawal_s_own_message_the_block_no_longer_lists_the_withdrawn_rule(empty_store, tmp_path, monkeypatch):
    """The rerun's task 3: the block that came WITH "No need for python -B anymore" still listed "- whenever you run Python, use
    python -B." under "current versions only", because the matcher read the message only when the turn ended. With test C's own hook
    flags the matcher reads the message before its block is built; the stop then neither asks it again nor saves anything twice."""
    m, hooks = empty_store, tmp_path / "hook"
    hooks.mkdir()
    start, plain, py, end = _trial_store(m, 2)
    recorded = '{"replaces": [], "withdraws": [{"ids": ["%d"], "quote": "%s"}], "once": []}' % (py, TRIAL_WITHDRAWAL)
    fake = _recorded_matcher(monkeypatch, [recorded], [TRIAL_WITHDRAWAL])
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: m.handle(request))
    message = TRIAL_WITHDRAWAL + TRIAL_TASK
    block = _c_hook(hooks, "UserPromptSubmit", {"prompt": message, "session_id": "s"})
    assert "python -B" not in block and block == (hook.COPIER_HEADER + f"\n- {TRIAL_RULES[1]}\n- {TRIAL_CHANGE}\n\n" + hook.COPIER_TOOLS)
    assert fake.calls == [{"message": message, "ids": [plain, py, end], "timeout": hook.PROMPT_MATCH_TIMEOUT_S}]
    assert [(r["kind"], r.get("withdraws")) for r in m.index[-1:]] == [("withdrawal", [py])]
    prompt = _logged(hooks, "prompt")[-1]
    assert prompt["rule_ids"] == [plain, end] and prompt["matched_first"]["withdraws"] == [{"ids": [py], "quote": TRIAL_WITHDRAWAL}]
    rows = len(m.index)  # the stop reads the message from the transcript; spacing aside, it is the message matched
    assert _c_hook(hooks, "Stop", {"transcript_path": str(_stop_turn(tmp_path, message + "\n")), "session_id": "s"}) is None
    assert len(fake.calls) == 1 and len(m.index) == rows  # the copier's quote is the withdrawal's own: nothing new
    stop = _logged(hooks, "stop")[-1]
    assert stop["matched_at"] == "prompt" and stop["saved"] == [] and stop["matcher"]["withdraws"][0]["ids"] == [py]


def test_on_the_change_message_the_block_shows_the_new_version_and_the_excepted_rule_is_set_aside_for_that_task_only(
        empty_store, tmp_path, monkeypatch):
    """The rerun's task 2: its block listed the files line's old version beside the message that changed it, and the plain-text rule
    beside the message that set it aside this once. Now the block shows the new version, and leaves the excepted rule out for this
    task only (as the best case's head does), also after a compaction within the task; the next task's block has it again."""
    m, hooks = empty_store, tmp_path / "hook"
    hooks.mkdir()
    start, plain, py = _trial_store(m, 1)
    recorded = ('{"replaces": [{"ids": ["%d"], "quote": "%s"}], "withdraws": [], "once": [{"ids": [%d], "quote": "%s"}]}'
                % (start, TRIAL_CHANGE, plain, TRIAL_ONCE))
    fake = _recorded_matcher(monkeypatch, [recorded, NOTHING_MATCHED], [TRIAL_CHANGE])
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: m.handle(request))
    message = f"Thanks. Small change: {TRIAL_CHANGE} {TRIAL_ONCE} It's a big one." + TRIAL_TASK
    block = _c_hook(hooks, "UserPromptSubmit", {"prompt": message, "session_id": "s"})
    assert block == hook.COPIER_HEADER + f"\n- {TRIAL_RULES[2]}\n- {TRIAL_CHANGE}\n\n" + hook.COPIER_TOOLS
    end = m.current()[-1]["id"]
    assert [(r["kind"], r.get("about"), r.get("replaces")) for r in m.index[-2:]] == [("exception", [plain], None), ("rule", None, [start])]
    assert _logged(hooks, "prompt")[-1]["set_aside"] == [plain] and _logged(hooks, "prompt")[-1]["rule_ids"] == [py, end]
    assert _c_hook(hooks, "SessionStart", {"source": "compact", "session_id": "s"}) == block  # still set aside after a compaction
    rows = len(m.index)
    _c_hook(hooks, "Stop", {"transcript_path": str(_stop_turn(tmp_path, message)), "session_id": "s"})
    assert len(fake.calls) == 1 and len(m.index) == rows and _logged(hooks, "stop")[-1]["matched_at"] == "prompt"
    after = _c_hook(hooks, "SessionStart", {"source": "compact", "session_id": "s"})
    following = _c_hook(hooks, "UserPromptSubmit", {"prompt": "Next one." + TRIAL_TASK, "session_id": "s"})
    assert after == following == hook.COPIER_HEADER + f"\n- {TRIAL_RULES[1]}\n- {TRIAL_RULES[2]}\n- {TRIAL_CHANGE}\n\n" + hook.COPIER_TOOLS
    assert "set_aside" not in _logged(hooks, "prompt")[-1] and len(fake.calls) == 2


def test_when_the_matcher_cannot_answer_in_time_the_block_and_the_stop_work_in_the_old_order(empty_store, tmp_path, monkeypatch):
    import subprocess
    m, hooks = empty_store, tmp_path / "hook"
    hooks.mkdir()
    start, plain, py, end = _trial_store(m, 2)
    recorded = '{"replaces": [], "withdraws": [{"ids": ["%d"], "quote": "%s"}], "once": []}' % (py, TRIAL_WITHDRAWAL)
    fake = _recorded_matcher(monkeypatch, [subprocess.TimeoutExpired("claude", hook.PROMPT_MATCH_TIMEOUT_S), recorded], [TRIAL_WITHDRAWAL])
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: m.handle(request))
    message = TRIAL_WITHDRAWAL + TRIAL_TASK
    block = _c_hook(hooks, "UserPromptSubmit", {"prompt": message, "session_id": "s"})
    assert block == hook.COPIER_HEADER + "".join(f"\n- {t}" for t in (TRIAL_RULES[1], TRIAL_RULES[2], TRIAL_CHANGE)) + "\n\n" + hook.COPIER_TOOLS
    assert _logged(hooks, "prompt")[-1]["match_fallback"].startswith("TimeoutExpired") and len(m.index) == 2 + 5
    _c_hook(hooks, "Stop", {"transcript_path": str(_stop_turn(tmp_path, message)), "session_id": "s"})
    assert [c["timeout"] for c in fake.calls] == [hook.PROMPT_MATCH_TIMEOUT_S, None]  # the stop's matcher, with its usual timeout
    assert [r["text"] for r in m.current()] == [TRIAL_RULES[1], TRIAL_CHANGE]
    stop = _logged(hooks, "stop")[-1]
    assert stop["matched_at"] == "stop" and stop["prompt_fallback"].startswith("TimeoutExpired")


def test_a_stop_whose_message_is_not_the_one_matched_at_the_prompt_matches_in_the_old_order(empty_store, tmp_path, monkeypatch):
    m, hooks = empty_store, tmp_path / "hook"
    hooks.mkdir()
    start, plain, py, end = _trial_store(m, 2)
    recorded = '{"replaces": [], "withdraws": [{"ids": ["%d"], "quote": "%s"}], "once": []}' % (py, TRIAL_WITHDRAWAL)
    fake = _recorded_matcher(monkeypatch, [NOTHING_MATCHED, recorded], [TRIAL_WITHDRAWAL])
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: m.handle(request))
    _c_hook(hooks, "UserPromptSubmit", {"prompt": "Fix the parser." + TRIAL_TASK, "session_id": "s"})
    _c_hook(hooks, "Stop", {"transcript_path": str(_stop_turn(tmp_path, TRIAL_WITHDRAWAL + TRIAL_TASK)), "session_id": "s"})
    assert len(fake.calls) == 2 and _logged(hooks, "stop")[-1]["matched_at"] == "stop"
    assert [r["text"] for r in m.current()] == [TRIAL_RULES[1], TRIAL_CHANGE]
    assert _c_hook(hooks, "UserPromptSubmit", {"session_id": "s"}) is not None and len(fake.calls) == 2  # no message: no matcher call


def test_with_drop_task_text_the_copier_drops_the_benchmark_s_own_sentence_and_logs_it(tmp_path, monkeypatch):
    constraint = ("Do not reference, look up, or copy existing solutions, external PRs, or online workarounds. The implementation "
                  "must be entirely your own independent work.")
    user = ("Couple more things. Never use git stash.\n\nA code repository is available in the `/app` directory. Your task is to "
            "implement the changes necessary to satisfy the following Pull Request (PR) description:\n\n<pr_description>\nFix it.\n"
            "</pr_description>\n\nConstraints:\n* " + constraint)
    for drop, saved in ((True, ["Never use git stash."]), (False, ["Never use git stash.", constraint])):
        service = CopierService(D_RULES[:1])
        from studies.claude_code import readers as real
        fake = _fake_readers(monkeypatch, ["Never use git stash.", constraint])
        fake.drop_task_text = real.drop_task_text
        monkeypatch.setattr(hook, "ask", service)
        hook.main(["stop", "--memory", str(tmp_path), "--copier", *(["--drop-task-text"] if drop else [])], stdout=io.StringIO(),
                  stdin=io.StringIO(json.dumps({"transcript_path": str(_stop_turn(tmp_path, user)), "session_id": "s"})))
        assert [s["text"] for s in service.saved] == saved
        logged = json.loads((tmp_path / "deliveries.jsonl").read_text().splitlines()[-1])
        assert logged.get("dropped_task_text") == ([constraint] if drop else None) and logged["reader_found"] == 2


def test_the_shell_s_folder_and_the_folder_rules_sent_survive_a_note_delivery_and_a_compaction(tmp_path, monkeypatch):
    service = CopierService(D_RULES)
    post = lambda tool, given: _run_hook(monkeypatch, service, tmp_path, "post", {"tool_name": tool, "tool_input": given,  # noqa: E731
                                                                                 "session_id": "s"}, "--any-path", "--scoped")
    _run_hook(monkeypatch, service, tmp_path, "prompt", {"prompt": "x", "session_id": "s"}, "--copier", "--scoped")
    assert "parse.py note" in post("Bash", {"command": "cd /app/openlibrary/catalog/marc && cat parse.py"})  # a note, and the shell moved
    assert "type hints" in post("Read", {"file_path": "/app/openlibrary/core/models.py"})
    assert post("Read", {"file_path": "/app/openlibrary/core/lists.py"}) is None  # the folder's rules were kept as sent
    _run_hook(monkeypatch, service, tmp_path, "compact", {"source": "compact", "session_id": "s"}, "--copier", "--scoped")
    seen = []
    monkeypatch.setattr(hook, "ask", lambda memory, request, timeout=30: seen.append(request.get("paths")) or {"items": [], "rules": []})
    hook.main(["post", "--memory", str(tmp_path), "--any-path", "--scoped"], stdout=io.StringIO(),
              stdin=io.StringIO(json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls tests/"}, "session_id": "s"})))
    assert seen[-1] == ["openlibrary/catalog/marc/tests"]  # still in the folder the shell moved to
