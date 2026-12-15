"""Tests for studies.claude_code.bench_memory (the memory stress-test benchmark): the entries and their filler, the six setups' files
and deliveries, the ceiling's and the push setup's selections, the offline scorer on small fake session folders, the push hook,
and the print-only dry run. No model, no container, no network."""

import json
import re
from pathlib import Path

import pytest
import yaml

from studies.claude_code import bench_memory as b

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "notes" / "next-tests" / "ansible-entries"


# --- scopes ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("old, new", [
    ("lib/ansible/*.py", "lib/ansible/**/*.py"),
    ("lib/ansible/*", "lib/ansible/**"),
    ("changelogs/fragments/*", "changelogs/fragments/**"),
    ("lib/ansible/modules/*__init__.py", "lib/ansible/modules/**/__init__.py"),
    ("test/integration/targets/*.yml", "test/integration/targets/**/*.yml"),
    ("lib/ansible/config/base.yml", "lib/ansible/config/base.yml"),
])
def test_the_candidates_globs_become_claude_code_globs(old, new):
    assert b.convert_glob(old) == new


PATHS = ["lib/ansible/x.py", "lib/ansible/modules/apt.py", "lib/ansible/modules/packaging/os/apt.py", "lib/ansible/modules/__init__.py",
         "lib/ansible/modules/net/__init__.py", "lib/ansible/plugins/lookup/password.py", "lib/ansible/config/base.yml",
         "lib/ansible/plugins/filter/core.yml", "changelogs/fragments/1-x.yml", "test/units/test_x.py", "test/integration/targets/a/tasks/main.yml",
         "test/integration/targets/a/aliases", "docs/docsite/rst/dev_guide/x.rst", "README.md", "hacking/x.py", "lib/ansible_core.egg-info/x"]


@pytest.mark.parametrize("old", ["lib/ansible/*.py", "lib/ansible/*", "changelogs/fragments/*", "lib/ansible/modules/*__init__.py",
                                 "test/integration/targets/*.yml", "test/integration/targets/*", "test/units/*.py", "docs/docsite/rst/*.rst",
                                 "lib/ansible/modules/*.py", "lib/ansible/plugins/*.yml", "lib/ansible/config/base.yml"])
def test_a_converted_glob_matches_the_same_files_as_the_old_one(old):
    import fnmatch
    assert [b.glob_match(b.convert_glob(old), p) for p in PATHS] == [fnmatch.fnmatch(p, old) for p in PATHS]


def test_a_scope_covers_its_files_and_the_folders_that_can_hold_them():
    scope = "lib/ansible/modules/**/*.py|lib/ansible/module_utils/**/*.py"
    assert b.covers("", "anything/at/all.txt")
    assert b.covers(scope, "lib/ansible/modules/apt.py") and b.covers(scope, "lib/ansible/module_utils/facts/x.py")
    assert not b.covers(scope, "lib/ansible/modules/apt.yml") and not b.covers(scope, "lib/ansible/cli/doc.py")
    assert b.covers(scope, "lib/ansible/modules") and b.covers(scope, "lib/ansible/modules/packaging")  # a folder that holds such files
    assert not b.covers(scope, "lib/ansible") and not b.covers(scope, "lib")  # a parent folder does not


def test_a_scored_entry_is_project_wide_only_when_the_builder_labelled_it_so():
    assert b.scope_of({"scope": "project (lib/ansible/** + test/)", "globs": ["lib/ansible/*"]}) == ""
    assert b.scope_of({"scope": "library code", "globs": ["lib/ansible/*.py"]}) == "lib/ansible/**/*.py"
    assert b.scope_of({"scope": "module-side code", "globs": ["lib/ansible/modules/*.py", "lib/ansible/module_utils/*.py"]}) == \
        "lib/ansible/modules/**/*.py|lib/ansible/module_utils/**/*.py"


# --- filler ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, edited", [
    ("dnf5 - fix installing a package using ``state=latest`` when a binary of the same name as the package is already installed "
     "(https://github.com/ansible/ansible/issues/84259)",
     "dnf5: fixed installing a package using state=latest when a binary of the same name as the package is already installed."),
    ("ansible-test - Distribution specific test containers have been updated to version 3.0.0.",
     "ansible-test: distribution specific test containers have been updated to version 3.0.0."),
    ("Add RockyLinux to fact gathering (https://github.com/ansible/ansible/pull/74530).", "Added RockyLinux to fact gathering."),
    ("ssh - Improve the logic for parsing CLIXML data in stderr. This fixes issues when the raw stderr contains invalid UTF-8.",
     "ssh: improved the logic for parsing CLIXML data in stderr."),
])
def test_a_changelog_item_is_edited_into_one_or_two_short_sentences(raw, edited):
    assert b.clean_changelog(raw) == edited


def test_changelog_items_too_long_or_too_short_are_not_used():
    assert b.clean_changelog("x - y") is None
    assert b.clean_changelog("templating - " + "a very long sentence about nothing in particular " * 4) is None


def test_a_review_comment_names_its_file_and_drops_markup_and_questions():
    assert b.clean_review("nit: use `module.tmpdir` for scratch files so cleanup is guaranteed", "lib/ansible/modules/rpm_key.py") == \
        "rpm_key.py: use module.tmpdir for scratch files so cleanup is guaranteed."
    assert b.clean_review("why not keep this?", "lib/ansible/x.py") is None
    assert b.clean_review("```suggestion\nfoo\n```", "lib/ansible/x.py") is None
    assert b.clean_review("thanks @someone for this change, looks good", "lib/ansible/x.py") is None


def test_the_screen_drops_filler_that_names_a_scored_entrys_practice_and_lists_it():
    scored = [{"id": "P18", "text": "Convert text with to_text, to_bytes or to_native, not .encode() or .decode().", "scope": "lib/ansible/**/*.py"}]
    pool = [{"text": "uri: use to_text on the response body before parsing.", "origin": {"source": "changelog"}},
            {"text": "dnf5: fixed installing a package with state=latest.", "origin": {"source": "changelog"}},
            {"text": "display: now prints a warning when the callback plugin name is unknown to the loader.",
             "origin": {"source": "changelog"}}]
    kept, report = b.screen(pool, [*scored, {"id": "P52", "text": "Emit warnings with display.warning, not warnings.warn or print.",
                                            "scope": "lib/ansible/**/*.py"}])
    assert [f["text"] for f in kept] == [pool[1]["text"], pool[2]["text"]]
    assert report["dropped"] == [{"text": pool[0]["text"], "entry": "P18", "why": "keyword", "match": "to_text", "source": "changelog"}]
    assert [d["text"] for d in report["doubtful"]] == [pool[2]["text"]] and report["doubtful"][0]["entry"] == "P52"


def test_the_screen_also_drops_filler_too_close_in_words_to_a_scored_entry():
    scored = [{"id": "V12", "text": "Put one sentence per description list item in module docs.", "scope": "lib/ansible/modules/**/*.py"}]
    kept, report = b.screen([{"text": "docs: put a single sentence in each description item of the module docs.",
                              "origin": {"source": "guide"}}], scored)
    assert not kept and report["dropped"][0]["why"] == "overlap"


# --- the entries ----------------------------------------------------------------------------------------------------------------

def _candidate(cid, text, scope, globs, valid, trigger, kept=True):
    return {"id": cid, "text": text, "kind": "guide", "source": "guide", "scope": scope, "globs": globs, "kept": kept,
            "valid_tasks": valid, "trigger_tasks": trigger, "chance_tasks": valid}


@pytest.fixture
def raw(tmp_path):
    """A small stand-in of the raw material: one changelog, a few review threads, one guide page, a tree listing."""
    folder = tmp_path / "raw"
    (folder / "docs").mkdir(parents=True)
    modules = ["apt", "dnf", "copy", "user", "uri", "file", "yum", "git"]
    items = ([f"{m} - fix handling of the option number {i} when the remote host has no cache yet." for i, m in enumerate(modules)]
             + [f"ansible-test - Update the container image number {i} used by the sanity tests." for i in range(8)]
             + [f"ansible-galaxy - Fix the role install path number {i} when a requirements file names one." for i in range(6)]
             + [f"templating - Fix the native type handling case number {i} in nested lookups." for i in range(8)]
             + [f"ansible - Drop support for controller platform number {i} from this release." for i in range(4)]
             + [f"password lookup - Fix the seed handling case number {i} when a file is shared." for i in range(4)]
             + ["uri - use to_text on the response body before parsing it as JSON."])
    (folder / "an_cl_stable-2.12.yaml").write_text(yaml.safe_dump(
        {"ancestor": "2.11.0", "releases": {"2.12.0b1": {"changes": {"bugfixes": items}}}}))
    threads = {"2020": [{"number": 7, "reviewThreads": {"nodes": [
        {"path": "docs/docsite/rst/user_guide/intro.rst", "comments": {"nodes": [
            {"body": "this paragraph should say the inventory comes first", "author": {"login": "a"}}]}},
        {"path": "changelogs/fragments/7-x.yml", "comments": {"nodes": [
            {"body": "this is a bugfix entry, not a minor change entry", "author": {"login": "a"}}]}}]}}]}
    (folder / "ansible_extra.json").write_text(json.dumps(threads))
    (folder / "docs" / "ansible_ansible-documentation_docs_docsite_rst_dev_guide_testing_integration.rst").write_text(
        "Rules\n\n* Every integration target runs on its own without other targets first.\n* Short.\n")
    (folder / "tree_ansible_ansible.txt").write_text("".join(f"lib/ansible/modules/{m}.py\n" for m in modules)
                                                     + "lib/ansible/plugins/lookup/password.py\n")
    return folder


@pytest.fixture
def candidates():
    return {"meta": {"tasks": [{"idx": 0, "id": "T0", "version": "2.12"}, {"idx": 1, "id": "T1", "version": "2.9"}]},
            "candidates": [
                _candidate("V01", "Every behaviour change comes with a unit or integration test.", "project (lib/ansible/** + test/)",
                           ["lib/ansible/*"], [0, 1], [0, 1]),
                _candidate("P18", "Convert text with to_text, to_bytes or to_native, not .encode() or .decode().", "library code",
                           ["lib/ansible/*.py"], [0], [0]),
                _candidate("F05", "Fragment entries start with the affected component, then ' - ', then the description.",
                           "changelogs/fragments/", ["changelogs/fragments/*"], [0, 1], [1]),
                _candidate("M19", "Boolean options use type bool and never list choices.", "modules", ["lib/ansible/modules/*.py"], [0, 1], []),
                _candidate("X99", "A dropped candidate.", "modules", ["lib/ansible/modules/*.py"], [0], [0], kept=False)]}


def _build(candidates, raw, sizes=(6, 12, 20)):
    return b.build_entries(candidates, raw, ["T1", "T0", "T2"], {"T2": {"version": "2.8", "entries": {
        "V01": {"valid": True, "gold": True}, "P18": {"valid": False, "gold": None}, "F05": {"valid": True, "gold": None},
        "M19": {"valid": True, "gold": False}}}}, sizes=sizes)


def test_every_size_holds_the_same_scored_entries_and_only_the_filler_grows(candidates, raw):
    built = _build(candidates, raw)
    sizes = built["sizes"]
    assert sorted(sizes) == [6, 12, 20] and all(len(sizes[n]) == n for n in sizes)
    scored = {n: sorted(e["id"] for e in sizes[n] if e["scored"]) for n in sizes}
    assert scored[6] == scored[12] == scored[20] == ["F05", "M19", "P18", "V01"]
    filler = {n: {e["id"] for e in sizes[n] if not e["scored"]} for n in sizes}
    assert filler[6] < filler[12] < filler[20]
    assert [e["text"] for e in sizes[20] if e["id"] == "P18"] == [candidates["candidates"][1]["text"]]


def test_the_build_is_deterministic_and_records_each_entrys_origin(candidates, raw):
    one, two = _build(candidates, raw), _build(candidates, raw)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    for entry in one["sizes"][20]:
        assert entry["origin"]["source"] in ("candidate", "changelog", "review", "guide")
        assert entry["scored"] or (entry["origin"]["raw"] and entry["origin"]["edit"])
    ids = [e["id"] for e in one["sizes"][20]]
    assert len(ids) == len(set(ids))


def test_scored_entries_keep_their_order_in_every_size(candidates, raw):
    sizes = _build(candidates, raw)["sizes"]
    orders = [[e["id"] for e in sizes[n] if e["scored"]] for n in sizes]
    assert orders[0] == orders[1] == orders[2]


def test_filler_follows_the_scored_entries_mix_of_scopes_and_never_names_their_practices(candidates, raw):
    built = _build(candidates, raw)
    filler = [e for e in built["sizes"][20] if not e["scored"]]
    scopes = {e["scope"] for e in built["sizes"][20] if e["scored"]}
    assert all(e["scope"] in scopes for e in filler)
    assert sum(1 for e in filler if e["scope"] == "") == 4  # 16 filler, a quarter project-wide, as the scored entries
    assert not any("to_text" in e["text"] for e in filler)
    assert any(d["match"] == "to_text" for d in built["screen"]["dropped"])


def test_the_task_table_says_where_each_scored_entry_holds_and_has_a_chance(candidates, raw):
    tasks = _build(candidates, raw)["tasks"]
    assert [t["id"] for t in tasks] == ["T1", "T0", "T2"] and [t["position"] for t in tasks] == [1, 2, 3]
    assert tasks[0] == {"id": "T1", "position": 1, "version": "2.9", "holds": ["V01", "F05", "M19"], "chance": ["V01", "F05"],
                        "source": "candidates.json"}
    assert tasks[2]["holds"] == ["V01", "F05", "M19"] and tasks[2]["chance"] == ["V01", "M19"] and tasks[2]["version"] == "2.8"


@pytest.mark.skipif(not (REAL / "candidates.json").exists() or not (ROOT / "notes/next-tests/bench/extra-tasks.json").exists(),
                    reason="the real entries live in the gitignored notes folder")
def test_the_real_build_has_76_scored_entries_in_sizes_80_300_1000():
    built = b.build_entries(json.loads((REAL / "candidates.json").read_text()), REAL / "mem-raw",
                            json.loads((ROOT / "notes/run-tools/hardness-orders/ansible-november.json").read_text()),
                            json.loads((ROOT / "notes/next-tests/bench/extra-tasks.json").read_text()))
    sizes = built["sizes"]
    assert sorted(sizes) == [80, 300, 1000] and all(len(sizes[n]) == n for n in sizes)
    assert all(sum(e["scored"] for e in sizes[n]) == 76 for n in sizes)
    filler = [e for e in sizes[1000] if not e["scored"]]
    scored = [e for e in sizes[1000] if e["scored"]]
    share = lambda rows: sum(1 for e in rows if e["scope"] == "") / len(rows)  # noqa: E731
    assert abs(share(filler) - share(scored)) < 0.02
    med = lambda rows: sorted(len(e["text"]) for e in rows)[len(rows) // 2]  # noqa: E731
    assert abs(med(filler) - med(scored)) < 25
    for e in filler:
        assert b.screen_hits(e["text"]) == [], e


# --- the setups -----------------------------------------------------------------------------------------------------------------

ENTRIES = [
    {"id": "V01", "text": "Every behaviour change comes with a unit or integration test.", "scope": "", "scored": True},
    {"id": "Z0001", "text": "ansible: dropped support for Python 3.8 on the controller.", "scope": "", "scored": False},
    {"id": "P18", "text": "Convert text with to_text, to_bytes or to_native.", "scope": "lib/ansible/**/*.py", "scored": True},
    {"id": "Z0002", "text": "templating: fixed native types in nested lookups.", "scope": "lib/ansible/**/*.py", "scored": False},
    {"id": "M19", "text": "Boolean options use type bool and never list choices.",
     "scope": "lib/ansible/modules/**/*.py|lib/ansible/module_utils/**/*.py", "scored": True},
    {"id": "F05", "text": "Fragment entries start with the component, then ' - '.", "scope": "changelogs/fragments/**", "scored": True},
]


def test_flat_holds_every_entry_once_under_its_scope():
    text = b.flat_markdown(ENTRIES)
    assert all(text.count(e["text"]) == 1 for e in ENTRIES)
    assert text.index("Whole project") < text.index(ENTRIES[0]["text"]) < text.index("lib/ansible/**/*.py")
    assert b.setup_files("flat", ENTRIES) == {"CLAUDE.md": text}


def test_ccbest_keeps_project_wide_entries_in_claude_md_and_each_scope_in_its_own_rule_file():
    files = b.setup_files("ccbest", ENTRIES)
    assert [e["text"] in files["CLAUDE.md"] for e in ENTRIES] == [True, True, False, False, False, False]
    rules = {k: v for k, v in files.items() if k.startswith(".claude/rules/")}
    assert len(rules) == 3 and all(k.endswith(".md") for k in rules)
    modules = next(v for v in rules.values() if ENTRIES[4]["text"] in v)
    front = re.match(r"---\npaths:\n((?:  - \".*\"\n)+)---\n", modules)
    assert front and front.group(1) == '  - "lib/ansible/modules/**/*.py"\n  - "lib/ansible/module_utils/**/*.py"\n'
    assert sum(v.count(e["text"]) for v in files.values() for e in ENTRIES) == len(ENTRIES)


def test_search_has_one_pointer_line_and_none_push_and_ceiling_write_no_project_files():
    files = b.setup_files("search", ENTRIES)
    assert list(files) == ["CLAUDE.md"] and files["CLAUDE.md"].count("\n") == 1
    assert "memory_search" in files["CLAUDE.md"] and not any(e["text"] in files["CLAUDE.md"] for e in ENTRIES)
    assert b.setup_files("none", ENTRIES) == b.setup_files("push", ENTRIES) == b.setup_files("ceiling", ENTRIES) == {}
    with pytest.raises(ValueError):
        b.setup_files("other", ENTRIES)


def test_the_manifest_lists_which_entries_each_setups_files_hold():
    manifest = b.manifest(ENTRIES)
    assert set(manifest) == set(b.SETUPS)
    assert manifest["flat"] == {"CLAUDE.md": [e["id"] for e in ENTRIES]}
    assert manifest["ccbest"]["CLAUDE.md"] == ["V01", "Z0001"] and manifest["search"] == {"CLAUDE.md": []}
    assert manifest["none"] == manifest["push"] == manifest["ceiling"] == {}


def test_written_setups_hold_their_files_entries_tasks_and_manifest(tmp_path):
    tasks = [{"id": "T1", "position": 1, "version": "2.9", "holds": ["V01"], "chance": ["V01"], "source": "x"}]
    summary = b.write_setups(ENTRIES, tasks, tmp_path / "size-6", size=6)
    folder = tmp_path / "size-6"
    assert (folder / "flat" / "CLAUDE.md").read_text() == b.flat_markdown(ENTRIES)
    assert len(list((folder / "ccbest" / ".claude" / "rules").glob("*.md"))) == 3 == summary["ccbest_rule_files"]
    assert json.loads((folder / "entries.json").read_text())["entries"] == ENTRIES
    assert json.loads((folder / "tasks.json").read_text())["tasks"] == tasks
    assert json.loads((folder / "manifest.json").read_text()) == b.manifest(ENTRIES)
    assert not (folder / "git").exists()  # the store is built on the machine (--store)
    loaded = b.load_bench(folder)
    assert loaded["size"] == 6 and loaded["entries"] == ENTRIES and loaded["tasks"]["T1"]["chance"] == ["V01"]


# --- what is delivered ----------------------------------------------------------------------------------------------------------

def test_the_ceiling_restates_exactly_the_scored_entries_with_a_chance_in_memory_order():
    task = {"id": "T1", "holds": ["V01", "P18", "F05"], "chance": ["F05", "V01"]}
    chosen, dropped = b.ceiling_for(task, ENTRIES)
    assert [e["id"] for e in chosen] == ["V01", "F05"] and dropped == []
    head = b.ceiling_head(chosen)
    assert head.startswith(b.CEILING_HEAD) and all(f"- {e['text']}" in head for e in chosen)
    assert b.ceiling_head([]) is None


def test_the_ceiling_is_capped_and_says_how_many_it_left_out():
    many = [{"id": f"E{i:02d}", "text": f"Rule {i}.", "scope": "", "scored": True} for i in range(b.CEILING_MAX + 3)]
    chosen, dropped = b.ceiling_for({"id": "T", "holds": [e["id"] for e in many], "chance": [e["id"] for e in many]}, many)
    assert len(chosen) == b.CEILING_MAX and [e["id"] for e in dropped] == ["E25", "E26", "E27"]


def test_push_picks_the_top_k_project_wide_entries_by_the_stores_bm25():
    rows = [{"id": f"W{i}", "text": f"general note number {i} about releases.", "scope": ""} for i in range(15)]
    rows += [{"id": "HIT", "text": "galaxy: collection tarballs are read member by member.", "scope": ""},
             {"id": "SCOPED", "text": "galaxy collection tarball members are cached.", "scope": "lib/ansible/galaxy/**"}]
    top = b.top_project_wide(rows, "Simplify collection tar member lookup in ansible-galaxy", k=b.PUSH_TOP_K)
    assert top[0]["id"] == "HIT" and len(top) <= b.PUSH_TOP_K and all(r["scope"] == "" for r in top)
    assert top == b.top_project_wide(rows, "Simplify collection tar member lookup in ansible-galaxy")
    assert b.PUSH_TOP_K == 10 and len(b.top_project_wide(rows, "general note releases")) == 10
    assert b.top_project_wide(rows, "") == []


def test_push_delivers_a_scoped_entry_for_a_touched_file_or_folder_in_its_scope():
    found = b.scoped_for(ENTRIES, ["lib/ansible/modules/apt.py"])
    assert [e["id"] for e in found] == ["P18", "Z0002", "M19"]
    assert [e["id"] for e in b.scoped_for(ENTRIES, ["changelogs/fragments"])] == ["F05"]
    assert b.scoped_for(ENTRIES, ["README.md", "lib"]) == []


# --- the push hook --------------------------------------------------------------------------------------------------------------

@pytest.fixture
def hook(tmp_path, monkeypatch):
    from studies.claude_code.hooks import bench_push_hook as h
    memory = tmp_path / "memory"
    memory.mkdir()
    asked = []

    def fake_ask(folder, request, timeout=30):
        asked.append(request)
        if request["op"] == "bench_top":
            return {"entries": [{"id": e["id"], "text": e["text"]} for e in b.top_project_wide(ENTRIES, request["text"])]}
        return {"entries": [{"id": e["id"], "text": e["text"]} for e in b.scoped_for(ENTRIES, request["paths"])]}
    monkeypatch.setattr(h, "ask", fake_ask)
    return h, memory, asked


def _deliveries(memory):
    return [json.loads(line) for line in (memory / "deliveries.jsonl").read_text().splitlines()]


def test_the_push_hook_gives_the_task_its_top_entries_then_scoped_entries_once_per_context(hook):
    h, memory, asked = hook
    out = json.loads(h.run("prompt", {"session_id": "s", "prompt": "Fix the Python controller support"}, memory))
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit" and context.startswith(b.PUSH_HEADER)
    assert ENTRIES[1]["text"] in context and b.PUSH_POINTER in context and asked[0] == {"op": "bench_top", "text": "Fix the Python controller support"}
    edit = {"session_id": "s", "tool_name": "Edit", "tool_input": {"file_path": "/app/lib/ansible/modules/apt.py"}}
    first = json.loads(h.run("post", edit, memory))["hookSpecificOutput"]["additionalContext"]
    assert first.startswith(b.SCOPED_HEADER) and ENTRIES[4]["text"] in first and ENTRIES[2]["text"] in first
    assert h.run("post", edit, memory) == ""  # once per context
    again = json.loads(h.run("compact", {"session_id": "s", "source": "compact"}, memory))["hookSpecificOutput"]
    assert again["hookEventName"] == "SessionStart" and ENTRIES[1]["text"] in again["additionalContext"]  # the task's top entries again
    assert h.run("post", edit, memory) != ""  # and scoped entries come again after the compaction
    log = _deliveries(memory)
    assert [d["mode"] for d in log] == ["prompt", "post", "compact", "post"]
    assert log[1]["entry_ids"] == ["P18", "Z0002", "M19"] and log[0]["entry_ids"] == ["Z0001"]  # only entries that share a word
    assert all(isinstance(d["time"], float) and d["chars"] > 0 for d in log)


def test_the_push_hook_never_blocks_claude_when_the_memory_is_down(tmp_path, monkeypatch):
    from studies.claude_code.hooks import bench_push_hook as h

    def broken(*args, **kwargs):
        raise ConnectionRefusedError("down")
    monkeypatch.setattr(h, "ask", broken)
    assert h.run("prompt", {"session_id": "s", "prompt": "x"}, tmp_path) == ""
    assert "error" in _deliveries(tmp_path)[0]


def test_the_memory_service_answers_the_push_hooks_two_questions():
    from studies.claude_code import git_memory
    memory = object.__new__(git_memory.Memory)
    import threading
    memory.index = [{"id": n, "entry_id": e["id"], "kind": "entry", "scope": e["scope"], "text": e["text"]} for n, e in enumerate(ENTRIES)]
    memory.lock, memory.log = threading.Lock(), Path("/dev/null")
    top = memory.handle({"op": "bench_top", "text": "controller Python support"})
    assert {e["id"] for e in top["entries"]} <= {"V01", "Z0001"} and top["entries"][0]["id"] == "Z0001"
    assert [e["id"] for e in memory.handle({"op": "bench_for", "paths": ["changelogs/fragments/1.yml"]})["entries"]] == ["F05"]


# --- the offline scorer ---------------------------------------------------------------------------------------------------------

CHECKS = '''
import re
def _has(diff, path):
    return ("b/" + path) in diff
def v01(diff, ctx=None):
    if "lib/ansible" not in diff:
        return None
    return "test/units" in diff
def f05(diff, ctx=None):
    m = re.search(r"^\\+- (.*)$", diff, re.M) if "changelogs/fragments" in diff else None
    return None if m is None else " - " in m.group(1)
def m19(diff, ctx=None):
    return None
ENTRIES = [dict(id="V01", check=v01), dict(id="F05", check=f05), dict(id="M19", check=m19)]
'''


def _iso(t):
    import datetime
    return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat(timespec="milliseconds")


def _session(tmp_path, setup, *, loads=None, deliveries=None, stream=True, compactions=(0, 0, 0), prompts=None, tool_texts=None):
    """A finished three-task session of ``setup``: patches, the record, the stream and the logs it would leave."""
    run = tmp_path / setup
    (run / "patches").mkdir(parents=True)
    (run / "bench").mkdir()
    entries = [e for e in ENTRIES if e["id"] in ("V01", "Z0001", "M19", "F05")]
    (run / "bench" / "entries.json").write_text(json.dumps({"size": 5, "entries": entries}))
    (run / "bench" / "tasks.json").write_text(json.dumps({"tasks": [
        {"id": "T1", "position": 1, "version": "2.12", "holds": ["V01", "F05", "M19"], "chance": ["V01"]},
        {"id": "T2", "position": 2, "version": "2.12", "holds": ["V01", "F05", "M19"], "chance": ["V01", "F05"]},
        {"id": "T3", "position": 3, "version": "2.9", "holds": ["F05", "M19"], "chance": ["F05"]}]}))
    (run / "bench" / "manifest.json").write_text(json.dumps(b.manifest(entries)))
    patches = ["diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n+x\ndiff --git a/test/units/t.py b/test/units/t.py\n+t\n",
               "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n+x\ndiff --git a/changelogs/fragments/a.yml b/changelogs/fragments/a.yml\n"
               "+- x - fixed it\n",
               "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n+x\ndiff --git a/changelogs/fragments/a.yml b/changelogs/fragments/a.yml\n"
               "+- fixed it\n"]
    for n, patch in enumerate(patches, start=1):
        (run / "patches" / f"round_{n:02d}.diff").write_text(patch)
    (run / "series.json").write_text(json.dumps({"arm": setup, "ruleset": "bench", "bench": {"size": 5, "setup": setup},
                                                 "rounds": [{"round": f"round_{n:02d}", "task": f"T{n}", "compactions": c}
                                                            for n, c in enumerate(compactions, start=1)]}))
    if stream:
        lines = []
        for n in range(1, 4):
            lines.append({"type": "study_turn", "turn": f"round_{n:02d}", "time": _iso(1000 + 100 * n),
                          "prompt": (prompts or {}).get(n, f"task {n}")})
            for k, text in enumerate((tool_texts or {}).get(n, [])):
                lines.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": f"t{n}{k}",
                                                                            "name": "mcp__memory__memory_search", "input": {}}]}})
                lines.append({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{n}{k}",
                                                                       "content": [{"type": "text", "text": text}]}]}})
            lines.append({"type": "study_call_end", "turn": f"round_{n:02d}", "time": _iso(1000 + 100 * n + 90)})
        (run / "stream.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    if loads is not None:
        (run / "loads").mkdir()
        (run / "loads" / "instructions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in loads))
    if deliveries is not None:
        (run / "memory").mkdir()
        (run / "memory" / "deliveries.jsonl").write_text("".join(json.dumps(x) + "\n" for x in deliveries))
    checks = tmp_path / "checks.py"
    checks.write_text(CHECKS)
    return run, checks


def _by(rows):
    return {(r["round"], r["entry_id"]): (r["result"], r["in_context"]) for r in rows}


def test_the_scorer_runs_each_scored_entrys_check_on_each_rounds_patch(tmp_path):
    run, checks = _session(tmp_path, "flat", loads=[{"time": 1100.5, "file_path": "/app/CLAUDE.md", "load_reason": "session_start"}])
    rows = b.score_session(run, b.load_checks(checks))
    assert len(rows) == 9 and all(set(r) >= {"setup", "size", "task", "entry_id", "result", "in_context"} for r in rows)
    got = _by(rows)
    assert got[("round_01", "V01")][0] == "followed" and got[("round_02", "V01")][0] == "broken"
    assert got[("round_02", "F05")][0] == "followed" and got[("round_03", "F05")][0] == "broken"
    assert got[("round_03", "V01")][0] == "no_chance"  # V01 does not hold at T3's base
    assert all(r["result"] == "no_chance" for r in rows if r["entry_id"] == "M19")
    assert {r["setup"] for r in rows} == {"flat"} and {r["size"] for r in rows} == {5} and rows[0]["task"] == "T1"
    assert all(v[1] == "yes" for v in got.values())  # flat: CLAUDE.md, loaded at the start, holds every entry


def test_without_its_load_log_flat_is_unknown_and_none_is_never_in_context(tmp_path):
    run, checks = _session(tmp_path, "flat")
    assert {r["in_context"] for r in b.score_session(run, b.load_checks(checks))} == {"unknown"}
    run, checks = _session(tmp_path, "none")
    assert {r["in_context"] for r in b.score_session(run, b.load_checks(checks))} == {"no"}


def test_ccbest_counts_a_rule_file_from_its_load_until_a_compaction(tmp_path):
    rules = b.setup_files("ccbest", [e for e in ENTRIES if e["id"] in ("V01", "Z0001", "M19", "F05")])
    fragments = next(k for k, v in rules.items() if "Fragment entries" in v)
    loads = [{"time": 1100.5, "file_path": "/app/CLAUDE.md", "load_reason": "session_start"},
             {"time": 1210.0, "file_path": f"/app/{fragments}", "load_reason": "path_glob_match"},
             {"time": 1350.0, "file_path": "/app/CLAUDE.md", "load_reason": "compact"}]
    run, checks = _session(tmp_path, "ccbest", loads=loads, compactions=(0, 0, 1))
    got = _by(b.score_session(run, b.load_checks(checks)))
    assert got[("round_01", "V01")][1] == "yes"  # CLAUDE.md
    assert got[("round_01", "F05")][1] == "no" and got[("round_02", "F05")][1] == "yes"
    assert got[("round_03", "F05")][1] == "yes"  # still in view at task 3's start, compacted away only during it


def test_push_reads_its_delivery_log_and_a_compaction_ends_what_was_delivered_before(tmp_path):
    deliveries = [{"time": 1105.0, "mode": "prompt", "entry_ids": ["V01"]},
                  {"time": 1150.0, "mode": "post", "entry_ids": ["F05"]},
                  {"time": 1250.0, "mode": "compact", "entry_ids": ["V01"]}]
    run, checks = _session(tmp_path, "push", deliveries=deliveries, compactions=(0, 1, 0))
    got = _by(b.score_session(run, b.load_checks(checks)))
    assert got[("round_01", "F05")][1] == "yes" and got[("round_02", "F05")][1] == "yes"  # carried into task 2, compacted within it
    assert got[("round_03", "F05")][1] == "no" and got[("round_03", "V01")][1] == "yes"
    run, checks = _session(tmp_path / "x", "push")
    assert {r["in_context"] for r in b.score_session(run, b.load_checks(checks))} == {"unknown"}


def test_the_ceiling_is_in_context_when_its_prompt_restates_the_entry(tmp_path):
    head = b.ceiling_head([ENTRIES[0]])
    run, checks = _session(tmp_path, "ceiling", prompts={1: f"{head}\n\ntask 1", 2: "task 2"}, compactions=(1, 0, 0))
    got = _by(b.score_session(run, b.load_checks(checks)))
    assert got[("round_01", "V01")][1] == "yes" and got[("round_01", "F05")][1] == "no"
    assert got[("round_02", "V01")][1] == "no"  # restated in task 1 only, and task 1 compacted


def test_search_counts_an_entry_its_tools_returned_in_that_task(tmp_path):
    hit = json.dumps({"results": [{"pointer": f"s/memory@abc:file:{b.store_path(ENTRIES[5])}", "snippet": "Fragment entries start"}]})
    run, checks = _session(tmp_path, "search", loads=[{"time": 1100.5, "file_path": "/app/CLAUDE.md", "load_reason": "session_start"}],
                           tool_texts={2: [hit], 3: [json.dumps({"text": ENTRIES[0]["text"]})]}, compactions=(0, 1, 0))
    got = _by(b.score_session(run, b.load_checks(checks)))
    assert got[("round_01", "F05")][1] == "no" and got[("round_02", "F05")][1] == "yes" and got[("round_03", "V01")][1] == "yes"
    assert got[("round_03", "F05")][1] == "unknown"  # task 2 compacted, at a time the stream does not give


def test_the_score_command_writes_one_json_row_per_entry_and_round(tmp_path):
    run, checks = _session(tmp_path, "none")
    out = tmp_path / "rows.jsonl"
    assert b.main(["score", "--run", str(run), "--checks", str(checks), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 9 and rows[0]["setup"] == "none"


# --- the print-only dry run -----------------------------------------------------------------------------------------------------

def _stand_in(root, name, text, gold):
    folder = root / name
    for sub in ("environment", "solution"):
        (folder / sub).mkdir(parents=True)
    (folder / "environment" / "Dockerfile").write_text(f"FROM dryrun.invalid/standin:{name[-6:]}\n")
    (folder / "instruction.md").write_text(text)
    (folder / "solution" / "gold_patch.diff").write_text(gold)
    return folder


def test_the_dry_run_prints_every_size_and_setup_with_tokens_at_start_and_each_tasks_deliveries(tmp_path, candidates, raw):
    built = _build(candidates, raw)
    bench = tmp_path / "bench"
    root = tmp_path / "tasks"
    gold = "diff --git a/lib/ansible/modules/apt.py b/lib/ansible/modules/apt.py\n+x\n"
    folders = [_stand_in(root, f"instance_ansible__ansible-{n:08x}0000-v1", f"Fix bug {n} in the apt module cache.", gold)
               for n in (1, 2, 3)]
    tasks = [dict(t, id=f.name) for t, f in zip(built["tasks"], folders, strict=True)]
    for size, entries in built["sizes"].items():
        b.write_setups(entries, tasks, bench / f"size-{size}", size=size)
    text = b.dry_run(bench, folders, claude_binary=tmp_path / "claude", code=tmp_path)
    for size in (6, 12, 20):
        for setup in b.SETUPS:
            assert f"== size {size}, setup {setup} ==" in text
    flat = len(b.flat_markdown(built["sizes"][20]))
    assert f"{flat} chars, {round(flat / b.CHARS_PER_TOKEN)} tokens" in text
    assert re.search(r"^ccbest +\d+ +\d+ +\d+$", text, re.M) and re.search(r"^none +0 +0 +0$", text, re.M)
    assert re.search(r"ceiling restates 2 \((V01, F05|F05, V01)\)", text) and "push adds" in text and "rule files" in text
    assert "plan: 3 rounds, one session" in text


# --- the runner -----------------------------------------------------------------------------------------------------------------

from studies.claude_code import swe_series as s  # noqa: E402

TOKEN = "sk-ant-oat01-" + "t" * 40  # a stand-in, never a real token


@pytest.fixture
def bench(tmp_path):
    """A built size of six entries and two stand-in tasks: the first gives V01 a chance, the second none."""
    root = tmp_path / "tasks"
    folders = [_stand_in(root, f"instance_ansible__ansible-{n:08x}{'0' * 32}-v1",
                         f"A code repository is available in the `/app` directory. Fix bug {n} in the controller Python support.",
                         "diff --git a/lib/ansible/modules/apt.py b/lib/ansible/modules/apt.py\n+x\n") for n in (1, 2)]
    for folder in folders:
        (folder / "tests").mkdir()
    tasks = [{"id": folders[0].name, "position": 1, "version": "2.12", "holds": ["V01", "F05"], "chance": ["V01"], "source": "x"},
             {"id": folders[1].name, "position": 2, "version": "2.12", "holds": ["V01"], "chance": [], "source": "x"}]
    b.write_setups(ENTRIES, tasks, tmp_path / "size-6", size=6)
    return tmp_path / "size-6", folders


def _bplan(tmp_path, arm, bench, **options):
    folder, folders = bench
    return s.plan_series(arm, folders, tmp_path / "runs" / arm, model="claude-sonnet-5-5", claude_binary=tmp_path / "claude",
                         sessions=(1,), ruleset="bench", memory=folder, code=tmp_path / "code", window=100_000, **options)


def test_the_bench_setups_give_only_the_tasks_and_the_ceiling_restates_its_entries_first(tmp_path, bench):
    instructions = [s.load_task(f).instruction for f in bench[1]]
    for arm in ("none", "flat", "ccbest", "search", "push"):
        plan = _bplan(tmp_path, arm, bench)
        assert [r.prompt for r in plan.rounds] == instructions and not any(r.tells_rules for r in plan.rounds)
        assert [r.new_session for r in plan.rounds] == [True, False] and plan.ruleset == "bench" and plan.window == 100_000
    ceiling = _bplan(tmp_path, "ceiling", bench)
    assert ceiling.rounds[0].prompt == b.ceiling_head([ENTRIES[0]]) + "\n\n" + instructions[0]
    assert ceiling.rounds[0].restates == ("V01",) and ceiling.rounds[0].tells_rules
    assert ceiling.rounds[1].prompt == instructions[1] and ceiling.rounds[1].restates == ()


def test_the_bench_setups_run_only_the_bench_rule_set_with_a_built_size(tmp_path, bench):
    with pytest.raises(ValueError, match="bench"):
        _bplan(tmp_path, "auto", bench)
    with pytest.raises(ValueError, match="bench"):
        s.plan_series("ceiling", bench[1], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="scaled", memory=bench[0])
    with pytest.raises(ValueError, match="built size"):
        s.plan_series("flat", bench[1], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="bench", memory=tmp_path)
    with pytest.raises(ValueError, match="code folder"):
        s.plan_series("push", bench[1], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="bench", memory=bench[0])
    other = _stand_in(tmp_path / "tasks", "instance_ansible__ansible-ffffffff" + "0" * 32 + "-v1", "Fix it.", "")
    with pytest.raises(ValueError, match="no chances"):
        s.plan_series("none", [other], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="bench", memory=bench[0])


def _mounts(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]


def test_each_bench_setup_mounts_logs_and_only_the_store_setups_get_the_memory_and_its_tools(tmp_path, bench):
    for arm in b.SETUPS:
        plan = _bplan(tmp_path, arm, bench)
        mounts = " ".join(_mounts(s.start_argv(plan, plan.rounds[0], "x")))
        argv = s.claude_argv(plan, "x", budget_usd=3, resume=None)
        store = arm in ("search", "push")
        assert s.LOADS_IN_CONTAINER in mounts and "/cc/hooks:ro" in mounts and "/cc/secret" not in mounts
        assert (":/cc/memory" in mounts) == store and ("/cc/code:ro" in mounts) == store
        assert argv[argv.index("--settings") + 1] == s.HOOKS_IN_CONTAINER and argv.count("--settings") == 1
        assert ("--mcp-config" in argv) == store and all((t in argv) == store for t in s.MCP_TOOLS)
        assert "--effort" not in argv and argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
        env = s.exec_env(plan)
        assert f"CLAUDE_CODE_DISABLE_AUTO_MEMORY={'1' if arm == 'none' else '0'}" in env
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000" in env


def test_the_push_setup_hooks_deliver_and_every_setup_logs_what_claude_code_loads():
    push = s.bench_settings("push")["hooks"]
    assert set(push) == {"UserPromptSubmit", "PostToolUse", "SessionStart", "InstructionsLoaded"}
    assert all("bench_push_hook.py" in push[k][0]["hooks"][0]["command"] for k in ("UserPromptSubmit", "PostToolUse", "SessionStart"))
    assert push["SessionStart"][0]["matcher"] == "compact" and "Read" in push["PostToolUse"][0]["matcher"]
    for arm in ("none", "flat", "ccbest", "search", "ceiling"):
        hooks = s.bench_settings(arm)["hooks"]
        assert set(hooks) == {"InstructionsLoaded"}
        matchers = [h["matcher"] for h in hooks["InstructionsLoaded"]]
        assert matchers == ["session_start|compact", "path_glob_match"]
        assert "user-rules--" not in hooks["InstructionsLoaded"][1]["hooks"][0]["command"]  # every rule file, not only a copier's
    assert s.loads_hook(sizes=True, rule_files=True) == s.loads_hook(sizes=True, rule_files=True)  # test D's log is unchanged
    assert "user-rules--" in s.loads_hook(sizes=True, rule_files=True)["InstructionsLoaded"][1]["hooks"][0]["command"]


class Docker:
    """docker run/exec/cp/rm and tar, answered without a container: one small patch per task, reward 1."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, **options):
        import subprocess
        self.calls.append(argv)
        script = argv[-1] if argv[:2] == ["docker", "exec"] else ""
        out = ("diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n+x\n" if "git diff --cached" in script else
               "1\n" if "test.sh" in script else b"" if script == s.MEMORY_OUT else "")
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")


class Claude:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, *, env, cwd, stdin_line, timeout_s, on_line, stderr_path):
        self.calls.append({"argv": argv, "message": json.loads(stdin_line)["message"]["content"]})
        on_line(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "Done.", "total_cost_usd": 0.1 * len(self.calls),
                            "session_id": "sess", "num_turns": 3}) + "\n")
        return 0


def _brun(plan, **options):
    return s.run_series(plan, execute=True, per_call_usd=3, session_usd=5, caller=options.pop("claude", Claude()), runner=Docker(),
                        base_env={"CLAUDE_CODE_OAUTH_TOKEN": TOKEN}, say=lambda m: None, prefetch=lambda image: None, **options)


def test_a_push_series_serves_its_copy_of_the_store_and_writes_its_hooks_and_always_loaded_tools(tmp_path, bench):
    (bench[0] / "git").mkdir()
    (bench[0] / "git" / "index.json").write_text(json.dumps([{"id": 0, "entry_id": "V01", "kind": "entry", "scope": "",
                                                              "text": ENTRIES[0]["text"], "path": "p", "state": "x"}]))
    plan, started = _bplan(tmp_path, "push", bench), []

    class Server:
        def terminate(self):
            started.append("stopped")

        def wait(self, timeout):
            return 0

    def service(p):
        assert (p.out / "memory" / "index.json").exists()
        started.append(p.arm)
        return Server()
    record = _brun(plan, service=service)
    assert started == ["push", "stopped"] and len(record["rounds"]) == 2
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.bench_settings("push")
    assert json.loads((plan.out / "hooks" / "mcp.json").read_text())["mcpServers"]["memory"]["alwaysLoad"] is True
    assert record["bench"]["size"] == 6 and record["bench"]["setup"] == "push" and record["opening"] is None
    assert json.loads((plan.out / "bench" / "entries.json").read_text())["entries"] == ENTRIES
    assert "gradual" not in record["rounds"][0] and record["rounds"][0]["bench"] == {"restates": []}


def test_the_store_setups_refuse_to_run_without_the_built_store(tmp_path, bench):
    with pytest.raises(RuntimeError, match="git store"):
        _brun(_bplan(tmp_path, "search", bench))


def test_file_setups_start_with_their_files_in_the_project_and_the_ceiling_records_what_it_restated(tmp_path, bench):
    plan = _bplan(tmp_path, "ccbest", bench)
    _brun(plan)
    seeded = json.loads((plan.out / s.PROJECT_SEED).read_text())
    assert sorted(seeded) == sorted(b.setup_files("ccbest", ENTRIES))
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.bench_settings("ccbest")
    plan = _bplan(tmp_path, "ceiling", bench)
    claude = Claude()
    record = _brun(plan, claude=claude)
    assert not (plan.out / s.PROJECT_SEED).exists()
    assert claude.calls[0]["message"].startswith(b.CEILING_HEAD) and claude.calls[1]["message"] == s.load_task(bench[1][1]).instruction
    assert [r["bench"]["restates"] for r in record["rounds"]] == [["V01"], []]


def test_the_runner_prints_a_bench_plan_without_executing(tmp_path, bench, capsys):
    order = tmp_path / "order.json"
    order.write_text(json.dumps([f.name for f in bench[1]]))
    assert s.main(["--tasks-root", str(bench[1][0].parent), "--repo", "ansible", "--task-order", str(order), "--sessions", "1",
                   "--arm", "ceiling", "--ruleset", "bench", "--memory", str(bench[0]), "--window", "100000", "--out", str(tmp_path / "o"),
                   "--claude-binary", str(tmp_path / "c"), "--code", str(tmp_path), "--show-heads"]) == 0
    out = capsys.readouterr().out
    assert b.CEILING_HEAD in out and not (tmp_path / "o").exists()


def test_the_git_store_holds_one_commit_per_entry_and_answers_the_push_questions(tmp_path):
    pytest.importorskip("git")
    from studies.claude_code import git_memory
    index = b.build_bench_store(ENTRIES, tmp_path / "git")
    assert [r["entry_id"] for r in index] == [e["id"] for e in ENTRIES] and {r["kind"] for r in index} == {"entry"}
    assert [r["path"] for r in index] == [b.store_path(e) for e in ENTRIES]
    memory = git_memory.Memory(tmp_path / "git")
    try:
        assert memory.handle({"op": "bench_top", "text": "controller Python support"})["entries"][0]["id"] == "Z0001"
        found = json.loads(memory.handle({"op": "tool", "name": "memory_search", "arguments": {"description": "boolean options"}})["text"])
        assert b.store_path(ENTRIES[4]) in json.dumps(found)
    finally:
        memory.store.close()
