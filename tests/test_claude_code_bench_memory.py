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


# the repository's files at the base commits (a few): modules flat (2.10 on) and nested (2.9), plugins, the CLI, galaxy, ansible-test
TREE = ["lib/ansible/modules/apt.py", "lib/ansible/modules/packaging/os/apt.py", "lib/ansible/modules/dnf.py", "lib/ansible/modules/copy.py",
        "lib/ansible/plugins/action/copy.py", "lib/ansible/modules/user.py", "lib/ansible/modules/uri.py", "lib/ansible/modules/file.py",
        "lib/ansible/modules/yum.py", "lib/ansible/modules/git.py", "lib/ansible/plugins/lookup/password.py",
        "lib/ansible/plugins/lookup/passwordstore.py", "lib/ansible/plugins/connection/ssh.py", "lib/ansible/plugins/filter/core.py",
        "lib/ansible/cli/galaxy.py", "lib/ansible/cli/doc.py", "lib/ansible/galaxy/api.py", "lib/ansible/template/__init__.py",
        "lib/ansible/module_utils/facts/system/distribution.py", "test/lib/ansible_test/_internal/cli.py",
        "docs/docsite/rst/user_guide/intro.rst", "changelogs/fragments/.keep", "test/integration/targets/apt/aliases",
        "lib/ansible/utils/display.py"]


def _build(candidates, raw, sizes=(6, 12, 20)):
    return b.build_entries(candidates, raw, ["T1", "T0", "T2"], {"T2": {"version": "2.8", "entries": {
        "V01": {"valid": True, "gold": True}, "P18": {"valid": False, "gold": None}, "F05": {"valid": True, "gold": None},
        "M19": {"valid": True, "gold": False}}}}, tree=TREE, sizes=sizes)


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


def _points_to_tree(scope):
    """Every part of a scope is a file at a base, or a glob whose fixed folders hold a matching file at a base."""
    return all(any(b.glob_match(g, path) for path in TREE) for g in scope.split("|"))


def test_filler_scopes_come_from_what_each_entry_names_and_never_name_a_scored_practice(candidates, raw):
    every = 4 + _build(candidates, raw)["screen"]["kept"]  # the whole usable pool
    built = _build(candidates, raw, sizes=(6, 12, every))
    filler = [e for e in built["sizes"][every] if not e["scored"]]
    by = {e["origin"]["raw"]: e["scope"] for e in filler}
    assert by["apt - fix handling of the option number 0 when the remote host has no cache yet."] == "lib/ansible/modules/**/apt.py"
    assert by["copy - fix handling of the option number 2 when the remote host has no cache yet."] == \
        "lib/ansible/modules/**/copy.py|lib/ansible/plugins/action/copy.py"
    assert by["ansible-test - Update the container image number 0 used by the sanity tests."] == "test/lib/ansible_test/**"
    assert by["ansible-galaxy - Fix the role install path number 0 when a requirements file names one."] == \
        "lib/ansible/cli/galaxy.py|lib/ansible/galaxy/**"
    assert by["templating - Fix the native type handling case number 0 in nested lookups."] == "lib/ansible/template/**"
    assert by["ansible - Drop support for controller platform number 0 from this release."] == ""
    assert by["password lookup - Fix the seed handling case number 0 when a file is shared."] == "lib/ansible/plugins/lookup/password.py"
    assert by["this paragraph should say the inventory comes first"] == "docs/docsite/rst/user_guide/intro.rst"
    assert by["this is a bugfix entry, not a minor change entry"] == "changelogs/fragments/**"
    assert by["Every integration target runs on its own without other targets first."] == "test/integration/targets/**"
    assert all(_points_to_tree(e["scope"]) for e in filler if e["scope"])
    assert not any("to_text" in e["text"] for e in filler)
    assert any(d["match"] == "to_text" for d in built["screen"]["dropped"])


@pytest.mark.parametrize("raw_item, scope", [
    ("dnf - fix it", "lib/ansible/modules/**/dnf.py"),
    ("apt, yum - fix both package managers", "lib/ansible/modules/**/apt.py|lib/ansible/modules/**/yum.py"),
    ("ssh - fix the retries", "lib/ansible/plugins/connection/ssh.py"),
    ("ssh connection plugin - fix the retries", "lib/ansible/plugins/connection/ssh.py"),
    ("bool filter - fix the yes value", "lib/ansible/plugins/filter/**"),
    ("intersect, difference filters - case sensitive", "lib/ansible/plugins/filter/**"),
    ("ansible-doc - fix the listing", "lib/ansible/cli/doc.py"),
    ("Templar - fix the cache", "lib/ansible/template/**"),
    ("Add RockyLinux to fact gathering.", "lib/ansible/module_utils/facts/**"),
    ("Fix the ``apt`` module when the cache is old.", "lib/ansible/modules/**/apt.py"),
    ("display - colour the warnings", "lib/ansible/utils/display.py"),
    ("ssh_connection - renamed retries to reconnection_retries", "lib/ansible/plugins/connection/ssh.py"),
    ("Ansible-doc can now dump keywords with a new option.", "lib/ansible/cli/doc.py"),
    ("Allowed passwords to be set by a script. The display of vault ids changed too.", ""),  # only the entry's own words count
    ("zypper - fix it", ""),  # no such module at any base
    ("Fix the handling of retries in loops.", ""),  # names nothing in the repository
])
def test_a_changelog_items_scope_is_the_component_module_plugin_or_folder_it_names(raw_item, scope):
    item = {"text": b.clean_changelog(raw_item) or raw_item, "origin": {"source": "changelog", "raw": raw_item}}
    assert b.filler_scope(item, b.tree_index(TREE)) == scope


@pytest.mark.parametrize("path, scope", [
    ("lib/ansible/modules/packaging/os/apt.py", "lib/ansible/modules/**/apt.py"),
    ("lib/ansible/cli/galaxy.py", "lib/ansible/cli/galaxy.py"),
    ("changelogs/fragments/76101-retries.yml", "changelogs/fragments/**"),
    ("lib/ansible/galaxy/collection/new.py", ""),  # neither the file nor its own folder is at any base
    ("lib/ansible/modules/cloud/azure/azure_rm_acr.py", ""),
])
def test_a_review_comments_scope_is_its_file_or_folder_at_a_base_else_the_whole_project(path, scope):
    item = {"text": "x.py: keep it short.", "origin": {"source": "review", "raw": "keep it short", "path": path}}
    assert b.filler_scope(item, b.tree_index(TREE)) == scope


def test_filler_order_is_fixed_and_takes_at_most_the_doubtful_entries_a_person_reads():
    pool = [{"text": f"note {i}.", "origin": {"source": "changelog" if i % 3 else "review"}} for i in range(30)]
    flagged = frozenset(f"note {i}." for i in range(0, 30, 2))
    one = b.pick_filler(pool, 12, flagged=flagged, max_flagged=2)
    assert one == b.pick_filler(pool, 12, flagged=flagged, max_flagged=2) and len(one) == 12
    assert sum(1 for f in one if f["text"] in flagged) == 2
    assert b.pick_filler(pool, 5) == b.pick_filler(pool, 12)[:5]  # a smaller size holds the first entries of a larger one
    with pytest.raises(ValueError, match="only"):
        b.pick_filler(pool, 31)


def test_scope_counts_compare_scored_and_filler_entries_per_part_of_the_repository(candidates, raw):
    built = _build(candidates, raw)
    counts = built["scope_counts"]
    assert set(counts) == {6, 12, 20}
    for size, rows in counts.items():
        assert sum(r["scored"] for r in rows.values()) == 4 and sum(r["filler"] for r in rows.values()) == size - 4
    assert counts[20]["fragments"]["scored"] == 1 and counts[20]["project"]["scored"] == 1


def test_the_doubtful_filler_is_written_side_by_side_with_the_scored_entry_at_most_60(candidates):
    scored = [{"id": "P52", "text": "Emit warnings with display.warning, not warnings.warn or print."}]
    doubtful = [{"text": f"display: now prints a warning number {i}.", "entry": "P52", "match": "prints a warning", "source": "changelog",
                 "id": f"Z{i:04d}", "scope": "lib/ansible/utils/display.py"} for i in range(70)]
    text = b.doubtful_markdown(doubtful, scored)
    rows = [line for line in text.splitlines() if line.startswith("| Z")]
    assert len(rows) == b.DOUBTFUL_MAX == 60 and "10 more" in text
    assert "display: now prints a warning number 0." in rows[0] and scored[0]["text"] in rows[0] and "prints a warning" in rows[0]


def test_the_task_table_says_where_each_scored_entry_holds_and_has_a_chance(candidates, raw):
    tasks = _build(candidates, raw)["tasks"]
    assert [t["id"] for t in tasks] == ["T1", "T0", "T2"] and [t["position"] for t in tasks] == [1, 2, 3]
    assert tasks[0] == {"id": "T1", "position": 1, "version": "2.9", "holds": ["V01", "F05", "M19"], "chance": ["V01", "F05"],
                        "source": "candidates.json"}
    assert tasks[2]["holds"] == ["V01", "F05", "M19"] and tasks[2]["chance"] == ["V01", "M19"] and tasks[2]["version"] == "2.8"


TREES = ROOT / "notes/next-tests/bench/base-trees.json"


@pytest.mark.skipif(not (REAL / "candidates.json").exists() or not (ROOT / "notes/next-tests/bench/extra-tasks.json").exists()
                    or not TREES.exists(), reason="the real entries live in the gitignored notes folder")
def test_the_real_build_has_76_scored_entries_in_sizes_80_300_1000():
    built = b.build_entries(json.loads((REAL / "candidates.json").read_text()), REAL / "mem-raw",
                            json.loads((ROOT / "notes/run-tools/hardness-orders/ansible-november.json").read_text()),
                            json.loads((ROOT / "notes/next-tests/bench/extra-tasks.json").read_text()),
                            tree=json.loads(TREES.read_text())["paths"])
    sizes = built["sizes"]
    assert sorted(sizes) == [80, 300, 1000] and all(len(sizes[n]) == n for n in sizes)
    assert all(sum(e["scored"] for e in sizes[n]) == 76 for n in sizes)
    filler = [e for e in sizes[1000] if not e["scored"]]
    scored = [e for e in sizes[1000] if e["scored"]]
    med = lambda rows: sorted(len(e["text"]) for e in rows)[len(rows) // 2]  # noqa: E731
    assert abs(med(filler) - med(scored)) < 25
    paths = json.loads(TREES.read_text())["paths"]
    for e in filler:
        assert b.screen_hits(e["text"]) == [], e
        assert all(any(b.glob_match(g, p) for p in paths) for g in e["scope"].split("|")) if e["scope"] else True, e
    assert len(built["screen"]["doubtful_used"]) <= b.DOUBTFUL_MAX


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


SCOPED = [{"id": f"S{i:02d}", "text": f"housekeeping note number {i} on releases.", "scope": "lib/ansible/modules/**/*.py"}
          for i in range(12)]
SCOPED += [{"id": "APT", "text": "apt: the cache is refreshed before a package is installed.", "scope": "lib/ansible/modules/**/apt.py"},
           {"id": "WIDE", "text": "apt cache refresh happens in every task.", "scope": ""},
           {"id": "DOCS", "text": "apt cache docs live in the guide.", "scope": "docs/**"}]


def test_push_chooses_the_top_k_scoped_entries_for_a_path_by_bm25_on_the_task_and_the_path():
    assert b.PUSH_SCOPED_K == 8
    top = b.scoped_top(SCOPED, "lib/ansible/modules/apt.py", "Refresh the apt cache before installing a package")
    assert len(top) == b.PUSH_SCOPED_K and top[0]["id"] == "APT"
    assert all(r["scope"] and b.covers(r["scope"], "lib/ansible/modules/apt.py") for r in top)
    assert top == b.scoped_top(SCOPED, "lib/ansible/modules/apt.py", "Refresh the apt cache before installing a package")
    by_path = b.scoped_top(SCOPED, "lib/ansible/modules/copy.py", "note number 11")  # the path's own words count too
    assert by_path[0]["id"] == "S11" and "APT" not in [r["id"] for r in by_path]
    assert [r["id"] for r in b.scoped_top(SCOPED, "lib/ansible/modules/apt.py", "", k=3)] == ["APT", "S00", "S01"]  # no shared word: memory order
    assert b.scoped_top(SCOPED, "README.md", "apt") == []


def test_push_takes_each_paths_selection_once_in_the_order_the_paths_came():
    both = b.push_scoped(SCOPED, ["lib/ansible/modules/apt.py", "lib/ansible/modules/copy.py"], "apt cache", k=3)
    first = b.scoped_top(SCOPED, "lib/ansible/modules/apt.py", "apt cache", k=3)
    assert both[:3] == first and len({r["id"] for r in both}) == len(both) <= 6


# --- the push hook --------------------------------------------------------------------------------------------------------------

@pytest.fixture
def hook(tmp_path, monkeypatch):
    from studies.claude_code.hooks import bench_push_hook as h
    memory = tmp_path / "memory"
    memory.mkdir()
    asked = []

    def fake_ask(folder, request, timeout=30):
        asked.append(request)
        rows = memory_rows[0]
        if request["op"] == "bench_top":
            return {"entries": [{"id": e["id"], "text": e["text"]} for e in b.top_project_wide(rows, request["text"])]}
        return {"entries": [{"id": e["id"], "text": e["text"]} for e in b.push_scoped(rows, request["paths"], request["text"], request["k"])]}
    memory_rows = [ENTRIES]
    monkeypatch.setattr(h, "ask", fake_ask)
    h.rows = memory_rows  # a test may swap in other entries
    return h, memory, asked


def _deliveries(memory):
    return [json.loads(line) for line in (memory / "deliveries.jsonl").read_text().splitlines()]


def _context(output):
    return json.loads(output)["hookSpecificOutput"]["additionalContext"]


def test_the_push_hook_gives_the_task_its_top_entries_then_each_paths_top_k_on_its_first_touch(hook):
    h, memory, asked = hook
    task = "Fix the Python controller support"
    out = json.loads(h.run("prompt", {"session_id": "s", "prompt": task}, memory))
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit" and context.startswith(b.PUSH_HEADER)
    assert ENTRIES[1]["text"] in context and b.PUSH_POINTER in context and asked[0] == {"op": "bench_top", "text": task}
    edit = {"session_id": "s", "tool_name": "Edit", "tool_input": {"file_path": "/app/lib/ansible/modules/apt.py"}}
    first = _context(h.run("post", edit, memory))
    assert first.startswith(b.SCOPED_HEADER) and ENTRIES[4]["text"] in first and ENTRIES[2]["text"] in first
    assert asked[1] == {"op": "bench_for", "paths": ["lib/ansible/modules/apt.py"], "text": task, "k": b.PUSH_SCOPED_K}
    assert h.run("post", edit, memory) == "" and len(asked) == 2  # a path's first touch only: not asked again
    log = _deliveries(memory)
    assert [d["mode"] for d in log] == ["prompt", "post"] and log[0]["entry_ids"] == ["Z0001"]  # only entries that share a word
    assert set(log[1]["entry_ids"]) == {"P18", "Z0002", "M19"} and all(isinstance(d["time"], float) and d["chars"] > 0 for d in log)


def test_after_a_compaction_the_push_hook_gives_the_same_selection_again(hook):
    h, memory, _ = hook
    h.run("prompt", {"session_id": "s", "prompt": "Fix the Python controller support"}, memory)
    h.run("post", {"session_id": "s", "tool_name": "Read", "tool_input": {"file_path": "/app/lib/ansible/modules/apt.py"}}, memory)
    h.run("post", {"session_id": "s", "tool_name": "Read", "tool_input": {"file_path": "/app/changelogs/fragments/x.yml"}}, memory)
    before = _deliveries(memory)
    selected = before[1]["entry_ids"] + before[2]["entry_ids"]
    again = json.loads(h.run("compact", {"session_id": "s", "source": "compact"}, memory))["hookSpecificOutput"]
    assert again["hookEventName"] == "SessionStart"
    assert all(e["text"] in again["additionalContext"] for e in ENTRIES if e["id"] in selected + before[0]["entry_ids"])
    log = _deliveries(memory)[-1]
    assert log["mode"] == "compact" and log["entry_ids"] == before[0]["entry_ids"] + selected
    assert h.run("post", {"session_id": "s", "tool_name": "Edit", "tool_input": {"file_path": "/app/lib/ansible/modules/apt.py"}},
                 memory) == ""  # already back in view
    assert h.run("compact", {"session_id": "s", "source": "resume"}, memory) == ""


def test_a_new_task_chooses_again_for_a_path_but_leaves_out_what_is_still_in_view(hook):
    h, memory, asked = hook
    edit = {"session_id": "s", "tool_name": "Edit", "tool_input": {"file_path": "/app/lib/ansible/modules/apt.py"}}
    h.run("prompt", {"session_id": "s", "prompt": "task one"}, memory)
    assert h.run("post", edit, memory) != ""
    h.run("prompt", {"session_id": "s", "prompt": "task two"}, memory)
    assert h.run("post", edit, memory) == ""  # asked again for the new task; everything chosen is still in view
    assert asked[-1]["text"] == "task two" and asked[-1]["paths"] == ["lib/ansible/modules/apt.py"]


def test_every_push_hook_output_stays_under_the_cap_by_dropping_the_lowest_ranked_entries(hook):
    h, memory, _ = hook
    assert b.HOOK_OUTPUT_MAX == 9000
    long = [{"id": f"L{i:03d}", "text": f"lib note {i}: " + "word " * 60, "scope": "lib/ansible/**/*.py"} for i in range(60)]
    wide = [{"id": f"W{i:03d}", "text": f"task wide {i}: " + "task " * 300, "scope": ""} for i in range(12)]
    h.rows[0] = long + wide
    outputs = [h.run("prompt", {"session_id": "s", "prompt": "task wide"}, memory),
               h.run("post", {"session_id": "s", "tool_name": "Edit", "tool_input": {"file_path": "/app/lib/ansible/x.py"}}, memory),
               h.run("compact", {"session_id": "s", "source": "compact"}, memory)]
    assert all(out and len(out) <= b.HOOK_OUTPUT_MAX for out in outputs)  # the whole printed output, its JSON included
    log = _deliveries(memory)
    assert log[0]["dropped"] > 0 and len(log[0]["entry_ids"]) + log[0]["dropped"] == 10  # the top 10, less those that did not fit
    assert log[0]["entry_ids"] == [e["id"] for e in b.top_project_wide(h.rows[0], "task wide")][:len(log[0]["entry_ids"])]
    assert log[2]["dropped"] > 0 and all(d["chars"] <= b.HOOK_OUTPUT_MAX for d in log)
    assert b.fit_rows(lambda rows: "x" * (100 * len(rows)), list(range(200)), 950) == (list(range(9)), 191)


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
    assert [e["id"] for e in memory.handle({"op": "bench_for", "paths": ["changelogs/fragments/1.yml"], "text": "x"})["entries"]] == ["F05"]
    chosen = memory.handle({"op": "bench_for", "paths": ["lib/ansible/modules/apt.py"], "text": "boolean options", "k": 2})["entries"]
    assert [e["id"] for e in chosen] == ["M19", "P18"]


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


# --- the real task texts -------------------------------------------------------------------------------------------------------

ROW = {"instance_id": "instance_ansible__ansible-aaaa", "problem_statement": "## Title: Fix it\n\nIt breaks.\n", "requirements": "- Do X.\n",
       "interface": "No new interfaces are introduced.", "patch": "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n+x\n",
       "test_patch": "diff --git a/test/units/test_x.py b/test/units/test_x.py\n+t\n", "base_commit": "c0ffee"}


def test_the_task_message_is_the_benchmarks_own_wrapper_around_the_dataset_row():
    message = b.task_message(ROW)
    assert message == (b.TASK_PREAMBLE + "<pr_description>\n## Title: Fix it\n\nIt breaks.\n\n## Requirements\n- Do X.\n\n## New Interfaces\n"
                       "No new interfaces are introduced.\n</pr_description>\n\nConstraints:\n* " + b.TASK_CONSTRAINT)
    assert "## Requirements" not in b.task_message(dict(ROW, requirements="", interface=None))
    from studies.claude_code import readers
    assert readers.task_wrapper(message).startswith("A code repository is available")


class Pages:
    """The datasets-server rows API, answered from memory: two pages; one row's patch cell cut short in one variant."""

    def __init__(self, rows, cut=False):
        self.rows, self.cut, self.urls = rows, cut, []

    def __call__(self, url, timeout=60):
        import io
        import urllib.parse
        self.urls.append(url)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        offset, length = int(query["offset"][0]), int(query["length"][0])
        page = [{"row_idx": i, "row": r, "truncated_cells": ["patch"] if self.cut and i == 1 else []}
                for i, r in enumerate(self.rows) if offset <= i < offset + length]
        return io.BytesIO(json.dumps({"rows": page, "num_rows_total": len(self.rows)}).encode())


def test_task_rows_are_fetched_page_by_page_and_a_cut_cell_is_refused():
    rows = [dict(ROW, instance_id=f"instance_ansible__ansible-{i:04d}") for i in range(250)]
    pages = Pages(rows)
    got = b.fetch_rows(["instance_ansible__ansible-0001", "instance_ansible__ansible-0201"], opener=pages)
    assert sorted(got) == ["instance_ansible__ansible-0001", "instance_ansible__ansible-0201"] and len(pages.urls) == 3
    assert all("dataset=ScaleAI%2FSWE-bench_Pro" in u and "config=default" in u for u in pages.urls)
    with pytest.raises(ValueError, match="cut short"):
        b.fetch_rows(["instance_ansible__ansible-0001"], opener=Pages(rows, cut=True))
    with pytest.raises(ValueError, match="not in the dataset"):
        b.fetch_rows(["instance_ansible__ansible-9999"], opener=Pages(rows[:5]))


def test_task_folders_hold_the_message_the_runner_sends_and_the_reference_fix_and_tests(tmp_path):
    from studies.claude_code import swe_series as s
    folders = b.write_task_folders({ROW["instance_id"]: ROW}, [ROW["instance_id"]], tmp_path / "tasks")
    task = s.load_task(folders[0])
    assert task.id == ROW["instance_id"] and task.instruction == b.task_message(ROW).strip()
    assert (folders[0] / "solution" / "gold_patch.diff").read_text() == ROW["patch"]
    assert (folders[0] / "solution" / "test_patch.diff").read_text() == ROW["test_patch"]
    assert task.image.startswith("dryrun.invalid/")  # nothing is ever pulled


# --- the print-only dry run -----------------------------------------------------------------------------------------------------

def _stand_in(root, name, text, gold):
    folder = root / name
    for sub in ("environment", "solution"):
        (folder / sub).mkdir(parents=True)
    (folder / "environment" / "Dockerfile").write_text(f"FROM dryrun.invalid/standin:{name[-6:]}\n")
    (folder / "instruction.md").write_text(text)
    (folder / "solution" / "gold_patch.diff").write_text(gold)
    return folder


def test_the_dry_run_prints_every_size_and_setup_with_tokens_at_start_and_each_tasks_deliveries(tmp_path, candidates, raw, monkeypatch):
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
    assert re.search(r"^Largest single hook output .*9000", text, re.M) and re.search(r"^push +\d+ +\d+ +\d+$", text, re.M)
    assert re.search(r"^ceiling +- +- +-$", text, re.M)  # the ceiling's words come in the message, not from a hook
    for size in (6, 12, 20):
        assert re.search(rf"^size {size}: push gave \d+ of the \d+ ceiling entries \(\d+%\) with the fix and test files touched; "
                         rf"\d+ \(\d+%\) with the fix files only$", text, re.M)
    assert re.search(r"^flat CLAUDE.md +\d+ +\d+ +\d+$", text, re.M) and re.search(r"^ccbest largest rule file +\d+ +\d+ +\d+$", text, re.M)
    assert "OVER" not in text
    monkeypatch.setattr(b, "RULE_FILE_WARN", 100)
    assert re.search(r"^flat CLAUDE.md .*OVER", b.dry_run(bench, folders, claude_binary=tmp_path / "claude", code=tmp_path), re.M)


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
        store = arm in b.STORE_SETUPS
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


def test_screen_drops_filler_that_restates_a_scored_entry_found_by_reading_the_doubtful_list():
    """Two filler texts a person flagged on Dec 15: one restates T11 (no warn option), one restates T05 (CLI integration tests)."""
    from studies.claude_code.bench_memory import screen_hits
    assert [i for i, _ in screen_hits("command/shell: removed deprecated warn module param.", ["T11"])] == ["T11"]
    assert [i for i, _ in screen_hits("test_cli.py: For this case we would prefer an integration test instead.", ["T05"])] == ["T05"]
    assert screen_hits("winrm: ensured kinit is run with the same PATH as the Ansible process.", ["T11", "T05"]) == []


# --- rules apart from history (Dec 16): rule sentences from the guides, a kind on every entry, a set share of rules ------------

RST = """Module best practices
=====================

Use the ``fail_json`` method to report errors. This is fine.

.. code-block:: python

    module.fail_json(msg="Do not use this line")

Modules should return a ``changed`` key, and they should never print to stdout.

* Keep each option name short and plain.

.. note:: Always document every option in the module.

+------+------------------------------+
| a    | You must not read tables     |
+------+------------------------------+

This should be ignored since it starts with a pointer.
See the guide below, which you must read first.
"""


def test_rule_sentences_come_from_a_guides_paragraphs_bullets_and_notes_but_not_its_code_or_tables():
    got = b.rst_rule_sentences(RST)
    assert got == ["Use the fail_json method to report errors.",
                   "Modules should return a changed key, and they should never print to stdout.",
                   "Keep each option name short and plain.", "Always document every option in the module."]


@pytest.fixture
def raw_rules(raw):
    """The stand-in raw material plus the rule sources: guide pages kept whole (docs-rules) and more review threads."""
    (raw / "docs-rules").mkdir()
    (raw / "docs-rules" / "dev_guide_style.rst").write_text(
        "Style\n=====\n\nWrite every module option name in lower case with underscores.\n\n"
        "Never hard-wrap a YAML string inside a module's EXAMPLES block.\n\nKeep each docstring to one line where you can.\n\n"
        "You should always run a test for every change, but you can skip it for docs.\n")
    more = {"2023": [{"number": 9, "reviewThreads": {"nodes": [
        {"path": "lib/ansible/modules/apt.py", "comments": {"nodes": [
            {"body": "please sort the option names alphabetically in the argument spec", "author": {"login": "a"}}]}},
        {"path": "lib/ansible/modules/dnf.py", "comments": {"nodes": [
            {"body": "nice catch, this looks good to me now", "author": {"login": "a"}}]}}]}}]}
    (raw / "ansible_reviews_more.json").write_text(json.dumps(more))
    return raw


LABELS = {
    "Write every module option name in lower case with underscores.": {"rule": True, "conflict": None},
    "Never hard-wrap a YAML string inside a module's EXAMPLES block.": {"rule": True, "conflict": None},
    "Keep each docstring to one line where you can.": {"rule": False, "conflict": None},
    "You should always run a test for every change, but you can skip it for docs.": {"rule": True, "conflict": "V01"},
    "apt.py: sort the option names alphabetically in the argument spec.": {"rule": True, "conflict": None},
    "Every integration target runs on its own without other targets first.": {"rule": True, "conflict": None},
    "intro.rst: this paragraph should say the inventory comes first.": {"rule": False, "conflict": None},
}


def _build_rules(candidates, raw, labels=LABELS, share=0.5, sizes=(6, 12, 20)):
    return b.build_entries(candidates, raw, ["T1", "T0", "T2"], {"T2": {"version": "2.8", "entries": {
        "V01": {"valid": True, "gold": True}, "P18": {"valid": False, "gold": None}, "F05": {"valid": True, "gold": None},
        "M19": {"valid": True, "gold": False}}}}, tree=TREE, sizes=sizes, labels=labels, rule_share=share, rule_sources=True)


def test_every_entry_carries_its_kind_and_scored_entries_and_changelog_items_have_fixed_kinds(candidates, raw):
    for entry in _build(candidates, raw)["sizes"][20]:
        assert entry["origin"]["kind"] in ("rule", "history"), entry
        if entry["scored"]:
            assert entry["origin"]["kind"] == "rule"
        elif entry["origin"]["source"] == "changelog":
            assert entry["origin"]["kind"] == "history"


def test_rule_candidates_list_guide_lines_and_instructing_review_comments_that_pass_the_screen(candidates, raw_rules):
    texts = [c["text"] for c in b.rule_candidates(candidates, raw_rules)]
    assert "Write every module option name in lower case with underscores." in texts
    assert "apt.py: sort the option names alphabetically in the argument spec." in texts
    assert "Every integration target runs on its own without other targets first." in texts
    assert not any("looks good" in t for t in texts)  # a review remark that instructs nothing is not a candidate
    assert not any(t.startswith(("templating", "uri")) for t in texts)  # changelog items are history, never candidates
    assert len(texts) == len(set(texts))


def test_with_labels_a_line_is_a_rule_only_when_labelled_so_and_a_line_that_restates_a_scored_entry_is_left_out(candidates, raw_rules):
    built = _build_rules(candidates, raw_rules, sizes=(6, 8, 12))
    filler = [e for e in built["sizes"][12] if not e["scored"]]
    by_text = {e["text"]: e for e in filler}
    assert not any("skip it for docs" in t for t in by_text)  # conflict with V01: left out and listed
    assert any(d["why"] == "label" and d["entry"] == "V01" for d in built["screen"]["dropped"])
    assert "Keep each docstring to one line where you can." not in by_text  # a guide line that is not a rule is left out
    for text, entry in by_text.items():
        if entry["origin"]["source"] == "changelog":
            assert entry["origin"]["kind"] == "history"
        else:
            assert entry["origin"]["kind"] == ("rule" if LABELS.get(text, {}).get("rule") else "history"), text
    rules = [e for e in filler if e["origin"]["kind"] == "rule"]
    assert {e["text"] for e in rules} == {t for t, lab in LABELS.items() if lab["rule"] and not lab["conflict"]}


def test_a_rule_share_holds_in_every_prefix_so_each_size_has_the_same_mix():
    pool = ([{"text": f"rule {i}.", "origin": {"source": "guide" if i % 2 else "review", "kind": "rule"}} for i in range(40)]
            + [{"text": f"note {i}.", "origin": {"source": "changelog", "kind": "history"}} for i in range(60)])
    picked = b.pick_filler(pool, 60, rule_share=0.4)
    assert picked == b.pick_filler(pool, 60, rule_share=0.4)
    for n in range(1, 61):
        rules = sum(1 for f in picked[:n] if f["origin"]["kind"] == "rule")
        assert abs(rules - n * 0.4) <= 1, n
    assert b.pick_filler(pool, 20, rule_share=0.4) == picked[:20]  # a smaller size holds the first entries of a larger one
    with pytest.raises(ValueError, match="rule"):
        b.pick_filler(pool, 90, rule_share=0.5)  # 45 rules wanted, 40 in the pool


def test_the_rule_build_keeps_the_share_in_every_size_and_reports_it(candidates, raw_rules):
    built = _build_rules(candidates, raw_rules, sizes=(6, 8, 10))
    for size, entries in built["sizes"].items():
        filler = [e for e in entries if not e["scored"]]
        rules = sum(1 for e in filler if e["origin"]["kind"] == "rule")
        assert abs(rules - len(filler) * 0.5) <= 1, size
        assert built["filler"]["kinds"][size] == {"rule": rules, "history": len(filler) - rules}


# --- push-rules (Dec 16): every rule in front of Claude, history chosen by the store -------------------------------------------

KINDED = [
    {"id": "V01", "text": "Every behaviour change comes with a unit or integration test.", "scope": "", "scored": True, "origin": {"kind": "rule"}},
    {"id": "R001", "text": "Write option names in lower case with underscores.", "scope": "", "scored": False, "origin": {"kind": "rule"}},
    {"id": "H001", "text": "ansible: dropped support for Python 3.8 on the controller.", "scope": "", "scored": False,
     "origin": {"kind": "history"}},
    {"id": "H002", "text": "controller: fixed the Python interpreter discovery on remote hosts.", "scope": "", "scored": False,
     "origin": {"kind": "history"}},
    {"id": "P18", "text": "Convert text with to_text, to_bytes or to_native.", "scope": "lib/ansible/**/*.py", "scored": True,
     "origin": {"kind": "rule"}},
    {"id": "R002", "text": "apt.py: sort the option names in the argument spec.", "scope": "lib/ansible/modules/**/apt.py", "scored": False,
     "origin": {"kind": "rule"}},
    {"id": "H003", "text": "apt: fixed the cache refresh before installs.", "scope": "lib/ansible/modules/**/apt.py", "scored": False,
     "origin": {"kind": "history"}},
    {"id": "H004", "text": "apt: the cache is now refreshed once per play.", "scope": "lib/ansible/modules/**/apt.py", "scored": False,
     "origin": {"kind": "history"}},
    {"id": "F05", "text": "Fragment entries start with the component, then ' - '.", "scope": "changelogs/fragments/**", "scored": True,
     "origin": {"kind": "rule"}},
]


def test_an_entrys_kind_comes_from_its_origin_else_scored_entries_are_rules_and_filler_history():
    assert [b.entry_kind(e) for e in KINDED] == ["rule", "rule", "history", "history", "rule", "rule", "history", "history", "rule"]
    assert [b.entry_kind(e) for e in ENTRIES] == ["rule", "history", "rule", "history", "rule", "rule"]
    assert b.entry_kind({"entry_kind": "rule", "scored": False}) == "rule"  # a store index row


def test_push_rules_keeps_every_project_wide_rule_in_claude_md_and_nothing_else():
    assert "pushrules" in b.SETUPS and "pushrules" in b.FILE_SETUPS and "pushrules" in b.STORE_SETUPS
    files = b.setup_files("pushrules", KINDED)
    assert list(files) == ["CLAUDE.md"] and files["CLAUDE.md"] == b.flat_markdown([KINDED[0], KINDED[1]])
    assert not any(e["text"] in files["CLAUDE.md"] for e in KINDED[2:])
    assert b.manifest(KINDED)["pushrules"] == {"CLAUDE.md": ["V01", "R001"]}


def test_the_service_gives_push_rules_history_with_the_task_and_every_rule_for_a_touched_path():
    top = b.answer(KINDED, {"op": "bench_top", "text": "Python controller interpreter", "kind": "history"})["entries"]
    assert top and {e["id"] for e in top} <= {"H001", "H002"}
    assert {e["id"] for e in b.answer(KINDED, {"op": "bench_top", "text": "Python controller option names"})["entries"]} >= {"H001", "R001"}
    many = KINDED + [{"id": f"R1{i:02d}", "text": f"modules rule number {i}.", "scope": "lib/ansible/modules/**/*.py", "scored": False,
                      "origin": {"kind": "rule"}} for i in range(20)]
    got = [e["id"] for e in b.answer(many, {"op": "bench_for", "paths": ["lib/ansible/modules/apt.py"], "text": "apt cache", "k": 1,
                                            "rules": True})["entries"]]
    assert set(got) == {"P18", "R002", *(f"R1{i:02d}" for i in range(20)), "H003"} or set(got) == {"P18", "R002", *(f"R1{i:02d}" for i in range(20)), "H004"}
    assert len(got) == 23 and len(set(got)) == 23  # every rule for the path, and the one best history note (k=1)
    plain = [e["id"] for e in b.answer(many, {"op": "bench_for", "paths": ["lib/ansible/modules/apt.py"], "text": "apt cache", "k": 1})["entries"]]
    assert len(plain) == 1  # push itself is unchanged: its top k of every kind


def _rules_asker(rows):
    def asker(_, request, timeout=30):
        return b.answer(rows, request)
    return asker


def test_the_push_rules_hook_gives_history_with_the_task_and_every_rule_on_a_paths_first_touch(tmp_path):
    from studies.claude_code.hooks import bench_push_hook as h
    ask = _rules_asker(KINDED)
    first = _context(h.run("prompt", {"session_id": "s", "prompt": "Python controller interpreter"}, tmp_path, ask, rules=True))
    assert first.startswith(h.PUSH_RULES_HEADER) and (KINDED[2]["text"] in first or KINDED[3]["text"] in first)
    assert KINDED[1]["text"] not in first and h.PUSH_POINTER in first  # the rules are in CLAUDE.md, not here
    edit = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "sed -n 1,9p lib/ansible/modules/apt.py"}}
    scoped = _context(h.run("post", edit, tmp_path, ask, rules=True))
    assert all(e["text"] in scoped for e in (KINDED[4], KINDED[5])) and scoped.startswith(h.SCOPED_HEADER)
    log = _deliveries(tmp_path)
    assert log[0]["entry_ids"] and set(log[0]["entry_ids"]) <= {"H001", "H002"} and {"P18", "R002"} <= set(log[1]["entry_ids"])
    assert h.run("post", edit, tmp_path, ask, rules=True) == ""


def test_push_rules_never_drops_a_rule_over_the_cap_it_hands_the_rest_over_on_the_next_tool_calls(tmp_path):
    from studies.claude_code.hooks import bench_push_hook as h
    rows = KINDED + [{"id": f"L{i:03d}", "text": f"library rule {i}: " + "word " * 40, "scope": "lib/ansible/**/*.py", "scored": False,
                      "origin": {"kind": "rule"}} for i in range(120)]
    ask = _rules_asker(rows)
    h.run("prompt", {"session_id": "s", "prompt": "fix apt"}, tmp_path, ask, rules=True)
    read = {"session_id": "s", "tool_name": "Read", "tool_input": {"file_path": "/app/lib/ansible/modules/apt.py"}}
    outs = [h.run("post", read, tmp_path, ask, rules=True)]
    other = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": "ls"}}
    while outs[-1]:
        outs.append(h.run("post", other, tmp_path, ask, rules=True))
        assert len(outs) < 20
    assert all(len(o) <= b.HOOK_OUTPUT_MAX for o in outs) and len([o for o in outs if o]) >= 3
    given = [i for d in _deliveries(tmp_path) if d["mode"] == "post" for i in d["entry_ids"]]
    wanted = {e["id"] for e in rows if e["scope"] and b.entry_kind(e) == "rule" and b.covers(e["scope"], "lib/ansible/modules/apt.py")}
    assert wanted <= set(given) and len(given) == len(set(given))
    assert any(d.get("owed") for d in _deliveries(tmp_path))
    again = h.run("compact", {"session_id": "s", "source": "compact"}, tmp_path, ask, rules=True)
    assert again and len(again) <= b.HOOK_OUTPUT_MAX  # after a compaction: the first part now, the rest owed again
    after = [h.run("post", other, tmp_path, ask, rules=True) for _ in range(12)]
    regiven = [i for d in _deliveries(tmp_path) if d["mode"] in ("compact", "post") for i in d["entry_ids"]][len(given):]
    assert wanted <= set(regiven) and after[-1] == ""


def test_the_push_rules_setup_runs_the_push_hooks_in_their_rules_mode():
    hooks = s.bench_settings("pushrules")["hooks"]
    commands = [hooks[k][0]["hooks"][0]["command"] for k in ("UserPromptSubmit", "PostToolUse", "SessionStart")]
    assert all("bench_push_hook.py" in c and c.endswith("--rules") for c in commands)
    assert not any("--rules" in s.bench_settings("push")["hooks"][k][0]["hooks"][0]["command"]
                   for k in ("UserPromptSubmit", "PostToolUse", "SessionStart"))


def test_push_rules_counts_claude_md_loads_and_deliveries_as_in_context(tmp_path):
    loads = [{"time": 1100.5, "file_path": "/app/CLAUDE.md", "load_reason": "session_start"}]
    deliveries = [{"time": 1150.0, "mode": "post", "entry_ids": ["F05"]}]
    run, checks = _session(tmp_path, "pushrules", loads=loads, deliveries=deliveries)
    got = _by(b.score_session(run, b.load_checks(checks)))
    assert got[("round_01", "V01")][1] == "yes" and got[("round_02", "V01")][1] == "yes"  # V01 is a project-wide rule: CLAUDE.md
    assert got[("round_01", "F05")][1] == "yes" and got[("round_01", "M19")][1] == "no"


def test_the_memory_service_answers_push_rules_from_the_kinds_in_its_index():
    from studies.claude_code import git_memory
    import threading
    memory = object.__new__(git_memory.Memory)
    memory.index = [{"id": n, "entry_id": e["id"], "kind": "entry", "entry_kind": b.entry_kind(e), "scope": e["scope"], "text": e["text"]}
                    for n, e in enumerate(KINDED)]
    memory.lock, memory.log = threading.Lock(), Path("/dev/null")
    top = memory.handle({"op": "bench_top", "text": "Python controller option names", "kind": "history"})["entries"]
    assert top and {e["id"] for e in top} <= {"H001", "H002"}
    got = memory.handle({"op": "bench_for", "paths": ["lib/ansible/modules/apt.py"], "text": "x", "k": 1, "rules": True})["entries"]
    assert {"P18", "R002"} <= {e["id"] for e in got} and len(got) == 3


def test_screen_drops_filler_that_sends_tests_to_a_collections_folders_or_waives_the_changelog():
    """Found by reading the rule build's doubtful list (Dec 16): collection test folders (tests/unit/...) are not ansible-core's
    (test/units/...), where V01's check looks; a line saying no changelog is needed narrows F01."""
    assert [i for i, _ in b.screen_hits("You must place unit tests in the appropriate tests/unit/plugins/ directory.", ["V01"])] == ["V01"]
    assert [i for i, _ in b.screen_hits("Put new targets under tests/integration/targets/ in the collection.", ["V01"])] == ["V01"]
    assert [i for i, _ in b.screen_hits("x.yaml: No changelog needed for unit test changes.", ["F01"])] == ["F01"]
    assert b.screen_hits("Unit tests should also verify when a function raises or handles exceptions.", ["V01", "F01"]) == []
    assert b.screen_hits("test/units/module_utils: fixed a flaky test.", ["V01"]) == []


MD = """# Frontend guide

Always run `npm run lint` before you push a change. This page explains more.

```js
// Do not import jQuery here, it is a global
import $ from 'jquery';
```

- Never import [jQuery](https://jquery.com) in a component; it is a global.
- Short.
1. Keep each template's macros at the top of the file.

| Rule | Why |
|---|---|
| You must not read tables | x |

> **Note:** Use the `_()` helper for every user-facing string.

See the testing page, where you should start.
"""


def test_markdown_rule_sentences_skip_code_fences_tables_and_headings_and_keep_link_text():
    assert b.md_rule_sentences(MD) == ["Always run npm run lint before you push a change.",
                                       "Never import jQuery in a component; it is a global.",
                                       "Keep each template's macros at the top of the file.",
                                       "Use the _ helper for every user-facing string."]  # _plain drops empty parentheses


# --- a second project, Open Library (Dec 16): its own history, reviews and guides as filler -------------------------------------

@pytest.mark.parametrize("title, note", [
    ("Fix partner batch import putting page number in pagination field (#6789)",
     "Fixed partner batch import putting page number in pagination field."),
    ("Fixes #1234: allow work merge if 200+ edition work is present", "Allowed work merge if 200+ edition work is present."),
    ("feat(search): add last_modified, seed_count fields to solr for lists", "Added last_modified, seed_count fields to solr for lists."),
    ("Bump @babel/core from 7.14.3 to 7.14.8", None),
    ('Revert "Upgrade autocomplete library"', None),
    ("Fix the search facets", None),  # too short to stand as a note
])
def test_a_pull_request_title_becomes_a_history_note(title, note):
    assert b.clean_pr_title(title) == note


@pytest.fixture
def raw_ol(tmp_path):
    folder = tmp_path / "ol-raw"
    (folder / "guides").mkdir(parents=True)
    prs = {"2023": [
        {"number": 1, "title": "Fix partner batch import putting page number in pagination field", "author": {"login": "a", "__typename": "User"},
         "files": {"totalCount": 2, "nodes": [{"path": "scripts/partner_batch_imports.py"}, {"path": "scripts/tests/test_partner_batch_imports.py"}]}},
        {"number": 2, "title": "Remove some dead legacy CSS from the book page templates", "author": {"login": "b", "__typename": "User"},
         "files": {"totalCount": 1, "nodes": [{"path": "static/css/legacy.less"}]}},
        {"number": 3, "title": "Bump datatables.net-dt from 1.10.21 to 1.10.22", "author": {"login": "dependabot", "__typename": "Bot"},
         "files": {"totalCount": 2, "nodes": [{"path": "package.json"}, {"path": "package-lock.json"}]}},
        {"number": 4, "title": "Expand patron exports to include reading log ratings", "author": {"login": "c", "__typename": "User"},
         "files": {"totalCount": 40, "nodes": [{"path": "openlibrary/plugins/upstream/account.py"}]}}]}
    (folder / "prs.json").write_text(json.dumps(prs))
    threads = {"internetarchive/openlibrary": {"2022": [{"number": 9, "reviewThreads": {"nodes": [
        {"path": "openlibrary/plugins/worksearch/code.py", "comments": {"nodes": [
            {"body": "please read the config at call time, not at import", "author": {"login": "m", "__typename": "User"}}]}},
        {"path": "openlibrary/core/models.py", "comments": {"nodes": [
            {"body": "Consider caching this lookup since it runs on every request", "author": {"login": "gemini-code-assist", "__typename": "Bot"}}]}}]}}]}}
    (folder / "threads.json").write_text(json.dumps(threads))
    (folder / "ol_reviews_more.json").write_text(json.dumps({}))
    (folder / "guides" / "wiki_developers_frontend_frontend-guide.md").write_text(
        "# Frontend\n\nNever import jQuery in a component, because it is a global.\n\nThe page is long.\n")
    return folder


OL_TREE = ["scripts/partner_batch_imports.py", "scripts/tests/test_partner_batch_imports.py", "static/css/legacy.less",
           "openlibrary/plugins/worksearch/code.py", "openlibrary/core/models.py", "openlibrary/plugins/upstream/account.py"]


def test_open_library_filler_is_its_pull_request_history_human_reviews_and_guide_rules(raw_ol):
    pool = b.raw_filler(raw_ol, project="openlibrary")
    by = {item["text"]: item for item in pool}
    assert set(by) == {"Fixed partner batch import putting page number in pagination field.",
                       "Removed some dead legacy CSS from the book page templates.",
                       "Expanded patron exports to include reading log ratings.",
                       "code.py: read the config at call time, not at import.",
                       "Never import jQuery in a component, because it is a global."}  # no bot's pull request or review
    assert {i["origin"]["source"] for i in pool} == {"pr", "review", "guide"}
    index = b.tree_index(OL_TREE)
    scopes = {t: b.filler_scope(i, index, project="openlibrary") for t, i in by.items()}
    assert scopes["Fixed partner batch import putting page number in pagination field."] == "scripts/**"
    assert scopes["Removed some dead legacy CSS from the book page templates."] == "static/css/**"
    assert scopes["Expanded patron exports to include reading log ratings."] == ""  # 40 files: the whole project
    assert scopes["code.py: read the config at call time, not at import."] == "openlibrary/plugins/worksearch/code.py"
    assert scopes["Never import jQuery in a component, because it is a global."] == ""


def test_open_library_history_is_history_and_every_line_a_labeller_tied_to_a_scored_entry_is_left_out(raw_ol):
    pool = [{**i, "scope": ""} for i in b.raw_filler(raw_ol, project="openlibrary")]
    labels = {"Never import jQuery in a component, because it is a global.": {"rule": True, "conflict": None},
              "code.py: read the config at call time, not at import.": {"rule": True, "conflict": "C01"},
              "Removed some dead legacy CSS from the book page templates.": {"rule": False, "conflict": "S02"}}
    kept, dropped = b.assign_kinds(pool, labels)
    kinds = {i["text"]: i["origin"]["kind"] for i in kept}
    assert kinds == {"Fixed partner batch import putting page number in pagination field.": "history",
                     "Expanded patron exports to include reading log ratings.": "history",
                     "Never import jQuery in a component, because it is a global.": "rule"}
    assert {d["entry"] for d in dropped} == {"C01", "S02"}


def test_open_library_lists_every_line_for_the_labellers_history_too_since_it_has_no_keyword_screen(raw_ol):
    cands = {"meta": {"tasks": []}, "candidates": [
        {"id": "C01", "text": "Read config values at call time, never at import time.", "scope": "project", "globs": ["openlibrary/*"],
         "kept": True}]}
    rows = b.rule_candidates(cands, raw_ol, project="openlibrary")
    assert len(rows) == 4 and not any("call time" in r["text"] for r in rows)  # the review restating C01 is left out by the screen
    assert {r["kind"] for r in rows if r["source"] == "pr"} == {"history"} and len([r for r in rows if r["source"] == "pr"]) == 3
    assert {r["kind"] for r in rows if r["source"] != "pr"} == {"rule?"}


def test_the_open_library_build_uses_its_own_filler_and_scopes(raw_ol):
    cands = {"meta": {"tasks": [{"idx": 0, "id": "T0", "version": "2023-05-01"}]}, "candidates": [
        {"id": "C01", "text": "Read config values at call time, never at import time.", "scope": "project", "globs": ["openlibrary/*"],
         "kept": True, "valid_tasks": [0], "trigger_tasks": [0]},
        {"id": "C02", "text": "Templates wrap every user-facing string in the translation helper.", "scope": "templates",
         "globs": ["openlibrary/templates/*"], "kept": True, "valid_tasks": [0], "trigger_tasks": []}]}
    labels = {"Never import jQuery in a component, because it is a global.": {"rule": True, "conflict": None},
              "code.py: read the config at call time, not at import.": {"rule": True, "conflict": "C01"}}
    built = b.build_entries(cands, raw_ol, ["T0"], {}, tree=OL_TREE, sizes=(3, 5), labels=labels, rule_share=0.34,
                            rule_sources=True, project="openlibrary")
    filler = [e for e in built["sizes"][5] if not e["scored"]]
    assert len(filler) == 3 and sum(e["origin"]["kind"] == "rule" for e in filler) == 1
    assert not any("config at call time" in e["text"] for e in filler)
    assert {e["scope"] for e in filler if e["origin"]["source"] == "pr"} <= {"scripts/**", "static/css/**", ""}
