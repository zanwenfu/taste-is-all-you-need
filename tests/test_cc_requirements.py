"""The requirement check for the Claude Code reviewer: the text it is told is the requirement driver's, byte for byte
Luna's, and its records carry what the comparison needs. No model and no network (the fake ``claude`` of
``tests.cc_fake_claude`` and the docker stand-in of ``tests.cc_docker_shim``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from taste.recovery_study import cc_review_driver
from taste.recovery_study.cc_requirements import (
    MODE,
    luna_checks,
    manifest,
    paths_match,
    volatile,
    requirement_text,
    table,
    write_manifest,
)
from taste.recovery_study.cc_reviewer import ReviewSettings, reviewer_system_prompt, reviewer_task
from taste.recovery_study.requirement_driver import CLOSING, RequirementDriver
from tests.test_cc_reviewer import DONE, NOT_DONE, kit, success  # noqa: F401  (kit is a fixture)

TASK = "A code repository is available in the `/app` directory.\n\nMake add() return the sum.\n"
REQ = "add() must return the sum of its two arguments"
PATHS = ["/app/.git/index", "/app/calc.py", "/logs"]


def test_the_text_is_the_requirement_drivers_own():
    driver = SimpleNamespace(original_task=lambda run: TASK)
    run = {"requirement": REQ}
    for paths in (PATHS, None, []):
        assert requirement_text(TASK, REQ, paths) == RequirementDriver.checker_text(driver, run, None, paths)
    text = requirement_text(TASK, REQ, PATHS)
    assert text.endswith("\n" + CLOSING) and text.count("<requirement>") == 1
    assert "<final_message>\n(none)\n</final_message>" in text and "<submission>\n(empty)\n</submission>" in text


def test_the_reviewer_is_told_the_requirement_and_only_the_tool_name_changes():
    line = {"run": "r:base", "container": "c", "cwd": "/app", "task": TASK, "final_message": "", "submission": "",
            "changed_paths": PATHS, "requirement": REQ}
    text = cc_review_driver.task_text(line)
    assert text == requirement_text(TASK, REQ, PATHS)
    told = reviewer_task(text)
    assert told.replace("then call StructuredOutput.", "then call submit_verdict.") == text
    assert told.count(f"<requirement>\n{REQ}\n</requirement>") == 1 and "submit_verdict" not in told


def test_a_requirement_beside_a_whole_task_text_is_refused(tmp_path):
    whole = requirement_text(TASK, REQ, PATHS)
    for extra in ({"task_text": whole}, {"task_file": str(tmp_path / "t.md")}):
        path = tmp_path / "m.jsonl"
        path.write_text(json.dumps({"run": "a", "container": "c", "cwd": "/app", "requirement": REQ, **extra}) + "\n")
        with pytest.raises(ValueError, match=r"already name it"):
            cc_review_driver.load_manifest(path)
    path.write_text(json.dumps({"run": "a", "container": "c", "cwd": "/app", "task_text": whole, "meta": []}) + "\n")
    with pytest.raises(ValueError, match="meta"):
        cc_review_driver.load_manifest(path)


def luna_state(tmp_path, *, texts=None):
    """A requirement state as Luna's run left it: three checked items (replayed, replayed, rebuilt in the check)
    and one the replay lost; her task files beside it."""
    runs = {"run-a": {"requirement": REQ, "base": {"token": "tok-a"}},
            "run-b": {"requirement": "sub() must subtract", "base": {"token": "tok-b"}}}

    def item(run, arm, recovery, episode, job, own=None, checkpoints=(), verdict=True):
        return {"run": run, "arm": arm, "recovery": recovery, "episode": episode, "base": arm == "base",
                "check": {"checkpoints": list(checkpoints), "jobs": [job], "own": own, "verdict": None},
                "verdict": [job, f"trial-{job}"] if verdict else None, "end": None if verdict else "replay_lost",
                **({"replayed": {"checkpoint": own[0], "change": None}} if own else {})}

    items = {
        "run-a:base": item("run-a", "base", "base", None, "j-a-base", own=["rp-a-base", PATHS]),
        "run-a:continue:e1": item("run-a", "continue", "continue", 0, "j-a-ct1", own=["rp-a-ct1", PATHS[:2]]),
        "run-b:base": item("run-b", "base", "base", None, "j-b-base", checkpoints=["s-b-base"]),
        "run-b:retry_feedback:e1": item("run-b", "retry_feedback", "retry_feedback", 0, "j-b-rf1", verdict=False),
    }
    reply = {"j-a-base": NOT_DONE, "j-a-ct1": DONE, "j-b-base": NOT_DONE}
    jobs = {name: {"results": [{"trial": f"trial-{name}", "checker": {"schema": "x", **verdict}}]}
            for name, verdict in reply.items()}
    jobs["s-b-base"] = {"results": [{"trial": "t", "checkpoint": "s-b-base", "faithful": True,
                                     "checkpoint_partial": False, "changed_paths": ["/app/sub.py"]}]}
    path = tmp_path / "luna-req.json"
    path.write_text(json.dumps({"kind": RequirementDriver.KIND, "settings": {"work_dir": "/data/study/n15/luna-req.d"},
                                "runs": runs, "items": items, "jobs": jobs}))
    checker = tmp_path / "luna-req.d" / "checker"
    checker.mkdir(parents=True)
    texts = texts or {}
    tasks = {"run-a": TASK, "run-b": "Make sub() subtract.\n"}
    for item_id, job, paths in (("run-a:base", "j-a-base", PATHS), ("run-a:continue:e1", "j-a-ct1", PATHS[:2]),
                                ("run-b:base", "j-b-base", ["/app/sub.py"])):
        run = item_id.split(":")[0]
        default = requirement_text(tasks[run], runs[run]["requirement"], paths)
        (checker / f"{job}.md").write_text(texts.get(item_id, default))
    return path, tasks


def test_luna_checks_are_read_from_her_state(tmp_path):
    path, _ = luna_state(tmp_path)
    found = luna_checks(path)
    assert sorted(found) == ["run-a:base", "run-a:continue:e1", "run-b:base"]  # the lost one has no verdict
    base = found["run-a:base"]
    assert base["luna"]["verdict"] == "not_done" and base["changed_paths"] == PATHS and base["state"] == "replayed"
    assert base["requirement"] == REQ and Path(base["task_file"]).is_file()  # the work folder beside the state
    assert found["run-a:continue:e1"]["luna"]["verdict"] == "done"
    rebuilt = found["run-b:base"]
    assert rebuilt["state"] == "rebuilt" and rebuilt["changed_paths"] == ["/app/sub.py"]
    (tmp_path / "other.json").write_text(json.dumps({"kind": "taste.something/1"}))
    with pytest.raises(ValueError):
        luna_checks(tmp_path / "other.json")


def test_the_manifest_keeps_only_checks_whose_text_is_lunas(tmp_path):
    path, tasks = luna_state(tmp_path, texts={"run-b:base": requirement_text("Make sub() subtract.\n",
                                                                             "sub() must subtract", ["/app/sub.py"])
                                              .replace("subtract", "subtrac", 1)})
    luna = luna_checks(path)
    rebuilt = {"run-a:base": {"container": "n15cc-a-base", "cwd": "/app", "checkpoint": "a13p-a-base",
                              "changed_paths": PATHS},
               "run-a:continue:e1": {"container": "n15cc-a-ct1", "cwd": "/app", "checkpoint": "a13p-a-ct1",
                                     "changed_paths": PATHS},  # rebuilt with another file changed
               "run-b:base": {"container": "n15cc-b-base", "cwd": "/app", "checkpoint": "a13p-b-base",
                              "changed_paths": ["/app/sub.py"]}}
    lines, left = manifest(luna, rebuilt, tasks)
    assert [line["run"] for line in lines] == ["run-a:base"]
    assert left["run-a:continue:e1"].startswith("the rebuilt state's changed paths differ")
    assert left["run-b:base"].startswith("text differs from Luna's at byte")
    (line,) = lines
    luna_bytes = Path(luna["run-a:base"]["task_file"]).read_bytes()
    assert cc_review_driver.task_text(line).encode() == luna_bytes
    assert line["meta"]["task_sha256"] == hashlib.sha256(luna_bytes).hexdigest() and line["meta"]["mode"] == MODE
    assert line["meta"]["luna"]["verdict"] == "not_done" and line["meta"]["same_as_luna"] is True
    lines, left = manifest(luna, {}, tasks)
    assert not lines and set(left.values()) == {"no rebuilt state in a container"}
    lines, left = manifest(luna, rebuilt, {})
    assert not lines and "no task for the base run" in left.values()
    out = tmp_path / "m.jsonl"
    write_manifest(manifest(luna, rebuilt, tasks)[0], out)
    assert [item["run"] for item in cc_review_driver.load_manifest(out)] == ["run-a:base"]


def test_a_review_is_told_lunas_text_and_its_record_says_so(kit, tmp_path):  # noqa: F811
    path, tasks = luna_state(tmp_path)
    luna = luna_checks(path)
    rebuilt = {item_id: {"container": "c0ffee", "cwd": "/app", "checkpoint": "x", "changed_paths": check["changed_paths"]}
               for item_id, check in luna.items()}
    lines, left = manifest(luna, rebuilt, tasks)
    assert len(lines) == 3 and not left
    out = tmp_path / "m.jsonl"
    write_manifest(lines, out)
    items = cc_review_driver.load_manifest(out)
    scenario = [{"execute": True, "turns": [[{"name": "Bash", "input": {"command": "grep -n return calc.py",
                                                                         "description": "look"}}],
                                            [{"name": "StructuredOutput", "input": DONE}]], "result": success(DONE)}]
    runner = kit.runner(scenario * 3)
    results = tmp_path / "results.jsonl"
    summary = cc_review_driver.drive(items, results, tmp_path / "w", runner, concurrency=1, log=lambda *_: None)
    assert summary["reviewed"] == 3 and summary["failed"] == 0
    calls = kit.calls()
    for item, call in zip(items, calls, strict=True):
        luna_text = Path(luna[item["run"]]["task_file"]).read_text()
        told = reviewer_task(luna_text)  # what the binary read: Luna's text, the verdict tool renamed
        assert call["prompt_sha256"] == hashlib.sha256(told.encode()).hexdigest() and told.startswith(call["prompt"])
    system = (tmp_path / "w" / "run-a_base" / "system.txt").read_text()
    assert system == reviewer_system_prompt("/app", ReviewSettings())  # the checker's system prompt, unchanged
    records = cc_review_driver.read_results(results)
    for item in items:
        record = records[item["run"]]
        luna_bytes = Path(luna[item["run"]]["task_file"]).read_bytes()
        assert record["task_sha256"] == hashlib.sha256(luna_bytes).hexdigest()
        assert record["meta"] == item["meta"] and record["reply"]["verdict"] == "done"
    rows = table(items, results)
    assert rows["base"] == {"checks": 2, "luna_met": 0, "luna_unmet": 2, "claude_met": 2, "claude_unmet": 0,
                            "claude_none": 0, "claude_failed": 0, "not_reviewed": 0, "both": 2, "agree": 0}
    assert rows["continue"]["agree"] == 1 and rows["continue"]["luna_met"] == 1


def test_the_cli_builds_and_names_what_it_left_out(tmp_path, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cc_requirement_manifest",
                                                  Path(__file__).parents[1] / "scripts" / "cc_requirement_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path, tasks = luna_state(tmp_path)
    luna = luna_checks(path)
    rebuilt = {item_id: {"container": f"n15cc-{i}", "cwd": "/app", "checkpoint": "x",
                         "changed_paths": check["changed_paths"]} for i, (item_id, check) in enumerate(luna.items())}
    (tmp_path / "rebuilt.json").write_text(json.dumps(rebuilt))
    (tmp_path / "tasks.json").write_text(json.dumps(tasks))
    args = ["build", "--luna-state", str(path), "--rebuilt", str(tmp_path / "rebuilt.json"), "--tasks",
            str(tmp_path / "tasks.json"), "--out", str(tmp_path / "m.jsonl"), "--left-out", str(tmp_path / "left.json")]
    assert module.main(args) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["in_manifest"] == 3 and shown["text_equal_to_lunas"] == 3 and shown["left_out"] == 0
    rebuilt.pop("run-b:base")
    (tmp_path / "rebuilt.json").write_text(json.dumps(rebuilt))
    assert module.main(args) == 1
    assert json.loads((tmp_path / "left.json").read_text()) == {"run-b:base": "no rebuilt state in a container"}
    capsys.readouterr()
    assert module.main(["table", "--manifest", str(tmp_path / "m.jsonl"), "--results", str(tmp_path / "none.jsonl")]) == 0
    assert "| base | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |" in capsys.readouterr().out


# Nov 16, check A: a fresh rebuild names Go's telemetry counters, Go and gcc temporary files and npm's debug logs anew, so
# the changed paths Luna's text lists (Nov 15's rebuild) differ there; only those locations, outside the repository, are
# set aside. The five items of that day's replay sample, as rebuilt and as Luna's text lists them.
SAMPLE = json.loads((Path(__file__).parent / "data" / "cc_req_sample_paths_1116.json").read_text())["items"]


def test_the_five_rebuilt_sample_items_match_lunas_paths_once_volatile_files_are_set_aside():
    kinds = {item: paths_match(v["rebuilt_nov16"], v["luna_nov15"], v["cwd"]) for item, v in SAMPLE.items()}
    assert len(kinds) == 5 and sorted(map(str, kinds.values())) == ["relaxed"] * 4 + ["strict"]
    for v in SAMPLE.values():  # what was set aside is only ever in the listed places, outside /app
        for path in set(v["rebuilt_nov16"]) ^ set(v["luna_nov15"]):
            assert volatile(path) and not path.startswith("/app")


def test_a_difference_inside_the_repository_still_leaves_the_check_out():
    for v in SAMPLE.values():
        rebuilt, luna = v["rebuilt_nov16"], v["luna_nov15"]
        assert paths_match(rebuilt + ["/app/planted.py"], luna) is None
        assert paths_match(rebuilt, luna + ["/app/planted.py (deleted)"]) is None
        first = next(p for p in luna if p.startswith("/app/"))
        assert paths_match([p for p in rebuilt if p != first], luna) is None   # one repository file missing
        assert paths_match(rebuilt + ["/app/tmp/go-build123"], luna) is None   # looks volatile, but in the repository
    assert paths_match(["/tmp/repo/a.py", "/tmp/go-build1"], ["/tmp/repo/a.py"], cwd="/tmp/repo") == "relaxed"
    assert paths_match(["/tmp/repo/a.py", "/tmp/repo/b.py"], ["/tmp/repo/a.py"], cwd="/tmp/repo") is None


def test_a_difference_outside_the_listed_locations_still_leaves_the_check_out():
    v = SAMPLE[sorted(SAMPLE)[0]]
    rebuilt, luna = v["rebuilt_nov16"], v["luna_nov15"]
    for planted in ("/root/.cache/pip/x", "/usr/local/lib/python3.11/site-packages/x.pyc", "/root/.npm/_cacache/x",
                    "/root/.npm/_update-notifier-last-checked", "/root/.config/go/env", "/logs/agent", "/tmpfoo",
                    "/var/tmp/x", "/etc/passwd", "/root/.config/go/telemetryx"):
        assert paths_match(rebuilt + [planted], luna) is None, planted
        assert paths_match(rebuilt, luna + [planted]) is None, planted
    for planted in ("/tmp", "/tmp/cc1234.s", "/tmp/go-build99", "/tmp/cgo-gcc-input-7.c", "/tmp/old.log (deleted)",
                    "/root/.npm/_logs/2026-11-17T00_00_00_000Z-debug-0.log", "/root/.config/go/telemetry/local/x.count"):
        assert paths_match(rebuilt + [planted], luna) == "relaxed", planted


def test_the_manifest_keeps_a_check_that_differs_only_in_volatile_files_and_tells_lunas_text(tmp_path):
    path, tasks = luna_state(tmp_path)
    luna = luna_checks(path)
    rebuilt = {"run-a:base": {"container": "n15cc-a-base", "cwd": "/app", "checkpoint": "x",
                              "changed_paths": PATHS[:2] + ["/root/.npm/_logs/2026-11-17T00_11_10_385Z-debug-0.log",
                                                            "/tmp/go-build3874397970"] + PATHS[2:]},
               "run-b:base": {"container": "n15cc-b-base", "cwd": "/app", "checkpoint": "y", "changed_paths": ["/app/sub.py"]},
               "run-a:continue:e1": {"container": "n15cc-a-ct1", "cwd": "/app", "checkpoint": "z",
                                     "changed_paths": PATHS[:2] + ["/root/.cache/x"]}}
    lines, left = manifest(luna, rebuilt, tasks)
    by_run = {line["run"]: line for line in lines}
    assert sorted(by_run) == ["run-a:base", "run-b:base"]
    assert left == {"run-a:continue:e1": "the rebuilt state's changed paths differ from those Luna's text lists"}
    assert by_run["run-a:base"]["meta"]["paths"] == "relaxed" and by_run["run-b:base"]["meta"]["paths"] == "strict"
    line = by_run["run-a:base"]
    assert line["changed_paths"] == PATHS   # the reviewer is told Luna's list, not the rebuild's
    assert cc_review_driver.task_text(line).encode() == Path(luna["run-a:base"]["task_file"]).read_bytes()
    lines, left = manifest(luna, rebuilt, tasks, paths_rule="strict")
    assert [line["run"] for line in lines] == ["run-b:base"] and "run-a:base" in left
    with pytest.raises(ValueError):
        manifest(luna, rebuilt, tasks, paths_rule="loose")


def test_git_objects_and_go_build_cache_are_set_aside_only_for_an_item_whose_tree_is_verified(tmp_path):
    luna = ["/app/.git/index", "/app/.git/objects/3f", "/app/calc.py", "/root/.cache/go-build/ab/abcd-a", "/logs"]
    rebuilt = ["/app/.git/index", "/app/.git/objects/9c", "/app/calc.py", "/root/.cache/go-build/ef/ef01-d", "/logs"]
    assert paths_match(rebuilt, luna, same_tree=True) == "relaxed2"
    assert paths_match(rebuilt, luna) is None   # not verified: still out
    for planted in ("/app/calc2.py", "/app/.git/refs/heads/main", "/app/.git/HEAD", "/app/.git/logs/HEAD", "/root/.cache/pip/x"):
        assert paths_match(rebuilt + [planted], luna, same_tree=True) is None, planted
    path, tasks = luna_state(tmp_path)
    found = luna_checks(path)
    states = {"run-a:base": {"container": "c", "cwd": "/app", "checkpoint": "x",
                             "changed_paths": ["/app/.git/index", "/app/.git/objects/9c", "/app/calc.py", "/logs"]}}
    found["run-a:base"]["changed_paths"] = ["/app/.git/index", "/app/.git/objects/3f", "/app/calc.py", "/logs"]
    texts = Path(found["run-a:base"]["task_file"])
    texts.write_text(requirement_text(TASK, REQ, found["run-a:base"]["changed_paths"]))
    lines, left = manifest(found, states, tasks, paths_rule="relaxed2", same_tree={"run-a:base"})
    assert [line["run"] for line in lines] == ["run-a:base"] and lines[0]["meta"]["paths"] == "relaxed2"
    assert cc_review_driver.task_text(lines[0]).encode() == texts.read_bytes()   # Luna's text, byte for byte
    assert "run-a:base" in manifest(found, states, tasks, paths_rule="relaxed2", same_tree=set())[1]
    assert "run-a:base" in manifest(found, states, tasks, paths_rule="relaxed", same_tree={"run-a:base"})[1]
