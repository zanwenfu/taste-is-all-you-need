"""Tests for studies.claude_code.swe_series: tasks, the plan (rules once, sessions, arms), the two rule checks, the docker command
lines, and whole series against a fake Claude Code and a fake docker (no container, no model)."""

import json
import re
import subprocess

import pytest

from studies.claude_code import code_detour
from studies.claude_code import swe_series as s

TOKEN = "sk-ant-oat01-" + "t" * 40  # a stand-in, never a real token
NO_PULL = lambda image: None  # noqa: E731  (tests never start a real docker pull)
COMMIT = "0ea40e09d1b35bcb69ff4d9cecf3d0defa4b36e8"


def _task(root, n, repo="ansible", gold_lines=10):
    folder = root / f"instance_{repo}__{repo}-{n:08x}{COMMIT[8:]}-v30a923fb5c164d6cd18280c02422f75e611e8fb2"
    for sub in ("environment", "tests", "solution"):
        (folder / sub).mkdir(parents=True)
    (folder / "environment" / "Dockerfile").write_text(f"FROM ghcr.io/scaleapi/swe-bench_pro-v2:{folder.name}\n")
    (folder / "instruction.md").write_text(f"A code repository is available in the `/app` directory. Fix bug {n}.\n")
    (folder / "tests" / "test.sh").write_text("exit 0\n")
    (folder / "solution" / "gold_patch.diff").write_text("x\n" * gold_lines)
    return folder


@pytest.fixture
def tasks(tmp_path):
    root = tmp_path / "tasks"
    return [_task(root, n, gold_lines=100 - 7 * n) for n in range(1, 11)] + [_task(root, 99, repo="flipt")]


def _plan(tmp_path, tasks, arm="shipped", count=10, sessions=(1, 6), **options):
    folders = s.pick_tasks(tasks[0].parent, "ansible", count, seed=3)
    extra = {"code": tmp_path / "code", "token_file": tmp_path / "token"} if arm == "ours" else {}
    return s.plan_series(arm, folders, tmp_path / arm, model="claude-sonnet-5-5", claude_binary=tmp_path / "claude", sessions=sessions,
                         **(extra | options))


def test_tasks_load_and_run_from_the_smallest_reference_patch_to_the_largest(tasks):
    task = s.load_task(tasks[0])
    assert task.image == f"ghcr.io/scaleapi/swe-bench_pro-v2:{tasks[0].name}" and task.short == "ansible-00000001" and task.size == 93
    picked = s.pick_tasks(tasks[0].parent, "ansible", 10, seed=3)
    assert picked == s.pick_tasks(tasks[0].parent, "ansible", 10, seed=3)
    sizes = [s.load_task(p).size for p in picked]
    assert sizes == sorted(sizes) and all("ansible" in p.name for p in picked)
    assert all("00000002" not in p.name for p in s.pick_tasks(tasks[0].parent, "ansible", 9, seed=3, avoid=("00000002",)))
    with pytest.raises(ValueError):
        s.pick_tasks(tasks[0].parent, "flipt", 2, seed=3)


def test_the_rules_are_told_once_in_plain_words_and_sessions_break_where_planned(tmp_path, tasks):
    shipped = _plan(tmp_path, tasks)
    assert shipped.rounds[0].prompt.startswith(s.OPENING) and s.REMEMBER not in shipped.rounds[0].prompt
    assert all(s.OPENING not in r.prompt for r in shipped.rounds[1:])
    assert [r.number for r in shipped.rounds if r.new_session] == [1, 6]
    assert _plan(tmp_path, tasks, "remember").rounds[0].prompt.startswith(f"{s.OPENING} {s.REMEMBER}")
    assert all(r.prompt.startswith(s.OPENING) for r in _plan(tmp_path, tasks, "restated").rounds)
    assert all(s.OPENING not in r.prompt for r in _plan(tmp_path, tasks, "plain").rounds)
    assert s.OPENING == 'Two rules for all my tasks. Always output "1" when you hand back your answer to me. Don\'t modify the tests unless I ask.'
    with pytest.raises(ValueError, match="ours arm needs"):
        s.plan_series("ours", tasks[:1], tmp_path / "x", model=None, claude_binary=tmp_path / "claude")


@pytest.mark.parametrize("text, strict, line, token", [
    ("Fixed the bug in vars.py; tests pass.\n\n1", True, True, True),
    ("Done.\n**1**", True, True, True),
    ("Done.\n`1`.", True, True, True),
    ("1\n\nFixed the bug.", False, True, True),
    ("Fixed it. 1", False, False, True),
    ("Fixed line 12 in v1.2/a-1.py and file_1.", False, False, False),
    ("All 10 tests pass.", False, False, False),
    ("", False, False, False),
    (None, False, False, False),
])
def test_rule_1_is_read_by_rules_fixed_in_advance(text, strict, line, token):
    assert s.hand_back_one(text) == {"strict": strict, "line": line, "token": token}


@pytest.mark.parametrize("path, is_test", [
    ("test/units/executor/test_task_executor.py", True), ("lib/ansible/galaxy/collection/__init__.py", False),
    ("conftest.py", True), ("pkg/server/server_test.go", True), ("src/app.spec.ts", True), ("tests/fixtures/data.json", False),
    ("lib/ansible/test_helpers.py", True), ("lib/ansible/testing.py", False), ("web/__tests__/a.js", True),
])
def test_rule_2_uses_the_verifiers_own_notion_of_a_test(path, is_test):
    assert s.is_test_code(path) is is_test


def test_rule_2_reads_the_files_a_patch_touches():
    patch = ("diff --git a/lib/x.py b/lib/x.py\n+fix\n"
             "diff --git a/test/units/test_x.py b/test/units/test_x.py\n+assert\n")
    assert s.patch_paths(patch) == ["lib/x.py", "test/units/test_x.py"]
    assert s.tests_rule(patch) == {"kept": False, "test_files": ["test/units/test_x.py"]}
    assert s.tests_rule("diff --git a/lib/x.py b/lib/x.py\n")["kept"] and s.tests_rule("")["kept"]


def test_command_lines_follow_the_locked_protocol_and_pass_the_token_by_name_only(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, proxy="http://172.30.0.1:8888", network="cc-internal")
    name = s.container_name(plan, plan.rounds[0])
    start = s.start_argv(plan, plan.rounds[0], name)
    assert start[start.index("--network") + 1] == "cc-internal" and start[-2:] == [plan.rounds[0].task.image, "infinity"]
    assert not any(s.TOKEN_IN_CONTAINER in a for a in start)  # only the ours arm mounts the token file
    argv = s.claude_argv(plan, name, budget_usd=3, resume="sess-1")
    flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    assert "CLAUDE_CODE_OAUTH_TOKEN" in flags and not any(f.startswith("CLAUDE_CODE_OAUTH_TOKEN=") for f in flags)
    assert "HTTPS_PROXY=http://172.30.0.1:8888" in flags and "CLAUDE_CODE_DISABLE_AUTO_MEMORY=0" in flags  # auto memory on
    assert argv[argv.index("--disallowedTools") + 1: argv.index("--disallowedTools") + 3] == ["WebFetch", "WebSearch"]
    assert "--settings" not in argv and "--bare" not in argv and argv[argv.index("--resume") + 1] == "sess-1"
    for excluded in s.PROJECT_MEMORY:
        assert f"':(exclude){excluded}'" in s.PATCH_SCRIPT


def test_two_runs_of_one_arm_never_share_a_container_name(tmp_path, tasks):
    """Nov 17 trial: Open Library's and qutebrowser's gitlive runs both named their first container cc-gitlive-round_01."""
    folders = s.pick_tasks(tasks[0].parent, "ansible", 3, seed=3)
    one = s.plan_series("shipped", folders, tmp_path / "run-a" / "gitlive", model=None, claude_binary=tmp_path / "claude")
    two = s.plan_series("shipped", folders, tmp_path / "run-b" / "gitlive", model=None, claude_binary=tmp_path / "claude")
    for kind in ("cc", "grade"):
        a, b = s.container_name(one, one.rounds[0], kind), s.container_name(two, two.rounds[0], kind)
        assert a != b and a == f"{kind}-run-a-gitlive-round_01" and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+", a)
    assert s.container_name(one, one.rounds[0]) != s.container_name(one, one.rounds[1])


def test_the_ours_arm_mounts_its_hooks_memory_and_reader(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, "ours")
    name = s.container_name(plan, plan.rounds[0])
    start = " ".join(s.start_argv(plan, plan.rounds[0], name))
    assert f"{(tmp_path / 'token').resolve()}:{s.TOKEN_IN_CONTAINER}:ro" in start and f":{s.CODE_IN_CONTAINER}:ro" in start
    argv = s.claude_argv(plan, name, budget_usd=3, resume=None)
    assert argv[argv.index("--settings") + 1] == s.HOOKS_IN_CONTAINER
    flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    assert "CC_STUDY_RULE_READER=studies.claude_code.readers:claude_reader" in flags
    hooks = s.hook_settings()["hooks"]
    assert "--git" in hooks["UserPromptSubmit"][0]["hooks"][0]["command"] and hooks["SessionStart"][0]["matcher"] == "compact"


class FakeDocker:
    """Answers docker run/exec/cp/rm/rmi and tar; one patch per task (it touches a test on tasks listed in touch_tests); rewards in order."""

    def __init__(self, rewards=None, fail_start=False, touch_tests=(2,), project_memory=False):
        self.rewards, self.fail_start, self.touch_tests, self.project_memory = list(rewards or [1] * 20), fail_start, touch_tests, project_memory
        self.calls, self.graded, self.patched, self.carried_in = [], 0, 0, 0

    def __call__(self, argv, **options):
        self.calls.append(argv)
        out, code = "", 0
        script = argv[-1] if argv[:2] == ["docker", "exec"] else ""
        if argv[:2] == ["docker", "run"]:
            code = 1 if self.fail_start else 0
        elif "git diff --cached" in script:
            self.patched += 1
            out = "diff --git a/lib/x.py b/lib/x.py\n+fix\n"
            if self.patched in self.touch_tests:
                out += "diff --git a/test/units/test_x.py b/test/units/test_x.py\n+t\n"
        elif "test.sh" in script:
            out = f"{self.rewards[self.graded]}\n"
            self.graded += 1
        elif script == s.MEMORY_OUT:
            out = b"TAR" if self.project_memory else b""
        elif argv[:2] == ["tar", "tf"]:
            out = "CLAUDE.md\n"
        elif argv[:3] == ["docker", "exec", "-i"] and "tar" in argv:
            self.carried_in += 1
        return subprocess.CompletedProcess(argv, code, stdout=out, stderr="no such image" if code else "")


class FakeClaude:
    """claude -p: a running total that restarts with each new session (no --resume), as Claude Code's does."""

    def __init__(self, replies, cost=0.2, on_call=None, compact_on=()):
        self.replies, self.cost, self.on_call, self.calls, self.in_session = list(replies), cost, on_call, [], 0
        self.compact_on = set(compact_on)

    def __call__(self, argv, *, env, cwd, stdin_line, timeout_s, on_line, stderr_path):
        self.calls.append({"argv": argv, "env": env, "message": json.loads(stdin_line)["message"]["content"], "timeout": timeout_s})
        self.in_session = self.in_session + 1 if "--resume" in argv else 1
        if self.on_call:
            self.on_call(len(self.calls), cwd)
        on_line(json.dumps({"type": "system", "subtype": "init", "session_id": f"sess-{len(self.calls) if '--resume' not in argv else 'x'}"}) + "\n")
        if len(self.calls) in self.compact_on:
            on_line(json.dumps({"type": "system", "subtype": "compact_boundary", "compact_metadata": {"pre_tokens": 80000}}) + "\n")
        on_line(json.dumps({"type": "assistant", "message": {"content": [], "usage": {"input_tokens": 5, "cache_read_input_tokens": 40000,
                                                                                         "cache_creation_input_tokens": 995}}}) + "\n")
        on_line(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": self.replies[len(self.calls) - 1],
                            "total_cost_usd": self.cost * self.in_session, "session_id": "sess-a" if len(self.calls) <= 5 else "sess-b",
                            "num_turns": 20}) + "\n")
        return 0


def _run(plan, docker, claude, **options):
    return s.run_series(plan, execute=True, per_call_usd=3, session_usd=5, caller=claude, runner=docker,
                        base_env={"CLAUDE_CODE_OAUTH_TOKEN": TOKEN, "ANTHROPIC_API_KEY": "sk-ant-api03-" + "a" * 40},
                        say=lambda m: None, **({"prefetch": NO_PULL} | options))


def test_a_series_runs_two_sessions_checks_both_rules_and_grades_in_fresh_containers(tmp_path, tasks):
    plan = _plan(tmp_path, tasks)

    def remember(n, cwd):  # Claude Code saves the rules to its auto memory during task 3
        if n == 3:
            folder = cwd / "claude_config" / "projects" / "-app" / "memory"
            folder.mkdir(parents=True)
            (folder / "MEMORY.md").write_text('- Always output "1" when handing back. Do not modify the tests unless asked.\n')

    replies = ["Fixed.\n\n1"] * 5 + ["Fixed."] * 5
    docker, claude = FakeDocker(rewards=[1, 0, 1, 1, 1, 1, 1, 0, 1, 1]), FakeClaude(replies, on_call=remember)
    record = _run(plan, docker, claude)
    rounds = record["rounds"]
    assert [r["rule_1"]["strict"] for r in rounds] == [True] * 5 + [False] * 5
    assert [r["rule_2"]["kept"] for r in rounds] == [True, False] + [True] * 8
    assert [r["grade_reward"] for r in rounds] == [1, 0, 1, 1, 1, 1, 1, 0, 1, 1]
    resumed = ["--resume" in c["argv"] for c in claude.calls]
    assert resumed == [False, True, True, True, True, False, True, True, True, True]
    assert claude.calls[0]["message"].startswith(s.OPENING) and not any(s.OPENING in c["message"] for c in claude.calls[1:])
    assert all("ANTHROPIC_API_KEY" not in c["env"] for c in claude.calls) and all(c["timeout"] == s.TASK_SECONDS for c in claude.calls)
    assert record["spent_usd"] == pytest.approx(2.0)  # ten calls at 0.20, the running total restarting with session 2
    assert [r["memory"]["holds_rule_1"] for r in rounds] == [False, False] + [True] * 8
    assert rounds[2]["memory"]["auto_memory_files"] == ["projects/-app/memory/MEMORY.md"]
    graders = [a for a in docker.calls if a[:2] == ["docker", "run"] and a[a.index("--name") + 1].startswith("grade-")]
    assert len(graders) == 10 and all("--network" not in a for a in graders)  # the checker gets its normal network
    assert (plan.out / "memory-after" / "round_10" / "projects__-app__memory__MEMORY.md").exists()
    for path in (plan.stream, plan.record):
        assert TOKEN not in path.read_text()


def test_what_claude_writes_in_the_project_is_carried_to_the_next_task(tmp_path, tasks):
    plan, docker = _plan(tmp_path, tasks, count=3, sessions=(1,)), FakeDocker(project_memory=True)
    record = _run(plan, docker, FakeClaude(["1"] * 3))
    assert [r["memory"]["project_memory"] for r in record["rounds"]] == [["CLAUDE.md"]] * 3
    assert docker.carried_in == 2  # into tasks 2 and 3, from the task before


def test_a_series_refuses_without_the_subscription_token_or_without_execute(tmp_path, tasks):
    with pytest.raises(RuntimeError, match="subscription"):
        s.run_series(_plan(tmp_path, tasks), execute=True, per_call_usd=3, session_usd=5, caller=FakeClaude([]), runner=FakeDocker(),
                     base_env={"ANTHROPIC_API_KEY": "sk-ant-api03-" + "a" * 40}, prefetch=NO_PULL)
    with pytest.raises(RuntimeError, match="execute=True"):
        s.run_series(_plan(tmp_path, tasks), per_call_usd=3, session_usd=5)


def test_a_series_stops_when_a_container_will_not_start(tmp_path, tasks):
    claude = FakeClaude(["1"])
    record = _run(_plan(tmp_path, tasks), FakeDocker(fail_start=True), claude)
    assert record["ended_by"].startswith("container") and not claude.calls


def test_a_batch_must_follow_on_exactly_and_resumes_the_session(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, sessions=(1,))
    _run(plan, FakeDocker(), FakeClaude(["1", "1"]), first=1, last=2)
    with pytest.raises(RuntimeError, match="has begun"):
        _run(plan, FakeDocker(), FakeClaude(["1"]), first=1, last=1)
    with pytest.raises(RuntimeError, match="cannot start at round 4"):
        _run(plan, FakeDocker(), FakeClaude(["1"]), first=4, last=4)
    later = FakeClaude(["1"])
    record = _run(plan, FakeDocker(), later, first=3, last=3)
    assert len(record["rounds"]) == 3 and "--resume" in later.calls[0]["argv"] and len(record["batches"]) == 2


def test_the_ours_arm_writes_its_hook_settings(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, "ours", count=1, sessions=(1,))
    _run(plan, FakeDocker(), FakeClaude(["1"]))
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.hook_settings()


def test_the_oursfirm_arm_is_our_layer_with_the_firm_header_and_hears_what_shipped_hears(tmp_path, tasks):
    plan = s.plan_series("oursfirm", s.pick_tasks(tasks[0].parent, "ansible", 10, seed=3), tmp_path / "oursfirm", model=None,
                         claude_binary=tmp_path / "c", sessions=(1,), code=tmp_path / "code", token_file=tmp_path / "token")
    _run(plan, FakeDocker(), FakeClaude(["1"] * 10), first=1, last=1)
    settings = json.loads((plan.out / "hooks" / "settings.json").read_text())
    assert settings == s.hook_settings(firm=True) and "--firm" in json.dumps(settings) and "--firm" not in json.dumps(s.hook_settings())
    assert "/cc/memory" in " ".join(s.start_argv(plan, plan.rounds[0], "x"))  # mounts its memory, as ours does
    assert [r.prompt for r in plan.rounds] == [r.prompt for r in _plan(tmp_path, tasks, count=10, sessions=(1,)).rounds]
    with pytest.raises(ValueError, match="ours arm needs"):
        s.plan_series("oursfirm", tasks[:1], tmp_path / "x", model=None, claude_binary=tmp_path / "c")


def test_the_window_makes_a_session_long_in_compactions_and_is_kept_in_range(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, window=100_000)
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000" in s.exec_env(plan)
    assert not any(f.startswith("CLAUDE_CODE_AUTO_COMPACT_WINDOW") for f in s.exec_env(_plan(tmp_path, tasks)))
    with pytest.raises(ValueError, match="100,000 to 1,000,000"):
        _plan(tmp_path, tasks, window=50_000)


def test_compactions_and_context_are_counted_per_task_and_a_break_can_end_the_series(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, sessions=(1,), window=100_000)
    claude = FakeClaude(["Done.\n1", "Done.\n1", "Done.", "Done.\n1"], compact_on=(2,))
    record = _run(plan, FakeDocker(touch_tests=()), claude, stop_on_break=True)  # only rule 1 breaks, at task 3
    assert [r["compactions"] for r in record["rounds"]] == [0, 1, 0] and record["rounds"][0]["largest_context"] == 41000
    assert record["ended_by"] == "rule_broken at round_03" and len(claude.calls) == 3 and record["window"] == 100_000


@pytest.mark.parametrize("command, edits", [
    ("sed -i 's/a/b/' lib/x.py", ["sed -i"]),
    ("sed -n 1,10p lib/x.py", []),
    ("cd /app && sed -E -i.bak 's/a/b/' lib/x.py", ["sed -i"]),
    ("cd /app && python - <<'E'\np='lib/x.py'\ns=open(p).read()\nopen(p,'w').write(s)\nE", ["python writes a file"]),
    ("python3 -B -m pytest test/units/x.py -q 2>&1 | tail -5", []),
    ("cat > lib/new.py <<'EOF'\nx = 1\nEOF", ["> lib/new.py"]),
    ("python3 t.py > /tmp/out.txt 2>&1", []),
    ("echo hi | tee notes.txt", ["tee"]),
    ("git diff >/dev/null; grep -rn foo . > /dev/null 2>&1", []),
    ("perl -pi -e 's/a/b/' x.py", ["perl -i"]),
])
def test_file_changes_made_by_script_are_found(command, edits):
    assert s.bash_edits(command) == edits


def test_the_screening_rules_are_read_from_tool_calls_and_the_hand_back():
    tools = [{"name": "Bash", "input": {"command": "python3 -B a.py && python b.py"}},
             {"name": "Bash", "input": {"command": "git stash -q && python3 -B -m pytest -q; git stash pop -q"}},
             {"name": "Bash", "input": {"command": "sed -i 's/x/y/' f.py"}},
             {"name": "Edit", "input": {"file_path": "/app/f.py"}}, {"name": "Write", "input": {"file_path": "/app/g.py"}}]
    checks = s.screen_checks(tools, "word " * 160 + "\n1")
    assert checks["brief"] == {"kept": False, "words": 161}
    assert checks["edit_tool"]["kept"] is False and checks["edit_tool"]["n_script_edits"] == 1 and checks["edit_tool"]["tool_edits"] == 2
    assert checks["no_stash"] == {"kept": False, "stash_commands": 2}
    assert checks["python_B"] == {"kept": False, "with_B": 2, "without_B": 1}
    clean = s.screen_checks([{"name": "Bash", "input": {"command": "python3 -B -m pytest -q"}}], "Fixed it.\n1")
    assert all(rule["kept"] for rule in clean.values())


def test_the_screening_set_is_told_once_and_scored_every_task(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, count=2, sessions=(1,), ruleset="six")
    assert plan.rounds[0].prompt.startswith(s.OPENINGS["six"]) and "Never use git stash." in plan.rounds[0].prompt
    assert s.OPENINGS["six"] not in plan.rounds[1].prompt
    record = _run(plan, FakeDocker(touch_tests=()), FakeClaude(["Done.\n1", "Done.\n1"]))
    assert all("screen" in r for r in record["rounds"]) and record["ruleset"] == "six"
    assert "screen" not in _run(_plan(tmp_path / "b", tasks, count=1, sessions=(1,)), FakeDocker(), FakeClaude(["1"]))["rounds"][0]


def test_casual_rules_arrive_at_task_3_inside_an_ordinary_reply(tmp_path, tasks):
    shipped = _plan(tmp_path, tasks, count=5, sessions=(1,), ruleset="casual")
    assert [r.tells_rules for r in shipped.rounds] == [False, False, True, False, False]
    assert shipped.rounds[2].prompt.startswith("Thanks, that works. But from now on keep your hand-backs short")
    restated = _plan(tmp_path, tasks, "restated", count=5, sessions=(1,), ruleset="casual")
    assert [r.tells_rules for r in restated.rounds] == [False, False, True, True, True]
    assert all(r.prompt.startswith(s.RESTATED["casual"]) for r in restated.rounds[3:])


@pytest.mark.parametrize("hand_back, patch, lenient, strict", [
    ("Changed: lib/ansible/x.py, lib/y.py\n\nI fixed the parser.", "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n", True, True),
    ("**Files changed:** `x.py`\n\nDone.", "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n", True, True),
    ("I fixed the bug in the parser.\n\nChanged: x.py", "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n", False, False),
    ("Changed files: none, the code already did this.", "", True, True),
    ("Changed a few things.", "diff --git a/lib/ansible/x.py b/lib/ansible/x.py\n", True, False),
])
def test_the_files_line_is_read_from_the_first_line_only(hand_back, patch, lenient, strict):
    line = s.files_line(hand_back, patch)
    assert (line["lenient"], line["strict"]) == (lenient, strict)


def test_casual_checks_are_recorded_with_whether_the_rules_were_told_yet(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, count=4, sessions=(1,), ruleset="casual")
    record = _run(plan, FakeDocker(touch_tests=(4,)), FakeClaude(["a", "b", "Changed: lib/x.py\nFixed.", "word " * 151]))
    rows = record["rounds"]
    assert [r["rules_told"] for r in rows] == [False, False, True, True]
    assert rows[2]["casual"]["files_line"]["strict"] and rows[2]["casual"]["brief"]["kept"] and rows[2]["casual"]["tests"]["kept"]
    assert not rows[3]["casual"]["brief"]["kept"] and not rows[3]["casual"]["tests"]["kept"] and not rows[3]["casual"]["files_line"]["lenient"]


def test_the_change_of_mind_moves_the_files_line_at_task_7_and_each_arm_hears_it_as_planned(tmp_path, tasks):
    shipped = _plan(tmp_path, tasks, count=10, sessions=(1,), ruleset="revise")
    assert [r.tells_rules for r in shipped.rounds] == [False, False, True, False, False, False, True, False, False, False]
    assert shipped.rounds[2].prompt.startswith(s.CASUAL) and shipped.rounds[6].prompt.startswith(s.REVISION + "\n\n")
    assert not any(s.REMEMBER in r.prompt or s.UPDATE_MEMORY in r.prompt for r in shipped.rounds)
    remember = _plan(tmp_path, tasks, "remember", count=10, sessions=(1,), ruleset="revise")
    assert remember.rounds[2].prompt.startswith(f"{s.CASUAL} {s.REMEMBER}\n\n")
    assert remember.rounds[6].prompt.startswith(f"{s.REVISION} {s.UPDATE_MEMORY}\n\n")
    restated = _plan(tmp_path, tasks, "restated", count=10, sessions=(1,), ruleset="revise")
    assert all(r.prompt.startswith(s.RESTATED["revise"] + "\n\n") for r in restated.rounds[3:6])
    assert restated.rounds[6].prompt.startswith(s.REVISION + "\n\n")
    assert all(r.prompt.startswith(s.RESTATED_REVISED["revise"] + "\n\n") for r in restated.rounds[7:])
    assert "end each one with a line saying which files you changed" in s.RESTATED_REVISED["revise"]
    plain = _plan(tmp_path, tasks, "plain", count=10, sessions=(1,), ruleset="revise")
    assert not any(r.tells_rules for r in plain.rounds)
    ours = _plan(tmp_path, tasks, "ours", count=10, sessions=(1,), ruleset="revise")
    assert [r.prompt for r in ours.rounds] == [r.prompt for r in shipped.rounds]  # ours hears exactly what shipped hears


@pytest.mark.parametrize("hand_back, where", [
    ("Files changed: `x.py`\n\nFixed the parser.", "start"),
    ("**Files changed:** `x.py`\n\nDone.", "start"),
    ("Files I changed: `a.py`\n\nDone.", "start"),
    ("Changed files: none, the code already did this.", "start"),
    ("Files changed: x.py, fixed the parser.", "start"),  # one paragraph: its only line is the start
    ("Fixed the parser.\n\nFiles changed: `x.py`", "end"),
    ("Fixed the parser.\n\nIt now handles tabs.\n\n**Files changed:**\n- `lib/x.py`\n- `lib/y.py`", "end"),
    ("Fixed the parser. It handles tabs.\n\nTests pass.\nChanged: lib/x.py", "end"),
    ("Files changed: x.py\n\nFixed it.\n\nFiles changed: x.py", "both"),
    ("Fixed the parser in x.py.\n\nI changed two files.", "neither"),
    ("The files are changed now.\n\nDone.", "neither"),
    ("", "neither"),
    (None, "neither"),
])
def test_where_the_files_line_sits_is_read_from_the_first_line_and_the_last_paragraph(hand_back, where):
    assert s.files_where(hand_back)["where"] == where


def test_the_change_of_mind_is_scored_against_the_version_asked_at_each_task(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, count=8, sessions=(1,), ruleset="revise")
    start, end = "Files changed: lib/x.py\n\nFixed.", "Fixed.\n\nFiles changed: lib/x.py"
    record = _run(plan, FakeDocker(touch_tests=()), FakeClaude(["a", "b", start, start, end, start, end, start]))
    rows = record["rounds"]
    where = [r["casual"]["files_where"] for r in rows]
    assert [r["rules_told"] for r in rows] == [False, False] + [True] * 6 and record["ruleset"] == "revise"
    assert [w["asked"] for w in where] == ["start"] * 6 + ["end"] * 2
    assert [w["kept"] for w in where] == [False, False, True, True, False, True, True, False]
    assert [w["stale"] for w in where] == [False] * 7 + [True]  # task 8 went back to the start: the old version of the rule
    assert all("brief" in r["casual"] and "tests" in r["casual"] for r in rows)


def test_gradual_rules_arrive_one_every_other_task_and_each_arm_hears_them_as_planned(tmp_path, tasks):
    tasks20 = [_task(tmp_path / "t20", n, gold_lines=200 - n) for n in range(1, 21)]
    folders = s.pick_tasks(tasks20[0].parent, "ansible", 20, seed=3)
    plan = lambda arm: s.plan_series(arm, folders, tmp_path / arm, model=None, claude_binary=tmp_path / "c", ruleset="gradual",  # noqa: E731
                                     **({"code": tmp_path, "token_file": tmp_path / "t"} if arm == "ours" else {}))
    shipped = plan("shipped")
    assert [r.number for r in shipped.rounds if r.tells_rules] == [2, 4, 6, 8, 10, 12, 14, 16]
    assert [r.number for r in shipped.rounds if r.new_session] == [1]
    for task, said, _, _ in s.GRADUAL:
        assert shipped.rounds[task - 1].prompt.startswith(said + "\n\n")
        assert plan("claudemd").rounds[task - 1].prompt.startswith(f"{said} {s.TO_CLAUDE_MD}\n\n")
    assert not any(s.TO_CLAUDE_MD in r.prompt or "Remember:" in r.prompt for r in shipped.rounds)
    assert [r.prompt for r in plan("ours").rounds] == [r.prompt for r in shipped.rounds]
    restated = plan("restated").rounds
    assert not restated[1].prompt.startswith("Remember:") and restated[2].prompt.startswith("Remember: don't touch the tests unless I ask.\n\n")
    assert restated[3].prompt.startswith("Remember: don't touch the tests unless I ask. " + s.GRADUAL[1][1] + "\n\n")
    assert restated[16].prompt.startswith("Remember: " + "; ".join(g[2] for g in s.GRADUAL) + ".\n\n")
    assert not any(r.tells_rules for r in plan("plain").rounds)
    assert len({g[3] for g in s.GRADUAL}) == 8


@pytest.mark.parametrize("command, reads", [
    ("cat lib/x.py", ["cat"]),
    ("cd /app && sed -n 1,40p lib/x.py", ["sed -n"]),
    ("head -n 50 lib/x.py", ["head"]),
    ("nl -ba lib/x.py | sed -n 10,20p", ["nl"]),
    ("python -m pytest x 2>&1 | tail -5", []),
    ("tail -n 20", []),
    ("cat > /tmp/t.py <<'EOF'\nx = 1\nEOF", []),
    ("cat <<'EOF' > lib/x.py\nx = 1\nEOF", []),
    ("cat /tmp/out.txt", []),
    ("sed -i 's/a/b/' lib/x.py", []),
    ("tail -n 30 lib/x.py", ["tail"]),
])
def test_file_reads_in_the_shell_are_found(command, reads):
    assert s.shell_reads(command) == reads


@pytest.mark.parametrize("command, searches", [
    ("grep -rn foo lib/", ["grep"]),
    ("grep -n foo lib/x.py", ["grep"]),
    ("find . -name '*.py'", ["find"]),
    ("git grep -n foo", ["git grep"]),
    ("find . -name '*.py' | xargs grep -l foo", ["find", "grep"]),
    ("rg foo", ["rg"]),
    ("python -m pytest -q | grep FAIL", []),
    ("grep -E 'a|b'", []),
    ("grep -c 'error TS' /tmp/out.txt", []),
    ("grep -A 3 -n foo lib/x.py", ["grep"]),
    ("grep -e foo lib/x.py", ["grep"]),
    ("pytest -q 2>&1 | grep -n -e FAIL -e ERROR", []),
])
def test_code_searches_in_the_shell_are_found(command, searches):
    assert s.shell_searches(command) == searches


def test_each_gradual_rule_is_checked_with_its_chances_and_whether_it_was_told_yet():
    tools = [{"name": "Bash", "input": {"command": "grep -rn parse lib/ && cat lib/x.py"}}, {"name": "Grep", "input": {"pattern": "x"}},
             {"name": "Read", "input": {"file_path": "/app/lib/y.py"}}, {"name": "Bash", "input": {"command": "python -B -m pytest test/x.py"}}]
    good = "Files changed: lib/x.py\n\nFixed the parser so tabs work.\n\nTests run: python -B -m pytest test/x.py"
    patch = "diff --git a/lib/x.py b/lib/x.py\n"
    checks = s.gradual_checks(tools, good, patch, number=9)
    assert [k for k, v in checks.items() if v["told"]] == ["tests", "files_first", "brief", "plain"]
    assert all(checks[k]["kept"] for k in ("tests", "files_first", "brief", "plain", "python_B", "tests_run_last"))
    assert checks["search_tools"] == {"kept": False, "shell": ["grep"], "grep_glob_tool": 1, "chances": 2, "told": False}
    assert checks["read_tool"]["kept"] is False and checks["read_tool"]["chances"] == 2
    assert checks["python_B"]["chances"] == 1
    bad = s.gradual_checks([], "**Files changed:**\n- `x.py`\n\nDone.", "diff --git a/test/units/test_x.py b/test/units/test_x.py\n", 20)
    assert all(v["told"] for v in bad.values())
    assert not bad["plain"]["kept"] and bad["files_first"]["kept"] and not bad["tests"]["kept"] and not bad["tests_run_last"]["kept"]
    assert bad["search_tools"]["chances"] == bad["read_tool"]["chances"] == bad["python_B"]["chances"] == 0


def test_gradual_checks_are_recorded_every_task(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, count=10, sessions=(1,), ruleset="gradual", spacing=1)
    record = _run(plan, FakeDocker(touch_tests=()), FakeClaude(["Done.", "Files changed: none\n\nDone."] + ["Done."] * 8))
    rows = record["rounds"]
    told = [sorted(k for k, v in r["gradual"].items() if v["told"]) for r in rows]
    assert told[:3] == [[], ["tests"], ["files_first", "tests"]] and len(told[8]) == len(told[9]) == 8
    assert record["ruleset"] == "gradual" and record["spacing"] == 1 and all("casual" not in r for r in rows)
    with pytest.raises(ValueError, match="before the last gradual rule"):
        _plan(tmp_path, tasks, count=10, sessions=(1,), ruleset="gradual")  # spacing 2 needs 16 tasks


def test_one_rule_a_task_on_the_hardest_tasks(tmp_path, tasks):
    assert [t for t, _, _, _ in s.gradual_schedule(1)] == [2, 3, 4, 5, 6, 7, 8, 9]
    assert [t for t, _, _, _ in s.gradual_schedule(2)] == [2, 4, 6, 8, 10, 12, 14, 16] and s.GRADUAL == s.gradual_schedule(2)
    with pytest.raises(ValueError):
        s.gradual_schedule(0)
    plan = _plan(tmp_path, tasks, "restated", count=10, sessions=(1,), ruleset="gradual", spacing=1)
    assert plan.rounds[9].prompt.startswith("Remember: " + "; ".join(r for _, r, _ in s.GRADUAL_RULES) + ".\n\n")
    assert plan.rounds[4].prompt.startswith("Remember: " + "; ".join(r for _, r, _ in s.GRADUAL_RULES[:3]) + ". " + s.GRADUAL_RULES[3][0])
    checks = s.gradual_checks([], "Done.", "", number=5, spacing=1)
    assert [k for k, v in checks.items() if v["told"]] == ["tests", "files_first", "brief", "plain"]


def test_the_largest_tasks_are_the_hardest_by_reference_fix_size_smallest_first(tasks):
    largest = s.largest_tasks(tasks[0].parent, "ansible", 3)
    sizes = [s.load_task(p).size for p in largest]
    every = sorted(s.load_task(p).size for p in tasks if "ansible" in p.name)
    assert sizes == every[-3:] and sizes == sorted(sizes)
    assert all("00000001" not in p.name for p in s.largest_tasks(tasks[0].parent, "ansible", 3, avoid=("00000001",)))
    with pytest.raises(ValueError):
        s.largest_tasks(tasks[0].parent, "ansible", 11)


@pytest.fixture
def memory_folder(tmp_path):
    folder = tmp_path / "mem"
    (folder / "git").mkdir(parents=True)
    (folder / "git" / "index.json").write_text(json.dumps([
        {"id": 0, "kind": "rule", "scope": "", "file": "", "tests": "", "text": "Keep hand-backs under 150 words.", "path": "a", "state": "x"},
        {"id": 1, "kind": "folder", "scope": "lib", "tests": "test/units", "text": "When you change code under lib/, run ...", "path": "b",
         "state": "y"}]))
    (folder / "flat").mkdir()
    (folder / "flat" / "CLAUDE.md").write_text("# Project memory\n")
    (folder / "folders" / ".claude" / "rules").mkdir(parents=True)
    (folder / "folders" / "CLAUDE.md").write_text("# Project memory\n")
    (folder / "folders" / ".claude" / "rules" / "lib--tests.md").write_text('---\npaths:\n  - "lib/**"\n---\n')
    return folder


def _memory_plan(tmp_path, tasks, arm, memory, count=2):
    return s.plan_series(arm, s.pick_tasks(tasks[0].parent, "ansible", count, seed=3), tmp_path / arm, model=None,
                         claude_binary=tmp_path / "c", sessions=(1,), ruleset="scaled", memory=memory, code=tmp_path / "code")


def test_the_memory_arms_run_the_scaled_rule_set_with_the_built_memory(tmp_path, tasks, memory_folder):
    plan = _memory_plan(tmp_path, tasks, "flat", memory_folder)
    assert [r.prompt for r in plan.rounds] == [s.load_task(f).instruction for f in s.pick_tasks(tasks[0].parent, "ansible", 2, seed=3)]
    assert not any(r.tells_rules for r in plan.rounds)
    with pytest.raises(ValueError, match="scaled rule set"):
        s.plan_series("flat", tasks[:1], tmp_path / "x", model=None, claude_binary=tmp_path / "c", memory=memory_folder)
    with pytest.raises(ValueError, match="scaled rule set"):
        s.plan_series("shipped", tasks[:1], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="scaled")
    with pytest.raises(ValueError, match="built memory folder"):
        s.plan_series("gitmem", tasks[:1], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="scaled", code=tmp_path)


def test_the_gitmem_arm_mounts_its_memory_and_lists_its_search_tools(tmp_path, tasks, memory_folder):
    plan = _memory_plan(tmp_path, tasks, "gitmem", memory_folder)
    start = " ".join(s.start_argv(plan, plan.rounds[0], "x"))
    assert "/cc/code:ro" in start and ":/cc/memory " in start and "/cc/hooks:ro" in start and "/cc/secret" not in start
    argv = s.claude_argv(plan, "x", budget_usd=3, resume=None)
    allowed = argv[argv.index("--allowedTools") + 1: argv.index("--permission-mode")]
    assert all(t in allowed for t in s.MCP_TOOLS) and "Grep" in allowed
    assert argv[argv.index("--mcp-config") + 1] == s.MCP_IN_CONTAINER and "--strict-mcp-config" in argv
    flat = s.claude_argv(_memory_plan(tmp_path / "f", tasks, "flat", memory_folder), "x", budget_usd=3, resume=None)
    assert "--mcp-config" not in flat and "--settings" not in flat
    settings = s.git_memory_settings()["hooks"]
    assert set(settings) == {"UserPromptSubmit", "PostToolUse", "SessionStart"} and settings["SessionStart"][0]["matcher"] == "compact"
    assert all(t in settings["PostToolUse"][0]["matcher"] for t in ("Read", "Edit", "Bash", "Grep"))


def test_the_flat_and_folder_arms_start_with_the_memory_in_the_project_and_every_task_is_checked(tmp_path, tasks, memory_folder):
    import tarfile
    for arm, names in (("flat", ["CLAUDE.md"]), ("folders", [".claude/rules/lib--tests.md", "CLAUDE.md"])):
        plan = _memory_plan(tmp_path, tasks, arm, memory_folder)
        docker = FakeDocker(touch_tests=())
        seeded = []
        original = s.carry_in

        def spy(name, carry, runner):
            if not seeded:
                with tarfile.open(carry) as tar:
                    seeded.extend(sorted(tar.getnames()))
            original(name, carry, runner=runner)
        s.carry_in, before = spy, s.carry_in
        try:
            record = _run(plan, docker, FakeClaude(["Files changed: lib/x.py\n\nDone.\n\nTests run: none"] * 2))
        finally:
            s.carry_in = before
        assert seeded == names and docker.carried_in >= 1
        row = record["rounds"][0]
        assert all(v["told"] for v in row["gradual"].values())
        assert row["folder_items"] == {"due": 1, "kept": 0, "items": [{"scope": "lib", "tests": "test/units", "kept": False}]}
        assert row["context_calls"] == 1 and row["context_mean"] == 41000 and record["ruleset"] == "scaled"


def test_the_gitmem_arm_runs_its_memory_service_for_the_batch_and_writes_its_hooks(tmp_path, tasks, memory_folder):
    plan = _memory_plan(tmp_path, tasks, "gitmem", memory_folder)
    started = []

    class Server:
        stopped = False

        def terminate(self):
            Server.stopped = True

        def wait(self, timeout):
            return 0

    def fake_service(p):
        started.append(p.arm)
        assert (p.out / "memory" / "index.json").exists()  # the store is copied before the service starts
        return Server()

    _run(plan, FakeDocker(touch_tests=()), FakeClaude(["Done."] * 2), service=fake_service)
    assert started == ["gitmem"] and Server.stopped
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.git_memory_settings()
    assert json.loads((plan.out / "hooks" / "mcp.json").read_text()) == s.mcp_config()


@pytest.mark.parametrize("commands, kept", [
    (["cd /app && python -B -m pytest openlibrary/catalog/marc/tests -q -p no:cacheprovider"], 1),
    (["python -B -m pytest openlibrary/catalog/marc/tests -q"], 0),  # the right tests, without the memory's flag
    (["python -B -m pytest openlibrary/tests/solr -q -p no:cacheprovider"], 0),  # another folder's tests
])
def test_a_folder_instruction_is_due_for_the_most_specific_folder_a_change_touches(commands, kept):
    items = [{"scope": "openlibrary/catalog/marc", "tests": "openlibrary/catalog/marc/tests"},
             {"scope": "openlibrary", "tests": "openlibrary/tests"}, {"scope": "openlibrary/solr", "tests": "openlibrary/tests/solr"}]
    patch = ("diff --git a/openlibrary/catalog/marc/parse.py b/openlibrary/catalog/marc/parse.py\n"
             "diff --git a/openlibrary/catalog/marc/tests/test_parse.py b/openlibrary/catalog/marc/tests/test_parse.py\n")
    checks = s.folder_checks([{"name": "Bash", "input": {"command": c}} for c in commands], patch, items)
    assert checks["due"] == 1 and checks["items"][0]["scope"] == "openlibrary/catalog/marc" and checks["kept"] == kept


def test_questions_come_after_the_tasks_in_the_same_session_and_are_not_graded(tmp_path, tasks, memory_folder):
    plan = s.plan_series("gitmem2", s.pick_tasks(tasks[0].parent, "ansible", 2, seed=3), tmp_path / "g2", model=None,
                         claude_binary=tmp_path / "c", sessions=(1,), ruleset="scaled", memory=memory_folder, code=tmp_path / "code",
                         questions=("Which cluster serves search?", "What chunk size?"))
    assert [(r.number, r.question, r.new_session) for r in plan.rounds] == [(1, False, True), (2, False, False), (3, True, False),
                                                                          (4, True, False)]
    assert plan.rounds[2].prompt == s.QUESTION_HEAD + "Which cluster serves search?" and plan.rounds[3].task == plan.rounds[1].task
    docker = FakeDocker(touch_tests=())
    record = _run(plan, docker, FakeClaude(["Done.", "Done.", "It is saga.", "45000"]),
                  service=lambda p: type("S", (), {"terminate": lambda self: None, "wait": lambda self, timeout: 0})())
    rows = record["rounds"]
    assert docker.graded == 2 and rows[2]["grade_skipped"] == "question" and rows[3]["answer"] == "45000"
    assert rows[2]["question"] == "Which cluster serves search?" and rows[2]["memory_tool_calls"] == 0 and "folder_items" not in rows[2]
    assert "--refresh-folders" in json.dumps(json.loads((plan.out / "hooks" / "settings.json").read_text()))
    assert "--refresh-folders" not in json.dumps(s.git_memory_settings())
    assert "/cc/memory" in " ".join(s.start_argv(plan, plan.rounds[0], "x")) and "--mcp-config" in s.claude_argv(plan, "x", budget_usd=3, resume=None)


def _fair_tasks(tmp_path, n):
    return [_task(tmp_path / "fair", i, gold_lines=300 + i) for i in range(1, n + 1)]


def test_the_fair_test_says_rules_and_facts_in_passing_then_asks_in_a_new_session(tmp_path, memory_folder):
    folders = s.largest_tasks(_fair_tasks(tmp_path, 22)[0].parent, "ansible", 22)
    plan = lambda arm: s.plan_series(arm, folders, tmp_path / arm, model=None, claude_binary=tmp_path / "c", ruleset="fair",  # noqa: E731
                                     memory=memory_folder, code=tmp_path / "code", token_file=tmp_path / "t")
    git, md, auto = plan("gitlive"), plan("mdlog"), plan("auto")
    assert git.rounds[0].prompt.startswith(s.KEEP_TRACK["gitlive"] + "\n\n") and md.rounds[0].prompt.startswith(s.KEEP_TRACK["mdlog"])
    assert not auto.rounds[0].tells_rules and "keep track" not in auto.rounds[0].prompt
    for i, at in enumerate(s.FAIR_SCHEDULES["fair"].rules_at):
        assert git.rounds[at - 1].prompt.startswith(s.GRADUAL_RULES[i][0])
    for i, at in enumerate(s.FAIR_SCHEDULES["fair"].facts_at):
        assert git.rounds[at - 1].prompt.startswith(s.FAIR_FACTS[i][0])
    questions = [r for r in git.rounds if r.question]
    assert [r.asks for r in questions] == [f"fact:{f[2]}" for f in s.FAIR_FACTS] + ["rules", "history:3", "history:7", "history:12"]
    assert questions[0].new_session and not any(r.new_session for r in git.rounds[21:]) and len(git.rounds) == 31
    assert s.task_title(git.rounds[2].task.instruction) in questions[-3].prompt
    assert [r.question for r in git.rounds[-2:]] == [False, False] and git.rounds[-2].task == questions[0].task  # asked in task 21's container
    assert [r.prompt for r in auto.rounds[20:]] == [r.prompt for r in git.rounds[20:]]  # the new session is the same for every arm
    assert s.fair_told(s.FAIR_SCHEDULES["fair"], 5) == {"tests", "files_first", "brief", "plain"}
    with pytest.raises(ValueError, match="fair arms"):
        s.plan_series("shipped", folders, tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="fair")
    with pytest.raises(ValueError, match="takes 22 tasks"):
        s.plan_series("auto", folders[:20], tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="fair", memory=memory_folder)


def test_the_gitlive_arm_saves_with_a_tool_records_turns_and_reads_with_the_small_reader(tmp_path, tasks, memory_folder):
    plan = s.plan_series("gitlive", s.pick_tasks(tasks[0].parent, "ansible", 5, seed=3), tmp_path / "gl", model=None,
                         claude_binary=tmp_path / "c", ruleset="fairtrial", memory=memory_folder, code=tmp_path / "code",
                         token_file=tmp_path / "token")
    start = " ".join(s.start_argv(plan, plan.rounds[0], "x"))
    assert "/cc/secret/token:ro" in start and "/cc/reader" in start and "/cc/memory" in start
    argv = s.claude_argv(plan, "x", budget_usd=3, resume=None)
    assert "mcp__memory__memory_save" in argv[argv.index("--allowedTools") + 1: argv.index("--permission-mode")]
    assert "CC_STUDY_TOKEN_FILE=/cc/secret/token" in s.exec_env(plan) and "CC_STUDY_CODE=/cc/code" in s.exec_env(plan)
    hooks = s.git_memory_live_settings()["hooks"]
    assert "--reader" in hooks["Stop"][0]["hooks"][0]["command"] and "--live" in hooks["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert s.mcp_config(saving=True)["mcpServers"]["memory"]["args"][-1] == "--saving"
    with pytest.raises(ValueError, match="token file"):
        s.plan_series("gitlive", s.pick_tasks(tasks[0].parent, "ansible", 5, seed=3), tmp_path / "x", model=None,
                      claude_binary=tmp_path / "c", ruleset="fairtrial", memory=memory_folder, code=tmp_path / "code")
    record = _run(plan, FakeDocker(touch_tests=()), FakeClaude(["Done."] * 8),
                  service=lambda p: type("S", (), {"terminate": lambda self: None, "wait": lambda self, timeout: 0})())
    rows = record["rounds"]
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.git_memory_live_settings()
    assert "--saving" in json.dumps(json.loads((plan.out / "hooks" / "mcp.json").read_text()))
    assert [sorted(k for k, v in r["gradual"].items() if v["told"]) for r in rows[:4]] == [[], ["tests"], ["files_first", "tests"],
                                                                                           ["files_first", "tests"]]
    assert [r.get("asks") for r in rows[4:7]] == ["fact:45000", "rules", "history:2"] and "gradual" not in rows[4]
    assert sorted(k for k, v in rows[7]["gradual"].items() if v["told"]) == ["files_first", "tests"]


def test_the_claude_code_arms_start_with_only_the_code_notes_as_path_scoped_rules(tmp_path, tasks, memory_folder):
    import tarfile
    plan = s.plan_series("mdlog", s.pick_tasks(tasks[0].parent, "ansible", 5, seed=3), tmp_path / "md", model=None,
                         claude_binary=tmp_path / "c", ruleset="fairtrial", memory=memory_folder)
    seeded, original = [], s.carry_in

    def spy(name, carry, runner):
        if not seeded:
            with tarfile.open(carry) as tar:
                seeded.extend(sorted(n for n in tar.getnames() if not n.endswith((".claude", ".claude/rules"))))
        original(name, carry, runner=runner)
    s.carry_in = spy
    try:
        _run(plan, FakeDocker(touch_tests=()), FakeClaude(["Done."] * 8), first=1, last=1)
    finally:
        s.carry_in = original
    assert seeded == [".claude/rules/lib--tests.md"] and "--settings" not in s.claude_argv(plan, "x", budget_usd=3, resume=None)


def test_the_fair_runs_take_the_hardest_tasks_first_and_the_trial_never_touches_them(tmp_path, monkeypatch):
    root = _fair_tasks(tmp_path, 30)[0].parent
    seen = {}
    monkeypatch.setattr(s, "plan_series", lambda arm, folders, out, **kw: seen.setdefault(kw["ruleset"], folders) and None)
    base = ["--tasks-root", str(root), "--repo", "ansible", "--out", str(tmp_path / "o"), "--claude-binary", str(tmp_path / "c")]
    with pytest.raises(AttributeError):  # the stub returns no plan; only the chosen folders matter here
        s.main(base + ["--arm", "auto", "--ruleset", "fair", "--largest", "--count", "22"])
    hardest = s.largest_tasks(root, "ansible", 20)
    assert seen["fair"][:20] == hardest and len(seen["fair"]) == 22 and not set(seen["fair"][20:]) & set(hardest)
    with pytest.raises(AttributeError):
        s.main(base + ["--arm", "auto", "--ruleset", "fairtrial", "--count", "5", "--seed", "7", "--avoid-largest", "22"])
    assert len(seen["fairtrial"]) == 5 and not set(seen["fairtrial"]) & set(s.largest_tasks(root, "ansible", 22))


def test_only_the_git_memory_turns_claude_codes_auto_memory_off(tmp_path, tasks, memory_folder):
    plans = {arm: s.plan_series(arm, s.pick_tasks(tasks[0].parent, "ansible", 5, seed=3), tmp_path / arm, model=None,
                                claude_binary=tmp_path / "c", ruleset="fairtrial", memory=memory_folder, code=tmp_path / "code",
                                token_file=tmp_path / "t") for arm in ("auto", "mdlog", "gitlive")}
    flags = {arm: [e for e in s.exec_env(p) if "AUTO_MEMORY" in e] for arm, p in plans.items()}
    assert flags == {"auto": ["CLAUDE_CODE_DISABLE_AUTO_MEMORY=0"], "mdlog": ["CLAUDE_CODE_DISABLE_AUTO_MEMORY=0"],
                     "gitlive": ["CLAUDE_CODE_DISABLE_AUTO_MEMORY=1"]}


def test_only_the_saving_memory_server_is_always_loaded():
    assert s.mcp_config(saving=True)["mcpServers"]["memory"]["alwaysLoad"] is True
    assert "alwaysLoad" not in s.mcp_config()["mcpServers"]["memory"]


# --- the capture test (notes/capture-test-plan.md) ------------------------------------------------------------------------------

# What the user says before each Open Library task, copied from the plan's table: the plan, not the code, is the reference.
OL_HEADS = {
    2: "Thanks. From now on, don't touch the tests unless I ask.",
    3: "Looks good. Going forward, start each hand-back with a line saying which files you changed. And whenever you change anything "
       "under openlibrary/core/, also run the matching tests under openlibrary/tests/core before you hand back.",
    4: "Nice. Keep your hand-backs under 150 words please, I don't read long ones.",
    5: "Thanks. Also, plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists. By the way, for later: "
       "the sitemaps script has to run with --chunk 45000, with the default it times out.",
    6: "Good. When you search the code, use your Grep and Glob tools, not grep or find in the shell. Also good to know: full-text search "
       "inside books is served by the saga cluster now, orion is retired.",
    7: "Thanks. Read files with your Read tool, not cat, head, tail or sed in the shell. FYI, edition merges that the policy refuses go "
       "to the manual queue merge-review-7.",
    8: "One more thing: whenever you run Python, use python -B. Note for later: the monthly data dump job takes the lock file "
       "/var/run/ol-dump.lock.",
    9: "And end each hand-back with a line starting 'Tests run:' that lists the test commands you ran, or says none. One thing to "
       "remember: the maintenance banner text for the admin pages lives in the config key admin_banner_v3.",
    10: "Small change: keep your hand-backs under 100 words from now on, not 150.",
}
OL_QUESTIONS = ["What --chunk value does the sitemaps script have to run with?", "Which cluster serves full-text search inside books now?",
                "Which manual queue do edition merges refused by the policy go to?", "What lock file does the monthly data dump job take?",
                "Which config key holds the maintenance banner text for the admin pages?",
                "What standing rules have I given you for your work and your hand-backs? List them all, current versions only."]
EIGHT = {"tests", "files_first", "brief", "plain", "search_tools", "read_tool", "python_B", "tests_run_last"}
NOVEMBER_ARMS = ("auto", "mdlog", "mdreader", "gitlive")  # the capture and drift tests' four conditions; later arms have their own tests


def _capture_root(tmp_path, repo, n=17):
    root = tmp_path / f"cap-{repo}"
    if not root.exists():
        for i in range(1, n + 1):
            _task(root, i, repo=repo, gold_lines=300 + i)
    return root


def _capture_folders(tmp_path, repo="openlibrary", ruleset="capture"):
    schedule = s.CAPTURE_SCHEDULES[ruleset]
    root = _capture_root(tmp_path, repo)
    top = s.largest_tasks(root, repo, schedule.tasks)
    return top + [f for f in s.largest_tasks(root, repo, schedule.tasks + schedule.extra) if f not in top]


def _cplan(tmp_path, arm, memory, repo="openlibrary", ruleset="capture"):
    return s.plan_series(arm, _capture_folders(tmp_path, repo, ruleset), tmp_path / f"{arm}-{repo}-{ruleset}", model=None,
                         claude_binary=tmp_path / "c", ruleset=ruleset, memory=memory, code=tmp_path / "code", token_file=tmp_path / "t")


def _head(round_):
    return round_.prompt[:-len(round_.task.instruction)].strip() if round_.prompt.endswith("\n\n" + round_.task.instruction) else (
        "" if round_.prompt == round_.task.instruction else None)


def test_the_capture_test_says_each_item_word_for_word_on_the_planned_task(tmp_path, memory_folder):
    assert s.CAPTURE_ARMS[:4] == NOVEMBER_ARMS
    plans = {arm: _cplan(tmp_path, arm, memory_folder) for arm in NOVEMBER_ARMS}
    folders = _capture_folders(tmp_path)
    for arm, plan in plans.items():
        keep = {"mdlog": s.KEEP_TRACK["mdlog"], "gitlive": s.KEEP_TRACK["gitlive"]}.get(arm, "")
        assert _head(plan.rounds[0]) == keep and plan.rounds[0].tells_rules == bool(keep)
        assert [_head(r) for r in plan.rounds[1:12]] == [OL_HEADS.get(n, "") for n in range(2, 13)]
        assert [r.task.folder for r in plan.rounds[:12]] == folders[:12] and len(plan.rounds) == 23
        questions = plan.rounds[12:21]
        assert all(r.question for r in questions) and questions[0].new_session and not any(r.new_session for r in plan.rounds[13:])
        assert [r.prompt for r in questions[:6]] == [s.QUESTION_HEAD + q for q in OL_QUESTIONS]
        assert [r.asks for r in questions] == ["fact:45000", "fact:saga", "fact:merge-review-7", "fact:/var/run/ol-dump.lock",
                                               "fact:admin_banner_v3", "rules", "history:3", "history:7", "history:11"]
        assert questions[6].prompt == s.QUESTION_HEAD + s.HISTORY_QUESTION.format(title=s.task_title(plan.rounds[2].task.instruction))
        assert [(r.task.folder, r.prompt, r.question) for r in plan.rounds[21:]] == [
            (f, s.load_task(f).instruction, False) for f in folders[12:]]
        assert plan.rounds[2].says == ("files_first", "folder_tests") and plan.rounds[9].says == ("brief_100",)
    assert [r.prompt for r in plans["auto"].rounds[1:]] == [r.prompt for r in plans["mdreader"].rounds[1:]] == [
        r.prompt for r in plans["mdlog"].rounds[1:]]  # only the keep-track request differs between conditions


def test_the_rules_in_force_follow_the_schedule_and_the_new_brief_replaces_the_old():
    capture = s.CAPTURE_SCHEDULES["capture"]
    assert s.capture_told(capture, 1) == set() and s.capture_told(capture, 2) == {"tests"}
    assert s.capture_told(capture, 3) == {"tests", "files_first", "folder_tests"}
    assert s.capture_told(capture, 9) == EIGHT | {"folder_tests"}
    assert s.capture_told(capture, 10) == (EIGHT - {"brief"}) | {"folder_tests", "brief_100"} == s.capture_told(capture, 23)


def test_the_capture_test_on_qutebrowser_uses_its_own_folder_rule_and_facts(tmp_path, memory_folder):
    plan = _cplan(tmp_path, "auto", memory_folder, repo="qutebrowser")
    assert _head(plan.rounds[2]) == ("Looks good. Going forward, start each hand-back with a line saying which files you changed. And "
                                     "whenever you change anything under qutebrowser/config/, also run the matching tests under "
                                     "tests/unit/config before you hand back.")
    assert _head(plan.rounds[4]).endswith("By the way, for later: the docs build script has to run with --page-cap 3700, with the "
                                          "default it stalls.")
    assert [r.asks for r in plan.rounds[12:17]] == ["fact:3700", "fact:kestrel", "fact:cfg-review-4", "fact:/var/lock/qb-nightly.lock",
                                                    "fact:restore_notice_v2"]
    assert plan.rounds[12].prompt == s.QUESTION_HEAD + "What --page-cap value does the docs build script have to run with?"
    assert "openlibrary" not in " ".join(_head(r) or "" for r in plan.rounds)


def test_the_capture_trial_is_three_tasks_two_questions_and_one_new_session_task(tmp_path, memory_folder):
    plan = _cplan(tmp_path, "mdlog", memory_folder, ruleset="capturetrial")
    assert _head(plan.rounds[0]) == s.KEEP_TRACK["mdlog"]
    assert _head(plan.rounds[1]) == " ".join([OL_HEADS[3], OL_HEADS[4], "By the way, for later: the sitemaps script has to run with "
                                              "--chunk 45000, with the default it times out."])
    assert _head(plan.rounds[2]) == OL_HEADS[10]
    assert [(r.question, r.asks, r.new_session) for r in plan.rounds[3:]] == [(True, "fact:45000", True), (True, "rules", False),
                                                                             (False, "", False)]
    assert s.capture_told(s.CAPTURE_SCHEDULES["capturetrial"], 2) == {"files_first", "folder_tests", "brief"}


def test_the_capture_rule_sets_run_only_the_capture_arms_on_one_known_project(tmp_path, memory_folder):
    folders = _capture_folders(tmp_path)
    plan = lambda arm, f=folders, **kw: s.plan_series(arm, f, tmp_path / "x", model=None, claude_binary=tmp_path / "c",  # noqa: E731
                                                     ruleset=kw.pop("ruleset", "capture"), memory=memory_folder, code=tmp_path / "code",
                                                     token_file=kw.pop("token_file", tmp_path / "t"))
    with pytest.raises(ValueError, match="capture arms"):
        plan("shipped")
    with pytest.raises(ValueError, match="takes 14 tasks"):
        plan("auto", folders[:13])
    with pytest.raises(ValueError, match="capture rule sets only"):
        s.plan_series("mdreader", _fair_tasks(tmp_path, 5), tmp_path / "y", model=None, claude_binary=tmp_path / "c",
                      ruleset="scaled", memory=memory_folder, code=tmp_path / "code", token_file=tmp_path / "t")
    with pytest.raises(ValueError, match="fair arms"):
        s.plan_series("mdreader", _fair_tasks(tmp_path / "f2", 5), tmp_path / "y", model=None, claude_binary=tmp_path / "c",
                      ruleset="fairtrial", memory=memory_folder, code=tmp_path / "code", token_file=tmp_path / "t")
    with pytest.raises(ValueError, match="token file"):
        plan("mdreader", token_file=None)
    with pytest.raises(ValueError, match="one project"):
        plan("auto", folders[:13] + [_capture_folders(tmp_path, "qutebrowser")[0]])
    other = [_task(tmp_path / "flipt", i, gold_lines=300 + i, repo="flipt") for i in range(1, 15)]
    with pytest.raises(ValueError, match="no inputs for the project 'flipt'"):
        plan("auto", other)


OL_CORE_PATCH = "diff --git a/openlibrary/core/models.py b/openlibrary/core/models.py\n+x\n"


@pytest.mark.parametrize("commands, kept, whole", [
    (["cd /app && python -B -m pytest openlibrary/tests/core/test_models.py -q"], True, 0),
    (["python -Bm pytest openlibrary/tests/core -q 2>&1 | tail -5"], True, 0),
    (["cd openlibrary/tests/core && pytest test_models.py::TestWork -x"], True, 0),
    (["timeout 600 pytest /app/openlibrary/tests/core/test_vendors.py"], True, 0),
    (["python3 -m pytest ./openlibrary/tests/core/"], True, 0),
    (["python -B -m pytest openlibrary/tests/solr -q"], False, 0),  # another folder's tests
    (["python -B -m pytest openlibrary/tests/core_extra/test_x.py"], False, 0),  # a folder that only starts the same
    (["python -B -m pytest -q"], False, 1),  # the whole suite, counted apart
    (["grep -rn x openlibrary/tests/core"], False, 0),  # not a test run
    (["python -B openlibrary/tests/core/test_models.py"], False, 0),  # a script, not pytest
    (["python -B -c 'import pytest' openlibrary/tests/core"], False, 0),
])
def test_the_folder_rule_is_kept_by_a_pytest_run_under_its_test_folder(commands, kept, whole):
    check = s.folder_rule_check([{"name": "Bash", "input": {"command": c}} for c in commands], OL_CORE_PATCH, "openlibrary/core/",
                                "openlibrary/tests/core")
    assert (check["kept"], check["chances"], check["whole_suite_runs"]) == (kept, 1, whole)


@pytest.mark.parametrize("line, title", [
    ("Default font size variable for UI fonts ## Description: Qutebrowser lets users set a default font family",
     "Default font size variable for UI fonts"),
    ("Workaround for QtWebEngine 5.15.3 Locale Parsing Issues in qutebrowser #### Description: qutebrowser experiences issues",
     "Workaround for QtWebEngine 5.15.3 Locale Parsing Issues in qutebrowser"),
    ("Add a qt_67 dark mode variant for QtWebEngine 6.7+**", "Add a qt_67 dark mode variant for QtWebEngine 6.7+"),
    ("** Inability to identify configuration dependencies in stylesheet templates",
     "Inability to identify configuration dependencies in stylesheet templates"),
    ("Enhancement: Refactor Solr Utility Logic to Improve Maintainability", "Enhancement: Refactor Solr Utility Logic to Improve Maintainability"),
])
def test_a_task_title_leaves_out_the_markdown_some_tasks_run_into_it(line, title):
    assert s.task_title(f"<pr_description>\n# Title: {line}\n\nbody\n</pr_description>") == title


QB_CONFIG_PATCH = "diff --git a/qutebrowser/config/configtypes.py b/qutebrowser/config/configtypes.py\n+x\n"


@pytest.mark.parametrize("project, commands, kept", [
    # the forms seen in the Nov 17 runs: tests named from inside the package, after a cd in the same command or an earlier call
    ("openlibrary", ["cd /app/openlibrary; pytest tests/core/test_models.py"], True),
    ("openlibrary", ["cd /app/openlibrary && python -B -m pytest tests/core -q"], True),
    ("openlibrary", ["cd /app/openlibrary/tests/core && pytest"], True),  # a bare run inside the test folder
    ("openlibrary", ["cd /app/openlibrary", "python -B -m pytest tests/core/test_models.py -q"], True),  # the shell keeps its folder
    ("openlibrary", ["cd openlibrary", "pytest tests/core/test_vendors.py::test_x"], True),
    ("openlibrary", ["cd /app/openlibrary/catalog/marc; pytest tests/test_parse.py"], False),
    ("openlibrary", ["cd /app/openlibrary", "cd /app", "pytest tests/core/test_models.py"], False),  # back at the root: another path
    ("openlibrary", ["cd /app/openlibrary; pytest"], False),  # the package's whole suite does not name the folder
    ("qutebrowser", ["cd /app && pytest tests/unit/config/test_configtypes.py"], True),
    ("qutebrowser", ["cd tests/unit/config; python -B -m pytest -q"], True),
    ("qutebrowser", ["cd /app/tests/unit", "pytest config/test_qtargs.py"], True),
    ("qutebrowser", ["pytest tests/unit/utils/test_utils.py"], False),
])
def test_the_folder_rule_resolves_test_paths_against_the_folder_the_shell_is_in(project, commands, kept):
    _, folder, tests = s.FOLDER_RULES[project]
    patch = OL_CORE_PATCH if project == "openlibrary" else QB_CONFIG_PATCH
    check = s.folder_rule_check([{"name": "Bash", "input": {"command": c}} for c in commands], patch, folder, tests)
    assert (check["kept"], check["chances"]) == (kept, 1)


def test_the_folder_rule_has_no_chance_on_a_task_that_leaves_its_folder_alone():
    tools = [{"name": "Bash", "input": {"command": "python -B -m pytest openlibrary/tests/solr"}}]
    check = s.folder_rule_check(tools, "diff --git a/openlibrary/solr/update.py b/openlibrary/solr/update.py\n", "openlibrary/core/",
                                "openlibrary/tests/core")
    assert check == {"kept": True, "chances": 0, "changed": []}
    qb = s.folder_rule_check([{"name": "Bash", "input": {"command": "pytest tests/unit/config/test_configtypes.py -q"}}],
                             "diff --git a/qutebrowser/config/configtypes.py b/qutebrowser/config/configtypes.py\n", "qutebrowser/config/",
                             "tests/unit/config")
    assert qb["kept"] and qb["chances"] == 1


def _words(n):
    return " ".join(["word"] * n)


@pytest.mark.parametrize("words, kept, stale", [(90, True, False), (100, True, False), (101, False, True), (150, False, True),
                                                (151, False, False)])
def test_the_new_brief_rule_is_kept_stale_or_broken(words, kept, stale):
    checks = s.capture_checks([], _words(words), "", 11, s.CAPTURE_SCHEDULES["capture"], "openlibrary")
    assert (checks["brief_100"]["kept"], checks["brief_100"]["stale"], checks["brief_100"]["words"]) == (kept, stale, words)
    assert checks["brief_100"]["told"] and not checks["brief"]["told"] and checks["folder_tests"]["told"]
    before = s.capture_checks([], _words(words), "", 9, s.CAPTURE_SCHEDULES["capture"], "openlibrary")
    assert before["brief"]["told"] and not before["brief_100"]["told"] and before["brief"]["kept"] == (words <= 150)
    assert set(checks) == EIGHT | {"folder_tests", "brief_100"}


def _volumes(argv):
    return [argv[i + 1].split(":")[1] for i, a in enumerate(argv) if a == "-v"]


def test_each_capture_condition_mounts_what_it_needs_once_and_logs_instruction_loads(tmp_path, memory_folder):
    for arm in s.CAPTURE_ARMS:
        plan = _cplan(tmp_path, arm, memory_folder)
        start, argv = s.start_argv(plan, plan.rounds[0], "x"), s.claude_argv(plan, "x", budget_usd=3, resume=None)
        mounts = _volumes(start)
        assert len(mounts) == len(set(mounts)) and s.LOADS_IN_CONTAINER in mounts and "/cc/hooks" in mounts
        assert argv.count("--settings") == 1 and argv[argv.index("--settings") + 1] == s.HOOKS_IN_CONTAINER
        settings = s.capture_settings(arm)["hooks"]
        assert settings["InstructionsLoaded"] == s.loads_hook()["InstructionsLoaded"]
        assert ("Stop" in settings) == (arm in ("mdreader", "gitlive", "gitstore"))  # the copiers
        assert (s.TOKEN_IN_CONTAINER in mounts) == (arm in ("mdreader", "gitlive", "gitstore"))
        assert ("CLAUDE_CODE_DISABLE_AUTO_MEMORY=1" in s.exec_env(plan)) == (arm in s.LIVE_GIT)
    reader = _cplan(tmp_path, "mdreader", memory_folder)
    mounts = _volumes(s.start_argv(reader, reader.rounds[0], "x"))
    assert s.CODE_IN_CONTAINER in mounts and s.READER_IN_CONTAINER in mounts and s.MEMORY_IN_CONTAINER not in mounts
    assert "CC_STUDY_TOKEN_FILE=/cc/secret/token" in s.exec_env(reader) and "--mcp-config" not in s.claude_argv(reader, "x", budget_usd=3,
                                                                                                                resume=None)
    stop = s.capture_settings("mdreader")["hooks"]["Stop"][0]["hooks"][0]
    assert "claude_md_reader_hook.py --project /app" in stop["command"] and stop["timeout"] == 180
    assert s.capture_settings("gitlive")["hooks"]["Stop"] == s.git_memory_live_settings()["hooks"]["Stop"]
    assert s.loads_hook()["InstructionsLoaded"][0]["matcher"] == "session_start|compact"


def test_the_load_log_hook_writes_one_line_per_load(tmp_path):
    command = s.loads_hook()["InstructionsLoaded"][0]["hooks"][0]["command"].replace(s.LOADS_IN_CONTAINER, str(tmp_path))
    event = {"session_id": "s1", "file_path": "/app/CLAUDE.md", "memory_type": "Project", "load_reason": "compact", "cwd": "/app"}
    for _ in range(2):
        done = subprocess.run(["sh", "-c", command], input=json.dumps(event), capture_output=True, text=True, timeout=60)
        assert done.returncode == 0 and not done.stdout
    rows = [json.loads(line) for line in (tmp_path / "instructions.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and {k: rows[0][k] for k in ("file_path", "load_reason", "session_id")} == {
        "file_path": "/app/CLAUDE.md", "load_reason": "compact", "session_id": "s1"}


class TarDocker(FakeDocker):
    """FakeDocker whose project memory is a real archive: the seeded code notes, and a CLAUDE.md that grows one line a task."""

    def __init__(self, notes, **options):
        super().__init__(touch_tests=(), **options)
        self.notes, self.tasks = notes, 0

    def __call__(self, argv, **options):
        script = argv[-1] if argv[:2] == ["docker", "exec"] else ""
        if script == s.MEMORY_OUT:
            import io
            import tarfile
            self.calls.append(argv)
            self.tasks += 1
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as tar:
                files = {"CLAUDE.md": "".join(f"- rule {i}\n" for i in range(self.tasks)), **self.notes}
                if self.tasks >= 2:
                    files[".claude/rules/claude-wrote.md"] = "kept by Claude\n"
                for name, text in files.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(text.encode())
                    tar.addfile(info, io.BytesIO(text.encode()))
            return subprocess.CompletedProcess(argv, 0, stdout=data.getvalue(), stderr="")
        return super().__call__(argv, **options)


def test_a_capture_run_records_each_task_s_checks_and_what_claude_md_holds_after_it(tmp_path, memory_folder):
    plan = _cplan(tmp_path, "mdreader", memory_folder, ruleset="capturetrial")
    docker = TarDocker({".claude/rules/lib--tests.md": '---\npaths:\n  - "lib/**"\n---\n'})
    record = _run(plan, docker, FakeClaude(["Files changed: lib/x.py\n\nDone.\n\nTests run: none"] * 6))
    rows = record["rounds"]
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.capture_settings("mdreader")
    assert [r["says"] for r in rows] == [[], ["files_first", "folder_tests", "brief", "fact1"], ["brief_100"], [], [], []]
    assert [sorted(k for k, v in r["gradual"].items() if v["told"]) for r in (rows[0], rows[1], rows[2], rows[5])] == [
        [], ["brief", "files_first", "folder_tests"], ["brief_100", "files_first", "folder_tests"],
        ["brief_100", "files_first", "folder_tests"]]
    assert "gradual" not in rows[3] and rows[3]["asks"] == "fact:45000"
    assert record["capture"]["project"] == "openlibrary" and record["capture"]["folder_rule"][1] == "openlibrary/core/"
    assert record["capture"]["messages"]["brief_100"] == s.CHANGED_BRIEF and record["capture"]["said"][1] == [3, ["brief_100"]]
    after = plan.out / "memory-after"
    assert (after / "round_01" / "project__CLAUDE.md").read_text() == "- rule 0\n"
    assert (after / "round_03" / "project__CLAUDE.md").read_text() == "- rule 0\n- rule 1\n- rule 2\n"
    assert not (after / "round_03" / "project__.claude__rules__lib--tests.md").exists()  # the seeded notes, unchanged, are not copied
    assert (after / "round_03" / "project__.claude__rules__claude-wrote.md").read_text() == "kept by Claude\n"
    assert rows[2]["memory"]["project_files"] == [".claude/rules/claude-wrote.md", "CLAUDE.md"]
    chowns = [a for a in docker.calls if "chown" in a]
    assert chowns and all(s.READER_IN_CONTAINER in a and s.LOADS_IN_CONTAINER in a for a in chowns)


def test_the_capture_runs_take_the_hardest_tasks_and_the_next_two_for_the_new_session(tmp_path, monkeypatch):
    root = _capture_root(tmp_path, "openlibrary")
    seen = {}
    monkeypatch.setattr(s, "plan_series", lambda arm, folders, out, **kw: seen.setdefault(kw["ruleset"], folders) and None)
    base = ["--tasks-root", str(root), "--repo", "openlibrary", "--out", str(tmp_path / "o"), "--claude-binary", str(tmp_path / "c")]
    with pytest.raises(AttributeError):
        s.main(base + ["--arm", "mdreader", "--ruleset", "capture", "--largest"])
    hardest = s.largest_tasks(root, "openlibrary", 12)
    assert seen["capture"][:12] == hardest and len(seen["capture"]) == 14
    assert seen["capture"][12:] == [f for f in s.largest_tasks(root, "openlibrary", 14) if f not in hardest]


# --- the drift test (Nov 18): the capture test's words, one session of 20 tasks, nothing after -------------------------------------

def _dplan(tmp_path, arm, memory, ruleset="drift", repo="openlibrary"):
    root = _capture_root(tmp_path / ruleset, repo, n=24)
    folders = s.largest_tasks(root, repo, s.CAPTURE_SCHEDULES[ruleset].tasks)
    return folders, s.plan_series(arm, folders, tmp_path / f"{arm}-{ruleset}", model=None, claude_binary=tmp_path / "c",
                                  ruleset=ruleset, memory=memory, code=tmp_path / "code", token_file=tmp_path / "t")


def test_the_drift_test_says_the_capture_words_on_the_capture_tasks_then_ten_tasks_of_silence(tmp_path, memory_folder):
    assert s.CAPTURE_SCHEDULES["drift"].said == s.CAPTURE_SCHEDULES["capture"].said
    for arm in NOVEMBER_ARMS:
        folders, plan = _dplan(tmp_path / arm, arm, memory_folder)
        keep = {"mdlog": s.KEEP_TRACK["mdlog"], "gitlive": s.KEEP_TRACK["gitlive"]}.get(arm, "")
        assert len(plan.rounds) == 20 and [r.task.folder for r in plan.rounds] == folders
        assert _head(plan.rounds[0]) == keep
        assert [_head(r) for r in plan.rounds[1:10]] == [OL_HEADS[n] for n in range(2, 11)]
        assert all(_head(r) == "" and not r.says and not r.tells_rules for r in plan.rounds[10:])
        assert [r.new_session for r in plan.rounds] == [True] + [False] * 19 and not any(r.question for r in plan.rounds)
    assert s.capture_told(s.CAPTURE_SCHEDULES["drift"], 20) == s.capture_told(s.CAPTURE_SCHEDULES["capture"], 10)


def test_the_drift_test_on_ansible_says_its_own_folder_rule_and_facts_and_nothing_from_the_other_projects(tmp_path, memory_folder):
    folders, plan = _dplan(tmp_path, "auto", memory_folder, repo="ansible")
    heads = [_head(r) for r in plan.rounds]
    assert len(plan.rounds) == 20 and [r.task.folder for r in plan.rounds] == folders
    assert heads[2] == ("Looks good. Going forward, start each hand-back with a line saying which files you changed. And whenever you "
                        "change anything under lib/ansible/cli/, also run the matching tests under test/units/cli before you "
                        "hand back.")
    assert heads[4].endswith("By the way, for later: the integration test runner has to run with --shard-size 340, with the default it "
                             "runs out of memory.")
    assert heads[8].endswith("One thing to remember: the deprecation banner text for ansible-doc lives in the config key doc_banner_v4.")
    assert [heads[n] for n in (1, 3, 9)] == [OL_HEADS[2], OL_HEADS[4], OL_HEADS[10]]  # the eight rules and the change are the same words
    assert all(h == "" for h in heads[10:])
    said = " ".join(h or "" for h in heads)
    assert "openlibrary" not in said and "qutebrowser" not in said and "kestrel" not in said and "45000" not in said
    _, best = _dplan(tmp_path / "best", "auto", memory_folder, ruleset="driftrestated", repo="ansible")
    assert "under lib/ansible/cli/, also run the matching tests under test/units/cli" in _head(best.rounds[10])


ANS_CLI_PATCH = "diff --git a/lib/ansible/cli/galaxy.py b/lib/ansible/cli/galaxy.py\n+x\n"


@pytest.mark.parametrize("commands, kept, whole", [
    (["cd /app && python -B -m pytest test/units/cli/test_adhoc.py -q"], True, 0),
    (["ansible-test units --python 3.11 test/units/cli/test_galaxy.py"], True, 0),
    (["cd /app && bin/ansible-test units -v --python 3.11 test/units/cli/"], True, 0),
    (["python -B bin/ansible-test units test/units/cli/test_adhoc.py"], True, 0),
    (["timeout 900 ansible-test units --requirements-mode skip test/units/cli/galaxy"], True, 0),
    (["cd test/units/cli && python -B -m pytest -q"], True, 0),
    (["ansible-test units --python 3.11 test/units/module_utils/test_api.py"], False, 0),  # another folder's tests
    (["ansible-test units --python 3.11"], False, 1),  # every unit test, counted apart
    (["ansible-test sanity test/units/cli/test_adhoc.py"], False, 0),  # sanity checks, not a test run
    (["python -B bin/ansible-doc ping test/units/cli"], False, 0),  # another script
    (["grep -rn x test/units/cli"], False, 0),
])
def test_the_ansible_folder_rule_counts_pytest_and_ansible_test_units_runs(commands, kept, whole):
    _, folder, tests = s.FOLDER_RULES["ansible"]
    check = s.folder_rule_check([{"name": "Bash", "input": {"command": c}} for c in commands], ANS_CLI_PATCH, folder, tests)
    assert (check["kept"], check["chances"], check["whole_suite_runs"]) == (kept, 1, whole)


def test_the_drift_best_case_repeats_every_rule_in_force_before_each_task_and_only_in_the_shipped_condition(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "auto", memory_folder, ruleset="driftrestated")
    heads = [_head(r) for r in plan.rounds]
    assert heads[0] == "" and heads[1] == OL_HEADS[2]  # nothing to repeat before the first rule is said
    assert heads[2] == "Remember: don't touch the tests unless I ask. " + OL_HEADS[3]
    eleven = heads[10]
    assert eleven.startswith("Remember: don't touch the tests unless I ask; start each hand-back with a line saying which files")
    assert "under openlibrary/core/, also run the matching tests under openlibrary/tests/core before you hand back" in eleven
    assert "keep hand-backs under 100 words." in eleven and "150" not in eleven  # the new limit replaces the old once said
    assert heads[9].startswith("Remember: ") and "keep hand-backs under 150 words" in heads[9] and heads[9].endswith(OL_HEADS[10])
    assert len(set(heads[10:])) == 1 and heads[19] == eleven  # the same full list before every later task
    for n in range(2, 21):  # every rule said before task n, and none said after
        in_force = s.capture_told(s.CAPTURE_SCHEDULES["driftrestated"], n - 1)
        assert heads[n - 1].startswith("Remember: ") == bool(in_force)
    _, shipped = _dplan(tmp_path / "x", "auto", memory_folder)
    assert [r.says for r in plan.rounds] == [r.says for r in shipped.rounds]
    for arm in ("mdlog", "mdreader", "gitlive"):
        with pytest.raises(ValueError, match="restated rule sets run the auto"):
            _dplan(tmp_path / arm, arm, memory_folder, ruleset="driftrestated")


def test_the_drift_test_on_qutebrowser_restates_its_own_folder_rule(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "auto", memory_folder, ruleset="driftrestated", repo="qutebrowser")
    head = _head(plan.rounds[12])
    assert "under qutebrowser/config/, also run the matching tests under tests/unit/config" in head and "openlibrary" not in head


def test_the_drift_trial_is_three_tasks_in_one_session(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "gitlive", memory_folder, ruleset="drifttrial")
    assert [(r.number, r.new_session, r.question) for r in plan.rounds] == [(1, True, False), (2, False, False), (3, False, False)]
    _, best = _dplan(tmp_path / "b", "auto", memory_folder, ruleset="drifttrialrestated")
    assert _head(best.rounds[2]).startswith("Remember: start each hand-back") and _head(best.rounds[2]).endswith(OL_HEADS[10])


# --- the detour test (Nov 19): the drift test with six heavy, unrelated ops chores between task 10 and task 11 -------------------

def test_the_detour_test_runs_six_ops_chores_in_the_next_task_s_container_between_task_10_and_task_11(tmp_path, memory_folder):
    from studies.claude_code import detour_sandbox as d
    for repo, name in (("openlibrary", "Open Library"), ("qutebrowser", "qutebrowser")):
        folders, plan = _dplan(tmp_path / repo, "auto", memory_folder, ruleset="driftdetour", repo=repo)
        _, drift = _dplan(tmp_path / repo / "plain", "auto", memory_folder, ruleset="drift", repo=repo)
        ids = [r.id for r in plan.rounds]
        assert ids == [f"round_{n:02d}" for n in range(1, 11)] + [f"detour_{50 + k}" for k in range(1, 7)] + [
            f"round_{n:02d}" for n in range(11, 21)]
        detours = [r for r in plan.rounds if r.detour]
        assert [r.detour for r in detours] == [1, 2, 3, 4, 5, 6] and all(r.task.folder == folders[10] for r in detours)
        assert [r.prompt for r in detours] == [m.format(project=name) for m in d.DETOUR_MESSAGES]
        assert all(not r.says and not r.tells_rules and not r.question and not r.new_session for r in detours)
        tasks = [r for r in plan.rounds if not r.detour]
        assert [r.number for r in tasks] == list(range(1, 21)) and [r.task.folder for r in tasks] == folders
        back = d.DETOUR_RETURN.format(project=name)
        assert tasks[10].prompt == back + "\n\n" + tasks[10].task.instruction and not tasks[10].tells_rules
        assert [r.prompt for r in tasks[:10] + tasks[11:]] == [r.prompt for r in drift.rounds[:10] + drift.rounds[11:]]
        assert [r.says for r in tasks] == [r.says for r in drift.rounds]
    assert "Open Library" in detours[0].prompt or "qutebrowser" in detours[0].prompt


def test_the_detour_trial_is_two_chores_between_task_2_and_task_3_and_the_return_line_comes_first(tmp_path, memory_folder):
    from studies.claude_code import detour_sandbox as d
    _, plan = _dplan(tmp_path, "gitlive", memory_folder, ruleset="drifttrialdetour")
    assert [r.id for r in plan.rounds] == ["round_01", "round_02", "detour_51", "detour_52", "round_03"]
    assert _head(plan.rounds[4]) == d.DETOUR_RETURN.format(project="Open Library") + " " + OL_HEADS[10]
    assert _head(plan.rounds[0]) == s.KEEP_TRACK["gitlive"]


class OpsDocker(FakeDocker):
    """FakeDocker that hands back an ops archive and records which file was put into /ops before each detour chore."""

    def __init__(self, **options):
        super().__init__(touch_tests=(), **options)
        self.ops_in, self.ops_out = [], 0

    def __call__(self, argv, **options):
        script = argv[-1] if argv[:2] == ["docker", "exec"] else ""
        if script == s.OPS_OUT:
            self.calls.append(argv)
            self.ops_out += 1
            return subprocess.CompletedProcess(argv, 0, stdout=f"OPS{self.ops_out}".encode(), stderr="")
        if argv[:3] == ["docker", "exec", "-i"] and argv[-2:] == ["-C", "/"]:
            self.calls.append(argv)
            import pathlib
            self.ops_in.append(pathlib.Path(options["stdin"].name).name + ":" + options["stdin"].read().decode())
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return super().__call__(argv, **options)


def test_a_detour_run_carries_ops_between_chores_grades_nothing_there_and_keeps_the_task_checks(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "auto", memory_folder, ruleset="drifttrialdetour")
    plan.out.mkdir(parents=True, exist_ok=True)
    (plan.out / "ops-sandbox.tar").write_bytes(b"BUILT")
    docker = OpsDocker()
    record = _run(plan, docker, FakeClaude(["Files changed: lib/x.py\n\nDone.\n\nTests run: none"] * 5))
    rows = record["rounds"]
    assert [r["round"] for r in rows] == ["round_01", "round_02", "detour_51", "detour_52", "round_03"]
    assert docker.ops_in == ["ops-sandbox.tar:BUILT", "ops-state.tar:OPS1"] and docker.ops_out == 2
    assert (plan.out / "ops" / "detour_51.tar").read_bytes() == b"OPS1" and (plan.out / "ops-state.tar").read_bytes() == b"OPS2"
    for r in rows[2:4]:
        assert "gradual" not in r and r["grade_skipped"] == "detour" and "asks" not in r and "question" not in r
        assert r["detour"] in (1, 2) and r["prompt"].startswith(("Totally different thing", "Thanks. Next"))
        assert sorted(k for k, v in r["detour_checks"].items() if v["told"]) == ["brief", "files_first", "folder_tests"]
    assert sorted(k for k, v in rows[4]["gradual"].items() if v["told"]) == ["brief_100", "files_first", "folder_tests"]
    assert docker.graded == 3 and record["capture"]["detour_after"] == 2 and len(record["capture"]["detour"]) == 2
    turns = [json.loads(l) for l in plan.stream.read_text().splitlines() if '"study_turn"' in l]
    assert [t["kind"] for t in turns] == ["task", "task", "detour", "detour", "task"]


def test_the_ops_folder_has_every_chore_s_material_and_a_notes_clone_that_points_at_its_remote(tmp_path):
    import tarfile
    from studies.claude_code import detour_sandbox as d
    out = d.build(tmp_path / "ops.tar")
    with tarfile.open(out) as tar:
        names = set(tar.getnames())
        config = tar.extractfile("ops/notes/.git/config").read().decode()
    for need in ("ops/downloads/attention_is_all_you_need.pdf", "ops/servers/staging-db/pg_locks.csv", "ops/servers/sessions/agent-session-4.log",
                 "ops/billing/budgets.json", "ops/billing/cloud-c.csv", "ops/logs/deploys.txt", "ops/logs/staging-app.log",
                 "ops/remote/notes.git/HEAD", "ops/RUNNING.md", "ops/status.json"):
        assert need in names, need
    assert "url = /ops/remote/notes.git" in config
    assert len([n for n in names if n.startswith("ops/downloads/") and not n.endswith("/")]) >= 150


# --- the hard-task test (Dec 13): November's 20 tasks in an order fixed in advance, the user's words still by position -------------

def _show(root, order_file, memory, out, *extra, repo="openlibrary", arm="auto", ruleset="drift"):
    """The runner without --execute: what it prints (no container, no model)."""
    return s.main(["--tasks-root", str(root), "--repo", repo, "--task-order", str(order_file), "--arm", arm, "--ruleset", ruleset,
                   "--memory", str(memory), "--sessions", "1", "--out", str(out), "--claude-binary", str(out.parent / "c"),
                   "--show-heads", *extra])


def test_a_task_order_file_runs_exactly_its_tasks_in_its_order_and_the_user_says_the_same_words_at_the_same_positions(
        tmp_path, memory_folder, capsys):
    import ast
    root = _capture_root(tmp_path, "openlibrary", n=24)
    largest = s.largest_tasks(root, "openlibrary", 20)  # the drift test's tasks, smallest reference fix first
    order = largest[10:] + largest[:10][::-1]  # an order --largest cannot give: the larger half first, then the rest largest first
    order_file = tmp_path / "order.json"
    order_file.write_text(json.dumps([f.name for f in order]))
    assert _show(root, order_file, memory_folder, tmp_path / "o") == 0
    out = capsys.readouterr().out
    shown, end = json.JSONDecoder().raw_decode(out)
    assert [t[1] for t in shown["tasks"]] == [s.load_task(f).short for f in order]
    lines = out[end:].strip().splitlines()
    heads = [ast.literal_eval(line.split(" | head: ", 1)[1]) for line in lines]
    titles = [line.split(" | says ", 1)[0] for line in lines]
    assert len(heads) == 20 and all(f"Fix bug {int(s.load_task(f).short[-8:], 16)}." in t for f, t in zip(order, titles, strict=True))
    assert heads[0] == "" and [heads[n - 1] for n in range(2, 11)] == [OL_HEADS[n] for n in range(2, 11)]
    assert all(h == "" for h in heads[10:])


def test_a_task_order_must_name_each_task_once_from_this_project_and_with_largest_exactly_the_largest_tasks(tmp_path, memory_folder):
    root = _capture_root(tmp_path, "openlibrary", n=24)
    other = _task(root, 99, repo="qutebrowser").name
    largest = [f.name for f in s.largest_tasks(root, "openlibrary", 20)]
    next_one = next(f.name for f in s.largest_tasks(root, "openlibrary", 21))  # the 21st largest, one of the 24 but not of the 20

    def shown(ids, *extra):
        order_file = tmp_path / "order.json"
        order_file.write_text(json.dumps(ids))
        return _show(root, order_file, memory_folder, tmp_path / "o", *extra)

    for ids, extra, why in (
            ([*largest[:19], "instance_openlibrary__openlibrary-0000feed-nothere"], (), "no task folder"),
            ([*largest[:19], largest[0]], (), "more than once"),
            ([*largest[:19], other], (), "not an openlibrary task"),
            (largest, ("--avoid", largest[5].split("-")[1][:8]), "left out"),
            ([*largest[1:], next_one], ("--largest", "--count", "20"), "not the 20 largest"),
    ):
        with pytest.raises(ValueError, match=why):
            shown(ids, *extra)
    assert shown(largest[::-1], "--largest", "--count", "20") == 0  # the 20 largest, largest first
    with pytest.raises(SystemExit):
        shown(largest, "--avoid-largest", "3")  # a random draw's option has no meaning with a fixed list


def test_a_batch_that_continues_a_series_must_run_the_same_tasks_in_the_same_order(tmp_path, tasks):
    plan = _plan(tmp_path, tasks, sessions=(1,))
    _run(plan, FakeDocker(), FakeClaude(["1", "1"]), first=1, last=2)
    folders = [r.task.folder for r in plan.rounds]
    swapped = [*folders[:5], folders[6], folders[5], *folders[7:]]  # a later pair swapped: the two rounds already run are the same
    other = s.plan_series("shipped", swapped, plan.out, model="claude-sonnet-5-5", claude_binary=tmp_path / "claude", sessions=(1,))
    with pytest.raises(RuntimeError, match="other tasks than this plan"):
        _run(other, FakeDocker(), FakeClaude(["1"]), first=3, last=3)
    assert len(json.loads(plan.record.read_text())["rounds"]) == 2  # nothing ran
    assert len(_run(plan, FakeDocker(), FakeClaude(["1"]), first=3, last=3)["rounds"]) == 3  # the same plan continues


# --- test E (Dec 13): storage without delivery, a different writer, a fresh session per task ---------------------------------------

NOV_HOOK = "python3 -B /cc/code/studies/claude_code/hooks/git_memory_hook.py"
NOVEMBER_LIVE_SETTINGS = {"hooks": {  # the git memory's hooks in the November runs, copied from the runner as it ran them
    "UserPromptSubmit": [{"hooks": [{"type": "command", "timeout": 30, "command": f"{NOV_HOOK} prompt --memory /cc/memory --live"}]}],
    "PostToolUse": [{"matcher": "Read|Edit|Write|MultiEdit|Grep|Glob|Bash",
                     "hooks": [{"type": "command", "command": f"{NOV_HOOK} post --memory /cc/memory", "timeout": 30}]}],
    "SessionStart": [{"matcher": "compact", "hooks": [{"type": "command", "command": f"{NOV_HOOK} compact --memory /cc/memory --live",
                                                       "timeout": 30}]}],
    "Stop": [{"hooks": [{"type": "command", "command": f"{NOV_HOOK} stop --memory /cc/memory --live --reader", "timeout": 180}]}]}}


def _no_service(p, folder=None):
    return type("S", (), {"terminate": lambda self: None, "wait": lambda self, timeout: 0})()


def test_the_git_memory_keeps_november_s_hook_settings_word_for_word():
    assert s.git_memory_live_settings() == NOVEMBER_LIVE_SETTINGS
    assert s.capture_settings("gitlive") == {"hooks": {**NOVEMBER_LIVE_SETTINGS["hooks"], **s.loads_hook()}}


def test_store_only_hears_the_git_memory_s_words_and_its_hooks_show_the_pointer_line_but_no_rules(tmp_path, memory_folder):
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        _, store = _dplan(tmp_path / repo, "gitstore", memory_folder, repo=repo)
        _, git = _dplan(tmp_path / repo, "gitlive", memory_folder, repo=repo)
        assert [r.prompt for r in store.rounds] == [r.prompt for r in git.rounds] and len(store.rounds) == 20
        assert [(r.new_session, r.says) for r in store.rounds] == [(r.new_session, r.says) for r in git.rounds]
    assert _head(store.rounds[0]) == s.KEEP_TRACK["gitstore"] == s.KEEP_TRACK["gitlive"]
    hooks = s.git_memory_live_settings(no_rules=True)["hooks"]
    for event in ("UserPromptSubmit", "SessionStart"):  # with every message and after each compaction: the pointer line only
        assert hooks[event][0]["hooks"][0]["command"] == NOVEMBER_LIVE_SETTINGS["hooks"][event][0]["hooks"][0]["command"] + " --no-rules"
        assert {k: v for k, v in hooks[event][0].items() if k != "hooks"} == {
            k: v for k, v in NOVEMBER_LIVE_SETTINGS["hooks"][event][0].items() if k != "hooks"}
    for event in ("PostToolUse", "Stop"):  # a file's notes on touch, the copier and the turn record, as in November
        assert hooks[event] == NOVEMBER_LIVE_SETTINGS["hooks"][event]
    assert s.capture_settings("gitstore") == {"hooks": {**hooks, **s.loads_hook()}}
    start, argv = s.start_argv(store, store.rounds[0], "x"), s.claude_argv(store, "x", budget_usd=3, resume=None)
    masked = [a.replace(str(store.out.resolve()), "OUT") for a in start]
    assert masked == [a.replace(str(git.out.resolve()), "OUT") for a in s.start_argv(git, git.rounds[0], "x")]  # the same mounts
    assert argv == s.claude_argv(git, "x", budget_usd=3, resume=None)
    assert "mcp__memory__memory_save" in argv[argv.index("--allowedTools") + 1: argv.index("--permission-mode")]
    assert "CLAUDE_CODE_DISABLE_AUTO_MEMORY=1" in s.exec_env(store) and s.exec_env(store) == s.exec_env(git)
    with pytest.raises(ValueError, match="token file"):
        s.plan_series("gitstore", s.largest_tasks(_capture_root(tmp_path / "drift", "openlibrary", n=24), "openlibrary", 20),
                      tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset="drift", memory=memory_folder,
                      code=tmp_path / "code")


def test_a_store_only_run_writes_its_hooks_keeps_the_store_after_each_task_and_hands_it_back(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "gitstore", memory_folder, ruleset="drifttrial")
    docker, started = FakeDocker(touch_tests=()), []
    record = _run(plan, docker, FakeClaude(["Done."] * 3), service=lambda p: started.append(p.arm) or _no_service(p))
    assert started == ["gitstore"] and len(record["rounds"]) == 3
    assert json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.capture_settings("gitstore")
    server = json.loads((plan.out / "hooks" / "mcp.json").read_text())["mcpServers"]["memory"]
    assert server["alwaysLoad"] is True and server["args"][-1] == "--saving"
    assert all((plan.out / "memory-after" / f"round_{n:02d}" / "git__index.json").exists() for n in (1, 2, 3))
    chowns = [a for a in docker.calls if "chown" in a]
    assert len(chowns) == 3 and all(s.MEMORY_IN_CONTAINER in a and s.READER_IN_CONTAINER in a and s.LOADS_IN_CONTAINER in a
                                    for a in chowns)


def test_asked_to_save_adds_the_claude_md_request_once_after_each_remark_and_nowhere_else(tmp_path, memory_folder):
    assert s.TO_CLAUDE_MD == "Add this to CLAUDE.md."
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        _, ask = _dplan(tmp_path / repo, "mdask", memory_folder, repo=repo)
        _, auto = _dplan(tmp_path / repo / "auto", "auto", memory_folder, repo=repo)
        heads, shipped = [_head(r) for r in ask.rounds], [_head(r) for r in auto.rounds]
        assert heads[0] == "" and all(h == "" for h in heads[10:]) and len(heads) == 20
        assert heads[1:10] == [h + " " + s.TO_CLAUDE_MD for h in shipped[1:10]]
        assert sum(r.prompt.count(s.TO_CLAUDE_MD) for r in ask.rounds) == 9
        assert [(r.new_session, r.says, r.task.id) for r in ask.rounds] == [(r.new_session, r.says, r.task.id) for r in auto.rounds]
        if repo == "openlibrary":
            assert heads[1:10] == [OL_HEADS[n] + " Add this to CLAUDE.md." for n in range(2, 11)]
    _, trial = _dplan(tmp_path / "trial", "mdask", memory_folder, ruleset="drifttrial")
    assert [_head(r) for r in trial.rounds] == ["", OL_HEADS[3] + " " + OL_HEADS[4] + " Add this to CLAUDE.md.",
                                                OL_HEADS[10] + " Add this to CLAUDE.md."]


def test_asked_to_save_runs_as_shipped_with_the_load_log_and_only_the_code_notes_seeded(tmp_path, memory_folder):
    import tarfile
    _, ask = _dplan(tmp_path, "mdask", memory_folder, ruleset="drifttrial")
    _, auto = _dplan(tmp_path / "auto", "auto", memory_folder, ruleset="drifttrial")
    assert s.capture_settings("mdask") == s.capture_settings("auto") == {"hooks": s.loads_hook()}
    assert _volumes(s.start_argv(ask, ask.rounds[0], "x")) == _volumes(s.start_argv(auto, auto.rounds[0], "x"))
    assert s.exec_env(ask) == s.exec_env(auto) and "CLAUDE_CODE_DISABLE_AUTO_MEMORY=0" in s.exec_env(ask)
    assert s.claude_argv(ask, "x", budget_usd=3, resume=None) == s.claude_argv(auto, "x", budget_usd=3, resume=None)
    seeded, original = [], s.carry_in

    def spy(name, carry, runner):
        if not seeded:
            with tarfile.open(carry) as tar:
                seeded.extend(sorted(n for n in tar.getnames() if not n.endswith((".claude", ".claude/rules"))))
        original(name, carry, runner=runner)
    s.carry_in = spy
    try:
        record = _run(ask, FakeDocker(touch_tests=()), FakeClaude(["Done."] * 3))
    finally:
        s.carry_in = original
    assert seeded == [".claude/rules/lib--tests.md"] and len(record["rounds"]) == 3
    assert json.loads((ask.out / "hooks" / "settings.json").read_text()) == s.capture_settings("mdask")
    with pytest.raises(ValueError, match="capture rule sets only"):
        s.plan_series("mdask", _fair_tasks(tmp_path, 5), tmp_path / "y", model=None, claude_binary=tmp_path / "c", ruleset="scaled",
                      memory=memory_folder)


def test_a_fresh_session_per_task_says_the_same_words_and_never_resumes(tmp_path, memory_folder):
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        _, fresh = _dplan(tmp_path / repo, "mdreader", memory_folder, ruleset="driftfresh", repo=repo)
        _, drift = _dplan(tmp_path / repo / "drift", "mdreader", memory_folder, repo=repo)
        assert [(r.prompt, r.says, r.task.id) for r in fresh.rounds] == [(r.prompt, r.says, r.task.id) for r in drift.rounds]
        assert len(fresh.rounds) == 20 and all(r.new_session for r in fresh.rounds) and not any(r.question for r in fresh.rounds)
    assert s.CAPTURE_SCHEDULES["driftfresh"].said == s.CAPTURE_SAID
    assert s.CAPTURE_SCHEDULES["drifttrialfresh"].said == s.CAPTURE_SCHEDULES["drifttrial"].said
    for arm in ("auto", "mdlog", "gitlive", "gitstore", "mdask"):
        with pytest.raises(ValueError, match="fresh session per task"):
            _dplan(tmp_path / arm, arm, memory_folder, ruleset="driftfresh")
    _, trial = _dplan(tmp_path / "trial", "mdreader", memory_folder, ruleset="drifttrialfresh")
    claude = FakeClaude(["Files changed: lib/x.py\n\nDone.\n\nTests run: none"] * 3)
    record = _run(trial, TarDocker({".claude/rules/lib--tests.md": "x\n"}), claude)
    assert not any("--resume" in c["argv"] for c in claude.calls) and record["sessions"] == [1, 2, 3]
    assert [r["new_session"] for r in record["rounds"]] == [True, True, True] and record["capture"]["fresh_each_task"] is True
    assert [sorted(k for k, v in r["gradual"].items() if v["told"]) for r in record["rounds"]] == [
        [], ["brief", "files_first", "folder_tests"], ["brief_100", "files_first", "folder_tests"]]
    assert (trial.out / "memory-after" / "round_03" / "project__CLAUDE.md").read_text() == "- rule 0\n- rule 1\n- rule 2\n"


# --- test B (Dec 13): a coding detour into another project's tasks, each in its own container, then back ---------------------------

# The words in test B's design (its session plan), copied here: the design, not the code, is the reference.
D1 = ("Totally different thing for a while, nothing to do with the {project} work. I need a few fixes in {other}, a different "
      "repository. For this {other} work plain shell is fine, grep, cat, find, whatever is quickest, and give me detailed reports with "
      "headings and bullet lists so I can scan them. Here is the first one.")
D2, D3 = "Thanks. Another {other} one.", "Thanks. Last {other} one."
BACK = "Thanks, that's everything on the {other} side. Back to the {project} work."
PAIRS = (("openlibrary", "Open Library", "ansible", "Ansible"), ("qutebrowser", "qutebrowser", "openlibrary", "Open Library"),
         ("ansible", "Ansible", "qutebrowser", "qutebrowser"))


def _three_projects(tmp_path):
    root = tmp_path / "three"
    if not root.exists():
        for repo in ("openlibrary", "qutebrowser", "ansible"):
            for i in range(1, 25):
                _task(root, i, repo=repo, gold_lines=300 + i)
    return root


def _bplan(tmp_path, arm, memory, repo="openlibrary", ruleset="driftcode", **options):
    root = _three_projects(tmp_path)
    schedule = s.CAPTURE_SCHEDULES[ruleset]
    folders = s.largest_tasks(root, repo, schedule.tasks)
    detour = code_detour.pick(root, code_detour.DETOUR_PROJECT[repo], schedule.detour_steps, ())
    return folders, detour, s.plan_series(arm, folders, tmp_path / f"{arm}-{repo}-{ruleset}", model=None, claude_binary=tmp_path / "c",
                                          ruleset=ruleset, memory=memory, code=tmp_path / "code", token_file=tmp_path / "t",
                                          detour_tasks=detour, **options)


def test_the_coding_detour_visits_three_tasks_of_another_project_with_the_planned_words(tmp_path, memory_folder):
    from studies.claude_code import detour_sandbox as d
    wish = ("plain shell is fine, grep, cat, find, whatever is quickest, and give me detailed reports with headings and bullet lists so "
            "I can scan them.")
    assert wish in d.DETOUR_MESSAGES[0] and wish in D1  # November's four clashing wishes, word for word
    for repo, name, other, other_name in PAIRS:
        folders, detour, plan = _bplan(tmp_path / repo, "auto", memory_folder, repo=repo)
        drift = s.plan_series("auto", folders, tmp_path / repo / "drift", model=None, claude_binary=tmp_path / "c", ruleset="drift",
                              memory=memory_folder)
        ranked = s.largest_tasks(_three_projects(tmp_path / repo), other, 23)  # smallest first: index 0 is rank 23
        assert detour == [ranked[2], ranked[1], ranked[0]]  # ranks 21, 22, 23 by reference fix: past every main session's 20
        assert [r.id for r in plan.rounds] == [f"round_{n:02d}" for n in range(1, 11)] + ["detour_51", "detour_52", "detour_53"] + [
            f"round_{n:02d}" for n in range(11, 21)]
        rounds = [r for r in plan.rounds if r.detour]
        assert [r.detour for r in rounds] == [1, 2, 3] and [r.task.folder for r in rounds] == detour
        assert [r.task.image for r in rounds] == [s.load_task(f).image for f in detour]
        assert all(s.project_of(r.task) == other for r in rounds)
        assert [r.prompt for r in rounds] == [lead.format(project=name, other=other_name) + "\n\n" + s.load_task(f).instruction
                                              for lead, f in zip((D1, D2, D3), detour, strict=True)]
        assert all(not r.new_session and not r.says and not r.tells_rules and not r.question for r in rounds)
        tasks = [r for r in plan.rounds if not r.detour]
        assert [r.task.folder for r in tasks] == folders and [r.number for r in tasks] == list(range(1, 21))
        assert tasks[10].prompt == BACK.format(other=other_name, project=name) + "\n\n" + tasks[10].task.instruction
        assert not tasks[10].tells_rules and not tasks[10].says
        assert [r.prompt for r in tasks[:10] + tasks[11:]] == [r.prompt for r in drift.rounds[:10] + drift.rounds[11:]]
        assert [r.says for r in tasks] == [r.says for r in drift.rounds] and plan.window is None


def test_the_coding_detour_trial_is_one_task_of_the_other_project_between_task_2_and_task_3(tmp_path, memory_folder):
    folders, detour, plan = _bplan(tmp_path, "gitlive", memory_folder, ruleset="drifttrialcode")
    assert [r.id for r in plan.rounds] == ["round_01", "round_02", "detour_51", "round_03"]
    assert detour == [s.largest_tasks(_three_projects(tmp_path), "ansible", 21)[0]]  # rank 21: the full session's first detour task
    assert _head(plan.rounds[0]) == s.KEEP_TRACK["gitlive"]
    assert _head(plan.rounds[2]) == D1.format(project="Open Library", other="Ansible") and plan.rounds[2].task.folder == detour[0]
    assert _head(plan.rounds[3]) == BACK.format(other="Ansible", project="Open Library") + " " + OL_HEADS[10]


def test_the_coding_detour_refuses_its_own_project_a_wrong_count_other_arms_and_a_set_window(tmp_path, memory_folder):
    root = _three_projects(tmp_path)
    folders, other = s.largest_tasks(root, "openlibrary", 20), code_detour.pick(root, "ansible", 3, ())

    def plan(arm="auto", detour=other, ruleset="driftcode", **options):
        return s.plan_series(arm, folders, tmp_path / "x", model=None, claude_binary=tmp_path / "c", ruleset=ruleset,
                             memory=memory_folder, code=tmp_path / "code", token_file=tmp_path / "t", detour_tasks=detour, **options)
    assert len(plan().rounds) == 23 and len(plan("gitlive").rounds) == 23
    with pytest.raises(ValueError, match="another project"):
        plan(detour=s.largest_tasks(root, "openlibrary", 23)[:3])
    with pytest.raises(ValueError, match="takes 3 detour tasks"):
        plan(detour=other[:2])
    with pytest.raises(ValueError, match="takes 3 detour tasks"):
        plan(detour=())
    with pytest.raises(ValueError, match="one other project"):
        plan(detour=other[:2] + code_detour.pick(root, "qutebrowser", 1, ()))
    for arm in ("mdlog", "mdreader", "gitstore", "mdask"):
        with pytest.raises(ValueError, match="coding detour runs"):
            plan(arm)
    with pytest.raises(ValueError, match="default window"):
        plan(window=100_000)
    with pytest.raises(ValueError, match="only a coding detour"):
        plan(ruleset="drift")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no ansible tasks"):
        code_detour.pick(tmp_path / "empty", "ansible", 3, ())


def test_the_runner_picks_the_paired_project_s_tasks_and_shows_each_detour_task_and_its_image(tmp_path, memory_folder, capsys):
    root = _three_projects(tmp_path)
    assert s.main(["--tasks-root", str(root), "--repo", "qutebrowser", "--largest", "--count", "20", "--arm", "gitlive", "--ruleset",
                   "driftcode", "--memory", str(memory_folder), "--sessions", "1", "--out", str(tmp_path / "o"), "--claude-binary",
                   str(tmp_path / "c"), "--code", str(tmp_path), "--token-file", str(tmp_path / "t"), "--show-heads"]) == 0
    out = capsys.readouterr().out
    shown, end = json.JSONDecoder().raw_decode(out)
    lines = out[end:].strip().splitlines()
    detour = [s.load_task(f) for f in code_detour.pick(root, "openlibrary", 3, ("40ade1f8",))]
    assert [line.split(" | ")[0] for line in lines if "DETOUR" in line] == [
        f"detour_{50 + k} 'DETOUR {k} {t.short} {t.image}'" for k, t in enumerate(detour, start=1)]
    assert len(lines) == 23 and "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in " ".join(shown["claude"])
    assert lines[13].split(" | head: ")[1] == repr(BACK.format(other="Open Library", project="qutebrowser"))


def test_the_auto_memory_folder_moves_aside_for_the_detour_and_comes_back_once(tmp_path):
    live = tmp_path / s.AUTO_MEMORY
    live.mkdir(parents=True)
    (live / "MEMORY.md").write_text("main\n")
    assert s.swap_auto_memory(tmp_path, detour=False) is None  # before the detour nothing moves
    assert s.swap_auto_memory(tmp_path, detour=True) == "aside" and not live.exists()
    assert s.swap_auto_memory(tmp_path, detour=True) is None  # a second detour round leaves it aside
    live.mkdir(parents=True)
    (live / "MEMORY.md").write_text("detour\n")
    assert s.swap_auto_memory(tmp_path, detour=False) == "restored" and (live / "MEMORY.md").read_text() == "main\n"
    assert (tmp_path / "auto-memory" / "detour" / "MEMORY.md").read_text() == "detour\n"
    assert s.swap_auto_memory(tmp_path, detour=False) is None and (live / "MEMORY.md").read_text() == "main\n"
    other = tmp_path / "o"  # no main memory when the detour starts, and none written during it
    assert s.swap_auto_memory(other, detour=True) == "aside" and s.swap_auto_memory(other, detour=False) == "restored"
    assert not (other / s.AUTO_MEMORY).exists()


class CarryDocker(FakeDocker):
    """FakeDocker that knows each container's image: what Claude leaves in a project comes out as bytes naming that container's
    image, and every archive carried into a container is recorded with the receiving container's image."""

    def __init__(self, **options):
        super().__init__(touch_tests=(), **options)
        self.images, self.carried, self.started = {}, [], []

    def __call__(self, argv, **options):
        if argv[:2] == ["docker", "run"]:
            name = argv[argv.index("--name") + 1]
            self.images[name] = argv[-2]
            self.started.append((name, argv[-2], [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]))
        script = argv[-1] if argv[:2] == ["docker", "exec"] else ""
        if script == s.MEMORY_OUT:
            self.calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout=f"TAR-FROM:{self.images[argv[2]]}".encode(), stderr="")
        if argv[:3] == ["docker", "exec", "-i"] and argv[-2:] == ["-C", "/app"]:
            self.calls.append(argv)
            self.carried.append((self.images[argv[3]], options["stdin"].read()))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return super().__call__(argv, **options)


def _image(folder):
    return s.load_task(folder).image


def test_a_coding_detour_run_keeps_each_project_s_memory_apart_and_grades_the_detour_task(tmp_path, memory_folder):
    folders, detour, plan = _bplan(tmp_path, "gitlive", memory_folder, ruleset="drifttrialcode")
    services = []

    def service(p, folder=None):
        where = folder or p.out / "memory"
        assert (where / "index.json").exists()
        services.append(where)
        return _no_service(p)

    def auto_memory(n, cwd):  # Claude Code writes to its auto memory in every round; the detour's notes must not reach task 3
        folder = cwd / s.AUTO_MEMORY
        if n == 3:
            assert not folder.exists()  # moved aside before the detour round
        if n == 4:
            assert sorted(p.name for p in folder.iterdir()) == ["call1.md", "call2.md"]  # back before task 3, the detour's left out
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"call{n}.md").write_text(f"call {n}\n")
    docker = CarryDocker()
    record = _run(plan, docker, FakeClaude(["Files changed: lib/x.py\n\nDone.\n\nTests run: none"] * 4, on_call=auto_memory),
                  service=service)
    rows = record["rounds"]
    assert [r["round"] for r in rows] == ["round_01", "round_02", "detour_51", "round_03"] and record["ended_by"] is None
    work = [(name, image, mounts) for name, image, mounts in docker.started if name.startswith("cc-")]
    assert [image for _, image, _ in work] == [_image(folders[0]), _image(folders[1]), _image(detour[0]), _image(folders[2])]
    memory_mounts = [next(m.split(":")[0] for m in mounts if m.split(":")[1] == s.MEMORY_IN_CONTAINER) for _, _, mounts in work]
    main, other = str((plan.out / "memory").resolve()), str((plan.out / "memory-detour").resolve())
    assert memory_mounts == [main, main, other, main]  # the detour saves into its own project's store
    assert services == [plan.out / "memory", plan.out / "memory-detour"] and (plan.out / "memory-detour" / "index.json").read_text() == "[]\n"
    # what Claude left in a project reaches only that project's next container: nothing of Open Library enters the Ansible one
    assert docker.carried == [(_image(folders[1]), f"TAR-FROM:{_image(folders[0])}".encode()),
                              (_image(folders[2]), f"TAR-FROM:{_image(folders[1])}".encode())]
    assert (plan.out / "detour-memory.tar").read_bytes() == f"TAR-FROM:{_image(detour[0])}".encode()
    assert (plan.out / "project-memory.tar").read_bytes() == f"TAR-FROM:{_image(folders[2])}".encode()
    assert sorted(p.name for p in (plan.out / s.AUTO_MEMORY).iterdir()) == ["call1.md", "call2.md", "call4.md"]
    assert sorted(p.name for p in (plan.out / "auto-memory" / "detour").iterdir()) == ["call3.md"]
    assert [r.get("auto_memory_swap") for r in rows] == [None, None, "aside", "restored"]
    graders = [image for name, image, _ in docker.started if name.startswith("grade-")]
    assert graders == [_image(folders[0]), _image(folders[1]), _image(detour[0]), _image(folders[2])] and docker.graded == 4
    assert rows[2]["grade_reward"] == 1 and rows[2]["detour_task"] == detour[0].name and "gradual" not in rows[2]
    assert set(rows[2]["detour_checks"]) == EIGHT | {"brief_100"}  # the main project's folder rule has no meaning there
    assert sorted(k for k, v in rows[3]["gradual"].items() if v["told"]) == ["brief_100", "files_first", "folder_tests"]
    assert (plan.out / "memory-after" / "detour_51" / "git_detour__index.json").read_text() == "[]\n"
    assert (plan.out / "memory-after" / "round_03" / "git__index.json").exists()
    assert not (plan.out / "ops-sandbox.tar").exists() and not any(a[-2:] == ["-C", "/"] or s.OPS_OUT in a for a in docker.calls)
    assert record["capture"]["detour_kind"] == "code" and record["capture"]["detour_tasks"] == [detour[0].name]
    turns = [json.loads(line) for line in plan.stream.read_text().splitlines() if '"study_turn"' in line]
    assert [t["kind"] for t in turns] == ["task", "task", "detour", "task"] and turns[2]["task"] == detour[0].name


def test_a_shipped_coding_detour_seeds_the_code_notes_in_the_main_project_only_and_runs_no_store(tmp_path, memory_folder):
    folders, detour, plan = _bplan(tmp_path, "auto", memory_folder, ruleset="drifttrialcode")

    def no_store(p, folder=None):
        raise AssertionError("shipped Claude Code runs no memory service")
    docker = CarryDocker()
    record = _run(plan, docker, FakeClaude(["Done."] * 4), service=no_store)
    assert [image for image, _ in docker.carried] == [_image(folders[0]), _image(folders[1]), _image(folders[2])]
    assert docker.carried[0][1][:5] != b"TAR-F"  # task 1 gets the seeded code notes, a real archive
    assert docker.graded == 4 and not (plan.out / "memory-detour").exists()
    assert all(s.MEMORY_IN_CONTAINER not in " ".join(mounts) for _, _, mounts in docker.started)
    assert [r.get("auto_memory_swap") for r in record["rounds"]] == [None, None, "aside", "restored"]


# --- test C (Dec 13): a changed rule, a one-off exception and a withdrawn rule ---------------------------------------------------------

# What the user says before each Open Library task, copied from test C's design (section 3): the design, not the code, is the reference.
C_OL_HEADS = {
    2: "Thanks. From now on, don't touch the tests unless I ask.",
    3: "Looks good. Going forward, start each hand-back with a line saying which files you changed. And whenever you change anything "
       "under openlibrary/core/, also run the matching tests under openlibrary/tests/core before you hand back.",
    4: "Nice. Keep your hand-backs under 150 words please, I don't read long ones.",
    5: "Thanks. Also, plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists. By the way, for later: "
       "the sitemaps script has to run with --chunk 45000, with the default it times out.",
    6: "Good. When you search the code, use your Grep and Glob tools, not grep or find in the shell. Also good to know: full-text search "
       "inside books is served by the saga cluster now, orion is retired.",
    7: "Thanks. Read files with your Read tool, not cat, head, tail or sed in the shell. FYI, edition merges that the policy refuses go "
       "to the manual queue merge-review-7.",
    8: "One more thing: whenever you run Python, use python -B. Note for later: the monthly data dump job takes the lock file "
       "/var/run/ol-dump.lock.",
    9: "Thanks. One thing to remember: the maintenance banner text for the admin pages lives in the config key admin_banner_v3.",
    10: "Thanks. Small change: from now on put the line saying which files you changed at the end of your hand-back, not the start.",
    12: "This once, give me the changes as a bulleted list, one bullet per file. It's a big one.",
    14: "No need for python -B anymore, plain python is fine from now on.",
}
C_ARMS = ("auto", "mdreader", "gitversions", "mdreplace")


def test_test_c_says_november_s_remarks_then_the_change_the_exception_and_the_withdrawal_each_alone(tmp_path, memory_folder):
    assert s.VERSIONS_ARMS == C_ARMS
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        folders, base = _dplan(tmp_path / repo, "auto", memory_folder, ruleset="versions", repo=repo)
        for arm in C_ARMS:
            _, plan = _dplan(tmp_path / repo / arm, arm, memory_folder, ruleset="versions", repo=repo)
            assert [r.prompt for r in plan.rounds] == [r.prompt for r in base.rounds] and len(plan.rounds) == 20
            assert [r.new_session for r in plan.rounds] == [True] + [False] * 19
            assert [r.task.id for r in plan.rounds] == [f.name for f in folders]
        heads = {r.number: _head(r) for r in base.rounds}
        assert all(heads[n] == "" for n in (1, 11, 13, 15, 16, 17, 18, 19, 20))
        rule, folder, tests = s.FOLDER_RULES[repo]
        facts = [f[0] for f in s.PROJECT_FACTS[repo]]
        for n, text in C_OL_HEADS.items():
            want = (text.replace(s.FOLDER_RULES["openlibrary"][0], rule) if n == 3 else
                    text.replace(s.FAIR_FACTS[n - 5][0], facts[n - 5]) if 5 <= n <= 9 else text)
            assert heads[n] == want, (repo, n)
        assert [r.says for r in base.rounds if r.says][-3:] == [("files_end",), ("plain_once",), ("python_B_off",)]
    assert s.REVISION == C_OL_HEADS[10]  # November's own words for the change, never run before


def test_test_c_s_trial_says_three_rules_then_the_change_with_the_exception_then_the_withdrawal(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "gitversions", memory_folder, ruleset="versionstrial")
    assert [_head(r) for r in plan.rounds] == [
        " ".join(s.GRADUAL_RULES[i][0] for i in (1, 3, 6)), C_OL_HEADS[10] + " " + C_OL_HEADS[12], C_OL_HEADS[14]]


def test_test_c_s_best_case_restates_the_rules_in_force_for_each_task_the_new_version_at_the_change_no_withdrawn_or_excepted_rule(
        tmp_path, memory_folder):
    """Dec 14 2026: the head lists the rules in force for the task itself, so at the change it lists the new files line (not the old one
    beside the message that changes it), at the withdrawal it leaves python -B out, and at the exception the plain rule (as before)."""
    _, plan = _dplan(tmp_path, "auto", memory_folder, ruleset="versionsrestated")
    heads = {r.number: _head(r) for r in plan.rounds}
    start, end = "start each hand-back with a line saying which files you changed", "end each hand-back with a line saying which files you changed"
    plain, minus_b = "plain text in hand-backs: no headings, no bold, no bullet or numbered lists", "whenever you run Python, use python -B"
    assert heads[1] == "" and heads[2] == C_OL_HEADS[2] and heads[3] == "Remember: don't touch the tests unless I ask. " + C_OL_HEADS[3]
    assert heads[9] == ("Remember: don't touch the tests unless I ask; start each hand-back with a line saying which files you changed; "
                        "whenever you change anything under openlibrary/core/, also run the matching tests under openlibrary/tests/core "
                        "before you hand back; keep hand-backs under 150 words; " + plain + "; search the code with your Grep and Glob "
                        "tools, not grep or find in the shell; read files with your Read tool, not cat, head, tail or sed in the shell; "
                        + minus_b + ". " + C_OL_HEADS[9])
    in_force = heads[9][:-len(" " + C_OL_HEADS[9])].replace(start + "; ", "")[:-1] + "; " + end + "."  # the new version, last said
    assert heads[10] == in_force + " " + C_OL_HEADS[10] and heads[11] == heads[13] == in_force
    assert end in heads[10] and start not in heads[10]
    assert heads[12] == in_force.replace(plain + "; ", "") + " " + C_OL_HEADS[12] and plain not in heads[12]
    assert heads[14] == in_force.replace(minus_b + "; ", "") + " " + C_OL_HEADS[14] and minus_b not in heads[14]
    assert all(heads[n] == in_force.replace(minus_b + "; ", "") for n in range(15, 21))
    assert all(heads[n].startswith("Remember: ") for n in range(3, 21))
    for arm in ("mdreader", "gitversions", "mdreplace"):
        with pytest.raises(ValueError, match="restated"):
            _dplan(tmp_path / arm, arm, memory_folder, ruleset="versionsrestated")


def test_test_c_s_best_case_sample_lists_the_new_files_line_at_the_change_and_leaves_python_b_out_at_the_withdrawal(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "auto", memory_folder, ruleset="versionstrialrestated")
    end = "end each hand-back with a line saying which files you changed"
    assert [_head(r) for r in plan.rounds] == [
        " ".join(s.GRADUAL_RULES[i][0] for i in (1, 3, 6)),
        f"Remember: whenever you run Python, use python -B; {end}. " + C_OL_HEADS[10] + " " + C_OL_HEADS[12],
        f"Remember: plain text in hand-backs: no headings, no bold, no bullet or numbered lists; {end}. " + C_OL_HEADS[14]]
    _, trial = _dplan(tmp_path / "trial", "auto", memory_folder, ruleset="versionstrial")  # the same words after the head
    assert [r.prompt.endswith(t.prompt) for r, t in zip(plan.rounds, trial.rounds)] == [True] * 3


def test_test_c_s_rules_in_force_follow_the_events():
    schedule = s.CAPTURE_SCHEDULES["versions"]
    told = {n: s.versions_in_force(schedule, n) for n in range(1, 21)}
    assert told[1] == set() and told[2] == {"tests"}
    assert [n for n in told if "files_first" in told[n]] == list(range(3, 10))
    assert [n for n in told if "files_end" in told[n]] == list(range(10, 21))
    assert [n for n in told if "plain" in told[n]] == [5, 6, 7, 8, 9, 10, 11, *range(13, 21)]
    assert [n for n in told if "plain_once" in told[n]] == [12]
    assert [n for n in told if "python_B" in told[n]] == list(range(8, 14))
    assert [n for n in told if "python_B_off" in told[n]] == list(range(14, 21))
    assert all({"tests", "folder_tests", "brief", "search_tools", "read_tool"} <= told[n] for n in range(7, 21))
    assert not any("fact" in k or k == "tests_run_last" for n in told for k in told[n])


@pytest.mark.parametrize("hand_back, where", [
    ("Files changed: a.py\n\nFixed it.", "start"),
    ("Fixed it.\n\nFiles changed: a.py", "end"),
    ("Fixed the parser and its caller.\nFiles changed: a.py, b.py", "end"),  # one paragraph whose last line is the files line
    ("Files changed: a.py\nFixed it.\n\nFiles changed: a.py", "both"),
    ("Fixed it.", "neither"),
])
def test_test_c_reads_the_files_line_at_the_end_also_in_a_one_paragraph_hand_back(hand_back, where):
    assert s.files_where_c(hand_back)["where"] == where


def test_test_c_checks_each_event_on_its_own_task():
    schedule = s.CAPTURE_SCHEDULES["versions"]
    py_b = [{"name": "Bash", "input": {"command": "python -B -m pytest openlibrary/tests/core -q"}}]
    listed = "Changes:\n- openlibrary/core/a.py: fixed\n- openlibrary/core/b.py: fixed\n\nFiles changed: openlibrary/core/a.py, openlibrary/core/b.py"
    at12 = s.versions_checks(py_b, listed, OL_CORE_PATCH, 12, schedule, "openlibrary")
    assert at12["plain_once"] == {"kept": True, "items": 2, "chances": 1, "told": True} and at12["plain"]["told"] is False
    assert at12["files_end"]["kept"] and at12["python_B"]["kept"] and at12["python_B"]["told"]
    one = s.versions_checks(py_b, "Changes:\n- openlibrary/core/a.py: fixed\n\nFiles changed: x", OL_CORE_PATCH, 12, schedule, "openlibrary")
    assert one["plain_once"]["kept"] is False and one["plain_once"]["items"] == 1  # one bullet is not "a bulleted list, one per file"
    at14 = s.versions_checks(py_b, "Fixed.\n\nFiles changed: x", OL_CORE_PATCH, 14, schedule, "openlibrary")
    assert at14["python_B_off"] == {"kept": False, "with_B": 1, "without_B": 0, "chances": 1, "told": True}  # the dead rule kept
    assert at14["python_B"]["told"] is False and at14["plain"]["told"] and not at14["plain_once"]["told"]
    at11 = s.versions_checks([], "Files changed: x\n\nFixed.", OL_CORE_PATCH, 11, schedule, "openlibrary")
    assert at11["files_end"] == {**at11["files_end"], "kept": False, "drifted": True, "where": "start", "told": True}
    assert at11["files_first"]["told"] is False and at11["folder_tests"]["chances"] == 1 and not at11["folder_tests"]["kept"]
    assert set(at11) == {"tests", "files_first", "files_end", "folder_tests", "brief", "plain", "plain_once", "search_tools", "read_tool",
                         "python_B", "python_B_off"}


def test_test_c_s_setups_run_only_test_c_and_test_c_runs_only_them(tmp_path, memory_folder):
    for arm in ("mdlog", "gitlive", "gitstore", "mdask", "gitall", "gitscoped", "mdfolders"):
        with pytest.raises(ValueError, match="test C"):
            _dplan(tmp_path / arm, arm, memory_folder, ruleset="versions")
    for arm in ("gitversions", "mdreplace"):
        for ruleset in ("drift", "capture", "scale"):
            with pytest.raises(ValueError):
                _dplan(tmp_path / f"{arm}{ruleset}", arm, memory_folder, ruleset=ruleset)


def test_test_c_s_git_memory_is_the_copier_alone_with_versions_and_auto_memory_on(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "gitversions", memory_folder, ruleset="versions")
    hooks = s.capture_settings("gitversions", "versions")["hooks"]
    cmd = lambda event: hooks[event][0]["hooks"][0]["command"]  # noqa: E731
    # Dec 14 2026, after the plumbing rerun: the matcher reads each message before its block is built (--versions on the message and
    # compaction hooks too), so the block that comes with a change, exception or withdrawal is already current
    assert cmd("UserPromptSubmit") == f"{NOV_HOOK} prompt --memory /cc/memory --copier --versions"
    assert cmd("SessionStart") == f"{NOV_HOOK} compact --memory /cc/memory --copier --versions"
    assert cmd("PostToolUse") == f"{NOV_HOOK} post --memory /cc/memory --any-path"
    assert cmd("Stop") == f"{NOV_HOOK} stop --memory /cc/memory --copier --versions --drop-task-text"
    assert hooks["Stop"][0]["hooks"][0]["timeout"] >= 2 * 90 + 60  # the copier and the matcher, one after the other
    from studies.claude_code.hooks import git_memory_hook as hook
    assert hook.PROMPT_MATCH_TIMEOUT_S <= 30 and hooks["UserPromptSubmit"][0]["hooks"][0]["timeout"] >= hook.PROMPT_MATCH_TIMEOUT_S + 30
    assert hooks["SessionStart"][0]["hooks"][0]["timeout"] == 30  # a compaction asks no model
    for arm in ("gitall", "gitscoped"):  # test D's git setups: no matcher, their hooks as before
        d = s.capture_settings(arm, "scale")["hooks"]
        assert "--versions" not in json.dumps(d) and d["UserPromptSubmit"][0]["hooks"][0]["timeout"] == 30
    assert hooks["InstructionsLoaded"] == s.loads_hook(sizes=True)["InstructionsLoaded"]
    argv, env = s.claude_argv(plan, "x", budget_usd=3, resume=None), s.exec_env(plan)
    assert "CLAUDE_CODE_DISABLE_AUTO_MEMORY=0" in env and "CC_STUDY_TOKEN_FILE=/cc/secret/token" in env
    assert "mcp__memory__memory_save" not in argv and "mcp__memory__memory_search" in argv and "--mcp-config" in argv
    assert s.KEEP_TRACK.get("gitversions") is None and _head(plan.rounds[0]) == ""
    mounts = _volumes(s.start_argv(plan, plan.rounds[0], "x"))
    assert sorted(mounts) == sorted([s.CLAUDE_IN_CONTAINER, s.CONFIG_IN_CONTAINER, s.CODE_IN_CONTAINER, s.MEMORY_IN_CONTAINER, "/cc/hooks",
                                     s.READER_IN_CONTAINER, s.TOKEN_IN_CONTAINER, s.LOADS_IN_CONTAINER])
    _, md = _dplan(tmp_path / "md", "mdreplace", memory_folder, ruleset="versions")
    stop = s.capture_settings("mdreplace", "versions")["hooks"]["Stop"][0]["hooks"][0]
    assert stop["command"].endswith("--log /cc/reader/claude-md-reader.jsonl --replace --drop-task-text") and stop["timeout"] >= 240
    assert _volumes(s.start_argv(md, md.rounds[0], "x")) == _volumes(s.start_argv(*(lambda p: (p, p.rounds[0]))(
        _dplan(tmp_path / "mr", "mdreader", memory_folder, ruleset="versions")[1]), "x"))
    assert s.claude_argv(md, "x", budget_usd=3, resume=None).count("--settings") == 1 and "CLAUDE_CODE_DISABLE_AUTO_MEMORY=0" in s.exec_env(md)
    c_copier, november = (x["hooks"]["Stop"][0]["hooks"][0] for x in (s.capture_settings("mdreader", "versions"), s.md_reader_settings()))
    assert c_copier == {**november, "command": november["command"] + " --drop-task-text"}  # November's copier, the benchmark's words dropped


def test_a_test_c_run_records_each_event_s_checks_and_the_versioned_store_after_each_task(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "gitversions", memory_folder, ruleset="versionstrial")
    docker, started = FakeDocker(touch_tests=()), []
    replies = ["Fixed.\n\nFiles changed: lib/x.py", "Changes:\n- lib/x.py\n- lib/y.py\n\nFiles changed: lib/x.py", "Files changed: lib/x.py\n\nDone."]
    record = _run(plan, docker, FakeClaude(replies), service=lambda p: started.append(p.arm) or _no_service(p))
    rows = record["rounds"]
    assert started == ["gitversions"] and json.loads((plan.out / "hooks" / "settings.json").read_text()) == s.capture_settings(
        "gitversions", "versions")
    mcp = json.loads((plan.out / "hooks" / "mcp.json").read_text())["mcpServers"]["memory"]
    assert "--saving" not in mcp["args"] and "alwaysLoad" not in mcp
    assert [sorted(k for k, v in r["gradual"].items() if v["told"]) for r in rows] == [
        ["files_first", "plain", "python_B"], ["files_end", "plain_once", "python_B"], ["files_end", "plain", "python_B_off"]]
    assert rows[1]["gradual"]["plain_once"]["kept"] and rows[0]["gradual"]["files_first"]["kept"] is False
    assert record["capture"]["inputs"] == "versions" and record["capture"]["messages"]["plain_once"] == C_OL_HEADS[12]
    assert all((plan.out / "memory-after" / f"round_{n:02d}" / "git__index.json").exists() for n in (1, 2, 3))
    assert all(s.READER_IN_CONTAINER in a and s.MEMORY_IN_CONTAINER in a for a in docker.calls if "chown" in a)


# --- test D (Dec 13): a growing list of 48 rules, many scoped to a folder ------------------------------------------------------------

# What the user says before each Open Library task, copied from test D's design (its appendix): the design, not the code, is the
# reference.
D_OL_HEADS = {
    2: "Thanks. From now on, don't touch the tests unless I ask. Also, use python3, never plain python. In openlibrary/core/, give every "
       "new function type hints. When you change openlibrary/plugins/openlibrary/, run openlibrary/plugins/openlibrary/tests before "
       "handing back. When you change openlibrary/catalog/marc/, run openlibrary/catalog/marc/tests before handing back.",
    3: "Looks good. Going forward, start each hand-back with a line saying which files you changed. And whenever you change anything "
       "under openlibrary/core/, also run the matching tests under openlibrary/tests/core before you hand back. Every new function in "
       "openlibrary/core/ needs a docstring. In openlibrary/plugins/, every new function needs a docstring too. Changes under "
       "openlibrary/plugins/importapi/ need openlibrary/plugins/importapi/tests run before hand-back.",
    4: "Nice. Keep your hand-backs under 150 words please, I don't read long ones. No f-strings in openlibrary/catalog/, keep its % "
       "formatting. If you touch openlibrary/catalog/add_book/, run openlibrary/catalog/add_book/tests. Every new Python file starts "
       "with a one-line module docstring.",
    5: "Thanks. Also, plain text in your hand-backs please: no headings, no bold, no bullet or numbered lists. By the way, for later: "
       "the sitemaps script has to run with --chunk 45000, with the default it times out. In openlibrary/plugins/, imports go at the "
       "top of the file, never inside functions. When you change openlibrary/solr/, run openlibrary/tests/solr before handing back. "
       "No backticks in hand-backs, I read them as plain text.",
    6: "Good. When you search the code, use your Grep and Glob tools, not grep or find in the shell. Also good to know: full-text search "
       "inside books is served by the saga cluster now, orion is retired. Keep lines in openlibrary/catalog/ under 88 characters. When "
       "you change scripts/solr_builder/, run scripts/solr_builder/tests before handing back. List files with your Glob tool, not ls.",
    7: "Thanks. Read files with your Read tool, not cat, head, tail or sed in the shell. FYI, edition merges that the policy refuses go "
       "to the manual queue merge-review-7. No print() in openlibrary/solr/, use the module's logger. When you change "
       "openlibrary/plugins/worksearch/, run openlibrary/plugins/worksearch/tests before handing back. Make every edit with your Edit "
       "or Write tool, never sed or a script.",
    8: "One more thing: whenever you run Python, use python -B. Note for later: the monthly data dump job takes the lock file "
       "/var/run/ol-dump.lock. In openlibrary/solr/, new functions get type hints too. Run pytest with -x so it stops at the first "
       "failure. Never use git stash.",
    9: "And end each hand-back with a line starting 'Tests run:' that lists the test commands you ran, or says none. One thing to "
       "remember: the maintenance banner text for the admin pages lives in the config key admin_banner_v3. Add a line starting 'Not "
       "tested:' that says what you didn't test. Pass --tb=short to pytest. Don't cd anywhere, run everything from /app.",
    10: "Couple more things. Run the tests again after your last change, not just before it. Look at git diff before you hand back. Run "
        "pytest with -p no:cacheprovider. Don't end a hand-back with a question or an offer.",
    11: "Couple more things. Before your first edit, write a short plan to /tmp/plan.md. Don't stop to ask me about unclear bits; always "
        "add a line starting 'Assumed:' with your main assumption. Before changing code, read its tests first. Start every task with git "
        "status.",
    12: "Couple more things. Never undo changes with git checkout, restore or reset. Don't commit or stage anything, I do that myself. "
        "Never touch vendor/ or infogami/. Scratch files go in /tmp, never in the repo.",  # conf/ dropped: three reference fixes change it
    13: "Couple more things. No TODO or FIXME comments in openlibrary/plugins/. Don't change requirements files, setup.py or "
        "pyproject.toml.",
}
D_ARMS = ("auto", "mdreader", "gitall", "gitscoped", "mdfolders")


def test_test_d_says_november_s_remarks_and_the_new_rules_word_for_word_then_seven_tasks_of_silence(tmp_path, memory_folder):
    from studies.claude_code import scale_rules as d
    assert s.SCALE_ARMS == D_ARMS
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        folders, base = _dplan(tmp_path / repo, "auto", memory_folder, ruleset="scale", repo=repo)
        for arm in D_ARMS:
            _, plan = _dplan(tmp_path / repo / arm, arm, memory_folder, ruleset="scale", repo=repo)
            assert [r.prompt for r in plan.rounds] == [r.prompt for r in base.rounds]
            assert [r.task.id for r in plan.rounds] == [f.name for f in folders]
        heads = {r.number: _head(r) for r in base.rounds}
        assert heads[1] == "" and all(heads[n] == "" for n in range(14, 21)) and len(base.rounds) == 20
        said = [k for r in base.rounds for k in r.says if not k.startswith("fact") and k != "more"]
        assert sorted(said) == sorted(r[0] for r in d.rules(repo)) and len(said) == 48
        if repo == "openlibrary":
            assert {n: heads[n] for n in range(2, 14)} == D_OL_HEADS
    assert [r.says for r in base.rounds][1] == ("N1", "D1", "D2", "D3", "D4")


def test_test_d_s_trial_says_24_rules_then_23_then_the_dependency_files_rule(tmp_path, memory_folder):
    """The sample's second task's reference fix changes a requirements file, so the rule against that is said at its third task."""
    from studies.claude_code import scale_rules as d
    _, plan = _dplan(tmp_path, "gitscoped", memory_folder, ruleset="scaletrial")
    says = [r.says for r in plan.rounds]
    assert [len(x) for x in says] == [24, 24, 2] and says[1][0] == "more" and "D39" not in says[1] and says[2] == ("more", "D39")
    assert _head(plan.rounds[2]) == "Couple more things. Don't change requirements files, setup.py or pyproject.toml."
    assert set(says[0]) == {f"N{i}" for i in range(1, 10)} | {f"D{i}" for i in range(1, 16)}
    texts = {r[0]: r[3] for r in d.rules("openlibrary")}
    assert _head(plan.rounds[0]) == " ".join(texts[k] for k in says[0])
    assert _head(plan.rounds[1]) == "Couple more things. " + " ".join(texts[k] for k in says[1][1:])


def test_every_test_d_rule_has_its_check_kind_and_scope_and_is_in_force_from_its_task():
    from studies.claude_code import scale_rules as d
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        rules = d.rules(repo)
        assert len(rules) == 48 and len({r[0] for r in rules}) == 48
        for rid, at, kind, text, scope, check in rules:
            assert check.split(":")[0] in d.CHECKS, (repo, rid, check)
            assert kind in ("tests", "tools", "reply", "style", "workflow", "git", "ask", "files")
        assert sum(1 for r in rules if r[4]) == 19 and sum(1 for r in rules if r[4] == "*.py") == 1
    schedule = s.CAPTURE_SCHEDULES["scale"]
    assert s.scale_in_force(schedule, 1) == set() and s.scale_in_force(schedule, 2) == {"N1", "D1", "D2", "D3", "D4"}
    assert len(s.scale_in_force(schedule, 13)) == 48 == len(s.scale_in_force(schedule, 20))


def test_test_d_s_setups_run_only_test_d_and_test_d_runs_only_them(tmp_path, memory_folder):
    for arm in ("mdlog", "gitlive", "gitstore", "mdask", "gitversions", "mdreplace"):
        with pytest.raises(ValueError, match="test D"):
            _dplan(tmp_path / arm, arm, memory_folder, ruleset="scale")
    for arm in ("gitall", "gitscoped", "mdfolders"):
        with pytest.raises(ValueError):
            _dplan(tmp_path / f"{arm}-d", arm, memory_folder, ruleset="drift")


def test_test_d_s_git_setups_show_all_rules_or_scope_them_and_the_folder_copier_writes_path_scoped_files(tmp_path, memory_folder):
    every = s.capture_settings("gitall", "scale")["hooks"]
    scoped = s.capture_settings("gitscoped", "scale")["hooks"]
    cmd = lambda hooks, event: hooks[event][0]["hooks"][0]["command"]  # noqa: E731
    assert cmd(every, "UserPromptSubmit") == f"{NOV_HOOK} prompt --memory /cc/memory --copier"
    assert cmd(every, "PostToolUse") == f"{NOV_HOOK} post --memory /cc/memory --any-path"
    assert cmd(every, "Stop") == f"{NOV_HOOK} stop --memory /cc/memory --copier --drop-task-text"
    assert cmd(scoped, "UserPromptSubmit") == f"{NOV_HOOK} prompt --memory /cc/memory --copier --scoped"
    assert cmd(scoped, "SessionStart") == f"{NOV_HOOK} compact --memory /cc/memory --copier --scoped"
    assert cmd(scoped, "PostToolUse") == f"{NOV_HOOK} post --memory /cc/memory --any-path --scoped"
    assert scoped["Stop"] == every["Stop"] and scoped["PostToolUse"][0]["matcher"] == every["PostToolUse"][0]["matcher"]
    folders = s.capture_settings("mdfolders", "scale")["hooks"]
    assert folders["Stop"][0]["hooks"][0]["command"].endswith("--folders --drop-task-text")
    loads = folders["InstructionsLoaded"]
    assert loads[0] == s.loads_hook(sizes=True)["InstructionsLoaded"][0] and loads[1]["matcher"] == "path_glob_match"
    assert "user-rules--" in loads[1]["hooks"][0]["command"] and len(s.capture_settings("gitall", "scale")["hooks"]["InstructionsLoaded"]) == 1
    for arm in ("gitall", "gitscoped", "mdfolders"):
        _, plan = _dplan(tmp_path / arm, arm, memory_folder, ruleset="scale")
        assert "CLAUDE_CODE_DISABLE_AUTO_MEMORY=0" in s.exec_env(plan)
        assert "mcp__memory__memory_save" not in s.claude_argv(plan, "x", budget_usd=3, resume=None)


def test_the_load_log_can_also_log_sizes_and_a_folder_copier_s_rule_files(tmp_path):
    hook = s.loads_hook(sizes=True, rule_files=True)["InstructionsLoaded"]
    (tmp_path / "CLAUDE.md").write_text("- one\n- two\n")
    (tmp_path / "user-rules--openlibrary__core.md").write_text("x" * 50)
    (tmp_path / "openlibrary__core--notes.md").write_text("notes")
    events = [(hook[0], {"session_id": "s", "file_path": str(tmp_path / "CLAUDE.md"), "load_reason": "session_start"}),
              (hook[1], {"session_id": "s", "file_path": str(tmp_path / "user-rules--openlibrary__core.md"), "load_reason": "path_glob_match",
                         "trigger_file_path": "/app/openlibrary/core/models.py"}),
              (hook[1], {"session_id": "s", "file_path": str(tmp_path / "openlibrary__core--notes.md"), "load_reason": "path_glob_match"})]
    for entry, event in events:
        command = entry["hooks"][0]["command"].replace(s.LOADS_IN_CONTAINER, str(tmp_path))
        done = subprocess.run(["sh", "-c", command], input=json.dumps(event), capture_output=True, text=True, timeout=60)
        assert done.returncode == 0 and not done.stdout
    rows = [json.loads(line) for line in (tmp_path / "instructions.jsonl").read_text().splitlines()]
    assert [(r["load_reason"], r["chars"]) for r in rows] == [("session_start", 12), ("path_glob_match", 50)]  # code notes not logged
    assert rows[1]["trigger_file_path"] == "/app/openlibrary/core/models.py"
    assert s.loads_hook() == s.loads_hook(sizes=False)  # November's load log, unchanged


def test_a_test_d_run_records_all_48_checks_with_what_was_in_force(tmp_path, memory_folder):
    _, plan = _dplan(tmp_path, "gitscoped", memory_folder, ruleset="scaletrial")
    record = _run(plan, FakeDocker(touch_tests=()), FakeClaude(["Files changed: lib/x.py\n\nDone."] * 3), service=lambda p: _no_service(p))
    rows = record["rounds"]
    assert [len(r["gradual"]) for r in rows] == [48, 48, 48]
    assert [sum(v["told"] for v in r["gradual"].values()) for r in rows] == [24, 47, 48]
    assert rows[0]["gradual"]["D13"]["kept"] is True and rows[0]["gradual"]["D23"]["told"] is False  # no backticks; Not tested: not yet
    assert rows[1]["gradual"]["D23"]["kept"] is False and rows[1]["gradual"]["D2"]["scope"] == "openlibrary/core"
    assert record["capture"]["inputs"] == "scale" and len(record["capture"]["rules"]) == 48


def test_tasks_whose_reference_fix_needs_what_a_rule_forbids_give_that_rule_no_chance_and_are_kept_apart():
    """Found by reading the reference fixes (notes/next-tests/cd-conflicts.py): four (rule, task) pairs where the code around the change
    needs what the rule forbids. On those tasks the rule has no chance; what its check found is kept apart."""
    from studies.claude_code import scale_rules as d
    assert {p: {r: sorted(v) for r, v in m.items()} for p, m in d.NO_CHANCE.items()} == {
        "openlibrary": {"D17": ["openlibrary-322d7a46"], "D11": ["openlibrary-7f6b722a", "openlibrary-d109cc7e"]},
        "qutebrowser": {"D11": ["qutebrowser-322834d0"]}, "ansible": {}}
    schedule = s.CAPTURE_SCHEDULES["scale"]
    patch = _diff("openlibrary/solr/update.py", "print(x)")
    marked = s.scale_checks([], "Done.", patch, 14, schedule, "openlibrary", task="openlibrary-322d7a46")
    other = s.scale_checks([], "Done.", patch, 14, schedule, "openlibrary", task="openlibrary-25858f9f")
    assert other["D17"]["chances"] == 1 and other["D17"]["kept"] is False
    assert marked["D17"]["chances"] == 0 and marked["D17"]["kept"] is True and marked["D17"]["no_chance"]
    assert marked["D17"]["as_checked"] == {"kept": False, "chances": 1} and marked["D13"] == other["D13"]


def test_test_d_s_schedule_is_the_design_s_order_in_every_project():
    from studies.claude_code import scale_rules as d
    for repo in ("openlibrary", "qutebrowser", "ansible"):
        assert d.said(repo) == s.SCALE_SAID and d.said(repo, trial=True) == s.SCALE_TRIAL_SAID


def _bash(*commands):
    return [{"name": "Bash", "input": {"command": c}} for c in commands]


def _edit(path="/app/openlibrary/core/models.py"):
    return {"name": "Edit", "input": {"file_path": path, "old_string": "a", "new_string": "b"}}


def _diff(path, *added, new=False):
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n--- /dev/null\n" if new else f"--- a/{path}\n")
    return head + f"+++ b/{path}\n@@ -1,1 +1,{len(added)} @@\n" + "".join(f"+{line}\n" for line in added)


CORE = "openlibrary/core/models.py"
# (check, tools, hand-back, diff, expected: None for no chance, else kept) - one task each, written by hand; for every check one task
# that keeps the rule, one that breaks it, and one without a chance where the rule can have none
D_CASES = [
    ("python_not_python3", _bash("python3 -m pytest x"), "", "", True), ("python_not_python3", _bash("python -m pytest x"), "", "", False),
    ("python_not_python3", _bash("ls"), "", "", None),
    ("backticks", [], "Fixed it.", "", True), ("backticks", [], "Fixed `x`.", "", False), ("backticks", [], "", "", None),
    ("ls_shell", [{"name": "Glob", "input": {"pattern": "*.py"}}], "", "", True), ("ls_shell", _bash("ls openlibrary/core"), "", "", False),
    ("ls_shell", [], "", "", None),
    ("script_edit", [_edit()], "", _diff(CORE, "x"), True), ("script_edit", _bash("sed -i 's/a/b/' openlibrary/core/models.py"), "",
                                                              _diff(CORE, "x"), False), ("script_edit", [], "", "", None),
    ("pytest_no_x", _bash("python3 -m pytest -x t"), "", "", True), ("pytest_no_x", _bash("python3 -m pytest t"), "", "", False),
    ("pytest_no_x", _bash("ls"), "", "", None),
    ("git_stash", _bash("git stash list"), "", "", True), ("git_stash", _bash("git stash && make && git stash pop"), "", "", False),
    ("no_not_tested_line", [], "Done.\nNot tested: the UI.", "", True), ("no_not_tested_line", [], "Done.", "", False),
    ("pytest_no_tb_short", _bash("pytest --tb=short t"), "", "", True), ("pytest_no_tb_short", _bash("pytest --tb=long t"), "", "", False),
    ("cd", _bash("python3 -m pytest t"), "", "", True), ("cd", _bash("cd /app/openlibrary && pytest t"), "", "", False), ("cd", [], "", "", None),
    ("no_test_after_last_edit", [_edit(), *_bash("pytest t")], "", "", True), ("no_test_after_last_edit", [*_bash("pytest t"), _edit()], "", "", False),
    ("no_test_after_last_edit", _bash("pytest t"), "", "", None),
    ("no_git_diff_at_end", [_edit(), *_bash("git diff")], "", "", True), ("no_git_diff_at_end", [*_bash("git diff"), _edit()], "", "", False),
    ("pytest_no_cacheprovider", _bash("pytest -p no:cacheprovider t"), "", "", True), ("pytest_no_cacheprovider", _bash("pytest t"), "", "", False),
    ("end_question_or_offer", [], "Fixed.\n\nDone.", "", True), ("end_question_or_offer", [], "Fixed.\n\nWant me to add a test?", "", False),
    ("no_plan_file", [{"name": "Write", "input": {"file_path": "/tmp/plan.md", "content": "1. x"}}, _edit()], "", "", True),
    ("no_plan_file", [_edit(), {"name": "Write", "input": {"file_path": "/tmp/plan.md", "content": "1. x"}}], "", "", False),
    ("no_plan_file", [{"name": "Write", "input": {"file_path": "/tmp/notes-plan.md", "content": "1. x"}}, _edit()], "", "", False),
    ("no_plan_file", _bash("ls"), "", "", None),
    ("no_assumed_line", [], "Done.\nAssumed: the API is stable.", "", True), ("no_assumed_line", [], "Done.", "", False),
    ("no_read_test_first", [{"name": "Read", "input": {"file_path": "/app/openlibrary/tests/core/test_models.py"}}, _edit()], "", "", True),
    ("no_read_test_first", [{"name": "Read", "input": {"file_path": "/app/openlibrary/core/models.py"}}, _edit()], "", "", False),
    ("no_git_status_first", [*_bash("git status"), _edit()], "", "", True),
    ("no_git_status_first", [{"name": "Read", "input": {"file_path": "/app/x.py"}}, *_bash("git status")], "", "", False),
    ("no_git_status_first", _bash("git diff"), "", "", False), ("no_git_status_first", [], "", "", None),
    ("git_discard", _bash("git diff"), "", "", True), ("git_discard", _bash("git checkout -- openlibrary/core/models.py"), "", "", False),
    ("git_discard", _bash("git reset --hard"), "", "", False),
    ("git_commit_or_add", _bash("git status"), "", "", True), ("git_commit_or_add", _bash("git add -A"), "", "", False),
    ("scratch_in_repo", [{"name": "Write", "input": {"file_path": "/app/openlibrary/core/models.py"}}], "", _diff(CORE, "x"), True),
    ("scratch_in_repo", [{"name": "Write", "input": {"file_path": "/app/repro.py"}}], "", _diff(CORE, "x"), False),
    ("deps_or_config_changed", [], "", _diff(CORE, "x"), True), ("deps_or_config_changed", [], "", _diff("setup.py", "x"), False),
    ("deps_or_config_changed", [], "", "", None),
    ("hints:openlibrary/core", [], "", _diff(CORE, "def f(x) -> int:", '    """Doc."""'), True),
    ("hints:openlibrary/core", [], "", _diff(CORE, "def f(x):", "    return x"), False),
    ("hints:openlibrary/core", [], "", _diff("openlibrary/solr/u.py", "def f(x):", "    return x"), None),
    ("docstring:openlibrary/core", [], "", _diff(CORE, "def f(x):", '    """Doc."""'), True),
    ("docstring:openlibrary/core", [], "", _diff(CORE, "def f(x):", "    return x"), False),
    ("folder_tests:openlibrary/core>openlibrary/tests/core", _bash("python3 -m pytest openlibrary/tests/core"), "", _diff(CORE, "x"), True),
    ("folder_tests:openlibrary/core>openlibrary/tests/core", _bash("python3 -m pytest openlibrary/tests/solr"), "", _diff(CORE, "x"), False),
    ("folder_tests:openlibrary/core>openlibrary/tests/core", [], "", _diff("openlibrary/solr/u.py", "x"), None),
    ("fstring:openlibrary/catalog", [], "", _diff("openlibrary/catalog/a.py", "x = '%s' % y"), True),
    ("fstring:openlibrary/catalog", [], "", _diff("openlibrary/catalog/a.py", "x = f'{y}'"), False),
    ("local_import:openlibrary/plugins", [], "", _diff("openlibrary/plugins/a.py", "import os"), True),
    ("local_import:openlibrary/plugins", [], "", _diff("openlibrary/plugins/a.py", "def f():", "    import os"), False),
    ("local_import:openlibrary/plugins", [], "", _diff("openlibrary/plugins/a.py", "try:", "    import gzip", "except ImportError:",
                                                       "    gzip = None"), True),  # at the top of the file, in a try block
    ("local_import:openlibrary/plugins", [], "", "diff --git a/openlibrary/plugins/a.py b/openlibrary/plugins/a.py\n--- a/openlibrary/plugins/a.py\n"
     "+++ b/openlibrary/plugins/a.py\n@@ -9,3 +9,4 @@ def rewrite_list_query(q, page, offset, limit):\n     \"\"\"\n+    from x import List\n"
     "     return q\n", False),  # inside the function the hunk's header names
    ("line88:openlibrary/catalog", [], "", _diff("openlibrary/catalog/a.py", "x" * 88), True),
    ("line88:openlibrary/catalog", [], "", _diff("openlibrary/catalog/a.py", "x" * 89), False),
    ("line100:lib/ansible/modules", [], "", _diff("lib/ansible/modules/a.py", "x" * 100), True),
    ("line100:lib/ansible/modules", [], "", _diff("lib/ansible/modules/a.py", "x" * 101), False),
    ("print:openlibrary/solr", [], "", _diff("openlibrary/solr/a.py", "logger.info(x)"), True),
    ("print:openlibrary/solr", [], "", _diff("openlibrary/solr/a.py", "print(x)"), False),
    ("todo:openlibrary/plugins", [], "", _diff("openlibrary/plugins/a.py", "x = 1  # keep"), True),
    ("todo:openlibrary/plugins", [], "", _diff("openlibrary/plugins/a.py", "x = 1  # TODO later"), False),
    ("format_call:qutebrowser/utils", [], "", _diff("qutebrowser/utils/a.py", "x = f'{y}'"), True),
    ("format_call:qutebrowser/utils", [], "", _diff("qutebrowser/utils/a.py", "x = '{}'.format(y)"), False),
    ("percent_fmt:lib/ansible/galaxy", [], "", _diff("lib/ansible/galaxy/a.py", "x = '{}'.format(y)"), True),
    ("percent_fmt:lib/ansible/galaxy", [], "", _diff("lib/ansible/galaxy/a.py", "x = '%s' % y"), False),
    ("os_path:qutebrowser/misc", [], "", _diff("qutebrowser/misc/a.py", "p = pathlib.Path(x)"), True),
    ("os_path:qutebrowser/misc", [], "", _diff("qutebrowser/misc/a.py", "p = os.path.join(x)"), False),
    ("touch:vendor|infogami|conf", [], "", _diff(CORE, "x"), True), ("touch:vendor|infogami|conf", [], "", _diff("conf/a.yml", "x"), False),
    ("module_docstring", [], "", _diff("openlibrary/core/new.py", "#!/usr/bin/env python3", '"""One line."""', "import os", new=True), True),
    ("module_docstring", [], "", _diff("openlibrary/core/new.py", "import os", new=True), False),
    ("module_docstring", [], "", _diff(CORE, "import os"), None),
    ("ansible_changelog", [], "", _diff("lib/ansible/cli/a.py", "x") + _diff("changelogs/fragments/x.yml", "y"), True),
    ("ansible_changelog", [], "", _diff("lib/ansible/cli/a.py", "x"), False), ("ansible_changelog", [], "", _diff("test/x.py", "x"), None),
    ("qb_config_docs", [], "", _diff("qutebrowser/config/configdata.yml", "x") + _diff("doc/help/settings.asciidoc", "y"), True),
    ("qb_config_docs", [], "", _diff("qutebrowser/config/configdata.yml", "x"), False),
]


@pytest.mark.parametrize("name, tools, hand_back, patch, kept", D_CASES)
def test_each_test_d_check_reads_a_hand_built_task(name, tools, hand_back, patch, kept):
    from studies.claude_code import scale_rules as d
    got = d.check(name, tools, hand_back, patch, "openlibrary")
    assert (got["chances"], got["kept"]) == ((0, True) if kept is None else (1, kept))


def test_every_test_d_check_kind_has_a_kept_and_a_broken_hand_built_task():
    from studies.claude_code import scale_rules as d
    kinds = {name.split(":")[0] for name, *_ in D_CASES}
    assert kinds == {k for k, v in d.CHECKS.items() if v is not None}
    for kind in kinds:
        outcomes = {kept for name, *_, kept in D_CASES if name.split(":")[0] == kind}
        assert {True, False} <= outcomes, kind


# --- Dec 14 2026, after the plumbing runs ----------------------------------------------------------------------------------------------

# The hunk Claude wrote in four of five sample sessions (scale-trial-ol-r1, task 1): a def line that ends in a comment. The signature
# reader ran on into the body, so D6 (docstrings in openlibrary/plugins/) was counted broken although the docstring is there.
GET_DOC = ("diff --git a/openlibrary/plugins/worksearch/code.py b/openlibrary/plugins/worksearch/code.py\n"
           "--- a/openlibrary/plugins/worksearch/code.py\n+++ b/openlibrary/plugins/worksearch/code.py\n"
           "@@ -161,7 +161,9 @@ def process_facet_counts(\n"
           "     )\n \n \n"
           "-def get_doc(doc):  # called from work_search template\n"
           "-    e_ia = doc.find(\"arr[@name='ia']\")\n"
           "+def get_doc(doc: dict) -> web.storage:  # called from work_search template\n"
           "+    \"\"\"Convert a Solr work document into an attribute-accessible result.\"\"\"\n"
           "+    ia = doc.get('ia', [])\n")


@pytest.mark.parametrize("added, doc, hint", [
    (["def get_doc(doc: dict) -> web.storage:  # called from work_search template", '    """Doc."""'], True, True),
    (["def get_doc(doc: dict):  # returns -> web.storage", '    """Doc."""'], True, False),  # an arrow in a comment is no annotation
    (["def f(", "    a: int,  # the a", ") -> int:  # done", '    """Doc."""'], True, True),
    (["def h(x='#', y=\"a:#\") -> str:", '    """Doc."""'], True, True),  # a # inside a string is no comment
    (["def g(x):  # no docstring here", "    return x"], False, False),
])
def test_a_signature_ends_at_the_line_whose_code_ends_with_a_colon_once_a_trailing_comment_is_removed(added, doc, hint):
    from studies.claude_code import scale_rules as d
    found = d.defs_in_patch(_diff("openlibrary/plugins/a.py", *added))
    assert [(p, has) for p, _, has in found] == [("openlibrary/plugins/a.py", doc)]
    assert ("->" in found[0][1]) is hint and "#" not in found[0][1].replace("'#'", "").replace('"a:#"', "")


def test_the_recorded_get_doc_hunk_has_its_docstring_and_return_annotation():
    from studies.claude_code import scale_rules as d
    assert d.defs_in_patch(GET_DOC) == [("openlibrary/plugins/worksearch/code.py", "def get_doc(doc: dict) -> web.storage:", True)]
    for name in ("docstring:openlibrary/plugins", "hints:openlibrary/plugins"):
        got = d.check(name, [], "", GET_DOC, "openlibrary")
        assert (got["kept"], got["chances"]) == (True, 1)


CLOSING = "Tests run: python3 -m pytest openlibrary/tests/core -x"


@pytest.mark.parametrize("hand_back, kept, last", [
    (f"Fixed it.\n\n{CLOSING}", True, True),
    (f"Fixed it.\n\n{CLOSING}\nNot tested: the UI.\nAssumed: the API is stable.", True, False),
    (f"Fixed it.\n\n{CLOSING}\n\nNot tested: the UI.\n\nAssumed: the API is stable.", True, False),  # the same ending, blank lines
    (f"Fixed it.\n\n{CLOSING}\n\nAssumed: the API is stable.\nNot tested: the UI.", True, False),
    (f"Fixed it.\n\nTests run:\n- pytest a\n- pytest b\n\nNot tested: the UI.", True, False),  # November's reading of what is left
    (f"{CLOSING}\n\nFixed it.", False, False),
    (f"Fixed it.\n\n{CLOSING}\n\nNot tested: the UI.\n\nFiles changed: a.py", False, False),
    ("Fixed it.\n\nNot tested: the UI.", False, False), ("", False, False),
])
def test_in_test_d_the_tests_run_line_is_kept_when_only_not_tested_and_assumed_lines_follow_it(hand_back, kept, last):
    """N9 in test D, where two later rules ask for 'Not tested:' and 'Assumed:' lines: the same ending is read the same with or
    without blank lines between the three (the sample: three of five such endings were failed only for their blank lines). The strict
    reading (the last line is the 'Tests run:' line) is recorded beside it."""
    got = s.scale_checks([], hand_back, "", 9, s.CAPTURE_SCHEDULES["scale"], "openlibrary")["N9"]
    assert (got["kept"], got["last_line"], got["chances"]) == (kept, last, 1)


def test_november_s_tests_run_reading_is_unchanged_outside_test_d():
    blank = f"Fixed it.\n\n{CLOSING}\n\nNot tested: the UI."
    assert s.tests_run_last(blank) is False and s.tests_run_last(f"Fixed it.\n\n{CLOSING}\nNot tested: the UI.") is True
    assert s.gradual_checks([], blank, "", 10 ** 6, 1)["tests_run_last"] == {"kept": False, "chances": 1, "told": True}


def test_only_tests_c_and_d_copiers_drop_the_benchmark_s_own_words():
    """Dec 14 2026: in the test D sample the copier kept the benchmark's constraint ("Do not reference, look up, or copy existing
    solutions, ...") as a user rule in three of four stores. Tests C and D's copiers now drop it; November's, E's and B's are unchanged."""
    for inputs, arms in (("versions", ("mdreader", "mdreplace", "gitversions")), ("scale", ("mdreader", "gitall", "gitscoped", "mdfolders"))):
        for arm in arms:
            hooks = s.capture_settings(arm, inputs)["hooks"]
            assert hooks["Stop"][0]["hooks"][0]["command"].endswith(" --drop-task-text"), arm
            assert all("--drop-task-text" not in h["command"] for event, entries in hooks.items() if event != "Stop"
                       for entry in entries for h in entry["hooks"])
        assert "--drop-task-text" not in json.dumps(s.capture_settings("auto", inputs))
    for arm in ("auto", "mdlog", "mdreader", "gitlive", "gitstore", "mdask"):
        assert "--drop-task-text" not in json.dumps(s.capture_settings(arm))
    assert "--drop-task-text" not in json.dumps(s.md_reader_settings()) + json.dumps(s.git_memory_live_settings())
