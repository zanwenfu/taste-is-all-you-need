"""Branches of a recorded run, through the real worker: entrypoint, Azure wire, terminal RPC, mini-swe-agent unchanged.

A base run is recorded as a trial records it; its replay script is exported
from the worker's journal and the terminal ledger; then a fresh worker, in a
store of its own, branches it at step k. The model is the SDK wire's fake.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from taste.agents.trajectory_reader import steps_from_trajectory
from taste.benchmarks.goal_trajectory import _hosted_calls
from taste.benchmarks.replay_export import encode_script, export_script
from taste.benchmarks.replay_export import main as export_main
from taste.benchmarks.worker_trajectory import hosted_trajectory
from taste.brains import branch_replay
from taste.brains.azure_worker_entrypoint import execute_worker, run_directory
from taste.brains.azure_worker_policy import AzureWorkerPolicy
from taste.brains.branch_replay import OUTPUT_FLOOR, REJECT_EXIT, BranchPolicy
from taste.brains.contract import CONTRACT_PATH, Contract
from taste.brains.records import ArtifactRef, ArtifactSpec, Assignment, contract_digest
from taste.brains.responses_session import ResponsesSession
from taste.brains.terminal_broker import TerminalResult
from taste.brains.worker_admission import EntrypointConfig, WorkerExitCode
from taste.brains.worker_protocol import ASSIGNMENT_PATH, assignment_run_id
from taste.memstore import Store
from taste.providers.azure_openai import AZURE_MONITOR_MODEL, AZURE_WORKER_MODEL
from taste.recovery_study import host_order
from tests.test_azure_openai import sdk_transport as _sdk_transport
from tests.test_azure_terminal_worker import terminal
from tests.test_azure_worker_policy import assignment as policy_assignment
from tests.test_azure_worker_policy import environment
from tests.test_azure_worker_runtime import install, report
from tests.test_azure_worker_runtime import worker as _worker
from tests.test_hosted_worker import SENTINEL, bash, hosted, scripted
from tests.test_openai_responses import message
from tests.test_worker_admission import install_assignment
from tests.test_worker_admission import launch as _launch

sdk_transport = _sdk_transport
launch = _launch
worker = _worker

REPLIES = {1: [message("Let me run the tests."), bash("make test", "c1")],
           2: [bash("sed -i 's/x/y/' parser.py && make test", "c2")],
           3: [bash(f"echo {SENTINEL}", "c3")]}
OUTPUTS = {"sed -i": TerminalResult(0, b"4 passed\n", b""),
           "make test": TerminalResult(1, b"FAILED test_parse\n", b""),
           SENTINEL: TerminalResult(0, f"{SENTINEL}\n".encode(), b"")}
REJECTION = "Submission rejected by a reviewer: tabs are still dropped (tests/test_tabs.py fails)."


def open_worker(directory):
    """Another worker in a store of its own, as the launch and worker fixtures make one."""
    store = Store.open(directory / "repo", "admission")
    producer = store.branch("producer")
    producer.write("input.txt", "exact input")
    source = producer.checkpoint("input source")
    producer.close()
    branch = store.branch("worker")
    brief = Contract("worker", "produce output", inputs=("input.txt",), outputs=("output.txt",),
                     success_criteria=("the output is correct",), budget_usd=30)
    assignment = Assignment(
        "task", 1, 0, brief, contract_digest(brief), branch.head.id,
        inputs=(ArtifactRef("input", "producer", source.id, "input.txt", source.blob("input.txt")),),
        outputs=(ArtifactSpec("output", "output.txt"),), model=AZURE_WORKER_MODEL,
        resources={"monitor_budget_usd": 30})
    branch.write("input.txt", source.read_bytes("input.txt"))
    branch.write(CONTRACT_PATH, brief.to_json())
    branch.write(ASSIGNMENT_PATH, assignment.to_json())
    prepared = branch.checkpoint("prepared assignment")
    branch.close()
    config = EntrypointConfig(store.root, store.session, "worker", AZURE_WORKER_MODEL, prepared.id,
                              monitor_model=AZURE_MONITOR_MODEL, monitor_budget_usd=30)
    run_id = assignment_run_id(assignment)
    key = hashlib.sha256(run_id.encode()).hexdigest()
    value = SimpleNamespace(store=store, assignment=assignment, config=config, environ={
        "TASTE_WORKER_RUN_ID": run_id, "TASTE_WORKER_LAUNCH_TOKEN": "a" * 32,
        "TASTE_WORKER_READY_PATH": str(store.backend.common_dir / f"taste-supervisor.admission.{key}.ready.json")})
    value.assignment = replace(value.assignment, resources=policy_assignment(monitor_max_calls=20).resources)
    install_assignment(value, value.assignment)
    value.config = replace(value.config, monitor_max_tokens=256, monitor_budget_usd=20)
    value.environ.update(environment())
    return value


@pytest.fixture
def other(tmp_path):
    value = open_worker(tmp_path / "branch")
    yield value
    value.store.close()


def run_agent(worker, sdk_transport, directory, replies, outputs, task=None, **policy):
    sent, calls, _ = install(sdk_transport, worker_reply=lambda number, _: replies[number])
    # One test's wire keeps every request sent in it: this run's come after the ones before.
    start = len(sent)
    seen = {}

    async def scenario():
        assignment = hosted(worker, services="none", **policy)
        if task is not None:
            contract = replace(assignment.contract, task=task)
            worker.assignment = replace(assignment, contract=contract, contract_digest=contract_digest(contract))
            install_assignment(worker, worker.assignment)
        async with terminal(worker, directory) as t:
            scripted(t.env, outputs)
            seen["code"] = await execute_worker(worker.config, store=worker.store, environ=worker.environ)
            seen["commands"] = [call.command for call in t.env.calls]
    asyncio.run(scenario())
    result = report(worker)
    run = run_directory(worker.store, result.run_id) / "worker"
    return SimpleNamespace(code=seen["code"], commands=seen["commands"], calls=calls["worker"], result=result,
                           requests=[json.loads(wire.content) for wire in sent[start:]], journal=run / "calls.sqlite3",
                           ledger=directory / "terminal-ledger" / "terminal.sqlite3",
                           trace=json.loads((run / "trajectory.worker.json").read_text()))


@pytest.fixture
def base(worker, sdk_transport, tmp_path):
    """The run every branch here continues: a failing test, a fix, a submission."""
    run = run_agent(worker, sdk_transport, tmp_path, REPLIES, OUTPUTS)
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 3
    run.script = export_script(run.journal, ledger=run.ledger, trial="base")
    return run


def branch(other, sdk_transport, tmp_path, script, step, *, replies=None, outputs=OUTPUTS, where="branch",
           task=None, **options):
    path = tmp_path / f"script-{where}-{step}.json"
    raw = encode_script(script)
    path.write_bytes(raw)
    fork = BranchPolicy(str(path), hashlib.sha256(raw).hexdigest(), step, **options)
    run = run_agent(other, sdk_transport, tmp_path / where, replies or {}, outputs, task=task,
                    branch=fork.to_dict())
    run.path = path
    return run


def test_the_export_holds_each_step_as_the_agent_had_it(base):
    script = base.script
    assert script["task"].startswith("Make the parser tests pass.") and script["submission_step"] == 3
    assert script["exit"]["exit_status"] == "Submitted" and script["source"]["dropped_steps"] == 0
    first = script["steps"][0]
    assert first["text"] == ["Let me run the tests."] and first["reply"]["cost_usd"] > 0
    assert [item["type"] for item in first["reply"]["output"]] == ["message", "function_call"]
    [run] = first["runs"]
    assert run["command"] == "make test" and run["executed"].endswith("{\nmake test\n} 2>&1")
    assert (run["output"], run["returncode"], run["output_exact"], run["timed_out"]) == (
        "FAILED test_parse\n", 1, True, False)
    # Each request is the conversation before it plus what came since.
    assert [step["messages"]["base"] for step in script["steps"]] == [0, 2, 5]


def test_the_command_line_finds_a_trials_records_from_harbors_trial(base, tmp_path, capsys):
    """A trial's directory as its owner leaves it, reached from Harbor's trial directory."""
    spec = importlib.util.spec_from_file_location(
        "replay_script", Path(__file__).resolve().parents[1] / "scripts" / "replay_script.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    trial = tmp_path / "trials" / "f00d"
    worker = trial / "agent-state/workspace/.git" / ("taste.azure.terminal-trial." + "a" * 64) / "worker"
    worker.mkdir(parents=True)
    shutil.copy(base.journal, worker / "calls.sqlite3")
    (trial / "controller/terminal").mkdir(parents=True)
    shutil.copy(base.ledger, trial / "controller/terminal/terminal.sqlite3")
    harbor = tmp_path / "jobs/job/task__1"
    harbor.mkdir(parents=True)
    (harbor / "result.json").write_text(json.dumps({"agent_result": {"metadata": {"taste": {"trial": "f00d"}}}}))
    out = tmp_path / "script.json"
    assert cli.main([str(harbor), "-o", str(out), "--trials", str(tmp_path / "trials")]) == 0
    written = json.loads(out.read_text())
    assert written["source"]["trial"] == "f00d"
    assert {key: value for key, value in written.items() if key != "source"} == {
        key: value for key, value in base.script.items() if key != "source"}
    summary = json.loads(capsys.readouterr().out)
    assert summary["steps"] == 3 and summary["rebuildable"] and summary["outputs_exact"] == 3
    assert summary["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    # The module's own command line, with the flags a driver's template may spell.
    again = tmp_path / "again.json"
    assert export_main(["--record", str(trial), "--out", str(again)]) == 0
    assert again.read_bytes() == out.read_bytes()
    # A driver's work directory may not exist yet; a script is written whole or not at all.
    nested = tmp_path / "work" / "scripts" / "f00d.json"
    assert export_main(["--record", str(trial), "--out", str(nested)]) == 0
    assert nested.read_bytes() == out.read_bytes() and sorted(p.name for p in nested.parent.iterdir()) == ["f00d.json"]
    with pytest.raises(ValueError, match="worker runs"):
        cli.main([str(trial), "-o", str(out), "--run", "another-run"])


def test_a_branch_rebuilds_k_steps_replays_them_and_its_first_live_request_is_the_recorded_one(
        base, other, sdk_transport, tmp_path):
    run = branch(other, sdk_transport, tmp_path, base.script, 2, replies={1: REPLIES[3]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 1
    # The recorded commands 1..2, exactly as the container ran them, then the live one.
    executed = [item["runs"][0]["executed"] for item in base.script["steps"]]
    assert run.commands == executed
    # The agent's context at step 3 is the recorded run's, to the byte.
    assert run.requests[0]["input"] == base.requests[2]["input"]
    account = run.trace["extra"]["branch"]
    assert account["faithful"] and account["went_live"] and account["context"] == "matched"
    assert account["replayed_steps"] == 2 and account["rebuild"]["commands"] == 2
    assert account["rebuild"]["divergent"] == 0
    replayed = [step for step in run.trace["steps"] if step["extra"].get("replayed")]
    assert len(replayed) == 2 and all("metrics" not in step and step["llm_call_count"] == 0 for step in replayed)
    assert replayed[0]["observation"]["results"][0]["content"] == "FAILED test_parse\n"
    assert run.trace["extra"]["exit"] == {"exit_status": "Submitted", "stopped_by": ""}
    # Replayed steps were not bought: the run's accounting has the one live call.
    assert run.result.metadata["worker_accounting"]["completed_calls"] == 1
    assert run.result.metadata["branch"]["replayed_steps"] == 2


def test_a_settled_branch_record_matches_its_receipts(base, other, sdk_transport, tmp_path):
    run = branch(other, sdk_transport, tmp_path, base.script, 2, replies={1: REPLIES[3]})
    policy = AzureWorkerPolicy.from_assignment(other.assignment)
    session = ResponsesSession.open(run.journal.parent, policy.worker, policy.azure_config(other.environ))
    try:
        rows, evidence = session.conversation_audit(), session.call_evidence()
    finally:
        session.close()
    projected, gaps = hosted_trajectory(rows, run_id=run.result.run_id), []
    _hosted_calls(projected, rows, evidence, gaps, run.result.run_id)
    assert gaps == [] and not projected["extra"]["incomplete_worker_trace"]


def test_reject_at_the_submission_keeps_the_agent_working_in_place(base, other, sdk_transport, tmp_path):
    run = branch(other, sdk_transport, tmp_path, base.script, 3, override="reject", note=REJECTION,
                 replies={1: [bash("make test", "c4")], 2: [bash(f"echo {SENTINEL}", "c5")]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 2
    # Its first live request ends with the rejection, as the submission's result, exit 1.
    last = run.requests[0]["input"][-1]
    assert last["type"] == "function_call_output" and REJECTION in last["output"]
    assert f'"returncode": {REJECT_EXIT}' in last["output"]
    # The three recorded commands rebuilt, then the two live ones.
    assert len(run.commands) == 5 and run.trace["extra"]["branch"]["override"] == "reject"
    # Its own record, exported, is the run the agent had: the rejection at step 3, then two live steps.
    again = export_script(run.journal, ledger=run.ledger, parent=run.path, trial="branch")
    assert len(again["steps"]) == 5 and again["submission_step"] == 5
    assert [step["replayed"] for step in again["steps"]] == [True, True, True, False, False]
    assert again["steps"][2]["runs"][0]["output"] == REJECTION
    assert again["steps"][2]["runs"][0]["returncode"] == REJECT_EXIT
    assert again["source"]["parent"]["step"] == 3 and again["source"]["parent"]["override"] == "reject"


def test_a_second_round_branches_the_first_rounds_record(base, other, sdk_transport, tmp_path):
    """Continue with feedback, twice: round 2 rebuilds round 1's run, rejected submission included."""
    first = branch(other, sdk_transport, tmp_path, base.script, 3, override="reject", note=REJECTION,
                   replies={1: [bash("make test", "c4")], 2: [bash(f"echo {SENTINEL}", "c5")]})
    record = export_script(first.journal, ledger=first.ledger, parent=first.path, trial="round-1")
    third = open_worker(tmp_path / "round2")
    try:
        again = "Submission rejected by a reviewer: tests/test_tabs.py still fails."
        second = branch(third, sdk_transport, tmp_path, record, 5, override="reject", note=again, where="round2",
                        replies={1: [bash(f"echo {SENTINEL}", "c6")]})
    finally:
        third.store.close()
    assert second.code == WorkerExitCode.COMPLETED and second.calls == 1
    account = second.trace["extra"]["branch"]
    # The first submission, rejected in round 1, printed the sentinel when it ran again: no divergence.
    assert account["faithful"] and account["rebuild"]["commands"] == 5 and account["rebuild"]["divergent"] == 0
    assert record["steps"][2]["runs"][0]["printed"]["returncode"] == 0
    context = json.dumps(second.requests[0]["input"])
    assert "tabs are still dropped" in context and "test_tabs.py still fails" in context


def rewind_tool(name, arguments, call_id):
    return {"type": "function_call", "id": "fc_" + call_id, "call_id": call_id, "name": name,
            "arguments": json.dumps(arguments), "status": "completed"}


def test_the_rewind_arm_lists_its_calls_commits_and_a_later_round_re_decides_the_chosen_one(
        base, other, sdk_transport, tmp_path):
    """AgentRewind: round one carries on after the rejection with the two tools on every call; its commit ends
    the run; round two goes back to the chosen call, with the notebook after the messages it restores."""
    from taste.agents import agentrewind

    note = ("failed_check: tests/test_tabs.py. root_cause: parser.py was edited before it was read. "
            "corrected_strategy: read parser.py first.")
    first = branch(other, sdk_transport, tmp_path, base.script, 3, override="reject", note=REJECTION,
                   rewind={"notes": [], "restart_usd": 0.0},
                   replies={1: [rewind_tool("backtrack_candidates", {"reason": "rejected"}, "t1")],
                            2: [rewind_tool("backtrack_commit", {"record_uid": "llm-2", "memory_summary": note}, "t2")]})
    assert first.calls == 2 and first.trace["extra"]["exit"]["stopped_by"] == "backtrack_commit"
    for request in first.requests:
        assert [tool["name"] for tool in request["tools"]] == ["bash", "backtrack_candidates", "backtrack_commit"]
        assert request["input"][0]["content"].endswith(agentrewind.GUIDANCE)
    # The listing: the timeline's calls so far, the three replayed and the one that asked for it.
    answered = json.loads(first.requests[1]["input"][-1]["output"])
    assert [item["record_uid"] for item in json.loads(answered["output"])] == ["llm-1", "llm-2", "llm-3", "llm-4"]
    # Nothing of the two tools ran in the container: only the three rebuilt commands did.
    assert len(first.commands) == 3
    record = export_script(first.journal, ledger=first.ledger, parent=first.path, trial="round-1")
    assert [run["command"] for run in record["steps"][4]["runs"]] == [
        agentrewind.tool_command("backtrack_commit", {"record_uid": "llm-2", "memory_summary": note})]
    notes = [{"memory_summary": note, "target_record_uid": "llm-2", "reason": None}]
    third = open_worker(tmp_path / "round2")
    try:
        second = branch(third, sdk_transport, tmp_path, record, 1, override="rewind",
                        note=agentrewind.notebook(notes), rewind={"notes": notes, "restart_usd": 0.0},
                        where="round2", replies={1: [bash("cat parser.py", "c7")], 2: [bash(f"echo {SENTINEL}", "c8")]})
    finally:
        third.store.close()
    assert second.code == WorkerExitCode.COMPLETED and second.calls == 2
    account = second.trace["extra"]["branch"]
    assert account["faithful"] and account["rebuild"]["commands"] == 1
    # Step 2's call made again: step 1's messages, then the notebook.
    assert second.requests[0]["input"][-1] == {"role": "user", "content": agentrewind.notebook(notes)}
    assert "tabs are still dropped" not in json.dumps(second.requests[0]["input"])
    assert len(second.commands) == 3


def test_a_later_round_of_the_rewind_arm_replays_a_listing_and_keeps_the_tools(base, other, sdk_transport, tmp_path):
    """Round one lists the candidates, then repairs in place and submits; round two, after a rejection, replays
    that listing faithfully (its agent has the tools) and has them on every live call."""
    rewind = {"notes": [], "restart_usd": 0.0}
    first = branch(other, sdk_transport, tmp_path, base.script, 3, override="reject", note=REJECTION, rewind=rewind,
                   replies={1: [rewind_tool("backtrack_candidates", {"reason": "rejected"}, "t1")],
                            2: [bash(f"echo {SENTINEL}", "c4")]})
    assert first.code == WorkerExitCode.COMPLETED and first.calls == 2
    record = export_script(first.journal, ledger=first.ledger, parent=first.path, trial="round-1")
    third = open_worker(tmp_path / "round2")
    try:
        second = branch(third, sdk_transport, tmp_path, record, 5, override="reject", note=REJECTION, rewind=rewind,
                        where="round2", replies={1: [bash(f"echo {SENTINEL}", "c5")]})
    finally:
        third.store.close()
    assert second.code == WorkerExitCode.COMPLETED and second.calls == 1
    assert second.trace["extra"]["branch"]["faithful"]
    assert [tool["name"] for tool in second.requests[0]["tools"]] == ["bash", "backtrack_candidates", "backtrack_commit"]


def test_steps_are_the_trajectory_readers_steps(base, other, sdk_transport, tmp_path):
    """Step k is the same step to the map, the reader and a branch: the readers' steps are the script's."""
    run = branch(other, sdk_transport, tmp_path, base.script, 3, override="reject", note=REJECTION,
                 replies={1: [bash("make test", "c4")], 2: [bash(f"echo {SENTINEL}", "c5")]})
    again = export_script(run.journal, ledger=run.ledger, parent=run.path, trial="branch")
    for trace, script in ((base.trace, base.script), (run.trace, again)):
        read = steps_from_trajectory(trace)
        assert [step.number for step in read] == [step["step"] for step in script["steps"]]
        assert [step.command for step in read] == ["\n".join(item["command"] for item in step["runs"])
                                                   for step in script["steps"]]
        assert [step.returncode for step in read] == [step["runs"][-1]["returncode"] for step in script["steps"]]


def test_with_the_replay_off_another_agent_starts_fresh_on_the_last_steps_files(
        base, other, sdk_transport, tmp_path):
    """A checker's trial: the run's final files rebuilt, then its own agent with its own task."""
    task = "Review whether the parser tests pass now. Do not change any file."
    run = branch(other, sdk_transport, tmp_path, base.script, 3, replay=False, task=task,
                 replies={1: [bash("make test", "c1")], 2: [bash(f"echo {SENTINEL}", "c2")]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 2
    # The three recorded commands rebuilt the files; nothing of the run's context was replayed.
    executed = [item["runs"][0]["executed"] for item in base.script["steps"]]
    assert run.commands[:3] == executed and len(run.commands) == 5
    first = run.requests[0]["input"]
    assert len(first) == 2 and first[1]["content"].startswith("Please solve this issue: " + task)
    account = run.trace["extra"]["branch"]
    assert account["replay"] is False and account["replayed_steps"] == 0 and account["faithful"]
    assert account["rebuild"]["commands"] == 3 and account["context"] == "unchecked"


KEPT_TASK = ("Make the parser tests pass.\n\nA previous attempt was rejected by a reviewer: tabs are still dropped.\n\n"
             "The repository still holds that attempt's changes.")


def test_with_the_replay_off_the_recorded_agent_starts_a_new_conversation_on_restored_files(
        base, other, sdk_transport, tmp_path):
    """restart_kept's round one: the rejected run's last files restored, the same agent started fresh on them with its
    own task (the task, then the note); nothing of the rejected run's conversation is replayed and nothing runs first.
    Its round two replays that new conversation, and its record can be restored but never rebuilt."""
    run = branch(other, sdk_transport, tmp_path, base.script, 3, mode="restore", replay=False, task=KEPT_TASK,
                 replies={1: [bash("make test", "c1")], 2: [bash(f"echo {SENTINEL}", "c2")]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 2
    # No command before its first call (the files were restored before the run): the two live commands alone.
    assert len(run.commands) == 2
    first = run.requests[0]["input"]
    assert len(first) == 2 and first[1]["content"].startswith("Please solve this issue: " + KEPT_TASK)
    seen = json.dumps(first)
    for recorded in ("Let me run the tests.", "FAILED test_parse", "sed -i", "c3"):
        assert recorded not in seen, recorded
    account = run.trace["extra"]["branch"]
    assert account["replay"] is False and account["replayed_steps"] == 0 and account["mode"] == "restore"
    # Its record holds only the new conversation, flagged so that it is never rebuilt from the task's own files.
    kept = export_script(run.journal, ledger=run.ledger, parent=run.path, trial="kept-1")
    assert len(kept["steps"]) == 2 and not any(step["replayed"] for step in kept["steps"])
    assert kept["task"] == KEPT_TASK and kept["source"]["restored_start"] is True
    script = branch_replay.ReplayScript.from_dict(kept)
    with pytest.raises(ValueError, match="never rebuilt"):
        branch_replay.check_branch(script, 2, mode="rebuild", override="reject", note=REJECTION)
    branch_replay.check_branch(script, 2, mode="restore", override="reject", note=REJECTION)
    # Round two (its own save restored): the new conversation replayed, rejected at its submission.
    third = open_worker(tmp_path / "kept2")
    try:
        second = branch(third, sdk_transport, tmp_path, kept, 2, mode="restore", override="reject", note=REJECTION,
                        task=KEPT_TASK, where="kept2", replies={1: [bash(f"echo {SENTINEL}", "c3")]})
    finally:
        third.store.close()
    assert second.code == WorkerExitCode.COMPLETED and second.calls == 1
    assert second.trace["extra"]["branch"]["faithful"] and second.trace["extra"]["branch"]["replayed_steps"] == 2
    context = json.dumps(second.requests[0]["input"])
    assert "The repository still holds" in context and REJECTION in context and "Let me run the tests." not in context
    # Round two replayed a run that began on restored files: its own record is flagged the same, never rebuilt.
    again = export_script(second.journal, ledger=second.ledger, parent=second.path, trial="kept-2")
    assert again["source"]["restored_start"] is True and len(again["steps"]) == 3
    with pytest.raises(ValueError, match="never rebuilt"):
        branch_replay.check_branch(branch_replay.ReplayScript.from_dict(again), 3, mode="rebuild")
    # A branch that replays an ordinary record is not flagged.
    fourth = open_worker(tmp_path / "plain")
    try:
        plain = branch(fourth, sdk_transport, tmp_path, base.script, 3, override="reject", note=REJECTION,
                       where="plain", replies={1: [bash(f"echo {SENTINEL}", "c7")]})
    finally:
        fourth.store.close()
    assert "restored_start" not in export_script(plain.journal, ledger=plain.ledger, parent=plain.path, trial="p")["source"]


def test_append_shows_the_note_after_step_ks_output(base, other, sdk_transport, tmp_path):
    note = "Note: an attempt that continued from here was rejected by a reviewer: tabs are dropped."
    run = branch(other, sdk_transport, tmp_path, base.script, 1, override="append", note=note,
                 replies={1: REPLIES[2], 2: REPLIES[3]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 2
    last = run.requests[0]["input"][-1]
    assert "FAILED test_parse" in last["output"] and "tabs are dropped" in last["output"]
    assert run.trace["extra"]["branch"]["context"] == "unchecked"


def test_live_off_grades_step_k_with_no_model_call(base, other, sdk_transport, tmp_path):
    run = branch(other, sdk_transport, tmp_path, base.script, 2, live=False)
    assert run.calls == 0 and run.code == WorkerExitCode.INCOMPLETE
    assert len(run.commands) == 2
    assert run.trace["extra"]["exit"]["stopped_by"] == "branch_live_off"
    account = run.trace["extra"]["branch"]
    assert account["faithful"] and not account["went_live"] and account["prefix_complete"]


def test_a_restored_branch_runs_nothing_before_going_live(base, other, sdk_transport, tmp_path):
    run = branch(other, sdk_transport, tmp_path, base.script, 2, mode="restore", replies={1: REPLIES[3]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 1
    assert run.commands == [base.script["steps"][2]["runs"][0]["executed"]]
    assert run.trace["extra"]["branch"]["rebuild"] is None and run.trace["extra"]["branch"]["faithful"]


def test_a_rebuild_that_diverges_is_unfaithful_and_never_goes_live(base, other, sdk_transport, tmp_path):
    changed = {**OUTPUTS, "make test": TerminalResult(0, b"collected 0 items\n", b"")}
    run = branch(other, sdk_transport, tmp_path, base.script, 2, outputs=changed, replies={1: REPLIES[3]})
    assert run.calls == 0 and run.code == WorkerExitCode.INCOMPLETE
    # It stopped rebuilding at the first divergent command.
    assert len(run.commands) == 1
    account = run.trace["extra"]["branch"]
    assert not account["faithful"] and account["unfaithful"]["reason"] == "rebuild"
    [divergence] = account["rebuild"]["divergences"]
    assert (divergence["returncode"], divergence["recorded_returncode"]) == (0, 1)
    assert run.trace["extra"]["exit"]["stopped_by"] == "branch_unfaithful"


def test_a_cut_off_walk_that_lists_other_lines_rebuilds_and_the_record_says_so(worker, other, sdk_transport,
                                                                                tmp_path):
    # Which lines `grep -r ... | head` keeps is the order the host lists directories: another host's three
    # lines are not a difference in the files, and the record keeps the row. Fewer lines are.
    walk = "grep -rn TODO src | head -n 3"
    replies = {1: [message("Find the TODOs."), bash(walk, "c1")], 2: [bash("make test", "c2")],
               3: [bash(f"echo {SENTINEL}", "c3")]}
    outputs = {walk: TerminalResult(0, b"src/a.py:1:TODO a\nsrc/b.py:2:TODO b\nsrc/c.py:3:TODO c\n", b""),
               "make test": OUTPUTS["make test"], SENTINEL: OUTPUTS[SENTINEL]}
    recorded = run_agent(worker, sdk_transport, tmp_path, replies, outputs)
    assert recorded.code == WorkerExitCode.COMPLETED
    script = export_script(recorded.journal, ledger=recorded.ledger, trial="walk")
    assert script["steps"][0]["runs"][0]["command"] == walk
    other_lines = {**outputs, walk: TerminalResult(0, b"src/d.py:4:TODO d\nsrc/e.py:5:TODO e\nsrc/a.py:1:TODO a\n",
                                                   b"")}
    run = branch(other, sdk_transport, tmp_path, script, 2, outputs=other_lines, replies={1: replies[3]})
    assert run.code == WorkerExitCode.COMPLETED and run.calls == 1
    account = run.trace["extra"]["branch"]
    assert account["faithful"] and account["went_live"] and account["rebuild"]["divergences"] == []
    [row] = account["rebuild"]["host_ordered"]
    assert row["step"] == 1 and row["similarity"] < OUTPUT_FLOOR and row["divergent"] is False
    fewer = {**outputs, walk: TerminalResult(0, b"src/d.py:4:TODO d\nsrc/a.py:1:TODO a\n", b"")}
    third = open_worker(tmp_path / "fewer")
    try:
        run = branch(third, sdk_transport, tmp_path, script, 2, outputs=fewer, replies={1: replies[3]},
                     where="fewer")
    finally:
        third.store.close()
    assert run.calls == 0 and run.code == WorkerExitCode.INCOMPLETE
    account = run.trace["extra"]["branch"]
    assert not account["faithful"] and account["unfaithful"]["reason"] == "rebuild"
    assert [row["step"] for row in account["rebuild"]["divergences"]] == [1] and "host_ordered" not in account["rebuild"]


def test_a_trial_the_walk_stopped_before_the_rule_let_it_through_is_found_from_its_own_record(
        worker, other, sdk_transport, tmp_path, monkeypatch):
    # Rebuilt under the rule as it was (no cut-off walk let through), the walk stops the branch. From the trial's
    # replay script, terminal ledger and settled record, host_order finds it was stopped only by the walk; a trial
    # whose walk printed fewer lines was stopped by a difference in the files.
    walk = "grep -rn TODO src | head -n 3"
    replies = {1: [message("Find the TODOs."), bash(walk, "c1")], 2: [bash("make test", "c2")],
               3: [bash(f"echo {SENTINEL}", "c3")]}
    outputs = {walk: TerminalResult(0, b"src/a.py:1:TODO a\nsrc/b.py:2:TODO b\nsrc/c.py:3:TODO c\n", b""),
               "make test": OUTPUTS["make test"], SENTINEL: OUTPUTS[SENTINEL]}
    recorded = run_agent(worker, sdk_transport, tmp_path, replies, outputs)
    script = export_script(recorded.journal, ledger=recorded.ledger, trial="walk")
    monkeypatch.setattr(branch_replay, "_host_ordered_run", lambda run: False)
    trials, summaries = tmp_path / "trials", {}
    lines = {"other": b"src/d.py:4:TODO d\nsrc/e.py:5:TODO e\nsrc/a.py:1:TODO a\n",
             "fewer": b"src/d.py:4:TODO d\nsrc/a.py:1:TODO a\n"}
    for where, printed in lines.items():
        # Each branch needs a worker of its own; ``other`` is the one in the "branch" folder.
        host = other if where == "other" else open_worker(tmp_path / where)
        try:
            run = branch(host, sdk_transport, tmp_path, script, 2, outputs={**outputs, walk: TerminalResult(
                0, printed, b"")}, replies={1: replies[3]}, where="branch" if host is other else where)
        finally:
            if host is not other:
                host.store.close()
        assert run.calls == 0 and not run.trace["extra"]["branch"]["faithful"]
        root = trials / f"tok-{where}"
        (root / "controller" / "terminal").mkdir(parents=True)
        shutil.copy(run.path, root / "branch-script.json")
        shutil.copy(run.ledger, root / "controller" / "terminal" / "terminal.sqlite3")
        (root / "controller" / "trajectory.json").write_text(json.dumps({"subagent_trajectories": [run.trace]}))
        summaries[where] = {"faithful": False, "token": f"tok-{where}"}
    monkeypatch.undo()
    assert host_order.spoiled(summaries["other"], trials) is True
    assert host_order.spoiled(summaries["fewer"], trials) is False
    assert host_order.spoiled({**summaries["other"], "faithful": None}, trials) is False
    (trials / "tok-other" / "controller" / "terminal" / "terminal.sqlite3").unlink()
    assert host_order.spoiled(summaries["other"], trials) is False


def test_another_task_is_unfaithful_before_anything_runs(base, other, sdk_transport, tmp_path):
    script = {**base.script, "task": "Make the lexer tests pass."}
    run = branch(other, sdk_transport, tmp_path, script, 2, replies={1: REPLIES[3]})
    assert run.calls == 0 and run.commands == []
    account = run.trace["extra"]["branch"]
    assert not account["faithful"] and account["unfaithful"]["reason"] == "task"
    assert account["task_matches"] is False


def test_a_script_that_is_not_the_admitted_one_is_refused(base, other, sdk_transport, tmp_path):
    path = tmp_path / "script.json"
    path.write_bytes(encode_script(base.script))
    fork = BranchPolicy(str(path), "0" * 64, 2)
    install(sdk_transport, worker_reply=lambda number, _: REPLIES[number])

    async def scenario():
        hosted(other, services="none", branch=fork.to_dict())
        async with terminal(other, tmp_path / "branch") as t:
            code = await execute_worker(other.config, store=other.store, environ=other.environ)
            return code, len(t.env.calls)
    code, commands = asyncio.run(scenario())
    assert code != WorkerExitCode.COMPLETED and commands == 0
