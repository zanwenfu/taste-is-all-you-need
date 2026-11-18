"""restart_kept: a new agent conversation on the rejected work's own files (the recovery paper's split of keep going's lead).

Keep going (``continue``) differs from start over (``retry_feedback``) in two things at once: the agent keeps its
conversation, and the repository keeps the rejected attempt's changes. ``restart_kept`` keeps the code and drops the
conversation: round one restores the save ``continue`` restores and starts the agent fresh (``branch_replay=off``),
told the task, start over's note and one sentence saying the changes are still there. Its states come only from saves:
a trial that began on restored files has a record whose commands did not make them, so a rebuild from it would run
those commands on the task's own files. These tests hold the arm to that, and to keep going's budget, caps and limit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from taste.agents.checker import parse_submission
from taste.benchmarks import branch_trial
from taste.benchmarks.harbor_settings import TrialSettings, task_instruction
from taste.brains.branch_replay import ReplayScript, check_branch
from taste.recovery_study import jobs, recovery_driver
from taste.recovery_study.jobs import JobSpec
from taste.recovery_study.recovery_driver import KEPT_MISSING, KEPT_SENTENCE, RecoveryDriver, note
from tests.recovery_fakes import FakeHarbor, submission
from tests.test_branch_settings import ALONE, _script
from tests.test_recovery_final_saves import base_saved, saving
from tests.test_recovery_messages import graded_recoveries
from tests.test_recovery_messages import study as messages_study
from tests.test_recovery_runs import FEEDBACK, drive, step

THREE = ["continue", "retry_feedback", "restart_kept"]
TOLD = "A previous attempt was rejected by a reviewer: " + FEEDBACK + "\n\n" + KEPT_SENTENCE
TASK = "Fix the bug."
CAPS = ("agent_timeout_sec", "spend_cap_usd")


def as_the_harness_tells_it(outcome):
    """Outcomes whose records hold the task as the agent was given it: with its suffix after a blank line (as
    harbor_settings.task_instruction writes it), on every round that carries one."""
    def wrapped(spec, task, settings, harbor):
        fields = outcome(spec, task, settings, harbor)
        suffix = settings.get(jobs.SETTING["suffix"])
        if suffix and settings.get("agent") != "checker" and "steps" in fields:
            fields["task_text"] = TASK + "\n\n" + Path(suffix).read_text()
        return fields
    return wrapped


def kept_study(tmp_path, *, saved=lambda spec: True, language=None, verdict=lambda spec: "not_done", **settings):
    """One failed run whose base trial saved its own final files (the rejected state's save); ``language`` tags its task."""
    jobs_dir, trials, given, run_id = messages_study(tmp_path, **{"recoveries": THREE, "save_final": True, **settings})
    if language:
        (tmp_path / "tasks" / "task-a" / "task.toml").write_text(
            f'schema_version = "1.4"\n\n[metadata]\ntags = ["debugging", "swe-bench-multilingual", "{language}"]\n')
    own = base_saved(jobs_dir, run_id)
    harbor = FakeHarbor(trials, as_the_harness_tells_it(saving(graded_recoveries(verdict=verdict), saved=saved)))
    return jobs_dir, given, run_id, own, tmp_path / "rec.json", harbor


def place_script(driver, run_id):
    """The rejected run's replay script, as place_scripts.py puts it: its task is what continue's agent replays."""
    path = Path(driver.script(driver.runs[run_id]["base"]["token"])[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task": TASK, "steps": []}))


def to_first_jobs(tmp_path, **options):
    """The initial check run and read: round one of each arm, by slug."""
    jobs_dir, given, run_id, own, path, harbor = kept_study(tmp_path, **options)
    driver, [check] = step(path, given, jobs_dir)
    place_script(driver, run_id)
    harbor.run([check])
    driver, first = step(path, given, jobs_dir)
    return (jobs_dir, given, run_id, own, path, harbor), driver, {spec.name.split("-")[-2]: spec for spec in first}


def jobs_of(driver, purpose, slug=None):
    return [(name, JobSpec.from_dict(job["spec"])) for name, job in driver.jobs.items()
            if job["purpose"] == purpose and (slug is None or f"-{slug}-" in name)]


def to_the_end(tmp_path, **options):
    (jobs_dir, given, run_id, own, path, harbor), driver, first = to_first_jobs(tmp_path, **options)
    harbor.run(list(first.values()))
    driver, _ = drive(path, given, jobs_dir, harbor)
    return driver, run_id, own


def test_round_one_is_a_new_conversation_on_the_files_continue_restores(tmp_path):
    (*_, own, _path, _harbor), driver, first = to_first_jobs(tmp_path)
    assert sorted(first) == ["ct", "rf", "rk"] and all(spec.attempts == 2 for spec in first.values())
    kept, keep, start = (first[slug].settings() for slug in ("rk", "ct", "rf"))
    # The same save, script and step as keep going's, restored: the files alone (no replay, no override, no note).
    for name in ("branch", "branch_step", "branch_mode", "branch_checkpoint", "branch_live"):
        assert kept[name] == keep[name], name
    assert (kept["branch_mode"], kept["branch_checkpoint"], kept["branch_step"]) == ("restore", own, "6")
    assert kept["branch_replay"] == "off" and "branch_replay" not in keep and "branch_replay" not in start
    assert "branch_override" not in kept and "branch_note" not in kept
    # Told the task, then start over's note and one sentence: keep going's rejection note is not in it.
    assert Path(kept["task_suffix"]).read_text() == TOLD == Path(start["task_suffix"]).read_text() + "\n\n" + KEPT_SENTENCE
    assert note("restart_kept", parse_submission(submission("not_done"))) == TOLD
    # Its own final files saved, and the rejected run's replay script exported first, as keep going's.
    assert kept["final_checkpoint"] == first["rk"].name + "-final" and first["rk"].prepare == first["ct"].prepare
    assert driver.jobs[first["rk"].name]["recovery"] == "restart_kept" and first["rk"].name.endswith("-rk-f1")
    # The harness admits these settings as they are written (the deadline is Harbor's, not a trial setting).
    admitted = TrialSettings.from_options({k: v for k, v in kept.items() if k != "agent_timeout_sec"})
    assert (admitted.branch_replay, admitted.branch_mode, admitted.branch_override) == ("off", "restore", "")


@pytest.mark.parametrize("limit", [0, 240])
def test_its_budget_caps_and_command_limit_are_keep_goings_in_every_round(tmp_path, limit):
    options = {"agent_command_seconds": limit, "agent_command_languages": ["go"]} if limit else {}
    driver, run_id, _ = to_the_end(tmp_path, language="go", **options)
    first = {name.split("-")[-2]: spec.settings() for name, spec in jobs_of(driver, "first")}
    # Per-attempt caps: keep going's, its prefix allowance included; start over's has none (no equal allowance).
    assert all(first["rk"][cap] == first["ct"][cap] for cap in CAPS)
    assert int(first["ct"]["agent_timeout_sec"]) - int(first["rf"]["agent_timeout_sec"]) == 300
    # The same caps function on later rounds: each round of every arm here spends the same, so the same rounds' caps match.
    rounds = {(name.split("-")[-2], name.split("-")[-3]): spec.settings() for name, spec in jobs_of(driver, "round")}
    paired = [(key, rounds[(key[0], "ct")]) for key in rounds if key[1] == "rk" and (key[0], "ct") in rounds]
    assert paired and all(rounds[key][cap] == other[cap] for key, other in paired for cap in CAPS)
    # The command limit: keep going's, on every agent trial of every round (none when the agent keeps its own 30 s).
    agent_jobs = [spec.settings() for name, spec in jobs_of(driver, "first") + jobs_of(driver, "round")]
    assert agent_jobs and all(s.get("agent_command_seconds") == (str(limit) if limit else None) for s in agent_jobs)
    # One budget per run, which every arm's episodes are charged against.
    assert all(episode["end"] in ("budget", "done") for arm in driver.runs[run_id]["arms"].values()
               for episode in arm["episodes"])


def test_later_rounds_go_on_in_the_new_conversation_from_its_own_save(tmp_path):
    driver, run_id, _ = to_the_end(tmp_path)
    later = jobs_of(driver, "round", "rk")
    assert later, "restart_kept had no later round"
    [first] = jobs_of(driver, "first", "rk")
    told = first[1].settings()["task_suffix"]
    for name, spec in later:
        settings = spec.settings()
        # Its own conversation replayed (branch_replay is never inherited), from the last trial's own save, its
        # submission's output replaced by the rejection, as start over's later rounds are.
        assert "branch_replay" not in settings, name
        assert settings["branch_mode"] == "restore" and "-rk-" in settings["branch_checkpoint"] \
            and "-final-" in settings["branch_checkpoint"], name
        assert settings["branch_override"] == "reject"
        assert Path(settings["branch_note"]).read_text() == "Submission rejected by a reviewer: " + FEEDBACK
        assert settings["task_suffix"] == told  # the record's task, given again, comes once
    # Nothing of this arm was ever rebuilt: no saved state replayed for a check, every check restoring a save.
    assert jobs_of(driver, "final_state", "rk") == []
    checks = jobs_of(driver, "check", "rk")
    assert checks and all(spec.settings()["branch_mode"] == "restore" for _, spec in checks)


def task_block(spec):
    text = Path(spec.settings()["task_text"]).read_text()
    return re.search(r"<task>\n(.*?)\n</task>", text, re.S).group(1)


def test_its_reviewer_is_told_the_original_task_only_as_keep_goings_is(tmp_path):
    driver, _, _ = to_the_end(tmp_path)
    first_checks = {slug: next(spec for name, spec in jobs_of(driver, "check", slug) if "-e1r1-" in name)
                    for slug in ("ct", "rf", "rk")}
    assert task_block(first_checks["rk"]) == task_block(first_checks["ct"]) == TASK
    # Start over's reviewer is told the task as start over's agent was (with the earlier rejection); restart_kept's never.
    assert "A previous attempt was rejected" in task_block(first_checks["rf"])
    for _, spec in jobs_of(driver, "check", "rk"):
        text = Path(spec.settings()["task_text"]).read_text()
        assert "A previous attempt was rejected" not in text and KEPT_SENTENCE not in text and FEEDBACK not in text


def test_a_review_whose_record_does_not_hold_the_task_and_note_it_was_given_is_not_made(tmp_path):
    """The reviewer's task is read from the rejected run's script and checked against what the agent was given."""
    (jobs_dir, given, run_id, _own, path, harbor), driver, first = to_first_jobs(tmp_path)
    Path(driver.script(driver.runs[run_id]["base"]["token"])[0]).write_text(json.dumps({"task": "Another task."}))
    harbor.run(list(first.values()))
    driver, _ = drive(path, given, jobs_dir, harbor)
    episodes = driver.runs[run_id]["arms"]["restart_kept"]["episodes"]
    assert [episode["end"] for episode in episodes] == ["check_failed", "check_failed"]
    assert jobs_of(driver, "check", "rk") == []


# The guard: only ever its saved rejected state -------------------------------------------------------------------------

def test_with_no_whole_save_of_the_rejected_state_round_one_never_runs_and_the_episodes_end_named(tmp_path):
    jobs_dir, given, run_id, _own, path, harbor = kept_study(tmp_path)
    driver, [check] = step(path, given, jobs_dir)
    place_script(driver, run_id)
    harbor.run([check])
    # Broken on purpose: the rejected state's save is partial (over the size cap), so it cannot be restored.
    driver = RecoveryDriver.open(path, given)
    driver.runs[run_id]["check"]["own"] = ["", ["src/app.py"]]
    driver.save()
    driver, first = step(path, given, jobs_dir)
    named = {spec.name.split("-")[-2]: spec for spec in first}
    assert sorted(named) == ["ct", "rf"], sorted(named)
    episodes = driver.runs[run_id]["arms"]["restart_kept"]["episodes"]
    assert [(e["end"], e["why"], e["rounds"]) for e in episodes] == [("kept_state_missing", KEPT_MISSING, [])] * 2
    # Keep going rebuilds that state from its record (its own design); restart_kept has no job at all.
    assert named["ct"].settings()["branch_mode"] == "rebuild"
    harbor.run(first)
    driver, _ = drive(path, given, jobs_dir, harbor)
    assert not [name for name in driver.jobs if "-rk-" in name]
    assert not any(JobSpec.from_dict(job["spec"]).settings().get("branch_replay") == "off"
                   and JobSpec.from_dict(job["spec"]).settings().get("branch_mode") == "rebuild"
                   for job in driver.jobs.values())


def test_round_one_with_no_save_refuses_rather_than_rebuild(tmp_path):
    """The last lock: asked for round one with no save, the driver stops instead of writing a rebuild."""
    jobs_dir, given, run_id, _own, path, harbor = kept_study(tmp_path)
    driver, [check] = step(path, given, jobs_dir)
    harbor.run([check])
    driver, _ = step(path, given, jobs_dir)
    run = driver.runs[run_id]
    run["check"]["own"] = None
    run["check"]["checkpoints"] = []
    arm = run["arms"]["restart_kept"]
    with pytest.raises(RuntimeError, match="never rebuilt"):
        driver._emit_first(run_id, run, "restart_kept", arm, "rec-x-rk-f9", 1)


def test_a_later_trial_whose_own_save_failed_is_never_rebuilt_for_its_check(tmp_path):
    driver, run_id, _ = to_the_end(tmp_path, saved=lambda spec: "-rk-" not in spec.name)
    episodes = driver.runs[run_id]["arms"]["restart_kept"]["episodes"]
    assert [episode["end"] for episode in episodes] == ["check_failed", "check_failed"]
    # No replay of its record to make a state, no checker on a rebuilt one, no later round.
    assert jobs_of(driver, "final_state", "rk") == [] and jobs_of(driver, "check", "rk") == []
    assert jobs_of(driver, "round", "rk") == []
    # Keep going, whose saves held, went on as before.
    assert jobs_of(driver, "round", "ct")


def test_a_later_round_with_no_save_to_go_on_from_ends_its_episode_and_the_last_lock_refuses(tmp_path):
    (jobs_dir, given, run_id, _own, path, harbor), driver, first = to_first_jobs(tmp_path)
    harbor.run(list(first.values()))
    for _ in range(4):  # until restart_kept's first checks have their verdicts and its round two is asked for
        driver, specs = step(path, given, jobs_dir)
        harbor.run(specs)
        if jobs_of(driver, "round", "rk"):
            break
    driver = RecoveryDriver.open(path, given)
    [episode, *_] = driver.runs[run_id]["arms"]["restart_kept"]["episodes"]
    assert len(episode["rounds"]) == 2 and episode["rounds"][-1]["agent_jobs"]
    # Broken on purpose: the round one trial's check lost its save, and its round two job had found nothing to run.
    episode["rounds"][0]["check"]["own"] = None
    driver.jobs[episode["rounds"][-1]["agent_jobs"][0]].update(complete=True, results=[], crashed=True)
    run, arm = driver.runs[run_id], driver.runs[run_id]["arms"]["restart_kept"]
    with pytest.raises(RuntimeError, match="only from a saved state"):
        driver._emit_round(run_id, run, "restart_kept", arm, 0, episode)
    driver.save()
    driver, emitted = step(path, given, jobs_dir)
    assert episode_end(driver, run_id, 0) == ("check_failed", KEPT_MISSING)
    assert not [spec for spec in emitted if "-rk-e1" in spec.name]


def episode_end(driver, run_id, index):
    episode = driver.runs[run_id]["arms"]["restart_kept"]["episodes"][index]
    return episode["end"], episode.get("why")


@pytest.mark.parametrize("change, match", [({"save_final": False}, "save_final"), ({"mode": "rebuild"}, "mode restore"),
                                           ({"prior_checkpoints": "rebuild"}, "prior_checkpoints restore")])
def test_the_arm_is_refused_where_a_state_could_be_rebuilt(tmp_path, change, match):
    jobs_dir, given, *_ = kept_study(tmp_path, **change)
    with pytest.raises(ValueError, match=match):
        RecoveryDriver.open(tmp_path / "rec.json", given)


def test_its_name_and_slug(tmp_path):
    assert recovery_driver._slug("restart_kept") == "rk"
    assert list(recovery_driver.SLUG.values()).count("rk") == 1
    assert recovery_driver.MESSAGE["restart_kept"] == "reviewer" and "kept_state_missing" in recovery_driver.ENDS
    driver, _, _ = to_the_end(tmp_path)
    names = [name for name in driver.jobs if "-rk-" in name]
    assert any(name.endswith("-rk-f1") for name in names) and any(re.search(r"-rk-e1r2-a1$", name) for name in names)
    assert any(re.search(r"-rk-e1r1-c1$", name) for name in names)


# The harness's side ----------------------------------------------------------------------------------------------------

def test_the_harness_gives_the_agent_its_own_task_text_and_replays_nothing_of_the_rejected_run(tmp_path):
    """The settings the driver writes, as the trial's owner reads them: the files alone, the task with its note."""
    script = _script(tmp_path)
    (tmp_path / "told.txt").write_text(TOLD)
    settings = TrialSettings.from_options({**ALONE, "branch": str(script), "branch_step": "3", "branch_mode": "restore",
                                           "branch_checkpoint": "rec-x-ct-final-tok", "branch_replay": "off",
                                           "task_suffix": str(tmp_path / "told.txt")})
    inputs = branch_trial.load_inputs(settings)
    # The recorded agent is this trial's agent: only branch_replay=off keeps its conversation from being replayed.
    assert inputs.recorded_agent == settings.agent and inputs.replay is False
    task = "Make the parser tests pass."
    assert branch_trial.branch_instruction(inputs, task_instruction(settings, task)) == task + "\n\n" + TOLD
    assert branch_trial.disclosure(settings, inputs)["replay"] == "off"
    policy = settings.branch_policy("/t/branch-script.json", inputs.sha256, inputs.note, replay=inputs.replay)
    assert policy.replay is False and policy.override == "" and policy.note == ""


def test_a_script_of_a_run_that_began_on_restored_files_is_never_rebuilt(tmp_path):
    raw = json.loads(_script(tmp_path).read_text())
    parent = {"script_sha256": "b" * 64, "step": 3, "override": "", "trial": "base", "run_id": "r"}
    child = {**raw, "source": {**raw["source"], "parent": parent, "restored_start": True}}
    script = ReplayScript.from_dict(child)
    with pytest.raises(ValueError, match="never rebuilt"):
        check_branch(script, 2, mode="rebuild")
    with pytest.raises(ValueError, match="never rebuilt"):
        check_branch(script, 0, mode="rebuild")
    check_branch(script, 2, mode="restore")
    # Any other script, a branch's or a base run's, rebuilds as before.
    check_branch(ReplayScript.from_dict({**raw, "source": {**raw["source"], "parent": parent}}), 2, mode="rebuild")
    check_branch(ReplayScript.from_dict(raw), 2, mode="rebuild")
    # The trial's owner refuses it before anything runs.
    path = tmp_path / "child.json"
    path.write_text(json.dumps(child))
    with pytest.raises(ValueError, match="never rebuilt"):
        branch_trial.load_inputs(TrialSettings.from_options({**ALONE, "branch": str(path), "branch_step": "2"}))


def test_jobs_branch_writes_the_replay_only_when_asked():
    assert "branch_replay" not in jobs.branch("/s", 3)
    assert jobs.branch("/s", 3, mode="restore", checkpoint="c", replay=False)["branch_replay"] == "off"
    assert jobs.branch("/s", 3, replay=True)["branch_replay"] == "on"
    with pytest.raises(ValueError, match="need the replay"):
        jobs.branch("/s", 3, override="reject", note="/n", replay=False)
    with pytest.raises(ValueError, match="True, False or None"):
        jobs.branch("/s", 3, replay="off")
    assert "branch_replay" in jobs.OWN and "branch_replay" not in jobs.inherited({"branch_replay": "off", "x": 1})
