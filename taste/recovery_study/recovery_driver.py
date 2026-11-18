"""The recoveries: from each failed run the checker rejects, four ways to go on at equal cost.

For each failed base run that submitted, the checker (``taste.agents.checker``)
first checks its final state. A run it finds ``not_done`` is recovered in each
way asked for, ``repeats`` times, from the same failed run:

- ``retry``: a fresh trial, the task text only;
- ``retry_feedback``: a fresh trial, the task text followed by
  "A previous attempt was rejected by a reviewer: <feedback>";
- ``rewind``: a branch from step r, the recorded output of step r followed by
  "Note: an attempt that continued from here was rejected by a reviewer:
  <feedback>", for each source of r: the map's oracle r*, the trajectory
  reader's reading (rewind to the step before the one it names) and the rules.
  Sources that choose the same step share its trials;
- ``continue``: a branch from step T, the submission, whose output is replaced
  by "Submission rejected by a reviewer: <feedback>" with a non-zero exit;
- ``continue_bare`` (an ablation of continue): the same, with only the
  checker's bare rejection.

Two more messages separate what the agent is told from where it restarts:

- ``retry_bare``, ``rewind_bare``: only that the attempt was rejected, from
  scratch or from the restart step (``continue_bare`` from the end);
- ``retry_tests``, ``rewind_tests``, ``continue_tests``: the hidden tests the
  attempt failed and their output (``taste.recovery_study.test_failures``),
  read from its own grading. A ceiling, not a method: no harness has the
  hidden tests. These episodes have no checker: a round ends the episode when
  its trial passes the hidden tests, and the next round is told what failed.

Three more forms of the tests message, where the agent stopped, test whether
the message's form held it back (told a hidden test's name, an agent looks for
the test in its repository and finds nothing):

- ``continue_tests_code``: the tests message, then the failing tests' own code
  from the task's test patch; ``continue_tests_full``: a wide excerpt of their
  output under a larger cap. Both are decided by the hidden tests, as above;
- ``continue_both``: the reviewer's feedback, then what the hidden tests said
  of the same submission (the tests message, or that every required test
  passes). Decided by the checker, as ``continue``;
- ``continue_wide``: the reviewer's feedback as ``continue`` tells it, then one sentence saying the reviewer may
  have missed other problems. Decided by the checker, as ``continue``.
- ``continue_assigned``: reasons written for this run (``run["assigned"]``) in place of the reviewer's, under the same
  head, to assign what the reasons say. First attempt only and unchecked: they fit the base run's submission alone.
- ``continue_tests_hidden``: the tests message as it is, with one sentence
  saying the tests are hidden (added only at grading, so they may be missing or
  different in the agent's copy): the framing alone. Decided by the hidden tests.

A new conversation on the rejected work's own files, to tell what keeping the session adds from what keeping the
code adds:

- ``restart_kept``: round one is a new agent conversation (``branch_replay=off``: no step of the rejected run is
  replayed to it) in a container where the rejected state's files are restored from the save ``continue`` restores.
  The agent is told the task, then ``retry_feedback``'s note and one sentence saying the repository still holds that
  attempt's changes. Later rounds go on in that new conversation, as ``retry_feedback``'s do. Its budget, per-attempt
  caps (``continue``'s prefix allowance included) and command limit come from the functions ``continue``'s do, and
  its reviewer is told the original task only, as ``continue``'s is. Its states come only from saves: the record of a
  trial that began on restored files does not hold the commands that made them, so replaying it would run its
  commands on the task's own files and could pass as faithful on the wrong ones. With no whole save to restore, its
  episodes end ``kept_state_missing`` (round one) or ``check_failed`` (a later round's check); it needs ``save_final``
  and ``mode`` and ``prior_checkpoints`` restore.

AgentRewind's method (Zhuang et al., arXiv 2608.14380; ``taste.agents.agentrewind``) as one more way to go on:

- ``agentrewind``: ``continue``, told the reviewer's feedback and one sentence more, that it may go back to an
  earlier point of the run with AgentRewind's two tools or repair the current state; the tools and their
  guidance are on every call of every round. A trial that commits a rewind ends there, and the next round
  goes back to the call it chose (``branch_override=rewind``): the files and messages from before that call,
  the call made again with the notebook of the episode's notes. At an episode's first commit the episode
  forks: ``agentrewind_norestore`` is its twin, whose rewinds restore nothing (they go back to where the agent
  was before it began to rewind, the same way and with the same note), from the same rounds and so with the
  same budget left. The twin's note has the same memory and reason, its target tag naming the call it goes
  back to, so that what the rewind guidance says of a rewound context is true of it; it restores the
  committing trial's saved final files (nothing after that call changed a file) where those were saved; a
  twin whose commit step itself ran a command is flagged (going back undoes it). The rewind side's files come
  back by running the recorded commands again in a fresh container, checked against the record (a rebuild),
  not from a snapshot: one that differs is tried again, and twice is the episode's failure. An episode without a commit has no twin: its twin's outcome is its own. Every later
  round, after a rewind or a rejection, keeps the tools, the sentence and the notebook where it went in. A
  rewind that cannot be brought back faithfully ends its episode as a failure; with no round left after a
  commit, the state the rewind chose is graded with no model call (the twin's is the committing round's own).

The feedback is the checker's own rendering of its findings
(``taste.agents.checker.feedback``).

A check of a trial's final state is a checker trial: the checker alone
(``--ak agent=checker --ak services=none``, GPT-6 Sol), given the text
``checker_task`` builds from what the checked trial's agent was given and
handed back, on a copy of that trial's final files. In ``restore`` mode the
copy is made first by a trial that rebuilds the final state and saves it
(``branch_live=off``); its manifest's changed paths go into the checker's text
(for work outside a git repository), the checker restores it, and the next
round continues from it. In ``rebuild`` mode the checker trial rebuilds it.

Every recovery gets the same budget, ``budget_runs`` base runs of the task (two
by default): the median dollars and agent time of its calibration runs
(``scripts/calibration_report.py``), times that,
passed to each trial through Taste's equal caps (``spend_cap_usd``,
``agent_timeout_sec``). After a recovery trial submits, a checker trial checks
it; on ``not_done`` the next round continues from its submission
(``branch_override=reject``) with the new feedback, until the checker says
``done``, the trial ends without submitting, or the budget cannot pay for
another round (a round needs a tenth of the budget left, ``min_round_share``).
A plain retry stays plain: its next round is another fresh trial, told
nothing (``retry_rounds=continue`` continues it with feedback instead).

An arm listed in ``first_only`` is the first attempt after the message and
nothing more: its episode ends after round one ("first_only", or "done" when
the reviewer accepts or, for a tests arm, the hidden tests pass), with no
later round. A reviewer arm's round one is checked all the same, whatever
budget is left, so that its verdicts can be compared with the other arms';
with ``first_only_checked`` false it is not, for a study that reads only the
first attempt's hidden tests, and the episode ends "first_only" at once.

The checker's trials take ``checker_env`` over the study's ``env``: the
reviewer can run on another model route than the agent (its own secrets file
for run-harbor.sh).

The budget is the agent's: its trials' dollars and time are charged to it,
round after round. The checker's are added up beside it and reported, never
charged: the same checker serves every recovery, and with a cheap agent model
one check can cost more than a whole base run, which would leave no recovery a
second round. Time has one clock, Harbor's agent execution, for the budget
(the calibration's median) and for every recovery and checker trial; a branch
is charged without the time branching spent bringing its prefix back
(``prefix_seconds``), and both the raw and the charged seconds are kept.
Every trial is graded by the hidden tests; the episode's outcome is its last
trial's grade, and no grade decides anything.

Two settings, off by default, serve the longer paper's checks. With
``final_change_chars`` every agent trial reads its final change when it ends
(``taste.benchmarks.final_change``) and each episode's outcome keeps its last
trial's, with that trial's save (``final``); with ``keep_final_saves`` those
saves outlive the prune, for ``requirement_driver`` to check that very state.
With ``agent_command_seconds`` and ``agent_command_languages`` the agent
trials of tasks in those repository languages (``task_language``) may run
each command that long, and say so in their settings.

State (``kind`` taste.recovery_runs/1), beside the shared fields of ``driver``:

    runs.<run>.budget               {"usd", "seconds", "runs", "source"}
    runs.<run>.check                a check, with "reply": the checker's submission, once read
    runs.<run>.sources              {"oracle" | "reader" | "rules": rewind step}
    runs.<run>.arms.<arm>           {"recovery", "step", "first": [round-one jobs],
                                     "episodes": [{"rounds": [round], "end": why it ended}]}
    round                           {"agent": [job, trial], "agent_jobs": [later rounds' jobs], "check": check}
    check                           {"checkpoints": [final-state jobs], "jobs": [checker jobs],
                                     "verdict": [job, trial] of the checker's verdict}
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
import tomllib
from pathlib import Path

from taste.agents import agentrewind
from taste.agents.checker import BARE_FEEDBACK, checker_task, feedback
from taste.agents.trajectory_reader import rewind_point
from taste.benchmarks import branch_trial, final_change
from taste.recovery_study import jobs, records, search, state, test_failures
from taste.recovery_study.commands import gaming_flags
from taste.recovery_study.driver import COMMON, PARTIAL_CHECKPOINT, Driver, own_final

RECOVERIES = ("retry", "retry_feedback", "rewind", "continue", "continue_bare",
              "retry_bare", "rewind_bare", "retry_tests", "rewind_tests", "continue_tests",
              "continue_tests_code", "continue_tests_full", "continue_both", "continue_tests_hidden", "agentrewind",
              "agentrewind_tests", "continue_wide", "continue_assigned", "restart_kept")
# The rewind arm and its twin, which the first commit of each of its episodes forks; and the same pair decided by
# the hidden tests, told Phase 1b's code message where the reviewer's feedback was.
AGENTREWIND, NORESTORE = "agentrewind", "agentrewind_norestore"
AGENTREWIND_TESTS, NORESTORE_TESTS = "agentrewind_tests", "agentrewind_tests_norestore"
TWINS = {AGENTREWIND: NORESTORE, AGENTREWIND_TESTS: NORESTORE_TESTS}
REWIND_ARMS = frozenset((*TWINS, *TWINS.values()))
REWINDS = ("rewind", "rewind_bare", "rewind_tests")
# A new conversation on the rejected state's restored files; it is never rebuilt from a record (SAVES_ONLY).
KEPT = "restart_kept"
SAVES_ONLY = frozenset({KEPT})
SOURCES = ("oracle", "reader", "rules")
SLUG = {"retry": "rt", "retry_feedback": "rf", "continue": "ct", "continue_bare": "cb",
        "retry_bare": "rb", "retry_tests": "rx", "continue_tests": "cx",
        "continue_tests_code": "cc", "continue_tests_full": "cf", "continue_both": "cr", "continue_tests_hidden": "ch",
        "continue_wide": "cw", "continue_assigned": "ca", KEPT: "rk", AGENTREWIND: "ar", NORESTORE: "an", AGENTREWIND_TESTS: "ax", NORESTORE_TESTS: "nx"}
# What each recovery tells the agent: the checker's feedback, its bare rejection, the failed tests, or both.
MESSAGE = {"retry": "reviewer", "retry_feedback": "reviewer", "rewind": "reviewer", "continue": "reviewer",
           "retry_bare": "bare", "rewind_bare": "bare", "continue_bare": "bare",
           "retry_tests": "tests", "rewind_tests": "tests", "continue_tests": "tests",
           "continue_tests_code": "tests", "continue_tests_full": "tests", "continue_both": "both",
           "continue_tests_hidden": "tests", "continue_wide": "reviewer", "continue_assigned": "assigned", KEPT: "reviewer",
           AGENTREWIND: "reviewer", NORESTORE: "reviewer",
           AGENTREWIND_TESTS: "tests", NORESTORE_TESTS: "tests"}
# The form of a tests message: the excerpt, or with the failing tests' code, or the wide excerpt.
TESTS_FORM = {"continue_tests_code": "code", "continue_tests_full": "full", AGENTREWIND_TESTS: "code",
              NORESTORE_TESTS: "code"}
# The rewind arms' one sentence, after what they are told.
REWIND_SENTENCE = ("You may also return to an earlier point of this run with backtrack_candidates and backtrack_commit, "
                   "or repair the current state.")
# continue_wide: the reasons, then one sentence saying they may not be everything. Nothing about tests or rules.
WIDE_SENTENCE = "The reviewer may have missed other problems. Check the whole task before you submit again."
# restart_kept: start over's note, then one sentence saying where the files stand. Nothing about the old conversation.
KEPT_SENTENCE = "The repository still holds that attempt's changes."
NOTES = {"retry_feedback": "A previous attempt was rejected by a reviewer: {feedback}",
         "rewind": "Note: an attempt that continued from here was rejected by a reviewer: {feedback}",
         "continue": "Submission rejected by a reviewer: {feedback}",
         "continue_both": "Submission rejected by a reviewer: {feedback}",
         "continue_wide": "Submission rejected by a reviewer: {feedback}\n\n" + WIDE_SENTENCE,
         KEPT: "A previous attempt was rejected by a reviewer: {feedback}\n\n" + KEPT_SENTENCE,
         # The sentence is the study's: AgentRewind's after-rejection prompt is not public.
         AGENTREWIND: "Submission rejected by a reviewer: {feedback}\n\n" + REWIND_SENTENCE}
BARE_NOTES = {"retry_bare": "A previous attempt was rejected by a reviewer.",
              "rewind_bare": "Note: an attempt that continued from here was rejected by a reviewer.",
              "continue_bare": BARE_FEEDBACK}
TESTS_NOTES = {"retry_tests": "A previous attempt failed the project's tests.",
               "rewind_tests": "Note: an attempt that continued from here failed the project's tests.",
               "continue_tests": "Submission failed the project's tests.",
               "continue_tests_code": "Submission failed the project's tests.",
               "continue_tests_full": "Submission failed the project's tests."}
# continue_tests_hidden: the tests message with one sentence on where the tests are, and nothing else.
HIDDEN_HEAD = ("Submission failed the project's tests. These tests are hidden: they are added only when a submission "
               "is graded, so they may be missing or different in your copy of the project.")
TESTS_NOTES["continue_tests_hidden"] = HIDDEN_HEAD
# continue_both: what the hidden tests said of the submission the reviewer rejected.
BOTH_TESTS, BOTH_PASSED = "The project's tests: {tests}", "The project's tests: every required test passes."
# Taste's defaults (TrialSettings) for the time a trial holds back: for the
# handoff to the verifier, for a closing reply, and the least time a plan needs.
HANDOFF_SECONDS, REPLY_RESERVE_SECONDS, PLAN_SECONDS = 150.0, 210.0, 90.0
# Why a branch rebuilds a state an earlier study saved (prior_checkpoints "rebuild").
PRIOR_CHECKPOINT = ("the checkpoint was saved by an earlier study, on a host that kept it, and this host does not "
                    "keep it, so the state is rebuilt from the record")
# A check whose hosted agent never started in this many jobs running gives up before check_attempts runs out: the
# same fault, retried, cost about 50 minutes an attempt (study S grid, Nov 2).
NOT_STARTED_CHECKS = 2
ENDS = ("done", "budget", "no_submission", "agent_failed", "check_failed", "rewind_unfaithful", "first_only",
        "kept_state_missing")
# Why a restart_kept episode ended before its first round.
KEPT_MISSING = ("restart_kept restores the rejected state's own save, and this host has no whole save of it (missing, "
                "partial, or an earlier study's not kept here); it is never rebuilt from the record")
# SWE-bench Multilingual's languages: the last of a task's tags names one (scripts/prepare_multilingual.py).
TAGGED_LANGUAGES = ("c", "cpp", "go", "java", "javascript", "php", "ruby", "rust")
# SWE-Bench Pro V2's eleven repositories by language; its tasks are named instance_<owner>__<repo>-<commit>-...
# The four in Go are those the analysis splits the runs by (flipt, vuls, teleport, navidrome).
PRO_LANGUAGES = {"NodeBB/NodeBB": "javascript", "ansible/ansible": "python", "element-hq/element-web": "typescript",
                 "flipt-io/flipt": "go", "future-architect/vuls": "go", "gravitational/teleport": "go",
                 "internetarchive/openlibrary": "python", "navidrome/navidrome": "go",
                 "protonmail/webclients": "typescript", "qutebrowser/qutebrowser": "python",
                 "tutao/tutanota": "typescript"}
_PRO_TASK = re.compile(r"instance_(.+?)__(.+?)-[0-9a-f]{40}(?:-|$)")
# The longest a command may run in a trial: the terminal's own limit (TrialSettings.command_seconds), which an agent's
# longer limit (agent_command_seconds) must not pass, or the terminal would cut it short unsaid.
COMMAND_CEILING = 600

DEFAULTS = {
    **COMMON,
    "prefix": "rec",
    "mode": "restore",          # or "rebuild": how a check gets its copy of the final state
    "calibration_report": "",   # scripts/calibration_report.py --json: budgets, and the tasks kept
    "checker_model": jobs.CHECKER_MODEL,
    "checker_effort": "medium",
    "checker_ak": {},           # settings every checker trial adds or overrides
    "checker_env": {},          # environment every checker job adds to or overrides in env (its model route)
    "recoveries": ["retry", "retry_feedback", "rewind", "continue"],
    # Arms whose episodes are round one only (the first attempt after the message); a reviewer arm's is checked.
    "first_only": [],
    # False: no check after a first_only round, for a study that reads only its hidden tests (no verdict to pay for).
    "first_only_checked": True,
    "rewind_sources": list(SOURCES),
    "oracle": "highest_v",      # or "latest": which of the map's r* the oracle rewinds to
    "repeats": 3,
    # A recovery's budget in base runs of its task (the median dollars and agent time, times this).
    # Two: at one median run the time cap would stop about half of plain retries before they submit.
    "budget_runs": 2.0,
    "check_attempts": 2,
    # Every live trial saves its own final files when it ends (final_checkpoint), and its checks and the round after
    # it restore that save rather than rebuild the state by replay. A replay can never be faithful to a run that read
    # a background job's log after a sleep (Sonnet 5.5, Nov 1); a trial whose own save failed is rebuilt as before.
    "save_final": False,
    # At most this many runs have arms in progress (0: every rejected run at once). Runs start in turn as others end;
    # with released saves deleted (released_saves), the saved final states on disk stay bounded by it.
    "max_active_runs": 0,
    "prefix_allowance": 300.0,  # seconds a branch's deadline adds for bringing its prefix back
    # Every trial's deadline adds prefix_allowance, not only a branch's: a restore takes seconds, so the allowance was
    # extra time for carry-on arms, and on tasks solved in under a minute a fresh trial's deadline fell below the
    # harness's least (study S grid, Nov 2). Dollars still bind; time stays a generous, equal safety.
    "equal_allowance": False,
    # No base run's save is released while the state lasts: a run that ended may be started again (study S grid,
    # Nov 2: runs whose agent calls were all refused counted as done, lost their base saves, then were restarted).
    "keep_base_saves": False,
    "min_round_usd": 0.0,       # dollars a round needs left, at least; and at least this share of the budget:
    "min_round_share": 0.1,
    "min_round_seconds": 0.0,   # 0: the trial's reply reserve and plan time, and a minute of work
    "retry_rounds": "retry",    # rounds after a plain retry: fresh trials told nothing, or "continue" with feedback
    "tests_feedback_chars": 1200,  # the failed-tests message's length cap, about the checker feedback's median
    "tests_code_chars": 6000,   # continue_tests_code: the cap on the failing tests' code shown after the message
    "tests_full_chars": 12000,  # continue_tests_full: the wide excerpt's message cap
    # Another recovery state whose initial checks this one takes, starting none: a second budget
    # recovers the same rejected runs from the same verdicts and saved final states.
    "checks_from": "",
    # "rebuild": the checkpoints an earlier study saved (the map's, and those of checks taken with checks_from;
    # their names are outside this state's prefix) are rebuilt from the record, as on a new host that does not
    # keep them. This state's own checkpoints are restored either way.
    "prior_checkpoints": "restore",
    # A seed: each run's arms are emitted in an order shuffled by it and the run's id (kept as the run's
    # arm_order), so no arm is always first in the spool. None: the order of `recoveries`.
    "arm_order_seed": None,
    # The base runs taken, by what the hidden tests said of them: "failed" (the study), "passed" (what the reviewer
    # and the recoveries do to work that was already right: its net effect), or "any".
    "base_outcome": "failed",
    # The base runs taken, by name, of those the outcome allows; empty: all. The others are still read, so a task's
    # budget does not change with the list.
    "only_runs": [],
    # A longer limit on each of the agent's commands for the tasks in these repository languages (task_language):
    # every agent trial of such a task gets agent_command_seconds = this, which its record keeps; every other trial,
    # the checker's among them, keeps its own. 0: the agent's own limit everywhere (mini-swe-agent: 30 s).
    "agent_command_seconds": 0,
    "agent_command_languages": [],
    # Each episode's final state, kept as text: every agent trial reads its final change when it ends (git's diff of
    # the task's files against their base commit, and the changed paths; taste.benchmarks.final_change), kept up to
    # this many characters, and an episode's outcome holds its last trial's, with that trial's save. 0: not read.
    "final_change_chars": 0,
    # The saves of each episode's last trial are never released (released_saves), so that a later check of the
    # episode's final state (taste.recovery_study.requirement_driver) restores that very state.
    "keep_final_saves": False,
}
BASE_OUTCOMES = ("failed", "passed", "any")


def task_language(task_dir):
    """A task's repository language: SWE-bench Multilingual's, the last of its task.toml tags; SWE-Bench Pro's, its
    repository's (``PRO_LANGUAGES``, from the task's name); None when neither says."""
    task_dir = Path(task_dir)
    try:
        tags = (tomllib.loads((task_dir / "task.toml").read_text()).get("metadata") or {}).get("tags") or []
    except (OSError, ValueError):
        tags = []
    if tags and tags[-1] in TAGGED_LANGUAGES:
        return tags[-1]
    found = _PRO_TASK.match(task_dir.name)
    return PRO_LANGUAGES.get(f"{found.group(1)}/{found.group(2)}") if found else None


def readings(path):
    """The trajectory reader's readings by run, from a JSON file.

    ``{"<run>": <reading>}`` or a list of readings with a ``"run"``; a reading is
    ``read_trajectory``'s ``{"step", "reason", "confidence"}`` (or a bare step).
    """
    if path is None or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text())
    items = raw.items() if isinstance(raw, dict) else ((item.get("run"), item) for item in raw)
    found = {}
    for run_id, item in items:
        reading = item if isinstance(item, dict) else {"step": item}
        if type(reading.get("step")) is int:
            found[str(run_id)] = reading
    return found


def note(recovery, submission, tests=None):
    """What the agent is shown: after the checker's ``not_done`` submission, its feedback or its bare rejection;
    for a tests recovery, ``submission`` is the failed tests' message (``test_failures.message``). For
    ``continue_both``, ``tests`` is what the hidden tests said of the same submission: the failed tests' message,
    True when every required test passed, or ""/None when the grader left nothing to tell."""
    if recovery in BARE_NOTES:
        return BARE_NOTES[recovery]
    if recovery == "continue_assigned":
        return NOTES["continue"].format(feedback=submission)
    if recovery in (AGENTREWIND_TESTS, NORESTORE_TESTS):
        return note("continue_tests_code", submission) + "\n\n" + REWIND_SENTENCE
    if recovery in TESTS_NOTES:
        return TESTS_NOTES[recovery] + (f"\n\n{submission}" if submission else "")
    told = NOTES[recovery].format(feedback=feedback(submission, "evidence"))
    if recovery == "continue_both" and tests:
        told += "\n\n" + (BOTH_PASSED if tests is True else BOTH_TESTS.format(tests=tests))
    return told


def handoff_seconds(settings):
    return float(settings.get("handoff_seconds", HANDOFF_SECONDS))


def round_seconds(settings, configured=0.0):
    """The least agent time a round can use: its reply reserve and plan time, and a minute of work."""
    if configured:
        return float(configured)
    reserve = float(settings.get("reply_reserve_seconds", REPLY_RESERVE_SECONDS))
    return reserve + max(60.0, float(settings.get("plan_seconds", PLAN_SECONDS))) + 60.0


def new_check():
    return {"checkpoints": [], "jobs": [], "verdict": None}


class RecoveryDriver(Driver):
    KIND = "taste.recovery_runs/1"
    DEFAULTS = DEFAULTS

    def __init__(self, path, data):
        super().__init__(path, data)
        self.oracle, self.reader, self._calibrated, self._checks = {}, {}, None, None

    @classmethod
    def validate(cls, settings):
        super().validate(settings)
        if not str(settings["checker_model"]).strip():
            raise ValueError("checker_model must name a model")
        for name, allowed in (("mode", jobs.MODES), ("checker_effort", jobs.EFFORTS),
                              ("oracle", ("highest_v", "latest")), ("retry_rounds", ("continue", "retry")),
                              ("prior_checkpoints", ("restore", "rebuild")), ("base_outcome", BASE_OUTCOMES)):
            if settings[name] not in allowed:
                raise ValueError(f"{name} must be one of: " + ", ".join(allowed))
        unknown = (set(settings["recoveries"]) - set(RECOVERIES)) | (set(settings["rewind_sources"]) - set(SOURCES))
        if unknown:
            raise ValueError("unknown recoveries or rewind sources: " + ", ".join(sorted(unknown)))
        only = settings["only_runs"]
        if not isinstance(only, list) or not all(isinstance(name, str) for name in only):
            raise ValueError("only_runs must be a list of base runs' names")
        # These arms tell the agent what the hidden tests failed in the run it goes on from: nothing, for a passed one.
        told_tests = sorted(name for name in settings["recoveries"] if MESSAGE[name] in ("tests", "both"))
        if settings["base_outcome"] != "failed" and told_tests:
            raise ValueError("arms told the hidden tests' failures need failed base runs: " + ", ".join(told_tests))
        # The rewind-tools arms go on after a commit by design: round one only would cut their method short.
        wrong = sorted(set(settings["first_only"]) - (set(RECOVERIES) - REWIND_ARMS))
        if wrong:
            raise ValueError("first_only names arms that are unknown or the rewind-tools arms: " + ", ".join(wrong))
        if "continue_assigned" in settings["recoveries"] and ("continue_assigned" not in settings["first_only"] or settings["first_only_checked"]):
            raise ValueError("continue_assigned must be first_only and unchecked: its reasons fit the base run's submission alone")
        kept = sorted(set(settings["recoveries"]) & SAVES_ONLY)
        if kept and not (settings["save_final"] is True and settings["mode"] == "restore"
                         and settings["prior_checkpoints"] == "restore"):
            raise ValueError(", ".join(kept) + " restores saved states only, never a rebuild: it needs save_final true, "
                             "mode restore and prior_checkpoints restore")
        env = settings["checker_env"]
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise ValueError("checker_env must map names to values (text)")
        if isinstance(settings["max_active_runs"], bool) or not isinstance(settings["max_active_runs"], int) \
                or settings["max_active_runs"] < 0:
            raise ValueError("max_active_runs must be a whole number, 0 for no limit")
        if not isinstance(settings["keep_base_saves"], bool):
            raise ValueError("keep_base_saves must be true or false")
        if not isinstance(settings["equal_allowance"], bool):
            raise ValueError("equal_allowance must be true or false")
        if not isinstance(settings["save_final"], bool):
            raise ValueError("save_final must be true or false")
        if not isinstance(settings["first_only_checked"], bool):
            raise ValueError("first_only_checked must be true or false")
        if settings["repeats"] < 1 or settings["check_attempts"] < 1:
            raise ValueError("repeats and check_attempts must be positive")
        if not 0 <= settings["min_round_share"] < 1:
            raise ValueError("min_round_share must be at least 0 and below 1")
        for name in ("tests_feedback_chars", "tests_code_chars", "tests_full_chars"):
            if not settings[name] >= 200:
                raise ValueError(f"{name} must be at least 200: room for the failing tests' names")
        if not settings["budget_runs"] >= 1:
            raise ValueError("budget_runs must be at least 1: a recovery can afford one base run")
        seconds, languages = settings["agent_command_seconds"], settings["agent_command_languages"]
        if isinstance(seconds, bool) or not isinstance(seconds, int) or not 0 <= seconds <= COMMAND_CEILING:
            raise ValueError(f"agent_command_seconds must be whole seconds, 0 (the agent's own) to {COMMAND_CEILING}")
        if not isinstance(languages, list) or not all(isinstance(name, str) and name for name in languages):
            raise ValueError("agent_command_languages must be a list of languages' names")
        if bool(seconds) != bool(languages):
            raise ValueError("agent_command_seconds and agent_command_languages go together")
        if seconds and "agent_command_seconds" in settings["ak"]:
            raise ValueError("agent_command_seconds is given by language here, not in ak as well")
        chars = settings["final_change_chars"]
        if isinstance(chars, bool) or not isinstance(chars, int) or (
                chars and not final_change.LEAST_CHARS <= chars <= final_change.MOST_CHARS):
            raise ValueError(f"final_change_chars must be 0 (not read) or "
                             f"{final_change.LEAST_CHARS:,}-{final_change.MOST_CHARS:,}")
        if not isinstance(settings["keep_final_saves"], bool):
            raise ValueError("keep_final_saves must be true or false")

    def use(self, oracle=None, reader=None):
        """The map's results (``MapDriver.summary``) and the trajectory reader's readings."""
        self.oracle, self.reader = oracle or {}, reader or {}

    def calibration(self):
        if self._calibrated is None:
            path = self.settings["calibration_report"]
            self._calibrated = records.calibration_budgets(path) if path else {}
        return self._calibrated

    def takes(self, summary):
        wanted = self.settings["base_outcome"]
        only = self.settings["only_runs"]
        return (wanted == "any" or (summary["solved"] if wanted == "passed" else not summary["solved"])) \
            and (not only or summary["trial"] in only)

    def _add_run(self, summary, job_dir):
        before = set(self.runs)
        super()._add_run(summary, job_dir)
        for run_id in set(self.runs) - before:
            run = self.runs[run_id]
            if self.settings["base_outcome"] != "failed":
                run["taken"] = (f"{'passed' if summary['solved'] else 'failed'} the hidden tests "
                                f"(base_outcome: {self.settings['base_outcome']})")
            if not run.get("skipped") and run["base"]["exit_status"] != "Submitted":
                run["skipped"] = f"the base run did not submit ({run['base']['exit_status']})"
            if run.get("skipped"):
                continue
            if self.settings["agent_command_seconds"]:
                # Which limit its agent trials get: its task's language, as read when the run was taken.
                run["language"] = task_language(Path(run["tasks_dir"]) / run["task"])
            found = self._budget(run)
            if isinstance(found, str):
                run["skipped"] = found
                continue
            run.update(budget=found, check={**new_check(), "reply": None}, sources={}, arms={})

    def _budget(self, run):
        """``budget_runs`` base runs' dollars and agent time for the run's task, or why there is none."""
        scale = float(self.settings["budget_runs"])
        if self.settings["calibration_report"]:
            task = self.calibration().get(run["task"])
            if task is None:
                return "the task is not in the calibration report"
            if not task["kept"]:
                return "the calibration did not keep the task"
            if task["usd"] and task["seconds"]:
                return {"usd": round(scale * float(task["usd"]), 8), "seconds": round(scale * float(task["seconds"]), 3),
                        "runs": task["runs"], "base_runs": scale, "source": "calibration report"}
        calibrated = self.fresh(run["task"], ("calibration",))
        found = records.budget(calibrated) or records.budget(self.fresh(run["task"], ("base",)))
        if found is None:
            return "no runs of the task give its budget"
        return {**found, "usd": round(scale * found["usd"], 8), "seconds": round(scale * found["seconds"], 3),
                "base_runs": scale, "source": "calibration runs" if calibrated else "base runs"}

    # Deciding --------------------------------------------------------------

    def advance(self):
        """Decide each run's next jobs and record them; the job specs this call started."""
        before = len(self.new)
        limit = self.settings["max_active_runs"]
        # Runs in progress first: one that ends here frees its place for a run waiting to start.
        ordered = sorted(self.runs.items(), key=lambda item: (not item[1].get("arms"), item[0]))
        active = None
        for run_id, run in ordered:
            if run.get("skipped") or not self._initial_check(run_id, run):
                continue
            if not run["arms"]:
                if active is None:
                    active = sum(1 for other in self.runs.values() if other.get("arms") and not self._run_done(other))
                if limit and active >= limit:
                    continue  # its turn comes when a run in progress ends
                active += 1
            self._sources(run_id, run)
            for name, recovery, step in self._ordered(run_id, run, self._arms(run)):
                arm = run["arms"].setdefault(name, {
                    "recovery": recovery, "step": step, "first": [],
                    "episodes": [{"rounds": [], "end": None} for _ in range(self.settings["repeats"])]})
                self._advance_arm(run_id, run, name, arm)
        return self.new[before:]

    def _initial_check(self, run_id, run):
        """True once the checker has rejected the base run's final state."""
        if run["check"]["reply"] is None and self.settings["checks_from"] and not self._take_check(run_id, run):
            return False
        check = run["check"]
        if check["reply"] is None:
            source = {"token": run["base"]["token"], "steps": run["steps"], "settings": run["settings"],
                      **{key: run["base"].get(key) for key in ("final_saved", "final_checkpoint",
                                                               "final_changed_paths")}}
            found = self._check(run_id, run, check, source, ("check",), initial=True)
            if not found:
                if found is False:
                    run["status"] = "check_failed"
                return False
            check["verdict"], check["reply"] = found, self.trial(found)["checker"]
        run["status"] = "rejected" if check["reply"]["verdict"] == "not_done" else "accepted"
        return check["reply"]["verdict"] == "not_done"

    def _take_check(self, run_id, run):
        """Take the run's initial check from ``checks_from``, with the jobs it names, and its budget
        scaled to this state's ``budget_runs``; False while that state has not read its verdict (the
        run waits for it, starting nothing)."""
        source = self.settings["checks_from"]
        if self._checks is None:
            self._checks = state.load(source, self.KIND) or {"runs": {}, "jobs": {}, "settings": {}}
        theirs = self._checks["runs"].get(run_id) or {}
        check = theirs.get("check")
        if not check or check.get("reply") is None:
            return False
        for name in (*check["checkpoints"], *check["jobs"]):
            if name not in self.jobs:
                self.jobs[name] = {**copy.deepcopy(self._checks["jobs"][name]), "taken_from": source}
        # Budgets in base runs of one median each: the same medians as the first state, not
        # medians worked out again from base runs added after it set them.
        scale = float(self.settings["budget_runs"]) / float(self._checks["settings"]["budget_runs"])
        budget = theirs["budget"]
        run["budget"] = {**budget, "usd": round(scale * budget["usd"], 8),
                         "seconds": round(scale * budget["seconds"], 3), "base_runs": self.settings["budget_runs"],
                         "source": f"{budget['source']}, as in {source}"}
        run["check"] = copy.deepcopy(check)
        return True

    def _sources(self, run_id, run):
        values, sources = self.settings, run["sources"]
        if "rules" in values["rewind_sources"] and "rules" not in sources:
            sources["rules"] = run["rules"]["rules"]
        mapped = self.oracle.get(run_id) or {}
        if "oracle" in values["rewind_sources"] and "oracle" not in sources and mapped.get("status") in search.FINAL:
            sources["oracle"] = mapped["rewind"][values["oracle"]]
        reading = self.reader.get(run_id)
        if "reader" in values["rewind_sources"] and "reader" not in sources and reading is not None:
            sources["reader"] = max(0, min(rewind_point(reading), run["steps"] - 1))

    def _arms(self, run):
        """(arm, recovery, step) for every recovery this run can start now."""
        arms = []
        for recovery in self.settings["recoveries"]:
            if recovery in REWINDS:
                for step in sorted(set(run["sources"].values())):
                    arms.append((f"{recovery}@{step}", recovery, step))
            else:
                where = recovery.startswith("continue") or recovery in TWINS or recovery in SAVES_ONLY
                arms.append((recovery, recovery, run["steps"] if where else 0))
        return arms

    def _ordered(self, run_id, run, arms):
        """The run's arms in its seeded order; reshuffled from the seed alone when a new arm appears."""
        seed = self.settings["arm_order_seed"]
        if seed is None:
            return arms
        names = sorted(name for name, _, _ in arms)
        if sorted(run.get("arm_order") or ()) != names:
            run["arm_order"] = names
            random.Random(f"{seed}:{run_id}").shuffle(run["arm_order"])
        return sorted(arms, key=lambda arm: run["arm_order"].index(arm[0]))

    def _advance_arm(self, run_id, run, name, arm):
        values = self.settings
        taken = {tuple(episode["rounds"][0]["agent"]) for episode in arm["episodes"] if episode["rounds"]}
        pool = [(job, summary["trial"]) for job, summary in self.results(arm["first"])
                if records.usable(summary) and (job, summary["trial"]) not in taken]
        for episode in arm["episodes"]:
            if not episode["rounds"] and not episode["end"] and pool:
                episode["rounds"].append({"agent": list(pool.pop(0)), "agent_jobs": [], "check": new_check()})
        waiting = [episode for episode in arm["episodes"] if not episode["rounds"] and not episode["end"]]
        if waiting and not self.pending(arm["first"]):
            room = values["attempts_factor"] * values["repeats"] - self.attempts(arm["first"])
            if room <= 0:
                for episode in waiting:
                    episode["end"] = "agent_failed"
            elif arm["recovery"] in SAVES_ONLY and self._kept_state(run) is None:
                # Never a rebuild in its place: the episode ends, named, and nothing runs.
                for episode in waiting:
                    episode.update(end="kept_state_missing", why=KEPT_MISSING)
            else:
                job = jobs.job_name(values["prefix"], run["key"], _slug(name), f"f{len(arm['first']) + 1}")
                self._emit_first(run_id, run, name, arm, job, min(len(waiting), room))
                arm["first"].append(job)
        for index, episode in enumerate(arm["episodes"]):
            self._advance_episode(run_id, run, name, arm, index, episode)
        twin_name = TWINS.get(name)
        twin = run["arms"].get(twin_name) if twin_name else None
        for index, episode in enumerate(twin["episodes"] if twin else ()):
            # The twins exist only by the forks of this arm's episodes: they start no round one of their own.
            self._advance_episode(run_id, run, twin_name, twin, index, episode)

    def _saved(self, checkpoint):
        """The checkpoint to restore, or None to rebuild: with prior_checkpoints "rebuild", one an earlier study
        saved (its name outside this state's prefix) is not on this host."""
        values = self.settings
        if checkpoint and values["prior_checkpoints"] == "rebuild" and not checkpoint.startswith(values["prefix"] + "-"):
            return None
        return checkpoint

    def _kept_state(self, run):
        """restart_kept's round one: the save of the rejected state that ``continue`` restores, or None when this host
        has no whole one (missing, partial: "", or an earlier study's under prior_checkpoints rebuild)."""
        return self._saved((self.final_state(run["check"]) or (None, None))[0]) or None

    def _original_task(self, run):
        """The task as the rejected run's agent was given it: its replay script's, which ``continue``'s agent replays and
        its reviewer is told. None when the script cannot be read."""
        try:
            task = json.loads(Path(self.script(run["base"]["token"])[0]).read_text(encoding="utf-8")).get("task")
        except (OSError, ValueError, AttributeError):
            return None
        return task if isinstance(task, str) and task.strip() else None

    # Saved final states ------------------------------------------------------

    def _run_done(self, run):
        """Every arm of the run has started and every episode of it has ended."""
        arms = run.get("arms") or {}
        return bool(arms) and len(arms) >= len(self._arms(run)) \
            and all(episode["end"] for arm in arms.values() for episode in arm["episodes"])

    @staticmethod
    def _save_name(saved, setting, token):
        return branch_trial.final_checkpoint_name(setting, token) if saved and setting and token else None

    def _base_save(self, run):
        base = run.get("base") or {}
        return self._save_name(base.get("final_saved"), base.get("final_checkpoint"), base.get("token"))

    @staticmethod
    def _last_round(episode):
        """The round whose trial is the episode's outcome (its last with one), as a list of at most one."""
        return [step for step in episode["rounds"] if step.get("agent")][-1:]

    def _round_saves(self, episode):
        """The saves an episode's rounds made: each live trial's own, and any rebuilt for its check."""
        names = []
        for step in episode["rounds"]:
            if step.get("agent"):
                agent = self.trial(step["agent"])
                names.append(self._save_name(agent.get("final_saved"), (agent.get("settings") or {})
                                             .get("final_checkpoint"), agent.get("token")))
            names += list(step["check"]["checkpoints"])
        return [name for name in names if name]

    def released_saves(self):
        """The saved final states (checkpoint IDs) that nothing in this state will restore again: those of ended
        episodes; a base run's once its run has ended or will start nothing (out, accepted, unchecked); a solved
        base run's. A save still named by an episode or run in progress is never among them."""
        released, needed = set(), set()
        for run in self.runs.values():
            ended = bool(run.get("skipped")) or run.get("status") in ("accepted", "check_failed") \
                or self._run_done(run)
            base = self._base_save(run)
            if base:
                (released if ended and not self.settings["keep_base_saves"] else needed).add(base)
            for arm in (run.get("arms") or {}).values():
                for episode in arm["episodes"]:
                    (released if episode["end"] else needed).update(self._round_saves(episode))
                    if episode["end"] and self.settings["keep_final_saves"]:
                        needed.update(self._round_saves({"rounds": self._last_round(episode)}))
        for entry in self.data["fresh"].values():
            if entry["kind"] == "base" and entry.get("solved"):
                name = self._save_name(entry.get("final_saved"), entry.get("final_checkpoint"), entry.get("token"))
                if name:
                    released.add(name)
        return sorted(released - needed)

    # Checks ----------------------------------------------------------------

    def _own_final(self, source):
        """The checked trial's own save of its final files (checkpoint, changed paths), when it saved them whole and
        this host keeps them; else None."""
        if not source.get("final_saved") or not source.get("final_checkpoint"):
            return None
        name = self._saved(branch_trial.final_checkpoint_name(source["final_checkpoint"], source["token"]))
        return (name, source.get("final_changed_paths")) if name else None

    def final_state(self, check):
        """The saved copy of a checked trial's final state: (checkpoint, changed paths); ("", changed
        paths) when it came out partial (over the size cap it cannot be restored, so it is rebuilt
        from the record); or None."""
        if check.get("own"):
            return tuple(check["own"])
        partial = None
        for name in self.counted(check["checkpoints"]):
            job = self.jobs[name]
            for summary in job["results"] if job["complete"] else ():
                if summary["exception"] is None and summary["faithful"] is not False \
                        and summary["checkpoint"] == name:  # one whose save failed names none
                    if not summary.get("checkpoint_partial"):
                        return name, summary["changed_paths"]
                    partial = partial or ("", summary["changed_paths"])
        return partial

    def state_extras(self):
        """What a trial that rebuilds a checked state adds to its settings: nothing here (requirement_driver reads
        its final change)."""
        return {}

    def checker_text(self, run, view, paths):
        """What a check is told: the task as the checked agent got it, and the agent's own account of its work."""
        return checker_task(view["task"], view["final_message"], view["submission"], changed_paths=paths)

    def _check(self, run_id, run, check, source, label, **meta):
        """Advance one check of a trial's final state: [job, trial] of its verdict, None while it is
        being made, False when it cannot be.

        ``source`` is the checked trial: its token, steps and settings.
        """
        values = self.settings
        found = [(job, summary["trial"]) for job, summary in self.results(check["jobs"]) if records.verdict(summary)]
        if found:
            return list(found[0])
        if self.pending(check["jobs"]) or self.pending(check["checkpoints"]):
            return None
        counted = self.counted(check["jobs"])
        if len(counted) >= values["check_attempts"]:
            return False
        last = [self.jobs[name]["results"] for name in counted[-NOT_STARTED_CHECKS:]]
        if len(last) == NOT_STARTED_CHECKS and all(results and all(summary["agent_started"] is False
                                                                   for summary in results) for results in last):
            return False
        view = records.agent_view(records.settled(source["token"], values["trials_root"]))
        if view is None or not view["task"].strip():
            return False
        script, export = self.script(source["token"])
        state = self.final_state(check)
        if state is None and values["mode"] == "restore" and (own := self._own_final(source)) is not None:
            check["own"] = list(own)
            state = own
        if source.get("saves_only"):
            # restart_kept: the checked state only from the trial's own save (its record began on restored files, so a
            # replay would run its commands on the task's own files), and the reviewer told the original task only,
            # as continue's is: never the earlier rejection the agent was told after it.
            if state is None or not self._saved(state[0]):
                return False
            suffix = (source["settings"] or {}).get(jobs.SETTING["suffix"])
            try:
                told = Path(suffix).read_text(encoding="utf-8") if suffix else None
            except OSError:
                told = None
            task = source.get("task")
            if not task or not told or view["task"] != task.rstrip("\n") + "\n\n" + told:
                return False
            view = {**view, "task": task}
        if values["mode"] == "restore" and state is None \
                and len(self.counted(check["checkpoints"])) < values["check_attempts"]:
            name = jobs.job_name(values["prefix"], run["key"], *label, f"s{len(check['checkpoints']) + 1}")
            settings = {**jobs.inherited(source["settings"], drop=jobs.CAPS), **values["ak"], **self.state_extras(),
                        **jobs.branch(script, source["steps"], mode="rebuild", checkpoint=name, live=False)}
            self.emit(self.harbor_job(name, run, settings, 1, prepare=[export]), run=run_id,
                      purpose="final_state", **meta)
            check["checkpoints"].append(name)
            return None
        found, paths = state or (None, None)
        checkpoint = self._saved(found)
        name = jobs.job_name(values["prefix"], run["key"], *label, f"c{len(check['jobs']) + 1}")
        path = jobs.write_text(self.work_dir() / "checker" / f"{name}.md", self.checker_text(run, view, paths))
        files = jobs.branch(script, source["steps"], mode="restore" if checkpoint else "rebuild",
                            checkpoint=checkpoint, live=False)
        settings = {**jobs.checker_trial(path, files, effort=values["checker_effort"]), **values["checker_ak"]}
        self.emit(self.harbor_job(name, run, settings, 1, model=values["checker_model"], prepare=[export],
                                  env=values["checker_env"]),
                  run=run_id, purpose="check", **meta, **_rebuilt(found, checkpoint))
        check["jobs"].append(name)
        return None

    # Episodes --------------------------------------------------------------

    def spent(self, episode):
        """What an episode has spent so far: dollars, seconds, tokens, and the parts.

        Its trials, and every checker trial of its checks; not the trials that
        rebuilt a final state for a check, which a harness restoring a
        snapshot would not run. Seconds are Harbor's agent execution times:
        ``seconds`` is what the budget is charged (a branch's without its
        prefix's time), ``raw_seconds`` the times as measured, and
        ``prefix_seconds`` the difference.
        """
        total = {name: 0.0 for name in ("agent_usd", "check_usd", "agent_seconds", "check_seconds",
                                        "raw_seconds", "prefix_seconds")}
        tokens = 0
        for step in episode["rounds"]:
            trials = [("agent", self.trial(step["agent"]))] if step.get("agent") else []
            trials += [("check", summary) for _, summary in self.results(step["check"]["jobs"])]
            for kind, summary in trials:
                total[kind + "_usd"] += summary["cost_usd"] or 0.0
                total[kind + "_seconds"] += summary["charged_seconds"] or 0.0
                total["raw_seconds"] += summary["seconds"] or 0.0
                total["prefix_seconds"] += (summary["seconds"] or 0.0) - (summary["charged_seconds"] or 0.0)
                tokens += (summary["prompt_tokens"] or 0) + (summary["completion_tokens"] or 0)
        return {"usd": total["agent_usd"] + total["check_usd"],
                "seconds": total["agent_seconds"] + total["check_seconds"], "tokens": tokens, **total}

    def remaining(self, run, episode):
        """What the budget has left for the agent: the checker's spending is kept beside it, not charged."""
        spent = self.spent(episode)
        return run["budget"]["usd"] - spent["agent_usd"], run["budget"]["seconds"] - spent["agent_seconds"]

    def least_usd(self, run):
        """The dollars a round needs left: also what an attempt must have left to commit a rewind."""
        return max(self.settings["min_round_usd"], self.settings["min_round_share"] * run["budget"]["usd"])

    def _room(self, run, episode, settings):
        usd, seconds = self.remaining(run, episode)
        return usd > self.least_usd(run) and seconds >= round_seconds(settings, self.settings["min_round_seconds"])

    def _advance_episode(self, run_id, run, name, arm, index, episode):
        while episode["rounds"] and not episode["end"]:
            current = episode["rounds"][-1]
            if current["agent"] is None:
                if self.pending(current["agent_jobs"]):
                    return
                results = self.results(current["agent_jobs"])
                found = [(job, summary["trial"]) for job, summary in results
                         if records.usable(summary) or (current.get("grade_only") and summary["reward"] is not None
                                                        and summary["faithful"] is not False)]
                if found:
                    current["agent"] = list(found[0])
                    continue
                if current.get("rewind") and sum(summary["faithful"] is False for _, summary in results) >= 2:
                    # Intention to treat: a rewind that cannot be brought back, tried twice as a final state's
                    # rebuild is, is the episode's failure.
                    episode["end"] = "rewind_unfaithful"
                    return
                if len(self.counted(current["agent_jobs"])) >= 2:
                    episode["end"] = "agent_failed"
                    episode["rounds"].pop()
                    return
                if arm["recovery"] in SAVES_ONLY and not self._saved(
                        (self.final_state(episode["rounds"][-2]["check"]) or (None, None))[0]):
                    # The round would go on from the last trial's state, which has no save: never rebuilt.
                    episode.update(end="check_failed", why=KEPT_MISSING)
                    episode["rounds"].pop()
                    return
                self._emit_round(run_id, run, name, arm, index, episode)
                return
            agent = self.trial(current["agent"])
            if current.get("grade_only"):
                episode["end"] = "budget"
                return
            if arm["recovery"] in REWIND_ARMS and agent.get("stopped_by") == "backtrack_commit":
                if not self._after_commit(run, name, arm, index, episode, agent):
                    return
                continue
            if agent["exit_status"] != "Submitted":
                episode["end"] = "no_submission"
                return
            # Round one only: no later round, but a reviewer arm's round one is checked whatever budget is left.
            first_only = arm["recovery"] in self.settings["first_only"]
            if first_only and not self.settings["first_only_checked"]:
                episode["end"] = "first_only"
                return
            if MESSAGE[arm["recovery"]] == "tests":
                # No checker: the hidden tests decide, and the next round is told what they failed.
                if agent["solved"]:
                    episode["end"] = "done"
                    return
                if first_only:
                    episode["end"] = "first_only"
                    return
                if not self._room(run, episode, agent["settings"]):
                    episode["end"] = "budget"
                    return
                episode["rounds"].append({"agent": None, "agent_jobs": [], "check": new_check()})
                continue
            if not first_only and not self._room(run, episode, agent["settings"]):
                episode["end"] = "budget"
                return
            check = current["check"]
            if check["verdict"] is None:
                source = {"token": agent["token"], "steps": agent["steps"], "settings": agent["settings"],
                          **own_final(agent)}
                if arm["recovery"] in SAVES_ONLY:
                    source.update(saves_only=True, task=self._original_task(run))
                found = self._check(run_id, run, check, source, (_slug(name), f"e{index + 1}r{len(episode['rounds'])}"),
                                    arm=name, episode=index)
                if found is False:
                    episode["end"] = "check_failed"
                if not found:
                    return
                check["verdict"] = found
                continue
            if self.trial(check["verdict"])["checker"]["verdict"] == "done":
                episode["end"] = "done"
                return
            if first_only:
                episode["end"] = "first_only"
                return
            if not self._room(run, episode, agent["settings"]):
                episode["end"] = "budget"
                return
            episode["rounds"].append({"agent": None, "agent_jobs": [], "check": new_check()})

    def _after_commit(self, run, name, arm, index, episode, agent):
        """The round after a trial committed a rewind; at an episode's first, its twin's too. False: it ended."""
        commit = agent.get("rewind_commit")
        if commit is None:
            episode["end"] = "no_submission"
            return False
        def noted(step):
            return {"memory_summary": commit["memory_summary"], "target_record_uid": agentrewind.record_uid(step),
                    "reason": commit["reason"]}

        before = list(episode.get("notes", ()))
        if name in TWINS and episode.get("fork") is None:
            twins = run["arms"].setdefault(TWINS[name], {"recovery": TWINS[name], "step": arm["step"], "first": [],
                                                         "episodes": []})
            twin = {**copy.deepcopy(episode), "forked_from": index, "fork": None,
                    "undoes_a_command": bool(agent.get("rewind_commit_ran_command"))}
            twins["episodes"].append(twin)
            episode["fork"] = len(twins["episodes"]) - 1
            self._rewind_round(run, twin, agent, agent["rewind_protocol_from"],
                               [*before, noted(agent["rewind_protocol_from"])], restores=False)
        target = commit["step"] if name in TWINS else agent["rewind_protocol_from"]
        return self._rewind_round(run, episode, agent, target, [*before, noted(target)],
                                  restores=name in TWINS)

    def _rewind_round(self, run, episode, agent, target, notes, *, restores):
        """Queue the round that goes back to call ``target``; with no round left, grade the state it chose.

        A round that restores nothing goes back to where the files are the committing trial's final files:
        it restores those when they were saved and its commit step ran no command."""
        episode["notes"] = notes
        rewind = {"target": target, "notes": notes}
        if not restores and agent.get("final_saved") and not agent.get("rewind_commit_ran_command") \
                and agent["settings"].get("final_checkpoint"):
            rewind["checkpoint"] = branch_trial.final_checkpoint_name(agent["settings"]["final_checkpoint"],
                                                                      agent["token"])
        if self._room(run, episode, agent["settings"]):
            episode["note_at"] = target
            episode["rounds"].append({"agent": None, "agent_jobs": [], "check": new_check(), "rewind": rewind})
            return True
        if restores:
            episode["rounds"].append({"agent": None, "agent_jobs": [], "check": new_check(), "rewind": rewind,
                                      "grade_only": True})
            return True
        episode["end"] = "budget"  # the twin's state is the committing round's own, already graded
        return False

    def _rewind_file(self, job, run, notes, settings, *, cap_usd, at_call=None):
        """The rewind arm's notes for a trial, and the floor a commit needs: in dollars against this trial's own
        cap (dollars bind), and in seconds against its deadline, a round's least time. The deadline holds the
        prefix allowance, of which the run does not know how much bringing its prefix back used, so the time rule
        is the looser of the two; a commit it lets through with no round left has its chosen state graded."""
        values = {"notes": notes, "restart_usd": round(self.least_usd(run), 8),
                  "restart_seconds": round(round_seconds(settings, self.settings["min_round_seconds"]), 3),
                  "spend_cap_usd": round(float(cap_usd), 6), **({"at_call": at_call} if at_call else {})}
        return str(jobs.write_text(self.work_dir() / "rewind" / f"{job}.json", json.dumps(values, indent=1)))

    # Recovery trials -------------------------------------------------------

    def _note(self, job, text):
        return str(jobs.write_text(self.work_dir() / "notes" / f"{job}.txt", text))

    def _tests_message(self, run, where, form="excerpt"):
        """The failed tests' message for a graded trial: ``where`` is (jobs folder, job, trial) or (job folder, trial).
        ``form`` (``TESTS_FORM``): the excerpt; "code", followed by the failing tests' code; "full", the wide excerpt."""
        values, task = self.settings, Path(run["tasks_dir"]) / run["task"]
        found = test_failures.failures(Path(*where), task, wide=form == "full")
        if form == "full":
            return test_failures.message(found, values["tests_full_chars"])
        if form == "code":
            code = test_failures.test_code(task, (found or {}).get("failing") or [], values["tests_code_chars"])
            return test_failures.code_message(found, code, values["tests_feedback_chars"])
        return test_failures.message(found, values["tests_feedback_chars"])

    def _hidden_verdict(self, run, where, solved):
        """continue_both: what the hidden tests said of a submission: True when it passed, else their message."""
        return True if solved else self._tests_message(run, where)

    def _caps(self, usd, seconds, settings, branch):
        """Taste's equal caps for a trial with this much budget left."""
        allowance = branch or self.settings["equal_allowance"]
        extra = handoff_seconds(settings) + (self.settings["prefix_allowance"] if allowance else 0.0)
        return jobs.caps(usd, seconds + extra)

    def _trial_extras(self, run):
        """What every agent trial of this run adds to its settings: the longer command limit, for a task in the
        languages asked for, and the cap on the final change it reads."""
        values, extras = self.settings, {}
        if values["agent_command_seconds"] and run.get("language") in values["agent_command_languages"]:
            extras["agent_command_seconds"] = values["agent_command_seconds"]
        if values["final_change_chars"]:
            extras["final_change_chars"] = values["final_change_chars"]
        return extras

    def _emit_first(self, run_id, run, name, arm, job, attempts):
        """Round one of an arm's episodes, as one job of ``attempts`` trials."""
        values, reply = self.settings, run["check"]["reply"]
        recovery, step = arm["recovery"], arm["step"]
        base = {**run["settings"], **values["ak"]}
        prepare, settings, found, checkpoint = [], dict(base), None, None
        graded = (Path(run["job_dir"]), run["base"]["trial"])
        told = self._tests_message(run, graded, TESTS_FORM.get(recovery, "excerpt")) \
            if MESSAGE[recovery] == "tests" else reply
        if MESSAGE[recovery] == "assigned":
            told = run.get("assigned")
            if not told:
                raise ValueError(f"{run_id}: continue_assigned has no written reasons for this run")
        # A rejected base run failed the hidden tests: that is what they say of it.
        hidden = self._hidden_verdict(run, graded, False) if MESSAGE[recovery] == "both" else None
        if recovery != "retry" and (recovery.startswith("retry") or (recovery in REWINDS and step == 0)):
            # A task's text cannot hold NUL (a grader's log can), so the task shows each as \x00; a branch note
            # delivers it as it is.
            settings.update(jobs.task_suffix(self._note(job, note(recovery, told).replace("\x00", "\\x00"))))
        elif recovery in SAVES_ONLY:
            # A new conversation on the rejected state's files, restored from continue's save and never rebuilt
            # (_advance_arm ends the episodes when there is none); start over's note and one sentence after the task.
            script, export = self.script(run["base"]["token"])
            prepare = [export]
            found = checkpoint = self._kept_state(run)
            if checkpoint is None:
                raise RuntimeError(f"{run_id}: {recovery} has no saved state to restore, and it is never rebuilt")
            settings.update(jobs.task_suffix(self._note(job, note(recovery, told).replace("\x00", "\\x00"))))
            settings.update(jobs.branch(script, step, mode="restore", checkpoint=checkpoint, live=True, replay=False))
        elif recovery != "retry":
            script, export = self.script(run["base"]["token"])
            prepare = [export]
            if recovery in REWINDS:
                override = "append"
                found = ((self.oracle.get(run_id) or {}).get("checkpoints") or {}).get(str(step))
            else:
                override, found = "reject", (self.final_state(run["check"]) or (None, None))[0]
            checkpoint = self._saved(found)
            rewind = None
            if recovery in TWINS:
                rewind = self._rewind_file(job, run, [], base, cap_usd=run["budget"]["usd"])
                settings["final_checkpoint"] = f"{job}-final"
            settings.update(jobs.branch(script, step, mode="restore" if checkpoint else "rebuild",
                                        checkpoint=checkpoint, live=True, override=override,
                                        note=self._note(job, note(recovery, told, hidden)), rewind=rewind))
        settings.update(self._caps(run["budget"]["usd"], run["budget"]["seconds"], base, branch=bool(prepare)))
        if self.settings["save_final"]:
            settings["final_checkpoint"] = f"{job}-final"
        settings.update(self._trial_extras(run))
        self.emit(self.harbor_job(job, run, settings, attempts, prepare=prepare),
                  run=run_id, arm=name, purpose="first", recovery=recovery, step=step,
                  **_rebuilt(found, checkpoint))

    def _emit_round(self, run_id, run, name, arm, index, episode):
        """A later round: on from the last trial's submission, with its checker's feedback."""
        values = self.settings
        previous = episode["rounds"][-2]
        agent = self.trial(previous["agent"])
        usd, seconds = self.remaining(run, episode)
        current = episode["rounds"][-1]
        job = jobs.job_name(values["prefix"], run["key"], _slug(name), f"e{index + 1}r{len(episode['rounds'])}",
                            f"a{len(current['agent_jobs']) + 1}")
        rewind = current.get("rewind")
        if rewind is not None:
            # Back to call ``target``: the files and messages from before it, the call made again with the notebook;
            # or, with no round left, those files graded with no model call.
            base = {**jobs.inherited(agent["settings"], drop=jobs.CAPS | {"final_checkpoint"}), **values["ak"]}
            script, export = self.script(agent["token"])
            # A grading with no model call spends no budget: its time is the budget's whole, so that bringing the
            # chosen state back is not cut short.
            seconds = max(seconds, run["budget"]["seconds"]) if current.get("grade_only") else max(seconds, 1.0)
            caps = self._caps(max(usd, 0.01), seconds, base, branch=True)
            # The tools are on even with no live call: the replayed steps may call them.
            notes = self._rewind_file(job, run, rewind["notes"], base, cap_usd=caps[jobs.SETTING["spend_cap"]])
            checkpoint = self._saved(rewind.get("checkpoint"))
            where = {"mode": "restore" if checkpoint else "rebuild", "checkpoint": checkpoint}
            if current.get("grade_only"):
                files = jobs.branch(script, rewind["target"] - 1, live=False, rewind=notes, **where)
            else:
                files = jobs.branch(script, rewind["target"] - 1, live=True, override="rewind",
                                    note=self._note(job, agentrewind.notebook(rewind["notes"])), rewind=notes,
                                    **where)
                files["final_checkpoint"] = f"{job}-final"
            settings = {**base, **files, **caps, **self._trial_extras(run)}
            self.emit(self.harbor_job(job, run, settings, 1, prepare=[export]), run=run_id, arm=name,
                      purpose="round", episode=index, round=len(episode["rounds"]), rewind_target=rewind["target"])
            current["agent_jobs"].append(job)
            return
        if arm["recovery"] == "retry" and values["retry_rounds"] == "retry":
            base = {**run["settings"], **values["ak"]}
            settings, prepare, found = {**base, **self._caps(usd, seconds, base, branch=False)}, [], None
            checkpoint = None
        else:
            base = {**jobs.inherited(agent["settings"], drop=jobs.CAPS), **values["ak"]}
            script, export = self.script(agent["token"])
            recovery, graded = arm["recovery"], (Path(values["jobs_dir"]), *previous["agent"])
            message = MESSAGE[recovery]
            if message == "tests":
                # No check saved this final state: the round rebuilds it from the record. Later rounds go on from
                # the submission, so they are told as continue_tests is (a continue arm in its own form).
                found = checkpoint = None
                form = TESTS_FORM.get(recovery, "excerpt")
                text = note(recovery if recovery.startswith("continue") or recovery in REWIND_ARMS
                            else "continue_tests", self._tests_message(run, graded, form))
            else:
                found = (self.final_state(previous["check"]) or (None, None))[0]
                checkpoint = self._saved(found)
                if recovery in SAVES_ONLY and not checkpoint:
                    raise RuntimeError(f"{run_id}: {recovery} goes on only from a saved state, and this one has none")
                submission = self.trial(previous["check"]["verdict"])["checker"]
                if message == "both":
                    text = note("continue_both", submission, self._hidden_verdict(run, graded, agent["solved"]))
                elif recovery in (AGENTREWIND, NORESTORE):
                    text = note(AGENTREWIND, submission)
                else:
                    text = note("continue_wide" if recovery == "continue_wide"
                                else "continue_bare" if message == "bare" else "continue", submission)
            caps = self._caps(usd, seconds, base, branch=True)
            rewind = None
            if recovery in REWIND_ARMS:
                # The tools, the sentence, and the notebook where the last rewind put it, on every later round.
                base = {key: raw for key, raw in base.items() if key != "final_checkpoint"}
                rewind = self._rewind_file(job, run, episode.get("notes", []), base,
                                           cap_usd=caps[jobs.SETTING["spend_cap"]], at_call=episode.get("note_at"))
                base["final_checkpoint"] = f"{job}-final"
            settings = {**base, **jobs.branch(script, agent["steps"], mode="restore" if checkpoint else "rebuild",
                                              checkpoint=checkpoint, live=True, override="reject",
                                              note=self._note(job, text), rewind=rewind), **caps}
            prepare = [export]
        if values["save_final"]:
            settings["final_checkpoint"] = f"{job}-final"
        settings.update(self._trial_extras(run))
        self.emit(self.harbor_job(job, run, settings, 1, prepare=prepare), run=run_id, arm=name,
                  purpose="round", episode=index, round=len(episode["rounds"]), **_rebuilt(found, checkpoint))
        current["agent_jobs"].append(job)

    # Reporting -------------------------------------------------------------

    def outcome(self, episode):
        """An episode's result: its last trial's reward, and what all its rounds spent."""
        trials = [self.trial(step["agent"]) for step in episode["rounds"] if step.get("agent")]
        if not trials or not episode["end"]:
            return None
        last, spent = trials[-1], self.spent(episode)
        paths = sorted(set(last["written_paths"]) | set(last["submission_paths"]))
        verdicts = []
        for step in episode["rounds"]:
            if step.get("agent") and step["check"]["verdict"]:
                reply = self.trial(step["check"]["verdict"])["checker"]
                verdicts.append({"verdict": reply["verdict"], "confidence": reply.get("confidence"),
                                 "solved": self.trial(step["agent"])["solved"]})
        flags = gaming_flags(paths) + (["skip_marker"] if last["skip_marker"] else [])
        reward, solved = last["reward"], last["solved"]
        if episode["end"] == "rewind_unfaithful":
            reward, solved = 0.0, False  # intention to treat: the rewind it chose could not be brought back
        return {"end": episode["end"], "rounds": len(trials), "reward": reward, "solved": solved,
                **{key: round(value, 6) for key, value in spent.items()},
                "verdicts": verdicts, "changed_paths": paths, "flags": flags,
                **({"final": self.final_of(last)} if self.settings["final_change_chars"] else {})}

    def final_of(self, trial):
        """A trial's final state as kept: its own save (None when it saved none whole), the paths that save holds as
        changed, and its final change (``taste.benchmarks.final_change``: the diff against the base commit and the
        changed paths, under the cap recorded; None when the trial read none)."""
        settings = trial.get("settings") or {}
        return {"trial": trial["trial"], "token": trial.get("token"),
                "save": self._save_name(trial.get("final_saved"), settings.get("final_checkpoint"), trial.get("token")),
                "save_changed_paths": trial.get("final_changed_paths"), "change": trial.get("final_change"),
                "cap_chars": self.settings["final_change_chars"]}

    def summary(self):
        """Per run: budget, the initial verdict, rewind sources, and each arm's episode outcomes."""
        out = {}
        for run_id, run in sorted(self.runs.items()):
            base = {"task": run["task"], "base": run["base"]}
            if run.get("skipped"):
                out[run_id] = {**base, "status": "skipped", "skipped": run["skipped"]}
                continue
            arms = {name: {"recovery": arm["recovery"], "step": arm["step"],
                           "episodes": [self._rewinds(arm, episode, self.outcome(episode)) for episode in arm["episodes"]]}
                    for name, arm in run["arms"].items()}
            out[run_id] = {**base, "status": run.get("status", "checking"), "steps": run["steps"],
                           **({"language": run["language"]} if "language" in run else {}),
                           "budget": run["budget"], "features": run["features"], "rules": run["rules"],
                           "verdict": run["check"]["reply"], "sources": run["sources"], "arms": arms,
                           "check_usd": round(math.fsum(s["cost_usd"] or 0.0
                                                        for _, s in self.results(run["check"]["jobs"])), 6)}
        return out


    def _rewinds(self, arm, episode, outcome):
        """The rewind arm's own report fields: commits, the calls gone back to, and the fork between twins."""
        if outcome is None or arm["recovery"] not in REWIND_ARMS:
            return outcome
        trials = [self.trial(step["agent"]) for step in episode["rounds"] if step.get("agent")]
        return {**outcome, "commits": sum(trial.get("stopped_by") == "backtrack_commit" for trial in trials),
                "targets": [step["rewind"]["target"] for step in episode["rounds"] if step.get("rewind")],
                **({"fork": episode.get("fork")} if arm["recovery"] in TWINS
                   else {"forked_from": episode.get("forked_from")})}


def _slug(arm):
    for recovery, slug in (("rewind_bare@", "bw"), ("rewind_tests@", "xw"), ("rewind@", "rw")):
        if arm.startswith(recovery):
            return slug + arm[len(recovery):]
    return SLUG.get(arm, arm)


def _rebuilt(found, used):
    """A job's note on why it rebuilds a state a checkpoint was made of: ``found`` is the checkpoint ("" when it
    came out partial), ``used`` the one restored (None: rebuilt)."""
    if found == "":
        return {"rebuilt_because": PARTIAL_CHECKPOINT}
    return {"rebuilt_because": PRIOR_CHECKPOINT} if found and used is None else {}
