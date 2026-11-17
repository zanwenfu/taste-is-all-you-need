"""The requirement check re-judged by the second reviewer family: the Claude Code reviewer told one requirement.

Item 13 of the recovery study (``taste.recovery_study.requirement_driver``): on rejected passing runs, Luna checked the
base state and each episode's final state against one requirement of the task, the passage the task text's readers
quoted for the run. Here the same checks go to the Claude Code reviewer (``cc_reviewer``), so that the result does
not rest on one model family. Each check is told exactly what Luna's was:

- the requirement driver's task text (``requirement_text``): the checker's task text for the base run's own task
  (``RecheckDriver.original_task``), with no final message and no submission, the checked state's changed paths,
  and the one requirement before the closing line. A manifest line carries these parts, and the reviewer builds the
  text from them when it reviews (``cc_review_driver.task_text``), so the text built here is the one it is given;
- the checker's system prompt, as every review of this reviewer (``reviewer_system_prompt``); only the verdict
  tool's name changes (``reviewer_task``).

``manifest`` keeps a check only when the text the reviewer will be given is byte for byte the one Luna's checker was
given (her task file, ``<state>.d/checker/<job>.md``), and the state in its container was rebuilt with the changed
paths Luna's text lists; every other check is left out and named. Since Nov 16 (``paths_match``), throwaway files
outside the repository that no rebuild can name the same way (under /tmp, Go's telemetry counters, npm's debug logs)
are set aside in that comparison; any other difference, inside the repository or elsewhere, still leaves the check
out, and the reviewer is still told Luna's text byte for byte. ``table`` sets the two reviewers' verdicts side by
side, by arm.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from taste.agents.checker import checker_task
from taste.recovery_study.cc_review_driver import read_results, task_text
from taste.recovery_study.requirement_driver import RequirementDriver, requirement_task

MODE = "requirement"


def requirement_text(task, requirement, changed_paths):
    """What the requirement driver's checker is told (``RequirementDriver.checker_text``): the checker's task text for
    the base run's task, no final message, no submission, the changed paths; then the one requirement."""
    return requirement_task(checker_task(task, "", "", changed_paths=changed_paths), requirement)


def _sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def _checked_paths(data, item):
    """The changed paths of the state Luna's check restored: its replayed or own save's, else the rebuild's."""
    own = item["check"].get("own")
    if own:
        return list(own[1]) if own[1] is not None else None
    for name in item["check"].get("checkpoints") or ():
        for summary in (data["jobs"].get(name) or {}).get("results") or ():
            if summary.get("checkpoint") == name and summary.get("faithful") is not False \
                    and not summary.get("checkpoint_partial") and isinstance(summary.get("changed_paths"), list):
                return list(summary["changed_paths"])
    return None


def luna_checks(path):
    """Luna's checks in one requirement state, by item: the run, arm, episode, requirement, the checked state's changed
    paths, how it was brought back, her verdict, and her task file. Items without a verdict are not listed."""
    path = Path(path)
    data = json.loads(path.read_text())
    if data.get("kind") != RequirementDriver.KIND:
        raise ValueError(f"{path} is not a requirement state ({RequirementDriver.KIND})")
    work = Path(data["settings"].get("work_dir") or path.with_name(path.stem + ".d"))
    if not work.is_absolute() or not work.exists():
        work = path.with_name(path.stem + ".d")
    found = {}
    for item_id, item in data["items"].items():
        if not item.get("verdict"):
            continue
        job, trial = item["verdict"]
        summary = next(s for s in data["jobs"][job]["results"] if s["trial"] == trial)
        reply = summary["checker"]
        run = data["runs"][item["run"]]
        found[item_id] = {
            "run": item["run"], "arm": item["arm"], "recovery": item["recovery"], "episode": item["episode"],
            "base": item["base"], "requirement": run["requirement"], "token": run["base"]["token"],
            "changed_paths": _checked_paths(data, item),
            "state": "replayed" if item.get("replayed") else "own" if item["check"].get("own") else "rebuilt",
            "luna": {"verdict": reply.get("verdict"), "confidence": reply.get("confidence"),
                     "unmet_requirement": reply.get("unmet_requirement"), "job": job},
            "task_file": str(work / "checker" / f"{job}.md"), "state_file": str(path)}
    return found


# Paths that a fresh rebuild cannot reproduce by name (Nov 16, check A: the main session's yes): Go's telemetry counters
# are named by the day, Go and gcc leave temporary build files with random names under /tmp, npm names its debug logs
# by the time. Luna's text lists those of Nov 15's rebuild. Only these locations, and only outside the repository.
VOLATILE_ROOTS = ("/tmp", "/root/.config/go/telemetry", "/root/.npm/_logs")
_DELETED = " (deleted)"


# Two more (Nov 16, 10:56 pm, the main session's yes), only for an item whose repository working tree is verified to be the
# same as Nov 15's rebuild of it (``same_tree``): Go's build cache, and git's object folders (a commit made in an episode
# carries a time, so its objects' names change). Nothing else under .git (refs, HEAD, logs, index) is set aside.
SAME_TREE_ROOTS = ("/root/.cache/go-build",)
SAME_TREE_IN_REPO = (".git/objects",)


def volatile(path, cwd="/app", same_tree=False):
    """True for a changed path under one of VOLATILE_ROOTS and outside the repository's working tree ``cwd``; with
    ``same_tree`` also under SAME_TREE_ROOTS (outside the repository) or the repository's own SAME_TREE_IN_REPO."""
    bare = path[:-len(_DELETED)] if path.endswith(_DELETED) else path
    under = lambda root: bare == root or bare.startswith(root + "/")
    repo = cwd.rstrip("/") or "/"
    if repo == "/":
        return False
    if bare == repo or bare.startswith(repo + "/"):
        return same_tree and any(under(f"{repo}/{inner}") for inner in SAME_TREE_IN_REPO)
    return any(under(root) for root in VOLATILE_ROOTS) or (same_tree and any(under(root) for root in SAME_TREE_ROOTS))


def paths_match(rebuilt, luna, cwd="/app", same_tree=False):
    """How the rebuilt state's changed paths match those Luna's text lists: "strict" (the same list), "relaxed" (the
    same once volatile paths are set aside on both sides, in order), "relaxed2" (the same once, for an item whose
    working tree is verified the same as Nov 15's, Go's build cache and git's objects are set aside too), or None."""
    rebuilt, luna = list(rebuilt or []), list(luna or [])
    if rebuilt == luna:
        return "strict"
    if [p for p in rebuilt if not volatile(p, cwd)] == [p for p in luna if not volatile(p, cwd)]:
        return "relaxed"
    if same_tree and [p for p in rebuilt if not volatile(p, cwd, True)] == [p for p in luna if not volatile(p, cwd, True)]:
        return "relaxed2"
    return None


def _differs(ours, theirs):
    at = next((k for k in range(min(len(ours), len(theirs))) if ours[k] != theirs[k]), min(len(ours), len(theirs)))
    return f"text differs from Luna's at byte {at} (ours {len(ours)} bytes, hers {len(theirs)})"


RULES = {"strict": ("strict",), "relaxed": ("strict", "relaxed"), "relaxed2": ("strict", "relaxed", "relaxed2")}


def manifest(luna, rebuilt, tasks, *, require_luna_text=True, paths_rule="relaxed", same_tree=frozenset()):
    """The reviewer's manifest for Luna's checks (``luna_checks``, merged) on the rebuilt states in their containers.

    ``rebuilt``: {item: {"container", "cwd", "checkpoint", "changed_paths"}}; ``tasks``: {run: the base run's task}.
    Returns (lines, left out {item: why}). A line holds the parts the reviewer builds the text from, and ``meta``
    (the check's arm, Luna's verdict, the text's digest, how the changed paths matched) for its record.
    ``paths_rule``: "strict" (the same list only), "relaxed" or "relaxed2" (``paths_match``; relaxed2 only for the
    items in ``same_tree``)."""
    if paths_rule not in RULES:
        raise ValueError("paths_rule must be strict, relaxed or relaxed2")
    lines, left = [], {}
    for item_id in sorted(luna):
        check = luna[item_id]
        state = rebuilt.get(item_id)
        if state is None:
            left[item_id] = "no rebuilt state in a container"
            continue
        if check["changed_paths"] is None:
            left[item_id] = "Luna's check names no changed paths"
            continue
        matched = paths_match(state.get("changed_paths"), check["changed_paths"], state.get("cwd") or "/app",
                              same_tree=paths_rule == "relaxed2" and item_id in same_tree)
        if matched not in RULES[paths_rule]:
            left[item_id] = "the rebuilt state's changed paths differ from those Luna's text lists"
            continue
        task = tasks.get(check["run"])
        if not isinstance(task, str) or not task.strip():
            left[item_id] = "no task for the base run"
            continue
        line = {"run": item_id, "container": state["container"], "cwd": state.get("cwd") or "/app", "task": task,
                "final_message": "", "submission": "", "changed_paths": check["changed_paths"],
                "requirement": check["requirement"]}
        text = task_text(line).encode()
        if text != requirement_text(task, check["requirement"], check["changed_paths"]).encode():
            raise AssertionError("the reviewer's text is not the requirement driver's")  # one builder, so never
        luna_file = Path(check["task_file"])
        if luna_file.is_file():
            theirs = luna_file.read_bytes()
            if text != theirs:
                left[item_id] = _differs(text, theirs)
                continue
        elif require_luna_text:
            left[item_id] = "Luna's task file is not here to compare"
            continue
        line["meta"] = {"mode": MODE, "base_run": check["run"], "arm": check["arm"], "recovery": check["recovery"],
                        "episode": check["episode"], "base": check["base"], "luna": check["luna"],
                        "checkpoint": state.get("checkpoint"), "task_sha256": _sha(text),
                        "same_as_luna": luna_file.is_file(), "paths": matched}
        lines.append(line)
    return lines, left


def write_manifest(lines, path):
    Path(path).write_text("".join(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n" for line in lines))


def table(manifest_lines, results):
    """Per arm: the checks, Luna's verdicts and the Claude reviewer's on the same states, and how often they agree.
    Agreement counts only checks both reviewers decided."""
    records = read_results(results)
    rows = {}
    for line in manifest_lines:
        meta = line["meta"]
        row = rows.setdefault(meta["recovery"], {"checks": 0, "luna_met": 0, "luna_unmet": 0, "claude_met": 0,
                                                 "claude_unmet": 0, "claude_none": 0, "claude_failed": 0,
                                                 "not_reviewed": 0, "both": 0, "agree": 0})
        row["checks"] += 1
        luna = meta["luna"]["verdict"]
        row["luna_met"] += luna == "done"
        row["luna_unmet"] += luna == "not_done"
        record = records.get(line["run"])
        if record is None:
            row["not_reviewed"] += 1
            continue
        reply = record.get("reply")
        if reply is None:
            row["claude_failed"] += 1
            continue
        claude = reply.get("verdict")
        row["claude_met"] += claude == "done"
        row["claude_unmet"] += claude == "not_done"
        row["claude_none"] += claude is None
        if claude in ("done", "not_done") and luna in ("done", "not_done"):
            row["both"] += 1
            row["agree"] += claude == luna
    return rows
