"""The requirement check's manifest for the Claude Code reviewer, and its verdicts beside Luna's (no model, no network).

    python3 scripts/cc_requirement_manifest.py build --luna-state i13r1-req.json [--luna-state ...] \\
        --rebuilt cc-req-containers.json --tasks base-tasks.json --out cc-req-manifest.jsonl [--left-out left.json] \\
        [--paths relaxed|strict|relaxed2 [--same-tree same.json]]
    python3 scripts/cc_requirement_manifest.py table --manifest cc-req-manifest.jsonl --results cc-req-results.jsonl

build: Luna's checks from her requirement states (each beside its work folder, ``<state>.d/checker/<job>.md``, her task
files), the rebuilt states in their containers ({item: {"container", "cwd", "checkpoint", "changed_paths"}}), and the
base runs' tasks ({run: task}); writes one line per check whose text is byte for byte Luna's
(``taste.recovery_study.cc_requirements``), and names every check left out and why. Exit 0 when every check of
Luna's is in the manifest, 1 when some are left out (read why before reviewing), 2 on bad input.
table: per arm, the checks, Luna's verdicts, the Claude reviewer's, and how often the two agree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from taste.recovery_study.cc_requirements import luna_checks, manifest, table, write_manifest
from taste.recovery_study.cc_review_driver import load_manifest


def build(args):
    luna = {}
    for path in args.luna_state:
        for item_id, check in luna_checks(path).items():
            if item_id in luna:
                print(f"{item_id}: checked in two of Luna's states", file=sys.stderr)
                return 2
            luna[item_id] = check
    rebuilt = json.loads(Path(args.rebuilt).read_text())
    tasks = json.loads(Path(args.tasks).read_text())
    same_tree = frozenset()
    if args.paths == "relaxed2":
        if not args.same_tree:
            print("--paths relaxed2 needs --same-tree (the items whose working tree is verified the same as Nov 15's)", file=sys.stderr)
            return 2
        same_tree = frozenset(json.loads(Path(args.same_tree).read_text())["same_tree"])
    lines, left = manifest(luna, rebuilt, tasks, paths_rule=args.paths, same_tree=same_tree)
    write_manifest(lines, args.out)
    load_manifest(args.out)  # the reviewer must accept what was written
    if args.left_out:
        Path(args.left_out).write_text(json.dumps(left, indent=1, sort_keys=True) + "\n")
    whys = {}
    for why in left.values():
        key = why.split(" at byte ")[0]
        whys[key] = whys.get(key, 0) + 1
    by_arm = {}
    for line in lines:
        by_arm[line["meta"]["recovery"]] = by_arm.get(line["meta"]["recovery"], 0) + 1
    print(json.dumps({"luna_checks": len(luna), "in_manifest": len(lines), "text_equal_to_lunas": sum(
        1 for line in lines if line["meta"]["same_as_luna"]), "paths_rule": args.paths,
        "paths_strict": sum(line["meta"]["paths"] == "strict" for line in lines),
        "paths_relaxed_only": sum(line["meta"]["paths"] == "relaxed" for line in lines),
        "paths_relaxed2_only": sum(line["meta"]["paths"] == "relaxed2" for line in lines), "by_arm": by_arm, "left_out": len(left),
        "why": whys, "left_out_first": dict(list(sorted(left.items()))[:5])}, indent=1))
    return 0 if not left else 1


def show(args):
    lines = load_manifest(args.manifest)
    rows = table(lines, args.results)
    head = ("checks", "luna_met", "luna_unmet", "claude_met", "claude_unmet", "claude_none", "claude_failed",
            "not_reviewed", "both", "agree")
    print("| arm | " + " | ".join(head) + " |")
    print("|" + " --- |" * (len(head) + 1))
    for arm in sorted(rows):
        print(f"| {arm} | " + " | ".join(str(rows[arm][key]) for key in head) + " |")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    one = sub.add_parser("build")
    one.add_argument("--luna-state", action="append", required=True)
    one.add_argument("--rebuilt", required=True)
    one.add_argument("--tasks", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--left-out")
    one.add_argument("--same-tree", help="JSON with a same_tree list: items whose working tree is verified the same as Nov 15's (relaxed2)")
    one.add_argument("--paths", choices=("relaxed", "strict", "relaxed2"), default="relaxed",
                     help="relaxed (default since Nov 16): throwaway files outside the repository under /tmp, Go telemetry and npm logs set aside")
    two = sub.add_parser("table")
    two.add_argument("--manifest", required=True)
    two.add_argument("--results", required=True)
    args = parser.parse_args(argv)
    return build(args) if args.what == "build" else show(args)


if __name__ == "__main__":
    sys.exit(main())
