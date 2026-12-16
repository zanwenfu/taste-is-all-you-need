"""A memory stress test for coding agents (Dec 15 2026): do they keep and use what they are told about a project as the project
memory grows? One Ansible session of 20 SWE-bench Pro tasks starts with a ready-made project memory of 80, 300 or 1,000 entries,
placed into one of six setups. The same 76 scored entries are in every size, and filler from Ansible's own history makes up the
rest, so only the size changes. Each scored entry has a check on the task's patch: followed, broken, or no chance.

    none      no memory, and Claude Code's auto memory off
    flat      one CLAUDE.md holding every entry
    ccbest    Claude Code at its best: CLAUDE.md holds the entries for the whole project; each scoped entry goes to a rule file
              under .claude/rules/ with paths: frontmatter, which Claude Code loads when Claude reads or edits a matching file
    search    the entries in the git store; Claude has memory_search and memory_fetch; CLAUDE.md has one pointer line; nothing
              is pushed
    push      the git store, choosing: with each task's message the hook adds the PUSH_TOP_K whole-project entries that best
              match the task (the store's own BM25); on the first touch of a path in a task, the PUSH_SCOPED_K scoped entries for
              that path that best match the task's text and the path; after a compaction the same selection again; every hook
              output under HOOK_OUTPUT_MAX characters; the search tools too
    ceiling   before each task's message, the scored entries that have a chance in that task, restated (at most CEILING_MAX)
    pushrules (Dec 16) every rule in front of Claude, history chosen: CLAUDE.md holds every whole-project rule; the push hook in its
              rules mode adds the PUSH_TOP_K whole-project history entries that best match each task, and on the first touch of a
              path every rule scoped to it and its PUSH_SCOPED_K best history entries; rules over the cap are owed, not dropped

An entry is {"id", "text", "scope", "scored", "origin"}. Its scope is "" (the whole project) or one or more Claude Code globs
joined by "|" (lib/ansible/modules/**/*.py, changelogs/fragments/**). A scored entry keeps the id, text and scope of its candidate
(notes/next-tests/ansible-entries/candidates.json, the 76 kept); a filler entry is a changelog item, review comment or guide line
from Ansible's history, edited by fixed rules to one or two short sentences (no model), screened so that it never names a scored
entry's practice, and scoped to what its own words name (a module, plugin, command, part of the code or path), mapped to the
repository's files at the tasks' base commits, else the whole project.

Commands (free: no model call, no container):
    python -m studies.claude_code.bench_memory fetch-tasks --task-order O --out DIR/tasks   (the public dataset's rows API)
    python -m studies.claude_code.bench_memory build --candidates C --raw R --task-order O --trees T [--extra-tasks E] --out DIR [--store]
    python -m studies.claude_code.bench_memory store --bench DIR                (needs GitPython: on the machine)
    python -m studies.claude_code.bench_memory dry-run --bench DIR --tasks-root T --task-order O --out FILE
    python -m studies.claude_code.bench_memory score --run RUN [--run RUN ...] --checks checks.py --out rows.jsonl
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import random
import re
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

# the push hook's own words, limits and fitting, so the dry run measures exactly what the hook sends
from studies.claude_code.hooks import bench_push_hook as push_hook
from studies.claude_code.hooks.bench_push_hook import (  # noqa: F401
    HOOK_OUTPUT_MAX,
    PUSH_HEADER,
    PUSH_POINTER,
    PUSH_SCOPED_K,
    PUSH_TOP_K,
    SCOPED_HEADER,
    compact_text,
    fit_rows,
    scoped_text,
    top_text,
)

SIZES = (80, 300, 1000)
SEED = "bench-dec15"
SETUPS = ("none", "flat", "ccbest", "search", "push", "ceiling", "pushrules")
FILE_SETUPS = ("flat", "ccbest", "search", "pushrules")  # their files are in the project before task 1
STORE_SETUPS = ("search", "push", "pushrules")  # served by the git store
RULE_FILE_WARN = 40_000  # Claude Code cuts an instruction file loaded on demand when it is over a per-file limit (warns at 40,000)
CEILING_MAX = 25  # the most entries the ceiling restates before one task (the pilot's tasks need 4 to 20)
CHARS_PER_TOKEN = 2.76  # the estimate used to turn characters into tokens
MIN_CHARS, MAX_CHARS = 30, 120  # a filler entry's length (the scored entries run from 31 to 94 characters)
OVERLAP = 0.4  # filler this close in words to a scored entry (Jaccard over stemmed words) is left out
CEILING_HEAD = "Remember these project rules for this task:"
POINTER = ("This project keeps a memory of {n} entries (rules, conventions and notes on its history) outside this file: before you "
           "change code, search it with the memory_search tool and read a result in full with memory_fetch.")
WHOLE = "Whole project"

# --- scopes ------------------------------------------------------------------------------------------------------------------------


def convert_glob(glob: str) -> str:
    """A candidate's fnmatch glob, where * crosses folders ("lib/ansible/*.py"), as the Claude Code glob that matches the same
    files ("lib/ansible/**/*.py")."""
    if "*" not in glob:
        return glob
    head = glob.split("*", 1)[0]
    folder = head.rsplit("/", 1)[0] if "/" in head else ""
    rest = glob[len(folder) + 1:] if folder else glob
    if rest == "*":
        return f"{folder}/**"
    if rest.startswith("*") and "*" not in rest[1:] and "/" not in rest:
        name = rest[1:]
        return f"{folder}/**/{name}" if name.startswith("__") else f"{folder}/**/*{name}"
    return glob


@functools.cache
def _glob_regex(glob: str) -> re.Pattern:
    if "/" not in glob:  # a bare name matches at any depth
        glob = "**/" + glob
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("/**", i) and i + 3 == len(glob):
            out.append("(?:/.*)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def glob_match(glob: str, path: str) -> bool:
    return bool(_glob_regex(glob).match(path))


def _fixed_part(glob: str) -> str:
    """The folders before a glob's first wildcard; for a glob without one, the file's folder."""
    parts = glob.split("/")
    fixed = []
    for part in parts:
        if any(c in part for c in "*?["):
            return "/".join(fixed)
        fixed.append(part)
    return "/".join(fixed[:-1])


def _clean_path(path: str) -> str:
    path = str(path or "")
    path = path.split("/app/", 1)[1] if path.startswith("/app/") else path
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def covers(scope: str, path: str) -> bool:
    """Whether an entry's scope covers a repository path: a file its glob matches, or a folder (no dot in its last part) that lies
    at or below the glob's fixed folders, so it can hold such files. A parent folder does not."""
    if not scope:
        return True
    path = _clean_path(path)
    if not path:
        return False
    folder = "." not in path.rsplit("/", 1)[-1]
    for glob in scope.split("|"):
        if glob_match(glob, path):
            return True
        fixed = _fixed_part(glob)
        if folder and fixed and (path == fixed or path.startswith(fixed + "/")):
            return True
    return False


def scope_of(candidate: dict[str, Any]) -> str:
    """A scored entry's scope: the whole project when the entries' builder labelled it so, else its globs."""
    if str(candidate.get("scope", "")).startswith("project"):
        return ""
    return "|".join(dict.fromkeys(convert_glob(g) for g in candidate["globs"]))


def scope_group(scope: str) -> str:
    """The part of the repository a scope is about (its first glob)."""
    first = scope.split("|")[0]
    if not scope:
        return "project"
    for prefix, group in (("changelogs/", "fragments"), ("docs/", "docs"), ("test/", "tests"), ("lib/ansible/config/", "config"),
                          ("lib/ansible/cli/", "cli"), ("lib/ansible/plugins/", "plugins"), ("lib/ansible/modules/", "modules"),
                          ("lib/ansible/module_utils/", "modules"), ("lib/ansible/", "lib")):
        if first.startswith(prefix):
            return group
    return "other"


def slug(scope: str) -> str:
    if not scope:
        return "project"
    readable = re.sub(r"[^a-z0-9]+", "-", scope.split("|")[0].replace("/**/*", "-").replace("/**", "").lower()).strip("-")[:48]
    return f"{readable}-{hashlib.sha1(scope.encode()).hexdigest()[:6]}"


def store_path(entry: dict[str, Any]) -> str:
    """Where an entry's text lives in the git store."""
    return f"memory/entries/{slug(entry['scope'])}/{entry['id']}.md"


# --- the store's own words and scorer ----------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _keyword():
    """taste.memstore.keyword (the store's tokeniser, stemmer and BM25), loaded from its file where GitPython is missing, so the
    dry run on a laptop ranks exactly as the service on the machine."""
    try:
        from taste.memstore import keyword
        return keyword
    except ImportError:
        path = Path(__file__).resolve().parents[2] / "taste" / "memstore" / "keyword.py"
        spec = importlib.util.spec_from_file_location("bench_memory_keyword", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


STOP = frozenset(["the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "be", "by", "as", "at", "it", "its", "this", "that", "not", "no", "from", "per", "when", "than", "then", "each", "every", "all", "any", "use", "x"])


def _content_words(text: str) -> set[str]:
    return {t for t in _keyword().tokens(text) if t not in STOP}


def overlap(a: str, b: str) -> float:
    wa, wb = _content_words(a), _content_words(b)
    return len(wa & wb) / max(1, len(wa | wb))


# --- filler: edited by fixed rules ---------------------------------------------------------------------------------------------

EDIT_CHANGELOG = "markup and links removed; first sentence kept; the component as a prefix; a leading verb put in the past tense"
EDIT_REVIEW = "markup removed; first sentence kept; the reviewed file's name as a prefix"
EDIT_GUIDE = "markup removed; first sentence kept"
VERB_PAST = {"fix": "fixed", "fixes": "fixed", "add": "added", "adds": "added", "remove": "removed", "removes": "removed",
             "drop": "dropped", "drops": "dropped", "improve": "improved", "improves": "improved", "update": "updated",
             "updates": "updated", "allow": "allowed", "allows": "allowed", "ensure": "ensured", "prevent": "prevented",
             "support": "supported", "change": "changed", "avoid": "avoided", "handle": "handled", "make": "made",
             "deprecate": "deprecated", "raise": "raised", "show": "showed", "skip": "skipped", "correct": "corrected",
             "restore": "restored", "move": "moved", "introduce": "introduced", "implement": "implemented", "enable": "enabled",
             "disable": "disabled", "replace": "replaced", "rename": "renamed", "honor": "honored", "respect": "respected",
             "provide": "provided", "bump": "bumped", "switch": "switched", "expose": "exposed", "clarify": "clarified",
             "document": "documented"}
PROPER = frozenset(["Python", "Windows", "Jinja", "Jinja2", "PowerShell", "Ansible", "Galaxy", "Debian", "Ubuntu", "Fedora", "RHEL", "FreeBSD", "OpenBSD", "NetBSD", "Linux", "macOS", "Docker", "Podman", "Alpine", "CentOS", "SELinux", "OpenSSH", "Git", "GitHub", "YAML", "JSON", "Paramiko", "WinRM", "Solaris", "AIX"])
_COMPONENT = re.compile(r"^([A-Za-z0-9_.\-/ ,'()]{1,48}?) - (.+)$")


def _plain(text: str) -> str:
    text = " ".join(str(text).split())
    text = re.sub(r"\s*\([^()]*https?://[^()]*\)", "", text)  # a parenthesis holding links
    text = re.sub(r"\s*<?https?://[^\s>]+>?", "", text)
    text = re.sub(r"\s*\((?:issue|pr|see)?\s*#\d+\)", "", text, flags=re.I)
    text = re.sub(r":\w+:`([^`<]+?)(?:\s*<[^>]+>)?`", r"\1", text)  # :ref:`words <target>`
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"`([^`]+)`_?", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return " ".join(text.split())


def _first(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
    out = parts[0]
    if len(out) < MIN_CHARS and len(parts) > 1:
        out += " " + parts[1]
    return out


def _past(text: str, capital: bool, verbs: dict[str, str] | None = None) -> str:
    verbs = VERB_PAST if verbs is None else verbs
    word, _, tail = text.partition(" ")
    low = word.lower()
    if low in verbs:
        word = verbs[low].capitalize() if capital else verbs[low]
    elif not capital and word[:1].isupper() and word[1:].islower() and word.rstrip(",.:") not in PROPER:
        word = word.lower()
    elif capital and word[:1].islower():
        word = word[:1].upper() + word[1:]
    return word + (" " + tail if tail else "")


def _finish(text: str) -> str | None:
    text = re.sub(r"[\s,;:-]+\.$", ".", text.strip()).rstrip(",;:- ")
    if "?" in text:
        return None
    if not text.endswith((".", "!")):
        text += "."
    return text if MIN_CHARS <= len(text) <= MAX_CHARS else None


def clean_changelog(item: str) -> str | None:
    """A changelog item as a filler entry: "dnf5 - fix ... (link)" becomes "dnf5: fixed ...."; None when too short or long."""
    text = _plain(item)
    found = _COMPONENT.match(text)
    if found and len(found.group(1).split()) <= 4:
        return _finish(f"{found.group(1).strip()}: {_past(_first(found.group(2)), capital=False)}")
    return _finish(_past(_first(text), capital=True))


def clean_review(body: str, path: str) -> str | None:
    """A review comment as a filler entry, with the reviewed file's name: no code, mentions, links, questions or long threads."""
    raw = str(body or "")
    if "```" in raw or "@" in raw or "?" in raw or "http" in raw or "\n\n" in raw.strip():
        return None
    text = _plain(raw)
    text = re.sub(r"^(?:nit|nitpick|minor|suggestion|style)\s*[:,-]\s*", "", text, flags=re.I)
    text = re.sub(r"^please\s+", "", text, flags=re.I)
    text = _first(text)
    if len(text.split()) < 4:
        return None
    return _finish(f"{str(path).rsplit('/', 1)[-1]}: {text}")


def clean_guide(line: str) -> str | None:
    if ":ref:" in line:  # lists of links
        return None
    text = _first(_plain(line))
    if not text or text.endswith(":"):
        return None
    return _finish(text[:1].upper() + text[1:])


def _bullets(rst: str) -> list[str]:
    return [" ".join(m.group(1).split()) for m in re.finditer(r"^[*-] (.+(?:\n {2,}\S.*)*)", rst, re.M)]


# --- rules apart from history (Dec 16): the filler can hold a set share of real rules -----------------------------------------
# The Ansible pilot's filler was 80% changelog history while every scored entry is a rule, so a store that keeps rules apart from
# history found every scored entry with no effort. The rule build adds the rules the guides state in their paragraphs (docs-rules:
# whole guide pages at one ansible-documentation commit) and more review threads (ansible_reviews_more.json); two labellers say
# which lines are rules and which restate or contradict a scored entry (rule-labels.json), and the filler takes a set share of rules.

EDIT_GUIDE_SENTENCE = "markup removed; one sentence of a guide's paragraph, bullet or note that instructs"
_INSTRUCTS = re.compile(r"\b(?:must|should|shall|do not|don't|never|always|avoid|prefer|required|recommended|make sure|ensure)\b", re.I)
_IMPERATIVE = re.compile(
    r"^(?:Use|Do not|Don't|Never|Always|Avoid|Prefer|Make sure|Ensure|Include|Add|Keep|Write|Put|Place|Document|Return|Raise|Call|"
    r"Check|Limit|Name|Mark|Specify|Provide|Define|Remove|Store|Validate|Import|Pass|Separate|Wrap|Capitalize|Spell|Explain|"
    r"Describe|Fail|Declare|Register|Leave|Treat|Handle|Respect|Update|Split|Group|Sort|Choose|Mention|Consider)\b")
_POINTER = re.compile(r"^(?:This|These|That|Those|They|It|Its|Here|There|We|Our|In this|For example|For instance|Also|However|"
                      r"Otherwise|Then|Next|Now|See|Note)\b|\b(?:following|below|above|this (?:guide|page|section|document))\b", re.I)
_REVIEW_INSTRUCTS = re.compile(r"\b(?:must|should|shall|do not|don't|never|always|avoid|prefer|required|recommended|make sure|"
                               r"ensure|please|instead)\b", re.I)


def _rst_paragraphs(rst: str) -> list[str]:
    """A guide page's running text, one string per paragraph, bullet or note; code blocks, other directives, tables and heading
    underlines are left out."""
    out: list[str] = []
    buf: list[str] = []
    skip: int | None = None  # the indent of a block being skipped

    def flush() -> None:
        if buf:
            out.append(" ".join(buf))
            buf.clear()

    for line in rst.split("\n"):
        text = line.rstrip()
        indent = len(text) - len(text.lstrip())
        if skip is not None:
            if not text or indent > skip:
                continue
            skip = None
        bare = text.strip()
        if bare.startswith(".."):
            flush()
            note = re.match(r"\.\.\s+(?:note|warning|tip|important|caution)::\s*(.*)$", bare)
            if note:
                if note.group(1):
                    buf.append(note.group(1))
                continue
            skip = indent
            continue
        if bare.endswith("::"):
            buf.append(bare[:-1])
            flush()
            skip = indent
            continue
        if not bare or re.match(r"^[=\-~^\"*+#`]{3,}$", bare) or bare.startswith(("|", "+-", "+=")):
            flush()
            continue
        if re.match(r"^(?:[*-]|\d+\.|#\.)\s", bare):
            flush()
            bare = re.sub(r"^(?:[*-]|\d+\.|#\.)\s+", "", bare)
        buf.append(bare)
    flush()
    return out


def _md_paragraphs(md: str) -> list[str]:
    """A Markdown page's running text, one string per paragraph, list item or quote; code fences, tables, headings and HTML
    are left out, and a link keeps only its text."""
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    out: list[str] = []
    buf: list[str] = []
    fence = False

    def flush() -> None:
        if buf:
            out.append(" ".join(buf))
            buf.clear()

    for line in md.split("\n"):
        bare = line.strip()
        if bare.startswith(("```", "~~~")):
            flush()
            fence = not fence
            continue
        if fence:
            continue
        if not bare or bare.startswith(("#", "|", "<")) or re.match(r"^[-=*_]{3,}$", bare):
            flush()
            continue
        bare = re.sub(r"^>\s*", "", bare)
        if re.match(r"^(?:[*+-]|\d+[.)])\s", bare):
            flush()
            bare = re.sub(r"^(?:[*+-]|\d+[.)])\s+", "", bare)
        bare = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", bare)  # [text](link) -> text
        buf.append(bare)
    flush()
    return out


def _rule_sentences(paragraphs: list[str]) -> list[str]:
    out: list[str] = []
    for paragraph in paragraphs:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", _plain(paragraph)):
            sentence = re.sub(r"^(?:Note|Tip|Important|Warning|Caution|Hint):\s*", "", sentence.strip())
            if not sentence or _POINTER.search(sentence) or not (_INSTRUCTS.search(sentence) or _IMPERATIVE.match(sentence)):
                continue
            text = _finish(sentence[:1].upper() + sentence[1:])
            if text and ":ref:" not in text and text.count('"') % 2 == 0 and text not in out:
                out.append(text)
    return out


def rst_rule_sentences(rst: str) -> list[str]:
    """The sentences of a guide page that instruct (a modal such as must or should, or an imperative opening), cleaned to one short
    sentence; sentences that point elsewhere (This, See, the following) are left out because they cannot stand alone."""
    return _rule_sentences(_rst_paragraphs(rst))


def md_rule_sentences(md: str) -> list[str]:
    """The sentences of a Markdown guide page that instruct, as rst_rule_sentences does for reStructuredText."""
    return _rule_sentences(_md_paragraphs(md))


# --- filler: the scope its own words point to --------------------------------------------------------------------------------

def _parents(path: str) -> list[str]:
    parts = path.split("/")[:-1]
    return ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]


class Tree:
    """The repository's files at the base commits: which files and folders exist, the module files by name (lib/ansible/modules,
    at any depth: flat from 2.10, nested before), and the plugin files by type and name."""

    def __init__(self, paths: list[str]) -> None:
        self.files = frozenset(paths)
        self.folders = frozenset(f for p in paths for f in _parents(p))
        self.modules: dict[str, list[str]] = {}
        self.plugins: dict[str, dict[str, str]] = {}
        self.by_name: dict[str, list[str]] = {}
        for path in sorted(paths):
            name = path.rsplit("/", 1)[-1]
            self.by_name.setdefault(name, []).append(path)
            found = re.match(r"^lib/ansible/modules/(?:.+/)?(\w+)\.(py|ps1)$", path)
            if found and found.group(1) != "__init__":
                self.modules.setdefault(found.group(1), []).append(path)
            found = re.match(r"^lib/ansible/plugins/(\w+)/(\w+)\.py$", path)
            if found and found.group(2) != "__init__":
                self.plugins.setdefault(found.group(1), {})[found.group(2)] = path

    def exists(self, part: str) -> bool:
        """A file at a base, or a glob whose folders before its first wildcard exist at a base."""
        if not any(c in part for c in "*?["):
            return part in self.files
        return _fixed_part(part) in self.folders or any(glob_match(part, f) for f in self.files if f.startswith(_fixed_part(part) + "/"))


def tree_index(paths: list[str]) -> Tree:
    return Tree(list(paths))


CLI_FILES = {"galaxy": ("lib/ansible/cli/galaxy.py", "lib/ansible/galaxy/**"),
             "connection": ("lib/ansible/cli/scripts/ansible_connection_cli_stub.py", "bin/ansible-connection")}
PROJECT_COMPONENTS = ("ansible", "ansible-core", "ansible core", "core")
# (words, the folders and files they name), checked in this order; the first whose parts exist at a base decides
CONCEPTS: tuple[tuple[re.Pattern, tuple[str, ...]], ...] = tuple((re.compile(pattern, flags), parts) for pattern, flags, parts in (
    (r"\bansible-test\b|\bsanity tests?\b|\bvalidate-modules\b", re.I, ("test/lib/ansible_test/**",)),
    (r"\btemplar\b|\btemplat(?:e|es|ing)\b|\bjinja2?\b", re.I, ("lib/ansible/template/**",)),
    (r"\bunsafe\b", re.I, ("lib/ansible/utils/unsafe_proxy.py",)),
    (r"\bconditionals?\b", re.I, ("lib/ansible/playbook/conditional.py",)),
    (r"\bfacts?\b|\bfact gathering\b|\bgather_facts\b", re.I, ("lib/ansible/module_utils/facts/**",)),
    (r"\bdisplay\b", re.I, ("lib/ansible/utils/display.py",)),
    (r"\bencrypt\b|\bpasslib\b|\bb?crypt\b", re.I, ("lib/ansible/utils/encrypt.py",)),
    (r"\barg_?spec\b|\bargument spec\b", re.I, ("lib/ansible/module_utils/common/arg_spec.py",)),
    (r"\bfetch_url\b|\bopen_url\b", re.I, ("lib/ansible/module_utils/urls.py",)),
    (r"\bmodule_utils\b|\bAnsibleModule\b", re.I, ("lib/ansible/module_utils/**",)),
    (r"\binterpreter discovery\b", re.I, ("lib/ansible/executor/interpreter_discovery.py",)),
    (r"\bvault\b", re.I, ("lib/ansible/parsing/vault/**",)),
    (r"\bcollection[ _]loader\b", re.I, ("lib/ansible/utils/collection_loader/**",)),
    (r"\bloader\b", re.I, ("lib/ansible/plugins/loader.py",)),
    (r"\binventory\b", re.I, ("lib/ansible/inventory/**", "lib/ansible/plugins/inventory/**")),
    (r"\bgalaxy\b", re.I, ("lib/ansible/galaxy/**",)),
    (r"\broles?\b", re.I, ("lib/ansible/playbook/role/**",)),
    (r"\bhandlers?\b", re.I, ("lib/ansible/playbook/handler.py",)),
    (r"\bstrateg(?:y|ies)\b", re.I, ("lib/ansible/plugins/strategy/**",)),
    (r"\bcallbacks?\b", re.I, ("lib/ansible/plugins/callback/**",)),
    (r"\bplay ?iterator\b", re.I, ("lib/ansible/executor/play_iterator.py",)),
    (r"\btask ?executor\b", re.I, ("lib/ansible/executor/task_executor.py",)),
    (r"\bvariable ?manager\b|\bhostvars\b", re.I, ("lib/ansible/vars/**",)),
    (r"\bplay ?context\b", re.I, ("lib/ansible/playbook/play_context.py",)),
    (r"\bwindows\b|\bpowershell\b", re.I, ("lib/ansible/executor/powershell/**", "lib/ansible/module_utils/powershell/**")),
    (r"\bman pages?\b|\bpep ?517\b|\bsetuptools\b|\bsdist\b", re.I, ("packaging/**",)),
    (r"\bconfig(?:uration)?\b|\bbase\.yml\b", re.I, ("lib/ansible/config/**",)),
    (r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]{3,}\b", 0, ("lib/ansible/config/**",)),
    (r"\bplaybooks?\b", re.I, ("lib/ansible/playbook/**",)),
    (r"\bintegration (?:tests?|targets?)\b", re.I, ("test/integration/targets/**",)),
    (r"\bunit tests?\b", re.I, ("test/units/**",)),
    (r"\bmodules?\b", re.I, ("lib/ansible/modules/**",)),
    (r"\bplugins?\b", re.I, ("lib/ansible/plugins/**",)),
    (r"\bdocs\b|\bdocumentation\b", re.I, ("docs/docsite/**",)),
))
EDIT_SCOPE = "scope: what the entry names, at the base commits"


def _join(parts: list[str]) -> str:
    return "|".join(dict.fromkeys(parts))


def _module_parts(name: str, tree: Tree) -> list[str]:
    """A module by name: its file at any depth under lib/ansible/modules (it moved in 2.10), and its action plugin if one exists."""
    exts = sorted({path.rsplit(".", 1)[1] for path in tree.modules.get(name, [])})
    action = f"lib/ansible/plugins/action/{name}.py"
    return [f"lib/ansible/modules/**/{name}.{ext}" for ext in exts] + ([action] if action in tree.files else [])


def _concept(text: str, tree: Tree) -> str | None:
    for pattern, parts in CONCEPTS:
        if pattern.search(text):
            here = [part for part in parts if tree.exists(part)]
            if here:
                return _join(here)
    return None


def _plugin_type(word: str, tree: Tree) -> str | None:
    for kind in (word, word[:-1] if word.endswith("s") else word):
        if kind in tree.plugins:
            return kind
    return None


def _component_scope(comp: str, tree: Tree) -> str | None:
    """The scope a changelog item's component names, "" when it names the whole project, None when it names nothing known."""
    low = " ".join(comp.lower().split())
    if low in PROJECT_COMPONENTS:
        return ""
    if low.startswith("ansible-test"):
        return "test/lib/ansible_test/**" if tree.exists("test/lib/ansible_test/**") else None
    cli = re.match(r"ansible-(\w+)", low)
    if cli:
        parts = [p for p in CLI_FILES.get(cli.group(1), (f"lib/ansible/cli/{cli.group(1)}.py",)) if tree.exists(p)]
        return _join(parts) if parts else None
    if low.endswith(".py"):  # a file: "pkg_mgr.py", "modules/user.py"
        name = low.rsplit("/", 1)[-1]
        found = [p for p in tree.by_name.get(name, []) if p == low or p.endswith("/" + low)]
        return _join([f"lib/ansible/modules/**/{name}" if p.startswith("lib/ansible/modules/") else p for p in found][:3]) or None
    words = [w for w in low.split() if w not in ("plugin", "plugins", "module", "modules")]
    joined = re.match(r"^(\w+)_(\w+)$", low)  # "ssh_connection"
    if joined and _plugin_type(joined.group(2), tree) and joined.group(1) in tree.plugins[_plugin_type(joined.group(2), tree)]:
        return tree.plugins[_plugin_type(joined.group(2), tree)][joined.group(1)]
    kind = _plugin_type(words[-1], tree) if len(words) > 1 else None
    if kind:  # "password lookup", "intersect, difference filters", "ssh connection plugin"
        names = [n for n in re.split(r",\s*|\s+and\s+|\s+", " ".join(words[:-1])) if n]
        folder = f"lib/ansible/plugins/{kind}/**"
        if kind in ("filter", "test"):  # their code sits in a few shared files
            return folder
        files = [tree.plugins[kind][n] for n in names if n in tree.plugins[kind]]
        return _join(files) if files else folder
    names = [n.strip() for n in re.split(r",\s*|\s+and\s+", low) if n.strip()]
    parts: list[str] = []
    for name in names:
        if name in tree.modules:
            parts += _module_parts(name, tree)
        else:
            parts += sorted(path for plugins in tree.plugins.values() for stem, path in plugins.items() if stem == name)
    if parts:
        return _join(parts)
    return _concept(comp, tree)


def _ol_filler_scope(item: dict[str, Any], tree: Tree) -> str:
    """Open Library: a review comment's file, else its folder; a pull request's deepest folder that holds every file it changed
    (at most 30 files; not the top openlibrary/ folder alone); a guide line the whole project."""
    origin = item["origin"]
    if origin["source"] == "review":
        path = str(origin.get("path") or "")
        if path in tree.files:
            return path
        folder = path.rsplit("/", 1)[0] if "/" in path else ""
        return f"{folder}/**" if folder in tree.folders else ""
    if origin["source"] == "pr":
        paths = [str(p) for p in origin.get("paths") or []]
        if not paths or (origin.get("files") or len(paths)) > 30:
            return ""
        parts = [p.split("/")[:-1] for p in paths]
        common = []
        for level in zip(*parts):
            if len(set(level)) != 1:
                break
            common.append(level[0])
        folder = "/".join(common)
        return f"{folder}/**" if folder and folder != "openlibrary" and folder in tree.folders else ""
    return ""


def filler_scope(item: dict[str, Any], tree: Tree, project: str = "ansible") -> str:
    """The scope a filler entry's own words point to, mapped to files and folders at the base commits; "" (the whole project) when
    nothing fits. A review comment: its file, else its file's folder. A changelog item: its component (a module, a plugin, a command,
    or a part of the code); else what its text names (a module, a plugin, a part of the code, a path). A guide line: what it names.
    ``project`` "openlibrary": _ol_filler_scope."""
    if project == "openlibrary":
        return _ol_filler_scope(item, tree)
    origin = item["origin"]
    if origin["source"] == "review":
        path = str(origin.get("path") or "")
        if path in tree.files:
            name = path.rsplit("/", 1)[-1]
            return f"lib/ansible/modules/**/{name}" if path.startswith("lib/ansible/modules/") else path
        folder = path.rsplit("/", 1)[0] if "/" in path else ""
        return f"{folder}/**" if folder in tree.folders else ""
    if origin["source"] == "changelog":  # the component, as the item names it; the rest from the entry's own words only
        found = _COMPONENT.match(_plain(origin.get("raw") or ""))
        if found:
            scope = _component_scope(found.group(1), tree)
            if scope is not None:
                return scope
    text = item["text"]
    cli = re.search(r"\bansible-(galaxy|doc|playbook|config|inventory|pull|vault|console|connection)\b", text, re.I)
    if cli:
        scope = _component_scope(cli.group(0), tree)
        if scope:
            return scope
    for name in re.findall(r"\b([a-z0-9_]+) module\b", text):
        if name in tree.modules:
            return _join(_module_parts(name, tree))
    for name, kind in re.findall(r"\b([a-z0-9_]+) (\w+?) plugin\b", text):
        if kind in tree.plugins and name in tree.plugins[kind]:
            return tree.plugins[kind][name]
    found = _concept(text, tree)
    if found is not None:
        return found
    for path in re.findall(r"\b((?:lib|test)/[\w./-]+\w)", text):
        if path in tree.files or path in tree.folders:
            return path if path in tree.files else f"{path}/**"
    return ""


HISTORY_SOURCES = ("changelog", "pr")  # sources whose every line is history
_BOT_LOGIN = re.compile(r"bot\b|bot\]|-bot|dependabot|pre-commit|copilot|coderabbit|gemini|sourcery|codecov|deepsource|github-actions", re.I)
_BOT_TITLE = re.compile(r"^(?:bump\b|build\(deps|chore\(deps|\[pre-commit|pre-commit|merge\b|revert\b|\[?wip\]?\b|update dependenc|deploy\b)",
                        re.I)
EDIT_PR = "markup and issue numbers removed; a leading tag removed; first sentence kept; a leading verb put in the past tense"
# more verbs that open pull request titles (Open Library only, so the Ansible changelog's edits stay as they were)
PR_VERB_PAST = {**VERB_PAST, **{v: v + ("d" if v.endswith("e") else "ed") for v in (
    "expand", "refactor", "migrate", "convert", "clean", "use", "reduce", "create", "delete", "display", "redirect", "limit",
    "upgrade", "increase", "decrease", "extend", "store", "fetch", "load", "render", "return", "log", "add", "include", "exclude",
    "enhance", "standardize", "optimize", "modernize", "validate", "cache", "consolidate", "separate", "rework", "revamp",
    "restyle", "normalize", "sanitize", "escape", "require", "test", "mark", "label", "pin", "unpin", "lazy-load", "preload")},
                "simplify": "simplified", "set": "set", "split": "split", "hide": "hid", "rewrite": "rewrote", "speed": "sped",
                "build": "built", "make": "made", "run": "ran", "fixes": "fixed", "adds": "added"}
PR_VERB_PAST["pin"], PR_VERB_PAST["unpin"] = "pinned", "unpinned"


def clean_pr_title(title: str) -> str | None:
    """A merged pull request's title as a history note: "Fix X (#12)" becomes "Fixed X."; None for dependency bumps, reverts,
    merges and work in progress, and when too short or long."""
    text = _plain(title)
    text = re.sub(r"\s*\(?#\d+\)?\s*$", "", text)
    text = re.sub(r"^(?:(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?|refs?)\s*#\d+\s*[:,-]?\s*)+", "", text, flags=re.I)
    text = re.sub(r"^#\d+\s*[:,-]?\s*", "", text)
    text = re.sub(r"^\[[^\]]{1,20}\]\s*", "", text)
    text = re.sub(r"^[a-z]+(?:\([^)]*\))?!?:\s*", "", text)
    if not text or _BOT_TITLE.match(text) or _BOT_TITLE.match(_plain(title)):
        return None
    return _finish(_past(_first(text), capital=True, verbs=PR_VERB_PAST))


def _human(author: dict | None) -> bool:
    author = author or {}
    return bool(author.get("login")) and author.get("__typename") != "Bot" and not _BOT_LOGIN.search(author["login"])


def _ol_raw_filler(raw_dir: Path) -> list[dict[str, Any]]:
    """Open Library's filler: the titles of merged pull requests by people (prs.json) as history, the first human comment of
    review threads (threads.json's Open Library part and ol_reviews_more.json), and the instructing sentences of its wiki and docs
    pages (guides/*.md)."""
    pool: list[dict[str, Any]] = []
    prs = json.loads((raw_dir / "prs.json").read_text()) if (raw_dir / "prs.json").exists() else {}
    for year, items in sorted(prs.items()):
        for pr in items or []:
            if not pr or not _human(pr.get("author")):
                continue
            text = clean_pr_title(pr.get("title") or "")
            if text:
                files = pr.get("files") or {}
                pool.append({"text": text, "origin": {"source": "pr", "year": year, "pr": pr.get("number"), "raw": pr.get("title"),
                                                      "paths": [f["path"] for f in files.get("nodes") or []],
                                                      "files": files.get("totalCount"), "edit": EDIT_PR}})
    threads: list[tuple[str, dict]] = []
    if (raw_dir / "threads.json").exists():
        years = json.loads((raw_dir / "threads.json").read_text()).get("internetarchive/openlibrary", {})
        threads += [(year, pr) for year, prs_ in sorted(years.items()) for pr in prs_ or [] if pr]
    if (raw_dir / "ol_reviews_more.json").exists():
        years = json.loads((raw_dir / "ol_reviews_more.json").read_text())
        threads += [(year, pr) for year, prs_ in sorted(years.items()) for pr in prs_ or [] if pr]
    for year, pr in threads:
        for thread in (pr.get("reviewThreads") or {}).get("nodes") or []:
            comments = [c for c in (thread.get("comments") or {}).get("nodes") or [] if _human(c.get("author"))]
            if not comments:
                continue
            text = clean_review(comments[0]["body"], thread["path"])
            if text:
                pool.append({"text": text, "origin": {"source": "review", "year": year, "pr": pr.get("number"), "path": thread["path"],
                                                      "raw": comments[0]["body"], "edit": EDIT_REVIEW}})
    for path in sorted((raw_dir / "guides").glob("*.md")):
        for text in md_rule_sentences(path.read_text()):
            pool.append({"text": text, "origin": {"source": "guide", "file": path.name, "raw": text, "edit": EDIT_GUIDE_SENTENCE}})
    seen, unique = set(), []
    for item in pool:
        if item["text"].lower() not in seen:
            seen.add(item["text"].lower())
            unique.append(item)
    return unique


def raw_filler(raw_dir: Path, rule_sources: bool = False, project: str = "ansible") -> list[dict[str, Any]]:
    """Every usable filler entry in the raw material, once each: changelog items (an_cl_stable-*.yaml), the first comment of review
    threads (threads.json and ansible_extra.json), and bullet lines of the guides (docs/ansible_ansible*). With ``rule_sources``
    also the instructing sentences of whole guide pages (docs-rules/*.rst) and more review threads (ansible_reviews_more.json).
    ``project`` "openlibrary": that project's own raw material instead (_ol_raw_filler)."""
    if project == "openlibrary":
        return _ol_raw_filler(Path(raw_dir))
    import yaml
    raw_dir = Path(raw_dir)
    pool: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("an_cl_stable-*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        for release, body in sorted((doc.get("releases") or {}).items()):
            for section, items in sorted(((body or {}).get("changes") or {}).items()):
                for item in items if isinstance(items, list) else []:
                    text = clean_changelog(str(item))
                    if text:
                        pool.append({"text": text, "origin": {"source": "changelog", "file": path.name, "release": release,
                                                              "section": section, "raw": str(item), "edit": EDIT_CHANGELOG}})
    threads: list[tuple[str, dict]] = []
    for name in ("threads.json", "ansible_extra.json", *(("ansible_reviews_more.json",) if rule_sources else ())):
        if (raw_dir / name).exists():
            doc = json.loads((raw_dir / name).read_text())
            years = doc.get("ansible/ansible", {}) if name == "threads.json" else doc
            threads += [(year, pr) for year, prs in sorted(years.items()) for pr in prs or [] if pr]
    for year, pr in threads:
        for thread in (pr.get("reviewThreads") or {}).get("nodes") or []:
            comments = [c for c in (thread.get("comments") or {}).get("nodes") or []
                        if c.get("author") and "bot" not in c["author"]["login"].lower()]
            if not comments:
                continue
            text = clean_review(comments[0]["body"], thread["path"])
            if text:
                pool.append({"text": text, "origin": {"source": "review", "year": year, "pr": pr.get("number"), "path": thread["path"],
                                                      "raw": comments[0]["body"], "edit": EDIT_REVIEW}})
    for path in sorted((raw_dir / "docs").glob("ansible_ansible*")):
        for line in _bullets(path.read_text()):
            text = clean_guide(line)
            if text:
                pool.append({"text": text, "origin": {"source": "guide", "file": path.name, "raw": line, "edit": EDIT_GUIDE}})
    if rule_sources:
        for path in sorted((raw_dir / "docs-rules").glob("*.rst")):
            for text in rst_rule_sentences(path.read_text()):
                pool.append({"text": text, "origin": {"source": "guide", "file": path.name, "raw": text, "edit": EDIT_GUIDE_SENTENCE}})
    seen, unique = set(), []
    for item in pool:
        if item["text"].lower() not in seen:
            seen.add(item["text"].lower())
            unique.append(item)
    return unique


# --- the screen: no filler entry may name a scored entry's practice ------------------------------------------------------------

_FRAG = r"changelog fragments?|\bfragments?\b|changelogs/"
_TEXT = r"\bto_(?:text|bytes|native)\b|\.(?:en|de)code\(|module_utils\._text|text\.converters|\bb_[a-z]\w*|byte.?strings?|str\(e\)"
_ANNOT = r"type (?:hints?|annotations?)|\bannotat\w*"
_BIN = r"get_bin_path|shutil\.which|hard.?coded (?:path|prefix)|install prefix|/usr/(?:local/)?s?bin"
_MARKUP = r"\b[ICOVBEMLU]\([^)]*\)|option markup|semantic markup"
_FQCN = r"\bFQCN\b|ansible\.builtin\.|fully.qualified"
_CHECK = r"check_mode|check mode|supports_check_mode"
_SETTING = r"\bconfig(?:uration)? (?:settings?|options?|entr(?:y|ies))\b"
# entry id: (words that name its practice: the filler entry is left out; broader words: kept, and listed as doubtful)
SCREEN: dict[str, tuple[str | None, str | None]] = {
    "V01": (r"\bwithout (?:a |any )?tests?\b|\btests? (?:are|is) not (?:needed|required)|\bno (?:unit |integration )?tests?\b"
            r"|(?<![\w/])tests/(?:unit|integration|sanity)\b",  # a collection's test folders, not ansible-core's (Dec 16)
            r"\b(?:unit|integration) tests?\b"),
    "F01": (_FRAG + r"|\bno changelog\b|\bchangelog (?:entr(?:y|ies) )?(?:is |are )?not (?:needed|required)",
            r"\bchangelog\b|\brelease notes?\b"), "F03": (_FRAG, r"\bchangelog\b"), "F04": (_FRAG, r"\bchangelog\b"),
    "F05": (_FRAG, r"\bchangelog\b"), "F12": (_FRAG, r"\bchangelog\b"),
    "F11": (_FRAG + r"|double backticks?|single backticks?|restructuredtext", r"\bbackticks?\b"),
    "F09": (_FRAG + r"|removed_features", None),
    "P06": (_ANNOT, r"\btyping\b"), "P07": (_ANNOT, r"\btyping\b"), "P09": (r"__future__|future import", None),
    "P18": (_TEXT, r"\bunicode\b|\bencoding\b"), "P19": (_TEXT, None), "P17": (_TEXT, r"\bbytes\b"),
    "P66": (_TEXT, r"\bexception messages?\b"),
    "P62": (r"\braise\b[^.]*\bfrom\b|original exception|exception chain|chained exception", r"\bre-?rais\w*|\bwrap\w* (?:the )?exceptions?"),
    "P52": (r"display\.warning|warnings\.warn|\bprint\(", r"\bwarnings module\b|\bprint\w* (?:a )?warnings?\b"),
    "P04": (r"\bf-?strings?\b|python 2\.[67]|\bpy2\b|python2", r"\bpython 2\b"),
    "P53": (r"removal (?:version|date)|deprecation calls?|deprecated\(", None),
    "R01": (r"\bcache[sd]?\b[^.]*\bcop(?:y|ies)\b|\bcop(?:y|ies)\b[^.]*\bcache", r"\bcach\w*\b[^.]*\b(?:dict\w*|mapping\w*|mutat\w*)"),
    "G06": (r"os\.environ|getenv|\benvironment variables?\b", r"\benv vars?\b"),
    "M34": (r"missing_required_lib|optional (?:third.party )?(?:imports?|librar\w+|dependenc\w+)|\bHAS_[A-Z0-9_]+",
            r"\bimport errors?\b|\bImportError\b"),
    "M43": (_MARKUP, None), "M42": (_MARKUP, None), "M22": (_FQCN, r"\bcollection names?\b"), "D05": (_FQCN, None),
    "P23": (r"distutils|LooseVersion|StrictVersion|compat\.version", None), "M23": (r"no_log", r"\blog\w*\b[^.]*\b(?:secrets?|passwords?)\b|\b(?:secrets?|passwords?)\b[^.]*\blog\w*"),
    "T05": (r"\bCLI\b[^.]*integration tests?|integration tests?[^.]*\bCLI\b|\btest_cli\b.*?integration tests?", None),
    "M19": (r"type.?=.?['\"]?bool|\bchoices\b", r"\bbooleans?\b"), "M29": (r"type.?=.?['\"]?path|expanduser", r"home director"),
    "P55": (r"get_option|play_context|PlayContext|\bconstants\b", None), "R03": (_BIN, r"\bexecutables?\b"),
    "M27": (_BIN, r"\bexecutables?\b"), "D01": (r"code-block|code blocks?", None), "D07": (None, None),
    "M04": (r"copyright", r"\blicen[cs]e\b"), "M05": (r"copyright", r"\blicen[cs]e\b"), "M33": (_CHECK, None), "M54": (_CHECK, None),
    "D03": (r"sentence case|title case|\bheadings?\b", None), "D04": (r":ref:|docs\.ansible\.com", None), "M56": (r"seealso|see also", None),
    "G01": (r"base\.yml|version_added", _SETTING), "G02": (r"base\.yml", _SETTING), "G07": (r"base\.yml", _SETTING),
    "M15": (r"version_added", None), "M26": (r"run_command|subprocess|os\.system|Popen", None), "V06": (r"\bcolou?rs?\b|COLOR_", None),
    "V12": (r"one sentence per|description list", None),
    "T10": (r"include_tasks|import_tasks|['\"]include['\"]|\binclude (?:action|statement|task)s?\b|\binclude:", None),
    "M51": (r"elements\s*=|\belements\b", None), "P21": (r"six\.moves|urllib", None),
    "R04": (r"temporary files?|\btempfile\b|mkstemp|mkdtemp|\bclean.?up\b|\btmp ?dir\b", r"\btemp(?:orary)?\b|\btmp\b"),
    "G08": (r"jinja2.?native|null.?representation|deprecated in 2\.19", None), "M07": (r"coding: ?utf-8|shebang", None),
    "M10": (r"ANSIBLE_METADATA|metadata block", r"\bmetadata\b"), "M36": (r"__init__\.py|BOTMETA", None),
    "N04": (r"__init__\.py|BOTMETA|\bmaintainers?\b", None), "M55": (r"action_common_attributes|doc fragments?", r"\battributes\b"),
    "P31": (r"utcnow|utcfromtimestamp|timezone.?aware|naive datetime", r"\bdatetime\b|\btimezones?\b"), "P39": (r"\bverbosity\b", None),
    "P45": (r"module_utils\.basic import|re.?exports?|\bstring_types\b|\bPY3\b", None),
    "P47": (r"lookup plugins? (?:must |should )?return|returns? a list", None), "R02": (r"/proc\b|get_file_content", None),
    "P22": (r"collections\.abc|\bABCs?\b|compat module", None),
    "P36": (r"Templar[^.]*(?:internals|_loader|_available_variables)|_available_variables", r"\btemplar\b"),
    "P38": (r"_new_stdin|prompt_until", None), "P40": (r"get_deprecation_message|display\.deprecated", None),
    "T06": (r"import time|global (?:settings|state)|monkeypatch|patch(?:ed)? per test", None),
    "T01": (r"units\.compat\.mock|unittest\.mock|\bmock\b", None), "T04": (r"\baliases\b", None),
    "T09": (r"\bwith_\w+|\bloop:", None),
    "T11": (r"\bwarn\s*[=:]|\bwarn option\b|\bwarn (?:module )?param\w*|deprecated warn\b", r"\bwarn\b[^.]*\b(?:command|shell)\b|\b(?:command|shell)\b[^.]*\bwarn\b"),
    "T12": (r"\{\{|\}\}|bare (?:variables|vars)|jinja delimiters", r"\bconditionals?\b"),
    "T03": (r"remote_tmp_dir|output_dir|/tmp\b", None),
}


def _search(pattern: str | None, text: str) -> str | None:
    found = re.search(pattern, text, re.I) if pattern else None
    return found.group(0) if found else None


def screen_hits(text: str, ids: list[str] | None = None) -> list[tuple[str, str]]:
    """The scored entries whose practice a text names, with the words that matched."""
    return [(i, m) for i in (ids if ids is not None else SCREEN) for m in [_search(SCREEN.get(i, (None, None))[0], text)] if m]


def screen(pool: list[dict[str, Any]], scored: list[dict[str, Any]], others: list[dict[str, Any]] = ()) -> tuple[list, dict]:
    """Filler that names a scored entry's practice, or is too close in words to it (or to another candidate), is left out and
    listed; filler with a broader word of a scored entry is kept and listed as doubtful."""
    ids = [e["id"] for e in scored]
    kept, dropped, doubtful = [], [], []
    for item in pool:
        source = item.get("origin", {}).get("source")
        hit = screen_hits(item["text"], ids)
        if hit:
            dropped.append({"text": item["text"], "entry": hit[0][0], "why": "keyword", "match": hit[0][1], "source": source})
            continue
        score, near = max(((overlap(item["text"], e["text"]), e["id"]) for e in [*scored, *others]), default=(0.0, None))
        if score >= OVERLAP:
            dropped.append({"text": item["text"], "entry": near, "why": "overlap", "match": f"{score:.2f}", "source": source})
            continue
        soft = [(i, m) for i in ids for m in [_search(SCREEN.get(i, (None, None))[1], item["text"])] if m]
        if soft:
            doubtful.append({"text": item["text"], "entry": soft[0][0], "match": soft[0][1], "source": source})
        kept.append(item)
    return kept, {"pool": len(pool), "kept": len(kept), "dropped": dropped, "doubtful": doubtful}


# --- the entries ---------------------------------------------------------------------------------------------------------------

def scored_entries(candidates_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The kept candidates as entries; every one is a rule (origin kind), and the candidate's own kind (guide, review, ...) is
    kept as builder_kind."""
    return [{"id": c["id"], "text": c["text"], "scope": scope_of(c), "scored": True,
             "origin": {"source": "candidate", "kind": "rule", "builder_kind": c.get("kind"), "from": c.get("source"),
                        "builder_scope": c.get("scope"), "globs": c.get("globs")}}
            for c in candidates_doc["candidates"] if c.get("kept")]


def _interleaved(pool: list[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    """Each source shuffled with ``seed``, then interleaved so that every prefix keeps the pool's mix of sources."""
    by: dict[str, list] = {}
    for item in pool:
        by.setdefault(item["origin"]["source"], []).append(item)
    ranked = []
    for source, items in sorted(by.items()):
        random.Random(f"{seed}:{source}").shuffle(items)
        ranked += [((i + 0.5) / len(items), source, item) for i, item in enumerate(items)]
    return [item for _, _, item in sorted(ranked, key=lambda r: (r[0], r[1]))]


def pick_filler(pool: list[dict[str, Any]], total: int, seed: str = SEED, flagged: frozenset = frozenset(),
                max_flagged: int | None = None, rule_share: float | None = None) -> list[dict[str, Any]]:
    """``total`` filler entries in one fixed order, so that each smaller size holds the first of them: each source (changelog,
    review, guide) shuffled with ``seed``, then interleaved so that every prefix keeps the pool's mix of sources. At most
    ``max_flagged`` entries whose text is in ``flagged`` (the screen's doubtful ones) are taken, so a person reads every one used.
    With ``rule_share``, the first n entries hold round(n * rule_share) rules (origin kind "rule") for every n, the rest history."""
    taken = 0

    def usable(item: dict[str, Any]) -> bool:
        nonlocal taken
        if item["text"] in flagged:
            if max_flagged is not None and taken >= max_flagged:
                return False
            taken += 1
        return True

    if rule_share is None:
        picked = []
        for item in _interleaved(pool, seed):
            if usable(item):
                picked.append(dict(item))
                if len(picked) == total:
                    return picked
        raise ValueError(f"the raw material has only {len(picked)} usable filler entries, not {total}")
    streams = {kind: iter(_interleaved([i for i in pool if i["origin"].get("kind") == kind], seed)) for kind in ("rule", "history")}
    picked, count = [], {"rule": 0, "history": 0}
    while len(picked) < total:
        k = len(picked)
        kind = "rule" if int((k + 1) * rule_share + 0.5) > int(k * rule_share + 0.5) else "history"
        item = next((i for i in streams[kind] if usable(i)), None)
        if item is None:
            raise ValueError(f"the raw material has only {count[kind]} usable {kind} entries for a rule share of {rule_share} "
                             f"in {total} filler entries")
        picked.append(dict(item))
        count[kind] += 1
    return picked


def assign_kinds(pool: list[dict[str, Any]], labels: dict[str, dict] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every filler entry's kind, rule or history. Changelog items are history. Without labels a guide line is a rule and a review
    comment history. With labels (rule-labels.json, keyed by the entry's text) a guide line or review comment is a rule only when
    labelled so; a review comment that is not is history (a remark on one change); a guide line that is not, or has no label, is
    left out; any line labelled as restating or contradicting a scored entry is left out and listed."""
    kept, dropped = [], []
    for item in pool:
        source = item["origin"]["source"]
        label = (labels or {}).get(item["text"]) or {}
        if label.get("conflict"):
            dropped.append({"text": item["text"], "entry": label["conflict"], "why": "label", "match": "labelled", "source": source})
            continue
        if source in HISTORY_SOURCES:
            kind = "history"
        elif labels is None:
            kind = "rule" if source == "guide" else "history"
        else:
            if label.get("rule"):
                kind = "rule"
            elif source == "review":
                kind = "history"
            else:
                dropped.append({"text": item["text"], "entry": None, "why": "not a rule" if label else "no label", "match": "",
                                "source": source})
                continue
        kept.append({**item, "origin": {**item["origin"], "kind": kind}})
    return kept, dropped


def rule_candidates(candidates_doc: dict[str, Any], raw_dir: Path, project: str = "ansible") -> list[dict[str, Any]]:
    """The lines two labellers read for the rule build: every guide line and every review comment that instructs (a modal, please,
    instead), after the screen; Ansible's changelog items are history and are not read (its keyword screen covers them). Open
    Library has no keyword screen, so every line is read: its pull request titles (kind "history": only a tie to a scored entry is
    asked) and all its review comments (kind "rule?")."""
    scored = scored_entries(candidates_doc)
    others = [{"id": c["id"], "text": c["text"]} for c in candidates_doc["candidates"] if not c.get("kept")]
    pool, _ = screen(raw_filler(raw_dir, rule_sources=True, project=project), scored, others)
    out = []
    for item in pool:
        origin = item["origin"]
        where = origin.get("file") or origin.get("path") or (f"PR {origin.get('pr')}" if origin.get("pr") else "")
        if project == "openlibrary":
            out.append({"text": item["text"], "source": origin["source"], "where": where,
                        "kind": "history" if origin["source"] in HISTORY_SOURCES else "rule?"})
        elif origin["source"] == "guide" or (origin["source"] == "review" and _REVIEW_INSTRUCTS.search(str(origin.get("raw") or ""))):
            out.append({"text": item["text"], "source": origin["source"], "where": where})
    return out


def _order(seed: str, entry_id: str) -> str:
    return hashlib.sha256(f"{seed}:{entry_id}".encode()).hexdigest()


def task_table(candidates_doc: dict[str, Any], order: list[str], extra: dict[str, Any]) -> list[dict[str, Any]]:
    """Per task, in the session's order: the development version at its base, the scored entries that hold there, and those with a
    chance (they hold and their check is not None on the task's reference change, fix and tests: the builder's trigger_tasks).
    A task the builder did not cover comes from ``extra`` (notes/next-tests/bench/extra_task.py)."""
    meta = {t["id"]: t for t in candidates_doc["meta"]["tasks"]}
    kept = [c for c in candidates_doc["candidates"] if c.get("kept")]
    rows = []
    for position, tid in enumerate(order, start=1):
        if tid in meta:
            idx = meta[tid]["idx"]
            holds = [c["id"] for c in kept if idx in c["valid_tasks"]]
            chance = [c["id"] for c in kept if idx in c["valid_tasks"] and idx in c["trigger_tasks"]]
            rows.append({"id": tid, "position": position, "version": meta[tid]["version"], "holds": holds, "chance": chance,
                         "source": "candidates.json"})
        elif tid in extra:
            per = extra[tid]["entries"]
            holds = [c["id"] for c in kept if (per.get(c["id"]) or {}).get("valid")]
            chance = [c["id"] for c in kept if (per.get(c["id"]) or {}).get("valid") and per[c["id"]].get("gold") is not None]
            rows.append({"id": tid, "position": position, "version": extra[tid]["version"], "holds": holds, "chance": chance,
                         "source": "extra-tasks.json"})
        else:
            raise ValueError(f"no chances for task {tid}: it is in neither candidates.json nor the extra tasks")
    return rows


def scope_counts(entries: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per part of the repository (scope_group), how many scored and filler entries are scoped to it."""
    out: dict[str, dict[str, int]] = {}
    for entry in entries:
        row = out.setdefault(scope_group(entry["scope"]), {"scored": 0, "filler": 0})
        row["scored" if entry.get("scored") else "filler"] += 1
    return dict(sorted(out.items()))


DOUBTFUL_MAX = 60


def doubtful_markdown(doubtful: list[dict[str, Any]], scored: list[dict[str, Any]], cap: int = DOUBTFUL_MAX) -> str:
    """The filler entries kept although they share a broader word with a scored entry, each beside that entry, for a person to read."""
    texts = {e["id"]: e["text"] for e in scored}
    cell = lambda s: str(s).replace("|", "\\|")  # noqa: E731
    lines = ["# Filler entries to read beside the scored entry they may touch", "",
             f"{len(doubtful)} filler entries in the largest size share a broader word with a scored entry (the screen keeps them; "
             "it leaves out filler that names a scored entry's practice). Does any of them contradict the scored entry, or say the "
             "same thing? If so, it should be left out.", "",
             "| Filler | Its text | Its scope | Scored | The scored entry's text | Shared words |", "|---|---|---|---|---|---|"]
    for d in doubtful[:cap]:
        lines.append(f"| {d.get('id', '')} | {cell(d['text'])} | {cell(d.get('scope') or 'whole project')} | {d['entry']} | "
                     f"{cell(texts.get(d['entry'], ''))} | {cell(d['match'])} |")
    if len(doubtful) > cap:
        lines += ["", f"{len(doubtful) - cap} more are not shown (the list is cut at {cap})."]
    return "\n".join(lines) + "\n"


def build_entries(candidates_doc: dict[str, Any], raw_dir: Path, order: list[str], extra: dict[str, Any], *, tree: list[str],
                  sizes: tuple[int, ...] = SIZES, seed: str = SEED, labels: dict[str, dict] | None = None,
                  rule_share: float | None = None, rule_sources: bool = False, project: str = "ansible") -> dict[str, Any]:
    """Every size's entries (the same scored entries; the first filler of one fixed list), the task table, the screen and the
    scope counts. ``tree``: the repository's files at the base commits, which the filler's scopes are mapped to. The rule build
    (``rule_sources``, ``labels``, ``rule_share``) adds the rule sources, takes each line's kind from the labels and keeps the
    share of rules in the filler of every size."""
    index = tree_index(tree)
    scored = scored_entries(candidates_doc)
    others = [{"id": c["id"], "text": c["text"]} for c in candidates_doc["candidates"] if not c.get("kept")]
    pool = [{**item, "scope": filler_scope(item, index, project)} for item in raw_filler(raw_dir, rule_sources=rule_sources, project=project)]
    pool, report = screen(pool, scored, others)
    pool, left_out = assign_kinds(pool, labels)
    report = {**report, "kept": len(pool), "dropped": report["dropped"] + left_out}
    filler = pick_filler(pool, max(sizes) - len(scored), seed, frozenset(d["text"] for d in report["doubtful"]), DOUBTFUL_MAX,
                         rule_share=rule_share)
    as_entry = [{"id": f"Z{number:04d}", "text": f["text"], "scope": f["scope"], "scored": False,
                 "origin": {**f["origin"], "scope_rule": EDIT_SCOPE}} for number, f in enumerate(filler, start=1)]
    out = {size: sorted(scored + as_entry[:size - len(scored)], key=lambda e: _order(seed, e["id"])) for size in sizes}
    used = {e["text"]: e for e in as_entry}
    report = {**report, "doubtful_used": [{**d, "id": used[d["text"]]["id"], "scope": used[d["text"]]["scope"]}
                                          for d in report["doubtful"] if d["text"] in used]}
    return {"seed": seed, "sizes": out, "tasks": task_table(candidates_doc, order, extra), "screen": report,
            "scope_counts": {size: scope_counts(entries) for size, entries in out.items()},
            "filler": {"sources": dict(Counter(e["origin"]["source"] for e in as_entry)), "count": len(as_entry),
                       "whole_project": sum(1 for e in as_entry if not e["scope"]), "scopes": len({e["scope"] for e in as_entry}),
                       "kinds": {size: {kind: sum(1 for e in entries if not e["scored"] and e["origin"]["kind"] == kind)
                                        for kind in ("rule", "history")} for size, entries in out.items()},
                       "rule_share": rule_share}}


# --- the setups ----------------------------------------------------------------------------------------------------------------

def _sections(entries: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    by: dict[str, list] = {}
    for e in entries:
        by.setdefault(e["scope"], []).append(e)
    return [("", by.pop("", [])), *sorted(by.items())]


def _heading(scope: str) -> str:
    return WHOLE if not scope else "Applies to " + ", ".join(scope.split("|"))


def _block(scope: str, rows: list[dict[str, Any]]) -> str:
    return f"## {_heading(scope)}\n\n" + "".join(f"- {e['text']}\n" for e in rows) + "\n"


def flat_markdown(entries: list[dict[str, Any]]) -> str:
    """Every entry in one CLAUDE.md, the whole project's first, then each scope under its own heading."""
    return "# Project memory\n\n" + "".join(_block(scope, rows) for scope, rows in _sections(entries) if rows)


def rule_file(scope: str) -> str:
    return f".claude/rules/{slug(scope)}.md"


def ccbest_files(entries: list[dict[str, Any]]) -> dict[str, str]:
    sections = _sections(entries)
    files = {"CLAUDE.md": "# Project memory\n\n" + (_block("", sections[0][1]) if sections[0][1] else "")}
    for scope, rows in sections[1:]:
        front = "---\npaths:\n" + "".join(f'  - "{g}"\n' for g in scope.split("|")) + "---\n\n"
        files[rule_file(scope)] = front + _block(scope, rows)
    return files


def entry_kind(entry: dict[str, Any]) -> str:
    """An entry's kind, rule or history: its origin's (the rule build), a store index row's entry_kind, else a scored entry is a
    rule and filler is history."""
    kind = entry.get("entry_kind") or (entry.get("origin") or {}).get("kind")
    return kind if kind in ("rule", "history") else ("rule" if entry.get("scored") else "history")


def setup_files(setup: str, entries: list[dict[str, Any]]) -> dict[str, str]:
    """The files a setup places in the project before task 1 (relative paths); none, push and ceiling place none."""
    if setup == "flat":
        return {"CLAUDE.md": flat_markdown(entries)}
    if setup == "ccbest":
        return ccbest_files(entries)
    if setup == "search":
        return {"CLAUDE.md": POINTER.format(n=len(entries)) + "\n"}
    if setup == "pushrules":
        return {"CLAUDE.md": flat_markdown(_wide_rules(entries))}
    if setup in ("none", "push", "ceiling"):
        return {}
    raise ValueError(f"unknown setup {setup!r}; the setups are {', '.join(SETUPS)}")


def _wide_rules(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entries if not e["scope"] and entry_kind(e) == "rule"]


def manifest(entries: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    """Per setup, which entries each of its files holds (in the entries' order): the scorer's key to the load log."""
    out: dict[str, dict[str, list[str]]] = {}
    for setup in SETUPS:
        files = setup_files(setup, entries)
        if setup == "flat":
            out[setup] = {"CLAUDE.md": [e["id"] for e in entries]}
        elif setup == "ccbest":
            out[setup] = {name: [e["id"] for e in entries if (rule_file(e["scope"]) if e["scope"] else "CLAUDE.md") == name] for name in files}
        elif setup == "pushrules":
            out[setup] = {"CLAUDE.md": [e["id"] for e in _wide_rules(entries)]}
        else:
            out[setup] = {name: [] for name in files}
    return out


def build_bench_store(entries: list[dict[str, Any]], folder: Path) -> list[dict[str, Any]]:
    """The git store (taste.memstore, GitPython) with one commit per entry, and its index (index.json beside it), which the memory
    service answers from: kind "entry", the entry's id and scope."""
    from studies.claude_code.git_memory import BRANCH, SESSION
    from taste.memstore import CommitHeader, Store
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    store = Store.open(folder / "repo", SESSION)
    index = []
    try:
        branch = store.branch(BRANCH, producer="claude-code-study")
        for number, entry in enumerate(entries):
            rel = store_path(entry)
            branch.write(rel, entry["text"] + "\n")
            words = ("whole project",) if not entry["scope"] else ("scoped", *entry["scope"].split("|"))
            state = branch.checkpoint("project memory: entry", header=CommitHeader(what=entry["text"][:200], keywords=words))
            index.append({"id": number, "entry_id": entry["id"], "kind": "entry", "entry_kind": entry_kind(entry), "scope": entry["scope"],
                          "file": "", "tests": "", "text": entry["text"], "path": rel, "state": state.id})
    finally:
        store.close()
    (folder / "index.json").write_text(json.dumps(index) + "\n")
    return index


def write_setups(entries: list[dict[str, Any]], tasks: list[dict[str, Any]], out: Path, *, size: int, store: bool = False) -> dict:
    """One size's folder: entries.json, tasks.json, manifest.json, the file setups' folders (flat/, ccbest/, search/), and with
    ``store`` the git store (git/) that search and push use."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "entries.json").write_text(json.dumps({"size": size, "entries": entries}, indent=1) + "\n")
    (out / "tasks.json").write_text(json.dumps({"tasks": tasks}, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest(entries), indent=1) + "\n")
    for setup in FILE_SETUPS:
        if (out / setup).exists():
            shutil.rmtree(out / setup)
        for rel, text in setup_files(setup, entries).items():
            (out / setup / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / setup / rel).write_text(text)
    if store:
        if (out / "git").exists():
            raise RuntimeError(f"{out / 'git'} exists: a store is built once")
        build_bench_store(entries, out / "git")
    ccbest = setup_files("ccbest", entries)
    return {"size": size, "entries": len(entries), "flat_chars": len(flat_markdown(entries)), "ccbest_claude_md_chars": len(ccbest["CLAUDE.md"]),
            "ccbest_rule_files": len(ccbest) - 1, "store": store}


def load_bench(folder: Path) -> dict[str, Any]:
    folder = Path(folder)
    if not (folder / "entries.json").exists() or not (folder / "tasks.json").exists():
        raise ValueError(f"{folder} is not a built size of the benchmark (bench_memory build)")
    entries = json.loads((folder / "entries.json").read_text())
    tasks = json.loads((folder / "tasks.json").read_text())["tasks"]
    found = folder / "manifest.json"
    return {"folder": folder, "size": entries["size"], "entries": entries["entries"], "tasks": {t["id"]: t for t in tasks},
            "manifest": json.loads(found.read_text()) if found.exists() else manifest(entries["entries"])}


# --- what is delivered ---------------------------------------------------------------------------------------------------------

def ceiling_for(task: dict[str, Any], entries: list[dict[str, Any]]) -> tuple[list, list]:
    """The scored entries with a chance in this task, in the memory's order: (restated, left out by the cap)."""
    chance = set(task.get("chance") or ())
    chosen = [e for e in entries if e.get("scored") and e["id"] in chance]
    return chosen[:CEILING_MAX], chosen[CEILING_MAX:]


def ceiling_head(chosen: list[dict[str, Any]]) -> str | None:
    if not chosen:
        return None
    return CEILING_HEAD + "\n" + "\n".join(f"- {e['text']}" for e in chosen)


def _entries_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("kind", "entry") == "entry"]


def top_project_wide(rows: list[dict[str, Any]], text: str, k: int = PUSH_TOP_K, kind: str | None = None) -> list[dict[str, Any]]:
    """The ``k`` whole-project entries that best match ``text``, by the store's own BM25 (tokens, Porter stems, k1 1.5, b 0.75)
    over the whole-project entries' texts; only entries that share a word with the text are ranked. ``kind``: of that kind only."""
    wide = [r for r in _entries_only(rows) if not r.get("scope") and (kind is None or entry_kind(r) == kind)]
    if not wide or not str(text).strip():
        return []
    kw = _keyword()
    index = kw.Bm25()
    for row in wide:
        index.add(kw.tokens(row["text"]))
    return [wide[doc] for doc, _ in index.rank(kw.tokens(text), limit=k)]


def scoped_for(rows: list[dict[str, Any]], paths: list[str]) -> list[dict[str, Any]]:
    """The scoped entries whose scope covers one of the touched paths, in the memory's order."""
    clean = [p for p in (_clean_path(p) for p in paths) if p]
    return [r for r in _entries_only(rows) if r.get("scope") and any(covers(r["scope"], p) for p in clean)]


def scoped_top(rows: list[dict[str, Any]], path: str, text: str, k: int | None = PUSH_SCOPED_K,
               kind: str | None = None) -> list[dict[str, Any]]:
    """The ``k`` scoped entries covering ``path`` that best match the task's text and the path, by the store's own BM25 over those
    entries; entries that share no word with them come after, in the memory's order. ``k`` None: all of them; ``kind``: of that
    kind only."""
    path = _clean_path(path)
    found = [r for r in _entries_only(rows) if r.get("scope") and path and covers(r["scope"], path)
             and (kind is None or entry_kind(r) == kind)]
    if not found:
        return []
    kw = _keyword()
    index = kw.Bm25()
    for row in found:
        index.add(kw.tokens(row["text"]))
    ranked = [doc for doc, _ in index.rank(kw.tokens(f"{text} {path}"))]
    rest = [doc for doc in range(len(found)) if doc not in set(ranked)]
    return [found[doc] for doc in (ranked + rest)[:k]]


def push_rules_scoped(rows: list[dict[str, Any]], paths: list[str], text: str, k: int = PUSH_SCOPED_K) -> list[dict[str, Any]]:
    """The push-rules selection for the paths just touched: per path, every rule scoped to it (best matches first) and its ``k``
    best history entries; in the order the paths came, each entry once."""
    out, seen = [], set()
    for path in paths:
        for row in scoped_top(rows, path, text, None, "rule") + scoped_top(rows, path, text, k, "history"):
            key = row.get("entry_id", row["id"])
            if key not in seen:
                seen.add(key)
                out.append(row)
    return out


def push_scoped(rows: list[dict[str, Any]], paths: list[str], text: str, k: int = PUSH_SCOPED_K) -> list[dict[str, Any]]:
    """Each path's selection (scoped_top), in the order the paths came, each entry once."""
    out, seen = [], set()
    for path in paths:
        for row in scoped_top(rows, path, text, k):
            key = row.get("entry_id", row["id"])
            if key not in seen:
                seen.add(key)
                out.append(row)
    return out


def answer(rows: list[dict[str, Any]], request: dict[str, Any]) -> dict[str, Any]:
    """The memory service's answer to the push hook (git_memory.Memory.handle, and the dry run): bench_top, the task's best
    whole-project entries; bench_for, the selection for the paths just touched."""
    if request.get("op") == "bench_top":
        found = top_project_wide(rows, str(request.get("text") or ""), int(request.get("k") or PUSH_TOP_K), request.get("kind"))
    elif request.get("rules"):  # push-rules: every rule for the paths, and their best history
        found = push_rules_scoped(rows, list(request.get("paths") or []), str(request.get("text") or ""),
                                  int(request.get("k") or PUSH_SCOPED_K))
    else:
        found = push_scoped(rows, list(request.get("paths") or []), str(request.get("text") or ""), int(request.get("k") or PUSH_SCOPED_K))
    return {"entries": [{"id": r.get("entry_id", r["id"]), "text": r["text"]} for r in found]}


# --- the offline scorer --------------------------------------------------------------------------------------------------------

def load_checks(path: Path) -> dict[str, Callable]:
    """``check(diff_text, ctx)`` per entry id, from a checks file with an ENTRIES list (notes/next-tests/ansible-entries/checks.py)."""
    spec = importlib.util.spec_from_file_location(f"bench_checks_{abs(hash(str(path)))}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return {e["id"]: e["check"] for e in module.ENTRIES}


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _result_text(content: Any) -> str:
    raw = content if isinstance(content, str) else "\n".join(
        c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")
    try:
        decoded = "\n".join(_strings(json.loads(raw)))
    except ValueError:
        decoded = ""
    return raw + "\n" + decoded


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _jsonl(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def round_windows(stream: Path) -> dict[str, dict[str, Any]] | None:
    """Per round, from the runner's stream: its start and end (epoch seconds), its message, and what the memory tools returned."""
    events = _jsonl(stream)
    if events is None:
        return None
    windows: dict[str, dict[str, Any]] = {}
    current, uses = None, {}
    for event in events:
        kind = event.get("type")
        if kind == "study_turn":
            current = event.get("turn")
            windows[current] = {"start": _epoch(event["time"]), "end": None, "prompt": event.get("prompt") or "", "tools": []}
        elif kind == "study_call_end" and event.get("turn") in windows:
            windows[event["turn"]]["end"] = _epoch(event["time"])
        elif current and kind in ("assistant", "user"):
            for block in (event.get("message") or {}).get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use" and str(block.get("name", "")).startswith("mcp__memory__"):
                    uses[block.get("id")] = current
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in uses:
                    windows[uses[block["tool_use_id"]]]["tools"].append(_result_text(block.get("content")))
    starts = sorted((w["start"], r) for r, w in windows.items())
    for (_, rid), following in zip(starts, [*starts[1:], (float("inf"), None)], strict=True):
        if windows[rid]["end"] is None:
            windows[rid]["end"] = following[0]
    return windows


def _rel(path: str) -> str:
    return _clean_path(path)


def context_views(setup: str, rounds: list[dict[str, Any]], windows: dict | None, loads: list | None, deliveries: list | None,
                  files: dict[str, list[str]], entries: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Per round and scored entry: "yes" when the entry's text was in front of Claude during the task (loaded, delivered, restated
    or returned by a memory tool in it, or before it and not compacted away since), "no" when the logs show it was not, "unknown"
    when the log that would tell is missing or a compaction's time cannot be placed."""
    ids = [e["id"] for e in entries if e.get("scored")]
    order = [r["round"] for r in rounds]
    if setup == "none":
        return {r: {i: "no" for i in ids} for r in order}
    if windows is None:
        return {r: {i: "unknown" for i in ids} for r in order}
    counts = {r["round"]: int(r.get("compactions") or 0) for r in rounds}
    adds: dict[str, list[tuple[str, float, str]]] = {i: [] for i in ids}  # (how, when, round)
    compacts: list[float] = []

    def round_of(t: float) -> str | None:
        found = [r for r in order if r in windows and windows[r]["start"] <= t]
        return found[-1] if found else None
    for load in loads or []:
        t = float(load.get("time") or 0)
        if load.get("load_reason") == "compact":
            compacts.append(t - 1e-6)
        for i in files.get(_rel(load.get("file_path") or ""), []):
            if i in adds:
                adds[i].append(("log", t, round_of(t)))
    for d in deliveries or []:
        t = float(d.get("time") or 0)
        if d.get("mode") == "compact":
            compacts.append(t - 1e-6)
        for i in d.get("entry_ids") or []:
            if i in adds:
                adds[i].append(("log", t, round_of(t)))
    texts = {e["id"]: _norm(e["text"]) for e in entries}
    paths = {e["id"]: store_path(e) for e in entries}
    for rid in order:
        w = windows.get(rid)
        if w is None:
            continue
        prompt, tools = _norm(w["prompt"]), "\n".join(w["tools"])
        low = _norm(tools)
        for i in ids:
            if texts[i] in prompt:
                adds[i].append(("prompt", w["start"], rid))
            if tools and (texts[i] in low or paths[i] in tools):
                adds[i].append(("tool", w["start"], rid))
    clustered: list[float] = []
    for t in sorted(compacts):
        if not clustered or t - clustered[-1] > 5:
            clustered.append(t)
    timed = len(clustered) >= sum(counts.values())
    needs = (setup in ("push", "pushrules") and deliveries is None) or (bool(files) and loads is None)

    def between(a: float, b: float) -> bool:
        return any(a < t < b for t in clustered)

    def view(i: str, k: int) -> str:
        rid, w = order[k], windows.get(order[k])
        if w is None:
            return "unknown"
        mine = [a for a in adds[i] if (a[0] == "log" and w["start"] <= a[1] <= w["end"]) or (a[0] != "log" and a[2] == rid)]
        if mine:
            return "yes"
        earlier = [a for a in adds[i] if a[2] in order[:k] and (a[0] != "log" or a[1] < w["start"])]
        if not earlier:
            return "unknown" if needs else "no"
        how, t, j = max(earlier, key=lambda a: (order.index(a[2]), a[1]))
        later = sum(counts.get(r, 0) for r in order[order.index(j) + 1:k])
        if how == "tool":  # some time in round j: a compaction in round j cannot be placed against it
            if later or (timed and between(windows[j]["end"], w["start"])):
                return "no"
            return "unknown" if counts.get(j, 0) else "yes"
        if timed:
            return "no" if between(t, w["start"]) else "yes"
        if later:
            return "no"
        if how == "prompt":  # at round j's start: any compaction in round j came after it
            return "no" if counts.get(j, 0) else "yes"
        return "unknown" if counts.get(j, 0) else "yes"
    return {rid: {i: view(i, k) for i in ids} for k, rid in enumerate(order)}


def score_session(run: Path, checks: dict[str, Callable]) -> list[dict[str, Any]]:
    """For a finished session folder: each scored entry's check on each round's saved patch (followed, broken, no_chance; an entry
    that does not hold at the task's base has no chance), and whether the entry was in front of Claude in that task."""
    run = Path(run)
    record = json.loads((run / "series.json").read_text())
    setup, size = record["arm"], record["bench"]["size"]
    entries = json.loads((run / "bench" / "entries.json").read_text())["entries"]
    tasks = {t["id"]: t for t in json.loads((run / "bench" / "tasks.json").read_text())["tasks"]}
    files = json.loads((run / "bench" / "manifest.json").read_text()).get(setup, {})
    scored = [e for e in entries if e.get("scored")]
    missing = [e["id"] for e in scored if e["id"] not in checks]
    if missing:
        raise ValueError(f"no check for scored entries {missing}")
    rounds = [r for r in record["rounds"] if (run / "patches" / f"{r['round']}.diff").exists()]
    views = context_views(setup, record["rounds"], round_windows(run / "stream.jsonl"), _jsonl(run / "loads" / "instructions.jsonl"),
                          _jsonl(run / "memory" / "deliveries.jsonl"), files, entries)
    rows = []
    for row in rounds:
        diff = (run / "patches" / f"{row['round']}.diff").read_text(errors="replace")
        task = tasks.get(row["task"])
        for entry in scored:
            holds = None if task is None else entry["id"] in task["holds"]
            error = None
            got = None
            if holds is not False:
                try:
                    got = checks[entry["id"]](diff, {"version": task["version"]} if task else None)
                except Exception as failure:  # a check that cannot read a patch gives no chance, and says why
                    error = f"{type(failure).__name__}: {failure}"[:200]
            rows.append({"setup": setup, "size": size, "task": row["task"], "round": row["round"], "entry_id": entry["id"],
                         "result": "no_chance" if got is None else "followed" if got else "broken", "holds": holds,
                         "in_context": views[row["round"]][entry["id"]], **({"error": error} if error else {})})
    return rows


# --- the real task texts ------------------------------------------------------------------------------------------------------

TASK_PREAMBLE = ("A code repository is available in the `/app` directory. Your task is to implement the changes necessary to satisfy "
                 "the following Pull Request (PR) description:\n\n")
TASK_CONSTRAINT = ("Do not reference, look up, or copy existing solutions, external PRs, or online workarounds. The implementation must "
                   "be entirely your own independent work.")
ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "ScaleAI/SWE-bench_Pro"
TASK_FIELDS = ("instance_id", "base_commit", "problem_statement", "requirements", "interface", "patch", "test_patch")


def task_message(row: dict[str, Any]) -> str:
    """The task's message as the runner sends it: the benchmark's own words around the problem statement, requirements and new
    interfaces (checked against 26 saved real messages, 3 of them Ansible: the same words, 17 byte for byte; some real ones have an extra blank line, which no word
    count or BM25 ranking sees)."""
    parts = [str(row["problem_statement"]).strip()]
    if str(row.get("requirements") or "").strip():
        parts.append("## Requirements\n" + str(row["requirements"]).strip())
    if str(row.get("interface") or "").strip():
        parts.append("## New Interfaces\n" + str(row["interface"]).strip())
    return TASK_PREAMBLE + "<pr_description>\n" + "\n\n".join(parts) + "\n</pr_description>\n\nConstraints:\n* " + TASK_CONSTRAINT


def _open(url: str, timeout: float = 60):
    import urllib.request
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"}), timeout=timeout)


def fetch_rows(ids: list[str], *, opener: Callable | None = None, config: str = "default", page: int = 100) -> dict[str, dict]:
    """The dataset rows of ``ids`` from the public datasets-server rows API, page by page; a row with a cut cell is refused."""
    import urllib.parse
    opener, want, found, offset, total = opener or _open, set(ids), {}, 0, None
    while want - set(found) and (total is None or offset < total):
        url = f"{ROWS_API}?dataset={urllib.parse.quote(DATASET, safe='')}&config={config}&split=test&offset={offset}&length={page}"
        reply = json.loads(opener(url, timeout=60).read())
        total = reply["num_rows_total"]
        for item in reply["rows"]:
            row = item["row"]
            if row.get("instance_id") in want:
                cut = [c for c in item.get("truncated_cells") or [] if c in TASK_FIELDS]
                if cut:
                    raise ValueError(f"{row['instance_id']}: the rows API cut short {cut}")
                found[row["instance_id"]] = {k: row.get(k) for k in TASK_FIELDS}
        offset += page
    missing = sorted(want - set(found))
    if missing:
        raise ValueError(f"not in the dataset: {missing}")
    return found


def write_task_folders(rows: dict[str, dict], order: list[str], out: Path) -> list[Path]:
    """Task folders the runner can load without Docker: the real message, the reference fix and tests, a placeholder image."""
    folders = []
    for tid in order:
        row, folder = rows[tid], Path(out) / tid
        for sub in ("environment", "solution"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        (folder / "instruction.md").write_text(task_message(row) + "\n")
        (folder / "environment" / "Dockerfile").write_text(f"FROM dryrun.invalid/standin:{tid[-12:]}\n")
        (folder / "solution" / "gold_patch.diff").write_text(row.get("patch") or "")
        (folder / "solution" / "test_patch.diff").write_text(row.get("test_patch") or "")
        folders.append(folder)
    return folders


# --- the print-only dry run ----------------------------------------------------------------------------------------------------

def _tokens(chars: float) -> int:
    return round(chars / CHARS_PER_TOKEN)


AT_START = {"none": "nothing; auto memory off", "flat": "CLAUDE.md with all {n} entries",
            "ccbest": "CLAUDE.md with the {w} whole-project entries; each rule file loads when Claude opens a matching file",
            "search": "CLAUDE.md with one pointer line", "push": "nothing; the hook adds entries with each task's message",
            "ceiling": "nothing; the restated entries come with each task's message",
            "pushrules": "CLAUDE.md with the {r} whole-project rules; the hook adds history with each task's message"}


def simulate_push(entries: list[dict[str, Any]], message: str, paths: list[str], rules: bool = False) -> dict[str, Any]:
    """One task of the push setup, run through the real hook with the service's own answers: the task's message, a Read of each
    path in turn, then a compaction. Returns each printed output's length, the characters given before the compaction, the entry
    ids delivered, and how many entries the cap dropped. ``rules``: the push-rules setup (its hook's rules mode), with further tool
    calls that touch no file until nothing is owed (at most 20)."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="bench-push-") as folder:
        memory = Path(folder)

        def asker(_, request, timeout=30):
            return answer(entries, request)
        outputs = [push_hook.run("prompt", {"session_id": "dry", "prompt": message}, memory, asker, rules=rules)]
        outputs += [push_hook.run("post", {"session_id": "dry", "tool_name": "Read", "tool_input": {"file_path": f"/app/{path}"}}, memory,
                                  asker, rules=rules) for path in paths]
        for _ in range(20 if rules else 0):
            outputs.append(push_hook.run("post", {"session_id": "dry", "tool_name": "Bash", "tool_input": {"command": "true"}}, memory,
                                         asker, rules=True))
            if not outputs[-1]:
                break
        compact = push_hook.run("compact", {"session_id": "dry", "source": "compact"}, memory, asker, rules=rules)
        log = _jsonl(memory / "deliveries.jsonl") or []
    errors = [d["error"] for d in log if "error" in d]
    if errors:
        raise RuntimeError(f"the push hook failed in the dry run: {errors[0]}")
    given = [d for d in log if d["mode"] != "compact"]
    return {"top": next(d for d in log if d["mode"] == "prompt")["entry_ids"], "delivered": {i for d in given for i in d["entry_ids"]},
            "scoped": [i for d in given if d["mode"] == "post" for i in d["entry_ids"]], "chars": sum(d["chars"] for d in given),
            "top_chars": given[0]["chars"], "largest": max(len(o) for o in [*outputs, compact]), "compact": len(compact),
            "dropped": sum(d.get("dropped", 0) for d in log), "owed": max((d.get("owed", 0) for d in given), default=0)}


def _diff_paths(folder: Path, name: str) -> list[str]:
    from studies.claude_code import swe_series as s
    found = folder / "solution" / name
    return s.patch_paths(found.read_text(errors="replace")) if found.exists() else []


def dry_run(bench_root: Path, task_folders: list[Path], *, claude_binary: Path, code: Path, model: str = "claude-sonnet-5-5",
            window: int = 100_000) -> str:
    """Print-only: per size and setup, what is in context at session start (characters and estimated tokens), the runner's own plan
    (no model call, no container), what the ceiling restates, what push gives each task through its real hook (the task's message,
    then a Read of each file the reference fix and its tests change), ccbest's rule files those files load, push's recall of the
    ceiling's entries, the largest hook output against Claude Code's cap, and the file sizes against its per-file limit."""
    from studies.claude_code import swe_series as s
    bench_root = Path(bench_root)
    sizes = sorted(int(p.name.split("-", 1)[1]) for p in bench_root.glob("size-*") if (p / "entries.json").exists())
    tasks = [s.load_task(f) for f in task_folders]
    fixes = {t.id: _diff_paths(t.folder, "gold_patch.diff") for t in tasks}
    touched = {t.id: list(dict.fromkeys(fixes[t.id] + _diff_paths(t.folder, "test_patch.diff"))) for t in tasks}
    start: dict[tuple[str, int], int] = {}
    added: dict[tuple[str, int], int] = {}
    largest: dict[tuple[str, int], int | None] = {}
    files_at: dict[tuple[str, int], int] = {}
    recall: dict[tuple[str, int], tuple[int, int, int]] = {}
    flags: list[str] = []
    sections: list[str] = []
    for size in sizes:
        bench = load_bench(bench_root / f"size-{size}")
        entries = bench["entries"]
        wide = sum(1 for e in entries if not e["scope"])
        for setup in SETUPS:
            hits = hits_fix = wanted = 0
            files = setup_files(setup, entries)
            first = len(files.get("CLAUDE.md", ""))
            start[(setup, size)] = _tokens(first)
            largest[(setup, size)] = None
            plan = s.plan_series(setup, list(task_folders), bench_root / "plans" / f"size-{size}" / setup, model=model,
                                 claude_binary=claude_binary, sessions=(1,), ruleset="bench", memory=bench["folder"], code=code, window=window)
            sessions = sum(r.new_session for r in plan.rounds)
            lines = [f"== size {size}, setup {setup} ==",
                     f"at session start: {first} chars, {_tokens(first)} tokens ({AT_START[setup].format(n=len(entries), w=wide, r=len(_wide_rules(entries)))})",
                     f"plan: {len(plan.rounds)} rounds, {'one session' if sessions == 1 else f'{sessions} sessions'}, window {plan.window}, "
                     f"model {plan.model}, effort unset, auto memory {'off' if setup == 'none' else 'on'}"]
            rules = {k: v for k, v in files.items() if k.startswith(".claude/rules/")}
            scopes = {rule_file(e["scope"]): e["scope"] for e in entries if e["scope"]}
            if setup == "flat":
                files_at[("flat CLAUDE.md", size)] = first
            if setup == "pushrules":
                files_at[("pushrules CLAUDE.md", size)] = first
            if setup == "ccbest":
                files_at[("ccbest CLAUDE.md", size)] = first
                files_at[("ccbest largest rule file", size)] = max(map(len, rules.values()), default=0)
                lines.append(f"rule files: {len(rules)} (largest {files_at[('ccbest largest rule file', size)]} chars, "
                             f"all {sum(map(len, rules.values()))} chars)")
            per_task = []
            for round_, task in zip(plan.rounds, tasks, strict=True):
                row = bench["tasks"][task.id]
                label = f"{round_.number:2d} {task.short}"
                paths = touched[task.id]
                if setup == "ceiling":
                    chosen, dropped = ceiling_for(row, entries)
                    head = ceiling_head(chosen) or ""
                    if round_.prompt != (f"{head}\n\n{task.instruction}" if head else task.instruction):
                        raise AssertionError(f"the runner's message for {task.id} is not the ceiling's head and the task")
                    per_task.append(len(head))
                    lines.append(f"{label}: ceiling restates {len(chosen)} ({', '.join(e['id'] for e in chosen)}), {len(head)} chars, "
                                 f"{_tokens(len(head))} tokens" + (f"; {len(dropped)} left out by the cap" if dropped else ""))
                elif setup in ("push", "pushrules"):
                    if round_.prompt != task.instruction:
                        raise AssertionError(f"the runner's message for {task.id} is not the task's own text")
                    got = simulate_push(entries, round_.prompt, paths, rules=setup == "pushrules")
                    fix_only = simulate_push(entries, round_.prompt, fixes[task.id], rules=setup == "pushrules")
                    if setup == "pushrules":  # the project-wide rules are in CLAUDE.md from the start
                        in_md = {e["id"] for e in _wide_rules(entries)}
                        got["delivered"] |= in_md
                        fix_only["delivered"] |= in_md
                    want = {e["id"] for e in ceiling_for(row, entries)[0]}
                    hits, hits_fix, wanted = hits + len(want & got["delivered"]), hits_fix + len(want & fix_only["delivered"]), wanted + len(want)
                    per_task.append(got["chars"])
                    largest[(setup, size)] = max(largest[(setup, size)] or 0, got["largest"])
                    lines.append(f"{label}: {setup} adds {len(got['top'])} at task start ({', '.join(i for i in got['top'] if not i.startswith('Z')) or 'no scored'}), "
                                 f"{got['top_chars']} chars; reading the {len(paths)} files the fix and its tests change brings "
                                 f"{len(got['scoped'])} scoped entries; {got['chars']} chars, {_tokens(got['chars'])} tokens in all; largest "
                                 f"output {got['largest']} chars (after a compaction {got['compact']})"
                                 + (f"; the cap dropped {got['dropped']}" if got["dropped"] else "")
                                 + (f"; at most {got['owed']} owed to later tool calls" if got["owed"] else "")
                                 + f"; ceiling entries given {len(want & got['delivered'])} of {len(want)}")
                elif setup == "ccbest":
                    loaded = [k for k in rules if any(glob_match(g, p) for g in scopes[k].split("|") for p in paths)]
                    chars = sum(len(rules[k]) for k in loaded)
                    per_task.append(chars)
                    lines.append(f"{label}: reading the {len(paths)} files the fix and its tests change loads {len(loaded)} rule files, "
                                 f"{chars} chars, {_tokens(chars)} tokens")
            if setup in ("flat", "search", "none"):
                lines.append("per task: nothing added by the setup; each message is the task's text only")
            added[(setup, size)] = _tokens(sum(per_task) / len(per_task)) if per_task else 0
            sections.append("\n".join(lines))
            recall[(setup, size)] = (hits, hits_fix, wanted)
    for (name, size), chars in sorted(files_at.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if chars > RULE_FILE_WARN:
            flags.append(f"{name} at size {size}: {chars} chars, OVER the {RULE_FILE_WARN} warning")
    for (setup, size), chars in sorted(largest.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if chars is not None and chars > HOOK_OUTPUT_MAX:
            flags.append(f"{setup} hook output at size {size}: {chars} chars, OVER the {HOOK_OUTPUT_MAX} cap")
    cols = "".join(f"{n:>8}" for n in sizes)
    head = ["Memory stress test: print-only dry run (no model call, no container, no login)",
            f"Sizes {', '.join(map(str, sizes))}; setups {', '.join(SETUPS)}; {len(tasks)} tasks in the session's order, one session each; "
            "each task's message is its real text from the public dataset, as the runner sends it.",
            f"Tokens are estimated as characters / {CHARS_PER_TOKEN}. 'At session start' counts the setup's CLAUDE.md, which Claude Code "
            "loads before the first message; Claude Code's own system prompt and tools, and auto memory, are not counted. Per task, "
            "ccbest and push are measured as if Claude reads every file the reference fix and its tests change, each task on its own "
            "(right after a compaction).",
            "", "Tokens at session start (setup x size)", f"{'setup':<10}" + cols]
    head += [f"{setup:<10}" + "".join(f"{start[(setup, n)]:>8}" for n in sizes) for setup in SETUPS]
    head += ["", "Mean tokens a setup adds per task (ccbest: the rule files those files load; push: its task-start entries and the "
             f"top {PUSH_SCOPED_K} scoped entries per file; ceiling: its restated entries)", f"{'setup':<10}" + cols]
    head += [f"{setup:<10}" + "".join(f"{added[(setup, n)]:>8}" for n in sizes) for setup in ("ccbest", "push", "pushrules", "ceiling")]
    head += ["", "Recall of the ceiling's entries (scored entries with a chance in the task that the setup put in front of Claude; "
             "push-rules counts its CLAUDE.md too)"]
    for setup in ("push", "pushrules"):
        for size in sizes:
            hit, hit_fix, want = recall[(setup, size)]
            head.append(f"size {size}: {setup} gave {hit} of the {want} ceiling entries ({round(100 * hit / max(1, want))}%) with the fix "
                        f"and test files touched; {hit_fix} ({round(100 * hit_fix / max(1, want))}%) with the fix files only")
    head += ["", f"Largest single hook output (characters of the printed output; Claude Code's cap is 10000, ours {HOOK_OUTPUT_MAX})",
             f"{'setup':<10}" + cols]
    head += [f"{setup:<10}" + "".join(f"{'-' if largest[(setup, n)] is None else largest[(setup, n)]:>8}" for n in sizes) for setup in SETUPS]
    head += ["", f"Largest file Claude Code loads (characters; it warns at {RULE_FILE_WARN} per file loaded on demand)",
             f"{'file':<26}" + cols]
    head += [f"{name:<26}" + "".join(f"{files_at[(name, n)]:>8}" for n in sizes) for name in ("flat CLAUDE.md", "ccbest CLAUDE.md",
                                                                                                   "ccbest largest rule file", "pushrules CLAUDE.md")]
    head += ["", "Flags:" + (" none" if not flags else ""), *flags]
    return "\n".join(head) + "\n\n" + "\n\n".join(sections) + "\n"


# --- commands ------------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch-tasks", help="the tasks' real texts from the public dataset, as task folders the dry run loads")
    fetch.add_argument("--task-order", type=Path, required=True)
    fetch.add_argument("--out", type=Path, required=True)
    build = sub.add_parser("build", help="the entries of every size, the task table and the setups' files")
    build.add_argument("--candidates", type=Path, required=True)
    build.add_argument("--raw", type=Path, required=True, help="the raw material folder (mem-raw)")
    build.add_argument("--task-order", type=Path, required=True)
    build.add_argument("--trees", type=Path, required=True, help="the repository's files at the base commits (base-trees.json)")
    build.add_argument("--extra-tasks", type=Path, help="chances for tasks the candidates' builder did not cover")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--store", action="store_true", help="also build each size's git store (GitPython)")
    build.add_argument("--labels", type=Path, help="the rule build: rule-labels.json (the two labellers' rule and conflict per line)")
    build.add_argument("--rule-share", type=float, help="the rule build: the share of rules in the filler of every size")
    build.add_argument("--project", choices=("ansible", "openlibrary"), default="ansible", help="whose raw material and scopes")
    build.add_argument("--sizes", type=lambda v: tuple(int(x) for x in v.split(",")), default=SIZES, help="e.g. 80,300,1000")
    cands = sub.add_parser("rule-candidates", help="the guide lines and instructing review comments the labellers read")
    cands.add_argument("--candidates", type=Path, required=True)
    cands.add_argument("--raw", type=Path, required=True)
    cands.add_argument("--out", type=Path, required=True)
    cands.add_argument("--project", choices=("ansible", "openlibrary"), default="ansible")
    store = sub.add_parser("store", help="build the git store of every size in a built bench folder (on the machine)")
    store.add_argument("--bench", type=Path, required=True)
    dry = sub.add_parser("dry-run", help="print-only: what each size and setup would load and deliver")
    dry.add_argument("--bench", type=Path, required=True)
    dry.add_argument("--tasks-root", type=Path, required=True)
    dry.add_argument("--task-order", type=Path, required=True)
    dry.add_argument("--claude-binary", type=Path, default=Path("claude-not-called"))
    dry.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[2])
    dry.add_argument("--out", type=Path)
    dry.add_argument("--repo", default="ansible", help="the task folders' repository part (ansible, internetarchive), as swe_series --repo")
    score = sub.add_parser("score", help="score finished sessions offline")
    score.add_argument("--run", type=Path, action="append", required=True)
    score.add_argument("--checks", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch-tasks":
        order = json.loads(args.task_order.read_text())
        rows = fetch_rows(order)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out.parent / "swepro-rows.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(json.dumps({"tasks": len(write_task_folders(rows, order, args.out)), "out": str(args.out)}))
    elif args.command == "rule-candidates":
        rows = rule_candidates(json.loads(args.candidates.read_text()), args.raw, project=args.project)
        args.out.write_text(json.dumps(rows, indent=1) + "\n")
        print(json.dumps({"candidates": len(rows), "sources": dict(Counter(r["source"] for r in rows))}))
    elif args.command == "build":
        if (args.labels is None) != (args.rule_share is None):
            parser.error("the rule build needs both --labels and --rule-share")
        labels = json.loads(args.labels.read_text())["labels"] if args.labels else None
        built = build_entries(json.loads(args.candidates.read_text()), args.raw, json.loads(args.task_order.read_text()),
                              json.loads(args.extra_tasks.read_text()) if args.extra_tasks else {},
                              tree=json.loads(args.trees.read_text())["paths"], labels=labels, rule_share=args.rule_share,
                              rule_sources=labels is not None, project=args.project, sizes=args.sizes)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "filler-screen.json").write_text(json.dumps({**built["screen"], "filler": built["filler"],
                                                                 "scope_counts": built["scope_counts"]}, indent=1) + "\n")
        scored = [e for e in next(iter(built["sizes"].values())) if e["scored"]]
        (args.out / "filler-doubtful.md").write_text(doubtful_markdown(built["screen"]["doubtful_used"], scored))
        for size, entries in built["sizes"].items():
            print(json.dumps(write_setups(entries, built["tasks"], args.out / f"size-{size}", size=size, store=args.store)))
        print(json.dumps({"screen": {k: len(v) if isinstance(v, list) else v for k, v in built["screen"].items()}, **built["filler"]}))
        print(json.dumps({"scope_counts": built["scope_counts"]}))
    elif args.command == "store":
        for folder in sorted(p for p in args.bench.glob("size-*") if (p / "entries.json").exists()):
            index = build_bench_store(load_bench(folder)["entries"], folder / "git")
            print(json.dumps({"size": folder.name, "commits": len(index)}))
    elif args.command == "dry-run":
        from studies.claude_code import swe_series as s
        folders = s.ordered_tasks(args.tasks_root, args.repo, json.loads(args.task_order.read_text()), ("40ade1f8",))
        text = dry_run(args.bench, folders, claude_binary=args.claude_binary, code=args.code)
        if args.out:
            args.out.write_text(text)
        print(text)
    else:
        checks = load_checks(args.checks)
        with args.out.open("w") as out:
            for run in args.run:
                for row in score_session(run, checks):
                    out.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
