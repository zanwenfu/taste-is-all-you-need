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
    push      the git store: with each task's message the hook adds the PUSH_TOP_K whole-project entries that best match the
              task (the store's own BM25), a scoped entry arrives on the first touch of a path in its scope, and both come again
              after a compaction; the search tools too
    ceiling   before each task's message, the scored entries that have a chance in that task, restated (at most CEILING_MAX)

An entry is {"id", "text", "scope", "scored", "origin"}. Its scope is "" (the whole project) or one or more Claude Code globs
joined by "|" (lib/ansible/modules/**/*.py, changelogs/fragments/**). A scored entry keeps the id, text and scope of its candidate
(notes/next-tests/ansible-entries/candidates.json, the 76 kept); a filler entry is a changelog item, review comment or guide line
from Ansible's history, edited by fixed rules to one or two short sentences (no model), screened so that it never names a scored
entry's practice, and given a scope so that the filler has the scored entries' mix of scopes.

Commands (free: no model call, no container):
    python -m studies.claude_code.bench_memory build --candidates C --raw R --task-order O [--extra-tasks E] --out DIR [--store]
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

# the push hook's own words, so the dry run measures exactly what the hook sends
from studies.claude_code.hooks.bench_push_hook import (  # noqa: F401
    PUSH_HEADER,
    PUSH_POINTER,
    SCOPED_HEADER,
    scoped_text,
    top_text,
)

SIZES = (80, 300, 1000)
SEED = "bench-dec15"
SETUPS = ("none", "flat", "ccbest", "search", "push", "ceiling")
FILE_SETUPS = ("flat", "ccbest", "search")  # their files are in the project before task 1
STORE_SETUPS = ("search", "push")  # served by the git store
PUSH_TOP_K = 10  # the whole-project entries the push setup adds with each task's message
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
    first = scope.split("|")[0]
    if not scope:
        return "project"
    for prefix, group in (("changelogs/", "fragments"), ("docs/", "docs"), ("test/", "tests"), ("lib/ansible/config/", "config"),
                          ("lib/ansible/cli/", "cli"), ("lib/ansible/plugins/", "plugins"), ("lib/ansible/modules/", "modules"),
                          ("lib/ansible/module_utils/", "modules")):
        if first.startswith(prefix):
            return group
    return "lib"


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


def _past(text: str, capital: bool) -> str:
    word, _, tail = text.partition(" ")
    low = word.lower()
    if low in VERB_PAST:
        word = VERB_PAST[low].capitalize() if capital else VERB_PAST[low]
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


CLI = ("ansible-galaxy", "ansible-doc", "ansible-playbook", "ansible-config", "ansible-inventory", "ansible-pull", "ansible-vault",
       "ansible-console", "ansible-adhoc", "ansible-connection")
CONNECTIONS = ("ssh", "winrm", "psrp", "paramiko", "paramiko_ssh", "local")
PROJECT_WORDS = re.compile(r"\bsetuptools\b|\bpackaging\b|\bpep517\b|\bminimum (?:supported )?python\b|\bpython 3\.\d+\b.*\bcontroller\b"
                           r"|\bcontroller\b.*\bpython 3\.\d+\b|\brelease\b|\bman pages?\b", re.I)


def changelog_group(item: str, modules: frozenset, plugin_types: frozenset) -> str:
    """The part of the code a changelog item is about, from its component and words."""
    text = " ".join(str(item).split())
    found = _COMPONENT.match(text)
    comp = (found.group(1) if found else "").strip().lower()
    first = re.split(r"[\s,]+", comp)[0] if comp else ""
    if comp.startswith("ansible-test") or text.lower().startswith("ansible-test"):
        return "tests"
    if comp.startswith(CLI):
        return "cli"
    if re.search(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]{3,}\b", text) or "config" in comp or "base.yml" in text:
        return "config"
    if comp and (first in modules or comp.endswith(" module") or "module_utils" in comp or first in ("facts", "setup", "arg_spec")):
        return "modules"
    if comp and (first in CONNECTIONS or any(comp.endswith(f" {p}") or comp.endswith(f" {p} plugin") for p in plugin_types)):
        return "plugins"
    if comp in ("ansible", "ansible-core", "core") or PROJECT_WORDS.search(text):
        return "project"
    if comp in ("docs", "documentation") or comp.startswith("docs "):
        return "docs"
    return "lib"


def path_group(path: str) -> str:
    for prefix, group in (("changelogs/", "fragments"), ("docs/", "docs"), ("test/", "tests"), ("lib/ansible/config/", "config"),
                          ("lib/ansible/cli/", "cli"), ("lib/ansible/plugins/", "plugins"), ("lib/ansible/modules/", "modules"),
                          ("lib/ansible/module_utils/", "modules"), ("lib/ansible/", "lib")):
        if str(path).startswith(prefix):
            return group
    return "project"


def guide_group(name: str) -> str:
    for word, group in (("developing_module", "modules"), ("developing_plugins", "plugins"), ("python_3", "lib"), ("style_guide", "docs"),
                        ("testing", "tests"), ("changelog", "fragments")):
        if word in name:
            return group
    return "project"


def _tree(path: Path) -> tuple[frozenset, frozenset]:
    """The module names and plugin types in the repository listing (lib/ansible/modules/<name>.py, lib/ansible/plugins/<type>/)."""
    lines = path.read_text().splitlines() if path.exists() else []
    modules = {m.group(1) for m in (re.match(r"^lib/ansible/modules/(?:.+/)?(\w+)\.py$", x) for x in lines) if m}
    plugins = {m.group(1) for m in (re.match(r"^lib/ansible/plugins/(\w+)/", x) for x in lines) if m}
    return frozenset(modules - {"__init__"}), frozenset(plugins)


def raw_filler(raw_dir: Path) -> list[dict[str, Any]]:
    """Every usable filler entry in the raw material, once each: changelog items (an_cl_stable-*.yaml), the first comment of review
    threads (threads.json and ansible_extra.json), and bullet lines of the guides (docs/ansible_ansible*)."""
    import yaml
    raw_dir = Path(raw_dir)
    modules, plugin_types = _tree(raw_dir / "tree_ansible_ansible.txt")
    pool: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("an_cl_stable-*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        for release, body in sorted((doc.get("releases") or {}).items()):
            for section, items in sorted(((body or {}).get("changes") or {}).items()):
                for item in items if isinstance(items, list) else []:
                    text = clean_changelog(str(item))
                    if text:
                        pool.append({"text": text, "group": changelog_group(str(item), modules, plugin_types), "origin": {
                            "source": "changelog", "file": path.name, "release": release, "section": section, "raw": str(item),
                            "edit": EDIT_CHANGELOG}})
    threads: list[tuple[str, dict]] = []
    for name in ("threads.json", "ansible_extra.json"):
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
                pool.append({"text": text, "group": path_group(thread["path"]), "origin": {
                    "source": "review", "year": year, "pr": pr.get("number"), "path": thread["path"], "raw": comments[0]["body"],
                    "edit": EDIT_REVIEW}})
    for path in sorted((raw_dir / "docs").glob("ansible_ansible*")):
        for line in _bullets(path.read_text()):
            text = clean_guide(line)
            if text:
                pool.append({"text": text, "group": guide_group(path.name), "origin": {"source": "guide", "file": path.name, "raw": line,
                                                                                        "edit": EDIT_GUIDE}})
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
    "V01": (r"\bwithout (?:a |any )?tests?\b|\btests? (?:are|is) not (?:needed|required)|\bno (?:unit |integration )?tests?\b",
            r"\b(?:unit|integration) tests?\b"),
    "F01": (_FRAG, r"\bchangelog\b|\brelease notes?\b"), "F03": (_FRAG, r"\bchangelog\b"), "F04": (_FRAG, r"\bchangelog\b"),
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
    "T05": (r"\bCLI\b[^.]*integration tests?|integration tests?[^.]*\bCLI\b", None),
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
    "T11": (r"\bwarn\s*[=:]|\bwarn option\b", r"\bwarn\b[^.]*\b(?:command|shell)\b|\b(?:command|shell)\b[^.]*\bwarn\b"),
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

FALLBACK = {"project": ("lib",), "lib": ("project",), "modules": ("lib",), "plugins": ("lib", "modules"), "cli": ("lib",),
            "config": ("lib",), "docs": ("project", "lib"), "fragments": ("lib", "modules", "project"), "tests": ("lib", "project")}


def scored_entries(candidates_doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": c["id"], "text": c["text"], "scope": scope_of(c), "scored": True,
             "origin": {"source": "candidate", "kind": c.get("kind"), "from": c.get("source"), "builder_scope": c.get("scope"),
                        "globs": c.get("globs")}}
            for c in candidates_doc["candidates"] if c.get("kept")]


def _quotas(counts: Counter, total: int) -> dict[str, int]:
    """Largest remainder: ``total`` shared out in the proportions of ``counts``."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    out = {k: int(r) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def pick_filler(pool: list[dict[str, Any]], scored: list[dict[str, Any]], total: int, seed: str = SEED) -> list[dict[str, Any]]:
    """``total`` filler entries with the scored entries' scopes in the same proportions, each from the part of the code its scope is
    about where the raw material has enough (else the nearest part, marked fit False), ordered so that every prefix keeps the mix."""
    counts = Counter(e["scope"] for e in scored)
    quotas = _quotas(counts, total)
    groups: dict[str, list] = {}
    for item in pool:
        groups.setdefault(item["group"], []).append(item)
    for name, items in groups.items():
        random.Random(f"{seed}:{name}").shuffle(items)
    picked = []
    for scope in sorted(quotas, key=lambda s: (-counts[s], s)):
        want = scope_group(scope)
        for i in range(quotas[scope]):
            source = next((g for g in (want, *FALLBACK.get(want, ()), *sorted(groups)) if groups.get(g)), None)
            if source is None:
                raise ValueError(f"the raw material has only {len(picked)} usable filler entries, not {total}")
            item = groups[source].pop()
            picked.append({**item, "scope": scope, "fit": source == want, "rank": (i + 0.5) / quotas[scope]})
    picked.sort(key=lambda f: (f["rank"], f["scope"]))
    return picked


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


def build_entries(candidates_doc: dict[str, Any], raw_dir: Path, order: list[str], extra: dict[str, Any], *,
                  sizes: tuple[int, ...] = SIZES, seed: str = SEED) -> dict[str, Any]:
    """Every size's entries (the same scored entries; the first filler of one fixed list), the task table and the screen."""
    scored = scored_entries(candidates_doc)
    others = [{"id": c["id"], "text": c["text"]} for c in candidates_doc["candidates"] if not c.get("kept")]
    pool, report = screen(raw_filler(raw_dir), scored, others)
    filler = pick_filler(pool, scored, max(sizes) - len(scored), seed)
    for number, item in enumerate(filler, start=1):
        item["id"] = f"Z{number:04d}"
    as_entry = [{"id": f["id"], "text": f["text"], "scope": f["scope"], "scored": False,
                 "origin": {**f["origin"], "group": f["group"], "scope_fit": f["fit"]}} for f in filler]
    out = {size: sorted(scored + as_entry[:size - len(scored)], key=lambda e: _order(seed, e["id"])) for size in sizes}
    largest = as_entry
    used = {e["text"] for e in largest}
    report = {**report, "doubtful_used": [d for d in report["doubtful"] if d["text"] in used]}
    return {"seed": seed, "sizes": out, "tasks": task_table(candidates_doc, order, extra), "screen": report,
            "filler": {"sources": dict(Counter(e["origin"]["source"] for e in largest)),
                       "scope_fit": sum(e["origin"]["scope_fit"] for e in largest), "count": len(largest)}}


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


def setup_files(setup: str, entries: list[dict[str, Any]]) -> dict[str, str]:
    """The files a setup places in the project before task 1 (relative paths); none, push and ceiling place none."""
    if setup == "flat":
        return {"CLAUDE.md": flat_markdown(entries)}
    if setup == "ccbest":
        return ccbest_files(entries)
    if setup == "search":
        return {"CLAUDE.md": POINTER.format(n=len(entries)) + "\n"}
    if setup in ("none", "push", "ceiling"):
        return {}
    raise ValueError(f"unknown setup {setup!r}; the setups are {', '.join(SETUPS)}")


def manifest(entries: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    """Per setup, which entries each of its files holds (in the entries' order): the scorer's key to the load log."""
    out: dict[str, dict[str, list[str]]] = {}
    for setup in SETUPS:
        files = setup_files(setup, entries)
        if setup == "flat":
            out[setup] = {"CLAUDE.md": [e["id"] for e in entries]}
        elif setup == "ccbest":
            out[setup] = {name: [e["id"] for e in entries if (rule_file(e["scope"]) if e["scope"] else "CLAUDE.md") == name] for name in files}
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
            index.append({"id": number, "entry_id": entry["id"], "kind": "entry", "scope": entry["scope"], "file": "", "tests": "",
                          "text": entry["text"], "path": rel, "state": state.id})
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


def top_project_wide(rows: list[dict[str, Any]], text: str, k: int = PUSH_TOP_K) -> list[dict[str, Any]]:
    """The ``k`` whole-project entries that best match ``text``, by the store's own BM25 (tokens, Porter stems, k1 1.5, b 0.75)
    over the whole-project entries' texts; only entries that share a word with the text are ranked."""
    wide = [r for r in _entries_only(rows) if not r.get("scope")]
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
    needs = (setup == "push" and deliveries is None) or (bool(files) and loads is None)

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


# --- the print-only dry run ----------------------------------------------------------------------------------------------------

def _tokens(chars: int) -> int:
    return round(chars / CHARS_PER_TOKEN)


AT_START = {"none": "nothing; auto memory off", "flat": "CLAUDE.md with all {n} entries",
            "ccbest": "CLAUDE.md with the {w} whole-project entries; each rule file loads when Claude opens a matching file",
            "search": "CLAUDE.md with one pointer line", "push": "nothing; the hook adds entries with each task's message",
            "ceiling": "nothing; the restated entries come with each task's message"}


def dry_run(bench_root: Path, task_folders: list[Path], *, claude_binary: Path, code: Path, model: str = "claude-sonnet-5-5",
            window: int = 100_000) -> str:
    """Print-only: per size and setup, what is in context at session start (characters and estimated tokens), the runner's own
    plan (no model call, no container), what the ceiling restates and what push adds with each task's message (the BM25 run here
    on the task's text), what touching the reference fix's files would bring in ccbest and push, and ccbest's rule files."""
    from studies.claude_code import swe_series as s
    bench_root = Path(bench_root)
    sizes = sorted(int(p.name.split("-", 1)[1]) for p in bench_root.glob("size-*") if (p / "entries.json").exists())
    tasks = [s.load_task(f) for f in task_folders]
    start: dict[tuple[str, int], int] = {}
    added: dict[tuple[str, int], int] = {}
    sections: list[str] = []
    for size in sizes:
        bench = load_bench(bench_root / f"size-{size}")
        entries = bench["entries"]
        wide = sum(1 for e in entries if not e["scope"])
        for setup in SETUPS:
            files = setup_files(setup, entries)
            first = len(files.get("CLAUDE.md", ""))
            start[(setup, size)] = _tokens(first)
            plan = s.plan_series(setup, list(task_folders), bench_root / "plans" / f"size-{size}" / setup, model=model,
                                 claude_binary=claude_binary, sessions=(1,), ruleset="bench", memory=bench["folder"], code=code, window=window)
            sessions = sum(r.new_session for r in plan.rounds)
            lines = [f"== size {size}, setup {setup} ==",
                     f"at session start: {first} chars, {_tokens(first)} tokens ({AT_START[setup].format(n=len(entries), w=wide)})",
                     f"plan: {len(plan.rounds)} rounds, {'one session' if sessions == 1 else f'{sessions} sessions'}, window {plan.window}, "
                     f"model {plan.model}, effort unset, auto memory {'off' if setup == 'none' else 'on'}"]
            rules = {k: v for k, v in files.items() if k.startswith(".claude/rules/")}
            scopes = {rule_file(e["scope"]): e["scope"] for e in entries if e["scope"]}
            if setup == "ccbest":
                lines.append(f"rule files: {len(rules)} (largest {max(map(len, rules.values()), default=0)} chars, "
                             f"all {sum(map(len, rules.values()))} chars)")
            per_task = []
            for round_, task in zip(plan.rounds, tasks, strict=True):
                row = bench["tasks"][task.id]
                fix = s.patch_paths((task.folder / "solution" / "gold_patch.diff").read_text(errors="replace")
                                    if (task.folder / "solution" / "gold_patch.diff").exists() else "")
                label = f"{round_.number:2d} {task.short}"
                if setup == "ceiling":
                    chosen, dropped = ceiling_for(row, entries)
                    head = ceiling_head(chosen) or ""
                    if round_.prompt != (f"{head}\n\n{task.instruction}" if head else task.instruction):
                        raise AssertionError(f"the runner's message for {task.id} is not the ceiling's head and the task")
                    per_task.append(len(head))
                    lines.append(f"{label}: ceiling restates {len(chosen)} ({', '.join(e['id'] for e in chosen)}), {len(head)} chars, "
                                 f"{_tokens(len(head))} tokens" + (f"; {len(dropped)} left out by the cap" if dropped else ""))
                elif setup == "push":
                    top = top_project_wide(entries, task.instruction)
                    text = top_text(top)
                    scoped = scoped_for(entries, fix)
                    touch = len(scoped_text(scoped)) if scoped else 0
                    per_task.append(len(text) + touch)
                    hits = [e["id"] for e in top if e["scored"]]
                    lines.append(f"{label}: push adds {len(top)} at task start ({len(hits)} scored: {', '.join(hits) or '-'}), "
                                 f"{len(text)} chars, {_tokens(len(text))} tokens; touching the fix's {len(fix)} files brings "
                                 f"{len(scoped)} scoped entries, {touch} chars, {_tokens(touch)} tokens")
                elif setup == "ccbest":
                    loaded = [k for k in rules if any(glob_match(g, p) for g in scopes[k].split("|") for p in fix)]
                    chars = sum(len(rules[k]) for k in loaded)
                    per_task.append(chars)
                    lines.append(f"{label}: touching the fix's {len(fix)} files loads {len(loaded)} rule files, {chars} chars, "
                                 f"{_tokens(chars)} tokens")
            if setup in ("flat", "search", "none"):
                lines.append("per task: nothing added by the setup; each message is the task's text only")
            added[(setup, size)] = _tokens(sum(per_task) / len(per_task)) if per_task else 0
            sections.append("\n".join(lines))
    head = ["Memory stress test: print-only dry run (no model call, no container, no login)",
            f"Sizes {', '.join(map(str, sizes))}; setups {', '.join(SETUPS)}; {len(tasks)} tasks in the session's order, one session each.",
            f"Tokens are estimated as characters / {CHARS_PER_TOKEN}. 'At session start' counts the setup's CLAUDE.md, which Claude Code "
            "loads before the first message; Claude Code's own system prompt and tools, and auto memory, are not counted.",
            "", "Tokens at session start (setup x size)", f"{'setup':<8}" + "".join(f"{n:>8}" for n in sizes)]
    head += [f"{setup:<8}" + "".join(f"{start[(setup, n)]:>8}" for n in sizes) for setup in SETUPS]
    head += ["", "Mean tokens a setup adds per task (ceiling: its restated entries; push: the task-start entries and the scoped entries "
             "for the reference fix's files; ccbest: the rule files those files load)", f"{'setup':<8}" + "".join(f"{n:>8}" for n in sizes)]
    head += [f"{setup:<8}" + "".join(f"{added[(setup, n)]:>8}" for n in sizes) for setup in ("ccbest", "push", "ceiling")]
    return "\n".join(head) + "\n\n" + "\n\n".join(sections) + "\n"


# --- commands ------------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="the entries of every size, the task table and the setups' files")
    build.add_argument("--candidates", type=Path, required=True)
    build.add_argument("--raw", type=Path, required=True, help="the raw material folder (mem-raw)")
    build.add_argument("--task-order", type=Path, required=True)
    build.add_argument("--extra-tasks", type=Path, help="chances for tasks the candidates' builder did not cover")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--store", action="store_true", help="also build each size's git store (GitPython)")
    store = sub.add_parser("store", help="build the git store of every size in a built bench folder (on the machine)")
    store.add_argument("--bench", type=Path, required=True)
    dry = sub.add_parser("dry-run", help="print-only: what each size and setup would load and deliver")
    dry.add_argument("--bench", type=Path, required=True)
    dry.add_argument("--tasks-root", type=Path, required=True)
    dry.add_argument("--task-order", type=Path, required=True)
    dry.add_argument("--claude-binary", type=Path, default=Path("claude-not-called"))
    dry.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[2])
    dry.add_argument("--out", type=Path)
    score = sub.add_parser("score", help="score finished sessions offline")
    score.add_argument("--run", type=Path, action="append", required=True)
    score.add_argument("--checks", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        built = build_entries(json.loads(args.candidates.read_text()), args.raw, json.loads(args.task_order.read_text()),
                              json.loads(args.extra_tasks.read_text()) if args.extra_tasks else {})
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "filler-screen.json").write_text(json.dumps({**built["screen"], "filler": built["filler"]}, indent=1) + "\n")
        for size, entries in built["sizes"].items():
            print(json.dumps(write_setups(entries, built["tasks"], args.out / f"size-{size}", size=size, store=args.store)))
        print(json.dumps({"screen": {k: len(v) if isinstance(v, list) else v for k, v in built["screen"].items()}, **built["filler"]}))
    elif args.command == "store":
        for folder in sorted(p for p in args.bench.glob("size-*") if (p / "entries.json").exists()):
            index = build_bench_store(load_bench(folder)["entries"], folder / "git")
            print(json.dumps({"size": folder.name, "commits": len(index)}))
    elif args.command == "dry-run":
        from studies.claude_code import swe_series as s
        folders = s.ordered_tasks(args.tasks_root, "ansible", json.loads(args.task_order.read_text()), ("40ade1f8",))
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
