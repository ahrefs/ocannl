#!/usr/bin/env python3
r"""Replay a branch's merge history against merge-build input sets, to size the boundary.

Usage: tools/merge-build-replay.py [--since DATE] [--until DATE] [--set NAME[=GLOB,...]]...
                                   [--trigger same-input|any-input|always] [--top N] [--repo DIR]
                                   [--verbose] [REV...]

For every first-parent two-parent merge `git log --first-parent --merges REV...` lists (REV
defaults to HEAD; `--since`/`--until` filter by committer date as git log's `--since-as-filter`
and `--until`, over the whole first-parent chain even where dates are not monotonic; git fills a
bare date with the current time of day and a missing zone with the local one, so spell both, as
in '2026-09-19 18:30 +0200', for a window that replays the same anywhere), it reads the paths each side
changed since the merge base, as ship-pr's merge build does (`.github/ship-pr-merge-build`'s
header): both names of a rename (git's -M detection), a path a rename on either side touched
counting by its other name too. Then, per input set, it decides whether the merge build would
have run on that merge:
  same-input  a path BOTH sides changed matches one of the set's globs;
  any-input   EACH side changed some path matching one (the same or not);
  always      every merge, whatever either side changed (the forced build: the set's globs
              decide nothing, and no path is listed as having triggered a merge).
A glob matches the WHOLE repository path under Python's fnmatch.fnmatchcase -- case-sensitive,
`*` crossing `/` -- the merge build's own matcher. The replay assumes every merge's base had
moved since its head's CI run, so it bounds the real build count from above.

Input sets. `--set NAME=GLOB,GLOB,...` names a set (a glob cannot contain a comma; repeating a
NAME appends to it); a `@OTHER` element includes the globs of a set defined earlier or of a
built-in one. `--set NAME` alone selects a built-in set, read from where it is defined in the
replayed repository's working tree, never copied here:
  config      the `input` lines of `.github/ship-pr-merge-build` (what triggers the merge build);
  shell-tier  `SHELL_GLOBS` (or legacy `SHELL_GLOB`) in `tools/merge-build-check.sh`: the merges
              whose HEAD side changed a matched script (`*.sh`, `tools/*.pl`, `tools/*.py`), by
              either name of a rename on either side, whatever `--trigger` says. Recognised
              forms (closed allowlist): exactly one top-level assignment, either
              `SHELL_GLOBS=('GLOB' ...)` (one or more single-quoted non-whitespace globs on one
              line) or legacy `SHELL_GLOB='GLOB'`; zero, multiple, empty, unquoted, multiline,
              or double-quoted assignments are refused (exit 2). Those are the merges whose
              harness tier that script holds to its fail-closed rule (each changed script must
              reach a member, or the whole tier runs); the tier itself also runs for a non-script
              that reaches a harness, which no glob replays.
              As the script does, it also counts every merge where git would QUOTE a path either
              side changed (a double quote, a backslash or a control character in it), whatever
              the globs say.
With no `--set`, both built-ins are replayed. `--trigger` defaults to the config's `trigger`
line (same-input when it has none, or when there is no config); it governs every set but
`shell-tier`, which follows the script's own reading of the head side.
Whenever the config is read (the `config` set, including `@config`, or the default trigger),
a `comments` directive is refused: this replay does not model comment-only changes. Named sets
with an explicit `--trigger` do not read the config and therefore do not refuse its directives.
Only `input` and `trigger` decide builds in the supported config grammar; `command` and `timeout`
are accepted without modeling execution. This is not a validator for the complete ship-pr config.

Output, per set in the order given: the merges replayed, how many would build, and the paths that
triggered them, counted by merges (`--top N`, default 15, 0 for all); from the second set on,
only the merges it builds beyond the PREVIOUS set, so a widening sequence of sets lists what each
step adds. A Markdown summary table closes the report. `--verbose` also prints each merge with the
sets that would build it.

A path is printed as itself unless it holds a double quote, a backslash, a control character
(C0, DEL or C1) or a byte that is not UTF-8: then it is printed in double quotes with those
escaped as git's own quoting does (`\"`, `\\`, `\t`, `\n`, octal `\377`), so no path can forge a
report line or reach the terminal as a control sequence. Merge subjects are escaped the same way.

A shallow clone is refused: its boundary commits lose their parents, which hides boundary merges
from the listing and can hide merge bases (ship-pr's merge build refuses one too).

Exit status: 0 the replay ran; 1 a git command failed; 2 a usage error, a shallow clone, or a
built-in set whose definition could not be read, or a config read containing `comments`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import fnmatch
import os
import re
import subprocess
import sys

ME = "merge-build-replay"
CONFIG_PATH = ".github/ship-pr-merge-build"
CHECK_PATH = "tools/merge-build-check.sh"
TRIGGERS = ("same-input", "any-input", "always")


class Usage(Exception):
    pass


class GitFailed(Exception):
    pass


# Git paths are bytes, not text in any encoding: decode them as UTF-8 with surrogateescape, so a
# path that is not valid UTF-8 round-trips to stdout byte for byte instead of failing the replay.
GIT_TEXT = {"encoding": "utf-8", "errors": "surrogateescape"}


def git(repo: str, *args: str) -> str:
    done = subprocess.run(["git", "-C", repo, *args], capture_output=True, **GIT_TEXT)
    if done.returncode != 0:
        raise GitFailed(f"git {' '.join(args)}: exit {done.returncode}: {done.stderr.strip()}")
    return done.stdout


def read_text(repo: str, rel: str) -> str:
    try:
        with open(os.path.join(repo, rel), encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        raise Usage(f"cannot read {rel} in {repo}: {e.strerror}") from e


def config_definition(repo: str) -> tuple[list[str], str | None]:
    """The config's `input` globs and its `trigger` (None when it names none), by the merge
    build's grammar: `#` comments and blank lines skipped, `KEY VALUE` lines."""
    inputs: list[str] = []
    trigger = None
    for number, raw in enumerate(read_text(repo, CONFIG_PATH).split("\n"), start=1):
        line = raw.rstrip("\r").strip(" \t")
        if not line or line.startswith("#"):
            continue
        key, *rest = re.split(r"[ \t]+", line, maxsplit=1)
        value = rest[0] if rest else ""
        if key == "comments":
            raise Usage(f"{CONFIG_PATH}:{number}: replay does not model comment-only changes (`comments`)")
        if key == "input" and value:
            inputs.append(value)
        elif key == "trigger" and value:
            trigger = value
    if not inputs:
        raise Usage(f"{CONFIG_PATH} has no `input` line")
    return inputs, trigger


def shell_tier_definition(repo: str) -> list[str]:
    lines = [
        line
        for line in read_text(repo, CHECK_PATH).splitlines()
        if re.match(r"^SHELL_GLOBS?=", line)
    ]
    if len(lines) != 1:
        raise Usage(
            f"{CHECK_PATH} has {len(lines)} `SHELL_GLOBS=(...)` / `SHELL_GLOB='...'` assignment(s), not exactly one"
        )
    line = lines[0]
    m_scalar = re.fullmatch(r"SHELL_GLOB='([^'\s]+)'", line)
    if m_scalar:
        return [m_scalar.group(1)]
    m_array = re.fullmatch(r"SHELL_GLOBS=\(([^()\n]*)\)", line)
    if m_array and re.fullmatch(r"\s*'[^'\s]+'(?:\s+'[^'\s]+')*\s*", m_array.group(1)):
        return re.findall(r"'([^'\s]+)'", m_array.group(1))
    raise Usage(f"{CHECK_PATH} has an unreadable shell-glob assignment: {line}")


def builtin_globs(repo: str, name: str) -> list[str]:
    if name == "config":
        return config_definition(repo)[0]
    if name == "shell-tier":
        return shell_tier_definition(repo)
    raise Usage(f"no set named `{name}` (the built-in sets are `config` and `shell-tier`)")


def resolve_sets(repo: str, specs: list[str]) -> list[tuple[str, list[str], str]]:
    """Each set's NAME, globs and where they came from, in first-mention order."""
    order: list[str] = []
    globs: dict[str, list[str]] = {}
    source: dict[str, str] = {}
    for spec in specs:
        name, eq, body = spec.partition("=")
        if not name or "," in name or "@" in name:
            raise Usage(f"--set {spec!r}: a set needs a NAME without `,` or `@`")
        if not eq:
            if name in globs:
                raise Usage(f"--set {name}: selected or defined twice")
            order.append(name)
            globs[name] = builtin_globs(repo, name)
            source[name] = CONFIG_PATH if name == "config" else CHECK_PATH
            continue
        if name not in globs:
            order.append(name)
            globs[name] = []
            source[name] = "--set"
        elif source[name] != "--set":
            raise Usage(f"--set {spec!r}: `{name}` is a built-in set already selected")
        elements = body.split(",")
        if any(not e for e in elements):
            raise Usage(f"--set {spec!r}: an empty glob")
        for e in elements:
            if e.startswith("@"):
                other = e[1:]
                if other == name:
                    raise Usage(f"--set {spec!r}: a set cannot include itself")
                globs[name].extend(globs[other] if other in globs else builtin_globs(repo, other))
            else:
                globs[name].append(e)
    return [(n, globs[n], source[n]) for n in order]


def side(repo: str, a: str, b: str) -> tuple[set[str], dict[str, list[str]]]:
    """Every path the diff names (both names of a rename) and each renamed name's other name."""
    tokens = git(repo, "diff", "--no-ext-diff", "-M", "--name-status", "-z", a, b).split("\0")
    names: set[str] = set()
    other: dict[str, list[str]] = {}
    i = 0
    while i < len(tokens) and tokens[i]:
        status = tokens[i]
        if status[0] in "RC":
            old, new = tokens[i + 1], tokens[i + 2]
            names |= {old, new}
            other.setdefault(old, []).append(new)
            other.setdefault(new, []).append(old)
            i += 3
        else:
            names.add(tokens[i + 1])
            i += 2
    return names, other


def git_quotes(path: str) -> bool:
    """Whether `git -c core.quotePath=false diff --name-status` would quote the path: a double
    quote, a backslash or a control character in it."""
    return any(c in '"\\' or ord(c) < 0x20 or ord(c) == 0x7F for c in path)


C_ESCAPES = {'"': '\\"', "\\": "\\\\", "\a": "\\a", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\v": "\\v", "\f": "\\f", "\r": "\\r"}


def printable(text: str) -> str:
    """The text as itself when it is safe to print, else double-quoted with git's C escapes and
    each control character's or undecodable byte's octal."""

    def unsafe(c: str) -> bool:
        o = ord(c)
        return c in '"\\' or o < 0x20 or o == 0x7F or 0x80 <= o <= 0x9F or 0xDC80 <= o <= 0xDCFF

    if not any(unsafe(c) for c in text):
        return text
    out = []
    for c in text:
        if c in C_ESCAPES:
            out.append(C_ESCAPES[c])
        elif unsafe(c):
            out.extend(f"\\{b:03o}" for b in c.encode("utf-8", "surrogateescape"))
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


def matching(paths, globs: list[str], other: dict[str, list[str]]) -> list[str]:
    return sorted(
        p for p in paths if any(fnmatch.fnmatchcase(n, g) for n in (p, *other.get(p, [])) for g in globs)
    )


def main(argv: list[str]) -> int:
    doc = __doc__ or ""
    parser = argparse.ArgumentParser(
        prog="tools/merge-build-replay.py",
        usage=argparse.SUPPRESS,
        description=doc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument("revs", nargs="*", metavar="REV")
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--set", dest="sets", action="append", default=[])
    parser.add_argument("--trigger", choices=TRIGGERS)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.top < 0:
        raise Usage("--top takes a count, 0 for all")
    repo = git(args.repo, "rev-parse", "--show-toplevel").strip()
    if git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise Usage(f"{repo} is a shallow clone, whose boundary hides merges and merge bases: run `git fetch --unshallow` first")

    sets = resolve_sets(repo, args.sets or ["config", "shell-tier"])
    trigger, trigger_from = args.trigger, "--trigger"
    if trigger is None:
        trigger, trigger_from = "same-input", "the default: no config"
        if os.path.exists(os.path.join(repo, CONFIG_PATH)):
            named = config_definition(repo)[1]
            trigger, trigger_from = (named, CONFIG_PATH) if named else ("same-input", f"the default: {CONFIG_PATH} names none")
        if trigger not in TRIGGERS:
            raise Usage(f"{CONFIG_PATH}'s trigger `{trigger}` is neither {' nor '.join(TRIGGERS)}")

    # -z: NUL-terminated records, since a subject can hold any line boundary Python splits on.
    log_args = ["log", "-z", "--first-parent", "--merges", "--format=%H%x09%P%x09%s"]
    if args.since:
        # --since stops the walk at the first older commit; the filter form visits them all.
        log_args.append(f"--since-as-filter={args.since}")
    if args.until:
        log_args.append(f"--until={args.until}")
    log_args += [*(args.revs or ["HEAD"]), "--"]
    listed = [record.split("\t", 2) for record in git(repo, *log_args).split("\0") if record]

    replayed = 0
    not_replayed: Counter[str] = Counter()
    builds = {name: 0 for name, _, _ in sets}
    beyond = {name: 0 for name, _, _ in sets}
    triggered = {name: Counter() for name, _, _ in sets}
    per_merge: list[str] = []
    for sha, parents, subject in reversed(listed):
        ps = parents.split()
        if len(ps) != 2:
            not_replayed[f"{len(ps)} parents"] += 1
            continue
        # Exit 1 with nothing said is "no common ancestor"; anything else (a missing object in a
        # shallow or damaged clone, exit 128) is a failed read, not a merge to leave out.
        found = subprocess.run(["git", "-C", repo, "merge-base", ps[0], ps[1]], capture_output=True, **GIT_TEXT)
        if found.returncode == 1 and not found.stdout.strip() and not found.stderr.strip():
            not_replayed["no merge base"] += 1
            continue
        if found.returncode != 0:
            raise GitFailed(f"git merge-base {ps[0]} {ps[1]}: exit {found.returncode}: {found.stderr.strip()}")
        mb = found.stdout.strip()
        replayed += 1
        base, base_other = side(repo, mb, ps[0])
        head, head_other = side(repo, mb, ps[1])
        other = {p: base_other.get(p, []) + head_other.get(p, []) for p in base | head}
        quoted = sorted(p for p in base | head if git_quotes(p))
        built_by = []
        previous = None
        for name, globs, src in sets:
            if src == CHECK_PATH and quoted:
                # merge-build-check.sh fails closed: a path git quotes on either side runs every tier.
                hits, builds_here = quoted, True
            elif src == CHECK_PATH:
                # The script reads the HEAD side's change, whatever the trigger: a script that side
                # changed, by either name of a rename on either side.
                hits = matching(head, globs, other)
                builds_here = bool(hits)
            elif trigger == "same-input":
                hits = matching(base & head, globs, other)
                builds_here = bool(hits)
            elif trigger == "always":
                # The forced build: every merge, whatever the two sides changed.
                hits, builds_here = [], True
            else:
                mine, theirs = matching(head, globs, other), matching(base, globs, other)
                hits = sorted(set(mine) | set(theirs))
                builds_here = bool(mine) and bool(theirs)
            if builds_here:
                builds[name] += 1
                built_by.append(name)
                if previous is None or previous not in built_by:
                    if previous is not None:
                        beyond[name] += 1
                    triggered[name].update(hits)
            previous = name
        if args.verbose:
            per_merge.append(f"{sha[:10]} {printable(subject[:72])}: {' '.join(built_by) or '-'}")

    revs = " ".join(args.revs or ["HEAD"])
    window = "".join(f" --{k} {v!r}" for k, v in (("since", args.since), ("until", args.until)) if v)
    skipped = "; not replayed: " + ", ".join(f"{n} with {why}" for why, n in sorted(not_replayed.items())) if not_replayed else ""
    print(f"{ME}: {len(listed)} first-parent merge(s) of {revs}{window}, {replayed} replayed{skipped}")
    print(f"{ME}: trigger {trigger} ({trigger_from})")
    if per_merge:
        print("\nmerges, oldest first, with the sets that would build each:")
        for line in per_merge:
            print(f"  {line}")
    previous = None
    for name, globs, src in sets:
        print(f"\nset {name}: {' '.join(globs)}  ({src})")
        print(f"  replayed {replayed}, would build {builds[name]}")
        if previous is None:
            print("  paths that triggered them, by merges:")
        else:
            print(f"  beyond {previous}: {beyond[name]} merge(s); the paths that triggered those, by merges:")
        common = triggered[name].most_common(args.top or None)
        for path, n in common:
            print(f"    {n:5d}  {printable(path)}")
        rest = len(triggered[name]) - len(common)
        if rest > 0:
            print(f"    ... {rest} more path(s) (--top 0 lists all)")
        previous = name
    print("\n| set | globs | replayed | would build | beyond the previous set |")
    print("| --- | --- | --- | --- | --- |")
    previous = None
    for name, globs, _ in sets:
        shown = " ".join(f"`{g}`" for g in globs)
        print(f"| {name} | {shown} | {replayed} | {builds[name]} | {'-' if previous is None else beyond[name]} |")
        previous = name
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="surrogateescape")
        sys.exit(main(sys.argv[1:]))
    except Usage as e:
        print(f"{ME}: {e}", file=sys.stderr)
        sys.exit(2)
    except GitFailed as e:
        print(f"{ME}: {e}", file=sys.stderr)
        sys.exit(1)
