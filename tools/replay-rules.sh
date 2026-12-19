#!/usr/bin/env bash
# The replay half of `tools/test-run.sh repeat --direct` (gh-ocannl-1377): re-run
# the rules a test's own action is made of, in the build directory dune has
# already built, without asking dune to rebuild anything. dune 3.24 re-runs a
# target-producing rule (a `(test)` stanza's run into `NAME.exe.output`, a
# `(rule (target NAME.actual) ...)`) only when its dependencies change, and
# trusts its database over the file system, so neither `--force` nor deleting
# the target makes it run again; and a clean build directory per iteration is a
# full rebuild (21-23 s of a 22 s `runtest-hello_world_op` iteration on
# mac-studio). So a direct repeat builds once, and then each iteration replays
# those rules here and lets dune's `--force` re-run the alias actions (the
# golden diffs, a run-and-diff action, an inline-test runner) itself.
#
# Not for callers: tools/test-run.sh drives both subcommands.
#
#   replay-rules.sh plan --dune DUNE --build-dir B --rows ROWS --aliases ALIASES --out PLAN
#   replay-rules.sh run --plan PLAN --out DIR [--parents FILE] [--snapshot]
#
# `plan` reads ROWS -- the build phase's processes test-run.sh attributed to
# the named aliases, `ALIAS<TAB>DIR<TAB>SECONDS<TAB>EXIT<TAB>PROG<TAB>ACTION
# [<TAB>TARGET]...`, DIR the process's directory relative to the build
# directory (tools/action-durations.sh --tsv --dirs) -- and asks dune for the
# rule of every file target among them (`dune rules`), dune's own expanded
# form of the action: its directory, programs, arguments, redirections and
# variables, nothing restated here. A row whose only target is the alias
# action needs no plan: dune's `--force` re-runs it. It refuses, before any
# iteration, what a replay cannot reproduce faithfully:
#   - exit 4, NOT RUN: a named alias none of whose processes the build phase
#     ran (a compile error, or an alias with no test of its own);
#   - exit 3, SANDBOXED: a rule dune ran in a sandbox (`(sandbox always)`):
#     its directory and its view of the build tree are dune's to make;
#   - exit 5, UNSUPPORTED: an action form outside the subset below, or a
#     directory target.
# The subset is the one every target rule under test/ and arrayjit/test used
# when this was written: chdir, setenv, run, progn, with-stdout-to,
# with-stderr-to, with-outputs-to, with-stdin-from, ignore-stdout,
# ignore-stderr, ignore-outputs, with-accepted-exit-codes, echo, copy,
# write-file. Rules are ordered so a rule reading another's target runs after it.
#
# `run` replays the plan into DIR. Each run starts in the environment dune
# gives an action -- read afresh from `dune exec --no-build` (the build
# context's PATH, OCAMLPATH, INSIDE_DUNE, DUNE_SOURCEROOT, ... over the
# caller's environment; from dune 3.25 on, less the install staging area
# `exec` adds and an action does not see, STAGED in tools/replay-rules.py),
# plus what dune adds per action and `exec` does not:
# a TMPDIR of its own (removed afterwards) and the build context in
# BUILD_PATH_PREFIX_MAP; dune's per-action DUNE_ACTION_TRACE_DIR is not set.
# Standard input is /dev/null unless the rule redirects it, as under dune, and
# every descriptor this process inherited beyond stdio is passed on (the
# repeat's descendant witness, which a session-escaped child must hold). It
# writes:
#   outputs        every replayed target's bytes, `== REL (N bytes)` before each
#   statuses       `REL: ok` or `REL: exit N` per rule (REL its first target)
#   replay-stdout  what a rule printed to a stdout it did not redirect
#   replay-stderr  the same for stderr
# and exits 0, or 1 when a rule failed (a status its action does not accept),
# as dune would; 2 on usage, 126 when the plan or the environment cannot be
# read. Files a test writes beside its targets (build_files/, logs) stay in
# the build tree between iterations, as they would between two dune runs.
# `--snapshot` executes nothing: it writes `outputs` for the targets as they
# stand -- dune's own run of the same rules, right after the build phase,
# which the repeat compares with the first replay (the replay's fidelity
# witness). `--parents FILE` records this process's pid there, so the
# per-test cap's watcher (tools/per-test-cap.sh) times the processes it
# starts as it times dune's.
#
# Boundary: a rule that only copies or concatenates a replayed output
# without starting a process is in no row, so it is not replayed; the
# `outputs` record still holds the replayed bytes it would copy.

set -u
command -v python3 >/dev/null 2>&1 || { echo "replay-rules: python3 is required" >&2; exit 126; }
# PEP 538: a python started under the C locale coerces it and exports LC_CTYPE to
# every child -- a variable dune never gives an action. Disabled for this process,
# and the switch taken back out of its environment before anything is spawned.
[ -n "${PYTHONCOERCECLOCALE+set}" ] || export PYTHONCOERCECLOCALE=0 REPLAY_RULES_COERCE_UNSET=1
exec python3 -B "$(dirname -- "$0")/replay-rules.py" "$@"
