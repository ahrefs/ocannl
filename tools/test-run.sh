#!/usr/bin/env bash
# Run dune test targets (`dune runtest ...`, `dune build @slow`, directory
# aliases) with a correct, compact, machine-readable verdict -- so that nobody,
# and especially no coding agent, hand-rolls shell around dune again.
#
# Each ingredient answers a failure mode that has actually cost a session:
#   - Unpiped status: `dune runtest 2>&1 | tail` reports TAIL's status (no
#     pipefail), so a promotion diff reads as a green run.
#   - No `status` variable anywhere: in zsh it is a read-only alias for `$?`,
#     so ad-hoc wrappers that use it die before printing their sentinel and a
#     green suite looks failed.
#   - A wall-clock cap: a hung run (macOS XProtect stalling a fresh exe, a
#     wedged backend) otherwise strands whatever is waiting on it. And one per
#     TEST, with a device query before a GPU batch starts: a faulted GPU makes
#     every later test spin, which the run's cap alone let run for 32 minutes
#     (gh-ocannl-1211; see tools/per-test-cap.sh and tools/device-probe.sh).
#   - A verdict FILE, not a process probe: waiter loops on `pgrep -x dune`
#     match the editor's immortal `dune ocaml-merlin` daemons and spin forever
#     (one PR review accumulated ten such stranded shells); `kill -0 $pid` can
#     latch onto a recycled pid, and answers yes for a ZOMBIE -- which is why
#     every liveness question here reads process state too (proc_alive,
#     group_alive). `wait` here polls for the verdict file with a hard timeout,
#     so it cannot strand.
#   - No credential in dune's environment: dune records every spawned
#     process's environment in the worktree's `_build/trace.csexp`, so a
#     session's GH_TOKEN sat in every checkout an agent greps (gh-ocannl-1280).
#     The deny-list is tools/credential-env.sh, shared with the sweep and
#     machine-verify; everything else (opam, PATH, OCANNL_*) passes through.
#
# Native wave workers follow their brief's `execution slot --bg` plus
# `bg-run.sh wait` form. `wait last` is only for a run launched without --bg;
# the wave brief supplies the run record and readiness boundary for --bg runs.
#
# Failure digest boundary (gh-ocannl-2345, gh-ocannl-2442): the last 10 MB of
# the run log, with Dune's color and CRLF stripped. Reads column-one Dune File
# locations and their excerpts, the location's opening compiler error (including
# promoted warnings and alerts), and action output delimited by Dune's short,
# verbose or (cd ... && ...) reports (single-line with optional redirections, or
# multiline single-quoted shell commands). A dependency chain can identify a
# locationless Dune error as batch context. Only a chain joins wrapped error
# lines. Ordinary multiline errors contribute their diagnostic head.
# For managed quiet runs via `_resolve` (`run`, `start`, `prepush`, `fresh`,
# `bisect` on `build`, `runtest`, `test`, `exec`), `_resolve` injects
# `--always-show-command-line` after recording `cmd`, so Dune emits a
# `(cd ... && ...)` boundary above every failing or output-producing action
# while leaving silent passing actions quiet. It does not inject when the Dune
# argv before `--` already asks for a bounded display (`--display=short|verbose`
# or `--verbose` and their Cmdliner prefixes) or carries/implies
# `--always-show-command-line` (`--always-show-command-line`, `--release`,
# `-p`/`--for-release-of-packages`, and their prefixes), nor for unknown
# subcommands, leading global options, or `repeat` (which compares raw
# per-iteration stderr streams where Dune's pipe temp paths would add drift).
# Quiet output without a command marker (such as pre-existing logs),
# locationless errors without a failed command report, and text before the first
# recognized block have no action owner. Diagnostic-looking lines there or in
# passing blocks are batch context. Each section displays up to 40 lines. The
# raw log holds the rest. A child replaying complete Dune report syntax is
# indistinguishable from Dune in a flat log.
#
# Usage:
#   tools/test-run.sh run   [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]...
#                           [DUNE ARGS...]             # foreground; digest; dune's status (2: refused)
#   tools/test-run.sh start [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]...
#                           [DUNE ARGS...]             # detached; survives the session
#   tools/test-run.sh plan  [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]...
#                           [DUNE ARGS...]             # what `run` would inject and take; runs nothing
#   tools/test-run.sh repeat [--cap N] [--test-cap N] [--alone] [--targets-file FILE]... N
#                            [DUNE ARGS...]            # compare N isolated runs
#   tools/test-run.sh repeat [--cap N] [--test-cap N] [--alone] [--targets-file FILE]... --direct N
#                            [@DIR/KIND-NAME...] [-j N] # build once, replay the tests N times
#   tools/test-run.sh fresh [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]...
#                           @DIR/KIND-NAME... [-j N]   # one fresh, timed run of named tests
#   tools/test-run.sh bisect [--cap N] [--test-cap N] [--build TARGET]... [--targets-file FILE]...
#                            [--no-first-parent] GOOD BAD [TARGET...]
#                                                    # the first commit that turns TARGETs red
#                                                    # (tools/bisect-steps.sh says how)
#   tools/test-run.sh status [RUN|last]                # one-shot, never blocks
#   tools/test-run.sh wait   [RUN|last] [--timeout N]  # bounded; exits with the run's status
#   tools/test-run.sh recover-query                    # recover an exited query (see boundary below)
#   tools/test-run.sh stop   [RUN|last]                # TERM the run's process group
#   tools/test-run.sh list [--all]                     # this worktree's runs (--all: every
#                                                      # worktree's) and their states
#   tools/test-run.sh paths FIELD [RUN|last]          # one absolute path (see below)
#   tools/test-run.sh lock-status [RUN|last]          # idle/held; exits 0/3 (2 error)
#   tools/test-run.sh idle                             # 0 idle, 3 locked, 2 unreadable
#                                                     # snapshot, not a reservation
#   tools/test-run.sh affected [--referenced-only] [--gpu-gated] [--targets-out FILE] [--why ALIAS|all] [--harnesses] --since BASE | REV | REV..REV | --files PATH...
#                                                      # (REV and REV..REV are positional:
#                                                      # --since takes no range)
#                                                      # the per-test aliases a change reaches,
#                                                      # link-only ones last; runs none;
#                                                      # --targets-out writes the direct tier
#                                                      # atomically for --targets-file;
#                                                      # each slow- alias reports its backend
#                                                      # on stderr;
#                                                      # --why explains one on stderr;
#                                                      # --harnesses prints the harness
#                                                      # commands instead, without dune
#                                                      # or the worktree lock
#                                                      # (tools/affected-tests.sh)
#   tools/test-run.sh affected --harness-census [MEMBER] # what each harness reaches, and
#                                                      # through which token; no dune,
#                                                      # no lock either
#   tools/test-run.sh aliases PATH...                 # a test's per-test aliases, by family;
#                                                      # runs none
#   tools/test-run.sh prepush --since BASE|OLD..NEW [--referenced-only] [--start] [--cap N] [--test-cap N] [--expect-backend B]...
#                             [build [DUNE OPTIONS...]] # the pre-push run: affected's default
#                                                      # list without slow-/train-, as `run`
#   tools/test-run.sh prepush --since BASE|OLD..NEW --list  # that list, one alias per line; runs none
#
# Query recovery boundary: `recover-query` reads only this worktree/state root's
# owner pointer and lock census. Queries record a dedicated process group and a
# keeper's start token while alive. Recovery refuses a live query, changed query
# identity, missing evidence, and ANY holder outside that group before signalling
# anyone. Failed keeper proof refuses while the same lock remains held; a free
# lock or changed owner ends this retirement path without further signals.
# An ownership change after successful proof at the per-signal guard still
# refuses. A setsid descendant is deliberately unattributable: inspect it
# manually with `lsof` on the lock from `paths lock`. Never delete the lock.
# The keeper closes fd 9 and all streams; it reserves the group until the query
# exits and the lock becomes free. Old query records have no recovery authority.
# INT/TERM/HUP are forwarded. SIGKILL or an unforwarded caller-group signal can
# leave the isolated query running; recovery refuses it until it exits.
#
# `prepush --since BASE` (gh-ocannl-1829) is the pre-push run as one command:
# `affected --for-prepush --since BASE`'s list (link-only aliases included
# except for comment-only library changes, as defined by affected) without
# its `slow-` and `train-` members, handed to one Dune build via
# `run [OPTIONS] --targets-file LIST [build DUNE OPTIONS...]` (one verdict,
# digest and exit status). For selected scans, prepush enables Dune's
# dependency paths. Attached prepush, wait and
# running status report the first matching failure and its log as soon as
# Dune reports it. The notice is advisory and follows Dune's error timing,
# including an explicit `--error-reporting=deterministic`.
# The membership reader accepts one top-level scans alias in
# test/operations/dune with literal relative per-test alias dependencies.
# The read-only _prepush-scan-members probe uses the same reader with exact
# selected alias operands. It reads that one file and takes no worktree lock.
# The log reader accepts only Dune's column-one `-> required by alias` lines
# naming an exact selected member. Other membership shapes, other diagnostics
# and explicit build roots leave the ordinary verdict as the only report.
# `--start` uses `start` instead;
# follow a successful launch with `wait last` or `wait DIR`. An empty kept
# list exits 2: nothing started, so there is no run to wait for. It cannot be
# combined with `--list`. No per-PR CI job runs either family: the nightly
# run builds `@train`, and no CI job runs `@slow`. So the `slow-` members left
# off are named on stderr, each on a `prepush: slow:` line, and the `train-`
# ones named on `prepush: train:` lines, for the caller to run those the
# change exercises. `--list` prints the list instead (a valid --targets-file,
# empty when nothing is left) and runs nothing: the form for a
# fleet leg, whose runner is one plain command line, `... execution leg ...
# --file LIST -- env OCANNL_BACKEND=B tools/test-run.sh run --expect-backend B
# --targets-file '{file}'`. Every line `affected` prints must be one `@`
# operand naming a `runtest-`, `slow-` or `train-` alias (an allowlist): any
# other line refuses the whole list (exit 2). The verdict is read from
# `affected`'s trailer, the last line of its stderr (`affected: verdict=ok|
# cross-cutting|incomplete|cross-cutting,incomplete`, gh-ocannl-1921), never
# from its prose: a stderr without that line, or one disagreeing with its exit
# status, refuses too (exit 2). Nothing runs when `affected`
# fails (exit 2) or says cross-cutting (exit 2: a full-suite run on a CPU-only
# box owns the list then, AGENTS.md), nor when its list is incomplete (exit 3: a changed path is
# UNMAPPED); `--list` then still prints what it found and exits 3. A list with
# no `runtest-` alias runs nothing and exits 0. `--targets-file` is refused
# (the list is affected's): name any further alias after `build`.
# The shell harnesses are no dune aliases, so the run does not hold them
# (gh-ocannl-1929): the commands `affected --harnesses --since BASE` prints
# are NAMED, not run, as the last lines of stderr -- a count line, one
# `test-run: prepush: harness: CMD` each, and a closing line naming the one
# command that runs them, `tools/test-harnesses.sh --affected --since BASE`
# (one --cpu slot, which it takes itself, and one footer) -- after the run's
# verdict, after `--list`'s list, and after a cross-cutting or incomplete
# refusal alike, for the caller to run before pushing. They change no exit
# status. A change reaching no harness (most `.ml`-only ones) prints no such
# line; an `affected --harnesses` that fails runs nothing (exit 2).
#
# `prepush --since OLD..NEW` asks `affected OLD..NEW` instead, its range form:
# the change between two revisions, whatever HEAD and the tree are, with the
# reach still read from the tree. It is for a caller whose change no branch
# names: tools/merge-build-check.sh asks MERGE_BASE..HEAD_SIDE of a merge
# commit, and of the base alone under the same two parents, so both builds
# list the same change. Everything else is as for a base; the closing harness
# line names no one command, since tools/test-harnesses.sh --affected takes a
# base or paths.
#
# `prepush --referenced-only` (gh-ocannl-2072) requires a complete default
# CROSS-CUTTING verdict, then asks affected for its first tier:
# only that tier is filtered and launched (with --start or --list too), but
# slow- names always come from the full default list, including link-only ones.
# Its recorded verdict and closing scope line say FIRST TIER ONLY: a batch
# does not stand for the full reach. A wide first tier still refuses as cross-cutting;
# incomplete and invalid lists keep the same refusal. Run the tests exercising
# the change beside this tier, and the applicable full-list slow- aliases,
# named in the PR body.
#
# `--targets-file FILE` (repeatable; gh-ocannl-1740) adds the aliases FILE lists
# to dune's argv, after its own words (before dune's `--`, if any): one `@`
# operand per line, `#` comment lines and blank lines skipped, a relative FILE
# read from the caller's directory. With no DUNE ARGS the subcommand is
# `build`, and any other subcommand is refused; a file listing no alias, or a
# line that is not one `@` operand, is refused before anything runs (exit 2).
# It is how a long list reaches a batch without the caller's shell expanding
# it: `affected ... >F` (its stdout is one alias per line) or `aliases ... >F`,
# then `run --targets-file F build -j 4`. The alias check below reads the
# listed aliases as it reads written ones. `--cpu` and `--gpu` are the fleet
# slot's options, never this script's: written here -- among any launching
# subcommand's options (`run`, `start`, `plan`, `fresh`, `repeat`, `bisect`)
# or among the dune arguments after them -- they are refused (exit 2) with the
# slot's spelling (refuse_slot_option), rather than reaching dune as its
# subcommand or as a repeat count.
#
# Every value option takes its value spaced or after `=` alike (`--cap 900`,
# `--cap=900`; `--test-cap`, `--expect-backend`, `--targets-file`, bisect's
# `--build`, wait's `--timeout`), and an empty value is refused as a missing
# one (opt_value). A flag takes no value: `--alone=1`, `--direct=1`,
# `--no-first-parent=x` (and affected's `--referenced-only=x`) are refused by
# name (opt_flag), as is an option repeat does not take before its count. A
# query (`status`, `wait`, `stop`, `paths`, `lock-status`) names one run at
# most, and a word beginning with `-` that is not its option is refused as
# unknown rather than looked up as a run (take_run_ref); `list` takes no
# arguments. Every such refusal exits 2.
#
# `aliases PATH...` lists the per-test aliases dune defines for each PATH,
# grouped by family -- `runtest` (in `dune runtest`), `slow` (`dune build
# @slow` only), `train` (`dune build @train` only) -- so a batch built from the
# files a change touches asks for `slow-NAME` where that is the test's alias
# (gh-ocannl-1740). A file `DIR/NAME.EXT...` (a test's source, its golden) is
# the test NAME: DIR's aliases FAMILY-NAME and FAMILY-NAME-VARIANT, or, where
# there are none, FAMILY-P for the longest P that NAME extends as P-SUFFIX (a
# qualified golden, `NAME-BACKEND-0-0.log.expected`, is its test's); a
# directory, or its `dune` file, is every per-test alias of that directory.
# It asks `dune show aliases` (building nothing) under the worktree lock, as
# `affected` does. The output is a valid --targets-file: a `# FAMILY` comment
# line, then one `@DIR/ALIAS` per line. It reads names, not the build graph:
# a helper module or an inline-test library's source names no test, and is
# reported on stderr with a pointer to `affected --files`, which follows the
# graph. Exit 0, every PATH found; 1, some PATH found nothing (the others are
# listed); 2, refused (a path outside the worktree or in no directory, a
# listing that did not read as dune's, a run holding the worktree).
#
# `last` is the run this worktree published most recently, and a launch is
# published only once this script runs it -- after the worktree lock, before the
# fleet slot it takes itself. A launch queued behind a wrapper that waits first
# (`fleet-worker.sh execution slot --wait-window -- tools/test-run.sh run ...`)
# is no run yet, so `status last` and `wait last` FOLLOW (gh-ocannl-1830): while
# a launch of this worktree is in flight unpublished (read off the process
# table, see proc_table_perl), a finished `last` is not their answer -- `status
# last` says `queued:` (exit 3), and `wait last` waits for the launch to
# publish, then for its run, timing out as any wait does (124, re-issued). A
# launch they saw that ended without publishing (its slot refused, the lock
# held) leaves `last` on the run before it: then both refuse to answer for that
# run (`unpublished:`; status 1, wait 2), which stays readable by name. A named
# run (`wait RUN`) is waited for alone, as before. `list` lists this
# worktree's runs only (`--all`: the whole state root's).
# Each queued census line is PID [worktree and state-root provenance] ARGV.
# Its boundary is exec argv plus cwd: script path, env -C and env assignments
# are recognized; shell text and process environments are never interpreted.
# Unknown directories/roots remain included, with the reason printed. The
# `queued: a launch in this worktree has not published its run yet:` prefix
# and the argv truncation budget are stable.
#
# Read-only queries: `paths run [RUN|last]` resolves a recorded run (default last).
# `paths executed [RUN|last]` gives the finished run's test-action inventory
# (exit 2 when unavailable). An empty file means a complete trace held no
# matching test action, including when dune reused every test.
# `paths worktree|runs|lock|owner|last [RUN|last]` without a run names THIS
# script's worktree and state root, even before its first launch; with a run it
# names that run's recorded worktree/state (including legacy in-tree locks).
# Absolute run references do not inspect the unrelated current state root;
# current relative paths are interpreted at this worktree, ignoring CDPATH.
# `paths last` names the pointer FILE, not the run it points to. Output is one
# raw absolute path and a newline, never shell code. Query paths must contain
# no CR or LF (refused with exit 2); the launch metadata format is unchanged.
# Exit 2 also means invalid input
# or unavailable metadata. `lock-status` without a run probes THIS worktree's
# current and legacy locks; with a run, only its recorded lock. It prints idle
# (0) or held (3); an unreadable lock is an error (2), never idle. These are
# snapshots, not reservations or evidence that a particular process is alive.
# Neither query creates state, publishes pointers, or launches a toolchain.
# Missing state directories are supported. Parent traversal must resolve through
# the launch shell; unresolved missing/.. is refused (2). Native drive paths may
# resolve missing/.. even where POSIX spellings do not. Queries follow that shell.
# A missing suffix is refused if symlink-parent traversal gives logical cd and
# physical mkdir different existing prefixes. Already resolved roots still work.
#
# `repeat` runs each iteration through dune in a freshly cleaned, cache-disabled
# build context, keeps its separate stdout/stderr and exit status, and compares
# every pair. `--alone` adds `-j 1`,
# so no sibling dune action overlaps the selected target. Unlike `run`/`start`,
# `repeat` never injects the GPU `-j` cap (see width_cap below): an isolation tool
# runs at the width it is given, so on a capped box pass `--alone` or `-j` yourself. Its cap is per
# iteration; N must be at least 2. An stdout/status difference is red (exit 1
# when dune itself stayed green); stderr-only drift is reported distinctly but
# is not red. Any red dune iteration keeps a nonzero dune status. It has `run`'s
# two bounds (gh-ocannl-1252), decided once by the same resolution of the batch:
# the per-test cap beside each iteration's dune, and on a GPU batch the device
# probe before each iteration; a test past the cap, or a device that does not
# answer, ends the whole set (TIMEOUT 142, DEVICE UNHEALTHY 69), since every
# later iteration would hang on the same wedged device.
#
# The clean context per iteration is the price of re-executing through dune
# (gh-ocannl-1252 asked whether it is needed): dune 3.24 re-runs a
# target-producing rule only when its dependencies change, and the rebuild half
# of the price cannot come from dune's shared cache. Measured on mac-studio
# (dune 3.24.2): under the default `--cache=enabled-except-user-rules` dune
# stores nothing for this workspace's rules, compiles included (a fresh
# DUNE_CACHE_ROOT held 0 files after building arrayjit/lib), and a
# `runtest-hello_world_op` iteration took 21-23s at -j 4 under it and under
# `--cache=disabled` alike; `--cache=enabled` stores everything, the test runs
# too, which restores a test's output instead of re-running it. So `repeat`
# keeps `--cache=disabled`, which says what it means.
#
# `repeat --direct` (gh-ocannl-1377) pays the rebuild once. Its operands are
# `fresh`'s (per-test aliases and -j N). A build phase -- a clean iteration
# into the set's own build directory, with a trace -- builds the tests and runs
# them once; the plan then reads from that trace which processes are each named
# test's own action (the rule `fresh` times a test by), asks dune for their
# rules (`dune rules`: the expanded action, its directory, programs, arguments,
# redirections and variables) and keeps a snapshot of their targets as dune's
# own run left them. Each iteration then replays those rules in the built tree
# (tools/replay-rules.sh: in the environment `dune exec --no-build` reports for
# the build context, plus the per-action TMPDIR and BUILD_PATH_PREFIX_MAP dune
# adds) and runs dune's `--force` over the aliases, which re-runs their own
# actions -- the golden diffs, a run-and-diff rule, an inline-test runner --
# and rebuilds nothing. A pair compares dune's streams and status as above,
# plus the replayed rules' outputs, statuses and printed stdout (red) and
# stderr (diagnostic). The first replay is also compared with the snapshot:
# replays that agree with each other but not with dune's own run are REPLAY
# DIVERGED (exit 1), a replay that did not reproduce the rules' conditions,
# never a stable test. Refused before any iteration (exit 2, DIRECT REFUSED or
# NOT RUN): a rule dune ran in a sandbox, an action outside the replayed forms,
# a named test none of whose processes ran; a build phase that failed before
# running a named test is BUILD FAILED with its status. The per-test cap
# times the replay's processes as it times dune's, and a GPU batch's device
# probe precedes the build phase and every iteration. What a direct iteration
# does NOT reproduce, beside a sandbox: dune's own scheduling of the named
# tests beside each other (a replay runs them one after another, so `--alone`
# narrows only the build phase and dune's --force), and a fresh build tree (a
# file a test leaves beside its targets is there for the next iteration, as it
# would be for a second dune run).
#
# `fresh` runs the named per-test aliases once, as `run` does (cap, slot, width,
# digest), but fresh: dune is given a build directory of the run's own
# (`<run>/build`, removed when the run ends), `--force` and `--cache=disabled`,
# so every action the aliases reach executes -- and none of it lands in the
# worktree's `_build`, so nothing there is cleaned, invalidated or rebuilt.
# (The runner's own helpers -- the backend readers on a fleet box, a GPU
# batch's device probe -- still build there, as they do for `run`, which only
# brings those helpers up to date.)
# The price is compiling the tests' closure in that directory (some ten
# seconds at -j 4 on mac-studio). There is no in-place alternative: dune 3.24 re-runs a
# target-producing rule -- a `(test)` stanza's run, a `(target x.actual)`
# producer -- only when its rule or dependencies change. `--force` re-runs
# alias actions alone, and deleting the target from `_build` does NOT re-run
# its rule: dune trusts its database, and the alias's `diff` then reads a
# missing file and queues the deletion of the `.expected` as a promotion.
# The operands are per-test aliases only, `@DIR/runtest-NAME`, `@DIR/slow-NAME`
# or `@DIR/train-NAME` (`@@` for DIR alone), each named once, plus `-j N`;
# anything else is refused before dune runs. The digest adds each named test's
# wall time from the run's dune trace (`timings` in the run directory): the
# seconds of the processes that are its action -- the alias's own action
# (`@DIR/KIND-NAME`, or one in a subdirectory for a recursive `@`) or the
# producer of an output in DIR named after the test, `NAME.<EXT>` with any
# extension but a compile artifact's (`NAME.exe.output` for a `(test)`
# stanza, `NAME.actual`, `NAME.ll.actual`, `NAME.coverage`; any target of the
# process counts), a final `-VARIANT` of NAME read as `.VARIANT` too
# (`runtest-x-extension` writes `x.extension.actual`); failing both, the runs
# of `NAME.exe` in DIR that no other named test claimed; failing those, the
# one alias action that ran in DIR when the trace names it by its digest alone
# (dune >= 3.25) and no other named test of DIR is still without a process --
# summed, with their count, exits and which rule matched (`action`, `program`
# or `anonymous`). A
# named test with no such process is NOT RUN: no process of the run is its
# action, so there is no fresh time to report, and a run
# that was otherwise green exits 2 under that verdict, naming it; one whose
# times could not be read is UNTIMED, exit 1. Times are wall-clock under the
# box's load and the batch's own parallelism -- a test overlapping the
# closure's compiles or another named test shares the machine with them;
# name one test, or pass -j 1, to time it alone. A red fresh run cannot be
# promoted from the worktree (its build directory is gone): rerun it with `run`.
#
# Exit codes: `run` and `wait` exit with dune's status, with THREE substitutions.
# A run the fleet's run-time slot refused (see plan_slot below) exits 75 under
# the verdict `SLOT REFUSED`: nothing ran, and the fleet's own line says why.
# And an invocation dune's own CLI refused -- an unknown option or subcommand, a
# missing or malformed operand -- exits 2, this script's usage code, under the
# verdict `INVOCATION REFUSED`. dune prints `dune: <complaint>` then `Usage:
# dune ...`, exits 1 and runs nothing, and that 1 is not a test result: read as
# one it sends a session debugging code that was never compiled (staging#652).
# The recorded status (the `exit:` sentinel, `status`, `list`) stays dune's
# own 1; the substitution is the caller-facing one, so a caller branching on
# the status needs no log parsing to tell "fix the command line" from "read
# the failures". And a red run whose own dune trace holds a failed build step
# -- a process that exited nonzero producing only compile artifacts: a type
# error, a ppx or link failure -- exits 65 under the verdict `BUILD FAILED`:
# the tests needing that step never ran, so the red is not a test's verdict,
# and an output an earlier run left under `_build` is not this run's (the
# digest names the build steps, and the stale outputs of the tests the argv
# names; see record_build_failures, gh-ocannl-1547). A run in which a test
# failed and a build step too is BUILD FAILED: its red cannot be read as the
# tests' alone. `repeat` preserves the
# first nonzero dune status, or exits 1 when otherwise-green stdout/statuses
# differ, and exits 2 with the same verdict when its first iteration is refused
# (there is nothing to repeat) (142 = the cap expired -- for `run`/`start`
# the run's or a test's, for `repeat` an iteration's or a test's -- 69 = a GPU
# batch's device probe found the device wedged and dune never started, 143/130 = cancelled, 137 = SIGKILLed, 124 = `wait` itself
# timed out; dune never reaches those on its own). `status` exits 0 finished, 3 still running
# (or verdict publication in flight), 1 died without a verdict. Usage and lock
# refusals exit 2 -- every one of them, including EITHER misplacement of this
# script's own options: before the subcommand (`--cap 5400 run ...`) and after
# the dune arguments (`run build @alias --cap 900`). Options go in between:
# `run --cap 5400 build @alias`. The second misplacement is also refused BEFORE
# dune is spawned, by the scan below, because for those two words the correct
# order is known and the message can name it; every other refusal is dune's
# to make and is recognised afterwards in the digest, quoting dune's complaint.
# But a launcher that swallows the status -- e.g. an agent harness's background
# mode reporting its own wrapper's 0 -- turns that refusal into a false green,
# so read the message, not only the code: a usage error runs no tests at all.
# A red run whose log carries, at a line's start, the line a GPU backend's
# device-init deadline writes before its process dies by SIGALRM
# (gh-ocannl-1281) keeps dune's status under the verdict `WEDGED DEVICE`, and
# the digest quotes that line: the device, not the tests, is what to read.
# With `--expect-backend`, an unread batch or a backend-holding batch missing
# an expected backend exits 2 under `BACKEND REFUSED` before dune starts.
# A resolved batch holding no backend runs with a vacuous-pin note when no
# alias was skipped (see plan_backend_check). A `dune build` naming an alias dune does not know
# (`@test/operations/runtest-misspelt`) exits 2 under the verdict `ALIAS
# REFUSED`, asked of dune before the batch's backends, the slot or the device
# probe, and dune's build never started (see plan_aliases); a refused
# `runtest-NAME` whose test the directory has as `slow-NAME` or `train-NAME`
# (or any of the three for another) names that alias too. And where the
# batch's backends are resolved (a fleet slot, a width hazard, `plan`,
# `--expect-backend`), a tree carrying a backend marker env_var_deps refuses
# -- `; ocannl-backend: …` malformed, misplaced, or twice on one stanza --
# exits 2 under the verdict `MARKER REFUSED`, the digest naming each marker's
# dune file and line, before the slot and dune: an unreadable marker is not
# read as every backend (tools/batch-backends.sh). And a checkout the launch
# found with unmerged paths -- a merge, rebase or cherry-pick stopped on a
# conflict -- exits 2 under the verdict `UNMERGED REFUSED`, the digest naming
# each path, first of all and with nothing built: HEAD there is one side of an
# operation still in progress, so the run's `source:` commit would not be what
# ran (see unmerged_paths; OCANNL_TOOL_TEST_UNMERGED=allow runs it, and the
# digest then counts the unmerged paths).
#
# Everything after the options is dune's argv, verbatim (default: `runtest`):
#   tools/test-run.sh run runtest test/operations
#   tools/test-run.sh run build @slow
#   OCANNL_BACKEND=cuda tools/test-run.sh run runtest
#
# Prefer `run`. In an agent harness, launch `run` through the harness's own
# background mode and let the harness notify on exit -- that already removes
# every reason to write a waiter. `start`/`wait` exist only for a run that must
# outlive the launching session. The cap defaults to $OCANNL_TOOL_TEST_CAP,
# or 14400s for targets reaching @slow, 7200s for targets reaching the
# training aliases (@train, train-NAME), and 3600s otherwise;
# `--cap 0` disables it (then supply your own bound). `--expect-backend B`
# (repeatable) refuses unread batches and batches holding backends that lack
# B before dune starts (BACKEND REFUSED, exit 2). A resolved backend-free batch
# with no skipped aliases runs with a note in the announcements, log and digest
# (gh-ocannl-2309).
# Pass the GPU backend a GPU-box leg is for, since a batch there that resolves
# to cc alone is green and tests nothing on the GPU (gh-ocannl-1433).
# `--test-cap N` bounds each
# process dune starts (each test, in a test batch) and ENDS the run when one
# outlives it, as the run's own cap would; N (or $OCANNL_TOOL_PER_TEST_CAP)
# applies to any batch and 0 lifts it. By default, 1500s applies to a GPU batch
# whose targets reach neither slow nor training aliases (see plan_test_cap,
# test_cap_watch). A GPU batch
# also first asks each of its GPU backends for a fresh device query, and
# refuses to start dune when one does not answer (DEVICE UNHEALTHY, exit 69;
# see tools/device-probe.sh). `repeat` takes both bounds too (see above).
#
# One run at a time per worktree, enforced with an flock: a second `run`/`start`/`repeat`
# refuses loudly, naming the run or query holding it, instead of queueing behind dune's
# own lock -- "I lost track of a run so I started another" is exactly the spiral
# this script exists to prevent. Wait for a query; `stop` a truly stale run.
# A run with a published verdict can still have descendants holding fd 9;
# its refusal reports that verdict and says stopping that run is safe.
# The lock, its owner pointer and the `last` pointer live under the runs
# directory ($OCANNL_TOOL_TEST_RUNS, default ~/.ocannl-test-runs), keyed by the
# worktree's path -- never in the worktree, which a run leaves exactly as it
# found it. A run is two processes: this launching shell, which takes the lock
# and publishes the run, and a perl supervisor that inherits the lock, caps
# and signals its child -- this script's `_resolve`, which decides the width
# and the fleet slot, runs dune, then records dune's promotion list -- and
# records the verdict (see supervisor_perl).
#
# A run directory also records WHICH source ran, as of the launch: `head` (the
# checkout's HEAD commit) and `dirty` (its `git status --porcelain`, empty when
# clean). Both are optional -- absent outside a Git checkout -- and neither
# says anything about an edit made after the launch, or about ignored files and
# the environment, which are configuration rather than source (see
# record_checkout). The digest prints them as its `source:` line: the commit,
# then `(clean)` or `+ N uncommitted paths`. At the run's end it records
# `elapsed` before publishing `exit`: whole wall-clock seconds from allocation
# of the run directory to verdict publication, including resolution, waits
# and diagnostics before the verdict. The digest reports dune's own
# `promotions` list in place of reading the log for diffs.
# `promotion-files` keeps corrected contents and
# their originals for `tools/promote.sh --from-run RUN`, even after a later build
# replaces dune's list (see record_promotions). And `slowest`, which the digest
# also prints: the five longest processes in the batch's own dune trace (a
# trace file of the run's, never the worktree's `_build/trace.csexp`), with
# their seconds, recorded on every exit path, the caps' included (see
# explicit_trace_file). The same read records `executed` when it has a complete
# run-owned trace. See tools/action-durations.sh for the recognised process
# forms. Each TSV row names the process program and its observed action.
# For additional named file targets it joins trace rows to literal targets
# of unconditional top-level rules with explicit per-test aliases in local
# test-tree dune files. Package-filtered builds, other source roots, directories
# with an alternative dune-file, included stanzas and inherited ownership are
# outside this census.
# Older formats, caller-owned traces, a caller-set DUNE_TRACE and repeat
# sets leave the inventory unavailable. After cancellation, trace diagnostics can
# land after the verdict. A batch naming a test with a sibling golden the batch
# leaves unrun records `sibling-goldens`, which the digest prints too (see
# alias_siblings_perl).
#
# Windows: run it from Git Bash, whose MSYS perl carries the flock and the cap.
# Best-effort even there -- process-group kills may only reach dune itself, not
# its compiler children. A Cygwin bash ships no perl by default, so the
# preflight below refuses it outright rather than letting the lock misreport
# what happened (gh-ocannl-662).

set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C

die() { echo "test-run: $*" >&2; exit 2; }

# One grammar for diagnostic builds, fresh operands and stale-output records.
per_test_alias_re='^@@?[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*/(runtest|slow|train)-[A-Za-z0-9_][A-Za-z0-9_.-]*$'

normalize_cap() { # [VARIABLE OPTION]: `cap` and `--cap` by default
  local var=${1:-cap} opt=${2:---cap} v
  v=${!var}
  # A mistyped cap would reach perl's numeric compare as 0 and silently
  # disable the alarm -- the one property this script must never lose.
  case $v in '' | *[!0-9]*) die "$opt must be a nonnegative integer of seconds (0 disables)" ;; esac
  # Bounded BEFORE arithmetic: an oversized value would wrap in bash's signed
  # arithmetic, and perl's alarm range is signed too. Nine digits is ~31 years.
  [ ${#v} -le 9 ] || die "$opt too large (max 9 digits)"
  # Leading zeroes are accepted as decimal rather than reaching bash as octal.
  printf -v "$var" '%s' "$(( 10#$v ))"
}

# Select only after the complete target intake, before the supervisor starts.
select_run_cap() { # dune argv; cap_default is nonempty for an explicit cap
  cap_why="asked for"
  if [ -z "$cap_default" ]; then
    cap_why="the default"
    if test_cap_reaches_slow "$@" >/dev/null; then
      cap=$SLOW_RUN_CAP_DEFAULT
      cap_why="the slow default; see docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals"
    elif test_cap_reaches_train "$@" >/dev/null; then
      cap=$TRAIN_RUN_CAP_DEFAULT
      cap_why="the training default; see docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals"
    fi
  fi
}

# A value option's operand, written `--opt V` or `--opt=V` (gh-ocannl-1740:
# `run --cap=900 @x` was let through to dune and refused there as misplaced).
# Sets opt_value, and opt_shift to the words the caller shifts. An empty value
# is refused as a missing one: `--test-cap=` taken for "no test cap given"
# would leave the default in force without a word.
opt_value= opt_shift=
opt_value() { # WHAT ARGV...: WHAT names the value in the refusal ("a value", "a file")
  local what=$1
  shift
  case $1 in
    --*=*) opt_value=${1#*=} opt_shift=1 ;;
    *) [ $# -ge 2 ] || die "$1 requires $what"; opt_value=$2 opt_shift=2 ;;
  esac
  [ -n "$opt_value" ] || die "${1%%=*} requires $what"
}

# A flag option (repeat's `--alone` and `--direct`, bisect's
# `--no-first-parent`) takes no value, so `--flag=V` is refused by name. Read
# past, `repeat --alone=1 2 @x` took `--alone=1` for the repeat count, and
# `bisect --no-first-parent=x` met only "unknown option". Every flag's arm
# matches both spellings and calls this first: `--alone | --alone=*)`.
opt_flag() { # OPTION, as written
  case $1 in --*=*) die "${1%%=*} is a flag and takes no value: $1" ;; esac
}

# The run a query names (`status`, `wait`, `stop`, `paths`, `lock-status`): one
# word at most, and never one beginning with `-`, which is an option the
# subcommand does not take. Looked up as a run, `wait --cpu` failed as "no such
# run", and `wait --timout=60 last` waited on `last` with the default budget,
# the later word silently winning. Sets query_ref; the caller defaults it.
query_ref=
take_run_ref() { # USAGE WORD: USAGE is the subcommand's synopsis
  case $2 in
    -*) die "$sub: unknown option $2
  usage: tools/test-run.sh $1" ;;
  esac
  [ -z "$query_ref" ] || die "$sub: one run at most, got $query_ref and $2
  usage: tools/test-run.sh $1"
  query_ref=$2
}

# The fleet's slot kinds are fleet-worker.sh's options, never this script's.
# Let through, `run --cpu` made the word dune's subcommand (dune answered
# "COMMAND name is missing"), `repeat --cpu 2` read it as the repeat count,
# and `run build @x --cpu` handed dune an unknown option (gh-ocannl-1734).
refuse_slot_option() { # OPTION, as written
  local takes
  case $sub in
    repeat) takes="repeat takes no slot of its own (its iterations run as given)" ;;
    bisect) takes="on a fleet box each of the bisect's runs takes the slot itself, as --cpu where none of the batch's backends holds a GPU" ;;
    plan) takes="plan names the slot run would take, as --cpu where none of the batch's backends holds a GPU" ;;
    *) takes="on a fleet box $sub takes the slot itself, as --cpu where none of the batch's backends holds a GPU" ;;
  esac
  die "$1 is not an option of tools/test-run.sh but of the fleet's run-time slot: $takes; to choose the kind, wrap the launch: fleet-worker.sh execution slot ${1%%=*} -- tools/test-run.sh $sub ..."
}

# Dune reads its first word as the subcommand, so a leading alias is `build`
# forgotten (gh-ocannl-2668): handed on, `run @x/runtest-a` took the lock, the
# readers and the slot (as --gpu: the batch's backends unread) before dune
# answered `unknown command`, and the run's exit 1 read as a red test. Not
# for `fresh` or `repeat --direct`, whose operands are aliases.
refuse_leading_alias() { # FORM DUNE-ARGS...: FORM is the usage up to the verb
  local form=$1
  shift
  case ${1-} in
    @*) die "$sub: $1 is an alias, and dune reads its first word as the subcommand: write dune's build before it, tools/test-run.sh $form build @TARGET..." ;;
  esac
}

reject_misplaced_options() {
  # dune has no `--cap`, `--test-cap`, `--alone` or `--direct`, so any of them among the arguments
  # FORWARDED to dune is this script's options written on the wrong side of the
  # target -- never something a caller could mean. Left to reach dune it exits 1
  # with `dune: unknown option`, having built nothing; the digest would now
  # report that as INVOCATION REFUSED, but only this guard knows the correct
  # order, so it refuses first and names it, without spawning dune at all.
  # The scan stops at dune's own `--`, past which the words belong to an
  # executable (`run exec foo.exe -- --cap 900` passes its cap to foo.exe).
  for arg do
    [ "$arg" != -- ] || return 0
    case $arg in
      --) return 0 ;;
      --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$arg" ;;
      --start | --start=* | --referenced-only | --referenced-only=*)
        [ "$sub" != prepush ] || die "$arg belongs before the dune arguments, not after them:
  tools/test-run.sh $pp_usage
  dune has no such option, so this would have exited 1 having run nothing." ;;
      --cap | --cap=* | --alone | --alone=* | --test-cap | --test-cap=* | --direct | --direct=* | \
        --expect-backend | --expect-backend=* | --targets-file | --targets-file=*)
        case $sub in
          repeat) form='repeat [--cap N] [--test-cap N] [--alone] [--direct] [--targets-file FILE]... N [DUNE ARGS...]' ;;
          fresh) form='fresh [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]... @DIR/KIND-NAME... [-j N]' ;;
          bisect) form=$bisect_usage ;;
          prepush) form=$pp_usage ;;
          *) form="$sub [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]... [DUNE ARGS...]" ;;
        esac
        die "$arg belongs before the dune arguments, not after them:
  tools/test-run.sh $form
  dune has no such option, so this would have exited 1 having run nothing." ;;
    esac
  done
}

# `--targets-file FILE` (gh-ocannl-1740): a batch's aliases from a file, one
# per line, so a long list -- `affected`'s output, `aliases`'s -- reaches dune
# without being pasted into the command line or expanded by the caller's shell.
# A relative FILE is the caller's, read from the directory the caller was in.
# Blank lines and `#` comment lines are skipped, a CR before the newline is
# dropped and the words are trimmed; every other line is one `@` alias operand
# and nothing else, so no line can carry an option or a second word into
# dune's argv. An operand is `@` or `@@` and then only the characters an alias
# path holds -- letters, digits, `_`, `-`, `+`, `.` and `/`, the set the
# alias-listing readers below accept -- so a pasted
# `@DIR/NAME,` or a quoted `"@DIR/NAME"` is refused naming its line, before
# dune runs, rather than reaching dune as a target no stanza defines (a stray
# comma once ended a batch in a misleading backend refusal). A file with no
# alias at all is refused: `dune build` with no target builds the default
# alias, a long build that tests nothing.
# Single authoritative --targets-file operand allowlist, also read by
# tools/affected-tests.sh --targets-out so producer and consumer cannot drift.
TARGETS_OPERAND_RE='^@@?[A-Za-z0-9_.+/-]+$'
read_targets_files() { # FILE... -> targets_list
  local f path line n
  targets_list=()
  for f do
    case $f in
      '') die "--targets-file requires a file" ;;
      /* | [A-Za-z]:[/\\]*) path=$f ;;
      *) path=$caller_pwd/$f ;;
    esac
    [ -f "$path" ] && [ -r "$path" ] || die "--targets-file $f: no readable file at $path"
    n=0
    while IFS= read -r line || [ -n "$line" ]; do
      n=$((n + 1))
      line=${line%$'\r'}
      line=${line#"${line%%[![:space:]]*}"}
      line=${line%"${line##*[![:space:]]}"}
      case $line in '' | '#'*) continue ;; esac
      case $line in
        *[[:space:]]*) die "--targets-file $f:$n: one alias per line, not: $line" ;;
      esac
      [[ $line =~ $TARGETS_OPERAND_RE ]] ||
        die "--targets-file $f:$n: not an alias operand (@DIR/NAME): $line"
      targets_list+=("$line")
    done <"$path" || die "--targets-file $f: cannot read $path"
  done
  [ ${#targets_list[@]} -gt 0 ] ||
    die "--targets-file $*: no alias listed; dune build with no target would build the default alias and test nothing"
}
# The dune argv with the listed targets after its own words, before dune's own
# `--` where it has one.
targets_splice() { # dune argv -> targets_spliced
  local placed=0 arg
  targets_spliced=()
  for arg do
    if [ "$placed" = 0 ] && [ "$arg" = -- ]; then
      targets_spliced+=("${targets_list[@]}")
      placed=1
    fi
    targets_spliced+=("$arg")
  done
  [ "$placed" = 1 ] || targets_spliced+=("${targets_list[@]}")
}

# The GPU width cap (gh-ocannl-983, gh-ocannl-1033). A box that reaches its GPU
# through WSL2's `/dev/dxg` bridge overflows the bridge's VM-bus ring when the
# suite's test executables hold the device at once, and the runtime reports the
# lost messages as device/binary/stream-creation refusals -- a red suite in
# exactly the stanzas a real backend regression lands in. tools/sweep.sh has
# capped its unit there since 2026-09-05; every other way in ran at dune's
# default width, and an hour of box time plus a misleading bisect went into
# rediscovering the cap.
#
# A native boot has limits of its own, and the fleet runs several correctness
# batches at once on each native GPU box (lukstafi/ludics-lite#316 and ludics-lite#344),
# measured at a width per batch: minix's small SDMA queue pool is device-wide,
# so hip batches at dune's default can drain it between them, and tuf's and
# rog-nv's slots were measured at -j 8, not at their 16 and 24 cores. rog-nv's
# four slots admit only two batches to its GPU (the fleet's GPU tokens), so the
# other two are CPU batches', and those were only ever measured at -j 8 too
# (gh-ocannl-1065). A slot count that holds only while every caller remembers
# the width is a hazard, not a limit, so the native widths are injected the
# same way. tools/box-jobs.sh decides
# which hazard, if any, this box and backend meet (box_jobs_local_hazard) and
# owns every number.
#
# So a `run`/`start` that expressed NO width at all, on such a box, gets the
# tightest cap any backend the batch can hold meets here injected, and is told
# so -- loudly, because the alternative reading of what follows is a backend
# regression. The "runs dune as given" contract is untouched wherever the
# caller named a width: an explicit `-j`/`--jobs` (in any of dune's spellings,
# and any abbreviation of the long one) is always honored, and only says that
# the cap exists.
#
# The backends are RESOLVED, by tools/batch-backends.sh (gh-ocannl-1066): the
# test configurations through the same Utils resolution a test run makes, the
# stanzas the argv reaches that name a backend by marker, and the argv itself --
# one resolution, which the fleet slot's --cpu/--gpu reads too. It used to be
# OCANNL_BACKEND alone, on the ground that resolving a config file in shell
# could silently halve a legitimate run's width; the resolution is OCaml now,
# and an unreadable answer is every backend, which costs minutes of width, not
# a red suite. Resolving means building the two readers, so it happens only
# where something depends on it: a box where some backend meets a cap, or a
# fleet box's slot (plan_batch). It is the run's first phase (`_resolve`),
# run by the supervisor as the child that later runs dune.
explicit_jobs() { # dune argv; 0 iff it names a width before dune's own `--`
  for arg do
    case $arg in
      # Past the separator the words belong to an executable dune runs.
      --) return 1 ;;
      # `-j`, `-j4`, `-jauto`, `--jobs 4`, `--jobs=4` -- and any unambiguous
      # abbreviation cmdliner accepts for the long form. Erring towards "the
      # caller named a width" is the safe direction: it only declines to inject.
      -j | -j?* | --j?*) return 0 ;;
    esac
  done
  return 1
}

# 0 iff the dune argv chooses its own diff presentation before dune's own `--`
# (the digest's reading of a log depends on it; see `digest`): `--diff-command`
# in either spelling, or an abbreviation cmdliner accepts -- `--dif` already
# names no other option. Erring towards "chosen" is the safe direction: it only
# makes the digest say a promotion is possible rather than absent.
explicit_diff_command() { # dune argv
  for arg do
    case $arg in
      --) return 1 ;;
      --dif*) return 0 ;;
    esac
  done
  return 1
}

# What each hazard is, for the announcements: the condition that was found,
# and why dune's default width is wrong under it.
hazard_name() { # <hazard>; a noun phrase for the host, and the issue behind its cap
  case $1 in
    dxg) printf 'dxg host (gh-ocannl-983)' ;;
    sdma) printf 'small-SDMA-pool host (gh-ocannl-1033)' ;;
    wide-sdma) printf 'native AMD GPU host (lukstafi/ludics-lite#344)' ;;
    nvidia) printf 'native NVIDIA host (gh-ocannl-1033)' ;;
    nvidia-cpu) printf 'the fleet'"'"'s rog-nv-linux (gh-ocannl-1065)' ;;
  esac
}
hazard_found() { # <hazard> <backend> <why the batch holds it>
  case $1 in
    dxg) printf 'This box reaches its GPU through the WSL2
  %s bridge, and this batch can hold %s, which holds that device (%s)' "$(box_jobs_dxg_device)" "$2" "$3" ;;
    sdma) printf 'This box'"'"'s GPU has a small SDMA (copy-engine)
  queue pool, %s allocatable queues for the whole device per its KFD topology
  (%s), and this batch can hold %s (%s), whose every process that copies takes one' \
      "$(box_jobs_sdma_pool)" "$(box_jobs_kfd_topology)" "$2" "$3" ;;
    wide-sdma) printf 'This box'"'"'s AMD GPU reports %s allocatable SDMA
  queues per its KFD topology (%s), and this batch can hold %s (%s), which holds it' \
      "$(box_jobs_sdma_pool)" "$(box_jobs_kfd_topology)" "$2" "$3" ;;
    nvidia) printf 'This is a native NVIDIA boot
  (%s), and this batch can hold %s (%s), which holds its GPU' "$(box_jobs_nvidia_device)" "$2" "$3" ;;
    nvidia-cpu) printf 'This is the fleet'"'"'s rog-nv-linux, natively booted
  (%s), and this batch can hold %s (%s), which shares its correctness slots with the
  batches that hold the GPU' "$(box_jobs_nvidia_device)" "$2" "$3" ;;
  esac
}
hazard_why() { # <hazard>
  case $1 in
    dxg) printf 'At dune'"'"'s default
  width the bridge'"'"'s VM-bus ring overflows, and the suite comes back red in the
  same stanzas a real backend regression lands in (gh-ocannl-983). The cap lives
  in tools/box-jobs.sh, shared with tools/sweep.sh; the refusal signature and the
  recovery are the dxg bullet of
  docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals.' ;;
    sdma) printf 'At dune'"'"'s default width
  the pool can run out (kernel: `No more SDMA queue to allocate`), and a stanza
  aborts in ROCr like a backend regression (gh-ocannl-1029); -j %s keeps the
  fleet'"'"'s %s correctness slots on this box within the %s hip-width measured
  clean between them (lukstafi/ludics-lite#344). The cap lives in
  tools/box-jobs.sh; the signature is in the native-boot bullets of
  docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals.' \
      "$BOX_JOBS_SDMA_SLOT_CAP" "$BOX_JOBS_SDMA_SLOTS" "$BOX_JOBS_SDMA_BUDGET" ;;
    wide-sdma) printf 'The fleet'"'"'s %s correctness
  slots on this box were measured at -j %s each, %s hip-width between them;
  uncapped, a batch here runs at dune'"'"'s default width, and that many at once
  were never measured (lukstafi/ludics-lite#344). The cap lives in
  tools/box-jobs.sh; the evidence is in the native-boot bullets of
  docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals.' \
      "$BOX_JOBS_WIDE_SDMA_SLOTS" "$BOX_JOBS_WIDE_SDMA_SLOT_CAP" "$BOX_JOBS_WIDE_SDMA_BUDGET" ;;
    nvidia) printf 'The fleet runs %s GPU tokens of
  %s correctness slots on this box (lukstafi/ludics-lite#391): the %s cuda
  batches the tokens admit were measured at -j %s each, and three or four such
  batches at once hit a CUDA_ERROR_OUT_OF_MEMORY (lukstafi/ludics-lite#316 and ludics-lite#344); two
  batches at dune'"'"'s default width were never measured (gh-ocannl-1033). The
  cap lives in tools/box-jobs.sh; the evidence is in the native-boot bullets of
  docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals.' \
      "$BOX_JOBS_NATIVE_CUDA_TOKENS" \
      "$BOX_JOBS_NATIVE_NVIDIA_SLOTS" "$BOX_JOBS_NATIVE_CUDA_TOKENS" "$BOX_JOBS_NATIVE_CUDA_CAP" ;;
    nvidia-cpu) printf 'The fleet runs %s correctness slots on
  this box, %s of them GPU tokens (lukstafi/ludics-lite#391), and CPU batches
  there were only ever measured at -j %s; uncapped, %s of them would each run
  as many jobs as the box has cores (gh-ocannl-1065). This run takes its fleet
  slot itself, as `execution slot --cpu` when none of its backends holds a GPU
  (gh-ocannl-1004). The cap lives in tools/box-jobs.sh; the evidence
  is in the native-boot bullets of
  docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals.' \
      "$BOX_JOBS_NATIVE_NVIDIA_SLOTS" "$BOX_JOBS_NATIVE_CUDA_TOKENS" \
      "$BOX_JOBS_NATIVE_CPU_CAP" "$BOX_JOBS_NATIVE_NVIDIA_SLOTS" ;;
  esac
}

width_cap=        # the width to inject, empty for none
width_announce=   # what to say about it, on stderr and in the run's log
plan_width_cap() { # dune argv; after plan_batch
  local cap hazard backend
  width_cap= width_announce=
  [ -n "$batch_resolved" ] || return 0
  batch_width
  cap=$batch_width_cap hazard=$batch_width_hazard backend=$batch_width_backend
  [ -n "$cap" ] || return 0
  if explicit_jobs "$@"; then
    width_announce="$(hazard_name "$hazard"), and this batch can hold $backend:
  this command names its own dune width, so the -j $cap cap (tools/box-jobs.sh) was NOT injected."
    return 0
  fi
  width_cap=$cap
  width_announce="capping dune at -j $cap. $(hazard_found "$hazard" "$backend" "$(batch_why "$backend")"). $(hazard_why "$hazard") Pass an
  explicit -j to run at a width of your own."
}

# Resolves the batch's backends (tools/batch-backends.sh) where something reads
# them: a box where a backend meets a width cap, or a fleet slot, whose kind is
# the other reading. Elsewhere nothing is built and nothing is said. Called
# by `_resolve`, under the worktree lock and the run's cap, so dune's output
# from building the readers lands in the run's log.
plan_batch() { # <log> dune argv
  local log=$1
  shift
  batch_resolved=
  [ -n "$slot_fw" ] || batch_box_has_hazard || return 0
  batch_resolve "$DUNE" "$log" "$@"
}

# The fleet's run-time correctness slot (gh-ocannl-1004). On a fleet box --
# one whose deployed `fleet-worker.sh execution slot --probe` names it (the
# lukstafi/ludics-lite issue-wave skill) -- a `run`/`start` takes one of the
# box's correctness slots itself: the supervisor runs dune under
# `fleet-worker.sh execution slot --cpu|--gpu`, declaring `--cpu` only when
# none of the batch's resolved backends holds a GPU (plan_batch, the same
# resolution the width reads; tools/batch-backends.sh).
# No brief has to name the wrapper and no worker can forget it, or forget
# `--cpu` and hold a GPU token for a cc batch. For a worker that still wraps
# the runner, the fleet's nested-slot rule reuses the wrapper's slot when
# that slot can hold the batch.
#
# The probe -- fleet_slot_probe, the one tools/fmt-check.sh and
# tools/test-harnesses.sh take their slots through too (gh-ocannl-1576) -- is
# also the capability check: a fleet-worker.sh from before the nested-slot rule
# has no `--probe` and is not used, so a worker's wrapper around this script
# can never cost two slots. Anything else the probe says --
# a machine outside the fleet, no skill deployed -- runs dune directly, as
# before, and silently. The candidates -- and OCANNL_TOOL_FLEET_WORKER, which
# names another fleet-worker.sh (the harness's fake) or turns the slot off with
# `none` -- are tools/fleet-worker-candidates.sh's, shared with tools/sweep.sh,
# which reads the fleet's registry through the same one. `repeat` never takes it:
# an isolation tool runs as given, like its width (wrap it yourself on a
# fleet box). The slot's wait comes out of the run's cap: it is the smaller of
# half what the resolution left of the cap and OCANNL_TOOL_SLOT_WAIT (600s),
# after which the slot refuses and the run reports SLOT REFUSED (exit 75),
# never a test verdict.
slot_fw=          # the fleet-worker.sh to take the slot through, empty for none
slot_wait=
slot_announce=
plan_slot() {
  slot_fw= slot_wait= slot_announce=
  # Asked without the worktree lock (fleet_slot_probe closes fd 9), the answer
  # in the run directory: a descendant the probe leaves behind is reaped with
  # dune's by the run's process group.
  fleet_slot_probe "$run_dir/probe" || return 0
  slot_fw=$fleet_slot_fw
  slot_wait=${OCANNL_TOOL_SLOT_WAIT:-600}
  case $slot_wait in '' | *[!0-9]*) slot_wait=600 ;; esac
  slot_box=$fleet_slot_box slot_slots=$fleet_slot_slots slot_tokens=$fleet_slot_tokens
}
# At most half of what the resolution left of the cap: the cap's alarm has run
# since the supervisor started, and a busy slot must be able to refuse -- and
# be reported SLOT REFUSED -- before the alarm reports the run as a TIMEOUT
# instead (Codex review round 3 on PR #803).
clamp_slot_wait() { # after the resolution, in `_resolve`, whose SECONDS the cap's are
  local left
  [ -n "$slot_fw" ] && [ "$cap" -gt 0 ] || return 0
  left=$((cap - SECONDS))
  [ "$left" -ge 0 ] || left=0
  [ "$slot_wait" -le $((left / 2)) ] || slot_wait=$((left / 2))
}
slot_box= slot_slots= slot_tokens=
slot_kind=        # cpu or gpu, once plan_batch has resolved the batch
# Reuse/refusal wording follows lukstafi/ludics lib/ludics/fleetworker/slot.py's judge_nested (THE NESTED SLOT); change both together.
plan_slot_kind() { # after plan_batch
  local what gpu_request nested
  [ -n "$slot_fw" ] || return 0
  slot_kind=$(batch_kind)
  # Acquisition and reuse read the same split between GPU tokens and
  # other slots. The fleet validates the enclosing slot and decides its reuse.
  if [ "$slot_tokens" -lt "$slot_slots" ]; then
    gpu_request="--gpu, one of its $slot_tokens GPU tokens"
    nested="On this box, a GPU batch is refused if its validated enclosing slot is numbered above $slot_tokens."
  else
    gpu_request="--gpu (any slot may hold the GPU here)"
    nested="On this box, a GPU batch can reuse any validated enclosing slot."
  fi
  if [ "$slot_kind" = cpu ]; then
    what="--cpu: none of its backends ($(batch_summary)) holds a GPU"
  else
    what="$gpu_request: it can hold $(batch_summary)"
  fi
  slot_announce="requesting one of $slot_box's $slot_slots fleet correctness slots if no enclosing slot is reusable (gh-ocannl-1004),
  as $what. Acquisition timeout: ${slot_wait}s.
  The fleet validates and reuses an enclosing slot without taking an additional slot or GPU token.
  $nested"
}

# Whether `run` resolves this batch's backends at all (plan_batch): only on a
# box where a backend meets a width cap, or under a fleet slot. `plan` resolves
# them on any box, so the two decisions below ask this rather than whether a
# resolution happened, or `plan` would report bounds `run` never applies.
run_reads_batch() { [ -n "$batch_resolved" ] && { [ -n "$slot_fw" ] || batch_box_has_hazard; }; }

# What the batch's backends say about the GPU it was meant to test
# (gh-ocannl-1433). A batch on a GPU box can resolve to the CPU backends alone
# -- OCANNL_BACKEND unset, the test configuration naming cc -- and then it is
# green and has tested nothing on the GPU, which is how two wave legs passed
# while proving nothing about the backend they were run for. So:
#   - `--expect-backend B` (repeatable; a backend name, an alias canonicalized)
#     uses the backend resolver's result (tools/batch-backends.sh). An unread
#     result is "any backend" for a width and a slot and proves no backend held.
#     Unread results and nonempty sets missing any expected backend are refused
#     before dune starts with BACKEND REFUSED and exit 2. The digest gives the reason.
#     A resolved empty set runs with a vacuous-pin note only if no disabled
#     alias was skipped. A skipped alias may have been the backend witness.
#     The option makes `run` resolve backends on any box, where otherwise only a
#     width hazard or a fleet slot does.
#   - Without the option, on a GPU box -- one where cuda or hip meets a width
#     hazard (tools/box-jobs.sh's local view: the fleet's Linux GPU boxes, a
#     WSL guest's bridge), so never a Mac -- a batch whose resolved backends
#     are all CPU ones says so in a WARNING line, in the announcements, the
#     run's log and the digest. A batch holding no backend at all (the scans)
#     claims none and is not warned about; one whose `--expect-backend` holds
#     has said what it meant, cc included.
expect_backends=  # canonical, space-separated; from the run's `expect-backend`
backend_refusal=  # why the batch is refused, empty for none
backend_note=  # why the pin is vacuous, empty for none
backend_warning=  # the GPU box's warning, empty for none
box_gpu_backends() { # the GPU backends that meet a width hazard on this box
  local b out=
  for b in $BATCH_ALL_BACKENDS; do
    box_jobs_gpu_backend "$b" || continue
    [ -z "$(box_jobs_local_hazard "$b")" ] || out="$out${out:+ }$b"
  done
  printf '%s' "$out"
}
batch_holds_backend() { # <backend>; 0 iff the resolved batch holds it
  local b rest
  while IFS=' ' read -r b rest; do
    [ "$b" = "$1" ] && return 0
  done <<<"$batch_holds"
  return 1
}
plan_backend_check() { # after plan_aliases and batch resolution
  local b missing= gpus select
  backend_refusal= backend_note= backend_warning=
  if [ -n "$expect_backends" ]; then
    if [ -n "$batch_unknown" ]; then
      backend_refusal="--expect-backend $expect_backends: this batch's backends are unread ($batch_unknown), so nothing shows it holds $expect_backends"
      return 0
    fi
    if [ -n "$batch_resolved" ] && [ -z "$batch_holds" ]; then
      if [ -n "$alias_disabled" ]; then
        backend_refusal="--expect-backend $expect_backends: after skipping disabled aliases, the remaining batch holds no backend. Set OCANNL_BACKEND to enable the skipped aliases, or rerun just the remaining targets without --expect-backend."
      else
        backend_note="NOTE: --expect-backend $expect_backends is vacuous for this batch (it holds no backend)."
      fi
      return 0
    fi
    for b in $expect_backends; do
      batch_holds_backend "$b" || missing="$missing${missing:+ }$b"
    done
    [ -z "$missing" ] ||
      backend_refusal="--expect-backend $expect_backends: this batch holds $(batch_summary), not $missing. Select it (OCANNL_BACKEND=$(set -- $missing; printf '%s' "$1"), or a test configuration naming it), or run the batch without the option"
    return 0
  fi
  [ -n "$batch_resolved" ] && [ -z "$batch_unknown" ] && [ -n "$batch_holds" ] || return 0
  [ "$(batch_kind)" = cpu ] || return 0
  gpus=$(box_gpu_backends)
  [ -n "$gpus" ] || return 0
  # A WSL guest's bridge is a hazard for cuda and hip alike, so there the box's
  # own GPU is not known here: name the one backend only when it is the only one.
  case $gpus in
    *' '*) gpus="${gpus// / or }" select="OCANNL_BACKEND=<this box's GPU backend>" ;;
    *) select="OCANNL_BACKEND=$gpus" ;;
  esac
  backend_warning="WARNING: this box has a GPU backend ($gpus), but this batch holds only $(batch_summary): it tests nothing on the GPU. Select it ($select) to test it here, or pass --expect-backend to refuse a batch that does not hold it (gh-ocannl-1433)."
}

# The device probe (gh-ocannl-1211; probe_perl says what it reads): every GPU
# backend of a batch `run` resolves, through `bin/device_props` -- the query
# that found tuf's wedged device -- or OCANNL_TOOL_DEVICE_PROBE, a stand-in
# taking the same `--ocannl_backend=<name>`, or `none` to probe nothing.
# Bounded by OCANNL_TOOL_DEVICE_PROBE_CAP (60s; a healthy query answers in
# well under a second). Everything happens INSIDE the fleet slot, as the first
# act of the command the slot runs (`_probe`): the build of `device_props`
# too, so a box under a measurement hold sees neither a compile nor device
# traffic from a batch it refuses, and the slot's wait is still the only thing
# between clamp_slot_wait and the slot. Not on macOS without a stand-in: a
# freshly linked `device_props` can sit in dlopen for minutes while XProtect
# scans it (runs launched over ssh or by launchd are not exempted), which
# would read as a hung device; metal batches keep the per-test cap.
probe_prog= probe_backends= probe_cap= probe_announce=
plan_device_probe() { # after plan_batch
  local b
  probe_prog= probe_backends= probe_announce=
  run_reads_batch && [ "${OCANNL_TOOL_DEVICE_PROBE:-}" != none ] || return 0
  if [ -n "${OCANNL_TOOL_DEVICE_PROBE:-}" ]; then
    probe_prog=$OCANNL_TOOL_DEVICE_PROBE
    case $probe_prog in /*) ;; *) probe_prog=$PWD/$probe_prog ;; esac
  else
    [ "$(uname -s)" != Darwin ] || return 0
    probe_prog=- # `_probe` builds bin/device_props
  fi
  while IFS= read -r b; do
    box_jobs_cpu_backend "$b" || probe_backends="$probe_backends $b"
  done < <(batch_backends)
  probe_backends=${probe_backends# }
  [ -n "$probe_backends" ] || return 0
  probe_cap=${OCANNL_TOOL_DEVICE_PROBE_CAP:-$DEVICE_PROBE_CAP_DEFAULT}
  case $probe_cap in '' | 0 | *[!0-9]*) probe_cap=$DEVICE_PROBE_CAP_DEFAULT ;; esac
  probe_announce="a fresh device query for $probe_backends before dune starts${slot_fw:+, inside the slot}; one
  that does not answer within ${probe_cap}s refuses the batch as DEVICE UNHEALTHY (gh-ocannl-1211)."
}

# The per-test cap's value (gh-ocannl-1211; test_cap_watch enforces it). An
# explicit one -- `--test-cap N` or OCANNL_TOOL_PER_TEST_CAP -- applies to any
# batch. The default, TEST_CAP_DEFAULT (tools/per-test-cap.sh, shared with the
# sweep's units, says why it is the number it is), applies only where the
# failure it exists for can happen and no legitimate test is known to come near
# it: a batch `run` resolves to hold a GPU backend, whose targets reach neither
# the slow nor the training aliases (gh-ocannl-1875).
test_cap_why=
plan_test_cap() { # <requested, empty for the default> dune-argv
  local requested=$1 arg
  shift
  test_cap=0 test_cap_why=
  if [ -n "$requested" ]; then
    test_cap=$requested test_cap_why="asked for"
    [ "$test_cap" -gt 0 ] || test_cap_why="--test-cap 0"
    return 0
  fi
  if ! run_reads_batch; then
    test_cap_why="no default: run does not resolve this batch's backends here (no width hazard, no fleet slot)"
    return 0
  fi
  if [ "$(batch_kind)" != gpu ]; then
    test_cap_why="no default: a CPU batch"
    return 0
  fi
  if arg=$(test_cap_reaches_slow "$@"); then
    test_cap_why="no default: the targets reach the slow tests ($arg); a wedged device can hold this run until its run cap; use --test-cap N for a tighter bound"
    return 0
  fi
  if arg=$(test_cap_reaches_train "$@"); then
    test_cap_why="no default: the targets reach the training tests ($arg); a wedged device can hold this run until its run cap; use --test-cap N for a tighter bound"
    return 0
  fi
  test_cap=$TEST_CAP_DEFAULT test_cap_why="the default for a GPU batch"
}

# An alias dune does not know (gh-ocannl-1448). A misspelled `@DIR/runtest-NAME`
# used to be found by dune itself, after the launch had resolved the batch's
# backends (a build of the readers), taken the fleet's slot and probed the
# device: on a GPU box the slot's wait, at worst a full one, bought nothing but
# dune's "Alias ... is empty". So `_resolve` asks dune first, before any of
# those: `dune show aliases DIR...`, a listing that loads the directories' rules
# and builds nothing, for every `@` and `@@` operand of a `dune build` before
# dune's own `--`. An alias is known as dune resolves one on its command line:
# `@@DIR/NAME` where DIR's listing holds NAME, `@DIR/NAME` where DIR's or that of
# any directory below it does (the directories holding a dune file, as the
# tracked tree lists them, or as `find` does outside a checkout's top level); a
# DIR dune does not know ("Directory DIR does not exist") is no alias at all.
# Every unknown one refuses the batch: ALIAS REFUSED, exit 2, nothing ran.
# Recognized disabled aliases are removed first (alias_disabled_perl); the
# run records and counts them, and refuses a batch with no active alias.
#
# The check refuses only on dune's own, conclusive answer, and is otherwise
# silent and lets dune decide, as before: a listing that does not read as dune
# 3.20-3.24's (the listing on either stream, `DIR:` headers when it names more
# than one directory, one alias name per line, `Error: Directory DIR does not
# exist.`, read with any color escapes removed, since a forced color -- as
# CLICOLOR_FORCE=1 -- wraps that `Error` tag in them), a directory whose
# listing lacks dune's standard `default` alias, a failed or timed-out query,
# an argv carrying any dune option not known to leave the alias set alone
# (`--profile`, `--root`, `--workspace`, `-p`, ... -- plan_aliases holds the
# allow-list), and an operand that is not a plain
# relative `DIR/NAME` (an absolute path, a `..` or an inner `.` segment, or a
# `_`-led directory such as a context's `_build/CONTEXT/`). The directories
# below an operand's are those holding a dune file and those its `(subdir ...)`
# stanzas give rules to (alias_dirs_perl); a dune file that does not read
# leaves the recursive misses to dune. The query's trace goes to a file of the
# run's, so the shared `_build/trace.csexp` is not rewritten.
alias_refusal=  # why the batch is refused, one unknown alias per line; empty for none
alias_siblings= # the batch's unrun sibling goldens, one named test per line; empty for none
alias_siblings_label='sibling goldens not in this batch (their own aliases; a promote here can leave them stale)'
alias_listing_perl='
  # <raw listing> <dir>...: the listing of these directories, as "+ DIR" (dune
  # knows it), "- DIR" (it does not) and "= DIR NAME", tab-separated. Exit 3
  # where the listing does not read as dune; exit 4, with only the "- DIR"
  # lines, where it names directories dune does not know and lists nothing,
  # which is how dune answers a query naming one: ask again without them.
  my ($raw, @dirs) = @ARGV;
  my %dir = map { $_ => 1 } @dirs;
  open my $fh, "<", $raw or exit 3;
  my ($cur, %names, %absent, $listed);
  $cur = $dirs[0] if @dirs == 1;
  while (my $l = <$fh>) {
    $l =~ s/\r?\n\z//;
    # The `Error` tag comes colored where dune is made to color (CLICOLOR_FORCE=1,
    # which setup-ocaml exports job-wide; gh-ocannl-1591): its SGR escapes go.
    $l =~ s/\e\[[0-9;]*m//g;
    next if $l eq "";
    if ($l =~ /^Error: Directory (.*) does not exist\.$/ && $dir{$1}) { $absent{$1} = 1; next }
    $listed = 1;
    if (@dirs > 1 && $l =~ /^(.*):$/ && $dir{$1}) { $cur = $1; $names{$cur} ||= []; next }
    exit 3 unless $l =~ /^[A-Za-z0-9_.+-]+$/ && defined $cur;
    push @{ $names{$cur} }, $l;
  }
  if (%absent && !$listed) {
    print "-\t$_\n" for grep { $absent{$_} } @dirs;
    exit 4;
  }
  for my $d (@dirs) {
    if ($absent{$d}) { print "-\t$d\n"; next }
    exit 3 unless grep { $_ eq "default" } @{ $names{$d} || [] };
    print "+\t$d\n";
    print "=\t$d\t$_\n" for @{ $names{$d} };
  }
'
alias_listing() { # <listing file> dir...; 0 with the parsed listing in it, 1 inconclusive
  local out=$1 rc d left
  shift
  : >"$out" || return 1
  while :; do
    rc=0
    promotion_bounded "$DUNE" show aliases --trace-file="$run_dir/aliases.trace" "$@" >"$out.raw" 2>&1 ||
      rc=1
    [ "$rc" != 0 ] || perl -e "$alias_listing_perl" "$out.raw" "$@" >>"$out" || rc=$?
    rm -f "$out.raw" "$run_dir/aliases.trace"
    [ "$rc" = 4 ] || break
    # Every directory the answer named is out; the others are asked again, and
    # each round asks for fewer.
    left=()
    for d do alias_listed - "$d" "" "$out" || left+=("$d"); done
    [ ${#left[@]} -gt 0 ] || { rc=0; break; }
    [ ${#left[@]} -lt $# ] || { rc=1; break; }
    set -- "${left[@]}"
  done
  [ "$rc" = 0 ]
}
# A test's sibling goldens. A per-test alias runs its own golden and no other:
# `runtest-NAME` does not reach `runtest-NAME-VARIANT`, where one executable runs
# again under another setting and diffs `NAME-VARIANT.expected` (or
# `NAME-VARIANT.ll.expected`), so a change to what the test prints, promoted
# after a run naming only NAME, leaves the sibling stale, and only CI says so
# (#1723 lost a cycle to it). `plan`, the launch and the digest name them, off
# the listing plan_aliases already has: an alias FAMILY-NAME-VARIANT of the
# directory holding a named FAMILY-NAME, with such a golden there, that no
# operand of the batch names. A variant with no golden of its own is left out:
# a promote has nothing of its to leave behind. This is a note, never a refusal:
# an aggregate in the batch may well run the sibling. A list from `affected`
# already holds it (a variant has its test's stanza as an owner, so what reaches
# one reaches the other, and the affected harness pins that). Nothing is said
# where the listing is not read (plan_aliases' silent cases).
alias_siblings_perl='
  # <operands: REC DIR NAME, tab-separated> <parsed listing>...: one line per
  # named test with siblings, "@DIR/ALIAS: @DIR/SIBLING...".
  my ($ops, @lists) = @ARGV;
  my (@op, %in, %golden, %seen);
  open my $oh, "<", $ops or exit 3;
  while (<$oh>) { chomp; push @op, [split /\t/, $_, 3] }
  for my $l (@lists) {
    open my $fh, "<", $l or exit 3;
    while (<$fh>) { $in{$1}{$2} = 1 if /^=\t([^\t]*)\t([^\t\n]*)$/ }
  }
  sub at_covers { my ($o, $at) = @_; $o->[1] eq $at || ($o->[0] && ($o->[1] eq "." || index($at, "$o->[1]/") == 0)) }
  sub goldens {
    my ($at) = @_;
    return $golden{$at} ||= do {
      my @g;
      if (opendir(my $dh, $at)) { @g = grep { /\.expected$/ } readdir $dh; closedir $dh }
      \@g;
    };
  }
  for my $o (@op) {
    my $name = $o->[2];
    my ($test) = $name =~ /^(?:runtest|slow|train)-(.+)$/ or next;
    for my $at (sort keys %in) {
      next unless $in{$at}{$name} && at_covers($o, $at) && !$seen{"$at\t$name"}++;
      my $show = sub { $at eq "." ? "\@\@$_[0]" : "\@$at/$_[0]" };
      my @sib;
      for my $alias (sort keys %{ $in{$at} }) {
        next unless index($alias, "$name-") == 0;
        my $stem = "$test-" . substr($alias, length("$name-")) . ".";
        next unless grep { index($_, $stem) == 0 } @{ goldens($at) };
        next if grep { $_->[2] eq $alias && at_covers($_, $at) } @op;
        push @sib, $show->($alias);
      }
      print $show->($name), ": @sib\n" if @sib;
    }
  }
'
# The directories a dune file's `(subdir NAME ...)` stanzas give rules to, which
# hold no dune file of their own (gh-ocannl-1448, Codex review round 2): a
# reader of dune's s-expressions -- `;` line comments, quoted and plain atoms,
# and nothing else -- that walks every stanza, nested `subdir`s included.
# Input: dune file paths (`dune`, or `dune-file` where a project accepts that
# name); output: their directories and the logical ones below them. It is
# fail-closed on what it does not model: exit 3 where a file does not read (an
# unbalanced form, a `#|` or `#;`, which dune versions read differently) or
# takes stanzas from another file (an `include` or `dynamic_include`, at any
# depth, Codex review round 3), and the caller then leaves the batch to dune.
alias_dirs_perl='
  my $bad = 0;
  for my $f (@ARGV) {
    my $dir = $f =~ m{^dune(?:-file)?$} ? "." : ($f =~ m{^(.*)/dune(?:-file)?$} ? $1 : next);
    print "$dir\n";
    my $forms = eval { read_dune($f) };
    unless ($forms) { $bad = 1; next }
    my $walk;
    $walk = sub {
      my ($at, $forms) = @_;
      for my $s (@$forms) {
        next unless ref $s && @$s >= 2 && !ref $s->[0] && $s->[0] eq "subdir";
        my $name = $s->[1];
        if (ref $name || $name !~ m{^[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]+)*$} || $name =~ m{(?:^|/)\.\.?(?:/|$)}) {
          $bad = 1;
          next;
        }
        my $sub = $at eq "." ? $name : "$at/$name";
        print "$sub\n";
        $walk->($sub, [ @$s[2 .. $#$s] ]);
      }
    };
    $walk->($dir, $forms);
  }
  exit($bad ? 3 : 0);
'
# Deliberately small enabled_if boundary: backend equality/inequality and
# boolean combinations only. Unknown forms keep their aliases; Dune decides.
# Every declaration of an alias must be disabled before we may remove it.
alias_disabled_perl='
  sub condition {
    my ($x) = @_;
    return $x eq "false" ? 0 : $x eq "true" ? 1 : undef unless ref $x;
    my ($op, @xs) = @$x;
    if (($op eq "=" || $op eq "<>") && @xs == 2 && !grep { ref } @xs) {
      for (@xs) {
        s/%\{env:OCANNL_BACKEND=([^}]+)\}/exists $ENV{OCANNL_BACKEND} ? $ENV{OCANNL_BACKEND} : $1/ge;
        return undef unless /^[A-Za-z0-9_.+-]+$/;
      }
      return $op eq "=" ? $xs[0] eq $xs[1] : $xs[0] ne $xs[1];
    }
    my @v = map { condition($_) } @xs;
    return undef if grep { !defined } @v;
    return !$v[0] if $op eq "not" && @v == 1;
    return !grep { !$_ } @v if $op eq "and";
    return !!grep { $_ } @v if $op eq "or";
    return undef;
  }
  my %owners;
  my $walk;
  $walk = sub {
    my ($dir, $forms) = @_;
    push @{ $owners{"$dir\tdefault"} }, 0;
    for my $s (@$forms) {
      next unless ref $s && @$s && !ref $s->[0];
      my ($kind, @fields) = @$s;
      if ($kind eq "subdir") {
        my $name = shift @fields;
        $walk->($dir eq "." ? $name : "$dir/$name", \@fields);
        next;
      }
      # Cram owns aliases derived from fixture filenames; do not guess them.
      if ($kind eq "cram") { push @{ $owners{"$dir\t*"} }, 0; next }
      my $modeled = $kind =~ /^(?:rule|alias|test|tests|library)$/;
      my (@names, $enabled, $library, $inline);
      for my $f (@fields) {
        next unless ref $f && @$f && !ref $f->[0];
        $inline = 1 if $f->[0] eq "inline_tests";
        next unless @$f >= 2;
        $library = $f->[1] if $kind eq "library" && $f->[0] eq "name";
        $enabled = $f->[1] if $f->[0] eq "enabled_if";
        if ($f->[0] =~ /^alias(?:es)?$/ ||
            ($kind eq "alias" && $f->[0] eq "name")) {
          push @names, @$f[1 .. $#$f];
        }
        if ($kind =~ /^tests?$/ && $f->[0] =~ /^names?$/) {
          push @names, map { ref $_ ? $_ : "runtest-$_" } @$f[1 .. $#$f];
        }
      }
      push @names, "runtest-$library" if $kind eq "library" && $inline && defined $library && !ref $library;
      my $v = defined $enabled ? condition($enabled) : 1;
      push @{ $owners{"$dir\truntest"} }, 0 if $kind =~ /^tests?$/ || ($kind eq "library" && $inline);
      for my $name (@names) {
        if (ref $name || $name !~ /^[A-Za-z0-9_.+-]+$/) {
          push @{ $owners{"$dir\t*"} }, 0; next;
        }
        push @{ $owners{"$dir\t$name"} }, $modeled && defined $v && !$v ? 1 : 0;
      }
    }
  };
  for my $f (@ARGV) {
    my $forms = eval { read_dune($f) };
    exit 3 unless $forms;
    my $dir = $f =~ m{^(.*)/[^/]+$} ? $1 : ".";
    $walk->($dir, $forms);
  }
  for my $key (sort keys %owners) {
    print "$key\t", (grep { !$_ } @{ $owners{$key} }) ? 0 : 1, "\n";
  }
'
alias_disabled_for() { # recursive dir name; every matching owner must be disabled
  local rec=$1 d=$2 name=$3
  awk -F '\t' -v rec="$rec" -v d="$d" -v name="$name" '
    ($1 == d || (rec == 1 && (d == "." || index($1, d "/") == 1))) {
      if ($2 == name) { found = 1; if ($3 != 1) active = 1 }
      if ($2 == "*") active = 1
    }
    END { exit (!found || active) }' "$run_dir/aliases.disabled"
}
alias_dune_files() { # the dune files of this tree, NUL-terminated
  (
    # This tree's own listing, whatever repository an inherited GIT_DIR names
    # (as record_checkout).
    # shellcheck disable=SC2046 # a list of variable names, split on purpose
    unset $(git rev-parse --local-env-vars 2>/dev/null)
    if [ "$(git rev-parse --is-inside-work-tree --show-prefix 2>/dev/null)" = true ]; then
      git ls-files -z --cached --others --exclude-standard -- dune '*/dune' dune-file '*/dune-file' 2>/dev/null
    else
      find . \( -name _build -o -name .git \) -prune -o \( -name dune -o -name dune-file \) -type f -print0 2>/dev/null
    fi
  )
}

# Additional receipt targets must be owned by an explicit per-test alias on
# the producing (rule ...) itself. Read literal local (target[s] ...) fields
# in top-level rules under the test trees. Gate-dependent rules, included and
# dynamically generated stanzas, subdirs and interpolated fields stay out.
# In particular a generator built as a dependency does not inherit ownership.
test_rule_targets() { # NUL-delimited source dune file paths on stdin
  perl -e "$dune_reader_perl"'
    local $/ = "\0";
    while (my $file = <STDIN>) {
      chomp $file;
      $file =~ s{\A\./}{};
      next unless $file =~ m{\A((?:test|arrayjit/test)(?:/[A-Za-z0-9_.+-]+)*)/dune\z};
      my $dir = $1;
      next if -e "$dir/dune-file" || -l "$dir/dune-file";
      my $forms = eval { read_dune($file) } or next;
      for my $rule (@$forms) {
        next unless ref $rule && @$rule && !ref $rule->[0] && $rule->[0] eq "rule";
        my %fields = map { $_->[0] => $_ } grep { ref $_ && @$_ && !ref $_->[0] } @$rule;
        next if exists $fields{"enabled_if"};
        my $aliases = $fields{"alias"} // $fields{"aliases"} // next;
        next unless grep { !ref $_ && /\A(?:runtest|slow|train)-[A-Za-z0-9_.-]+\z/ } @$aliases;
        my $targets = $fields{"target"} // $fields{"targets"} // next;
        my (undef, @names) = @$targets;
        next if grep { ref $_ || !/\A[A-Za-z0-9_+-][A-Za-z0-9_.+-]*\z/ } @names;
        print "$dir/$_\n" for @names;
      }
    }
  '
}

alias_dune_dirs() { # the directories holding a dune file or a subdir's rules, `.` for the top; 1 incomplete
  local list=() f
  # NUL-delimited, so a path git would quote (a non-ASCII name) is read as
  # itself (Codex review round 5).
  while IFS= read -r -d '' f; do
    [ ! -f "$f" ] || list+=("$f")
  done < <(alias_dune_files)
  [ ${#list[@]} -gt 0 ] || return 1
  list=("${list[@]#./}")
  # The ownership reader consumes exactly this filtered census too.
  printf '%s\0' "${list[@]}" >"$run_dir/aliases.files" || return 1
  perl -e "$dune_reader_perl $alias_dirs_perl" "${list[@]}" >"$run_dir/aliases.dirs" || return 1
  sort -u "$run_dir/aliases.dirs"
  rm -f "$run_dir/aliases.dirs"
}
# Only a simple, single per-test build is a diagnostic run. Broader batches
# keep each action's output contiguous for the person reading the log. Unknown
# options fail closed here, without refusing the caller's command. Explicit
# --no-buffer remains Dune's.
capped_stderr() { # dune argv; 0 iff we should inject --no-buffer
  [ "$cap" -gt 0 ] || [ "$test_cap" -gt 0 ] || return 1
  [ "${1:-}" = build ] || return 1
  shift
  local arg target= jobs=
  for arg do
    if [ -n "$jobs" ]; then jobs=; continue; fi
    case $arg in
      -j) jobs=1 ;;
      -j[0-9]* | --force | -f) ;;
      *)
        [ -z "$target" ] || return 1
        [[ $arg =~ $per_test_alias_re ]] || return 1
        target=$arg ;;
    esac
  done
  [ -n "$target" ] && [ -z "$jobs" ]
}

plan_aliases() { # dune argv; in `_resolve`, before the slot: sets alias_refusal, alias_siblings
  local arg spec rec d name i n all= position=0
  local specs=() recs=() spec_dirs=() names=() first=() rest=() positions=()
  alias_refusal= alias_siblings= alias_disabled= alias_active=0
  alias_disabled_positions=()
  [ "${1:-}" = build ] || return 0
  shift
  # Every option before dune's `--` must be one known to leave the set of
  # aliases as `show aliases` sees it: a profile, a workspace, a root, a
  # package selection, a context -- anything else -- can change what dune
  # defines, so its presence leaves the whole batch to dune (an allow-list, so
  # an option dune adds later fails open). A separate value is skipped with it.
  local value=
  for arg do
    position=$((position + 1))
    if [ -n "$value" ]; then value=; continue; fi
    case $arg in
      --) break ;;
      -j | --cache | --display | --diff-command | --trace-file | --error-reporting | --sandbox)
        value=1; continue ;;
      -j[0-9]* | --cache=* | --display=* | --diff-command=* | --trace-file=* | --error-reporting=* | \
        --sandbox=* | --force | -f | --auto-promote | --no-buffer | --stop-on-first-error | \
        --always-show-command-line | --action-stdout-on-success=* | --action-stderr-on-success=*)
        continue ;;
      -*) return 0 ;;
      @*) ;;
      *) continue ;;
    esac
    spec=${arg#@} rec=1
    case $spec in @*) spec=${spec#@} rec=0 ;; esac
    case $spec in */*) d=${spec%/*} name=${spec##*/} ;; *) d=. name=$spec ;; esac
    while :; do case $d in ./*) d=${d#./} ;; */) d=${d%/} ;; *) break ;; esac; done
    [ -n "$d" ] || d=.
    case $name in '' | *[!A-Za-z0-9_.+-]*) continue ;; esac
    case /$d/ in //* | */../* | *//* | *$'\n'* | *$'\t'*) continue ;; esac
    # A `.` segment inside the path (`test/./NAME`) is dune's to resolve, and so
    # is a path through a directory dune keeps out of the source tree by
    # default, `_build/CONTEXT/...` (a context-qualified alias) among them.
    [ "$d" = . ] || case /$d/ in */./* | /_*) continue ;; esac
    specs+=("$arg") recs+=("$rec") spec_dirs+=("$d") names+=("$name") positions+=("$position")
  done
  n=${#specs[@]}
  [ "$n" -gt 0 ] || return 0
  # First each operand's own directory; then, only for a recursive one not
  # found there, every dune directory below it, in one more query.
  for d in "${spec_dirs[@]}"; do
    alias_member "$d" ${first[@]+"${first[@]}"} || first+=("$d")
  done
  # The census comes first, and a tree it cannot list completely leaves the
  # whole batch to dune before any query (Codex review rounds 4-6): among what
  # makes it incomplete, a generated `(dynamic_include ...)` -- built by any
  # dune query that loads its directory's rules, this one too, outside the
  # slot -- and a static `(include FILE)`, which can import one, or a subdir,
  # the census does not read. The reader decides both on its tokens, so a
  # comment or a quoted head does not hide them.
  all=$(alias_dune_dirs) || return 0
  local files=() f
  while IFS= read -r -d '' f; do files+=("$f"); done <"$run_dir/aliases.files"
  perl -e "$dune_reader_perl $alias_disabled_perl" "${files[@]}" >"$run_dir/aliases.disabled" ||
    : >"$run_dir/aliases.disabled"
  alias_listing "$run_dir/aliases.1" "${first[@]}" || return 0
  i=0
  while [ "$i" -lt "$n" ]; do
    d=${spec_dirs[$i]}
    if [ "${recs[$i]}" = 1 ] && alias_listed + "$d" "" "$run_dir/aliases.1" &&
       ! alias_listed = "$d" "${names[$i]}" "$run_dir/aliases.1"; then
      while IFS= read -r arg; do
        [ -n "$arg" ] && [ "$arg" != "$d" ] || continue
        [ "$d" = . ] || case $arg in "$d"/*) ;; *) continue ;; esac
        alias_member "$arg" ${first[@]+"${first[@]}"} ${rest[@]+"${rest[@]}"} || rest+=("$arg")
      done <<<"$all"
    fi
    i=$((i + 1))
  done
  : >"$run_dir/aliases.2"
  # An inconclusive second answer leaves the recursive operands it was for to
  # dune: only what the first answer decided refuses.
  [ ${#rest[@]} -eq 0 ] || alias_listing "$run_dir/aliases.2" "${rest[@]}" ||
    printf '?\n' >"$run_dir/aliases.2"
  i=0
  while [ "$i" -lt "$n" ]; do
    d=${spec_dirs[$i]} name=${names[$i]}
    if alias_listed + "$d" "" "$run_dir/aliases.1" &&
       alias_disabled_for "${recs[$i]}" "$d" "$name"; then
      alias_disabled="$alias_disabled${alias_disabled:+$'\n'}${specs[$i]}"
      alias_disabled_positions+=("${positions[$i]}")
    elif alias_listed - "$d" "" "$run_dir/aliases.1"; then
      alias_refusal="$alias_refusal${alias_refusal:+$'\n'}${specs[$i]}: dune knows no directory $d"
    elif alias_listed = "$d" "$name" "$run_dir/aliases.1"; then
      :
    elif [ "${recs[$i]}" = 0 ]; then
      alias_refusal="$alias_refusal${alias_refusal:+$'\n'}${specs[$i]}: $d defines no alias $name$(alias_family_hint 0 "$d" "$name" "$run_dir/aliases.1")"
    elif grep -qxF -e '?' "$run_dir/aliases.2"; then
      :
    elif ! awk -F '\t' -v d="$d" -v name="$name" \
           '$1 == "=" && $3 == name && (d == "." || index($2, d "/") == 1) { f = 1 } END { exit !f }' \
           "$run_dir/aliases.1" "$run_dir/aliases.2"; then
      alias_refusal="$alias_refusal${alias_refusal:+$'\n'}${specs[$i]}: neither $d nor any directory below it defines an alias $name$(alias_family_hint 1 "$d" "$name" "$run_dir/aliases.1" "$run_dir/aliases.2")"
    fi
    i=$((i + 1))
  done
  alias_active=$((n - ${#alias_disabled_positions[@]}))
  i=0
  while [ "$i" -lt "$n" ]; do
    printf '%s\t%s\t%s\n' "${recs[$i]}" "${spec_dirs[$i]}" "${names[$i]}"
    i=$((i + 1))
  done >"$run_dir/aliases.ops" &&
    alias_siblings=$(perl -e "$alias_siblings_perl" "$run_dir/aliases.ops" "$run_dir/aliases.1" "$run_dir/aliases.2") ||
    alias_siblings=
  rm -f "$run_dir/aliases.1" "$run_dir/aliases.2" "$run_dir/aliases.ops" \
    "$run_dir/aliases.files" "$run_dir/aliases.disabled"
}
# A refused per-test alias whose test the listing has under another family
# (gh-ocannl-1740): a batch built from file names asks for `runtest-NAME` where
# NAME is a `@slow` member, and the refusal then names the alias to ask for.
# Printed as the operand to write: `@DIR/ALIAS`, `@@ALIAS` at the root.
alias_family_hint() { # recursive(0|1) dir name listing-file...
  local rec=$1 d=$2 name=$3 rest found
  shift 3
  case $name in runtest-?* | slow-?* | train-?*) rest=${name#*-} ;; *) return 0 ;; esac
  found=$(awk -F '\t' -v rec="$rec" -v d="$d" -v rest="$rest" -v name="$name" '
    $1 == "=" && ($2 == d || (rec == 1 && (d == "." || index($2, d "/") == 1))) && $3 != name &&
    ($3 == "runtest-" rest || $3 == "slow-" rest || $3 == "train-" rest) {
      print ($2 == "." ? "@@" $3 : "@" $2 "/" $3)
    }' "$@" | sort -u | tr '\n' ' ')
  [ -z "$found" ] || printf '; the same test under another family: %s' "${found% }"
}
alias_member() { # word word...; 0 iff the first is among the rest
  local w=$1 x
  shift
  for x do [ "$x" != "$w" ] || return 0; done
  return 1
}
alias_listed() { # kind dir name listing-file; 0 iff the parsed listing has that line
  local pat
  case $1 in
    =) pat=$(printf '=\t%s\t%s' "$2" "$3") ;;
    *) pat=$(printf '%s\t%s' "$1" "$2") ;;
  esac
  grep -qxF -e "$pat" "$4"
}

select_dune() {
  # On Windows the environment rewrite is required even if dune is already on
  # PATH: opam's native output otherwise leaves an MSYS shell half-configured.
  case ${OSTYPE:-} in
    msys* | cygwin*)
      . "$runner_root/tools/opam-env.sh" ||
        die "tools/opam-env.sh failed; refusing an unrewritten Windows toolchain"
      ;;
  esac
  command -v dune >/dev/null 2>&1 || . "$runner_root/tools/opam-env.sh"
  command -v dune >/dev/null 2>&1 || die "dune not found (opam environment not set up?)"
  # Preserve dune's status while filtering only the known Windows linker noise.
  case ${OSTYPE:-} in msys* | cygwin*) DUNE=$runner_root/tools/dune-quiet.sh ;; *) DUNE=dune ;; esac
  # Again, now that the switch's environment may have been sourced: its updates can set a
  # deny-listed variable the startup scrub never saw (gh-ocannl-1280).
  scrub_credentials
}

# Pin to the repo containing THIS script (promote.sh convention): dune then runs
# at this worktree's root no matter where the caller's cwd wandered, and the
# per-worktree lock below keys on the tree actually being tested.
# -P: the physical path, so the same worktree entered through a symlink and
# through its real path derive the same key, lock file, and recorded wt.
# Read-only queries interpret relative paths here, never through a caller's
# CDPATH (which can also make cd print an extra path on stdout).
case ${1:-} in paths | lock-status | affected | aliases | _prepush-scan-members) CDPATH= ;; esac
# The caller's own directory, physical, before the move: the one place a path
# the caller wrote is read relative to it (`--targets-file FILE`, `aliases
# PATH`), as the caller's shell would read it.
caller_pwd=$(pwd -P 2>/dev/null) || caller_pwd=$PWD
cd -P "$(dirname "$0")/.." || die "cannot cd to repo root"
# Where this script and everything it runs of its own live: the helpers below
# are sourced from here, and the run's own phases (`_resolve`, `_probe`) are
# this copy of the script. Normally also the tree under test; `bisect` points a
# run at a tree of its own instead (see TESTRUN_TREE below).
runner_root=$PWD

# Credentials never reach dune, which records every spawned process's environment in the
# worktree's `_build/trace.csexp` (gh-ocannl-1280). Removed from this script's own environment,
# before any subcommand, so dune -- launched by the supervisor, by `_resolve`, `_probe`, `repeat`
# or a promotion query -- and everything it spawns inherit none; nothing this script runs reads
# one. select_dune scrubs again after sourcing the opam environment. The deny-list is shared with
# tools/sweep.sh and tools/machine-verify.sh.
[ -r tools/credential-env.sh ] || die "cannot read tools/credential-env.sh"
# shellcheck source=credential-env.sh
. tools/credential-env.sh
scrub_credentials() {
  eval "$(credential_env_scrub_text)" ||
    die "cannot remove credential variables from the environment:$credential_env_left"
}
scrub_credentials

# Share the Dune reader with the family report and other alias queries.
[ -r tools/dune-golden-families.sh ] || die "cannot read tools/dune-golden-families.sh"
# shellcheck source=dune-golden-families.sh
. tools/dune-golden-families.sh

prepush_scan_members() {
  perl -e "$dune_reader_perl"'
  my %selected;
  for my $arg (@ARGV) {
    last if $arg eq "--";
    $selected{$1} = 1 if $arg =~ /\A\@\@?([A-Za-z0-9_.+\/-]+)\z/;
  }
  my $forms = eval { read_dune("test/operations/dune") } or exit 0;
  my @scans = grep {
    ref $_ && @$_ && $_->[0] eq "alias" &&
    grep { ref $_ && @$_ == 2 && $_->[0] eq "name" && $_->[1] eq "scans" } @$_
  } @$forms;
  exit 0 unless @scans == 1 && @{ $scans[0] } == 3;
  my @deps = grep { ref $_ && $_->[0] eq "deps" } @{ $scans[0] };
  exit 0 unless @deps == 1;
  my (undef, @aliases) = @{ $deps[0] };
  my @members;
  for my $dep (@aliases) {
    exit 0 unless ref $dep && @$dep == 2 && $dep->[0] eq "alias" &&
      !ref $dep->[1] && $dep->[1] =~ m{\A(?:[A-Za-z0-9_.+-]+/)*runtest-[A-Za-z0-9_.+-]+\z};
    my @path = ("test", "operations");
    for my $part (split m{/}, $dep->[1]) {
      next if $part eq ".";
      if ($part eq "..") { exit 0 unless @path; pop @path; }
      else { push @path, $part; }
    }
    my $member = join "/", @path;
    push @members, $member if $selected{$member};
  }
  print "$_\n" for @members;
' -- "$@"
}
# Used by the live scan before any Dune or worktree-lock setup.
if [ "${1:-}" = _prepush-scan-members ]; then
  shift
  prepush_scan_members "$@"
  exit $?
fi

[ -r scripts/process-group.sh ] || die "cannot read scripts/process-group.sh"
# shellcheck source=../scripts/process-group.sh
. scripts/process-group.sh

# The per-box dune width cap, shared with tools/sweep.sh so the two cannot
# drift. See width_cap below for what this script does with it.
[ -r tools/box-jobs.sh ] || die "cannot read tools/box-jobs.sh"
# shellcheck source=box-jobs.sh
. tools/box-jobs.sh
# The per-test cap's default and its watcher, shared with tools/sweep.sh.
[ -r tools/per-test-cap.sh ] || die "cannot read tools/per-test-cap.sh"
# shellcheck source=per-test-cap.sh
. tools/per-test-cap.sh
# The device probe -- probe_perl, one bounded query, and device_probe_sh, the
# per-backend loop and its DEVICE UNHEALTHY refusal -- shared with tools/sweep.sh
# and tools/machine-verify.sh.
[ -r tools/device-probe.sh ] || die "cannot read tools/device-probe.sh"
# shellcheck source=device-probe.sh
. tools/device-probe.sh
# Which backends a batch holds -- the resolution the width and the fleet slot
# both read (plan_batch).
[ -r tools/batch-backends.sh ] || die "cannot read tools/batch-backends.sh"
# shellcheck source=batch-backends.sh
. tools/batch-backends.sh
# Where this host's fleet-worker.sh might be, and the slot probe (plan_slot), shared with
# tools/fmt-check.sh, tools/test-harnesses.sh and tools/sweep.sh.
[ -r tools/fleet-worker-candidates.sh ] || die "cannot read tools/fleet-worker-candidates.sh"
# shellcheck source=fleet-worker-candidates.sh
. tools/fleet-worker-candidates.sh
# The `bisect` verb and its steps (gh-ocannl-1225).
[ -r tools/bisect-steps.sh ] || die "cannot read tools/bisect-steps.sh"
# shellcheck source=bisect-steps.sh
. tools/bisect-steps.sh

# perl is load-bearing rather than a convenience: the per-worktree flock, the
# cap supervisor and the atomic rename behind the `last` pointer are all
# `perl -e` one-liners, and every subcommand reaches at least one of them.
#
# Checked ONCE, here, because the alternative is what this check was written
# from: with perl absent, `take_lock`'s perl exited 127, which is not one of the
# statuses that block assigns a meaning, so it fell through to the catch-all
# "another test-run is active in this worktree" -- a phantom lock holder,
# reported with recovery advice (`stop` it) that cannot work because there is
# nothing to stop. That is how the Windows CI smoke step refused with exit 2
# under the Cygwin bash `shell: bash` resolves to once setup-ocaml has prepended
# opam's cygwin to PATH (gh-ocannl-662).
#
# The module is loaded rather than the binary merely found: `use Fcntl ":flock"`
# is what the lock needs, and a perl that cannot provide it would fail in the
# same misread place.
perl -e 'use Fcntl ":flock"; exit 0' 2>/dev/null || die "perl with Fcntl not found; it carries the lock, the cap and the \`last\` pointer.
  On Windows run this from Git Bash, whose MSYS perl has both; a Cygwin bash
  ships neither unless its perl package is installed."

# The tree under test, when it is not this script's own (gh-ocannl-1225).
# `bisect` keeps a frozen copy of this script and its helpers beside the
# worktree it bisects, so every step is judged by one runner -- the one the
# bisect was started with, not the tested commit's, which may predate the slot,
# the caps or a fix to either -- and points each step's `run` at that worktree
# through OCANNL_TOOL_TESTRUN_TREE. Only `run` and `plan` take it; any other
# subcommand refuses it rather than answer about the wrong tree. It is consumed
# here: dune and the tests never see it, so a test that drives this script
# (tools/test-test-run.sh) is not redirected. A run's own phases work in the
# tree their run recorded (`wt`, written before the supervisor exists).
#
# The same goes for the variables a run's own phases are handed (gh-ocannl-1448):
# OCANNL_TOOL_TESTRUN_OWN, the run directory `_resolve` and `_probe` own, and
# OCANNL_TOOL_TESTRUN_RD, the step directory `_direct_plan` writes into, are
# read into shell variables here and unset, so dune and every test it starts
# see neither. The supervisor deletes them, with the rest of its own
# (OCANNL_TOOL_TESTRUN_BG, _RUNNER), before it forks anything (supervisor_perl),
# and a phase gets its variable back only on its own command line, as `env
# NAME=VALUE` ahead of the phase -- `_resolve` hands `_probe` its run that way.
testrun_own=${OCANNL_TOOL_TESTRUN_OWN:-} testrun_rd=${OCANNL_TOOL_TESTRUN_RD:-}
unset OCANNL_TOOL_TESTRUN_OWN OCANNL_TOOL_TESTRUN_RD
case ${1:-} in
  _resolve | _probe)
    # Without a run to own, the phase's own check below refuses it.
    if [ -n "$testrun_own" ]; then
      testrun_tree=$(cat "$testrun_own/wt" 2>/dev/null) && [ -n "$testrun_tree" ] ||
        die "cannot read the tree under test from $testrun_own/wt"
      cd -P "$testrun_tree" || die "cannot cd to the tree under test: $testrun_tree"
    fi ;;
  run | plan)
    if [ -n "${OCANNL_TOOL_TESTRUN_TREE:-}" ]; then
      cd -P "$OCANNL_TOOL_TESTRUN_TREE" || die "OCANNL_TOOL_TESTRUN_TREE: cannot cd to $OCANNL_TOOL_TESTRUN_TREE"
    fi ;;
  *)
    [ -z "${OCANNL_TOOL_TESTRUN_TREE:-}" ] ||
      die "OCANNL_TOOL_TESTRUN_TREE points run and plan at another tree; ${1:-this subcommand} does not take it (unset it)" ;;
esac
unset OCANNL_TOOL_TESTRUN_TREE

# OCANNL_TOOL_ is the namespace the library reserves for names that address OCANNL
# without being configuration: an OCANNL executable warns at startup about any other
# `OCANNL_...` variable it finds (gh-ocannl-629), and these are exported into the
# environment of every test this script runs.
RUNS=${OCANNL_TOOL_TEST_RUNS:-}
require_query_path() {
  case $1 in *$'\n'* | *$'\r'*) die "queries require single-line paths (no CR/LF)" ;; esac
}

query_physical_path() {
  # Resolve with launch-shell semantics, then inspect the physical PWD before
  # command substitution can strip a trailing newline from the path itself.
  (cd -- "$1" && cd -P . && require_query_path "$PWD" && pwd -P)
}

query_state_for() {
  # Absolute references carry their own recorded state. Do not inspect an
  # unrelated current root just to answer a question about that run.
  require_query_path "$1"
  recorded_absolute_path "$1" && return 0
  if [ -z "$RUNS" ]; then
    [ -n "${HOME:-}" ] || die "HOME is unavailable; set OCANNL_TOOL_TEST_RUNS for current-state queries"
    RUNS=$HOME/.ocannl-test-runs
  fi
  require_query_path "$RUNS"
  require_query_path "$PWD"
  # Let the same shell `cd -P` as launch resolve the existing prefix. In
  # particular, Perl File::Spec under MSYS does not treat C:/ as Bash does.
  # No mkdir: append only ordinary missing components. A missing prefix
  # followed by .. has no physical identity to query; do not simulate how
  # mkdir or platform-specific root traversal would interpret it.
  query_prefix=$RUNS query_suffix=
  while [ ! -d "$query_prefix" ]; do
    [ ! -e "$query_prefix" ] && [ ! -L "$query_prefix" ] ||
      die "not a directory: $query_prefix"
    query_parent=$(dirname -- "$query_prefix")
    # dirname C:/missing returns C:, which MSYS directory predicates do
    # not recognize as the drive root. Preserve the explicit root slash.
    case $query_prefix:$query_parent in
      [A-Za-z]:/*:[A-Za-z]:) query_parent=$query_parent/ ;;
    esac
    # An unavailable UNC host/share must not fall back to a local / path.
    case ${OSTYPE:-} in
      msys* | cygwin*)
        case $query_prefix in
          //[!/]*) case $query_parent in / | //) die "cannot resolve UNC root: $RUNS" ;; esac ;;
        esac ;;
    esac
    [ "$query_parent" != "$query_prefix" ] || die "cannot resolve $RUNS"
    query_part=$(basename -- "$query_prefix")
    case $query_part in
      ..) die "cannot resolve missing state path containing ..: $RUNS" ;;
      .) ;;
      *) query_suffix=$query_part${query_suffix:+/$query_suffix} ;;
    esac
    query_prefix=$query_parent
  done
  RUNS=$(query_physical_path "$query_prefix") || die "cannot resolve $RUNS"
  if [ -n "$query_suffix" ]; then
    # mkdir traverses symlink/.. physically. A logical cd of the existing
    # prefix may name another directory; do not predict its missing child.
    query_physical_prefix=$(cd -P -- "$query_prefix" && require_query_path "$PWD" && pwd -P) || die "cannot resolve missing state prefix"
    [ "$query_physical_prefix" = "$RUNS" ] || die "cannot resolve missing state path with ambiguous symlink parent traversal"
    RUNS=${RUNS%/}/$query_suffix
  fi
  LOCK=$RUNS/lock-$wt_key
  OWNER=$RUNS/owner-$wt_key
  LAST=$RUNS/last-$wt_key
}
case ${1:-} in
  # Initialize lazily, only if the query needs this root; `_resolve` and
  # `_probe` work in the run directory their supervisor names.
  paths | lock-status | _resolve | _probe | affected) ;;
  *) RUNS=${RUNS:-$HOME/.ocannl-test-runs}
     mkdir -p "$RUNS" || die "cannot create $RUNS"
     RUNS=$(cd "$RUNS" && pwd -P) || die "cannot resolve $RUNS" ;;
esac
# Canonicalized: run identities (owner pointer, `last`, wt cross-references)
# are compared as strings, so a relative override must not record a
# different spelling than a later absolute reference resolves to.
# The worktree key makes every per-worktree fact under $RUNS -- the lock, its
# owner pointer and the `last` pointer -- per-checkout, so concurrent sessions
# in different worktrees never read each other's verdicts or contend on each
# other's lock. The readable basename is for humans listing $RUNS; the crc of
# the full path is what keeps two paths differing only in punctuation from
# sharing a key. One definition, applied by the launcher to its own root and
# by `stop` and retention to the root a run RECORDED, so a sibling worktree
# derives the same key from the same path.
wt_key_of() { # <worktree root, physical path> -> its key
  printf '%s' "$(basename "$1" | tr -c 'A-Za-z0-9' '_')$(printf %s "$1" | cksum | awk '{print $1}')"
}
wt_key=$(wt_key_of "$PWD")
# Every file this script keeps per worktree lives under $RUNS, keyed as above,
# and NOT in the worktree: a run must leave nothing behind in the tree it
# tested. A gitignored dotfile that survives the run reads as "ignored local
# data" to anything that judges a worktree finished by its cleanliness, and
# the teardown after every worktree-based session refused over three of them
# (gh-ocannl-606). The cost, stated: OCANNL_TOOL_TEST_RUNS relocates the lock
# together with the diagnostics, so two sessions testing the SAME worktree
# see each other's lock only under the same override. A split there is caught
# one layer down, by dune's own `_build/.lock` -- two dune instances cannot
# both build one tree -- but without this script's pointer at the run to stop.
LOCK=$RUNS/lock-$wt_key   # the flock target: fd 9 of every process of a run
OWNER=$RUNS/owner-$wt_key # run directory, or query<TAB>verb<TAB>pid (see take_lock)
LAST=$RUNS/last-$wt_key   # the run this worktree published most recently
QUEUED=$RUNS/queued-$wt_key # a launch seen in flight before this worktree's first run (see note_queued)

# The census of a lock's holders, one helper for its two callers
# (gh-ocannl-1906): the supervisor's cancellation, which reaps what dune left
# holding lock fd 9 before it publishes the verdict, and `stop`, which reaps
# the leftovers of a run that finished or died while they still hold its
# lock. Perl subs: prepended to the supervisor's program, and run by `stop`
# with a line of its own after them.
#
# lock_census(LOCK, BOUND, SKIP...) lists the holders of LOCK but SKIP, as
# pairs of a pid and its start token (a hash's list). The token is sampled
# BEFORE the census saw the pid hold the lock, and the pid counts only while
# it still carries it after: a token taken later could be a recycled pid's,
# and the check at signal time would then authenticate an unrelated process
# (a process born during the census is left to the next one).
# Where /proc has fdinfo (Linux, Cygwin) it sweeps every process's
# descriptors for a FLOCK on LOCK's device AND inode -- holders, not openers;
# inode numbers repeat across filesystems. /proc/locks is not read: it names
# the pid that TOOK a flock, and the lock lives on the shared description.
# take_lock's perl, every run's acquirer, exits at once, so for every lock of
# this script the pid named there is dead, recycled, or 0 from inside a pid
# namespace, while the supervisor, dune and whatever dune left behind hold
# the lock through inherited fd 9 (gh-ocannl-1107: `stop` trusted that name
# and reaped none of them). Elsewhere lsof lists the OPENERS of the file --
# the accepted approximation, there being no portable flock-holder API -- in
# a child of its own, in a group of its own and holding no descriptor past
# stdio, its answer used only once it ends within BOUND seconds; past that
# it is KILLed, and a census cut short -- or one with no lsof -- finds
# nobody, which its caller reports as a lock still held.
#
# census_token(PID) is PID's start token in ps_token's rendering, empty once
# PID is gone. census_same(PID, TOKEN) is the identity check at signal time:
# a census is a snapshot, and a holder that exited since could have had its
# pid recycled by an unrelated process -- the lock does not stop pid reuse --
# so only a PID still carrying the TOKEN the census paired it with is
# signalled.
lock_census_perl='
use POSIX ();
use Time::HiRes ();
use Fcntl ();
sub census_token {
  my $p = shift;
  return "" unless defined $p && $p =~ /\A[0-9]+\z/;
  my $tok = "";
  if (-d "/proc/self") {
    if (open my $sf, "<", "/proc/$p/stat") {
      my $s = <$sf>;
      if (defined $s && $s =~ /^(?s:.*)\)\s+(.*)$/) {
        my @f = split /\s+/, $1;
        $tok = defined $f[19] ? $f[19] : "";
      }
    }
  } else {
    local $ENV{LC_ALL} = "C";
    local $ENV{TZ} = "UTC";
    $tok = qx{ps -o lstart= -p $p 2>/dev/null};
    $tok =~ s/\s+\z//;
    $tok =~ s/\A\s+//;
    $tok =~ s/ +/ /g;
  }
  $tok;
}
sub census_same {
  my ($p, $tok) = @_;
  defined $tok && length $tok && census_token($p) eq $tok;
}
# Identity can survive exit as a zombie; state is a separate liveness fact.
sub census_zombie {
  my $p = shift;
  return 0 unless defined $p && $p =~ /\A[0-9]+\z/;
  if (-d "/proc/self") {
    open my $f, "<", "/proc/$p/stat" or return 0;
    my $s = <$f> // "";
    return $s =~ /^(?s:.*)\)\s+Z(?:\s|$)/;
  }
  my $s = qx{ps -o stat= -p $p 2>/dev/null};
  return $s =~ /\A\s*Z/;
}
# Waiting grants no signal authority. Only the six-field protocol for an
# exited query gets a brief retry, covering its keeper unlock probe. A live
# query, changed token or any other owner remains an immediate refusal.
sub acquire_query_lock {
  my ($fd, $owner) = @_;
  my $flags = Fcntl::LOCK_EX() | Fcntl::LOCK_NB();
  for my $attempt (0 .. 10) {
    return 1 if flock($fd, $flags);
    last if $attempt == 10;
    open my $o, "<", $owner or last;
    my $r = <$o> // ""; close $o; chomp $r;
    my ($kind, $verb, $q, $qt, $k, $kt, @extra) = split /\t/, $r;
    last unless $kind eq "query" && defined $kt && !@extra &&
      $q =~ /\A[1-9][0-9]*\z/ && $k =~ /\A[1-9][0-9]*\z/ && length $qt && length $kt;
    my $now = census_token($q);
    last if length $now && ($now ne $qt || !census_zombie($q));
    select undef, undef, undef, .02;
  }
  # The keeper may have finished during the identity read above.
  return flock($fd, $flags);
}
sub lock_census {
  my ($lock, $bound, @skip) = @_;
  my @st = stat($lock) or return ();
  my %skip = map { ($_ => 1) } @skip;
  my %before;
  my $paired = sub {
    my @pairs;
    for my $p (@_) {
      my $tok = $before{$p};
      push @pairs, $p, $tok if defined $tok && length $tok && census_same($p, $tok);
    }
    @pairs;
  };
  if (-d "/proc/self/fdinfo") {
    opendir(my $pd, "/proc") or return ();
    my @found;
    for my $p (grep { /\A[0-9]+\z/ && !$skip{$_} } readdir $pd) {
      $before{$p} = census_token($p);
      opendir(my $fdh, "/proc/$p/fd") or next;
      FD: for my $fd (grep { /\A[0-9]+\z/ } readdir $fdh) {
        my @fs = stat("/proc/$p/fd/$fd") or next;
        next unless $fs[0] == $st[0] && $fs[1] == $st[1];
        open(my $fi, "<", "/proc/$p/fdinfo/$fd") or next;
        while (<$fi>) {
          if (/^lock:.*FLOCK/) { push @found, $p; last FD }
        }
      }
    }
    return $paired->(@found);
  }
  {
    # Every token at once, before lsof looks, rendered as census_token does.
    local $ENV{LC_ALL} = "C";
    local $ENV{TZ} = "UTC";
    for (split /\n/, qx{ps -axo pid=,lstart= 2>/dev/null}) {
      my ($p, @t) = split " ";
      $before{$p} = join(" ", @t) if defined $p && $p =~ /\A[0-9]+\z/ && @t;
    }
  }
  pipe(my $r, my $w) or return ();
  my $c = fork();
  unless (defined $c) { close $r; close $w; return () }
  if (!$c) {
    $SIG{$_} = "DEFAULT" for qw(ALRM INT TERM HUP);
    eval { setpgrp(0, 0) };
    POSIX::dup2(fileno($w), 1) or POSIX::_exit(126);
    POSIX::close($_) for 3 .. 255;
    open(STDIN, "<", "/dev/null");
    open(STDERR, ">", "/dev/null");
    exec("lsof", "-t", "--", $lock);
    POSIX::_exit(127);
  }
  close $w;
  my ($out, $eof) = ("", 0);
  my $end = Time::HiRes::time() + $bound;
  while (!$eof && Time::HiRes::time() < $end) {
    my $rin = "";
    vec($rin, fileno($r), 1) = 1;
    next unless select(my $rout = $rin, undef, undef, 0.1) > 0;
    my $n = sysread($r, $out, 4096, length $out);
    unless (defined $n) { next if $!{EINTR}; last }
    $eof = 1 if $n == 0;
  }
  close $r;
  my $done;
  for (1 .. ($eof ? 10 : 0)) {
    if (waitpid($c, POSIX::WNOHANG()) != 0) { $done = 1; last }
    select undef, undef, undef, 0.1;
  }
  unless ($done) {
    kill("KILL", -$c) or kill("KILL", $c);
    for (1 .. 5) {
      last if waitpid($c, POSIX::WNOHANG()) != 0;
      select undef, undef, undef, 0.1;
    }
  }
  return () unless $done;
  $paired->(grep { /\A[0-9]+\z/ && !$skip{$_} } split /\s+/, $out);
}
'

# The supervisor: ONE perl process that owns a run from the instant it
# inherits lock fd 9 until the verdict is on disk -- the second of a run's two
# parties, the launching shell being the first. It caps the run, relays
# INT/TERM to dune's process group and reaps it, records its own identity (pid
# and start token) for status/stop, and on every exit path writes the `exit:`
# sentinel and the verdict file, then exits -- which is the lock's release
# (see take_lock). The sibling of sweep.sh's supervisor (see the rationale
# there). `perl -e 'alarm N; exec ...'` alone is not enough: alarm survives
# exec, so SIGALRM would reach only dune while every compiler it spawned kept
# running and holding _build locks. Exits 142 on expiry.
#
# This used to be three parties. A wrapper subshell between launcher and
# supervisor published the verdict and held the lock through a publication
# handshake with the launcher -- an arbiter file, an acknowledgement, an
# abandonment marker and a metadata lock, each closing the interleaving the
# previous one had opened (gh-ocannl-606). It existed because bash 3.2 has no
# BASHPID for a subshell to record itself by. Perl knows its pid, so the
# wrapper's duties moved here, and the handshake went with its reason: the
# launcher publishes the run's pointers BEFORE this process exists, holding
# the lock itself, so no fast run can finish and release under a publication
# still in flight. What the collapse gives up: a SIGKILL aimed at this process
# alone leaves no party to record a verdict for it -- `status` then reports
# the run as died, and `stop` reaps the dune group it recorded, exactly as
# after a group-wide SIGKILL before.
#
# Signals: a foreground run gets HUP relayed as TERM by its launcher, and a
# detached run must survive its session -- so HUP is ignored here whenever
# OCANNL_TOOL_TESTRUN_BG is set, and defaulted back in dune's child. Once a
# signal or dune's own exit has started the finish, a later INT/TERM/HUP
# only hurries it into the cancellation's order (see $finish) and changes no
# verdict: the verdict write is the one critical section, and KILL remains
# available. setpgrp is eval-guarded and the group kill falls back to a plain
# kill, for MSYS perl where process groups are shaky. The child deliberately
# KEEPS lock fd 9: whatever dune leaves behind -- in its own group or setsid'd
# out of it -- goes on holding the worktree lock while it can still mutate
# _build, and the lock clears exactly when the last such holder exits. The
# child records its pgid (only once confirmed to LEAD its own group, so a
# group-kill can never hit the caller where setpgrp failed) and its start
# token, so `stop` can reap a group that outlived this process.
#
# For `run`/`start`/`plan` the child is this script's `_resolve` first: the
# batch's resolution runs as the supervisor's first phase, under this cap,
# group and signal handling -- it builds the readers, a dune run in the
# worktree -- and then runs dune as its own child, in the group it leads, so
# the pid and group recorded here are the child's throughout (gh-ocannl-1106);
# once dune exits it records dune's promotion list and exits with dune's
# status (gh-ocannl-1087). It writes `resolved` when the first phase ends; a
# run cut short before that says in its log that dune was not started.
#
# OCANNL_TOOL_TESTRUN_RD: where pgid/gtoken go (the run directory, or a repeat
# iteration's). OCANNL_TOOL_TESTRUN_OWN: the run directory whose identity and
# verdict this process owns -- unset for a repeat iteration, whose coordinator
# owns both and reads this process's exit status instead.
supervisor_perl=$lock_census_perl'
  use POSIX ();
  my $cap = shift;
  # The root of the runner, where the slowest-actions reader lives -- not
  # necessarily the tree under test (a bisect step tests another) -- taken out
  # of the environment before anything is forked: nothing the run starts sees it.
  # Nor any other variable addressed to this process (gh-ocannl-1448): a phase
  # of the run that needs its directory is handed it on its own command line
  # (`env OCANNL_TOOL_TESTRUN_OWN=...`), and consumes it there.
  my $runner = delete $ENV{OCANNL_TOOL_TESTRUN_RUNNER};
  my $rd = delete $ENV{OCANNL_TOOL_TESTRUN_RD};
  my $own = delete $ENV{OCANNL_TOOL_TESTRUN_OWN};
  my $bg = delete $ENV{OCANNL_TOOL_TESTRUN_BG};
  my $lock = delete $ENV{OCANNL_TOOL_TESTRUN_LOCK};
  my $started = delete $ENV{OCANNL_TOOL_TESTRUN_STARTED};
  my ($pid, $finishing, $hurry);
  my $code_of = sub { my $st = shift; ($st & 127) ? 128 + ($st & 127) : $st >> 8 };
  my $write = sub { # path, content -> 1, or 0 with $! set
    open(my $fh, ">", $_[0]) or return 0;
    print $fh $_[1] or return 0;
    close $fh or return 0;
    1;
  };
  # Read the run trace once the child has exited (dune with it). Publish
  # `slowest` for its five longest processes and `executed` for the executed
  # test actions, on success and where the reader produced each record.
  # The reader is a child of its own, in a group of its
  # own so its python goes with it, holding no descriptor past stdio (the
  # worktree lock is fd 9) and with every check of the trace made there, so
  # nothing here can block on the file system: it is polled for its bound (30
  # seconds; 3 in the tail of a cancellation, and cut short by a cancellation
  # landing while it reads), then KILLed and polled again, five seconds (one
  # in those cases), and abandoned if
  # even that does not reap it -- the verdict publishes and the lock clears
  # regardless. A reader that fails or times out leaves `slowest-skipped`,
  # its last diagnostic line (the reader quotes offsets, never trace bytes) or
  # the bound it missed, which the digest prints in place of the table -- a
  # dune older than 3.24 writes a trace format it refuses. The trace is
  # deleted on every path, a failed fork included. OCANNL_TOOL_SLOWEST_CAP and OCANNL_TOOL_SLOWEST_READER
  # are seams for tools/test-test-run.sh; an ambient value can only shorten
  # the bound (anything but 1-30 reads as 30), and the reader it names is
  # bounded and KILLed like the real one.
  my $read_trace = sub {
    my $tail = shift;
    my $trace = "$own/trace.csexp";
    my $bound = $ENV{OCANNL_TOOL_SLOWEST_CAP};
    $bound = 30 unless defined $bound && $bound =~ /^[1-9][0-9]?$/ && $bound <= 30;
    $bound = 3 if $tail && $bound > 3;
    my $reader = $ENV{OCANNL_TOOL_SLOWEST_READER};
    $reader = (defined $runner && length $runner ? "$runner/" : "") . "tools/action-durations.sh"
      unless defined $reader && length $reader;
    my $c = fork();
    unless (defined $c) { unlink $trace, "$own/test-rule-targets.tmp"; return }
    if (!$c) {
      $SIG{$_} = "DEFAULT" for qw(ALRM INT TERM HUP);
      POSIX::close($_) for 3 .. 255;
      eval { setpgrp(0, 0) };
      POSIX::_exit(1) unless -f $trace;
      open(STDIN, "<", "/dev/null");
      open(STDERR, ">", "$own/slowest.err");
      open(STDOUT, ">", "$own/slowest.tmp") or POSIX::_exit(126);
      # A category override can hide every process from an otherwise complete trace.
      my @inventory = exists $ENV{DUNE_TRACE} ? () : ("--executed-to", "$own/executed.tmp");
      push @inventory, "--test-rule-targets", "$own/test-rule-targets.tmp"
        if @inventory && -s "$own/test-rule-targets.tmp";
      # The credential harness copies the trace by its argument position.
      exec("bash", $reader, "-n", "5", $trace, @inventory);
      POSIX::_exit(127);
    }
    my ($st, $cut);
    for (1 .. 10 * $bound) {
      if (waitpid($c, POSIX::WNOHANG()) == $c) { $st = $?; last }
      if ($hurry && !$tail) { $cut = 1; last }
      select undef, undef, undef, 0.1;
    }
    unless (defined $st) {
      kill("KILL", -$c) or kill("KILL", $c);
      for (1 .. ($tail || $cut ? 10 : 50)) {
        last if waitpid($c, POSIX::WNOHANG()) != 0;
        select undef, undef, undef, 0.1;
      }
    }
    my $read_ok = defined $st && $st == 0;
    my $has_table = $read_ok && -s "$own/slowest.tmp";
    rename("$own/slowest.tmp", "$own/slowest") if $has_table;
    rename("$own/executed.tmp", "$own/executed") if $read_ok && -f "$own/executed.tmp";
    my $why;
    if (!$has_table) {
      if ($cut) {
        $why = "the run was cancelled while the reader ran";
      } elsif (!defined $st) {
        $why = "the reader did not finish within ${bound}s";
      } elsif (open(my $ef, "<", "$own/slowest.err")) {
        my @lines = grep { /\S/ } <$ef>;
        close $ef;
        $why = $lines[-1] if @lines;
      }
    }
    unlink "$own/slowest.tmp", "$own/executed.tmp", "$own/slowest.err", "$own/test-rule-targets.tmp";
    if (defined $why) {
      chomp $why;
      $write->("$own/slowest-skipped", substr($why, 0, 300) . "\n");
    }
    unlink $trace;
  };
  # Every exit path ends here. The verdict file is written aside and renamed:
  # its EXISTENCE is the completion signal status/wait key on, so it must
  # never be observable empty. Retried with backoff -- a filesystem that
  # filled up during the run may clear, and giving up silently would
  # downgrade a real verdict into a generic "died without a verdict".
  #
  # A cancellation from outside (INT, TERM, HUP: `stop`, a closed terminal, or
  # a fleet wrapper -- `execution slot`, `bg-run.sh stop` -- whose KILL follows
  # its TERM after 10 seconds) is finished in the other order (gh-ocannl-1808):
  # the verdict first, with the leftover holders of the lock reaped before it (see
  # $reap), then lock fd 9 closed, and only then, best-effort, the slow tail
  # -- the removal of the fresh build directory (renamed aside before the verdict,
  # so the digest can tell a removal cut short) and the slowest-actions reader
  # on a bound of at most 3 seconds. A KILL from a wrapper landing in that tail
  # costs a record, never the verdict or the lock; and `wait` may digest the
  # run before the record lands. The expiry of the cap (142) keeps the order
  # above: no wrapper is counting down then, and the slowest actions of a TIMEOUT
  # are the record most worth having.
  my $fresh_build = sub {
    open(my $mf, "<", "$own/mode") or return 0;
    my $m = <$mf>;
    close $mf;
    defined $m && $m eq "fresh\n";
  };
  #
  # A cancellation landing in a finish already under way the long way (dune
  # exited on its own, or the cap expired) keeps the verdict of that finish but
  # takes the short order from there: the reader in flight is KILLed and
  # records that it was cut short, the build directory goes aside. Only the
  # flag is set in the handler; every other signal is ignored.
  my $finish = sub {
    my ($code, $cancel) = @_;
    $finishing = 1;
    $hurry = 1 if $cancel;
    $SIG{ALRM} = "IGNORE";
    $SIG{$_} = sub { $hurry = 1 } for qw(INT TERM);
    $SIG{HUP} = $bg ? "IGNORE" : sub { $hurry = 1 };
    alarm 0;
    if ($own) {
      my $discard;
      my $read = !$hurry;
      $read_trace->(0) if $read;
      # A `fresh` run builds in a directory of its own, which goes with the
      # run on every path -- the caps and cancellations included -- once dune
      # is gone; the digest reports one that survived.
      if ($fresh_build->() && -d "$own/build" && !-l "$own/build") {
        if ($hurry) {
          $discard = "$own/build.discard";
          undef $discard unless rename("$own/build", $discard);
        } else {
          require File::Path;
          File::Path::remove_tree("$own/build");
        }
      }
      $cancel = $hurry;
      $SIG{$_} = "IGNORE" for qw(INT TERM HUP);
      print STDOUT "exit: $code\n";
      my $ok = 0;
      for my $try (1 .. 3) {
        my $elapsed = time() - $started;
        $elapsed = 0 if $elapsed < 0;
        if ($write->("$own/exit.tmp", "$code\n") &&
            $write->("$own/elapsed.tmp", "$elapsed\n") &&
            rename("$own/elapsed.tmp", "$own/elapsed") &&
            rename("$own/exit.tmp", "$own/exit")) {
          $ok = 1;
          last;
        }
        select undef, undef, undef, ($cancel ? 0.5 : 2) if $try < 3;
      }
      print STDOUT "test-run: FAILED to record verdict $code (filesystem?)\n" unless $ok;
      if ($cancel) {
        POSIX::close(9);
        if (defined $discard) {
          require File::Path;
          File::Path::remove_tree($discard);
        }
        $read_trace->(1) unless $read;
      }
    }
    exit $code;
  };
  # The census of a cancellation (gh-ocannl-1808), by the helper `stop` shares
  # (lock_census_perl, prepended to this program): the holders of the run lock
  # other than this process and its launcher -- what dune left behind outside
  # the group it led, a setsid escapee, a descendant that changed its group,
  # still holding lock fd 9. This process holds the lock throughout, so every
  # holder shares the description of this run: none can belong to another
  # run. lsof, where it is the census, is bounded to 2 seconds. Only a
  # run/start supervisor is handed the lock (OCANNL_TOOL_TESTRUN_LOCK): a
  # repeat coordinator holds it too, and is no leftover.
  #
  # TERM the census, one second of grace, then KILL whoever of it is left
  # -- each pid only while census_same finds it the process the census saw.
  my $reap_holders = sub {
    return unless defined $lock && length $lock;
    my %tok = lock_census($lock, 2, $$, getppid());
    my @h = keys %tok;
    return unless @h;
    kill("TERM", @h);
    for (1 .. 10) {
      last unless grep { kill(0, $_) } @h;
      select undef, undef, undef, 0.1;
    }
    my @left = grep { kill(0, $_) && census_same($_, $tok{$_}) } @h;
    kill("KILL", @left) if @left;
  };
  my $blast = sub { my $sig = shift; kill($sig, -$pid) or kill($sig, $pid) };
  my $reap = sub {
    my $code = shift;
    # A signal landing once the finish has begun -- after dune was reaped, or
    # during the verdict write -- must neither blast the stale pid/group (a
    # recycled pid could make that an innocent process) nor replace the real
    # verdict with the signal code. A cancellation (anything but the cap)
    # still hurries that finish into its short order (see $finish).
    if ($finishing) { $hurry = 1 if $code != 142; return }
    $finishing = 1;
    # A cancellation from outside fits the 10-second grace of the fleet wrappers
    # (gh-ocannl-1808; see $finish): two seconds for the group to go on TERM,
    # one for a KILLed leader, half for the corpses, about three for the
    # leftover holders of the lock -- the verdict well inside the grace. The
    # expiry of the cap keeps the longer waits.
    my $cancel = $code != 142;
    if ($pid) {
      # The WNOHANG probe covers the statements between the reaping waitpid
      # and the bookkeeping -- there, $? still holds the status the main flow
      # has not yet read (captured before our own waitpid resets it).
      my $saved = $?;
      my $r = waitpid($pid, POSIX::WNOHANG());
      $finish->($code_of->($saved), $cancel) if $r == -1;
      $finish->($code_of->($?), $cancel) if $r == $pid;
      $blast->("TERM");
      # Grace for the WHOLE group, not just the leader: a leader that exits
      # fast must not collapse the grace of its descendants to one polling
      # interval. (Where the child has no group of its own, the group probe
      # fails and this degrades to the plain leader wait.)
      my $gone = 0;
      for (1 .. ($cancel ? 20 : 50)) {
        $gone = 1 if !$gone && waitpid($pid, POSIX::WNOHANG()) != 0;
        last if $gone && !kill(0, -$pid);
        select undef, undef, undef, 0.1;
      }
      if (!$gone || kill(0, -$pid)) {
        $blast->("KILL");
        # Bounded reap: a child stuck in uninterruptible kernel I/O keeps
        # even SIGKILL pending, and a blocking waitpid here would hang the
        # supervisor -- the cap must report its 142/143 regardless; the
        # stuck process then keeps the worktree lock through its fd 9.
        unless ($gone) {
          for (1 .. ($cancel ? 10 : 50)) {
            last if waitpid($pid, POSIX::WNOHANG()) != 0;
            select undef, undef, undef, 0.1;
          }
        }
        # Then let the group VANISH before finishing, bounded: the KILLed
        # members are orphans now, and until init reaps them a Linux group
        # probe still counts their corpses -- a repeat coordinator asking
        # right after this exit would find a reachable group with no leader
        # to verify and refuse to reuse its build tree. Under an init that
        # never reaps, the corpses are permanent and this wait ends on its
        # bound; that refusal is then the fail-closed answer it was built
        # to give.
        for (1 .. ($cancel ? 5 : 10)) {
          last unless kill(0, -$pid);
          select undef, undef, undef, 0.1;
        }
      }
    }
    $reap_holders->() if $cancel;
    # Cut short in the first phase: the child was still resolving the
    # batch (it marks the end of that phase with `resolved`), so no dune ran.
    if ($own && !-e "$own/resolved") {
      print STDOUT "test-run: " . ($code == 142 ? "the cap expired" : "cancelled")
        . " while the launch resolved the batch\x27s backends; dune was not started\n";
    }
    $finish->($code, $cancel);
  };
  # Armed BEFORE the identity record and the fork: a stop landing in the
  # launch window is honoured -- a pre-fork signal finishes with its code
  # before dune ever starts, and the verdict says CANCELLED.
  $SIG{ALRM} = sub { $reap->(142) };
  $SIG{INT} = sub { $reap->(130) };
  $SIG{TERM} = sub { $reap->(143) };
  $SIG{HUP} = $bg ? "IGNORE" : sub { $reap->(129) };
  if ($own) {
    # STDOUT is the run log, shared with dune: unbuffered, so the sentinel
    # lands before the verdict file appears.
    $| = 1;
    # Identity first, token before pid: a reader that finds the pid finds the
    # token too. The token comes from census_token, the one Perl renderer
    # (gh-ocannl-1944), sampled by this process itself, never by a parent
    # that could catch a recycled pid after a fast exit. A run whose
    # supervisor cannot record itself would be invisible to status and
    # uncancellable by stop while dune ran on, so dune is not started:
    # nothing ran, and the verdict (126) says so.
    unless ($write->("$own/ptoken", census_token($$) . "\n") && $write->("$own/pid", "$$\n")) {
      print STDOUT "test-run: cannot record the supervisor identity in $own: $!\n";
      $finish->(126);
    }
  }
  # Perl defers handlers to safe points, including the return from fork
  # before its assignment. Keep the signals pending until each process has
  # established its ownership: the parent knows the child pid; the child has
  # reset the inherited handlers. Restore the original mask, not an empty one.
  my $fork_signals = POSIX::SigSet->new(POSIX::SIGINT(), POSIX::SIGTERM(),
    POSIX::SIGHUP(), POSIX::SIGALRM());
  my $old_mask = POSIX::SigSet->new();
  POSIX::sigprocmask(POSIX::SIG_BLOCK(), $fork_signals, $old_mask)
    or die "test-run: block fork signals: $!\n";
  $pid = fork();
  if (!defined $pid || $pid) {
    POSIX::sigprocmask(POSIX::SIG_SETMASK(), $old_mask)
      or die "test-run: restore parent signal mask: $!\n";
  }
  unless (defined $pid) {
    print STDOUT "test-run: fork: $!\n" if $own;
    $finish->(126);
  }
  if (!$pid) {
    # SIG_IGN survives fork AND exec (HUP is ignored above in detached mode,
    # and the launching shell may have inherited an ignored INT): without this
    # reset dune would start deaf to the very signals the cap and `stop` rely
    # on, degrading every cancellation to the KILL escalation.
    $SIG{$_} = "DEFAULT" for qw(ALRM INT TERM HUP);
    POSIX::sigprocmask(POSIX::SIG_SETMASK(), $old_mask)
      or die "test-run: restore child signal mask: $!\n";
    # Perl otherwise reserves the right to close inherited descriptors above
    # $^F at exec. fd 9 is the worktree lock and repeat additionally supplies
    # fd 6/8 as its descendant witness; keep that containment state attached
    # to Dune and to anything Dune launches.
    $^F = 9;
    eval { setpgrp(0, 0) };
    eval {
      if ($rd && getpgrp(0) == $$) {
        open my $fh, ">", "$rd/pgid" or die;
        print $fh $$;
        close $fh;
        # The leader publishes its OWN start token before exec: a token
        # sampled later by a parent could capture a recycled pid if the
        # leader exited first.
        my $tok = census_token($$);
        if ($tok ne "") {
          open my $gf, ">", "$rd/gtoken" or die;
          print $gf "$tok\n";
          close $gf;
        }
      }
    };
    exec @ARGV;
    exit 127;
  }
  alarm $cap if $cap > 0;
  waitpid($pid, 0);
  my $st = $?;
  # The finish flagged BEFORE anything else -- a handler firing in between
  # reads the status through its WNOHANG probe and finishes with the real
  # code -- and the group reaped BEFORE the verdict: a run is not finished
  # while a descendant dune left in its group still runs, holding lock fd 9
  # (every later launch refused) or, having closed it, mutating _build
  # under no lock at all. Only a group the child confirmed LEADING (its
  # pgid record) is reaped: where setpgrp failed there is no group of ours
  # to signal, only whatever process the number lands on next. The group
  # id is the pid of the reaped leader, which POSIX forbids reusing while
  # the group exists, so a reachable group is what dune left behind -- the
  # residual, stated: a group that emptied and whose id a fresh leader took
  # within this two-second grace. (An escapee that called setsid is beyond
  # this and every census; the lock it inherited is what stops the next
  # launch, and `stop` reaps it.)
  $finishing = 1;
  my $led = 0;
  if ($rd && open(my $pf, "<", "$rd/pgid")) {
    my $recorded = <$pf>;
    $led = 1 if defined $recorded && $recorded =~ /^\s*(\d+)\s*$/ && $1 == $pid;
  }
  if ($led && kill(0, -$pid)) {
    kill("TERM", -$pid);
    for (1 .. 20) {
      last unless kill(0, -$pid);
      select undef, undef, undef, 0.1;
    }
    kill("KILL", -$pid) if kill(0, -$pid);
  }
  $pid = 0;
  $finish->($code_of->($st));
'

# Take the per-worktree lock on fd 9, non-blocking. perl takes it and exits;
# the lock lives on the open file DESCRIPTION, which every process of the
# run inherits through fd 9 -- released by the kernel when the last holder
# closes: the supervisor's exit in the common case, otherwise the exit of the
# last descendant dune left behind, with nothing to reclaim after a crash
# (see sweep.sh). The launcher closes its own copy as soon as the supervisor
# has inherited it.
#
# Acquisition and the owner pointer's rewrite happen inside ONE process, so
# the pointer names THIS run from the instant the lock is held: there is no
# moment at which the lock is held without an owner. A stop of the previous
# run cannot blame its leftovers for our presence on the lock file and TERM
# this very launcher, and a launcher stalled anywhere after acquisition is
# reachable through `stop <run>` on the owner it published. That is why
# new_run creates the run directory BEFORE the lock is taken: the directory
# is the pointer's target. Exit codes: 1 lock busy, 2 pointer unwritable.
take_lock() {
  # Transitional (delete, with the `.gitignore` rule for these files, once
  # no run launched before gh-ocannl-606 can be in flight): a `start`/
  # `repeat` of the previous version holds the lock that version kept
  # beside the worktree, which this acquisition would not see -- and two
  # managed runs in one worktree is what the lock exists to refuse. So
  # where that file exists it is TAKEN, on fd 5, not merely probed: held
  # through this acquisition and inherited by the run like fd 9, it keeps
  # a launcher of the previous version refused for as long as this run
  # holds the new lock. Its owner pointer sits beside it, so a refusal can
  # still name the run. Once held, the residue that version left -- lock,
  # owner and launcher record -- is removed: unlocked, it belongs to no run,
  # and it is what made every worktree that ran a suite ignored-dirty.
  if [ -e "$PWD/.test-run.lock" ]; then
    exec 5>>"$PWD/.test-run.lock" || die "cannot open the previous version's lock file"
    if ! perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&5; then
      rm -rf "$run_dir"
      owner=$(cat "$PWD/.test-run.lock.owner" 2>/dev/null)
      owner=$(printf %q "${owner:-last}")
      echo "test-run: a test-run of the previous version is still active in this worktree" >&2
      echo "  (it holds $PWD/.test-run.lock); check it with: tools/test-run.sh status $owner" >&2
      echo "(a stale one can be stopped with: tools/test-run.sh stop $owner)" >&2
      exit 2
    fi
    rm -f "$PWD/.test-run.lock" "$PWD/.test-run.lock.owner" "$PWD/.test-run.lock.launcher"
  fi
  exec 9>>"$LOCK" || die "cannot open lock file $LOCK"
  # The pointer is written aside and renamed into place: a reader refused by
  # the lock in the same instant sees the previous owner or this run, never
  # a truncated or half-written path that would send it to `last` instead
  # of the actual holder.
  perl -e "$lock_census_perl"'
    exit 1 unless acquire_query_lock(\*STDIN, $ARGV[0]);
    my $tmp = "$ARGV[0].tmp.$$";
    open(my $fh, ">", $tmp) or exit 2;
    print $fh "$ARGV[1]\n" or exit 2;
    close $fh or exit 2;
    rename($tmp, $ARGV[0]) or do { unlink $tmp; exit 2 };
    exit 0;
  ' "$OWNER" "$run_dir" <&9
  case $? in
    0) ;;
    2)
      rm -rf "$run_dir"
      die "cannot record the lock owner pointer at $OWNER (state directory not writable?)"
      ;;
    *)
      # A run directory made for a launch that is refused was never
      # published; it goes, or `list` would show a dead run that never was.
      rm -rf "$run_dir"
      # The owner pointer, not `last`: `last` is the run published most
      # recently, and what the reader needs to inspect or stop is the lock's
      # HOLDER. %q, so a runs directory containing spaces or metacharacters
      # survives copy-pasting the recovery commands.
      owner=$(cat "$OWNER" 2>/dev/null)
      case $owner in
        query$'\t'*)
          IFS=$'\t' read -r holder_kind holder_verb holder_pid holder_proof <<<"$owner"
          echo "test-run: an $holder_verb query (pid $holder_pid) holds this worktree's lock; wait for it" >&2
          echo "  after the query exits: tools/test-run.sh recover-query (refuses unverified holders)" >&2
          ;;
        *)
          holder_exit=$(cat "${owner:-/nonexistent}/exit" 2>/dev/null)
          owner=$(printf %q "${owner:-last}")
          echo "test-run: another test-run is active in this worktree; check it with:" >&2
          echo "  tools/test-run.sh status $owner" >&2
          case $holder_exit in
            '' | *[!0-9]*) echo "(a stale one can be stopped with: tools/test-run.sh stop $owner)" >&2 ;;
            *)
              echo "  it already has a verdict (exit $holder_exit); leftover processes may still hold the lock" >&2
              echo "  it is safe to stop this completed run: tools/test-run.sh stop $owner" >&2
              ;;
          esac
          ;;
      esac
      exit 2
      ;;
  esac
}

# The revision a run tests, as a launch-time fact (gh-ocannl-992): `head` holds
# the checkout's HEAD commit and `dirty` its `git status --porcelain` -- empty
# for a clean tree, otherwise one line per uncommitted path, untracked ones
# included. Without them a run directory said what ran and how it ended but not
# on which source, and a reader had to infer it: from the worktree's HEAD now
# (which a reset or a later commit moves, and a commit-time guard cannot tell
# apart), or from a worker's transcript. Written in that order, so `head`'s
# presence means both are on record; they are optional for every reader, since
# a run outside a Git checkout, or one git cannot describe, records neither and
# launches as before. What they cannot say: an edit made after the launch --
# during a fleet slot's wait, or while dune runs -- is not in them; nor is
# anything git does not track or would not: an ignored file (a root
# `ocannl_config`, whose settings a test can pick up through the ancestor
# search) and the environment (`OCANNL_*`) are configuration, not source, and
# a report that depends on them states them itself.
#
# Recorded only where this script's root IS the checkout's top level: a copy
# sitting inside some other repository (a harness fixture under a checkout)
# would otherwise record that repository's HEAD for a tree it does not
# describe. The repository-selecting environment (GIT_DIR, GIT_WORK_TREE,
# GIT_INDEX_FILE, ...: git's own --local-env-vars list) is dropped for the
# same reason -- a launch from inside a git hook inherits them. Untracked files
# are listed whatever `status.showUntrackedFiles` says: a new test source is
# exactly the edit a dirty record exists to show. And the status takes no
# optional lock: git would otherwise rewrite the index to refresh its stat
# cache, which is a write into the checkout (and a transient index.lock that
# can fail the caller's own concurrent `git commit`).
#
# HEAD is read on both sides of the status, and the pair retaken while it
# moved: a commit or reset landing in between would otherwise pair the OLD
# commit with the NEW tree's clean status -- a record certifying a revision
# that did not run. Three attempts, then neither file (a checkout committing
# that fast is not one a launch-time fact can describe).
record_checkout() {
  (
    command -v git >/dev/null 2>&1 || exit 0
    # shellcheck disable=SC2046 # a list of variable names, split on purpose
    unset $(git rev-parse --local-env-vars 2>/dev/null)
    [ "$(git rev-parse --is-inside-work-tree --show-prefix 2>/dev/null)" = true ] || exit 0
    attempt=1
    while :; do
      head=$(git rev-parse --verify --quiet HEAD 2>/dev/null) || exit 0
      case $head in '' | *[!0-9a-f]*) exit 0 ;; esac
      if ! GIT_OPTIONAL_LOCKS=0 git status --porcelain=v1 --untracked-files=normal \
           >"$run_dir/dirty" 2>/dev/null; then
        rm -f "$run_dir/dirty"
        exit 0
      fi
      [ "$(git rev-parse --verify --quiet HEAD 2>/dev/null)" = "$head" ] && break
      [ "$attempt" -lt 3 ] || { rm -f "$run_dir/dirty"; exit 0; }
      attempt=$((attempt + 1))
    done
    printf '%s\n' "$head" >"$run_dir/head"
  )
}

# The unmerged paths of the launch-time record above, as its own lines (`UU
# docs/notes.md`): the seven XY pairs porcelain v1 gives an unmerged entry and
# no other. A launch that found any is refused in `_resolve`, before anything
# is built (gh-ocannl-1991, UNMERGED REFUSED, exit 2): mid-merge or mid-rebase
# HEAD is one side of an operation still in progress, so the `source:` commit
# of a verdict would name a tree that is not the one that ran -- and `dune
# build @check` passing says nothing, when the conflict sits in a file no rule
# compiles (the case that filed this: a Markdown file, a GPU run launched
# mid-rebase). It reads the record, not the checkout again, so the refusal and
# the digest's `source:` line state one launch-time fact, and it has the
# record's scope: no refusal where none was taken (outside Git, a root that is
# not the checkout's top level). A conflict resolved and staged is no longer
# unmerged, and that launch runs with its paths counted as uncommitted.
#
# OCANNL_TOOL_TEST_UNMERGED=allow runs the batch anyway, for the one drill
# that needs it: regenerating a golden that is itself the conflict, which
# tools/promote.sh then promotes and deliberately leaves unstaged. The digest
# of such a run counts the unmerged paths on its `source:` line, so the
# verdict cannot be quoted as a commit's.
unmerged_paths() { # <run dir>
  [ -s "$1/head" ] && [ -s "$1/dirty" ] || return 0
  sed -n -E '/^(DD|AU|UD|UA|DU|AA|UU) /p' "$1/dirty"
}

# Dune's own promotion list, recorded at the run's end (gh-ocannl-1087): the
# `promotions` file holds one source path per line, the files `dune promote`
# would update right then, and is empty when dune has nothing to promote. The
# digest used to infer this from the log, and four review rounds of
# staging#827 each found a log shape the inference misread (colored and
# patdiff headers, a chosen --diff-command, a quoted `.corrected` stanza, a
# hunk above the scanned tail): dune's output is not a contract, and `dune
# promotion list` (since 3.14, below the 3.20 floor) is. It printed on stderr
# before 3.22 and on stdout since, so `dune --version` picks the stream. The
# run's last phase writes it (see `_resolve`), after dune exits and before
# the supervisor publishes the verdict, so every reader of a verdict finds
# it. It is kept in the run directory because dune's list is not: the next
# build in the worktree, an unrelated one included, replaces it, after which
# `dune promote` says "Nothing to promote" for a run whose digest offered
# promotion (staging#840).
#
# Optional, like `head`: without it the digest falls back to reading the log.
# It is not written where the list cannot be taken faithfully: the argv names
# another build directory or root (`--build-dir`, `--root`, or any
# abbreviation cmdliner accepts; erring towards "names one" costs only the
# record), dune's version or list cannot be read, the cap is nearly spent
# (recording must never turn a finished run into a TIMEOUT), or a line is not
# a path in this worktree (a warning on the pre-3.22 stream). A missing build
# directory is an empty list without asking dune: its list lives there, and
# asking would recreate the directory a `dune clean` just removed. The list's
# own trace goes to a file of the run's, so the build's `_build/trace.csexp`
# survives it (dune before 3.22 still rewrites `_build/log`, as any later
# dune command in the worktree would). What the record is NOT: this run's
# diffs. It is dune's list when the run ended, which for a run that ran
# nothing (a refused slot or invocation) is an older build's, so the digest
# reads it only under a pass or FAIL verdict.
explicit_build_root() { # dune argv; 0 iff it names a build dir or root before dune's `--`
  for arg do
    case $arg in
      --) return 1 ;;
      --bu* | --ro*) return 0 ;;
    esac
  done
  return 1
}
local_dune_rules() { # dune argv; whether the local rule census applies to this batch
  local arg flag dir=$PWD root=${DUNE_ROOT:-} explicit_root=${DUNE_ROOT+x}
  while [ "$#" -gt 0 ]; do
    arg=$1
    shift
    case $arg in
      --) break ;;
      --ro | --roo | --root)
        [ "$#" -gt 0 ] || return 1
        root=$1
        explicit_root=1
        shift ;;
      --ro=* | --roo=* | --root=*)
        root=${arg#*=}
        explicit_root=1 ;;
      -p*) return 1 ;;
      --*)
        flag=${arg%%=*}
        [[ --only-packages != "$flag"* && --for-release-of-packages != "$flag"* ]] || return 1 ;;
    esac
  done
  if [ -n "$explicit_root" ]; then
    [ -n "$root" ] && [ "$(CDPATH= cd -P -- "$root" 2>/dev/null && pwd -P)" = "$PWD" ]
    return
  fi
  [ -e dune-project ] || [ -e dune-workspace ] || return 1
  # An ancestor workspace outranks a project, and the outermost marker wins ties.
  while [ "$dir" != / ]; do
    dir=${dir%/*}
    dir=${dir:-/}
    [ ! -e "$dir/dune-workspace" ] && { [ -e dune-workspace ] || [ ! -e "$dir/dune-project" ]; } ||
      return 1
  done
}
record_promotions() { # in `_resolve`, after dune exited, whose SECONDS the cap's are
  local build_dir=${DUNE_BUILD_DIR:-_build} version major minor stream
  if [ ! -d "$build_dir" ]; then
    : >"$run_dir/promotions" 2>/dev/null || rm -f "$run_dir/promotions"
    return 0
  fi
  version=$(promotion_bounded "$DUNE" --version 2>/dev/null) || return 0
  case $version in [0-9]*.[0-9]*) ;; *) return 0 ;; esac
  major=${version%%.*} minor=${version#*.}
  minor=${minor%%[!0-9]*}
  case $major in *[!0-9]*) return 0 ;; esac
  if [ "$major" -gt 3 ] || { [ "$major" = 3 ] && [ "$minor" -ge 22 ]; }; then
    stream=stdout
  else
    stream=stderr
  fi
  # Before 3.22, list recomputes diffs; a presentation command such as `-`
  # would hide registered corrections. Discovery uses an ordinary diff.
  set -- "$DUNE" promotion list --diff-command=diff --trace-file="$run_dir/promotions.trace"
  if [ "$stream" = stdout ]; then
    promotion_bounded "$@" >"$run_dir/promotions.tmp" 2>/dev/null
  else
    promotion_bounded "$@" 2>"$run_dir/promotions.tmp" >/dev/null
  fi && promotion_lines <"$run_dir/promotions.tmp" >"$run_dir/promotions.list" &&
    mv -f "$run_dir/promotions.list" "$run_dir/promotions"
  rm -f "$run_dir/promotions.tmp" "$run_dir/promotions.list" "$run_dir/promotions.trace"
  # Corrected bytes belong to this record too, before the lock is released.
  # All-or-nothing publication: a query/copy failure keeps the useful list,
  # but must never advertise an incomplete set as recoverable.
  [ -s "$run_dir/promotions" ] || return 0
  case $rc in 0 | 1) ;; *) return 0 ;; esac
  ! dune_refusal "$run_dir/log" "$(cat "$run_dir/prelude" 2>/dev/null)" >/dev/null || return 0
  local saved="$run_dir/promotion-files.tmp" line n=0 ok=1
  mkdir "$saved" || return 0
  cp "$run_dir/promotions" "$saved/paths" || ok=0
  while IFS= read -r line; do
    [ "$ok" = 1 ] || break
    n=$((n + 1))
    # `show` adds a framing newline (and is absent on 3.20). The public
    # diff command receives the actual original/correction paths instead.
    # Copy bytes via its second argument; exit 1 means "diff found" to Dune.
    # The destination travels through the environment, never shell source.
    OCANNL_TOOL_PROMOTION_CAPTURE="$saved/$n.corrected" promotion_bounded "$DUNE" promotion diff \
      --trace-file="$run_dir/promotions.trace" \
      --diff-command="perl -MFile::Copy -e 'copy(\$ARGV[1], \$ENV{OCANNL_TOOL_PROMOTION_CAPTURE}) or exit 2; exit 1'" \
      -- "$line" >/dev/null 2>&1 || ok=0
    [ -f "$saved/$n.corrected" ] || ok=0
    if [ -f "$line" ]; then
      promotion_bounded cp -- "$line" "$saved/$n.original" || ok=0
    elif [ -e "$line" ] || [ -L "$line" ]; then
      ok=0
    else
      : >"$saved/$n.absent" || ok=0
    fi
  done <"$run_dir/promotions"
  rm -f "$run_dir/promotions.trace"
  if [ "$ok" = 1 ]; then
    mv "$saved" "$run_dir/promotion-files" || rm -rf "$saved"
  else
    rm -rf "$saved"
  fi
}
# Copies dune's list, failing on the first line that is not a relative path
# whose directory exists here (every promotion targets a file beside its dune
# stanza) -- the one guard against reading a warning as a path.
promotion_lines() {
  local line
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    case $line in '' | /* | \\* | [A-Za-z]:* | . | .. | ./* | ../* | */./* | */../* | */. | */..) return 1 ;; esac
    case $line in */*) [ -d "${line%/*}" ] || return 1 ;; esac
    printf '%s\n' "$line" || return 1
  done
}
# One dune query, bounded by what the cap leaves (five seconds kept back for
# the supervisor) and by 30 seconds; refused outright when nothing is left.
promotion_bounded() { # command...
  local bound=30 left
  if [ "$cap" -gt 0 ]; then
    left=$((cap - SECONDS - 5))
    [ "$left" -ge 1 ] || return 1
    [ "$left" -ge "$bound" ] || bound=$left
  fi
  perl -e 'alarm shift; exec @ARGV or exit 127' "$bound" "$@" </dev/null
}

# The run's slowest actions, recorded once it ends: `slowest` holds what
# tools/action-durations.sh prints for the five longest processes in the
# batch's own dune trace, and the digest shows it, so per-action duration data
# (the evidence behind TEST_CAP_DEFAULT) accumulates in every run directory
# with no manual step, and a TIMEOUT digest shows how close the other tests
# came. The reader decodes only timing fields, never the environment a trace
# also records (gh-ocannl-1280). The trace is the run's own: `_resolve` hands
# the batch's dune `--trace-file=<run dir>/trace.csexp`, right after its
# subcommand, so the worktree's shared `_build/trace.csexp` -- which a
# concurrent manual dune may be writing, under a build lock this script does
# not hold -- is neither read nor touched by the batch, and a run whose dune
# never started (a refused or cancelled slot wait) has no trace to misread.
# (The launch's other dune invocations -- the readers' build in
# batch_resolve, a GPU batch's device-probe build -- write the shared trace
# as any dune command does, after taking dune's build lock; what must not
# happen is a write or unlink outside that lock.) The supervisor
# reads it as the verdict's last step, once the child has exited, on every
# exit path -- the caps' included, where `_resolve` itself is killed -- with
# the caps disarmed, so recording never turns a finished run into a TIMEOUT;
# the reader is bounded (30 seconds, then KILL and a bounded reap) and never
# holds the worktree lock, so a reader that cannot even be reaped still lets
# the verdict publish and the lock clear (see supervisor_perl). The trace is
# then deleted: the records hold timing and test actions. An environment
# dump per run would pile up under the runs directory. The runner injects
# its trace option only for a recognised subcommand and leaves traces
# requested by `--trace-file` or an abbreviation to the caller.
explicit_trace_file() { # dune argv; 0 iff it names a trace file before dune's `--`
  for arg do
    case $arg in
      --) return 1 ;;
      --tr*) return 0 ;;
    esac
  done
  return 1
}

# 0 iff the dune argv before `--` already asks for a non-quiet display or
# carries/implies `--always-show-command-line` (gh-ocannl-2442). Dune rejects
# duplicate `--always-show-command-line`, including alongside `--release` or
# `-p`/`--for-release-of-packages` (which expand to include it).
explicit_action_boundaries() { # dune argv
  local arg display_next=0 skip_next=0
  for arg do
    if [ "$display_next" = 1 ]; then
      display_next=0
      case $arg in
        s | sh | sho | shor | short | v | ve | ver | verb | verbo | verbos | verbose) return 0 ;;
      esac
      continue
    fi
    if [ "$skip_next" = 1 ]; then
      skip_next=0
      continue
    fi
    case $arg in
      --) return 1 ;;
      --display) display_next=1 ;;
      --display=*)
        case ${arg#*=} in
          s | sh | sho | shor | short | v | ve | ver | verb | verbo | verbos | verbose) return 0 ;;
        esac ;;
      --alw* | --rel* | --for-* | --verb*) return 0 ;;
      -p | -p?*) return 0 ;;
      -[fw]*)
        if [[ $arg =~ ^-[fw]*p ]]; then return 0; fi
        if [[ $arg =~ ^-[fw]*[jx]$ ]]; then skip_next=1; fi ;;
      -j | -x | --alias | --alias-rec | --action-stdout-on-success | --action-stderr-on-success | \
        --build-dir | --cache | --cache-check-probability | --cache-storage-mode | --config-file | \
        --default-target | --diff-command | --dump-gc-stats | --error-reporting | --file-watcher | \
        --instrument-with | --only-packages | --pkg | --profile | --root | --sandbox | \
        --target-exec | --terminal-persistence | --trace-file | --watch-exclusions | --workspace)
        skip_next=1 ;;
    esac
  done
  return 1
}

# `fresh`'s operands (see the header): per-test aliases, each once, and `-j N`,
# into dune's argv `build --force --cache=disabled ALIAS... [-j N]` (fresh_args)
# and the alias list (fresh_aliases). The run's build directory goes in at
# `_resolve`, once the run directory exists. DIR must be a plain relative
# path, each segment starting with a letter, digit or `_` -- so no `.` or `..`
# segment and nothing absolute -- since it names where the test's action runs.
fresh_argv() { # operands
  local arg jobs= seen verb=fresh form='fresh [--cap N] [--test-cap N] @DIR/KIND-NAME... [-j N]' other='use `run`'
  if [ "$sub" = repeat ]; then
    verb="repeat --direct" form='repeat [--cap N] [--test-cap N] [--alone] --direct N @DIR/KIND-NAME... [-j N]'
    other='repeat it without --direct'
  fi
  fresh_aliases=() fresh_args=() fresh_jobs=
  while [ $# -gt 0 ]; do
    arg=$1
    shift
    case $arg in
      -j)
        [ $# -gt 0 ] || die "$verb: -j needs a width"
        jobs=$1
        shift ;;
      -j*) jobs=${arg#-j} ;;
      @*)
        if ! [[ $arg =~ $per_test_alias_re ]]; then
          die "$verb: not a per-test alias: $arg
  name each test as @DIR/runtest-NAME, @DIR/slow-NAME or @DIR/train-NAME (@@ for DIR alone);
  an aggregate (@runtest, @DIR/slow, @DIR/scans) or a directory-less alias is not one -- $other"
        fi
        for seen in ${fresh_aliases[@]+"${fresh_aliases[@]}"}; do
          [ "$seen" != "$arg" ] || die "$verb: $arg is named twice"
        done
        fresh_aliases+=("$arg") ;;
      *)
        die "$verb takes per-test aliases and -j N only, not: $arg
  usage: tools/test-run.sh $form
  (it passes --force, --cache=disabled and a build directory of its own; see the header)" ;;
    esac
  done
  [ ${#fresh_aliases[@]} -gt 0 ] ||
    die "$verb: name at least one per-test alias (@DIR/runtest-NAME, @DIR/slow-NAME, @DIR/train-NAME)"
  if [ -n "$jobs" ]; then
    case $jobs in '' | *[!0-9]* | 0*) die "$verb: -j wants a positive width, got: $jobs" ;; esac
  fi
  fresh_jobs=$jobs
  fresh_args=(build --force --cache=disabled "${fresh_aliases[@]}")
  [ -z "$jobs" ] || fresh_args+=(-j "$jobs")
}

# Which processes of a trace are a named test's action: the rule `fresh` times
# a test by (see the header) and `repeat --direct` replays a test by, one copy
# for both. Input: the alias list, then tools/action-durations.sh's `--tsv`
# rows. `mode=timings` prints `fresh`'s per-alias line (fresh_timings);
# `mode=rows` prints `ALIAS<TAB>ROW` for each row (1-based) that is the
# alias's action (_direct_plan). Both pass `-v art="$compile_artifact_ere"`.
#
# A compile artifact, by its file name: what a compile, link, preprocess or
# dependency step produces -- never a test's output. One copy, read by the
# attribution below (an output named after a test is not one of these) and by
# build_failure_awk (a failed process producing only these is a build step).
compile_artifact_ere='[.](exe|bc|bc-for-jsoo|js|cm[a-z]*|o|a|so|dll|d|pp[.]ml|pp[.]mli)$'
attribution_awk='
    function ends(s, t) { return length(s) >= length(t) && substr(s, length(s) - length(t) + 1) == t }
    function named(i) { # the alias i: a, rec (a recursive @), p, d (its DIR), base, name
      a = alias[i]; rec = substr(a, 1, 2) != "@@"; p = substr(a, rec ? 2 : 3)
      d = p; sub(/\/[^\/]*$/, "", d); base = substr(p, length(d) + 2)
      name = base; sub(/^[^-]*-/, "", name)
    }
    function in_dir(x) { return x == d || (rec && index(x, d "/") == 1) }
    function dir_of(s, x) { # the directory a row names: @D/ALIAS, D/FILE or (in D)
      if (s ~ /^\(in .*\)$/) return substr(s, 5, length(s) - 5)
      x = s; sub(/^@/, "", x); sub(/\/[^\/]*$/, "", x)
      return x
    }
    # A target is an output named after the test when its file name is
    # PRE.<anything> and it is not one of the compile artifacts the tests
    # executable leaves under the same name (NAME.exe, NAME.pp.ml, ...).
    function produces(s, pre, b) {
      b = s; sub(/^.*\//, "", b)
      if (substr(s, 1, 1) == "@" || substr(s, 1, 1) == "(" || !in_dir(dir_of(s))) return 0
      if (b ~ art) return 0
      return index(b, pre ".") == 1
    }
    function action_of(j, k, s) { # a target of row j is the alias action, or the test output
      for (k = 1; k <= ntg[j]; k++) {
        s = tg[j, k]
        if (s == "@" p || (rec && index(s, "@" d "/") == 1 && ends(s, "/" base))) return 1
        if (produces(s, name)) return 1
        # BASE-VARIANT names BASE.VARIANT.* (runtest-top_down_prec-extension)
        if (match(name, /-[^-]*$/) && produces(s, substr(name, 1, RSTART - 1) "." substr(name, RSTART + 1))) return 1
      }
      return 0
    }
    NR == FNR { alias[++n] = $0; next }
    {
      secs[++m] = $1; ex[m] = $2; prog[m] = $3; act[m] = $4; sub(/ \+[0-9]+$/, "", act[m])
      if (NF < 5) { ntg[m] = 1; tg[m, 1] = act[m] }
      else { ntg[m] = NF - 4; for (k = 5; k <= NF; k++) tg[m, k - 4] = $k }
    }
    END {
      for (i = 1; i <= n; i++) {
        named(i)
        for (j = 1; j <= m; j++) if (action_of(j)) { hits[i] = hits[i] " " j; claimed[j] = 1 }
        how[i] = "action"
      }
      # Only for a test none of whose processes was found so: its program
      # NAME.exe, in its directory, in a row no other named test claimed.
      for (i = 1; i <= n; i++) {
        if (hits[i] != "") continue
        named(i)
        how[i] = "program"
        for (j = 1; j <= m; j++)
          if (!claimed[j] && prog[j] == name ".exe" && in_dir(dir_of(act[j]))) {
            hits[i] = hits[i] " " j; claimed[j] = 1
          }
      }
      # Only for a test still without one: an alias action dune >= 3.25 names by
      # its digest alone (`@DIR/(anonymous-HASH)`, gh-ocannl-2216), in the
      # directory of the test, when exactly one named test there is still
      # without a process and exactly one such action ran there (its processes
      # share the digest). Two of either leave them all unattributed: the trace
      # cannot tell a helper alias action there from the test action itself.
      # A digest one of whose processes a test claimed (by its program) is the
      # action of that test: none of its rows goes to another.
      for (j = 1; j <= m; j++) if (claimed[j]) owned_digest[act[j]] = 1
      for (j = 1; j <= m; j++) {
        if (claimed[j] || (act[j] in owned_digest) || act[j] !~ /^@(.*\/)?\(anonymous-[0-9a-f]+\)$/) continue
        ad = dir_of(act[j])
        if (ad in anon_digests) { if (!index(anon_digests[ad] " ", " " act[j] " ")) anon_digests[ad] = anon_digests[ad] " " act[j] }
        else anon_digests[ad] = " " act[j]
        anon_rows[ad] = anon_rows[ad] " " j
      }
      for (i = 1; i <= n; i++) {
        if (hits[i] != "") continue
        named(i)
        if (!(d in anon_digests) || split(anon_digests[d], dg, " ") != 1) continue
        alone = 1
        for (k = 1; k <= n; k++) if (k != i && hits[k] == "") { pk = alias[k]; sub(/^@@?/, "", pk); sub(/\/[^\/]*$/, "", pk); if (pk == d) alone = 0 }
        if (!alone) continue
        how[i] = "anonymous"
        hits[i] = anon_rows[d]
      }
      # `rows` mode, for the plan of repeat --direct: the rows that are each named action.
      if (mode == "rows") {
        for (i = 1; i <= n; i++) {
          nh = split(hits[i], hl, " ")
          for (q = 1; q <= nh; q++) printf "%s\t%d\n", alias[i], hl[q]
        }
        exit 0
      }
      for (i = 1; i <= n; i++) {
        nh = split(hits[i], hl, " "); total = 0; exits = ""
        for (q = 1; q <= nh; q++) {
          j = hl[q]; total += secs[j]
          if (index("," exits ",", "," ex[j] ",") == 0) exits = exits (exits == "" ? "" : ",") ex[j]
        }
        state = nh ? "ran" : "not-run"
        if (exits == "") exits = "-"
        if (!nh) how[i] = "-"
        printf "%s\t%s\t%.2f\t%d\t%s\t%s\n", alias[i], state, total, nh, exits, how[i]
      }
    }'

# A `fresh` run's per-test times (see the header), in `_resolve` once dune has
# exited, from the run's own trace: the shipping reader's `--tsv` rows -- the
# same whitelisted fields its table prints (gh-ocannl-1280), every target of a
# process included -- bounded like the promotion list, within what is left of
# the run's cap (a test that ends near the cap is UNTIMED, never a TIMEOUT
# after dune passed), then attributed to the named aliases. `timings`
# holds one line per alias, `ALIAS<TAB>ran|not-run<TAB>SECONDS<TAB>PROCS<TAB>EXITS<TAB>HOW`,
# HOW naming the rule that found its processes (`action`, `program`, `-`);
# a reader that fails leaves `timings-skipped` with its last diagnostic
# instead. A trace holding no process at all is the reader's refusal, and
# means every named test is NOT RUN, not that the times are unreadable.
fresh_timings() { # <trace file>
  local tsv=$run_dir/fresh-processes.tsv err=$run_dir/fresh-processes.err why
  rm -f "$run_dir/timings" "$run_dir/timings.tmp" "$run_dir/timings-skipped"
  if [ "$cap" -gt 0 ] && [ $((cap - SECONDS - 5)) -lt 1 ]; then
    echo "the run's cap was nearly spent when dune exited" >"$run_dir/timings-skipped"
    return 0
  fi
  if ! promotion_bounded bash "$runner_root/tools/action-durations.sh" --tsv -n 0 "$1" >"$tsv" 2>"$err" 9>&-; then
    if grep -q '^action-durations.sh: no process in ' "$err" 2>/dev/null; then
      : >"$tsv"
    else
      why=$(grep . "$err" 2>/dev/null | tail -n 1 | cut -c1-300)
      [ -n "$why" ] || why="the trace reader failed, or did not finish within its bound"
      printf '%s\n' "$why" >"$run_dir/timings-skipped"
      rm -f "$tsv" "$err"
      return 0
    fi
  fi
  awk -F '\t' -v mode=timings -v art="$compile_artifact_ere" "$attribution_awk" "$run_dir/fresh-aliases" "$tsv" >"$run_dir/timings.tmp" 2>"$err" &&
    mv -f "$run_dir/timings.tmp" "$run_dir/timings" || {
      rm -f "$run_dir/timings.tmp"
      printf 'the per-test times could not be recorded: %s\n' \
        "$(grep . "$err" 2>/dev/null | head -n 1 | cut -c1-200)" >"$run_dir/timings-skipped"
    }
  rm -f "$tsv" "$err"
}

# A red run whose build failed before its tests ran (gh-ocannl-1547): dune
# exits 1 for a compile error as for a failed claim, and read as one, a mutant
# that did not compile passed for a caught one -- and the `.exe.output` an
# earlier run left beside it for the mutant's output. Its own trace tells them
# apart: a build step is a process that exited nonzero and produced nothing but
# compile artifacts (compile_artifact_ere) -- the compiler, the linker, the ppx
# driver, ocamldep, a C stub's cc. A test's own action never qualifies (an
# alias action, a NAME.exe.output or NAME.actual producer), nor a process the
# run's end left open, nor one with no target (`(in DIR)`), nor a rule
# generating sources (its targets are not compile artifacts): those stay FAIL.
# Input: tools/action-durations.sh's `--tsv` rows; prints `PROG<TAB>ACTION`
# per build step that failed.
build_failure_awk='
    $2 !~ /^[0-9]+$/ || $2 == 0 { next }
    {
      act = $4; sub(/ \+[0-9]+$/, "", act)
      n = NF < 5 ? 1 : NF - 4; ok = 1
      for (k = 1; k <= n; k++) {
        t = NF < 5 ? act : $(k + 4); b = t; sub(/^.*\//, "", b)
        if (substr(t, 1, 1) == "@" || substr(t, 1, 1) == "(" || b !~ art) ok = 0
      }
      if (ok) print $3 "\t" act
    }'

# Recorded in `_resolve` once a red dune has exited, from the run's own trace,
# bounded like the promotion list: `build-failures`, build_failure_awk's rows,
# published only when there is one. The digest reads a red run with it as
# BUILD FAILED (exit 65). Beside it, `stale-outputs`: each stdout file a test
# the argv names (`@DIR/runtest-NAME`, `slow-`, `train-`) leaves under the
# build directory -- NAME.exe.output, NAME.actual or NAME.output in DIR, the
# files tools/mutation-run.sh counts -- that no process of this run's trace
# produced: an earlier run's, which the digest names so that nobody reads it as
# this one's. Read from the trace, not from timestamps: a file system's mtime
# granularity cannot tell a file written this second from one written by the
# run before.
# Not where the argv names its own build directory or root (no worktree
# `_build` to look in). A reader that fails records nothing, and the run reads
# FAIL as before.
record_build_failures() { # <trace file>
  local tsv=$run_dir/build-processes.tsv alias d name rel bd
  [ -f "$1" ] || return 0
  if promotion_bounded bash "$runner_root/tools/action-durations.sh" --tsv -n 0 "$1" >"$tsv" 2>/dev/null 9>&- &&
     awk -F '\t' -v art="$compile_artifact_ere" "$build_failure_awk" "$tsv" >"$run_dir/build-failures.tmp" &&
     [ -s "$run_dir/build-failures.tmp" ]; then
    mv -f "$run_dir/build-failures.tmp" "$run_dir/build-failures"
  fi
  rm -f "$run_dir/build-failures.tmp"
  if [ -s "$run_dir/build-failures" ] && [ -n "$promotions_recordable" ]; then
    bd=${DUNE_BUILD_DIR:-_build}/default
    case $bd in /*) ;; *) bd=$PWD/$bd ;; esac
    for alias in ${named_tests[@]+"${named_tests[@]}"}; do
      alias=${alias#@}
      alias=${alias#@}
      d=${alias%/*} name=${alias##*/}
      name=${name#*-}
      for rel in "$d/$name.exe.output" "$d/$name.actual" "$d/$name.output"; do
        [ -f "$bd/$rel" ] || continue
        # A row's targets are its fifth field on, relative to the build context.
        awk -F '\t' -v t="$rel" '{ for (k = 5; k <= NF; k++) if ($k == t) { f = 1; exit } }
                                END { exit !f }' "$tsv" || printf '%s\n' "$bd/$rel"
      done
    done >"$run_dir/stale-outputs.tmp" 2>/dev/null
    if [ -s "$run_dir/stale-outputs.tmp" ]; then
      mv -f "$run_dir/stale-outputs.tmp" "$run_dir/stale-outputs"
    else
      rm -f "$run_dir/stale-outputs.tmp"
    fi
  fi
  rm -f "$tsv"
}

new_run() {
  local stamp
  stamp=$(date -u '+%Y%m%dT%H%M%SZ %s') || die "cannot read the run start time"
  run_started=${stamp#* }
  run_dir=$RUNS/${stamp%% *}-$$
  mkdir "$run_dir" || die "cannot create $run_dir"
  # Every pre-launch metadata write is checked: a quota hit or squatter that
  # slipped through here would let the launch report success while status,
  # wait and the supervisor all operate on a run that cannot be tracked.
  { { printf '%q ' "$@"; echo; } >"$run_dir/cmd" &&
    printf '%s\n' "$cap" >"$run_dir/cap" &&
    printf '%s\n' "${cap_why:-asked for}" >"$run_dir/cap-source" &&
    printf '%s\n' "$PWD" >"$run_dir/wt" &&
    printf '%s\n' "$RUNS" >"$run_dir/runs" &&
    { perl -e "$proc_table_perl" chain 2>/dev/null || :; } >"$run_dir/launchers" &&
    record_checkout &&
    { [ -z "${pp_scope:-}" ] || printf '%s\n' "$pp_scope" >"$run_dir/prepush-scope"; } &&
    { [ -z "${pp_scans:-}" ] || printf '%s\n' "$pp_scans" >"$run_dir/prepush-scans"; } &&
    if explicit_diff_command "$@"; then
      echo 'on the command line' >"$run_dir/diff-command"
    elif [ -n "${DUNE_DIFF_COMMAND:-}" ]; then
      printf 'DUNE_DIFF_COMMAND=%s\n' "$DUNE_DIFF_COMMAND" >"$run_dir/diff-command"
    fi &&
    : >"$run_dir/log"; } || die "cannot write run metadata in $run_dir"
  # `diff-command` records that the run chose its own diff presentation, on
  # dune's command line or through its environment -- a launch-time fact the
  # digest's reading of the log depends on (see `digest`).
  # `launchers` is the launch's own chain -- this launcher and each ancestor,
  # by pid and start token, empty where the process table cannot be read --
  # which a reader of `last` discounts from the launches it sees in flight
  # (see proc_table_perl). Written before the lock: a launch refused there
  # removes its directory, and its chain with it.
  # `runs` is the state root this run's lock and pointers live under: `stop`
  # and retention read them from there, whichever OCANNL_TOOL_TEST_RUNS the
  # caller has -- and its absence marks a run of the version that kept them
  # beside the worktree (see lock_paths_of).
  # Runs are throwaway diagnostics; reap old ones so the directory cannot grow
  # without bound. Deletion demands the full run schema -- the timestamped
  # name AND this script's metadata files -- never mere position under $RUNS,
  # because the override can point $RUNS at a directory with other tenants
  # and "has a file named exit" must not mark those for deletion. Age is the
  # VERDICT file's, since a verdict-less directory may be a live run
  # (`--cap 0` is supported and unbounded); those are reaped only on a much
  # longer leash, as crash leftovers.
  # -mindepth 1 plus the explicit guard: find emits the starting directory
  # itself at depth 0, and an override pointing $RUNS at a directory that
  # happens to match the schema must not get the whole state root deleted.
  find "$RUNS" -mindepth 1 -maxdepth 1 -type d -name '2*Z-*' 2>/dev/null |
    while IFS= read -r d; do
      [ "$d" = "$RUNS" ] && continue
      # The find glob is only a pre-filter; deletion requires the EXACT
      # generated shape -- YYYYMMDDTHHMMSSZ-<pid> -- so a stray directory
      # like `2-oldZ-backup` cannot qualify even if it contains files with
      # the metadata names.
      b=$(basename "$d")
      case $b in
        [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z-*) ;;
        *) continue ;;
      esac
      # NON-greedy strip: the prefix pattern pins the first `Z-` to position
      # 15, so this is the entire remainder of the basename -- a name like
      # `...Z-archiveZ-456` leaves `archiveZ-456` here and is rejected,
      # where a greedy strip would leave `456` and pass it.
      case ${b#*Z-} in '' | *[!0-9]*) continue ;; esac
      [ -f "$d/cmd" ] && [ -f "$d/cap" ] || continue
      if [ -f "$d/exit" ]; then
        if [ -n "$(find "$d/exit" -mtime +7 2>/dev/null)" ]; then
          # A completed run whose leftovers still hold ITS worktree's lock
          # keeps its metadata -- deleting it would strand that worktree
          # with the advertised status/stop recovery pointing at nothing.
          lock_still_owned "$d" && continue
          rm -rf "$d"
        fi
      else
        # A verdict-less directory may be a LIVE run (--cap 0 is supported and
        # unbounded, and $RUNS is shared across worktrees): never reap while
        # its owner still runs, and age it by the newest file INSIDE --
        # appending to `log` does not touch the directory's mtime.
        sup_alive "$d" && continue
        # Same held-lock guard as the completed branch: a crashed run's
        # descendant can hold its worktree lock without a verdict on record.
        lock_still_owned "$d" && continue
        [ -z "$(find "$d" -mtime -30 2>/dev/null | head -1)" ] && rm -rf "$d"
      fi
    done
}

# "Is the recorded supervisor still running?" -- answered with the pid AND a
# start-time token, because a bare `kill -0` latches onto whatever process
# recycled the pid after a reboot or a supervisor crash: `status`/`list` would
# report a stale run as active forever and `stop` would TERM an innocent
# process. An empty token (MSYS ps without lstart) degrades to the plain
# pid check rather than failing.
lock_held() { # <lock-file>; exits 0 iff some process holds its flock
  perl -e 'use Fcntl ":flock";
           open(my $fh, ">>", $ARGV[0]) or exit 1;
           exit(flock($fh, LOCK_EX | LOCK_NB) ? 1 : 0)' "$1" 2>/dev/null
}

# Non-writing lock snapshot shared by the public queries and idle. Missing
# locks are idle; inspection errors must never be mistaken for absence.
probe_locks() {
  perl -e '
      use Fcntl ":flock";
      use Errno qw(EWOULDBLOCK EAGAIN ENOENT);
      my @handles;
      for my $path (@ARGV) {
        unless (lstat $path) {
          next if $! == Errno::ENOENT;
          exit 2;
        }
        -f $path or exit 2;
        # Read/write access matches the existing lock on MSYS too, but this
        # probe never writes, creates, truncates, or unlinks a lock file.
        open my $fh, "+<", $path or exit 2;
        flock($fh, LOCK_EX | LOCK_NB)
          or exit(($! == EWOULDBLOCK || $! == EAGAIN) ? 3 : 2);
        push @handles, $fh;
      }
      exit 0;
  ' "$@"
}

# Is the RECORDED worktree of run-dir $1 still locked with $1 as the named
# owner? Then $1's leftovers are what is holding it -- grounds both for
# reaping them (stop) and for keeping $1's metadata alive (retention).
lock_still_owned() {
  lock_paths_of "$1" || return 1
  [ "$(cat "$run_owner" 2>/dev/null)" = "$1" ] && lock_held "$run_lock"
}
recorded_absolute_path() {
  case $1 in
    /*) ;;
    [A-Za-z]:/*) case ${OSTYPE:-} in msys* | cygwin*) ;; *) return 1 ;; esac ;;
    *) return 1 ;;
  esac
  case $1 in *$'\n'* | *$'\r'*) return 1 ;; esac
}

read_query_record() {
  local record
  [ -f "$1" ] && [ -r "$1" ] || return 1
  # Validate the bytes before shell capture strips trailing LF. A record is
  # exactly one nonempty, LF-terminated path; no CR, NUL, or second record.
  record=$(perl -e '
    open my $fh, "<:raw", $ARGV[0] or exit 1;
    my $line = <$fh>;
    defined($line) && $line =~ /\A[^\x00\r\n]+\n\z/ && eof($fh) or exit 1;
    binmode STDOUT;
    print $line;
  ' -- "$1") || return 1
  recorded_absolute_path "$record" || return 1
  printf '%s\n' "$record"
}

# Where run-dir $1's lock and owner pointer live: under the state root it
# recorded in `runs`, keyed by its worktree. A run with no `runs` on record
# was launched by the version that kept both BESIDE the worktree
# (`.test-run.lock`, `.test-run.lock.owner`); its leftovers, if any, hold
# THAT lock, and only those paths can attribute and reap them. Sets
# run_wt, run_runs, run_lock, run_owner; fails when the run recorded no worktree.
# Queries additionally reject present but invalid metadata rather than treating
# it as an old run. Other callers retain their historical best-effort behavior.
lock_paths_of() {
  local r k
  if [ "${2:-}" = query ]; then
    run_wt=$(read_query_record "$1/wt") || return 1
    r=
    if [ -e "$1/runs" ] || [ -L "$1/runs" ]; then
      r=$(read_query_record "$1/runs") || return 1
    fi
  else
    run_wt=$(cat "$1/wt" 2>/dev/null) || return 1
    [ -n "$run_wt" ] || return 1
    r=$(cat "$1/runs" 2>/dev/null)
  fi
  run_runs=$r
  if [ -n "$r" ]; then
    k=$(wt_key_of "$run_wt")
    run_lock=$r/lock-$k
    run_owner=$r/owner-$k
  else
    run_lock=$run_wt/.test-run.lock
    run_owner=$run_wt/.test-run.lock.owner
  fi
}

# One fixed rendering for start-time tokens: lstart is locale- AND
# timezone-formatted, so an unpinned rendering makes the same process print
# differently from a shell in another TZ -- classifying a live run as dead
# and letting stop refuse to reach it.
ps_token() {
  # Linux: starttime in clock ticks from /proc/<pid>/stat -- lstart's
  # one-second resolution cannot tell a pid recycled within the same second
  # from the original. Elsewhere: lstart under a pinned locale/TZ.
  if [ -r "/proc/$1/stat" ]; then
    perl -e '
      open my $fh, "<", "/proc/$ARGV[0]/stat" or exit 0;
      my $s = <$fh>;
      $s =~ /^(?s:.*)\)\s+(.*)$/ or exit 0;   # comm may contain spaces/parens: the LAST ") " ends it
      my @f = split /\s+/, $1;        # $f[0] is field 3 (state)
      print defined $f[19] ? $f[19] : "";
    ' "$1" 2>/dev/null
  else
    # Squeezed AND trimmed: ps pads lstart to a fixed width, and tokens are
    # compared as strings against records written by other renderers (the
    # group leader trims its own) -- one canonical form for all writers.
    LC_ALL=C TZ=UTC ps -o lstart= -p "$1" 2>/dev/null |
      tr -s ' ' | sed 's/^ *//; s/ *$//'
  fi
}

proc_identity_matches() { # pid-file token-file -- zombies retain identity
  local pid tok now
  pid=$(cat "$1" 2>/dev/null) || return 1
  # A corrupted or forged pid file must never reach kill: 0 and negative
  # values are POSIX kill specials (caller's group / broadcast), so only a
  # positive decimal integer is a pid at all.
  case $pid in '' | *[!0-9]* | 0) return 1 ;; esac
  kill -0 "$pid" 2>/dev/null || return 1
  tok=$(tr -s ' ' <"$2" 2>/dev/null | sed 's/^ *//; s/ *$//') || tok=
  # No RECORDED identity (MSYS ps without lstart) degrades to the plain pid
  # check -- but where one was recorded, a pid that can no longer produce a
  # token (exited between kill -0 and ps_token, possibly recycled) must
  # fail, not pass.
  [ -z "$tok" ] && return 0
  now=$(ps_token "$pid")
  [ -n "$now" ] || return 1
  [ "$tok" = "$now" ]
}
proc_alive() { # pid-file token-file
  local pid
  proc_identity_matches "$1" "$2" || return 1
  pid=$(cat "$1" 2>/dev/null) || return 1
  # A zombie retains identity but will never publish anything; status/wait
  # must not treat it as live. Empty state (ps without the column) falls
  # through as the portable over-reporting fallback.
  case $(ps -o state= -p "$pid" 2>/dev/null | tr -d ' ') in Z*) return 1 ;; esac
  return 0
}
# The run's OWNER: the supervisor of a `run`/`start`, the coordinator of a
# `repeat` -- the process that publishes the verdict and that `stop` TERMs.
# Transitional: a run recorded by the previous version (no `runs`, see
# lock_paths_of) kept its owner -- the wrapper subshell, or the repeat
# coordinator, in `wpid`/`wtoken` -- apart from the supervisor in `pid`,
# and that owner outlives the supervisor while it publishes, or between
# repeat iterations; delete with the legacy paths.
sup_alive() { proc_alive "$1/pid" "$1/ptoken" || legacy_owner_alive "$1"; }
legacy_owner_alive() { [ ! -f "$1/runs" ] && proc_alive "$1/wpid" "$1/wtoken"; }
# Group signaling demands a RECORDED leader token: proc_alive's empty-token
# fallback exists for supervisor pids on platforms without lstart,
# and is too weak to aim a signal at a whole, possibly recycled, process
# group.
group_verified() { [ -s "$1/gtoken" ] && proc_alive "$1/pgid" "$1/gtoken"; }
group_identity_matches() {
  [ -s "$1/gtoken" ] && proc_identity_matches "$1/pgid" "$1/gtoken"
}

# A launch that has not published its run yet (gh-ocannl-1830). `last` is the
# run this worktree published most recently, and a launch is published only
# once it runs: one queued behind a wrapper that waits first -- `fleet-worker.sh
# execution slot --wait-window -- tools/test-run.sh run ...`, waiting out a
# measurement or a free slot before it starts this script at all -- is no run
# yet, so `wait last` used to return the previous run's verdict while the
# caller's own batch was still queued: a false green, three times in one wave.
# (The slot this script takes itself is no such wait: it is taken after the
# publication, inside the run.) Nothing on disk says a launch is queued, so it
# is read off the process table, the one record every wrapper keeps whole:
# each process of a launch's chain -- the shell that spawned it, bg-run.sh,
# fleet-worker.sh and its Python, this script's own launcher -- carries the
# launch's words in its argv from its spawn until the batch ends, and none
# exits before the next one exists.
#
# A process is one of THIS worktree's launches in flight when, as a fail-closed
# allowlist read off its EXEC ARGV -- the command it runs, never shell text:
# it is of this uid, and neither this reader nor an ancestor of it (the
# caller's own shell may name a launch: `start ... && wait last`), nor a fork
# of another (a subshell carries its parent's argv, and so does an orphan of
# parent 1 -- the slot wrapper's double-forked guardian -- beside a process of
# this uid with the very same argv in the same directory that is no orphan:
# that one counts; orphans that all carry one argv there count once, credited
# when any of them is); its
# program (the first word, its basename) is a shell (sh, bash, zsh, dash,
# ksh), env, perl, python or Python, or one of timeout, nohup, nice,
# caffeinate or setsid -- an agent CLI holding a prompt that quotes a launch
# never counts; and at a COMMAND POSITION of its argv -- its first word, or the
# first after a `--` (the separator of every fleet wrapper: `fleet-worker.sh
# execution slot ... -- CMD`, `bg-run.sh start DIR -- CMD`) that comes before
# any script text (a `-c` or `-e` and what follows it), with env and its
# assignments, nohup, setsid, nice, timeout and its duration, caffeinate --
# each with its options and the operand of those that take one (`timeout -k 5
# 60`, `nice -n 5`, `env -u NAME`) -- or an interpreter and its options peeled
# off -- stands a word whose basename is
# `test-run.sh`, followed by a launching verb (run, start, fresh, repeat, or
# prepush without `--list`), with no `ssh` and no `execution leg` before it
# (those launch on another box). That word names THIS worktree's script:
# absolute, `~/`, or relative to the directory the command runs in -- the
# process's working directory (/proc/PID/cwd, else lsof), or where an `env
# -C DIR` / `--chdir=DIR` before the word moves it (gh-ocannl-1913) -- its
# directory's parent being this worktree; one
# that resolves to no file is tried again joined with up to eight words
# before it (a path holding spaces, split by the table's flattening), and a
# relative one that still names none, from a command whose directory IS this
# worktree, is this script after its own `cd` to the root (`cd tools && bash
# ./test-run.sh run`). A `-c` string is never parsed: a launch a shell's own
# control flow holds (`run A; sleep 60; run B`) is seen once its own process
# runs it, not before (leg 105 of tools/test-test-run.sh pins it). And it
# runs under THIS state root: the OCANNL_TOOL_TEST_RUNS an `env` prefix of
# its argv assigns (or unsets, `-u` or `-i`: the default root, under the HOME
# the prefix gives it, else unknown; a relative one is relative to the worktree,
# where the script cds first, and `~` is literal), else, unknown, here -- environments are never
# read (/proc/PID/environ is the exec-time one, stale under a wrapper that
# exports before it runs its command).
#
# It is NOT in flight when a run of this worktree recorded it in its launch
# chain (`launchers`, below): the launcher of that run and every ancestor it
# had, by pid, start token and an MD5 of its argv (a process that `exec`s
# keeps the first two, and its new argv is a launch no run has credited) --
# read only from a published run: the one `last` names, or one whose
# supervisor recorded itself (`pid`) or that has a verdict, and never a
# plan's (`unpublished`), so a launch between its directory and its
# publication (the lock taken in between) is still in flight. So a run's own
# chain living on after its verdict (an attached launcher printing the
# digest, the slot's wrapper releasing it, a shell that ran it and went on --
# even once a later run has published) is never read as a launch to come.
# Out of reach, said so: a launch no live argv names yet, or names in a way
# this cannot resolve (a variable, a path with two spaces in a row);
# `bisect`'s steps (its frozen runner is another tree's); a launch on another
# box. Over-read, loudly: a launch of this worktree under another
# OCANNL_TOOL_TEST_RUNS its argv does not name (one exported to it) is in
# flight here, and once gone, one that ended unpublished.
#
# The table comes from /proc where it exists (Linux, Cygwin/MSYS) -- the argv
# words exact, whitespace and all -- from `ps` elsewhere, flattened, a word
# that held whitespace split with it (a root holding whitespace is then not
# this reader's to recognize: a reader whose own root holds whitespace
# excludes no launch by its root); start tokens are ps_token's renderings
# (stat's starttime, or lstart under C/UTC), so the chain a launcher recorded
# compares as strings.
# Modes: `chain` prints "PID TOKEN ARGV-MD5" for this reader's parent and each ancestor
# above it; `pending ROOT UID RUNS [LAST]` prints "PID ARGV" for each launch
# in flight, RUNS being the state root whose run directories hold the chains
# and LAST the run `last` names.
# Exits 2 when the table cannot be read.
proc_table_perl='
use strict; use warnings; use Cwd (); use Digest::MD5 (); use POSIX (); use Time::Local ();
my ($mode, $root, $uid, $runs, $last) = @ARGV;
my (%pp, %uid, %tok, %args, %argv);
sub slurp { open(my $f, "<", $_[0]) or return undef; local $/; my $s = <$f>; close $f; return $s }
my $proc = -d "/proc/$$";
if ($proc) {
  opendir(my $d, "/proc") or exit 2;
  for my $p (grep { /\A[0-9]+\z/ } readdir $d) {
    my $st = slurp("/proc/$p/stat");
    next unless defined $st && $st =~ /^(?s:.*)\)\s+(.*)$/;
    my @f = split /\s+/, $1;
    $pp{$p} = $f[1];
    $tok{$p} = defined $f[19] ? $f[19] : "";
    my $s = slurp("/proc/$p/status");
    $uid{$p} = $1 if defined $s && $s =~ /^Uid:\s*([0-9]+)/m;
    my $c = slurp("/proc/$p/cmdline");
    $c = "" unless defined $c;
    $c =~ s/\0+\z//;
    $argv{$p} = [split /\0/, $c]; # the words as exec got them, whitespace and all
    $c =~ tr/\0/ /;
    $args{$p} = $c;
  }
  closedir $d;
} else {
  $ENV{LC_ALL} = "C";
  $ENV{TZ} = "UTC";
  open(my $ps, "-|", "ps", "-axww", "-o", "pid=,ppid=,uid=,lstart=,args=") or exit 2;
  while (my $l = <$ps>) {
    my @f = split " ", $l;
    next unless @f >= 8 && $f[0] =~ /\A[0-9]+\z/;
    ($pp{$f[0]}, $uid{$f[0]}) = @f[1, 2];
    $tok{$f[0]} = join(" ", @f[3 .. 7]);
    $args{$f[0]} = join(" ", @f[8 .. $#f]);
  }
  close $ps;
}
exit 2 unless exists $pp{$$};
if ($mode eq "chain") {
  my %seen;
  for (my $p = $pp{$$}; defined $p && $p > 1 && exists $pp{$p} && !$seen{$p}++; $p = $pp{$p}) {
    print "$p $tok{$p} ", Digest::MD5::md5_hex($args{$p}), "\n";
  }
  exit 0;
}
my %anc;
for (my $p = $$; defined $p && $p > 1 && !$anc{$p}; $p = $pp{$p}) { $anc{$p} = 1 }
my (%known, %known_argv);
if (defined $runs && opendir(my $rd, $runs)) {
  for my $e (grep { /\A[0-9]{8}T[0-9]{6}Z-[0-9]+\z/ } readdir $rd) {
    my $w = slurp("$runs/$e/wt");
    next unless defined $w && $w eq "$root\n";
    next if -e "$runs/$e/unpublished";
    next unless -e "$runs/$e/pid" || -e "$runs/$e/exit" || (defined $last && "$runs/$e" eq $last);
    my $c = slurp("$runs/$e/launchers");
    # The verdict time bounds the argv credit (orphan_started, below).
    my $until = -e "$runs/$e/exit" ? (stat "$runs/$e/exit")[9] : 9**9**9;
    for my $l (split /\n/, defined $c ? $c : "") {
      $known{$l} = 1;
      next unless $l =~ / ([0-9a-f]{32})\z/;
      $known_argv{$1} = $until if !defined $known_argv{$1} || $known_argv{$1} < $until;
    }
  }
  closedir $rd;
}
my %verb = map { $_ => 1 } qw(run start fresh repeat prepush);
my $prog = qr{\A-?(?:(?:ba|z|da|k)?sh|env|perl[0-9.]*|[Pp]ython[0-9.]*|g?timeout|nohup|nice|caffeinate|setsid)(?:\.exe)?\z};
sub base { my $w = shift; $w =~ s{\A.*/}{}s; return $w }
my %cwd;
sub cwd_of {
  my $p = shift;
  return $cwd{$p} if exists $cwd{$p};
  return $cwd{$p} = cwd_read($p);
}
sub cwd_read {
  my $p = shift;
  return readlink("/proc/$p/cwd") if $proc;
  open(my $l, "-|", "lsof", "-a", "-p", $p, "-d", "cwd", "-Fn") or return undef;
  my $c;
  while (my $x = <$l>) { chomp $x; $c = substr($x, 1) if $x =~ /\An/ }
  close $l;
  return $c;
}
# The command positions of an exec argv: its first word, and the first word
# after each `--` (the separator of the wrappers fleet-worker.sh, bg-run.sh); at
# each, a prefix program (env and its assignments, nohup, setsid, nice,
# timeout and its duration, caffeinate, or an interpreter and its options) is
# peeled to the word it runs. A `-c` string is no command: never parsed.
# Each position maps to what its prefixes carried (gh-ocannl-1913): `dir`,
# the directory an `env -C DIR` / `--chdir=DIR` moves the command to (a
# relative one is relative to the directory of the process, or to the `-C` before it), and
# `runs`, the state root an `env OCANNL_TOOL_TEST_RUNS=ROOT` assignment gives
# it ("" for `-u OCANNL_TOOL_TEST_RUNS` or `-i`, which clear it: the default,
# unless an assignment after them), and `home`, the HOME an env prefix gives
# or clears the same way (the default root is under the HOME of the launch, not
# that of the reader); undef where no prefix said. Options are read in getopt
# grammar: `--unset=NAME` or `--unset NAME`, `-uNAME` or `-u NAME`, clusters
# (`-iC DIR`), a bare `-` for `-i`, and `-S STRING` whose string is the
# command (its words, once the table flattened them, are the words after it). Within one env invocation the
# last `-C` wins, resolved against the directory env was entered in (GNU
# env replaces, never composes); between nested ones they compose. A start
# after a `--` -- of a wrapper, or of an interpreter -- at the very word a
# prefix peeled to keeps what the prefix carried.
my %interp = map { $_ => 1 } qw(sh bash zsh dash ksh);
sub absolute { return $_[0] =~ m{\A(?:/|[A-Za-z]:[/\\])} } # a Windows drive spelling too (MSYS)
# A value still holding shell text -- `$`, a quote, a backslash: the words of
# an `env -S` string before env expands them -- is not read: the root or the
# directory it names is unknown, and an unknown one keeps the launch here.
sub plain { return $_[0] !~ /[\$`\x27"\\]/ }
sub env_dir { # the directory env was entered in, a `-C` operand (literal: env expands no `~`)
  my ($prev, $d) = @_;
  return $d if absolute($d) || !defined $prev;
  return "$prev/$d";
}
sub positions {
  my @w = @_;
  my %at;
  # Script text (after the first `-c` or `-e`) holds no separator.
  my $text = (grep { $w[$_] eq "-c" || $w[$_] eq "-e" } 0 .. $#w)[0];
  $text = @w unless defined $text;
  my @starts = (0, grep { $w[$_ - 1] eq "--" } 1 .. $text - 1);
  for my $j (@starts) {
    my ($dir, $runs_at, $home_at, $dir_unknown, $runs_text, $home_text);
    while ($j <= $#w) {
      (my $b = base($w[$j])) =~ s/\A-//;
      $b =~ s/\.exe\z//;
      if ($b eq "nohup" || $b eq "setsid") { $j++; next }
      # A prefix program: its options, the operand of each that takes one
      # (spaced; `--opt=V` is one word), then, for timeout, its duration.
      my %takes = (env => "u|C|P|S|-unset|-chdir", nice => "n|-adjustment", caffeinate => "t|w",
                   timeout => "k|s|-kill-after|-signal", gtimeout => "k|s|-kill-after|-signal");
      if (exists $takes{$b}) {
        my $op = qr/\A-(?:$takes{$b})\z/;
        my $entry = $dir;
        $j++;
        while ($j <= $#w && ($w[$j] =~ /\A-/ || ($b eq "env" && $w[$j] =~ /=/))) {
          last if $w[$j] eq "--";
          if ($b eq "env") {
            # env in getopt grammar: a long option with its operand attached
            # (`--unset=NAME`) or spaced; a cluster of short ones (`-iC DIR`,
            # `-uNAME`), the first that takes an operand taking the rest of
            # the word, else the next word; a bare `-`, which is `-i`; an
            # assignment. `-S STRING` / `--split-string` hands its string to
            # the command: flattened, its words are the words that follow (an
            # attached one starts in this very word, which is rewritten to it).
            my ($opt, $val) = ($w[$j], undef);
            my @short;
            if ($opt =~ /\A--(unset|chdir|ignore-environment|argv0|split-string)(?:=(.*))?\z/s) { ($opt, $val) = ($1, $2) }
            elsif ($opt eq "-") { $runs_at = ""; $home_at = ""; $runs_text = $home_text = 0; $opt = "" }
            elsif ($opt =~ /\A-([^-].*)\z/s) { @short = split //, $1; $opt = "" }
            elsif ($opt =~ /\AOCANNL_TOOL_TEST_RUNS=(.*)\z/s) { $runs_text = !plain($1); $runs_at = $runs_text ? undef : $1; $opt = "" }
            elsif ($opt =~ /\AHOME=(.*)\z/s) { $home_text = !plain($1); $home_at = $home_text ? undef : $1; $opt = "" }
            else { $opt = "" }
            while (@short) {
              my $o = shift @short;
              if ($o eq "i") { $runs_at = ""; $home_at = ""; $runs_text = $home_text = 0 }
              elsif ($o =~ /\A[uCPaLUS]\z/) {
                $opt = $o eq "u" ? "unset" : $o eq "C" ? "chdir" : $o eq "S" ? "split-string" : "operand";
                $val = join("", @short) if @short;
                @short = ();
              }
            }
            if ($opt eq "split-string") {
              # The string, one word where the table kept it whole, is
              # split on whitespace as env splits it (quotes unread: plain).
              if (defined $val && length $val) { splice(@w, $j, 1, split(" ", $val)) } else { $j++; splice(@w, $j, 1, split(" ", $w[$j])) if $j <= $#w }
              next;
            }
            if (length $opt) {
              if ($opt eq "ignore-environment") { $runs_at = ""; $home_at = ""; $runs_text = $home_text = 0 }
              else {
                unless (defined $val) { $val = $w[$j + 1] if $j < $#w; $j++ }
                if (defined $val && $opt eq "chdir") { if (plain($val)) { $dir = env_dir($entry, $val) } else { $dir = undef; $dir_unknown = 1 } }
                elsif (defined $val && $opt eq "unset") {
                  if ($val eq "OCANNL_TOOL_TEST_RUNS") { $runs_at = ""; $runs_text = 0 }
                  if ($val eq "HOME") { $home_at = ""; $home_text = 0 }
                }
              }
            }
            $j++;
            next;
          }
          $j++ if $w[$j] =~ $op;
          $j++;
        }
        $j++ if $j <= $#w && $w[$j] eq "--";
        $j++ if $b =~ /timeout\z/;
        next;
      }
      if ($interp{$b}) {
        $j++;
        $j++ while $j <= $#w && $w[$j] =~ /\A-/ && $w[$j] ne "-c" && $w[$j] ne "--";
        last if $j > $#w || $w[$j] eq "-c";
        if ($w[$j] eq "--") { $j++; next }
      }
      $at{$j} = { dir => $dir, runs => $runs_at, home => $home_at, dir_unknown => $dir_unknown, runs_text => $runs_text, home_text => $home_text } unless exists $at{$j};
      last;
    }
  }
  return (\%at, \@w);
}
# The directory a command at a position runs in: its `env -C`, relative to
# the directory of the process, else that one; undef when unknown.
sub dir_at {
  my ($p, $pos) = @_;
  my $d = defined $pos ? $pos->{dir} : undef;
  return $d if defined $d && absolute($d);
  my $c = cwd_of($p);
  return undef unless defined $c && length $c;
  return defined $d ? "$c/$d" : $c;
}
# Whether a launch at a position runs under THIS state root (gh-ocannl-1913):
# the OCANNL_TOOL_TEST_RUNS its `env` prefix assigns, else here, fail-open to
# the loud over-read: a wait on it times out, then `unpublished:`. Process
# environments are never read: /proc/PID/environ is the environment a process
# was EXECUTED with, and a wrapper that exports a root before it runs its
# command shows the old one there, so a reading would exclude a launch that
# is ours (the under-read every rule here is against). The default root
# (`-u`, `-i`) is .ocannl-test-runs under the HOME of the LAUNCH: the one its
# prefix gives it, else unknown, and a launch under an unknown root is here
# (so is one whose prefix unsets HOME: it dies unpublished). A root is read
# as the script reads it: literally (no `~` expansion: `~/runs` is a
# directory `~` of the worktree), a relative one from the worktree root.
# Two roots are one when they are under either reading the launch shell may
# give a path (query_physical_path: `mkdir -p ROOT`, `cd ROOT && pwd -P`): the
# LOGICAL one, `.` and `..` collapsed on the text first as a logical cd does
# (`link/../runs` is `runs` beside the link), and the PHYSICAL one, each
# component resolved as met (`runs` beside the link TARGET: what mkdir -p
# makes, and where the cd of bash falls back when the logical path is absent).
# Which the shell takes depends on what exists at launch, so a match under
# either keeps the launch (the under-read is the error, never the over-read).
sub logical {
  my @out;
  for my $c (split m{/+}, $_[0]) { next if $c eq "" || $c eq "."; if ($c eq "..") { pop @out if @out && $out[-1] ne ".." } else { push @out, $c } }
  return ($_[0] =~ m{\A/} ? "/" : "") . join("/", @out);
}
sub physical { # symlinks resolved as far as the path exists, the rest appended
  my $cur = $_[0] =~ m{\A/} ? "" : ".";
  for my $c (split m{/+}, $_[0]) {
    next if $c eq "" || $c eq ".";
    my $next = "$cur/$c";
    if ($c eq ".." && -d $cur) { $next = Cwd::abs_path("$cur/..") // $next }
    $cur = -e $next ? (Cwd::abs_path($next) // $next) : $next;
  }
  return length $cur ? $cur : "/";
}
sub norm { (my $p = $_[0]) =~ s{(?<=.)/+\z}{}; return $p }
sub same_root {
  my ($a, $b) = @_;
  my %of_b = map { norm($_) => 1 } logical($b), physical($b), physical(logical($b));
  return scalar grep { $of_b{norm($_)} } logical($a), physical($a), physical(logical($a));
}
my $state_provenance;
sub runs_here {
  my ($pos) = @_;
  my ($v, $h) = defined $pos ? ($pos->{runs}, $pos->{home}) : (undef, undef);
  $state_provenance = "unknown state root (" .
    ($pos && $pos->{runs_text} ? "shell text in OCANNL_TOOL_TEST_RUNS" : "not named in exec argv") . ")";
  return 1 unless defined $v;
  my $here = defined $runs && length $runs ? $runs
    : defined $ENV{HOME} && length $ENV{HOME} ? "$ENV{HOME}/.ocannl-test-runs" : undef;
  $state_provenance = "unknown state root (reader root unavailable)";
  return 1 unless defined $here;
  # A root holding whitespace: a table without /proc splits it, so the
  # spelling of this root cannot be recognized -- no launch is excluded by it.
  $state_provenance = "unknown state root (reader root has whitespace in ps table)";
  return 1 if $here =~ /\s/ && !%argv;
  my $how = "env assignment";
  if (!length $v) {
    $state_provenance = "unknown state root (default HOME " .
      ($pos && $pos->{home_text} ? "holds shell text" : defined $h ? "cleared in exec argv" : "not named in exec argv") . ")";
    return 1 unless defined $h && length $h;
    $how = "default under argv HOME";
    $v = "$h/.ocannl-test-runs";
  }
  # The script reads a relative root after its own cd to the worktree root.
  $v = "$root/$v" unless absolute($v);
  $state_provenance = "state root: $v ($how)";
  return same_root($v, $here);
}
# Processes of this uid by argv: an orphan of parent 1 carrying the argv of a
# process that is not one is a fork of that process (the guardian of a slot
# wrapper); orphans that all carry one argv in one directory are one launch,
# credited when any
# is, or when a published run credited that argv and the orphan started no
# later than the verdict of that run (a guardian outliving its wrapper by a moment
# carries the argv its wrapper was credited for, and started before the
# batch; a later launch with the same argv started after it).
my (%byargs, %spoken);
push @{$byargs{$args{$_}}}, $_ for grep { !defined $uid{$_} || $uid{$_} eq $uid } keys %args;
sub orphan { my $p = shift; return !defined $pp{$p} || $pp{$p} <= 1 }
# A start time in epoch seconds from the token: stat starttime ticks after the
# boot time (whole seconds, so up to a second early), or lstart (rendered
# under TZ=UTC); undef when unknown.
my $btime;
sub started {
  my $t = $tok{$_[0]};
  return undef unless defined $t && length $t;
  if ($proc) {
    unless (defined $btime) { my $st = slurp("/proc/stat"); $btime = (defined $st && $st =~ /^btime\s+([0-9]+)/m) ? $1 : -1 }
    my $hz = POSIX::sysconf(POSIX::_SC_CLK_TCK()) || 100;
    return $btime >= 0 && $t =~ /\A[0-9]+\z/ ? $btime + int($t / $hz) : undef;
  }
  my %mon = (Jan => 0, Feb => 1, Mar => 2, Apr => 3, May => 4, Jun => 5, Jul => 6, Aug => 7, Sep => 8, Oct => 9, Nov => 10, Dec => 11);
  my (undef, $m, $d, $hms, $y) = split " ", $t;
  return undef unless defined $y && exists $mon{$m} && $hms =~ /\A([0-9]+):([0-9]+):([0-9]+)\z/;
  return eval { Time::Local::timegm($3, $2, $1, $d, $mon{$m}, $y) };
}
sub credited { my $p = shift; return $known{"$p $tok{$p} " . Digest::MD5::md5_hex($args{$p})} }
for my $p (sort { $a <=> $b } keys %args) {
  next if $anc{$p} || (defined $uid{$p} && $uid{$p} ne $uid);
  next if defined $pp{$p} && exists $args{$pp{$p}} && $args{$pp{$p}} eq $args{$p};
  # The words: exact from /proc; from ps, the flattened line split again, a
  # word that held whitespace split with it (the spaced-path join below).
  my @w = $argv{$p} ? @{$argv{$p}} : split " ", $args{$p};
  next unless @w && base($w[0]) =~ $prog;
  my ($at, $ww) = positions(@w);
  @w = @$ww; # an attached `-S` string split off its option
  my ($hit, $hit_at, $worktree_provenance) = (0, undef, undef);
  for my $i (0 .. $#w - 1) {
    last if base($w[$i]) eq "ssh" || ($w[$i] eq "execution" && $w[$i + 1] eq "leg");
    next unless base($w[$i]) eq "test-run.sh" && $verb{$w[$i + 1]};
    next if $w[$i + 1] eq "prepush" && grep { /\A--list(?:=|\z)/ } @w[$i + 2 .. $#w];
    # A relative script word behind a `-C` whose operand is unread text: the
    # directory is unknown, so the launch may be of this worktree -- here.
    if ($at->{$i} && $at->{$i}{dir_unknown} && $w[$i] !~ m{\A[/~]}) { $hit = 1; $hit_at = $at->{$i}; $worktree_provenance = "unknown directory (shell text in env -C)"; next }
    my $found;
    for my $j (reverse(($i > 8 ? $i - 8 : 0) .. $i)) {
      my $path = join(" ", @w[$j .. $i]);
      $path =~ s{\A~(?=/)}{$ENV{HOME}};
      if ($path !~ m{\A/}) {
        # Relative to where the command runs: an `env -C` before the word
        # moved it (gh-ocannl-1913), else the directory of the process.
        my $c = dir_at($p, $at->{$j});
        next unless defined $c;
        $path = "$c/$path";
      }
      next unless -f $path;
      (my $dir = $path) =~ s{/[^/]*\z}{};
      my $r = Cwd::abs_path("$dir/..");
      $found = 1;
      if ($at->{$j} && defined $r && $r eq $root) { $hit = 1; $hit_at = $at->{$j};
        my $how = $w[$j] =~ m{\A[/~]} ? "script path" : defined $hit_at->{dir} ? "env -C" : "cwd";
        $worktree_provenance = "worktree: $r ($how)";
      }
      last;
    }
    next if $found || $w[$i] =~ m{\A[/~]} || !$at->{$i};
    my $c = dir_at($p, $at->{$i});
    if (defined $c && (Cwd::abs_path($c) // "") eq $root) { $hit = 1; $hit_at = $at->{$i};
      $worktree_provenance = "worktree: $root (" . (defined $hit_at->{dir} ? "env -C" : "cwd") . ")";
    }
  }
  next unless $hit && !credited($p) && runs_here($hit_at);
  # Asked only of a launch, as it reads directories (lsof on a Mac).
  if (orphan($p)) {
    # One argv in another directory is another launch (a relative word names
    # another worktree there): the copies are those in this one.
    my $here = cwd_of($p);
    my @same = grep { $_ == $p || (cwd_of($_) // "") eq ($here // "") } @{$byargs{$args{$p}}};
    next if grep { !orphan($_) } @same;
    next if $spoken{($here // "") . "\0" . $args{$p}}++ || grep { credited($_) } @same;
    my $credit = $known_argv{Digest::MD5::md5_hex($args{$p})};
    my $born = started($p);
    next if defined $credit && defined $born && $born <= $credit;
  }
  # Provenance follows the PID; argv keeps its existing 240-character budget.
  # Read exec argv and cwd only, never environments or shell control flow.
  my $why = "$worktree_provenance; $state_provenance";
  $why =~ s/[\r\n\t]/ /g;
  print "$p [$why] ", substr($args{$p}, 0, 240), "\n";
}
'
# Sets pending_out to one "PID [PROVENANCE] ARGV" line per launch of this worktree in flight
# that no run of it recorded as its own chain. 1, with
# pending_out empty, when the table cannot be read -- said once on stderr, and
# then nothing is in flight: the reader degrades to the answer it gave before.
pending_warned=
pending_launches() { # [the run `last` names, published whether or not it has started]
  pending_out=$(perl -e "$proc_table_perl" pending "$PWD" "$(id -u)" "$RUNS" "${1:-}" 2>/dev/null) && return 0
  pending_out=
  [ -n "$pending_warned" ] ||
    echo "test-run: cannot read the process table here; a launch of this worktree still queued would not be seen" >&2
  pending_warned=1
  return 1
}

# What a reader of `last` asks first (gh-ocannl-1830): the launches in flight,
# then the run `last` names -- asked in THAT order, the order a launch moves in
# (in flight, then published), so none can pass between the two unseen; and
# asked again when `last` moved meanwhile: a launch that published between the
# two reads may have left the table already. Sets pending_out, and run_dir to that run
# (empty when `last` names none this reader can use: never recorded, reaped,
# not a run directory -- resolve_run says which, to a caller that needs to).
# Every sighting is noted (note_queued), whatever state that run is in: a
# launch queued behind a run still live can end unpublished too -- refused by
# the worktree lock that run holds -- and the reader that waits the run out
# must not then take its verdict for the launch's.
follow_last() {
  local before
  last_quietly
  while :; do
    before=$run_dir
    pending_launches "$run_dir" || :
    last_quietly
    [ "$run_dir" != "$before" ] || break
  done
  [ -z "$pending_out" ] || note_queued "$run_dir"
}
last_quietly() {
  run_dir=$( (resolve_run last && printf '%s' "$run_dir") 2>/dev/null) || run_dir=
}
# A launch seen in flight that then ended without publishing a run -- refused
# before it ran: the fleet slot never came, the worktree lock was held, a usage
# error -- leaves `last` where it was, and a reader asking once it is gone
# would take the run before it for the launch's own. So every reader that sees
# one marks the run `last` named at that moment (`queued-after` in its
# directory; $QUEUED before the first run), and a reader that finds nothing in
# flight while `last` still names a marked run refuses to answer for it. A
# mark is a file's existence, one per run, never a value two readers could
# overwrite: a reader that saw a launch after A and marks A late, once B has
# published, marks a run `last` no longer names, which `last` never moves back
# to. The marked run's own verdict stays readable by name.
note_queued() { # <run dir, empty for none>
  if [ -n "$1" ]; then : >"$1/queued-after"; else : >"$QUEUED"; fi 2>/dev/null || :
}
queued_unpublished() { # <run dir, empty for none>; 0 iff a launch seen after it ended unpublished
  if [ -n "$1" ]; then [ -e "$1/queued-after" ]; else [ -e "$QUEUED" ]; fi
}
queued_report() { # <run dir, empty for none>: the refusal's words
  echo "unpublished: a launch seen in flight in this worktree after ${1:-no run} ended without publishing a run"
  echo "  (refused before it ran: a fleet slot that never came, the worktree lock, a usage error -- its own output says which)"
  [ -z "$1" ] || echo "  the run before it, by name: tools/test-run.sh $sub $(printf %q "$1")"
}
status_over() { # <run dir, empty for none>; 0 iff no run of it is still in flight
  [ -z "$1" ] || [ -f "$1/exit" ] && return 0
  sup_alive "$1" && return 1
  # The milliseconds between a launcher's publication and its supervisor's
  # first record (status's `launch in progress`).
  [ ! -f "$1/pid" ] && lock_still_owned "$1" && return 1
  return 0
}
pending_report() { # the first launch in flight, for a reader's message
  printf '%s' "${pending_out%%$'\n'*}"
}

# "Is anything in this process group still RUNNING?" -- the group-scale twin of
# the zombie filter proc_alive applies per pid, and for the same reason: a
# zombie is a process-table entry, so `kill -0 -- -PGID` succeeds on a group
# whose every member has already exited, and group_verified does not rescue the
# check either -- a zombie leader still prints its recorded lstart. Reading such
# a group as alive makes `stop` announce "orphaned process group N ignored TERM"
# for a group holding nothing but corpses, which is exactly the report someone
# consults when working out why a worktree lock will not clear. Under an init
# that reaps, the corpse is transient and the bare probe merely lost a race with
# it; under one that does not -- the ordinary container case -- it is PERMANENT,
# so waiting it out was never the fix (gh-ocannl-742; the same misreading cost
# scripts/setup-ocaml-env.sh 30s on every failed ssh fetch; both callers now
# source the same `scripts/process-group.sh` ladder).
#
# States are not signal-visible, so they are read where the system publishes
# them: /proc on Linux (with the shell's own `read`, no fork per process), `ps`
# on the BSDs and macOS. Where neither answers -- a Cygwin `ps` takes no `-o`,
# and that shell is supported here -- it degrades to the signal alone, which
# over-reports; Cygwin reaps its own children, so the motivating case does not
# arise on that path.
#
# The signal probe stays as a NECESSARY condition rather than only a fallback:
# every caller follows this with a kill to the same group, and keeping it first
# makes this predicate a strict narrowing of the bare `kill -0` it replaces --
# it can turn a phantom alive into dead and never the reverse, whatever the
# state reader sees (a group of another uid, say, which `ps -A` lists and no
# kill of ours could reach).
#
# It remains a CENSUS, and a census is a SNAPSHOT: the glob (or the `ps`) is
# taken at one instant, so a child forked while it is being read is not in it,
# while a leader that exited into a zombie during that instant is. Both callers
# are therefore written so that this answer can shorten a reap or reword a
# report but never SKIP one -- the signals go out on reachability alone. A wrong
# answer then costs a less graceful shutdown, never a survivor left mutating
# _build behind a released worktree lock (Codex review round 1, P1).
# Make the launched run discoverable as `last`. The launcher calls this while
# it holds the lock and BEFORE the supervisor exists: publication and the
# run's completion are then ordered by construction -- no run can finish and
# release the lock under a pointer write still in flight, which is what the
# former three-party publication handshake existed to prevent (gh-ocannl-606).
# The price is a window of milliseconds in which `last` names a run whose
# supervisor has not yet recorded itself: `status` reports that state by
# name, and the launcher reports the launch only once the record exists.
publish_run() { # 0 published; 1 error
  # A PLAIN FILE holding the run directory's path, not a symlink: under MSYS
  # (Git Bash) with the default `winsymlinks` mode, `ln -s` does not create a
  # link at all -- it silently COPIES, so a directory target left a full copy
  # of the run directory at `last-<key>` and every `last` lookup afterwards
  # resolved to nothing. Native symlinks there need a privilege the shell may
  # not hold, so the portable pointer is the file. Rename-based, hence still
  # atomic: a reader sees the old path or the new one, never a partial write.
  #
  # Anything at the pointer path that is neither a regular file nor a
  # symlink left by an earlier version is a squatter -- notably the
  # DIRECTORY the copying `ln -s` used to leave behind. (`-f` follows, so a
  # symlink to a run directory needs the explicit `-L` arm.)
  { [ ! -e "$LAST" ] || [ -f "$LAST" ] || [ -L "$LAST" ]; } || {
    echo "test-run: $LAST exists and is not a regular file; remove it" >&2
    return 1
  }
  # Written through a temporary and put in place with rename(2), which
  # REPLACES whatever the path names -- a previous pointer, or a symlink one
  # written before this script stopped using symlinks -- in a single atomic
  # step, then re-read to prove the pointer names this run before the launch
  # reports success. Neither of the obvious spellings works here: `mv` stats
  # the destination THROUGH the link, so a symlink to a run directory makes
  # it move the pointer INSIDE that directory; and unlinking first would
  # leave `last` absent for an interval, which is the very gap the
  # old-or-new guarantee exists to rule out (a launcher killed inside it
  # would strand a recorded, possibly live, run with no `last` at all).
  # rename(2) also refuses a directory destination outright, so the squatter
  # above cannot be absorbed even if the guard is somehow raced.
  { printf '%s\n' "$run_dir" >"$LAST.tmp.$$" &&
    perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$LAST.tmp.$$" "$LAST" &&
    [ "$(cat "$LAST" 2>/dev/null)" = "$run_dir" ]; } || {
    rm -f "$LAST.tmp.$$"
    echo "test-run: cannot update $LAST" >&2
    return 1
  }
}

resolve_run() {
  local ref=${1:-last}
  case $sub in
    paths | lock-status)
      # An absolute reference never falls back to an unrelated state entry.
      if recorded_absolute_path "$ref" && [ ! -d "$ref" ]; then
        die "no such run: $ref"
      fi ;;
  esac
  if [ "$ref" = last ]; then
    # The pointer is a plain file (see publish_run). A symlink there was
    # written by a version predating that change and may still name a run
    # that is LIVE -- `stop last` has to be able to reach one, and only a
    # later publication replaces the link -- so both spellings are read.
    #
    # Deliberately NOT a `-L` test selecting the matching read: publish_run's
    # rename can replace the symlink with the pointer file between the test
    # and the read, and a reader must not fail on a path that named a valid
    # run throughout. Trying the reads themselves has no such gap, in THIS
    # order: a symlink can only ever become a file (publish_run writes
    # nothing else), so a failed `readlink` means `cat` now applies. The
    # reverse order would still race -- `cat` fails on a symlink to a
    # directory, and the rename could land before the `readlink` retry.
    case $sub in
      # Resolve the symlink itself before capture: readlink's output can lose
      # trailing LF and accidentally select another existing run directory.
      paths | lock-status)
        run_dir=
        if [ -L "$LAST" ]; then
          run_dir=$(query_physical_path "$LAST" 2>/dev/null) || run_dir=
        fi ;;
      *) run_dir=$(readlink "$LAST" 2>/dev/null) || run_dir= ;;
    esac
    if [ -z "$run_dir" ]; then
      case $sub in
        paths | lock-status) run_dir=$(read_query_record "$LAST" 2>/dev/null) || run_dir= ;;
        *) run_dir=$(cat "$LAST" 2>/dev/null) || run_dir= ;;
      esac
    fi
    [ -n "$run_dir" ] || die "no runs recorded for this worktree"
    [ -d "$run_dir" ] || die "no such run: $run_dir"
  elif [ -d "$ref" ]; then
    # Canonicalized (physically -- symlink spellings differ per referrer)
    # for the same reason as $RUNS: identity is compared as a string
    # against recorded pointers.
    case $sub in
      paths | lock-status) run_dir=$(query_physical_path "$ref") || die "cannot resolve $ref" ;;
      *) run_dir=$(cd "$ref" && pwd -P) || die "cannot resolve $ref" ;;
    esac
  elif [ -d "$RUNS/$ref" ]; then
    # The bare identifiers `list` prints resolve here.
    run_dir=$RUNS/$ref
  else
    die "no such run: $ref (neither a directory nor an entry under $RUNS)"
  fi
  # Only directories this runner created may be trusted: without this, an
  # arbitrary directory's stray `pid` file (with the missing token read as
  # the documented fallback) could get an unrelated process TERMed by stop.
  [ -f "$run_dir/cmd" ] && [ -f "$run_dir/cap" ] ||
    die "not a test-run directory (no cmd/cap metadata): $run_dir"
}

# A dune invocation dune's own command-line parser refused -- an unknown option
# or subcommand, a missing or malformed operand -- is a stable two-part shape
# on stderr: `dune: <complaint>` (continued onto indented lines when the parser
# wraps it) followed by `Usage: dune ...`, then exit 1 with nothing built or
# run. Neither an `Error:` nor a `File "..."` line ever accompanies it, so the
# fingerprint has nothing to quote and the digest used to fall through to
# `FAIL (exit 1)` plus a raw log tail -- the verdict of a red suite, read at
# the moment the reader decides between "read the failures" and "fix the
# command line" (gh-ocannl-944). The shape is required WHOLE, FIRST and ALONE:
# a `dune:` line alone could be a test's own output; dune's usage errors are
# emitted before anything else is; and a refusal that ran nothing leaves
# nothing after itself -- past `Usage:` only dune's own `Try '... --help'`
# line, blank lines and this script's `exit: N` sentinel may follow. Anything
# else after it is evidence that something DID run (a `dune exec` program
# printing a nested dune usage error and then failing, say), and the log is
# then an ordinary red run whose fingerprint the digest must show. Prints the
# complaint (the lines before `Usage:`), 0 iff FILE is such a refusal.
#
# "First" means first after the launch's own prelude, which the log carries
# before dune starts: what the launch's first phase wrote there (the readers'
# build, the batch's backends, the width, the slot) ends at the byte offset
# `_resolve` records in `prelude` just before it runs the command, and is
# skipped by position, never by pattern -- a program's own `test-run: ` line
# is output like any other. The fleet slot's `EXECUTION SLOT ` admission
# lines, written by fleet-worker.sh between that exec and dune's, are the one
# prelude read by pattern (Codex review rounds 1-2 on PR #832).
dune_refusal() { # FILE [PRELUDE BYTES]
  tail -c +$(( ${2:-0} + 1 )) "$1" 2>/dev/null | head -c 20000 | awk '
    !started && /^EXECUTION SLOT / { next }
    !started { started = 1; if ($0 !~ /^dune: /) exit 1 }
    { n++ }
    !found && /^Usage: dune/ { found = 1; next }
    !found && n > 20 { exit 1 }
    !found { print; next }
    /^Try \047.*--help/ || /^exit: [0-9]+$/ || /^$/ { next }
    { found = 0; exit 1 }
    END { exit found ? 0 : 1 }'
}

# The compact report `run`, `wait` and `status` all end with. Fingerprint in
# the sweep.sh sense: the `File "..."` and `Error ...` lines, deduplicated, so
# a new failure is distinguishable from a standing one without opening the log.
# Both of dune's location spellings, since a stanza-level diagnostic -- what a
# failing explicit-rule test produces -- says `lines N-M` and would otherwise
# fall through to the raw log tail. The line numbers are kept as printed: this
# report is read against the tree that produced it, unlike sweep.sh's, which is
# diffed across commits and so normalizes a dune location to its stanza.
# Sets `digest_rc`, the status `run` and `wait` exit with: the recorded status,
# except 2 for a refused invocation (see the header's exit-code contract).
# A run that took the fleet's slot (it has a `slot` record) and never got
# one: fleet-worker.sh refused (exit 1: no slot or GPU token before the
# deadline, a measurement holding the box, a spec it could not read) or could
# not read the anchor's registry (exit 4), and says so in a line of its own --
# while a run it admitted logs the admission before dune starts: the slot it
# holds, the enclosing slot it nests in, or the live measurement hold it runs
# under (`execution hold --request <id> -- ...` exports FLEET_MEASUREMENT_HELD,
# and the slot then admits the batch inside it; lukstafi/ludics-lite#480). A
# refusal line with no admission is the slot's verdict, not the suite's.
slot_refusal() { # <run dir>; 0 iff the slot was refused and dune never ran
  [ -f "$1/slot" ] || return 1
  grep -Eq '^EXECUTION SLOT (REFUSED|UNREACHABLE) ' "$1/log" 2>/dev/null || return 1
  ! grep -Eq '^EXECUTION SLOT [^ ]+: (slot [0-9]+ of [0-9]+.* held for|inside slot [0-9]+ of [0-9]+|inside measurement [^ ]+)' "$1/log"
}

# The fixed start of the line a GPU backend's device-init deadline writes
# before it kills its process: Utils.device_init_deadline_tag, which
# test/operations/device_init_deadline checks this spelling against.
device_init_deadline_tag='OCANNL device_init_deadline:'

scan_alert_dir= scan_alert_offset=
# Read only the newly written complete lines after the launch prelude. A
# partial write is read again next time, so a poll cannot eat its diagnostic.
prepush_scan_alert() { # run dir; at most one notice per queried run
  local dir=$1 update
  [ -s "$dir/prepush-scans" ] && [ -s "$dir/prelude" ] || return 0
  if [ "$scan_alert_dir" != "$dir" ]; then
    scan_alert_offset=$(cat "$dir/prelude") || return 0
    scan_alert_dir=$dir
  fi
  [ "$scan_alert_offset" != reported ] || return 0
  update=$(perl -e '
    my ($dir, $offset) = @ARGV;
    open my $members, "<", "$dir/prepush-scans" or exit 1;
    my %member = map { chomp; $_ => 1 } <$members>;
    open my $log, "<", "$dir/log" or exit 1;
    binmode $log;
    seek($log, $offset, 0) or exit 1;
    while (my $line = <$log>) {
      last unless $line =~ /\n\z/;
      $offset = tell $log;
      $line =~ s/\e\[[0-9;]*m//g;
      if ($line =~ /\A-> required by alias ([A-Za-z0-9_.+\/-]+)(?: in(?: [^\r\n]+)?)?\r?\n\z/ &&
          $member{$1}) {
        print "\@$1";
        exit 0;
      }
    }
    print $offset;
  ' "$dir" "$scan_alert_offset") || return 0
  case $update in
    @*) printf 'test-run: prepush: scan failed: %s (log: %s/log)\n' "$update" "$dir" >&2
        scan_alert_offset=reported ;;
    *) scan_alert_offset=$update ;;
  esac
}

# Extract a failure fingerprint and unattributed batch context from a run log.
# Closed allowlist of recognized diagnostic heads (after stripping ANSI SGR and
# trailing CR, anchored at column 0): `Error:` / `Error (warning|alert ...):`,
# `Fatal error:`, `Exception` (followed by space, `:`, or EOL), `FAIL:`,
# `FAILED:`, and `AssertionError` (followed by space, `:`, or EOL). Indented
# traceback source lines, prefix-colliding identifiers (e.g.
# `AssertionErrorHelper:`), and other Python exception classes stay out.
failure_diagnostics() {
  LC_ALL=C awk '
    BEGIN {
      sgr = sprintf("%c", 27) "\\[[0-9;]*m"
      sq = sprintf("%c", 39)
      location = "^File \"[^\"]+\", lines? [0-9]+(-[0-9]+)?"
      error_head = "^Error( \\((warning|alert) [^)]*\\))?:"
      short_target = "(alias )?[^[:space:]]+"
      short_status = " \\((exit -?[0-9]+|got signal [[:alnum:]]+|had unexpected output on [^)]+)\\)$"
      line_limit = 40
    }
    function advance_sq(s, state,   i, n, c) {
      n = length(s)
      for (i = 1; i <= n; i++) {
        c = substr(s, i, 1)
        if (state) {
          if (c == sq) state = 0
        } else if (c == "\\") {
          i++
        } else if (c == sq) {
          state = 1
        }
      }
      return state
    }
    function add(line,   owner) {
      owner = active ? block : 0
      if ((active && nf >= line_limit) || (!active && nc >= line_limit)) return
      line = substr(line, 1, 300)
      if (seen[owner, line]++) return
      if (active) fingerprint[++nf] = "    " line
      else context[++nc] = "  " line
    }
    function start_failure(site) {
      block++
      if (nf < line_limit) fingerprint[++nf] = "  " substr(site, 1, 300)
    }
    {
      gsub(sgr, "")
      sub(/\r$/, "")
      if (in_cmd_quote) {
        if (cmd_quote_lines < 64 && !/^(File "|exit: |=== |test-run: |(Entering|Leaving) directory )/) {
          cmd_quote_lines++
          in_cmd_quote = advance_sq($0, 1)
          next
        }
        in_cmd_quote = 0
      }
      located = $0 ~ (location "(, characters [0-9]+-[0-9]+)?:$")
      error = $0 ~ error_head
      diagnostic = error || /^(Fatal error:|Exception([ :]|$)|FAIL(ED)?:|AssertionError([ :]|$))/

      # Dune pads the short display program to at least twelve columns.
      # Recognized diagnostic heads (e.g. space-delimited `AssertionError ...`)
      # take precedence so they are not dropped as short-display boundaries.
      short = !diagnostic && match($0, /^ *[[:alnum:]_.+-]+ /) && RLENGTH >= 13 &&
              substr($0, RLENGTH + 1) ~ ("^" short_target "( \\[[^]]+\\])?(" short_status "|$)")
      verbose_fail = /^Command \[[0-9]+\] (exited with code -?[0-9]+|got signal [[:alnum:]]+):$/
      short_fail = short && $0 ~ short_status
      command_single = /^\(cd .+ && .+\)( (<|>|2>|&>) .+)?$/
      command_multi = !command_single && /^\(cd .+ && / && advance_sq($0, 0)
      command = command_single || command_multi
      chained = /^-> required by /
      boundary = short || command || chained ||
                 /^(Output\[[0-9]+\]:|Running\[[0-9]+\]:|exit: |=== |test-run: |(Entering|Leaving) directory )/

      # A locationless Dune error can wrap before its dependency chain.
      # Until that chain arrives, its opening line could be action output.
      if (pending != "") {
        if (chained) {
          active = 0
          add(wrapped)
          pending = ""
          next
        }
        if (wrap_lines < 8 && !located && !verbose_fail && !boundary && !diagnostic && /[^[:space:]]/) {
          wrapped = substr(wrapped " " $0, 1, 300)
          wrap_lines++
          next
        }
        add(pending)
        pending = ""
      }
      if (located) {
        if (site != "") start_failure(site)
        # A suppressed diff can have a location without any body to own.
        diff_site = $0 ~ /\.expected",|, characters 0-0:$/
        compiler = !diff_site && $0 !~ /["\/]dune(-project)?",/
        match($0, location)
        site = substr($0, 1, RLENGTH)
        active = short_command = 0
        next
      }
      if (site != "" && /^( *[0-9]+ \|( |$)| *\^+ *$|\.\.\.+$)/) next

      if (site != "") {
        if (!/^(Warning|Alert)([ :]|$)/) {
          start_failure(site)
          active = verbose_fail || short_fail || (command && !diff_site)
          short_command = short_fail
          if (!active && compiler && error) {
            active = 1
            add($0)
            active = 0
            site = ""
            next
          }
        }
        site = ""
        if (active) {
          if (command_multi) { in_cmd_quote = 1; cmd_quote_lines = 0 }
          next
        }
      }
      if (verbose_fail || short_fail) {
        start_failure($0)
        active = 1
        short_command = short_fail
        next
      }
      if (command && short_command) {
        short_command = 0
        if (command_multi) { in_cmd_quote = 1; cmd_quote_lines = 0 }
        next
      }
      short_command = 0
      if (boundary) {
        active = 0
        if (command_multi) { in_cmd_quote = 1; cmd_quote_lines = 0 }
        next
      }
      if (active && error) {
        pending = wrapped = substr($0, 1, 300)
        wrap_lines = 0
      } else if (diagnostic) add($0)
    }
    END {
      if (pending != "") add(pending)
      if (site != "") start_failure(site)
      if (nf) print "fingerprint:"
      for (i = 1; i <= nf; i++) print fingerprint[i]
      if (nc) print "batch context (outside recognized failed actions):"
      for (i = 1; i <= nc; i++) print context[i]
    }
  '
}

digest_rc=
digest() {
  local dir=$1 rc verdict fp complaint= refusal_src prelude_bytes
  rc=$(cat "$dir/exit" 2>/dev/null) || die "no verdict recorded in $dir"
  digest_rc=$rc
  # Where dune's stderr opens: the run log for `run`/`start`; for a repeat the
  # log opens with the iteration banner, and the refusal (if any) is the first
  # iteration's own stderr, which is also the only iteration a refusal leaves.
  refusal_src=$dir/log prelude_bytes=$(cat "$dir/prelude" 2>/dev/null)
  case $prelude_bytes in '' | *[!0-9]*) prelude_bytes=0 ;; esac
  [ "$(cat "$dir/mode" 2>/dev/null)" = repeat ] && refusal_src=$dir/iteration-1/stderr prelude_bytes=0
  # A direct set's first dune is its build phase.
  [ "$(cat "$dir/direct" 2>/dev/null)" = 1 ] && refusal_src=$dir/build-phase/stderr
  # 142 is the ONLY code the cap produces (the supervisor's SIGALRM exit), so
  # only it may say "timeout" -- the run's cap, or the per-test cap, whose
  # watcher sends the same SIGALRM and leaves its `test-cap` record behind
  # (test_cap_watch). 69 is only the device probe's (`_probe`). 137 is a SIGKILL -- an OOM kill or a forced
  # external kill -- and labeling it a timeout would send triage hunting a
  # hang that never happened. And 1 is the only status dune's parser exits
  # with, so only it is examined for a refusal: a refused-looking log under
  # any other code still reports that code's verdict.
  case $rc in
    0) verdict=pass ;;
    2)
      if [ -s "$dir/unmerged-refused" ]; then
        verdict="UNMERGED REFUSED (the checkout has unmerged paths; nothing ran)"
      elif [ -s "$dir/disabled-refused" ]; then
        verdict="ALIAS REFUSED (disabled alias batch; nothing ran)"
      elif [ -s "$dir/alias-refused" ]; then
        verdict="ALIAS REFUSED (dune knows no such alias; nothing ran)"
      elif [ -s "$dir/marker-refused" ]; then
        verdict="MARKER REFUSED (a backend marker env_var_deps refuses; nothing ran)"
      elif [ -s "$dir/backend-refused" ]; then
        verdict="BACKEND REFUSED (the batch does not hold the backend --expect-backend names; nothing ran)"
      else
        verdict=FAIL
      fi ;;
    1 | 4)
      if slot_refusal "$dir"; then
        verdict="SLOT REFUSED (the fleet's run-time slot was not taken; nothing ran)"
        digest_rc=75
      elif [ "$rc" = 1 ] && complaint=$(dune_refusal "$refusal_src" "$prelude_bytes"); then
        verdict="INVOCATION REFUSED (dune rejected the arguments; nothing ran)"
        digest_rc=2
      elif [ "$rc" = 1 ] && [ -s "$dir/build-failures" ]; then
        verdict="BUILD FAILED (a compile step failed: the tests needing it never ran, not judged)"
        digest_rc=65
      else
        verdict=FAIL
      fi
      ;;
    142)
      if [ -s "$dir/test-cap" ]; then
        verdict="TIMEOUT (a test outlived the per-test cap; run was killed, not judged)"
      else
        verdict="TIMEOUT (cap expired; run was killed, not judged)"
      fi ;;
    69) verdict="DEVICE UNHEALTHY (a fresh device query did not answer; nothing ran)" ;;
    137) verdict="KILLED (SIGKILL: OOM or forced kill; not judged)" ;;
    129 | 130 | 143) verdict="CANCELLED (run was killed, not judged)" ;;
    126 | 127) verdict="ERROR (toolchain/setup: nothing ran)" ;;
    *) verdict=FAIL ;;
  esac
  # A GPU backend's in-process deadline on device initialization
  # (gh-ocannl-1281, Utils.with_device_init_deadline): past it the process
  # writes one line opening with the tag below and dies by SIGALRM (142 in a
  # shell). Under dune that death is a red action, exit 1, and dune's default
  # display does not name the signal -- so the line is the evidence, read only
  # at a line's start (a test quoting a child's stderr indents it). A red run
  # carrying it is a wedged device, not a test result; any other code keeps its
  # own verdict and gets the same lines. The WHOLE log is searched, unlike the
  # 10MB tail the rest of the digest reads: the line is the only evidence, and
  # parallel actions can write far more than that after it. A fixed-string
  # grep stays cheap at any size; the line-start test is awk's, over its hits.
  local wedged=
  if [ "$rc" != 0 ]; then
    wedged=$(env LC_ALL=C grep -a -F -- "$device_init_deadline_tag" "$dir/log" 2>/dev/null |
             awk -v tag="$device_init_deadline_tag" 'index($0, tag) == 1' | sort -u | head -n 3)
    [ -z "$wedged" ] || [ "$verdict" != FAIL ] ||
      verdict="WEDGED DEVICE (a GPU device initialization outlived device_init_deadline and died by SIGALRM; not judged)"
  fi
  # A `fresh` run is green only where every named test has a fresh time (see
  # fresh_timings): one with no process of its own is NOT RUN, the refusal's
  # code, and times the trace could not give are UNTIMED.
  local fresh= fresh_missing=0
  [ "$(cat "$dir/mode" 2>/dev/null)" != fresh ] || fresh=1
  if [ -n "$fresh" ] && [ "$verdict" = pass ]; then
    if [ -s "$dir/timings" ]; then
      fresh_missing=$(awk -F '\t' '$2 != "ran"' "$dir/timings" | grep -c '')
      if [ "$fresh_missing" -gt 0 ]; then
        verdict="NOT RUN (no process of this run is the action of $fresh_missing named test(s): no fresh time for them)"
        digest_rc=2
      fi
    else
      verdict="UNTIMED (dune passed, but the per-test times could not be read from its trace)"
      digest_rc=1
    fi
  fi
  echo "command: dune $(cat "$dir/cmd")"
  local scope=
  [ ! -s "$dir/prepush-scope" ] || scope="; $(cat "$dir/prepush-scope")"
  echo "verdict: $verdict$scope (exit $digest_rc)"
  echo "log:     $dir/log"
  # The source the run tested, from the launch-time record (record_checkout),
  # so a digest quoted as evidence carries its revision. Nothing is printed
  # for a run that recorded none (outside Git, or launched before the record).
  if [ -s "$dir/head" ]; then
    local src_head src_n src_unmerged
    src_head=$(sed -n 1p "$dir/head")
    if [ ! -f "$dir/dirty" ]; then
      echo "source:  $src_head (uncommitted state not recorded)"
    elif [ ! -s "$dir/dirty" ]; then
      echo "source:  $src_head (clean)"
    else
      src_n=$(grep -c '' "$dir/dirty")
      # An unmerged path is said so: this tree is no commit's (unmerged_paths).
      src_unmerged=$(unmerged_paths "$dir" | grep -c '')
      [ "$src_unmerged" != 0 ] && src_unmerged=", $src_unmerged of them unmerged" || src_unmerged=
      if [ "$src_n" = 1 ]; then
        echo "source:  $src_head + 1 uncommitted path${src_unmerged:+, unmerged}"
      else
        echo "source:  $src_head + $src_n uncommitted paths$src_unmerged"
      fi
    fi
  fi
  [ ! -s "$dir/unmerged-refused" ] || sed 's/^/unmerged refused: /' "$dir/unmerged-refused"
  if [ -s "$dir/disabled-aliases" ]; then
    printf 'disabled aliases skipped: %s\n' "$(wc -l <"$dir/disabled-aliases" | tr -d ' ')"
    sed 's/^/disabled alias skipped: /' "$dir/disabled-aliases"
  fi
  [ ! -s "$dir/alias-refused" ] || sed 's/^/alias refused: /' "$dir/alias-refused"
  [ ! -s "$dir/marker-refused" ] || sed 's/^/marker refused: /' "$dir/marker-refused"
  if [ -s "$dir/backend-refused" ]; then
    echo "backend refused: $(cat "$dir/backend-refused")"
  elif [ -s "$dir/backend-note" ]; then
    cat "$dir/backend-note"
  elif [ -s "$dir/backend-warning" ]; then
    cat "$dir/backend-warning"
  fi
  [ ! -s "$dir/sibling-goldens" ] || sed "s/^/$alias_siblings_label: /" "$dir/sibling-goldens"
  if [ -s "$dir/device-probe" ]; then
    echo "device probe:"
    sed 's/^/  /' "$dir/device-probe"
  fi
  if [ "$rc" = 142 ] && [ -s "$dir/test-cap" ]; then
    echo "hung test: $(sed -n 's/^command //p' "$dir/test-cap")"
    echo "  ran $(sed -n 's/^elapsed //p' "$dir/test-cap")s, past the $(sed -n 's/^cap //p' "$dir/test-cap")s per-test cap$(sed -n 's/^dir / (in /p' "$dir/test-cap" | sed 's/$/)/')"
    echo "  legitimately long? rerun with --test-cap 0 (no per-test cap) or a larger --test-cap"
    ! grep -qx 'kind gpu' "$dir/test-cap" ||
      echo "  on this GPU batch, read the kernel journal before rerunning (journalctl -k: gfxhub/CPC faults, ring timeouts, NVRM Xid)"
  fi
  if [ -n "$wedged" ]; then
    echo "wedged device (the device_init_deadline's own line):"
    printf '%s\n' "$wedged" | sed 's/^/  /'
    echo "  stop GPU work on this box and read the kernel journal before rerunning (journalctl -k:" \
         "gfxhub/CPC faults, ring timeouts, NVRM Xid); a legitimately slow cold start? raise" \
         "device_init_deadline (0 disables)"
  fi
  [ ! -s "$dir/test-cap-off" ] ||
    echo "per-test cap: off for this run ($(cat "$dir/test-cap-off")); only the run's cap bounded it"
  # The batch's slowest processes (see explicit_trace_file), under a verdict
  # dune's own run produced: a refused slot, invocation or device probe, or a
  # setup error, ran no batch, so a record beside one is not this verdict's.
  # `open` marks a process the run's end cut short, its seconds a lower bound.
  case $verdict in
    INVOCATION* | SLOT* | DEVICE* | ERROR* | BACKEND* | ALIAS*) ;;
    *)
      if [ -s "$dir/slowest" ]; then
        echo "slowest actions (this run's dune trace, by tools/action-durations.sh):"
        sed -n '1,7p' "$dir/slowest" | sed 's/^/  /'
      elif [ -s "$dir/slowest-skipped" ]; then
        echo "no slowest-actions record: $(head -c 300 "$dir/slowest-skipped" | head -n 1)"
      fi
      if [ -n "$fresh" ]; then
        if [ -s "$dir/timings" ]; then
          echo "per-test wall time (fresh: own build directory, --force, --cache=disabled; this run's dune trace):"
          printf '  %9s %6s %5s  %-7s  %s\n' seconds procs exit matched test
          awk -F '\t' '{ if ($2 == "ran") printf "  %9s %6s %5s  %-7s  %s\n", $3, $4, $5, $6, $1
                          else printf "  %9s %6s %5s  %-7s  %s\n", "NOT RUN", 0, "-", "-", $1 }' "$dir/timings"
        elif [ -s "$dir/timings-skipped" ]; then
          echo "no per-test times: $(head -c 300 "$dir/timings-skipped" | head -n 1)"
        fi
        if [ "$fresh_missing" -gt 0 ]; then
          echo "a test NOT RUN had no process here that is its action: not the alias's own action, not" \
               "the producer of an output in DIR named after it (NAME.<ext>, not a compile artifact)," \
               "and no unclaimed NAME.exe in DIR. Name the per-test alias" \
               "whose action runs it; this tool cannot time a test it cannot see run."
        fi
        [ ! -e "$dir/build" ] ||
          echo "the fresh build directory survived its run (remove it): $dir/build"
        [ ! -e "$dir/build.discard" ] ||
          echo "the cancelled run's fresh build directory is still being removed, or its removal was cut short" \
               "(remove it once the run's supervisor is gone): $dir/build.discard"
      fi ;;
  esac
  case $verdict in
    BUILD*)
      echo "build steps that failed (this run's dune trace: nonzero exits producing only compile artifacts):"
      sed -n '1,10p' "$dir/build-failures" | awk -F '\t' '{ printf "  %-14s %s\n", $1, $2 }'
      local bf_n
      bf_n=$(grep -c '' "$dir/build-failures")
      [ "$bf_n" -le 10 ] || echo "  ... and $((bf_n - 10)) more, in $dir/build-failures"
      if [ -s "$dir/stale-outputs" ]; then
        echo "NOT this run's output -- no process of this run wrote it; an earlier run left it in place:"
        sed 's/^/  /' "$dir/stale-outputs"
      fi
      echo "a test output under _build that this run did not write is an earlier run's, not a" \
           "result of this source; fix the build and run again" ;;
  esac
  case $verdict in
    ALIAS*)
      # The refusal lines above say what dune does not know; no rule ran.
      echo "fix the alias and run again -- \`dune show aliases DIR\` lists a directory's;" \
           "nothing was built or judged"
      return 0 ;;
  esac
  local refused_invocation=
  case $verdict in INVOCATION*) refused_invocation=1 ;; esac
  if [ -n "$refused_invocation" ]; then
    # dune's own words name the fix; nothing below (promotion diffs, the
    # fingerprint, a log tail) could apply to a run in which no rule ran.
    echo "dune said:"
    printf '%s\n' "$complaint" | sed 's/^/  /'
    echo "fix the command line and run again -- no test was built or judged" \
         "(dune's own status was $rc; this script exits 2, its usage code)"
    return 0
  fi
  # Digest sits on `wait`'s deadline path, so it examines at most the last
  # 10MB of the log rather than scaling with an arbitrarily noisy run.
  scan_log() { tail -c 10000000 "$dir/log" 2>/dev/null; }
  # Promotion is dune's own answer where the run recorded it (`promotions`,
  # see record_promotions), read only under a verdict dune gave: a refused
  # slot ran nothing, and the list it found is an older build's. The log is
  # read only for runs that recorded none.
  local promo_n=
  case $verdict in
    pass | FAIL | BUILD*) [ ! -f "$dir/promotions" ] || promo_n=$(grep -c '' "$dir/promotions") ;;
  esac
  # Without it, promotion is offered only on a diff dune actually printed: a
  # `--- ` header line directly followed by a `+++ ` one (git diff and diff
  # -u; patdiff's `------ `/`++++++ ` too; color escapes stripped first). Merely NAMING a
  # `.expected` or `.corrected` file is not one -- dune quotes the failing
  # stanza, `(diff? x.ml x.ml.corrected)` included, for a rule whose action
  # failed before any diff ran, and sending that reader to `dune promote`
  # hides the real failure (gh-ocannl-1055). Two runs cannot be told "no diff"
  # from their log: one that chose its own diff presentation (`--diff-command`,
  # or DUNE_DIFF_COMMAND at launch; `-` prints nothing, and an inline-expect
  # rule's remaining location names only its `.ml`), whose failure may be a
  # pending promotion whatever the log says; and one whose log outgrew the
  # scanned tail, which may hold a hunk above it.
  local log_bytes
  log_bytes=$(wc -c <"$dir/log" 2>/dev/null | tr -d ' ')
  if [ -n "$fresh" ]; then
    # A fresh run built in a directory that is gone: nothing of it is
    # promotable from the worktree, whatever its log shows.
    [ "$verdict" != FAIL ] ||
      echo "a fresh run's corrections are not promotable (its build directory is removed);" \
           "rerun the failing alias with \`tools/test-run.sh run\` to promote it"
  elif [ -n "$promo_n" ] && [ "$promo_n" -gt 0 ]; then
    echo "promotion diffs present -- dune's promotion list at the run's end names $promo_n" \
         "file(s); inspect the log, accept with \`dune promote\` (tools/promote.sh on Windows):"
    sed -n '1,20p' "$dir/promotions" | sed 's/^/  /'
    [ "$promo_n" -le 20 ] || echo "  ... and $((promo_n - 20)) more, in $dir/promotions"
    # Use the recorded worktree, even when digesting from another checkout.
    golden_family_report "$(cat "$dir/wt" 2>/dev/null)" pending <"$dir/promotions"
    if [ -d "$dir/promotion-files" ]; then
      printf '  saved corrected outputs: tools/promote.sh --from-run %q\n' "$dir"
    else
      echo "  (corrected outputs were not saved; promote before another build replaces dune's list)"
    fi
  elif [ -n "$promo_n" ]; then
    [ "$verdict" != FAIL ] ||
      echo "action failed -- dune's promotion list at the run's end is empty, nothing to" \
           "promote; read the failure below"
  elif scan_log | awk 'BEGIN { esc = sprintf("%c", 27) }
                     { gsub(esc "\\[[0-9;]*m", "") }
                     prev ~ /^---+ / && /^\+\+\++ / { found = 1; exit }
                     { prev = $0 }
                     END { exit found ? 0 : 1 }'; then
    echo "promotion diffs present -- inspect the log, accept with \`dune promote\`" \
         "(tools/promote.sh on Windows)"
  elif [ "$verdict" = FAIL ] && [ -s "$dir/diff-command" ]; then
    echo "promotion diffs possible -- the run chose its own diff command, whose" \
         "output this digest cannot read; inspect the log before \`dune promote\`"
  elif [ "$verdict" = FAIL ] && [ "${log_bytes:-0}" -gt 10000000 ]; then
    echo "action failed; no diff in the log's last 10MB, but the log is longer --" \
         "search it whole before concluding there is nothing to promote"
  elif [ "$verdict" = FAIL ] && [ "$(cat "$dir/mode" 2>/dev/null)" != repeat ]; then
    # Not for a repeat set: its red can be drift between iterations that each
    # passed, which no failed action explains.
    echo "action failed (no diff) -- nothing to promote; read the failure below"
  fi
  if [ "$rc" != 0 ]; then
    fp=$(scan_log | failure_diagnostics)
    if [ -n "$fp" ]; then
      printf '%s\n' "$fp"
    else
      echo "no Error/File lines matched; log tail:"
      # Byte-capped BEFORE the line cap: a giant newline-free record would
      # otherwise ride through `tail -n` whole.
      tail -c 4000 "$dir/log" | tail -n 25 | sed 's/^/  /'
    fi
  fi
}

finish_run() { # rc -> append sentinel, record verdict
  printf 'exit: %s\n' "$1" >>"$run_dir/log"
  # Written aside and renamed: the verdict file's EXISTENCE is the completion
  # signal `status`/`wait` key on, so it must never be observable empty. The
  # write is retried with backoff -- a filesystem that filled up during the
  # run may clear, and giving up silently would downgrade a real verdict
  # into a generic "died without recording a verdict".
  local n=0 now elapsed
  until now=$(date +%s) &&
        elapsed=$((now >= run_started ? now - run_started : 0)) &&
        printf '%s\n' "$1" >"$run_dir/exit.tmp" &&
        printf '%s\n' "$elapsed" >"$run_dir/elapsed.tmp" &&
        mv -f "$run_dir/elapsed.tmp" "$run_dir/elapsed" &&
        mv -f "$run_dir/exit.tmp" "$run_dir/exit"; do
    n=$(( n + 1 ))
    if [ "$n" -ge 3 ]; then
      printf 'test-run: FAILED to record verdict %s (filesystem?)\n' "$1" \
        >>"$run_dir/log" 2>/dev/null
      return 1
    fi
    sleep 2
  done
}

# Queries isolate their group before acquiring fd 9. The keeper remains in
# that group after its leader exits, preventing numeric group reuse; its token
# authenticates that reservation. It does not hold the lock or query streams.
hold_query_lock() {
  if [ "${OCANNL_TOOL_QUERY_GROUP:-}" != "$$" ]; then
    exec perl -MPOSIX -e '
      # Mask across fork and handler installation: cancellation must never
      # land before the parent owns its child pid or before setsid completes.
      my $blocked = POSIX::SigSet->new(SIGINT, SIGTERM, SIGHUP);
      my $old = POSIX::SigSet->new();
      sigprocmask(SIG_BLOCK, $blocked, $old) or die $!;
      my ($p, $cancel, $deadline);
      for my $sig (qw(INT TERM HUP)) {
        $SIG{$sig} = sub {
          $cancel ||= $sig;
          kill($sig, -$p) or kill($sig, $p) if $p;
        };
      }
      $p = fork(); die $! unless defined $p;
      if (!$p) {
        $SIG{$_} = "DEFAULT" for qw(INT TERM HUP);
        setsid() >= 0 or die "cannot isolate query: $!";
        $ENV{OCANNL_TOOL_QUERY_GROUP} = $$;
        chdir shift @ARGV or die $!;
        sigprocmask(SIG_SETMASK, $old) or die $!;
        exec @ARGV; die $!;
      }
      sigprocmask(SIG_SETMASK, $old) or die $!;
      while (waitpid($p, WNOHANG) != $p) {
        if ($cancel) {
          $deadline //= time() + 2;
          if (time() >= $deadline) { kill("KILL", -$p); kill("KILL", $p) }
        }
        select undef, undef, undef, .05;
      }
      exit($? & 127 ? 128 + ($? & 127) : $? >> 8);
    ' "$caller_pwd" "$BASH" "$PWD/tools/test-run.sh" "$sub" "$@"
  fi
  query_state_for ""
  if [ -e "$PWD/.test-run.lock" ]; then
    exec 5>>"$PWD/.test-run.lock" || die "cannot open the previous version's lock file"
    perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 3)' <&5 ||
      die "a run of the previous version is active in this worktree; $sub asks dune too, so wait for it"
  fi
  mkdir -p "$RUNS" || die "cannot create $RUNS"
  exec 9>>"$LOCK" || die "cannot open lock file $LOCK"
  perl -e "$lock_census_perl"'
    exit 3 unless acquire_query_lock(\*STDIN, $ARGV[0]);
    my $tmp = "$ARGV[0].tmp.$$";
    open(my $fh, ">", $tmp) or exit 2;
    print $fh "query\t$ARGV[1]\t$ARGV[2]\n" or exit 2;
    close $fh or exit 2;
    rename($tmp, $ARGV[0]) or do { unlink $tmp; exit 2 };
  ' "$OWNER" "$sub" "$$" <&9
  case $? in
    0) ;;
    2) die "cannot record the query lock owner pointer at $OWNER" ;;
    *) die "a run or query holds this worktree's lock; $sub asks dune too, so wait for it (exited query: tools/test-run.sh recover-query)" ;;
  esac
  # Publish the complete proof before running any query helper. The temporary
  # diagnostic-only pointer above grants no authority if this setup fails.
  perl -e "$lock_census_perl"'
    use Fcntl ":flock";
    my ($owner, $verb, $query, $lock) = @ARGV;
    my $qt = census_token($query); length $qt or die "query identity missing";
    # Keep the group reservation through a cooperative group cancellation;
    # the query wrapper escalates only if its child fails to exit.
    $SIG{$_} = "IGNORE" for qw(INT TERM HUP);
    my $keeper = fork(); die $! unless defined $keeper;
    if (!$keeper) {
      POSIX::close($_) for 3 .. 255;
      open STDIN, "<", "/dev/null";
      open STDOUT, ">", "/dev/null";
      open STDERR, ">", "/dev/null";
      while (1) {
        unless (census_same($query, $qt) && !census_zombie($query)) {
          # Do not follow a later owner if its launch wins the unlock window.
          open my $o, "<", $owner or exit 0;
          my $r = <$o> // ""; close $o;
          exit 0 unless index($r, "query\t$verb\t$query\t$qt\t") == 0;
          open my $f, ">>", $lock or exit 1;
          if (flock($f, LOCK_EX | LOCK_NB)) {
            flock($f, LOCK_UN) or exit 1;
            exit 0;
          }
        }
        select undef, undef, undef, .2;
      }
    }
    my $kt = census_token($keeper); length $kt or die "keeper identity missing";
    my $tmp = "$owner.tmp.$$";
    open my $f, ">", $tmp or die $!;
    print $f join("\t", "query", $verb, $query, $qt, $keeper, $kt), "\n" or die $!;
    close $f or die $!;
    rename $tmp, $owner or die $!;
  ' "$OWNER" "$sub" "$$" "$LOCK" || die "cannot record query recovery identity"
}

pp_scope=
sub=${1:-}
[ -n "$sub" ] || die "usage: tools/test-run.sh run|start|plan|repeat|fresh|bisect|status|wait|stop|recover-query|list|idle|paths|lock-status|affected|aliases|prepush ... (see header)"
shift

# `prepush` (gh-ocannl-1829; see the header): the pre-push run is `affected
# --since BASE`'s default list without its slow- and train- members, run as
# `run --targets-file`. It asks `affected` in a child (which takes and releases
# the worktree lock as a query does), sorts each line it prints into a family
# by an allowlist, and then BECOMES that launch: `sub` is `run` or `start` and
# the list reaches the run's own intake as a targets file in a scratch
# directory this launcher removes as it exits (the run records the argv it
# read; no launch path sets an EXIT trap of its own), naming the harness
# commands the change reaches as it does (gh-ocannl-1929). Nothing runs when the
# verdict `affected` ends its stderr with is cross-cutting (exit 2: the pre-push
# run is then not this list), nor when it is incomplete (exit 3: a path reached
# what this build cannot place), nor without a verdict (exit 2), so no green
# verdict stands for a list that was not the pre-push one without saying
# FIRST TIER ONLY.
pp_scans=
# Set where the run's relay signals are pinned before an EXIT trap (relay_end).
relay_pinned=
if [ "$sub" = prepush ]; then
  pp_usage='prepush --since BASE|OLD..NEW [--referenced-only] [--list | [--start] [--cap N] [--test-cap N] [--expect-backend B]... [build [DUNE OPTIONS...]]]'
  pp_base= pp_print=0 pp_mode=run pp_run_opts=() pp_tier=0
  while [ $# -gt 0 ]; do
    case $1 in
      --since | --since=*) opt_value "a base revision" "$@"; pp_base=$opt_value; shift "$opt_shift" ;;
      --referenced-only | --referenced-only=*) opt_flag "$1"; pp_tier=1; shift ;;
      --list | --list=*) opt_flag "$1"; pp_print=1; shift ;;
      --start | --start=*) opt_flag "$1"; pp_mode=start; shift ;;
      --cap | --cap=* | --test-cap | --test-cap=* | --expect-backend | --expect-backend=*)
        opt_value "a value" "$@"
        pp_run_opts+=("${1%%=*}" "$opt_value")
        shift "$opt_shift" ;;
      --targets-file | --targets-file=*)
        die "prepush: the list is affected's, not a file's: write any further alias after build, tools/test-run.sh $pp_usage" ;;
      --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$1" ;;
      -*) die "prepush: unknown option $1
  usage: tools/test-run.sh $pp_usage" ;;
      *) break ;;
    esac
  done
  [ -n "$pp_base" ] || die "prepush: --since BASE is required (the base branch, e.g. the staging remote's master)
  usage: tools/test-run.sh $pp_usage"
  # What affected is asked. A base branch is its `--since BASE`: the change
  # from where HEAD left BASE. A range OLD..NEW is its own positional form:
  # the change between two revisions, whatever HEAD and the tree are, for a
  # caller whose change no branch names (tools/merge-build-check.sh: the head
  # side of a merge, asked the same way of the merged tree and of the base's).
  case $pp_base in
    *..*) pp_since=("$pp_base") pp_asked="affected $pp_base" ;;
    *) pp_since=(--since "$pp_base") pp_asked="affected --since $pp_base" ;;
  esac
  if [ "$pp_print" = 1 ] && { [ $# -gt 0 ] || [ ${#pp_run_opts[@]} -gt 0 ] || [ "$pp_mode" = start ]; }; then
    die "prepush: --list prints the list and runs nothing, so it takes no run option or dune argument
  usage: tools/test-run.sh $pp_usage"
  fi
  [ $# -eq 0 ] || [ "$1" = build ] ||
    die "prepush: the list is aliases, which only dune's build takes: tools/test-run.sh $pp_usage, not $1"
  reject_misplaced_options "$@"
  pp_dir=$(mktemp -d "${TMPDIR:-/tmp}/test-run-prepush.XXXXXX") || die "cannot create a scratch directory"
  # The closing lines (gh-ocannl-1929): the harness commands the change
  # reaches, then the one command that runs them all, named last -- after the
  # run's verdict, a refusal or --list's list -- so the tail of a pre-push log
  # carries them. Nothing is printed when the change reaches none.
  pp_harness=()
  pp_close() {
    if [ -n "$pp_scope" ]; then
      echo "test-run: prepush: FIRST TIER ONLY (--referenced-only): any batch verdict covers only this tier; the full reach belongs to a full-suite run on a CPU-only box before the merge. Also run the tests exercising the change and its slow- aliases, named in the PR body." >&2
    fi
    if [ ${#pp_harness[@]} -gt 0 ]; then
      {
        printf 'test-run: prepush: %d harness command(s) this change reaches, named here and NOT run (they are no dune aliases, so no part of prepush'\''s list):\n' \
          "${#pp_harness[@]}"
        printf 'test-run: prepush: harness: %s\n' "${pp_harness[@]}"
        case $pp_base in
          *..*) printf 'test-run: prepush: run them before pushing: each line above is a command; tools/test-harnesses.sh --affected runs a base'"'"'s or named paths'"'"', not a range'"'"'s\n' ;;
          *) printf 'test-run: prepush: run them before pushing, as one command that takes its own --cpu slot: tools/test-harnesses.sh --affected --since %s\n' \
               "$pp_base" ;;
        esac
      } >&2
    fi
    rm -rf "$pp_dir"
  }
  # The signals run and repeat relay are pinned at their default before this
  # EXIT trap (gh-ocannl-2332): `trap ''` records the default as each one's
  # original disposition, and the reset leaves it untrapped. Trapped first
  # after the EXIT trap, their original would be Bash's deferring handler, and
  # every subshell of the run would take the signal late -- one TERMed in its
  # first instructions running pp_close, and removing pp_dir, inside itself.
  trap '' INT TERM HUP
  trap - INT TERM HUP
  relay_pinned=1
  trap pp_close EXIT
  pp_query() {
    pp_rc=0
    bash "$runner_root/tools/test-run.sh" affected --for-prepush "$@" "${pp_since[@]}" >"$pp_dir/affected" 2>"$pp_dir/affected.err" ||
      pp_rc=$?
    cat "$pp_dir/affected.err" >&2
    case $pp_rc in
      0 | 3) ;;
      *) die "prepush: $pp_asked exited $pp_rc (above); nothing run" ;;
    esac
    # The verdict is affected's trailer (gh-ocannl-1921; tools/affected-tests.sh
    # states it), never its prose: the one `affected: verdict=` line, which is
    # the last line of its stderr, and which agrees with its exit status. A
    # stderr without one, with two, or naming a verdict not known here is no
    # verdict to run on.
    pp_verdict=$(sed -n 's/^affected: verdict=//p' "$pp_dir/affected.err")
    [ "$(tail -n 1 "$pp_dir/affected.err")" = "affected: verdict=$pp_verdict" ] ||
      die "prepush: $pp_asked printed no verdict trailer (one 'affected: verdict=...' line, the last of its stderr, above); nothing run"
    pp_cross=0 pp_incomplete=0
    case $pp_verdict in
      ok) ;;
      cross-cutting) pp_cross=1 ;;
      incomplete) pp_incomplete=1 ;;
      cross-cutting,incomplete) pp_cross=1 pp_incomplete=1 ;;
      *) die "prepush: $pp_asked printed a verdict this runner does not know: '$pp_verdict' (ok, cross-cutting, incomplete or cross-cutting,incomplete); nothing run" ;;
    esac
    [ "$pp_rc" = $((pp_incomplete * 3)) ] ||
      die "prepush: $pp_asked exited $pp_rc with the verdict '$pp_verdict' (incomplete is exit 3, and only it); nothing run"
  }
  pp_query
  # The harness legs the change reaches (gh-ocannl-1929) are asked of
  # `affected --harnesses`, whose stdout is those commands and nothing else
  # (no dune, no worktree lock), never read out of the stderr above. They are
  # named as this command ends (pp_close), whatever it then does: a refusal
  # below names them too, since they are the caller's to run either way.
  pp_hrc=0
  bash "$runner_root/tools/test-run.sh" affected --harnesses "${pp_since[@]}" >"$pp_dir/harnesses" 2>"$pp_dir/harnesses.err" ||
    pp_hrc=$?
  if [ "$pp_hrc" != 0 ]; then
    cat "$pp_dir/harnesses.err" >&2
    die "prepush: $pp_asked --harnesses exited $pp_hrc (above), so the harness commands this change reaches are not known; nothing run"
  fi
  while IFS= read -r pp_line || [ -n "$pp_line" ]; do
    [ -z "$pp_line" ] || pp_harness+=("$pp_line")
  done <"$pp_dir/harnesses"
  pp_collect() {
    # The allowlist: one `@` operand per line, its last component a per-test
    # alias of one of the three families; any other line stops it.
    pp_keep=() pp_slow=() pp_train=() pp_all=0
    while IFS= read -r pp_line || [ -n "$pp_line" ]; do
      pp_name=${pp_line##*/} pp_name=${pp_name#@} pp_name=${pp_name#@}
      case $pp_line in
        *[[:space:]]* | '' | [!@]*) pp_name= ;;
      esac
      case $pp_name in
        runtest-?*) pp_keep+=("$pp_line") ;;
        slow-?*) pp_slow+=("$pp_line") ;;
        train-?*) pp_train+=("$pp_line") ;;
        *) die "prepush: affected printed a line that is no per-test alias of runtest, slow or train: '$pp_line'; nothing run" ;;
      esac
      pp_all=$((pp_all + 1))
    done <"$pp_dir/affected"
  }
  if [ "$pp_tier" = 1 ]; then
    [ "$pp_verdict" = cross-cutting ] ||
      die "prepush: --referenced-only requires a complete CROSS-CUTTING default list; not cross-cutting: the pre-push run is plain prepush --since $pp_base; nothing run"
    pp_scope="FIRST TIER ONLY (--referenced-only; full reach belongs to a full-suite run on a CPU-only box)"
    pp_collect
    pp_full_slow=(${pp_slow[@]+"${pp_slow[@]}"})
    pp_full_train=(${pp_train[@]+"${pp_train[@]}"})
    pp_full_all=$pp_all
    pp_query --referenced-only
  fi
  pp_collect
  if [ "$pp_tier" = 1 ]; then
    # CI runs no slow alias, including those ranked link-only in the full list.
    pp_slow=(${pp_full_slow[@]+"${pp_full_slow[@]}"})
    pp_train=(${pp_full_train[@]+"${pp_full_train[@]}"})
    pp_all=$pp_full_all
  fi
  {
    printf 'test-run: prepush: %d of the %d alias(es) %s lists; left off: %d train- (the nightly CI run'\''s: run those the change exercises) and %d slow-' \
      "${#pp_keep[@]}" "$pp_all" "$pp_asked" "${#pp_train[@]}" "${#pp_slow[@]}"
    if [ ${#pp_slow[@]} -gt 0 ]; then
      printf ' (no CI job runs @slow: run those the change exercises, named in the PR body):\n'
      printf 'test-run: prepush: slow: %s\n' "${pp_slow[@]}"
    else
      printf '\n'
    fi
    [ ${#pp_train[@]} -eq 0 ] || printf 'test-run: prepush: train: %s\n' "${pp_train[@]}"
  } >&2
  # The full-suite run both refusals send the caller to, in the form `tools/owed-run.sh record` accepts.
  # shellcheck disable=SC2016 # literal backticks: shell code quoted for the reader
  pp_owed='`env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc runtest -j 4`, then `tools/owed-run.sh record <its run directory>`'
  if [ "$pp_cross" = 1 ] && [ "$pp_tier" = 1 ]; then
    # Counts explain the refusal; only the validated verdict above decides it.
    pp_counts=$(sed -n 's/^affected: CROSS-CUTTING: \([0-9][0-9]*\) of the \([0-9][0-9]*\) per-test aliases rank first.*/\1 of \2 aliases/p' "$pp_dir/affected.err")
    die "prepush: the first tier is itself cross-cutting (${pp_counts:-counts above}); no local tier run applies: run the tests that exercise the change and the applicable full-list slow- aliases, plus a full dune runtest on a CPU-only box before the merge ($pp_owed), all named in the PR body; then dune build @check (AGENTS.md, gh-ocannl-2160); nothing run"
  fi
  [ "$pp_cross" = 0 ] ||
    die "prepush: this change is CROSS-CUTTING (above), so the pre-push run is not this list: a full-suite run on a CPU-only box before the merge ($pp_owed) owns it but its slow- aliases; run those and the tests that exercise the change, named in the PR body with that run, then dune build @check (AGENTS.md, gh-ocannl-1765); nothing run"
  if [ "$pp_print" = 1 ]; then
    [ ${#pp_keep[@]} -eq 0 ] || printf '%s\n' "${pp_keep[@]}"
    [ "$pp_incomplete" = 0 ] ||
      echo "test-run: prepush: the list is INCOMPLETE (UNMAPPED above): extend it with what those paths reach (the OFF-BUILD aliases, on a box that builds them)" >&2
    exit "$pp_rc"
  fi
  if [ "$pp_incomplete" = 1 ]; then
    echo "test-run: prepush: the list is INCOMPLETE (UNMAPPED above): a changed path reaches what this build cannot place, so this is not the pre-push list; nothing run. prepush --since $pp_base --list prints what was found, to extend (the OFF-BUILD aliases, on a box that builds them) and run as run --targets-file F" >&2
    exit 3
  fi
  if [ ${#pp_keep[@]} -eq 0 ]; then
    [ "$pp_mode" != start ] ||
      die "prepush: nothing started: no runtest- alias; no run to wait for (wait last would answer an earlier run)"
    echo "test-run: prepush: no runtest- alias to run; nothing run" >&2
    exit 0
  fi
  printf '%s\n' "${pp_keep[@]}" >"$pp_dir/list" || die "cannot write the list in $pp_dir"
  # The aggregate owns membership. Resolve its relative alias deps in the
  # same directory as Dune does, then intersect with affected's kept operands
  # and exact alias words before Dune's own `--`.
  if [ -r test/operations/dune ] && ! explicit_build_root "$@"; then
    pp_scans=$(prepush_scan_members "${pp_keep[@]}" "$@") || pp_scans=
  fi
  sub=$pp_mode
  set -- ${pp_run_opts[@]+"${pp_run_opts[@]}"} --targets-file "$pp_dir/list" "$@"
fi

case $sub in
  recover-query)
    [ $# -eq 0 ] || die "usage: tools/test-run.sh recover-query"
    query_state_for ""
    perl -e "$lock_census_perl"'
      use Fcntl ":flock";
      my ($owner, $lock) = @ARGV;
      sub refuse { die "test-run: query recovery refused: $_[0]; inspect with lsof $lock; never delete the lock\n" }
      open my $f, "<", $owner or refuse("no query owner record");
      my $record = <$f>; close $f;
      chomp(my $line = $record // "");
      my ($kind, $verb, $q, $qt, $k, $kt, @extra) = split /\t/, $line;
      refuse("missing query identity evidence") unless
        $kind eq "query" && defined $kt && !@extra &&
        $q =~ /\A[1-9][0-9]*\z/ && $k =~ /\A[1-9][0-9]*\z/ && length $qt && length $kt;
      sub query_exited {
        my $now = census_token($q);
        return unless length $now;
        refuse("query pid token changed") unless $now eq $qt;
        refuse("query is live (or state unreadable)") unless census_zombie($q);
        refuse("query pid token changed") unless census_same($q, $qt);
      }
      query_exited();
      sub group_of {
        my $p = shift;
        my $g = qx{ps -o pgid= -p $p 2>/dev/null};
        $g =~ s/\s//g; $g;
      }
      sub owned {
        open my $o, "<", $owner or return 0;
        my $r = <$o>; close $o;
        return 0 unless defined $r && $r eq $record;
        open my $l, ">>", $lock or return 0;
        return !flock($l, LOCK_EX | LOCK_NB);
      }
      sub proof {
        # The keeper may retire after owned() observed its unlock probe.
        # A failed identity grants no signal authority; a now-free lock (or
        # changed owner) needs no recovery. Otherwise retain the refusal.
        unless (census_same($k, $kt)) {
          recovered() unless owned();
          refuse("keeper pid token changed or missing");
        }
        unless (group_of($k) eq $q) {
          recovered() unless owned();
          refuse("keeper left query group");
        }
        query_exited();
      }
      my $sent = 0;
      sub recovered {
        print $sent ? "reaped exited query holders; worktree lock released\n"
                    : "query lock is free or owner changed; nothing to reap\n";
        exit 0;
      }
      for my $signal (qw(TERM KILL)) {
        recovered() unless owned();
        proof();
        # lsof sees openers too: the authenticated keeper may briefly open
        # the inode to probe freedom, but closed inherited fd 9 before setup.
        # Never signal the group reservation itself through that probe.
        my %holders;
        my $settle = Time::HiRes::time() + 2;
        while (1) {
          recovered() unless owned();
          proof();
          %holders = lock_census($lock, 10, $k);
          last if keys %holders;
          recovered() unless owned();
          refuse("no authenticated holders in census") if Time::HiRes::time() >= $settle;
          # A keeper-only unlock probe is transient, never signal authority.
          select undef, undef, undef, .02;
        }
        # Validate the WHOLE census before the first signal, then again per pid.
        for my $p (keys %holders) {
          refuse("holder pid token changed") unless census_same($p, $holders{$p});
          refuse("holder $p is outside recorded query group (possibly setsid)") unless group_of($p) eq $q;
        }
        for my $p (keys %holders) {
          proof();
          refuse("owner changed") unless owned();
          refuse("holder pid token changed") unless census_same($p, $holders{$p});
          refuse("holder left recorded query group") unless group_of($p) eq $q;
          $sent += kill $signal, $p;
        }
        select undef, undef, undef, 1;
      }
      refuse("holders STILL hold lock") if owned();
      recovered();
    ' "$OWNER" "$LOCK" || exit 2
    exit 0
    ;;
  affected)
    # `--harnesses` (gh-ocannl-1900) and `--harness-census` (gh-ocannl-2342)
    # read the shell harnesses' own text and ask dune nothing, so they neither
    # contend for `_build` nor need a dune: no query lock, no dune selected.
    # Ask `affected-tests.sh`'s own first-pass parser whether this invocation
    # needs dune (exit 0 = needs dune, exit 3 = no dune needed, exit 2 = usage
    # error already printed) instead of keeping a second parser here; hand
    # `$caller_pwd` via `OCANNL_TOOL_CALLER_PWD` so relative paths resolve
    # against the caller. Skip re-probing on `hold_query_lock`'s re-exec.
    aff_rc=0
    if [ "${OCANNL_TOOL_QUERY_GROUP:-}" != "$$" ]; then
      OCANNL_TOOL_CALLER_PWD="$caller_pwd" OCANNL_TOOL_AFFECTED_NEEDS_DUNE=1 bash tools/affected-tests.sh "$@" || aff_rc=$?
    fi
    case $aff_rc in
      0)
        hold_query_lock "$@"
        select_dune ;;
      3) ;;
      *) exit "$aff_rc" ;;
    esac
    exec env -u OCANNL_TOOL_AFFECTED_NEEDS_DUNE OCANNL_TOOL_CALLER_PWD="$caller_pwd" bash tools/affected-tests.sh "$@"
    ;;
  aliases)
    # A test's aliases by family (gh-ocannl-1740): see the header. Paths are
    # placed before anything is asked, so a usage error costs no dune.
    [ $# -gt 0 ] || die "usage: tools/test-run.sh aliases PATH... (a test's source or golden, a directory, a dune file)"
    al_dirs=() al_names=() al_paths=()
    for al_p do
      case $al_p in '' | *$'\n'* | *$'\t'* | *$'\r'*) die "aliases: not a usable path: $al_p" ;; esac
      case $al_p in /* | [A-Za-z]:[/\\]*) al_abs=$al_p ;; *) al_abs=$caller_pwd/$al_p ;; esac
      if [ -d "$al_abs" ]; then
        al_dir=$al_abs al_name='*'
      else
        al_dir=$(dirname -- "$al_abs") al_base=$(basename -- "$al_abs")
        case $al_base in
          dune | dune-file) al_name='*' ;;
          *) al_name=${al_base%%.*} ;;
        esac
        [ -n "$al_name" ] || die "aliases: $al_p: names no test (its name starts with a dot)"
      fi
      al_dir=$(cd -P -- "$al_dir" 2>/dev/null && pwd -P) || die "aliases: $al_p: no directory $(dirname -- "$al_abs")"
      case $al_dir/ in
        "$PWD"/*) al_dir=${al_dir#"$PWD"} al_dir=${al_dir#/} ;;
        *) die "aliases: $al_p is outside this worktree ($PWD)" ;;
      esac
      [ -n "$al_dir" ] || al_dir=.
      al_paths+=("$al_p") al_dirs+=("$al_dir") al_names+=("$al_name")
    done
    hold_query_lock "$@"
    select_dune
    run_dir=$(mktemp -d "${TMPDIR:-/tmp}/test-run-aliases.XXXXXX") || die "cannot create a scratch directory"
    trap 'rm -rf "$run_dir"' EXIT
    # promotion_bounded's bound: each listing query gets at most 30 s.
    cap=0
    al_uniq=()
    for al_dir in "${al_dirs[@]}"; do
      alias_member "$al_dir" ${al_uniq[@]+"${al_uniq[@]}"} || al_uniq+=("$al_dir")
    done
    alias_listing "$run_dir/listing" "${al_uniq[@]}" ||
      die "aliases: dune's listing of ${al_uniq[*]} did not read as dune's answer; nothing to report"
    : >"$run_dir/found"
    al_rc=0 i=0
    while [ "$i" -lt "${#al_paths[@]}" ]; do
      al_dir=${al_dirs[$i]} al_name=${al_names[$i]}
      if alias_listed - "$al_dir" "" "$run_dir/listing"; then
        echo "aliases: ${al_paths[$i]}: dune knows no directory $al_dir" >&2
        al_rc=1
      elif ! awk -F '\t' -v d="$al_dir" -v name="$al_name" '
             # A test T is the name itself, with its variants T-VARIANT; failing
             # that, the longest `-` prefix of the name that is a test, the
             # owner of a qualified golden (NAME-BACKEND-0-0.log.expected).
             function emit(i) { print fam[i] "\t" (d == "." ? "@@" al[i] : "@" d "/" al[i]); f = 1 }
             $1 == "=" && $2 == d && match($3, /^(runtest|slow|train)-/) {
               n++; al[n] = $3; fam[n] = substr($3, 1, RLENGTH - 1); test[n] = substr($3, RLENGTH + 1)
             }
             END {
               for (i = 1; i <= n; i++)
                 if (name == "*" || test[i] == name || index(test[i], name "-") == 1) emit(i)
               p = name
               while (!f && name != "*" && match(p, /-[^-]*$/)) {
                 p = substr(p, 1, RSTART - 1)
                 for (i = 1; i <= n; i++) if (test[i] == p) emit(i)
               }
               exit !f
             }' "$run_dir/listing" >>"$run_dir/found"; then
        if [ "$al_name" = '*' ]; then
          echo "aliases: ${al_paths[$i]}: $al_dir defines no per-test alias" >&2
        else
          echo "aliases: ${al_paths[$i]}: $al_dir defines no per-test alias of a test $al_name (a helper module rather than a test? tools/test-run.sh affected --files ${al_paths[$i]} lists what it reaches)" >&2
        fi
        al_rc=1
      fi
      i=$((i + 1))
    done
    for al_fam in runtest slow train; do
      al_list=$(awk -F '\t' -v f="$al_fam" '$1 == f { print $2 }' "$run_dir/found" | sort -u)
      [ -n "$al_list" ] || continue
      case $al_fam in
        runtest) echo "# runtest: run by dune runtest" ;;
        slow) echo "# slow: outside dune runtest; dune build @slow runs them" ;;
        train) echo "# train: outside dune runtest; dune build @train runs them" ;;
      esac
      printf '%s\n' "$al_list"
    done
    exit "$al_rc"
    ;;
  paths)
    [ $# -ge 1 ] && [ $# -le 2 ] || die "usage: paths FIELD [RUN|last]"
    field=$1
    [ $# -lt 2 ] || take_run_ref "paths FIELD [RUN|last]" "$2"
    case $field in run | executed | worktree | runs | lock | owner | last) ;;
      *) die "unknown path field: $field (run, executed, worktree, runs, lock, owner, last)" ;;
    esac
    query_state_for "${2:-}"
    if [ "$field" = run ] || [ "$field" = executed ]; then
      resolve_run "${2:-last}"
      # Legacy last symlinks may spell a run through a symlinked directory.
      query_out=$(query_physical_path "$run_dir") || die "cannot resolve $run_dir"
      if [ "$field" = executed ]; then
        [ -f "$query_out/exit" ] && [ -f "$query_out/executed" ] ||
          die "no executed-action inventory for $run_dir"
        query_out=$query_out/executed
      fi
      printf '%s\n' "$query_out"
      exit 0
    fi
    query_wt=$PWD query_runs=$RUNS query_lock=$LOCK query_owner=$OWNER query_last=$LAST
    if [ $# -eq 2 ]; then
      resolve_run "$2"
      lock_paths_of "$run_dir" query || die "run has unavailable or invalid path metadata: $run_dir"
      query_wt=$run_wt query_lock=$run_lock query_owner=$run_owner
      query_runs=$run_runs
      # Legacy runs have no stored state root; the run directory identifies it.
      [ -n "$query_runs" ] || query_runs=$(query_physical_path "$run_dir/..") || die "cannot resolve legacy state root"
      query_last=$query_runs/last-$(wt_key_of "$query_wt")
    fi
    case $field in
      worktree) query_out=$query_wt ;;
      runs) query_out=$query_runs ;;
      lock) query_out=$query_lock ;;
      owner) query_out=$query_owner ;;
      last) query_out=$query_last ;;
    esac
    require_query_path "$query_out"
    printf '%s\n' "$query_out"
    ;;
  lock-status)
    [ $# -le 1 ] || die "usage: lock-status [RUN|last]"
    [ $# -eq 0 ] || take_run_ref "lock-status [RUN|last]" "$1"
    query_state_for "${1:-}"
    if [ $# -eq 1 ]; then
      resolve_run "$1"
      lock_paths_of "$run_dir" query || die "run has unavailable or invalid path metadata: $run_dir"
      probe_locks "$run_lock"
    else
      probe_locks "$LOCK" "$PWD/.test-run.lock"
    fi
    query_rc=$?
    case $query_rc in
      0) echo idle ;;
      3) echo held ;;
      *) die "cannot inspect worktree lock" ;;
    esac
    exit "$query_rc"
    ;;
  repeat)
    cap=${OCANNL_TOOL_TEST_CAP:-3600}
    cap_default=${OCANNL_TOOL_TEST_CAP:+explicit}
    # As for `run`: empty is the default, which the resolution phase decides.
    test_cap=${OCANNL_TOOL_PER_TEST_CAP:-}
    alone=0
    direct=0
    targets_files=()
    while [ $# -gt 0 ]; do
      case $1 in
        --cap | --cap=*) opt_value "a value" "$@"; cap=$opt_value; cap_default=explicit; shift "$opt_shift" ;;
        --test-cap | --test-cap=*) opt_value "a value" "$@"; test_cap=$opt_value; shift "$opt_shift" ;;
        --alone | --alone=*) opt_flag "$1"; alone=1; shift ;;
        --direct | --direct=*) opt_flag "$1"; direct=1; shift ;;
        --targets-file | --targets-file=*)
          opt_value "a file" "$@"
          targets_files+=("$opt_value")
          shift "$opt_shift" ;;
        --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$1" ;;
        --) shift; break ;;
        # Before the count, an option repeat does not take: read as the count,
        # it was refused as one that is not an integer, naming neither.
        -*) die "repeat: unknown option $1
  usage: tools/test-run.sh repeat [--cap N] [--test-cap N] [--alone] [--direct] [--targets-file FILE]... N [DUNE ARGS...]" ;;
        *) break ;;
      esac
    done
    normalize_cap
    [ -z "$test_cap" ] || normalize_cap test_cap --test-cap
    [ $# -gt 0 ] || die "repeat requires a count of at least 2"
    repeats=$1
    shift
    case $repeats in '' | *[!0-9]*) die "repeat count must be an integer of at least 2" ;; esac
    [ ${#repeats} -le 6 ] || die "repeat count too large (max 6 digits)"
    repeats=$(( 10#$repeats ))
    [ "$repeats" -ge 2 ] || die "repeat count must be at least 2"
    reject_misplaced_options "$@"
    [ "$direct" = 1 ] || refuse_leading_alias "repeat [OPTIONS...] N" "$@"
    # The listed targets join the argv after the count, as `run` splices them
    # (gh-ocannl-1797): `--direct` then validates them as `fresh`'s operands,
    # and a plain repeat holds them to dune's build, the only verb taking aliases.
    if [ ${#targets_files[@]} -gt 0 ]; then
      read_targets_files "${targets_files[@]}"
      if [ "$direct" = 0 ]; then
        [ $# -gt 0 ] || set -- build
        [ "$1" = build ] ||
          die "--targets-file lists aliases, which only dune's build takes: tools/test-run.sh repeat --targets-file FILE N [build [DUNE OPTIONS...]], not $1"
      fi
      targets_splice "$@"
      set -- "${targets_spliced[@]}"
    fi
    if [ "$direct" = 1 ]; then
      # The operands `fresh` takes (fresh_argv): the replay plans per-test aliases only.
      fresh_argv "$@"
      set -- build "${fresh_aliases[@]}"
      [ -z "$fresh_jobs" ] || set -- "$@" -j "$fresh_jobs"
      command -v python3 >/dev/null 2>&1 ||
        die "repeat --direct needs python3 (the trace reader and tools/replay-rules.sh)"
    fi
    [ $# -gt 0 ] || set -- runtest
    select_run_cap "$@"
    select_dune
    new_run "$@"
    take_lock
    # The coordinator is the run's OWNER: its identity is what status reads
    # as running and what stop TERMs -- the set-wide cancellation bit lives
    # here, not in any one iteration's supervisor, which the coordinator
    # records under the iteration instead.
    { printf '%s\n' repeat >"$run_dir/mode" &&
      printf '%s\n' "$repeats" >"$run_dir/repeats" &&
      printf '%s\n' "$alone" >"$run_dir/alone" &&
      printf '%s\n' "$direct" >"$run_dir/direct" &&
      { [ "$direct" = 0 ] || printf '%s\n' "${fresh_aliases[@]}" >"$run_dir/direct-aliases"; } &&
      ps_token "$$" >"$run_dir/ptoken" &&
      printf '%s\n' "$$" >"$run_dir/pid"; } ||
      die "cannot record repeat metadata in $run_dir"
    repeat_sup=
    repeat_cancelled=
    completed=0
    first_nonzero=0
    repeat_refused=
    repeat_signal() {
      repeat_cancelled=$1
      [ -n "$repeat_sup" ] && kill "-$1" "$repeat_sup" 2>/dev/null
    }
    trap 'repeat_signal INT' INT
    trap 'repeat_signal TERM' TERM
    trap 'repeat_signal TERM' HUP
    # Once published, every coordinator exit must publish a verdict too. This
    # is also the group-cancellation backstop: a foreground finalizer child
    # (diff/cmp/remove_tree) shares the terminal's process group and can die
    # from the same signal even though the coordinator traps it. If that makes
    # a checked finalizer command call die, EXIT still records cancellation.
    repeat_exit() {
      local rc=$?
      trap - EXIT
      # Verdict publication itself is the final, tiny critical section. Ignore
      # another terminal/group signal here so finish_run's children inherit
      # that disposition and the atomic exit file cannot be interrupted.
      trap '' INT TERM HUP
      if [ -n "$repeat_cancelled" ]; then
        if [ "$first_nonzero" != 0 ]; then
          rc=$first_nonzero
        else
          case $repeat_cancelled in INT) rc=130 ;; *) rc=143 ;; esac
        fi
        if [ -z "${repeat_reported_cancelled:-}" ]; then
          printf 'repeat result: CANCELLED -- completed %s of %s iterations\n' \
            "$completed" "$repeats"
          printf 'repeat result: CANCELLED -- completed %s of %s iterations\n' \
            "$completed" "$repeats" >>"$run_dir/log"
        fi
        printf 'repeat cancellation observed: %s\n' "$repeat_cancelled" >>"$run_dir/log"
      fi
      if [ ! -f "$run_dir/exit" ]; then
        finish_run "$rc" ||
          printf 'test-run: repeat exited %s but its verdict could not be recorded\n' "$rc" >&2
      fi
      exec 9>&-
      # Same contract as `run`: the RECORDED status is dune's own, the process
      # status of a refused invocation is the usage code (header).
      [ -n "$repeat_cancelled" ] || [ -z "$repeat_refused" ] || rc=2
      exit "$rc"
    }
    trap repeat_exit EXIT

    reap_repeat_group() { # iteration dir -- no verified survivor may share repeat_build
      local iter_dir=$1 pg n
      pg=$(cat "$iter_dir/pgid" 2>/dev/null) || return 0
      # Reachability gates cleanup. group_alive is a fallible census and may
      # miss a member that forks/exits while /proc is enumerated; it must never
      # turn a surviving group into permission to reuse repeat_build.
      kill -0 -- "-$pg" 2>/dev/null || return 0
      group_identity_matches "$iter_dir" ||
        die "iteration group $pg survived without a verifiable identity; refusing to reuse $repeat_build"
      printf 'repeat: iteration group %s survived its supervisor; reaping before reuse\n' "$pg" \
        | tee -a "$run_dir/log"
      kill -TERM -- "-$pg" 2>/dev/null
      for n in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        kill -0 -- "-$pg" 2>/dev/null || return 0
        sleep 0.1
      done
      # Revalidate immediately before the destructive escalation. A zombie
      # leader still has the original token and safely identifies its group;
      # a missing leader while the group remains reachable can also mean a
      # live descendant survived TERM, so it is not permission to reuse.
      if ! group_identity_matches "$iter_dir"; then
        # Do not ask the fallible process census to authorize reuse here. A
        # descendant can fork and exit while /proc is being enumerated, making
        # a still-live chain momentarily look zombie-only. Without the recorded
        # leader we can neither safely aim KILL nor prove the build tree inert.
        die "leaderless iteration group $pg survived TERM; refusing to reuse $repeat_build"
      fi
      kill -KILL -- "-$pg" 2>/dev/null
      for n in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 -- "-$pg" 2>/dev/null || return 0
        if ! group_identity_matches "$iter_dir"; then
          # KILL already reached the verified original group, so a live
          # leaderless member is now an unkillable survivor; only a zombie-only
          # residue is inert enough to release the shared build tree.
          group_alive "$pg" &&
            die "leaderless iteration group $pg survived KILL; refusing to reuse $repeat_build"
          return 0
        fi
        sleep 0.1
      done
      # KILL has already reached the identity-verified original group, so no
      # live member can subsequently fork. A remaining verified group whose
      # census is now zombie-only is inert residue under a non-reaping init,
      # not a reason to discard the iteration's real verdict.
      group_alive "$pg" || return 0
      die "iteration group $pg survived TERM/KILL; refusing to reuse $repeat_build"
    }

    # A repeat can be long enough to manage from another shell. Its complete
    # cancellation state and exit finalizer are armed BEFORE it becomes `last`:
    # every externally discoverable coordinator can therefore publish a
    # verdict even if stop or a group signal lands in the publication gap.
    publish_run || die "cannot publish repeat run $run_dir"

    # The two bounds `run` gives a GPU batch (gh-ocannl-1252), decided once, as `run` decides them
    # (`_resolve`'s repeat mode: the same resolution of the batch's backends, under the same cap,
    # in a phase of its own with the coordinator's cancellation), and applied to every iteration:
    # the device probe before it starts (`_probe`, recording into the iteration's directory), the
    # per-test cap's watcher beside its dune. A wedged device hangs every test after it, so a probe
    # that finds one, or a test the cap ends, ends the set (repeat_bounded below).
    resolve_dir=$run_dir/resolution
    mkdir "$resolve_dir" || die "cannot create $resolve_dir"
    # Named before the phase: reap_repeat_group's refusals name it (Codex review round 2 on PR #1172).
    repeat_build=$run_dir/build
    OCANNL_TOOL_TESTRUN_BG=0 OCANNL_TOOL_TESTRUN_RD=$resolve_dir \
      perl -e "$supervisor_perl" -- "$cap" env "OCANNL_TOOL_TESTRUN_OWN=$run_dir" \
      "${BASH:-bash}" "$runner_root/tools/test-run.sh" _resolve repeat "$cap" "$test_cap" "$DUNE" "$@" \
      </dev/null >>"$run_dir/log" 2>&1 &
    repeat_sup=$!
    [ -z "$repeat_cancelled" ] || kill "-$repeat_cancelled" "$repeat_sup" 2>/dev/null
    { printf '%s\n' "$repeat_sup" >"$resolve_dir/pid" &&
      ps_token "$repeat_sup" >"$resolve_dir/ptoken"; } ||
      kill -TERM "$repeat_sup" 2>/dev/null
    # This shell's direct child; token files remain the identity record used
    # by the group cleanup after its status has been collected.
    wait_child "$repeat_sup"
    resolve_rc=$?
    repeat_sup=
    # The resolution touches nothing repeat_build holds, so a group of only zombies it leaves behind
    # is inert: a process substitution's child its shell never reaped, handed at its exit to a PID
    # 1 that reaps no orphans -- a leaderless group the iterations' reap must refuse (Codex review
    # round 3 on PR #1172). Anything live, or a group still led by its own leader, goes through
    # that fail-closed reap as before.
    resolve_pg=$(cat "$resolve_dir/pgid" 2>/dev/null) || resolve_pg=
    if [ -n "$resolve_pg" ] && kill -0 -- "-$resolve_pg" 2>/dev/null &&
       ! group_identity_matches "$resolve_dir" && ! group_alive "$resolve_pg"; then
      printf 'repeat: the resolution left only zombies in group %s: inert, not reaped\n' "$resolve_pg" \
        >>"$run_dir/log"
    else
      reap_repeat_group "$resolve_dir"
    fi
    repeat_test_cap=0 repeat_watch_kind=cpu repeat_probe_cap= repeat_probe_prog= repeat_probe_backends=
    if [ -z "$repeat_cancelled" ]; then
      # A resolution its supervisor ended -- its cap (142), a kill -- ran no iteration, and the set
      # exits with that status, as a run whose resolution was cut short does (repeat_exit records
      # it); a resolution that finished without its bounds is this script's own failure.
      if [ "$resolve_rc" != 0 ] && [ -s "$run_dir/unmerged-refused" ]; then
        sed 's/^/test-run: repeat: UNMERGED REFUSED: /; $s/$/; no iteration ran/' "$run_dir/unmerged-refused"
        exit "$resolve_rc"
      elif [ "$resolve_rc" != 0 ] && [ -s "$run_dir/alias-refused" ]; then
        sed 's/^/test-run: repeat: ALIAS REFUSED: /; $s/$/; no iteration ran/' "$run_dir/alias-refused"
        exit "$resolve_rc"
      elif [ "$resolve_rc" != 0 ] && [ -s "$run_dir/marker-refused" ]; then
        sed 's/^/test-run: repeat: MARKER REFUSED: /; $s/$/; no iteration ran/' "$run_dir/marker-refused"
        exit "$resolve_rc"
      elif [ "$resolve_rc" != 0 ]; then
        printf 'test-run: repeat: the bounds were not resolved (exit %s; see %s/log), so no iteration ran\n' \
          "$resolve_rc" "$run_dir" | tee -a "$run_dir/log"
        exit "$resolve_rc"
      fi
      [ -s "$run_dir/bounds" ] || die "the repeat's resolution recorded no bounds (see $run_dir/log)"
      { read -r repeat_test_cap && read -r repeat_watch_kind && read -r repeat_probe_cap &&
          read -r repeat_probe_prog && read -r repeat_probe_backends; } <"$run_dir/bounds" ||
        die "cannot read the repeat's bounds from $run_dir/bounds"
    fi
    repeat_bounded=
    repeat_bounded_where=
    repeat_direct_refused=
    repeat_direct_rc=
    # Each step of the set -- an iteration, and for --direct the build phase and the plan --
    # is one supervised launch of step_cmd into its own directory: its stdout, stderr and exit,
    # under the per-iteration cap and the coordinator's cancellation, its group reaped before
    # the shared build tree is reused (repeat_launch). step_rc is its status.
    repeat_argv=("$@")
    repeat_isolation=(--force --cache=disabled --build-dir="$repeat_build")
    [ "$alone" = 0 ] || repeat_isolation+=(-j 1)
    repeat_dune_cmd() { # <step dir>: dune's argv for a step, into repeat_cmd
      local iso=("${repeat_isolation[@]}") repeat_arg repeat_separator=0
      # A direct set reads the build phase's processes from a trace of its own (_direct_plan);
      # each iteration's names what its dune ran (`dune-processes`).
      [ "$direct" = 0 ] || iso+=(--trace-file="$1/trace.csexp")
      # Dune's first `--` ends Dune option parsing (`dune exec PROG -- ARGS`).
      # Isolation options belong immediately before it; appending them would
      # silently hand them to PROG and run Dune in its ambient build context.
      repeat_cmd=("$DUNE")
      for repeat_arg in ${repeat_argv[@]+"${repeat_argv[@]}"}; do
        if [ "$repeat_separator" = 0 ] && [ "$repeat_arg" = -- ]; then
          repeat_cmd+=("${iso[@]}")
          repeat_separator=1
        fi
        repeat_cmd+=("$repeat_arg")
      done
      [ "$repeat_separator" = 1 ] || repeat_cmd+=("${iso[@]}")
    }
    # The step that runs dune: `clean` (a clean build context, then dune -- every iteration
    # without --direct), `build` (the same for the build phase of a direct set, whose dune is
    # never exec'd: bash's exec drops the SHLVL and `_` it would otherwise hand dune, and so
    # every action, which the replay's actions get as a child of this shell would), or `replay`
    # (the plan's rules replayed into the built tree, then dune's --force re-running the alias
    # actions) -- beside
    # the per-test cap's watcher, whose resolver is this `bash -c` and whose supervisor ($PPID)
    # the step's, and, on a probed batch, after `_probe`, which execs it in its own place once
    # the device answered. The watcher times what dune starts and, through `test-parents`,
    # what the replay starts. The shell outlives its children, a signal to the group included:
    # the supervisor's TERM ends dune and the watcher too, and the trap (run once the
    # foreground child has exited) reaps the watcher before the shell exits, so no member of
    # the step's group is left to a parent that may never reap it -- a zombie-only group
    # without its leader, which reap_repeat_group must refuse, under a PID 1 that does not
    # reap orphans (Codex review round 1 on PR #1172). A replay that fails a rule (1) still
    # lets dune diff what it wrote; any other replay failure ends the step with its status.
    repeat_iter_cmd() { # <step dir> <clean|build|replay>: into step_cmd
      step_cmd=(/bin/bash -c '
        dune=$1 build=$2 tcap=$3 watch=$4 kind=$5 rd=$6 pre=$7 replay=$8 plan=$9
        shift 9
        if [ "$pre" != replay ]; then "$dune" clean --build-dir="$build" || exit 126; fi
        [ "$tcap" -gt 0 ] || [ "$pre" != clean ] || exec "$dune" "$@"
        watcher=
        trap '\''[ -z "$watcher" ] || { kill "$watcher"; wait "$watcher"; } 2>/dev/null; exit 143'\'' TERM INT HUP
        if [ "$tcap" -gt 0 ]; then
          perl -e "$watch" "$tcap" "$$" "$PPID" "$rd" "$kind" </dev/null 9>&- &
          watcher=$!
        fi
        rc=0
        if [ "$pre" = replay ]; then
          bash "$replay" run --plan "$plan" --out "$rd" --parents "$rd/test-parents" </dev/null
          rc=$?
        fi
        case $rc in
          0 | 1)
            "$dune" "$@"
            drc=$?
            [ "$drc" = 0 ] || rc=$drc ;;
        esac
        if [ -n "$watcher" ]; then
          kill "$watcher" 2>/dev/null
          wait "$watcher" 2>/dev/null
        fi
        exit "$rc"' \
        -- "$DUNE" "$repeat_build" "$repeat_test_cap" "$test_cap_watch" "$repeat_watch_kind" "$1" "$2" \
        "$runner_root/tools/replay-rules.sh" "$run_dir/plan.json" "${repeat_cmd[@]:1}")
      if [ -n "$repeat_probe_backends" ]; then
        # shellcheck disable=SC2086  # the backend list is word-split on purpose
        step_cmd=(env "OCANNL_TOOL_TESTRUN_OWN=$1" "${BASH:-bash}" "$runner_root/tools/test-run.sh" _probe
          "$DUNE" "$repeat_probe_prog" "$repeat_probe_cap" $repeat_probe_backends -- "${step_cmd[@]}")
      fi
    }
    repeat_launch() { # <step dir> <label>: one supervised step; sets step_rc
      local sdir=$1 label=$2 descendant_fifo descendant_rc
      # The step directory is what a probed step's `_probe` owns
      # (OCANNL_TOOL_TESTRUN_OWN), and a run's own phase reads the tree under
      # test from its owner's `wt` (gh-ocannl-1225): the run's, recorded again.
      cp "$run_dir/wt" "$sdir/wt" || die "cannot record the tree under test in $sdir"
      # A process-group reap cannot see a Dune action that calls setsid. Give
      # every descendant an inherited FIFO writer as a second containment
      # witness: after the supervisor exits, EOF proves no session-escaped
      # descendant remains able to mutate this step's shared build tree.
      # The read/write anchor makes the two one-way opens nonblocking; it is
      # closed before launch and never reaches the child.
      descendant_fifo=$sdir/descendants.fifo
      mkfifo "$descendant_fifo" || die "cannot create descendant witness for $label"
      exec 7<>"$descendant_fifo" || die "cannot anchor descendant witness for $label"
      exec 8<"$descendant_fifo" || die "cannot read descendant witness for $label"
      exec 6>"$descendant_fifo" || die "cannot write descendant witness for $label"
      exec 7>&-
      OCANNL_TOOL_TESTRUN_BG=0 OCANNL_TOOL_TESTRUN_RD=$sdir \
        perl -e "$supervisor_perl" -- "$cap" "${step_cmd[@]}" \
        >"$sdir/stdout" 2>"$sdir/stderr" &
      repeat_sup=$!
      exec 6>&-
      [ -z "$repeat_cancelled" ] || kill "-$repeat_cancelled" "$repeat_sup" 2>/dev/null
      { printf '%s\n' "$repeat_sup" >"$sdir/pid" &&
        ps_token "$repeat_sup" >"$sdir/ptoken"; } ||
        kill -TERM "$repeat_sup" 2>/dev/null
      wait_child "$repeat_sup"
      step_rc=$?
      # The numeric pid is no longer ours once wait_child has reaped the
      # supervisor. Clear it before the slower orphan-group reap so a
      # cancellation cannot signal a recycled, unrelated process.
      repeat_sup=
      # SIGKILL can remove the supervisor without reaching the Dune process
      # group it owned. Reap that identity-verified group before recording the
      # step, starting another one, or deleting their shared build tree.
      reap_repeat_group "$sdir"
      # A zero-byte read is EOF. Bash 3.2 returns status 1 for BOTH EOF and a
      # `read -t` timeout, so use the Perl already required by this harness to
      # distinguish them: 0 is EOF, 2 is timeout, 1 is data/error. Anything
      # but EOF retains the build context and refuses concurrent reuse.
      perl -e '
        $SIG{ALRM} = sub { exit 2 };
        alarm 2;
        my $n = sysread(STDIN, my $byte, 1);
        exit(defined($n) && $n == 0 ? 0 : 1);
      ' <&8
      descendant_rc=$?
      exec 8>&-
      [ "$descendant_rc" = 0 ] ||
        die "$label left a session-escaped descendant; refusing to reuse $repeat_build"
      rm -f "$descendant_fifo"
      printf '%s\n' "$step_rc" >"$sdir/exit" || die "cannot record $label verdict"
    }
    # A step a bound ended (gh-ocannl-1252): the device probe found the device wedged (69,
    # nothing ran), or a test outlived the per-test cap (142 with its `test-cap` record), and on
    # a wedged device every later step would hang the same way. Its records are copied up to the
    # run, where the digest reads them, as a run's own would be.
    repeat_bound_of() { # <step dir> <status> <where>: 0 (setting repeat_bounded) iff a bound ended it
      if { [ "$2" = 69 ] && grep -q ': NO ANSWER within ' "$1/device-probe" 2>/dev/null; } ||
         { [ "$2" = 142 ] && [ -s "$1/test-cap" ]; }; then
        repeat_bounded=$2 repeat_bounded_where=$3
        for record in device-probe test-cap; do
          [ ! -s "$1/$record" ] || cp "$1/$record" "$run_dir/$record" ||
            die "cannot copy $3's $record record"
        done
        return 0
      fi
      return 1
    }

    # --direct (gh-ocannl-1377): one build, then replays. The build phase is a clean iteration
    # whose dune writes a trace; the plan reads from it which rules are each named test's own
    # action (the rule `fresh` times a test by) and asks dune for them (tools/replay-rules.sh,
    # which refuses what it cannot reproduce: a sandboxed rule, an action form outside its
    # subset, a test the build phase never ran), then snapshots their targets: dune's own run
    # of the same rules, the reference the first replay is compared with.
    if [ "$direct" = 1 ] && [ -z "$repeat_cancelled" ]; then
      bphase=$run_dir/build-phase
      mkdir "$bphase" || die "cannot create $bphase"
      repeat_dune_cmd "$bphase"
      {
        printf '%q clean --build-dir=%q && ' "$DUNE" "$repeat_build"
        printf '%q ' "${repeat_cmd[@]}"
        echo
      } >"$bphase/cmd" || die "cannot record the build phase's command"
      printf 'repeat: build phase -- dune, once, into %s%s\n' "$repeat_build" \
        "$([ "$alone" = 1 ] && printf ' (alone, -j 1)' || :)"
      repeat_iter_cmd "$bphase" build
      repeat_launch "$bphase" "the build phase"
      build_rc=$step_rc
      {
        printf '=== repeat build phase stdout ===\n'
        cat "$bphase/stdout"
        printf '=== repeat build phase stderr ===\n'
        cat "$bphase/stderr"
        printf '=== repeat build phase exit %s ===\n' "$build_rc"
      } >>"$run_dir/log" || die "cannot append the build phase to $run_dir/log"
      printf 'repeat: build phase exit %s; stdout=%s stderr=%s\n' \
        "$build_rc" "$bphase/stdout" "$bphase/stderr"
      # An invocation dune's parser refused ran nothing: there is nothing to replay.
      if [ "$build_rc" = 1 ] && dune_refusal "$bphase/stderr" >/dev/null; then
        repeat_refused=1 first_nonzero=1
      elif repeat_bound_of "$bphase" "$build_rc" "the build phase"; then
        :
      elif [ -z "$repeat_cancelled" ]; then
        pdir=$run_dir/plan
        mkdir "$pdir" || die "cannot create $pdir"
        step_cmd=(env "OCANNL_TOOL_TESTRUN_RD=$pdir" "${BASH:-bash}" "$runner_root/tools/test-run.sh" _direct_plan
          "$run_dir" "$DUNE")
        { printf '%q ' "${step_cmd[@]}"; echo; } >"$pdir/cmd" || die "cannot record the plan's command"
        repeat_launch "$pdir" "the replay plan"
        plan_rc=$step_rc
        # The trace holds the environment dune ran with; only the plan reads it.
        rm -f "$bphase/trace.csexp"
        { cat "$pdir/stdout"; cat "$pdir/stderr"; } | tee -a "$run_dir/log"
        why=$(sed -n 's/^replay-rules: //p' "$pdir/stderr" | tail -n 1)
        case $plan_rc in
          0) ;;
          3 | 5)
            repeat_direct_refused="DIRECT REFUSED -- $why; repeat it without --direct"
            repeat_direct_rc=2 ;;
          4)
            if [ "$build_rc" != 0 ]; then
              repeat_direct_refused="BUILD FAILED -- the build phase exited $build_rc, and ${why#NOT RUN -- } (see $bphase/stderr)"
              repeat_direct_rc=$build_rc
            else
              repeat_direct_refused="$why"
              repeat_direct_rc=2
            fi ;;
          *)
            [ -n "$repeat_cancelled" ] ||
              repeat_direct_refused="ERROR -- the replay could not be planned (exit $plan_rc; see $pdir/stderr)"
            repeat_direct_rc=$plan_rc ;;
        esac
      fi
    fi
    i=1
    while [ "$i" -le "$repeats" ] && [ -z "$repeat_cancelled" ] && [ -z "$repeat_refused" ] &&
          [ -z "$repeat_bounded" ] && [ -z "$repeat_direct_refused" ]; do
      iter=$run_dir/iteration-$i
      mkdir "$iter" || die "cannot create $iter"
      repeat_dune_cmd "$iter"
      {
        if [ "$direct" = 1 ]; then
          printf 'bash %q run --plan %q --out %q; ' "$runner_root/tools/replay-rules.sh" "$run_dir/plan.json" "$iter"
        else
          printf '%q clean --build-dir=%q && ' "$DUNE" "$repeat_build"
        fi
        printf '%q ' "${repeat_cmd[@]}"
        echo
      } >"$iter/cmd" ||
        die "cannot record iteration $i command"
      printf 'repeat: iteration %s/%s -- %s%s\n' "$i" "$repeats" \
        "$([ "$direct" = 1 ] && printf 'replay, then dune --force' || printf dune)" \
        "$([ "$alone" = 1 ] && printf ' (alone, -j 1)' || :)"
      # A stop can land after the loop condition. Refuse a launch already
      # known to be cancelled, then recheck immediately after starting the
      # supervisor to close the unavoidable signal-between-commands window.
      [ -z "$repeat_cancelled" ] || break
      if [ "$direct" = 1 ]; then repeat_iter_cmd "$iter" replay; else repeat_iter_cmd "$iter" clean; fi
      repeat_launch "$iter" "iteration $i"
      iter_rc=$step_rc
      if [ "$direct" = 1 ]; then
        # What the iteration's dune ran itself, its program and action per process (the
        # whitelisted fields; the trace itself, which holds the environment, is not kept):
        # the alias actions it re-ran, and no compile -- it rebuilt nothing.
        if [ -f "$iter/trace.csexp" ]; then
          bash "$runner_root/tools/action-durations.sh" --tsv -n 0 "$iter/trace.csexp" 2>/dev/null |
            cut -f3,4 >"$iter/dune-processes"
          rm -f "$iter/trace.csexp"
        fi
      fi
      [ "$first_nonzero" != 0 ] || [ "$iter_rc" = 0 ] || first_nonzero=$iter_rc
      {
        printf '=== repeat iteration %s/%s stdout ===\n' "$i" "$repeats"
        cat "$iter/stdout"
        printf '=== repeat iteration %s/%s stderr ===\n' "$i" "$repeats"
        cat "$iter/stderr"
        if [ "$direct" = 1 ]; then
          printf '=== repeat iteration %s/%s replayed rules ===\n' "$i" "$repeats"
          cat "$iter/statuses" 2>/dev/null
          cat "$iter/replay-stderr" 2>/dev/null
        fi
        printf '=== repeat iteration %s/%s exit %s ===\n' "$i" "$repeats" "$iter_rc"
      } >>"$run_dir/log" || die "cannot append iteration $i to $run_dir/log"
      printf 'repeat: iteration %s/%s exit %s; %sstdout=%s stderr=%s\n' \
        "$i" "$repeats" "$iter_rc" "$([ "$direct" = 1 ] && printf 'outputs=%s ' "$iter/outputs" || :)" \
        "$iter/stdout" "$iter/stderr"
      completed=$i
      # An invocation dune's parser refused ran nothing, so there is nothing
      # whose stability the remaining iterations could measure: stop after the
      # first, and let the verdict below say so rather than reporting N
      # identical refusals as IDENTICAL. Only the first iteration can decide
      # this -- every iteration runs the same argv (a direct set's build phase
      # decided it already).
      if [ "$direct" = 0 ] && [ "$i" = 1 ] && [ "$iter_rc" = 1 ] && dune_refusal "$iter/stderr" >/dev/null; then
        repeat_refused=1
        break
      fi
      # Nor after a bound ended the iteration (repeat_bound_of).
      repeat_bound_of "$iter" "$iter_rc" "iteration $i" && break
      [ -z "$repeat_cancelled" ] || break
      i=$(( i + 1 ))
    done
    # The isolated build tree can be very large (a training target pulls most
    # of the library graph). Only the diagnostic streams and pairwise diffs are
    # promised artifacts, so remove this exact generated child before keeping
    # the run directory for seven days.
    [ "$repeat_build" = "$run_dir/build" ] || die "refusing an unexpected repeat build path"
    perl -MFile::Path=remove_tree -e 'remove_tree($ARGV[0])' "$repeat_build" ||
      die "cannot remove repeat build context $repeat_build"
    [ ! -e "$repeat_build" ] || die "repeat build context survived cleanup: $repeat_build"

    mkdir "$run_dir/diffs" || die "cannot create $run_dir/diffs"
    differing=0
    stderr_only=0
    identical=0
    # What a pair compares: a difference in a red record makes it `differing`, in a diagnostic
    # one alone `stderr-only`. A direct iteration's records add the replayed rules' outputs,
    # their statuses and what they printed (tools/replay-rules.sh) to dune's own streams.
    red_records=(stdout exit)
    diag_records=(stderr)
    if [ "$direct" = 1 ]; then
      red_records+=(outputs statuses replay-stdout)
      diag_records+=(replay-stderr)
    fi
    same_record() { # <left> <right>: 0 iff equal (two absent records are equal)
      [ -e "$1" ] || [ -e "$2" ] || return 0
      cmp -s "$1" "$2"
    }
    diff_record() { # <left> <right> <out> <what>
      diff -u -N "$1" "$2" >"$3" || [ $? -eq 1 ] || die "cannot diff $4"
    }
    i=1
    while [ "$i" -lt "$completed" ]; do
      j=$(( i + 1 ))
      while [ "$j" -le "$completed" ]; do
        left=$run_dir/iteration-$i
        right=$run_dir/iteration-$j
        pair=$i-$j
        red_moved=() diag_moved=()
        for record in "${red_records[@]}"; do
          same_record "$left/$record" "$right/$record" || red_moved+=("$record")
        done
        for record in "${diag_records[@]}"; do
          same_record "$left/$record" "$right/$record" || diag_moved+=("$record")
        done
        if [ ${#red_moved[@]} = 0 ] && [ ${#diag_moved[@]} = 0 ]; then
          pair_result=identical
          identical=$(( identical + 1 ))
        elif [ ${#red_moved[@]} = 0 ]; then
          pair_result=stderr-only
          stderr_only=$(( stderr_only + 1 ))
        else
          pair_result=differing
          differing=$(( differing + 1 ))
        fi
        for record in ${red_moved[@]+"${red_moved[@]}"} ${diag_moved[@]+"${diag_moved[@]}"}; do
          diff_record "$left/$record" "$right/$record" "$run_dir/diffs/$pair.$record" \
            "$record for iterations $i and $j"
        done
        printf 'repeat: pair %s/%s: %s\n' "$i" "$j" "$pair_result" |
          tee -a "$run_dir/log"
        j=$(( j + 1 ))
      done
      i=$(( i + 1 ))
    done
    # The replay's fidelity witness: dune's own run of the replayed rules (the build phase's
    # snapshot) against the first replay. Replays that agree with each other but not with
    # dune are a replay that does not reproduce the rule's conditions, never a stable test.
    replay_witness=
    if [ "$direct" = 1 ] && [ "$completed" -ge 1 ] && [ -f "$run_dir/build-phase/outputs" ]; then
      if same_record "$run_dir/build-phase/outputs" "$run_dir/iteration-1/outputs"; then
        replay_witness=identical
      else
        replay_witness=differing
        diff_record "$run_dir/build-phase/outputs" "$run_dir/iteration-1/outputs" \
          "$run_dir/diffs/build-1.outputs" "the build phase's outputs and iteration 1's"
      fi
      printf "repeat: dune's own run vs replay 1: %s\n" "$replay_witness" | tee -a "$run_dir/log"
    fi

    if [ -n "$repeat_cancelled" ]; then
      repeat_result="CANCELLED -- completed $completed of $repeats iterations"
      repeat_reported_cancelled=1
      final_rc=$first_nonzero
      [ "$final_rc" != 0 ] || final_rc=143
    elif [ -n "$repeat_refused" ]; then
      repeat_result="INVOCATION REFUSED -- dune rejected the arguments; nothing ran, so nothing was repeated"
      final_rc=$first_nonzero
    elif [ -n "$repeat_direct_refused" ]; then
      repeat_result=$repeat_direct_refused
      final_rc=$repeat_direct_rc
    # A bound's verdict outranks every comparison, and its code the first red: the set did not
    # finish, and the box needs attention before it is run again.
    elif [ "$repeat_bounded" = 69 ]; then
      repeat_result="DEVICE UNHEALTHY -- $repeat_bounded_where's device probe got no answer, and the set stopped there ($completed of $repeats iterations started)"
      final_rc=69
    elif [ "$repeat_bounded" = 142 ]; then
      repeat_result="TIMEOUT -- in $repeat_bounded_where a test outlived the per-test cap ($(sed -n 's/^command //p' "$run_dir/test-cap")), and the set stopped there ($completed of $repeats iterations started)"
      final_rc=142
    elif [ "$differing" -gt 0 ]; then
      if [ "$direct" = 1 ]; then
        repeat_result="DIFFERING -- stdout, exit status or a replayed rule's output moved across $differing pair(s)"
      else
        repeat_result="DIFFERING -- stdout or exit status moved across $differing pair(s)"
      fi
      final_rc=$first_nonzero
      [ "$final_rc" != 0 ] || final_rc=1
    elif [ "$replay_witness" = differing ]; then
      repeat_result="REPLAY DIVERGED -- every replay agreed, but not with dune's own run of the same rules ($run_dir/diffs/build-1.outputs): the replay did not reproduce the rules' conditions; repeat it without --direct"
      final_rc=$first_nonzero
      [ "$final_rc" != 0 ] || final_rc=1
    elif [ "$stderr_only" -gt 0 ]; then
      repeat_result="STDERR-ONLY -- stdout and exit status were stable; stderr moved across $stderr_only pair(s)"
      final_rc=$first_nonzero
    else
      repeat_result="IDENTICAL -- stdout, stderr and exit status matched across all $identical pair(s)"
      [ "$direct" = 0 ] || repeat_result="IDENTICAL -- the replayed outputs, stdout, stderr and exit status matched across all $identical pair(s), and dune's own run"
      final_rc=$first_nonzero
    fi
    printf 'repeat result: %s\n' "$repeat_result" | tee -a "$run_dir/log"
    if [ -n "$repeat_refused" ]; then
      refused_stderr=$run_dir/iteration-1/stderr
      [ "$direct" = 0 ] || refused_stderr=$run_dir/build-phase/stderr
      { echo "dune said:"
        dune_refusal "$refused_stderr" | sed 's/^/  /'
        echo "fix the command line and run again -- no test was built or judged" \
             "(dune's own status was $final_rc; this script exits 2, its usage code)"
      } | tee -a "$run_dir/log"
    fi
    printf 'repeat artifacts: %s (pairwise diffs under %s/diffs)\n' "$run_dir" "$run_dir" |
      tee -a "$run_dir/log"
    # repeat_exit keeps cancellation deferred through cleanup/comparison and
    # publishes the atomic verdict while signals are ignored.
    exit "$final_rc"
    ;;
  _resolve)
    # The run's first phase, and not a command for callers (gh-ocannl-1106):
    # the supervisor's child, in the run's own process group, under its lock,
    # its cap and its signal handling -- the ones dune then runs under, so the
    # resolution needs no process machinery of its own. It resolves the
    # batch's backends where something reads them (plan_batch), decides the
    # width and the fleet slot, and records them in the run: the capped
    # command rewritten into `cmd`, so the width is part of the RECORDED
    # command and of every later digest (gh-ocannl-1066), the announcements
    # into the log and into `resolved`, which marks the end of the phase for
    # the launcher and the supervisor. Then it runs dune (through the slot's
    # fleet-worker.sh) as its child, in the group it leads, so the pid and
    # group the supervisor caps, signals and reaps stay the same, and records
    # dune's promotion list once dune exits. For `plan` it resolves whatever
    # this box is, writes the report to `plan` and exits. A GPU batch's device
    # probe runs inside the slot, ahead of dune (plan_device_probe, `_probe`),
    # and the per-test cap's watcher beside dune (test_cap_watch).
    [ $# -ge 4 ] && [ -n "$testrun_own" ] ||
      die "_resolve is the supervisor's first phase, not a command"
    mode=$1 cap=$2 test_cap=$3 DUNE=$4
    shift 4
    run_dir=$testrun_own
    # A checkout the launch found with unmerged paths is refused first of all
    # (unmerged_paths): nothing is asked of dune about a tree no commit names.
    unmerged=
    [ "${OCANNL_TOOL_TEST_UNMERGED:-}" = allow ] || unmerged=$(unmerged_paths "$run_dir")
    if [ -n "$unmerged" ] && [ "$mode" != plan ]; then
      { printf '%s\n' "$unmerged" >"$run_dir/unmerged-refused.tmp" &&
          mv -f "$run_dir/unmerged-refused.tmp" "$run_dir/unmerged-refused"; } ||
        { echo "test-run: cannot record the unmerged refusal in $run_dir"; exit 126; }
      printf '%s\n' "$unmerged" | sed 's/^/test-run: UNMERGED REFUSED: /'
      echo "test-run: the checkout is mid-merge (or rebase, cherry-pick): resolve and stage these, or abort the operation, then launch again; OCANNL_TOOL_TEST_UNMERGED=allow runs the tree as it is, e.g. to regenerate a conflicted golden; nothing ran"
      exit 2
    fi
    # An alias dune does not know is refused next (plan_aliases): before the
    # backends' resolution builds anything, and before the slot and the probe.
    plan_aliases "$@"
    if [ -n "$alias_disabled" ]; then
      printf '%s\n' "$alias_disabled" | sort -u >"$run_dir/disabled-aliases" || exit 126
      wc -l <"$run_dir/disabled-aliases" | tr -d ' ' >"$run_dir/disabled-alias-count" || exit 126
      printf 'test-run: disabled aliases skipped: %s\n' "$(cat "$run_dir/disabled-alias-count")"
      sed 's/^/test-run: DISABLED ALIAS SKIPPED: /' "$run_dir/disabled-aliases"
      kept=() position=0
      for arg do
        if ! alias_member "$position" "${alias_disabled_positions[@]}"; then kept+=("$arg"); fi
        position=$((position + 1))
      done
      if [ "$alias_active" = 0 ] || [ "$mode" = repeat ] || [ "$mode" = fresh ]; then
        if [ -z "$alias_refusal" ]; then
          printf '%s\n' 'disabled alias batch' >"$run_dir/disabled-refused" || exit 126
        fi
        alias_refusal="$alias_refusal${alias_refusal:+$'\n'}disabled aliases leave no active alias (or this replay mode requires all aliases); nothing ran"
      fi
      set -- "${kept[@]}"
    fi
    if [ -n "$alias_refusal" ] && [ "$mode" != plan ]; then
      { printf '%s\n' "$alias_refusal" >"$run_dir/alias-refused.tmp" &&
          mv -f "$run_dir/alias-refused.tmp" "$run_dir/alias-refused"; } ||
        { echo "test-run: cannot record the alias refusal in $run_dir"; exit 126; }
      printf '%s\n' "$alias_refusal" | sed 's/^/test-run: ALIAS REFUSED: /'
      exit 2
    fi
    plan_slot
    expect_backends=$(cat "$run_dir/expect-backend" 2>/dev/null) || expect_backends=
    if [ "$mode" = plan ]; then
      batch_resolve "$DUNE" "$run_dir/log" "$@"
    else
      plan_batch "$run_dir/log" "$@"
      # An expectation is judged on a resolution wherever the run is.
      [ -z "$expect_backends" ] || [ -n "$batch_resolved" ] || batch_resolve "$DUNE" "$run_dir/log" "$@"
    fi
    # A backend marker env_var_deps refuses: the batch's backends are not
    # guessed past it -- before the expectation, the slot, the probe and dune.
    if [ -n "$batch_refused" ] && [ "$mode" != plan ]; then
      { printf '%s' "$batch_refused" >"$run_dir/marker-refused.tmp" &&
          mv -f "$run_dir/marker-refused.tmp" "$run_dir/marker-refused"; } ||
        { echo "test-run: cannot record the marker refusal in $run_dir"; exit 126; }
      printf '%s' "$batch_refused" | sed 's/^/test-run: MARKER REFUSED: /'
      echo "test-run: fix the marker (docs/agent-notes/build-and-test.md#in-place-markers; dune build @test/operations/runtest-env_var_deps says the same); nothing ran"
      exit 2
    fi
    plan_backend_check
    if [ -n "$backend_refusal" ] && [ "$mode" != plan ]; then
      # Before the slot, the probe and dune: nothing ran, and the digest says why.
      { printf '%s\n' "$backend_refusal" >"$run_dir/backend-refused.tmp" &&
          mv -f "$run_dir/backend-refused.tmp" "$run_dir/backend-refused"; } ||
        { echo "test-run: cannot record the backend refusal in $run_dir"; exit 126; }
      printf 'test-run: BACKEND REFUSED: %s\n' "$backend_refusal"
      exit 2
    fi
    if [ -n "$backend_warning" ] && [ "$mode" != plan ] && [ "$mode" != repeat ]; then
      printf '%s\n' "$backend_warning" >"$run_dir/backend-warning" ||
        { echo "test-run: cannot record the backend warning in $run_dir"; exit 126; }
    fi
    if [ -n "$backend_note" ] && [ "$mode" != plan ] && [ "$mode" != repeat ]; then
      printf '%s\n' "$backend_note" >"$run_dir/backend-note" ||
        { echo "test-run: cannot record the backend note in $run_dir"; exit 126; }
    fi
    clamp_slot_wait
    plan_width_cap "$@"
    plan_slot_kind
    plan_device_probe
    plan_test_cap "$test_cap" "$@"
    # A repeat's resolution phase (gh-ocannl-1252) ends here: the two bounds `run` would give this
    # batch, for the coordinator to apply to every iteration (`repeat`), and said in the log. No
    # width and no slot: a repeat runs as given.
    if [ "$mode" = repeat ]; then
      watch_kind=cpu
      ! run_reads_batch || [ "$(batch_kind)" != gpu ] || watch_kind=gpu
      { printf '%s\n' "$test_cap" "$watch_kind" "${probe_cap:-0}" "${probe_prog:--}" "$probe_backends" \
          >"$run_dir/bounds.tmp" && mv -f "$run_dir/bounds.tmp" "$run_dir/bounds"; } ||
        { echo "test-run: cannot record the repeat's bounds in $run_dir"; exit 126; }
      if [ "$test_cap" -gt 0 ]; then
        echo "test-run: repeat: per-test cap: ${test_cap}s for each process dune starts ($test_cap_why); one past it ends the iteration and the set"
      else
        echo "test-run: repeat: per-test cap: none ($test_cap_why)"
      fi
      if [ -n "$probe_backends" ]; then
        echo "test-run: repeat: device probe: $probe_backends before each iteration, bounded at ${probe_cap}s; one that does not answer ends the set as DEVICE UNHEALTHY"
      fi
      exit 0
    fi
    # Stream evidence before the cap can kill an action whose stderr Dune
    # would otherwise keep until completion. Record the effective command.
    stderr_stream=
    if capped_stderr "$@"; then
      stderr_sub=$1
      shift
      set -- "$stderr_sub" --no-buffer "$@"
      stderr_stream=1
    fi
    # A fresh run's own build directory (see the header), recorded in its
    # command: the digest's `command:` line names where the run built.
    if [ "$mode" = fresh ]; then
      fresh_sub=$1
      shift
      set -- "$fresh_sub" "--build-dir=$run_dir/build" "$@"
    fi
    # The width goes immediately after dune's subcommand, where dune accepts
    # it whatever the target is, and always before dune's own `--`.
    if [ -n "$width_cap" ]; then
      width_sub=$1
      shift
      set -- "$width_sub" -j "$width_cap" "$@"
    fi
    if [ "$mode" = plan ]; then
      {
        echo "command: dune $*"
        if [ -s "$run_dir/disabled-aliases" ]; then
          printf 'disabled aliases skipped: %s\n' "$(cat "$run_dir/disabled-alias-count")"
          sed 's/^/  disabled alias skipped: /' "$run_dir/disabled-aliases"
        fi
        echo "backends: $(batch_summary)"
        echo "run cap: ${cap}s ($(cat "$run_dir/cap-source"); 0 disables)"
        sed -n 's/^test-run: batch: /  /p' "$run_dir/log"
        if [ -n "$unmerged" ]; then
          echo "unmerged: run would refuse this checkout (UNMERGED REFUSED, exit 2)"
          printf '%s\n' "$unmerged" | sed 's/^/  /'
        fi
        if [ -n "$alias_refusal" ]; then
          echo "aliases: run would refuse this batch (ALIAS REFUSED, exit 2)"
          printf '%s\n' "$alias_refusal" | sed 's/^/  /'
        fi
        if [ -n "$alias_siblings" ]; then
          echo "$alias_siblings_label:"
          printf '%s\n' "$alias_siblings" | sed 's/^/  /'
        fi
        if [ -n "$batch_refused" ]; then
          echo "markers: run would refuse this batch (MARKER REFUSED, exit 2)"
          printf '%s' "$batch_refused" | sed 's/^/  /'
        fi
        if [ -n "$backend_refusal" ]; then
          echo "expect-backend: run would refuse this batch (BACKEND REFUSED, exit 2)"
          printf '  %s\n' "$backend_refusal"
        elif [ -n "$backend_note" ]; then
          printf '%s\n' "$backend_note"
        elif [ -n "$expect_backends" ]; then
          echo "expect-backend: $expect_backends, held"
        fi
        [ -z "$backend_warning" ] || printf '%s\n' "$backend_warning"
        if [ -n "$width_cap" ]; then
          echo "width: -j $width_cap, injected ($batch_width_hazard hazard, for $batch_width_backend)"
        elif explicit_jobs "$@"; then
          if [ -n "$batch_width_cap" ]; then
            echo "width: the caller's (a -j $batch_width_cap cap applies here, for $batch_width_backend)"
          else
            echo "width: the caller's (no backend of the batch meets a cap on this box)"
          fi
        else
          echo "width: dune's default (no backend of the batch meets a cap on this box)"
        fi
        [ -z "$width_announce" ] || printf '  %s\n' "$width_announce"
        if [ -n "$slot_fw" ]; then
          echo "slot: --$slot_kind"
          printf '  %s\n' "$slot_announce"
        else
          echo "slot: none (not a fleet box, or the slot is turned off)"
        fi
        if [ -n "$probe_backends" ]; then
          echo "device probe: $probe_backends, bounded at ${probe_cap}s"
        else
          echo "device probe: none (no GPU backend resolved, or the probe is turned off)"
        fi
        if [ "$test_cap" -gt 0 ]; then
          echo "test cap: ${test_cap}s for each process dune starts, $test_cap_why; one past it ends the run"
        else
          echo "test cap: none ($test_cap_why)"
        fi
      } >"$run_dir/plan" || { echo "test-run: cannot write the plan in $run_dir"; exit 126; }
      exit 0
    fi
    scan_paths=
    if [ -s "$run_dir/prepush-scans" ]; then
      scan_paths=1
      for arg do
        [ "$arg" != -- ] || break
        # Cmdliner accepts a unique prefix of this flag.
        if [[ $arg == --* && --debug-dependency-path == "$arg"* ]]; then scan_paths=; break; fi
      done
      if [ -n "$scan_paths" ]; then shift; set -- build --debug-dependency-path "$@"; fi
    fi
    if [ -n "$alias_disabled" ] || [ -n "$width_cap" ] || [ "$mode" = fresh ] ||
       [ -n "$stderr_stream" ] || [ -n "$scan_paths" ]; then
      { { printf '%q ' "$@"; echo; } >"$run_dir/cmd.tmp" &&
        mv -f "$run_dir/cmd.tmp" "$run_dir/cmd"; } ||
        { echo "test-run: cannot record the capped command in $run_dir"; exit 126; }
    fi
    # Into the run's log (this process's stdout) and, through `resolved`, onto
    # the launcher's stderr: the cap is in the artifact triage reads rather
    # than only in the launching terminal's scrollback.
    : >"$run_dir/resolved.tmp" || { echo "test-run: cannot write in $run_dir"; exit 126; }
    for line in "$backend_note" "$backend_warning" "$width_announce" "$slot_announce" "$probe_announce"; do
      [ -z "$line" ] || printf 'test-run: %s\n' "$line" | tee -a "$run_dir/resolved.tmp"
    done
    if [ -n "$alias_siblings" ]; then
      printf '%s\n' "$alias_siblings" >"$run_dir/sibling-goldens" ||
        { echo "test-run: cannot record the sibling goldens in $run_dir"; exit 126; }
      printf '%s\n' "$alias_siblings" | sed "s/^/test-run: $alias_siblings_label: /" | tee -a "$run_dir/resolved.tmp"
    fi
    # Decided on the caller's argv, before the slot's words are put in front.
    promotions_recordable=1
    ! explicit_build_root "$@" || promotions_recordable=
    # The per-test aliases the caller named, whose outputs a red build may
    # have left stale (record_build_failures).
    named_tests=()
    for arg do
      [ "$arg" != -- ] || break
      [[ ! $arg =~ $per_test_alias_re ]] ||
        named_tests+=("$arg")
    done
    # Managed quiet runs record action command boundaries so failing actions
    # stay separated from passing actions that print to stderr (gh-ocannl-2442).
    # Injected after `cmd` was recorded, before `--trace-file`, so `--trace-file`
    # stays at position 2 and `command:` stays the caller's.
    if ! explicit_action_boundaries "$@"; then
      case $1 in
        build | runtest | test | exec)
          boundary_sub=$1
          shift
          set -- "$boundary_sub" --always-show-command-line "$@" ;;
      esac
    fi
    # The batch's dune writes its trace into the run directory, for the run's
    # slowest actions (see explicit_trace_file) -- after `cmd` was recorded,
    # so the command the digest prints is still the caller's. Not where the
    # argv already sends the trace elsewhere, nor for a subcommand not known
    # to take the option, where dune would refuse it. Absolute, whatever
    # `--root` the argv names.
    if ! explicit_trace_file "$@"; then
      case $1 in
        build | runtest | test | exec)
          if [ -z "${DUNE_TRACE+x}" ] && local_dune_rules "$@"; then
            test_rule_targets < <(alias_dune_files) >"$run_dir/test-rule-targets.tmp" ||
              rm -f "$run_dir/test-rule-targets.tmp"
          fi
          trace_file=$run_dir/trace.csexp
          case $trace_file in /*) ;; *) trace_file=$PWD/$trace_file ;; esac
          trace_sub=$1
          shift
          set -- "$trace_sub" "--trace-file=$trace_file" "$@" ;;
      esac
    fi
    # A probed batch's command is `_probe`, which queries the devices and
    # execs dune in its place; under a fleet slot it is fleet-worker.sh, which
    # takes the slot and execs that command in its place. So dune's status is
    # the slot's, and the probe's own refusal (69) is the only other.
    set -- "$DUNE" "$@"
    if [ -n "$probe_backends" ]; then
      # shellcheck disable=SC2086  # the backend list is word-split on purpose
      set -- env "OCANNL_TOOL_TESTRUN_OWN=$run_dir" "${BASH:-bash}" "$runner_root/tools/test-run.sh" _probe \
        "$DUNE" "$probe_prog" "$probe_cap" \
        $probe_backends -- "$@"
    fi
    if [ -n "$slot_fw" ]; then
      printf '%s\n' "$slot_fw" >"$run_dir/slot" 2>/dev/null || :
      set -- "$slot_fw" execution slot --wait "$slot_wait" "--$slot_kind" -- "$@"
    fi
    # Where the launch's own prelude in the log ends (dune_refusal).
    wc -c <"$run_dir/log" | tr -d ' ' >"$run_dir/prelude" 2>/dev/null || :
    mv -f "$run_dir/resolved.tmp" "$run_dir/resolved" ||
      { echo "test-run: cannot record the end of the resolution in $run_dir"; exit 126; }
    # Dune runs as this phase's child, not in its place, for the run's last
    # phase: recording dune's promotion list once it exits (record_promotions,
    # gh-ocannl-1087), before the supervisor publishes the verdict. The group
    # the supervisor caps, signals and reaps is still this process's, which
    # leads it; a signal that kills dune ends this shell with the same status
    # an exec'd dune would have had, and dune's own status is the one it
    # exits with. The per-test cap's watcher runs beside it, without the
    # worktree lock, and is gone before the promotion list is asked for.
    watch=
    if [ "$test_cap" -gt 0 ]; then
      watch_kind=cpu
      ! run_reads_batch || [ "$(batch_kind)" != gpu ] || watch_kind=gpu
      perl -e "$test_cap_watch" "$test_cap" "$$" "$PPID" "$run_dir" "$watch_kind" </dev/null 9>&- &
      watch=$!
    fi
    "$@"
    rc=$?
    if [ -n "$watch" ]; then
      kill "$watch" 2>/dev/null
      wait "$watch" 2>/dev/null
    fi
    [ -z "$promotions_recordable" ] || record_promotions
    [ "$mode" != fresh ] || [ -z "${trace_file:-}" ] || fresh_timings "$trace_file"
    [ "$rc" = 1 ] && [ -n "${trace_file:-}" ] && record_build_failures "$trace_file"
    exit "$rc"
    ;;
  _direct_plan)
    # A direct repeat's plan (gh-ocannl-1377), and not a command for callers: a step the
    # coordinator supervises like an iteration, after the build phase. It reads the build
    # phase's processes from its trace (tools/action-durations.sh --tsv --dirs: the whitelisted
    # fields, plus each process's directory), keeps those that are a named test's action by
    # the rule `fresh` times a test by (attribution_awk, rows mode), and has
    # tools/replay-rules.sh ask dune for their rules (`plan.json`; its exit 3/4/5 refusals pass
    # through) and snapshot their targets as dune's own run left them (`build-phase/outputs`).
    [ $# -eq 2 ] && [ -n "$testrun_rd" ] ||
      die "_direct_plan is a step of repeat --direct, not a command"
    run_dir=$1 DUNE=$2
    pdir=$testrun_rd
    if ! bash "$runner_root/tools/action-durations.sh" --tsv --dirs -n 0 "$run_dir/build-phase/trace.csexp" \
         >"$pdir/rows-dirs.tsv" 2>"$pdir/rows.err"; then
      grep -q '^action-durations.sh: no process in ' "$pdir/rows.err" ||
        { cat "$pdir/rows.err" >&2; echo "test-run: the build phase's trace could not be read" >&2; exit 126; }
      : >"$pdir/rows-dirs.tsv"
    fi
    cut -f2- "$pdir/rows-dirs.tsv" >"$pdir/rows.tsv" &&
      awk -F '\t' -v mode=rows -v art="$compile_artifact_ere" "$attribution_awk" "$run_dir/direct-aliases" "$pdir/rows.tsv" >"$pdir/hits" &&
      awk -F '\t' 'NR == FNR { row[FNR] = $0; next } { print $1 "\t" row[$2] }' \
        "$pdir/rows-dirs.tsv" "$pdir/hits" >"$pdir/rows" ||
      { echo "test-run: the build phase's processes could not be attributed" >&2; exit 126; }
    bash "$runner_root/tools/replay-rules.sh" plan --dune "$DUNE" --build-dir "$run_dir/build" \
      --rows "$pdir/rows" --aliases "$run_dir/direct-aliases" --out "$run_dir/plan.json" </dev/null ||
      exit $?
    exec bash "$runner_root/tools/replay-rules.sh" run --plan "$run_dir/plan.json" \
      --out "$run_dir/build-phase" --snapshot </dev/null
    ;;
  _probe)
    # A probed GPU batch's first act inside its slot, and not a command for
    # callers (gh-ocannl-1211; plan_device_probe decides, tools/device-probe.sh asks):
    # one bounded device query per GPU backend, then dune in this process's
    # place. A program of `-` is bin/device_props, built here, under the slot,
    # with its build output in `device-probe-build.log`. Each answer goes to
    # `device-probe` in the run directory, for the digest, and to the log only
    # when it refuses -- the log's first line after the prelude must stay
    # dune's (dune_refusal). Asked from test/config, so the query reads the
    # configuration the tests read, with the backend pinned on its command line.
    [ $# -ge 6 ] && [ -n "$testrun_own" ] ||
      die "_probe is a run's own phase, not a command"
    run_dir=$testrun_own
    DUNE=$1 probe_prog=$2 probe_cap=$3
    shift 3
    probe_backends=
    while [ $# -gt 0 ] && [ "$1" != -- ]; do probe_backends="$probe_backends $1"; shift; done
    [ $# -ge 2 ] || die "_probe: no command after the backends"
    shift
    if [ "$probe_prog" = - ]; then
      # Where dune puts it (see batch_resolve on DUNE_BUILD_DIR).
      probe_prog=${DUNE_BUILD_DIR:-_build}
      case $probe_prog in /*) ;; *) probe_prog=$PWD/$probe_prog ;; esac
      probe_prog=$probe_prog/default/bin/device_props.exe
      # Without the caller's OCAMLPARAM, retried once under a constructor probe
      # (batch_helper_build, tools/batch-backends.sh).
      if ! batch_helper_build "$run_dir/device-probe-build.log" "$DUNE" build ./bin/device_props.exe ||
         [ ! -x "$probe_prog" ]; then
        printf 'not probed: %s did not build (%s)\n' "$probe_prog" "$run_dir/device-probe-build.log" \
          >>"$run_dir/device-probe"
        exec "$@"
      fi
    fi
    # shellcheck disable=SC2086  # the backend list is word-split on purpose
    sh -c "$device_probe_sh" device-probe test-run "$probe_perl" "$probe_cap" "$run_dir" \
      "$probe_prog" $probe_backends
    [ $? -ne 69 ] || exit 69
    exec "$@"
    ;;
  run | start | plan | fresh)
    # `plan` is what `run` would do with this argv, without running it: the
    # batch's resolved backends and why, the width it would inject, and the
    # fleet slot it would take. It is a launch whose first phase is its last
    # (see `_resolve`): the readers' build is a dune run in this worktree, so
    # it holds the worktree lock throughout like a launch does (a run started
    # meanwhile is refused, not raced; Codex review round 1 on PR #832), under
    # a run directory that is never published and is removed at the end, and
    # its --cap bounds the build as a run's would.
    # Save the fleet leg invocation identity (so owed-run.sh can tell an
    # ineligible run of this leg from a stale or missing receipt) and, for an
    # explicit spaced `run --expect-backend cc` request, the raw Dune request
    # before option and targets-file expansion.
    fleet_leg_record=
    fleet_leg_receipt_link=
    fleet_leg_cmd=
    if [ "$sub" = run ] && [ -n "${FLEET_LEG_RUN_RECORD:-}" ]; then
      fleet_leg_record=$FLEET_LEG_RUN_RECORD
      fleet_leg_receipt_link=${FLEET_LEG_RECEIPT_LINK:-}
      if [ "${1-}" = --expect-backend ] && [ "${2-}" = cc ] && [ $# -ge 3 ]; then
        fleet_leg_cmd=$(printf '%q ' "${@:3}")
      fi
    fi
    cap=${OCANNL_TOOL_TEST_CAP:-3600}
    cap_default=${OCANNL_TOOL_TEST_CAP:+explicit}
    # Empty is the default, which `_resolve` decides once it knows the batch
    # (plan_test_cap); a value here is explicit and applies to any batch.
    test_cap=${OCANNL_TOOL_PER_TEST_CAP:-}
    expect=
    targets_files=()
    while [ $# -gt 0 ]; do
      case $1 in
        --cap | --cap=*) opt_value "a value" "$@"; cap=$opt_value; cap_default=explicit; shift "$opt_shift" ;;
        --test-cap | --test-cap=*) opt_value "a value" "$@"; test_cap=$opt_value; shift "$opt_shift" ;;
        --expect-backend | --expect-backend=*)
          opt_value "a backend" "$@"
          batch_known_backend "$opt_value" ||
            die "--expect-backend $opt_value: not a backend (cc, multidev_cc, cuda, hip, metal)"
          case " $expect " in
            *" $(batch_canonical "$opt_value") "*) ;;
            *) expect="$expect${expect:+ }$(batch_canonical "$opt_value")" ;;
          esac
          shift "$opt_shift" ;;
        --targets-file | --targets-file=*)
          opt_value "a file" "$@"
          targets_files+=("$opt_value")
          shift "$opt_shift" ;;
        --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$1" ;;
        --) shift; break ;;
        # `fresh` reads `-j N` anywhere among its operands (fresh_argv).
        -j | -j*) [ "$sub" = fresh ] && break
          die "$sub: $1 is dune's option, and dune reads its first word as the subcommand: write it after the verb, tools/test-run.sh $sub [OPTIONS...] build -j N @TARGET..." ;;
        # Any other leading dash word is an option this script does not take
        # (gh-ocannl-1797): handed on, dune would read it as its subcommand
        # (`unknown command`) after the lock, the readers and the slot.
        -*)
          case $sub in
            fresh) form='fresh [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]... @DIR/KIND-NAME... [-j N]' ;;
            *) form="$sub [--cap N] [--test-cap N] [--expect-backend B]... [--targets-file FILE]... [DUNE ARGS...]" ;;
          esac
          die "$sub: unknown option $1
  usage: tools/test-run.sh $form" ;;
        *) break ;;
      esac
    done
    normalize_cap
    [ -z "$test_cap" ] || normalize_cap test_cap --test-cap
    reject_misplaced_options "$@"
    [ "$sub" = fresh ] || refuse_leading_alias "$sub [OPTIONS...]" "$@"
    # The listed targets join the dune argv here, so everything after the
    # intake -- the recorded command, the alias check, the backends' resolution,
    # `fresh`'s operands -- sees them as if written on the command line.
    if [ ${#targets_files[@]} -gt 0 ]; then
      read_targets_files "${targets_files[@]}"
      if [ "$sub" != fresh ]; then
        [ $# -gt 0 ] || set -- build
        [ "$1" = build ] ||
          die "--targets-file lists aliases, which only dune's build takes: tools/test-run.sh $sub --targets-file FILE [build [DUNE OPTIONS...]], not $1"
      fi
      targets_splice "$@"
      set -- "${targets_spliced[@]}"
    fi
    # `fresh` is `run` over an argv of its own making (see the header and
    # fresh_argv); from here on it differs only where `_resolve` and `digest`
    # read the run's `mode`.
    if [ "$sub" = fresh ]; then
      fresh_argv "$@"
      set -- "${fresh_args[@]}"
    fi
    [ $# -gt 0 ] || set -- runtest
    select_run_cap "$@"
    # Toolchain checks gate only launches: status/wait/stop/list remain usable
    # from a shell whose opam environment is no longer active.
    select_dune
    # Cancellation is armed BEFORE the lock is taken, for every mode: from
    # here on the launcher holds state a signal must not abandon halfway (the
    # lock, then a published run). For `run` and `plan` the signal is
    # forwarded to the supervisor -- at once when there is one, and right
    # after the launch for one that arrived before; for `start` it is merely
    # deferred past the launch: the launcher is about to exit anyway, and the
    # run is MEANT to survive it.
    cancelled= sup=
    forward_cancel() {
      [ "$sub" != start ] && [ -n "$sup" ] || return 0
      # The supervisor is signalled only while it can be identified: as this
      # shell's own unreaped child before it has recorded its identity, and
      # under its recorded start token afterwards -- never by a bare pid that
      # a process may have recycled after the reaping wait.
      { [ ! -f "$run_dir/pid" ] || sup_alive "$run_dir"; } || return 0
      # Per-signal, so an interrupt records 130 and not a generic 143: INT is
      # relayed as INT (the supervisor maps it to 130); HUP relays as TERM
      # because the detached-mode supervisor deliberately ignores HUP.
      case $cancelled in
        INT) kill -INT "$sup" 2>/dev/null ;;
        *) kill -TERM "$sup" 2>/dev/null ;;
      esac
    }
    fwd_sig() { cancelled=$1; sigs_seen=$(( sigs_seen + 1 )); forward_cancel; }
    # A signal sent to the launcher's process group -- Ctrl-C or a closed
    # terminal, `kill -TERM -<pgid>` -- reaches this shell's own probe
    # children as well as this shell and the supervisor. A cat or ps it kills
    # makes sup_alive answer "gone" for a supervisor that is alive, reaping
    # its group on that same signal and about to publish the verdict; the
    # attached wait then reported "died without recording a verdict" with
    # the lock still held (gh-ocannl-1362). So a "gone" counts only from a
    # probe no trapped signal landed in: bash runs the trap before the
    # interrupted probe returns, so the count moving means ask again.
    sigs_seen=0
    sup_alive_settled() {
      local seen
      while :; do
        seen=$sigs_seen
        sup_alive "$1" && return 0
        [ "$seen" != "$sigs_seen" ] || return 1
      done
    }
    # The relay ends with relay_end, not a bare reset: where its signals were
    # pinned before an EXIT trap (relay_pinned, prepush's), the reset would
    # restore that default, and a signal after it would end this shell without
    # the EXIT trap (gh-ocannl-2332).
    relay_end() {
      if [ -n "${relay_pinned:-}" ]; then
        trap 'exit 130' INT
        trap 'exit 143' TERM
        trap 'exit 129' HUP
      else
        trap - INT TERM HUP
      fi
    }
    trap 'fwd_sig INT' INT
    trap 'fwd_sig TERM' TERM
    trap 'fwd_sig HUP' HUP
    new_run "$@"
    if [ -n "$fleet_leg_record" ]; then
      { printf '%s\n' "$fleet_leg_record" >"$run_dir/fleet-leg-run-record" &&
        if [ -n "$fleet_leg_cmd" ]; then
          printf '%s\n' "$fleet_leg_cmd" >"$run_dir/fleet-leg-command"
        elif [ "$expect" = cc ]; then
          printf '%s\n' 'non-canonical-cc-invocation' >"$run_dir/fleet-leg-ineligible"
        fi; } ||
        { rm -rf "$run_dir"; die "cannot record the fleet leg in $run_dir"; }
    fi
    if [ -n "$expect" ]; then
      printf '%s\n' "$expect" >"$run_dir/expect-backend" ||
        { rm -rf "$run_dir"; die "cannot record the expected backends in $run_dir"; }
    fi
    # A plan's directory is never published, so its chain is no launch's
    # (proc_table_perl): a shell whose words hold a plan and a run is still a
    # launch to come while the plan runs.
    if [ "$sub" = plan ]; then
      : >"$run_dir/unpublished" || { rm -rf "$run_dir"; die "cannot record the plan's metadata in $run_dir"; }
    fi
    if [ "$sub" = fresh ]; then
      { printf '%s\n' fresh >"$run_dir/mode" &&
        printf '%s\n' "${fresh_aliases[@]}" >"$run_dir/fresh-aliases"; } ||
        { rm -rf "$run_dir"; die "cannot record the fresh run's metadata in $run_dir"; }
    fi
    take_lock
    # After the supervisor exits: the report, and the run directory removed --
    # the lock went with the supervisor, so the owner pointer never names a
    # deleted directory while the lock is held (Codex review round 8).
    plan_finish() { # dune argv
      local rc
      rc=$(cat "$run_dir/exit" 2>/dev/null) || rc=
      case $rc in
        0) cat "$run_dir/plan" ;;
        142)
          echo "command: dune $*"
          echo "backends: unresolved (the cap expired while they resolved)"
          echo "slot: none -- resolving the backends used the whole cap, so run would record the cap's verdict (142) without starting dune"
          ;;
        129 | 130 | 143) ;;
        *) { echo "test-run: plan failed (exit ${rc:-unrecorded}); its log:"
             sed 's/^/  /' "$run_dir/log"; } >&2 ;;
      esac
      rm -rf "$run_dir"
      case $rc in 0 | 142) exit 0 ;; 129 | 130 | 143) exit "$rc" ;; *) exit 2 ;; esac
    }
    if [ "$sub" != plan ]; then
      publish_run || { rm -rf "$run_dir"; die "cannot publish $run_dir"; }
    fi
    # Isolate the supervisor, Dune, and child tests from the outer fleet leg's
    # receipt variables; this launcher retains its copies above.
    unset FLEET_LEG_RUN_RECORD FLEET_LEG_RECEIPT_LINK FLEET_LEG_RECEIPT_DIR
    register_fleet_leg_receipt() {
      local prev prev_qual=0 cur_qual=0 owed_sh=$runner_root/tools/owed-run.sh
      [ "$sub" = run ] && [ -n "$fleet_leg_record" ] && [ -n "$fleet_leg_receipt_link" ] || return 0
      [ -f "$run_dir/exit" ] || return 0
      if [ ! -e "$fleet_leg_receipt_link" ] && [ ! -L "$fleet_leg_receipt_link" ]; then
        ln -s "$run_dir" "$fleet_leg_receipt_link" 2>/dev/null ||
          echo "test-run: warning: cannot link fleet leg receipt $fleet_leg_receipt_link -> $run_dir" >&2
        return 0
      fi
      [ -L "$fleet_leg_receipt_link" ] || return 0
      prev=$(readlink "$fleet_leg_receipt_link" 2>/dev/null || true)
      # Only replace an earlier test-run.sh receipt from this same leg invocation.
      [ -n "$prev" ] && [ -d "$prev" ] &&
        [ "$(cat "$prev/kind" 2>/dev/null)" != linux-shell ] &&
        cmp -s "$prev/fleet-leg-run-record" <(printf '%s\n' "$fleet_leg_record") || return 0
      # Fail closed when owed-run.sh is absent so qualifies-receipt stays the sole rule.
      [ -r "$owed_sh" ] || return 0
      "${BASH:-bash}" "$owed_sh" qualifies-receipt "$prev" 2>/dev/null && prev_qual=1
      "${BASH:-bash}" "$owed_sh" qualifies-receipt "$run_dir" 2>/dev/null && cur_qual=1
      # Keep a passing clean qualifying owed receipt if a trailing run does not qualify.
      if [ "$prev_qual" = 1 ] && [ "$cur_qual" = 0 ]; then
        return 0
      fi
      rm -f "$fleet_leg_receipt_link" && ln -s "$run_dir" "$fleet_leg_receipt_link" 2>/dev/null ||
        echo "test-run: warning: cannot update fleet leg receipt $fleet_leg_receipt_link -> $run_dir" >&2
    }
    # The supervisor inherits lock fd 9 and owns the run from here: it records
    # its identity, runs its child under the cap -- first the batch's
    # resolution (`_resolve`), which then runs dune -- and publishes the
    # verdict (see supervisor_perl). Nothing about the fate of THIS shell --
    # HUP from a closed terminal, harness cancellation, a plain kill -- can
    # lose the verdict; `run` differs from `start` only in staying attached to
    # wait and digest.
    OCANNL_TOOL_TESTRUN_BG=1 OCANNL_TOOL_TESTRUN_RD=$run_dir OCANNL_TOOL_TESTRUN_OWN=$run_dir \
      OCANNL_TOOL_TESTRUN_STARTED=$run_started \
      OCANNL_TOOL_TESTRUN_RUNNER=$runner_root OCANNL_TOOL_TESTRUN_LOCK=$LOCK perl -e "$supervisor_perl" -- "$cap" \
        env "OCANNL_TOOL_TESTRUN_OWN=$run_dir" "${BASH:-bash}" "$runner_root/tools/test-run.sh" _resolve "$sub" "$cap" "$test_cap" "$DUNE" "$@" \
        </dev/null >>"$run_dir/log" 2>&1 &
    sup=$!
    # The launcher's own fd 9 copy served its purpose the moment the
    # supervisor inherited the lock's description: close it, so an attached
    # launcher never appears in a leftover census -- a concurrent stop must
    # not reap the process that is about to deliver the digest.
    exec 9>&-
    # A signal flagged before the supervisor existed is converted now.
    [ -z "$cancelled" ] || forward_cancel
    # The launch is reported only once the supervisor has recorded itself:
    # `wait last` from the very next command must find a live owner, not a
    # published run with no supervisor. Bounded. A supervisor that died first,
    # or gave up (it records a verdict for that, and dune never ran), ends
    # the wait at once; one wedged before its first write is reported after
    # a minute, with the run left to it.
    i=0
    while [ ! -s "$run_dir/pid" ] && [ ! -f "$run_dir/exit" ]; do
      kill -0 "$sup" 2>/dev/null || break
      case $(ps -o state= -p "$sup" 2>/dev/null | tr -d ' ') in Z*) break ;; esac
      i=$(( i + 1 ))
      if [ "$i" -gt 600 ]; then
        echo "test-run: the supervisor (pid $sup) has not recorded itself after 60s;" >&2
        echo "  the run is left to it: $run_dir (log: $run_dir/log)" >&2
        exit 2
      fi
      sleep 0.1
    done
    if [ ! -s "$run_dir/pid" ]; then
      # Gone, or given up, before recording itself: its verdict, if it left
      # one, says why (nothing ran); otherwise only its log can.
      wait_child "$sup" 2>/dev/null
      sup=
      relay_end
      [ "$sub" != plan ] || plan_finish "$@"
      if [ -f "$run_dir/exit" ]; then
        digest "$run_dir"
        register_fleet_leg_receipt
        exit "$digest_rc"
      fi
      echo "run died before its supervisor recorded itself: $run_dir (log: $run_dir/log)"
      exit 1
    fi
    if [ "$sub" != plan ]; then
      # The launch is reported once its first phase has resolved the batch
      # (`resolved`): its announcements then reach this terminal before dune
      # starts, and `start` prints the command dune is given. A run that ended
      # in that phase -- cancelled, or its cap spent -- has its verdict instead.
      while [ ! -f "$run_dir/resolved" ] && [ ! -f "$run_dir/exit" ] && sup_alive_settled "$run_dir"; do
        sleep 0.1
      done
      [ ! -f "$run_dir/resolved" ] || cat "$run_dir/resolved" >&2
    fi
    if [ "$sub" != start ]; then
      # Attached: wait for the supervisor -- its exit means the verdict file
      # is on disk -- a second at a time (wait_tick), so a trapped signal bash
      # held in front of the wait is still relayed within one; hence the
      # retry loop. sup_alive rather than a bare kill -0, since after the
      # supervisor is reaped its pid can be recycled and probing the number
      # alone would spin this loop on an unrelated process; settled, since a group
      # signal landing mid-probe kills the probe too (sup_alive_settled).
      while sup_alive_settled "$run_dir"; do wait_tick "$sup"; prepush_scan_alert "$run_dir"; done
      sup=
      relay_end
      [ "$sub" != plan ] || plan_finish "$@"
      if [ -f "$run_dir/exit" ]; then
        digest "$run_dir"
        register_fleet_leg_receipt
        exit "$digest_rc"
      fi
      echo "run died without recording a verdict (supervisor killed?): $run_dir"
      exit 1
    fi
    relay_end
    if [ ! -f "$run_dir/resolved" ]; then
      # Over before dune started.
      if [ -f "$run_dir/exit" ]; then
        digest "$run_dir"
        exit "$digest_rc"
      fi
      echo "run died before dune started: $run_dir (log: $run_dir/log)"
      exit 1
    fi
    disown
    echo "started: $run_dir"
    echo "  command: dune $(sed 's/ *$//' "$run_dir/cmd")"
    echo "  log:     $run_dir/log"
    echo "  check:   tools/test-run.sh status last    # from this worktree; never blocks"
    echo "  gate:    tools/test-run.sh wait last      # bounded; exits with dune's status"
    ;;
  bisect) bisect_main "$@" ;;
  _bisect_step) bisect_step "$@" ;;
  idle)
    [ $# -eq 0 ] || die "idle takes no arguments"
    # Use the same flock as run/start/repeat, including inherited holders after
    # a launcher or supervisor dies. This snapshot does not reserve the tree.
    probe_locks "$LOCK" "$PWD/.test-run.lock"
    idle_rc=$?
    case $idle_rc in
      0) ;;
      3) echo "test-run: worktree lock is held: $LOCK" >&2 ;;
      *) echo "test-run: cannot inspect worktree lock: $LOCK" >&2; idle_rc=2 ;;
    esac
    exit "$idle_rc"
    ;;
  status)
    for arg do take_run_ref "status [RUN|last]" "$arg"; done
    if [ "${query_ref:-last}" = last ]; then
      # `last` is the worktree's newest PUBLISHED run, and a launch still in
      # flight -- queued behind a slot's wait, say -- is not one yet: while
      # one is, a finished `last` is the run before it, never its answer
      # (gh-ocannl-1830; see proc_table_perl). In flight is 3, like running.
      follow_last
      if status_over "$run_dir"; then
        if [ -n "$pending_out" ]; then
          echo "queued: a launch in this worktree has not published its run yet: $(pending_report)"
          echo "  (the last published run, not that launch's: ${run_dir:-none})"
          exit 3
        fi
        if queued_unpublished "$run_dir"; then
          queued_report "$run_dir"
          exit 1
        fi
      fi
      [ -n "$run_dir" ] || resolve_run last
    else
      resolve_run "$query_ref"
    fi
    # One-shot and honest -- no sleeping in `status`. Ordered by LIVENESS,
    # never by pid-file presence: a supervisor killed after recording itself
    # must read as dead, not as running forever. The explicit `exit 0` on the
    # finished paths is the header contract: `status` reports PUBLICATION,
    # not the run's verdict, so it must not inherit whatever `digest`'s last
    # command happened to return.
    if [ -f "$run_dir/exit" ]; then
      digest "$run_dir"
      exit 0
    elif proc_alive "$run_dir/pid" "$run_dir/ptoken"; then
      prepush_scan_alert "$run_dir"
      echo "running: dune $(cat "$run_dir/cmd")  (log: $run_dir/log)"
      exit 3
    elif legacy_owner_alive "$run_dir"; then
      # A run of the previous version whose wrapper outlives its supervisor
      # to publish the verdict (or, for a repeat, its coordinator between
      # iterations): in flight, not dead.
      echo "managed, verdict pending (the previous version's wrapper is publishing): $run_dir"
      exit 3
    elif [ -f "$run_dir/exit" ]; then
      digest "$run_dir" # published between the checks above
      exit 0
    elif [ ! -f "$run_dir/pid" ] && lock_still_owned "$run_dir"; then
      # Published, but no supervisor on record, and the run holds its
      # worktree lock: the milliseconds between a launcher's publication and
      # its supervisor's first write. In flight -- the launcher is alive and
      # holding the lock -- so the running code, not the dead one.
      echo "launch in progress (supervisor not yet recorded): $run_dir"
      exit 3
    elif [ ! -f "$run_dir/pid" ]; then
      echo "launch interrupted before its supervisor started: $run_dir"
      exit 1
    else
      echo "run died without recording a verdict (killed externally?): $run_dir"
      exit 1
    fi
    ;;
  wait)
    ref=last budget=
    while [ $# -gt 0 ]; do
      case $1 in
        --timeout | --timeout=*)
          opt_value "a value" "$@"
          budget=$opt_value budget_given=1
          shift "$opt_shift"
          ;;
        *) take_run_ref "wait [RUN|last] [--timeout N]" "$1"; shift ;;
      esac
    done
    # `last` is FOLLOWED (gh-ocannl-1830; see proc_table_perl): the run it
    # names is waited for as any run is, and a verdict is the answer only
    # once no launch of this worktree is in flight -- a launch queued behind
    # a slot's wait is no run yet, and the run before it is not its answer.
    # It waits for that launch to publish, and then for the run it published;
    # a budget spent meanwhile is the timeout (124), re-issued as any is.
    follow=
    if [ "${query_ref:-$ref}" = last ]; then
      follow=1
      follow_last
      [ -n "$run_dir" ] || [ -n "$pending_out" ] || resolve_run last
    else
      resolve_run "$query_ref"
    fi
    if [ -n "${budget_given:-}" ]; then
      # Same traps --cap had: leading zeros reach bash arithmetic as octal,
      # and oversized values wrap. Gated on the option being GIVEN, so an
      # explicitly empty value ('--timeout ""' from an unset harness
      # variable) is rejected rather than silently using the default budget.
      case $budget in '' | *[!0-9]*) die "--timeout must be a nonnegative integer of seconds" ;; esac
      [ ${#budget} -le 9 ] || die "--timeout too large (max 9 digits)"
      budget=$(( 10#$budget ))
    fi
    # Bounded by construction: default budget is every capped iteration plus
    # one cleanup allowance, so a managed repeat does not time out merely
    # because `cap` is per iteration. Ordinary runs have an implicit count 1.
    # A followed `last` that binds a run published since gets that run's
    # allowance from then on, unless --timeout set the budget.
    wait_allowance() { # <run dir, empty for none>: sets allowance
      local cap wait_repeats
      cap=
      [ -z "$1" ] || cap=$(cat "$1/cap" 2>/dev/null) || cap=3600
      [ -n "$cap" ] || cap=3600
      cap=$(( 10#$cap )) # decimal, whatever an older run recorded
      wait_repeats=1
      if [ -n "$1" ] && [ "$(cat "$1/mode" 2>/dev/null)" = repeat ]; then
        wait_repeats=$(cat "$1/repeats" 2>/dev/null) || wait_repeats=1
        case $wait_repeats in '' | *[!0-9]*) wait_repeats=1 ;; esac
        wait_repeats=$(( 10#$wait_repeats ))
        [ "$wait_repeats" -gt 0 ] || wait_repeats=1
        # A direct set's build phase and plan are capped steps of their own.
        [ "$(cat "$1/direct" 2>/dev/null)" != 1 ] || wait_repeats=$(( wait_repeats + 2 ))
      fi
      allowance=$(( cap > 0 ? cap * wait_repeats + 120 : 7200 ))
    }
    if [ -z "$budget" ]; then
      wait_allowance "$run_dir"
      budget=$allowance
    fi
    waited=0 bound=$run_dir dead=
    while :; do
    while [ -n "$run_dir" ] && [ ! -f "$run_dir/exit" ] && [ "$run_dir" != "$dead" ]; do
      # Every sleep here -- the poll AND the dead-supervisor grace -- is
      # bounded by the remaining budget, so a short --timeout is honored to
      # the second rather than rounded up to an interval.
      remaining=$(( budget - waited ))
      if ! sup_alive "$run_dir"; then
        # The owner is gone: no process is left to publish. One short settle,
        # bounded like every sleep here, covers a verdict renamed into place
        # between the checks above (the supervisor writes it last, and only
        # then exits); an already-expired budget reports the documented
        # timeout.
        step=$(( remaining < 1 ? remaining : 1 ))
        [ "$step" -gt 0 ] && sleep "$step"
        waited=$(( waited + step ))
        [ -f "$run_dir/exit" ] && break
        # Re-asked after the settle: `wait last` can arrive in the
        # milliseconds between a launcher's publication and its
        # supervisor's first write, and an owner that has appeared since is
        # a running run, not a dead one.
        sup_alive "$run_dir" && continue
        # Recomputed AFTER the settle: consuming the final second must report
        # the documented timeout, not slip through on the pre-sleep value.
        [ $(( budget - waited )) -le 0 ] && { echo "wait timed out after ${budget}s: $run_dir"; exit 124; }
        # Followed, a launch in flight behind it is still to come: the dead
        # run's missing verdict is not that launch's answer either.
        [ -z "$follow" ] || { dead=$run_dir; break; }
        echo "run died without recording a verdict (killed externally?): $run_dir"
        exit 1
      fi
      [ "$remaining" -le 0 ] && { echo "wait timed out after ${budget}s: $run_dir"; exit 124; }
      prepush_scan_alert "$run_dir"
      step=$(( remaining < 5 ? remaining : 5 ))
      if [ -s "$run_dir/prepush-scans" ] &&
         { [ "$scan_alert_dir" != "$run_dir" ] || [ "$scan_alert_offset" != reported ]; }; then
        step=1
      fi
      sleep "$step"
      waited=$(( waited + step ))
    done
    [ -n "$follow" ] || break
    # A verdict, or no run yet: asked again in follow_last's order, and
    # followed to a run published since, which is waited for above.
    follow_last
    if [ "$run_dir" != "$bound" ]; then
      bound=$run_dir dead=
      if [ -z "${budget_given:-}" ]; then
        wait_allowance "$run_dir"
        budget=$(( waited + allowance ))
      fi
    fi
    [ -z "$run_dir" ] || [ -f "$run_dir/exit" ] || [ "$run_dir" = "$dead" ] || continue
    if [ -z "$pending_out" ]; then
      if queued_unpublished "$run_dir"; then
        queued_report "$run_dir"
        exit 2
      fi
      [ -n "$run_dir" ] || resolve_run last
      if [ ! -f "$run_dir/exit" ]; then
        echo "run died without recording a verdict (killed externally?): $run_dir"
        exit 1
      fi
      break
    fi
    remaining=$(( budget - waited ))
    if [ "$remaining" -le 0 ]; then
      echo "wait timed out after ${budget}s: a launch in this worktree has not published its run yet: $(pending_report)"
      echo "  (the last published run, not that launch's: ${run_dir:-none})"
      exit 124
    fi
    step=$(( remaining < 5 ? remaining : 5 ))
    sleep "$step"
    waited=$(( waited + step ))
    done
    digest "$run_dir"
    exit "$digest_rc"
    ;;
  stop)
    for arg do take_run_ref "stop [RUN|last]" "$arg"; done
    resolve_run "${query_ref:-last}"
    # Leftover recovery, shared by the finished and dead-without-verdict
    # branches. Descendants of dune may hold the run's worktree lock through
    # inherited fd 9, possibly having setsid'd out of the recorded group.
    # Everything uses the run's RECORDED worktree and state root, not the
    # caller's -- an explicit run directory may belong to another checkout,
    # or to another OCANNL_TOOL_TEST_RUNS. The gate:
    # the lock is HELD with the owner pointer naming THIS run, so whatever
    # holds it is this run's leftovers. The recorded group is signaled only
    # under a matching leader token (a recycled numeric pgid is never
    # trusted); the census of the lock's holders covers detached ones the
    # group cannot see. reap_cycle reports honestly when the lock is STILL
    # held afterwards (no lsof on this system, an lsof that did not answer,
    # or unkillable holders).
    lock_paths_of "$run_dir" || {
      # No worktree on record: nothing can attribute leftovers to this run,
      # so the leftover branches below stay closed and only the recorded
      # owner and group can be signalled.
      run_wt=$PWD run_lock= run_owner=
    }
    # The census is the supervisor's (lock_census_perl, gh-ocannl-1906): the
    # holders of the run's lock -- on Linux every process whose fdinfo shows
    # the FLOCK, elsewhere lsof's openers, bounded to 10 seconds here -- each
    # paired with the start token it carried from before the census saw it
    # until after, and before each signal the same identity check
    # (census_same): a holder that exited since the census could have had its
    # pid recycled by an unrelated process.
    lock_census() { # "PID TOKEN" per holder of the run's lock
      perl -e "$lock_census_perl"'my %h = lock_census($ARGV[0], 10); print "$_ $h{$_}\n" for keys %h' \
        "$run_lock" 2>/dev/null
    }
    reap_leftovers() { # <signal>
      local census p tok
      # Ownership rechecked at entry (and per census kill below): if the
      # lock changed hands since the caller's gate, nothing here may fire.
      lock_still_owned "$run_dir" || return 0
      if group_verified "$run_dir"; then
        kill "-$1" -- "-$(cat "$run_dir/pgid")" 2>/dev/null
      fi
      census=$(lock_census)
      while read -r p tok; do
        case $p in '' | *[!0-9]* | 0) continue ;; esac
        # Re-verified per pid immediately before the signal: the census ran
        # as one batch (an empty token: gone already). The ownership recheck
        # closes the handoff race too -- if a NEW launch acquired the lock
        # mid-reap, take_lock pointed the owner at the new run atomically
        # with acquisition, so the pointer can no longer name this run and
        # the new run's holders are never signaled.
        [ -n "$tok" ] || continue
        perl -e "$lock_census_perl"'exit(census_same(@ARGV) ? 0 : 1)' "$p" "$tok" 2>/dev/null || continue
        lock_still_owned "$run_dir" || return 0
        kill "-$1" "$p" 2>/dev/null
      done <<<"$census"
    }
    reap_cycle() { # exits 0 iff this run's hold on the lock is gone
      lock_still_owned "$run_dir" || return 0
      reap_leftovers TERM
      sleep 2
      if lock_still_owned "$run_dir"; then
        reap_leftovers KILL
        sleep 1
      fi
      ! lock_still_owned "$run_dir"
    }
    report_reap() {
      if reap_cycle; then
        echo "$1, but its leftover processes held the worktree lock; reaped them"
      else
        echo "$1, but leftover processes STILL hold $run_wt's lock" \
             "(no lsof on this system, an lsof that did not answer, or unkillable" \
             "holders); inspect with:" \
             "lsof $(printf %q "$run_lock")"
      fi
    }
    if [ -f "$run_dir/exit" ]; then
      lock_still_owned "$run_dir" && report_reap "finished"
      echo "already finished:"
      digest "$run_dir"
      exit 0
    fi
    # A stop landing in the launch window -- the run published, its
    # supervisor not yet on record -- must not read the live launcher as
    # leftovers and reap it: give the record the moment it needs, and let
    # the owner branch take the TERM. (A bounded wait, so a launch that
    # really died there still reaches the recovery below.)
    if [ ! -f "$run_dir/pid" ] && [ ! -f "$run_dir/exit" ] && lock_still_owned "$run_dir"; then
      for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
        [ -f "$run_dir/pid" ] && break
        sleep 0.1
      done
    fi
    if sup_alive "$run_dir"; then
      # The run's owner takes the TERM: the supervisor reaps dune and records
      # the cancellation; a repeat's coordinator owns the set-wide
      # cancellation bit -- killing only its current iteration's supervisor
      # would produce exit 143 and then let the outer loop launch every
      # remaining iteration while stop claimed success. For a run of the
      # previous version that coordinator is the recorded wrapper (see
      # sup_alive), and its `pid` is only the current iteration.
      # Name the run explicitly (%q-quoted): `last` may resolve to a
      # DIFFERENT run when this stop targeted an identifier from another
      # worktree's history.
      if [ "$(cat "$run_dir/mode" 2>/dev/null)" = repeat ] && legacy_owner_alive "$run_dir"; then
        kill -TERM "$(cat "$run_dir/wpid")" 2>/dev/null
        echo "sent TERM to the repeat coordinator; confirm with: tools/test-run.sh wait $(printf %q "$run_dir")"
      elif proc_alive "$run_dir/pid" "$run_dir/ptoken"; then
        kill -TERM "$(cat "$run_dir/pid")" 2>/dev/null
        if [ "$(cat "$run_dir/mode" 2>/dev/null)" = repeat ]; then
          echo "sent TERM to the repeat coordinator; confirm with: tools/test-run.sh wait $(printf %q "$run_dir")"
        else
          echo "sent TERM; confirm with: tools/test-run.sh wait $(printf %q "$run_dir")"
        fi
      else
        # The previous version's wrapper, publishing its verdict after the
        # supervisor exited: it ignores TERM by design, and there is nothing
        # left to cancel.
        echo "run is finishing (verdict publication in flight); confirm with:" \
             "tools/test-run.sh wait $(printf %q "$run_dir")"
      fi
    elif group_verified "$run_dir" &&
         pg=$(cat "$run_dir/pgid") && kill -0 -- "-$pg" 2>/dev/null; then
      # SIGKILL can remove the supervisor around a dune that survives in its
      # own recorded group -- still holding the worktree lock, beyond
      # its cap. Identity is the group LEADER's recorded start token (the
      # same mechanism as every other liveness check here); a recycled pgid
      # -- even one leading a process named dune -- fails the token and is
      # never signaled. A leaderless surviving group is refused too, the
      # conservative side: clean that up by hand. TERM gets a bounded grace,
      # then a revalidated KILL -- an orphan that ignores TERM has lost its
      # cap and would otherwise hold the worktree lock indefinitely.
      #
      # Reachability, not liveness, opens this branch, and every signal below
      # is sent on it alone: a census is a snapshot, so a child forked while it
      # was taken is missing from it, and letting that veto -- or downgrade --
      # the reap would leave the child holding the lock, or take away the TERM
      # it needed to shut down cleanly. group_alive decides only the GRACE and
      # the WORDING, which is where the phantom lived (gh-ocannl-742): a group
      # of unreaped corpses announced as a runaway dune ignoring TERM.
      kill -TERM -- "-$pg" 2>/dev/null
      # Asked AFTER the TERM, so a member the earlier census could have missed
      # is included: a grace has a point only where something can still act on
      # the signal, and corpses under a non-reaping init would otherwise cost
      # every stop two seconds.
      group_alive "$pg" && sleep 2
      if group_verified "$run_dir" && kill -0 -- "-$pg" 2>/dev/null; then
        # Something is still there. It may be running work or only unreaped
        # corpses; the KILL goes out either way, and one sentence covers both
        # because a second census can distinguish them only through a race.
        kill -KILL -- "-$pg" 2>/dev/null
        echo "orphaned process group $pg survived TERM (possibly only as" \
             "unreaped exited processes); escalated to KILL"
      else
        echo "sent TERM to the orphaned process group $pg; re-run stop to confirm"
      fi
    elif lock_still_owned "$run_dir"; then
      # Dead without a verdict, yet its leftovers still hold the worktree
      # lock (a setsid escapee outliving a killed supervisor) --
      # the same recovery as the finished branch, or later runs stay
      # refused forever.
      report_reap "run is dead without a verdict"
    else
      echo "nothing left to signal (supervisor gone; no identity-verified surviving group)"
    fi
    ;;
  list)
    # This worktree's runs, by the worktree each recorded (`wt`), and every
    # worktree's only on request: the state root is shared, so its newest run
    # is as likely a sibling checkout's, and a lookup of "the last run" by
    # position there (`ls -td`) read one (gh-ocannl-1830).
    list_all=
    case $# in
      0) ;;
      1) [ "$1" = --all ] || die "list takes no arguments but --all" ; list_all=1 ;;
      *) die "list takes no arguments but --all" ;;
    esac
    found=0
    for d in "$RUNS"/2*/; do
      [ -d "$d" ] || continue
      d=${d%/}
      [ -n "$list_all" ] || [ "$(cat "$d/wt" 2>/dev/null)" = "$PWD" ] || continue
      found=1
      if [ -f "$d/exit" ]; then state="exit $(cat "$d/exit")"
      elif sup_alive "$d"; then state=running
      else state=dead
      fi
      printf '%s  %-8s  dune %s\n' "$(basename "$d")" "$state" "$(cat "$d/cmd" 2>/dev/null)"
    done
    if [ "$found" != 1 ]; then
      if [ -n "$list_all" ]; then echo "no recorded runs in $RUNS"
      else echo "no recorded runs of this worktree in $RUNS (list --all: every worktree's)"
      fi
    fi
    ;;
  *) die "unknown subcommand: $sub (run|start|plan|repeat|fresh|bisect|status|wait|stop|recover-query|list|idle|paths|lock-status|affected|aliases|prepush)" ;;
esac
