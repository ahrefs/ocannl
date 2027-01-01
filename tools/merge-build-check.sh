#!/usr/bin/env bash
# Check a merge commit: the command `.github/ship-pr-merge-build` gives ship-pr's merge build,
# which runs it at the root of the PR head merged with master's tip, before the merge call.
# Run it by hand the same way, at the root of a checkout whose HEAD is a merge you built.
# Usage: tools/merge-build-check.sh [--plan [--base REV] | --plan-merge] [--all] | --compile-only
#        tools/merge-build-check.sh --harness-table [LOG...]
#
# HEAD is read as the merge to judge: first parent the base, second parent the PR head (the
# order `git merge` and ship-pr's `commit-tree -p <base tip> -p <head>` give). Five tiers, run in
# this order, the first failure ending the run:
#   format   always: `tools/fmt-check.sh` with its scans off (the compile tier runs them): the
#            formatter and the invalid-odoc check CI's `Formatting` job makes.
#   compile  always: `dune build @check @test/operations/scans` (about 140 s from a fresh tree
#            on mac-studio: the compile and the repository scans, which read the repository
#            itself -- dune stanzas, sources, scripts, Markdown notes and docs, goldens -- so
#            the config makes every shared path an input).
#   traced-compile  conditional (gh-ocannl-3083): `tools/traced-check.sh --build-dir
#            "$tests_dir/traced-build" @check` (every `(env_var OCANNL_LOG_LEVEL_*)` gate set to
#            9 in a scratch build directory removed on every exit, without CI's two runtime tests).
#            Selected by a closed path-only trigger: the PR's side of the merge (`MERGE_BASE..HEAD_SIDE`,
#            counting both names of a rename and a path the base side renamed by its other name too)
#            adds, edits, deletes or renames a path matching `TRACED_COMPILE_GLOBS` (`tensor/*.mli`
#            or `arrayjit/*.mli`, `*` crossing `/`, i.e., `tensor/**/*.mli` or `arrayjit/**/*.mli`).
#            Fails closed (runs) if the two-parent diff cannot be read. Deliberately NOT covered:
#            changes to `.ml` files alone (the nightly CI run still judges them), `.mli` files
#            outside `tensor/` and `arrayjit/`, parsing of OCaml types, and `--compile-only`
#            rechecks after the base has moved. Failure refuses the merge under tier name
#            `traced-compile` and prints `reproduce with: tools/traced-check.sh @check`.
#   tests    always: the per-test aliases the PR's change reaches, as the pre-push run lists them
#            (`tools/test-run.sh prepush --since MERGE_BASE..HEAD_SIDE --list --or-first-tier`:
#            affected's default list without its `slow-` and `train-` members, or the first tier
#            below, in one ask), built by `dune build -j 4`. The
#            change is read from the two REVISIONS, never from the tree, and the reach from the
#            tree: so ship-pr's build of the base alone (below) asks about the same change and
#            runs the base's own copies of those tests. Three answers run less than the list:
#              - no per-test alias reached: nothing to run, the tier passes;
#              - CROSS-CUTTING (the list is most of the suite): its first tier runs
#                (as `prepush --referenced-only`) when that is narrow and non-empty, nothing when it
#                is wide or empty. The rest is OWED, said on a line of its own: the suite is
#                longer than this build's bound, so a cross-cutting change runs it before the
#                merge on the PR's head and records that run (OWED RECORD, below), unless a live
#                cc integration loop admits the link-only tail and reached `train-` aliases
#                (INTEGRATION LOOP, below);
#              - INCOMPLETE (a changed path is UNMAPPED): what the list holds runs, and the gap
#                is OWED the same way, with every `train-` alias too: what the unmapped path
#                reaches is unknown. A mapping gap is `affected`'s to close; a record covers it
#                meanwhile;
#              - a list of more than TESTS_MAX aliases, or whose tests cost more than
#                TESTS_CPU_MAX CPU seconds by CI's record (200 and 3000, sized below): it does not
#                run, and is OWED: such a build would not fit the bound. A cross-cutting change's
#                first tier is held to the same limits.
#            Whenever the head side changed any path matching SHELL_GLOBS (`*.sh`, `tools/*.pl`,
#            `tools/*.py`, including base-side renames) reached by a sweep-driver Dune rule
#            (`affected: PATH: reached by sweep driver alias @ALIAS`),
#            those validated aliases are merged into the effective tests-tier list within
#            `TESTS_MAX` even when the ordinary list is OWED (gh-ocannl-2541): when the ordinary
#            list plus missing sweep-driver aliases exceeds either limit, the verified sweep-driver
#            aliases take priority and the ordinary list becomes OWED; if the sweep-driver aliases
#            alone exceed one, the tier fails (`tests=unread`) rather than substituting the
#            shell harness manifest for unrun Dune actions.
#            The `train-` aliases the change reaches (prepush leaves them off its list) never
#            run here: they serialize on the training lock, and a cross-cutting change reaches
#            most of them, past the bound. They are OWED too, whatever the list's answer.
#            prepush names them on anchored `test-run: prepush: train: ALIAS` stderr lines.
#            Only canonical @DIR/train-NAME operands are read; each must exist in Dune's
#            alias listing, be distinct, and agree with the printed count, else the tier fails.
#            With no names, a nonzero or missing count asks the legacy `affected
#            MERGE_BASE..HEAD_SIDE` route for count-only protocol compatibility.
#            A count must match that answer too. Other diagnostic text is not a name.
#            The merged tree ships both tools together; the base-alone comparison also runs
#            both base versions. An older base alone does not create a mixed-version case.
#   OWED RECORD  what is OWED must be recorded for the PR's head, or the tier FAILS before it
#            builds anything: `tools/owed-run.sh check HEAD_SIDE NEED...`, NEED `runtest` for
#            an OWED list, `train` for an INCOMPLETE one, each `train-` alias reached,
#            `linux:harnesses` on EVERY host OS when the change reaches every member of the
#            harness manifest (`tools/test-harnesses.sh --list`, gh-ocannl-2587: the full
#            harness tier does not fit inside the 1800 s merge-build bound, so it moves out
#            to a recorded `tools/linux-shell-leg.sh --all-harnesses` fleet leg rather than
#            running in-build, unless `--all` is passed; non-Linux host runs are never recorded
#            as `linux:harnesses`), and on non-Linux hosts (`uname -s` != Linux) the scoped
#            Linux shell leg (gh-ocannl-2414): when the head side changed any path matching
#            SHELL_GLOBS (`*.sh`, `tools/*.pl`, `tools/*.py`, including base-side renames)
#            reached by the harness census or a sweep-driver Dune rule (`affected: PATH:
#            reached by sweep driver alias @ALIAS`), each reached harness member
#            (`linux:member:<MEMBER>`, or `linux:harnesses` when the whole manifest is reached
#            or the census ask failed on a matched script) and each reached sweep-driver alias
#            (`linux:@DIR/runtest-NAME`). A merge build running on Linux satisfies a scoped
#            harness tier and scheduled sweep-driver aliases by itself; changes touching no
#            census- or sweep-reached matched script and not reaching the whole manifest owe
#            nothing new. The record is the ref
#            refs/owed-runs/<head sha> on the PR repository, fetched with a
#            bound and failing closed; tools/owed-run.sh's header is its boundary (what it
#            admits: a finished, clean, exit-0 `--expect-backend cc` run of the full suite or
#            of the `train-` aliases, a finished, clean, exit-0 `os=Linux` `tools/linux-shell-leg.sh`
#            run covering the Linux shell targets, on the head itself, or a waiver for exactly that
#            head; what it refuses: a missing, unreadable, stale, foreign, dirty, failed, non-cc,
#            non-Linux, filtered or first-tier record). The record is keyed by the head, not the merged
#            tree: a base that moved since leaves it standing (gh-ocannl-861: a green head
#            merges as it is), and a push after the run stales it. The refusal names the
#            MERGED tree, which ship-pr's build of the base alone (the base's tree, the same
#            parents, so the same change and the same record) never prints: a missing record
#            is the merge's own failure, which `--override` does not pass; a waiver is the way
#            through. A merge owing nothing reads no record and needs no network.
#            Linux shell instructions render only the selected head and the existing
#            allowlisted --all-harnesses, --harness MEMBER and --dune ALIAS operands; they
#            perform no checkout or publication. Run them in a clean detached Linux worktree
#            at that head and publish the pointer from that worktree only after the slot exits 0.
#   INTEGRATION LOOP  when a merge's verdict is CROSS-CUTTING with a complete, non-empty narrow
#            first tier selected (`cross-cutting/list/0`, so the first tier runs in this build),
#            `runtest` and canonical `@test/training/train-NAME` needs may be admitted by a live
#            `cc` integration loop statement instead of an owed-run record (gh-ocannl-2766).
#            `linux:*` needs, `slow-` aliases, backend legs, wide/empty/over-cap first tiers,
#            `INCOMPLETE` lists, over-long narrow lists and narrow changes reaching `train-`
#            aliases are untouched and never admitted by the loop. The statement is read exclusively
#            through `fleet-worker.sh execution loop-statement <owner/repo> cc <branch>` (found via
#            `tools/fleet-worker-candidates.sh`, honoring `OCANNL_TOOL_FLEET_WORKER`, bounded by
#            `FLEET_FETCH_TIMEOUT`, default 60 s); this script re-derives no raw statement parsing,
#            clock skew or parent checks. Admission is a fail-closed allowlist: exit 0 with empty
#            stderr, closed 20-key `key=value` grammar with no duplicates or empty values, matching
#            `repository` (case-insensitive), `branch` and `backend=cc`, valid 40-hex `commit` and
#            UTC `written`/`valid-until`, `cmd` matching OCANNL's full cc loop (`tools/test-run.sh
#            run ... build @runtest @train` with an explicit `cc` pin and only coverage-preserving
#            options), complete `judged-*` group (`judged-verdict=pass`, valid 40-hex `judged-sha`,
#            UTC `judged-at`, non-empty `judged-record` and `judged-box`; unjudged tips and
#            `fail`/`timeout` fail closed), and all-or-none completeness of optional `started-*`
#            and `green-*` groups. Repository comes from `OCANNL_TOOL_LOOP_REPO`, else
#            `SHIP_PR_MERGE_REPO`, else `tools/owed-run.sh url` (GitHub URL only; local paths fail
#            Base branch MUST come authoritatively from the caller (`OCANNL_TOOL_LOOP_BRANCH`, else
#            `SHIP_PR_MERGE_BASE_REF`, else in `--plan --base REV` the verified symbolic branch of
#            `REV`) AND `SHIP_PR_MERGE_REFRESH` MUST be set to `0` (first build) or `1` (moved-base
#            refresh), per the `ship-pr` contract (lukstafi/ludics#1854, lukstafi/ludics#1972).
#            `SHIP_PR_MERGE_BASE_REF` is validated with `valid_branch_name` and used whole as the
#            branch name: no remote prefix is stripped and no Git ref or `alternates` file is read
#            (an older `ship-pr` that passes `origin/master` therefore queries branch
#            `origin/master` and fails closed to `unadmitted`). For `--plan --base REV`,
#            `resolve_plan_base_to_loop_branch` resolves `REV` via `git -c
#            core.warnAmbiguousRefs=true rev-parse --symbolic-full-name --verify --quiet
#            --end-of-options` exclusively in `$root`'s own Git directory. Closed allowlist of resolved symbolic full names: `refs/heads/<branch>`
#            (a local branch or full `refs/heads/...` name) and `refs/remotes/<remote>/<branch>`
#            (a remote-tracking ref or full `refs/remotes/...` name) where `<branch>` passes
#            `valid_branch_name` and the ref matches exactly one configured remote whose GitHub URL
#            (`github_repo_of_url` allowlist: `https://github.com/`, `git@github.com:`,
#            `ssh://git@github.com/`) matches the loop repository (case-insensitive). Any ambiguous
#            revname, non-branch ref (tag, raw SHA, rev expression), unconfigured/foreign/non-GitHub
#            remote, or remote-tracking ref matching more than one configured remote (e.g. remotes
#            `a` and `a/b` for `refs/remotes/a/b/x`, refused naming all matching remotes) fails
#            closed (`base branch not identified`). Boundary (deliberately not handled): raw text
#            prefix stripping, `objects/info/alternates` lookup, SSH host-alias URLs, and other
#            consumers of `SHIP_PR_MERGE_BASE_REF`. When either variable is
#            absent or unreadable (including any older `ship-pr` checkout), loop admission fails
#            closed to `tools/owed-run.sh check` (today's rule) rather than guessing `master` from
#            commit ancestry. In `--plan-merge`, only `SHIP_PR_MERGE_REFRESH=0` prints `admitted`:
#            `SHIP_PR_MERGE_REFRESH=1` withholds the plan verdict (exit 1, no `ship-pr-merge-plan:`
#            line) so `ship-pr` falls back from `recheck --compile-only` to the full build and
#            executes the refreshed first tier (the full build accepts both `0` and `1`). The refresh
#            plans again in full (gh-ocannl-3258): what a head owes is read from the merged tree, by
#            the merged gate, so a new commit on the base can change it. Withholding on the earlier
#            plan's answer would save nothing, as the full build takes the reach this plan caches and
#            would otherwise ask for it inside its slot. No reader,
#            missing verb (exit 2), no network (exit 3), not live (exit 1) or any validation failure
#            falls back to `tools/owed-run.sh check` (today's rule). Both `--plan-merge` and the
#            full merge build read the statement afresh (never cached in the reach cache); the full
#            build's reading binds the merge, and its volatile statement details are held for
#            `finish_run` on success/standalone runs so a mid-build heartbeat cannot perturb
#            ship-pr's base-alone failure comparison.
#            A list that cannot be read at all (prepush refusing for another reason, a failed
#            or unanswered ask, a missing verdict of either list, a list both cross-cutting and
#            incomplete, of which prepush answers no first tier, a HEAD with no two sides) fails the
#            tier: nothing here guesses what to run. The tier also fails if the side paths cannot be read or
#            decoded, because the scripts needed to determine sweep-driver reach are unknown.
#   harness  always asked: the shell harnesses the PR's change reaches, of every group, the
#            members four at once (SHELL_JOBS, gh-ocannl-2002): what the scheduled `Formatting`
#            job's harness batch and the `Shell harnesses` jobs read. The change is the paths
#            the HEAD side changed since the merge base, both names of a rename, a path the
#            base side renamed counting by its other name too, scripts or not. What runs is
#            `tools/test-harnesses.sh --affected --files PATH...`, the mapping `tools/test-run.sh
#            affected --harnesses` owns, read from the merged tree. A change reaching no member runs
#            none. A change reaching EVERY member of `tools/test-harnesses.sh --list` (such as
#            `scripts/harness-support.sh` or `tools/opam-env.sh`, or a multi-file change whose
#            union covers the manifest) does not run in-build unless `--all` is passed: it owes
#            `linux:harnesses` on every host OS (gh-ocannl-2587, checked through `tools/owed-run.sh
#            check` and never admitted by the live `cc` integration loop; satisfied by
#            `tools/linux-shell-leg.sh --all-harnesses`, or a waiver). Boundary of the whole-
#            manifest outlet (closed): applies only on a two-parent merge without `--all` when
#            `ask_reach` succeeds, every unreached script (if any) is covered by the tests tier,
#            its distinct member set equals the non-empty manifest from `tools/test-harnesses.sh
#            --list`, the base side did not modify `tools/test-harnesses.sh` since the merge
#            base, and Git confirms every manifest member exists in both `HEAD` and `HEAD^2`
#            (a failed sort or Git lookup keeps the tier in-build); deliberately NOT moved out
#            of the build:
#            scoped (`--affected`) subsets (which keep running in-build), explicit `--all`,
#            merges where the base changed `tools/test-harnesses.sh` or where Git cannot confirm
#            every manifest member in both `HEAD` and `HEAD^2`, and fail-closed fallbacks
#            (one-parent HEAD, failed git read or head-path sort, quoted path, failed `ask_reach`,
#            unreadable or empty `--list`, unmarked unreached script with no covering alias, or scoped exit 2).
#            What the whole-manifest outlet leaves in the build, scoped or whole, is then held with
#            the tests tier's list to one limit, TIERS_MAX recorded seconds for the two together
#            (gh-ocannl-3269, fit_tiers below). Over it the harnesses are OWED, before anything
#            runs: `linux:member:MEMBER` for each member of a scoped tier, `linux:harnesses` for a
#            whole one. They move and not the tests because their leg is minutes, where the tests'
#            record is the full suite. Where no run on the PR's head can cover them, the base having
#            changed the harness manifest or added a member, the tests are OWED instead (`runtest`,
#            never admitted by the live loop, as no first tier runs here), all but the reached
#            sweep-driver aliases and those covering a script no harness reaches. If that still does
#            not fit, the tier fails and the merge is refused. Read where the tests list is (--plan --base REV,
#            --plan-merge, the full build), never by bare --plan. Deliberately NOT held to it: --all;
#            a whole tier whose manifest cannot be read; and the whole set a scoped run refused at
#            launch (exit 2) falls back to.
#            When an unreached script leaves a whole-manifest merge `PENDING`, bare `--plan`
#            keeps the Dune-free `PENDING` status and notes the conditional `linux:harnesses`
#            need and `--all-harnesses` command.
#            An exact `affected: SCRIPT: verified hand-run harness marker` line from the
#            successful single-path ask covers a script with empty harness reach. The checker in
#            affected-tests.sh owns the marker grammar and conflicts. Any other changed script no
#            member reaches leaves the tier PENDING until the tests tier's
#            list is read (gh-ocannl-2304, gh-ocannl-2541): it counts as covered when an alias of
#            the effective list the tests tier runs here (including validated sweep-driver aliases
#            scheduled on an OWED ordinary list) names it as a dependency, as an exact
#            `affected: SCRIPT: named as a dependency by the rule of ALIAS` line of the ask that
#            goes with that list says
#            (tools/affected-tests.sh's "Literal dependencies": one rule of the alias names its
#            path, and dune reads it as a File of that rule). Every such script covered, the tier
#            narrows to what the paths reach, nothing when that is no member; any one not covered
#            runs the whole tier. Until 2026-11-13 this was a shell tier that ran only when BOTH
#            sides changed a script, the `--shell` group alone: remote CI read a PR's own change
#            then, and this build only the clash of two.
# The harness tier's scope is a fail-closed allowlist: it narrows only when HEAD is a two-parent
# merge, its merge base and both sides' changes were read, git listed every changed path
# unquoted, the head paths sorted successfully, each changed path matching SHELL_GLOBS
# (`*.sh`, `tools/*.pl`, `tools/*.py`; case-sensitive, `*` crossing `/`; `.pl`/`.py` outside `tools/` and OCaml sources are
# deliberately not matched), asked alone, reaches a member, has a verified marker, or is
# covered (above: named as a dependency by an alias in the effective list the tests tier runs here,
# read whole-line from that ask), and the ask for all the paths answers. Anything else -- a one-parent
# HEAD, a failed git read or head-path sort, a path git had to quote, an ask that fails (test-harnesses.sh refuses a
# line of `affected --harnesses` it does not recognize, a path reading as an option, a failed
# `affected`), an unmarked script no member reaches and no alias run here names (one an alias outside the
# effective list names, a non-sweep alias on an OWED list, a glob or source-tree read), or a scoped
# run refused before any member started (exit 2) -- selects the whole harness tier, every group,
# when the tests tier passes. A script is asked alone because a reach the other paths make up
# for would hide one nothing maps. Coverage
# is no claim that the alias drives every path through the script: it is the dune file's own
# statement that the alias's rule depends on it, and the tests tier ran that alias green.
# The shared-red comparison (ship-pr's build of the base alone) stays like with like: that build
# carries the merge's two parents on the base's tree, so it reads the same two sides here, asks
# about the same change and narrows to the same paths, the reach read from the base's text. A
# reach the two trees answer differently prints lines the base's log lacks, which ship-pr reads
# as the merge's own failure: a refusal, never a red waved through as shared. So what this
# script prints of a failed ship-pr run is the same for the same failure: the timing summary
# is emitted at exit only on success or on a standalone run (gh-ocannl-1950, gh-ocannl-2433).
# The summary reports whole seconds for each completed tier and each finished harness member.
# It covers the tests tier's alias and record reads and the harness tier's scoped attempt and
# fallback. Initial git and harness selection, toolchain setup and timeout kills are outside it.
# Use ordinary successful runs to re-measure the tiers when the harness set or per-alias cost
# grows. The tests tier prints neither its list nor a count (a PR that adds a test lists one
# alias more than the base alone does); `--plan` shows the command that lists it.
# The coverage is read the same way: from the tree's own ask, and the alias it names is printed (a
# dune file the PR changed can name a script the base's does not, a difference that refuses). --all
# runs the whole local harness tier whatever HEAD is, while still reading both sides' changed paths
# on a two-parent merge so --all cannot bypass the owed Linux shell leg on non-Linux hosts. --plan alone prints the tier selection for HEAD
# without asking Dune or reading records, a PENDING tier as such. On a branch, --plan --base REV
# reads the locally resolved base tip (fetch first to refresh a remote-tracking ref) and committed
# HEAD. It asks the tests tier on their candidate merge in a scratch checkout outside the
# repository, with parents in ship-pr's order. The caller's index and working files are ignored and
# its refs stay untouched. The merged copy of this script handles the `--plan-merge` query, so
# changes the base brought to the gate apply too. It runs Dune queries and reads the head's owed-run
# record when there is a need.
# Only the record check's exit status (and, for eligible CROSS-CUTTING narrow-first-tier needs,
# the live integration-loop admission check) decides the plan verdict (no prose of `owed-run.sh` is
# parsed): `merged_plan` (`--plan-merge`, configured as `.github/ship-pr-merge-build`'s `plan` and
# called by `--plan --base REV`) prints exactly one `ship-pr-merge-plan:` line beside its
# `owed-run needs:` line: `nothing-owed` when nothing is owed, `admitted <needs>` (naming the live
# loop statement's `loop`, `commit` and `valid-until` when admitted by the loop) when every owed
# need is admitted, or `unadmitted <unadmitted-needs>` when `tools/owed-run.sh check` exits 1 with
# output (definitive record refusal: missing, foreign, invalid or uncovered). Transport-unreadable
# (exit 3 from `tools/owed-run.sh check`), a diagnostics-file setup/read error, an empty-output exit
# 1, any other `owed-run.sh` status (usage or execution failure), or an unreadable tests tier fails
# the plan query (exit 1) with no verdict line, so ship-pr treats it as no verdict and falls back to
# the build (which remains fail-closed on any nonzero `owed-run.sh` status). `--plan` alone does not
# ask Dune or read records and prints no verdict line. A plan makes no build or readiness verdict
# and writes no record. A conflict or an unreadable plan fails the query.
# For display, read only the anchored, printable `affected: CROSS-CUTTING reason:` and
# `affected: comment-only reason:` lines from the full-list ask. A missing, duplicate or malformed
# reason contributes nothing. The status, verdict and selected alias list still come from
# prepush, including its comment-only selection. The compile tier always includes scans.
# --compile-only runs the existing Dune setup and the compile tier alone (`dune build --root .
# @check @test/operations/scans` at the root of the merged tree), with the same command contract,
# timing summary policy and exit statuses as the full run, skipping format, traced-compile, tests,
# owed-run record reads and harnesses. Configured as `.github/ship-pr-merge-build`'s `recheck` for
# a moved-base refresh (ship-pr re-runs `plan` before `recheck`, advisory on no-verdict fallback).
# Cannot be combined with `--plan`, `--plan-merge`, `--base` or `--all` (exit 2).
#
# --harness-table builds nothing and prints the rows of HARNESS_SECONDS anew, to paste over the old
# ones: each manifest member's median over its last five whole runs, newest log file first. A member
# no log ran whole keeps its row, or stays without one, and stderr names it. It reads the LOGs named,
# or else each `build.log` ship-pr kept on this box (under its state directory's `merge-builds/logs`)
# that has a line `merge-build-check: harness tier passed in Ns`. The one form it reads is the end of
# a passing build's output, as finish_run writes it: `merge-build-check: passed`, then only
# `merge-build-check: ` lines, the last of them that harness tier line, then to the end of the file
# one or more `HARNESS MEMBER [--only 'ERE'] finished in Ns (exit 0)` lines. A log read that ends in
# anything else is refused (exit 2), with no row printed. Timings of `--only` runs are not used.
#
# Test-reach cache (gh-ocannl-2488): successful `read_tests` answers (the test alias list, verdict,
# owed flags/reasons, training/Linux reach needs, sweep-driver aliases, display reason lines, and literal-
# dependency coverage lines) may be reused across `--plan --base`, `--plan-merge` and full merge
# builds for the same clean merge candidate and Dune inputs. Failures (`tests=unread`), owed-run
# record checks (`tools/owed-run.sh check`), builds and harnesses are never cached: the published
# owed-run record is always checked afresh.
# Cache location: `OCANNL_TOOL_MERGE_BUILD_REACH_CACHE` when set (`""`, `off` or `0` disables
# caching; a relative path resolves against the caller's initial working directory), otherwise
# `$XDG_CACHE_HOME/ocannl/merge-build-reach` (when `XDG_CACHE_HOME` is absolute) or
# `$HOME/.cache/ocannl/merge-build-reach` (when `HOME` is absolute); disabled if neither is set.
# Cache-key allowlist (fail-closed): schema version (`merge-build-reach-v3`), `TESTS_MAX`, two-
# parent `HEAD` (`HEAD^1`, `HEAD^2`, no `HEAD^3`), `merge-base`, `HEAD^{tree}`, clean working tree
# (`git status --porcelain -z --untracked-files=normal` empty and `git ls-files -v -z` showing only
# `H ` entries so `assume-unchanged`/`skip-worktree` and dirty/untracked files bypass both read
# and write), hashes of all gitignored non-directory files that `affected-tests.sh` copies into its
# probe (regular readable files only; any symlink or non-regular ignored file bypasses the cache),
# `uname -s`/`uname -m`, resolved `dune` and `ocamlc` executables (`realpath`, stat metadata, plus
# content hash when `<= 65536` bytes), active opam switch state (`.opam-switch/{switch-state,
# switch-config,environment}` and content hashes of `lib` `dune-package`/`META`/`META.*` and
# `findlib.conf`), `OCAMLPATH` and `findlib.conf` `path` package metadata hashes, `OCAMLFIND_CONF`,
# `DUNE_WORKSPACE` and user Dune config (`${XDG_CONFIG_HOME:-$HOME/.config}/dune/config`) file
# contents, relevant environment variables (`DUNE_*` excluding `DUNE_BUILD_DIR`, `DUNE_ROOT`,
# `DUNE_TRACE` and `DUNE_CACHE*`; `OCANNL_*` excluding `OCANNL_TOOL_*`, plus
# `OCANNL_TOOL_AFFECTED_PROBE` and `OCANNL_TOOL_AFFECTED_ARGS`; `OPAM_SWITCH_PREFIX`, `OPAMSWITCH`,
# `OPAMROOT`, `OCAMLFIND_CONF`, `OCAMLPATH`, `CAML_LD_LIBRARY_PATH`, `OCAMLPARAM`, `INSIDE_DUNE`),
# and `select_tiers`'s Linux-scope inputs (`linux_scope_err`, `linux_harness_all`, `scripts`,
# `renamed_scripts`, `linux_harness_members`).
# Storage boundary: keys are revalidated after `read_tests` completes so mid-query mutations never
# publish under a stale key. Entries are written atomically (`0600`) as `reach-<key>.v1` (via
# `.ocannl-reach-tmp.<key>.<pid>.<6-digits>` staging files) with an embedded key and `end` trailer;
# retention prunes only owner-matching files in those two exact shapes. Symlinks, wrong ownership,
# group/world-writable files, malformed entries, key mismatches or unwritable cache directories are
# treated as cache misses / skipped writes and never fail a run.
# On `--plan-merge`/`--plan --base`, a cache hit prints `merge-build-check: tests plan: reused cached reach`;
# on full merge builds, live output up to `passed` is unchanged for ship-pr's base-alone log
# comparison, and `merge-build-check: tests reach: reused cached result` joins the exit summary.
#
# Switch: before a full build, a --compile-only one or a --plan-merge query, tools/switch-floors.pl
# compares the version floors and the pins the merged tree declares with the active opam switch
# (gh-ocannl-2611, gh-ocannl-3208). A package below its floor or behind its pin ends the run (exit 1,
# a plan with no verdict line) with a line naming it, what the switch has and what the tree needs.
# Its header is the boundary.
#
# Toolchain: a non-interactive shell can lack the profile that puts the opam switch on PATH
# (on mac-studio `zsh -c` resolves opam but not dune). When `dune` does not resolve, this sources
# tools/opam-env.sh, first adding Homebrew's prefix when `opam` does not resolve either.
#
# Exit status: 0 every selected tier passed (or the plan answered, even if a record is unadmitted),
# 1 a tier failed or the plan could not be read, including a merge conflict or record-check error;
# 2 a usage error.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462): with neither LANG
# nor LC_ALL set (e.g. macOS Terminal/SSH with only LC_CTYPE=UTF-8), Homebrew Bash's libintl
# calls CoreFoundation's preferred-languages lookup when tearing down a temporary or local
# locale assignment, which segfaults inside a forked subshell or under concurrent runs.
# LANG=C matches unset LANG in POSIX while letting caller-set categories (LC_CTYPE) win.
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
caller_pwd=$(pwd -P) || exit 2
self_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH= cd -- "$self_dir/.." && pwd) || exit 2
me=merge-build-check
plan=0 all=0 plan_base= plan_merge=0 compile_only=0 harness_table=0
if [ "${1:-}" = --harness-table ]; then
  harness_table=1
  shift
  for arg do
    [ -f "$arg" ] && [ -r "$arg" ] && [ -s "$arg" ] || {
      echo "$me: --harness-table: no log file '$arg', or an empty one" >&2
      exit 2
    }
  done
fi
while [ "$harness_table" = 0 ] && [ $# -gt 0 ]; do
  case $1 in
    --plan) plan=1 ;;
    --plan-merge) plan_merge=1 ;;
    --compile-only) compile_only=1 ;;
    --base)
      if [ -z "${2:-}" ] || [ -n "$plan_base" ]; then
        echo "$me: --base requires one revision" >&2; exit 2
      fi
      plan_base=$2
      shift ;;
    --all) all=1 ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "$me: unknown argument '$1'" >&2; exit 2 ;;
  esac
  shift
done
if [ "$compile_only" = 1 ] &&
   { [ "$plan" = 1 ] || [ "$plan_merge" = 1 ] || [ -n "$plan_base" ] || [ "$all" = 1 ]; }; then
  echo "$me: --compile-only cannot be combined with --plan, --plan-merge, --base or --all" >&2
  exit 2
fi
[ -z "$plan_base" ] || { [ "$plan" = 1 ] && [ "$plan_merge" = 0 ]; } ||
  { echo "$me: --base requires --plan" >&2; exit 2; }
# Closed allowlist of script globs held to the harness-tier fail-closed rule and the non-Linux
# Linux-shell gate (gh-ocannl-2414, gh-ocannl-2971): case-sensitive, `*` crossing `/`.
# `.pl`/`.py` outside `tools/` (e.g. `benchmarks/`, `docs/`, `test/`) and OCaml sources are
# deliberately excluded. `tools/merge-build-replay.py` parses this single-line array directly,
# and `tools/merge-build-check-linux-scripts.pl` receives it on argv.
SHELL_GLOBS=('*.sh' 'tools/*.pl' 'tools/*.py')
switch_why="the active switch does not meet the merged tree's version floors (above); nothing built"

# matches_any_glob PATH GLOB... sets `matched_glob` to the first pattern matching PATH.
matches_any_glob() {
  local p=$1 g
  shift
  matched_glob=
  for g do
    # shellcheck disable=SC2254 # g is an intentional glob pattern from the caller's allowlist
    case $p in
      $g) matched_glob=$g; return 0 ;;
    esac
  done
  return 1
}
# Closed allowlist of interface globs selecting the traced-compile tier (gh-ocannl-3083):
# case-sensitive, `*` crossing `/`, matching `tensor/**/*.mli`, `arrayjit/**/*.mli` and `context/**/*.mli`.
# Reads paths only (no parsing of types); `.ml` files alone and `.mli` files outside these
# roots are deliberately excluded.
TRACED_COMPILE_GLOBS=('tensor/*.mli' 'arrayjit/*.mli' 'context/*.mli')
host_os=$(uname -s 2>/dev/null || echo unknown)
host_arch=$(uname -m 2>/dev/null || echo unknown)
# The harness tier's members run this many at once (tools/test-harnesses.sh --jobs): the width
# of the `-j 4` build the slot this runs in is sized for, and what the bound was measured at.
SHELL_JOBS=4
# The tests tier's build width: the same `-j 4`.
TEST_JOBS=4
# The longest list the tests tier builds. Sized on 2026-11-13 from a fresh clone at `-j 4`: the
# 411 aliases of `arrayjit/lib/low_level.ml`'s first tier, the widest list `affected` still calls
# narrow, took 661 s on mac-studio and 731 s on minix-amd-linux, about 1.7 s an alias, which alone
# is most of a 30-minute bound. 200 aliases is under six minutes, and a longer list is OWED.
TESTS_MAX=200
# The most recorded CPU seconds that list may cost (`tools/ci-shard.sh cost`, CI's own table): the
# count hides the few members that take minutes, and 172 aliases overran the bound (gh-ocannl-3194).
# Over the kept uncached batches of 100 to 301 aliases on tuf-amd-linux (16 threads), a list took
# 0.8 to 1.0 times cost / TEST_JOBS seconds on an ordinarily loaded box, and 1.6 times at load 20
# to 60. So 3000 is about 750 s, and 1215 s at that load. TIERS_MAX holds what the harness tier
# may add to it.
TESTS_CPU_MAX=3000
# The most seconds the tests and harness tiers may take together by their records: the 1800 s bound
# of .github/ship-pr-merge-build less 600 s for the format, compile and traced-compile tiers, which
# took 272 to 582 s in 41 of the 42 passing builds tuf-amd-linux kept from 2026-12-30 to 2027-01-01,
# and 671 s in the last (gh-ocannl-3269). Either tier fits alone: a tests tier at TESTS_CPU_MAX is
# 750 s, the whole manifest 970 s.
TIERS_MAX=1200
# Each harness member's seconds, as `tools/merge-build-check.sh --harness-table` prints them: the
# median of its last five whole runs in the merge builds kept on tuf-amd-linux on 2027-01-01, four at
# once on a shared box (CI's for one no build had run). A member is keyed by its file name without
# `test-` and `.sh`, never by its path, which tools/affected-tests.sh would read as a dependency. A
# member with no row counts as HARNESS_DEFAULT. A run of some of its legs (`--only`) counts as half
# the member, rounded up: it took 26% of the row on average in the seven tiers of 14 members or more
# since gh-ocannl-3283 made three members faster, and only members under 40 s took much over half.
# For those tiers, whose logs are among the ones the rows come from, harness_seconds answers 0.92 to
# 1.11 times the seconds the tier took, and 0.95 to 1.29 with --only runs counted whole. One long
# member can miss by more: gh1253-cells ran from 93 to 326 s.
HARNESS_DEFAULT=60
HARNESS_SECONDS='
harness-support 3  process-group 32  test-harnesses 197  real-dune-registrations 83
harness-legs-alone 20  pin-revisions 2  test-run-stop 34  test-run-options 52  test-run-aliases 89
test-run-prepush 111  test-run-digest 77  test-run-actions 79  test-run-repeat 138
test-run-width 91  test-run-devices 89  test-run-cancel 77  test-run-lifecycle 145  test-run-last 82
test-run-queued 81  test-run-roots 62  test-run-subject 61  test-run-bisect 104  mutation-run 198
setup-ocaml-env 31  windows-leg 0  windows-opam-cache 1  isolated-apt 1  ci-times 0  ci-durations 2
ci-shard 10  action-durations 2  apt_fallback 5  ci_matrix 27  machine-verify 123
merge-build-check-scope 29  merge-build-check-plan 27  merge-build-check-owed 47
merge-build-check-linux 27  merge-build-check-loop 18  merge-build-check-compile 8  owed-run-tty 3
leg-run-report 1  leg-plan 1  leg-fail-lines 0  merge-build-replay 4  row-solver-diff 5
row-trace-compact 2  compare-bounded-outcomes 1  device-memory-load 11  refusal-manifest-sync 2
switch-floors 5  gh1133-cells 1  gh1253-cells 135  gh834-cells 3  check-box 30  box-gate 6
fmt-check 3  typecheck-scan-cases 38  ppx-output-diff 26  draw-pins-diff 6  build-scratch-probe 11
codegen-corpus-diff 61  tuner-trace-parity 45  promote 3  promotion-record 16
affected-tests-repository 12  affected-tests-harness 77  affected-tests-sources 9
affected-tests-probe-controls 117  affected-tests-probe 262  affected-tests-runner 132
affected-tests-reader 93  affected-tests-backends 60  ci-failed-rules 2
'

# read_side SIDE FROM TO sets side_names (every path the diff names, both names of a rename, one per
# line) and side_pairs (each rename as OLD<TAB>NEW, one per line). Status 1: git did not answer,
# and side_err names SIDE and git's status; 3: git quoted a path, which this does not decode.
read_side() {
  local out st a b
  out=$(git -C "$root" -c core.quotePath=false diff -M --name-status "$2" "$3") || {
    side_err="could not read the paths the $1 side changed (git diff exit $?)"
    return 1
  }
  side_names= side_pairs=
  while IFS=$'\t' read -r st a b; do
    [ -n "$st" ] || continue
    case $a in '"'*) return 3 ;; esac
    case $b in '"'*) return 3 ;; esac
    case $st in
      R*) side_names+=$a$'\n'$b$'\n' side_pairs+=$a$'\t'$b$'\n' ;;
      *) side_names+=$a$'\n' ;;
    esac
  done <<EOF
$out
EOF
}

# read_linux_scripts_nul MB BASE HEAD: NUL-delimited fallback used when read_side hits a quoted
# path (rc=3), so Linux shell scope never falsely blocks non-shell changes and stays satisfiable
# for shell changes (gh-ocannl-2414). A failure returns the helper's own status.
read_linux_scripts_nul() {
  local out tag p line m rc=0
  out=$(perl -- "$self_dir/merge-build-check-linux-scripts.pl" "$root" "$1" "$2" "$3" "${SHELL_GLOBS[@]}") || return
  while IFS=$'\t' read -r tag p; do
    [ -n "$tag" ] || continue
    case $tag in
      UNASKABLE) linux_harness_all=1 ;;
      HEAD) scripts+=("$p") ;;
      RENAME) scripts+=("$p"); renamed_scripts+=("$p") ;;
    esac
  done <<EOF
$out
EOF
  for p in ${scripts[@]+"${scripts[@]}"}; do
    ask_reach "$p" || { linux_harness_all=1; break; }
    if [ -n "$reach" ]; then
      while IFS= read -r line; do
        [ -n "$line" ] || continue
        m=${line%% *}
        linux_harness_members+=("$m")
      done <<EOF
$reach
EOF
    fi
  done
}

# read_traced_paths_nul MB BASE HEAD: NUL-delimited fallback used when read_side hits a quoted
# path (rc=3), reusing merge-build-check-linux-scripts.pl with TRACED_COMPILE_GLOBS so a quoted
# non-interface path does not falsely trigger traced-compile while a matching path (quoted or
# clean, including renames) selects it. A failure returns the helper's own status.
read_traced_paths_nul() {
  local out tag p matched_glob=
  out=$(perl -- "$self_dir/merge-build-check-linux-scripts.pl" "$root" "$1" "$2" "$3" "${TRACED_COMPILE_GLOBS[@]}") || return
  traced_compile=0
  traced_why="no path the head side changed matches ${TRACED_COMPILE_GLOBS[*]}, by either name of a rename"
  while IFS=$'\t' read -r tag p; do
    [ -n "$tag" ] || continue
    case $tag in
      HEAD)
        matches_any_glob "$p" "${TRACED_COMPILE_GLOBS[@]}" || matched_glob="${TRACED_COMPILE_GLOBS[*]}"
        traced_compile=1
        traced_why="$p matches $matched_glob"
        return 0 ;;
      RENAME)
        matches_any_glob "$p" "${TRACED_COMPILE_GLOBS[@]}" || matched_glob="${TRACED_COMPILE_GLOBS[*]}"
        traced_compile=1
        traced_why="renamed path $p matches $matched_glob"
        return 0 ;;
      UNASKABLE)
        matches_any_glob "$p" "${TRACED_COMPILE_GLOBS[@]}" || matched_glob="${TRACED_COMPILE_GLOBS[*]}"
        traced_compile=1
        if [ -n "$p" ]; then
          traced_why="quoted path $p matches $matched_glob"
        else
          traced_why="a quoted path matched ${TRACED_COMPILE_GLOBS[*]}"
        fi
        return 0 ;;
    esac
  done <<EOF
$out
EOF
}

# ask_reach PATH... sets `reach`, the commands of the harness members PATH reaches, one per line.
# It fails when the ask does, showing the ask's stderr; `--list` takes no slot and runs nothing.
ask_reach() {
  local rc=0
  reach=$("${BASH:-bash}" "$root/tools/test-harnesses.sh" --affected --list --files "$@" \
    2>"$tests_dir/harness-ask" </dev/null) || rc=$?
  [ "$rc" = 0 ] || cat "$tests_dir/harness-ask" >&2
  return "$rc"
}

# reaches_whole_manifest REACH_TEXT: true when REACH_TEXT's distinct member paths (the first
# whitespace-delimited token of each non-empty line) exactly equal the non-empty sorted manifest
# from `tools/test-harnesses.sh --list`. Fails closed (returns 1) if `--list` fails or is empty.
reaches_whole_manifest() {
  local reach_text=$1 manifest_all sorted_m sorted_r
  [ -n "$reach_text" ] || return 1
  manifest_all=$("${BASH:-bash}" "$root/tools/test-harnesses.sh" --list </dev/null) || return 1
  [ -n "$manifest_all" ] || return 1
  sorted_m=$(printf '%s\n' "$manifest_all" | awk 'NF { print $0 }' | env LC_ALL=C sort -u) || return 1
  sorted_r=$(printf '%s\n' "$reach_text" | awk 'NF { print $1 }' | env LC_ALL=C sort -u) || return 1
  [ -n "$sorted_m" ] && [ "$sorted_r" = "$sorted_m" ]
}

# head_manifest_covers_merged REACH_TEXT: true when `$head`'s manifest covers every member in
# REACH_TEXT — specifically, the base side did not modify `tools/test-harnesses.sh` since `$mb`
# and Git confirms every manifest member exists in both `HEAD` and `$head` (gh-ocannl-2587). Any
# failed sort or Git lookup fails closed and keeps the merged-tree harness tier in-build.
head_manifest_covers_merged() {
  local reach_text=$1 members m
  [ -n "$mb" ] && [ -n "$base" ] && [ -n "$head" ] || return 1
  git -C "$root" diff --quiet "$mb" "$base" -- tools/test-harnesses.sh || return 1
  members=$(printf '%s\n' "$reach_text" | awk 'NF { print $1 }' | env LC_ALL=C sort -u) || return 1
  while IFS= read -r m; do
    [ -n "$m" ] || continue
    git -C "$root" cat-file -e "HEAD:$m" 2>/dev/null || return 1
    git -C "$root" cat-file -e "$head:$m" 2>/dev/null || return 1
  done <<EOF
$members
EOF
  return 0
}

# owe_whole_manifest [SUFFIX]: transitions the harness tier to OWED (linux:harnesses) when
# `all=0`, `reach` covers every member of `tools/test-harnesses.sh --list`, and
# `head_manifest_covers_merged` holds. Returns 0 on transition, 1 otherwise.
owe_whole_manifest() {
  [ "$all" = 0 ] && reaches_whole_manifest "$reach" && head_manifest_covers_merged "$reach" || return 1
  harness=0 scoped=0 pending=0 harness_owed=1
  why="the $n_paths path(s) the head side changed reach every member of the harness manifest${1:-}, so it does not run here"
  harness_owed_why="the change reaches every member of the harness manifest, so the full harness tier does not run in this build"
}

# scope_tier narrows the tier to what `asked` reaches (`scoped` 1, `reach` its commands, empty
# when they reach no member), marks `whole_manifest_reached` 1 when `reach` covers every member
# of `tools/test-harnesses.sh --list` with no unreached script pending, or says in `scope_why` why
# the whole tier runs. `scripts` is every asked path matching SHELL_GLOBS: a reach the others make
# up for would hide one nothing maps, so each is asked alone.
# A script no member reaches leaves the tier PENDING (`pending` 1, the scripts in `unreached`)
# unless the ask verifies a hand-run marker. cover_tier settles PENDING once the tests tier is read.
scope_tier() {
  local s rc line m
  for s in ${scripts[@]+"${scripts[@]}"}; do
    ask_reach "$s" || {
      rc=$?
      linux_harness_all=1
      scope_why="what $s reaches could not be asked (test-harnesses.sh exit $rc)"
      return
    }
    if [ -n "$reach" ]; then
      while IFS= read -r line; do
        [ -n "$line" ] || continue
        m=${line%% *}
        linux_harness_members+=("$m")
      done <<EOF
$reach
EOF
    elif ! grep -qxF -- "affected: $s: verified hand-run harness marker" "$tests_dir/harness-ask"; then
      unreached+=("$s")
    fi
  done
  ask_reach "${asked[@]}" || {
    rc=$?
    scope_why="what the paths the head side changed reach could not be asked (test-harnesses.sh exit $rc)"
    return
  }
  if [ ${#unreached[@]} -gt 0 ]; then
    pending=1
  elif reaches_whole_manifest "$reach"; then
    whole_manifest_reached=1
  else
    scoped=1
  fi
}

# narrowed [SUFFIX] sets `harness` and `why` for a tier narrowed to `reach`.
narrowed() {
  if [ -z "$reach" ]; then
    harness=0 why="the $n_paths path(s) the head side changed reach no harness${1:-}"
  else
    why="scoped to what the $n_paths path(s) the head side changed reach${1:-}:"
  fi
}

# cover_tier settles a PENDING tier from the tests tier's answer (read_tests): a script no member
# reaches is covered by an alias of the effective list this build runs ($tests_dir/list, including
# validated sweep-driver aliases scheduled on an OWED ordinary list) whose rule names that script
# as a dependency, as one exact line `affected: SCRIPT: named as a dependency by the rule of ALIAS`
# of the ask that goes with the list says (tools/affected-tests.sh, "Literal dependencies"). Every
# unreached script covered, the tier narrows to what the paths reach; one not covered, or no list
# run here, leaves it whole. `covered` holds SCRIPT<TAB>ALIAS lines for show_cover.
cover_tier() {
  local s a f found
  covered=
  [ "$pending" = 1 ] || return 0
  pending=0
  if [ "$tests" != list ] && [ ! -s "$tests_dir/list" ]; then
    why="whole -- no harness reaches ${unreached[0]}, and the tests tier runs no list here to cover it"
    return
  fi
  f=$tests_dir/ask
  for s in "${unreached[@]}"; do
    found=
    while IFS= read -r a; do
      [ -n "$a" ] || continue
      if grep -qxF -- "affected: $s: named as a dependency by the rule of $a" "$f"; then found=$a; break; fi
    done <"$tests_dir/list"
    if [ -z "$found" ]; then
      why="whole -- no harness reaches $s, and no alias the tests tier runs names it as a dependency"
      return
    fi
    covered+=$s$'\t'$found$'\n'
  done
  if owe_whole_manifest ' beyond the aliases the tests tier runs'; then
    return
  fi
  scoped=1
  narrowed ' beyond the aliases the tests tier runs'
}

# The key HARNESS_SECONDS gives a member, from its path.
HARNESS_KEY='function key(path) {
  sub(/^.*\//, "", path); sub(/^test-/, "", path); sub(/[.]sh$/, "", path)
  return path
}'

# harness_seconds prints the seconds the harness tier takes to run the member commands on stdin, one
# a line, by HARNESS_SECONDS, half of it under --only: SHELL_JOBS at once, each started in turn when one ends, as
# tools/test-harnesses.sh starts them, so one long member counts whole.
harness_seconds() {
  table=$HARNESS_SECONDS awk -v light="$HARNESS_DEFAULT" -v jobs="$SHELL_JOBS" "$HARNESS_KEY"'
    BEGIN {
      n = split(ENVIRON["table"], f)
      for (i = 1; i < n; i += 2) seconds[f[i]] = f[i + 1]
    }
    NF == 0 { next }
    {
      member = key($1)
      cost = (member in seconds) ? seconds[member] : light
      if ($2 == "--only") cost = int((cost + 1) / 2)
      lane = 1
      for (i = 2; i <= jobs; i++) if (busy[i] + 0 < busy[lane] + 0) lane = i
      busy[lane] += cost
      if (busy[lane] > end) end = busy[lane]
    }
    END { print end + 0 }
  '
}

# print_harness_table [LOG...] answers --harness-table (the header has the log's form).
print_harness_table() {
  local kept log members logs=() newest=()
  members=$("${BASH:-bash}" "$root/tools/test-harnesses.sh" --list </dev/null) && [ -n "$members" ] || {
    echo "$me: --harness-table: the harness manifest could not be read" >&2
    return 1
  }
  if [ $# = 0 ]; then
    kept=${SHIP_PR_STATE_DIR:-${XDG_STATE_HOME:-${HOME:-}/.local/state}/ship-pr}/merge-builds/logs
    while IFS= read -r log; do logs+=("$log"); done < <(
      find "$kept" -name build.log -type f \
        -exec grep -lE "^$me: harness tier passed in [0-9]+s\$" {} + </dev/null)
    [ ${#logs[@]} -gt 0 ] || { echo "$me: --harness-table: no log under $kept timed a harness tier" >&2; return 1; }
    set -- "${logs[@]}"
  fi
  while IFS= read -r log; do
    # awk takes a relative operand with a `=` in it for an assignment.
    case $log in /*) ;; *) log=./$log ;; esac
    newest+=("$log")
  done < <(ls -t -- "$@")
  [ ${#newest[@]} = $# ] || { echo "$me: --harness-table: the logs could not be ordered by time" >&2; return 1; }
  members=$members table=$HARNESS_SECONDS env LC_ALL=C awk -v me="$me" "$HARNESS_KEY"'
    # Only the closing block is taken: a harness may have printed one like it.
    function end_log(    i) {
      if (log_name == "") return
      if (state == 2 && n > 0) {
        for (i = 1; i <= n; i++)
          if (member_of[i] != "" && runs[member_of[i]]++ < 5)
            times[member_of[i]] = times[member_of[i]] " " seconds_of[i]
        return
      }
      printf "%s: --harness-table: %s does not end in the timings of a passing merge build\n", me, log_name >"/dev/stderr"
      refused = 1
    }
    # The higher of the two middle ones where the count is even.
    function median(member,    v, n, i, j, t) {
      n = split(times[member], v)
      for (i = 2; i <= n; i++)
        for (j = i; j > 1 && v[j] + 0 < v[j - 1] + 0; j--) { t = v[j]; v[j] = v[j - 1]; v[j - 1] = t }
      return v[int(n / 2) + 1] + 0
    }
    # state: 1 after the `passed` line, 2 after the harness tier line, 0 outside the closing block.
    FNR == 1 { end_log(); log_name = FILENAME; state = n = 0 }
    $0 == me ": passed" { state = 1; n = 0; next }
    state == 0 { next }
    state == 1 && index($0, me ": ") == 1 {
      if ($0 ~ "^" me ": harness tier passed in [0-9]+s$") state = 2
      next
    }
    # The command is one of the two forms tools/test-harnesses.sh writes (read_affected); \047 is a quote.
    state == 2 && /^HARNESS [^ \t\r\047]+ (--only \047[^\t\r\047]+\047 )?finished in [0-9]+s [(]exit 0[)]$/ {
      n++
      member_of[n] = ($3 == "--only") ? "" : key($2)
      seconds_of[n] = $5 + 0
      next
    }
    { state = 0 }
    END {
      end_log()
      if (refused) exit 2
      n = split(ENVIRON["table"], f)
      for (i = 1; i < n; i += 2) old[f[i]] = f[i + 1]
      n = split(ENVIRON["members"], f)
      for (i = 1; i <= n; i++) {
        member = key(f[i])
        if (member in times) row = member " " median(member)
        else if (member in old) { row = member " " old[member]; kept = kept " " member }
        else { none = none " " member; continue }
        if (line != "" && length(line "  " row) > 100) { print line; line = "" }
        line = (line == "") ? row : line "  " row
      }
      print line
      printf "%s: --harness-table: %d log(s) read\n", me, ARGC - 1 >"/dev/stderr"
      if (kept != "") print me ": --harness-table: no whole run, row kept:" kept >"/dev/stderr"
      if (none != "") print me ": --harness-table: no whole run and no row:" none >"/dev/stderr"
    }
  ' "${newest[@]}" </dev/null
}

# count_tiers MEMBERS sets `fit`, what the tests list and the harness commands MEMBERS take by their
# records, and `over`, 1 when that is more than TIERS_MAX. Status 1: a record was not read, and
# `tests` is unread.
count_tiers() {
  local cost=0 tests_s harness_s
  if [ -s "$tests_dir/list" ]; then
    cost=$("${BASH:-bash}" "$root/tools/ci-shard.sh" cost "$tests_dir/list" </dev/null) || cost=
  fi
  harness_s=$(harness_seconds <<<"$1") || harness_s=
  case $cost/$harness_s in
    /* | */ | *[!0-9/]*)
      tests=unread tests_why='the recorded seconds of the tests and harness tiers were not read'
      return 1 ;;
  esac
  tests_s=$(((cost + TEST_JOBS - 1) / TEST_JOBS))
  fit="about $tests_s s of tests and $harness_s s of harnesses by their records, of the $TIERS_MAX s both have"
  over=0
  [ $((tests_s + harness_s)) -le "$TIERS_MAX" ] || over=1
}

# fit_tiers holds the two settled tiers, $tests_dir/list and the harness selection, to TIERS_MAX
# together (gh-ocannl-3269). Over it, the harnesses leave this build and are OWED. Where no run on
# the PR's head can cover them (head_manifest_covers_merged), the tests are OWED instead, all but the
# sweep-driver aliases and those the harness tier's scope rests on (`covered`). `fit` says what was
# counted, and `refit` is 1 when the harness selection moved. Status 1: `tests` is unread, as a
# record was not read or what must run here does not fit.
fit_tiers() {
  local members line what over=0
  fit= refit=0
  [ "$harness" = 1 ] && [ "$all" = 0 ] || return 0
  if [ "$scoped" = 1 ]; then
    members=$reach
  else
    members=$("${BASH:-bash}" "$root/tools/test-harnesses.sh" --list </dev/null) && [ -n "$members" ] || {
      fit='not counted, as the harness manifest could not be read'
      return 0
    }
  fi
  count_tiers "$members" || return 1
  [ "$over" = 1 ] || return 0
  if head_manifest_covers_merged "$members"; then
    what='the whole harness tier does'
    if [ "$scoped" = 1 ]; then
      what='the harnesses the change reaches do'
      while IFS= read -r line; do [ -z "$line" ] || harness_owed_members+=("${line%% *}"); done <<<"$members"
    fi
    harness=0 scoped=0 harness_owed=1 refit=1
    why="$what not fit the $TIERS_MAX recorded seconds this build has for the tests and harness tiers together"
    harness_owed_why="$why, so the harness tier does not run in this build"
    return 0
  fi
  what=$fit
  {
    [ ! -f "$tests_dir/sweep-list" ] || cat "$tests_dir/sweep-list"
    printf '%s' "$covered" | cut -f 2
  } >"$tests_dir/keep" && while IFS= read -r line; do
    ! grep -qxF -- "$line" "$tests_dir/keep" || printf '%s\n' "$line"
  done <"$tests_dir/list" >"$tests_dir/kept" && mv "$tests_dir/kept" "$tests_dir/list" || {
    tests=unread tests_why='could not write the tests-tier list that stays beside the harnesses'
    return 1
  }
  count_tiers "$members" || return 1
  if [ "$over" = 1 ]; then
    tests=unread tests_why="what must run in this build does not fit the $TIERS_MAX recorded seconds the tests and harness tiers have: the base changed the harness manifest, so no run on the PR's head covers the harnesses"
    return 1
  fi
  fit="$what; that does not fit, and the base changed the harness manifest, so the tests are owed and not the harnesses"
  tests=owed tests_owed="the tests do not fit beside the harnesses in the $TIERS_MAX recorded seconds both have, so the whole list"
  case " ${needs[*]-} " in *' runtest '*) ;; *) needs=(runtest ${needs[@]+"${needs[@]}"}) ;; esac
}

# select_tiers sets `harness` (1 = run the harness tier), `harness_owed` (1 = whole manifest
# reached and owed as `linux:harnesses` instead of running in-build), `why`, `script_line`
# (whether the head side changed a script, which tools/merge-build-replay.py's shell-tier set
# replays) and, for a tier it could narrow, `scoped`, `reach` and `asked` (or `scope_why`).
# `shell_paths_err` names the failed step (merge-base search, side read or quoted-path fallback)
# when `scripts` cannot establish sweep-driver reach. A failed sort retains the paths and sets only
# `linux_scope_err`.
select_tiers() {
  harness=1 scoped=0 pending=0 whole_manifest_reached=0 pending_whole_manifest=0 harness_owed=0 harness_owed_why= harness_owed_members=() scope_why= reach= asked=() scripts=() renamed_scripts=() unreached=() script_line= n_paths=0
  traced_compile=0 traced_why=
  linux_harness_members=() linux_harness_all=0 linux_scope_err= shell_paths_err=
  local head_names= base_pairs p old new other n=0 rc=0 hit= matched_glob= traced_hit= unread_why= side_err=
  if [ -z "$base" ]; then
    traced_why='HEAD is not a two-parent merge'
    [ "$all" = 0 ] || { why='--all'; return; }
    why='HEAD is not a two-parent merge, so the whole harness tier runs'
    return
  fi
  [ -n "$mb" ] || rc=1 side_err=$mb_why
  # The base side is read for its renames alone: an edit of a path the base renamed lands in the
  # merged tree under the other name.
  [ "$rc" != 0 ] || read_side base "$mb" "$base" || rc=$?
  base_pairs=${side_pairs-}
  [ "$rc" != 0 ] || read_side head "$mb" "$head" || rc=$?
  case $rc in
    0)
      head_names=$(printf '%s' "$side_names" | env LC_ALL=C sort -u) || {
        unread_why="could not sort the paths the head side changed (sort -u exit $?)"
        # Sweep-driver reach still needs every script, including base-side renames,
        # when the whole harness and traced-compile tiers run.
        head_names=$side_names
      } ;;
    3)
      # Preserve the whole local harness tier on quoted paths, while decoding NUL-delimited Git
      # diffs for Linux shell scope and traced-compile trigger so a quoted non-matching path
      # (especially on the base side) does not falsely trigger either tier (gh-ocannl-2414,
      # gh-ocannl-3083).
      read_linux_scripts_nul "$mb" "$base" "$head" || {
        shell_paths_err="could not decode the paths git quoted (merge-build-check-linux-scripts.pl exit $?)"
        linux_scope_err="$shell_paths_err, so non-Linux cannot verify whether a shell source changed"
      }
      read_traced_paths_nul "$mb" "$base" "$head" || {
        traced_why="could not decode the paths git quoted (merge-build-check-linux-scripts.pl exit $?), so the traced-compile tier runs"
        traced_compile=1
      }
      if [ "$all" = 1 ]; then why='--all'; else why='git quoted a path one side changed, so the whole harness tier runs'; fi
      return ;;
    *)
      shell_paths_err=$side_err
      unread_why=$shell_paths_err ;;
  esac
  while IFS= read -r p; do
    [ -n "$p" ] || continue
    n=$((n + 1))
    asked+=("$p")
    if matches_any_glob "$p" "${SHELL_GLOBS[@]}"; then
      scripts+=("$p")
      [ -n "$hit" ] || hit="$p matches $matched_glob"
    fi
    if matches_any_glob "$p" "${TRACED_COMPILE_GLOBS[@]}"; then
      [ -n "$traced_hit" ] || traced_hit="$p matches $matched_glob"
    fi
    # A path counts by its other name when a rename on the base side touched it (the head side's
    # own renames are among its names already).
    while IFS=$'\t' read -r old new; do
      [ -n "$old" ] || continue
      if [ "$old" = "$p" ]; then other=$new; elif [ "$new" = "$p" ]; then other=$old; else continue; fi
      asked+=("$other")
      if matches_any_glob "$other" "${SHELL_GLOBS[@]}"; then
        scripts+=("$other")
        renamed_scripts+=("$other")
        [ -n "$hit" ] || hit="$p was renamed from or to $other, which matches $matched_glob"
      fi
      if matches_any_glob "$other" "${TRACED_COMPILE_GLOBS[@]}"; then
        [ -n "$traced_hit" ] || traced_hit="$p was renamed from or to $other, which matches $matched_glob"
      fi
    done <<EOF
$base_pairs
EOF
  done <<EOF
$head_names
EOF
  if [ -n "$unread_why" ]; then
    linux_scope_err="$unread_why, so non-Linux cannot verify whether a shell source changed"
    traced_compile=1
    traced_why="$unread_why, so the traced-compile tier runs"
    if [ "$all" = 1 ]; then why='--all'; else why="$unread_why, so the whole harness tier runs"; fi
    return
  fi
  if [ -n "$traced_hit" ]; then
    traced_compile=1
    traced_why=$traced_hit
  elif [ "$n" = 0 ]; then
    traced_compile=0
    traced_why='the head side changed no path'
  else
    traced_compile=0
    traced_why="none of the $n path(s) the head side changed matches ${TRACED_COMPILE_GLOBS[*]}, by either name of a rename"
  fi
  if [ -n "$hit" ]; then
    script_line="a script changed on the head side -- $hit"
  else
    script_line="no script changed on the head side -- none of the $n path(s) it changed matches ${SHELL_GLOBS[*]}, by either name of a rename"
  fi
  if [ "$n" = 0 ]; then
    if [ "$all" = 1 ]; then
      harness=1 why='--all'
    else
      harness=0 why='the head side changed no path'
    fi
    return
  fi
  n_paths=$n
  scope_tier
  if [ "$all" = 1 ]; then
    harness=1 scoped=0 pending=0 harness_owed=0 harness_owed_why= why='--all'
    return
  fi
  if [ "$whole_manifest_reached" = 1 ]; then
    if ! owe_whole_manifest; then
      scoped=1
      narrowed ' (head manifest coverage could not be confirmed, so the full harness tier runs here)'
    fi
  elif [ "$scoped" = 1 ]; then
    narrowed
  elif [ "$pending" = 1 ]; then
    if reaches_whole_manifest "$reach" && head_manifest_covers_merged "$reach"; then
      pending_whole_manifest=1
      why="no harness reaches ${unreached[*]}: whole unless an alias the tests tier runs names each as a dependency, in which case the full harness tier is OWED (linux:harnesses) instead of running here, read with that tier's list (--plan --base REV asks it)"
    else
      why="no harness reaches ${unreached[*]}: whole unless an alias the tests tier runs names each as a dependency, read with that tier's list (--plan --base REV asks it)"
    fi
  else
    why="whole -- $scope_why"
  fi
}

# read_parents sets `base` and `head`, the merge's two parents, and `mb`, their merge base; each is
# empty when it could not be read (`mb` alone: git found none or did not answer). `mb_why` says why
# `mb` is empty.
read_parents() {
  base= head= mb= mb_why='HEAD has no two sides with a merge base'
  base=$(git -C "$root" rev-parse --verify --quiet 'HEAD^1^{commit}') &&
    head=$(git -C "$root" rev-parse --verify --quiet 'HEAD^2^{commit}') || { base= head=; return; }
  echo "$me: HEAD merges ${head:0:8} into ${base:0:8}"
  mb=$(git -C "$root" merge-base "$base" "$head") || {
    mb_why="could not find the merge base of the two sides (git merge-base exit $?)"
    mb=
  }
}

# list_over FILE sets `over` to what the alias list in FILE exceeds of what this build runs, or to
# nothing. Status 1: the list's cost was not read, and `tests` is unread; the program's own
# stderr, which says why, is on this script's.
list_over() {
  local cost
  over=
  if [ "$(grep -c . "$1")" -gt "$TESTS_MAX" ]; then
    over="longer than the $TESTS_MAX aliases"
    return 0
  fi
  cost=$("${BASH:-bash}" "$root/tools/ci-shard.sh" cost "$1" </dev/null) || cost=
  case $cost in
    '' | *[!0-9]*)
      tests=unread tests_why="tools/ci-shard.sh did not read the recorded cost of the tests-tier list"
      return 1 ;;
  esac
  [ "$cost" -le "$TESTS_CPU_MAX" ] || over="costlier than the $TESTS_CPU_MAX recorded CPU seconds"
}

# ask_tests asks the pre-push list of the head's change and sets `tests`: `list` (run
# $tests_dir/list, with `tests_owed` saying what it leaves out, if anything), `owed` (nothing to
# run here), or `unread`, with `tests_why`; `tests_incomplete` 1 when a list read was INCOMPLETE. The change is the two revisions' (MERGE_BASE..HEAD_SIDE),
# so the build of the base alone asks about the same one. The ask's own output is kept in
# $tests_dir/ask: it names the list and its size, which differ between a merge and its base.
ask_tests() {
  local rc=0 verdict trailers tier=
  tests= tests_verdict= tests_owed= tests_why= tests_incomplete=0
  if [ -z "$mb" ]; then
    tests=unread tests_why="$mb_why, so what the change reaches cannot be asked"
    return
  fi
  "${BASH:-bash}" "$root/tools/test-run.sh" prepush --since "$mb..$head" --list --or-first-tier \
    >"$tests_dir/list" 2>"$tests_dir/ask" </dev/null || rc=$?
  # The one trailer is the default list's. prepush states the first tier's verdict on a line of its
  # own, where it answers from that tier: a complete CROSS-CUTTING list's.
  trailers=$(grep -c '^affected: verdict=' "$tests_dir/ask")
  verdict=$(sed -n 's/^affected: verdict=//p' "$tests_dir/ask" | head -n 1)
  tests_verdict=$verdict
  # Whole lines, so that a second one with no value is no verdict either.
  tier=$(sed -n '/^test-run: prepush: first-tier verdict=/p' "$tests_dir/ask")
  tier=${tier#test-run: prepush: first-tier verdict=}
  case $trailers/$rc/$verdict${tier:+/$tier} in
    1/0/ok) tests=list ;;
    1/3/incomplete) tests=list tests_incomplete=1 tests_owed='the list is INCOMPLETE (a changed path is UNMAPPED), so what that path reaches' ;;
    1/2/cross-cutting,incomplete)
      # prepush asks no first tier of an incomplete list, and its refusal (2) is the status of its
      # other refusals too: nothing in this answer says the refusal was that one, so nothing here
      # says what to run or that running nothing is right.
      tests=unread tests_why='the change is CROSS-CUTTING and its list INCOMPLETE (a changed path is UNMAPPED), so no first tier can be asked: map the path in tools/affected-tests.sh, which tools/test-run.sh affected names as UNMAPPED' ;;
    1/0/cross-cutting/ok)
      if [ -s "$tests_dir/list" ] && [ "$(grep -c . "$tests_dir/list")" -gt 0 ]; then
        tests=list tests_owed='the change is CROSS-CUTTING, so every per-test alias past its first tier'
      else
        tests=owed tests_owed='the change is CROSS-CUTTING and its first tier has no per-test alias, so the whole list'
      fi ;;
    1/2/cross-cutting/cross-cutting)
      tests=owed tests_owed='the change is CROSS-CUTTING with no narrow first tier, so the whole list' ;;
    # An answer without either verdict lands here: with the default list's trailer alone,
    # `cross-cutting` is that list's verdict and not a wide tier. So does any other failed query, a
    # lock refusal, or a status and a verdict that do not belong together.
    *) tests=unread tests_why="tools/test-run.sh prepush --since ${mb:0:8}..${head:0:8} --list --or-first-tier exited $rc with no verdict this script reads" ;;
  esac
  # The bound's share: a list over either limit does not run, whichever answer it came from.
  if [ "$tests" = list ]; then
    list_over "$tests_dir/list" || return 0
  fi
  if [ "$tests" = list ] && [ -n "$over" ]; then
    case $tests_owed in
      *CROSS-CUTTING*) tests_owed="the change is CROSS-CUTTING and its first tier is $over this build runs, so the whole list" ;;
      *) tests_owed="the list is $over this build runs, so the whole list" ;;
    esac
    tests=owed
  fi
  # When the ordinary list is owed, discard raw prepush output so $tests_dir/list holds only the
  # effective targets this build will run (e.g. verified sweep-driver aliases, below).
  if [ "$tests" = owed ]; then
    : >"$tests_dir/list" || {
      tests=unread tests_why='could not reset the tests-tier alias list'
      return
    }
  fi
}

# owed_needs sets `needs`, what tools/owed-run.sh must find recorded for the head (OWED RECORD in
# the header): `runtest` for every OWED answer, `train` too for an INCOMPLETE one, and each
# `train-` alias the change reaches, with `train_why` saying why. A reach it cannot read sets
# `tests` to unread.
owed_needs() {
  local f n counted sorted_train rc=0 verdict line
  needs=() train_why=
  [ -z "$tests_owed" ] || needs+=(runtest)
  if [ "$tests_incomplete" = 1 ]; then
    needs+=(train)
    train_why='a changed path is UNMAPPED, so what it reaches of the train- aliases is unknown: every one of them is'
    return
  fi
  # Read only the anchored train-name lines and the existing count trailer. Names
  # require a count, exact cardinality, distinct canonical @DIR/train-NAME operands
  # and aliases Dune lists in this tree. Other diagnostics are not parsed as names.
  # With no names, retain the legacy affected ask as count-only protocol compatibility.
  # Normal merged and base-alone trees each ship their own pair of tools together.
  f=$tests_dir/ask
  counted=$(sed -n -E 's/.*left off: ([0-9]+) train-.*/\1/p' "$f" | tail -n 1)
  sed -n 's/^test-run: prepush: train: //p' "$f" >"$tests_dir/train-names"
  if [ -s "$tests_dir/train-names" ]; then
    sorted_train=$(sort -u "$tests_dir/train-names") || {
      tests=unread tests_why="could not sort prepush train- names (sort -u exit $?)"
      return
    }
    n=$(grep -c . "$tests_dir/train-names")
    if [ -z "$counted" ] || [ "$n" != "$counted" ] ||
       [ "$(grep -c . <<<"$sorted_train")" != "$n" ]; then
      tests=unread tests_why="prepush train- names disagree with its count (${counted:-missing})"
      return
    fi
    local dir last_dir= name
    while IFS= read -r line; do
      case $line in
        *[!a-zA-Z0-9_@./-]* | *..* | *//* | @/* | *@*@* | '')
          tests=unread tests_why="prepush printed an invalid train- alias: $line"; return ;;
        @?*/train-?*) ;;
        *) tests=unread tests_why="prepush printed an invalid train- alias: $line"; return ;;
      esac
      dir=${line%/*} dir=${dir#@} name=${line##*/}
      case $name in train-?*) ;; *)
        tests=unread tests_why="prepush printed an invalid train- alias: $line"; return ;;
      esac
      if [ "$dir" != "$last_dir" ]; then
        if ! dune show aliases --root . "$dir" >"$tests_dir/train-aliases" 2>&1 </dev/null; then
          cat "$tests_dir/train-aliases" >&2
          tests=unread tests_why="Dune could not list prepush's train- aliases in $dir"; return
        fi
        last_dir=$dir
      fi
      if ! grep -qxF "$name" "$tests_dir/train-aliases"; then
        tests=unread tests_why="prepush named a train- alias this tree does not have: $line"; return
      fi
      needs+=("$line")
    done <"$tests_dir/train-names"
    train_why='the change reaches train- aliases, which this build does not run'
    return
  fi
  [ "$counted" != 0 ] || return 0
  "${BASH:-bash}" "$root/tools/test-run.sh" affected "$mb..$head" \
    >"$tests_dir/affected" 2>"$tests_dir/train-ask" </dev/null || rc=$?
  verdict=$(sed -n 's/^affected: verdict=//p' "$tests_dir/train-ask" | tail -n 1)
  case $rc/$verdict in
    0/ok | 0/cross-cutting) ;;
    *)
      tests=unread tests_why="tools/test-run.sh affected ${mb:0:8}..${head:0:8} exited $rc with no verdict this script reads, so the train- aliases the change reaches are not known"
      return ;;
  esac
  n=0
  while IFS= read -r line; do
    case $line in
      *[[:space:]]* | '') ;;
      @*/train-?*) needs+=("$line") n=$((n + 1)) ;;
    esac
  done <"$tests_dir/affected"
  # A legacy count must agree exactly with affected; nothing guesses which is right.
  # With no count read, none named is the answer.
  if [ -n "$counted" ] && [ "$n" != "$counted" ]; then
    tests=unread tests_why="prepush counted $counted train- alias(es) the change reaches, but tools/test-run.sh affected ${mb:0:8}..${head:0:8} named $n"
    return
  fi
  # No count: a merge that adds a training test reaches one alias more than its base alone.
  [ "$n" = 0 ] || train_why='the change reaches train- aliases, which this build does not run'
}

# read_sweep_aliases extracts and validates sweep-driver Dune aliases reached by head-side
# SHELL_GLOBS script changes (including base-side renames), sets `sweep_all` (sorted unique
# `sweep_pairs` (`SCRIPT<TAB>ALIAS` for each validated reach), and merges missing aliases into the
# effective `$tests_dir/list` within `TESTS_MAX` and `TESTS_CPU_MAX` (gh-ocannl-2541). When the
# ordinary list plus missing sweep-driver aliases exceeds either, verified sweep-driver aliases take
# priority and the ordinary list becomes OWED (before `owed_needs` runs, so `runtest` is owed). Fails closed
# (`tests=unread`) on Linux when the side paths could not be read, and on any host on unavailable
# sweep reach, a failed rename ask, an invalid/absent alias or an oversized sweep-driver set.
read_sweep_aliases() {
  local s line a dir last_dir= name sorted_d af rrc=0
  local ask_files=() sweep_aliases=() extra_sweep=()
  sweep_all=() sweep_pairs=()
  if [ "$host_os" = Linux ] && [ -n "$shell_paths_err" ]; then
    tests=unread tests_why="$shell_paths_err, so sweep-driver reach could not be determined"
    return
  fi
  [ ${#scripts[@]} -gt 0 ] || return 0
  if [ -f "$tests_dir/ask" ]; then
    ask_files+=("$tests_dir/ask")
  fi
  if [ ${#renamed_scripts[@]} -gt 0 ]; then
    "${BASH:-bash}" "$root/tools/test-run.sh" affected --files "${renamed_scripts[@]}" \
      >/dev/null 2>"$tests_dir/sweep-rename-ask" </dev/null || rrc=$?
    if [ "$rrc" != 0 ] && [ "$rrc" != 3 ]; then
      cat "$tests_dir/sweep-rename-ask" >&2
      tests=unread tests_why="could not query sweep-driver reach for base-renamed script(s) (${renamed_scripts[*]}; exit $rrc)"
      return
    fi
    ask_files+=("$tests_dir/sweep-rename-ask")
  fi
  for af in ${ask_files[@]+"${ask_files[@]}"}; do
    for s in ${scripts[@]+"${scripts[@]}"}; do
      while IFS= read -r line; do
        case $line in
          "affected: $s: sweep-driver reach unavailable"*)
            tests=unread tests_why="sweep-driver reach for $s could not be determined (the Dune probe did not run)"
            return ;;
          "affected: $s: reached by sweep driver alias "*)
            a=${line#"affected: $s: reached by sweep driver alias "}
            if [ -z "$a" ]; then
              tests=unread tests_why="affected printed an empty sweep-driver alias for $s"
              return
            fi
            sweep_aliases+=("$a")
            sweep_pairs+=("$s"$'\t'"$a") ;;
        esac
      done <"$af"
    done
  done
  [ ${#sweep_aliases[@]} -gt 0 ] || return 0
  if ! printf '%s\n' "${sweep_aliases[@]}" >"$tests_dir/sweep-raw" ||
     ! sorted_d=$(env LC_ALL=C sort -u "$tests_dir/sweep-raw") ||
     [ -z "$sorted_d" ]; then
    tests=unread tests_why='could not sort reached sweep-driver aliases'
    return
  fi
  while IFS= read -r a; do
    [ -n "$a" ] || continue
    if ! "${BASH:-bash}" "$root/tools/owed-run.sh" valid-target --alias "$a"; then
      tests=unread tests_why="affected printed an invalid sweep-driver alias: $a"; return
    fi
    dir=${a%/*} dir=${dir#@} name=${a##*/}
    if [ "$dir" != "$last_dir" ]; then
      if ! dune show aliases --root . "$dir" >"$tests_dir/sweep-aliases" 2>&1 </dev/null; then
        cat "$tests_dir/sweep-aliases" >&2
        tests=unread tests_why="Dune could not list sweep-driver aliases in $dir"; return
      fi
      last_dir=$dir
    fi
    if ! grep -qxF "$name" "$tests_dir/sweep-aliases"; then
      tests=unread tests_why="affected named a sweep-driver alias this tree does not have: $a"; return
    fi
    sweep_all+=("$a")
  done <<EOF
$sorted_d
EOF
  if [ ${#sweep_all[@]} -eq 0 ]; then
    tests=unread tests_why='reached sweep-driver aliases produced no valid target'
    return
  fi
  if ! printf '%s\n' "${sweep_all[@]}" >"$tests_dir/sweep-list"; then
    tests=unread tests_why='could not write the reached sweep-driver aliases'
    return
  fi
  list_over "$tests_dir/sweep-list" || return 0
  if [ -n "$over" ]; then
    tests=unread tests_why="the list of reached sweep-driver aliases (${#sweep_all[@]}) is $over this build runs"
    return
  fi
  if [ "$tests" = list ]; then
    for a in "${sweep_all[@]}"; do
      if [ -s "$tests_dir/list" ] && grep -qxF -- "$a" "$tests_dir/list"; then
        continue
      fi
      extra_sweep+=("$a")
    done
    if ! { cat "$tests_dir/list" && printf '%s\n' ${extra_sweep[@]+"${extra_sweep[@]}"}; } >"$tests_dir/union"; then
      tests=unread tests_why='could not write the tests-tier list with its sweep-driver aliases'
      return
    fi
    list_over "$tests_dir/union" || return 0
    if [ -n "$over" ]; then
      case $tests_owed in
        *CROSS-CUTTING*) tests_owed="the change is CROSS-CUTTING and its first tier with reached sweep-driver aliases is $over this build runs, so the whole list" ;;
        *INCOMPLETE*) tests_owed="the list is INCOMPLETE and with reached sweep-driver aliases is $over this build runs, so the whole list" ;;
        '') tests_owed="the list with reached sweep-driver aliases is $over this build runs, so the whole list" ;;
      esac
      tests=owed
      printf '%s\n' "${sweep_all[@]}" >"$tests_dir/list" || {
        tests=unread tests_why='could not write sweep-driver aliases to the tests-tier list'
        return
      }
    elif [ ${#extra_sweep[@]} -gt 0 ]; then
      printf '%s\n' "${extra_sweep[@]}" >>"$tests_dir/list" || {
        tests=unread tests_why='could not append sweep-driver aliases to the tests-tier list'
        return
      }
    fi
  else
    printf '%s\n' "${sweep_all[@]}" >"$tests_dir/list" || {
      tests=unread tests_why='could not write sweep-driver aliases to the tests-tier list'
      return
    }
  fi
}

# record_sweep_deps preserves exact literal-dependency lines emitted by the full or base-rename
# `affected` queries into `$tests_dir/ask` for every validated sweep-driver `(script, alias)` pair
# scheduled in `$tests_dir/list` (run after `owed_needs` so prepush train parsing reads untouched
# stderr). Never synthesizes a missing dependency line: a sweep-driver line without a matching
# `named as a dependency` line from the query keeps the whole-harness fallback.
record_sweep_deps() {
  local pair s a dep_file dep_line af found
  [ ${#sweep_pairs[@]} -gt 0 ] || return 0
  dep_file=$tests_dir/ask
  for pair in "${sweep_pairs[@]}"; do
    s=${pair%%$'\t'*}
    a=${pair#*$'\t'}
    [ -s "$tests_dir/list" ] && grep -qxF -- "$a" "$tests_dir/list" || continue
    dep_line="affected: $s: named as a dependency by the rule of $a"
    found=0
    for af in "$tests_dir/ask" "$tests_dir/sweep-rename-ask"; do
      if [ -f "$af" ] && grep -qxF -- "$dep_line" "$af"; then
        found=1
        break
      fi
    done
    [ "$found" = 1 ] || continue
    if [ ! -f "$dep_file" ] || ! grep -qxF -- "$dep_line" "$dep_file"; then
      printf '%s\n' "$dep_line" >>"$dep_file" || {
        tests=unread tests_why='could not preserve sweep-driver dependency evidence'
        return
      }
    fi
  done
}

# linux_shell_needs appends scoped Linux shell-leg NEEDs (gh-ocannl-2414, gh-ocannl-2971) to
# `needs` on non-Linux hosts when the head side changed any path matching SHELL_GLOBS reached by
# the harness census or a sweep-driver Dune rule, and on Linux when a reached sweep-driver alias is
# absent from this merge build's effective `$tests_dir/list`. A Linux merge build satisfies a
# scoped harness tier and scheduled sweep-driver aliases by itself (whole-manifest harness reach
# is added separately by `apply_harness_owed_need`). Sets `linux_why` and `linux_leg_args` when
# any Linux need is added; fails closed (`tests=unread`) when non-Linux shell scope could not be
# read.
linux_shell_needs() {
  local a m sorted_h
  local uniq_h=() local_missing_d=()
  linux_why= linux_leg_args=
  if [ "$host_os" != Linux ] && [ -n "${linux_scope_err:-}" ]; then
    tests=unread tests_why="$linux_scope_err"
    return
  fi
  [ ${#scripts[@]} -gt 0 ] || [ "$linux_harness_all" = 1 ] || return 0
  if [ "$host_os" = Linux ]; then
    for a in ${sweep_all[@]+"${sweep_all[@]}"}; do
      if [ -s "$tests_dir/list" ] && grep -qxF -- "$a" "$tests_dir/list"; then
        continue
      fi
      local_missing_d+=("$a")
    done
    [ ${#local_missing_d[@]} -gt 0 ] || return 0
    for a in "${local_missing_d[@]}"; do
      needs+=("linux:$a")
      linux_leg_args+="${linux_leg_args:+ }--dune $a"
    done
    linux_why="the change reaches sweep-driver alias(es) omitted from this Linux build's tests tier"
    return
  fi
  if [ "$linux_harness_all" = 0 ] && [ ${#linux_harness_members[@]} -gt 0 ]; then
    if ! sorted_h=$(printf '%s\n' "${linux_harness_members[@]}" | env LC_ALL=C sort -u) || [ -z "$sorted_h" ]; then
      linux_harness_all=1
      uniq_h=()
    else
      while IFS= read -r m; do
        [ -n "$m" ] || continue
        if "${BASH:-bash}" "$root/tools/owed-run.sh" valid-target --member "$m"; then
          uniq_h+=("$m")
        else
          linux_harness_all=1; uniq_h=(); break
        fi
      done <<EOF
$sorted_h
EOF
    fi
    if [ "$linux_harness_all" = 0 ] && [ ${#uniq_h[@]} -gt 0 ]; then
      # Name single members only when Git confirms each exists in both HEAD and $head; if
      # either lookup fails (e.g. a base-added member absent at $head, or an unreadable object),
      # collapse to --all-harnesses (which covers every member) (gh-ocannl-3015).
      for m in "${uniq_h[@]}"; do
        if [ -z "$head" ] ||
           ! git -C "$root" cat-file -e "HEAD:$m" 2>/dev/null ||
           ! git -C "$root" cat-file -e "$head:$m" 2>/dev/null; then
          linux_harness_all=1
          uniq_h=()
          break
        fi
      done
    fi
    if [ "$linux_harness_all" = 0 ] && [ ${#uniq_h[@]} -gt 0 ]; then
      if reaches_whole_manifest "$sorted_h"; then
        linux_harness_all=1
        uniq_h=()
      fi
    fi
  fi
  if [ "$linux_harness_all" = 0 ] && [ ${#uniq_h[@]} -eq 0 ] && [ ${#sweep_all[@]} -eq 0 ]; then
    return 0
  fi
  if [ "$linux_harness_all" = 1 ]; then
    needs+=(linux:harnesses)
    linux_leg_args+="${linux_leg_args:+ }--all-harnesses"
  else
    for m in ${uniq_h[@]+"${uniq_h[@]}"}; do
      needs+=("linux:member:$m")
      linux_leg_args+="${linux_leg_args:+ }--harness $m"
    done
  fi
  for a in ${sweep_all[@]+"${sweep_all[@]}"}; do
    needs+=("linux:$a")
    linux_leg_args+="${linux_leg_args:+ }--dune $a"
  done
  linux_why="the change touches shell source(s) reached by the harness census or sweep driver on non-Linux ($host_os)"
}

show_linux_leg() {
  [ -n "${linux_leg_args:-}" ] || return 0
  printf '%s: linux-shell leg: fleet-worker.sh execution leg --request <id> --rev %s --checkout <linux-clone> --worktree <linux-worktree> --cpu --wait-window -- tools/linux-shell-leg.sh %s\n' \
    "$me" "$head" "$linux_leg_args"
  printf '%s: linux-shell standalone: in a clean, detached Linux worktree at %s, run:\n' "$me" "$head"
  printf '  fleet-worker.sh execution slot --cpu -- tools/linux-shell-leg.sh %s\n' "$linux_leg_args"
  printf '%s: linux-shell standalone: after the run exits 0, publish from the same worktree:\n' "$me"
  printf '%s\n' '  (receipt=$(cat "$(tools/owed-run.sh linux-shell-pointer)") && [ -n "$receipt" ] && tools/owed-run.sh record "$receipt")'
}

show_traced_compile() {
  if [ "$traced_compile" = 1 ]; then
    echo "$me: traced-compile tier: SELECTED -- $traced_why"
  else
    echo "$me: traced-compile tier: skipped -- $traced_why"
  fi
}

show_tiers() {
  echo "$me: format tier: tools/fmt-check.sh, its scans off (always)"
  echo "$me: compile tier: dune build @check @test/operations/scans (always)"
  show_traced_compile
  if [ -n "$mb" ]; then
    echo "$me: tests tier: the per-test aliases the head's change reaches, by tools/test-run.sh prepush --since ${mb:0:8}..${head:0:8} --list --or-first-tier (always)"
  else
    echo "$me: tests tier: UNREAD -- $mb_why, so the tier fails"
  fi
  [ -z "$script_line" ] || echo "$me: harness tier: $script_line"
  show_harness
}

show_harness() {
  if [ "$harness_owed" = 1 ]; then
    if [ ${#harness_owed_members[@]} -gt 0 ]; then
      echo "$me: harness tier: OWED (linux:member:MEMBER for each below) -- $why"
      printf "$me:   %s\n" "${harness_owed_members[@]}"
    else
      echo "$me: harness tier: OWED (linux:harnesses) -- $why"
    fi
  elif [ "$pending" = 1 ]; then
    echo "$me: harness tier: PENDING -- $why"
  elif [ "$harness" = 1 ]; then
    echo "$me: harness tier: SELECTED -- $why"
    if [ "$scoped" = 1 ]; then
      while IFS= read -r line; do echo "$me:   $line"; done <<EOF
$reach
EOF
    fi
  else
    echo "$me: harness tier: skipped -- $why"
  fi
}

# show_cover WAS_PENDING REFIT prints what cover_tier settled of a PENDING tier, each covered script
# with the alias naming it, then the selection where that or fit_tiers changed it.
show_cover() {
  local s a
  [ "$1$2" != 00 ] || return 0
  while IFS=$'\t' read -r s a; do
    [ -z "$s" ] || echo "$me: harness tier: $s is named as a dependency by $a, which the tests tier runs"
  done <<EOF
$covered
EOF
  show_harness
}

find_dune() {
  if ! command -v dune >/dev/null 2>&1; then
    if ! command -v opam >/dev/null 2>&1; then
      for prefix in /opt/homebrew/bin /usr/local/bin; do
        if [ -x "$prefix/opam" ]; then PATH=$prefix:$PATH; break; fi
      done
    fi
    echo "$me: dune is not on PATH; sourcing tools/opam-env.sh"
    # shellcheck source=tools/opam-env.sh
    . "$root/tools/opam-env.sh" || exit 1
    command -v dune >/dev/null 2>&1 || { echo "$me: no dune on PATH even after opam env" >&2; exit 1; }
  fi
}

# Name a switch that lags the merged tree's version floors or pins before anything is built on it
# (gh-ocannl-2611, gh-ocannl-3208). $root is the merge under every mode that calls this, so a floor
# either side raised counts. On a pass tools/switch-floors.pl prints notes alone.
# Only its exit 1 is a verdict: past any other the build judges. A fixture may stage no check.
check_switch() {
  [ ! -r "$self_dir/switch-floors.pl" ] || perl "$self_dir/switch-floors.pl" "$root" || [ $? != 1 ]
}

# Keep the live verdict lines stable and hold timings until the run's outcome is known.
finish_tier() { # TIER STARTED [FAILURE]
  local tier=$1 started=$2
  local elapsed=$((SECONDS - started))
  if [ "$#" = 3 ]; then
    timing_rows+=("$me: $tier tier FAILED in ${elapsed}s ($3)")
    echo "$me: $tier tier FAILED ($3)" >&2
    exit 1
  fi
  timing_rows+=("$me: $tier tier passed in ${elapsed}s")
  echo "$me: $tier tier passed"
}

finish_run() {
  local row
  if [ "$build_passed" = 1 ] || [ -z "${SHIP_PR_MERGE_BASE_SHA:-}" ] || [ -z "${SHIP_PR_MERGE_HEAD_SHA:-}" ]; then
    for row in ${timing_rows[@]+"${timing_rows[@]}"}; do printf '%s\n' "$row"; done
    if [ -n "$tests_dir" ] && [ -s "$tests_dir/harness-timings" ]; then
      cat "$tests_dir/harness-timings"
    fi
  fi
  [ -z "$tests_dir" ] || rm -rf "$tests_dir"
}

# A signal can enter EXIT with the previous command's zero status.
pass_build() {
  echo "$me: passed" || exit $?
  build_passed=1
  exit 0
}

run_compile_tier() {
  local started=$SECONDS
  dune build --root . @check @test/operations/scans || finish_tier compile "$started" "dune exit $?"
  finish_tier compile "$started"
}

run_traced_compile_tier() {
  local started=$SECONDS rc=0
  if [ "$traced_compile" != 1 ]; then
    timing_rows+=("$me: traced-compile tier: skipped ($traced_why)")
    return 0
  fi
  "${BASH:-bash}" "$root/tools/traced-check.sh" --build-dir "$tests_dir/traced-build" @check </dev/null || rc=$?
  if [ "$rc" != 0 ]; then
    finish_tier traced-compile "$started" \
      "tools/traced-check.sh exit $rc; $traced_why; reproduce with: tools/traced-check.sh @check"
  fi
  timing_rows+=("$me: traced-compile tier passed in $((SECONDS - started))s ($traced_why)")
  echo "$me: traced-compile tier passed"
}

# resolve_reach_cache_dir sets `reach_cache_dir` (empty when disabled) and `reach_cache_implicit`
# (1 when derived from XDG_CACHE_HOME/HOME, 0 when explicitly supplied via env).
resolve_reach_cache_dir() {
  reach_cache_dir= reach_cache_implicit=0
  if [ -n "${OCANNL_TOOL_MERGE_BUILD_REACH_CACHE+x}" ]; then
    case $OCANNL_TOOL_MERGE_BUILD_REACH_CACHE in
      '' | off | 0) return 0 ;;
      /*) reach_cache_dir=$OCANNL_TOOL_MERGE_BUILD_REACH_CACHE ;;
      *) reach_cache_dir=$caller_pwd/$OCANNL_TOOL_MERGE_BUILD_REACH_CACHE ;;
    esac
    return 0
  fi
  case ${XDG_CACHE_HOME:-} in
    /*)
      reach_cache_dir=$XDG_CACHE_HOME/ocannl/merge-build-reach
      reach_cache_implicit=1
      return 0 ;;
  esac
  case ${HOME:-} in
    /*)
      reach_cache_dir=$HOME/.cache/ocannl/merge-build-reach
      reach_cache_implicit=1 ;;
  esac
}

# reach_cache_key prints a 64-hex SHA-256 key for the current clean merge candidate and Dune
# inputs, or returns 1 to bypass the cache (disabled, non-merge, dirty checkout, unreadable
# external input, or missing dune).
reach_cache_key() {
  local dune_bin= ocamlc_bin=
  [ -n "$reach_cache_dir" ] && [ -n "$base" ] && [ -n "$head" ] && [ -n "$mb" ] || return 1
  dune_bin=$(command -v dune 2>/dev/null || true)
  [ -n "$dune_bin" ] || return 1
  ocamlc_bin=$(command -v ocamlc 2>/dev/null || true)
  perl -- "$self_dir/merge-build-check-cache-key.pl" "$root" "$base" "$head" "$mb" "$TESTS_MAX" "$host_os" "$host_arch" \
    "$dune_bin" "$ocamlc_bin" "${linux_scope_err:-}" "$linux_harness_all" \
    "${#scripts[@]}" ${scripts[@]+"${scripts[@]}"} \
    "${#renamed_scripts[@]}" ${renamed_scripts[@]+"${renamed_scripts[@]}"} \
    "${#linux_harness_members[@]}" ${linux_harness_members[@]+"${linux_harness_members[@]}"} \
    2>/dev/null
}

# reach_cache_io MODE ARGS... owns the single entry grammar, cache-directory check and atomic
# read/write logic for both `load` and `store` so their validation rules cannot drift apart.
reach_cache_io() {
  perl -- "$self_dir/merge-build-check-cache-io.pl" "$@" 2>/dev/null
}

# reach_cache_load KEY restores a validated cached `read_tests` result into `$tests_dir` and the
# shell state variables, returning 0 on a valid hit and 1 on any miss, permission/symlink refusal,
# key mismatch or format violation.
reach_cache_load() {
  local key=$1 line tag val
  [ -n "$reach_cache_dir" ] || return 1
  reach_cache_io load "$reach_cache_dir" "$reach_cache_implicit" "$key" "$tests_dir" || {
    rm -f "$tests_dir/list" "$tests_dir/ask" "$tests_dir/cache-meta"
    return 1
  }
  tests= tests_verdict= tests_owed= tests_why= tests_incomplete=0
  needs=() train_why= linux_why= linux_leg_args=
  while IFS= read -r line; do
    tag=${line%%=*}
    val=${line#*=}
    case $tag in
      tests) tests=$val ;;
      tests_verdict) tests_verdict=$val ;;
      tests_incomplete) tests_incomplete=$val ;;
      tests_owed) tests_owed=$val ;;
      train_why) train_why=$val ;;
      linux_why) linux_why=$val ;;
      linux_leg_args) linux_leg_args=$val ;;
      need) needs+=("$val") ;;
      *)
        rm -f "$tests_dir/list" "$tests_dir/ask" "$tests_dir/cache-meta"
        return 1 ;;
    esac
  done <"$tests_dir/cache-meta"
  rm -f "$tests_dir/cache-meta"
}

# reach_cache_store KEY atomically writes the successful `read_tests` result to the cache and
# best-effort prunes expired/excess entries. Any error is ignored so caching never fails a run.
reach_cache_store() {
  local key=$1
  [ -n "$reach_cache_dir" ] || return 0
  reach_cache_io store "$reach_cache_dir" "$reach_cache_implicit" "$key" "$tests_dir" \
    "$tests" "$tests_verdict" "$tests_incomplete" "$tests_owed" \
    "$train_why" "$linux_why" "$linux_leg_args" ${needs[@]+"${needs[@]}"} || true
}

# apply_harness_owed_need adds `linux:harnesses` (and `--all-harnesses` in `linux_leg_args`)
# when `harness_owed=1` (whole harness manifest reached, gh-ocannl-2587), or `linux:member:MEMBER`
# for each of `harness_owed_members` (a scoped tier fit_tiers moved out). Kept outside the
# reach cache so `--all` (which sets `harness_owed=0`) and non-`--all` runs share cached Dune
# reach safely. Upgrades any partial `linux:member:*` / `--harness MEMBER` entries from
# `linux_shell_needs` into the single `linux:harnesses` / `--all-harnesses` target while
# preserving `runtest`, `train`, `@test/training/train-*`, and `--dune` sweep-driver targets.
apply_harness_owed_need() {
  local n has_lh=0 skip_next=0 tok
  local filtered=() kept_args=()
  [ "$harness_owed" = 1 ] || return 0
  if [ ${#harness_owed_members[@]} -gt 0 ]; then
    for n in "${harness_owed_members[@]}"; do
      case " ${needs[*]-} " in *' linux:harnesses '* | *" linux:member:$n "*) continue ;; esac
      needs+=("linux:member:$n")
      linux_leg_args+="${linux_leg_args:+ }--harness $n"
    done
    return 0
  fi
  for n in ${needs[@]+"${needs[@]}"}; do
    case $n in
      linux:harnesses)
        has_lh=1
        filtered+=("$n") ;;
      linux:member:*)
        if [ "$has_lh" = 0 ]; then
          has_lh=1
          filtered+=(linux:harnesses)
        fi ;;
      *) filtered+=("$n") ;;
    esac
  done
  if [ "$has_lh" = 0 ]; then
    filtered+=(linux:harnesses)
  fi
  needs=("${filtered[@]}")
  if [ -n "${linux_leg_args:-}" ]; then
    set -f
    # shellcheck disable=SC2086 # linux_leg_args holds validated flag/target words
    for tok in $linux_leg_args; do
      if [ "$skip_next" = 1 ]; then
        skip_next=0
        continue
      fi
      case $tok in
        --all-harnesses) ;;
        --harness) skip_next=1 ;;
        *) kept_args+=("$tok") ;;
      esac
    done
    set +f
  fi
  if [ ${#kept_args[@]} -gt 0 ]; then
    linux_leg_args="--all-harnesses $(IFS=' '; printf '%s' "${kept_args[*]}")"
  else
    linux_leg_args=--all-harnesses
  fi
}

read_tests() {
  local cache_key= post_key=
  reach_reused=0
  resolve_reach_cache_dir
  if cache_key=$(reach_cache_key); then
    if reach_cache_load "$cache_key"; then
      reach_reused=1
      return 0
    fi
  fi
  ask_tests
  if [ "$tests" = unread ]; then
    [ ! -s "$tests_dir/ask" ] || cat "$tests_dir/ask" >&2
    return 1
  fi
  read_sweep_aliases
  if [ "$tests" = unread ]; then
    [ ! -s "$tests_dir/ask" ] || cat "$tests_dir/ask" >&2
    return 1
  fi
  owed_needs
  if [ "$tests" = unread ]; then
    [ ! -s "$tests_dir/train-ask" ] || cat "$tests_dir/train-ask" >&2
    return 1
  fi
  record_sweep_deps
  if [ "$tests" = unread ]; then
    [ ! -s "$tests_dir/ask" ] || cat "$tests_dir/ask" >&2
    return 1
  fi
  linux_shell_needs
  if [ "$tests" = unread ]; then
    [ ! -s "$tests_dir/ask" ] || cat "$tests_dir/ask" >&2
    return 1
  fi
  # Revalidate the key after computing reach so mid-query mutations never publish under stale inputs.
  if [ -n "$cache_key" ] && post_key=$(reach_cache_key) && [ "$post_key" = "$cache_key" ]; then
    reach_cache_store "$cache_key"
  fi
}

show_affected_reason() {
  local kind=$1 reason
  reason=$(sed -n "s/^affected: $kind reason: //p" "$tests_dir/ask")
  # Pass LC_ALL=C through env, not a shell prefix assignment, so a forked subshell (merged_plan)
  # never triggers Homebrew Bash's dispose_temporary_env -> libintl_setlocale path (gh-ocannl-2462).
  if [ -n "$reason" ] && env LC_ALL=C grep -qx '[[:print:]][[:print:]]*' <<<"$reason" &&
     [ "$(grep -c "^affected: $kind reason: " "$tests_dir/ask")" = 1 ]; then
    printf '%s: tests tier: %s reason: %s\n' "$me" "$kind" "$reason"
  fi
}

show_cross_reason() {
  case $tests_verdict in cross-cutting | cross-cutting,incomplete) show_affected_reason CROSS-CUTTING ;; esac
}

if [ -r "$root/tools/fleet-worker-candidates.sh" ]; then
  # shellcheck source=tools/fleet-worker-candidates.sh
  . "$root/tools/fleet-worker-candidates.sh"
fi

is_sha40() {
  case $1 in *[!0123456789abcdef]* | '') return 1 ;; esac
  [ "${#1}" = 40 ]
}

is_utc_stamp() {
  env LC_ALL=C grep -qxE '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$' <<<"$1"
}

valid_github_repo() {
  local owner name
  case $1 in
    */*/* | */ | /* | '' | *[!abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-]*) return 1 ;;
    */*) ;;
    *) return 1 ;;
  esac
  owner=${1%%/*} name=${1#*/}
  [ "$owner" != . ] && [ "$owner" != .. ] && [ "$name" != . ] && [ "$name" != .. ]
}

github_repo_of_url() {
  local u=$1 repo=
  case $u in
    https://github.com/*) repo=${u#https://github.com/} ;;
    git@github.com:*) repo=${u#git@github.com:} ;;
    ssh://git@github.com/*) repo=${u#ssh://git@github.com/} ;;
    *) return 1 ;;
  esac
  repo=${repo%.git}
  valid_github_repo "$repo" || return 1
  printf '%s\n' "$repo"
}

valid_branch_name() {
  case $1 in
    '' | -* | /* | */ | .* | *. | *.lock | *//* | *..* | *'@{'* | *[[:space:]]* | *'~'* | *'^'* | *':'* | *'?'* | *'*'* | *'['* | *'\'*)
      return 1 ;;
  esac
  env LC_ALL=C grep -qx '[[:print:]][[:print:]]*' <<<"$1"
}

resolve_loop_repo() {
  local url
  loop_repo=
  if [ -n "${OCANNL_TOOL_LOOP_REPO+x}" ]; then
    if valid_github_repo "$OCANNL_TOOL_LOOP_REPO"; then
      loop_repo=$OCANNL_TOOL_LOOP_REPO
      return 0
    fi
    loop_why="invalid OCANNL_TOOL_LOOP_REPO '$OCANNL_TOOL_LOOP_REPO'"
    return 1
  fi
  if [ -n "${SHIP_PR_MERGE_REPO+x}" ]; then
    if valid_github_repo "$SHIP_PR_MERGE_REPO"; then
      loop_repo=$SHIP_PR_MERGE_REPO
      return 0
    fi
    loop_why="invalid SHIP_PR_MERGE_REPO '$SHIP_PR_MERGE_REPO'"
    return 1
  fi
  url=$("${BASH:-bash}" "$root/tools/owed-run.sh" url </dev/null) || url=
  case $url in *$'\n'* | '') url= ;; esac
  if [ -n "$url" ] && loop_repo=$(github_repo_of_url "$url"); then
    return 0
  fi
  loop_why='cannot derive GitHub owner/repo from owed-run URL'
  return 1
}

is_graph_word() {
  [ -n "$1" ] && env LC_ALL=C grep -qx '[[:graph:]][[:graph:]]*' <<<"$1"
}

# Base-name resolver for `--plan --base REV` in `$root`'s own Git directory.
resolve_plan_base_to_loop_branch() {
  local raw=$1 sym= remotes_out= r cand rurl rrepo match_list= m
  local matches=()
  loop_branch=
  case $raw in
    '' | -* | *$'\n'*)
      loop_why="base branch not identified or invalid ('$raw')"
      return 1 ;;
  esac
  # Force `core.warnAmbiguousRefs=true` so any ambiguous revname makes `rev-parse
  # --symbolic-full-name` print nothing regardless of repo/user config, and `--plan --base` fails
  # closed (`base branch not identified`).
  sym=$(git -C "$root" -c core.warnAmbiguousRefs=true rev-parse --symbolic-full-name --verify --quiet --end-of-options "$raw" 2>/dev/null || true)
  case $sym in
    refs/heads/*)
      cand=${sym#refs/heads/}
      if valid_branch_name "$cand"; then
        loop_branch=$cand
        return 0
      fi
      loop_why="base branch not identified or invalid ('$cand')"
      return 1 ;;
    refs/remotes/*)
      if ! remotes_out=$(git -C "$root" remote 2>/dev/null); then
        loop_why="base branch not identified: cannot list configured remotes for '$sym'"
        return 1
      fi
      while IFS= read -r r; do
        [ -n "$r" ] || continue
        case $sym in
          "refs/remotes/$r/"*) matches+=("$r") ;;
        esac
      done <<<"$remotes_out"
      if [ "${#matches[@]}" -eq 0 ]; then
        loop_why="base branch not identified: remote-tracking ref '$sym' has no matching configured remote"
        return 1
      fi
      if [ "${#matches[@]}" -gt 1 ]; then
        for m in "${matches[@]}"; do
          match_list="${match_list:+$match_list, }'$m'"
        done
        loop_why="base branch not identified: remote-tracking ref '$sym' matches multiple configured remotes ($match_list)"
        return 1
      fi
      r=${matches[0]}
      cand=${sym#"refs/remotes/$r/"}
      if ! valid_branch_name "$cand"; then
        loop_why="base branch not identified or invalid ('$cand')"
        return 1
      fi
      if [ -z "${loop_repo:-}" ]; then
        resolve_loop_repo || return 1
      fi
      rurl=$(git -C "$root" remote get-url "$r" 2>/dev/null || true)
      if ! rrepo=$(github_repo_of_url "$rurl"); then
        loop_why="base branch not identified: remote '$r' URL is not a GitHub repository matching '$loop_repo'"
        return 1
      fi
      if [ "$(printf '%s' "$rrepo" | env LC_ALL=C tr '[:upper:]' '[:lower:]')" != "$(printf '%s' "$loop_repo" | env LC_ALL=C tr '[:upper:]' '[:lower:]')" ]; then
        loop_why="base branch not identified: remote '$r' points to '$rrepo', expected '$loop_repo'"
        return 1
      fi
      loop_branch=$cand
      return 0 ;;
    *)
      loop_why="base branch not identified or invalid ('$raw')"
      return 1 ;;
  esac
}

resolve_loop_branch() {
  loop_branch=
  if [ -n "${OCANNL_TOOL_LOOP_BRANCH+x}" ]; then
    if valid_branch_name "$OCANNL_TOOL_LOOP_BRANCH"; then
      loop_branch=$OCANNL_TOOL_LOOP_BRANCH
      return 0
    fi
    if [ -z "$OCANNL_TOOL_LOOP_BRANCH" ] && [ -n "${OCANNL_TOOL_LOOP_BRANCH_WHY:-}" ]; then
      loop_why=$OCANNL_TOOL_LOOP_BRANCH_WHY
    else
      loop_why="base branch not identified or invalid ('$OCANNL_TOOL_LOOP_BRANCH')"
    fi
    return 1
  fi
  if [ -n "${SHIP_PR_MERGE_BASE_REF+x}" ]; then
    if valid_branch_name "$SHIP_PR_MERGE_BASE_REF"; then
      loop_branch=$SHIP_PR_MERGE_BASE_REF
      return 0
    fi
    loop_why="invalid SHIP_PR_MERGE_BASE_REF '$SHIP_PR_MERGE_BASE_REF'"
    return 1
  fi
  if [ -z "${SHIP_PR_MERGE_REFRESH+x}" ]; then
    loop_why='SHIP_PR_MERGE_BASE_REF and SHIP_PR_MERGE_REFRESH not set (older ship-pr; requires owed-run record or waiver)'
  else
    loop_why='SHIP_PR_MERGE_BASE_REF not set (older ship-pr; requires owed-run record or waiver)'
  fi
  return 1
}

resolve_loop_refresh() {
  loop_refresh=
  if [ -z "${SHIP_PR_MERGE_REFRESH+x}" ]; then
    loop_why='SHIP_PR_MERGE_REFRESH not set (older ship-pr; requires owed-run record or waiver)'
    return 1
  fi
  case $SHIP_PR_MERGE_REFRESH in
    0) loop_refresh=0; return 0 ;;
    1) loop_refresh=1; return 0 ;;
    *)
      loop_why="invalid SHIP_PR_MERGE_REFRESH '$SHIP_PR_MERGE_REFRESH' (expected 0 or 1)"
      return 1 ;;
  esac
}

# loop_cmd_is_full_cc CMD: fail-closed allowlist for OCANNL's full cc integration loop command
# (e.g. `env OCANNL_BACKEND=cc tools/test-run.sh run --test-cap 0 build @runtest @train`).
loop_cmd_is_full_cc() {
  local cmd=$1 cc_pin=0 has_runtest=0 has_train=0 stage=0 opt_want= w
  [ -n "$cmd" ] || return 1
  env LC_ALL=C grep -qxE '^[A-Za-z0-9_@./=+-]+( [A-Za-z0-9_@./=+-]+)*$' <<<"$cmd" || return 1
  set -f
  # shellcheck disable=SC2086 # intentionally split validated plain-token command
  set -- $cmd
  set +f
  [ $# -gt 0 ] || return 1
  if [ "$1" = env ]; then
    shift
    [ $# -gt 0 ] && [ "$1" = OCANNL_BACKEND=cc ] || return 1
    cc_pin=1
    shift
  fi
  [ $# -ge 2 ] || return 1
  case $1 in
    tools/test-run.sh | ./tools/test-run.sh) ;;
    *) return 1 ;;
  esac
  [ "$2" = run ] || return 1
  shift 2
  while [ $# -gt 0 ]; do
    w=$1
    shift
    if [ -n "$opt_want" ]; then
      case $opt_want in
        backend)
          [ "$w" = cc ] || return 1
          cc_pin=1 ;;
        nonneg)
          case $w in
            0) ;;
            [1-9]*) case $w in *[!0-9]*) return 1 ;; esac ;;
            *) return 1 ;;
          esac ;;
      esac
      opt_want=
      continue
    fi
    case $w in
      --expect-backend) opt_want=backend ;;
      --test-cap | --cap) opt_want=nonneg ;;
      build) stage=1; break ;;
      *) return 1 ;;
    esac
  done
  [ -z "$opt_want" ] && [ "$stage" = 1 ] || return 1
  while [ $# -gt 0 ]; do
    w=$1
    shift
    if [ -n "$opt_want" ]; then
      case $w in
        [1-9]*) case $w in *[!0-9]*) return 1 ;; esac ;;
        *) return 1 ;;
      esac
      opt_want=
      continue
    fi
    case $w in
      @runtest) has_runtest=1 ;;
      @train) has_train=1 ;;
      --no-buffer) ;;
      -j) opt_want=posint ;;
      -j[1-9]*) case ${w#-j} in *[!0-9]*) return 1 ;; esac ;;
      *) return 1 ;;
    esac
  done
  [ -z "$opt_want" ] || return 1
  [ "$cc_pin" = 1 ] || return 1
  [ "$has_runtest" = 1 ] || return 1
  [ "$has_train" = 1 ] || return 1
  return 0
}

# check_loop_statement queries `fleet-worker.sh execution loop-statement <repo> cc <branch>` and
# validates OCANNL's admission predicates. Returns 0 with `loop_commit`, `loop_name`,
# `loop_valid_until`, `loop_judged_sha` set; returns 1 with `loop_why` explaining why not.
check_loop_statement() {
  local fw found_fw=0 answered=0 rc=0 fetch_cap line k v
  local st_commit= st_repo= st_branch= st_backend= st_wave= st_loop= st_cmd=
  local st_written= st_valid_until= st_judged_sha= st_judged_verdict=
  local st_judged_at= st_judged_record= st_judged_box=
  local st_started_sha= st_started_at= st_started_record= st_started_box=
  local st_green_sha= st_green_record=
  local seen_keys=' ' err_first= repo_lc st_repo_lc
  local judged_n=0 started_n=0 green_n=0
  loop_commit= loop_name= loop_valid_until= loop_judged_sha= loop_why= loop_refresh=
  resolve_loop_repo || return 1
  resolve_loop_branch || return 1
  resolve_loop_refresh || return 1
  if ! type fleet_worker_candidates >/dev/null 2>&1; then
    loop_why='fleet-worker-candidates.sh not available'
    return 1
  fi
  fetch_cap=${FLEET_FETCH_TIMEOUT:-60}
  while IFS= read -r fw; do
    [ -n "$fw" ] && [ -x "$fw" ] || continue
    found_fw=1
    rc=0
    FLEET_FETCH_TIMEOUT="$fetch_cap" "$fw" execution loop-statement "$loop_repo" cc "$loop_branch" \
      >"$tests_dir/loop-out" 2>"$tests_dir/loop-err" </dev/null || rc=$?
    if [ "$rc" = 2 ]; then
      continue
    fi
    answered=1
    break
  done < <(fleet_worker_candidates)
  if [ "$found_fw" = 0 ]; then
    loop_why='no fleet-worker.sh reader available'
    return 1
  fi
  if [ "$answered" = 0 ]; then
    loop_why='fleet-worker.sh lacks execution loop-statement verb (exit 2)'
    return 1
  fi
  err_first=$(head -n 1 "$tests_dir/loop-err" 2>/dev/null | tr -d '\r')
  case $rc in
    0) ;;
    1)
      loop_why="not live${err_first:+ ($err_first)}"
      return 1 ;;
    3)
      loop_why="statement unreadable (exit 3)${err_first:+: $err_first}"
      return 1 ;;
    *)
      loop_why="loop-statement reader exited $rc${err_first:+ ($err_first)}"
      return 1 ;;
  esac
  if [ ! -s "$tests_dir/loop-out" ] || [ -s "$tests_dir/loop-err" ]; then
    loop_why='malformed loop-statement output (empty stdout or non-empty stderr on exit 0)'
    return 1
  fi
  while IFS= read -r line || [ -n "$line" ]; do
    case $line in
      *$'\r'* | '') loop_why='malformed loop-statement output (blank line or CR)'; return 1 ;;
      *=*) ;;
      *) loop_why='malformed loop-statement output (line without =)'; return 1 ;;
    esac
    k=${line%%=*}
    v=${line#*=}
    [ -n "$k" ] && [ -n "$v" ] || { loop_why="malformed loop-statement output (empty key or value for '$k')"; return 1; }
    case $seen_keys in
      *" $k "*) loop_why="malformed loop-statement output (duplicate key '$k')"; return 1 ;;
    esac
    seen_keys="$seen_keys$k "
    case $k in
      commit) st_commit=$v ;;
      repository) st_repo=$v ;;
      branch) st_branch=$v ;;
      backend) st_backend=$v ;;
      wave) st_wave=$v ;;
      loop) st_loop=$v ;;
      cmd) st_cmd=$v ;;
      written) st_written=$v ;;
      valid-until) st_valid_until=$v ;;
      judged-sha) st_judged_sha=$v judged_n=$((judged_n + 1)) ;;
      judged-verdict) st_judged_verdict=$v judged_n=$((judged_n + 1)) ;;
      judged-at) st_judged_at=$v judged_n=$((judged_n + 1)) ;;
      judged-record) st_judged_record=$v judged_n=$((judged_n + 1)) ;;
      judged-box) st_judged_box=$v judged_n=$((judged_n + 1)) ;;
      started-sha) st_started_sha=$v started_n=$((started_n + 1)) ;;
      started-at) st_started_at=$v started_n=$((started_n + 1)) ;;
      started-record) st_started_record=$v started_n=$((started_n + 1)) ;;
      started-box) st_started_box=$v started_n=$((started_n + 1)) ;;
      green-sha) st_green_sha=$v green_n=$((green_n + 1)) ;;
      green-record) st_green_record=$v green_n=$((green_n + 1)) ;;
      *) loop_why="malformed loop-statement output (unknown key '$k')"; return 1 ;;
    esac
  done <"$tests_dir/loop-out"
  is_sha40 "$st_commit" || { loop_why="malformed loop-statement commit '$st_commit'"; return 1; }
  is_graph_word "$st_wave" || { loop_why='malformed loop-statement wave'; return 1; }
  is_graph_word "$st_loop" || { loop_why='malformed loop-statement loop name'; return 1; }
  is_utc_stamp "$st_written" || { loop_why="malformed loop-statement written '$st_written'"; return 1; }
  is_utc_stamp "$st_valid_until" || { loop_why="malformed loop-statement valid-until '$st_valid_until'"; return 1; }
  repo_lc=$(printf '%s' "$loop_repo" | env LC_ALL=C tr '[:upper:]' '[:lower:]')
  st_repo_lc=$(printf '%s' "$st_repo" | env LC_ALL=C tr '[:upper:]' '[:lower:]')
  if [ "$st_repo_lc" != "$repo_lc" ]; then
    loop_why="foreign loop statement (repository '$st_repo', expected '$loop_repo')"
    return 1
  fi
  if [ "$st_branch" != "$loop_branch" ]; then
    loop_why="wrong branch in loop statement (branch '$st_branch', expected '$loop_branch')"
    return 1
  fi
  if [ "$st_backend" != cc ]; then
    loop_why="wrong backend in loop statement (backend '$st_backend', expected 'cc')"
    return 1
  fi
  if ! loop_cmd_is_full_cc "$st_cmd"; then
    loop_why="loop command is not OCANNL's full cc loop ($st_cmd)"
    return 1
  fi
  if [ "$judged_n" = 0 ]; then
    loop_why='no tip judged yet (failing closed)'
    return 1
  fi
  if [ "$judged_n" != 5 ]; then
    loop_why="incomplete loop-statement judged group ($judged_n of 5 facts)"
    return 1
  fi
  is_sha40 "$st_judged_sha" || { loop_why="malformed loop-statement judged-sha '$st_judged_sha'"; return 1; }
  is_utc_stamp "$st_judged_at" || { loop_why="malformed loop-statement judged-at '$st_judged_at'"; return 1; }
  is_graph_word "$st_judged_record" || { loop_why='malformed loop-statement judged-record'; return 1; }
  is_graph_word "$st_judged_box" || { loop_why='malformed loop-statement judged-box'; return 1; }
  if [ "$st_judged_verdict" != pass ]; then
    loop_why="last judged tip was $st_judged_verdict (${st_judged_sha:0:12})"
    return 1
  fi
  if [ "$started_n" != 0 ]; then
    if [ "$started_n" != 4 ]; then
      loop_why="incomplete loop-statement started group ($started_n of 4 facts)"
      return 1
    fi
    is_sha40 "$st_started_sha" || { loop_why="malformed loop-statement started-sha '$st_started_sha'"; return 1; }
    is_utc_stamp "$st_started_at" || { loop_why="malformed loop-statement started-at '$st_started_at'"; return 1; }
    is_graph_word "$st_started_record" || { loop_why='malformed loop-statement started-record'; return 1; }
    is_graph_word "$st_started_box" || { loop_why='malformed loop-statement started-box'; return 1; }
  fi
  if [ "$green_n" != 0 ]; then
    if [ "$green_n" != 2 ]; then
      loop_why="incomplete loop-statement green group ($green_n of 2 facts)"
      return 1
    fi
    is_sha40 "$st_green_sha" || { loop_why="malformed loop-statement green-sha '$st_green_sha'"; return 1; }
    is_graph_word "$st_green_record" || { loop_why='malformed loop-statement green-record'; return 1; }
  fi
  loop_commit=$st_commit
  loop_name=$st_loop
  loop_valid_until=$st_valid_until
  loop_judged_sha=$st_judged_sha
  return 0
}

check_record() {
  "${BASH:-bash}" "$root/tools/owed-run.sh" check "$head" "$@"
}

# admit_owed_needs is the single admission decision shared by `merged_plan` and the main build's
# tests tier (gh-ocannl-2766). It never caches loop statements, keeps loop diagnostics separate
# from `$tests_dir/owed`, and runs `owed-run.sh check` only for needs not admitted by a live loop.
# Returns 0 on admission or definitive/record status in `record_rc`; returns 1 only if `$tests_dir/owed`
# could not be opened.
admit_owed_needs() {
  local n
  loop_eligible=0 loop_admitted=0 record_checked=0 record_rc=0
  loop_needs=() other_needs=() record_needs=()
  loop_commit= loop_name= loop_valid_until= loop_judged_sha= loop_why= loop_refresh=
  if [ "$tests_verdict/$tests/$tests_incomplete" = cross-cutting/list/0 ] && [ -s "$tests_dir/list" ]; then
    for n in "${needs[@]}"; do
      case $n in
        runtest | @test/training/train-?*) loop_needs+=("$n") ;;
        *) other_needs+=("$n") ;;
      esac
    done
    if [ ${#loop_needs[@]} -gt 0 ]; then
      loop_eligible=1
      if check_loop_statement; then
        loop_admitted=1
      fi
    fi
  fi
  if [ "$loop_admitted" = 1 ]; then
    record_needs=(${other_needs[@]+"${other_needs[@]}"})
  else
    record_needs=("${needs[@]}")
  fi
  if [ ${#record_needs[@]} -gt 0 ]; then
    record_checked=1
    # Only a failed open reaches the `return`: the group itself always ends in success.
    { check_record "${record_needs[@]}" || record_rc=$?; } >"$tests_dir/owed" 2>&1 </dev/null || return 1
  fi
  return 0
}

die_plan() { printf '%s: plan: %s\n' "$me" "$*" >&2; exit 1; }

emit_loop_admitted_plan() {
  if [ "$loop_refresh" = 1 ]; then
    die_plan 'moved-base refresh (SHIP_PR_MERGE_REFRESH=1) cannot use compile-only recheck under live integration loop; withholding plan verdict so ship-pr runs full build'
  fi
  echo "ship-pr-merge-plan: admitted $needs_text ($loop_desc)"
}

branch_plan() (
  base=$(git -C "$root" rev-parse --verify --quiet --end-of-options "${plan_base}^{commit}") ||
    die_plan "base revision not found: $plan_base"
  head=$(git -C "$root" rev-parse --verify HEAD) || die_plan 'cannot resolve HEAD'
  [ "$base" != "$head" ] || die_plan 'base and HEAD are the same commit'
  echo "$me: plan: committed head $head against base $base ($plan_base)"
  plan_loop_branch_set=0 plan_loop_branch= plan_loop_branch_why=
  if [ -z "${OCANNL_TOOL_LOOP_BRANCH+x}" ] && [ -z "${SHIP_PR_MERGE_BASE_REF+x}" ]; then
    plan_loop_branch_set=1
    loop_repo=
    if resolve_plan_base_to_loop_branch "$plan_base"; then
      plan_loop_branch=$loop_branch
    else
      plan_loop_branch=
      plan_loop_branch_why=$loop_why
    fi
  fi
  git_vars=$(git -C "$root" rev-parse --local-env-vars) || die_plan 'cannot read Git environment names'
  # The candidate repository must not inherit a caller's alternate index or gitdir.
  # shellcheck disable=SC2086
  unset $git_vars
  unset DUNE_BUILD_DIR DUNE_ROOT
  scratch_parent=$(cd "${TMPDIR:-/tmp}" && pwd -P) || die_plan 'cannot resolve temporary directory'
  if git -C "$scratch_parent" rev-parse --git-dir >/dev/null 2>&1; then
    die_plan 'temporary directory is inside a Git checkout; set TMPDIR outside it'
  fi
  scratch=$(mktemp -d "$scratch_parent/merge-build-plan.XXXXXX") || die_plan 'cannot make a scratch directory'
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'rm -rf "$scratch"' EXIT
  git clone --shared --no-checkout --quiet -- "$root" "$scratch/checkout" ||
    die_plan 'cannot create the candidate repository'
  cd "$scratch/checkout" || die_plan 'cannot enter the candidate repository'
  rc=0
  tree=$(git merge-tree --write-tree "$base" "$head") || rc=$?
  case $rc in
    0) ;;
    1) printf '%s\n' "$tree" >&2; die_plan 'merge conflict' ;;
    *) die_plan "git merge-tree exited $rc" ;;
  esac
  commit=$(git -c user.name=merge-build-plan -c user.email=merge-build-plan@example.invalid \
    commit-tree "$tree" -p "$base" -p "$head" -m 'Candidate merge for the merge-build plan') ||
    die_plan 'cannot create the candidate commit'
  git -c core.hooksPath=/dev/null checkout --quiet --detach "$commit" ||
    die_plan 'cannot check out the candidate merge'
  # A local opam switch is visible from the original checkout only.
  cd "$root" || die_plan 'cannot enter the head checkout'
  find_dune
  cd "$scratch/checkout" || die_plan 'cannot enter the candidate repository'
  set -- --plan-merge
  [ "$all" = 0 ] || set -- "$@" --all
  rc=0
  resolve_reach_cache_dir
  plan_env=()
  if [ "$plan_loop_branch_set" = 1 ]; then
    plan_env+=(OCANNL_TOOL_LOOP_BRANCH="$plan_loop_branch" OCANNL_TOOL_LOOP_BRANCH_WHY="$plan_loop_branch_why")
  fi
  if [ -z "${SHIP_PR_MERGE_REFRESH+x}" ]; then
    plan_env+=(SHIP_PR_MERGE_REFRESH=0 OCANNL_TOOL_LOOP_PLAN_PREVIEW=1)
  fi
  if [ -n "${OCANNL_TOOL_MERGE_BUILD_REACH_CACHE+x}" ] && [ -n "$reach_cache_dir" ]; then
    plan_env+=(OCANNL_TOOL_MERGE_BUILD_REACH_CACHE="$reach_cache_dir")
  fi
  # Affected retains rejected Dune output in TMPDIR for inspection.
  env ${plan_env[@]+"${plan_env[@]}"} TMPDIR="$scratch_parent" \
    "${BASH:-bash}" tools/merge-build-check.sh "$@" </dev/null || rc=$?
  [ "$rc" != 2 ] || die_plan 'the candidate merge does not support plan queries'
  exit "$rc"
)

merged_plan() (
  cd "$root" || exit 1
  read_parents
  tests_dir=$(mktemp -d "${TMPDIR:-/tmp}/merge-build-query.XXXXXX") || die_plan 'cannot make a query directory'
  trap 'rm -rf "$tests_dir"' EXIT
  select_tiers
  show_tiers
  find_dune
  check_switch || die_plan "$switch_why"
  if ! read_tests; then die_plan "tests tier unreadable: $tests_why"; fi
  was_pending=$pending
  cover_tier
  fit_tiers || die_plan "tests tier unreadable: $tests_why"
  show_cover "$was_pending" "$refit"
  [ -z "$fit" ] || echo "$me: tests and harness tiers: $fit"
  apply_harness_owed_need
  [ "$reach_reused" = 0 ] || echo "$me: tests plan: reused cached reach"
  case $tests_verdict/$tests/$tests_incomplete in
    cross-cutting/list/0) echo "$me: tests plan: CROSS-CUTTING (first tier selected)" ;;
    cross-cutting/list/1) echo "$me: tests plan: CROSS-CUTTING (first tier selected, INCOMPLETE)" ;;
    cross-cutting/owed/*) echo "$me: tests plan: CROSS-CUTTING -- $tests_owed is owed" ;;
    incomplete/*) echo "$me: tests plan: INCOMPLETE" ;;
    ok/owed/*)
      # Read off `tests_owed`, which a reused reach restores.
      case $tests_owed in
        *' beside the harnesses '*) echo "$me: tests plan: narrow, over the $TIERS_MAX recorded seconds it shares with the harnesses" ;;
        *' recorded CPU seconds '*) echo "$me: tests plan: narrow, over the merge build limit of $TESTS_CPU_MAX recorded CPU seconds" ;;
        *) echo "$me: tests plan: narrow, over the $TESTS_MAX-alias merge build limit" ;;
      esac ;;
    ok/list/*) echo "$me: tests plan: narrow" ;;
  esac
  show_cross_reason
  show_affected_reason comment-only
  if [ ${#needs[@]} -eq 0 ]; then
    echo "$me: owed-run needs: none"
    echo 'ship-pr-merge-plan: nothing-owed'
  else
    admit_owed_needs || die_plan 'cannot open record-check output file'
    needs_text=$(IFS=' '; printf '%s' "${needs[*]}")
    loop_needs_text=
    [ ${#loop_needs[@]} -eq 0 ] || loop_needs_text=$(IFS=' '; printf '%s' "${loop_needs[*]}")
    record_needs_text=
    [ ${#record_needs[@]} -eq 0 ] || record_needs_text=$(IFS=' '; printf '%s' "${record_needs[*]}")
    if [ "$loop_admitted" = 1 ]; then
      loop_desc="loop=$loop_name commit=$loop_commit valid-until=$loop_valid_until"
      if [ "${OCANNL_TOOL_LOOP_PLAN_PREVIEW:-0}" = 1 ]; then
        echo "$me: integration loop: live statement admits $loop_needs_text ($loop_desc judged=${loop_judged_sha:0:12} pass; --plan --base preview: merge gate auto-admits only once ship-pr sets SHIP_PR_MERGE_BASE_REF and SHIP_PR_MERGE_REFRESH, check via pr-review.sh merge-build --plan-only or publish owed-run waiver)"
      else
        echo "$me: integration loop: live statement admits $loop_needs_text ($loop_desc judged=${loop_judged_sha:0:12} pass)"
      fi
    elif [ "$loop_eligible" = 1 ]; then
      echo "$me: integration loop: not admitting ($loop_why); falling back to owed-run record"
    fi
    if [ "$record_checked" = 0 ]; then
      echo "$me: owed-run needs: $needs_text (live integration loop admits: $loop_desc)"
      show_linux_leg
      emit_loop_admitted_plan
    else
      if [ "$loop_admitted" = 1 ]; then
        case $record_rc in
          0) echo "$me: owed-run needs: $needs_text (live integration loop admits $loop_needs_text: $loop_desc; record admits $record_needs_text)" ;;
          1) echo "$me: owed-run needs: $needs_text (live integration loop admits $loop_needs_text: $loop_desc; record does not admit $record_needs_text; owed-run.sh exit $record_rc)" ;;
          3) echo "$me: owed-run needs: $needs_text (live integration loop admits $loop_needs_text: $loop_desc; record unreadable for $record_needs_text; owed-run.sh exit $record_rc)" ;;
          *) echo "$me: owed-run needs: $needs_text (live integration loop admits $loop_needs_text: $loop_desc; record check failed for $record_needs_text; owed-run.sh exit $record_rc)" ;;
        esac
      else
        case $record_rc in
          0) echo "$me: owed-run needs: $needs_text (record admits)" ;;
          1) echo "$me: owed-run needs: $needs_text (record does not admit; owed-run.sh exit $record_rc)" ;;
          3) echo "$me: owed-run needs: $needs_text (record unreadable; owed-run.sh exit $record_rc)" ;;
          *) echo "$me: owed-run needs: $needs_text (record check failed; owed-run.sh exit $record_rc)" ;;
        esac
      fi
      cat "$tests_dir/owed" || die_plan 'cannot read record-check output'
      show_linux_leg
      case $record_rc in
        0)
          if [ "$loop_admitted" = 1 ]; then
            emit_loop_admitted_plan
          else
            echo "ship-pr-merge-plan: admitted $needs_text"
          fi ;;
        1)
          [ -s "$tests_dir/owed" ] || die_plan 'owed-run.sh check exited 1 with no output'
          echo "ship-pr-merge-plan: unadmitted $record_needs_text" ;;
        3) die_plan "owed-run.sh check could not read the record repository (exit $record_rc)" ;;
        *) die_plan "owed-run.sh check failed (exit $record_rc)" ;;
      esac
    fi
  fi
)

if [ "$harness_table" = 1 ]; then
  print_harness_table "$@"
  exit $?
fi
if [ -n "$plan_base" ]; then
  branch_plan
  exit $?
fi
if [ "$plan_merge" = 1 ]; then
  merged_plan
  exit $?
fi
tests_dir= timing_rows=() build_passed=0
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
trap finish_run EXIT
if [ "$compile_only" = 1 ]; then
  read_parents
  echo "$me: compile tier: dune build @check @test/operations/scans (--compile-only)"
  find_dune
  check_switch || { echo "$me: $switch_why" >&2; exit 1; }
  cd "$root" || exit 1
  run_compile_tier
  pass_build
fi
started=$SECONDS
tests_dir=$(mktemp -d "${TMPDIR:-/tmp}/merge-build-check.XXXXXX") ||
  finish_tier tests "$started" 'cannot make a scratch directory'
read_parents
select_tiers
show_tiers
if [ "$plan" = 1 ]; then
  if { [ "$harness_owed" = 1 ] || [ "$pending_whole_manifest" = 1 ]; } && [ -n "$head" ]; then
    linux_leg_args=--all-harnesses
    show_linux_leg
  fi
  exit 0
fi

find_dune
check_switch || { echo "$me: $switch_why" >&2; exit 1; }
cd "$root" || exit 1
started=$SECONDS
OCANNL_TOOL_FMT_CHECK_SCANS=0 tools/fmt-check.sh </dev/null ||
  finish_tier format "$started" "tools/fmt-check.sh exit $?"
finish_tier format "$started"
run_compile_tier
run_traced_compile_tier
started=$SECONDS
read_tests || finish_tier tests "$started" "$tests_why"
was_pending=$pending
cover_tier
fit_tiers || finish_tier tests "$started" "$tests_why"
apply_harness_owed_need
# Held for the summary: a PR that adds a test counts more here than the base alone does.
[ -z "$fit" ] || timing_rows+=("$me: tests and harness tiers: $fit")
[ "$reach_reused" = 0 ] || timing_rows+=("$me: tests reach: reused cached result")
show_affected_reason comment-only
if [ ${#needs[@]} -gt 0 ]; then
  [ -z "$tests_owed" ] || echo "$me: tests tier: OWED -- $tests_owed did not run here"
  [ "$train_why" = '' ] || echo "$me: tests tier: OWED -- $train_why"
  [ "$linux_why" = '' ] || echo "$me: tests tier: OWED -- $linux_why"
  [ -z "$harness_owed_why" ] || echo "$me: harness tier: OWED -- $harness_owed_why"
  admit_owed_needs || finish_tier tests "$started" 'cannot open record-check output file'
  if [ "$loop_admitted" = 1 ]; then
    loop_needs_text=$(IFS=' '; printf '%s' "${loop_needs[*]}")
    echo "$me: tests tier: live integration loop admits $loop_needs_text"
    timing_rows+=("$me: integration loop: admitted $loop_needs_text (loop=$loop_name commit=$loop_commit valid-until=$loop_valid_until judged=${loop_judged_sha:0:12} pass)")
  fi
  if [ "$record_checked" = 1 ]; then
    while IFS= read -r line; do [ -z "$line" ] || echo "$me:   $line"; done <"$tests_dir/owed"
    if [ "$record_rc" != 0 ]; then
      if [ "$loop_eligible" = 1 ] && [ "$loop_admitted" = 0 ]; then
        echo "$me: integration loop: not admitting ($loop_why)"
      fi
      show_cross_reason
      show_linux_leg
      # The merged tree, which ship-pr's build of the base alone (the base's tree) never prints: a
      # missing record is the merge's own failure, never a shared red `--override` would pass.
      finish_tier tests "$started" "no owed-run record for ${head:0:8} admits the merged tree $(git -C "$root" rev-parse 'HEAD^{tree}'): record the run with tools/owed-run.sh record, or waive it with tools/owed-run.sh waive; tools/owed-run.sh exit $record_rc"
    fi
    if [ "$loop_eligible" = 1 ] && [ "$loop_admitted" = 0 ]; then
      timing_rows+=("$me: integration loop: not admitting ($loop_why); owed-run record admitted")
    fi
  fi
fi
if [ -s "$tests_dir/list" ]; then
  targets=()
  while IFS= read -r line; do [ -z "$line" ] || targets+=("$line"); done <"$tests_dir/list"
  dune build --root . -j "$TEST_JOBS" "${targets[@]}" ||
    finish_tier tests "$started" "dune exit $?"
elif [ "$tests" = list ]; then
  echo "$me: tests tier: the change reaches no per-test alias"
fi
finish_tier tests "$started"
show_cover "$was_pending" "$refit"
if [ "$harness" = 1 ]; then
  started=$SECONDS
  timing_file=$tests_dir/harness-timings
  rc=0
  if [ "$scoped" = 1 ]; then
    OCANNL_TOOL_HARNESS_TIMINGS_FILE=$timing_file \
      tools/test-harnesses.sh --jobs "$SHELL_JOBS" --affected --files "${asked[@]}" </dev/null || rc=$?
    if [ "$rc" = 2 ]; then
      # Every refusal comes before a member starts, so no member's time is spent twice.
      echo "$me: harness tier: the scoped run was refused (exit 2), no member run; running the whole tier"
      scoped=0 rc=0
    fi
  fi
  [ "$scoped" = 1 ] || OCANNL_TOOL_HARNESS_TIMINGS_FILE=$timing_file \
    tools/test-harnesses.sh --jobs "$SHELL_JOBS" </dev/null || rc=$?
  [ "$rc" = 0 ] || finish_tier harness "$started" "tools/test-harnesses.sh exit $rc"
  finish_tier harness "$started"
fi
pass_build
