#!/usr/bin/env bash
# One literal mutation, one focused test-run, byte-identical restoration.
# Usage: tools/mutation-run.sh <module> <patch-file> <@alias>
#        tools/mutation-run.sh --batch <module> <patch-dir> <@alias>
# Private --perl <module> <expression> <@alias> mode is mutant.sh's entrypoint;
# it shares the baseline, evidence statuses and restoration of literal patches.
# Patch bytes are OLD@@@NEW (exactly one delimiter; no newline is stripped).
# OLD must occur exactly once, including overlapping occurrences. NEW may be empty.
# Where OLD occurs nowhere byte for byte, it may match MODULO WHITESPACE (gh-ocannl-1429), so a
# patch written before `dune fmt` still applies after it, and the reverse: each run of whitespace
# in OLD -- an OCaml string's `\`-newline continuation included -- matches any such run, and
# whitespace just inside a bracket is optional on either side, which is what an ocamlformat
# rewrap changes. That match too must be the only one, overlapping ones included; the report says
# `anchor: matched modulo whitespace`, and NEW replaces the matched bytes verbatim. Only
# whitespace is tolerated: a rewrap that also moves a token (a `|>` to the next line's head, a
# parenthesis added) still needs the patch rewritten.
# --batch runs every `*.patch` in <patch-dir>, sorted by name, against the one module and alias:
# every patch is checked before anything runs (a bad one refuses the batch, exit 2, naming it),
# the BASELINE runs once, then each mutant runs and is restored in turn, its report under a
# `== <patch> ==` header, and a table of outcomes ends the batch: caught (the run's exit 1),
# SURVIVED (0), NO EVIDENCE (4), or the run's other status. The batch exits 0 when every mutant
# was caught, 1 when one survived, 4 when one was no evidence and none survived, else the first
# other status; a signal stops it after restoring the current mutant (128+N), and a deferred or
# failed restoration stops it at once (3).
# Use an otherwise idle, isolated worktree; do not edit the module during the run.
# First the unmutated test runs once, the BASELINE, and must pass: a golden not promoted
# after a change to the test, or a test red on its own, would read every mutant as caught or
# stopped early, so a red baseline refuses (exit 2) before anything is mutated (gh-ocannl-1364).
# Infrastructure refusals (69: DEVICE UNHEALTHY, 75: SLOT REFUSED) retain their status.
# It costs one more test run per mutation; the report names it (`baseline: <run>`).
# The alias names ONE test -- @<dir>/runtest-<name>, slow-<name> or train-<name>
# -- whose golden is <dir>/<name>.expected: a mutated run counts as evidence only
# once it has REACHED ITS LAST ROW (gh-ocannl-1083). The stdout this run wrote
# (<name>.exe.output, .actual or .output under the build tree) must print as
# many rows as the golden -- its own `FAIL: ` rows, Verdict.fail's, beyond those the
# golden has, are no rows of it (gh-ocannl-1364) -- and Verdict must not have printed
# STOPPED EARLY (for an escaping exception, or an exit inside a Verdict.case). Rows short of the
# golden still count as reached when a Verdict.case raised, Verdict's teardown
# ended the process, and its stdout ended on the golden's last row or on a case's
# raise (gh-ocannl-1084); so do rows short only by refusal-manifest marker rows, the
# marker of a claim that failed, when every other row is the golden's, row for row (a
# claim of it may read false), and Verdict's teardown ended the process (gh-ocannl-1216).
# The same holds for a golden's success trailer, its `OK: ` rows (and the blank row
# before them), which a scan prints only when no claim failed.
# Each marker a run omitted is listed with why it did not print (gh-ocannl-1499): the claim behind
# it failed, named as that section's printer said on stderr -- its own claim, or for a direct
# failure the control claim answering for it -- or, with no such line, no failed check is behind
# it, so its claim or refusal did not run.
# A golden ending on a marker section's closing row (`End of synthetic controls.`, printed
# after every marker whatever came before it, gh-ocannl-1251/1318) needs neither: a run whose
# stdout ends on the golden's LAST closing row (as many of them as the golden has) printed
# everything it was going to, so its rows short of the golden are omissions, never a cut -- a
# mutant that silences one refusal while every claim passes is caught -- and a run cut inside
# the markers, missing that row, stopped early. Elsewhere the teardown is all that separates
# a complete failing run from one cut inside its markers or before its trailer. A run
# that stopped early, or never ran (a build failure; an executable the mutation
# left unchanged, so dune reused its result), prints STOPPED EARLY or NEVER RAN
# (NOT COUNTED when two candidates changed) and exits 4 in place of test-run's
# 1 ("caught"), 0 ("survived") or 65 (BUILD FAILED: a mutant that did not compile).
# The false claims are the log's `FAIL: ` claim lines; a Verdict.fail message, which
# prints the same line on stdout too, is listed apart under `failure messages`.
# Exit: test-run's status, 2 for refusal, 3 for deferred/failed restoration,
# 4 for a run that is no evidence (above); signals 128+N.
# A surviving test-run lock prevents automatic restoration; stop the surviving
# workers before manually recovering from the retained copy.
# INT/TERM/HUP cancel and reap test-run before restoration. SIGKILL cannot be
# trapped: its printed recovery copy may be used manually. This temporary copy
# is not durable storage and offers no power-loss/reboot recovery guarantee.
exec perl "$(dirname -- "$0")/mutation-run.pl" "$0" "$@"
