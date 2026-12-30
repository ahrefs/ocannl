#!/usr/bin/env bash
# Detect persistent skip-coverage and bypass-rate streaks across consecutive
# saved sweep reports (gh-ocannl-2424).
#
# A skip or contention bypass during one sweep can come from a box outage or a busy
# host, while the same claim skipped on every box, the same claim UNVERIFIED, or
# the same unit at 100% bypass across N consecutive sweeps (default N = 3) is
# coverage that silently stopped. This script compares saved reports in
# chronological order and flags any trailing streak of length >= N.
#
# What it reads, as a fail-closed allowlist:
# - Machine-readable verdict summaries (preferred for new runs):
#   - `*-skip-coverage.tsv` produced by `tools/aggregate-skips.sh --summary`:
#     `schema<TAB>2`, `kind<TAB>skip-coverage`, two `dimension` rows (`backend`
#     and `environment`) with mutually consistent status/result/counts, each
#     followed by one `member` row per required backend or box (`completed` or
#     `missing`) and the matching `finding` rows (`FAIL` or `POTENTIAL`), a
#     `skipped-total` row and one `skipped` row per claim that every supplied run
#     skipped, an `evaluated-total` row (`distinct_claims`,
#     `total_evaluations`), and matching `evaluated` rows recording per-claim
#     `OCANNL_TOOL_VERDICT_EVALUATED` counts across the supplied runs (disjoint
#     from findings and skipped claims). `schema<TAB>1`, from before
#     gh-ocannl-3145, has no `member`, `skipped-total` or `skipped` row.
#   - `*-bypass-rates.tsv` produced by `tools/aggregate-bypasses.sh --summary`:
#     `schema<TAB>1`, `kind<TAB>bypass-rates`, one `result` row, one `unit` row
#     per declared unit, and `claim` rows for every reached hatched claim per
#     unit (including 0%-bypass checked claims where `bypassed == 0` and
#     `checked > 0`). Declared unit totals and unverified counts must exactly
#     match the `claim` rows.
#   - Either summary may end with one `commit<TAB><40 lowercase hex digits>` row
#     written by `tools/sweep.sh`. Only this row supplies the grouping key.
# - Legacy saved text reports (kept for older runs that have no `.tsv` summary):
#   - `*-skip-coverage.txt` produced by `tools/aggregate-skips.sh` (optionally
#     prefixed with `tools/sweep.sh`'s header lines; legacy pre-environment
#     reports are accepted with the environment dimension unjudged).
#   - `*-bypass-rates.txt` produced by `tools/aggregate-bypasses.sh` (optionally
#     prefixed with `tools/sweep.sh`'s header line).
# - When reading directories (`--logs-dir`, `--skip-logs-dir`,
#   `--bypass-logs-dir`), only regular files matching
#   `YYYYMMDDTHHMMSSZ-skip-coverage.(tsv|txt)` and
#   `YYYYMMDDTHHMMSSZ-bypass-rates.(tsv|txt)` (up to `--up-to STAMP` if given)
#   are read, in bytewise UTC stamp order; when both `.tsv` and `.txt` exist
#   for a stamp, `.tsv` is selected and a malformed `.tsv` never falls back to
#   `.txt`. Other files (staging files, logs, run records) are ignored.
# - Explicit `--skip-report FILE` and `--bypass-report FILE` accept either a
#   `.tsv` summary or a legacy `.txt` report, reading the named file itself.
# Any unrecognized or truncated line, missing required section, duplicate unit
# or claim within one report, count mismatch, unreadable file or directory, or
# invalid option fails closed with exit 2 for explicit `--skip-report` /
# `--bypass-report` inputs, for directory runs without `--up-to`, and always
# for the report matching `--up-to STAMP` (validated first across both selected
# families). When `--up-to STAMP` is given and an OLDER historical report
# (`< STAMP`) fails parsing (including a corrupted `.tsv`, which still never
# falls back to a sibling `.txt`), that older report is treated as inconclusive
# (neither advancing nor clearing any streak, and if trailing not activating an
# earlier streak), emits `WARNING: malformed history <file> (<reason>)` in the
# report (with control and non-ASCII bytes escaped as `\xHH`) plus a stderr
# diagnostic, and lets streak detection continue across all remaining valid
# reports so one stale or corrupted file never blinds the detector
# (gh-ocannl-2554). I/O and CLI errors always exit 2.
#
# Streak rules (default min-streak N = 3; minimum permitted N = 2):
# N = 3 normally spans three weekly forced sweeps. Within each report family,
# consecutive valid summaries with the same commit are parts of one sweep.
# Bypass counts add across parts. An observation that clears in any part
# wins. The commit and being consecutive are the whole rule: there is no time
# window, so two full sweeps of one commit with no other between are one sweep.
# A report without a commit row (including legacy text) retains its own sweep
# and its legacy rules.
# A change of commit or an intervening report without a usable commit ends
# the group. Report counts below still count files.
# Skip parts are judged per dimension (gh-ocannl-3145):
# - Schema-2 parts naming the same required backends (or boxes) pool those they
#   completed, and are judged by the thresholds of aggregate-skips.sh over the
#   pool: a skip streak advances when the pool covers every required member.
# - Parts that disagree on the required members do not pool. Each required set
#   must be covered by the parts that name it, and one covered set suffices.
# - A schema-1 part names nothing, so it pools with none and advances a streak
#   only if it judged the complete dimension itself.
# - Whatever completes the dimension, a claim advances only if no part of the
#   group cleared it: a schema-2 part with any completed run clears each claim
#   it does not list as skipped, a schema-1 part only where it was complete or partial.
# Parts are not compared in scope: a claim only @slow reaches is absent from a
# part swept without --slow, which clears it as a whole sweep without --slow does.
# 1. `skipped on every box`: `FAIL: skipped on every declared box: ...` and
#    `FAIL: skipped on every required sweep box: ...` normalize to one box-skip
#    dimension so streaks spanning `--unswept-box` adoption do not split.
#    - `environment status: complete`: listed FAIL claims advance (+1); all
#      other claims clear (0).
#    - `environment status: partial`: claims listed in `POTENTIAL` are
#      inconclusive (neither advance nor clear); claims absent from `POTENTIAL`
#      were evaluated on some completed box, so they clear (0).
#    - `environment status: insufficient`/`unavailable` or legacy report:
#      inconclusive for all claims.
# 2. `skipped on every known backend`: `FAIL: skipped on every known backend: ...`
#    follows the symmetric rules under `status:` and backend `POTENTIAL`.
# 3. `unit at 100% bypass`: `<unit>: <B> of <R> ... (<P>%), <C> checked` with
#    `R > 0`, `B == R`, and `C == 0` (judged on exact counts, never the rounded
#    percentage, so `199 of 200 (100%), 1 checked` clears).
#    - `B == R && C == 0`: advances (+1).
#    - `C > 0`: clears (0).
#    - `<unit>: no hatched claim reached`, unit absent, or `NOT AGGREGATED`:
#      inconclusive for that unit.
# 4. `UNVERIFIED bypassed claim`: a hatched claim bypassed on every unit that
#    reached it (`checked == 0` across all reaching units), keyed by
#    `<exe>: <claim>`.
#    - From `.tsv` summaries (which record every reached claim, including
#      0%-bypass checked claims):
#      - Reached with `checked == 0` (`UNVERIFIED`): advances (+1).
#      - Reached with `checked > 0` (including 0%-bypass): clears (0).
#      - Unreached (absent from the summary, e.g. cached in an incremental
#        sweep) or `CLEAR_NONE`/`NOT_AGGREGATED`: inconclusive (neither
#        advances nor clears).
#    - From legacy `.txt` reports without `.tsv`:
#      - Listed under `UNVERIFIED:`: advances (+1).
#      - `result: CLEAR -- no hatched claim was reached` or `NOT AGGREGATED`:
#        inconclusive for all claims.
#      - `result: CLEAR -- every hatched claim reached was checked on some unit`,
#        or `result: UNVERIFIED` not naming the claim: clears (0), since the
#        text report omits `  bypassed` detail lines when `b == 0`.
# Activation: a streak is flagged only when the LATEST sweep in that family is
# itself a hit for the item and its trailing judged streak is >= N. Intervening
# inconclusive reports neither advance nor reset a streak, and a run that did
# not observe the item (e.g. `--only cc` or a partial sweep) does not alert.
#
# Joined verdict of the latest sweep (gh-ocannl-3207): when any skip report was
# read, the report ends with the skip verdict of the latest group of parts, as
# judged above, so a claim skipped everywhere shows the week it happens:
#   joined skip reports: <n> (<file>, ...)
#   joined result: ...               as `result:` of aggregate-skips.sh
#   joined FAIL|POTENTIAL: ...       one line per claim
#   joined environment result: ...   as its `environment result:`
#   joined FAIL|POTENTIAL: ...
# A sweep in one part gets the same lines over its one report. The box wording is
# always `every required sweep box`: a summary does not say whether boxes were
# exempted. These lines never change the exit status. The first line names the
# reports joined, because the grouping can miss a part: a sweep of another commit,
# or a malformed report, between two parts ends the group. Naming the parts with
# `--skip-report` then judges them together. When the latest report is itself
# malformed history, the one result is `joined result: NOT CHECKED -- ...`.
# Not joined here: bypass rates, and which backends or boxes are missing.
#
# What it deliberately does not do: read raw `*.verdict-records`, sweep logs,
# `history.tsv`, or `unit-state/`; open or update GitHub issues (the weekly
# sweep skill files/updates one standing issue per streak for the CI-red
# triage routine to read); or fail `tools/sweep.sh` on a finding.
#
# Usage:
#   tools/sweep-streaks.sh [--min-streak N] --logs-dir DIR [--up-to STAMP]
#   tools/sweep-streaks.sh [--min-streak N] \
#     [--skip-logs-dir DIR] [--bypass-logs-dir DIR] [--up-to STAMP]
#   tools/sweep-streaks.sh [--min-streak N] \
#     [--skip-report FILE]... [--bypass-report FILE]...
#
# A family is judged when at least one valid report from that selected family
# was read. When just one family is judged, the result verdict before the
# first ` -- ` ends in `FOR SKIP REPORTS ONLY` or `FOR BYPASS REPORTS ONLY`.
#
# Exit 0 when no streak reached min-streak and no malformed older historical
# reports were encountered (including when no reports were supplied);
# 1 when one or more streaks reached min-streak (even if malformed older
# historical reports were also skipped, in which case both `STREAK:` and
# `WARNING: malformed history` lines are emitted);
# 2 on CLI/I/O error or a malformed report when `--up-to` is omitted or on the
# `--up-to STAMP` report itself (writes no stdout report);
# 3 when `--up-to STAMP` is given, no streak reached min-streak, and one or
# more older historical reports (< STAMP) were malformed (the report is still
# written with `WARNING: malformed history` lines, reporting `CLEAR WITH
# WARNINGS` over any valid reports or `NOT CHECKED` when none were valid).

set -uo pipefail
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C

exec perl -- "$(dirname -- "$0")/sweep-streaks.pl" "$@"
