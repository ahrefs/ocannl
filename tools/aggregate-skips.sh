#!/usr/bin/env bash
# Intersect Verdict.skipped records from complete per-backend test runs.
# Backend-scoped records are judged against the backend vocabulary; environment-
# scoped records are judged against the declared measurement-box vocabulary.
#
# A claim absent from one COMPLETE backend run was evaluated there, and so was
# one an EVALUATED record of that run names, whatever another action skipped; a
# claim skipped and never evaluated in every complete run was not.  The caller owns completeness -- the
# sweep passes only forced full-suite units that passed, or whose every failure
# a serial rerun cleared, never incremental runs.
# A box outside the declared matrix is evidence without obligation: a claim it
# executed is not skipped on every box, but its absence never makes the matrix
# incomplete and its skips alone never make a finding.
#
# Each run is the unit's PER-ACTION verdict records (gh-ocannl-1114): the files
# Verdict writes into OCANNL_TOOL_VERDICT_RECORDS, one per action and rewritten
# by each run of that action, concatenated. Every file opens with its
# OCANNL_TOOL_VERDICT_ACTION header, so the input holds each action's final
# attempt and nothing else -- never the merged stderr of a first attempt and its
# retries. A record kind this script does not judge (OCANNL_TOOL_VERDICT_<KIND>
# from a newer Verdict) passes through; any other line, a record before the
# first header, or an input with no header at all -- a swept commit predating
# the per-action records -- makes the run incompatible rather than empty
# evidence, which would read as execution.
#
# Usage:
#   tools/aggregate-skips.sh \
#     [--summary /path/to/skip-coverage.tsv] \
#     --known cc --known multidev_cc --known metal --known cuda --known hip \
#     --known-box m4-max --known-box minix --known-box rog-nv \
#     [--unswept-box m4-pro] \
#     --run cc m4-max /path/to/cc.verdict-records \
#     --run metal m4-max /path/to/metal.verdict-records
#
# `--summary PATH` writes a compact machine-readable TSV summary (schema 2)
# beside the human-readable report on stdout for `tools/sweep-streaks.sh`:
#   schema<TAB>2
#   kind<TAB>skip-coverage
#   dimension<TAB>backend|environment<TAB>status<TAB>result<TAB>completed<TAB>known<TAB>findings_count
#   member<TAB>backend|environment<TAB>name<TAB>completed|missing
#   finding<TAB>backend|environment<TAB>FAIL|POTENTIAL<TAB>executable<TAB>claim
#   skipped-total<TAB>distinct_claims
#   skipped<TAB>backend|environment|both<TAB>executable<TAB>claim
#   evaluated-total<TAB>distinct_claims<TAB>total_evaluations
#   evaluated<TAB>executable<TAB>claim<TAB>count
# `evaluated` rows record per-claim `OCANNL_TOOL_VERDICT_EVALUATED` counts across
# all supplied per-action verdict record files (sorted by executable and claim).
# `member` and `skipped` rows let sweep-streaks.sh judge the parts of a split
# sweep together (gh-ocannl-3145), as this script would have judged all their runs at
# once. A `member` row names each required backend or box; a box that ran without
# being required (undeclared or unswept) has none. A `skipped` row names each claim that
# every supplied run skipped, also where too few runs completed to list findings:
# `backend` when every run's record is backend-scoped, `environment` when some
# run's record is environment-scoped, `both` when both hold.
# Schema 1 had neither kind of row.
# The summary is staged in the target directory and published by atomic rename
# only after input validation and stdout reporting succeed; failing to write it
# exits 2.
#
# `--unswept-box BOX` (repeatable) names a declared measurement box excluded from
# the sweep's required matrix (for example, a Mac peer covered by the local macOS
# lane): the report prints `unswept declared boxes (excluded from required matrix)`,
# scopes its environment completeness and FAIL/PASS wording from "declared boxes"
# to "required sweep boxes", and refuses a box passed as both `--known-box` and
# `--unswept-box` (exit 2).
#
# An outside-sweep record (`Verdict.skipped ~aggregation:(`Outside_sweep owner)`)
# carries a fourth field, its owner -- `ci-step:<workflow>:<alias>:<step>`,
# `ci-job:<workflow>:<job>:<os>:<target>:<alias>`, or
# `plain-run:<alias>:<forcing>` -- and joins neither intersection; the report
# lists each such claim with its owner. An ungrammatical owner, or a backend or
# environment record carrying one, is malformed; an outside-sweep record with no
# owner field is a swept commit predating owners and is listed as such.
#
# Exit 1 means a complete backend or declared-box matrix has a claim skipped in
# every member. Partial coverage is a loud report but exits 0 because an absent
# member may have evaluated the claim. Malformed input exits 2.

set -uo pipefail
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C

known=()
known_boxes=()
unswept_boxes=()
run_backends=()
run_boxes=()
run_records=()
summary_path=
tmp=

die() {
  echo "aggregate-skips: $*" >&2
  exit 2
}

TOOLS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || die "cannot locate tools directory"
[ -r "$TOOLS_DIR/sweep-summary.sh" ] || die "cannot read $TOOLS_DIR/sweep-summary.sh"
# shellcheck source=sweep-summary.sh
. "$TOOLS_DIR/sweep-summary.sh"

cleanup() {
  [ -z "$tmp" ] || rm -rf "$tmp"
  summary_cleanup
}
trap cleanup EXIT

report_line() {
  printf '%s\n' "$1" || die "cannot write report"
}

# A required name becomes a field of the summary's `member` rows.
check_name() { # option name
  case $2 in
    '' | *[[:cntrl:]]*) die "$1 needs a non-empty name without control characters" ;;
  esac
}

while [ $# -gt 0 ]; do
  case $1 in
    --summary)
      [ $# -ge 2 ] || die "--summary needs a file path"
      [ -z "$summary_path" ] || die "--summary given more than once"
      [ -n "$2" ] || die "--summary needs a non-empty path"
      summary_path=$2
      shift 2
      ;;
    --known)
      [ $# -ge 2 ] || die "--known needs a backend"
      check_name --known "$2"
      known+=("$2")
      shift 2
      ;;
    --known-box)
      [ $# -ge 2 ] || die "--known-box needs a box"
      check_name --known-box "$2"
      known_boxes+=("$2")
      shift 2
      ;;
    --unswept-box)
      [ $# -ge 2 ] || die "--unswept-box needs a box"
      unswept_boxes+=("$2")
      shift 2
      ;;
    --run)
      [ $# -ge 4 ] || die "--run needs a backend, box and records file"
      run_backends+=("$2")
      run_boxes+=("$3")
      run_records+=("$4")
      shift 4
      ;;
    *) die "unknown argument: $1" ;;
  esac
done

[ ${#known[@]} -gt 0 ] || die "no known backends supplied"

contains() {
  local wanted=$1 item
  shift
  for item in "$@"; do [ "$item" = "$wanted" ] && return 0; done
  return 1
}

join_by_comma() {
  local out= item
  for item in "$@"; do
    [ -z "$out" ] || out="$out, "
    out="$out$item"
  done
  printf '%s' "$out"
}

for ((i = 0; i < ${#known[@]}; i++)); do
  for ((j = i + 1; j < ${#known[@]}; j++)); do
    [ "${known[$i]}" != "${known[$j]}" ] || die "duplicate known backend '${known[$i]}'"
  done
done

for ((i = 0; i < ${#known_boxes[@]}; i++)); do
  for ((j = i + 1; j < ${#known_boxes[@]}; j++)); do
    [ "${known_boxes[$i]}" != "${known_boxes[$j]}" ] ||
      die "duplicate known box '${known_boxes[$i]}'"
  done
done

for ((i = 0; i < ${#unswept_boxes[@]}; i++)); do
  for ((j = i + 1; j < ${#unswept_boxes[@]}; j++)); do
    [ "${unswept_boxes[$i]}" != "${unswept_boxes[$j]}" ] ||
      die "duplicate unswept box '${unswept_boxes[$i]}'"
  done
  if [ ${#known_boxes[@]} -gt 0 ] && contains "${unswept_boxes[$i]}" "${known_boxes[@]}"; then
    die "box '${unswept_boxes[$i]}' cannot be both known and unswept"
  fi
done

if [ ${#unswept_boxes[@]} -gt 0 ]; then
  box_plural="required sweep boxes"
  box_every="every required sweep box"
else
  box_plural="declared boxes"
  box_every="every declared box"
fi

for ((i = 0; i < ${#run_backends[@]}; i++)); do
  backend=${run_backends[$i]}
  box=${run_boxes[$i]}
  records=${run_records[$i]}
  contains "$backend" "${known[@]}" || die "run names unknown backend '$backend'"
  [ -r "$records" ] || die "cannot read $backend records $records"
done

# The summary's `member` rows of one dimension.
member_rows() {
  local dimension=$1 name state
  local required=("${known[@]}") ran=("${run_backends[@]:-}")
  if [ "$dimension" = environment ]; then
    [ ${#known_boxes[@]} -gt 0 ] || return 0
    required=("${known_boxes[@]}")
    ran=("${run_boxes[@]:-}")
  fi
  for name in "${required[@]}"; do
    state=missing
    ! contains "$name" "${ran[@]}" || state=completed
    printf 'member\t%s\t%s\t%s\n' "$dimension" "$name" "$state" || return
  done
}

# macOS's Bash 3.2 treats an empty [@] expansion as unbound under nounset even
# after [a=()]. Handle it before ANY expansion of run_backends or run_records.
if [ ${#run_backends[@]} -eq 0 ]; then
  report_line "completed backends: <none>"
  report_line "missing backends: $(join_by_comma "${known[@]}")"
  report_line "status: insufficient (0 of ${#known[@]} known backends completed; need at least 2)"
  report_line "result: NOT AGGREGATED"
  if [ ${#known_boxes[@]} -eq 0 ]; then
    report_line "completed boxes: <none>"
    report_line "missing boxes: <none declared>"
    report_line "environment status: unavailable (target declares no measurement-box matrix)"
  else
    report_line "completed boxes: <none>"
    report_line "missing boxes: $(join_by_comma "${known_boxes[@]}")"
    if [ ${#unswept_boxes[@]} -gt 0 ]; then
      report_line "unswept declared boxes (excluded from required matrix): $(join_by_comma "${unswept_boxes[@]}")"
    fi
    report_line "environment status: insufficient (0 of ${#known_boxes[@]} $box_plural completed; need at least 2)"
  fi
  report_line "environment result: NOT AGGREGATED"
  if [ -n "$summary_path" ]; then
    env_status=insufficient
    [ ${#known_boxes[@]} -eq 0 ] && env_status=unavailable
    begin_summary_stage
    {
      printf 'schema\t2\nkind\tskip-coverage\ndimension\tbackend\tinsufficient\tNOT_AGGREGATED\t0\t%d\t0\n' \
        "${#known[@]}" &&
        member_rows backend &&
        printf 'dimension\tenvironment\t%s\tNOT_AGGREGATED\t0\t%d\t0\n' \
          "$env_status" "${#known_boxes[@]}" &&
        member_rows environment &&
        printf 'skipped-total\t0\nevaluated-total\t0\t0\n'
    } >"$summary_stage" || die "cannot write summary $summary_path"
    commit_summary_stage
  fi
  exit 0
fi

completed_backends=()
missing=()
for backend in "${known[@]}"; do
  if contains "$backend" "${run_backends[@]}"; then
    completed_backends+=("$backend")
  else
    missing+=("$backend")
  fi
done

completed_boxes=()
missing_boxes=()
undeclared_boxes=()
if [ ${#known_boxes[@]} -gt 0 ]; then
  for box in "${known_boxes[@]}"; do
    if contains "$box" "${run_boxes[@]}"; then
      completed_boxes+=("$box")
    else
      missing_boxes+=("$box")
    fi
  done
  for box in "${run_boxes[@]}"; do
    contains "$box" "${known_boxes[@]}" && continue
    [ ${#unswept_boxes[@]} -gt 0 ] && contains "$box" "${unswept_boxes[@]}" && continue
    contains "$box" "${undeclared_boxes[@]:-}" || undeclared_boxes+=("$box")
  done
fi

if [ ${#completed_backends[@]} -eq 0 ]; then
  report_line "completed backends: <none>"
else
  report_line "completed backends: $(join_by_comma "${completed_backends[@]}")"
fi
if [ ${#missing[@]} -eq 0 ]; then
  report_line "missing backends: <none>"
else
  report_line "missing backends: $(join_by_comma "${missing[@]}")"
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ocannl-skip-coverage.XXXXXX") ||
  die "cannot create temporary directory"

# A run's skipped claims of one scope: those a SKIP record names and no
# EVALUATED record of the same run does. The run is every action of the unit
# concatenated, and one executable under two stanzas is two actions -- the
# default run skipping a configuration-gated leg, a `-tf32` rule evaluating it:
# the box evaluated that claim, whatever its sibling action skipped. Records
# from before Verdict wrote EVALUATED carry none, and judge as they always did.
extract_claims() {
  local scope=$1 records=$2
  awk '
    index($0, "OCANNL_TOOL_VERDICT_ACTION\t") == 1 { actions++; next }
    index($0, "OCANNL_TOOL_VERDICT_SKIP\t") == 1 {
      if (!actions) malformed = 1
      record = substr($0, length("OCANNL_TOOL_VERDICT_SKIP\t") + 1)
      fields = split(record, part, "\t")
      # An outside-sweep record names its owner in a fourth field
      # (Verdict.sweep_owner_field, gh-ocannl-926); the other scopes carry
      # none. An extra field or an ungrammatical owner (a control character
      # included, which Verdict never writes) is malformed. Three
      # fields are a Verdict predating owners -- the current one refuses to write one
      # -- reported as such, as records predating EVALUATED judge as before.
      if (part[1] == "outside-sweep") {
        if (fields < 3 || fields > 4 || part[2] == "" || part[3] == "" ||
            part[2] ~ /[[:cntrl:]]/ || part[3] ~ /[[:cntrl:]]/ ||
            (fields == 4 && (part[4] !~ /^(ci-step:[^:]+:[^:]+:.+|ci-job:[^:]+:[^:]+:[^:]+:[^:]+:.+|plain-run:[^:]+:.+)$/ ||
                             part[4] ~ /[[:cntrl:]]/)))
          malformed = 1
        else if (scope == "outside-sweep") {
          skipped[part[2] "\t" part[3]] = 1
          owner[part[2] "\t" part[3]] = (fields == 4 ? part[4] : "")
        }
      }
      else if (fields != 3 || part[2] == "" || part[3] == "" ||
               part[2] ~ /[[:cntrl:]]/ || part[3] ~ /[[:cntrl:]]/) malformed = 1
      else if (part[1] == scope || (scope == "sweep" &&
               (part[1] == "backend" || part[1] == "environment")))
        skipped[part[2] "\t" part[3]] = 1
      else if (part[1] != "backend" && part[1] != "environment") malformed = 1
      next
    }
    index($0, "OCANNL_TOOL_VERDICT_EVALUATED\t") == 1 {
      if (!actions) malformed = 1
      record = substr($0, length("OCANNL_TOOL_VERDICT_EVALUATED\t") + 1)
      fields = split(record, part, "\t")
      if (fields != 2 || part[1] == "" || part[2] == "" ||
          part[1] ~ /[[:cntrl:]]/ || part[2] ~ /[[:cntrl:]]/) malformed = 1
      else evaluated[part[1] "\t" part[2]] = 1
      next
    }
    /^OCANNL_TOOL_VERDICT_[A-Z][A-Z_]*\t/ { if (!actions) malformed = 1; next }
    { malformed = 1 }
    END {
      if (malformed || !actions) exit 3
      for (claim in skipped) if (!(claim in evaluated)) {
        if (scope == "outside-sweep") print claim "\t" owner[claim]
        else print claim
      }
    }
  ' scope="$scope" "$records" | env LC_ALL=C sort -u
}

intersect_claims() {
  local scope=$1 destination=$2
  shift 2
  local runs=("$@")
  extract_claims "$scope" "${runs[0]}" >"$destination" ||
    die "cannot extract compatible skip records from ${runs[0]}"
  for ((i = 1; i < ${#runs[@]}; i++)); do
    extract_claims "$scope" "${runs[$i]}" >"$tmp/next-$scope" ||
      die "cannot extract compatible skip records from ${runs[$i]}"
    LC_ALL=C comm -12 "$destination" "$tmp/next-$scope" >"$tmp/intersection-$scope" ||
      die "cannot intersect skip records"
    mv "$tmp/intersection-$scope" "$destination" || die "cannot advance skip intersection"
  done
}

# Scope is an observation, not part of a claim's identity. A claim can be
# backend-gated in one run and configuration-gated in another. Backend findings
# still require backend-scoped records in every run. Environment ownership,
# however, is established by an environment record in ANY run; once owned,
# either ordinary scope means that run did not execute the claim.
# Every run is environment evidence, declared box or not: an execution on an
# undeclared box (tuf beside minix for hip) proves the claim is reachable.
# Only completeness is judged against the declaration.
intersect_claims backend "$tmp/common-backend" "${run_records[@]}"
intersect_claims sweep "$tmp/common-sweep" "${run_records[@]}"
: >"$tmp/environment-owned-unsorted"
for records in "${run_records[@]}"; do
  extract_claims environment "$records" >>"$tmp/environment-owned-unsorted" ||
    die "cannot extract compatible skip records from $records"
done
LC_ALL=C sort -u "$tmp/environment-owned-unsorted" >"$tmp/environment-owned" ||
  die "cannot collect environment-owned claims"
LC_ALL=C comm -12 "$tmp/environment-owned" "$tmp/common-sweep" \
  >"$tmp/common-environment" || die "cannot select environment-owned skip records"

failed=0
b_sum_status=
b_sum_result=
b_sum_count=0
e_sum_status=
e_sum_result=
e_sum_count=0
e_sum_completed=0
e_sum_known=0

if [ ${#completed_backends[@]} -lt 2 ]; then
  b_sum_status=insufficient
  b_sum_result=NOT_AGGREGATED
  report_line "status: insufficient (${#completed_backends[@]} of ${#known[@]} known backends completed; need at least 2)"
  report_line "result: NOT AGGREGATED"
else
  common_count=$(wc -l <"$tmp/common-backend" | tr -d ' ') || die "cannot count common skip records"
  if [ ${#missing[@]} -eq 0 ]; then
    b_sum_status=complete
    report_line "status: complete (${#completed_backends[@]} of ${#known[@]} known backends completed)"
    if [ "$common_count" -eq 0 ]; then
      b_sum_result=PASS
      report_line "result: PASS -- no claim was skipped on every known backend"
    else
      b_sum_result=FAIL
      b_sum_count=$common_count
      report_line "result: FAIL -- $common_count claim(s) skipped on every known backend"
      while IFS=$'\t' read -r test_id claim; do
        printf 'FAIL: skipped on every known backend: %s: %s\n' "$test_id" "$claim" ||
          die "cannot write report"
      done <"$tmp/common-backend"
      failed=1
    fi
  else
    b_sum_status=partial
    report_line "status: partial (${#completed_backends[@]} of ${#known[@]} known backends completed)"
    if [ "$common_count" -eq 0 ]; then
      b_sum_result=CLEAR
      report_line "result: CLEAR across completed backends -- absent backends remain unknown"
    else
      b_sum_result=POTENTIAL
      b_sum_count=$common_count
      report_line "result: POTENTIAL -- $common_count claim(s) skipped on every completed backend; absent backends remain unknown"
      while IFS=$'\t' read -r test_id claim; do
        printf 'POTENTIAL: skipped on every completed backend: %s: %s\n' "$test_id" "$claim" ||
          die "cannot write report"
      done <"$tmp/common-backend"
    fi
  fi
fi

if [ ${#known_boxes[@]} -eq 0 ]; then
  e_sum_status=unavailable
  e_sum_result=NOT_AGGREGATED
  report_line "completed boxes: <none>"
  report_line "missing boxes: <none declared>"
  report_line "environment status: unavailable (target declares no measurement-box matrix)"
  report_line "environment result: NOT AGGREGATED"
else
  e_sum_completed=${#completed_boxes[@]}
  e_sum_known=${#known_boxes[@]}
  if [ ${#completed_boxes[@]} -eq 0 ]; then
    report_line "completed boxes: <none>"
  else
    report_line "completed boxes: $(join_by_comma "${completed_boxes[@]}")"
  fi
  if [ ${#missing_boxes[@]} -eq 0 ]; then
    report_line "missing boxes: <none>"
  else
    report_line "missing boxes: $(join_by_comma "${missing_boxes[@]}")"
  fi
  if [ ${#unswept_boxes[@]} -gt 0 ]; then
    report_line "unswept declared boxes (excluded from required matrix): $(join_by_comma "${unswept_boxes[@]}")"
  fi
  if [ ${#undeclared_boxes[@]} -gt 0 ]; then
    report_line "undeclared boxes (their executions count, their absence does not): $(join_by_comma "${undeclared_boxes[@]}")"
  fi

  if [ ${#missing_boxes[@]} -eq 0 ]; then
    e_sum_status=complete
    environment_count=$(wc -l <"$tmp/common-environment" | tr -d ' ') ||
      die "cannot count common environment skip records"
    report_line "environment status: complete (${#completed_boxes[@]} of ${#known_boxes[@]} $box_plural completed)"
    if [ "$environment_count" -eq 0 ]; then
      e_sum_result=PASS
      report_line "environment result: PASS -- no claim was skipped on $box_every"
    else
      e_sum_result=FAIL
      e_sum_count=$environment_count
      report_line "environment result: FAIL -- $environment_count claim(s) skipped on $box_every"
      while IFS=$'\t' read -r test_id claim; do
        printf 'FAIL: skipped on %s: %s: %s\n' "$box_every" "$test_id" "$claim" ||
          die "cannot write report"
      done <"$tmp/common-environment"
      failed=1
    fi
  elif [ ${#completed_boxes[@]} -lt 2 ]; then
    e_sum_status=insufficient
    e_sum_result=NOT_AGGREGATED
    report_line "environment status: insufficient (${#completed_boxes[@]} of ${#known_boxes[@]} $box_plural completed; need at least 2 unless the matrix is complete)"
    report_line "environment result: NOT AGGREGATED"
  else
    e_sum_status=partial
    environment_count=$(wc -l <"$tmp/common-environment" | tr -d ' ') ||
      die "cannot count common environment skip records"
    report_line "environment status: partial (${#completed_boxes[@]} of ${#known_boxes[@]} $box_plural completed)"
    if [ "$environment_count" -eq 0 ]; then
      e_sum_result=CLEAR
      report_line "environment result: CLEAR across completed boxes -- absent boxes remain unknown"
    else
      e_sum_result=POTENTIAL
      e_sum_count=$environment_count
      report_line "environment result: POTENTIAL -- $environment_count claim(s) skipped on every completed box; absent boxes remain unknown"
      while IFS=$'\t' read -r test_id claim; do
        printf 'POTENTIAL: skipped on every completed box: %s: %s\n' "$test_id" "$claim" ||
          die "cannot write report"
      done <"$tmp/common-environment"
    fi
  fi
fi

# Claims another checked run owns (Verdict's `Outside_sweep`): neither
# intersection judges them, and the report names each one's owner, which
# test/operations/sweep_owner_scan holds to an existing matrix.
: >"$tmp/outside-unsorted"
for records in "${run_records[@]}"; do
  extract_claims outside-sweep "$records" >>"$tmp/outside-unsorted" ||
    die "cannot extract compatible skip records from $records"
done
LC_ALL=C sort -u "$tmp/outside-unsorted" >"$tmp/outside" ||
  die "cannot collect outside-sweep skip records"
while IFS=$'\t' read -r test_id claim owner; do
  if [ -n "$owner" ]; then
    printf 'outside the sweep: %s: %s -- owned by %s\n' "$test_id" "$claim" "$owner"
  else
    printf 'outside the sweep: %s: %s -- owner not recorded (a swept commit predating gh-ocannl-926)\n' \
      "$test_id" "$claim"
  fi || die "cannot write report"
done <"$tmp/outside"

if [ -n "$summary_path" ]; then
  # Collect per-claim evaluation counts across all supplied per-action records
  # (already validated by extract_claims above).
  awk '
    BEGIN { FS = "\t" }
    index($0, "OCANNL_TOOL_VERDICT_EVALUATED\t") == 1 {
      count[$2 "\t" $3]++
    }
    END {
      for (k in count) printf "%s\t%d\n", k, count[k]
    }
  ' "${run_records[@]}" | env LC_ALL=C sort >"$tmp/evaluated-counts" ||
    die "cannot collect evaluated claim counts"
  eval_distinct=0
  eval_total=0
  read -r eval_distinct eval_total < <(
    awk 'BEGIN { FS = "\t"; d = 0; t = 0 } { d++; t += $3 } END { printf "%d %d\n", d, t }' \
      "$tmp/evaluated-counts"
  ) || die "cannot total evaluated claim counts"

  skipped_distinct=$(wc -l <"$tmp/common-sweep" | tr -d ' ') || die "cannot count skipped claims"

  begin_summary_stage
  {
    printf 'schema\t2\nkind\tskip-coverage\ndimension\tbackend\t%s\t%s\t%d\t%d\t%d\n' \
      "$b_sum_status" "$b_sum_result" "${#completed_backends[@]}" "${#known[@]}" "$b_sum_count" &&
      member_rows backend &&
      if [ "$b_sum_count" -gt 0 ]; then
        awk -v v="$b_sum_result" 'BEGIN { FS = "\t" } { printf "finding\tbackend\t%s\t%s\t%s\n", v, $1, $2 }' \
          "$tmp/common-backend"
      fi &&
      printf 'dimension\tenvironment\t%s\t%s\t%d\t%d\t%d\n' \
        "$e_sum_status" "$e_sum_result" "$e_sum_completed" "$e_sum_known" "$e_sum_count" &&
      member_rows environment &&
      if [ "$e_sum_count" -gt 0 ]; then
        awk -v v="$e_sum_result" 'BEGIN { FS = "\t" } { printf "finding\tenvironment\t%s\t%s\t%s\n", v, $1, $2 }' \
          "$tmp/common-environment"
      fi &&
      printf 'skipped-total\t%d\n' "$skipped_distinct" &&
      awk '
        FILENAME == ARGV[1] { backend[$0]; next }
        FILENAME == ARGV[2] { environment[$0]; next }
        {
          scope = !($0 in backend) ? "environment" : ($0 in environment) ? "both" : "backend"
          print "skipped\t" scope "\t" $0
        }
      ' "$tmp/common-backend" "$tmp/common-environment" "$tmp/common-sweep" &&
      printf 'evaluated-total\t%d\t%d\n' "$eval_distinct" "$eval_total" &&
      if [ "$eval_distinct" -gt 0 ]; then
        awk 'BEGIN { FS = "\t" } { printf "evaluated\t%s\t%s\t%s\n", $1, $2, $3 }' \
          "$tmp/evaluated-counts"
      fi
  } >"$summary_stage" || die "cannot write summary $summary_path"
  commit_summary_stage
fi

exit "$failed"
