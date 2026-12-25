#!/usr/bin/env bash
# Hermetic fixtures for tools/row-trace-compact.py: what the digest keeps of a flushing row trace
# (a call once per stage, a template at its mint, one element per axis, the trace line of each),
# in the form stdout gets and the one a log file gets, a trace that ends inside a call, the records
# it cannot read, a trace with nothing in it, and usage errors. Each claim has a negative control,
# a copy of the tool with that guard removed.
#
# The records are spelled as real traces of test/einsum/test_row_closure_guess spell them, wrapping
# and scope edges included, but at a synthetic source location (`fixture/row_solver.ml`), so an
# edit of the real solver does not select this harness (gh-ocannl-2292). Needs python3; a host
# without it skips every leg.
# Live mode reads a completed flushing stdout trace from test_row_closure_guess built with the row
# logging gate. It checks that the live solver still yields all four kinds of records in
# the fixture's forms. Counts, identifiers and timings can vary. See the debug tracing skill for
# capturing the input. The default run uses the synthetic fixtures.
# Usage: tools/test-row-trace-compact.sh [--live TRACE] [--keep] [--only REGEX]
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
live_trace=
harness_own_option --live live_trace 'a trace file'
harness_args "$@"
harness_require python3
harness_scratch test-row-trace-compact
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$HERE/row-trace-compact.py

# P is the prefix of value lines: `debug ` on stdout, none in a log file; scope edges always have it.
P='debug '
# ineq STAGE RES OPND: one call, RES and OPND a row's fields before its `prov`.
ineq() {
  printf '  debug solve_row_ineq begin "fixture/row_solver.ml":4164:31: 12.4ms / 12337791ns\n'
  printf '   %sstage = %s\n' "$P" "$1"
  printf '   %sres = (%s\n (prov (((sh_id 81) (kind Batch)))))\n' "$P" "$2"
  printf '   %sopnd = (%s\n (prov (((sh_id 80) (kind Batch)))))\n' "$P" "$3"
  printf '   debug res_dims_l begin "fixture/row_solver.ml":4172:6: 12.4ms / 12352666ns\n'
  printf '    %sres_dims_l = 0\n' "$P"
  printf '   12.4ms / 12361916ns - debug res_dims_l end\n'
  printf '  12.4ms / 12380958ns - debug solve_row_ineq end\n'
}
templ() { # V
  printf '   debug templ_v begin "fixture/row_solver.ml":4411:10: 12.7ms / 12696833ns\n'
  printf '    %stempl_v = (Row_var %s)\n' "$P" "$1"
  printf '   12.8ms / 12705791ns - debug templ_v end\n'
}
equation() { # RHS [STAGE] (older traces omit the stage on both calls)
  printf '  debug unify_row begin "fixture/row_solver.ml":5876:30: 7.63ms / 7629213ns\n'
  if [ "$#" -eq 2 ]; then printf '   %sstage = %s\n' "$P" "$2"; fi
  printf '   %seq = ((%s)\n (%s))\n' "$P" "$V83" "$1"
  printf '   debug record_row_solution begin "fixture/row_solver.ml":5759:36: 7.7ms / 7697212ns\n'
  if [ "$#" -eq 2 ]; then printf '    %sstage = %s\n' "$P" "$2"; fi
  printf '    %srows = ()\n' "$P"
  printf '    %sv = (Row_var 83)\n' "$P"
  printf '    %svalue = ((beg_dims ()) (dims ())\n (bcast Broadcastable))\n' "$P"
  printf '   7.72ms / 7719208ns - debug record_row_solution end\n'
  printf '  7.73ms / 7720743ns - debug unify_row end\n'
}
V83='(beg_dims ()) (dims ()) (bcast (Row_var (Row_var 83)))'
BC='(beg_dims ()) (dims ()) (bcast Broadcastable)'
ONE='(Dim ((d 1) (basis default) (proj_id ())))'
TOP='(Dim ((d 1) (basis bcast_if_1) (proj_id ())))'
AFFINE='(Affine (stride 2) (over (Var ((id 85) (name (oh)))))
       (conv
        (((dilation 1) (kernel (Var ((id 86) (name (kh)))))
          (use_padding true))))
       (stride_offset 1))'
SYM='(Sym ((sym s3) (sym_basis default) (sym_proj_id ())))'
out=$TMP/out err=$TMP/err

fixture() {
  echo 'BEGIN DEBUG SESSION debug at elapsed 7.26ms / 7254750ns'
  echo 'debug solve_inequalities begin "fixture/row_solver.ml":5354:35: 7.3ms / 7298875ns'
  echo " ${P}stage = Stage1"
  ineq Stage1 "$V83" "$BC"
  ineq Stage1 "$V83" "$BC"
  ineq Stage2 "$V83" "$BC"
  templ 87
  templ 87
  ineq Stage1 "(beg_dims ()) (dims ($ONE)) (bcast Broadcastable)" "(beg_dims ()) (dims ($TOP)) (bcast Broadcastable)"
  ineq Stage1 "(beg_dims ($AFFINE)) (dims ((Concat ($ONE (Var ((id 84) (name ()))))) $SYM)) (bcast (Row_var (Row_var 83)))" "$BC"
  ineq Stage1 "(beg_dims (${AFFINE/use_padding true/use_padding false})) (dims ((Concat ($ONE (Var ((id 84) (name ()))))) $SYM)) (bcast (Row_var (Row_var 83)))" "$BC"
  echo ' 14.1ms / 14101213ns - debug solve_inequalities end'
  local stage
  for stage in Stage1 Stage1 Stage6a; do
    echo ' debug process_constraint begin "fixture/row_solver.ml":8979:35: 14.2ms / 14188748ns'
    echo "  ${P}stage = $stage"
    equation "$BC"
    echo ' 14.3ms / 14209095ns - debug process_constraint end'
  done
  # An empty pass can log a stage after the last constraint and before a direct call.
  echo 'debug solve_inequalities begin "fixture/row_solver.ml":5354:35: 14.4ms / 14396521ns'
  echo " ${P}stage = Stage7"
  echo '14.5ms / 14499530ns - debug solve_inequalities end'
  equation "$BC"
  equation "$BC" Stage2
  # A different enclosing stage distinguishes precedence from filling in a missing stage.
  echo ' debug process_constraint begin "fixture/row_solver.ml":8979:35: 14.6ms / 14600000ns'
  echo "  ${P}stage = Stage1"
  equation "$BC" Stage3
  echo ' 14.7ms / 14700000ns - debug process_constraint end'
}
fixture >"$TMP/trace"
P=
fixture >"$TMP/trace-in-file"
P='debug '
cat >"$TMP/want" <<'WANT'
4 Stage1 ..83.. >= <bc>
24 Stage2 ..83.. >= <bc>
    35 templ 87
40 Stage1 <bc>,1 >= <bc>,bcast_if_1=1
50 Stage1 conv_pad(2*v85+1+v86),..83..,(1^v84),(Sym ((sym s3) (sym_basis default) (sym_proj_id ()))) >= <bc>
64 Stage1 conv(2*v85+1+v86),..83..,(1^v84),(Sym ((sym s3) (sym_basis default) (sym_proj_id ()))) >= <bc>
81 Stage1 ..83.. = <bc>
84 Stage1 83 := <bc>
107 Stage6a ..83.. = <bc>
110 Stage6a 83 := <bc>
121 ? ..83.. = <bc>
124 ? 83 := <bc>
131 Stage2 ..83.. = <bc>
135 Stage2 83 := <bc>
145 Stage3 ..83.. = <bc>
149 Stage3 83 := <bc>
WANT
# The tool's verdict on a trace, into $out and $err, its status in rc.
digest() { # TOOL TRACE
  rc=0
  python3 "$1" "$2" >"$out" 2>"$err" || rc=$?
}
if [ -n "$live_trace" ] && harness_leg 'the live row trace supplies the fixture record forms #live'; then
  digest "$SRC" "$live_trace"
  if [ "$rc" = 0 ] &&
    grep -Eq '^[0-9]+ Stage1 .+ >= .+$' "$out" &&
    grep -Eq '^[0-9]+ Stage(2|3|4|5|6[ab]|7) .+ >= .+$' "$out" &&
    grep -Eq '^[0-9]+ Stage[1-7][ab]? .+ = .+$' "$out" &&
    grep -Eq '^[0-9]+ Stage[1-7][ab]? [0-9]+ := .+$' "$out" &&
    grep -Eq '^ +[0-9]+ templ [0-9]+$' "$out"; then
    report 0 'the live digest has initial and later inequalities, equations, solutions and mints'
  else
    report 1 'the live digest has initial and later inequalities, equations, solutions and mints' "exit $rc; $(cat "$err")"
  fi
fi
check_digest() { # TOOL [TRACE]
  digest "$1" "${2:-$TMP/trace}"
  [ "$rc" = 0 ] && cmp -s "$out" "$TMP/want" &&
    grep -qF 'row-trace-compact: 6 solve_row_ineq, 5 distinct, 6 unify_row, 5 distinct, 6 record_row_solution, 5 distinct, 1 template mints, 0 unparsed' "$err"
}
check_in_file() { check_digest "$1" "$TMP/trace-in-file"; } # TOOL
# A crash inside the call: the arguments are logged, no scope edge follows.
ineq Stage6 "$V83" "$BC" | sed -n 1,6p >"$TMP/crashed"
check_crash() { # TOOL
  digest "$1" "$TMP/crashed"
  [ "$rc" = 0 ] && [ "$(cat "$out")" = '1 Stage6 ..83.. >= <bc>' ]
}
{
  ineq Stage1 "$V83" "$BC"
  ineq Stage2 '(beg_dims ()) (dims (' "$BC"
  ineq Stage3 "$V83" "$BC"
} >"$TMP/damaged"
check_damaged() { # TOOL
  digest "$1" "$TMP/damaged"
  [ "$rc" = 1 ] && [ "$(cat "$out")" = $'1 Stage1 ..83.. >= <bc>\n11 Stage2 <unparsed>\n21 Stage3 ..83.. >= <bc>' ] &&
    grep -qF '1 unparsed' "$err"
}
equation '(dims (' >"$TMP/bad-equation"
check_bad_equation() {
  digest "$1" "$TMP/bad-equation"
  [ "$rc" = 1 ] && [ "$(cat "$out")" = $'1 ? <unparsed>\n4 ? 83 := <bc>' ] &&
    grep -qF '1 unparsed' "$err"
}
equation "$BC" >"$TMP/equation"
check_equation() {
  digest "$1" "$TMP/equation"
  [ "$rc" = 0 ] && [ "$(cat "$out")" = $'1 ? ..83.. = <bc>\n4 ? 83 := <bc>' ]
}
templ 87 >"$TMP/mint"
check_mint() {
  digest "$1" "$TMP/mint"
  [ "$rc" = 0 ] && [ "$(cat "$out")" = '    2 templ 87' ]
}
echo 'a test that logged nothing' >"$TMP/empty"
check_empty() { # TOOL
  digest "$1" "$TMP/empty"
  [ "$rc" = 1 ] && [ ! -s "$out" ] && grep -qF 'OCANNL_LOG_LEVEL_ROW=9' "$err"
}
# faulted NAME OLD NEW: a copy of the tool with OLD replaced, which must exist and still compile.
faulted() {
  python3 - "$SRC" "$TMP/$1.py" "$2" "$3" <<'PYTHON'
import sys
src, dst, old, new = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    text = f.read()
if old not in text:
    sys.exit(f"{old!r} is not in {src}")
text = text.replace(old, new)
compile(text, dst, "exec")
with open(dst, "w", encoding="utf-8") as f:
    f.write(text)
PYTHON
}
# control LABEL CHECK NAME OLD NEW: CHECK refuses the fault, on its output, not on a crash.
control() {
  if ! faulted "$3" "$4" "$5"; then
    report 1 "negative control: $1" 'the fault did not apply'
  elif "$2" "$TMP/$3.py"; then
    report 1 "negative control: $1" 'the oracle accepted the fault'
  elif grep -q Traceback "$err"; then
    report 1 "negative control: $1" "the fault crashed the tool: $(cat "$err")"
  else report 0 "negative control: $1"; fi
}

if harness_leg 'each call prints once per stage, each template once, one element per axis #digest'; then
  if check_digest "$SRC"; then report 0 'the digest of the fixture'
  else report 1 'the digest of the fixture' "exit $rc; $(cat "$out" "$err")"; fi
  control 'a later stage of the same call is kept' check_digest no-stage \
    'key = (stage, left, right)' 'key = (left, right)'
  control 'equations and solutions inherit the constraint stage' check_digest no-inheritance \
    'arguments["stage"] = stage' 'arguments["stage"] = "?"'
  control 'the logged stage overrides a known constraint stage' check_digest prefer-inherited \
    'arguments[name] = logged[2]' 'arguments[name] = stage if name == "stage" and stage != "?" else logged[2]'
  control 'a direct call cannot inherit a closed constraint stage' check_digest no-reset \
    'if line.rstrip().endswith(" - debug process_constraint end"):' 'if False:'
  control 'an empty pass cannot supply the stage of a direct call' check_digest any-stage \
    'if expect_stage:' 'if STAGE.match(line):'
  control 'a template cache hit is no mint' check_digest every-sighting \
    'if value not in minted:' 'if True:'
  control 'the basis of a solved dim is kept' check_digest no-basis \
    'return solved["d"] if basis == "default" else' 'return solved["d"] if True else'
  control 'an Affine dim is one axis' check_digest no-affine 'if kind == "Affine":' 'if kind == "None":'
  control 'padded and unpadded windows stay apart' check_digest no-padding \
    'form = "conv_pad" if conv["use_padding"] == "true" else "conv"' 'form = "conv"'
fi

if harness_leg 'a trace without inequalities can still have records #digest'; then
  if check_equation "$SRC"; then report 0 'an equation and its solution without a preceding stage'
  else report 1 'equation trace' "exit $rc; $(cat "$out" "$err")"; fi
  control 'an equation is visible without inequalities' check_equation no-equation \
    'if call:' 'if call and call[1] != "unify_row":'
  if check_mint "$SRC"; then report 0 'a template mint alone is a record'
  else report 1 'template trace' "exit $rc; $(cat "$out" "$err")"; fi
  control 'a template mint counts toward the verdict' check_mint no-mint ' and not mints' ''
fi

if harness_leg 'a log file, with bare value lines, digests the same #digest'; then
  if check_in_file "$SRC"; then report 0 'the digest of the fixture in a log file'
  else report 1 'the digest of the fixture in a log file' "exit $rc; $(cat "$out" "$err")"; fi
  control 'value lines need no prefix' check_in_file prefix-required '(?:debug )?' 'debug '
fi

if harness_leg 'every printed line number is the trace line of its record #digest'; then
  bad=
  digest "$SRC" "$TMP/trace"
  while read -r n word rest; do
    case "$word $rest" in
      templ\ *) pattern='templ_v = ' ;;
      *' = '*) pattern='debug unify_row begin' ;;
      *' := '*) pattern='debug record_row_solution begin' ;;
      *) pattern='debug solve_row_ineq begin' ;;
    esac
    sed -n "${n}p" "$TMP/trace" | grep -qF "$pattern" || bad="$bad $n"
  done <"$out"
  if [ -s "$out" ] && [ -z "$bad" ]; then report 0 'line numbers resolve to their records'
  else report 1 'line numbers resolve to their records' "off:$bad; $(cat "$out" "$err")"; fi
fi

if harness_leg 'a trace ending inside a call keeps that call #partial'; then
  if check_crash "$SRC"; then report 0 'the last call of a crashed trace'
  else report 1 'the last call of a crashed trace' "exit $rc; $(cat "$out" "$err")"; fi
  control 'the end of the trace closes an open call' check_crash no-eof \
    '    if arguments is not None:
        yield begun, kind, arguments
' ''
fi

if harness_leg 'a record it cannot read is shown and fails the run #partial'; then
  if check_damaged "$SRC"; then report 0 'a damaged record, between two good ones'
  else report 1 'a damaged record, between two good ones' "exit $rc; $(cat "$out" "$err")"; fi
  control 'a damaged record fails the run' check_damaged status-zero \
    'return 1 if unparsed or empty else 0' 'return 0'
  if check_bad_equation "$SRC"; then report 0 'a damaged equation leaves the solution visible'
  else report 1 'damaged equation' "exit $rc; $(cat "$out" "$err")"; fi
  control 'a damaged equation fails the run' check_bad_equation ignore-equation \
    'unparsed += 1' 'unparsed += int(kind != "unify_row")'
fi

if harness_leg 'a trace with no records names the gate and fails #partial'; then
  if check_empty "$SRC"; then report 0 'an empty digest is no verdict'
  else report 1 'an empty digest is no verdict' "exit $rc; $(cat "$out" "$err")"; fi
  control 'an empty digest fails the run' check_empty empty-green \
    'return 1 if unparsed or empty else 0' 'return 1 if unparsed else 0'
fi

if harness_leg 'a reader that has left costs no traceback #usage'; then
  # Its read end closed before the tool starts: which write meets that is then no race. A short
  # digest stays in the buffer to the last flush, a long one overflows it in mid-run.
  ineq Stage1 "$V83" "$BC" >"$TMP/short"
  for i in $(seq 1 1000); do
    ineq Stage1 "(beg_dims ()) (dims ()) (bcast (Row_var (Row_var $i)))" "$BC"
  done >"$TMP/long"
  check_reader_gone() { # TOOL TRACE
    python3 - "$1" "$2" "$err" <<'PYTHON'
import os, subprocess, sys
tool, trace, err = sys.argv[1:]
read_end, write_end = os.pipe()
os.close(read_end)
with open(err, "w") as stderr:
    subprocess.run([sys.executable, tool, trace], stdout=write_end, stderr=stderr)
PYTHON
    [ ! -s "$err" ]
  }
  check_gone_short() { check_reader_gone "$1" "$TMP/short"; } # TOOL
  check_gone_long() { check_reader_gone "$1" "$TMP/long"; } # TOOL
  if check_gone_short "$SRC"; then report 0 'quiet when the last flush meets a closed pipe'
  else report 1 'quiet when the last flush meets a closed pipe' "$(cat "$err")"; fi
  if check_gone_long "$SRC"; then report 0 'quiet when a write in mid-run meets a closed pipe'
  else report 1 'quiet when a write in mid-run meets a closed pipe' "$(cat "$err")"; fi
  gone_control() { # LABEL CHECK NAME OLD NEW: as control, where the fault's only symptom is noise
    if ! faulted "$3" "$4" "$5"; then report 1 "negative control: $1" 'the fault did not apply'
    elif "$2" "$TMP/$3.py"; then report 1 "negative control: $1" 'the oracle accepted the fault'
    else report 0 "negative control: $1"; fi
  }
  gone_control 'the last flush is the tool'"'"'s own' check_gone_short no-flush \
    '    sys.stdout.flush()
' ''
  gone_control 'the closed pipe is handled' check_gone_long loud 'except BrokenPipeError:' \
    'except ZeroDivisionError:'
fi

if harness_leg 'usage errors exit 2 #usage'; then
  if harness_rejected 2 'cannot read' "$out" python3 "$SRC" "$TMP/no-such-trace"; then
    report 0 'a trace that cannot be read exits 2'
  else report 1 'a trace that cannot be read exits 2' "$(cat "$out")"; fi
  if harness_rejected 2 'required: TRACE' "$out" python3 "$SRC"; then report 0 'no trace exits 2'
  else report 1 'no trace exits 2' "$(cat "$out")"; fi
fi
finish
