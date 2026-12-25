#!/usr/bin/env python3
r"""Digest a flushing row-solver trace into distinct row comparisons, solutions and template mints.

Usage: tools/row-trace-compact.py TRACE

TRACE is the flat text ppx_minidebug's flushing backend writes when `row.ml` is built with
OCANNL_LOG_LEVEL_ROW=9 and run with debug_backend=flushing and log_level=9. See the recipe in
.claude/skills/ocannl-debug-tracing/SKILL.md. On stdout the default log_file_stem `debug` prefixes
scope edges and value lines. In a log file it prefixes only scope edges. Both forms are streamed.
test_row_closure_guess produced about 5 MB, test_trial_rollback 838 MB and batch_norm_closure over 3 GB.

Only the following three scopes and `templ_v` produce records. Dimension equations and the call tree
are out of scope. Each distinct call (kind, stage, rendered operands) prints at its first occurrence:

  LINE STAGE RES >= OPND    solve_row_ineq
  LINE STAGE R1 = R2        unify_row
  LINE STAGE V := ROW       record_row_solution

LINE is the 1-based trace line where the scope opens. Operands are the logged arguments on entry.
In particular, `:=` shows the value before the solver substitutes any newly solved dimensions.
Each call's logged stage takes precedence. For older traces, equations and solutions without a
stage inherit the one logged at the start of `process_constraint`. With neither, they show ?.
A row reads `BEG,..V..,DIMS` as in the solver, V the id of the row variable, or `BEG,<bc>,DIMS` for a closed
(Broadcastable) row, with one comma-separated element per axis:

  3          a solved dim of the default basis
  rgb=3      a solved dim of another basis (`bcast_if_1=1` is the broadcast top, not a fixed 1)
  v12        a dim variable
  2*v12+1    an Affine dim, in `Row.dim_to_string`'s notation, as is conv(v12+v13) with a kernel;
             conv_pad(v12+v13) with padding, which that notation leaves out and the solver does not
  (a^b)      a Concat dim

Any other dim prints as its raw sexp, still one element, so that axes are never miscounted. Dropped:
`prov`, `proj_id` and the names of dim variables. A row variable or a dim variable greps back as
`Row_var V` / `(id V)` in the trace.

Each template row variable prints once, indented, as `LINE templ V`, where the cache first hands
it out: the first sighting is the mint, as every later one is a cache hit.

A record that does not parse prints as `LINE STAGE <unparsed>` where it would have stood. The
counts go to stderr. Exit status: 0 for a whole digest; 1 when a record did not parse or the trace
holds no records at all (a build without the gate looks just like a solver with nothing
to do), or its reader left; 2 for a usage error.
"""

import argparse
import os
import re
import sys

# Value lines carry the `debug ` prefix only in stdout's form; scope edges carry it in both.
ARGUMENT = re.compile(r"\s*(?:debug )?(\w+) = (.*)$")
CALLS = ("solve_row_ineq", "unify_row", "record_row_solution")
CALL_BEGIN = re.compile(r"\s*debug (" + "|".join(CALLS) + r") begin\b")
CONSTRAINT_BEGIN = re.compile(r"\s*debug process_constraint begin\b")
STAGE = re.compile(r"\s*(?:debug )?stage = (Stage\w+)\s*$")
# Any scope edge ends the argument list: the arguments are the scope's first log entries.
SCOPE_EDGE = re.compile(r"\s*debug \w+ begin\b|.* - debug \w+ end\s*$")
TEMPLATE = re.compile(r"\s*(?:debug )?templ_v = \(Row_var (\d+)\)")
TOKEN = re.compile(r'[()]|"(?:[^"\\]|\\.)*"|[^\s()"]+')


def parse_sexp(text):
    """One sexp as nested lists of atoms; ValueError unless `text` is exactly one, balanced."""
    stack = [[]]
    for token in TOKEN.findall(text):
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(token)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("not one sexp")
    return stack[0][0]


def fields(pairs):
    """A record's sexp as a dict."""
    return {name: value for name, value in pairs}


def raw(sexp):
    return sexp if isinstance(sexp, str) else "(" + " ".join(map(raw, sexp)) + ")"


def render_dim(sexp):
    """One axis, as `Row.dim_to_string` spells it where the two share a form."""
    kind = sexp[0]
    if kind == "Var":
        return "v" + fields(sexp[1])["id"]
    if kind == "Dim":
        solved = fields(sexp[1])
        basis = solved["basis"]
        return solved["d"] if basis == "default" else f"{basis}={solved['d']}"
    if kind == "Concat":
        return "(" + "^".join(map(render_dim, sexp[1])) + ")"
    if kind == "Affine":
        affine = fields(sexp[1:])
        text = render_dim(affine["over"])
        if affine["stride"] != "1":
            text = f"{affine['stride']}*{text}"
        if affine["stride_offset"] != "0":
            text = f"{text}+{affine['stride_offset']}"
        if affine["conv"]:
            conv = fields(affine["conv"][0])
            kernel = render_dim(conv["kernel"])
            if conv["dilation"] != "1":
                kernel = f"{conv['dilation']}*{kernel}"
            form = "conv_pad" if conv["use_padding"] == "true" else "conv"
            text = f"{form}({text}+{kernel})"
        return text
    return raw(sexp)


def render_row(sexp):
    row = fields(sexp)
    bcast = row["bcast"]
    if bcast == "Broadcastable":
        middle = "<bc>"
    else:
        _, (_, var) = bcast
        middle = f"..{var}.."
    return ",".join([*map(render_dim, row["beg_dims"]), middle, *map(render_dim, row["dims"])])


def render_call(kind, args):
    if kind == "solve_row_ineq":
        return render_row(parse_sexp(args["res"])), ">=", render_row(parse_sexp(args["opnd"]))
    if kind == "unify_row":
        left, right = parse_sexp(args["eq"])
        return render_row(left), "=", render_row(right)
    tag, var = parse_sexp(args["v"])
    if tag != "Row_var" or not isinstance(var, str) or not var.isdigit():
        raise ValueError("expected a row variable")
    return var, ":=", render_row(parse_sexp(args["value"]))


def events(trace):
    """Yields (LINE, KIND, ARGUMENTS) and (LINE, "templ", V) in trace order. ARGUMENTS maps each
    logged argument to its text, which may span lines, and is yielded at the scope's next edge or
    at the end of the trace: a crash can end a trace right inside the call."""
    begun, arguments, name = 0, None, None
    stage = "?"
    expect_stage = False
    for number, line in enumerate(trace, 1):
        # A direct Shape deduction can follow an empty pass that logged a stage
        # even after the last constraint ended.
        if expect_stage:
            logged_stage = STAGE.match(line)
            stage = logged_stage[1] if logged_stage else "?"
        expect_stage = CONSTRAINT_BEGIN.match(line) is not None
        if line.rstrip().endswith(" - debug process_constraint end"):
            stage = "?"
        if arguments is not None:
            if not SCOPE_EDGE.match(line):
                logged = ARGUMENT.match(line)
                if logged:
                    name = logged[1]
                    arguments[name] = logged[2]
                elif name is not None:
                    arguments[name] += line
                continue
            yield begun, kind, arguments
            arguments = None
        call = CALL_BEGIN.match(line)
        if call:
            begun, arguments, name = number, {}, None
            kind = call[1]
            if kind != "solve_row_ineq":
                # A logged stage overwrites this fallback for older traces.
                arguments["stage"] = stage
            continue
        template = TEMPLATE.match(line)
        if template:
            yield number, "templ", template[1]
    if arguments is not None:
        yield begun, kind, arguments


def digest(trace):
    seen = {kind: set() for kind in CALLS}
    calls = dict.fromkeys(CALLS, 0)
    minted = set()
    unparsed = 0
    for line, kind, value in events(trace):
        if kind == "templ":
            if value not in minted:
                minted.add(value)
                print(f"    {line} templ {value}")
            continue
        calls[kind] += 1
        stage = value.get("stage", "?").strip()
        try:
            left, op, right = render_call(kind, value)
        except (IndexError, KeyError, TypeError, ValueError):
            unparsed += 1
            print(f"{line} {stage} <unparsed>")
            continue
        key = (stage, left, right)
        if key not in seen[kind]:
            seen[kind].add(key)
            print(f"{line} {stage} {left} {op} {right}")
    return calls, seen, len(minted), unparsed


def main(argv):
    parser = argparse.ArgumentParser(
        prog="tools/row-trace-compact.py",
        usage=argparse.SUPPRESS,
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("trace", metavar="TRACE")
    trace_path = parser.parse_args(argv).trace
    try:
        trace = open(trace_path, encoding="utf-8", errors="surrogateescape")
    except OSError as e:
        print(f"row-trace-compact: cannot read {trace_path}: {e.strerror}", file=sys.stderr)
        return 2
    with trace:
        calls, seen, mints, unparsed = digest(trace)
    # Here, not at interpreter exit: that is where the last block of a short digest would meet a
    # reader that has left, past any handler.
    sys.stdout.flush()
    counts = ", ".join(f"{calls[k]} {k}, {len(seen[k])} distinct" for k in CALLS)
    print(
        f"row-trace-compact: {counts}, {mints} template mints, {unparsed} unparsed",
        file=sys.stderr,
    )
    empty = not any(calls.values()) and not mints
    if empty:
        print(
            f"row-trace-compact: no row records in {trace_path}: is it a flushing trace of a "
            "build with OCANNL_LOG_LEVEL_ROW=9?",
            file=sys.stderr,
        )
    return 1 if unparsed or empty else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="surrogateescape")
    try:
        sys.exit(main(sys.argv[1:]))
    except BrokenPipeError:
        # A reader such as `head` has what it wanted; the buffered rest must not retry at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
