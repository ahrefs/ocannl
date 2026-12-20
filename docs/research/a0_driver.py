"""Test the Stage1 pass recurrence on a trusted, committed OCANNL revision.

Run python3 docs/research/a0_driver.py --rev 066d80828. See a0-driver.md.
"""

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = "066d80828b6bcfe527c3c1b8591422ec0d87b602"
TARGET = "test_row_glb_reach"

LOG = r"""
let driver_log =
  Stdlib.open_out_gen [Stdlib.Open_wronly; Stdlib.Open_append; Stdlib.Open_creat] 0o600 TRACE_FILE
"""

EXPECTED = "let driver_expected_middle : constraint_ option ref = ref None\n"

IDS = r"""
  let pass = ref 0 and seen = ref [] in
  let name c =
    match List.find !seen ~f:(fun (_, d) -> equal_constraint_up_to_origin c d) with
    | Some (id, _) -> id
    | None ->
        let kind = match c with
        | Row_ineq _ ->
            (match !driver_expected_middle with
             | Some wanted when equal_constraint_up_to_origin c wanted -> "M"
             | _ -> "R")
        | Row_eq _ -> "E"
        | Dim_ineq {from_=Sexp.List []; _} -> "d"
        | Dim_ineq _ -> "i" | Dim_eq _ -> "e"
        | _ -> failwith "unexpected job in Stage1 probe"
        in
        let id = kind ^ Int.to_string (List.length !seen) in
        seen := (id, c) :: !seen;
        id
  in
  let names jobs = String.concat ~sep:" " (List.map jobs ~f:name) in
"""

CALL = r"""
        let snapshot = Session.fingerprint () and mark = var_mark () and before = env in
        let more_ineqs, env = process_constraint env ineq in
        let stable = bindings_unchanged before env && mark = var_mark ()
          && not (Session.mutated_since snapshot) in
        Stdlib.Printf.fprintf driver_log "%s %s %s\n%!"
          (if stable then "=" else "+") (name ineq) (names (List.rev more_ineqs));
"""

PASS = r"""
    if !pass = PASS_COUNT then raise Stdlib.Exit;
    Int.incr pass;
    Stdlib.Printf.fprintf driver_log "in %s\n%!" (names ineqs);
"""

RESULT = r"""
    Stdlib.Printf.fprintf driver_log "out %s\n%!" (names ineqs');
"""

CASES = r"""
open Ocannl

let row () = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ())
let var () = Row.Var (Row.get_var ())
let two = Row.get_default_dim ~d:2 ()
let four = Row.get_default_dim ~d:4 ()
let le res opnd = Row.Row_ineq {res; opnd; origin=[]}
let pin d1 = Row.Dim_eq {d1; d2=two; origin=[]}

let run ?middle label jobs =
  Row.driver_expected_middle := middle;
  Stdlib.Printf.fprintf driver_log "case %s\n%!" label;
  let outcome =
    match Row.solve_inequalities ~stage:Stage1 jobs Row.empty_env with
    | pending, _ -> "return " ^ Stdlib.string_of_int (Stdlib.List.length pending)
    | exception Stdlib.Exit -> "prefix"
    | exception Row.Shape_error (msg,_) -> failwith msg
  in
  Stdlib.Printf.fprintf driver_log "end %s\n%!" outcome

let probe label jobs =
  let v = row () and w = row () in
  let x = var () and y = var () in
  let r = {v with beg_dims=[two]; dims=[four]} in
  let q = {v with dims=[Row.Concat [x;y]]} in
  (* Construct the expected residual directly from the fresh input heads.
     In shift it is the literal 2 that remains, never the concatenation. *)
  let middle = match label with
    | "sum" | "cap" -> Some (le {v with beg_dims=[two]} v)
    | "shift" -> Some (le {v with beg_dims=[two]} {w with dims=[two]})
    | _ -> None
  in
  run ?middle label (jobs v w x y r q)

let () =
  probe "sum" (fun _ _ _ _ r q -> [le r q]);
  probe "cap" (fun v _ x y r _ -> [le {r with dims=[Row.Concat [x;two]]} {v with dims=[y]}]);
  probe "shift" (fun _ w x y r _ -> [le r {w with dims=[two;Row.Concat [x;y]]}]);
  probe "pinned" (fun _ _ x y r q -> [pin x; pin y; le r q]);
  probe "rigid" (fun v _ _ _ r _ -> [le r {v with dims=[four]}]);
  probe "variable" (fun v _ x y r _ ->
    [Row.Dim_ineq {res=four; opnd=x; from_=Base.Sexp.List []; origin=[]};
     le {r with dims=[x]} {v with dims=[y]}]);
  for a = 0 to 2 do
    for b = 0 to 2 do
      for c = 0 to 2 do
        for d = 0 to 2 do
          let side (v : Row.t) l r =
            let axes n = Stdlib.List.init n (fun _ -> two) in
            {v with beg_dims=axes l; dims=axes r}
          in
          let probe tag u =
            run (Stdlib.Printf.sprintf "%s%d%d%d%d" tag a b c d)
              [le (side (row ()) a b) (side u c d)]
          in
          probe "open" (row ());
          if a+b >= c+d then (
            let v = row () in
            run (Stdlib.Printf.sprintf "self%d%d%d%d" a b c d)
              [le (side v a b) (side v c d)])
        done
      done
    done
  done
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def instrument(tree, output, passes):
    path = tree / "tensor/row.ml"
    code = path.read_text()
    log = LOG.replace("TRACE_FILE", json.dumps(str(output)))
    changes = [
        ("let%debug4_sexp rec solve_inequalities", log + EXPECTED, ""),
        ("  let env = add_zero_permissions ~discardable_vars ~emptiable_vars ~non_zero_vars env in",
         "", IDS),
        ("        let more_ineqs, env = process_constraint env ineq in", CALL, None),
        ("    let pass_env = env in", PASS.replace("PASS_COUNT", str(passes)), ""),
        ("    let settle () =\n      match settle_window", RESULT, ""),
    ]
    for old, before, after in changes:
        require(code.count(old) == 1, "observer site moved: " + old)
        code = code.replace(old, before + ("" if after is None else old + after))
    path.write_text(code)
    with path.with_suffix(".mli").open("a") as interface:
        interface.write("\nval driver_expected_middle : constraint_ option ref\n")
    probe = tree / "test/einsum" / TARGET
    probe.with_suffix(".ml").write_text(log + CASES)
    probe.with_suffix(".expected").write_text("")


def capture(rev, passes):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"],
        cwd=ROOT, text=True,
    ).strip()
    print("source", sha, flush=True)
    with tempfile.TemporaryDirectory(prefix="a0-driver-") as directory:
        output = Path(directory) / "events"
        tree = Path(directory) / "repo"
        subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", ROOT, tree], check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", sha], cwd=tree, check=True)
        instrument(tree, output, passes)
        subprocess.run(["tools/test-run.sh", "run", "--expect-backend", "cc", "build",
                        f"@test/einsum/runtest-{TARGET}", "-j", "3"],
                       cwd=tree, env={**os.environ, "OCANNL_BACKEND": "cc"}, check=True)
        return sha, output.read_text().splitlines()


def pass_stream(events):
    """Reconstruct the ordered word from the separately recorded per-job results."""
    events = iter(events)
    for line in events:
        marker, name = line.split()
        require(marker == "case", line)
        history = []
        while True:
            marker, *before = next(events).split()
            if marker == "end":
                require(history, f"{name}: missing passes")
                yield name, history, before
                break
            require(marker == "in", f"{name}: missing input")
            if history:
                require(history[-1][2] == before, f"{name}: unexpected queue between passes")
            jobs, flat = [], []
            for job in before:
                status, source, *children = next(events).split()
                require(status in ("=", "+") and source == job, f"{name}: input drift")
                jobs.append((status, source, children))
                flat.extend(children)
            marker, *after = next(events).split()
            require(marker == "out" and after == flat, f"{name}: ordered replay differs")
            history.append((before, jobs, after))


def frozen(history):
    rules = {}
    for _, jobs, _ in history:
        for status, x, children in jobs:
            require(status == "=", f"{x}: mutation in stationary segment")
            require(rules.setdefault(x, children) == children, f"{x}: inconsistent rule")
    require(all(y in rules for ys in rules.values() for y in ys), "missing rule")
    return rules


def certificate(rules):
    """Compute Shape.Epoch.Certificate by increasing depth until saturation."""
    dead, known = set(), set()
    depth = 0
    while True:
        held = {x for x, ys in rules.items() if [y for y in ys if y not in dead] == [x]}
        covered = known | held
        if covered == rules.keys():
            return depth
        dying = {x for x, ys in rules.items() if dead.issuperset(ys)}
        children = {x for x, ys in rules.items() if covered.issuperset(ys)}
        require(dying != dead or children != known, "uncertified terminal rules")
        dead, known = dying, children
        depth += 1


WITNESSES = {"sum", "shift", "cap"}


def growth(name, history):
    # After two passes, both patterns have reached a stationary suffix.
    if name == "cap":
        x, q = "d2", ["i1", "R0"]
    else:
        x, q = "e3", ["e2", "i1", "R0"]
    rules = frozen(history[2:])
    require(rules[x] == [x], f"{name}: job not persistent")
    require([y for j in q for y in rules[j]] == [x] + q, f"{name}: failed growth witness")
    for n, (before, _, after) in enumerate(history[2:]):
        require(before == [x] * n + q and after == [x] + before, f"{name}: unexpected pass")


def factored(name, history):
    # The observer distinguishes the expected literal middle (M) from
    # every other row inequality (R), even if its position is unchanged.
    require(history[0][2] == ["i1", "M2"], f"{name}: wrong unpaired middle")
    if name == "cap":
        words = [["R0"], ["i1", "M2"], ["M2"], ["M2"]]
    else:
        words = [["R0"], ["i1", "M2"], ["e3", "M2"], ["e4", "M2"], ["e4", "M2"]]
        require(frozen(history) == {
            "R0": ["i1", "M2"], "i1": ["e3"], "M2": ["M2"], "e3": ["e4"], "e4": ["e4"],
        }, f"{name}: does not instantiate Shape.Epoch.factored")
    require([history[0][0]] + [after for _, _, after in history] == words,
            f"{name}: expected only the unpaired middle to be retried")


def replay(events, passes, expect):
    seen, growing = set(), set()
    totals, depths = Counter(), Counter()
    for name, history, end in pass_stream(events):
        require(name not in seen, "duplicate case")
        seen.add(name)
        before, _, after = history[-1]
        totals["passes"] += len(history)
        totals["calls"] += sum(len(jobs) for _, jobs, _ in history)
        if end == ["prefix"]:
            require(name in WITNESSES and len(history) == passes, f"{name}: unfinished run")
            growth(name, history)
            growing.add(name)
            outcome = "growth"
        else:
            require(end == ["return", str(len(after))], f"{name}: lost jobs at return")
            if name in WITNESSES and expect == "factored":
                factored(name, history)
            if after:
                require(before == after, f"{name}: returned on changing word")
                outcome = "stationary"
            else:
                outcome = "empty"
            # Cover the entire final segment of observationally quiet passes.
            start = max((n + 1 for n, (_, jobs, _) in enumerate(history)
                         if any(status == "+" for status, _, _ in jobs)), default=0)
            tail = history[start:]
            if tail:
                depth = certificate(frozen(tail))
                require(len(tail) <= depth + 1, f"{name}: exceeded certificate bound")
                depths[depth] += 1
            else:
                require(not after, f"{name}: changed during final nonempty pass")
                totals["changed_then_empty"] += 1
        totals[outcome] += 1
        if name in WITNESSES:
            print(name, outcome, "passes", len(history), "pending", len(after))
    require(len(seen) == 137 and seen.issuperset(WITNESSES), "incomplete sample")
    print("cases", len(seen), dict(totals), "quiet suffix depths", dict(depths))
    require(growing == (WITNESSES if expect == "growth" else set()), "unexpected outcomes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD", help="trusted local git commit")
    parser.add_argument("--passes", type=int, default=24, help="observation length per case")
    parser.add_argument("--expect", choices=["growth", "return", "factored"],
                        help="defaults to growth for the archived commit, return elsewhere")
    args = parser.parse_args()
    if args.passes < 5:
        parser.error("need at least five passes to include the longest archived controls")
    sha, events = capture(args.rev, args.passes)
    replay(events, args.passes, args.expect or ("growth" if sha == ARCHIVE else "return"))
