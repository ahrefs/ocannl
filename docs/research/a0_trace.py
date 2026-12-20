"""Compare the production rank guard with an independent graph walk.

Run python3 docs/research/a0_trace.py from a checkout with the OCaml test
dependencies installed. Only the specified Git revision is probed.
See a0-termination.md for the proof and limits of this experiment.
"""

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "066d80828b6bcfe527c3c1b8591422ec0d87b602"
PROBE = "test_row_glb_reach"
TESTS = ("test_row_crossed_templates", "test_row_rank_cycle")

# Log even a duplicate, a self-edge and a refusal. Refuse snapshots
# separated by rollback. These fixtures use only persistent edge streams.
WATCH = r"""
let add_rank_edge =
  let path = Stdlib.Filename.concat TRACE_DIR (Stdlib.Filename.basename Stdlib.Sys.argv.(0)) in
  let log = lazy (Stdlib.open_out path) in
  let graph = ref (Session.get global_rank_edges) in
  let potential = ref (Session.get global_rank_potentials) in
  let count = ref 0 in
  fun ?(kind = "other") ~rows v w k ->
    if String.is_suffix path ~suffix:"PROBE_NAME.exe" && (CUT_CONDITION) then (
      Stdlib.Printf.fprintf (Lazy.force log) "cut\n%!";
      raise Stdlib.Exit);
    Int.incr count;
    if not (phys_equal !graph (Session.get global_rank_edges)
            && phys_equal !potential (Session.get global_rank_potentials)) then
      failwith "rank observer: unexpected external mutation or rollback";
    let write accepted =
      let out = Lazy.force log in
      let next = Session.get global_rank_edges in
      if not accepted && not (phys_equal !graph next) then
        failwith "rank observer: committed refusal";
      Stdlib.Printf.fprintf out "%s %d %d %d %d" kind (row_var_id v)
        (row_var_id w) k (Bool.to_int accepted);
      let after = Session.get global_rank_potentials in
      Sequence.iter (Map.symmetric_diff !potential after ~data_equal:Int.equal)
        ~f:(function
          | u, (`Right n | `Unequal (_, n)) ->
              Stdlib.Printf.fprintf out " %d:%d" (row_var_id u) n
          | _, `Left _ -> failwith "rank observer: lost potential");
      Stdlib.Printf.fprintf out "\n%!";
      graph := next;
      potential := after
    in
    match add_rank_edge ~rows v w k with
    | () -> write true
    | exception (Shape_error _ as e) -> write false; raise e

"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Borrow an existing solver-only executable stanza in the disposable
# clone. Preserve both existing test sources whose traces we compare.
PROBE_SOURCE = r"""
open Ocannl

let () =
  let a = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
  let b = Row.get_row_for_var Row.empty_provenance (Row.get_row_var ()) in
  let two = Row.get_default_dim ~d:2 () in
  let swap x y =
    Row.Row_eq {r1 = {x with beg_dims=[two]}; r2 = {y with dims=[two;two]}; origin=[]}
  in
  match Row.solve_inequalities ~stage:Stage1 [swap a b; swap b a] Row.empty_env with
  | _ -> failwith "accepted the rank-inconsistent pair"
  | exception Stdlib.Exit -> ()
  | exception Row.Shape_error _ -> ()
"""


BRIDGE_SOURCE = r"""
open Ocannl

let () =
  let ids = Stdlib.open_out ID_FILE in
  let fresh () =
    let v = Row.get_row_var () in
    Stdlib.Printf.fprintf ids "%d\n" (Row.row_var_id v);
    Row.get_row_for_var Row.empty_provenance v
  in
  let x = fresh () in
  let a = fresh () in
  let g = fresh () in
  Stdlib.close_out ids;
  let two = Row.get_default_dim ~d:2 () in
  let equation r2 = Row.Row_eq {r1=x; r2; origin=[]} in
  let jobs = [equation {a with beg_dims=[two;two]}; equation {g with dims=[two]}] in
  let residual, _ = Row.solve_inequalities ~stage:Stage1 jobs Row.empty_env in
  Stdlib.Printf.printf "%d\n" (Stdlib.List.length residual)
"""


def instrument(file, directory, steps):
    text = file.read_text()
    sites = {
        "bind": "orig_rows v u",
        "align": "[ res; opnd ] res_v opnd_v 0",
        "deficit": "[ res; opnd ] res_v opnd_v\n",
        "anchor": "[ template; opnd ] templ_v opnd_v 0",
    }
    for kind, tail in sites.items():
        site = "add_rank_edge ~rows:" + tail
        require(text.count(site) == 1, f"call site changed: {kind}")
        text = text.replace(site, f'add_rank_edge ~kind:"{kind}" ~rows:' + tail)
    marker = "let rank_edge_refuted v w k ="
    require(text.count(marker) == 1, "rank guard moved")
    condition = "false" if steps is None else f"!count = {steps}"
    hook = WATCH.replace("PROBE_NAME", PROBE).replace("CUT_CONDITION", condition)
    # Newer builds distinguish a pending crossing from an aligned edge
    # when guessing a closing. Preserve that argument in the wrapper.
    if "let add_rank_edge ?(source = Aligned)" in text:
        hook = hook.replace('fun ?(kind = "other")', 'fun ?(kind = "other") ?source')
        hook = hook.replace('match add_rank_edge ~rows', 'match add_rank_edge ?source ~rows')
    hook = hook.replace("TRACE_DIR", json.dumps(str(directory)))
    file.write_text(text.replace(marker, hook + marker))


def capture(temp, rev, steps, bridge=False):
    tree = temp / "repo"
    rev = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"],
        cwd=ROOT, text=True,
    ).strip()
    print("source", rev, flush=True)
    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", ROOT, tree], check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", rev], cwd=tree, check=True)
    instrument(tree / "tensor/row.ml", temp, None if bridge else steps)
    probe = tree / "test/einsum" / PROBE
    ids = temp / "input_ids"
    source = BRIDGE_SOURCE.replace("ID_FILE", json.dumps(str(ids))) if bridge else PROBE_SOURCE
    probe.with_suffix(".ml").write_text(source)
    probe.with_suffix(".expected").write_text("1\n" if bridge else "")
    targets = (PROBE,) if bridge else (*TESTS, PROBE)
    subprocess.run(["tools/test-run.sh", "run", "--expect-backend", "cc", "build",
                    *(f"@test/einsum/runtest-{name}" for name in targets), "-j", "3"],
                   cwd=tree, env={**os.environ, "OCANNL_BACKEND": "cc"}, check=True)
    traces = {name: (temp / (name + ".exe")).read_text().splitlines() for name in targets}
    if bridge:
        check_bridge(traces[PROBE], map(int, ids.read_text().splitlines()))
    return rev, traces


def reaches(graph, start, end, need):
    """Does a path from start to end carry at least the required offset?"""
    seen = set()
    todo = [(start, need)]
    while todo:
        x, remaining = todo.pop()
        if x == end and remaining == 0:
            return True
        if (x, remaining) not in seen:
            seen.add((x, remaining))
            for y, k in graph[x]:
                todo.append((y, max(0, remaining - k)))
    return False


def repair(graph, potential, u, v, k):
    """Repeated upper-bound relaxation, independent of the priority rule.

    Called only after excluding a positive cycle. Each improvement has a
    simple witnessing path. Hence the worklist terminates.
    """
    if u == v:
        return {}
    # The implementation places missing endpoints before the search.
    delta = {}
    if u not in potential:
        delta[u] = potential.get(v, 0) + k
    if v not in potential:
        delta[v] = potential[u] - k if u in potential else 0
    todo = [(u, v, k)]
    while todo:
        x, y, offset = todo.pop()
        cap = delta[x] if x in delta else potential[x]
        old = delta[y] if y in delta else potential[y]
        if cap - offset < old:
            delta[y] = cap - offset
            todo.extend((y, z, w) for z, w in graph[y])
    return delta


def compare(lines):
    graph = defaultdict(set)
    p = {}
    stats = Counter()
    waiting = None
    requests = []
    for line in lines:
        kind, x, y, weight, bit, *updates = line.split()
        u, v, k = int(x), int(y), int(weight)
        require(bit in ("0", "1") and k >= 0, line)
        require((kind == "anchor") == (waiting is not None), line)
        if waiting is not None:
            parent, operand, deficit = waiting
            require(v == operand and k == 0, line)
            if bit == "1":
                requests.append((parent, u, deficit))
            waiting = None
        if kind in ("align", "anchor"):
            require(k == 0, line)
        if kind == "deficit":
            require(k > 0, line)
            if bit == "1":
                waiting = (u, v, k)

        change = dict(tuple(map(int, pair.split(":"))) for pair in updates)
        require(len(change) == len(updates), line)
        conflict = reaches(graph, v, u, int(k == 0))
        require(conflict == (bit == "0"), "verdict mismatch: " + line)
        if conflict:
            require(not change, "changed potential on refusal: " + line)
            stats["refused"] += 1
        else:
            expected = repair(graph, p, u, v, k)
            require(change == expected, f"expected {expected}, saw {line}")
            stats["lowered"] += sum(x in p for x in change)
            p.update(change)
            graph[u].add((v, k))
            stats[kind] += 1
    require(waiting is None, "unfinished deficit")
    stats["no_path"] = sum(not reaches(graph, u, v, k) for u, v, k in requests)
    return stats


# Production.Crossing.four in insertion order, then balanced_refuses.
BALANCED = (
    ("bind", 0, 2, 1, 1),
    ("other", 2, 1, 0, 1),
    ("other", 1, 2, 0, 1),
    ("bind", 1, 3, 2, 1),
    ("other", 3, 2, 0, 0),
)


def check_probe(lines, historical, steps):
    require(lines, "no rank edges in probe")
    cut = lines[-1] == "cut"
    rows = lines[:-1] if cut else lines
    if historical:
        require(cut and len(rows) == steps, "expected a growing prefix at the archived revision")
        expected = (("bind", i, i + 2, 1 if i == 0 else 2, 1) for i in range(steps))
    else:
        expected = BALANCED[:steps]
        require(cut == (steps < len(BALANCED)) and len(rows) == len(expected),
                "expected a balanced prefix with refusal on the fifth edge")
    compare(rows)
    names = {}
    for row, (kind, x, y, weight, accepted) in zip(rows, expected):
        tag, u, v, k, bit = row.split()[:5]
        require((tag, int(k), int(bit)) == (kind, weight, accepted), row)
        require(names.setdefault(x, u) == u and names.setdefault(y, v) == v, row)
    require(len(set(names.values())) == len(names), "reused chain head")
    if historical:
        print("shifted equalities: observed the predicted growing prefix of", steps, "bindings")
    elif cut:
        print("shifted equalities: matched the first", steps, "edges of the repaired trace")
    else:
        print("shifted equalities: rank guard refused edge", len(rows))


def check_bridge(lines, inputs):
    """The two named heads share a reachable sink but no x-to-g edge path."""
    require(len(lines) >= 4 and "cut" not in lines, "incomplete sink trace")
    stats = compare(lines)
    require(stats["refused"] == 0, "refused a feasible equality")
    edges = [(kind, int(u), int(v), int(k)) for line in lines
             for kind, u, v, k in [line.split()[:4]]]
    x, a, g = inputs
    h = edges[1][2]
    require(len({x, a, g, h}) == 4, "expected four distinct heads")
    require(edges[:2] == [("bind", x, a, 2), ("bind", g, h, 1)], "wrong bindings")
    require(set(edges[2:]) == {("other", a, h, 0), ("other", h, a, 0)}, "wrong crossings")
    graph = defaultdict(set)
    for _, u, v, k in edges:
        graph[u].add((v, k))
    require(reaches(graph, x, h, 2) and not reaches(graph, x, g, 0), "unexpected path")
    print("bridge:", len(edges), "accepted attempts, 1 residual, path x to h (2), none x to g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD", help="trusted local commit to build")
    parser.add_argument("--steps", default=20, type=int, help="length of the observed prefix")
    parser.add_argument("--expect", choices=("growing", "balanced"),
                        help="default: growing at the archived revision, balanced elsewhere")
    parser.add_argument("--bridge", action="store_true",
                        help="check the projected sink path through x=[2,2]a, x=g[2]")
    args = parser.parse_args()
    require(args.steps > 0, "a nonempty prefix is required")
    with tempfile.TemporaryDirectory(prefix="rank-") as directory:
        rev, traces = capture(Path(directory), args.rev, args.steps, args.bridge)
    if args.bridge:
        return
    historical = rev == BASE if args.expect is None else args.expect == "growing"
    check_probe(traces.pop(PROBE), historical, args.steps)
    for name, lines in traces.items():
        stats = compare(lines)
        for kind in ("deficit", "anchor", "align", "bind"):
            require(stats[kind], f"{name} did not exercise {kind}")
        if name == "test_row_rank_cycle":
            require(stats["refused"] and stats["lowered"], "missing cycle or repair")
        if name == "test_row_crossed_templates" and rev == BASE:
            require(stats["no_path"], "every request had a binding path")
        print(name, len(lines), "attempts", dict(stats))


if __name__ == "__main__":
    main()
