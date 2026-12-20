"""Compare full split sets in the symbolic and ground A0 references.

Use python3 -B docs/research/a0_cost.py [--timing]. No dependencies.
The ground baseline enumerates tuples of literal words, including top.
It does not use the symbolic solver's splicing, lowering or propagation.
"""

import argparse
import platform
from itertools import product
from math import prod
from statistics import median
from time import process_time_ns

from a0_bounded import Atom, Constraint, Row, Slot, TOP, branches
from a0_small_model import rank_bound


def vocabulary(store):
    axes = [d for c in store for row in (c.result, c.operand)
            for d in row.left + row.right]
    return (tuple(dict.fromkeys([TOP] + [d for d in axes if isinstance(d, Atom)])),
            sorted({d for d in axes if isinstance(d, str)}))


def accepts(store, words, scalars):
    def read(term):
        middle, split = words[term.hole] if term.hole is not None else ((), 0)
        left = tuple(scalars.get(d, d) for d in term.left)
        right = tuple(scalars.get(d, d) for d in term.right)
        return left + middle + right, len(left) + split

    for c in store:
        source, _ = read(c.result)
        target, split = read(c.operand)
        if c.equal:
            if source != target:
                return False
        elif len(source) < len(target):
            return False
        else:
            # Look up the two flanks from opposite ends. No gap expansion.
            for i, d in enumerate(target):
                j = i if i < split else i - len(target)
                if d is not TOP and source[j] != d:
                    return False
    return True


def placements(keyed):
    return tuple((len(word), k) for word, k in keyed.values())


def ground(store, bounds):
    alphabet, names = vocabulary(store)
    live = set()
    checks = 0

    def visit(i):
        if i == len(keys):
            for assignment in product(alphabet, repeat=len(names)):
                yield accepts(store, words, dict(zip(names, assignment)))
            return
        key = keys[i]
        for size in range(bounds[key] + 1):
            for word in product(alphabet, repeat=size):
                for split in range(size + 1):
                    words[key] = word, split
                    yield from visit(i + 1)

    words, keys = {}, sorted(bounds)
    for ok in visit(0):
        checks += 1
        if ok:
            live.add(placements(words))
    return checks, live


def symbolic(store, bounds):
    live = set()
    for holes, _, answer in branches(store, bounds):
        words = {name: (tuple(answer.get(Slot(name, i), TOP)
                              for i in range(len(row.flat))), len(row.left))
                 for name, row in sorted(holes.items())}
        if not accepts(store, words, answer):
            raise AssertionError(("invalid symbolic witness", store, words, answer))
        live.add(placements(words))
    return live


def timed(f, repeat):
    samples = []
    for _ in range(repeat):
        start = process_time_ns()
        answer = f()
        samples.append(process_time_ns() - start)
    return answer, median(samples) / 1e6


def compare(label, store, bounds, expected, repeat, *, run_ground=True):
    alphabet, names = vocabulary(store)
    splits = prod((n + 1) * (n + 2) // 2 for n in bounds.values())
    total = len(alphabet) ** len(names) * prod(
        sum((i + 1) * len(alphabet) ** i for i in range(n + 1)) for n in bounds.values())
    live, ms = timed(lambda: symbolic(store, bounds), repeat)
    if len(live) != expected:
        raise AssertionError((label, live, expected))
    if run_ground:
        (checks, baseline), ground_ms = timed(lambda: ground(store, bounds), repeat)
        if checks != total or live != baseline:
            raise AssertionError((label, checks, total, live ^ baseline))
    row = [label, splits, total, "checked" if run_ground else "count only", len(live)]
    if repeat > 1:
        row += [f"{ms:.4f}", f"{ground_ms:.4f}" if run_ground else "-"]
    print(*row, sep="\t")


def main(timing):
    repeat = 5 if timing else 1
    if timing:
        print(platform.python_implementation(), platform.python_version(), platform.machine(),
              f"median CPU ms of {repeat}")
    print("case", "splits", "valuations", "ground", "live splits",
          *(["symbolic ms", "ground ms"] if timing else []), sep="\t")
    a, b = Atom(3), Atom(5)
    x, y = Row(hole="x"), Row(hole="y")
    base = [Constraint(Row((), "x", (b, a)), Row((a, b), "x"), equal=True),
            Constraint(x, Row((TOP,), None, (TOP,)))]
    left = Constraint(Row((), "x", (b,)), x)
    right = Constraint(Row((b,), "x"), x)
    conflict = base + [left, right]
    # The two shift tests alone must not already refute both exact
    # endpoints. Drop the rotation: [5,5] works at every split.
    without_rotation = conflict[1:]
    for k in range(3):
        if not accepts(without_rotation, {"x": ((b, b), k)}, {}):
            raise AssertionError("missing constant control")
    compare("no-rotation", without_rotation, {"x": 2}, 3, repeat)
    for n in (2, 4, 6, 8):
        compare(f"conflict-{n}", conflict, {"x": n}, 0, repeat)
    compare("left-8", base + [left], {"x": 8}, 3, repeat)
    compare("right-8", base + [right], {"x": 8}, 3, repeat)

    def shared(c):
        return [Constraint(Row((), h, ("d",)), Row((), h, (d,)), equal=True)
                for h, d in [("x", a), ("y", c)]]

    compare("shared", shared(a), {"x": 2, "y": 2}, 36, repeat)
    compare("shared-clash", shared(Atom(3, "channel")), {"x": 2, "y": 2}, 0, repeat)
    compare("fork", [Constraint(Row((a, b)), x), Constraint(x, Row((b,))),
                     Constraint(x, Row(right=(a,)))], {"x": 2}, 0, repeat)
    # The two unbounded ranks can differ. The small box checks both sides
    # of the inequality, including top and literal singletons.
    compare("chain", [Constraint(x, y), Constraint(y, Row(right=(Atom(1),)))],
            {"x": 2, "y": 2}, 2 * (2 + 3) + 3 * 3, repeat)
    compare("conflict-cutoff", conflict, rank_bound(conflict), 0, repeat, run_ground=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    main(parser.parse_args().timing)
