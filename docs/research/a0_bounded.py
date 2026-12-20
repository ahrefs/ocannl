"""Exact reference for the bounded fragment of the A0 shape calculus.

Run python3 docs/research/a0_bounded.py. Only the standard library is needed.
A string denotes a dimension variable, None the broadcast top, and an Atom
an exact width with a basis. A row hole has its own namespace. Use a
one-axis row for a scalar constraint. No arithmetic or implicit rank limits.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from typing import Optional, Tuple, Union


@dataclass(frozen=True)
class Atom:
    width: int
    basis: str = "default"

    def __post_init__(self):
        if self.width < 1:
            raise ValueError("expected a positive width")


@dataclass(frozen=True)
class Slot:
    """All occurrences of the same hole share these dimensions."""
    hole: str
    index: int


TOP = None
Dim = Union[str, Slot, Atom, None]
Word = Tuple[Dim, ...]


@dataclass(frozen=True)
class Row:
    left: Word = ()
    hole: Optional[str] = None
    right: Word = ()

    def splice(self, holes):
        if self.hole is None:
            return self
        middle = holes[self.hole]
        return Row(self.left + middle.left, None, middle.right + self.right)

    @property
    def flat(self):
        assert self.hole is None
        return self.left + self.right


@dataclass(frozen=True)
class Constraint:
    result: Row
    operand: Row
    equal: bool = False  # flat equality, otherwise directional refinement


def placements(name, bound):
    if bound < 0:
        raise ValueError("negative rank bound")
    axes = tuple(Slot(name, i) for i in range(bound))
    for n in range(bound + 1):
        for k in range(n + 1):
            yield Row(axes[:k], None, axes[k:n])


def lower(store, holes):
    """A list of scalar inequalities, or None for incompatible ranks."""
    edges = []
    for c in store:
        result = c.result.splice(holes).flat
        operand = c.operand.splice(holes)
        gap = len(result) - len(operand.flat)
        if gap < 0 or (c.equal and gap):
            return None
        expanded = operand.left + (TOP,) * gap + operand.right
        edges.extend(zip(result, expanded))
        if c.equal:
            edges.extend(zip(expanded, result))
    return edges


def greatest(edges):
    """Propagate exact upper requirements backwards. Top imposes none.

    Every predecessor of an atom must equal it. Two demands that disagree,
    or a demand on top, are impossible. All remaining variables can take
    top together since no edge from them ends at a required atom.
    """
    parents = defaultdict(set)
    values = {}
    todo = []
    for x, y in edges:
        parents[y].add(x)
        for t in (x, y):
            if isinstance(t, Atom):
                todo.append((t, t))
            else:
                values[t] = TOP
    while todo:
        x, atom = todo.pop()
        if x in values and values[x] is not TOP:
            if values[x] != atom:
                return None
            continue
        if x is TOP or (isinstance(x, Atom) and x != atom):
            return None
        values[x] = atom
        todo.extend((p, atom) for p in parents[x])
    return {x: d for x, d in values.items() if isinstance(x, (str, Slot))}


def branches(store, bounds):
    """Yield the split, complete constraints and one solution per live branch.

    Bounds apply to hole ranks before splicing. The greatest scalar witness
    is relative to this split. Retain the edges to represent other solutions.
    """
    store = tuple(store)
    names = sorted({r.hole for c in store for r in (c.result, c.operand)
                    if r.hole is not None})
    if set(names) != set(bounds):
        raise ValueError("supply an upper rank bound for each hole")
    for rows in product(*(placements(x, bounds[x]) for x in names)):
        holes = dict(zip(names, rows))
        edges = lower(store, holes)
        if edges is not None:
            witness = greatest(edges)
            if witness is not None:
                yield holes, edges, witness


def check_scalars():
    # Compare against all ground substitutions in a small alphabet,
    # including an exact singleton, a different basis and a fresh atom.
    a, b = Atom(1), Atom(1, "channel")
    alphabet = (TOP, a, b, Atom(7))
    terms = ("x", "y", TOP, a, b)
    groundings = [dict(zip(("x", "y"), pair)) for pair in product(alphabet, repeat=2)]

    def le(x, y):
        return y is TOP or x == y

    def holds(edges, g):
        return all(le(g.get(x, x), g.get(y, y)) for x, y in edges)

    count = 0
    for n in range(4):
        for edges in combinations_with_replacement(product(terms, repeat=2), n):
            count += 1
            answers = [g for g in groundings if holds(edges, g)]
            w = greatest(edges)
            assert (w is not None) == bool(answers), edges
            if w is not None:
                assert holds(edges, w)
                assert all(le(g[x], d) for g in answers for x, d in w.items())
    print(f"{count} dimension stores checked against {len(groundings)} groundings each")


def check_rows():
    a, b, c, d = map(Atom, (2, 3, 5, 9))
    v = Row(hole="v")
    pin = Constraint(v, Row(right=(b,)), equal=True)
    # The two late-pin bounds of gh-ocannl-2984. Flat equality admits
    # either split. The first comparison rules both out.
    def caps(last):
        return [Constraint(Row((a, b, last)), v), Constraint(Row((a, b)), v), pin]

    assert not list(branches(caps(d), {"v": 1}))
    [(hs, _, w)] = branches(caps(b), {"v": 1})
    assert hs["v"].left == () and w[Slot("v", 0)] == b
    # A rank-zero closing fails, yet each odd rank admits a periodic word.
    rotation = Constraint(Row((), "v", (c, b)), Row((b, c), "v"), equal=True)
    live = list(branches([rotation], {"v": 5}))
    assert [(len(h["v"].flat), len(h["v"].left)) for h, _, _ in live] == [
        (n, k) for n in (1, 3, 5) for k in range(n + 1)]
    for h, _, w in live:
        assert tuple(w[x] for x in h["v"].flat) == (b, c, b, c, b)[:len(h["v"].flat)]
    # Same flat pin and rank, incomparable scalar maxima by placement.
    test = [pin, Constraint(Row(("x", "y")), v)]
    assert {(w["x"], w["y"]) for _, _, w in branches(test, {"v": 1})} == {
        (TOP, b), (b, TOP)}
    # A second use of the same hole, between explicit flanks, must see
    # the same marker and scalar slots. A new hole is independent.
    def uses(name):
        return [Constraint(Row((b, a, d)), v),
                Constraint(Row((a, c, b, d)), Row((a,), name, (d,))),
                pin, Constraint(Row(hole=name), Row((b,)), equal=True)]

    assert not list(branches(uses("v"), {"v": 1}))
    [(hs, _, w)] = branches(uses("u"), {"v": 1, "u": 1})
    assert len(hs["v"].left) == 1 and len(hs["u"].right) == 1
    print("late pin, periodic word, placement-dependent maxima and shared holes checked")


if __name__ == "__main__":
    check_scalars()
    check_rows()
