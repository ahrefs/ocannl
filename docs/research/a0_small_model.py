"""Derive a rank bound for the synchronized fragment and run tiny controls.

Run python3 -B docs/research/a0_small_model.py. This reuses the symbolic
bounded solver. Large finite bounds need not be practical to enumerate.
"""

from a0_bounded import Atom, Constraint, Row, Slot, TOP, branches


def width(row):
    return len(row.left) + len(row.right)


def rank_bound(store):
    """Return a bound for every hole, or None outside the path fragment."""
    store = tuple(store)
    terms = [r for c in store for r in (c.result, c.operand)]
    holes = {r.hole for r in terms if r.hole is not None}
    atoms = {TOP}
    for r in terms:
        for d in r.left + r.right:
            if isinstance(d, Atom):
                atoms.add(d)
            elif d is not TOP and not isinstance(d, str):
                raise TypeError("expected a source dimension")
    if not holes:
        return {}
    # dist[x, y] licenses |y| <= |x| + dist[x, y].
    dist = {(x, x): 0 for x in holes}

    def edge(x, y, cost):
        dist[x, y] = min(dist.get((x, y), cost), cost)

    def arc(t, u):
        if u.hole is None:
            return
        for x in holes if t.hole is None else [t.hole]:
            edge(x, u.hole, max(0, width(t) - width(u)))

    for c in store:
        arc(c.result, c.operand)
        if c.equal:
            arc(c.operand, c.result)
    for z in holes:
        for x in holes:
            for y in holes:
                if (x, z) in dist and (z, y) in dist:
                    edge(x, y, dist[x, z] + dist[z, y])
    # A shared scalar leaves the groups independent for pumping. A term
    # comparison across groups would couple their ranks during deletion.
    groups = {x: {y for y in holes if (x, y) in dist and (y, x) in dist}
              for x in holes}
    for c in store:
        x, y = c.result.hole, c.operand.hole
        if x is not None and y is not None and groups[x] != groups[y]:
            return None

    flank = max(1, max(map(width, terms)))
    skew = max(dist[x, y] for x in holes for y in groups[x])
    w = flank + skew

    def bound(h):
        # At most h(w-1) starts straddle markers. At all others the
        # marker sides decrease coordinatewise as the start advances.
        states = (h + 1) * len(atoms)**(w*h) + h * (w - 1)
        return skew + states + w + flank

    return {x: bound(len(groups[x])) for x in holes}


def check():
    a, b = Atom(3), Atom(5)
    x, y = Row(hole="x"), Row(hole="y")
    rotation = Constraint(Row((), "x", (b, a)), Row((a, b), "x"), equal=True)
    ends = Constraint(x, Row((a,), None, (a,)))
    after = Constraint(Row((), "x", (b,)), x)
    before = Constraint(Row((b,), "x"), x)
    base = [rotation, ends]
    bounds = rank_bound(base + [after])
    assert bounds == {"x": 23} and rank_bound(base + [before]) == bounds
    for use, leading in [(after, True), (before, False)]:
        store = base + [use]
        assert not list(branches(store, {"x": 2}))
        live = list(branches(store, bounds))
        assert [(len(h["x"].flat), len(h["x"].left)) for h, _, _ in live] == [
            (n, n if leading else 0) for n in range(3, bounds["x"] + 1, 2)]
        for h, _, v in live:
            n = len(h["x"].flat)
            assert tuple(v[Slot("x", i)] for i in range(n)) == (a, b) * (n // 2) + (a,)
    conflict = base + [after, before]
    assert rank_bound(conflict) == bounds
    assert not list(branches(conflict, bounds))
    assert sum(n + 1 for n in range(bounds["x"] + 1)) == 300
    assert sum((n + 1) * 3**n for n in range(bounds["x"] + 1)) == 3_318_547_053_652
    print("rank 3 needed, both marker extremes forced separately, joint store refuted through 23")

    # A crossed equation [3]x = y[5] permits a sporadic empty word only
    # when the two atoms coincide. The least feasible rank here is one.
    cross = [Constraint(Row((a,), "x"), Row((), "y", (b,)), equal=True)]
    assert rank_bound(cross) == {"x": 29, "y": 29}
    h, _, v = next(branches(cross, {"x": 1, "y": 1}))
    assert v[h["x"].flat[0]] == b and v[h["y"].flat[0]] == a

    # A single directed comparison leaves the result arbitrarily long.
    one_way = [Constraint(Row((a,), "x"), y)]
    assert rank_bound(one_way) is None
    linked = one_way + [Constraint(y, x)]
    assert rank_bound(linked) == {"x": 54, "y": 54}
    assert rank_bound([Constraint(Row((a,)), x), Constraint(x, y)]) == rank_bound(linked)
    assert rank_bound([Constraint(Row(("d",)), Row((a,)))]) == {}
    print("crossed equation, asymmetric costs, absolute anchors and missing reverse path checked")

    # Each equation lets the hole have any rank and fixes the same d.
    def fix(hole, atom):
        return Constraint(Row((), hole, ("d",)), Row((), hole, (atom,)), equal=True)

    joint = [fix("x", a), fix("y", b)]
    for c in joint:
        assert next(branches([c], rank_bound([c])), None) is not None
    assert rank_bound(joint) == {"x": 8, "y": 8}
    assert not list(branches(joint, rank_bound(joint)))
    consistent = [fix("x", a), fix("y", a)]
    _, _, v = next(branches(consistent, rank_bound(consistent)))
    assert v["d"] == a
    print("independent ranks, shared scalar conflict and agreement checked")


if __name__ == "__main__":
    check()
