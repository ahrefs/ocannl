"""Reproduce the attention shape experiments. Standard library, no OCaml needed.

python3 -B docs/research/a0_coverage.py
See a0-coverage.md for the translation boundary and certificate meanings.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import inf

from a0_bounded import Atom, Constraint, Row, Slot, TOP, greatest, lower
from a0_small_model import rank_bound, width


@dataclass(frozen=True)
class Shape:
    b: Row
    i: Row
    o: Row

    def rows(self):
        return self.b, self.i, self.o


def word(*ds):
    return Row(right=ds)


def vector(*axes):
    return word(*map(Atom, axes))


def attention(batch, layers, full, source_batch=None, *, prefix_batch=False):
    """Symbolic forward graph. All intermediate ports start as holes.

    The only declared rows are x, optional source, parameter batch and
    embedded scalar. Spec labels are fresh for every occurrence.
    Keep the all-leading experiment as the comparison baseline. For the
    production replay, prefix_batch anchors declared batch axes on the left.
    """
    store = []

    def compose(c, a, b):
        store.extend([Constraint(a.i, b.o), Constraint(c.b, a.b),
                      Constraint(c.b, b.b), Constraint(c.i, b.i), Constraint(c.o, a.o)])
        return c

    def point(c, *args):
        for x in args:
            store.extend(Constraint(r, a) for r, a in zip(c.rows(), x.rows()))
        return c

    def spec(c, lhs, *args):
        store.extend(Constraint(u, v, True) for u, v in zip(c.rows(), lhs.rows()))
        for slot, x in args:
            store.extend(Constraint(u, v, True) for u, v in zip(slot.rows(), x.rows()))
        return c

    def block(n, x, source):
        def tensor(name, parameter=False):
            b, i, o = [Row(hole=f"{n}.{name}.{k}") for k in "bio"]
            return Shape(Row() if parameter else b, i, o)

        def scale_and_normalize(scores):
            scalar = Shape(Row(), Row(), word(TOP))
            scaled = point(tensor("scaled"), scores, point(tensor("scale"), scalar))

            def reduce(name, value):
                here = f"{n}.{name}."
                b, o = Row(hole=here + "batch"), Row(hole=here + "output")
                # Fixed index 0 supplies a fresh positive dimension with
                # minimum size one. It does not denote an exact singleton.
                return spec(tensor(name), Shape(b, word(here + "zero"), o),
                            (Shape(b, word(here + "t"), o), value))

            center = point(tensor("centered"), scaled, reduce("max_vals", scaled))
            exp = point(tensor("exp_vals"), center)
            return point(tensor("attn"), exp, reduce("sum", exp))

        q = compose(tensor("q"), tensor("w_q", True), x)
        k = compose(tensor("k"), tensor("w_k", True), x)
        v = compose(tensor("v"), tensor("w_v", True), source)

        def labels(op, names):
            here = f"{n}.{op}."
            # The input ellipsis is implicit on slots without "->".
            return (here + "batch", Row(hole=here + "input"),
                    *(here + c for c in names))

        # ... s | h d; ... t | h d => ... s | t -> h
        b, i, s, t, h, d = labels("scores", "sthd")
        bs, bt = Row(hole=b, right=(s,)), Row(hole=b, right=(t,))
        scores = spec(tensor("scores"), Shape(bs, word(t), word(h)),
                      (Shape(bs, i, word(h, d)), q), (Shape(bt, i, word(h, d)), k))
        store.extend([Constraint(word(h), vector(2), True), Constraint(word(d), vector(4), True)])
        attn = scale_and_normalize(scores) if full else scores

        # ... s | t -> h; ... t | h e => ... s | h e
        b, i, s, t, h, e = labels("context", "sthe")
        bs, bt = Row(hole=b, right=(s,)), Row(hole=b, right=(t,))
        context = spec(tensor("context"), Shape(bs, i, word(h, e)),
                       (Shape(bs, word(t), word(h)), attn), (Shape(bt, i, word(h, e)), v))
        store.append(Constraint(word(e), vector(3), True))
        proj = compose(tensor("projected"), tensor("w_o", True), context)
        return point(tensor("residual"), x, proj)

    def literal(axes):
        b = vector(*axes)
        return Shape(Row(left=b.flat) if prefix_batch else b, Row(), vector(8))

    x = literal(batch)
    for n in range(layers):
        source = (literal(source_batch)
                  if source_batch is not None and n == 0 else x)
        x = block(n, x, source)
    return store


def holes(store):
    return {r.hole for c in store for r in (c.result, c.operand) if r.hole is not None}


def arcs(store):
    # x --> y of cost c means |y| <= |x| + c. None is the zero vertex.
    for x in holes(store):
        yield x, None, 0
    for c in store:
        x, y = c.result, c.operand
        diff = width(x) - width(y)
        yield x.hole, y.hole, diff
        if c.equal:
            yield y.hole, x.hole, -diff


def bounds(store):
    nodes = holes(store) | {None}
    edges = list(arcs(store))

    def distances(reverse):
        dist = dict.fromkeys(nodes, inf)
        dist[None] = 0
        for _ in nodes:
            changed = False
            for src, dst, cost in edges:
                x, y = (dst, src) if reverse else (src, dst)
                if dist[y] > dist[x] + cost:
                    dist[y] = dist[x] + cost
                    changed = True
            if not changed:
                return dist
        raise ValueError("negative rank cycle")

    # In reverse all names are reachable, including unbounded components.
    floor = {x: -v for x, v in distances(True).items()}
    ceiling = distances(False)
    assert all(floor[y] <= floor[x] + d for x, y, d in edges)
    return floor, ceiling


def replay(store, rows, dims):
    """Independent direct expansion of the proposed fully marked solution."""
    def ground(r):
        def axis(a):
            return dims[a] if isinstance(a, (str, Slot)) else a

        u = Row() if r.hole is None else rows[r.hole]
        assert u.hole is None
        return tuple(map(axis, r.left + u.left)), tuple(map(axis, u.right + r.right))

    for c in store:
        l, r = ground(c.result)
        a, b = ground(c.operand)
        if c.equal:
            if l + r != a + b:
                return False
        else:
            gap = len(l + r) - len(a + b)
            if gap < 0 or any(y is not TOP and x != y
                              for x, y in zip(l + r, a + (TOP,) * gap + b)):
                return False
    return True


def attempt(store, ranks):
    """Check the supplied ranks with leading markers and empty left flanks.

    For the simultaneous least ranks this decides leading satisfiability.
    A negative answer does not rule out nonleading solutions.
    """
    assert all(not r.left for c in store for r in (c.result, c.operand))
    rows = {}
    for x in holes(store):
        rows[x] = word(*(Slot(x, j) for j in range(ranks[x])))
    edges = lower(store, rows)
    if edges is None:
        return False
    dims = greatest(edges)
    if dims is None:
        return False
    assert replay(store, rows, dims)
    return True


def suffix_conflict(store, lo, hi, *, leading_only=False):
    """A sufficient rejection test for all markers or just leading ones.

    k counts backwards. If both terms necessarily have a k-th axis
    from the end, it aligns under equality, zero gap, or an operand
    with at least k explicit trailing axes. Ignore uncertain positions.
    """
    unknown = object()

    def axis(row, k):
        if k <= len(row.right):
            return row.right[-k]
        offset = k - len(row.right)
        if lo[row.hole] >= offset:
            return Slot(row.hole, -offset)
        if lo[row.hole] == hi[row.hole]:
            return row.left[-(offset - lo[row.hole])]
        return unknown

    edges = []
    for c in store:
        x, y = c.result, c.operand
        n = width(y) + lo[y.hole]
        if not c.equal and n != width(x) + hi[x.hole] and not (leading_only and not y.left):
            n = len(y.right)
        for k in range(1, n + 1):
            a, b = axis(x, k), axis(y, k)
            if a is unknown or b is unknown:
                continue
            edges.append((a, b))
            if c.equal:
                edges.append((b, a))
    return greatest(edges) is None


def visible_names(store):
    return {x for x in holes(store) if x.rsplit(".", 1)[-1] in ("b", "i", "o")}


def recover(store, visible):
    """Complete the labels of an attention graph at a fixed tensor assignment.

    Require one ground Row for each visible_names(store) entry. An
    occurrence-local ellipsis is only used in flat equations against
    visible slots, so its marker is unobservable and its rank determined.
    """
    if visible.keys() != visible_names(store):
        raise ValueError("supply exactly the visible tensor ports")
    for r in visible.values():
        if r.hole is not None or any(a is not TOP and not isinstance(a, Atom) for a in r.flat):
            raise ValueError("expected ground marked tensor rows")
    missing = holes(store) - visible.keys()
    rows = dict(visible)
    for c in store:
        x, y = c.result, c.operand
        if y.hole in missing:
            x, y = y, x
        if x.hole not in missing:
            continue
        if not c.equal or y.hole in missing:
            raise ValueError("each local row occurrence must match a visible slot exactly")
        slot = y.splice(visible).flat
        if len(slot) < width(x):
            return None
        middle = word(*slot[len(x.left):len(slot)-len(x.right)])
        if rows.setdefault(x.hole, middle) != middle:
            return None
    edges = lower(store, rows)
    if edges is None:
        return None
    dims = greatest(edges)
    if dims is None:
        return None
    assert replay(store, rows, dims)
    return rows, dims


def certificate(batch, layers, full, insert=None):
    """Extend the expected tensor shapes with operation-local labels.

    Optional insertion gives
    a different solution of the pure graph, with new marker choices.
    """
    rows, dims = {}, {}
    b = vector(*batch)
    assert insert is None or (batch == (2, 3) and layers == 1 and full)
    mixed = vector(2, insert, 3) if insert else b
    for n in range(layers):
        def tensor(name, batch_row, i, o):
            for port, row in zip("bio", (batch_row, i, o)):
                if row is not None:
                    rows[f"{n}.{name}.{port}"] = row

        for name, size in (("q", 4), ("k", 4), ("v", 3)):
            tensor("w_" + name, None, vector(8), vector(2, size))
            tensor(name, mixed if name == "v" else b, Row(), vector(2, size))
        tensor("w_o", None, vector(2, 3), vector(8))
        tensor("scores", b, vector(3), vector(2))
        if full:
            tensor("scale", Row(), Row(), word(TOP))
            hinge = Row((Atom(2),), None, (Atom(3),)) if insert else b
            for name in ("scaled", "centered", "exp_vals", "attn"):
                row = {"exp_vals": hinge, "attn": mixed}.get(name, b)
                tensor(name, row, vector(3), vector(2))
            for name in ("max_vals", "sum"):
                tensor(name, hinge if name == "sum" else b, word(TOP), vector(2))
                here = f"{n}.{name}."
                rows[here + "batch"], rows[here + "output"] = b, vector(2)
                dims[here + "t"], dims[here + "zero"] = Atom(3), TOP
        tensor("context", mixed, Row(), vector(2, 3))
        projected = Row(mixed.flat[:-1], None, mixed.flat[-1:]) if insert else b
        tensor("projected", projected, Row(), vector(8))
        tensor("residual", vector(2, insert, 2, 3) if insert else b, Row(), vector(8))

        for name, shape, label, size in (("scores", b, "d", 4), ("context", mixed, "e", 3)):
            here = f"{n}.{name}."
            rows[here + "batch"] = word(*shape.flat[:-1])
            rows[here + "input"] = Row()
            for key, val in (("s", 3), ("t", 3), ("h", 2), (label, size)):
                dims[here + key] = Atom(val)
    return rows, dims


def rank_parts(store):
    """Weak components of the open-hole graph. Scalar names can cross parts."""
    adjacency = {x: set() for x in holes(store)}
    for x, y, _ in arcs(store):
        if x is not None and y is not None:
            adjacency[x].add(y)
            adjacency[y].add(x)
    parts, owner = [], {}
    for x in sorted(adjacency):
        if x in owner:
            continue
        part, todo = [], [x]
        parts.append(part)
        while todo:
            v = todo.pop()
            if v not in owner:
                owner[v] = part
                todo.extend(adjacency[v])
    for c in store:
        k = c.result.hole if c.result.hole is not None else c.operand.hole
        if k is not None:
            owner[k].append(c)
    return parts


def star(part):
    """Check Bridges.Star on the occurring names of one part."""
    center, offsets = None, {}
    for c in part:
        x, y = c.result.hole, c.operand.hole
        if x is None or y is None or x == y:
            continue
        if c.equal or (center is not None and center != x):
            return False
        center = x
        offset = width(c.result) - width(c.operand)
        if offsets.setdefault(y, offset) != offset:
            return False
    return center is None or set(offsets) | {center} == holes(part)


def forest(part):
    from a0_forest import OutsideForest, classify
    try:
        classify(part)
        return True
    except OutsideForest:
        return False


def coverage(include_forest):
    print("mode depth constraints holes finite exact parts sync star" +
          (" forest" if include_forest else ""))
    for full in (False, True):
        for layers in (1, 2, 4, 8):
            store = attention((2, 3), layers, full)
            lo, hi = bounds(store)
            names = holes(store)
            parts = rank_parts(store)
            assert set().union(*(holes(p) for p in parts)) == names
            counts = [sum(hi[x] < inf for x in names), sum(lo[x] == hi[x] for x in names)]
            covered = [sum(rank_bound(p) is not None for p in parts), sum(map(star, parts))]
            if include_forest:
                covered.append(sum(map(forest, parts)))
                assert forest(store) == (covered[-1] == len(parts))
            print("full" if full else "raw", layers, len(store), len(names),
                  *counts, len(parts), *covered)


def check_prefix_batches():
    """Recover all local labels from witnesses for today's literal batch convention."""
    def witness(batch, source, weights, residual, interior=False):
        store = attention(batch, 1, True, source, prefix_batch=True)
        rows, _ = certificate(batch, 1, True)
        ports = {x: rows[x] for x in visible_names(store)}
        for name in ("v", "attn", "context", "projected"):
            ports[f"0.{name}.b"] = vector(*weights)
        ports["0.residual.b"] = vector(*residual)
        if interior:
            for name in ("exp_vals", "sum", "projected"):
                key = f"0.{name}.b"
                axes = ports[key].flat
                ports[key] = Row(axes[:1], None, axes[1:])
        answer = recover(store, ports)
        assert answer is not None and replay(store, *answer)
        if not interior:
            # Even the local labels can use leading markers. The declared
            # literals are terms of the store, outside this substitution.
            assert all(not r.left for r in answer[0].values())
        if interior:
            # Neither endpoint suffices for these particular alignments.
            for name in ("exp_vals", "sum", "projected"):
                key = f"0.{name}.b"
                axes = ports[key].flat
                for end in (Row(left=axes), Row(right=axes)):
                    assert recover(store, {**ports, key: end}) is None

    # A prefix declaration fixes the first two axes, even when the second
    # was written as a sequence length. If the weights have at most two
    # axes, K and V cannot grow and their last axes clash. The fresh labels
    # impose no width restriction on those two positions.
    changed = attention((2, 3), 1, True, (2, 4), prefix_batch=True)
    assert bounds(changed)[0]["0.attn.b"] == 2
    capped = changed + [Constraint(word("cap0", "cap1"), Row(hole="0.attn.b"))]
    assert suffix_conflict(capped, *bounds(capped))
    witness((2, 3), (2, 4), (2, 4, 3), (2, 3, 4, 3), interior=True)
    witness((2, 3), (2, 4), (2, 4, 2, 3), (2, 3, 2, 4, 2, 3))
    print("prefix [2,4]: rank two refuted, full witnesses at ranks three and four")

    witness((2, 3), (7, 3), (7, 3, 2, 3), (2, 3, 7, 3, 2, 3))

    # End insertions preserve a contiguous copy of batch in the weights.
    # Context equates all but the last axis of weights and V. Count all
    # offsets of that copy consistent with the prefix forced by source.
    def offsets(batch, source, rank):
        prefix = source[:rank - 1]
        return [i for i in range(rank - len(batch) + 1)
                if all(i+j >= len(prefix) or prefix[i+j] == d
                       for j, d in enumerate(batch))]

    for n in range(2, 10):
        batch = (2,) + (3,) * (n - 1)
        source = (2, 5) + batch[1:]
        witness(batch, source, source, batch + source[1:], interior=True)
        witness(batch, source, source + batch, batch + source + batch)
        for rank in range(n + 1, 2*n + 1):
            assert not offsets(batch, source, rank)
        assert offsets(batch, source, 2*n + 1) == [n + 1]
    print("prefix [7,3] and separation family: 17 full witnesses, weight rank n+1 vs 2n+1 for n=2..9")


def check():
    for full in (False, True):
        for batch in ((3,), (2, 3), (2, 5, 3)):
            for layers in (1, 2, 4, 8):
                store = attention(batch, layers, full)
                lo, hi = bounds(store)
                assert not suffix_conflict(store, lo, hi)
                assert not suffix_conflict(store, lo, hi, leading_only=True)
                assert attempt(store, lo)
                rows, dims = certificate(batch, layers, full)
                assert rows.keys() == holes(store)
                assert replay(store, rows, dims)
                visible = {x: rows[x] for x in visible_names(store)}
                assert recover(store, visible) == (rows, dims)
                assert recover(store, {**visible, "0.q.o": vector(2, 5)}) is None
                assert not replay(store, rows, {**dims, "0.scores.h": Atom(1)})
                bad = attention(batch, layers, full, batch[:-1] + (4,))
                assert bounds(bad) == (lo, hi)
                assert suffix_conflict(bad, lo, hi)
                assert not attempt(bad, lo)
    print("all-leading literals: 24 successful least-rank and reference replays, 24 incompatible value sequences")

    for source in ((7, 3), (2, 5, 3)):
        for full in (False, True):
            store = attention((2, 3), 1, full, source)
            lo, hi = bounds(store)
            assert not attempt(store, lo)
            assert suffix_conflict(store, lo, hi) == (not full)
            assert suffix_conflict(store, lo, hi, leading_only=True)
            if full:
                rows, dims = certificate((2, 3), 1, True, insert=source[-2])
                assert replay(store, rows, dims)
                visible = {x: rows[x] for x in visible_names(store)}
                assert recover(store, visible) == (rows, dims)
                for name in ("exp_vals", "sum", "projected"):
                    key = f"0.{name}.b"
                    reset = {**rows, key: word(*rows[key].flat)}
                    assert not replay(store, reset, dims)
                    assert recover(store, {**visible, key: reset[key]}) is None
    print("two raw batch conflicts, two expanded full witnesses with marker controls")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("the coverage controls need Python assertions enabled")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--forest", action="store_true", help="also run a0_forest.classify")
    args = cli.parse_args()
    check()
    check_prefix_batches()
    coverage(args.forest)
