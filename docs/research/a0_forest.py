"""Finite-state reference for A0 forests, using only the standard library.

Run python3 -B docs/research/a0_forest.py. See a0-forest.md for the
queue bounds, synchronization argument and limits of this experiment.
"""

from collections import deque
from dataclasses import dataclass
from itertools import product

from a0_bounded import Atom, Constraint, Row, Slot, TOP, branches, greatest, lower
from a0_small_model import rank_bound, width


class OutsideForest(ValueError):
    """The sufficient structural test failed. No satisfiability verdict."""


@dataclass(frozen=True)
class Plan:
    groups: tuple     # names advancing synchronously on a single clock
    skew: tuple       # an upper bound on pairwise rank differences per group
    bridges: tuple    # ordered hole pairs, possibly with several comparisons


def _components(graph):
    """Strong components, with explicit stacks for long chains."""
    reverse = {x: set() for x in graph}
    for x in graph:
        for y in graph[x]:
            reverse[y].add(x)

    def visit(adjacency, roots):
        seen = set()
        for root in roots:
            if root in seen:
                continue
            order = []
            stack = [(root, False)]
            while stack:
                x, leave = stack.pop()
                if leave:
                    order.append(x)
                elif x not in seen:
                    seen.add(x)
                    stack.append((x, True))
                    stack.extend((y, False) for y in adjacency[x])
            yield order

    order = [x for tree in visit(graph, graph) for x in tree]
    return tuple(sorted(tuple(sorted(g)) for g in visit(reverse, reversed(order))))


def _partition(store, graph):
    groups = _components(graph)
    group = {x: i for i, names in enumerate(groups) for x in names}
    skew = [0] * len(groups)
    bridges = set()
    for c in store:
        x, y = c.result.hole, c.operand.hole
        if x is None and y is None:
            continue
        if x is not None and y is not None and group[x] != group[y]:
            bridges.add((x, y))
        elif x != y:
            # A simple rank path pays at most the sum of the absolute
            # explicit-width differences. Include closed anchors too.
            i = group[y if x is None else x]
            skew[i] += abs(width(c.result) - width(c.operand))
    # A second distinct pair on the same component edge also forms a cycle.
    parent = list(range(len(groups)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for x, y in bridges:
        a, b = root(group[x]), root(group[y])
        if a == b:
            return None
        parent[a] = b
    return Plan(groups, tuple(skew), tuple(sorted(bridges)))


def classify(store):
    """Find a forest of synchronized groups, independent of axis values."""
    store = tuple(dict.fromkeys(store))
    graph = {}
    bounded = set()

    def arc(t, u):
        if u.hole is not None:
            if t.hole is None:
                bounded.add(u.hole)
            else:
                graph[t.hole].add(u.hole)

    for c in store:
        for t in (c.result, c.operand):
            if t.hole is not None:
                if not isinstance(t.hole, str):
                    raise TypeError("expected a row name")
                graph.setdefault(t.hole, set())
            for d in t.left + t.right:
                if d is not TOP and not isinstance(d, (Atom, str)):
                    raise TypeError("expected a source dimension")
        arc(c.result, c.operand)
        if c.equal:
            arc(c.operand, c.result)
    plan = _partition(store, graph)
    if plan is not None:
        return plan

    # Rows downstream from closed results have absolute bounds. Merge
    # connected bounded groups and retry before refusing a structural cycle.
    todo = list(bounded)
    while todo:
        for y in graph[todo.pop()]:
            if y not in bounded:
                bounded.add(y)
                todo.append(y)
    for x in bounded:
        for y in tuple(graph[x]):
            graph[y].add(x)
    plan = _partition(store, graph)
    if plan is None:
        raise OutsideForest("cycle or distinct parallel hole pairs between groups")
    return plan


# Only ground dimensions occur in the queues. TOP is a real letter.
MARK, END, IDLE = object(), object(), object()
BEFORE, AFTER, DONE = range(3)


def _drain(left, right, equal, ldone, rdone, limit):
    """Cancel all available pairs. Keep at most one nonempty residual."""
    i = 0
    while i < len(left) and i < len(right) and right[i] is not MARK:
        if left[i] != right[i] and (equal or right[i] is not TOP):
            return
        i += 1
    left, right = left[i:], right[i:]
    if right and right[0] is MARK:
        # Stop the gap before some available letter, or at end-of-input.
        # Only the operand can emit MARK, and only once.
        for gap in range(len(left) + int(ldone)):
            yield from _drain(left[gap:], right[1:], equal, ldone, rdone, limit)
        # Absorb the rest, keeping the choice of where to stop for later.
        if not ldone and len(right) <= limit:
            yield (), right
    elif not (left and rdone or right and ldone) and max(len(left), len(right)) <= limit:
        yield left, right


def _emit(row, marked, event):
    if event is END:
        return row.right
    if event is MARK:
        return (MARK,) if marked else ()
    return (event,)


def _front(row, marked):
    if row.hole is not None:
        return row.left
    return row.left + ((MARK,) if marked else ()) + row.right


def _initial(c, limit):
    t, u = c.result, c.operand
    yield from _drain(_front(t, False), _front(u, not c.equal), c.equal,
                      t.hole is None, u.hole is None, limit)


def _advance(c, limit, residual, tick, finished):
    t, u = c.result, c.operand
    left, right = residual
    if t.hole in tick:
        left += _emit(t, False, tick[t.hole])
    if u.hole in tick:
        right += _emit(u, not c.equal, tick[u.hole])
    yield from _drain(left, right, c.equal, t.hole in finished, u.hole in finished, limit)


def _ground(store, values):
    def term(t):
        def fix(word):
            return tuple(values.get(d, d) for d in word)
        return Row(fix(t.left), t.hole, fix(t.right))
    return tuple(Constraint(term(c.result), term(c.operand), c.equal) for c in store)


def _witness(names, state, parent):
    trace = []
    while parent[state] is not None:
        state, tick = parent[state]
        trace.append(tick)
    words = {x: [] for x in names}
    for tick in reversed(trace):
        for x, event in tick.items():
            if event is not END:
                words[x].append(event)
    holes = {}
    for x, word in words.items():
        i = word.index(MARK)
        holes[x] = Row(tuple(word[:i]), None, tuple(word[i + 1:]))
    return holes


def _stages(names, comparisons, store):
    """Sample adjacent tracks first, checking an edge as soon as possible."""
    adjacent = {x: set() for x in names}
    for j in comparisons:
        x, y = store[j].result.hole, store[j].operand.hole
        if x in adjacent and y in adjacent:
            adjacent[x].add(y)
            adjacent[y].add(x)
    todo = deque(names[:1])
    stages = {}
    while todo:
        x = todo.popleft()
        if x not in stages:
            stages[x] = []
            todo.extend(sorted(adjacent[x] - stages.keys()))
    index = {x: k for k, x in enumerate(stages)}
    for j in comparisons:
        c = store[j]
        last = max((c.result.hole, c.operand.hole), key=lambda x: index.get(x, -1))
        stages[last].append(j)
    return tuple(stages.items())


def _ticks(stages, phase, queues, store, limits, alphabet, marked):
    """Generate one clock tick, pruning impossible partial tuples early."""
    stack = [(0, {}, phase, queues)]
    while stack:
        i, tick, after, residuals = stack.pop()
        if i == len(stages):
            yield tick, (tuple(after.values()), residuals)
            continue
        x, checks = stages[i]
        special = MARK if phase[x] == BEFORE else END
        if phase[x] == DONE:
            events = (IDLE,)
        elif phase[x] == BEFORE and x not in marked:
            events = (MARK,)
        else:
            events = alphabet + (special,)
        for event in events:
            current, updated = tick, after
            if event is not IDLE:
                current = {**tick, x: event}
                if event is special:
                    updated = {**after, x: phase[x] + 1}
            finished = {None} | {n for n in updated if updated[n] == DONE}
            options = []
            for j in checks:
                steps = tuple(_advance(store[j], limits[j], residuals[j], current, finished))
                if not steps:
                    break
                options.append(steps)
            else:
                for changes in product(*options):
                    pending = list(residuals)
                    for j, pair in zip(checks, changes):
                        pending[j] = pair
                    stack.append((i + 1, current, updated, tuple(pending)))


def _search(plan, store, stats):
    """Breadth-first exploration of one connected piece, with a predecessor tree."""
    names = tuple(x for g in plan.groups for x in g)
    group = {x: i for i, g in enumerate(plan.groups) for x in g}
    marked = {c.operand.hole for c in store if not c.equal}
    alphabet = tuple(dict.fromkeys([TOP] + [d for c in store for t in (c.result, c.operand)
                                           for d in t.left + t.right]))
    affected = [[] for _ in plan.groups]
    limits = []
    for j, c in enumerate(store):
        x, y = c.result.hole, c.operand.hole
        clocks = {group[v] for v in (x, y) if v is not None}
        for i in clocks:
            affected[i].append(j)
        skew = plan.skew[group[x]] if None not in (x, y) and x != y and len(clocks) == 1 else 0
        limits.append(max(width(c.result), width(c.operand)) + skew + 2)
    stages = [_stages(g, affected[i], store) for i, g in enumerate(plan.groups)]

    queue = deque()
    parent = {}
    for residuals in product(*(_initial(c, limit) for c, limit in zip(store, limits))):
        state = (BEFORE,) * len(names), residuals
        queue.append(state)
        parent[state] = None
    while queue:
        state = queue.popleft()
        stats["visited"] += 1
        phases, residuals = state
        phase = dict(zip(names, phases))
        if all(p == DONE for p in phases):
            return _witness(names, state, parent)
        for i, g in enumerate(plan.groups):
            if all(phase[x] == DONE for x in g):
                continue
            for tick, nxt in _ticks(stages[i], phase, residuals, store, limits, alphabet, marked):
                if nxt not in parent:
                    parent[nxt] = state, tick
                    queue.append(nxt)
    return None


def _pieces(store):
    """Connected row components become independent once scalars are fixed."""
    graph = {}
    closed = []
    for c in store:
        names = {c.result.hole, c.operand.hole} - {None}
        if not names:
            closed.append(c)
        for x in names:
            graph.setdefault(x, set()).update(names - {x})
    groups = _components(graph)
    owner = {x: i for i, g in enumerate(groups) for x in g}
    pieces = [[] for _ in groups]
    for c in store:
        x = c.result.hole if c.result.hole is not None else c.operand.hole
        if x is not None:
            pieces[owner[x]].append(c)
    parts = []
    for piece in sorted(pieces, key=len):
        scalars = sorted({d for c in piece for t in (c.result, c.operand)
                          for d in t.left + t.right if isinstance(d, str)})
        parts.append((classify(piece), piece, scalars, {}))
    return closed, parts


def _reverse(t):
    return Row(t.right[::-1], t.hole, t.left[::-1])


def _requirements(closed_edges, store):
    """Necessary scalar constraints from fixed ranks and exposed flanks."""
    edges = list(closed_edges)

    def observe(t, u, equal):
        # A bare result supplies each explicit flank of the operand.
        # Keep the two offsets distinct even if a later rank aliases them.
        if t.hole is None or width(t):
            return
        for flank, offset in ((u.left, 0), (u.right, -len(u.right))):
            for i, d in enumerate(flank, offset):
                slot = Slot(t.hole, i)
                edges.append((slot, d))
                if equal:
                    edges.append((d, slot))

    for c in store:
        observe(c.result, c.operand, c.equal)
        if c.equal:
            observe(c.operand, c.result, True)
    return greatest(edges)


def solve(store, *, stats=None):
    """Return (closed hole rows, scalar assignment), None, or raise OutsideForest."""
    store = tuple(dict.fromkeys(store))
    classify(store)
    if stats is None:
        stats = {}
    stats.update(visited=0, assignments=0)
    terms = [t for c in store for t in (c.result, c.operand)]
    reverse = sum(len(t.right) - len(t.left) for t in terms) > 0
    search = [Constraint(_reverse(c.result), _reverse(c.operand), c.equal)
              for c in store] if reverse else store
    closed, pieces = _pieces(search)
    edges = lower(closed, {})
    requirements = None if edges is None else _requirements(edges, search)
    if requirements is None:
        return None
    fixed = {x: d for x, d in requirements.items() if isinstance(x, str) and d is not TOP}
    axes = [d for t in terms for d in t.left + t.right]
    scalars = sorted({d for d in axes if isinstance(d, str)} - fixed.keys())
    alphabet = tuple(dict.fromkeys([TOP] + [d for d in axes if isinstance(d, Atom)]))
    for assignment in product(alphabet, repeat=len(scalars)):
        stats["assignments"] += 1
        values = {**fixed, **dict(zip(scalars, assignment))}
        if any(values.get(y, y) is not TOP and values.get(x, x) != values.get(y, y)
               for x, y in edges):
            continue
        holes = {}
        for plan, piece, visible, cache in pieces:
            key = tuple(values[x] for x in visible)
            if key not in cache:
                cache[key] = _search(plan, _ground(piece, values), stats)
            answer = cache[key]
            if answer is None:
                break
            holes.update(answer)
        else:
            if reverse:
                holes = {x: _reverse(t) for x, t in holes.items()}
            # Replay the original spelling without the queue semantics.
            edges = lower(store, holes)
            if edges is None or any(values.get(y, y) is not TOP and
                                    values.get(x, x) != values.get(y, y) for x, y in edges):
                raise AssertionError("invalid forest witness")
            return holes, values
    return None


def check():
    a, b = Atom(3), Atom(5)
    x, y, z = (Row(hole=h) for h in "xyz")
    # The source identity. Both possible downstream uses pass alone,
    # but they force different positions for the same marker.
    identity = [Constraint(x, y, True), Constraint(y, Row(right=(a, b)), True)]
    middle = Constraint(Row(right=(a, Atom(9), b)), x)
    leading = Constraint(Row(right=(Atom(9), a, b)), x)
    assert solve(identity + [middle])[0]["x"] == Row((a,), None, (b,))
    assert solve(identity + [leading])[0]["x"] == Row(right=(a, b))
    assert solve(identity + [middle, leading]) is None

    # Both ranks are unbounded before joining. The two shared comparisons
    # force opposite marker positions for every surviving flat word.
    def periodic(atom):
        return [Constraint(Row((), "y", (atom,)), Row((atom,), "y"), True),
                Constraint(y, Row((atom,)))]

    source = [Constraint(Row((), "x", (b, a)), Row((a, b), "x"), True),
              Constraint(x, Row((a,), None, (a,)))]
    base = source + periodic(a)
    first = Constraint(Row((), "x", (b, b)), y)
    last = Constraint(Row((b,), "x"), y)
    for use, answer in [(first, Row((a,))), (last, Row(right=(a,)))]:
        store = base + [use]
        assert rank_bound(store) is None
        holes, _ = solve(store)
        assert holes["x"].flat == (a, b, a) and holes["y"] == answer
    joint = base + [first, last]
    stats = {}
    assert rank_bound(joint) is None and solve(joint, stats=stats) is None
    print("parallel comparisons require opposite placements, refuted in",
          stats["visited"], "states")

    # A long result prefix must pass while the operand clock waits. Moving
    # the operand marker to the front is forced by the initial b.
    wait = [Constraint(x, Row((b,) * 4, None, (a,) * 4)),
            Constraint(y, Row((a,) * 4), True), Constraint(x, y)]
    assert rank_bound(wait) is None
    holes, _ = solve(wait)
    assert holes["y"] == Row(right=(a,) * 4)
    assert holes["x"].flat == (b,) * 4 + (a,) * 4
    print("one-way bridge waits across four unmatched axes")

    # Separate pieces agree on one scalar. The flat suffix equations
    # force d even though its value is free in the initial relaxation.
    def fix(hole, atom):
        return Constraint(Row((), hole, ("d",)), Row((), hole, (atom,)), True)

    assert solve([fix("x", a), fix("y", b)]) is None
    assert solve([fix("x", a), fix("y", a)])[1] == {"d": a}
    # Prefix and suffix requirements are necessary independently, but
    # cannot be identified without knowing the rank.
    separate = [Constraint(x, Row((a,))), Constraint(x, Row(right=(b,)))]
    assert solve(separate)[0]["x"].flat == (a, b)
    stats = {}
    assert solve(separate + [Constraint(x, Row((b,)))], stats=stats) is None
    assert stats["visited"] == 0

    # A genuine component cycle falls outside. Anchoring a result bounds
    # its entire downstream cone and permits a synchronized fallback.
    cycle = [Constraint(x, y), Constraint(x, z), Constraint(y, z)]
    try:
        solve(cycle)
    except OutsideForest:
        pass
    else:
        raise AssertionError("unsupported cycle admitted")
    anchored = cycle + [Constraint(Row((a,)), x)]
    assert not classify(anchored).bridges and solve(anchored) is not None
    print("shared identity, unanchored cycle and bounded fallback checked")


def check_tree():
    # u -> {x, y} -> z <- v. The middle group has unequal ranks and
    # two different boundary tracks. Both incoming uses fix the same z.
    a, b, c = map(Atom, (2, 3, 5))
    x, y, z, u, v = (Row(hole=h) for h in "xyzuv")
    tree = [Constraint(x, Row((a,), "y"), True), Constraint(y, Row((c, b)), True),
            Constraint(z, Row((b,)), True), Constraint(u, Row((a, c, c, b)), True),
            Constraint(u, x), Constraint(y, z), Constraint(v, z)]
    for word, expected in [((c, b), True), ((b, c), False)]:
        store = tree + [Constraint(v, Row(word), True)]
        plan = classify(store)
        assert ("x", "y") in plan.groups
        assert plan.bridges == (("u", "x"), ("v", "z"), ("y", "z"))
        bounds = {"x": 3, "y": 2, "z": 1, "u": 4, "v": 2}
        assert (next(branches(store, bounds), None) is not None) == expected
        answer = solve(store)
        assert (answer is not None) == expected
        if expected:
            assert answer[0]["z"] == Row(right=(b,))

    # Shape.Bridges.Control.chain_joint, which has a separate Lean proof.
    for end in (a, b):
        chain = [Constraint(z, x), Constraint(x, Row((end,), None, (end,))),
                 Constraint(y, Row(right=(a,)), True),
                 Constraint(Row((a,), "x"), y), Constraint(Row((), "x", (a,)), y)]
        assert (solve(chain) is not None) == (a == end)

    # The same group pair with different endpoints is outside the
    # schedule argument unless the bounded fallback applies.
    parallel = [Constraint(x, y, True), Constraint(x, z), Constraint(y, z)]
    try:
        classify(parallel)
    except OutsideForest:
        pass
    else:
        raise AssertionError("different endpoint tracks bundled")
    print("mixed orientations, unequal ranks and parallel endpoints checked")


def _literal_fit(test, words, splits, value):
    """Direct end tests for differential controls. No lowering or scalar solver."""
    def expand(t):
        return tuple(value if d == "d" else d for d in t.left + words[t.hole] + t.right)

    t, u = test.result, test.operand
    result, operand = expand(t), expand(u)
    if test.equal:
        return result == operand
    if len(result) < len(operand):
        return False
    p = len(u.left) + splits[u.hole]
    selected = result[:p] + result[len(result) - (len(operand) - p):]
    return all(y is TOP or x == y for x, y in zip(selected, operand))


def check_differential():
    a, b = Atom(1), Atom(1, "channel")
    x, y = Row(hole="x"), Row(hole="y")
    patterns = [
        [Constraint(x, y)],
        [Constraint(x, y, True)],
        [Constraint(x, Row((a,), "y"), True)],
        [Constraint(Row((b,), "x"), Row((), "y", (a,)), True)],
        [Constraint(Row((), "x", (a,)), Row((b,), "y"))],
        [Constraint(x, y), Constraint(y, x)],
        [Constraint(Row(("d",), "x", (b,)), Row((), "y", ("d",)))],
        [Constraint(Row((), "x", (b, b)), y), Constraint(Row((b,), "x"), y)],
        [Constraint(y, Row(("d",), "x")), Constraint(Row((), "y", (a,)), x)],
    ]

    # Every pinned flat pair through rank two. The extra fresh value is
    # intentionally absent from every input and from the forest alphabet.
    words = [w for n in range(3) for w in product((TOP, a, b, "d"), repeat=n)]
    checked = accepted = 0
    for left, right, tests in product(words, words, patterns):
        flat = {"x": left, "y": right}
        expected = any(
            all(_literal_fit(c, flat, {"x": i, "y": j}, d) for c in tests)
            for i, j, d in product(range(len(left) + 1), range(len(right) + 1),
                                   (TOP, a, b, Atom(7))))
        store = [Constraint(x, Row(left), True), Constraint(y, Row(right), True)] + tests
        assert (solve(store) is not None) == expected, store
        checked += 1
        accepted += int(expected)
    print(checked, "flat pairs and patterns against ground placements,", accepted, "accepted")

    # Now leave both words and both ranks open. Each closed result
    # guarantees rank <= 2, so bounded search is exhaustive here.
    checked = accepted = 0
    caps = list(product((TOP, a, b), repeat=2))
    for left, right, tests in product(caps, caps, patterns):
        store = [Constraint(Row(left), x), Constraint(Row(right), y)] + tests
        expected = next(branches(store, {"x": 2, "y": 2}), None) is not None
        assert (solve(store) is not None) == expected, store
        checked += 1
        accepted += int(expected)
    print(checked, "open pairs and patterns against bounded search,", accepted, "accepted")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("the forest controls need Python assertions enabled")
    check()
    check_tree()
    check_differential()
