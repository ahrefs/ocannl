"""Finite checks for proposed revisions, separate from the Lean supplements.
Python 3.9+, standard library. Run without -O (the checks use assertions).
"""
from itertools import combinations, combinations_with_replacement, product
from struct import pack, unpack


def maps(n, rank):
    # -1 denotes a pinned zero. Only non-singleton consumer axes need labels.
    for k in range(min(n, rank) + 1):
        for slots in combinations(range(rank), k):
            for sources in combinations(range(n), k):
                d = dict(zip(slots, sources))
                yield tuple(d.get(i, -1) for i in range(rank))


def read(p, v):
    return tuple(0 if i < 0 else v[i] for i in p)


def accepts(p, q, n):
    # Evaluate W = 1 on the following set, X = delta at u.
    a = (1,) * n
    u = read(p, a)
    b = tuple(int(i in p) for i in range(n))
    return sum(read(q, v) == u for v in {a, b}) == len({a, b})


def check_maps():
    count = 0
    for n in range(6):
        for rank in range(6):
            family = list(maps(n, rank))
            for p, q in product(family, repeat=2):
                assert accepts(p, q, n) == (p == q), (n, p, q)
                count += 1
    # A permutation and a repeated source pass if we drop the hypotheses.
    for q in [(1, 0), (0, 0)]:
        assert accepts((0, 1), q, 2)
        assert read((0, 1), (0, 1)) != read(q, (0, 1))
    print("A1 ordered map comparisons", count, "and two out-of-class controls")


def fits(row, c):
    left, right = row
    gap = len(c) - len(left) - len(right)
    return gap >= 0 and all(d == 0 or d == v for d, v in zip(left + (0,) * gap + right, c))


def teaching_set(row):
    # 0 is a wildcard in a pattern. Consumers have positive widths.
    left, right = row
    word = left + right
    m = len(word)
    short = tuple(x or 2 for x in word)
    new = max(short, default=0) + 1
    long = tuple(x or new for x in left + (0,) * m + right)
    negatives = [short[:j] + (v + 1,) + short[j+1:]
                 for j, v in enumerate(word) if v]
    if left and left[-1] == 0:
        negatives.append(short[:len(left)-1] + short[len(left):])
    elif right and right[0] == 0:
        negatives.append(short[:len(left)] + short[len(left)+1:])
    return (short, long), negatives


def check_rows():
    rows = [(w[:k], w[k:]) for m in range(4)
            for w in product(range(4), repeat=m) for k in range(m+1)]
    # Independent finite semantics on all consumers through twice the max rank.
    cs = [c for n in range(7) for c in product(range(1, 5), repeat=n)]
    languages = {r: int(''.join('1' if fits(r, c) else '0' for c in cs), 2) for r in rows}
    for p in rows:
        yes, no = teaching_set(p)
        for q in rows:
            positive = all(fits(q, v) for v in yes)
            equal = positive and not any(fits(q, v) for v in no)
            assert positive == (languages[p] & ~languages[q] == 0), (p, q)
            assert equal == (languages[p] == languages[q]), (p, q)
    print("A1 row pairs", len(rows)**2, "against", len(cs), "literal consumers")


def check_generic_models():
    # Terms 0..2 denote public variables, 3 and 4 denote constants 1 and 2.
    equations = list(combinations(range(5), 2))
    points = [v + (1, 2) for v in product(range(1, 6), repeat=3)]
    def sat(es, point):
        return all(point[i] == point[j] for i, j in es)

    models = []
    for k in range(4):
        for es in combinations(equations, k):
            solutions = {v for v in points if sat(es, v)}
            if not solutions:
                continue
            # Compute one fresh value per unpinned equality class.
            labels = list(range(5))
            for i, j in es:
                src, dst = labels[i], labels[j]
                labels = [dst if x == src else x for x in labels]
            values = {labels[3]: 1, labels[4]: 2}
            generic = tuple(values.setdefault(x, len(values)+1) for x in labels)
            assert generic in solutions
            models.append((generic, solutions))
    for (g, a), (_, b) in product(models, repeat=2):
        assert (g in b) == (a <= b)
        if a == b:
            # Check every possible comparison of two exported exact atoms.
            for i, j in equations:
                assert (g[i] == g[j]) == all(v[i] == v[j] for v in a)
    print("A1 generic valuation containment comparisons", len(models)**2)


def shapes(table):
    peak = west = north = pit = False
    for u, v in combinations(table, 2):
        for (a, c), (b, d) in combinations(zip(u, v), 2):
            peak |= a == b == c < d
            west |= a < c <= b == d
            north |= a < b <= c == d
            pit |= a < b == c == d
    return peak, west, north, pit


# All legal selections and subsets of the other three corners.
GATES = [(i, frozenset(j for j in range(4) if mask >> j & 1))
         for i in range(4) for mask in range(16) if not (mask >> i & 1)]


def check_table(table):
    sigs = [0] * len(GATES)
    for n, (x, y, z, w) in enumerate(product(range(len(table)), range(len(table)),
                                            range(len(table[0])), range(len(table[0])))):
        s = table[x][z], table[x][w], table[y][z], table[y][w]
        losers = [sum(1 << k for k, score in enumerate(s) if score > v) for v in s]
        for h, (i, rivals) in enumerate(GATES):
            if all(not (losers[i] >> j & 1) for j in rivals):
                sigs[h] |= 1 << n
    eq = imp = True
    for (p, r), a in zip(GATES, sigs):
        for (q, t), b in zip(GATES, sigs):
            eq &= ((a == b) == ((not r and not t) or (p == q and r == t)))
            imp &= ((a & ~b == 0) == (not t or (p == q and t <= r)))
    peak, west, north, _ = shapes(table)
    assert eq == peak and imp == (peak and west and north), table


def check_tables():
    rows = list(combinations_with_replacement(range(4), 3))
    count = 0
    for t in product(rows, repeat=3):
        if all(a <= b <= c for a, b, c in zip(*t)):
            check_table(t)
            count += 1
    h = 2**24
    t = [[int(unpack('>f', pack('>f', x + y))[0]) - h for y in (0, 1, 5, 6)]
         for x in (h - 2, h)]
    assert t == [[-2, -1, 4, 4], [0, 0, 4, 6]]
    assert shapes(t) == (True, True, True, False)
    check_table(t)
    print("A2 monotone 3x3 tables", count, "plus the binary32 separation", t)


def check_deletions():
    # Full fiber and all one-deletions. All m^2 keys are distinct for m>=3.
    for m in range(3, 33):
        n = (m-1).bit_length()
        scores = [[int(i == q) for i in range(m)] for q in range(m)]
        for k in range(n):
            column = [(i >> k) & 1 for i in range(m)]
            if sum(column) < 2:
                column = [1-x for x in column]
            scores.append(column)
        indices = range(m)
        gates = [(p, [i for i in indices if i != q])
                 for q in range(m+1) for p in indices if p != q]
        signatures = {tuple(s[p] == max(s[i] for i in fiber) for s in scores)
                      for p, fiber in gates}
        assert len(signatures) == len(gates) == m*m, m
    print("A2 deletion-family equality construction passed for m = 3 through 32")


def check_layout_case(n=4):
    # A proposed compiler workload. Reference semantics only.
    # Two outputs at every (i,j), indexed by b=0 for three taps or b=1 for four.
    events = [(i+j, (i, j, b), a, d)
              for i, j, b in product(range(n), range(n), range(2))
              for a, d in product(range(2), repeat=2) if b or (a, d) != (1, 1)]

    def slot(event, merge_corner):
        s, (_, _, b), a, d = event
        return s, 0 if merge_corner and (a, d) == (0, 0) else b, a, d

    def direct(x, y, rounded):
        scores, best = [], {}
        for s, out, a, d in events:
            v = x[s, a] + y[d]
            if rounded:
                v = int(unpack('>f', pack('>f', v))[0])
            scores.append(v)
            best[out] = max(v, best.get(out, v))
        return [v == best[e[1]] for v, e in zip(scores, events)]

    def replay(bits, merge_corner):
        cells = {}
        for e, bit in zip(events, bits):
            cells.setdefault(slot(e, merge_corner), bit)
        assert len(cells) == (6 if merge_corner else 7)*(2*n-1)
        return [cells[slot(e, merge_corner)] for e in events]

    def scatter(bits):
        left, right = [0]*(2*(2*n-1)), [0, 0]
        for (s, (i, j, b), a, d), bit in zip(events, bits):
            if bit:
                z = 1 + 2*(n*i+j) + b
                left[2*s+a] += z
                right[d] += z
        return left, right

    h = 2**23
    x = {(s, a): h+a for s, a in product(range(2*n-1), range(2))}
    y = [h, h+1]
    exact, rounded = [direct(x, y, mode) for mode in (False, True)]
    assert replay(exact, True) == exact
    assert replay(rounded, False) == rounded
    bad = replay(rounded, True)
    assert sum(b != c for b, c in zip(rounded, bad)) == n*n
    assert all(v != w for v, w in zip(scatter(bad), scatter(rounded)))

    # Separate every rounded key by peak and pit inputs.
    sigs = [0] * len(events)
    pairs = list(product(x, range(2)))
    for j, (addr, d) in enumerate(pairs):
        for pit in range(2):
            # A single high pair at sums around 2^24, or a single low pair
            # at sums around 2^24+2. Use representable operands throughout.
            x1 = {k: h + (2-int(k == addr) if pit else int(k == addr)) for k in x}
            y1 = [h + (2-int(k == d) if pit else int(k == d)) for k in range(2)]
            bits = direct(x1, y1, True)
            assert bits == replay(bits, False)
            for k, bit in enumerate(bits):
                sigs[k] |= int(bit) << (2*j + pit)
    assert len(set(sigs)) == 7*(2*n-1)
    print("A2 proposed case", n, "side length,", len(events), "events,",
          len(set(sigs)), "rounded classes,", n*n, "incorrect reuses, both scatters differ")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check_maps()
    check_rows()
    check_generic_models()
    check_tables()
    check_deletions()
    check_layout_case()
