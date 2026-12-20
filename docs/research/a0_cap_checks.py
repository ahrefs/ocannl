"""Finite checks for the A0 review, using Python 3.9+ and the standard library.

Run python3 docs/research/a0_cap_checks.py from the repository root.
This compares ground relations, not OCaml executions. See technical report
Definitions 1.2, 2.2 and 2.12 for the independent expansion oracle.
"""

from itertools import combinations_with_replacement, product

# The broadcast singleton is distinct from the exact width 1.
TOP = None


def below(x, y):
    return y is TOP or x == y


def fits(result, left, right):
    gap = len(result) - len(left) - len(right)
    if gap < 0:
        return False
    expanded = left + (TOP,) * gap + right
    return all(below(x, y) for x, y in zip(result, expanded))


def join(column):
    first = column[0]
    return first if all(x == first for x in column) else TOP


def summary(results):
    # zip stops at the shortest result. Read the suffix from its outer edge.
    prefix = tuple(map(join, zip(*results)))
    suffix = tuple(map(join, zip(*(reversed(r) for r in results))))
    return prefix, suffix


def admits(bounds, left, right):
    prefix, suffix = bounds
    return (len(left) + len(right) <= len(prefix)
            and all(below(x, y) for x, y in zip(prefix, left))
            and all(below(x, y) for x, y in zip(suffix, reversed(right))))


def check_witnesses():
    # Lemma 5.1. Changing a bound row's split preserves its flat equation
    # but can invalidate the constraint that used the original binding.
    assert fits((2, 9), (2,), ())
    assert not fits((2, 9), (), (2,))

    # Corollary 5.10. With only the residual edge alpha <= beta, the
    # identity substitution permits this non-solution.
    assert not below(2, 3)

    # Proposition 6.4. Choosing equal ranks does not fix the marker.
    assert fits((2, TOP), (2,), ())
    assert fits((3, 2), (), (2,))
    assert not below(3, 2)

    # Two leading caps followed by an operand pinned at the trailing edge.
    # Keeping only the shorter result accepts a forbidden binding.
    long, short = (2, 3, 9), (2, 3)
    assert fits(short, (), (3,)) and not fits(long, (), (3,))
    assert not admits(summary((long, short)), (), (3,))
    assert admits(summary(((2, 3, 3), short)), (), (3,))
    # Equal-rank operands with identical flat axes distinguish the two
    # sides of the summary. A single rank-two result cannot do this.
    assert all(fits(r, (TOP, 3), ()) for r in (long, short))
    assert not all(fits(r, (), (TOP, 3)) for r in (long, short))


def check_caps():
    # Exhaust all pairs including repeated caps and the empty row.
    rows = [r for n in range(4) for r in product((TOP, 1, 2, 3), repeat=n)]
    operands = [(r[:i], r[i:]) for r in rows for i in range(len(r) + 1)]
    # For each possible result, tabulate the set of marked operands it admits.
    singles = {r: bytes(fits(r, l, t) for l, t in operands) for r in rows}
    representable = set(singles.values())
    pairs = lost = 0
    for a, b in combinations_with_replacement(rows, 2):
        expected = bytes(x & y for x, y in zip(singles[a], singles[b]))
        bounds = summary((a, b))
        assert bytes(admits(bounds, l, t) for l, t in operands) == expected, (a, b)
        prefix, suffix = bounds
        collapsible = prefix == suffix[::-1]
        assert collapsible == (expected in representable), (a, b)
        if collapsible:
            assert singles[prefix] == expected
        else:
            lost += 1
        pairs += 1
    print(f"{pairs} result pairs, {len(operands)} marked operands, "
          f"{lost} pairs cannot be represented by one result")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check_witnesses()
    check_caps()
