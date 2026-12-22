"""Recover local labels from the real depth-one OCaml attention runs.

Run python3 -B docs/research/a0_observed.py /path/to/test-run/log.
See a0-evaluation.md for how to capture the six baseline graphs and three modified controls.
"""

import argparse
from pathlib import Path

from a0_bounded import Atom, Row, TOP
from a0_coverage import attention, recover, replay, vector, visible_names, word

BATCHES = {1: (3,), 2: (2, 3), 3: (2, 5, 3)}
SOURCES = {"insert": (2, 5, 3), "extend": (2, 4), "prepend": (7, 3)}


def parse_row(text):
    def axis(field):
        width, basis = field.split("@")
        if (width, basis) == ("1", "bcast_if_1"):
            return TOP
        return Atom(int(width), basis)

    marker, payload = text.split(":")
    axes = tuple(map(axis, payload.split(","))) if payload else ()
    k = int(marker)
    if not 0 <= k <= len(axes):
        raise ValueError(f"invalid marker in {text!r}")
    return Row(axes[:k], None, axes[k:])


def read(lines):
    cases = {}
    for line in lines:
        if not line.startswith("A0_PORT\t"):
            continue
        _, variant, rank, name, batch, inp, out = line.rstrip("\r\n").split("\t")
        group = cases.setdefault((variant, int(rank)), {})
        if name in group:
            raise ValueError(f"duplicate {variant} rank {rank} tensor {name}")
        group[name] = tuple(map(parse_row, (batch, inp, out)))
    expected = {(v, r) for r in BATCHES for v in ("raw", "softmax")}
    expected.update((v, 2) for v in SOURCES)
    if cases.keys() != expected:
        raise ValueError(f"wrong attention cases: {expected ^ cases.keys()}")
    return cases


def check(variant, rank, ports):
    full = variant != "raw"
    batch = BATCHES[rank]
    source = SOURCES.get(variant)
    store = attention(batch, 1, full, source, prefix_batch=True)

    def literal(axes):
        return Row(left=tuple(map(Atom, axes))), Row(), vector(8)

    fixed = {"x": literal(batch)}
    # Fold each identity view back into the producer. Only the batch
    # marker may change. The original store has no identity nodes, no
    # explicit residual batch and no annotation on V's batch.
    observations = 3 * len(ports)
    ports = dict(ports)
    originals = {}
    if source is not None:
        fixed["source"] = literal(source)
        views = ["projected", "exp_vals"] if variant == "prepend" else ["projected"]
        for name in views:
            before = ports.pop(name + "_before")
            after = ports[name]
            if before[0].flat != after[0].flat or before[1:] != after[1:]:
                raise ValueError(f"{variant}: {name} view changed more than its batch marker")
            originals[f"0.{name}.b"] = before[0]
    if full:
        fixed["width"] = (Row(), Row(), word(TOP))
    else:
        fixed["attn"] = ports["scores"]  # raw attention uses scores directly
    for name, rows in fixed.items():
        if ports.get(name) != rows:
            raise ValueError(f"{variant} rank {rank}: bad source or alias {name}")
    visible = {}
    for name, rows in ports.items():
        if name in fixed:
            continue
        for port, row in zip("bio", rows):
            if name in {"w_q", "w_k", "w_v", "w_o"} and port == "b":
                if row != Row():
                    raise ValueError(f"unexpected parameter batch on {name}")
                continue
            visible[f"0.{name}.{port}"] = row
    if visible.keys() != visible_names(store):
        raise ValueError(f"unexpected port inventory: {visible.keys() ^ visible_names(store)}")
    answer = recover(store, visible)
    if answer is None or not replay(store, *answer):
        raise ValueError(f"{variant} rank {rank}: production answer fails replay")
    for key, before in originals.items():
        if recover(store, {**visible, key: before}) is not None:
            raise ValueError(f"{variant}: replay still succeeds without {key}'s marker change")
    # Keep all widths fixed and corrupt only the basis of the query's
    # head axis. The score specification pins this axis to default 2.
    q = visible["0.q.o"]
    damaged = (Atom(2, "other"),) + q.flat[1:]
    k = len(q.left)
    bad = {**visible, "0.q.o": Row(damaged[:k], None, damaged[k:])}
    if recover(store, bad) is not None:
        raise ValueError("a changed query basis escaped replay")
    print(f"{variant} rank {rank}: {observations} ports, {len(store)} constraints, "
          f"{len(answer[0])-len(visible)} local rows recovered, basis control rejected"
          + (f", original splits rejected: {len(originals)}" if originals else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as stream:
        cases = read(stream)
    for (variant, rank), ports in sorted(cases.items()):
        check(variant, rank, ports)


if __name__ == "__main__":
    main()
