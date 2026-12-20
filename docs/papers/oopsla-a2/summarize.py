"""Reconstruct the replica experiment from process summaries. Python 3.9+."""

import csv
import sys
from collections import defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import median

ARMS = {"P": "product", "Q": "product", "C": "compact", "R": "recompute"}
ORDERS = ("PCRQ", "QRCP", "CRQP", "PQRC", "RQPC", "CPQR", "QPCR", "RCPQ")
REPLICAS = (1, 4, 16)


def summarize(path):
    groups = defaultdict(list)
    expected = set(product(REPLICAS, ORDERS, range(1, 5)))
    with path.open(newline="", encoding="utf-8") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            r, order, pos = int(row["repeats"]), row["order"], int(row["position"])
            key = (r, order, pos)
            if key not in expected:
                raise ValueError(f"{path}:{i}: repeated or unknown run {key}")
            expected.remove(key)
            tag = order[pos - 1]
            dims = (64, 32, r, 32) if tag in "PQ" else (64, 32, 32)
            sizes = ("rows", "cols", "taps", "warmups", "samples")
            if (row["tag"] != tag or row["arm"] != ARMS[tag] or row["backend"] != "cc"
                    or tuple(int(row[k]) for k in sizes) != (64, 32, 32, 8, 41)
                    or row["gate_shape"] != "x".join(map(str, dims))):
                raise ValueError(f"{path}:{i}: unexpected configuration")
            saved = int(row["saved_gate_bytes"])
            peak = int(row["peak_pool_bytes"])
            cells = 64 * 32 * 32 * (r if tag in "PQ" else 1)
            if saved != (0 if tag == "R" else 4 * cells) or peak < saved:
                raise ValueError(f"{path}:{i}: inconsistent memory counters")
            lo, mid, hi = (Decimal(row[f"sync_us_p{q}"]) for q in (10, 50, 90))
            if not (0 < lo <= mid <= hi and hi.is_finite()):
                raise ValueError(f"{path}:{i}: invalid timing quantiles")
            groups[r, tag].append((saved, peak, mid))
    if expected:
        raise ValueError(f"{path}: missing {len(expected)} runs")

    print(path.name)
    print("replicas arm gate_bytes pool_bytes  median_us  min_us  max_us")
    memory = {}
    for key in product(REPLICAS, ARMS):
        runs = groups[key]
        # A single byte count is meaningful only when all eight agree.
        counters = {(saved, peak) for saved, peak, _ in runs}
        if len(counters) != 1:
            raise ValueError(f"{path}: varying memory counters for {key}")
        saved, peak = memory[key] = counters.pop()
        medians = [v for _, _, v in runs]
        r, tag = key
        print(f"{r:8} {tag:>3} {saved:10} {peak:10} {median(medians):10.1f}"
              f" {min(medians):7.1f} {max(medians):7.1f}")
    return memory


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("usage: python3 summarize.py [CSV_DIRECTORY]")
    folder = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent
    first = summarize(folder / "rounded-cc.csv")
    checked = summarize(folder / "rounded-cc-checked.csv")
    if first != checked:
        raise SystemExit("Memory counters disagree between the two windows.")
