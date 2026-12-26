#!/usr/bin/env python3
"""gh-ocannl-1442: how well a ranking score orders what the autotuner measured at one site.

Usage: gh1442_agreement.py TSV NAME=EXPLAIN [NAME=EXPLAIN ...] [--pick NAME=OUT ...] [--band B]
                           [--fit-mma EXPLAIN] [--census TIMING_STDERR ...] [--stock-tsv TSV]
       gh1442_agreement.py --compare BEFORE AFTER [--scores] [--winner LABEL ...]

Comparison reads only the ordered explain rows through bench_output. Each needs a label,
admitted=true/false and rank_ms (n/a means unscored). It ignores all other fields and records,
including seed and pick, and assumes both listings describe the intended site. It checks winner
labels for presence in AFTER only, without consulting timings or inferring winners.

  TSV      the calibration rows the site's tuning cell appended (config autotune_calibration_file:
           backend, digest, routine, label, measured ms, ...), one per timed candidate.
  EXPLAIN  a bench_rank_site.exe stdout: its `rank-site: explain label="..." rank_ms=...` lines,
           the ranking score of each candidate model_explain lists, under one configuration; NAME
           labels it in the report (say `ceilings` and `fitted`).
  --pick   a bench_rank_site.exe stdout holding only a `rank-site: pick` line (BENCH_PICK=1), say
           under a profile: its pick is reported as below, without the ranking analysis.
  --band   relative measured difference below which a pair counts as tied, noise (default 0.10).
  --fit-mma  a bench_rank_site.exe stdout whose explain lines carry `mma_work=` and `gathers=`
           (gh-ocannl-1495): fits the ranking score's tile-MMA and device-gather rates from the
           tensorized leaves joined to the rows (see below).
  --census the stderr of a stock timing cell (repeatable). Reads only `autotune-seeding: plan`
           and `autotune-seeding: preset-digest` records. Plan records can recur during pick and
           tune. The recorded values must agree within a log and across the stock cells.
  --stock-tsv the stock timing cells' calibration rows if TSV also holds rows from profile cells.
           The exact comment line `# gh1253_cells: stock snapshot required` marks a mixed TSV.
           A marked TSV requires a separate stock snapshot; otherwise replay exits 2 with
           `stock_snapshot_missing` on stderr and no report. Archive provenance comes solely from
           this marker. Supply --stock-tsv explicitly for older mixed TSVs without the marker.
           Stock explain arms and --fit-mma read only the stock rows; explicit --pick arms read
           the main TSV so profile picks can join their own rows. Refused 14-column rows
           (`admission != "admitted"`, empty measured_ms) are ignored. A digest join needs a
           positive measurement in a current 14-column (or legacy 12-column) stock row.

The explain lines and the rows join by label: model_explain labels its sketch leaves as the tuner
does. The stock `seeded` uses the census's plan, which can be a configured preset when seeding
makes no changes. The `default` and that preset join using the tuner's preset digest, including
schedules timed under another label (`timed_as` in the report). A needed preset with a missing
timing is reported as `preset_unmatched`, and a census-selected `F_seeded[...]` incumbent missing
from the stock rows is reported as `seeded_plan_unmatched` (both exit 1). A serial `default` uses
`baseline`. With no census, `seeded` uses a single `F_seeded[...]` label if available. Repeated
readings keep the fastest.

Seed-identity boundary for explain joins and `--fit-mma` (gh-ocannl-3075): reads only
`rank-site: seed` records (`seeded_label`) via `bench_output.rank_site_lines` and `listing_seed`
(never filenames or `rank-site: pick` lines; `report_pick` keeps its own `pick` `seeded_label`
handling, and `--compare` ignores seed records). More than one `rank-site: seed` record or one
lacking a non-empty `seeded_label` is an error (exit 2, no stdout). Compares full labels (plan
digest included), expecting `none` when the stock plan is a configured `F_preset[...]` fallback
and otherwise the stock `F_seeded[...]` label (or unique `F_seeded[...]` row without a census). On
a mismatch, that arm's `seeded` row is omitted from the arm's figures and from `--fit-mma`, the
report prints `seeded_plan_mismatch` with both labels and states that the figures cover the
remaining rows, and other arms are unaffected. When the record is absent (pre-staging#3085 archives) or the stock side has no census and no
unique `F_seeded[...]` row, a listing's `seeded` row is omitted (never joined silently) and
`seeded_plan_unverified` says so. If omitting an arm's `seeded` row leaves fewer than two
remaining candidates for that arm, that arm reports its seed status and lack of comparable pairs
without failing the other arms.

Per score: the joined candidates; the DECIDED pairs (measured apart by more than the band); how
many of them the score orders as measured (a score tie orders none); and the score's argmin, with
its measured time against the fastest joined candidate. The argmin breaks score ties by listing
order, as model_default does: its incumbent comes first and wins every tie, and among sketch leaves
the first one strictly below the threshold is kept. With two or more scores, also each later
score against the first: decided pairs the first ordered right and the later one orders wrong
(regressions), and the reverse (improvements).

gh-ocannl-1278 adds, per score, the PICK SETS model_default chooses from: the candidates the
explain line marks `admitted=true` (the numerics restriction's set), without and with the
coalesced branch's leaves (labels carrying `coal-`; bench_rank_site marks one admitted when its
uncoalesced form is). For each set: its argmin under the tie rule above, the fastest member, and
the argmin's slowdown against it -- the ranking check of covering the coalesced seeds in
model_default. These argmins are the SCORE's (incumbent first on ties), not model_default's rule:
since gh-ocannl-1477 its walks are anchored at the seeded plan's own sketch (`anchor=true`), which
this script does not replay.

What model_default actually picks is read off the compile instead (gh-ocannl-1477): an EXPLAIN or
--pick output carrying a `rank-site: pick label="..."` line (BENCH_PICK=1) gets a `pick` line --
the label joined to its measured row as above, its time, the seeded plan's, and their ratio
(`pick_over_seeded`). A `seeded` pick joins only the F_seeded row whose label is the line's
`seeded_label`, the plan its own configuration seeds (content digest included), or, where that plan
seeds nothing (`none`), the default's row; and a `seeded` pick that names its plan passes as that
very plan (ratio 1 by construction) whether or not the timing cell timed it -- an approximate
profile's plan is not the timing cell's. A leaf pick needs its own row and its configuration's
seeded plan's row both timed. An explicit --pick output without a pick line fails too. A pick that does not join a measured row is reported
`pick_unmatched` and makes the exit status 1: an acceptance that cannot time the pick has not
passed -- unless the pick line carries the pick cell's own timing (gh-ocannl-1479: `pick_ms` and
`untuned_ms`, the pick and its configuration's untuned plan timed in one process), which every
pick line then reports as `pick_over_untuned` beside `pick_over_best`. Stdout only; exit 2 on unusable input.

gh-ocannl-1495, --fit-mma: per joined candidate with accepted tile-MMA work W (operations, over its
Tile_mma contexts' fill, as the compute leg divides it) and device gathers G (likewise), measured
at t seconds. The tile-MMA rate is the geometric mean of W/t over the leaves with W > 0 and G = 0
(the staged ones: their shared-memory loads and staging copies are in the rate); the device-gather
rate the geometric mean of G/(t - W/rate) over the leaves with G > 0 whose time exceeds their
tile-MMA part. The scalar work of a tensorized leaf (its staging copies) is left in t: a fit, not a
decomposition. Prints `model_mma_rate=` and `model_device_gather_rate=` lines, each leaf's
prediction W/rate + G/gather_rate beside its time, and `mma-fit: none` where a class of leaves is
missing (not an error: the agreement analysis goes on).
"""

import argparse
import math
import sys
from itertools import zip_longest
from typing import NamedTuple

import bench_output
from gh1253_gate_compare import (
    CALIBRATION_COLUMN_COUNTS,
    CALIBRATION_COLUMNS,
    preset_digest,
    seeding_plan,
)


STOCK_SNAPSHOT_REQUIRED = "# gh1253_cells: stock snapshot required"


class Timing(NamedTuple):
    label: str
    ms: float


def uses_preset(plan, digest, label):
    preset_plan = plan is not None and plan.startswith("F_preset[")
    if label == "seeded":
        return preset_plan
    return label == "default" and (preset_plan or digest is not None)


def uses_seeded_plan(plan, label):
    return label == "seeded" and plan is not None and plan.startswith("F_seeded[")


def unique_seeded_plan(times):
    seeded = [t for t in times if t.startswith("F_seeded[")]
    return seeded[0] if len(seeded) == 1 else None


class StockTiming(NamedTuple):
    plan: str | None
    digest: str | None
    times: dict[str, float]
    preset: Timing | None

    def uses_preset(self, label):
        return uses_preset(self.plan, self.digest, label)

    def uses_seeded_plan(self, label):
        return uses_seeded_plan(self.plan, label)


class SeedCheck(NamedTuple):
    status: str  # "ok", "absent", "unknown_timed", "mismatch"
    listed: str | None
    timed: str | None


def listing_seed(lines, path):
    """The listing's single `rank-site: seed` identity, or None when absent.

    Raises ValueError when more than one seed record is present or a record lacks a
    non-empty `seeded_label`.
    """
    seed = None
    for kind, fields, _ in lines:
        if kind == "seed":
            if seed is not None or not fields.get("seeded_label"):
                raise ValueError(f"{path}: expected one seed record with seeded_label")
            seed = fields["seeded_label"]
    return seed


def check_listing_seed(seed, stock, has_seeded_row):
    """Compare a listing's `rank-site: seed` identity against the timed stock plan.

    Checks only `seed` (from `listing_seed`), `stock.plan`, `stock.uses_preset("seeded")`,
    and `unique_seeded_plan(stock.times)`. Returns SeedCheck(status, listed, timed) where status is:
    - "ok": no check needed (no census plan and no seeded row), or `seed` matches the timed plan
      (`"none"` for a configured `F_preset[...]` fallback, full `F_seeded[...]` label otherwise).
    - "absent": a check applies and the listing has no `rank-site: seed` record (`seed is None`).
    - "unknown_timed": a check applies and the listing states a seed, but the stock side has no
      census plan and no unique `F_seeded[...]` row (`timed is None`).
    - "mismatch": both sides name a seed identity and they differ.
    """
    if stock.plan is None and not has_seeded_row:
        return SeedCheck("ok", seed, None)
    # A plan that changed nothing is None to seeded_plan, but the timing census
    # names the configured preset. Its readings still come from preset-digest.
    timed = stock.plan or unique_seeded_plan(stock.times)
    if seed is None:
        return SeedCheck("absent", None, timed)
    if timed is None:
        return SeedCheck("unknown_timed", seed, None)
    expected = "none" if stock.uses_preset("seeded") else timed
    if seed != expected:
        return SeedCheck("mismatch", seed, timed)
    return SeedCheck("ok", seed, timed)


def format_seed_omission(prefix, seed_check, has_seeded):
    """Report line when a listing's seeded row is omitted, or None when no notice applies."""
    if seed_check.status == "mismatch":
        return (f"{prefix}: seeded_plan_mismatch listed={seed_check.listed!r}"
                f" timed={seed_check.timed!r}"
                " (seeded row omitted; figures cover remaining rows)")
    if seed_check.status == "absent" and has_seeded:
        return (f"{prefix}: seeded_plan_unverified timed={seed_check.timed!r}"
                " (no `rank-site: seed` record; seeded row omitted;"
                " figures cover remaining rows)")
    if seed_check.status == "unknown_timed" and has_seeded:
        return (f"{prefix}: seeded_plan_unverified listed={seed_check.listed!r} timed=None"
                " (no unique timed stock seed; seeded row omitted;"
                " figures cover remaining rows)")
    return None


# The rank-site lines are read by bench_output's one reader of them (gh-ocannl-1767): fields by
# name, labels decoded as the OCaml literals they are.
def _rank_site_lines(path):
    with open(path) as f:
        return bench_output.rank_site_lines(f.read())


def _rank_site(path, kind):
    return [fields for line_kind, fields, _ in _rank_site_lines(path) if line_kind == kind]


def _picks(path):
    """The pick lines that name a pick (`rank-site: pick site=.. no report` names none)."""
    return [f for f in _rank_site(path, "pick") if "label" in f]


def pick_of(path):
    """(pick label, the seeded plan's label under the pick's configuration, or None)."""
    picks = _picks(path)
    return (picks[0]["label"], picks[0].get("seeded_label")) if picks else (None, None)


def pick_timing(path):
    """gh-ocannl-1479: the pick cell's own timing of the pick and of its configuration's untuned
    plan (one harness, one process), or None for an older pick line or one whose times are not
    admitted measurements (NaN: every timing call refused). Since gh-ocannl-1524 the times
    are medians of a re-timing session, and the third element is the session's paired ratio with
    its range as the line prints it (ratio, lo, hi, resolved), or None for an older line."""
    for f in _picks(path):
        if "pick_ms" in f and "untuned_ms" in f:
            pick_ms, untuned_ms = float(f["pick_ms"]), float(f["untuned_ms"])
            # A re-timing whose every call the admission gate refused prints `nan`: no
            # measurement, so it cannot stand in for a timed row.
            if not all(math.isfinite(t) and t > 0 for t in (pick_ms, untuned_ms)):
                return None
            # gh-ocannl-1524: the runner's own paired ratio with its range, when the line carries it.
            ratio = tuple(f.get("pick_over_untuned" + k)
                          for k in ("", "_lo", "_hi", "_resolved"))
            return pick_ms, untuned_ms, (ratio if None not in ratio else None)
    return None


def report_pick(name, path, times, stock, required):
    """Prints the pick line; False when there is a pick that does not join a measured row, or when
    a [required] output (an explicit --pick) carries no pick line at all."""
    label, seeded_label = pick_of(path)
    # gh-ocannl-1479: the pick against the fastest row timed here, beside the pick against seeded,
    # and the pick cell's own same-harness timing of the pick and the untuned plan.
    # Over whole-routine rows only (a candidate, the seeded plan, the default): an F_sketch row
    # times one segment of the routine.
    whole = [ms for lbl, ms in times.items()
             if lbl.startswith(("W_sketch[", "F_seeded[")) or lbl == "baseline"]
    if stock.preset is not None:
        whole.append(stock.preset.ms)
    best = min(whole) if whole else min(times.values())
    own = pick_timing(path)
    if own is None:
        own_text = ""
    elif own[2] is None:
        own_text = (f" own: pick_ms={own[0]:.6f} untuned_ms={own[1]:.6f}"
                    f" pick_over_untuned={own[0] / own[1]:.3f}")
    else:
        ratio, lo, hi, resolved = own[2]
        own_text = (f" own: pick_ms={own[0]:.6f} untuned_ms={own[1]:.6f}"
                    f" pick_over_untuned={ratio} [{lo}, {hi}] resolved={resolved}")

    def over_best(row):
        return (f" pick_over_best={row.ms / best:.3f}" if row is not None else "") + own_text

    if label is None:
        print(f"{name}: pick none (no `rank-site: pick` line)")
        return not required
    # Explicit pick cells can run under different configurations, so their named seeded plans
    # can use the extra rows and their own timing supplies the comparison to their untuned plan.
    lookup_stock = None if required else stock
    if seeded_label is None:
        seeded = measured_row("seeded", times, lookup_stock)
    elif seeded_label == "none":
        seeded = measured_row("default", times, lookup_stock)
    else:
        seeded = Timing(seeded_label, times[seeded_label]) if seeded_label in times else None
    if label == "seeded" and seeded_label is not None:
        # The pick IS the configuration's seeded plan: no slower by construction, timed or not (an
        # approximate profile's plan differs from the timing cell's, its digest with it).
        timed = (f" row={seeded.label!r} measured_ms={seeded.ms:.6f}" if seeded is not None
                 else " (that plan untimed here)")
        print(f"{name}: pick label='seeded' seeded_label={seeded_label!r}{timed}"
              f" pick_over_seeded=1.000 (the same plan){over_best(seeded)}")
        return True
    row = seeded if label == "seeded" else measured_row(label, times, lookup_stock)
    if row is None:
        if own is not None:
            # Not a row of the timing cell's, but timed by the pick cell beside its untuned plan.
            print(f"{name}: pick label={label!r} (untimed by the tuner){own_text}"
                  f" own_over_best={own[0] / best:.3f} (cross-harness)")
            return True
        print(f"{name}: pick_unmatched label={label!r} seeded_label={seeded_label!r}")
        return False
    if seeded is None and seeded_label is not None:
        # The pick is timed, but not the plan it is to be compared with -- unless the pick cell
        # timed both itself.
        print(f"{name}: pick label={label!r} row={row.label!r} measured_ms={row.ms:.6f}"
              f" seeded_unmatched seeded_label={seeded_label!r}{over_best(row)}")
        return own is not None
    line = f"{name}: pick label={label!r} row={row.label!r} measured_ms={row.ms:.6f}"
    if seeded is not None:
        line += (f" seeded_ms={seeded.ms:.6f}"
                 f" pick_over_seeded={row.ms / seeded.ms:.3f}")
    print(line + over_best(row))
    return True


def stock_attribution(paths):
    plans = set()
    digests = set()
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            census = f.read().split("\n")
        try:
            plan = seeding_plan(census, optional=True, allow_repeated=True)
            digest = preset_digest(census, optional=True)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
        if plan is not None:
            if not plan.startswith(("F_preset[", "F_seeded[")):
                raise ValueError(f"{path}: unrecognized stock plan {plan!r}")
            plans.add(plan)
        if digest is not None:
            digests.add(digest)
    for field, values in (("plan", plans), ("preset digest", digests)):
        if len(values) > 1:
            raise ValueError(f"stock timing censuses disagree on the {field}: {sorted(values)}")
    return next(iter(plans), None), next(iter(digests), None)


def calibration_rows(path, attribution=None, *, allow_mixed=False,
                     missing_snapshot_hint="supply the separate stock snapshot with --stock-tsv"):
    """Yield (label, ms, attributed) for each admitted timing row in a calibration TSV.

    Refuses a marked mixed TSV unless allow_mixed is set. Refused 14-column rows
    (`admission != "admitted"`, empty measured_ms) are skipped. An attributed row is a
    current 14-column (or legacy 12-column) admitted row whose digest matches attribution
    with a finite positive time.
    """
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                if line == STOCK_SNAPSHOT_REQUIRED and not allow_mixed:
                    raise ValueError(f"{path}: stock_snapshot_missing: {missing_snapshot_hint}")
                continue
            cols = line.split("\t")
            if len(cols) < 5:
                continue
            if len(cols) == CALIBRATION_COLUMNS and cols[12] != "admitted":
                continue
            try:
                ms = float(cols[4])
            except ValueError:
                continue
            if not (math.isfinite(ms) and ms > 0):
                continue
            attributed = (attribution is not None and len(cols) in CALIBRATION_COLUMN_COUNTS
                          and cols[1] == attribution)
            yield cols[3], ms, attributed


def measured(path, attribution, *, allow_mixed=False):
    times = {}
    preset = None
    for label, ms, attributed in calibration_rows(path, attribution, allow_mixed=allow_mixed):
        times[label] = min(ms, times.get(label, float("inf")))
        # A label can cover several digests. Keep the attributed reading independently
        # so a faster namesake cannot stand in for it.
        if attributed and (preset is None or ms < preset.ms):
            preset = Timing(label, ms)
    return times, preset


def scores_from_lines(lines):
    """Label -> (rank, listing position, admitted), in listing order."""
    out = {}
    for kind, f, _ in lines:
        if kind == "explain" and f.get("rank_ms", "n/a") != "n/a":
            out[f["label"]] = (float(f["rank_ms"]), len(out), f.get("admitted") != "false")
    return out


def scores(path):
    """Label -> (rank, listing position, admitted), in listing order."""
    return scores_from_lines(_rank_site_lines(path))


def _listing(path):
    rows = _rank_site(path, "explain")
    if not rows:
        raise ValueError(f"{path}: no explain rows")
    for i, row in enumerate(rows, 1):
        if ("label" not in row or row.get("admitted") not in ("true", "false")
                or not row.get("rank_ms")):
            raise ValueError(f"{path}: explain row {i} needs label, admitted and rank_ms")
    return rows


def compare_listings():
    ap = argparse.ArgumentParser(
        prog=f"{sys.argv[0]} --compare",
        description="Compare explain rows in listing order, including repeats. Equality requires "
                    "the same label, admission and scored status (rank_ms=n/a is unscored). "
                    "The ranking by score can change even when the listings compare equal.")
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--scores", action="store_true", help="also compare rank_ms exactly as printed")
    ap.add_argument("--winner", action="append", default=[], metavar="LABEL",
                    help="require LABEL anywhere in the second listing (repeatable)")
    args = ap.parse_args(sys.argv[2:])
    try:
        before, after = _listing(args.before), _listing(args.after)
    except (OSError, ValueError) as e:
        ap.error(str(e))

    def key(row):
        rank = row["rank_ms"]
        return row["label"], row["admitted"], rank if args.scores else rank != "n/a"

    def describe(row):
        if row is None:
            return "ended"
        return f"label={row['label']!r} admitted={row['admitted']} rank_ms={row['rank_ms']}"

    for i, (a, b) in enumerate(zip_longest(before, after), 1):
        if a is None or b is None or key(a) != key(b):
            print(f"different at position {i}: before {describe(a)}, after {describe(b)}")
            ok = False
            break
    else:
        print(f"equal ({len(before)} candidates)")
        ok = True
    labels = {row["label"] for row in after}
    for label in args.winner:
        if label not in labels:
            print(f"missing winner in second listing: {label!r}")
            ok = False
    return 0 if ok else 1


def fit_mma(path, times, stock, *, lines=None):
    """gh-ocannl-1495: prints the fitted tile-MMA and device-gather rates; False when nothing fits."""
    if lines is None:
        lines = _rank_site_lines(path)
    seed = listing_seed(lines, path)
    candidates = []
    for kind, f, _ in lines:
        if kind != "explain":
            continue
        work, gathers = f.get("mma_work", "n/a"), f.get("gathers", "n/a")
        if "n/a" in (work, gathers):
            continue
        work, gathers = float(work), float(gathers)
        if work > 0:
            candidates.append((f["label"], work, gathers))
    has_seeded = any(label == "seeded" for label, _, _ in candidates)
    seed_check = check_listing_seed(seed, stock, has_seeded)
    allow_seeded = seed_check.status == "ok"
    note = format_seed_omission("mma-fit", seed_check, has_seeded)
    if note is not None:
        print(note)
    leaves = []
    for label, work, gathers in candidates:
        row = measured_row(label, times, stock, allow_seeded=allow_seeded)
        if row is not None:
            leaves.append((label, row.ms / 1e3, work, gathers))
    staged = [(l, t, w) for l, t, w, g in leaves if g == 0]
    if not staged:
        print("mma-fit: none (no timed tensorized leaf without device gathers)")
        return False
    rate = math.exp(sum(math.log(w / t) for _, t, w in staged) / len(staged))
    print(f"model_mma_rate={rate:.6e}  # from {len(staged)} leaves without device gathers")
    excess = [(l, g / (t - w / rate)) for l, t, w, g in leaves if g > 0 and t > w / rate]
    gather_rate = (math.exp(sum(math.log(r) for _, r in excess) / len(excess))
                   if excess else None)
    if gather_rate is None:
        print("mma-fit: no device-gather rate (no timed leaf with device gathers above its"
              " tile-MMA part)")
    else:
        print(f"model_device_gather_rate={gather_rate:.6e}  # from {len(excess)} leaves with"
              " device gathers")
    for label, t, w, g in sorted(leaves, key=lambda x: x[1]):
        pred = w / rate + (g / gather_rate if gather_rate else 0.0)
        print(f"  mma-fit: {label!r} measured_ms={t * 1e3:.6f} predicted_ms={pred * 1e3:.6f}"
              f" ratio={pred / t:.3f} mma_work={w:.6e} gathers={g:.6e}")
    return True


def measured_row(label, times, stock, *, allow_seeded=True):
    if label == "seeded" and not allow_seeded:
        return None
    if stock is not None and stock.uses_preset(label):
        return stock.preset
    if label == "default":
        label = "baseline"
    elif label == "seeded":
        if stock is not None and stock.plan is not None:
            label, times = stock.plan, stock.times
        else:
            label = unique_seeded_plan(times)
            if label is None:
                return None
    return Timing(label, times[label]) if label in times else None


def decided_pairs(joined, band):
    labels = sorted(joined)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ta, tb = joined[a][0], joined[b][0]
            if max(ta, tb) > (1.0 + band) * min(ta, tb):
                yield (a, b) if ta < tb else (b, a)  # (faster, slower)


def main():
    if sys.argv[1:2] == ["--compare"]:
        return compare_listings()
    ap = argparse.ArgumentParser(epilog="To compare candidate listings, see --compare --help.")
    ap.add_argument("tsv")
    ap.add_argument("explain", nargs="+")
    ap.add_argument("--pick", action="append", default=[])
    ap.add_argument("--band", type=float, default=0.10)
    ap.add_argument("--fit-mma", dest="fit_mma")
    ap.add_argument("--census", action="append", default=[], metavar="TIMING_STDERR",
                    help="stock timing cell's stderr for preset attribution (repeatable)")
    ap.add_argument("--stock-tsv", help="calibration rows from the stock timing cells")
    args = ap.parse_args()
    try:
        plan, digest = stock_attribution(args.census)
        if args.stock_tsv and args.stock_tsv != args.tsv:
            times, _ = measured(args.tsv, None, allow_mixed=True)
            stock_times, preset = measured(args.stock_tsv, digest)
        else:
            times, preset = measured(args.tsv, digest)
            stock_times = times
        stock = StockTiming(plan, digest, stock_times, preset)
        if not times:
            raise ValueError(f"no calibration rows in {args.tsv}")
        if not stock_times:
            raise ValueError(f"no calibration rows in {args.stock_tsv}")
        pick_specs = []
        for spec in args.pick:
            if "=" not in spec:
                raise ValueError(f"expected NAME=OUT after --pick, got {spec}")
            pick_specs.append(spec.split("=", 1))
        fit_mma_lines = None
        if args.fit_mma is not None:
            fit_mma_lines = _rank_site_lines(args.fit_mma)
            listing_seed(fit_mma_lines, args.fit_mma)
        explain_arms = []
        for spec in args.explain:
            if "=" not in spec:
                raise ValueError(f"expected NAME=EXPLAIN, got {spec}")
            name, path = spec.split("=", 1)
            lines = _rank_site_lines(path)
            seed = listing_seed(lines, path)
            arm_scores = scores_from_lines(lines)
            has_seeded = "seeded" in arm_scores
            seed_check = check_listing_seed(seed, stock, has_seeded)
            allow_seeded = seed_check.status == "ok"
            joined = {}
            order = {}
            admitted = set()
            unmatched = []
            for label, (rank, pos, adm) in arm_scores.items():
                if label == "seeded" and not allow_seeded:
                    continue
                row = measured_row(label, stock.times, stock, allow_seeded=allow_seeded)
                if row is not None:
                    joined[label] = (row.ms, rank)
                    order[label] = pos
                    if adm:
                        admitted.add(label)
                elif stock.uses_preset(label):
                    unmatched.append(
                        f"{name}: preset_unmatched label={label!r}"
                        f" digest={stock.digest or 'unavailable'}")
                elif stock.uses_seeded_plan(label):
                    unmatched.append(
                        f"{name}: seeded_plan_unmatched label={label!r} plan={stock.plan!r}")
            omitted_seeded = has_seeded and not allow_seeded
            if len(joined) < 2 and not omitted_seeded:
                raise ValueError(f"{name}: fewer than two candidates join the rows")
            explain_arms.append(
                (name, path, seed_check, has_seeded, joined, order, admitted, unmatched))
    except (OSError, ValueError) as e:
        print(f"gh1442_agreement: {e}", file=sys.stderr)
        return 2
    if args.fit_mma is not None:
        # A site with no timed tensorized leaf (a backend with no fp8 arm) has nothing to fit: the
        # `mma-fit: none` line says so, and the agreement analysis goes on.
        fit_mma(args.fit_mma, stock.times, stock, lines=fit_mma_lines)
    results = []
    report_ok = True
    for name, path in pick_specs:
        report_ok = report_pick(name, path, times, stock, required=True) and report_ok
    for name, path, seed_check, has_seeded, joined, order, admitted, unmatched in explain_arms:
        note = format_seed_omission(name, seed_check, has_seeded)
        if note is not None:
            print(note)
        for line in unmatched:
            print(line)
            report_ok = False
        if len(joined) < 2:
            print(f"{name}: joined={len(joined)} (fewer than two remaining candidates;"
                  " no pairs to compare)")
            report_ok = report_pick(name, path, stock.times, stock, required=False) and report_ok
            # Keep this arm in results so the first requested arm remains the comparison baseline.
            results.append((name, set(), set()))
            continue
        pairs = list(decided_pairs(joined, args.band))
        right = {p for p in pairs if joined[p[0]][1] < joined[p[1]][1]}
        best = min(joined, key=lambda l: joined[l][0])
        pick = min(joined, key=lambda l: (joined[l][1], order[l]))
        print(f"{name}: joined={len(joined)} decided_pairs={len(pairs)} ordered_right={len(right)}"
              f" ({100.0 * len(right) / max(1, len(pairs)):.1f}%) argmin={pick!r}"
              f" measured_ms={joined[pick][0]:.6f} fastest={best!r}"
              f" fastest_ms={joined[best][0]:.6f}"
              f" argmin_slowdown={joined[pick][0] / joined[best][0]:.3f}")
        for label in sorted(joined, key=lambda l: joined[l][0]):
            t, r = joined[label]
            timed_as = f" timed_as={stock.preset.label!r}" if stock.uses_preset(label) else ""
            print(f"  {name}: {label!r} measured_ms={t:.6f} rank_ms={r:.6f}"
                  f" admitted={str(label in admitted).lower()}{timed_as}")
        for set_name, members in (
            ("admitted", [l for l in admitted if "coal-" not in l]),
            ("admitted+coalesced", list(admitted)),
        ):
            if not members:
                print(f"{name}: pick_set={set_name} empty")
                continue
            set_pick = min(members, key=lambda l: (joined[l][1], order[l]))
            set_best = min(members, key=lambda l: joined[l][0])
            print(f"{name}: pick_set={set_name} members={len(members)} argmin={set_pick!r}"
                  f" measured_ms={joined[set_pick][0]:.6f} rank_ms={joined[set_pick][1]:.6f}"
                  f" fastest={set_best!r} fastest_ms={joined[set_best][0]:.6f}"
                  f" rank_ms_of_fastest={joined[set_best][1]:.6f}"
                  f" argmin_slowdown={joined[set_pick][0] / joined[set_best][0]:.3f}")
        report_ok = report_pick(name, path, stock.times, stock, required=False) and report_ok
        results.append((name, set(pairs), right))
    if len(results) > 1:
        first, first_pairs, first_right = results[0]
        for name, pairs, right in results[1:]:
            common = first_pairs & pairs
            regressions = sorted(p for p in common if p in first_right and p not in right)
            improvements = sorted(p for p in common if p not in first_right and p in right)
            print(f"{name} against {first}: common_decided={len(common)}"
                  f" regressions={len(regressions)} improvements={len(improvements)}")
            for faster, slower in regressions:
                print(f"  regression: {faster!r} measured faster than {slower!r}")
    return 0 if report_ok else 1


if __name__ == "__main__":
    sys.exit(main())
