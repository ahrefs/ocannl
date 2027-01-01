"""The shared cell runner of the benchmark drivers: hermetic, supervised, position-balanced, paired
(gh-ocannl-1565).

A CELL is one whole bench process: one arm's executable and command line, run once. This module is
the machinery every driver that measures cells needs and none should re-implement --
`bin_cells.py` (the `bin/` benches and `bench_gpt` with named arms) and `ab.py` (two revisions,
interleaved) are its two front ends:

- The environment (`hermetic_env`). The library's settings (OCANNL_*), the runners' modes (BENCH_*)
  and the OpenMP runtime's controls are removed; device and loader runtime controls pass through
  and are recorded with their values, the toolchain variables too, every other variable by name.
  A driver hands a cell BENCH_*/OMP_* values only as a stated part of its treatment
  (`assignment_problem` says which names may be stated).
- The resolved configuration (`config_records.parse_config_records`, gh-ocannl-1566;
  `treatment_problems`, `consistency_check`, `consistency_problems`, `consistency_notes`). Every
  cell runs with `pins(backend)` -- the backend, `--ocannl_no_config_file=true` and
  `--ocannl_log_config_json=true` -- and the records in its stderr are read back: a setting from
  the environment or a config file (a profile picked there included), a commandline source naming
  no argument of the cell, or a backend other than the pinned one, fails the cell. Within an arm,
  comparing resolved configuration across clean cells splits by key class (gh-ocannl-2408, read
  from `Utils.config_key_classification` via `test/operations/digest_completeness.expected`): any
  key resolved to two different values fails the run whatever its class; a key read in only some
  cells of the arm (every reading cell agreeing on one value) is informational (`consistency_notes`)
  when classified `execution-neutral` (`Utils.Execution_neutral`, e.g. `ocannl_autotune_log`), and
  remains a refusal naming its class and fix for every result-changing class and any unclassified
  key (fail-closed).
- Supervision (`run_in_group`). Each process is a group under `cell_group` with a cap, killed as a
  group on expiry; a group not proven gone stops the run.
- The visiting order (`design_orders`): `bin/bench_design.ml`'s spread mirrored rotation, line for
  line.
- The cell loop (`run_cells`), which takes the driver's READER of a cell's output -- what turns its
  streams into timed results (`bench_output.py` holds every format an OCANNL bench prints).
- The paired statistics (`paired`, `paired_cells`, `sign_test_p`), and the modes an arm's cells
  fall into (`MODE_RULE`: `mode_split`, `mode_reading`, `paired_by_mode`, gh-ocannl-2308).
- One cell from a shell driver (`run_one`, the `cell` command below): the same environment, pins,
  supervision and configuration check for a driver whose cells are not a design of arms -- a
  calibration pipeline whose fits feed later cells, a search followed by replays of its cache, a
  bench that interleaves its own variants (gh-ocannl-1607):

      python3 benchmarks/cells.py cell --backend B --dir DIR [--stdout F] [--stderr F] \
          [--timeout S] [--expect KEY=VALUE]... -- [NAME=VALUE]... EXE [ARGS...]

  runs EXE with `pins(B)` ahead of ARGS, from DIR (created; refused unless absent or empty), its
  environment `hermetic_env`'s plus the leading NAME=VALUE words (`split_assignments`: a runner mode
  or an OpenMP control, never an OCANNL_* setting). Its streams go to F (default DIR/stdout and
  DIR/stderr) and its record -- argv, stated environment, exit, wall, resolved configuration,
  problems -- to DIR/cell.json. Each `--expect` is a setting the cell must have resolved to that
  value from the command line (`config_records.expect_problems`). Exit: 0 clean; the cell's own
  status when it failed (128+N for signal N); 3 when it refused its measurement; 124 when it
  outlived its cap; 1 when its configuration is not its command line's, whatever else held
  (a refusal or a cap included: a capped cell is a lower bound only under its treatment); 125 when
  its group was not proven gone (stop: the box is not clean); 2 for a usage error.

Where a run is, read-only (gh-ocannl-2378): `python3 benchmarks/cells.py progress RUN_DIR` finds the
cell directories at or under RUN_DIR (`cell_dirs`: any directory holding a `stderr`), takes the
newest unfinished one -- no completion record (`cell_finished`: no `cell.json`, and for a
`run_cells` run no complete `cells.jsonl` line yet), its stderr written last -- and prints its
path, its stderr's age and its last progress line (`bench_output.progress_lines`, which names the
prefixes that count). Exit 0 with an unfinished cell; 1 when every cell has its record (the newest
is shown instead) or there is no cell; 2 for a usage error. Boundary: unfinished is not proven
alive -- a cell interrupted or killed with its driver keeps no record either, and the stderr's age
is what tells the two apart; a cell whose stderr went elsewhere (`cell --stderr F`) is not found;
the command writes nothing.

Exit statuses a front end shares: 0 when every cell is clean; `REFUSED_EXIT` (3) when the only
faults are cells that themselves exited `REFUSED_EXIT` -- a bench saying the machine refused its
measurement (host contention, gh-ocannl-855), a fact about the box rather than a failed run;
`SURVIVOR_EXIT` (125) when a cell's group was not proven gone, which stops the run and should stop
a driver running several; 1 for any other fault; 2 for a usage error.

Boundary: hermeticity here is about CONFIGURATION -- what the library reads. The machine (clocks,
co-tenants, thermal and device state) is the operator's, through an exclusive measurement window.
"""

import argparse
import functools
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import MappingProxyType

import cell_group
import config_records
from display_safe import display_value, log_line

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C_BACKENDS = ("cc", "multidev_cc")  # they compile kernels with the box's C compiler
BACKENDS = (*C_BACKENDS, "cuda", "hip", "metal")
# The environment families a cell must not inherit: the library's settings, the benchmark runners'
# modes, and the OpenMP runtime's controls (team size and placement shape the cc backend's Grid
# kernels).
CLEARED_PREFIXES = ("OCANNL_", "BENCH_", "OMP_", "GOMP_", "KMP_")
# The environment families that steer a device or loader runtime without being OCANNL configuration
# (`CUDA_LAUNCH_BLOCKING`, `HSA_OVERRIDE_GFX_VERSION`, `MTL_DEBUG_LAYER`, a preloaded library, ...).
# Clearing them could leave a box unable to run at all (some AMD boxes need their HSA override), so
# they pass through, and every one present is RECORDED with its value as part of the treatment.
# Every other variable that passes is recorded by name.
RUNTIME_PREFIXES = ("CUDA_", "NVIDIA_", "CUBLAS", "HIP_", "ROCR_", "HSA_", "AMD_", "GPU_", "MTL_",
                    "METAL_", "OBJC_", "DYLD_", "LD_", "MALLOC", "OCAMLRUNPARAM")
# What a build must not inherit: Dune's own environment and the compiler's flag override.
BUILD_CLEARED_PREFIXES = ("DUNE_", "OCAMLPARAM")
CELL_TIMEOUT_S = 1800
BUILD_TIMEOUT_S = 3600
REFUSED_EXIT = 3
LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
ASSIGNMENT_RE = re.compile(r"([A-Z_][A-Z0-9_]*)=(.*)", re.S)
_cancellation = cell_group.CancellationDeferral("cells")


def install_cancellation(driver):
    """Turn SIGINT/SIGTERM/SIGHUP into a cancellation the cell loop honours between steps
    (`cell_group.CancellationDeferral`), named for `driver` in its message."""
    _cancellation.label = driver
    _cancellation.install()
    cell_group.cancel_on_launcher_exit()


# ---------------------------------------------------------------------------------------------
# The visiting order: bin/bench_design.ml's spread mirrored rotation, line for line.


def design_offset(arms, pairs, p):
    """The rotation offset of mirrored pair `p` of `pairs` (`Bench_design.offset`)."""
    if arms % 2 == 0:
        return 2 * (p * (arms // 2) // pairs)
    return p * arms // pairs


def design_orders(arms, batches):
    """The arm indices each batch visits, in order (`Bench_design.orders`)."""
    if arms < 1:
        raise ValueError(f"{arms} arms; at least one is needed")
    if batches < 2 or batches % 2:
        raise ValueError(
            f"{batches} rounds; the count must be even and positive -- every round is mirrored "
            "by its partner")
    orders = []
    for b in range(batches):
        s = design_offset(arms, batches // 2, b // 2)
        idx = [(i + s) % arms for i in range(arms)]
        if b % 2:
            idx.reverse()
        orders.append(idx)
    return orders


def exact_batches(arms):
    """The least round count at which every arm's position histogram is equal."""
    return arms if arms % 2 == 0 else 2 * arms


def design_balance(arms, orders):
    """(pairs exchanged, histograms equal, (fewest, most) edge visits), as `Bench_design.balance`."""
    hist = [[0] * arms for _ in range(arms)]
    before = [[0] * arms for _ in range(arms)]
    for order in orders:
        for pos, a in enumerate(order):
            hist[a][pos] += 1
            for later in order[pos + 1:]:
                before[a][later] += 1
    exchanged = all(before[a][b] == before[b][a] for a in range(arms) for b in range(arms))
    equal = all(h == hist[0] for h in hist)
    edges = [h[0] if arms == 1 else h[0] + h[-1] for h in hist]
    return exchanged, equal, (min(edges), max(edges))


def budget_orders(arms, batches):
    """The visiting order of a run that may stop after any pair of batches: `design_orders` of the
    least exactly balanced count, repeated. `design_orders(arms, batches)` spreads its rotation over
    all the batches, so a run stopped early would have visited only the first offsets."""
    design_orders(arms, batches)  # refuses a bad count
    block = design_orders(arms, min(batches, exact_batches(arms)))
    return [list(block[b % len(block)]) for b in range(batches)]


def design_line(arms, orders):
    """The report's one line on the design: its balance, as computed over the rounds in `orders`,
    not as claimed."""
    exchanged, equal, (lo, hi) = design_balance(arms, orders)
    exact = exact_batches(arms)
    # Pooled runs that each stopped inside a block can add up to a multiple without being exact.
    note = "" if not equal and len(orders) % exact == 0 else f" (exact at multiples of {exact} rounds)"
    return (f"- design: spread mirrored rotation, {arms} arm(s) x {len(orders)} rounds; every pair "
            f"exchanged: {str(exchanged).lower()}; position histograms equal: {str(equal).lower()}"
            f"{note}; edge visits per arm {lo}-{hi}")


# ---------------------------------------------------------------------------------------------
# The environment and the configuration records.


def hermetic_env(environ):
    """`environ` without the cleared families, and the sorted names it cleared."""
    cleared = sorted(k for k in environ if k.startswith(CLEARED_PREFIXES))
    return {k: v for k, v in environ.items() if k not in cleared}, cleared


def assignment_problem(name):
    """Why `name` may not be STATED as a cell's environment, or None when it may.

    A driver states a variable of a cleared family other than OCANNL_* -- a runner mode
    (`BENCH_TUNE`, `BENCH_MATERIALIZE`), an OpenMP control -- as part of a cell's treatment; it is then
    recorded with the treatment. The library's settings are not stated this way: on the command line
    they outrank every other source and the configuration records read them back as
    `commandline`, where an environment value is exactly what the treatment check refuses."""
    if name.startswith("OCANNL_"):
        return (f"{name}: a library setting is stated on the command line, where the "
                "configuration records read it back, never in the cell's environment")
    if not name.startswith(CLEARED_PREFIXES):
        return (f"{name}: only the cleared families ({', '.join(CLEARED_PREFIXES[1:])}) are stated; "
                "every other variable is the box's and passes through as it is")
    return None


def split_assignments(words):
    """`words` as `env`(1) reads them: the leading NAME=VALUE words, then the rest. A NAME that may
    not be stated (`assignment_problem`) raises ValueError."""
    env, rest = {}, list(words)
    while rest:
        m = ASSIGNMENT_RE.fullmatch(rest[0])
        if not m:
            break
        problem = assignment_problem(m.group(1))
        if problem is not None:
            raise ValueError(problem)
        env[m.group(1)] = m.group(2)
        rest.pop(0)
    return env, rest


def treatment_problems(config, backend, argv):
    """Why a cell's resolved configuration (`config_records.parse_config_records`) is not the
    treatment its command line `argv` states."""
    if not config:
        return ["no configuration records: the bench resolved no setting the driver could read"]
    problems = []
    b = config.get("backend")
    if b is None or b["value"] != backend or b["source"] != "commandline":
        problems.append(f"the backend resolved to {b and b['value']!r} from "
                        f"{b and b['source']}, not to the pinned {backend!r}")
    nc = config.get("no_config_file")
    if nc is None or nc["value"] != "true" or nc["source"] != "commandline":
        problems.append("the config file was not disabled")
    for key, entry in sorted(config.items()):
        # The layer is where the value entered: a profile value's is the level that picked it.
        if entry["layer"] in ("environment", "config_file"):
            via = " through a profile picked there" if entry["source"] == "profile" else ""
            problems.append(f"ocannl_{key} came from the {entry['layer']}{via}")
        elif entry["layer"] == "commandline" and entry["origin"] not in argv:
            problems.append(f"ocannl_{key} came from a commandline argument the cell was not given: "
                            f"{entry['origin']!r}")
    return problems


# `Utils.config_key_classification` as printed and pinned by `test/operations/digest_completeness`
# (gh-ocannl-2408). Reading that checked-in golden avoids restating the classification in Python and
# needs no OCaml build.
#
# Reader boundary (fail-closed allowlist): reads only the classification groups in
# `digest_completeness.expected` before its closing Verdict line (`_CLASS_END_PREFIX`). Recognised
# group headers are the closed set of `digest_completeness.ml`'s `class_name` spellings; recognised
# members are two-space-indented `<key>` or `<key> [read at codegen]` lines. Does NOT read the
# preamble prose, the closing Verdict claims or the synthetic-controls tail, and refuses any
# unrecognised `<class> -- <reason>` header, stray indented line, empty group, duplicate key or
# incomplete classification with `ValueError` rather than silently misclassifying a key as neutral.
CONFIG_CLASSIFICATION_PATH = ROOT / "test" / "operations" / "digest_completeness.expected"
EXECUTION_NEUTRAL_CLASS = "execution-neutral"
_CLASS_HEADER_RE = re.compile(
    r"^(aggregate|code-borne \(digest\)|keyed: [a-z0-9_]+|search-shaping"
    r"|placement-shaping|untimed-model|execution-neutral) -- .+$"
)
_CLASS_KEY_RE = re.compile(r"^  ([a-z0-9_]+)(?: \[read at codegen\])?$")
_CLASS_END_PREFIX = "every scanned root meets its source-count floor:"


@functools.lru_cache(maxsize=None)
def _load_config_key_classes(path):
    classes = {}
    current = None
    group_count = 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith(_CLASS_END_PREFIX):
            break
        if not line:
            if current is not None and group_count == 0:
                raise ValueError(f"{path}:{lineno}: empty classification group for {current!r}")
            current = None
            group_count = 0
            continue
        if current is not None:
            m = _CLASS_KEY_RE.fullmatch(line)
            if not m:
                raise ValueError(f"{path}:{lineno}: unexpected line under {current!r}: {line!r}")
            key = m.group(1)
            if key in classes:
                raise ValueError(f"{path}:{lineno}: duplicate classified config key {key!r}")
            classes[key] = current
            group_count += 1
            continue
        m = _CLASS_HEADER_RE.fullmatch(line)
        if m:
            current = m.group(1)
            group_count = 0
        elif " -- " in line:
            raise ValueError(f"{path}:{lineno}: unrecognised config key class header: {line!r}")
        elif line.startswith("  "):
            raise ValueError(
                f"{path}:{lineno}: unexpected indented line outside a class group: {line!r}")
    if current is not None and group_count == 0:
        raise ValueError(f"{path}: empty classification group for {current!r}")
    if (not classes or EXECUTION_NEUTRAL_CLASS not in classes.values()
            or all(c == EXECUTION_NEUTRAL_CLASS for c in classes.values())):
        raise ValueError(f"{path}: incomplete config key classification")
    return MappingProxyType(classes)


def config_key_classes(path=CONFIG_CLASSIFICATION_PATH):
    """`{key: class_name}` from `Utils.config_key_classification` (via `digest_completeness.expected`)."""
    return _load_config_key_classes(Path(path))


def consistency_check(records, *, key_classes=None):
    """`(problems, notes)` for configuration consistency across the clean cells of each arm
    (gh-ocannl-2408).

    - A key resolved to two or more distinct values within one arm is always a refusal (`problems`),
      whatever its class.
    - A key read in only some cells of an arm (every reading cell agreeing on one value) is judged
      by `Utils.config_key_classification` (`config_key_classes()`, or `key_classes` when given):
      - `execution-neutral` keys change nothing a kernel computes or how a schedule is chosen, so
        they are listed in `notes` (informational, not a refusal).
      - Every other class and any unclassified key (fail-closed) stays a refusal in `problems`,
        naming the key's class and the fix.
    """
    problems, notes = [], []
    arms = {}
    for rec in records:
        if rec["config"] is not None:
            arms.setdefault(rec["arm"], []).append(rec)
    classes = key_classes
    for arm, recs in arms.items():
        for key in sorted({k for r in recs for k in r["config"]}):
            values = {}
            for r in recs:
                entry = r["config"].get(key)
                values.setdefault(None if entry is None else entry["value"], []).append(r["cell"])
            if len(values) <= 1:
                continue
            detail = "; ".join(
                ("not read" if v is None else repr(v)) + " in cell(s) "
                + ", ".join(map(str, cells_)) for v, cells_ in values.items())
            resolved = [v for v in values if v is not None]
            if len(resolved) > 1:
                problems.append(f"arm {arm}: ocannl_{key} resolved differently -- {detail}")
                continue
            if classes is None:
                classes = config_key_classes()
            cls = classes.get(key)
            if cls == EXECUTION_NEUTRAL_CLASS:
                notes.append(f"arm {arm}: ocannl_{key} ({cls}) read in some cells only -- {detail}")
            elif cls is not None:
                problems.append(
                    f"arm {arm}: ocannl_{key} ({cls}) read in some cells only -- {detail} "
                    "(check why the arm's cells took different paths, or reclassify as "
                    "Execution_neutral in Utils.config_key_classification if it changes no result)")
            else:
                problems.append(
                    f"arm {arm}: ocannl_{key} (unclassified) read in some cells only -- {detail} "
                    "(check why the arm's cells took different paths, or classify in "
                    "Utils.config_key_classification and refresh "
                    "test/operations/digest_completeness.expected)")
    return problems, notes


def consistency_problems(records, *, key_classes=None):
    """Refusal lines of `consistency_check`: settings resolved to two values within an arm, or
    non-`execution-neutral` (or unclassified) settings read in only some cells of an arm."""
    return consistency_check(records, key_classes=key_classes)[0]


def consistency_notes(records, *, key_classes=None):
    """Informational lines of `consistency_check`: `execution-neutral` settings read in only some
    cells of an arm (every reading cell agreeing on one value)."""
    return consistency_check(records, key_classes=key_classes)[1]


def pins(backend):
    """The three arguments every cell starts with, ahead of the bench's own."""
    return [f"--ocannl_backend={backend}", "--ocannl_no_config_file=true",
            "--ocannl_log_config_json=true"]


# ---------------------------------------------------------------------------------------------
# Statistics.


def sign_test_p(faster, n):
    """The exact two-sided sign-test p of `faster` successes in `n` untied pairs."""
    if n == 0:
        return 1.0
    k = min(faster, n - faster)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(base, mine):
    """The paired comparison of one arm against the reference over the rounds both measured, from
    {round: seconds} maps: {"pairs", "median", "lo", "hi", "faster", "untied", "p"} (None for the
    ratio statistics when no round pairs)."""
    ratios = [mine[r] / base[r] for r in sorted(set(base) & set(mine))]
    untied = [x for x in ratios if x != 1.0]
    faster = sum(1 for x in untied if x < 1.0)
    return {"pairs": len(ratios), "median": statistics.median(ratios) if ratios else None,
            "lo": min(ratios) if ratios else None, "hi": max(ratios) if ratios else None,
            "faster": faster, "untied": len(untied), "p": sign_test_p(faster, len(untied))}


def paired_cells(stats):
    """`paired`'s statistics as the report's table cells (pairs, median ratio, range, faster in, p)."""
    have = stats["median"] is not None
    return (str(stats["pairs"]), f"{stats['median']:.3f}" if have else "-",
            f"{stats['lo']:.3f}-{stats['hi']:.3f}" if have else "-",
            f"{stats['faster']} of {stats['untied']}", f"{stats['p']:.3g}")


PAIRED_HEADER = ("pairs", "median ratio", "range", "faster in", "sign-test p")


# Modes (gh-ocannl-2308). A device or process state can put an arm's cells into two modes (on
# gfx1151 every arm's processes fell ~1.3 ms apart, widening an identical control to [0.913, 1.090]
# around a clean 5-6% effect within each mode, lukstafi/ocannl-staging#2103). The pooled ratios
# above then mix modes; these functions find the modes and pair the rounds within them.
MODE_SEPARATION = 2
MODE_MIN_CELLS = 2
MODE_RULE = (
    "Mode rule: an arm's times, sorted, split at their widest gap between neighbours into a fast "
    "and a slow group. The arm SPLITS when that gap is wider than the two groups' ranges together; "
    f"it is BIMODAL when, besides, each group holds at least {MODE_MIN_CELLS} cells, the gap is "
    f"more than {MODE_SEPARATION}x the two ranges together, and the step between the groups "
    "(fastest slow cell / slowest fast cell, minus 1) exceeds the paired difference it could "
    "mask: |median ratio - 1| of the arm against the reference (for the reference, the smallest "
    "such difference among the arms paired with it; none when no arm is). "
    "Ordinary spread does not fire it: noise fills the gaps it opens, so its widest gap is a small "
    "part of the range, and one stray cell is an outlier, not a mode. Once a variant has a bimodal "
    "arm, every arm that splits is read in its two modes, a single cell then counting as one (the "
    "run has shown that the mode recurs).")


def mode_split(times):
    """The widest-gap split of one arm's times (any iterable of seconds): {"fast", "slow" (sorted
    lists), "gap", "widths" (the two groups' ranges summed), "step" (slow[0] / fast[-1]),
    "splits"}, or None for fewer than three times. Ties go to the lowest gap."""
    xs = sorted(times)
    if len(xs) < 3:
        return None
    gap, cut = max((xs[k + 1] - xs[k], -k) for k in range(len(xs) - 1))
    fast, slow = xs[:1 - cut], xs[1 - cut:]
    widths = (fast[-1] - fast[0]) + (slow[-1] - slow[0])
    return {"fast": fast, "slow": slow, "gap": gap, "widths": widths, "step": slow[0] / fast[-1],
            "splits": gap > widths}


def mode_reading(by_arm, ref):
    """The modes of one variant. `by_arm` maps each arm, the reference `ref` among them, to its
    {round: seconds}. Returns {arm: {"split", "bimodal", "labels"}}: `mode_split`'s result, whether
    MODE_RULE calls the arm bimodal, and -- once any arm is -- {round: "fast" | "slow"} for every arm
    that splits (None otherwise)."""
    def effect(arm):
        """|median ratio - 1| against the reference, or None when the arm pairs with nothing."""
        if arm != ref:
            m = paired(by_arm[ref], by_arm[arm])["median"]
            return None if m is None else abs(m - 1)
        others = [e for e in map(effect, (a for a in by_arm if a != ref)) if e is not None]
        return min(others) if others else None
    out = {}
    for arm, times in by_arm.items():
        s = mode_split(times.values())
        bimodal = (s is not None and s["splits"] and len(s["fast"]) >= MODE_MIN_CELLS
                   and len(s["slow"]) >= MODE_MIN_CELLS and s["gap"] > MODE_SEPARATION * s["widths"]
                   and s["step"] - 1 > (effect(arm) or 0.0))
        out[arm] = {"split": s, "bimodal": bimodal, "labels": None}
    if any(m["bimodal"] for m in out.values()):
        for arm, m in out.items():
            s = m["split"]
            if s is not None and s["splits"]:
                m["labels"] = {r: "fast" if t <= s["fast"][-1] else "slow"
                               for r, t in by_arm[arm].items()}
    return out


# The within-mode columns. No sign-test p: the pairs are chosen by their own times (a mode is a
# range of the arm's values), so the exact binomial p of an unselected pairing does not hold --
# with one side read in modes, an A/A run's fast/- rows would read "significant".
MODE_PAIRED_HEADER = ("pairs", "median ratio", "range", "faster in")


def paired_by_mode(base, mine, base_labels, mine_labels):
    """`paired` within modes (descriptive: see MODE_PAIRED_HEADER): [(modes, stats)], `modes` written "ARM/REFERENCE" ("-" for a side read
    in one mode). With both sides in modes: fast/fast, slow/slow, and the rounds whose two cells
    fell in different modes ("mixed"); with one side only, that side's two modes. [] when neither
    side is in modes."""
    def subset(rounds):
        rounds = set(rounds)
        return ({r: t for r, t in base.items() if r in rounds},
                {r: t for r, t in mine.items() if r in rounds})
    common = sorted(set(base) & set(mine))
    if base_labels is None and mine_labels is None:
        return []
    if base_labels is None:
        groups = [(f"{m}/-", [r for r in common if mine_labels[r] == m]) for m in ("fast", "slow")]
    elif mine_labels is None:
        groups = [(f"-/{m}", [r for r in common if base_labels[r] == m]) for m in ("fast", "slow")]
    else:
        groups = [(f"{m}/{m}", [r for r in common if mine_labels[r] == base_labels[r] == m])
                  for m in ("fast", "slow")]
        groups.append(("mixed", [r for r in common if mine_labels[r] != base_labels[r]]))
    return [(modes, paired(*subset(rounds))) for modes, rounds in groups]


# ---------------------------------------------------------------------------------------------
# Supervised processes, identities.


def run_in_group(argv, cwd, env, timeout, stdout, stderr):
    """`argv` as a managed process group under a cap: its exit status, or "timeout"."""
    with _cancellation.deferring():
        proc = cell_group.spawn(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, watch_driver=True)
        try:
            with _cancellation.cancellable():
                status = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
        finally:
            cleanup = cell_group.terminate(proc, grace=1.0)
            if cleanup.observation is not cell_group.GONE or not cleanup.reaped:
                raise cell_group.CleanupFailed(
                    f"cells: child group {proc.pid} cleanup {cleanup.observation.value}; clear "
                    "survivors before measuring again")
    return status


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# The variables a C toolchain consults, recorded with their values beside `RUNTIME_PREFIXES`'s.
# Every other variable a cell receives is recorded by NAME only: an inherited environment carries
# credentials under names no pattern can recognize (a token inside DATABASE_URL), and the manifest
# travels with published numbers. What the cc backend actually compiles kernels with is
# fingerprinted directly instead (`kernel_compiler`), so a toolchain fact does not rest on this
# list being complete.
TOOLCHAIN_VARS = ("PATH", "TMPDIR", "SDKROOT", "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET", "CPATH",
                  "C_INCLUDE_PATH", "LIBRARY_PATH", "CC", "CFLAGS", "CPPFLAGS", "LDFLAGS",
                  "OCAMLFIND_TOOLCHAIN")


def recorded_values(env):
    """The variables of `env` recorded with their values: runtime controls and toolchain ones."""
    return {k: env[k] for k in sorted(env)
            if k.startswith(RUNTIME_PREFIXES) or k in TOOLCHAIN_VARS}


def runtime_controls(env):
    return {k: env[k] for k in sorted(env) if k.startswith(RUNTIME_PREFIXES)}


def kernel_compiler(command, env, out):
    """The executable the cc backend compiles kernels with, fingerprinted: the first word of the
    resolved `cc_backend_compiler_command` (`command`), or of `ocamlc -config`'s `c_compiler` when
    that is empty -- `Cc_backend.compiler_command`'s rule -- resolved on the cells' PATH as
    `Cc_backend.resolve_executable` resolves it. {"command", "resolved", "sha256"}, or an
    {"error"} naming what could not be resolved."""
    path = env.get("PATH", "")
    if not command.strip():
        ocamlc = shutil.which("ocamlc", path=path)
        if ocamlc is None:
            return {"error": "no ocamlc on the cells' PATH to ask for its c_compiler"}
        with open(out, "wb") as f:
            status = run_in_group([ocamlc, "-config"], out.parent, env, 120, f, subprocess.STDOUT)
        lines = out.read_text(errors="replace").splitlines() if status == 0 else []
        command = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("c_compiler:")),
                       "")
        if not command:
            return {"error": f"ocamlc -config named no c_compiler (status {status})"}
    try:
        first = shlex.split(command)[0]
    except (ValueError, IndexError):
        return {"command": command, "error": "the compiler command does not split into words"}
    found = first if os.sep in first else shutil.which(first, path=path)
    if found is None or not os.path.isfile(found):
        return {"command": command, "error": f"{first} resolves to no executable"}
    real = os.path.realpath(found)
    try:
        return {"command": command, "resolved": real, "sha256": sha256(real)}
    except OSError as e:  # one that runs but cannot be read costs its identity, not the run
        return {"command": command, "error": f"{real} cannot be read: {e.strerror}"}


def kernel_compilers(arms, records, env, out):
    """`kernel_compiler` per arm, from the arm's first cell that read the compiler setting:
    {label: fingerprint}. An {"error"} where none did: a cell can stop before it reads the setting,
    and the default compiler would then stand in for one that was stated."""
    key = "cc_backend_compiler_command"
    compilers = {}
    for arm in arms:
        label = arm["label"]
        setting = next((r["config"][key] for r in records
                        if r["arm"] == label and key in (r["config"] or {})), None)
        compilers[label] = (
            {"error": f"no cell read ocannl_{key}"} if setting is None
            else kernel_compiler(setting["value"], env, out / f"ocamlc-config-{label}.txt"))
    return compilers


def tree_commit(root=ROOT, driver="cells"):
    """HEAD of `root`, marked when the tree carries anything that commit does not (read before the
    build)."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    if head.returncode != 0:
        sys.exit(f"{driver}: {root} is not a git checkout; pass --exe to measure a binary as is")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root,
                           capture_output=True, text=True)
    return head.stdout.strip() + ("+uncommitted" if dirty.stdout.strip() else "")


def host_identity():
    cpu = "unknown"
    if platform.system() == "Darwin":
        try:  # /usr/sbin can be off a scrubbed PATH: an unknown CPU is recorded as such
            probe = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                   capture_output=True, text=True)
            cpu = probe.stdout.strip() or cpu
        except OSError:
            pass
    elif Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return {"host": platform.node(), "system": platform.platform(), "cpu": cpu}


def fresh_out_dir(path, driver):
    """`path` resolved, refused (exit) unless it is outside the checkout and empty or absent."""
    out = path.resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit(f"{driver}: --out must lie outside the checkout {ROOT}: its cells would write "
                 "into the tree they measure")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        sys.exit(f"{driver}: {out} is not an empty directory; a leftover cell would be read as "
                 "this run's")
    return out


def build_target(root, target, log_path, driver, jobs=None):
    """Build the dune `target` (a path such as `bin/schedule_bench.exe`) of the checkout `root`,
    hermetically, and return the built file's path; exit naming the log when it fails.

    The build is hermetic in the same sense as the cells: Dune's own environment (DUNE_BUILD_DIR
    moves the artifacts, DUNE_PROFILE changes the flags, ...) and OCAMLPARAM (compiler flags) are
    cleared, and the root and build directory are named -- dune otherwise picks the OUTERMOST
    project root, so a nested worktree without its dune-workspace would build the parent checkout
    while the executable read here is this one's (AGENTS.md, Worktrees). `jobs` is dune's -j."""
    build_dir = Path(root) / "_build"
    build_env = {k: v for k, v in os.environ.items() if not k.startswith(BUILD_CLEARED_PREFIXES)}
    with open(log_path, "wb") as log:
        status = run_in_group(["dune", "build", "--root", str(root), "--build-dir",
                               str(build_dir), *([] if jobs is None else ["-j", str(jobs)]),
                               target], root, build_env, BUILD_TIMEOUT_S, log, subprocess.STDOUT)
    exe = build_dir / "default" / target
    if status != 0 or not exe.is_file():
        sys.exit(f"{driver}: building {target} failed ({status}); see {log_path}")
    return exe


# ---------------------------------------------------------------------------------------------
# The cell loop.


def parse_arm(text, flag="--arm"):
    """`LABEL=ARGS` as an arm: {"label", "args", "env"}, the leading NAME=VALUE words of ARGS being
    the arm's stated environment (`split_assignments`). ValueError when malformed."""
    label, sep, args = text.partition("=")
    if not sep or not LABEL_RE.fullmatch(label):
        raise ValueError(f"{flag} {text!r}: expected LABEL=ARGS with LABEL of letters, digits, "
                         "'_', '.', '-'")
    env, rest = split_assignments(shlex.split(args))
    return {"label": label, "args": rest, "env": env}


def run_cells(*, arms, orders, out, env, backend, common, common_env, timeout, reader, driver,
              validate_cell=None, deadline=None, after_cell=None):
    """Run every cell of the design and return its records, one per cell, also appended to
    `out/cells.jsonl` as they finish.

    With a `deadline` (a `time.monotonic` value) the run ends after a whole pair of rounds: a pair
    is started only before the deadline, and only when the longest pair so far would still end by
    it. Past the deadline from the start, there is no record.

    `arms`: [{"label", "exe", "args", "env"}], `exe` the arm's executable. A cell's command line is
    the arm's executable, `pins(backend)`, the `common` arguments, then the arm's own; its
    environment is `env` (already hermetic) plus `common_env`, then the arm's stated variables. It
    runs in `out/cells/<NNN>-<label>/`, which keeps its `stdout` and `stderr`.

    `reader(stdout, stderr)` turns a cell's output into ([(variant, seconds, check, note)],
    [problem]), raising ValueError for output it cannot read; a cell is clean when it exited 0, its
    configuration records state the treatment, and its reader found results and no problem. A cell
    exiting `REFUSED_EXIT` is marked `refused`, and its reader's complaints are not added to its
    refusal. A driver can validate a clean cell's provenance with `validate_cell(arm, stdout)`
    before its readings are admitted. A ValueError rejects the cell. `after_cell(record)` is called
    once a cell's record is saved, before the next cell starts; its time is no part of the pair's, so
    what it does once does not enter the forecast of the later pairs."""
    records = []
    pair_started, longest_pair = None, 0.0
    with open(out / "cells.jsonl", "w") as jsonl:
        for rnd, order in enumerate(orders):
            if rnd % 2 == 0:
                now = time.monotonic()
                if pair_started is not None:
                    longest_pair = max(longest_pair, now - pair_started)
                pair_started = now
                if deadline is not None and (now >= deadline or now + longest_pair > deadline):
                    break
            for pos, a in enumerate(order):
                arm = arms[a]
                cell = len(records)
                cwd = out / "cells" / f"{cell:03d}-{arm['label']}"
                cwd.mkdir(parents=True)
                cmd = [str(arm["exe"]), *pins(backend), *common, *arm["args"]]
                cell_env = {**env, **common_env, **arm.get("env", {})}
                started = time.monotonic()
                with open(cwd / "stdout", "wb") as so, open(cwd / "stderr", "wb") as se:
                    status = run_in_group(cmd, cwd, cell_env, timeout, so, se)
                wall = time.monotonic() - started
                stdout = (cwd / "stdout").read_text(errors="replace")
                stderr = (cwd / "stderr").read_text(errors="replace")
                problems, config, results = [], None, []
                refused = status == REFUSED_EXIT
                if refused:
                    problems.append(f"refused its measurement (exit {REFUSED_EXIT}): the bench "
                                    "says the machine, not the treatment, stopped it")
                elif status != 0:
                    problems.append("timed out" if status == "timeout" else f"exited {status}")
                try:
                    config = config_records.parse_config_records(stderr)
                    problems += treatment_problems(config, backend, cmd)
                except config_records.ConfigRecordError as e:
                    problems.append(f"unreadable configuration records: {e}")
                # A refused cell measured nothing by its own account, so what its output lacks is
                # not a further fault (projection_shape_bench prints no result line when every
                # window was refused); whatever it did report is kept, never paired.
                try:
                    results, read_problems = reader(stdout, stderr)
                    if validate_cell is not None and not (problems or read_problems):
                        validate_cell(arm["label"], stdout)
                except ValueError as e:
                    results, read_problems = [], [str(e)]
                if not refused:
                    problems += read_problems
                rec = {"cell": cell, "round": rnd, "position": pos, "arm": arm["label"],
                       "argv": cmd, "env": {**common_env, **arm.get("env", {})},
                       "status": status, "wall_s": round(wall, 3), "results": results,
                       "config": config, "problems": problems, "refused": refused,
                       "ok": not problems}
                records.append(rec)
                jsonl.write(json.dumps(rec) + "\n")
                jsonl.flush()
                print(log_line(
                    f"{driver}: cell {cell} round {rnd} position {pos} {display_value(arm['label'])}"
                    f": exit {status}, {len(results)} result(s), {wall:.1f} s"
                    + ("" if not problems else " -- " + display_value("; ".join(problems)))),
                    file=sys.stderr, flush=True)
                if after_cell is not None:
                    paused = time.monotonic()
                    after_cell(rec)
                    pair_started += time.monotonic() - paused
    return records


def timed_results_problems(results, nothing):
    """The problems of a cell's timed results whatever format they came in: none at all (`nothing`
    says so in the reader's words), a variant whose output check failed, a variant reported
    twice."""
    # A cell that measured nothing the driver can read is no measurement: either the executable
    # does not report in the format its reader takes, or every variant was skipped. Exiting 0 over
    # an empty table would publish nothing as clean.
    if not results:
        return [nothing]
    problems = [f"{v} failed its output check: {note}"
                for v, _, check, note in results if check == "failed"]
    names = [v for v, *_ in results]
    if len(set(names)) != len(names):
        problems.append("a variant reported twice: "
                        + ", ".join(sorted({v for v in names if names.count(v) > 1})))
    return problems


def run_level_problems(manifest, records):
    """The faults of a run that no single cell carries: a kernel compiler that could not be
    identified, and any arm whose clean cells fail `consistency_problems` (see `consistency_check`).
    A driver re-judging a finished run (`read_run`) applies these beside its per-cell checks, as the
    front end did."""
    problems = [f"arm {arm}: the kernel compiler could not be identified: {c['error']}"
                for arm, c in manifest.get("kernel_compilers", {}).items() if "error" in c]
    return problems + consistency_problems([r for r in records if r["ok"]])


def run_problems(manifest, records):
    """The run's verdict lines: each unclean cell, then `run_level_problems`."""
    problems = [f"cell {r['cell']} ({r['arm']}): {'; '.join(r['problems'])}"
                for r in records if not r["ok"]]
    return problems + run_level_problems(manifest, records)


def read_run(run_dir):
    """A finished run's `manifest.json` and `cells.jsonl` records, for a driver that judges its cells
    further (a census, a header): (manifest, records). OSError/ValueError when either is missing
    or unreadable."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    records = [json.loads(line) for line in (run_dir / "cells.jsonl").read_text().splitlines()]
    return manifest, records


def cell_stream(run_dir, rec, stream):
    """The text of a cell's `stdout` or `stderr`, as its run directory keeps it."""
    return (Path(run_dir) / "cells" / f"{rec['cell']:03d}-{rec['arm']}" / stream).read_text(
        errors="replace")


def exit_status(records, problems):
    """0 when clean; `REFUSED_EXIT` when every fault is a cell that refused its measurement and
    nothing else is wrong; 1 otherwise."""
    if not problems:
        return 0
    unclean = [r for r in records if not r["ok"]]
    only_refusals = (unclean and len(problems) == len(unclean)
                     and all(r["refused"] and len(r["problems"]) == 1 for r in unclean))
    return REFUSED_EXIT if only_refusals else 1


# ---------------------------------------------------------------------------------------------
# One cell, for a shell driver.

CAPPED_EXIT = 124
SURVIVOR_EXIT = 125


def resolve_executable(word):
    """The absolute path a cell's EXE names (a cell runs in a directory of its own, where a relative
    path names nothing), or None."""
    if os.sep in word:
        path = Path(word).expanduser().resolve()
        return path if path.is_file() else None
    found = shutil.which(word)
    return None if found is None else Path(found).resolve()


def one_cell_exit(status, config_problems):
    """`run_one`'s exit status (see the module doc)."""
    if config_problems and status in (0, REFUSED_EXIT, "timeout"):
        return 1
    if status == "timeout":
        return CAPPED_EXIT
    if isinstance(status, int) and status < 0:
        return 128 - status
    return status


def run_one(*, backend, cell_dir, exe, args, stated_env, expects, timeout, stdout, stderr):
    """Run one cell (the `cell` command) and return (record, exit status)."""
    env, cleared = hermetic_env(os.environ)
    cmd = [str(exe), *pins(backend), *args]
    started = time.monotonic()
    with open(stdout, "wb") as so, open(stderr, "wb") as se:
        status = run_in_group(cmd, cell_dir, {**env, **stated_env}, timeout, so, se)
    wall = time.monotonic() - started
    problems, config_problems, config = [], [], None
    refused = status == REFUSED_EXIT
    if refused:
        problems.append(f"refused its measurement (exit {REFUSED_EXIT})")
    elif status == "timeout":
        problems.append(f"outlived its {timeout:g} s cap; its group was killed")
    elif status != 0:
        problems.append(f"exited {status}")
    try:
        config = config_records.parse_config_records(
            Path(stderr).read_text(encoding="utf-8", errors="replace"))
        config_problems = treatment_problems(config, backend, cmd)
        config_problems += config_records.expect_problems(config, expects)
    except config_records.ConfigRecordError as e:
        config_problems = [f"unreadable configuration records: {e}"]
    problems += config_problems
    record = {"argv": cmd, "env": stated_env, "cwd": str(cell_dir), "stdout": str(stdout),
              "stderr": str(stderr), "status": status, "wall_s": round(wall, 3),
              "config": config, "problems": problems, "refused": refused, "ok": not problems,
              "cleared": cleared, "runtime_controls": runtime_controls(env),
              "environment_values": recorded_values(env)}
    return record, one_cell_exit(status, config_problems)


def cell_main(argv):
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(
        prog="cells.py cell", description="Run one hermetic, supervised, configuration-checked cell.",
        usage="%(prog)s --backend B --dir DIR [--stdout F] [--stderr F] [--timeout S] "
              "[--expect KEY=VALUE]... -- [NAME=VALUE]... EXE [ARGS...]")
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--dir", required=True, type=Path,
                        help="the cell's working directory, created; refused unless absent or empty")
    parser.add_argument("--stdout", type=Path, help="default DIR/stdout")
    parser.add_argument("--stderr", type=Path, help="default DIR/stderr")
    parser.add_argument("--timeout", type=float, default=CELL_TIMEOUT_S,
                        help=f"seconds before the cell's group is killed (default {CELL_TIMEOUT_S})")
    parser.add_argument("--expect", action="append", default=[],
                        help="KEY=VALUE: a setting the cell must resolve to VALUE from its command "
                             "line (repeatable)")
    args = parser.parse_args(argv[:split])
    try:
        stated_env, rest = split_assignments(argv[split + 1:])
        expects = config_records.parse_expects(args.expect)
    except ValueError as e:
        parser.exit(2, f"cells: {e}\n")
    if not rest:
        parser.exit(2, "cells: no executable after --\n")
    if not args.timeout > 0:
        parser.exit(2, "cells: --timeout must be positive\n")
    exe = resolve_executable(rest[0])
    if exe is None:
        parser.exit(2, f"cells: no executable at {rest[0]}\n")
    cell_dir = args.dir.expanduser().resolve()
    if cell_dir.exists() and (not cell_dir.is_dir() or any(cell_dir.iterdir())):
        parser.exit(2, f"cells: {cell_dir} is not an empty directory; a leftover file would be read "
                       "as this cell's\n")
    cell_dir.mkdir(parents=True, exist_ok=True)
    stdout = (args.stdout or cell_dir / "stdout").expanduser().resolve()
    stderr = (args.stderr or cell_dir / "stderr").expanduser().resolve()
    install_cancellation("cells")
    try:
        record, status = run_one(backend=args.backend, cell_dir=cell_dir, exe=exe, args=rest[1:],
                                 stated_env=stated_env, expects=expects, timeout=args.timeout,
                                 stdout=stdout, stderr=stderr)
    except cell_group.CleanupFailed as e:
        print(log_line(display_value(str(e))), file=sys.stderr, flush=True)
        return SURVIVOR_EXIT
    except KeyboardInterrupt:
        print(f"cells: {display_value(str(cell_dir))}: interrupted; its group was collected",
              file=sys.stderr, flush=True)
        return 130
    (cell_dir / "cell.json").write_text(json.dumps(record, indent=1) + "\n")
    print(log_line(f"cells: {display_value(str(cell_dir))}: exit {record['status']}, "
                   f"{record['wall_s']:.1f} s" + ("" if record["ok"] else " -- " + display_value(
                       "; ".join(record["problems"])))), file=sys.stderr, flush=True)
    return status


# ---------------------------------------------------------------------------------------------
# Where a run is, read-only (gh-ocannl-2378).

PROGRESS_SHOWN_CHARS = 400
_RUN_CELL_RE = re.compile(r"(\d{3,})-.+")


def cell_dirs(run_dir):
    """Every cell directory at or under `run_dir`: a directory holding a `stderr` file, the stream
    both layouts keep by default (`run_cells`' `cells/<NNN>-<label>/`, the `cell` command's DIR)."""
    return sorted(Path(d) for d, _, files in os.walk(run_dir) if "stderr" in files)


def cell_finished(cell_dir, jsonl_lines):
    """Whether a cell has a completion record: the `cell` command wrote its `cell.json`, or the cell
    is `run_cells`' `cells/<NNN>-<label>/` and its run's `cells.jsonl` holds a complete line for it
    -- that file gets one line per cell, appended in cell order as each finishes. `jsonl_lines`
    caches each `cells.jsonl`'s count of complete lines for one probe, so every cell of a run is
    judged against the same reading of it."""
    if (cell_dir / "cell.json").is_file():
        return True
    m = _RUN_CELL_RE.fullmatch(cell_dir.name)
    jsonl = cell_dir.parent.parent / "cells.jsonl"
    if not (m and cell_dir.parent.name == "cells"):
        return False
    if jsonl not in jsonl_lines:
        jsonl_lines[jsonl] = (jsonl.read_text(errors="replace").count("\n") if jsonl.is_file()
                              else None)
    return jsonl_lines[jsonl] is not None and jsonl_lines[jsonl] > int(m[1])


def progress_report(run_dir, now=None):
    """(lines, exit status) of the `progress` command: the newest unfinished cell -- no completion
    record, its stderr written last -- with its stderr's age and its last progress line
    (`bench_output.progress_lines`); 1 when every cell has its record, naming the newest instead.
    Unfinished is not proven alive: a cell interrupted or killed with its driver keeps no record
    either, and only its stderr's age tells it from a live one. `now` (seconds since the epoch)
    is read after the stderr's mtime unless given."""
    import bench_output  # here, not at the top: the cell runner itself reads no bench line

    run_dir = Path(run_dir)
    shown = lambda d: display_value(d.relative_to(run_dir).as_posix())  # noqa: E731
    cells = [(d, d / "stderr") for d in cell_dirs(run_dir)]
    if not cells:
        return [f"cells: no cell directory (one holding a `stderr`) under "
                f"{display_value(str(run_dir))}"], 1
    jsonl_lines = {}
    open_cells = [c for c in cells if not cell_finished(c[0], jsonl_lines)]
    newest = lambda cs: max(cs, key=lambda c: c[1].stat().st_mtime)  # noqa: E731
    if open_cells:
        cell_dir, stderr = newest(open_cells)
        head = (f"cells: unfinished cell {shown(cell_dir)} (the newest of {len(open_cells)} with "
                f"no completion record, among {len(cells)} cells under "
                f"{display_value(str(run_dir))})")
        status = 0
    else:
        cell_dir, stderr = newest(cells)
        head = (f"cells: no unfinished cell: all {len(cells)} cells under "
                f"{display_value(str(run_dir))} have a completion record; the newest is "
                f"{shown(cell_dir)}")
        status = 1
    mtime = stderr.stat().st_mtime
    now = time.time() if now is None else now
    text = stderr.read_text(errors="replace")
    lines = [head, f"cells: its stderr holds {len(text.splitlines())} lines, last written "
                   f"{max(0.0, now - mtime):.0f} s ago"]
    progress = bench_output.progress_lines(text)
    if not progress:
        lines.append("cells: no progress line yet (one opening with "
                     + ", ".join(p.strip() for p in bench_output.PROGRESS_PREFIXES) + ")")
    else:
        last = progress[-1]
        if len(last) > PROGRESS_SHOWN_CHARS:
            last = (last[:PROGRESS_SHOWN_CHARS]
                    + f" ... [{len(last) - PROGRESS_SHOWN_CHARS} more chars]")
        lines.append(f"cells: progress line {len(progress)}: {last}")
    return lines, status


def progress_main(argv):
    parser = argparse.ArgumentParser(
        prog="cells.py progress",
        description="Show where a cell run is, read-only: the newest unfinished cell under RUN_DIR "
                    "(no completion record, its stderr written last), its stderr's age, and its "
                    "last progress line.")
    parser.add_argument("run_dir", metavar="RUN_DIR", type=Path,
                        help="a run directory: a driver's $OUT, a bin_cells/ab run, or one cell")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        parser.exit(2, f"cells: {display_value(str(run_dir))} is not a directory\n")
    lines, status = progress_report(run_dir)
    for line in lines:
        print(log_line(line), flush=True)
    return status


USAGE = """usage: cells.py cell --backend B --dir DIR ... -- [NAME=VALUE]... EXE [ARGS...]
       cells.py progress RUN_DIR"""

if __name__ == "__main__":
    command = sys.argv[1:2]
    if command == ["cell"]:
        sys.exit(cell_main(sys.argv[2:]))
    if command == ["progress"]:
        sys.exit(progress_main(sys.argv[2:]))
    print(USAGE, file=sys.stderr)
    sys.exit(2)
