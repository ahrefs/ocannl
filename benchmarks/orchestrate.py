"""Run the cross-framework benchmark matrix (OCANNL / PyTorch / tinygrad) and report.

For each fixture in fixtures/, runs every (framework, backend, variant, precision) cell,
collects the JSON result lines, enforces the loss-trajectory parity gate against the PyTorch
CPU reference, and writes results/results.jsonl plus a markdown report (BENCH_RESULTS_DIR
moves results/ elsewhere).

Scheduling (`default` / `materialized` / `tuned`) and storage precision (`f32` / `bf16` /
`f16`) are INDEPENDENT axes of an OCANNL cell, and the matrix is their product
(gh-ocannl-539). Overloading one variant string made tuned reduced-precision cells
inexpressible, which is where tensor cores would show at all on backends whose only mma route
is a reduced input format (RDNA3/3.5 WMMA has no f32-input shape).

Timing results are only comparable when the parity gate passes: a FAIL means that cell was
not computing the same training trajectory, so its step times are flagged, not compared.

A requested cell a workload cannot express — a reduced precision on the conv runner, an f16
gate-cost leg on a forward-only workload — is reported as NOT APPLICABLE with its reason, in
the run log and in a report section, rather than quietly not being run (gh-ocannl-551).
"""

import argparse
import collections
import contextlib
import functools
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bench_output
import bench_venv
import box_gate
import fixture_digest
import cell_group
# The shared builders every report-writing script uses (gh-ocannl-1355).
from display_safe import display_value, log_line, log_lines, table_lines

HERE = Path(__file__).resolve().parent


def ocannl_tree(env):
    """The OCANNL checkout whose runners the OCANNL cells build and execute.

    BENCH_OCANNL_TREE names it; unset or empty, it is the checkout this file lives in. The override
    lets this harness measure another revision without patching it -- a release tag built in a
    second worktree, measured by today's gates (gh-ocannl-2008). Everything the measured revision
    owns is read from it: its runner executables, its `ocannl_config.reference` (the keys and
    profile payloads its own flags accept), its HEAD in the report header and in every failure
    record's `source_revision`. The harness, the fixtures and DIGESTS.txt, the venv and the cells'
    working directory stay this checkout's. A value that is not an OCANNL checkout is refused at
    import rather than resolved to runners that do not exist, and so is one that is not the root
    of its own git worktree: a source copy inside another checkout would have that checkout's HEAD
    stamped on rows it did not produce.
    """
    value = env.get("BENCH_OCANNL_TREE")
    if not value:
        return HERE.parent
    tree = Path(value).resolve()
    if not (tree / "ocannl_config.reference").is_file() or not (
        tree / "benchmarks" / "runners" / "ocannl"
    ).is_dir():
        raise SystemExit(
            f"BENCH_OCANNL_TREE={display_value(value)} is not an OCANNL checkout (no "
            "ocannl_config.reference or benchmarks/runners/ocannl under it)"
        )
    try:
        toplevel = subprocess.run(
            ["git", "-C", str(tree), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            f"BENCH_OCANNL_TREE={display_value(value)}: git could not name its worktree "
            f"({display_value(str(exc))})"
        )
    root = toplevel.stdout.strip()
    if toplevel.returncode != 0 or not root or Path(root).resolve() != tree:
        raise SystemExit(
            f"BENCH_OCANNL_TREE={display_value(value)} is not the root of a git worktree (git "
            f"names {display_value(root or toplevel.stderr.strip() or 'none')}), so its HEAD "
            "would not be the revision that runs"
        )
    return tree


ROOT = ocannl_tree(os.environ)
# BENCH_VENV_PY overrides the venv interpreter; bench_venv owns the rule so drivers cannot drift.
VENV_PY = bench_venv.venv_python(HERE)
# BENCH_CELL_LOG_DIR: keep every cell's raw combined output under this directory, one file per
# cell label, written AS THE CELL RUNS (gh-ocannl-1061), so a cell killed at its cap -- or a sweep
# that is itself killed -- leaves everything the cell printed up to then. Unset (the default), the
# output goes to a temporary file that is deleted once the cell is done.
CELL_LOG_DIR = (
    Path(os.environ["BENCH_CELL_LOG_DIR"]) if os.environ.get("BENCH_CELL_LOG_DIR") else None
)


def results_dir(env):
    """Where a sweep writes results.jsonl, report.md and its partial checkpoints.

    BENCH_RESULTS_DIR names the directory; unset or empty, it is `results/` beside this file. A
    relative value is taken against the directory the sweep was launched from, once, at import. The
    point of the override is a sweep run in a throwaway checkout -- machine-verify's detached
    worktree, which it removes on exit -- whose results must outlive that checkout without the
    driver copying them out first (gh-ocannl-719).
    """
    value = env.get("BENCH_RESULTS_DIR")
    return Path(value).resolve() if value else HERE / "results"


RESULTS_DIR = results_dir(os.environ)
PARITY_TOL = 2e-3
# Per-cell wall-clock cap (gh-ocannl-760). tinygrad's parallel beam search deadlocks
# intermittently — a candidate-compile worker dying between `imap_unordered` chunks leaves the
# parent blocked in `futex_do_wait` forever — and an unattended sweep that meets one loses the
# whole sweep rather than one cell. The cap is generous against what has ever been MEASURED here:
# the beam searches that wedged take 53-115 s in their other repeats, the slowest tuned cell of
# any sweep on record is cifar_conv/metal at ~4 min wall, and the only run that ever came near
# half an hour is a pre-gh-538 standalone Metal search (2069 s) whose successor takes 230 s. A
# cell over the cap is reported as a runner failure with the cap named in the message, and
# --cell-timeout raises it (0 disables), so a legitimately slower box is a flag away rather than
# a silently truncated measurement.
DEFAULT_CELL_TIMEOUT_S = 1800
# tinygrad 0.13.0's GPU beam-search spawn pool wedged intermittently on both fleet GPU boxes,
# and 0.14.0 still reproduced it on minix (1/5 cold gpt2_mini searches exceeded a 300 s cap,
# against 37-51 s for three healthy repeats).  Zero is the only value that removes the pool
# rather than merely making the same failure less likely.  Every declared measurement box uses
# this pin; keeping one value here rather than dispatching on hostname also protects a renamed or
# newly provisioned box until its operator deliberately opts into a pool with --beam-parallel.
DEFAULT_BEAM_PARALLEL = 0
# Grace between the process group's SIGTERM and its SIGKILL. A wedged tinygrad parent is blocked
# in a futex and its pool workers in a socket read, so the handler usually never runs; the grace
# is for the cells that CAN unwind (a Python runner's atexit, a backend's device teardown).
CELL_KILL_GRACE_S = 10
# Wall-clock budget for the `tinygrad_cachedb` probe subprocess (spawn a fresh interpreter, import
# the framework). Deliberately its own constant rather than a reuse of `CELL_KILL_GRACE_S`: a test
# that patches the kill grace down to speed up an unrelated SIGTERM/SIGKILL assertion must not also
# starve this probe of the time a real interpreter start + import needs, which is exactly what
# made `test_the_tinygrad_cache_probe_collects_helpers_it_spawned` flake under CI load.
TINYGRAD_PROBE_TIMEOUT_S = 10
# Accuracy-parity gates for the OCANNL mixed-precision legs (gh-ocannl-492 task 4), with roughly
# 10x headroom over the largest drift measured by the macOS cc/Metal sweep.
PARITY_TOL_PRECISION = {"bf16": 4e-3, "f16": 2e-3}
# gh-ocannl-719: the parity envelope of the `approximate` regime. An approximate OCANNL cell runs
# under `--ocannl_profile=approximate` -- tf32 matmuls, fp16 arithmetic, the C compiler's
# reassociation and contraction licence, the inlining refinement, and the algebraic-rewrite gates
# as they land -- and its torch counterpart under torch's own defaults (`high` matmul precision,
# scaled_dot_product_attention, cudnn.benchmark). Looser than PARITY_TOL and the reduced-precision
# envelopes, tighter than "did the loss move": tf32 keeps two more mantissa bits than bf16, so a
# trajectory drifts on the order of the bf16 envelope, and 1e-2 gives it the same ~10x headroom
# the precision envelopes carry. The first approximate sweep on a tf32-capable box calibrates it;
# an approximate row also reports whether it passed the EXACT envelope, so a tightening is
# evidence-based and a rewrite that changes nothing measurable is visible as such.
PARITY_TOL_APPROX = 1e-2
# The numerics regimes a sweep can run its matrix in, in report order (exact rows first).
REGIMES = ("exact", "approximate")
# A parity tolerance cannot reject an input-independent forward when the reference itself moves
# slowly. Require at least one part per million of relative loss variation over the parity window.
LOSS_MOVE_MIN_REL = 1e-6
REFERENCE = ("pytorch", "cpu", "eager")
# Cells whose protocol splits the search and the timing into two processes (gh-ocannl-644): the
# search leaves an OCANNL process measurably slower per launch, so step times from it are not the
# artifact's. These are the only cells a searching process is a violation for.
TWO_PASS_CELLS = {("ocannl", "tuned")}
# Cells that search or compile in the process that then times steps — by protocol, not by
# mistake. What that costs them is MEASURED (gh-ocannl-675, benchmarks/report-gh675-cuda.md and
# the ROCm table in the issue): per box, tinygrad's beam +6.4%/+14.9% on mlp_small (CUDA/ROCm) and
# `torch.compile` -12.0%/+7.2% — which does not even keep its sign across the two. No cell clears
# a ~10% line on both boxes, so they stay single pass and are stated rather than gated; saying
# nothing would read as though the question applied to OCANNL alone.
SAME_PROCESS_CELLS = {("tinygrad", "beam"), ("pytorch", "compiled")}
# How a cell's measurement pass is rendered in the report's `pass` column (gh-ocannl-644). A
# runner predating the `searched` field, or one whose probe could not read its framework's
# internals, cannot answer — which is not the same as a violation.
PROVENANCE_MARK = {
    "REPLAY": "replay",
    "SEARCH-PASS": "**SEARCH PASS**",
    "NO-SEARCH": "no search",
    "SAME-PROCESS": "same-process",
    "CACHED": "cached",
    "UNKNOWN": "?",
}
# Report row order within a workload: precision-major, f32 first (it is the reference's precision
# and every non-OCANNL cell's), then the reduced precisions; a gate-cost leg sorts directly after
# the storage precision it varies; p50-ascending within each group.
PRECISION_ORDER = ["f32", "bf16", "f16"]
# The precision axis is a property of the runner, not of OCANNL: only bench_mlp and bench_gpt
# implement BENCH_PRECISION, so reduced-precision cells are generated for those models only.
PRECISION_MODELS = ("mlp", "gpt")
# The gh-ocannl-492 task-5 gate-cost legs: f16 with the dynamic loss-scaling gate replaced by a
# fixed scale (no gate, no host read) or by the fused on-device gate sampled every N steps. They
# vary how the optimizer's inf/nan gate is paid for, so they need a workload that HAS an optimizer
# — on a forward-only fixture they are reported as not applicable rather than silently dropped
# (gh-ocannl-551).
GATE_LEG_ENV = {"f16-static": {"BENCH_STATIC_SCALE": "1"}}
GATED_RE = re.compile(r"^f16-gated([1-9][0-9]*)$")

# The GPU column of the matrix, per --gpu choice: OCANNL backend, PyTorch device,
# tinygrad device. The CPU column (cc / cpu / CPU) is always run.
GPU_DEVICES = {
    "metal": ("metal", "mps", "METAL"),
    "cuda": ("cuda", "cuda", "CUDA"),
    # OCANNL's hip backend (AMD ROCm/HIP). PyTorch exposes HIP as its "cuda" device — on
    # Linux ROCm and, since ROCm 7.2, on Windows via AMD's official wheels (main() probes
    # torch.version.hip and drops the column when the venv's torch is not a HIP build).
    # tinygrad uses AMD on Linux ROCm and its OpenCL device (CL) on Windows.
    "hip": ("hip", "cuda", "AMD" if platform.system() == "Linux" else "CL"),
    "none": (None, None, None),
}

# Known-pathological cells excluded from the default matrix, as
# (workload, backend, variant, precision), where precision None means "at every precision" — a
# scheduling pathology has no dependence on the storage precision, so adding a precision axis must
# not let one back in through the bf16/f16 columns. Written as set(), not {}, so that emptying it
# does not silently turn it into a dict.
# Currently empty: the metal-default-schedule pathologies (gpt2_mini 81 s/step -> ~0.3 s,
# lenet 3.2 s/step + parity FAIL -> 0.22 s exact, mlp_wide >10 s/step -> 6 ms) were fixed by
# lowering the default GPU schedule's serial-fallback threshold, promoting statement-crossing
# Local scratch at fission, and working around a Metal compiler miscompilation of scalar
# read-modify-write accumulation (see arrayjit/lib/c_syntax.ml volatile_scalar_rmw and
# benchmarks/runners/ocannl/bench_metal_bug.ml).
# cifar_conv metal/tuned USED to belong here: the search completed but the post-tune re-init hung
# the process (Metal reinit-after-tune race, PR #109/#174). Retested at gh-ocannl-538 with the
# byte-for-byte command orchestrate issues for that cell — completed in ~4 min wall, no hang,
# search 230.3 s against the 2069 s the same standalone search took in the gh-476 sweep, and the
# full sweep reproduced its p50 to 0.005% (277.915 vs 277.928 ms). The searches got cheap enough to
# stop provoking it somewhere between those sweeps; gh-ocannl-532 (an unparallelized candidate is no
# longer dispatched on a GPU backend) is the likeliest reason.
SKIP_CELLS = set(
    # mlp_wide/cifar_conv/cifar_stride hip/tuned USED to belong here: the search appeared to wedge,
    # but perf showed 100% of the time in libhsa-runtime64 busy-waiting on a dispatch — the
    # autotuner was timing the unparallelized serial baseline, i.e. the whole training step in one
    # work-item, four times (warmup plus autotune_repeats). Hours per run on gfx1151, with
    # Windows-side driver timeouts and a lost display (gh-ocannl-532). Fixed in the tuner: an
    # unparallelized candidate is no longer dispatched on a GPU backend. Confirmed on the machine
    # that produced the symptom (gfx1151 / WSL, ROCm), all three cells completing with the display
    # intact: mlp_wide 34 s wall (search 32.1 s, 1.70 ms/step), cifar_stride 132 s (125.3 s,
    # 18.06 ms), cifar_conv 181 s (164.6 s, 61.09 ms).
)

sys.path.insert(0, str(HERE / "runners"))
from bench_common import PRECISION_LABELS, read_st_metadata  # noqa: E402


def cell_skipped(workload, backend, variant, precision, skips=None):
    """Whether a cell is in `skips` (default SKIP_CELLS), honouring the None-precision wildcard."""
    skips = SKIP_CELLS if skips is None else skips
    return (workload, backend, variant, precision) in skips or (
        workload,
        backend,
        variant,
        None,
    ) in skips


def skip_reason(workload, backend, variant, precision, operator_skips, no_skip_cells):
    """Why the sweep leaves this OCANNL cell out, or None when it runs it.

    `--skip-cell` wins over `--no-skip-cells`: that flag retests the checked-in pathologies, and an
    operator who names a cell on the same command line still means it to stay out.
    """
    if cell_skipped(workload, backend, variant, precision, operator_skips):
        return "--skip-cell (the operator left it out of this sweep)"
    if cell_skipped(workload, backend, variant, precision) and not no_skip_cells:
        return "SKIP_CELLS (known pathological; --no-skip-cells runs it)"
    return None


# The OCANNL scheduling variants a sweep can dispatch, and the backends it can dispatch them on:
# what a `--skip-cell` entry is checked against, so a misspelt one is refused at parse time rather
# than skipping nothing -- an uncapped tuned search it was meant to keep out of the sweep then runs
# for hours.
SWEEP_VARIANTS = ("default", "materialized", "tuned")
SWEEP_BACKENDS = ("cc",) + tuple(sorted({d[0] for d in GPU_DEVICES.values() if d[0]}))


def skip_cell_arg(text):
    """`--skip-cell WORKLOAD/BACKEND/VARIANT[/PRECISION]` as a SKIP_CELLS-shaped entry.

    No PRECISION means every precision, exactly as a None precision does in SKIP_CELLS. The
    backend, variant and precision are checked here; the workload can only be checked against the
    selected fixtures, which `unmatched_skips` does before the first cell is dispatched.
    """
    parts = text.split("/")
    if len(parts) not in (3, 4) or not all(parts):
        raise argparse.ArgumentTypeError(
            f"--skip-cell takes WORKLOAD/BACKEND/VARIANT[/PRECISION] (got {text!r})"
        )
    workload, backend, variant = parts[:3]
    if backend not in SWEEP_BACKENDS:
        raise argparse.ArgumentTypeError(
            f"--skip-cell backend must be one of {', '.join(SWEEP_BACKENDS)} (got {backend!r})"
        )
    if variant not in SWEEP_VARIANTS:
        raise argparse.ArgumentTypeError(
            f"--skip-cell variant must be one of {', '.join(SWEEP_VARIANTS)} (got {variant!r})"
        )
    precision = None
    if len(parts) == 4:
        precision = parts[3] if parts[3] == "f32" else precision_spec(parts[3])
    return (workload, backend, variant, precision)


def selected_variants(args):
    """The OCANNL scheduling variants the sweep's flags select, in dispatch order."""
    return (
        ["default"]
        + (["materialized"] if args.materialized else [])
        + (["tuned"] if args.tuned else [])
    )


def swept_backends(gpu_ocannl):
    """The OCANNL backends the sweep dispatches on, in order: cc, then the GPU column if any."""
    return ["cc"] + ([gpu_ocannl] if gpu_ocannl else [])


def dispatchable_cells(precisions_by_workload, backends, variants):
    """Every (workload, backend, variant, precision) OCANNL cell the sweep would dispatch, before
    skips: `precisions_by_workload` is `available_precisions`' first half per workload, so a
    precision the workload cannot express is not a cell."""
    return {
        (workload, backend, variant, precision)
        for workload, precisions in precisions_by_workload.items()
        for backend in backends
        for variant in variants
        for precision in precisions
    }


def unmatched_skips(skips, cells):
    """The `--skip-cell` entries that name none of `cells` (see `dispatchable_cells`).

    Such an entry is a typo, a stale command line, or a precision the workload cannot express, and
    it is refused rather than ignored: the operator asked for a cell to stay out, and a sweep that
    runs a different, possibly expensive, cell instead is what the flag exists to prevent.
    """
    return [
        entry
        for entry in skips
        if not any(
            cell[:3] == entry[:3] and (entry[3] is None or entry[3] == cell[3]) for cell in cells
        )
    ]


# One `--cell-flag` entry (gh-ocannl-1273): `selector` is None for every OCANNL cell, or a
# (workload, backend, variant, precision) tuple in which None matches anything.
CellFlag = collections.namedtuple("CellFlag", "selector key value")


def sweep_owned_keys():
    """The configuration keys the sweep sets on an OCANNL cell's command line itself, derived from
    the argument builder: backend, the regime's profile, the variant's own flags. A per-cell flag
    naming one would leave the cell with two arguments for one key."""
    return frozenset(
        key
        for backend in SWEEP_BACKENDS
        for regime in REGIMES
        for variant in SWEEP_VARIANTS
        for key in cmdline_settings(ocannl_cell_args(backend, regime, variant))
    )


def cell_flag_arg(text):
    """`--cell-flag [WORKLOAD/BACKEND/VARIANT[/PRECISION]:]KEY=VALUE` as an `CellFlag`.

    The cell passes `--ocannl_<key>=<value>` on its command line. The optional selector scopes the flag
    to the OCANNL cells it names, `*` matching anything in its position and a missing PRECISION
    every precision -- `*/*/tuned:tune_inline_flips=16` reaches only the tuned cells. The key must
    be one `ocannl_config.reference` documents and not one the sweep sets itself; a misspelt key
    would otherwise reach the runner as an argument nothing reads, and the sweep would report
    cells measured under a setting they never had. An empty value is refused for the same reason:
    OCANNL reads it as unset.
    """
    setting, eq, value = text.partition("=")
    selector_text, colon, key = setting.rpartition(":")
    if not eq or not key:
        raise argparse.ArgumentTypeError(
            f"--cell-flag takes [WORKLOAD/BACKEND/VARIANT[/PRECISION]:]KEY=VALUE (got {text!r})"
        )
    if key not in config_reference()[0]:
        raise argparse.ArgumentTypeError(
            f"--cell-flag key {key!r} is not a configuration key {CONFIG_REFERENCE.name} "
            "documents (spell it as there, without the `ocannl_` prefix)"
        )
    if key in sweep_owned_keys():
        raise argparse.ArgumentTypeError(
            f"--cell-flag cannot set {key!r}: the sweep sets it on every cell it applies to "
            "(the regime is --profile, the backend is --gpu)"
        )
    if value == "":
        raise argparse.ArgumentTypeError(
            f"--cell-flag {key}= has an empty value, which OCANNL reads as unset"
        )
    selector = None
    if colon:
        parts = selector_text.split("/")
        if len(parts) not in (3, 4) or not all(parts):
            raise argparse.ArgumentTypeError(
                "--cell-flag selector takes WORKLOAD/BACKEND/VARIANT[/PRECISION], `*` for any "
                f"(got {selector_text!r})"
            )
        parts = [None if p == "*" else p for p in parts] + [None] * (4 - len(parts))
        workload, backend, variant, precision = parts
        if backend is not None and backend not in SWEEP_BACKENDS:
            raise argparse.ArgumentTypeError(
                f"--cell-flag backend must be one of {', '.join(SWEEP_BACKENDS)} or * "
                f"(got {backend!r})"
            )
        if variant is not None and variant not in SWEEP_VARIANTS:
            raise argparse.ArgumentTypeError(
                f"--cell-flag variant must be one of {', '.join(SWEEP_VARIANTS)} or * "
                f"(got {variant!r})"
            )
        if precision not in (None, "f32"):
            precision = precision_spec(precision)
        selector = (workload, backend, variant, precision)
    return CellFlag(selector, key, value)


def flag_text(flag):
    """A `CellFlag` spelled as its `--cell-flag` argument (wildcards as `*`), for a message: the
    operator-supplied parts go through `display_value`."""
    selector = (
        ""
        if flag.selector is None
        else "/".join(display_value(p) if p else "*" for p in flag.selector) + ":"
    )
    return f"{selector}{flag.key}={display_value(flag.value)}"


def flag_applies(flag, cell):
    """Whether an `CellFlag` reaches a (workload, backend, variant, precision) cell."""
    return flag.selector is None or all(s is None or s == c for s, c in zip(flag.selector, cell))


# Per-cell default OCANNL search budgets, in seconds (`tune_call_budget_seconds`), keyed by
# (workload, backend, variant, regime) (gh-ocannl-2430).
#
# `cifar_resnet/metal/tuned/approximate` hit the 3,600 s cell cap on 2026-10-30 and again on
# 2026-11-20 on m4-max (`exact` took 3,155-3,276 s across its two placement arms, while
# `approximate` adds Winograd's transformed sites and `tune_inline_flips=2`, doubling the
# searches to four). A 1,800 s call budget bounds the whole `Train.tune_placements` call
# (~450 s per search across both arms and both flips) inside the ResNet sweeps'
# `--cell-timeout 3600` (each pass has ~336 s measured non-search overhead on m4-max, up to
# 600 s when the dominant-kernel instrument hits its cap; like uncapped `exact`, the cell
# requires `--cell-timeout 3600` rather than the 1,800 s default cap). Uncapped `exact` needs
# ~1,575 s/arm to reach the `F_split` seeds at the end of `phase=seeds` (79.8 ms), so even a
# 2,700 s budget (~675 s/search) still cuts before `F_split` while spending +15 min of every
# exclusive window and shrinking worst-case headroom under 3,600 s; the budgeted row reports
# ~160.6 ms on m4-max and is therefore budget-bounded and not comparable with uncapped `exact`.
#
# Applied as `--ocannl_tune_call_budget_seconds=<seconds>` when the measured checkout's
# `ocannl_config.reference` supports `tune_call_budget_seconds` and no operator `--cell-flag`
# already sets `tune_call_budget_seconds` for that cell (pass `=0` to run uncapped), and
# recorded in `ocannl_flags`, the variant column and `ambient_ocannl_shadowed` like any other
# per-cell flag.
CELL_SEARCH_BUDGETS_S = {
    ("cifar_resnet", "metal", "tuned", "approximate"): 1800,
}


def cell_search_budget(cell, regime, budgets=None):
    """Built-in `tune_call_budget_seconds` default for `(cell, regime)`, or None.

    `cell` is `(workload, backend, variant, precision)`; budgets apply across precisions, keyed
    by `(workload, backend, variant, regime)`.
    """
    if regime is None:
        return None
    budgets = CELL_SEARCH_BUDGETS_S if budgets is None else budgets
    workload, backend, variant, _precision = cell
    return budgets.get((workload, backend, variant, regime))


def cell_flags(flags, cell, regime=None, budgets=None):
    """The `(key, value)` settings given to one cell: any built-in search budget from
    `CELL_SEARCH_BUDGETS_S` supported by the measured checkout and not overridden by an operator
    `--cell-flag`, followed by the operator's `--cell-flag` entries in command-line order. Two
    operator entries setting one key on one cell are refused before the sweep starts
    (`flag_problems`), so here each key occurs once."""
    operator = [(f.key, f.value) for f in flags if flag_applies(f, cell)]
    budget = cell_search_budget(cell, regime, budgets=budgets)
    if (
        budget is not None
        and "tune_call_budget_seconds" in config_reference()[0]
        and not any(k == "tune_call_budget_seconds" for k, _ in operator)
    ):
        return [("tune_call_budget_seconds", f"{budget:g}"), *operator]
    return operator


def flag_problems(flags, cells):
    """Why the `--cell-flag` entries cannot be dispatched over `cells` -- the cells the sweep runs,
    skipped ones excluded -- as messages; empty when they can. An entry whose selector names no
    such cell is a typo, a stale command line or a cell also skipped, refused like an unmatched
    `--skip-cell`; two entries setting one key on the same cell leave
    which one applies to the order of the command line, so they are refused too."""
    problems = [
        f"--cell-flag {flag_text(f)} names no OCANNL cell this sweep runs"
        for f in flags
        if not any(flag_applies(f, cell) for cell in cells)
    ]
    for cell in sorted(cells, key=lambda c: tuple(map(str, c))):
        keys = collections.Counter(f.key for f in flags if flag_applies(f, cell))
        problems += [
            f"--cell-flag sets {key} {n} times on {'/'.join(map(display_value, cell))}"
            for key, n in sorted(keys.items())
            if n > 1
        ]
    return problems


def shadowing_warning(ambient, cells, regimes, flags):
    """The once-per-sweep warning for the ambient OCANNL_* variables some cell's own command line
    will outrank (`shadowed_ambient`), or None when there are none: said before the first cell
    runs, since the sweep may run for hours before a report would say it."""
    outranked = collections.defaultdict(set)
    for cell in cells:
        workload, backend, variant, _ = cell
        for regime in regimes:
            args = ocannl_cell_args(
                backend, regime, variant, cell_flags(flags, cell, regime=regime)
            )
            for var, by in shadowed_ambient(ambient, args).items():
                outranked[var].add(by)
    if not outranked:
        return None
    return (
        "WARNING: ambient OCANNL_* variables a cell's own command line outranks -- they do not "
        "apply in those cells, whose rows record them under `ambient_ocannl_shadowed`: "
        + "; ".join(
            f"{var} (by {', '.join(sorted(map(display_arg, by)))})"
            for var, by in sorted(outranked.items())
        )
    )


def cell_name(variant, precision):
    """Display name of an OCANNL cell's (scheduling, precision) pair.

    f32 cells keep their bare variant name, so the labels and reports of an f32-only matrix are
    unchanged; a reduced-precision cell is named by the product, e.g. `tuned/bf16`.
    """
    return variant if precision == "f32" else f"{variant}/{precision}"


def rendered_variant(result):
    """The variant as the report names it — with the search's pool size when one was chosen.

    A beam row's compile cost is a search cost, and the search's candidate pool changes it by a
    factor of three or four, so `beam` alone gives a historical row measured with tinygrad's
    upstream default, while `beam P=0` is the fleet default's no-pool serial search and `beam P=4`
    a four-worker one.  Keeping the pool in the row distinguishes old results whose
    `beam_parallel` is absent from results produced under the pinned default (gh-ocannl-760,
    gh-ocannl-843).
    """
    variant = result["variant"] + ocannl_flags_note(result.get("ocannl_flags") or [])
    parallel = result.get("beam_parallel")
    return variant if parallel is None else f"{variant} P={parallel}"


def precision_base(precision):
    """The storage precision a cell computes in, without a gate-leg suffix."""
    return precision.split("-", 1)[0]


def precision_rank(precision):
    base = precision_base(precision)
    rank = (
        PRECISION_ORDER.index(base) if base in PRECISION_ORDER else len(PRECISION_ORDER)
    )
    # A gate leg sorts right after the plain cell of the same storage precision: it is a variant
    # of how that precision's optimizer step is gated, not a precision of its own.
    return rank * 10 + (0 if precision == base else 1)


def parity_tol(precision, regime="exact"):
    """The parity envelope a cell is gated at: its storage precision's, or the approximate regime's.

    The approximate envelope is the loosest, so a reduced-precision approximate cell is gated at
    it too -- the max is the contract, should a precision envelope ever be the looser one.
    """
    tol = PARITY_TOL_PRECISION.get(precision_base(precision), PARITY_TOL)
    return max(tol, PARITY_TOL_APPROX) if regime == "approximate" else tol


def regime_of(result):
    """The numerics regime a row was measured and gated in; rows predating the column are exact."""
    return result.get("regime", "exact")


def regime_label(regime):
    """The cell-label suffix naming a non-exact regime.

    Exact labels are unchanged, so an exact-only matrix's labels and reports read as they always
    did; an approximate cell is `default [approximate]`, in the label as in the failure list.
    """
    return "" if regime == "exact" else f" [{regime}]"


def ocannl_regime_args(regime):
    """The flags an OCANNL cell is dispatched with for its regime: the profile IS the regime.

    The exact regime passes no profile rather than `--ocannl_profile=performance`, so the exact
    cells keep measuring what they always measured -- the `tuned` variant's search is the runner's
    (BENCH_TUNE), not a profile's. A commandline-picked profile outranks the benchmark config file
    and the environment, which is what lets the same process tree run both regimes.
    """
    return [] if regime == "exact" else [f"--ocannl_profile={regime}"]


def ocannl_variant_args(variant):
    """The flags an OCANNL cell is dispatched with for its variant.

    A tuned cell writes the tuner's progress lines (`autotune_progress`, gh-ocannl-1061): a search
    pass can run for hours, and one killed at the cap otherwise leaves no record of how far it got
    or where its time went -- the arms and flips it finished, the candidates tried of each phase's
    total, compile against timing seconds. They are cheap (unlike `autotune_log`, they add no work
    to the search, so the pass's `compile_s` is unaffected) and go to stderr, which the cell log
    keeps as the cell runs. The replay pass carries the flag too; its lines say it replayed.
    """
    return ["--ocannl_autotune_progress=true"] if variant == "tuned" else []


# OCANNL's configuration reference (gh-ocannl-1273): every key, as a commented-out `#key=` line,
# and each built-in profile's payload quoted verbatim between BEGIN/END markers.
# `test/operations/test_config_consistency` holds both to the library (the keys to
# `Utils.known_config_keys`, the quotes to the embedded payloads), so reading them here is reading
# the library's own lists, not keeping a second copy.
CONFIG_REFERENCE = ROOT / "ocannl_config.reference"
_REFERENCE_SETTING_RE = re.compile(r"#([a-z0-9_]+)=")
_REFERENCE_PAYLOAD_RE = re.compile(r"# --- (BEGIN|END) PROFILE PAYLOAD (\S+) ---")


@functools.lru_cache(maxsize=None)
def config_reference(path=CONFIG_REFERENCE):
    """`(keys, payloads)` as `ocannl_config.reference` states them: the known configuration keys,
    and `{profile name: the keys its payload sets}`.

    A setting is spelled `#key=` with no space after the `#`; prose comments and the quoted payload
    lines use `# `, which is how `test_config_consistency` tells them apart too. A payload line is
    the quoted text with its `# ` prefix removed -- an ordinary config line, so a key is whatever
    precedes the `=` of a line that is not itself a comment.
    """
    keys, payloads, current = set(), {}, None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        mark = _REFERENCE_PAYLOAD_RE.fullmatch(line)
        if mark:
            current = mark.group(2) if mark.group(1) == "BEGIN" else None
            if current is not None:
                payloads[current] = set()
        elif current is not None:
            text = line[1:].strip() if line.startswith("#") else line
            if text and not text.startswith("#") and "=" in text:
                payloads[current].add(text.split("=", 1)[0].strip())
        else:
            setting = _REFERENCE_SETTING_RE.match(line)
            if setting:
                keys.add(setting.group(1))
    return frozenset(keys), {name: frozenset(ks) for name, ks in payloads.items()}


def profile_payload_keys(profile):
    """The keys the named built-in profile's payload sets (`Utils.profile_payloads`' own list)."""
    payloads = config_reference()[1]
    if profile not in payloads:
        raise ValueError(
            f"{CONFIG_REFERENCE.name} quotes no payload for the profile {profile!r} "
            f"(it quotes {', '.join(sorted(payloads))})"
        )
    return payloads[profile]


# The qualified commandline spelling OCANNL reads a setting from (`Utils.read_cmdline_var`).
CLI_SETTING_PREFIX = "--ocannl_"


def ocannl_arg(key, value):
    """A setting as an OCANNL commandline argument."""
    return CLI_SETTING_PREFIX + key + "=" + value


def ocannl_cell_args(backend, regime, variant, flags=()):
    """Everything after the executable on an OCANNL cell's command line.

    The sweep's own flags (backend, regime, variant), then the operator's per-cell `--cell-flag`
    settings in the order given (gh-ocannl-1273). A commandline key outranks every other source,
    the regime's profile included, so a flag here is what the cell runs with -- which is why the
    sweep's own keys are refused as flags (`SWEEP_OWNED_KEYS`) rather than left to whichever
    duplicate OCANNL's argv scan happens to meet first.
    """
    return [
        f"--ocannl_backend={backend}",
        *ocannl_regime_args(regime),
        *ocannl_variant_args(variant),
        *(ocannl_arg(key, value) for key, value in flags),
    ]


def cmdline_settings(argv):
    """`{key: argument}` for each `--ocannl_<key>=<value>` argument in `argv`, the first one of a
    key winning, as in OCANNL's own scan of its commandline (`Utils.read_cmdline_var`)."""
    settings = {}
    for arg in argv:
        if arg.startswith(CLI_SETTING_PREFIX) and "=" in arg:
            settings.setdefault(arg[len(CLI_SETTING_PREFIX) :].split("=", 1)[0], arg)
    return settings


def shadowed_ambient(ambient, argv):
    """Each ambient OCANNL_* variable a cell's own commandline outranks, mapped to the argument
    that outranks it (gh-ocannl-1273).

    OCANNL resolves a key from, in order: the commandline, the payload of a profile picked on the
    commandline, the environment (`Utils.resolve_config_value`). So in a cell dispatched with
    `--ocannl_profile=approximate`, an ambient OCANNL_TUNE_INLINE_FLIPS=16 loses to the payload's
    `tune_inline_flips=2`, and one the cell sets itself (`--ocannl_backend=...`, a per-cell flag)
    loses to that argument. Such a variable is still in the environment the cell inherited, which
    `ambient_ocannl_env` records, but it did not apply there, and the row says so. A variable
    OCANNL never reads under that spelling (it reads `OCANNL_` + the upper-cased key) or holding
    an empty value (unset, to OCANNL) has nothing to be outranked and is left out.

    A prediction: the runner reports where each inherited key actually resolved
    (`ambient_ocannl_resolved`), and `shadowing_check` fails a row it contradicts (gh-ocannl-1337).
    """
    settings = cmdline_settings(argv)
    profile_arg = settings.get("profile")
    profile = profile_arg.split("=", 1)[1].strip().lower() if profile_arg else ""
    payload = profile_payload_keys(profile) if profile else frozenset()
    shadowed = {}
    for var, value in sorted(ambient.items()):
        key = var[len("OCANNL_") :].lower()
        if var != "OCANNL_" + key.upper() or value == "":
            continue
        by = settings.get(key) or (profile_arg if key in payload else None)
        if by:
            shadowed[var] = by
    return shadowed


def ocannl_cell(model, backend, regime, variant, flags, ambient):
    """An OCANNL cell's command line, and what its row and failure record state about it: the
    per-cell flags it was given (`ocannl_flags`, as passed) and the ambient variables its command
    line outranks (`ambient_ocannl_shadowed`, see `shadowed_ambient`)."""
    args = ocannl_cell_args(backend, regime, variant, flags)
    stamp = {
        "ocannl_flags": [ocannl_arg(key, value) for key, value in flags],
        "ambient_ocannl_shadowed": shadowed_ambient(ambient, args),
    }
    return [str(ocannl_exe(model)), *args], stamp


def predicted_source(var, by):
    """The source OCANNL should report for the inherited variable `var` that a stamp names as
    outranked by the argument `by`, in `Utils.config_source_label`'s spelling: `commandline` when
    `by` sets the variable's own key, the profile's label when it is the profile argument whose
    payload sets it."""
    key = var[len("OCANNL_") :].lower()
    arg_key, _, value = by[len(CLI_SETTING_PREFIX) :].partition("=")
    if arg_key == key:
        return "commandline"
    return f"profile '{value.strip().lower()}' via the commandline"


def shadowing_mismatches(predicted, observed):
    """Where a cell's `ambient_ocannl_shadowed` stamp disagrees with its runner's
    `ambient_ocannl_resolved` (gh-ocannl-1337), as `{variable: what disagrees}`: empty when they
    agree, None when either side is missing (a runner predating the field, a non-OCANNL row).

    The stamp is a prediction, made from the argv the sweep built and the profile payload's key
    list as `ocannl_config.reference` quotes it (`shadowed_ambient`); the runner's record is where
    each inherited key actually resolved from in the process that ran. Every variable the runner
    reports is predicted to resolve from the environment, unless the stamp names it outranked, and
    then from the outranking argument (`predicted_source`). A variable the stamp names that the
    runner does not report inheriting is a mismatch too: the stamp accounts for a setting the
    process never read. A variable on neither side -- one OCANNL does not read as a key (a
    reserved `OCANNL_TOOL_*`, an unknown key), or a blank one -- makes no claim either way.
    Compared by key, not by spelling, since a case-insensitive environment can hand the runner a
    name spelt otherwise than the sweep read it.
    """
    if predicted is None or observed is None:
        return None
    stamped = {var[len("OCANNL_") :].lower(): (var, by) for var, by in predicted.items()}
    found = {}
    seen = set()
    for var, entry in sorted(observed.items()):
        key = entry.get("key", var[len("OCANNL_") :].lower())
        seen.add(key)
        claim = stamped.get(key)
        expected = predicted_source(*claim) if claim else "environment"
        source = entry.get("source", "?")
        if source != expected:
            said = f"stamped outranked by {display_arg(claim[1])}" if claim else "stamped applied"
            found[display_value(var)] = f"{said}, but the runner resolved it from {source}"
    for key, (var, by) in sorted(stamped.items()):
        if key not in seen:
            found[display_value(var)] = (
                f"stamped outranked by {display_arg(by)}, but the runner inherited no such setting"
            )
    return found


def shadowing_mismatch_note(mismatches):
    """`shadowing_mismatches` as one line of text, or None when there is nothing to say."""
    if not mismatches:
        return None
    return "; ".join(f"{var} {what}" for var, what in sorted(mismatches.items()))


def display_arg(arg):
    """An OCANNL commandline argument as a message shows it: its value through `display_value`."""
    key, eq, value = arg.partition("=")
    return key + eq + display_value(value) if eq else display_value(arg)


def ocannl_flags_note(flag_args):
    """The per-cell flags as a cell label and the report's variant column show them, e.g.
    ` +tune_inline_flips=16`: in the label as well as the row, because a failure has only the
    label. Values go through `display_value`."""
    notes = []
    for arg in flag_args:
        key, _, value = arg[len(CLI_SETTING_PREFIX) :].partition("=")
        notes.append(f" +{key}={display_value(value)}")
    return "".join(notes)


def ocannl_cache_dir(argv, env):
    """The schedule cache an OCANNL cell reads and writes, as the failure guidance names it.

    `autotune_cache_dir` comes from the cell's command line (a `--cell-flag`), else the
    environment, else the built-in `autotune_cache` under the cell's working directory -- no
    profile payload sets the key and benchmarks/ocannl_config does not (`test_orchestrate` pins
    both), so nothing else stands between those sources and the default.
    """
    arg = cmdline_settings(argv).get("autotune_cache_dir")
    if arg:
        return display_value(arg.split("=", 1)[1])
    value = env.get("OCANNL_AUTOTUNE_CACHE_DIR")
    return display_value(value) if value else "autotune_cache/"


def torch_regime_args(regime):
    """The flags the torch runner takes for its regime; its exact arm is its default."""
    return [] if regime == "exact" else ["--regime", regime]


def tinygrad_regime(regimes):
    """The regime tinygrad's one cell stands in.

    tinygrad has no exact pin -- its default reassociates freely -- so it is the counterpart of the
    approximate regime whenever a sweep has one, and the exact-gated row it always was otherwise.
    """
    return "approximate" if "approximate" in regimes else "exact"


def runner_regime(result):
    """The regime a runner's own process reports having run in, or None for a runner predating it.

    OCANNL names the profile it resolved (`profile`, null for none -- and a `reproducible` or
    `performance` profile is still the exact regime); the torch runner names the regime it was
    asked for (`runner_regime`, a key distinct from the sweep's `regime` stamp so the stamp
    cannot mask it).
    """
    if result.get("framework") == "ocannl":
        if "profile" not in result:
            return None
        return "approximate" if result["profile"] == "approximate" else "exact"
    return result.get("runner_regime")


def regime_knob_leaks(result, regime=None, ocannl_flags=None):
    """The approximate-payload keys an OCANNL row resolved from a source its regime does not own.

    None when the runner did not report them. The regime is the resolution of those keys, not the
    profile's name (Codex P1 on PR #661): `exact` means every one of them at its built-in default
    -- the sweep passed no profile, and nothing else may have set one, an ambient
    OCANNL_TF32_MATMULS=true included -- and `approximate` means every one of them from the
    approximate profile, so an explicit override beside the profile is neither regime. The runner
    derives the key list from the payload itself, so a rewrite gate joining the profile is gated
    here without a second list. A sweep under another profile (`reproducible` pins these keys to
    exact values, from the profile) is thereby not an exact-regime sweep: the row says which key
    came from where, and the remedy is to run without it.

    The one override that is not a leak is a per-cell `--cell-flag` (gh-ocannl-1273): the runner
    reports the key from the commandline at exactly the value the row's `ocannl_flags` records
    the sweep passing, so the operator asked for it, and the row's variant names it in the report
    (`ocannl_flags_note`) where the number is read.

    A checkpoint carries the same `regime_knobs` (gh-ocannl-1297) but neither the sweep's `regime`
    stamp nor the cell's `ocannl_flags`, so `saved_loss_parity` passes both: `regime` and
    `ocannl_flags` stand in for the record's own when given.
    """
    knobs = result.get("regime_knobs")
    if knobs is None:
        return None
    regime = regime or regime_of(result)
    if ocannl_flags is None:
        ocannl_flags = result.get("ocannl_flags")
    declared = cmdline_settings(ocannl_flags or [])
    leaks = {}
    for key, knob in sorted(knobs.items()):
        source = knob.get("source", "?")
        if (
            source == "commandline"
            and "value" in knob
            and declared.get(key) == ocannl_arg(key, knob["value"])
        ):
            continue
        owned = (
            source == "default"
            if regime == "exact"
            else source.startswith("profile 'approximate'")
        )
        if not owned:
            # The value is whatever the process resolved -- an ambient variable's, say -- so it
            # is shown as an operator-supplied value is.
            value = display_value(str(knob["value"])) if "value" in knob else "?"
            leaks[key] = f"{key}={value} ({source})"
    return leaks


def regime_check(results):
    """Rows whose runner reports a regime other than the one the sweep dispatched (gh-ocannl-719).

    The row's `regime` is what the sweep asked for; the runner says what its process resolved,
    as the profile it picked and as where each of the profile's keys resolved from
    (`regime_knob_leaks`). A mismatch is a cell that ran under flags its regime does not own --
    an ambient OCANNL_PROFILE or OCANNL_TF32_MATMULS the process read, a config file picking a
    profile the commandline was expected to override -- and is labelled as a regime it did not
    run in, which no parity gate catches (an exact cell passes the approximate envelope too).
    `regime_mismatch` says what ran, in words the report prints. Rows from a runner predating
    the fields are not checked.
    """
    mismatched = []
    for r in results:
        actual = runner_regime(r)
        if actual is None:
            continue
        leaks = regime_knob_leaks(r)
        if actual != regime_of(r):
            r["regime_mismatch"] = actual
        elif leaks:
            r["regime_mismatch"] = f"{actual} but " + ", ".join(leaks.values())
        else:
            continue
        mismatched.append(r)
    return mismatched


def shadowing_check(results):
    """Rows whose `ambient_ocannl_shadowed` stamp the runner's own record contradicts
    (`shadowing_mismatches`, gh-ocannl-1337). The stamp is what the report's outranked-variables
    header line and a reader of results.jsonl take as the account of which inherited settings did
    not apply in a cell; a wrong one misattributes the configuration a number was measured under.
    `shadowing_mismatch` says which variable and how, in words the run log prints. Rows from a
    runner predating the record are not checked.
    """
    mismatched = []
    for r in results:
        note = shadowing_mismatch_note(
            shadowing_mismatches(r.get("ambient_ocannl_shadowed"), r.get("ambient_ocannl_resolved"))
        )
        if note:
            r["shadowing_mismatch"] = note
            mismatched.append(r)
    return mismatched


def precision_check(results):
    """Rows whose run contradicts the row's precision label, in any framework.

    The row's `precision` is what the sweep labels it with (f32 for every torch and tinygrad cell,
    the dispatched precision for an OCANNL one); each runner reports what its run actually used,
    read back from the run rather than echoed from a flag:

    - torch and tinygrad: what the run's tensors were (`effective_precision`, from the parameter
      and floating input dtypes); torch also whether autocast was on inside the step
      (gh-ocannl-1208), tinygrad the default float in force (`default_float`, gh-ocannl-1262) --
      the dtype of every float it creates without a stated one;
    - OCANNL: the storage precision its model body was compiled at (`storage_precision`, read off
      the logits node; gh-ocannl-1262), which a `BENCH_PRECISION` the runner ignored leaves at f32.

    A label the run contradicts -- a weight cast on load, an autocast context, a requested
    precision the runner did not apply -- is a number quoted at a precision it was not measured
    at, and the parity reference is such a row too. `precision_mismatch` says what ran, in words
    the report prints. A field a row does not carry (a runner predating it) is not checked; an
    autocast state torch could not read (None) is not a mismatch, and the row's `autocast` says it
    is unknown.
    """
    mismatched = []
    for r in results:
        base = precision_base(r.get("precision", "f32"))
        found = []
        ran = r.get("effective_precision")
        if ran is not None and ran != base:
            found.append(f"{ran} tensors")
        default_float = r.get("default_float")
        if default_float is not None and PRECISION_LABELS.get(default_float, default_float) != base:
            found.append(f"default float {default_float}")
        storage = r.get("storage_precision")
        if storage is not None and storage != base:
            found.append(f"{storage} storage")
        autocast = r.get("autocast")
        if autocast and autocast.get("enabled"):
            found.append(f"autocast to {autocast.get('dtype')}")
        if found:
            r["precision_mismatch"] = ", ".join(found)
            mismatched.append(r)
    return mismatched


def tensor_precision_note(result):
    """One line of what a torch row's run computed in, for the report's reference line."""
    if result.get("effective_precision") is None:
        return "tensor precision not reported by its runner"
    inputs = ", ".join(f"{role} {dtype}" for role, dtype in result.get("input_dtypes", {}).items())
    autocast = result.get("autocast")
    autocast_text = (
        "autocast unknown"
        if autocast is None
        else f"autocast to {autocast.get('dtype')}" if autocast.get("enabled") else "autocast off"
    )
    return (
        f"params {', '.join(result.get('param_dtypes', []))}; inputs {inputs}; {autocast_text}"
    )


def precision_spec(spec):
    """--precision argument: a storage precision, or one of the f16 gate-cost legs."""
    if spec in ("bf16", "f16") or spec in GATE_LEG_ENV or GATED_RE.match(spec):
        return spec
    raise argparse.ArgumentTypeError(
        f"unknown precision {spec!r}; expected bf16, f16, f16-static, or f16-gatedN"
    )


def precision_env(precision):
    """The BENCH_* environment a precision cell is dispatched with."""
    env = {"BENCH_PRECISION": precision_base(precision)}
    env.update(GATE_LEG_ENV.get(precision, {}))
    gated = GATED_RE.match(precision)
    if gated:
        env["BENCH_GATE_INTERVAL"] = gated.group(1)
    return env


def ambient_ocannl_env(base):
    """Every OCANNL_* variable the sweep inherited, with its value (gh-ocannl-720).

    `cell_env` passes the operator's environment straight through, so ANY configuration key can
    reach the OCANNL cells from it, while the regime gate (gh-ocannl-719) cross-checks only the
    keys the `approximate` payload owns. `narrow_compute_f32`, `cc_vector_bytes`,
    `cc_backend_arch_flags`, an `autotune_*` outside the payload, and every key added later all
    change what was measured, with nothing in the artifact saying so.

    Recording is deliberately not refusing, and nothing here is filtered out: the sweep
    dispatches `OCANNL_BACKEND` itself, and `OCANNL_AUTOTUNE_LOG` / `OCANNL_AUTOTUNE_CACHE_DIR`
    are documented ways to run one (benchmarks/README.md), so a stripping rule would have to
    guess which of the rest are legitimate -- and the ones worth catching are the keys nobody has
    thought of yet. What the stamp buys is that a reader of the numbers can see the environment
    they were taken in, whatever it was, instead of assuming a clean one.

    The values are recorded VERBATIM, non-UTF-8 bytes included: on POSIX an environment value is
    bytes, which `os.environ` hands over surrogate-escaped, and a provenance record that mangles
    what it records is not one -- `json.dumps` escapes a lone surrogate like any other character
    it cannot spell (`ensure_ascii`), so results.jsonl carries it losslessly and reads back
    identical. Only TEXT rendering cannot hold it, which is `ambient_env_line`'s business.
    """
    return {key: base[key] for key in sorted(base) if key.startswith("OCANNL_")}


def stamp_ambient_env(result, ambient):
    """Record on an OCANNL row the ambient OCANNL_* environment its cell was dispatched with.

    OCANNL rows only: the torch and tinygrad runners read none of these, and a row that carried
    them would invite reading a torch number as though the variables had reached it. A copy, not
    the collected dict itself, so one mapping cannot end up shared by every row of the sweep.

    This is what the cell INHERITED, the same for every row of the sweep, not what applied: the
    variables its own command line outranks -- a key the regime's profile sets, a per-cell flag's
    key -- are named beside it, per row, under `ambient_ocannl_shadowed` (`ocannl_cell`,
    gh-ocannl-1273).
    """
    if result.get("framework") == "ocannl":
        result["ambient_ocannl_env"] = dict(ambient)
    return result


def cell_env(base, fixture, variant, precision):
    """The environment an OCANNL cell is dispatched with."""
    env = dict(
        base,
        BENCH_FIXTURE=str(fixture),
        BENCH_TUNE="1" if variant == "tuned" else "0",
        BENCH_MATERIALIZE="1" if variant == "materialized" else "0",
        # A gate leg carries its own BENCH_* flags; clear the others so a stray value from the
        # caller's environment cannot leak into a cell.
        BENCH_STATIC_SCALE="0",
        BENCH_GATE_INTERVAL="0",
    )
    if precision_base(precision) != "f16":
        # BENCH_LOSS_SCALE applies only to f16 loss scaling; clear an inherited override on
        # non-f16 cells so f32-only runners (bench_conv) do not reject orchestrated sweeps
        # launched with BENCH_LOSS_SCALE for another workload's f16 leg (gh-ocannl-2519).
        env["BENCH_LOSS_SCALE"] = ""
    # Applied after, not as keywords: a gate leg's flags collide with the cleared defaults above
    # and dict() rejects duplicate keywords.
    env.update(precision_env(precision))
    return env


def available_precisions(model, mode, requested):
    """The precisions a workload's OCANNL cells run at (f32 first, then each requested one it can
    express), and `(precision, reason)` for each requested one it cannot."""
    precisions, unavailable = ["f32"], []
    for precision in requested:
        reason = precision_unavailable(model, mode, precision)
        if reason:
            unavailable.append((precision, reason))
        else:
            precisions.append(precision)
    return precisions, unavailable


def precision_unavailable(model, mode, precision):
    """Why this workload cannot express this precision cell, or None if it can.

    An unavailable cell is reported (in the run log and the report) instead of quietly not being
    run: an empty row and an unrun row are otherwise indistinguishable (gh-ocannl-551).
    """
    if model not in PRECISION_MODELS:
        # The model is the fixture's own metadata, shown as any fixture-supplied string is.
        return f"the {display_value(model)} runner has no BENCH_PRECISION support"
    if (precision in GATE_LEG_ENV or GATED_RE.match(precision)) and mode != "train":
        return (
            "gate-cost legs measure the optimizer's loss-scaling gate; this workload is "
            "forward-only (mode: infer)"
        )
    return None


def ocannl_exe(model):
    return ROOT / f"_build/default/benchmarks/runners/ocannl/bench_{model}.exe"


def _group_observation(proc, allow_zombie_gone=False):
    return proc.observe(allow_zombie_gone=allow_zombie_gone)


# What a failure note says when a cell's group was not proven gone after SIGKILL: one phrase per
# observation, and the only spelling `group_unproven` reads.
_REMAINING_NOTES = {
    cell_group.SURVIVORS: "A MEMBER SURVIVED SIGKILL",
    cell_group.UNKNOWN: "GROUP LIVENESS IS UNKNOWN AFTER SIGKILL",
}


def _remaining_note(observation):
    return _REMAINING_NOTES.get(observation, _REMAINING_NOTES[cell_group.UNKNOWN])


def group_unproven(note):
    """Whether a `run_cell` failure note says the cell's process group was not proven gone.

    `run_cell` records such a cell and returns, which is the matrix's policy: the sweep goes on and
    the note says which later rows to disbelieve. A focused driver that would rather stop than time
    the next cell beside a survivor (gh1181_cells.py, gh675_cells.py) asks this of the note.
    """
    return note is not None and any(phrase in note for phrase in _REMAINING_NOTES.values())


def kill_cell_group(proc):
    """Apply the shared TERM/KILL/reap mechanism and return its output and observation."""
    result = cell_group.terminate(
        proc,
        CELL_KILL_GRACE_S,
        observe=lambda allow_zombie_gone: _group_observation(proc, allow_zombie_gone),
    )
    out = result.stdout
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    return out or "", result.observation


_cancellation = cell_group.CancellationDeferral(
    "orchestrate",
    cleanup_message="the subprocess it was running, and its process group, were killed first",
)


def install_termination_handler():
    """Make a SIGTERM to the sweep reach the cell the sweep is running (gh-ocannl-760 review).

    The same `start_new_session` that lets the cap reach a cell's descendants detaches them from
    the sweep's own signals, and Python's default SIGTERM action exits the interpreter without
    unwinding — so a job cancellation, a scheduler's time limit or a plain `kill` on the sweep
    would leave the runner and its whole worker pool orphaned, holding the GPU, with nobody left
    to reap them. The handler turns the signal into an ordinary exception, which is all `run_cell`
    needs: its `except BaseException` already kills the group and re-raises.

    Installed from `main` rather than at import, since a process that merely imports this module
    (the unit tests, a notebook) has its own idea of what SIGTERM should mean.
    """

    _cancellation.install()


# Where a cancellation must not land, and the signal that tried to. Two such stretches, and they
# fail the same way — a cell left alive on the GPU with the sweep gone (gh-ocannl-760 review):
#
#   - between `_execute_child` starting a cell and `Popen` returning it, no name refers to the new
#     process, so an exception raised there unwinds past a cleanup that has nothing to clean;
#   - inside the kill itself, a signal raises out of the `except` clause that was doing the
#     killing — and a sibling `except BaseException` does not catch what another `except` clause
#     raises — so the escalation stops halfway and the group survives the sweep.
#
# The handlers therefore DEFER inside these stretches rather than raise, and the outermost one
# re-raises on the way out: by then the cell is bound and its group is dead, which is the state a
# cancellation wanted in the first place. What this must NOT do is block the signals with
# `pthread_sigmask`: the mask is inherited across fork/exec, so every cell would start with
# SIGTERM blocked — the graceful phase of its own kill would do nothing, every cap would cost the
# full grace before SIGKILL (measured: 1.0 s to 11.5 s per killed cell), and no runner would ever
# get to flush. `CancellationDeferral` owns this state machine for both benchmark drivers; the
# constructor argument above keeps the orchestrator's more specific successful-cleanup message.


def run_supporting(cmd, cwd=None, env=None, capture_output=False, check=False, timeout=None):
    """A subprocess the sweep runs for ITSELF — a build, a device probe — in its own group.

    Same discipline as a cell, for the same reason: `dune build` forks compilers, the probes
    import frameworks that spawn helpers, and a cancellation arriving here would otherwise leave
    them running while the sweep exits (gh-ocannl-760 review). `subprocess.run` kills its direct
    child on an exception but knows nothing of that child's own children; the group does.

    Returns the `CompletedProcess` that `subprocess.run` would have.
    """
    with _cancellation.deferring():
        return _run_supporting(cmd, cwd, env, capture_output, check, timeout)


def _run_supporting(cmd, cwd, env, capture_output, check, timeout):
    proc = None
    try:
        # The same window a cell gets, for the same reason: between `_execute_child` and `Popen`
        # returning there is no name for the new process, so a cancellation there orphans a
        # freshly isolated group (gh-ocannl-760 review).
        proc = cell_group.spawn(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            text=capture_output,
        )
        with _cancellation.cancellable():
            out, err = proc.communicate(timeout=timeout)
    except BaseException:
        if proc is not None:
            _, remaining = kill_cell_group(proc)
            if remaining is not cell_group.GONE:
                # The other exit from this function, and the same survivor. Here the sweep is
                # already leaving, so there is nothing to stop — but the operator is about to be
                # told the group was killed, and it was not: a cancellation that reports a clean
                # exit over a process still holding the device is how the next run gets measured
                # against it (gh-ocannl-760 review).
                raise cell_group.CleanupFailed(
                    "orchestrate: a member of the process group of "
                    f"{cmd[0]}: {_remaining_note(remaining)} ({remaining.value}) — clear the "
                    "survivors before re-running anything on this box"
                )
        raise
    initial = _group_observation(proc)
    if initial is not cell_group.GONE:
        # Same reason as a cell's leftover sweep: `communicate` returned because the LEADER
        # exited, and a build's compiler worker or a probe's framework helper can outlive it
        # holding the GPU (gh-ocannl-760 review).
        _, remaining = kill_cell_group(proc)
        if remaining is not cell_group.GONE:
            # And here the sweep DOES stop, where a cell's survivor only fails that cell. This
            # runs before any cell is dispatched, so a member still holding the device would be
            # shared by every row the sweep is about to produce — there is no subset of the
            # results to disbelieve, and a cap cannot bound damage that is already in all of
            # them (gh-ocannl-760 review).
            raise cell_group.CleanupFailed(
                f"orchestrate: {cmd[0]}: {_remaining_note(remaining)} ({remaining.value}). "
                "Every cell of this sweep could be measured against it, so "
                "nothing is dispatched: clear the survivors and re-run."
            )
    else:
        proc.close()
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, out, err)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def run_cell(label, cmd, env=None, cwd=None, timeout=None, on_incomplete=None, on_checkpoint=None):
    """Run one cell; return `(result, failure_note)`.

    `failure_note` is None when the cell produced a result line, and otherwise says what went
    wrong in a form the run's failure list can carry: a plain non-zero exit, or a cell that
    outlived `timeout` and was killed (gh-ocannl-760). `on_incomplete(killed)` is called on every
    path that ends without a result — the cap's kill, an interrupt, and an ordinary failure — and
    is the cell's chance to say, and where it can undo, what a search that stopped midway does to
    the cache it was writing; its sentence is appended to the failure note. `killed` separates the
    two cases, because what is safe to DO about them differs: see `quarantine_tinygrad_cache`.

    A cell that ends without a result may still have checkpointed the work it completed before the
    stage it died in (gh-ocannl-1209; see `last_checkpoint`). On those same paths its last
    checkpoint is summarized into the failure note and handed to `on_checkpoint(checkpoint)`, so
    the caller's failure record can keep the losses -- on an interrupt too, before the
    cancellation propagates. It is never returned as the result: the cell still failed.

    The whole body runs inside one cancellation-deferral window whose only hole is the
    `communicate` wait. Chasing that protection stretch by stretch is how several review rounds
    went — the spawn, then the kill, then the leftover probe, then the assignments between them —
    and the invariant behind all of them is single: from the moment a cell exists until its group
    is dead, a cancellation must not unwind anything, because what it unwinds is left running on
    the GPU with the sweep gone.
    """
    with _cancellation.deferring():
        return _run_cell(label, cmd, env, cwd, timeout, on_incomplete, on_checkpoint)


def run_cell_kept(label, cmd, on_interrupted=None, **kwargs):
    """`run_cell`, plus the last checkpoint a failed cell left: `(result, note, checkpoint)`.

    The one way every sweep driver runs a cell and keeps what a failed one completed
    (gh-ocannl-1234): `checkpoint` is the cell's last checkpoint when it ended without a result
    (`last_checkpoint`), else None, and is what the driver's failure record carries
    (`failure_record`). An interrupted cell raises out of here like out of `run_cell`; it is first
    handed to `on_interrupted(checkpoint)` -- None when it was interrupted before its first
    checkpoint -- since the driver writes nothing else for it before the cancellation propagates,
    and an interrupted cell is a failed one whatever it had completed.
    """
    kept = []
    try:
        result, note = run_cell(label, cmd, on_checkpoint=kept.append, **kwargs)
    except BaseException:
        if on_interrupted:
            on_interrupted(kept[-1] if kept else None)
        raise
    return result, note, (kept[-1] if kept else None)


# The longest a cell log's file name may be, in bytes: below the 255-byte component limit of
# every file system the fleet writes logs to.
CELL_LOG_NAME_MAX = 200


def cell_log_name(label):
    """The file name a cell's log gets under BENCH_CELL_LOG_DIR: the label, sanitized and bounded,
    then a digest of the whole label.

    The digest is what makes the name the label's own. Sanitizing is lossy (`a b` and `a_b` both
    read `a_b`, and a case-folding file system merges `A` and `a`), and every cell opens its log
    with `wb`, so two labels on one name lose the first cell's durable log to the second. The
    sanitized prefix is for the reader and stops at `CELL_LOG_NAME_MAX` bytes: a long fixture
    name -- and a non-ASCII one, which `display_value` spells as `\\uXXXX`, six bytes a character
    -- would otherwise make a name the file system refuses, and the sweep would fall back to a
    temporary log that is deleted.
    """
    name = "".join(c if c.isalnum() or c in "-._" else "_" for c in label)
    digest = hashlib.sha256(label.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    suffix = f"-{digest}.log"
    while len((name + suffix).encode("utf-8", "surrogatepass")) > CELL_LOG_NAME_MAX:
        name = name[:-1]
    return name + suffix


def open_cell_log(label):
    """Where a cell's combined output is written as it runs: `(file, path, temporary)`.

    The cell writes to the file directly -- no pipe, no reader in the sweep -- so what it printed
    is on disk the moment it was printed, and survives a kill of the cell, of the sweep, or of both
    (gh-ocannl-1061: three tuned search passes over a 7200 s cap left 0-byte logs, because the log
    was written from the captured pipe only once the cell was over). A tuned OCANNL cell's progress
    lines (`autotune_progress`) land here, which is what makes a timed-out search's cost readable.
    It also removes a failure mode: a descendant that escapes the kill while holding the output
    can no longer leave the sweep blocked reading a pipe.

    Under BENCH_CELL_LOG_DIR the file is the cell's log; otherwise a temporary file that
    `close_cell_log` deletes. An unwritable log directory is a lost convenience, not a lost sweep:
    the cell runs over a temporary file and the sweep says so.
    """
    if CELL_LOG_DIR:
        try:
            CELL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = CELL_LOG_DIR / cell_log_name(label)
            return open(path, "wb"), path, False
        except OSError as exc:
            print(
                f"!!! {label}: could not write the cell log ({display_value(str(exc))})",
                flush=True,
            )
    fd, name = tempfile.mkstemp(prefix="orchestrate-cell-", suffix=".log")
    return os.fdopen(fd, "wb"), Path(name), True


# What an OCANNL runner writes before each checkpoint of a measurement still in progress
# (gh-ocannl-1209), and its reader: bench_output's, re-exported here for the sweep's callers. The
# golden of test/operations/bench_result_line holds lines the OCaml side built, which test_orchestrate
# feeds back through `last_checkpoint`.
CHECKPOINT_PREFIX = bench_output.CHECKPOINT_PREFIX
last_checkpoint = bench_output.last_checkpoint


def checkpoint_note(checkpoint):
    """One sentence for a failure note: what the cell's last checkpoint kept."""
    stages = checkpoint.get("stages") or {}

    def named(status):
        return ", ".join(k for k, v in stages.items() if v == status) or "none"

    return (
        f"its last checkpoint kept {len(checkpoint.get('losses') or [])} of "
        f"{checkpoint.get('parity_steps')} parity losses (complete: {named('complete')}; "
        f"running: {named('running')}) -- completed loss work, not an accepted result"
    )


def failure_record(
    label, note, ambient, checkpoint=None, provenance=None, regime=None, cell_stamp=None
):
    """One line of partial-failures.jsonl: a failed cell, and what it left behind.

    `regime` is the numerics regime the sweep dispatched the cell in (gh-ocannl-719), null when
    the caller did not state one; the checkpoint names the profile its runner actually resolved,
    so a reader of this file has both sides of `saved_loss_parity` without the sweep's memory.

    A checkpoint (gh-ocannl-1209) names its fixture by path and size and its runner by path, both
    of which a later sweep can reuse for different bytes. So beside it goes `provenance`: the
    fixture stamp results carry (digest, origin, declared boxes), the source identity read before
    dispatch, and the content digest of the executable the checkpoint names, read now, right after
    it ran -- the one identity a `--skip-build` sweep or a dirty tree cannot blur. Under a key of
    its own, leaving the checkpoint as the runner wrote it.

    `cell_stamp` is what an OCANNL cell's row would have said about its own command line
    (`ocannl_cell`): the per-cell flags it was given, and the ambient variables that line
    outranks -- the record otherwise states the inherited environment as though all of it applied.
    Where the checkpoint records where its process resolved each inherited key, the stamp is
    checked against it, and `shadowing_mismatch` names any disagreement (`shadowing_mismatches`).
    """
    record = {"cell": label, "why": note, "regime": regime, "ambient_ocannl_env": ambient}
    record.update(cell_stamp or {})
    # The stamp checked against the runner's own record, where the checkpoint carries one
    # (gh-ocannl-1337): a failed cell's stamp is as much a claim as a row's.
    shadowing = shadowing_mismatch_note(
        shadowing_mismatches(
            (cell_stamp or {}).get("ambient_ocannl_shadowed"),
            (checkpoint or {}).get("ambient_ocannl_resolved"),
        )
    )
    if shadowing:
        record["shadowing_mismatch"] = shadowing
    if checkpoint is not None:
        # The losses a killed cell completed, kept beside the failure and never among the results.
        record["checkpoint"] = checkpoint
        record["provenance"] = dict(
            provenance or {}, executable_sha256=file_sha256(checkpoint.get("executable"))
        )
    return record


def file_sha256(path):
    """The sha256 of a file's bytes, or None when there is no readable file at `path`."""
    if not path:
        return None
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def source_identity(root):
    """The checkout's HEAD and whether tracked files differ from it, as stamped on failure records."""
    revision = run_supporting(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True
    ).stdout.strip()
    dirty = run_supporting(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True
    ).stdout.strip()
    return {"source_revision": revision or None, "source_tracked_changes": bool(dirty)}


def read_cell_log(path):
    """The cell's output so far, as text: read through a handle of its own, so the read shares
    no file offset with a writer that might still be alive."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError as exc:
        return (
            f"(the cell's output could not be read back from {display_value(str(path))}: "
            f"{display_value(str(exc))})\n"
        )


def _run_cell(label, cmd, env, cwd, timeout, on_incomplete, on_checkpoint):
    # Checked before the cell runs. The `!!!` lines below print inside a cell's failure handling,
    # where a refusal would turn a recorded failure into a lost sweep; their notes are the ones the
    # failure record carries, which the end-of-run RUNNER FAILURES lines check.
    print(log_line(f"--- {label}"), flush=True)
    log, log_path, temporary = open_cell_log(label)
    try:
        return _run_logged_cell(
            label, cmd, env, cwd, timeout, on_incomplete, on_checkpoint, log, log_path
        )
    finally:
        # Idempotent: the spawn path closes the sweep's copy as soon as the child has its own.
        log.close()
        if temporary:
            # A survivor of the kill can still hold the file open, which Windows refuses to delete
            # under; a leftover temporary file is not worth failing a cell over.
            with contextlib.suppress(OSError):
                log_path.unlink()


def _run_logged_cell(label, cmd, env, cwd, timeout, on_incomplete, on_checkpoint, log, log_path):
    timed_out = False
    remaining = cell_group.GONE
    cache_note = ""
    proc = None
    try:
        try:
            proc = cell_group.spawn(
                cmd,
                env=env,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        finally:
            # The child holds its own descriptor; the sweep's copy has nothing more to do.
            log.close()
        with _cancellation.cancellable():
            # The wait a cancellation is FOR: here, and only here, a signal should raise at once.
            proc.wait(timeout=timeout or None)
    except subprocess.TimeoutExpired:
        timed_out = True
        _, remaining = kill_cell_group(proc)
        # Before anything fallible: the kill is what tore the cache, so undoing it must not be
        # reachable only through code that can raise first (the optional cell log below writes
        # to an operator-supplied directory, which can be unwritable or full). Losing the sweep to
        # that would leave the partial cache.db in place AND lose the failure record.
        cache_note = (on_incomplete(True) if on_incomplete else "") or ""
    except BaseException:
        # An operator's Ctrl-C reaches the sweep alone once the cell is in its own group, so the
        # cell would keep running (and keep the GPU) after the sweep is gone. Take it with us —
        # and a cell killed here was killed midway just as surely as one over the cap, so the
        # cache it was writing gets the same treatment. Ctrl-C on a wedged beam cell is the
        # likeliest way anyone meets this bug by hand, and a retry over the cache that kill left
        # behind is not the pass it claims to be (gh-ocannl-760 review).
        cleanup_failure = None
        if proc is not None:
            _, outlived = kill_cell_group(proc)
            if outlived is not cell_group.GONE:
                # The one branch that exits rather than records, so this is the operator's
                # only chance to hear it: the cancellation's own message says the cell was
                # killed, and a retry started over a survivor that still holds the device
                # would be measured against it (gh-ocannl-760 review).
                cleanup_failure = cell_group.CleanupFailed(
                    f"{label}: {_remaining_note(outlived)} ({outlived.value}) — clear the "
                    "survivors before re-running anything on this box"
                )
            if on_incomplete:
                print(f"!!! {label} interrupted; {on_incomplete(True)}", flush=True)
            # The losses the cell completed are worth as much here as on the cap's path, and the
            # temporary log holding them is deleted on the way out (gh-ocannl-1209 review).
            checkpoint = last_checkpoint(read_cell_log(log_path))
            if checkpoint is not None:
                print(f"!!! {label} interrupted; {checkpoint_note(checkpoint)}", flush=True)
                if on_checkpoint:
                    on_checkpoint(checkpoint)
        if cleanup_failure is not None:
            raise cleanup_failure
        raise
    stdout = read_cell_log(log_path)

    def with_checkpoint(note):
        # Every path below that returns no result: what the cell completed before it died.
        checkpoint = last_checkpoint(stdout)
        if checkpoint is None:
            return note
        if on_checkpoint:
            on_checkpoint(checkpoint)
        return f"{note}; {checkpoint_note(checkpoint)}"

    leftovers = ""
    stuck = cell_group.GONE
    initial = _group_observation(proc)
    if not timed_out and initial is not cell_group.GONE:
        # The cell is done and something it spawned is not. `communicate` returned because the
        # LEADER exited and the pipe closed, which says nothing about a worker that redirected
        # its own output — and that worker still holds the GPU, so every later cell of the
        # sweep would be measured against it. Collect it here, on the ordinary path, not only
        # on the cap's.
        _, stuck = kill_cell_group(proc)
        leftovers = (
            "the cell left members of its process group behind; they were killed"
            if stuck is cell_group.GONE
            else "the cell left members of its process group behind AND "
            f"{_remaining_note(stuck)} ({stuck.value})"
        )
        print(f"!!! {label}: {leftovers}", flush=True)
    elif not timed_out:
        proc.close()
    result, unreadable = None, None
    try:
        result = bench_output.result_record(stdout)
    except ValueError as e:
        # Truncated, or spelling a non-finite number JSON has no word for (strict_json): a line no
        # other reader of results.jsonl could take is no result, and the cell fails with the
        # reason rather than taking the sweep down with it.
        unreadable = f"its result line is not strict JSON ({e})"
    if timed_out:
        # A cell over the cap is a FAILURE, not a slow measurement: whatever it was doing, it was
        # not making progress in the time the same search takes in every other repeat, and a
        # result line salvaged from a killed process would be a partial run's (gh-ocannl-760).
        print(stdout[-4000:])
        note = (
            f"TIMED OUT after {timeout:g}s (cap) — "
            "killed the cell's whole process group"
        )
        if remaining is not cell_group.GONE:
            # A member may have outlived SIGKILL, or the platform could not prove the group gone;
            # every cell measured after it in this run was measured against it. The sweep goes on
            # (that is the point of the cap) but no later row from this run is quotable until
            # someone has cleared the survivor and re-run them.
            note += (
                f"; {_remaining_note(remaining)} ({remaining.value}) — every later cell in "
                "this run may have been measured "
                "against it, so clear the survivors and re-run them"
            )
        if cache_note:
            note += f"; {cache_note}"
        note = with_checkpoint(note)
        print(f"!!! {label} {note}", flush=True)
        if remaining is not cell_group.GONE and _cancellation.held_signal is not None:
            raise cell_group.CleanupFailed(note)
        return None, note
    if stuck is not cell_group.GONE:
        # The cell ran to completion — it may even have printed a result line — but something it
        # spawned outlived SIGKILL and still holds the device. That makes THIS cell's own timing
        # suspect (it shared the device with a process nobody scheduled) and every later cell of
        # the run too, so it is a runner failure whatever the leader's exit code says: a warning
        # on a console nobody keeps is not a record, and the report would otherwise publish the
        # row and everything after it (gh-ocannl-760 review).
        note = (
            "the cell left members of its process group behind AND "
            f"{_remaining_note(stuck)} ({stuck.value}) — it may still hold the device, so this cell's "
            "own timing and every later cell's in this run may have been measured against it; "
            "clear the survivors and re-run"
        )
        # This branch returns early, so the cache handling has to happen here too: part of the
        # search was forcibly interrupted (that is what `stuck` means), which is exactly the torn
        # cache the cap's path quarantines (gh-ocannl-760 review).
        stuck_cache_note = (on_incomplete(True) if on_incomplete else "") or ""
        if stuck_cache_note:
            note += f"; {stuck_cache_note}"
        note = with_checkpoint(note)
        print(f"!!! {label} {note}", flush=True)
        if _cancellation.held_signal is not None:
            raise cell_group.CleanupFailed(note)
        return None, note
    if proc.returncode != 0 or result is None:
        print(stdout[-4000:])
        print(f"!!! {label} failed (exit {proc.returncode})", flush=True)
        note = f"exit {proc.returncode}" if proc.returncode else (unreadable or "no result line")
        if leftovers:
            note += f"; {leftovers}"
        # A search that exits nonzero partway through leaves the same partial cache a killed one
        # does — some arms committed, the rest never run — and the next attempt over it reports a
        # provenance nobody wrote. The cell says so here as it does on the kill path, with
        # `killed=False`: what differs is not the risk but what may be DONE about it
        # (gh-ocannl-760 review).
        # `killed` is about whether anything of this cell was interrupted, not about how the
        # LEADER ended: if the leftover sweep above killed a member, a candidate worker may have
        # been cut off mid-write, which is the torn cache the kill path quarantines
        # (gh-ocannl-760 review).
        failed_note = (on_incomplete(bool(leftovers)) if on_incomplete else "") or ""
        if failed_note:
            note += f"; {failed_note}"
        if failed_note:
            print(f"!!! {label}: {failed_note}", flush=True)
        return None, with_checkpoint(note)
    if leftovers and on_incomplete:
        # The row stands — the cell ran and printed its result — but a member of its group was
        # killed on the way out, possibly mid-write, and the cache it shares with every later
        # beam cell is in the state a kill leaves (gh-ocannl-760 review). Same handling as the
        # failure paths; it is the cache that is at issue here, not this row.
        killed_note = on_incomplete(True)
        if killed_note:
            print(f"!!! {label}: {killed_note}", flush=True)
    print(
        f"    p50 {num(result['step_ms']['p50'], '.3f')} ms, "
        f"compile {num(result['compile_s'], '.2f')} s",
        flush=True,
    )
    return result, None


def tinygrad_cachedb(env=None):
    """Path of the kernel cache a tinygrad cell writes — asked of the library that writes it.

    `CACHEDB` is composed by tinygrad's own helpers (an explicit `CACHEDB`, else `XDG_CACHE_HOME`
    or the platform cache dir), so it is read out of the venv's tinygrad rather than recomputed
    here: a rule copied into this file would go stale silently and quarantine the wrong file, or
    nothing. The composition below is only the fallback for a probe that could not run.
    """
    try:
        probe = run_supporting(
            [str(VENV_PY), "-c", "from tinygrad.helpers import CACHEDB; print(CACHEDB)"],
            env=env,
            cwd=str(HERE),
            capture_output=True,
            timeout=TINYGRAD_PROBE_TIMEOUT_S,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return Path(probe.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        # No venv interpreter, or a tinygrad that cannot be imported here. The kill path must
        # still finish and still say something true about the cache.
        pass
    env = env if env is not None else os.environ
    if env.get("CACHEDB"):
        return Path(env["CACHEDB"])
    default_home = "~/Library/Caches" if platform.system() == "Darwin" else "~/.cache"
    cache_dir = env.get("XDG_CACHE_HOME") or os.path.expanduser(default_home)
    return Path(cache_dir) / "tinygrad" / "cache.db"


def quarantine_tinygrad_cache(env=None, enabled=True, killed=True):
    """Move a killed beam search's kernel cache aside; return what was done, for the failure note.

    The consequence a killed search leaves behind, recorded on the HIP leg of gh-ocannl-760: the
    search writes into a single sqlite file, so a kill midway leaves it holding whatever that
    search had committed so far, and the next run over that cache neither replays a complete
    result nor searches from scratch — while `searched` reports one of the two. A retry over it is
    not the pass it claims to be, which is exactly the retry an operator makes after a wedge.

    tinygrad's cache is one file (plus its `-wal`/`-shm` siblings), so the clean handling is
    available: rename it aside, with its siblings, so the retry starts cold and the torn cache is
    still there to look at. Renamed rather than deleted — it is evidence — and only ever after the
    kill, when the cell is already a failure. `enabled=False` (`--no-cache-quarantine`) leaves the
    file alone and only names the risk.

    OCANNL's tuned cell needs no equivalent: its schedule cache is a directory whose entries are
    written through `Utils.Atomic_file` (staged, then committed by rename), so a killed search
    leaves complete entries and at most a staging file the next writer sweeps. Nothing there is
    torn; what a retry over it costs is a mixed pass, which `ocannl_cache_note` states.
    """
    db = tinygrad_cachedb(env)
    # The path comes from the cell's environment, and the note lands in the report's failure table.
    shown = display_value(str(db))
    if not db.exists():
        return f"tinygrad kernel cache {shown} does not exist; nothing to quarantine"
    risk = (
        f"a search killed midway leaves {shown} holding a partial result, and the next run over it "
        "reports a `searched` verdict nobody wrote deliberately"
    )
    if not killed:
        # The cell exited on its own, which can mean it never searched at all (a bad flag, a
        # missing compiler) as easily as it can mean it searched halfway. The cache is SHARED
        # with every later cell of the sweep, so moving it aside on an ordinary failure would
        # cost all of them their warm kernels for a risk that may not exist. Name it instead,
        # and let whoever quotes the retry decide (gh-ocannl-760 review).
        return f"CACHE AT RISK: {risk} (left in place: the cell exited rather than being killed)"
    if not enabled:
        return f"CACHE AT RISK: {risk} (--no-cache-quarantine: left in place)"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    quarantined = db.with_name(f"{db.name}.wedged-{stamp}")
    # A second-resolution stamp is not a unique name: two cells killed within the same second (a
    # low `--cell-timeout`, or a sweep whose whole GPU column wedges at once) would land on it
    # twice, and the second `os.replace` would overwrite the first cell's quarantined database
    # with no trace — destroying exactly the evidence the rename exists to keep (gh-ocannl-760
    # review). Take the first free name instead, counting the family as one: the sidecars must
    # end up beside THEIR database.
    suffixes = ("", "-wal", "-shm")
    attempt = 1
    while any(Path(f"{quarantined}{suffix}").exists() for suffix in suffixes):
        attempt += 1
        quarantined = db.with_name(f"{db.name}.wedged-{stamp}.{attempt}")
    moved = []
    rolled_back = []
    # The sidecars are renamed UNDER the quarantined database's name, not beside their own:
    # sqlite finds a write-ahead log only at `<database>-wal` (and its index at `-shm`), so
    # `cache.db-wal.wedged-<stamp>` next to `cache.db.wedged-<stamp>` is a database that opens
    # without the very writes the killed search had not checkpointed — the evidence this move
    # exists to preserve, silently dropped (gh-ocannl-760 review).
    for suffix in suffixes:
        path = Path(f"{db}{suffix}")
        if not path.exists():
            continue
        dest = Path(f"{quarantined}{suffix}")
        try:
            os.replace(path, dest)
        except OSError as exc:
            # All or nothing: a half-moved family is worse than an unmoved one — a database
            # separated from its write-ahead log opens without the writes it holds, and the cache
            # left behind gains a stale sidecar the next tinygrad process will read against a
            # database it never belonged to (gh-ocannl-760 review). Put back what was moved.
            undone = []
            for done, origin in reversed(rolled_back):
                try:
                    os.replace(done, origin)
                except OSError:
                    undone.append(display_value(done.name))
            trouble = f" (and {', '.join(undone)} could not be put back)" if undone else ""
            return (
                f"CACHE AT RISK: {risk}; could not quarantine it ({display_value(str(exc))})"
                f"{trouble}"
            )
        rolled_back.append((dest, path))
        moved.append(display_value(dest.name))
    return (
        f"quarantined the tinygrad kernel cache to {display_value(str(db.parent))}/"
        f"{{{', '.join(moved)}}} — {risk}"
    )


def beam_cell_env(base_env, beam_parallel):
    """The environment a tinygrad beam cell runs in: `PARALLEL` is the orchestrator's to say.

    `--beam-parallel N` sets it, and the CLI's pinned default passes zero.  The ``None`` case is
    retained for programmatic callers and historical-result tests; it means tinygrad's own
    default, and removes an exported `PARALLEL` rather than letting the invoking shell silently
    choose a pool size that the label and result do not name (gh-ocannl-760 review).
    """
    env = dict(base_env)
    if beam_parallel is None:
        env.pop("PARALLEL", None)
    else:
        env["PARALLEL"] = str(beam_parallel)
    return env


def ocannl_cache_note(_killed=True, cache_dir="autotune_cache/"):
    """What a killed OCANNL search leaves in its schedule cache, for the failure record.

    Nothing to undo — see `quarantine_tinygrad_cache` for why the two caches differ — but the
    retry's provenance is still not a from-scratch search's, and saying so where the failure is
    read is cheaper than rediscovering it from a `(cached)` compile cost.

    What it must NOT claim is that the retry reports REPLAY. A kill lands mid-search, so the
    retry's arms are mixed: those that finished replay, those that did not are searched again —
    and `search_provenance` reads `searched`, which is true whenever ANY arm searched, so the
    mixed pass reports SEARCHED. Its compile cost is then neither a from-scratch search's nor a
    replay's while wearing the from-scratch label, which is precisely the misreading this note
    exists to prevent (gh-ocannl-760 review).

    `cache_dir` is the cell's own cache (`ocannl_cache_dir`): a cell given another
    `autotune_cache_dir` leaves its arms there, and wiping the default would leave them in place.
    """
    return (
        f"{cache_dir} keeps the arms that finished before the kill (entries are committed "
        "atomically, so none of them is torn); a retry replays those and searches the rest, and "
        "since the pass reports SEARCHED whenever any arm searched, its search cost is a partial "
        f"one wearing a from-scratch label — wipe {cache_dir} for a comparable search timing"
    )


def finite(x):
    """Whether a JSON number from a result line is a real number this report can compare.

    A runner emits `null` for a value it has but cannot express in JSON -- a diverged loss, a time
    it never measured (gh-ocannl-676) -- so `None` reaching here means "ran, and this number is not
    a number", not "runner failed". `NaN` is accepted by Python's `json.loads` (its non-standard
    extension) and so can still arrive from an older result file, and is the same fact.
    """
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def diverged_at(losses):
    """The index of the first non-finite loss, or None for a trajectory that stayed finite."""
    return next((i for i, loss in enumerate(losses) if not finite(loss)), None)


def finite_prefix(losses):
    """The steps before the trajectory left the finite numbers.

    Nothing after the first non-finite loss is evidence about the run: a finite value FOLLOWING a
    NaN is whatever the arithmetic settled on afterwards, not drift the reference can be compared
    against, and not movement. Both readers of a trajectory take this prefix, so neither can report
    a number the DIVERGED verdict says is meaningless (gh-ocannl-676).
    """
    cut = diverged_at(losses)
    return losses if cut is None else losses[:cut]


def json_safe(obj):
    """`obj` with every non-finite float replaced by None, recursively.

    `json.dumps` writes `NaN` / `Infinity` for those, which its own loader accepts and no other
    JSON reader does -- results.jsonl is read by jq, by pandas and by the next session's scripts,
    so what this sweep writes has to be JSON.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def num(x, spec):
    """A number for the report table, or `n/a` when the runner had none to give."""
    return format(x, spec) if finite(x) else "n/a"


def loss_moved(losses):
    """Whether a loss trajectory has more than floating-point-noise-level variation.

    Over the prefix before the first non-finite step: a diverged trajectory is not a stationary
    one, and reporting it as stationary names the wrong defect. A prefix shorter than two steps has
    nothing to say about movement, and the cell is reported as diverged instead.
    """
    prefix = finite_prefix(losses)
    if len(prefix) < 2:
        return False
    scale = max(max(abs(loss) for loss in prefix), 1e-6)
    return max(prefix) - min(prefix) > LOSS_MOVE_MIN_REL * scale


def reference_row(rows):
    """The parity reference among one workload's rows, or None.

    The reference is the exact torch CPU eager cell in every regime: an approximate torch cell is a
    counterpart, gated against the exact one like every other approximate row.
    """
    return next(
        (
            r
            for r in rows
            if (r["framework"], r["backend"], r["variant"]) == REFERENCE
            and regime_of(r) == "exact"
        ),
        None,
    )


def trajectory_drift(losses, ref_losses):
    """The largest relative distance of a loss trajectory from the reference's, or None.

    Compared over the prefix both trajectories reached while still finite, so a DIVERGED
    trajectory's drift is measured BEFORE it went and nothing else; None when they share no step.
    """
    n = min(len(finite_prefix(losses)), len(finite_prefix(ref_losses)))
    if not n:
        return None
    return max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(losses[:n], ref_losses[:n]))


def parity_check(results):
    """Annotate each result with parity vs the reference run of the same workload."""
    by_workload = {}
    for r in results:
        by_workload.setdefault(r["workload"], []).append(r)
    for workload, rs in by_workload.items():
        ref = reference_row(rs)
        ref_diverged = ref is not None and diverged_at(ref["losses"]) is not None
        for r in rs:
            r["parity_loss_moved"] = loss_moved(r["losses"])
            r["diverged_at"] = diverged_at(r["losses"])
            if ref is not None:
                drift = trajectory_drift(r["losses"], ref["losses"])
                if drift is not None:
                    r["parity_max_rel"] = drift
            if r["diverged_at"] is not None:
                # The cell ran and its training blew up: a gate failure naming its cause, not a
                # missing cell and not a stationary one (gh-ocannl-676). Parity is meaningless past
                # the divergence, so what is reported is where it happened -- and, when there is a
                # finite prefix shared with the reference, how far it had drifted before it did.
                r["parity"] = "DIVERGED"
            elif ref is None or ref_diverged:
                # A diverged reference is no reference: comparing against a trajectory that blew up
                # would report the reference's defect as every other cell's.
                r["parity"] = "NO-REF"
            elif r is ref:
                r["parity"] = "REF"
                r["parity_max_rel"] = 0.0
            else:
                max_rel = r.get("parity_max_rel")
                regime = regime_of(r)
                tol = parity_tol(r.get("precision", "f32"), regime)
                r["parity"] = (
                    "PASS"
                    if max_rel is not None and max_rel < tol and r["parity_loss_moved"]
                    else "FAIL"
                )
                if regime != "exact":
                    # Whether the row's DRIFT also fits the exact envelope is reported, not assumed
                    # (gh-ocannl-719): a rewrite that changes nothing measurable is a finding too,
                    # and the envelope is calibrated from these verdicts rather than from faith.
                    # Drift alone: loss movement is the gate's own condition and is reported on
                    # its own, so a stationary row is not misattributed to excessive drift.
                    exact_tol = parity_tol(r.get("precision", "f32"))
                    r["parity_exact_envelope"] = bool(max_rel is not None and max_rel < exact_tol)


def saved_loss_parity(checkpoint, regime, results, ocannl_flags=None):
    """What a failed cell's saved losses say against the reference: a DIAGNOSTIC, never acceptance.

    A cell killed after its parity steps keeps the losses it completed in its last checkpoint
    (gh-ocannl-1209). Whether they track the reference tells a reader if the work before the failure
    was on course -- a cap that cut a correct cell short reads differently from one that cut a
    wrong one -- so the report's runner-failure list shows the drift beside the envelope the cell
    WOULD have been gated at. It never becomes a verdict: the cell has no result line and no timing,
    the sweep fails on it whatever its losses say, and no word the parity column uses is reused.

    The envelope's regime is read off the checkpoint, which names the profile its runner resolved:
    the regime travels with the losses, so neither a call site that forgets to pass `regime` nor
    an offline reader of partial-failures.jsonl falls back to the wrong envelope. `regime` is what
    the sweep dispatched, None when unstated: the envelope for a checkpoint predating the field,
    and named beside the drift when the runner resolved a different regime.

    A profile name cannot show an ambient knob with no profile behind it (an OCANNL_TF32_MATMULS
    reaching an exact cell), so the checkpoint also records where each approximate-payload key
    resolved from (`regime_knobs`, gh-ocannl-1297), and a key outside the envelope's regime is
    named as `regime_knob_leaks` names it for a row -- the envelope is the regime's, and these
    losses were not computed in it. `ocannl_flags` is the cell's declared `--cell-flag` settings
    (its failure stamp), the one commandline override that is not a leak, as for a row.
    """
    if checkpoint is None:
        return "no checkpoint"
    losses = checkpoint.get("losses") or []
    kept = f"{len(losses)} of {checkpoint.get('parity_steps')} saved losses"
    if not losses:
        return f"{kept}: nothing to compare"
    ran = runner_regime(checkpoint)
    gated = ran or regime or "exact"
    ref = reference_row([r for r in results if r["workload"] == checkpoint.get("workload")])
    notes = []
    if ran is not None and regime is not None and ran != regime:
        notes.append(f"the runner resolved the {ran} regime, the sweep dispatched {regime}")
    leaks = regime_knob_leaks(checkpoint, regime=gated, ocannl_flags=ocannl_flags)
    if leaks:
        notes.append(f"outside the {gated} regime: " + ", ".join(leaks.values()))
    if ref is None or diverged_at(ref["losses"]) is not None:
        # Only the drift needs the reference; what the trajectory says about itself still stands.
        notes.append(
            f"no usable reference row for `{display_value(str(checkpoint.get('workload')))}`"
        )
    else:
        drift = trajectory_drift(losses, ref["losses"])
        if drift is None:
            notes.append("no step shared with the reference")
        else:
            tol = parity_tol(checkpoint.get("precision", "f32"), gated)
            side = "inside" if drift < tol else "outside"
            notes.append(
                f"drift {drift:.1e} vs `{'/'.join(REFERENCE)}`, "
                f"{side} the envelope {tol:g}{regime_label(gated)}"
            )
    cut = diverged_at(losses)
    if cut is not None:
        notes.append(f"loss non-finite from step {cut}")
    elif len(losses) < 2:
        # One observation cannot move: `loss_moved` would say stationary, which is the gate's
        # reading of a full trajectory, not a fact about a cell cut short after one step.
        notes.append("movement not assessable from one step")
    elif not loss_moved(losses):
        notes.append("loss stationary")
    return f"{kept}: " + "; ".join(notes)


def check_fixture_digests(fixtures, digests_path=None, allow_unpinned=False):
    """What the fixtures ARE, checked before anything is measured on them (gh-ocannl-645).

    Returns `{fixture path: (sha256, origin)}` for stamping onto the results. Exits on a fixture
    whose bytes are nobody's in `fixtures/DIGESTS.txt` unless `allow_unpinned` — a differently
    generated fixture is consumed uniformly by every cell, so the cross-cell parity gate certifies
    it exactly as it certifies the intended workload, and the digest is the only thing that ties a
    published number to the workload the report names.

    `origin` is the box whose recorded bytes these are (gh-ocannl-759), None when nothing records
    them. It rides onto every row and report section, because the same workload spec has different
    bytes on different boxes: the digest says the numbers are on *some* pinned workload, the origin
    says *whose*, and only the pair makes a cross-box comparison an honest one.
    """
    entries = fixture_digest.read_digests(
        digests_path or HERE / "fixtures" / fixture_digest.DIGEST_FILE
    )
    measured = {}
    unpinned = []
    for fx in fixtures:
        verdict, sha, size, origins = fixture_digest.status(fx, entries)
        measured[fx] = (sha, origins)
        where = f" — {origins}'s bytes" if verdict == "MATCH" else ""
        print(
            log_line(
                f"fixture {display_value(fx.name)}: sha256 {sha} ({size} bytes) — {verdict}{where}"
            ),
            flush=True,
        )
        if verdict != "MATCH":
            print(log_line(f"  recorded: {fixture_digest.describe(fx.name, entries)}"), flush=True)
            unpinned.append((fx, verdict))
    named = ", ".join(f"{display_value(fx.name)} ({verdict})" for fx, verdict in unpinned)
    if unpinned and not allow_unpinned:
        sys.exit(
            f"refusing to measure {named}: these bytes are not the ones "
            "fixtures/DIGESTS.txt records for any origin, so a report of them would name a "
            "workload nothing pins. If they are an unrecorded box's copies, pin them with "
            f"`python3 {fixture_digest.cli_command()} --record --origin <box>` (no regeneration, "
            "and it leaves the other boxes' entries alone); if you deliberately regenerated, "
            "re-run gen_fixtures.py to re-record (the digest diff is the review); or pass "
            "--no-fixture-digest-check to measure them as they are."
        )
    if unpinned:
        print(
            log_line(
                f"MEASURING UNPINNED FIXTURES: {named} — results carry their measured digest, but "
                "nothing checked in describes them"
            ),
            flush=True,
        )
    return measured


def fixture_result_stamp(fixture, sha, origin, entries, measurement_boxes):
    """Fixture provenance that survives in every raw result row, partial or final.

    The declaration and its missing-entry reading are facts at measurement time. Re-reading a
    later DIGESTS.txt cannot recover them after the fleet or its records change, so both travel
    with the same stamp as the fixture digest and origin.
    """
    return {
        "fixture": fixture.name,
        "fixture_sha256": sha,
        "fixture_origin": origin,
        "measurement_boxes": list(measurement_boxes),
        "fixture_missing_origins": fixture_digest.missing_origins(
            fixture.name, entries, measurement_boxes
        ),
    }


def search_provenance(result):
    """What one OCANNL process did about searching: SEARCHED, REPLAY, NO-SEARCH or UNKNOWN.

    The single reading of `searched`, shared by every consumer, because the fact is three-valued
    and each boolean spelling of it has been wrong in a different place (gh-ocannl-644 review):
    a process can run a search, replay cached winners, or — under `autotune_search=false`, the
    reproducible profile — do neither and ship the untuned default. `not searched` therefore does
    not mean "replayed", which is what a `(cached)` label on its compile cost would claim.

    The `tune` object's totals are the evidence separating the second case from the third: an
    OCANNL cell that tuned anything reports them, and without them there is nothing to tell those
    two apart with, so the answer is UNKNOWN rather than a guess. Since gh-ocannl-677 the runner
    states the third case outright — `no_searches` counts the arms whose `Autotune` outcome was
    `search-disabled` or `pre-search-failure` — so it is read directly rather than recovered from
    two counters that are both zero. Older artifacts carry no such key, and the zero-zero reading
    stays for them.
    """
    searched = result.get("searched")
    if searched is None:
        return "UNKNOWN"
    if searched:
        return "SEARCHED"
    tune = result.get("tune")
    if not tune:
        return "UNKNOWN"
    if "no_searches" in tune:
        return "REPLAY" if tune.get("replays") else "NO-SEARCH"
    return "NO-SEARCH" if not tune.get("searches") and not tune.get("replays") else "REPLAY"


# gh-ocannl-626: what the timed artifact's emission actually did about tensor cores, for the
# report's `mma` column. A cell whose shipped arm carries a `Tensorize` but whose kernels rendered
# the lane-0 scalar fallback measured scalar code under a tensorized label, and every perf number
# quoted from that row inherits the error — so those two states are shouted, not spelled quietly.
TENSORIZATION_MARK = {
    "TENSORIZED": "tensorized",
    "SCALAR-FALLBACK": "**SCALAR FALLBACK**",
    "NOT-EMITTED": "**NO MMA EMITTED**",
    "NOT-REQUESTED": "—",
    "UNKNOWN": "?",
}
# The two verdicts that mean "this row's tensorized label is not what ran".
TENSORIZATION_MISMATCH = ("SCALAR-FALLBACK", "NOT-EMITTED")


def shipped_arm(result):
    """The `tune` arm whose artifact produced this cell's step times, or None.

    `Train.tune_placements` runs several searches and ships one of them, so reading any arm — or
    the fastest one — would describe a schedule that was discarded (gh-ocannl-638). The runner
    states which arm shipped; that is the only one whose emission the timings measured.
    """
    tune = result.get("tune")
    if not tune:
        return None
    shipped = tune.get("shipped")
    for arm in tune.get("arms") or []:
        if arm.get("arm") == shipped:
            return arm
    return None


def tensorization_verdict(result):
    """Did this cell's timed artifact actually tensorize: the schedule's ask against the emission.

    Four answers, not two, because the interesting cases are the disagreements (gh-ocannl-626):
    TENSORIZED (asked or not, at least one tensor-core / SIMD-tile emission happened),
    SCALAR-FALLBACK (`Tile_mma` statements were emitted and every one of them declined to the
    lane-0 scalar path), NOT-EMITTED (the schedule carries a `Tensorize` and codegen emitted no
    `Tile_mma` at all), NOT-REQUESTED (nothing about this artifact claims tensor cores — not a
    defect, and the only one of the four that is not worth a mark).

    The emission half comes from top-level `shipped_mma` (tuned and untuned cells),
    or legacy `tune.shipped_mma`, the census of the routine whose steps were
    TIMED, and not from the arm named as shipped. A crowned arm candidate is not always the shipped
    artifact: a gh-555 flip refinement that wins ships under `shipped: "flip"` and is not an arm at
    all, and on the `timing_ctx` path the tuner recompiles the winner in the production context and
    falls back to the untuned default when that replay is rejected — in both cases the arm
    describes a schedule that was discarded, and reading it could claim `tensorized` over a routine
    that emitted no mma.

    The `tensorized` half — did the schedule ASK — has no such per-routine record, so it is still
    read off the shipped arm and only refines a `not-requested` emission into NOT-EMITTED. Where no
    arm can be identified (the flip case) that refinement is unavailable and the verdict stays
    NOT-REQUESTED: the artifact demonstrably emitted no `Tile_mma`, which is the fact the column
    reports; what is lost is at most the shout, never a false `tensorized`.

    None for a cell carrying neither a census nor tuning — an eager framework or an older
    untuned default; UNKNOWN for a runner predating either field, or one that reported arms
    without recording the shipped census, so a missing census never reads as a tensorized one.
    """
    tune = result.get("tune") or {}
    if not tune and "shipped_mma" not in result:
        return None
    arm = shipped_arm(result) or {}
    census = result if "shipped_mma" in result else tune
    if "shipped_mma" in census:
        shipped = census["shipped_mma"]
        if not shipped:
            # The key is there and empty: the harness reported arms and recorded no census. Not a
            # finding either way, and emphatically not a passing reading.
            return "UNKNOWN"
        label = shipped.get("tensorization")
    else:
        # An artifact predating `shipped_mma`. The arm is all there is; it is right whenever the
        # crowned candidate WAS the shipped artifact, which is the common case.
        if not arm:
            return None
        label = arm.get("tensorization")
    if label == "tensorized":
        return "TENSORIZED"
    if label == "scalar-fallback":
        return "SCALAR-FALLBACK"
    if label == "not-requested":
        return "NOT-EMITTED" if arm.get("tensorized") else "NOT-REQUESTED"
    return "UNKNOWN"


def tensorization_check(results):
    """Annotate each cell with its `tensorization` verdict; return the mismatched ones."""
    mismatched = []
    for r in results:
        verdict = tensorization_verdict(r)
        if verdict is None:
            continue
        r["tensorization"] = verdict
        if verdict in TENSORIZATION_MISMATCH:
            mismatched.append(r)
    return mismatched


def tensorization_notice(mismatches):
    """Describe scalar emission in any variant, including untuned compiled defaults."""
    labels = ", ".join(f"{gate_label(r)} ({r['tensorization']})" for r in mismatches)
    return (
        f"TENSORIZATION NOTICE: {len(mismatches)} cell(s) emitted scalar fallbacks "
        f"or omitted requested tensorization: {labels}"
    )


def grid_check(results):
    """Annotate each tuned cell whose arms timed an asked-for Grid loop serially; return those cells.

    The CPU renderer keeps an outermost `Grid` loop serial when a rule refuses it the pool (the
    per-chunk privatization cap, the launch floor, a sharing rule), and the serial loop computes the
    same values -- so a candidate whose schedule asked for a Grid loop is timed and ranked under a
    parallel placement that never ran in parallel (gh-ocannl-1702). The runner carries, per arm,
    `grid.asked` (the crowned schedule asked), `grid.census.rendered_serially` (Autotune's verdict on
    the crowned routine's census) and `grid.serial_timed` (ranked rivals timed that way). An arm
    counts when its crown asked and rendered serially, or when any ranked rival did.

    Off a CPU pool (the GPU backends) a Grid loop is a hardware grid, the census records nothing and
    both halves are false, so such a cell never counts; nor does a runner predating the field.
    """
    flagged = []
    for r in results:
        tune = r.get("tune")
        if not isinstance(tune, dict):
            continue
        arms = []
        for arm in tune.get("arms") or []:
            grid = arm.get("grid") if isinstance(arm, dict) else None
            if not isinstance(grid, dict):
                continue
            census = grid.get("census")
            crown = (
                grid.get("asked") is True
                and isinstance(census, dict)
                and census.get("rendered_serially") is True
            )
            rivals = grid.get("serial_timed") or 0
            if crown or rivals:
                arms.append(
                    {
                        "arm": arm.get("arm"),
                        "crown": census.get("summary") if crown else None,
                        "serial_timed": rivals,
                    }
                )
        if arms:
            r["grid_serial"] = arms
            flagged.append(r)
    return flagged


def grid_notice(flagged):
    """Name the cells whose arms timed an asked-for Grid loop serially, arm by arm."""

    def arm_text(a):
        parts = []
        if a["crown"]:
            parts.append(f"crown {a['crown']}")
        if a["serial_timed"]:
            parts.append(f"{a['serial_timed']} ranked candidate(s)")
        return f"arm {a['arm']}: " + "; ".join(parts)

    labels = ", ".join(
        f"{gate_label(r)} ({' | '.join(arm_text(a) for a in r['grid_serial'])})" for r in flagged
    )
    return (
        f"GRID NOTICE: {len(flagged)} tuned cell(s) timed a schedule that asked for a Grid loop "
        f"with that loop rendered serially on the CPU pool: {labels}"
    )


def substitution_check(results):
    """Annotate each cell whose timed process shipped the untuned default; return gated cells.

    `Train.tune_placements` ships a measured schedule unless its shipping compile substituted the
    untuned default for the crown, with nothing left to fall back to, or its last resort shipped the
    caller's own untuned compile. The runner records which in `tune.ship_substituted`
    (gh-ocannl-1559), with the discarded crown's label in `tune.substituted_from`. A substituted
    cell's step times are the untuned default's under a tuned variant, and nothing else in the
    record says so: its arms, `shipped` and `shipped_digest` all still name the search whose crown
    was discarded. The row is the timed process's (a two-pass cell's is pass 2's), so this reads
    the process that produced the numbers; for a two-pass cell whose first (search) pass
    substituted and handed over `compile_s`, `search_pass_ship_substituted` gates the sweep too
    without marking the replay row `SHIPPED UNTUNED` when its step times were tuned.

    Only `true` counts: `false` is a measured ship, and an absent key or `null` is a runner
    predating the field or a harness that recorded no ship -- unknown, not a substitution.
    """
    substituted = []
    for r in results:
        tune = r.get("tune")
        timed_sub = isinstance(tune, dict) and tune.get("ship_substituted") is True
        search_sub = r.get("search_pass_ship_substituted") is True
        if timed_sub:
            r["ship_substituted"] = True
            r["substituted_from"] = tune.get("substituted_from")
        if timed_sub or search_sub:
            substituted.append(r)
    return substituted


# The report's mark on a substituted cell's variant: its numbers are not the variant's.
SUBSTITUTED_MARK = " **SHIPPED UNTUNED**"


def substitution_gate(substituted):
    """Name the cells that shipped the untuned default in place of their measured schedule."""
    def detail(r):
        parts = []
        if r.get("ship_substituted"):
            parts.append(
                f"discarded {r['substituted_from']}"
                if r.get("substituted_from")
                else "last resort"
            )
        if r.get("search_pass_ship_substituted"):
            parts.append(
                f"search pass discarded {r['search_pass_substituted_from']}"
                if r.get("search_pass_substituted_from")
                else "search pass last resort"
            )
        return f"{gate_label(r)} ({'; '.join(parts)})"

    labels = ", ".join(detail(r) for r in substituted)
    return (
        f"SUBSTITUTION GATE: {len(substituted)} tuned cell(s) shipped the untuned default in "
        f"place of their measured schedule: {labels}"
    )


# Arm outcome states that always indicate a fatal failure (bench_json.ml / Autotune.outcome_name).
TERMINAL_FAILURE_STATES = ("search-died", "pre-search-failure")
# Per-arm refused timing-window counters: total refusals, then the two disjoint non-contention causes.
REFUSAL_COUNT_KEYS = ("timings_contended", "timings_unbatched", "timings_unreadable")
# Arm fields preserved from pass 1 onto pass 2; only keys the runner supplied are carried so older
# runners (BENCH_OCANNL_TREE, gh-ocannl-2008) never gain fabricated zeros or defaults.
SEARCH_PASS_ARM_KEYS = (
    "arm",
    "state",
    "budget_cut",
    *REFUSAL_COUNT_KEYS,
    "terminal_failure",
)


def _nonneg_int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def search_pass_arm_health(pass1):
    """Extract the pass-1 arm-health fields carried onto a two-pass tuned cell's pass-2 row.

    Pass 2 replays from `autotune_cache`, so pass 1's per-arm `state`, `terminal_failure`,
    `budget_cut`, and refused timing-window counts (`timings_contended`, `timings_unbatched`,
    `timings_unreadable`) would otherwise vanish from `results.jsonl`, `report.md`, and the sweep
    gates/notices (gh-ocannl-2514). Only fields the runner actually supplied are carried, so an
    older runner (`BENCH_OCANNL_TREE`, gh-ocannl-2008) that omitted `timings_unreadable` or
    `timings_unbatched` keeps that field absent rather than gaining a fabricated zero. Returns
    None when `pass1` carries no `tune.arms` list.
    """
    tune = pass1.get("tune") if isinstance(pass1, dict) else None
    arms = tune.get("arms") if isinstance(tune, dict) else None
    if not isinstance(arms, list):
        return None
    summary = []
    for arm in arms:
        if not isinstance(arm, dict):
            continue
        entry = {}
        for key in SEARCH_PASS_ARM_KEYS:
            if key not in arm:
                continue
            if key == "budget_cut":
                if isinstance(arm[key], bool):
                    entry[key] = arm[key]
            elif key in REFUSAL_COUNT_KEYS:
                count = _nonneg_int(arm[key])
                if count is not None:
                    entry[key] = count
            else:
                entry[key] = arm[key]
        summary.append(entry)
    return summary


def _arm_sources(result):
    """Yield `(pass_name, arm_dict)` pairs from carried-over pass-1 arms and the row's own arms."""
    search_arms = result.get("search_pass_arms")
    if isinstance(search_arms, list):
        for arm in search_arms:
            if isinstance(arm, dict):
                yield "search", arm
    tune = result.get("tune")
    timed_arms = tune.get("arms") if isinstance(tune, dict) else None
    if isinstance(timed_arms, list):
        for arm in timed_arms:
            if isinstance(arm, dict):
                yield "timed", arm


def _arm_label(entry):
    arm = display_value(str(entry["arm"])) if entry.get("arm") is not None else "?"
    prefix = "search pass " if entry.get("pass") == "search" else ""
    return f"{prefix}arm {arm}"


def _terminal_failure_detail(entry):
    tf = entry.get("terminal_failure")
    if isinstance(tf, str) and tf:
        return display_value(tf)
    if tf is not None and not isinstance(tf, str):
        return display_value(json.dumps(tf, sort_keys=True))
    state = entry.get("state")
    if isinstance(state, str) and state:
        return display_value(state)
    return "terminal failure"


def _refusal_counts(arm):
    counts = {}
    for key in REFUSAL_COUNT_KEYS:
        count = _nonneg_int(arm.get(key))
        if count is not None:
            counts[key] = count
    return counts


def _refusal_detail(entry):
    contended = _nonneg_int(entry.get("timings_contended"))
    unbatched = _nonneg_int(entry.get("timings_unbatched"))
    unreadable = _nonneg_int(entry.get("timings_unreadable"))
    # timings_contended is the total of all refused windows; unbatched and unreadable are disjoint
    # subsets of it, and what remains is host contention only when the runner reported both
    # subsets (bench_json.ml, gh834_session.py). An older runner (BENCH_OCANNL_TREE, gh-ocannl-2008)
    # that omitted timings_unreadable or timings_unbatched leaves the remainder's cause unknown.
    known_unbatched = unbatched or 0
    known_unreadable = unreadable or 0
    remainder = max(0, (contended or 0) - known_unbatched - known_unreadable)
    breakdown_complete = unbatched is not None and unreadable is not None
    parts = []
    if remainder:
        if breakdown_complete:
            parts.append(f"{remainder} contended")
        else:
            parts.append(f"{remainder} cause unknown (breakdown incomplete)")
    if known_unbatched:
        parts.append(f"{known_unbatched} unbatched")
    if known_unreadable:
        parts.append(f"{known_unreadable} unreadable")
    return ", ".join(parts)


def row_arm_health_issues(result):
    """Arm-level fatal failures and refused timing windows on one result row (pass 1 and pass 2).

    A placement arm that died (`terminal_failure` or state `search-died`/`pre-search-failure`) or
    had refused timing windows (`timings_contended` / `timings_unbatched` / `timings_unreadable`)
    invalidates the search comparison even when pass 2 cleanly replays whatever made it into the
    cache (gh-ocannl-2514, matching `gh728_protocol.py` and `gh834_session.py`).
    """
    issues = []
    for pass_name, arm in _arm_sources(result):
        has_tf = (
            arm.get("terminal_failure") is not None
            or arm.get("state") in TERMINAL_FAILURE_STATES
        )
        counts = _refusal_counts(arm)
        has_refusals = any(v > 0 for v in counts.values())
        if not has_tf and not has_refusals:
            continue
        entry = {
            "pass": pass_name,
            "arm": arm.get("arm"),
            "state": arm.get("state"),
        }
        if has_tf:
            entry["terminal_failure"] = arm.get("terminal_failure")
        if has_refusals:
            entry.update(counts)
        issues.append(entry)
    return issues


def _arm_health_issue_text(entry):
    parts = []
    if "terminal_failure" in entry or entry.get("state") in TERMINAL_FAILURE_STATES:
        parts.append(f"terminal_failure: {_terminal_failure_detail(entry)}")
    refusals = _refusal_detail(entry)
    if refusals:
        parts.append(f"refused timing windows: {refusals}")
    return f"{_arm_label(entry)}: {', '.join(parts)}"


def arm_health_check(results):
    """Annotate each tuned cell with any pass-1 or pass-2 arm health failures; return gated cells."""
    unhealthy = []
    for r in results:
        issues = row_arm_health_issues(r)
        if issues:
            r["arm_health_issues"] = issues
            unhealthy.append(r)
    return unhealthy


def arm_health_gate(unhealthy):
    """Name the cells whose search or timed arms had a terminal failure or refused timing windows."""
    labels = ", ".join(
        f"{gate_label(r)} ({'; '.join(_arm_health_issue_text(i) for i in row_arm_health_issues(r))})"
        for r in unhealthy
    )
    return (
        f"SEARCH-HEALTH GATE: {len(unhealthy)} tuned cell(s) had a failed placement arm or "
        f"refused timing windows: {labels}"
    )


def _is_replayed_arm(arm, result):
    """Whether a timed-pass arm is a confirmed cache replay rather than a fresh pass-2 search."""
    state = arm.get("state")
    if state is not None:
        return state == "cache-replay"
    if arm.get("cache_hit") is not None:
        return arm.get("cache_hit") is True
    return arm.get("searched") is not True and search_provenance(result) == "REPLAY"


def row_budget_cut_arms(result):
    """Arms on one result row whose search hit its wall-clock budget (pass 1 and pass 2).

    Includes both `budget_cut: true` and `state == "searched-budget-fallback"` (where the budget
    cut the search before measuring the untuned floor). Deduplicates only a confirmed pass-2 cache
    replay echoing pass 1's cached `budget_cut: true`; a fresh pass-2 search that hits the budget
    is kept alongside pass 1's record.
    """
    flagged = []
    seen_search = {}
    for pass_name, arm in _arm_sources(result):
        budget_cut = arm.get("budget_cut") is True
        fallback = arm.get("state") == "searched-budget-fallback"
        if not budget_cut and not fallback:
            continue
        name = arm.get("arm")
        if (
            pass_name == "timed"
            and name is not None
            and name in seen_search
            and _is_replayed_arm(arm, result)
            and not (fallback and not seen_search[name]["budget_fallback"])
        ):
            continue
        entry = {
            "pass": pass_name,
            "arm": name,
            "state": arm.get("state"),
            "budget_cut": budget_cut,
            "budget_fallback": fallback,
        }
        flagged.append(entry)
        if pass_name == "search" and name is not None:
            prev = seen_search.get(name)
            if prev is None or (fallback and not prev["budget_fallback"]):
                seen_search[name] = entry
    return flagged


def _budget_arm_text(entry):
    kind = "searched-budget-fallback" if entry.get("budget_fallback") else "budget_cut"
    return f"{_arm_label(entry)}: {kind}"


def budget_cut_check(results):
    """Annotate each tuned cell whose search hit a wall-clock budget; return those cells."""
    flagged = []
    for r in results:
        arms = row_budget_cut_arms(r)
        if arms:
            r["budget_cut_arms"] = arms
            flagged.append(r)
    return flagged


def budget_cut_notice(flagged):
    """Name the cells whose search arms hit a wall-clock budget or budget fallback."""
    labels = ", ".join(
        f"{gate_label(r)} ({'; '.join(_budget_arm_text(a) for a in row_budget_cut_arms(r))})"
        for r in flagged
    )
    return f"BUDGET NOTICE: {len(flagged)} tuned cell(s) hit a search wall-clock budget: {labels}"


# How a two-pass cell's own verdict maps to the report's `pass` column: only a searching process
# is a protocol violation, and only a genuine replay may call the carried-over compile cost cached.
TWO_PASS_VERDICT = {
    "SEARCHED": "SEARCH-PASS",
    "REPLAY": "REPLAY",
    "NO-SEARCH": "NO-SEARCH",
    "UNKNOWN": "UNKNOWN",
}
# What a search pass's verdict says about the `compile s` carried over from it.
COMPILE_S_NOTE = {"REPLAY": " (cached)", "NO-SEARCH": " (no search)"}


def provenance_check(results):
    """Annotate each searching cell with which process produced its step times (gh-ocannl-644).

    OCANNL's two-pass protocol exists because a searching process is measurably slower per launch,
    so pass-1 step times understate the tuned artifact. Both passes emit the same
    framework/backend/variant/precision, and until the runner carried `searched` nothing in the
    artifact distinguished them: `report-gh612-hip.md` quoted pass-1 timings for fifteen revisions
    and only a reviewer reading the driver caught it.

    A two-pass cell is REPLAY (compliant) or SEARCH-PASS (its timings came from a process that
    searched — returned as a violation). NO-SEARCH is the third case: with `autotune_search=false`
    (the reproducible profile) a tuned cell neither searches nor replays, it ships the untuned
    default — nothing to gate, but calling that a replay would credit the row with a tuned artifact
    it does not have. A cell whose protocol searches in the timing process is
    SAME-PROCESS or, when it replayed its framework's own cache instead, CACHED; neither is a
    violation, because nothing yet says those frameworks pay for it (gh-ocannl-675) — the point of
    annotating them is that the report stops implying the question is OCANNL's alone. UNKNOWN is a
    runner predating the field, or a probe that could not read its framework's internals.

    Cells that neither search nor compile — eager, jit, an untuned OCANNL default — get no
    annotation: there is no process distinction for them to be on the wrong side of.
    """
    violations = []
    for r in results:
        cell = (r.get("framework"), r.get("variant"))
        two_pass = cell in TWO_PASS_CELLS
        if not two_pass and cell not in SAME_PROCESS_CELLS:
            continue
        searched = r.get("searched")
        if searched is None:
            r["provenance"] = "UNKNOWN"
        elif two_pass:
            verdict = search_provenance(r)
            r["provenance"] = TWO_PASS_VERDICT[verdict]
            if verdict == "SEARCHED":
                violations.append(r)
        else:
            r["provenance"] = "SAME-PROCESS" if searched else "CACHED"
    return violations


# gh-ocannl-1006: the report's memory column. A cell reports the peak over its TIMED STEPS, which
# is what a footprint-for-time trade (gh-ocannl-616) is read against -- not a figure read at process
# exit, which for a tuned cell is the SEARCH's high water (one candidate buffer per arm) rather than
# the workload's.
MIB = 1048576


def peak_memory_counters(rows):
    """The distinct counters these rows' memory column was read from, `(tag, source)`, first-seen.

    What the legend expands the per-row tags into. The tag is on the ROW rather than only here,
    because a section-wide list says which counters occur SOMEWHERE in the section and a reader
    ranking two numbers needs to know which produced each (review round 1): the available counters
    are not one quantity -- an allocator's own high-water mark is exact over the window, a current
    gauge sampled at step boundaries is a lower bound on the same window, and a driver-level figure
    counts pages the allocator reserved and never gave back.
    """
    seen = []
    for r in rows:
        if r.get("peak_memory_bytes") is None:
            continue
        entry = (r.get("peak_memory_counter"), r.get("peak_memory_source"))
        if entry[0] and entry not in seen:
            seen.append(entry)
    return seen


def peak_memory_mib(result):
    """The memory column's cell: MiB and the counter that produced it, or an em dash.

    The tag rides on the value so the row is self-describing: `123.7 ocannl-seam` beside
    `1,058.7 mps-driver` says at a glance that the two are not the same measurement, which is the
    whole safeguard the column exists for. A measured row whose runner named no counter (an
    artifact predating the tag) shows the bytes alone rather than a tag it does not have.

    A dash, never a zero, for the unmeasured case: a cell whose framework exposes no device counter
    on this backend -- a pytorch `cpu` row, say -- has not measured a workload with no footprint,
    and there is no host-RSS substitute to put there (RSS is a different quantity, and a column
    mixing the two would be read as if it were one number).
    """
    bytes_ = result.get("peak_memory_bytes")
    if bytes_ is None:
        return "\u2014"
    counter = result.get("peak_memory_counter")
    return f"{bytes_ / MIB:,.1f} {counter}" if counter else f"{bytes_ / MIB:,.1f}"


# gh-ocannl-1006: the %-of-peak column's no-value cases, each said in the cell rather than left to a
# dash -- a dash is reserved for a cell that did not run the instrument at all.
DOMINANT_KERNEL_MARK = {
    "approximate": "approx",
    "opaque": "opaque",
    "no-ceiling": "no ceiling",
    "no-kernel": "no kernel",
}


def dominant_kernel_cell(result):
    """The %-of-peak column's cell for one row.

    `41.3% f32 memory · k3/12 0.412 ms (queued) w1.grad`: the attainment, the ceiling it was
    scored against and the roofline leg that binds, then which kernel it is -- its launch position
    among the kernels the cell shipped, its own measured time (the median of its timing calls; the
    result line carries their range beside it, gh-ocannl-1694) with the `autotune_timing` mode it
    was measured under (`bench_output.dominant_kernel_timing`, gh-ocannl-1860; `not recorded` on a
    line from before the field) and the nodes it writes. The number is printed
    only for an `exact` verdict; every other verdict prints its mark in its place, keeping the
    kernel's identity beside it so a reader can still see which kernel dominated. A cell whose
    runner did not run the instrument -- every Python row, and an OCANNL row under
    BENCH_DOMINANT_KERNEL=0 -- is an em dash.
    """
    k = result.get("dominant_kernel")
    if not k:
        return "\u2014"
    verdict = k.get("verdict")
    if verdict == "exact" and finite(k.get("pct_of_peak")):
        head = f"{k['pct_of_peak']:.1f}% {k.get('ceiling')} {k.get('bound')}"
    else:
        head = DOMINANT_KERNEL_MARK.get(verdict, f"**UNKNOWN VERDICT {verdict}**")
    if k.get("segment") is None:
        return head
    timing = bench_output.dominant_kernel_timing(result)
    where = f"k{k['segment']}/{k['segments']} {num(k.get('seg_ms'), '.3f')} ms ({timing})"
    if k.get("writes"):
        where += f" {k['writes']}"
    if k.get("declined"):
        where += f" (+{k['declined']} untimed)"
    return f"{head} \u00b7 {where}"


def dominant_kernel_timing(rows):
    """The one `autotune_timing` mode the dominant-kernel times of this section's rows were measured
    under (`bench_output.dominant_kernel_timing`), or None when no row has such a time.

    One column holds one quantity (gh-ocannl-1860), so rows whose modes differ are refused with a
    ValueError naming each mode and its rows, rather than rendered: an `isolated` time carries a
    launch-and-sync round trip a `queued` one amortizes, enough on HIP to name a different
    dominant kernel (k248 isolated against k198 queued, gh-ocannl-1763), and nothing in a mixed
    column would tell a reader which number is which. A row from before the field is `not
    recorded`, a reading like any other, as `recorded_ambient_env` treats an unstamped row: a
    report of such rows alone renders, each cell saying so, but paired with a recorded mode it is
    refused, since either mode could be behind it. Rendering the rows separately is the remedy.
    """
    by_mode = {}
    for r in rows:
        mode = bench_output.dominant_kernel_timing(r)
        if mode is not None:
            by_mode.setdefault(mode, []).append(r)
    if len(by_mode) > 1:
        raise ValueError(
            "cannot put dominant-kernel times measured under different autotune_timing modes in "
            "one column (gh-ocannl-1860): "
            + "; ".join(
                f"`{mode}`: "
                + ", ".join(
                    f"{r.get('framework')}/{r.get('backend')}/{rendered_variant(r)}/"
                    f"{r.get('precision', 'f32')}"
                    for r in rs
                )
                for mode, rs in sorted(by_mode.items())
            )
            + " -- render the rows separately"
        )
    return next(iter(by_mode), None)


def dominant_kernel_ceilings(rows):
    """The distinct ceilings this section's rows were scored against, first-seen, as the legend's
    `(tag, source, FLOP/s, bytes/s)` entries -- so the header names every ceiling a number in the
    column is a percentage OF, with the constants and whose they are. Refused, as
    `dominant_kernel_timing` refuses it, when the rows' times were measured under different
    modes: a ceiling shared by percentages of different quantities compares them."""
    dominant_kernel_timing(rows)
    seen = []
    for r in rows:
        k = r.get("dominant_kernel") or {}
        if k.get("ceiling") is None:
            continue
        entry = (
            k["ceiling"],
            k.get("ceiling_source"),
            k.get("ceiling_flops"),
            k.get("ceiling_bandwidth"),
        )
        if entry not in seen:
            seen.append(entry)
    return seen


# One cell that produced no result: its label, what went wrong, the checkpoint it left (if any) and
# the numerics regime it was dispatched in (None when unstated) -- the last two for
# `saved_loss_parity`, which takes the envelope's regime from the checkpoint when it names one.
Failure = collections.namedtuple(
    "Failure", "label note checkpoint regime stamp", defaults=(None, None, None)
)


def failure_line(failure):
    """One runner failure, as the run log names it."""
    failure = Failure(*failure)
    return f"{failure.label} ({failure.note})" if failure.note else failure.label


def gate_label(result):
    """A result row as a gate's run-log line names it. The workload is the fixture's own name,
    so it is shown through `display_value` like the cell labels built from it."""
    return (
        f"{display_value(result['workload'])} {result['framework']}/{result['backend']}/"
        f"{cell_name(result['variant'], result.get('precision', 'f32'))}"
        f"{regime_label(regime_of(result))}"
    )


def beam_parallel_arg(text):
    """`--beam-parallel` as a worker count: zero (no pool) or more, never negative.

    tinygrad builds its pool for any truthy PARALLEL and passes the value straight to
    `multiprocessing.Pool`, which refuses a negative process count — so `-1` does not mean
    "unset" or "default", it means every beam cell of the sweep dies on a `ValueError` from
    inside the runner (gh-ocannl-760 review).
    """
    workers = int(text)
    if workers < 0:
        raise argparse.ArgumentTypeError(
            f"--beam-parallel must be 0 (no pool) or more (got {text!r})"
        )
    return workers


def cell_timeout_arg(text):
    """`--cell-timeout` as a number of seconds: finite and not negative, or an argparse error.

    Only zero (no cap) and a positive number of seconds mean anything here. A negative cap expires
    every `communicate` at once — killing every cell of the sweep and quarantining their caches on
    the way — and `nan`/`inf` raise from inside `communicate`, which the generic cleanup path
    turns into a killed cell and an aborted run. Both are worth refusing before the first process
    is spawned rather than discovering them cell by cell (gh-ocannl-760 review).
    """
    seconds = float(text)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(
            f"--cell-timeout must be a finite number of seconds, 0 or more (got {text!r})"
        )
    return seconds


def recorded_ambient_env(results):
    """The one ambient OCANNL_* environment this report's OCANNL rows agree on, or None.

    A sweep runs under ONE environment, so a report renders one -- and a set of rows that does
    not agree on it is refused rather than rendered, exactly as a set that does not agree on its
    measurement-box declaration is. Two header lines could only say that two environments exist
    somewhere in the tables, never which row was measured under which; swapping the stamps of a
    `cc` row and a `metal` row would leave the report byte-identical, which is a provenance
    record that records nothing (Codex P2 round 2). Rendering the rows separately is the remedy,
    and the refusal says so.

    Unstamped OCANNL rows are part of that agreement: `not recorded` is a reading like any other,
    and pairing it with a recorded environment leaves the same ambiguity. Only OCANNL rows count
    -- a torch or tinygrad row carries no stamp by design.
    """
    ours = [r for r in results if r.get("framework") == "ocannl"]
    recorded = sorted(
        {
            tuple(sorted(r["ambient_ocannl_env"].items()))
            for r in ours
            if isinstance(r.get("ambient_ocannl_env"), dict)
        }
    )
    unstamped = any(not isinstance(r.get("ambient_ocannl_env"), dict) for r in ours)
    if len(recorded) > 1 or (recorded and unstamped):
        named = [repr(dict(env)) for env in recorded] + (["not recorded"] if unstamped else [])
        raise ValueError(
            "cannot combine OCANNL result rows measured under different ambient OCANNL_* "
            "environments (render them as separate reports): " + ", ".join(named)
        )
    return dict(recorded[0]) if recorded else None


def ambient_env_line(results, ambient=None):
    """The report's header record of the OCANNL_* environment its OCANNL cells ran under.

    Printed beside the measurement boxes because it is the same kind of fact: a number is read
    against the machine AND the configuration it was taken under. It is a fact about the SWEEP,
    not about a row, so `main` passes what it collected and a report says it even when every
    OCANNL cell failed and no row survives to carry it. A re-render of stored rows has no sweep
    to ask and derives it from them instead. Either way the rows are checked for agreement, with
    each other and with a supplied value: a header that printed one environment over rows stamped
    with another would misattribute the very measurements results.jsonl records correctly.

    Rendered as a JSON object, which is the only rendering that cannot be forged or collapsed by
    what an environment variable is allowed to contain (Codex P2 round 2): a value holding a
    newline would otherwise open a second apparent header line, and any escaping that leaves
    ordinary values untouched maps a real 0xff byte and the four literal characters `\xff` onto
    the same text, so two different cache directories would dedupe into one environment. Quoting
    both key and value keeps every distinction the row keeps, lone surrogates included.

    `none` is a recorded empty environment; `not recorded` is a report whose OCANNL rows never
    carried the stamp, which is not the same thing -- nothing at report time can recover what the
    shell held at measurement time, so silence stays silence.
    """
    # Unconditionally, not only when deriving: the sweep's own value is what the header would
    # otherwise print over rows that disagree with it and with each other, leaving results.jsonl
    # holding stamps the report contradicts (Codex P2 round 3).
    recorded = recorded_ambient_env(results)
    if ambient is None:
        ambient = recorded
    elif recorded is not None and recorded != ambient:
        raise ValueError(
            "the sweep's ambient OCANNL_* environment disagrees with what its rows recorded: "
            f"{ambient!r} against {recorded!r}"
        )
    if ambient is None:
        return "ambient OCANNL_* environment: not recorded"
    if not ambient:
        return "ambient OCANNL_* environment: none"
    return "ambient OCANNL_* environment: " + json.dumps(ambient, sort_keys=True)


def shadowed_env_line(results, failures=()):
    """The report's header line naming the ambient OCANNL_* variables some OCANNL cell's own command
    line outranked (`ambient_ocannl_shadowed`, gh-ocannl-1273), or None when no cell records one.

    The ambient line above it states what the sweep inherited; without this one it reads as what
    applied, and an OCANNL_TUNE_INLINE_FLIPS=16 under the approximate profile -- whose payload
    sets 2 -- would be quoted as the budget those cells searched with. Counted per (variable,
    argument), since whether a variable is outranked is a fact about a cell's command line: the
    same variable applies in the exact rows and not in the approximate ones. JSON-quoted like the
    ambient line, so no value can break the line.

    A failed OCANNL cell counts too, through the stamp its failure carries: the header's ambient
    line covers the failures as well, so a variable outranked only in cells that failed would
    otherwise read as applied there. Failures without a stamp are not OCANNL cells.
    """
    stamps = [r.get("ambient_ocannl_shadowed") for r in results if r.get("framework") == "ocannl"]
    stamps += [
        (f.stamp or {}).get("ambient_ocannl_shadowed")
        for f in map(lambda f: Failure(*f), failures)
        if f.stamp
    ]
    counts = collections.Counter(
        (var, by) for stamp in stamps for var, by in sorted((stamp or {}).items())
    )
    if not counts:
        return None
    return (
        "ambient OCANNL_* variables outranked by a cell's own command line (not applied there): "
        + "; ".join(
            f"{json.dumps(var)} by {json.dumps(by)} in {n} of {len(stamps)} OCANNL cells"
            for (var, by), n in sorted(counts.items())
        )
    )


def shadowing_mismatch_line(results, failures=()):
    """The report's header line naming each OCANNL cell whose runner contradicted its
    `ambient_ocannl_shadowed` stamp (`shadowing_mismatches`, gh-ocannl-1337), or None when none
    did. The outranked-variables line above it is built from the stamps, so where the process that
    ran says otherwise, the report says so beside it rather than only in the run log. A failed cell
    counts through the checkpoint it left, as it does for that line."""
    notes = [
        (gate_label(r), note)
        for r in results
        if r.get("framework") == "ocannl"
        and (
            note := shadowing_mismatch_note(
                shadowing_mismatches(
                    r.get("ambient_ocannl_shadowed"), r.get("ambient_ocannl_resolved")
                )
            )
        )
    ]
    for f in map(lambda f: Failure(*f), failures):
        note = shadowing_mismatch_note(
            shadowing_mismatches(
                (f.stamp or {}).get("ambient_ocannl_shadowed"),
                (f.checkpoint or {}).get("ambient_ocannl_resolved"),
            )
        )
        if note:
            notes.append((f"{f.label} (failed)", note))
    if not notes:
        return None
    return (
        "ambient OCANNL_* stamps their runner contradicted (a stamp is the sweep's prediction from "
        "a cell's command line; the runner reports where each inherited key resolved): "
    ) + "; ".join(
        f"{label}: {note}" for label, note in notes
    )


def report(
    results, out_dir, unavailable=(), failures=(), digests_path=None, ambient=None, skipped=()
):
    out_dir.mkdir(parents=True, exist_ok=True)
    digests_path = digests_path or HERE / "fixtures" / fixture_digest.DIGEST_FILE
    digest_entries = fixture_digest.read_digests(digests_path)
    current_measurement_boxes = fixture_digest.measurement_boxes(digests_path)
    # Old/in-memory callers may not have gone through main's measurement-time stamp. Enrich them
    # before serialization; rows that already carry the fact remain authoritative if the checked-
    # in declaration changed between measurement and this later report rendering.
    for r in results:
        if "measurement_boxes" not in r:
            r["measurement_boxes"] = list(current_measurement_boxes)
        if "fixture_missing_origins" not in r and r.get("fixture"):
            r["fixture_missing_origins"] = fixture_digest.missing_origins(
                r["fixture"], digest_entries, r["measurement_boxes"]
            )
    recorded_box_sets = {tuple(r["measurement_boxes"]) for r in results}
    if len(recorded_box_sets) > 1:
        raise ValueError(
            "cannot combine result rows recorded under different measurement-box declarations: "
            + ", ".join(repr(boxes) for boxes in sorted(recorded_box_sets))
        )
    measurement_boxes = (
        list(next(iter(recorded_box_sets))) if recorded_box_sets else current_measurement_boxes
    )
    # Rendered before anything is written, beside the measurement-box refusal above and for the
    # same reason: a rejected re-render must leave the output directory as it found it. Raising
    # after results.jsonl was overwritten would pair fresh raw rows with the report.md a previous
    # sweep left there, which describes different measurements (Codex P2 round 4).
    ambient_line = ambient_env_line(results, ambient)
    lines = []
    commit = run_supporting(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True
    ).stdout.strip()
    # A sweep measuring another checkout (BENCH_OCANNL_TREE) names the harness revision beside it.
    harness = ""
    if ROOT != HERE.parent:
        harness_commit = run_supporting(
            ["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True
        ).stdout.strip()
        harness_dirty = run_supporting(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE, capture_output=True
        ).stdout.strip()
        harness = f" (harness commit: {harness_commit}{', modified' if harness_dirty else ''})"
    lines.append(f"# Benchmark results\n")
    lines.append(
        f"platform: {platform.platform()} {platform.machine()} | "
        f"ocannl commit: {commit}{harness} | parity tol: {PARITY_TOL:g} (max rel diff over "
        f"first parity steps vs pytorch/cpu/eager; reduced precisions get their own envelope: "
        + ", ".join(f"{p} {t:g}" for p, t in sorted(PARITY_TOL_PRECISION.items()))
        + f"; the approximate regime {PARITY_TOL_APPROX:g})\n"
    )
    lines.append(
        "measurement boxes declared by `fixtures/DIGESTS.txt`: "
        + ", ".join(measurement_boxes)
        + "\n"
    )
    lines.append(ambient_line + "\n")
    shadowed_line = shadowed_env_line(results, failures)
    if shadowed_line:
        lines.append(shadowed_line + "\n")
    contradicted_line = shadowing_mismatch_line(results, failures)
    if contradicted_line:
        lines.append(contradicted_line + "\n")
    for workload in sorted({r["workload"] for r in results}):
        lines.append(f"\n## {display_value(workload)}\n")
        rows = [r for r in results if r["workload"] == workload]
        # Which bytes these numbers are on (gh-ocannl-645), and whose (gh-ocannl-759). A report is
        # compared across sessions and machines; without this the comparison rests on the
        # assumption that everyone regenerated the same fixture, and today they demonstrably have
        # not. More than one line here means the section mixes fixtures.
        measured_on = sorted(
            {
                (
                    r.get("fixture"),
                    r.get("fixture_sha256"),
                    r.get("fixture_origin"),
                    tuple(r.get("fixture_missing_origins", ())),
                )
                for r in rows
                if r.get("fixture_sha256")
            }
        )
        for fixture, sha, origin, missing in measured_on:
            # Named, not implied by the report's own platform line: the recorded origin is the box
            # whose GENERATOR drew these bytes, which is not necessarily the box now measuring them
            # (fixtures get copied between boxes, and that is fine as long as the report says so).
            whose = f", {origin}'s bytes" if origin else ", bytes no origin records"
            lines.append(f"measured on `{display_value(fixture)}`, sha256 `{sha}`{whose}\n")
            if missing:
                lines.append(
                    "**MISSING DIGEST RECORD:** declared measurement box(es) with no entry for "
                    f"`{display_value(fixture)}`: {', '.join(missing)}\n"
                )
        # What the parity reference computed in, read back from its run (gh-ocannl-1208): every
        # row's parity verdict is against it, so a reader auditing one needs this, and before the
        # runner reported it the answer was in the fixture's dtype headers and the runner's history.
        ref = next((r for r in rows if r.get("parity") == "REF"), None)
        if ref is not None:
            lines.append(
                f"parity reference `{'/'.join(REFERENCE)}`: {tensor_precision_note(ref)}\n"
            )
        # Precision-major, p50-ascending within a precision: scheduling variants are ranked
        # against the others computing in the same format, and a reduced-precision block reads as
        # its own group rather than being interleaved by a speed it owes to its storage format.
        # Within a precision the exact rows come first: an approximate row's number is read
        # against the exact one it relaxes.
        rows.sort(
            key=lambda r: (
                precision_rank(r.get("precision", "f32")),
                REGIMES.index(regime_of(r)) if regime_of(r) in REGIMES else len(REGIMES),
                r["step_ms"]["p50"] if finite(r["step_ms"]["p50"]) else math.inf,
            )
        )
        precisions = {r.get("precision", "f32") for r in rows}
        if len(precisions) > 1:
            lines.append(
                "Rows are grouped by precision (f32 first), p50-ascending within each group.\n"
            )
        # gh-ocannl-719: the column appears once a row ran in a non-exact regime -- or claims one
        # its runner contradicts -- and then every row of the section names its regime, the exact
        # ones included.
        with_regime = any(regime_of(r) != "exact" or r.get("regime_mismatch") for r in rows)
        if with_regime:
            lines.append(
                "`regime` is the numerics regime the row was measured and gated in (gh-ocannl-719). "
                "`exact` rows are gated at the exact envelope. `approximate` rows ran OCANNL under "
                "`--ocannl_profile=approximate` (tf32 matmuls, fp16 arithmetic, the C compiler's "
                "fast-math and contraction licence, the inlining refinement, and the "
                "algebraic-rewrite gates as they land) or torch under its own defaults (`high` "
                "matmul precision, scaled_dot_product_attention, cudnn.benchmark); they are gated "
                f"at the approximate envelope {PARITY_TOL_APPROX:g}, and their `parity` says "
                "whether they ALSO passed the exact envelope -- a rewrite that changes nothing "
                "measurable is a finding, not a pass. tinygrad has no exact pin, so its row stands "
                "in the approximate regime whenever the sweep has one. Exact rows come first "
                "within each precision. **`REGIME MISMATCH`** is a row whose runner reports "
                "having run under flags its regime does not own (an ambient OCANNL_PROFILE or "
                "OCANNL_TF32_MATMULS reaching an exact cell, say -- the regime is the resolution "
                "of the profile's keys, not the profile's name, and the row names the key and its "
                "source): its number belongs to neither column and is not comparable with "
                "anything -- the sweep fails on it, and the row is kept so the failure is "
                "visible where the numbers are read.\n"
            )
        if any(r.get("ocannl_flags") for r in rows):
            lines.append(
                "A `+KEY=VALUE` after an OCANNL variant is a per-cell flag — an operator "
                "`--cell-flag` (gh-ocannl-1273) or a built-in per-cell search budget "
                "(`CELL_SEARCH_BUDGETS_S`, gh-ocannl-2430): the cell ran with "
                "`--ocannl_<key>=<value>` on its command line, which outranks its regime's "
                "profile and the environment, so the row is its regime with that key set. "
                "The regime gate accepts that declared setting where the runner reports it "
                "resolved, and nothing else.\n"
            )
        budget_rows = [(r, arms) for r in rows if (arms := row_budget_cut_arms(r))]
        if budget_rows:
            has_budget_flag = any(
                flag.startswith(
                    ("--ocannl_tune_call_budget_seconds=", "--ocannl_autotune_budget_seconds=")
                )
                for r, _ in budget_rows
                for flag in (r.get("ocannl_flags") or [])
            )
            flag_note = (
                ", marked `+tune_call_budget_seconds=...` or `+autotune_budget_seconds=...` in "
                "`variant` when set via per-cell flag"
                if has_budget_flag
                else ""
            )
            lines.append(
                "A tuned row whose search hit its wall-clock budget (`budget_cut: true` or "
                f"`state: \"searched-budget-fallback\"` in `results.jsonl`{flag_note}) "
                "is **budget-bounded**: its search stopped before exploring the full candidate "
                "list and is not directly comparable with an uncapped tuned row of another regime "
                "(gh-ocannl-2430, gh-ocannl-2514): "
                + "; ".join(
                    f"{r['framework']}/{r['backend']}/{rendered_variant(r)}/"
                    f"{r.get('precision', 'f32')}{regime_label(regime_of(r))} "
                    f"({', '.join(_budget_arm_text(a) for a in arms)})"
                    for r, arms in budget_rows
                )
                + ".\n"
            )
        unhealthy_rows = [(r, issues) for r in rows if (issues := row_arm_health_issues(r))]
        if unhealthy_rows:
            lines.append(
                "**`SEARCH-HEALTH FAILURE`:** one or more tuned placement arms died "
                "(`terminal_failure`) or had refused timing windows (`timings_contended` / "
                "`timings_unbatched` / `timings_unreadable`), so the search comparison was "
                "incomplete even when pass 2 replayed cleanly (gh-ocannl-2514) — the sweep fails "
                "on it, and the row is kept so the failure is visible where the numbers are read: "
                + "; ".join(
                    f"{r['framework']}/{r['backend']}/{rendered_variant(r)}/"
                    f"{r.get('precision', 'f32')}{regime_label(regime_of(r))} "
                    f"({'; '.join(_arm_health_issue_text(i) for i in issues)})"
                    for r, issues in unhealthy_rows
                )
                + ".\n"
            )
        if any(r.get("precision_mismatch") for r in rows):
            lines.append(
                "**`PRECISION MISMATCH`** is a row whose runner read back tensors, or an autocast "
                "context inside its step, other than the precision the row is labelled with "
                "(gh-ocannl-1208): a weight cast on load, an enclosing autocast, or a requested "
                "precision the runner did not apply. Its number was not measured at its label's "
                "precision -- the sweep fails on it, and the row is kept so the failure is visible "
                "where the numbers are read.\n"
            )
        with_tokens = any(r.get("tokens_per_step") for r in rows)
        # gh-ocannl-644: which process produced the step times. Only a cell that searches or
        # compiles has the distinction, so the column appears only where one was measured.
        with_provenance = any(r.get("provenance") for r in rows)
        if with_provenance:
            lines.append(
                "`pass` says which process produced a searching cell's step times. For the OCANNL "
                "tuned cell, whose protocol splits them: `replay` is the fresh pass-2 process "
                "replaying the cached winner, **`SEARCH PASS`** is the searching process itself — "
                "whose accumulated modules and buffers inflate every launch, so those numbers are "
                "not comparable with the others, and `no search` is a tuned cell that searched "
                "nothing and replayed nothing (autotune_search=false), so it shipped the untuned "
                "default. For a tinygrad `beam` or a `torch.compile` cell, "
                "which search in the timing process by protocol: `same-process` searched here, "
                "`cached` replayed its framework's own cache (so its `compile s` is a replay cost). "
                "A tuned cell's `compile s` carries the same statement about the search pass it "
                "came from: `(cached)` for one that replayed the schedule cache, `(no search)` "
                "for one that searched nothing at all.\n"
            )
        # gh-ocannl-1006: the column appears once any row in the section measured a footprint;
        # rows whose framework offers no device counter print a dash beside them.
        with_peak_memory = any(r.get("peak_memory_bytes") is not None for r in rows)
        if with_peak_memory:
            counters = peak_memory_counters(rows)
            lines.append(
                "`peak MiB` is the peak device footprint over the cell's TIMED STEPS "
                "(gh-ocannl-1006) -- bracketed there rather than read at process exit, so a tuned "
                "cell's schedule search, which allocates a candidate buffer per arm, is not in it. "
                "`\u2014` is a cell whose framework exposes no device counter on this backend (a "
                "pytorch `cpu` row, say): not a zero, and no host-RSS figure is substituted for "
                "it. The counters are NOT one quantity, so every measured row names its own after "
                "the number: "
                + "; ".join(f"`{tag}` = {source}" for tag, source in counters)
                + ". A high-water counter is exact over the window; one sampled at step boundaries "
                "is a lower bound on it, blind to an allocation made and given back within a step. "
                "Requested bytes off an allocator (OCANNL's seam, "
                "`torch.cuda.max_memory_allocated`) are the same quantity as each other and are "
                "NOT the device-wide figure a driver reports -- so rank rows within a counter, and "
                "read across counters only as the orders of magnitude they are.\n"
            )
        # gh-ocannl-1006: the %-of-peak column appears once any row ran the instrument; the
        # Python rows, which have no per-kernel counts, print a dash beside it.
        with_dominant_kernel = any(r.get("dominant_kernel") for r in rows)
        if with_dominant_kernel:
            ceilings = dominant_kernel_ceilings(rows)
            column_timing = dominant_kernel_timing(rows)
            lines.append(
                "`kernel %peak` is the attainment of the cell's DOMINANT KERNEL (gh-ocannl-1006): "
                "of the kernels the cell shipped -- a tuned cell's searched winner included -- the "
                "one that takes longest when each is timed on its own (after the timed steps, "
                "every kernel screened with one isolated timing call, the 24 slowest "
                "re-screened with one call each, and those within 2x of the slowest "
                "re-screened reading re-timed together, gh-ocannl-1763/1818: the median of "
                "`BENCH_RETIME_CALLS` timing "
                "calls under the tuner's `autotune_timing` protocol -- a per-launch time, queued "
                "by default -- whose range rides on the "
                "result line as `seg_ms_lo`/`seg_ms_hi`, gh-ocannl-1694; chosen by measured time, "
                "not by the cost model's own bound, which the column exists partly to check). "
                "`kN/M` is its launch position among M kernels, then its median time, the "
                "`autotune_timing` mode it was measured under in parentheses (gh-ocannl-1860; "
                + (
                    f"`{column_timing}` for every row of this section, since a column mixing modes "
                    "is refused"
                    if column_timing is not None
                    else "no row of this section has a time"
                )
                + ") and the nodes it writes. The "
                "number is its roofline lower bound over that time -- max(ops / peak FLOP/s, "
                "bytes / peak bandwidth) on the cost model's counts -- and `compute` / `memory` "
                "names the leg that binds. Ceilings, matched to the kernel's precision and mma "
                "status: "
                + (
                    "; ".join(
                        f"`{tag}` = {source}: {num(flops, '.3g')} FLOP/s, "
                        f"{num(bandwidth, '.3g')} B/s"
                        for tag, source, flops, bandwidth in ceilings
                    )
                    if ceilings
                    else "none in this section"
                )
                + ". `f32` is the backend's single-precision scalar constant (FMA counted as two); "
                "`f16-native` is twice it, for a kernel whose arithmetic is all 16-bit on a target "
                "where that is native; `mma-<fmt>` (`mma-f16`, `mma-bf16`, `mma-tf32`, `mma-fp8`, "
                "`mma-f32`) is the backend's advisory dense matrix-unit peak for that operand "
                "format (or the scalar ceiling on Apple Silicon Metal, where `simdgroup_matrix` "
                "runs on the shader ALUs; overridable per format with `model_peak_mma_*`; "
                "reporting-only, never feeding autotune ranking, gh-ocannl-1092). These are CLASS "
                "constants (or a machine's `model_peak_*` "
                "override), not this device's measured peak: the column ranks before/after on one "
                "box and certifies nothing about the device -- a number above 100% says the "
                "constant is below this card, not that the kernel beat physics. A small kernel's "
                "per-launch dispatch cost counts against it. Printed only on an exact count: "
                "`approx` is a "
                "kernel whose BINDING leg's op or byte count is an upper bound (the calibration "
                "fit's per-leg rule; an upper bound on the leg that does not bind cannot overtake "
                "the exact one, so it leaves the number exact), "
                "`opaque` one with code the cost model cannot see, `no ceiling` one with nothing "
                "to score against (a C backend without `model_peak_*`, or a GPU tensor-core kernel "
                "whose emitted MMA format has no peak constant or mixes formats), `no kernel` a cell none of whose kernels could be timed alone; `+N "
                "untimed` counts kernels that could not, so the dominant one is dominant among the "
                "rest. `\u2014` is a cell that did not run the instrument: the Python frameworks "
                "expose no per-kernel counts to score.\n"
            )
        # gh-ocannl-1559: the legend appears only in a section that has a substituted row.
        if any(r.get("ship_substituted") for r in rows):
            lines.append(
                "**`SHIPPED UNTUNED`** after a variant says the process that produced the row's "
                "step times shipped the untuned default in place of the schedule its search "
                "measured (the shipping compile substituted it, or every measured result failed "
                "to compile), so the row times untuned code under a tuned name. The `tune` record "
                "in `results.jsonl` names the discarded crown (`substituted_from`).\n"
            )
        # gh-ocannl-626: only cells that tuned something have an emission census to report.
        with_tensorization = any(r.get("tensorization") for r in rows)
        if with_tensorization:
            lines.append(
                "`mma` says what the timed artifact's kernels actually emitted, which is not what "
                "its schedule asked for: `tensorized` is at least one tensor-core / SIMD-tile "
                "emission, **`SCALAR FALLBACK`** is a schedule carrying a `Tensorize` whose every "
                "`Tile_mma` declined at codegen to the lane-0 scalar loop, **`NO MMA EMITTED`** is "
                "one that carries a `Tensorize` and emitted no `Tile_mma` at all, and `—` is an "
                "artifact that never asked for tensor cores. The two shouted verdicts mean the row "
                "is a scalar timing: quoting it as a tensor-core number is the error this column "
                "exists to stop.\n"
            )
        columns = ["framework", "backend", "variant", "precision"]
        if with_regime:
            columns.append("regime")
        columns += ["step p50 ms", "p10", "p90", "queued ms", "compile s"]
        if with_peak_memory:
            columns.append("peak MiB")
        if with_dominant_kernel:
            columns.append("kernel %peak")
        if with_provenance:
            columns.append("pass")
        if with_tensorization:
            columns.append("mma")
        columns.append("parity")
        if with_tokens:
            columns.append("tok/s")
        table = []
        for r in rows:
            s = r["step_ms"]
            parity = r["parity"]
            notes = []
            if parity not in ("REF", "NO-REF") and finite(r.get("parity_max_rel")):
                notes.append(f"{r['parity_max_rel']:.1e}")
            if regime_of(r) != "exact" and r.get("parity_exact_envelope") is not None:
                notes.append(
                    "within exact envelope"
                    if r["parity_exact_envelope"]
                    else "beyond exact envelope"
                )
            if notes:
                parity += f" ({', '.join(notes)})"
            if r.get("diverged_at") is not None:
                parity += f" (loss non-finite from step {r['diverged_at']})"
            elif not r["parity_loss_moved"]:
                parity += " (loss stationary)"
            precision = r.get("precision", "f32")
            if r.get("precision_mismatch"):
                precision = (
                    f"**PRECISION MISMATCH** (dispatched {precision}; ran "
                    f"{r['precision_mismatch']})"
                )
            variant = rendered_variant(r) + (SUBSTITUTED_MARK if r.get("ship_substituted") else "")
            cells = [r["framework"], r["backend"], variant, precision]
            if with_regime:
                mismatch = r.get("regime_mismatch")
                cells.append(
                    f"**REGIME MISMATCH** (dispatched {regime_of(r)}; ran {mismatch})"
                    if mismatch
                    else regime_of(r)
                )
            cells += [
                num(s["p50"], ".3f"),
                num(s["p10"], ".3f"),
                num(s["p90"], ".3f"),
                num(r["queued_step_ms"], ".3f"),
                num(r["compile_s"], ".2f") + COMPILE_S_NOTE.get(r.get("search_pass"), ""),
            ]
            if with_peak_memory:
                cells.append(peak_memory_mib(r))
            if with_dominant_kernel:
                cells.append(dominant_kernel_cell(r))
            if with_provenance:
                cells.append(PROVENANCE_MARK.get(r.get("provenance"), "—"))
            if with_tensorization:
                cells.append(TENSORIZATION_MARK.get(r.get("tensorization"), "—"))
            cells.append(parity)
            if with_tokens:
                tps = r.get("tokens_per_step")
                cells.append(f"{tps * 1000 / s['p50']:,.0f}" if tps and finite(s["p50"]) else "")
            table.append(cells)
        lines += table_lines(columns, table)
    if unavailable:
        # Stated where the matrix is read: a cell missing because the workload cannot express it
        # is not a cell someone forgot to run (gh-ocannl-551).
        lines.append("\n## Cells not applicable\n")
        lines.append(
            "Requested cells this matrix cannot contain — the workload cannot express them, so "
            "their absence above is structural, not an unrun measurement.\n"
        )
        lines += table_lines(
            ["workload", "precision", "why"],
            (
                (display_value(workload), precision, reason)
                for workload, precision, reason in unavailable
            ),
        )
    if skipped:
        # A skipped cell is as absent from the tables as a failed one, and once the run log is gone
        # only this says it was left out on purpose -- and by whom.
        lines.append("\n## Cells skipped\n")
        lines.append(
            "Cells this sweep did not run. Their absence above is a choice, not a measurement and "
            "not a failure.\n"
        )
        lines += table_lines(["cell", "why"], skipped)
    if failures:
        # A cell that produced no result is absent from every table above, and an absent row and a
        # failed one read identically once the report outlives the run log — which is the whole
        # cost of an unattended sweep meeting a wedge (gh-ocannl-760). Named here, with what the
        # sweep did about it, including any cache it quarantined on the way out.
        lines.append("\n## Runner failures\n")
        lines.append(
            "Cells that produced no result line. Their absence from the tables above is a "
            "failure, not a measurement — nothing here is comparable with anything.\n"
        )
        lines.append(
            "The last column is a DIAGNOSTIC, never acceptance: the parity losses a killed cell "
            "saved in its last checkpoint, against the reference and the envelope the cell would "
            "have been gated at -- whether the work before the failure was on course. The cell "
            "still has no result and still fails the sweep.\n"
        )
        lines += table_lines(
            ["cell", "why", "saved losses vs reference (diagnostic, never acceptance)"],
            (
                (
                    f.label,
                    f.note or "no result line",
                    saved_loss_parity(
                        f.checkpoint, f.regime, results, (f.stamp or {}).get("ocannl_flags")
                    ),
                )
                for f in map(lambda f: Failure(*f), failures)
            ),
        )
    text = "\n".join(lines) + "\n"
    # Written only now, after every table row has been rendered: a row `table_row` refuses leaves
    # the output directory as it found it, as the refusals above do.
    with open(out_dir / "results.jsonl", "w") as f:
        for r in results:
            # allow_nan=False so a non-finite value this sweep computed itself cannot slip out as
            # `NaN`: json_safe has already mapped the ones it expects, and anything left is a bug
            # worth raising over rather than writing an unreadable file (gh-ocannl-676).
            f.write(json.dumps(json_safe(r), allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(text)
    print("\n" + text)


def build_arg_parser():
    """The sweep's command line, built without touching anything.

    Separated from `main` so a test can read what the flags actually parse to.  A default
    that lives only in the parser is a claim no other test can reach: `DEFAULT_BEAM_PARALLEL`
    being zero says nothing about the sweep unless `--beam-parallel` is wired to it, and the
    wiring is what an edit here breaks (gh-ocannl-843).  Everything `main` does that touches
    the machine -- the signal handler, the torch probe, the sweep itself -- stays in `main`,
    so calling this is free.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", nargs="*", help="workload names (default: all fixtures)")
    ap.add_argument("--tuned", action="store_true", help="add the OCANNL autotuned variant")
    ap.add_argument(
        "--precision",
        nargs="*",
        default=[],
        type=precision_spec,
        metavar="bf16|f16|f16-static|f16-gatedN",
        help="add OCANNL reduced storage precisions (training workloads: master weights + "
        "storage policy, f16 with dynamic loss scaling; the forward-only gpt workload: "
        "load-time weight conversion; gh-ocannl-492). Precision is an axis independent of "
        "the scheduling variant, so each one requested here is run against every selected "
        "variant — `--tuned --precision bf16` measures tuned bf16, which is the only "
        "tensor-core route on RDNA3/3.5 (gh-ocannl-539). f16-static (fixed scale, no gate) "
        "and f16-gatedN (fused on-device gate sampled every N steps) are the task-5 "
        "gate-cost legs; they need a training workload and are reported as not applicable "
        "on a forward-only one (gh-ocannl-551)",
    )
    ap.add_argument(
        "--materialized",
        action="store_true",
        help="add the OCANNL materialized-activations variant",
    )
    ap.add_argument(
        "--profile",
        nargs="+",
        default=["exact"],
        choices=list(REGIMES),
        metavar="exact|approximate",
        help="numerics regimes to run the matrix in (gh-ocannl-719; default: exact only). "
        "`exact` is the everyday matrix: OCANNL under no profile, torch pinned to `highest` "
        "matmul precision with hand-composed attention, gated at PARITY_TOL. `approximate` runs "
        "every OCANNL cell under --ocannl_profile=approximate (tf32 matmuls, fp16 arithmetic, "
        "fast-math and contraction, the inlining refinement, the rewrite gates as they land) and "
        "every torch cell under torch's own defaults (`high` matmul precision, "
        "scaled_dot_product_attention, cudnn.benchmark), gated at the looser PARITY_TOL_APPROX; "
        "each row and report section names its regime, and an approximate row also reports "
        "whether it passed the exact envelope. The parity reference (pytorch/cpu/eager, exact) "
        "runs whichever regimes are selected; tinygrad, which has no exact pin, runs once and "
        "stands in the approximate regime when one is selected. Both regimes in one sweep put "
        "the before/after in one report",
    )
    ap.add_argument("--nojit", action="store_true", help="add the tinygrad nojit variant")
    ap.add_argument(
        "--torch-compile",
        action="store_true",
        help="add the pytorch torch.compile variant",
    )
    ap.add_argument(
        "--beam",
        type=int,
        default=0,
        metavar="N",
        help="add the tinygrad BEAM=N search variant (0 = off)",
    )
    ap.add_argument(
        "--beam-parallel",
        type=beam_parallel_arg,
        default=DEFAULT_BEAM_PARALLEL,
        metavar="N",
        help="run the tinygrad beam cells with PARALLEL=N — tinygrad's own knob for the "
        f"candidate-compile pool (default {DEFAULT_BEAM_PARALLEL} on the benchmark fleet). N=0 "
        "disables the pool outright and compiles candidates in-process, which is the only "
        "configuration the spawn-pool deadlock cannot occur in; pass N>0 to opt into a parallel "
        "search, with the per-cell cap remaining as its backstop",
    )
    ap.add_argument(
        "--cell-timeout",
        type=cell_timeout_arg,
        default=DEFAULT_CELL_TIMEOUT_S,
        metavar="SECONDS",
        help=f"per-cell wall-clock cap (default {DEFAULT_CELL_TIMEOUT_S:g} s; 0 disables). A "
        "cell over the cap has its whole process group killed and is recorded as a runner "
        "failure, so an unattended sweep meeting a wedged cell loses that cell rather than the "
        "sweep (gh-ocannl-760)",
    )
    ap.add_argument(
        "--no-cache-quarantine",
        action="store_true",
        help="on a killed tinygrad beam cell, leave its kernel cache in place instead of "
        "renaming it aside. The failure still names the risk: a search killed midway leaves a "
        "partial cache.db, and the next run over it reports a `searched` verdict nobody wrote",
    )
    ap.add_argument(
        "--gpu",
        choices=sorted(GPU_DEVICES),
        default="metal" if platform.system() == "Darwin" else "cuda",
        help="GPU backend for the non-CPU column of the matrix (default: metal on macOS, "
        "cuda elsewhere; none = CPU-only matrix)",
    )
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument(
        "--no-fixture-digest-check",
        action="store_true",
        help="measure fixtures whose bytes do not match fixtures/DIGESTS.txt. The digest is "
        "what says which workload a published number is on (gh-ocannl-645); use this only "
        "for a deliberately regenerated fixture you are about to re-record",
    )
    ap.add_argument(
        "--no-skip-cells",
        action="store_true",
        help="run the SKIP_CELLS entries too. Each was observed pathological on one "
        "machine/backend/OS; use this to retest whether the entry still applies here",
    )
    ap.add_argument(
        "--skip-cell",
        action="append",
        default=[],
        type=skip_cell_arg,
        metavar="WORKLOAD/BACKEND/VARIANT[/PRECISION]",
        help="leave one OCANNL cell out of this sweep, in every regime (repeatable; no PRECISION "
        "means every precision), e.g. `gpt2_mini/cc/tuned` to measure a GPU tuned row without "
        "first sitting through an uncapped CPU search. The cell is listed under the report's "
        "skipped cells, so its absence reads as a choice rather than a failure; an entry naming "
        "no cell of the sweep is refused. --no-skip-cells does not override it",
    )
    ap.add_argument(
        "--cell-flag",
        action="append",
        default=[],
        type=cell_flag_arg,
        metavar="[WORKLOAD/BACKEND/VARIANT[/PRECISION]:]KEY=VALUE",
        help="pass --ocannl_<key>=<value> on the command line of the OCANNL cells, in every regime "
        "(repeatable; gh-ocannl-1273). Without a selector it reaches every OCANNL cell; a selector "
        "scopes it, `*` matching anything, e.g. `*/*/tuned:tune_inline_flips=16`. A commandline "
        "key outranks the regime's profile and the environment, so this is how to change a key "
        "the approximate profile sets, which an ambient OCANNL_* variable cannot. The row records "
        "it (`ocannl_flags`), the cell label and the report's variant column name it, and the "
        "regime gate accepts it as declared rather than as a leak. The key must be one "
        "ocannl_config.reference documents and not one the sweep sets itself (backend, profile, "
        "autotune_progress); a selector naming no cell, or two entries setting one key on one "
        "cell, are refused",
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=["ocannl", "pytorch", "tinygrad"],
        help="frameworks to run",
    )
    box_gate.add_arguments(ap)
    return ap


def main():
    args = build_arg_parser().parse_args()
    install_termination_handler()
    fixtures = sorted((HERE / "fixtures").glob("*.safetensors"))
    if args.workloads:
        fixtures = [f for f in fixtures if f.stem in args.workloads]
    if not fixtures and not args.workloads:
        sys.exit("no fixtures found — run gen_fixtures.py first")
    # The box gate (box-gate.sh) before anything touches the machine, over the workloads asked
    # for rather than the ones found: a requested fixture that is absent is a GAP with its repair,
    # not a workload the sweep silently drops.
    box_gate.require(
        "orchestrate.py",
        args,
        HERE / "fixtures",
        args.workloads or [f.stem for f in fixtures],
        run=lambda cmd: run_supporting(cmd).returncode,
    )
    if not fixtures:
        sys.exit("no fixtures found — run gen_fixtures.py first")
    gpu_ocannl, gpu_torch, gpu_tiny = GPU_DEVICES[args.gpu]
    if args.gpu == "hip" and gpu_torch and "pytorch" in args.only:
        # "cuda" only reaches the AMD GPU when torch is a ROCm/HIP build (a stock CPU or
        # CUDA wheel isn't); probe the bench venv and fall back to the CPU-only column.
        probe = run_supporting(
            [str(VENV_PY), "-c", "import sys, torch; sys.exit(0 if torch.version.hip else 1)"],
            capture_output=True,
        )
        if probe.returncode != 0:
            print("torch in the bench venv is not a ROCm/HIP build; "
                  "skipping the PyTorch GPU column", flush=True)
            gpu_torch = None
    if args.gpu == "hip" and gpu_tiny == "AMD" and not os.path.exists("/dev/kfd"):
        # tinygrad's AMD device drives the KFD driver directly; under WSL there is no
        # /dev/kfd (the GPU is reached through /dev/dxg and the WSL HSA runtime), but
        # tinygrad's HIP device goes through the HIP runtime and does reach the GPU.
        print("no /dev/kfd (WSL?); using tinygrad's HIP device for the GPU column", flush=True)
        gpu_tiny = "HIP"

    digests_path = HERE / "fixtures" / fixture_digest.DIGEST_FILE
    digest_entries = fixture_digest.read_digests(digests_path)
    measurement_boxes = fixture_digest.measurement_boxes(digests_path)
    fixture_ids = check_fixture_digests(
        fixtures, digests_path=digests_path, allow_unpinned=args.no_fixture_digest_check
    )

    metas = {fx: read_st_metadata(fx) for fx in fixtures}
    models = {fx: metas[fx].get("model", "mlp") for fx in fixtures}
    operator_skips = set(args.skip_cell)
    cells = dispatchable_cells(
        {
            fx.stem: available_precisions(
                models[fx], metas[fx].get("mode", "train"), args.precision
            )[0]
            for fx in fixtures
        },
        swept_backends(gpu_ocannl) if "ocannl" in args.only else [],
        selected_variants(args),
    )
    unmatched = unmatched_skips(operator_skips, cells)
    if unmatched:
        sys.exit(
            "--skip-cell names no cell of this sweep: "
            + ", ".join("/".join(display_value(p) for p in entry if p) for entry in unmatched)
        )
    # The cells the sweep will actually dispatch: a flag is checked against these, so one whose
    # selector reaches only skipped cells is refused rather than silently applied to nothing.
    run_cells = {c for c in cells if not skip_reason(*c, operator_skips, args.no_skip_cells)}
    problems = flag_problems(args.cell_flag, run_cells)
    if problems:
        sys.exit("; ".join(problems))
    if "ocannl" in args.only and not args.skip_build:
        targets = sorted(
            {f"benchmarks/runners/ocannl/bench_{m}.exe" for m in models.values()}
        )
        run_supporting(["dune", "build", "--root", ".", *targets], cwd=ROOT, check=True)

    results = []
    failures = []
    unavailable = []
    # Cells left out of the sweep on purpose, by SKIP_CELLS or --skip-cell: reported beside the
    # failures, so an absent row says why it is absent.
    skipped = []
    partial = RESULTS_DIR / "partial.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text("")  # fresh run
    # Failures stream too, beside the results (gh-ocannl-760 review). A sweep that is interrupted,
    # terminated or crashed before `report()` otherwise leaves an artifact in which the cell that
    # WEDGED is indistinguishable from one that never ran — losing the cap, the survivor and the
    # quarantine record, which for an unattended run is the whole finding.
    partial_failures = RESULTS_DIR / "partial-failures.jsonl"
    partial_failures.write_text("")

    # What OCANNL configuration the operator's shell was already carrying when the sweep started
    # (gh-ocannl-720). Read once, before a cell can change it, and stamped onto every OCANNL row:
    # the cells inherit this environment, and only the approximate payload's keys are otherwise
    # accounted for.
    ambient = ambient_ocannl_env(os.environ)
    # Which of it the cells' own command lines will outrank (gh-ocannl-1273), said once, up front.
    warning = shadowing_warning(ambient, run_cells, args.profile, args.cell_flag)
    if warning:
        print(warning, flush=True)
    # What the runners are built from, read before any cell runs: a checkpoint a failed cell
    # leaves names only its executable's path, which a later rebuild reuses (gh-ocannl-1209).
    source = source_identity(ROOT)

    # The fixture the cells currently being dispatched are measuring — stamped onto every result
    # so a row, and the report built from it, states its own workload identity (gh-ocannl-645)
    # rather than leaving it to how the operator ran the sweep.
    stamp = {}

    def record_failure(label, note, checkpoint=None, regime=None, cell_stamp=None):
        """The one path a failed cell takes, wherever in the sweep it failed.

        Both the in-memory list the report is built from and the checkpoint an interrupted run
        leaves behind — appended here rather than at each call site, because the tuned search
        pass's own failure went straight to the list and so vanished from the artifact
        (gh-ocannl-760 review).
        """
        failures.append(Failure(label, note, checkpoint, regime, cell_stamp))
        with open(partial_failures, "a") as f:
            # The ambient environment rides on the failure record too: a sweep whose OCANNL cells
            # all failed -- which is what an ambient setting they cannot run under looks like --
            # leaves no result row to carry it, and the checkpoint an interrupted run leaves is
            # then the only artifact there is. It says what the SWEEP inherited, not what a runner
            # read: a failed cell produced no result line to name its framework.
            record = failure_record(
                label, note, ambient, checkpoint,
                provenance=dict(stamp, **source), regime=regime, cell_stamp=cell_stamp,
            )
            f.write(json.dumps(json_safe(record), allow_nan=False) + "\n")

    def run_kept(label, cmd, regime=None, cell_stamp=None, **kwargs):
        """`run_cell_kept` under the sweep's cap. An interrupted cell is recorded, with its
        checkpoint when it left one, before the cancellation propagates: the sweep writes nothing
        else for it."""
        return run_cell_kept(
            label,
            cmd,
            on_interrupted=lambda checkpoint: record_failure(
                label, "interrupted mid-cell", checkpoint, regime, cell_stamp
            ),
            timeout=args.cell_timeout,
            **kwargs,
        )

    def collect(label, cmd, override=None, **kwargs):
        t0 = time.monotonic()
        regime = (override or {}).get("regime")
        # An OCANNL cell's own stamp (`ocannl_cell`) rides in its override, and onto its failure
        # record when there is no row to carry it.
        cell_stamp = {
            k: v
            for k, v in (override or {}).items()
            if k in ("ocannl_flags", "ambient_ocannl_shadowed")
        } or None
        r, note, checkpoint = run_kept(label, cmd, regime, cell_stamp, **kwargs)
        if r:
            r.update(stamp)
            stamp_ambient_env(r, ambient)
            if override:
                r.update(override)
            results.append(r)
            # Stream each cell as it lands so an interrupted run keeps its results. Through
            # json_safe like the final file: an interrupted run's rows are read by the same
            # readers, and a diverged cell is exactly the one an operator interrupts around.
            with open(partial, "a") as f:
                f.write(json.dumps(json_safe(r), allow_nan=False) + "\n")
        else:
            record_failure(label, note, checkpoint, regime, cell_stamp)
        print(f"    cell took {time.monotonic() - t0:.0f}s", flush=True)

    for fx in fixtures:
        name = fx.stem
        # The fixture's name is a file name, so anything a file name can hold: matched raw against
        # the operator's selectors, shown through `display_value` in every label, line and row.
        shown = display_value(name)
        model = models[fx]
        stamp.clear()
        sha, origin = fixture_ids[fx]
        stamp.update(
            fixture_result_stamp(fx, sha, origin, digest_entries, measurement_boxes)
        )
        if "ocannl" in args.only:
            variants = selected_variants(args)
            # Both training runners implement the mixed-precision recipe (master weights, storage
            # policy, f16 loss scaling and its gate-cost legs); the forward-only gpt fixture takes
            # BENCH_PRECISION as load-time weight conversion instead (gh-ocannl-492 task 4). Every
            # scheduling variant composes with every precision (gh-ocannl-529 lifted the
            # runner-side guard), so the OCANNL cells of a backend are the product of the two axes.
            mode = metas[fx].get("mode", "train")
            precisions, not_applicable = available_precisions(model, mode, args.precision)
            for precision, reason in not_applicable:
                unavailable.append((name, precision, reason))
                print(log_line(f"--- {shown} ocannl/*/{precision}: NOT APPLICABLE ({reason})"))
            for backend in swept_backends(gpu_ocannl):
                for precision in precisions:
                    for variant in variants:
                        cell = cell_name(variant, precision)
                        why = skip_reason(
                            name, backend, variant, precision, operator_skips, args.no_skip_cells
                        )
                        if why:
                            print(log_line(f"--- {shown} ocannl/{backend}/{cell}: SKIPPED ({why})"))
                            for regime in args.profile:
                                skipped.append(
                                    (f"{shown} ocannl/{backend}/{cell}{regime_label(regime)}", why)
                                )
                            continue
                        env = cell_env(os.environ, fx, variant, precision)
                        for regime in args.profile:
                            # The regime is a third axis over the cells (gh-ocannl-719): the same
                            # variant and precision, dispatched under the profile that IS the
                            # regime, gated at that regime's envelope, labelled as such. Built-in
                            # per-cell search budgets (`CELL_SEARCH_BUDGETS_S`, gh-ocannl-2430) and
                            # the operator's per-cell flags follow it (gh-ocannl-1273), and are
                            # named in the label like the regime.
                            flags = cell_flags(
                                args.cell_flag, (name, backend, variant, precision), regime=regime
                            )
                            cmd, cell_stamp = ocannl_cell(
                                model, backend, regime, variant, flags, ambient
                            )
                            label = (
                                f"{shown} ocannl/{backend}/{cell}{regime_label(regime)}"
                                + ocannl_flags_note(cell_stamp["ocannl_flags"])
                            )
                            # The cell's identity is what was dispatched, not what the runner chose
                            # to call itself: stamp every axis so a report row cannot silently
                            # collapse two cells (a runner predating gh-ocannl-539 reports a
                            # reduced-precision cell's variant as its precision; the regime is
                            # cross-checked against what the runner resolved by `regime_check`).
                            ident = {
                                "variant": variant,
                                "precision": precision,
                                "regime": regime,
                                **cell_stamp,
                            }
                            if variant == "tuned":
                                # Two-pass protocol: the search leaves the process slower (extra
                                # per-launch overhead from accumulated modules/buffers — measured at
                                # +10.3% on small CUDA kernels behind a 16 s search, and ~0 behind a
                                # 4 s one or on a workload whose steps are milliseconds;
                                # gh-ocannl-675), so pass 1 runs the search and
                                # populates autotune_cache (its compile_s is the search cost), and a
                                # fresh pass-2 process replays the cached winner for the step timings.
                                pass1, note, checkpoint = run_kept(
                                    f"{label} (search pass)",
                                    cmd,
                                    regime,
                                    cell_stamp,
                                    env=env,
                                    cwd=HERE,
                                    on_incomplete=functools.partial(
                                        ocannl_cache_note, cache_dir=ocannl_cache_dir(cmd, env)
                                    ),
                                )
                                if pass1 is None:
                                    record_failure(
                                        f"{label} (search pass)",
                                        note,
                                        checkpoint,
                                        regime,
                                        cell_stamp,
                                    )
                                    continue
                                # What the search pass actually did, which is not derivable from the
                                # compile_s it hands over: a warm autotune_cache makes it a replay, and
                                # autotune_search=false makes it neither a search nor a replay. Both
                                # are legitimate, and both would otherwise be published as a search
                                # cost. Stamped so the report can say which.
                                pass1_verdict = search_provenance(pass1)
                                if pass1_verdict != "SEARCHED":
                                    print(f"    search pass verdict {pass1_verdict}: its compile_s is "
                                          "not a from-scratch search cost", flush=True)
                                pass1_override = {
                                    **ident,
                                    "compile_s": pass1["compile_s"],
                                    "search_pass": pass1_verdict,
                                }
                                pass1_tune = pass1.get("tune")
                                if isinstance(pass1_tune, dict) and pass1_tune.get("ship_substituted") is True:
                                    pass1_override["search_pass_ship_substituted"] = True
                                    pass1_override["search_pass_substituted_from"] = pass1_tune.get(
                                        "substituted_from"
                                    )
                                pass1_arms = search_pass_arm_health(pass1)
                                if pass1_arms is not None:
                                    pass1_override["search_pass_arms"] = pass1_arms
                                collect(label, cmd, env=env, cwd=HERE, override=pass1_override)
                            else:
                                collect(label, cmd, env=env, cwd=HERE, override=ident)
        if "pytorch" in args.only:
            for device in ["cpu"] + ([gpu_torch] if gpu_torch else []):
                for compiled in [False] + ([True] if args.torch_compile else []):
                    regimes = list(args.profile)
                    if device == "cpu" and not compiled and "exact" not in regimes:
                        # The parity reference is the exact CPU eager cell whatever regimes were
                        # selected: without it every approximate row would be NO-REF.
                        regimes.insert(0, "exact")
                    for regime in regimes:
                        collect(
                            f"{shown} pytorch/{device}/{'compiled' if compiled else 'eager'}"
                            f"{regime_label(regime)}",
                            [str(VENV_PY), str(HERE / "runners/pytorch/run.py"), "--fixture", str(fx), "--device", device]
                            + (["--compile"] if compiled else [])
                            + torch_regime_args(regime),
                            # Every torch cell is an f32 cell, stamped as such so the row states
                            # the precision it was requested at beside the one its runner read back
                            # (`effective_precision`; `precision_check`, gh-ocannl-1208).
                            override={"regime": regime, "precision": "f32"},
                        )
        if "tinygrad" in args.only:
            # No exact pin exists for tinygrad, so its cells run once and stand in the approximate
            # regime whenever the sweep has one (gh-ocannl-719).
            tiny_regime = tinygrad_regime(args.profile)
            for device in ["CPU"] + ([gpu_tiny] if gpu_tiny else []):
                for jit in [1] + ([0] if args.nojit else []):
                    collect(
                        f"{shown} tinygrad/{device}/{'jit' if jit else 'nojit'}"
                        f"{regime_label(tiny_regime)}",
                        [str(VENV_PY), str(HERE / "runners/tinygrad/run.py"), "--fixture", str(fx), "--device", device, "--jit", str(jit)],
                        # An f32 cell, stamped as such so the row states the precision it was
                        # requested at beside the one its runner read back (`precision_check`,
                        # gh-ocannl-1262).
                        override={"regime": tiny_regime, "precision": "f32"},
                    )
                if args.beam:
                    # PARALLEL sizes tinygrad's candidate-compile pool (its own knob, read where
                    # the pool is created). The fleet default is 0 because that means no pool at
                    # all; a positive --beam-parallel explicitly opts back into the failure-prone
                    # spawn path, with the cell cap as its backstop (gh-ocannl-843).
                    beam_env = beam_cell_env(os.environ, args.beam_parallel)
                    collect(
                        # The pool is in the LABEL as well as in the row, because a failure has
                        # only the label: a wedged cell records no result, and which pool it
                        # wedged with is the first thing anyone asks (gh-ocannl-760 review).
                        f"{shown} tinygrad/{device}/beam"
                        + ("" if args.beam_parallel is None else f" P={args.beam_parallel}")
                        + regime_label(tiny_regime),
                        [str(VENV_PY), str(HERE / "runners/tinygrad/run.py"), "--fixture", str(fx), "--device", device, "--beam", str(args.beam)],
                        # What pool the search ran with, recorded where the row is read. Without
                        # it the default, `0` and `--beam-parallel 2` all land as `beam` with no
                        # way to tell them apart, while their search costs differ by a factor of
                        # three or four -- so a compile_s from one configuration reads as the
                        # other's (gh-ocannl-760 review). `null` is tinygrad's own default, which
                        # is one worker per logical core on a GPU device and no pool on CPU.
                        override={
                            "beam": args.beam,
                            "beam_parallel": args.beam_parallel,
                            "regime": tiny_regime,
                            "precision": "f32",
                        },
                        env=beam_env,
                        # The one cell whose cache a kill can tear: the beam search writes its
                        # winners into a single sqlite file as it goes (gh-ocannl-760).
                        on_incomplete=lambda killed: quarantine_tinygrad_cache(
                            beam_env, enabled=not args.no_cache_quarantine, killed=killed
                        ),
                    )

    parity_check(results)
    provenance_violations = provenance_check(results)
    tensorization_mismatches = tensorization_check(results)
    substituted = substitution_check(results)
    arm_health_failures = arm_health_check(results)
    budget_cuts = budget_cut_check(results)
    grid_serial = grid_check(results)
    regime_mismatches = regime_check(results)
    shadowing_mismatched = shadowing_check(results)
    precision_mismatches = precision_check(results)
    report(results, RESULTS_DIR, unavailable, failures, ambient=ambient, skipped=skipped)
    ok = True
    if unavailable:
        # Not a failure: these cells were requested but the workload cannot express them. Saying so
        # is the point — an unavailable cell and an unrun one otherwise look identical.
        print(
            log_line(
                f"NOT APPLICABLE: {len(unavailable)} requested cell(s) the workload cannot express: "
                + ", ".join(f"{display_value(w)}/{p}" for w, p, _ in unavailable)
            ),
            flush=True,
        )
    if skipped:
        # Not a failure either, and said for the same reason as NOT APPLICABLE above.
        print(
            log_line(
                f"SKIPPED: {len(skipped)} cell(s) left out of this sweep: "
                + ", ".join(label for label, _ in skipped)
            ),
            flush=True,
        )
    if failures:
        ok = False
        # One line per cell: a timed-out cell's reason carries what was killed and what became of
        # the cache it was writing, which run together into one line is unreadable exactly where
        # an unattended run is read (gh-ocannl-760).
        print(
            log_lines(
                [f"RUNNER FAILURES: {len(failures)} cell(s) produced no result:"]
                + [f"  - {failure_line(f)}" for f in failures]
            ),
            flush=True,
        )
    no_ref = [r for r in results if r["parity"] == "NO-REF"]
    if no_ref and "pytorch" in args.only:
        # The reference cell was requested but is missing — the gate would be vacuous.
        ok = False
        print(
            log_line(f"PARITY GATE: {len(no_ref)} cell(s) have no reference to compare against"),
            flush=True,
        )
    if provenance_violations:
        # Not a parity problem: these cells computed the right thing. Their step times are the
        # search process's, which the two-pass protocol exists to keep out of a report — and which
        # nothing downstream can detect once the numbers are quoted (gh-ocannl-644).
        ok = False
        labels = ", ".join(map(gate_label, provenance_violations))
        print(
            log_line(
                f"PROVENANCE GATE: {len(provenance_violations)} tuned cell(s) reported step times "
                f"from a process that searched: {labels}"
            ),
            flush=True,
        )
    if tensorization_mismatches:
        # Not a gate: a declined `Tile_mma` still computes the right thing, and at some extents
        # declining is the correct decision. It is announced because the number is honest only
        # about a scalar kernel, and the row's variant name says otherwise (gh-ocannl-626) — the
        # failure mode is a reader quoting it as a tensor-core measurement.
        print(log_line(tensorization_notice(tensorization_mismatches)), flush=True)
    if grid_serial:
        # Not a gate either, for the same reason: the serial loop computes the same values, and the
        # renderer keeps it serial deliberately (a launch under the floor, tiles over the cap). It is
        # announced because the timing is a serial loop's under a parallel placement
        # (gh-ocannl-1702), and the row's variant says nothing about it.
        print(log_line(grid_notice(grid_serial)), flush=True)
    if budget_cuts:
        # Not a gate: a wall-clock search budget (e.g. CELL_SEARCH_BUDGETS_S) is a stated
        # budget-bounded fallback rather than a broken measurement (gh-ocannl-2430, gh-ocannl-2514).
        # Announced so a budget cut or searched-budget-fallback on pass 1 stays visible even when
        # pass 2 cleanly replays a cached arm.
        print(log_line(budget_cut_notice(budget_cuts)), flush=True)
    if substituted:
        # Not a parity problem: the substitute computes the right thing, and the tuner substitutes
        # deliberately when its winner cannot ship as measured. It is a gate (gh-ocannl-1613), like
        # the provenance, regime and precision gates: a tuned cell whose step times came from the
        # untuned default must not pass a sweep green, and the report written above still carries
        # its row marked `SHIPPED UNTUNED`.
        ok = False
        print(log_line(substitution_gate(substituted)), flush=True)
    if arm_health_failures:
        # A placement arm that died (`terminal_failure`) or refused timing windows
        # (`timings_contended` / `timings_unbatched` / `timings_unreadable`) invalidates the search
        # comparison even when pass 2 cleanly replays whatever made it into the cache
        # (gh-ocannl-2514, matching gh728_protocol.py and gh834_session.py).
        ok = False
        print(log_line(arm_health_gate(arm_health_failures)), flush=True)
    if regime_mismatches:
        # A row labelled with a regime its process did not run in is worse than a missing row:
        # its number would be quoted as the other regime's (gh-ocannl-719).
        ok = False
        labels = ", ".join(
            f"{gate_label(r)} (runner reports {r['regime_mismatch']})" for r in regime_mismatches
        )
        print(
            log_line(
                f"REGIME GATE: {len(regime_mismatches)} cell(s) ran under a regime other than the "
                f"one dispatched: {labels}"
            ),
            flush=True,
        )
    if shadowing_mismatched:
        # The stamp is the row's account of which inherited settings did not apply; the runner
        # says otherwise, so the account is wrong about the configuration the number was measured
        # under (gh-ocannl-1337).
        ok = False
        labels = ", ".join(
            f"{gate_label(r)} ({r['shadowing_mismatch']})" for r in shadowing_mismatched
        )
        print(
            log_line(
                f"SHADOWING GATE: {len(shadowing_mismatched)} cell(s) whose runner contradicts "
                f"their stamp of the ambient OCANNL_* variables their command line outranks: "
                f"{labels}"
            ),
            flush=True,
        )
    if precision_mismatches:
        # The same defect as a regime mismatch, one level down (gh-ocannl-1208): the row's
        # precision label is what its number is quoted at, and the run says otherwise.
        ok = False
        labels = ", ".join(
            f"{gate_label(r)} (runner ran {r['precision_mismatch']})" for r in precision_mismatches
        )
        print(
            log_line(
                f"PRECISION GATE: {len(precision_mismatches)} cell(s) ran at a precision other "
                f"than their label: {labels}"
            ),
            flush=True,
        )
    failed = [r for r in results if r["parity"] == "FAIL"]
    if failed:
        ok = False
        print(log_line(f"PARITY GATE: {len(failed)} cell(s) FAILED"), flush=True)
    diverged = [r for r in results if r["parity"] == "DIVERGED"]
    if diverged:
        # A cell that ran and blew up, reported as such (gh-ocannl-676). It is a gate failure like
        # any other parity failure, named separately because the finding is different: nothing is
        # wrong with the runner, and the trajectory that shows it is in results.jsonl.
        ok = False
        labels = ", ".join(f"{gate_label(r)} (from step {r['diverged_at']})" for r in diverged)
        print(
            log_line(f"PARITY GATE: {len(diverged)} cell(s) DIVERGED (non-finite loss): {labels}"),
            flush=True,
        )
    stationary = [
        r for r in results if not r["parity_loss_moved"] and r["diverged_at"] is None
    ]
    if stationary:
        ok = False
        labels = ", ".join(map(gate_label, stationary))
        print(
            log_line(f"LOSS-MOVEMENT GATE: {len(stationary)} stationary cell(s): {labels}"),
            flush=True,
        )
    if not ok:
        sys.exit(1)
    print("PARITY GATE: all cells passed", flush=True)


if __name__ == "__main__":
    main()
