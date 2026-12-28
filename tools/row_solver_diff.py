"""Compare two committed revisions using the head's row_solver_probe.ml on both.
For revisions predating the probe, use the launching checkout's committed driver.

Read only the driver's headerless UTF-8 TSVs. Check key arity, uniqueness, counts
and matching keys, without interpreting labels or reconstructing the population.
Compare printed solutions verbatim, ignoring variable IDs only in refusals.
Each side reports all outcomes, including identical unresolved rows.
Pending and other exceptions are unresolved. Crossing the solution boundary
still counts as a loss or gain. Other unresolved changes are informational.

Use trusted, stable checkouts and paths. Only a new directory outside the repo
is accepted for --out. All existing destinations (including symlinks, devices
and FIFOs) refuse. Files inside it are fresh. A failed/interrupted run may
leave partial tables there. Retry with a new directory. Without --out the
tables are temporary. INT, TERM and HUP stop after the current subprocess
and remove the temporary worktree. A hard kill can require manual removal.
"""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DRIVER = "tools/row_solver_probe.ml"
TEMPLATE = "test/einsum/test_row_closure_guess.exe"
# Expected population and number of key columns, independent of the generator.
SETS = {
    "cases": (26992, 5),
    "bounded": (84242, 6),
    "reapply": (138816, 5),
    "later-eq": (8, 2),
    "packed-multi": (1728, 5),
    "tensor": (1298, 3),
    "indexed": (72, 4),
}
KINDS = ("lost", "changed", "new", "refusal-text", "unresolved-changed")
# Row variables and legacy Var numbers, Dim_var.to_string (preserve any
# :name suffix) and the id field of the derived dimension variable sexp.
VARIABLE_ID = re.compile(r"(_var |\bVar |\$|\(id )[0-9]+\b")


def outcome(name, value):
    if value == "pending" or value.startswith(("pending ", "other ")):
        return "unresolved", value
    if value == "refused" or value.startswith("refused "):
        return "refused", VARIABLE_ID.sub(r"\1N", value)
    if name == "packed-multi":
        if re.fullmatch(r"b=\[.*\] o=\[.*\] i=\[.*\] c=[0-9]+ s=(-|\[.*\])", value):
            return "solved", value
    elif value.startswith("[") and value.endswith("]"):
        return "solved", value
    raise ValueError(f"invalid {name} outcome {value!r}")


def read(folder, name):
    expected, columns = SETS[name]
    path = folder / (name + ".tsv")
    rows = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            *fields, value = line.rstrip("\n").split("\t")
            key = tuple(fields)
            if len(key) != columns or not all(key):
                raise ValueError(f"{path}:{number}: invalid key {key}")
            if key in rows:
                raise ValueError(f"{path}:{number}: duplicate key {key}")
            rows[key] = outcome(name, value)
    if len(rows) != expected:
        raise ValueError(f"{path}: got {len(rows)}, expected {expected}")
    return rows


def order_counts(name, side, rows):
    if name in ("cases", "bounded"):
        def verdict(answer):
            kind, value = answer
            return value if kind == "solved" else kind

        pairs = differences = 0
        for key, answer in rows.items():
            if key[1] == "queued" and key[3] == key[4]:
                peer = (key[0], "installed", *key[2:])
                if peer not in rows:
                    raise ValueError(f"{name}: missing order peer {peer}")
                pairs += 1
                differences += verdict(answer) != verdict(rows[peer])
        print(f"{name} {side}: fixed order disagreements {differences}/{pairs}")
    if name == "packed-multi":
        groups = {}
        for (mode, sharing, order, words, bounds), answer in rows.items():
            if sharing == "shared":
                groups.setdefault((mode, words, bounds), set()).add(answer)
        differences = sum(len(values) != 1 for values in groups.values())
        print(f"{name} {side}: shared order disagreements {differences}/{len(groups)}")


def transition(old, new):
    if old == "solved":
        return "changed" if new == "solved" else "lost"
    if new == "solved":
        return "new"
    if old == new == "refused":
        return "refusal-text"
    return "unresolved-changed"


def compare(folder, expected):
    totals = Counter()
    for name in SETS:
        base, head = (read(folder / side, name) for side in ("base", "head"))
        if base.keys() != head.keys():
            raise ValueError(f"{name}: key only in base: {next(k for k in base if k not in head)}")
        for side, rows in (("base", base), ("head", head)):
            outcomes = Counter(kind for kind, _ in rows.values())
            print(f"{name} {side}", *(f"{k}={outcomes[k]}" for k in ("solved", "refused", "unresolved")))
            order_counts(name, side, rows)
        counts = Counter()
        for key, old in base.items():
            new = head[key]
            if old != new:
                kind = transition(old[0], new[0])
                counts[kind] += 1
                print(name, kind, *key, old[1], new[1], sep="\t")
        print(name, len(base), *(f"{k}={counts[k]}" for k in KINDS))
        totals.update(counts)
    failed = False
    for kind, count in expected.items():
        if count is not None and totals[kind] != count:
            print(f"{kind}: got {totals[kind]}, expected {count}")
            failed = True
    return int(failed)


interrupted = None


def interrupt(signum, frame):
    global interrupted
    interrupted = signum


def run(*command, cwd=ROOT):
    # Finish Git registration/removal even when the terminal signals our group.
    result = subprocess.run(command, cwd=cwd, check=True, stdout=subprocess.PIPE,
                            start_new_session=True)
    if interrupted:
        raise ValueError(f"interrupted by signal {interrupted}")
    return result.stdout.decode().rstrip("\n")


def git(*args, cwd=ROOT):
    return run("git", "-c", "core.hooksPath=/dev/null", *args, cwd=cwd)


def revision(ref):
    return git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")


def generate(tree, source, folder, sha, jobs):
    git("checkout", "--quiet", "--detach", sha, cwd=tree)
    folder.mkdir()
    run("dune", "build", "--root", tree, "--build-dir", tree / "_build", "-j", str(jobs),
        TEMPLATE, "test/einsum/ocannl_config",
        "test/config/ocannl_read_config.exe", cwd=tree)
    directory = tree / "_build/default/test/einsum"
    if not (directory / "ocannl_config").is_file():
        raise ValueError(f"{sha}: no test/einsum/ocannl_config")
    backend = run("../config/ocannl_read_config.exe", "--read=backend", "--output=stdout",
                  cwd=directory)
    if backend != "cc":
        raise ValueError(f"{sha}: resolved backend {backend!r}, expected cc")
    probe = source.with_suffix(".exe")
    run(sys.executable, "-B", TOOLS / "build-scratch-probe.py", "--template", TEMPLATE,
        "--src", source, "--out", probe, cwd=tree)
    run(probe, folder, cwd=directory)


def main():
    parser = argparse.ArgumentParser(prog="row-solver-diff.sh", description=__doc__,
                                     allow_abbrev=False)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", help="default HEAD if tracked files are clean")
    ancestry = parser.add_mutually_exclusive_group()
    ancestry.add_argument("--merge-base", action="store_true")
    ancestry.add_argument("--allow-non-ancestor", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("-j", type=int, default=4)
    for kind in KINDS[:-1]:
        default = 0 if kind in ("lost", "changed") else None
        parser.add_argument("--expect-" + kind, type=int, default=default, metavar="N",
                            help=f"exact total across sets (default {'any' if default is None else default})")
    args = parser.parse_args()
    expected = {kind: getattr(args, "expect_" + kind.replace("-", "_")) for kind in KINDS[:-1]}
    if args.j < 1 or any(n is not None and n < 0 for n in expected.values()):
        parser.error("jobs must be positive and expectations nonnegative")

    for name in git("rev-parse", "--local-env-vars").split():
        os.environ.pop(name, None)
    for name in list(os.environ):
        if name.upper().startswith("OCANNL_") or name == "DUNE_BUILD_DIR":
            del os.environ[name]
    os.environ.update(OCANNL_BACKEND="cc", DUNE_JOBS=str(args.j))
    if args.head is None and git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("uncommitted changes: commit them or pass --head HEAD")
    base = revision(args.base)
    head = revision("HEAD" if args.head is None else args.head)
    if args.merge_base:
        base = git("merge-base", base, head)
    elif not args.allow_non_ancestor and base != git("merge-base", base, head):
        raise ValueError("base is not an ancestor of head, use --merge-base or --allow-non-ancestor")

    with tempfile.TemporaryDirectory(prefix="row-solver-") as tmp:
        scratch = Path(tmp).resolve()
        folder = scratch
        if args.out:
            folder = args.out.parent.resolve(strict=True) / args.out.name
            if ROOT in folder.parents or folder == ROOT:
                raise ValueError("--out must be outside the checkout")
            folder.mkdir()
        source = scratch / "probe.ml"
        driver_rev = head if git("ls-tree", head, "--", DRIVER) else revision("HEAD")
        print(f"base={base} head={head} driver={driver_rev} backend=cc", flush=True)
        source.write_text(git("show", f"{driver_rev}:{DRIVER}") + "\n", encoding="utf-8")
        tree = scratch / "tree"
        try:
            git("worktree", "add", "--quiet", "--detach", tree, base)
            for side, sha in (("base", base), ("head", head)):
                generate(tree, source, folder / side, sha, args.j)
        finally:
            if tree.exists():
                git("worktree", "remove", "--force", tree)
        return compare(folder, expected)


def cli():
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    try:
        status = main()
        sys.exit(2 if interrupted else status)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"row-solver-diff: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    cli()
