"""Controls for benchmarks/bin_cells.py, the hermetic bin/ bench driver (gh-ocannl-743).

Arguments: the driver, the stand-in bench `bin_cells_probe.exe`, and the golden of the
`bench_design` test (whose ORDERS table the driver's design must reproduce).

The driver runs end to end against the probe, which is a real OCANNL-linked executable: its
configuration records and result lines come from the library code a bench uses. The ambient sources
the driver exists to clear are planted first -- OCANNL_*, BENCH_* and OMP_* variables, and an
`ocannl_config` above the output directory -- and the cells must not see them.
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest.mock

driver_path, probe, design_golden = (Path(a).resolve() for a in sys.argv[1:4])
sys.path.insert(0, str(driver_path.parent))  # the driver's own imports live beside it
spec = importlib.util.spec_from_file_location("bin_cells", driver_path)
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


failed_claims = []


def claim(label, holds):
    # Printed AND enforced (at the end of this file, so that every failed claim is named): python -O
    # must not erase a verdict while leaving a passing line.
    print(f"{label}: {str(bool(holds)).lower()}")
    if not holds:
        failed_claims.append(label)
        print("FAIL: " + label, file=sys.stderr, flush=True)


def refused(f, exc=ValueError):
    try:
        f()
    except exc:
        return True
    return False


# --- The design is Bench_design's, row for row. -------------------------------------------------
rows, inside = [], False
for line in design_golden.read_text().splitlines():
    if line == "ORDERS":
        inside = True
    elif line == "END ORDERS":
        inside = False
    elif inside:
        head, order = line.split(": ")
        arms, batches, b = map(int, head.split())
        rows.append((arms, batches, b, [int(x) for x in order.split()]))
claim("the design golden carries an ORDERS table", len(rows) >= 40)
claim("design_orders reproduces every row of Bench_design's ORDERS table",
      all(bc.design_orders(arms, batches)[b] == order for arms, batches, b, order in rows))
claim("an odd round count is refused", refused(lambda: bc.design_orders(3, 5)))
claim("no arms is refused", refused(lambda: bc.design_orders(0, 2)))
claim("a budgeted run's order is balanced after every whole block, wherever it stops",
      all(bc.cells.design_balance(arms, bc.cells.budget_orders(arms, 40)[:n])[:2] == (True, True)
          for arms in range(1, 7) for n in range(bc.cells.exact_batches(arms), 41,
                                                 bc.cells.exact_batches(arms))))
claim("every pair of a budgeted run is mirrored, and an odd round count is refused",
      all(order[::-1] == orders[b + 1] for arms in range(1, 7)
          for orders in [bc.cells.budget_orders(arms, 40)]
          for b, order in enumerate(orders) if b % 2 == 0)
      and refused(lambda: bc.cells.budget_orders(3, 41)))

# --- The record reader, on the shapes Utils.config_record_to_json prints. ------------------------
cr = bc.config_records


def rec(key, value, source, layer=None, profile=None, origin=None):
    return json.dumps({"ocannl_config": 1, "key": key, "value": value, "source": source,
                       "layer": source if layer is None else layer, "profile": profile,
                       "origin": origin}, separators=(",", ":"), ensure_ascii=False)


stream = "\n".join([
    rec("backend", "cc", "commandline", origin="--ocannl_backend=cc"),
    "a line the bench printed in between",
    rec("no_config_file", "true", "commandline", origin="--ocannl_no_config_file=true"),
    rec("autotune_rounds", "2", "default"),
    rec("tf32_matmuls", "true", "profile", "commandline", "approximate",
        "--ocannl_profile=approximate"),
    rec("fp_contract", "true", "environment", origin="OCANNL_FP_CONTRACT"),
    rec("log_level", "0", "config_file", origin="/x/ocannl_config"),
    rec("debug_highlight_pcre", "x, commandline y",
        "commandline", origin="--ocannl_debug_highlight_pcre=x, commandline y"),
    rec("debug_highlight_pcre", "x, commandline y",
        "commandline", origin="--ocannl_debug_highlight_pcre=x, commandline y") + "\r",
])
ARGV = ["bench.exe", "--ocannl_backend=cc", "--ocannl_no_config_file=true",
        "--ocannl_profile=approximate", "--ocannl_debug_highlight_pcre=x, commandline y"]
parsed = cr.parse_config_records(stream)
claim("every source shape is read with its value and layer, a repeated identical record once",
      [(k, parsed[k]["value"], parsed[k]["source"], parsed[k]["layer"]) for k in sorted(parsed)]
      == [("autotune_rounds", "2", "default", "default"),
          ("backend", "cc", "commandline", "commandline"),
          ("debug_highlight_pcre", "x, commandline y", "commandline", "commandline"),
          ("fp_contract", "true", "environment", "environment"),
          ("log_level", "0", "config_file", "config_file"),
          ("no_config_file", "true", "commandline", "commandline"),
          ("tf32_matmuls", "true", "profile", "commandline")])
claim("a value holding a Unicode line separator stays one record",
      cr.parse_config_records(rec("k", "a\u2028b\u0085c", "default") + "\n")["k"]["value"]
      == "a\u2028b\u0085c")
GOOD = rec("k", "1", "default")
claim("a tagged line that is not JSON is refused",
      refused(lambda: cr.parse_config_records(GOOD[:-5]), cr.ConfigRecordError))
claim("a schema version this reader does not know is refused",
      refused(lambda: cr.parse_config_records(GOOD.replace(':1,', ':2,', 1)), cr.ConfigRecordError))
claim("a record missing a field, or with a field of the wrong type, is refused",
      refused(lambda: cr.parse_config_records(GOOD.replace(',"origin":null', '')),
              cr.ConfigRecordError)
      and refused(lambda: cr.parse_config_records(GOOD.replace('"value":"1"', '"value":1')),
                  cr.ConfigRecordError))
claim("a source that does not fit its layer, profile and origin is refused",
      all(refused(lambda line=line: cr.parse_config_records(line), cr.ConfigRecordError) for line in [
          rec("fp_contract", "1", "environment", "commandline", origin="OCANNL_FP_CONTRACT"),
          rec("k", "1", "commandline"),
          rec("k", "1", "profile", "commandline", None, "--ocannl_profile=p"),
          rec("k", "1", "default", origin="x"),
          rec("k", "1", "profile", "default", "p", "x")]))
claim("one key resolved two ways is refused",
      refused(lambda: cr.parse_config_records(GOOD + "\n" + rec("k", "2", "environment",
                                                                  origin="OCANNL_FP_CONTRACT")),
              cr.ConfigRecordError))
claim("the prose trace of log_config_sourcing carries no records",
      cr.parse_config_records("Retrieving commandline, environment, or config file variable "
                              "ocannl_backend\nFound cc, commandline --ocannl_backend=cc") == {})
claim("the environment and config-file sources each fail the treatment",
      bc.treatment_problems(parsed, "cc", ARGV)
      == ["ocannl_fp_contract came from the environment",
          "ocannl_log_level came from the config_file"])
claim("a backend other than the pinned one fails the treatment",
      any("not to the pinned 'cuda'" in p for p in bc.treatment_problems(parsed, "cuda", ARGV)))
clean = {k: parsed[k] for k in ("backend", "no_config_file")}
claim("a profile picked outside the command line fails the treatment, whatever its value",
      bc.treatment_problems({**clean, "x": cr.parse_config_records(rec(
          "x", "1", "profile", "environment", "approximate", "OCANNL_PROFILE"))["x"]}, "cc", ARGV)
      == ["ocannl_x came from the environment through a profile picked there"])
claim("a commandline source naming no argument of the cell fails the treatment",
      bc.treatment_problems(clean, "cc", ["bench.exe", "--ocannl_no_config_file=true"])
      == ["ocannl_backend came from a commandline argument the cell was not given: "
          "'--ocannl_backend=cc'"])
claim("no records at all fail the treatment", bc.treatment_problems({}, "cc", ARGV) != [])
claim("two cells of one arm resolving a setting differently are reported",
      bc.consistency_problems([
          {"arm": "a", "cell": 0, "config": {"k": {"value": "1"}}},
          {"arm": "b", "cell": 1, "config": {"k": {"value": "2"}}},
          {"arm": "a", "cell": 2, "config": {"k": {"value": "3"}}}])
      == ["arm a: ocannl_k resolved differently -- '1' in cell(s) 0; '3' in cell(s) 2"])
claim("an execution-neutral setting read in only some cells of an arm is informational",
      bc.consistency_problems([
          {"arm": "a", "cell": 0, "config": {"backend": {"value": "cc"},
                                             "autotune_log": {"value": "false"}}},
          {"arm": "a", "cell": 1, "config": {"backend": {"value": "cc"}}}]) == []
      and bc.consistency_notes([
          {"arm": "a", "cell": 0, "config": {"backend": {"value": "cc"},
                                             "autotune_log": {"value": "false"}}},
          {"arm": "a", "cell": 1, "config": {"backend": {"value": "cc"}}}])
      == ["arm a: ocannl_autotune_log (execution-neutral) read in some cells only -- "
          "'false' in cell(s) 0; not read in cell(s) 1"])
claim("a result-changing or unclassified setting read in only some cells of an arm is reported",
      bc.consistency_problems([
          {"arm": "a", "cell": 0, "config": {"k": {"value": "1"}}},
          {"arm": "a", "cell": 1, "config": {"k": {"value": "1"},
                                             "autotune_timing": {"value": "queued"},
                                             "late": {"value": "x"}}}])
      == [
          "arm a: ocannl_autotune_timing (keyed: timing) read in some cells only -- "
          "not read in cell(s) 0; 'queued' in cell(s) 1 "
          "(check why the arm's cells took different paths, or reclassify as Execution_neutral in "
          "Utils.config_key_classification if it changes no result)",
          "arm a: ocannl_late (unclassified) read in some cells only -- "
          "not read in cell(s) 0; 'x' in cell(s) 1 "
          "(check why the arm's cells took different paths, or classify in "
          "Utils.config_key_classification and refresh "
          "test/operations/digest_completeness.expected)"])
CHK = ',"check":"passed","check_note":""}'
claim("a well-formed result line is read with its check",
      bc.parse_results('bench-result: {"variant":"v","seconds":0.5' + CHK)
      == [("v", 0.5, "passed", "")])
claim("a non-finite or non-positive result is refused",
      refused(lambda: bc.parse_results('bench-result: {"variant":"v","seconds":null' + CHK))
      and refused(lambda: bc.parse_results('bench-result: {"variant":"v","seconds":0' + CHK))
      and refused(lambda: bc.parse_results('bench-result: {"variant":"v","seconds":NaN' + CHK)))
claim("a result line that is JSON but not an object is refused as unusable",
      refused(lambda: bc.parse_results("bench-result: []")))
claim("a result that does not state its output check is refused",
      refused(lambda: bc.parse_results('bench-result: {"variant":"v","seconds":0.5}'))
      and refused(lambda: bc.parse_results(
          'bench-result: {"variant":"v","seconds":0.5,"check":"maybe","check_note":""}')))
claim("the sign test is exact", (bc.sign_test_p(12, 12), bc.sign_test_p(6, 12),
                                  round(bc.sign_test_p(10, 12), 6)) == (2 / 4096, 1.0, 0.038574))

# --- End to end, against the probe, with every ambient source planted. --------------------------
with tempfile.TemporaryDirectory() as scratch:
    scratch = Path(scratch)
    (scratch / "ocannl_config").write_text("autotune_bound_pruning=true\nbackend=metal\n")
    env = {**os.environ, "OCANNL_AUTOTUNE_BOUND_PRUNING": "true", "OCANNL_AUTOTUNE_TIMING": "isolated",
           "BENCH_TUNE": "1", "OMP_NUM_THREADS": "3", "CUDA_LAUNCH_BLOCKING": "1",
           "DATABASE_URL": "postgres://u:s3cret@h/db"}

    def drive(out, *argv):
        return subprocess.run([sys.executable, str(driver_path), "--exe", str(probe), "--backend",
                               "cc", "--out", str(scratch / out), *argv], env=env,
                              capture_output=True, text=True)

    def drive_exes(out, *argv):
        return subprocess.run([sys.executable, str(driver_path), "--backend", "cc", "--out",
                               str(scratch / out), *argv], env=env, capture_output=True, text=True)

    # The stream and the function are one list: the probe's [records] mode prints
    # Utils.resolved_config on stdout, after the same run streamed it on stderr.
    (scratch / "direct").mkdir()
    direct = subprocess.run([str(probe), "--ocannl_no_config_file=true", "--ocannl_backend=cc",
                             "--ocannl_log_config_json=true", "records"], cwd=scratch / "direct",
                            env=env, capture_output=True, text=True)
    streamed = [l for l in direct.stderr.splitlines() if l.startswith(cr.TAG)]
    claim("the stream on stderr is, line for line, the records the function returns",
          direct.returncode == 0 and streamed and streamed == direct.stdout.splitlines())
    seen = cr.parse_config_records(direct.stderr)
    claim("the stream opens with the bootstrap settings and carries a read made late in main",
          [k for k in seen][:5] == ["log_config_sourcing", "log_config_json", "no_config_file",
                                    "suppress_welcome_message", "profile"]
          and seen.get("debug_highlight_pcre", {}).get("source") == "default")
    claim("the stream names each source: an argv element, a planted variable",
          seen.get("backend", {}).get("origin") == "--ocannl_backend=cc"
          and seen.get("log_config_json", {}).get("origin") == "--ocannl_log_config_json=true"
          and [seen.get("autotune_timing", {}).get(f) for f in ("value", "origin")]
          == ["isolated", "OCANNL_AUTOTUNE_TIMING"])

    run = drive("ab", "--rounds", "4", "--arm", "slow=0.004",
                "--arm", "fast=0.002 --ocannl_autotune_timing=isolated")
    claim("a clean run exits 0", run.returncode == 0)
    records = [json.loads(l) for l in (scratch / "ab/cells.jsonl").read_text().splitlines()]
    manifest = json.loads((scratch / "ab/manifest.json").read_text())
    claim("every round runs every arm, in the design's order",
          [(r["round"], r["arm"]) for r in records]
          == [(rnd, ["slow", "fast"][a]) for rnd, order in enumerate(bc.design_orders(2, 4))
              for a in order])
    claim("the planted variables are cleared, by name",
          {"OCANNL_AUTOTUNE_BOUND_PRUNING", "OCANNL_AUTOTUNE_TIMING", "BENCH_TUNE",
           "OMP_NUM_THREADS"} <= set(manifest["cleared"]))
    claim("a device runtime control passes through and is recorded with its value",
          manifest["runtime_controls"].get("CUDA_LAUNCH_BLOCKING") == "1"
          and "CUDA_LAUNCH_BLOCKING=1" in run.stdout)
    claim("toolchain variables are recorded by value, every other variable by name only",
          manifest["environment_values"].get("PATH") == os.environ.get("PATH")
          and "DATABASE_URL" in manifest["environment_names"]
          and "DATABASE_URL" not in manifest["environment_values"]
          and "s3cret" not in (scratch / "ab/manifest.json").read_text())
    claim("each arm's kernel compiler is resolved from ocamlc -config and fingerprinted",
          set(manifest["kernel_compilers"]) == {"slow", "fast"}
          and all(len(c.get("sha256", "")) == 64 and os.path.isfile(c["resolved"])
                  for c in manifest["kernel_compilers"].values()))
    with unittest.mock.patch.object(bc.cells, "sha256", side_effect=PermissionError(13, "denied")) as read:
        unreadable = bc.cells.kernel_compiler(shlex.quote(str(probe)), env, scratch / "unused")
    claim("a kernel compiler that cannot be read is recorded as unknown",
          read.call_count == 1 and unreadable.get("error", "").endswith("cannot be read: denied"))
    claim("no cell resolved a setting from the environment or a config file",
          all(e["source"] in ("commandline", "default")
              for r in records for e in r["config"].values()))
    claim("the planted settings resolved to their defaults",
          all(r["config"]["autotune_bound_pruning"]["value"] == "false"
              and r["config"]["backend"]["value"] == "cc" for r in records))
    claim("each cell kept its streams in a directory of its own under the output directory",
          all((scratch / "ab/cells" / f"{r['cell']:03d}-{r['arm']}" / "stderr").read_text()
              for r in records))
    claim("each cell's command line is the driver's pins, then the arm's arguments",
          all(r["argv"][:4] == [str(probe), "--ocannl_backend=cc", "--ocannl_no_config_file=true",
                                "--ocannl_log_config_json=true"] for r in records)
          and {tuple(r["argv"][4:]) for r in records}
          == {("0.004",), ("0.002", "--ocannl_autotune_timing=isolated")})
    report = run.stdout
    claim("report.md is what was printed", (scratch / "ab/report.md").read_text() == report)
    # The report from its arms on: the identity block names this host and binary.
    print(report[report.index("## Arms"):report.index("## Resolved configuration")], end="")
    section = report[report.index("What the arms differ by"):]
    print(section[:section.index("Every setting")], end="")
    print(report[report.index("## Cells"):], end="")

    # Keep the default report golden above independent of the opt-in comparisons.
    named = ("--pair", "B:C", "--pair", "C:B")
    three = ("--rounds", "2", "--arm", "A=0.008", "--arm", "B=0.004", "--arm", "C=0.002")
    paired_run = drive("three", *three, *named)

    def rereport(*argv):
        return subprocess.run([sys.executable, str(driver_path), "report", str(scratch / "three"),
                               *argv], capture_output=True, text=True)

    replay = rereport(*named)
    default = rereport()
    expected_rows = {"C": ["probe", "B", "2", "2.000", "2.000-2.000", "0 of 2", "0.5"],
                     "B": ["probe", "C", "2", "0.500", "0.500-0.500", "2 of 2", "0.5"]}
    if paired_run.returncode or replay.returncode or paired_run.stdout != replay.stdout:
        raise SystemExit(f"named comparisons failed to round-trip: {paired_run.stderr}{replay.stderr}")
    for ref, expected in expected_rows.items():
        section = replay.stdout.partition(f"## Paired against {ref} (")[2].split("\n## ", 1)[0]
        rows = [[col.strip() for col in line.strip("|").split("|")]
                for line in section.splitlines() if line.startswith("|")]
        if expected not in rows or f"## Paired against {ref} (" in default.stdout:
            raise SystemExit(f"wrong named comparison against {ref}: {rows!r}")
    for bad_pair in (drive("unknown_pair", *three, "--pair", "B:missing"),
                     rereport("--pair", "B:missing")):
        if bad_pair.returncode != 2 or "unknown arm 'missing'" not in bad_pair.stderr:
            raise SystemExit(f"wrong refusal for an unknown arm: {bad_pair.stderr}")
    if (scratch / "unknown_pair").exists():
        raise SystemExit("an unknown arm started a run")

    # --- A time budget (gh-ocannl-3185), on a clock only the cells move. ----------------------------
    def budgeted(out, cost, *argv, stop_at=None, finish=0, partial=0):
        """`main` in this process over real cells, where cell `i` takes `cost(i)` seconds and each
        arm's compiler lookup `finish`. The first `partial` cells time out before they read the
        compiler setting."""
        clock, ran = [1000.0], []
        run_in_group = bc.cells.run_in_group

        def timed(cmd, *rest):
            if cmd[0] != str(probe):
                clock[0] += finish  # ocamlc -config
                return run_in_group(cmd, *rest)
            if len(ran) == stop_at:
                raise KeyboardInterrupt
            status = run_in_group(cmd, *rest)
            if len(ran) < partial:
                stderr = Path(rest[-1].name)
                lines = stderr.read_text().splitlines(keepends=True)
                kept = [l for l in lines if '"cc_backend_compiler_command"' not in l]
                if len(kept) != len(lines) - 1:
                    raise SystemExit("FAIL: the probe did not record its compiler setting once")
                stderr.write_text("".join(kept))
                status = "timeout"
            clock[0] += cost(len(ran))
            ran.append(cmd)
            return status
        fake = types.SimpleNamespace(monotonic=lambda: clock[0])
        printed = io.StringIO()
        bc.time = bc.cells.time = fake
        bc.cells.run_in_group = timed
        bc.cells.install_cancellation = lambda _driver: None
        try:
            with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
                status = bc.main(["--exe", str(probe), "--backend", "cc", "--out",
                                  str(scratch / out), "--arm", "slow=0.004", "--arm", "fast=0.002",
                                  *argv])
        except KeyboardInterrupt:
            status = "interrupted"
        finally:
            bc.time = bc.cells.time = time
            bc.cells.run_in_group = run_in_group
        return status, printed.getvalue(), len(ran)

    def report_dirs(*dirs):
        return subprocess.run([sys.executable, str(driver_path), "report",
                               *(str(scratch / d) for d in dirs)], capture_output=True, text=True)

    def rounds_line(text):
        return next((l for l in text.splitlines() if l.startswith("- rounds: ")), None)

    # Two arms: a pair of rounds is four cells.
    status, text, ran = budgeted("budget", lambda _: 5, "--rounds", "40", "--budget", "110")
    print(rounds_line(text))
    claim("a run under a budget ends at the last whole pair that fits, clean",
          status == 0 and ran == 20 and "2 arm(s) x 10 rounds" in text
          and "- every cell clean" in text)
    saved = json.loads((scratch / "budget/manifest.json").read_text())
    claim("its manifest states the rounds that were run",
          saved["rounds"] == len(saved["orders"]) == 10
          and saved["budget"] == {"seconds": 110.0, "max_rounds": 40, "elapsed_s": 100.0})
    again = report_dirs("budget")
    claim("its report re-renders as it was printed", again.returncode == 0 and again.stdout == text)
    status, text, ran = budgeted("budget_exact", lambda _: 5, "--rounds", "40", "--budget", "100")
    claim("a pair that would end on the budget is run", ran == 20)
    status, text, ran = budgeted("budget_slow", lambda i: 8 if 4 <= i < 8 else 5, "--rounds", "40",
                                 "--budget", "100")
    print(rounds_line(text))
    claim("the longest pair so far is the forecast, not the last one", status == 0 and ran == 12)
    status, text, ran = budgeted("budget_first", lambda _: 30, "--rounds", "40", "--budget", "100")
    print(rounds_line(text))
    claim("the first pair is run whole, and an overrun is stated", status == 0 and ran == 4)
    status, text, ran = budgeted("budget_ample", lambda _: 5, "--rounds", "2", "--budget", "1000")
    print(rounds_line(text))
    claim("--rounds is the most a budget runs", status == 0 and ran == 4)
    status, _, ran = budgeted("budget_cut", lambda _: 5, "--rounds", "4", "--budget", "1000",
                              stop_at=4)
    cut = report_dirs("budget_cut")
    claim("a budgeted run that was interrupted reads as incomplete, not as stopped by its budget",
          status == "interrupted" and ran == 4 and cut.returncode == 1
          and "the saved run is incomplete: 4 of 8 planned cells have no record" in cut.stdout)
    late = drive("budget_late", "--budget", "0.000000001")
    claim("a budget used up before the first pair runs no cell, says so, and reads as incomplete",
          late.returncode == 1 and "no cell was run" in late.stderr
          and not (scratch / "budget_late/cells").exists()
          and "is incomplete: 6 of 6 planned" in report_dirs("budget_late").stdout)
    status, text, ran = budgeted("budget_finish", lambda _: 5, "--rounds", "2", "--budget", "100",
                                 finish=30)
    claim("the time a run took includes its compiler lookups",
          status == 0 and "the run took 80.0 s" in text)
    status, text, ran = budgeted("budget_lookup", lambda _: 5, "--rounds", "40", "--budget", "100",
                                 finish=30)
    claim("the first pair's compiler lookups are no part of the forecast of the next",
          status == 0 and ran == 8 and "the run took 100.0 s" in text)
    claim("a budget that is no positive time is refused",
          all(drive("budget_bad", f"--budget={b}").returncode != 0
              and not (scratch / "budget_bad").exists() for b in ("0", "-5", "nan", "inf")))

    # --- Pooling two runs (gh-ocannl-3185). -----------------------------------------------------
    second = drive("ab2", "--rounds", "2", "--arm", "slow=0.004",
                   "--arm", "fast=0.002 --ocannl_autotune_timing=isolated")
    claim("a second run of the same arms is clean", second.returncode == 0)

    def edited(name, source="ab2", manifest=None, records=None, keep=None):
        """A copy of a finished run as another run, its manifest and records passed through edits."""
        shutil.copytree(scratch / source, scratch / name)
        m = json.loads((scratch / name / "manifest.json").read_text())
        rs = [json.loads(l) for l in (scratch / name / "cells.jsonl").read_text().splitlines()]
        m["started"] += name
        for r in rs:
            r["wall_s"] += 1
            if records is not None:
                records(r)
        if manifest is not None:
            manifest(m)
        (scratch / name / "manifest.json").write_text(json.dumps(m))
        (scratch / name / "cells.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rs[:keep]))
        return name

    # The second window is three times slower: only a pairing within each run's rounds keeps 0.5.
    def slower(r):
        r["results"] = [[v, 3 * s, c, n] for v, s, c, n in r["results"]]
    pooled = report_dirs("ab", edited("ab2_slower", records=slower))
    claim("two runs of the same binaries and settings are pooled", pooled.returncode == 0)
    print(pooled.stdout[pooled.stdout.index("## Times per run"):pooled.stdout.index("## Modes")],
          end="")
    claim("the pooled design is computed over both runs' rounds",
          "2 arm(s) x 6 rounds; every pair exchanged: true; position histograms equal: true"
          in pooled.stdout)
    claim("the pooled report names each run and its rounds",
          [l.split(", started")[0] for l in pooled.stdout.splitlines()
           if l.startswith("- pooled run")]
          == [f"- pooled run {bc.display_value(str(scratch / d))}: rounds {rs}, cells from {c}, commit "
              + bc.display_value(manifest["commit"])
              for d, rs, c in (("ab", "0-3", 0), ("ab2_slower", "4-5", 8))])
    claim("the pooled cells are numbered through",
          [row.split("|")[1:3] for row in pooled.stdout[pooled.stdout.index("## Cells"):].splitlines()
           if row.startswith("| ") and row[2].isdigit()]
          == [[f" {c} ", f" {c // 2} "] for c in range(12)])
    three_runs = report_dirs("ab", "ab2", "ab2_slower")
    claim("three runs are pooled as two are",
          three_runs.returncode == 0 and "2 arm(s) x 8 rounds" in three_runs.stdout)
    budget_pool = report_dirs("budget", "budget_slow")
    claim("budgeted runs that stopped at different rounds are pooled, each with how it ended",
          budget_pool.returncode == 0 and "2 arm(s) x 16 rounds" in budget_pool.stdout
          and rounds_line(budget_pool.stdout) is None
          and all(f"; {n} run of at most 40 under --budget" in budget_pool.stdout for n in (10, 6)))

    def other_names(m):
        m.update(commit="0" * 40, executable="/elsewhere/bench.exe", cleared=["BENCH_OTHER"],
                 environment_names=["SSH_TTY"])
    other = report_dirs("ab", edited("ab2_names", manifest=other_names))
    claim("the checkout's commit, the executable's path and the session's variables may differ",
          other.returncode == 0)
    claim("a pooled report names every commit its executables came from",
          any(l.startswith("- commit: ") and "0" * 40 in l and "a prebuilt binary" in l
              for l in other.stdout.splitlines()))

    # One executable, named through either option and under two names, by the driver itself.
    twin = scratch / ("renamed_" + probe.name)
    shutil.copy2(probe, twin)
    sharing = ("--rounds", "2", "--arm", "slow=0.004", "--arm", "fast=0.002")
    for out, *exes in (("exe_one", "--exe", probe), ("exe_two", "--exe", twin),
                       ("exe_same", "--exe", probe, "--arm-exe", f"fast={probe}"),
                       ("exe_copy", "--exe", probe, "--arm-exe", f"fast={twin}"),
                       ("exe_arms", "--arm-exe", f"slow={twin}", "--arm-exe", f"fast={probe}")):
        if drive_exes(out, *map(str, exes), *sharing).returncode:
            raise SystemExit(f"FAIL: {out} did not run")
    claim("one executable is the same however the command line names it",
          all(report_dirs(a, b).returncode == 0
              for a, b in (("exe_one", "exe_two"), ("exe_same", "exe_copy"),
                           ("exe_copy", "exe_same"), ("exe_one", "exe_arms"))))

    # ab.py names a commit for each arm; a direct run of the same executables names none.
    def revisions(m):
        for arm, commit in zip(m["arms"], ("a" * 40, "b" * 40)):
            arm["commit"] = commit
    edited("exe_revisions", source="exe_arms", manifest=revisions)
    claim("each arm's commits are named whichever run is given first",
          all(f"- executable ({arm}): {commit}, sha256" in report_dirs(*dirs).stdout
              for dirs in (("exe_arms", "exe_revisions"), ("exe_revisions", "exe_arms"),
                           ("exe_one", "exe_revisions"))
              for arm, commit in (("slow", "a" * 40), ("fast", "b" * 40))))

    def not_pooled(label, said, first="ab", **edits):
        run = report_dirs(first, edited("ab2_" + "".join(c if c.isalnum() else "_" for c in label),
                                        source="ab2" if first == "ab" else first, **edits))
        claim(f"not pooled: {label}",
              run.returncode == 2 and not run.stdout and "not pooled" in run.stderr
              and said in run.stderr)

    def setting(key, value):
        return lambda m: m.__setitem__(key, value)

    def entry(key, k, value):
        return lambda m: m[key].__setitem__(k, value)

    def arm_entry(k, value):
        return lambda m: m["arms"][1].__setitem__(k, value)
    not_pooled("another executable", "differ in arm slow.executable_sha256",
               manifest=setting("executable_sha256", "0" * 64))
    not_pooled("another executable for one arm", "differ in arm fast.executable_sha256",
               manifest=arm_entry("executable_sha256", "0" * 64))
    edited("undigested", manifest=setting("executable_sha256", None))
    not_pooled("no executable digest in either", "records no sha256", first="undigested")
    not_pooled("another backend", "differ in backend", manifest=setting("backend", "multidev_cc"))
    not_pooled("other common arguments", "differ in common_args",
               manifest=setting("common_args", ["x"]))
    not_pooled("other arm arguments", "differ in arm fast.args", manifest=arm_entry("args", ["0.002"]))
    not_pooled("another arm environment", "differ in arm fast.env.OMP_NUM_THREADS",
               manifest=arm_entry("env", {"OMP_NUM_THREADS": "2"}))
    not_pooled("another reference arm", "differ in arms", manifest=lambda m: m["arms"].reverse())
    not_pooled("another common environment", "differ in common_env.OMP_NUM_THREADS",
               manifest=setting("common_env", {"OMP_NUM_THREADS": "2"}))
    not_pooled("other content in a stated file", "differ in stated_files./f",
               manifest=setting("stated_files", {"/f": "0" * 64}))
    not_pooled("another reader", "does not record metrics", manifest=setting("reader", "record"))
    not_pooled("another cell cap", "differ in cell_timeout_s", manifest=setting("cell_timeout_s", 5))
    for key in ("host", "system", "cpu"):
        not_pooled(f"another box ({key})", f"differ in {key}", manifest=setting(key, "other"))
    not_pooled("another runtime control", "differ in runtime_controls.CUDA_LAUNCH_BLOCKING",
               manifest=entry("runtime_controls", "CUDA_LAUNCH_BLOCKING", "0"))
    not_pooled("another toolchain variable", "differ in environment_values.CFLAGS",
               manifest=entry("environment_values", "CFLAGS", "-O0 -other"))
    not_pooled("another kernel compiler", "differ in kernel_compilers.fast",
               manifest=entry("kernel_compilers", "fast", {"command": "", "resolved": "/cc",
                                                           "sha256": "0" * 64}))
    not_pooled("an unidentified kernel compiler", "does not know arm fast's kernel compiler",
               manifest=entry("kernel_compilers", "fast", {"error": "none"}))
    not_pooled("a manifest key this reader does not know", "differ in later_setting",
               manifest=setting("later_setting", "on"))
    not_pooled("a key only one run records, as null", "differ in later_setting",
               manifest=setting("later_setting", None))
    not_pooled("a manifest lacking a compared key", "does not record stated_files",
               manifest=lambda m: m.pop("stated_files"))
    not_pooled("an arm that resolved a setting differently",
               "arm fast: ocannl_autotune_bound_pruning resolved differently",
               records=lambda r: r["config"]["autotune_bound_pruning"].__setitem__(
                   "value", "true" if r["arm"] == "fast" else "false"))
    shutil.copytree(scratch / "ab", scratch / "ab_copy")
    for name in ("undated", "undated_copy"):
        edited(name, manifest=lambda m: m.pop("started"))
    claim("not pooled: one run given twice, or with its copy",
          all(run.returncode == 2 and "are the same run" in run.stderr
              for run in (report_dirs("ab", "ab"), report_dirs("ab", "ab_copy"),
                          report_dirs("ab2", "ab", "ab_copy"),
                          report_dirs("undated", "undated_copy"))))
    claim("two runs whose cells read alike are told apart by when they started",
          report_dirs("ab2", edited("ab2_alike", manifest=lambda m: None)).returncode == 0
          and report_dirs("ab2_alike", edited("ab2_alike2", manifest=lambda m: None)).returncode
          == 0)
    partial = report_dirs("ab", edited("ab2_partial", keep=3))
    claim("an incomplete run among the pooled ones is a fault of the pooled report",
          partial.returncode == 1
          and "is incomplete: 1 of 4 planned cells have no record" in partial.stdout)

    # --- Pooling a run that was cut off on a C backend (gh-ocannl-3277). ---------------------------
    for backend in ("cc", "multidev_cc"):
        def on_backend(out, stop_at=None):
            return budgeted(f"{backend}_{out}", lambda _: 5, "--rounds", "4", "--backend", backend,
                            stop_at=stop_at)[0]
        ended = on_backend("whole"), on_backend("cut", 4)
        whole, cut = f"{backend}_whole", f"{backend}_cut"
        pools = [report_dirs(*dirs) for dirs in ((whole, cut), (cut, whole))]
        claim(f"a run on {backend} cut off after a pair of rounds is pooled, as a fault",
              ended == (0, "interrupted")
              and all(p.returncode == 1 and "2 arm(s) x 8 rounds" in p.stdout
                      and "| probe | fast | 6 | 0.500 |" in p.stdout
                      and "is incomplete: 4 of 8 planned cells have no record" in p.stdout
                      for p in pools))
    # The probe stands in for a stated compiler: any file but the default one.
    stated_compiler = ("--rounds", "4", "--",
                       f"--ocannl_cc_backend_compiler_command={shlex.quote(str(probe))}")
    budgeted("compiler_whole", lambda _: 5, *stated_compiler)
    budgeted("compiler_partial", lambda _: 5, *stated_compiler, stop_at=6, partial=1)
    pool = report_dirs("compiler_whole", "compiler_partial")
    claim("a first cell that stopped before it read its compiler setting does not settle the arm's",
          json.loads((scratch / "compiler_partial/manifest.json").read_text())
          .get("kernel_compilers", {}).get("slow", {}).get("resolved") == os.path.realpath(probe)
          and pool.returncode == 1 and "timed out" in pool.stdout)
    status, text, ran = budgeted("compiler_unread", lambda _: 5, *stated_compiler, partial=8)
    unread = json.loads((scratch / "compiler_unread/manifest.json").read_text())["kernel_compilers"]
    claim("an arm none of whose cells read its compiler setting has an unknown compiler",
          status == 1 and ran == 8 and set(unread) == {"slow", "fast"}
          and all(set(c) == {"error"} for c in unread.values())
          and all(f"- kernel compiler ({arm}): UNKNOWN: " in text for arm in unread))
    late = bc.cells.kernel_compilers(
        [{"label": "a"}],
        [{"arm": "a", "config": config}
         for config in (None, {}, {"backend": {"value": "cc"}},
                        {"cc_backend_compiler_command": {"value": shlex.quote(str(probe))}})],
        env, scratch)
    claim("without a clean cell, the first one that read the compiler setting names the compiler",
          late["a"].get("resolved") == os.path.realpath(probe))
    # Two arms: the first cell is one arm's, so the other's compiler is not known yet.
    for n in (0, 1):
        for twin_run in ("", "_twin"):
            budgeted(f"cut_{n}{twin_run}", lambda _: 5, "--rounds", "4", stop_at=n)
    for n, said in ((0, "does not record kernel_compilers"),
                    (1, "does not record arm fast's kernel compiler")):
        claim(f"not pooled: a run cut off after {n} of its two arms' first cells",
              all(p.returncode == 2 and said in p.stderr
                  for p in (report_dirs("cc_whole", f"cut_{n}"),
                            report_dirs(f"cut_{n}", f"cut_{n}_twin"))))

    bad = drive("bad", "--rounds", "2", "--arm", "ok=0.001", "--arm", "fails=fail",
                "--arm", "nonfinite=nonfinite")
    claim("a failing cell fails the run", bad.returncode == 1)
    print(bad.stdout[bad.stdout.index("## Verdict"):], end="")

    silent = drive("silent", "--rounds", "2", "--arm", "quiet=silent")
    claim("a cell reporting no result fails the run",
          silent.returncode == 1 and "reported no bench-result line" in silent.stdout)
    wrong = drive("wrong", "--rounds", "2", "--arm", "w=wrong")
    claim("a variant that failed its output check fails the run",
          wrong.returncode == 1
          and "probe failed its output check: differs from the oracle" in wrong.stdout)
    unchecked = drive("unchecked", "--rounds", "2", "--arm", "u=unchecked")
    claim("an unchecked variant is measured, and reported as unchecked with its reason",
          unchecked.returncode == 0
          and "- probe (u): no oracle for this one" in unchecked.stdout)
    twice = drive("twice", "--rounds", "2", "--arm", "dup=twice")
    claim("a cell reporting one variant twice fails the run",
          twice.returncode == 1 and "a variant reported twice: probe" in twice.stdout)

    # --- The shared runner's front-end features (gh-ocannl-1565). ------------------------------
    refused_run = drive("refused", "--rounds", "2", "--arm", "r=refused")
    claim("a run whose only faults are cells refusing their measurement exits 3, though they "
          "reported no result",
          refused_run.returncode == 3 and "refused its measurement (exit 3)" in refused_run.stdout
          and "reported no bench-result line" not in refused_run.stdout)
    mixed = drive("mixed", "--rounds", "2", "--arm", "r=refused", "--arm", "f=fail")
    claim("a refusal beside a failure is a failed run", mixed.returncode == 1)

    stated = drive("stated", "--rounds", "2", "--env", "BENCH_PROBE_UNUSED=x",
                   "--arm", "e3=BENCH_PROBE_SECONDS=0.003 env",
                   "--arm", "e6=BENCH_PROBE_SECONDS=0.006 env")
    stated_records = [json.loads(l)
                      for l in (scratch / "stated/cells.jsonl").read_text().splitlines()]
    stated_manifest = json.loads((scratch / "stated/manifest.json").read_text())
    claim("an arm's stated variable reaches its cells, the ambient BENCH_TUNE does not",
          stated.returncode == 0
          and {(r["arm"], r["results"][0][1]) for r in stated_records}
          == {("e3", 0.003), ("e6", 0.006)}
          and "BENCH_TUNE" in stated_manifest["cleared"])
    claim("the stated environment is recorded per cell and in the manifest",
          all(r["env"] == {"BENCH_PROBE_UNUSED": "x",
                           "BENCH_PROBE_SECONDS": "0.003" if r["arm"] == "e3" else "0.006"}
              for r in stated_records)
          and stated_manifest["common_env"] == {"BENCH_PROBE_UNUSED": "x"}
          and "`BENCH_PROBE_SECONDS=0.006`" in stated.stdout)
    claim("a stated library setting is refused before any cell runs",
          drive("ocannl_env", "--env", "OCANNL_BACKEND=cc").returncode == 2
          and drive("ocannl_arm", "--arm", "a=OCANNL_BACKEND=cc 1").returncode == 2
          and not (scratch / "ocannl_env").exists() and not (scratch / "ocannl_arm").exists())

    paired = drive_exes("arm_exe", "--rounds", "2", "--arm-exe", f"one={probe}",
                        "--arm-exe", f"two={probe}", "--arm", "two=0.002")
    paired_manifest = json.loads((scratch / "arm_exe/manifest.json").read_text())
    claim("arms on executables of their own need no --bench or --exe, and carry their sha256",
          paired.returncode == 0 and paired_manifest["executable"] is None
          and all(a["executable"] == str(probe) and len(a["executable_sha256"]) == 64
                  for a in paired_manifest["arms"])
          and [a["args"] for a in paired_manifest["arms"]] == [["0.002"], []])
    claim("an arm without an executable is refused when neither --bench nor --exe is given",
          drive_exes("arm_exe_missing", "--arm-exe", f"one={probe}", "--arm", "two=1").returncode
          == 2)

    record = drive("record", "--rounds", "2", "--reader", "record", "--metric", "step_ms.p50",
                   "--metric", "compile_s", "--arm", "slow=record:4", "--arm", "fast=record:2")
    record_records = [json.loads(l)
                      for l in (scratch / "record/cells.jsonl").read_text().splitlines()]
    claim("a runner's result line is read as one unchecked variant per metric, in seconds",
          record.returncode == 0
          and all(sorted((v, s, c) for v, s, c, _ in r["results"])
                  == [("compile_s", 0.5, "unchecked"),
                      ("step_ms.p50", 0.004 if r["arm"] == "slow" else 0.002, "unchecked")]
                  for r in record_records))
    section = record.stdout[record.stdout.index("## Parity losses"):]
    print(section[:section.index("## Resolved configuration")], end="")
    drive("record2", "--rounds", "2", "--reader", "record", "--metric", "step_ms.p50",
          "--metric", "compile_s", "--arm", "slow=record:4", "--arm", "fast=record:2")
    # One arm of the second run trains to other losses: read from that run's own streams.
    for stream in (scratch / "record2/cells").glob("*-fast/stdout"):
        text = stream.read_text()
        stream.write_text(text.replace("1.25", "1.5"))
        if stream.read_text() == text:
            raise SystemExit("FAIL: the probe's losses were not edited")
    record_pool = report_dirs("record", "record2")
    claim("pooled runner results compare the parity losses of every run's cells",
          record_pool.returncode == 0 and "| slow | 4 | 1 | (reference) |" in record_pool.stdout
          and "| fast | 4 | 2 | DIFFERENT |" in record_pool.stdout)
    not_pooled("other metrics", "differ in metrics", first="record",
               manifest=setting("metrics", ["step_ms.p50"]))
    claim("a metric that is no time field is refused",
          drive("record_bad", "--reader", "record", "--metric", "timed_steps").returncode == 2
          and drive("metric_alone", "--metric", "step_ms.p50").returncode == 2)
    missing = drive("record_missing", "--rounds", "2", "--reader", "record", "--arm", "q=0.001")
    claim("a cell printing no result line fails a record-reading run",
          missing.returncode == 1 and "reported no result line" in missing.stdout)

    hung = drive("hung", "--rounds", "2", "--cell-timeout", "2", "--arm", "sleeps=sleep")
    hung_records = [json.loads(l) for l in (scratch / "hung/cells.jsonl").read_text().splitlines()]
    claim("a cell past its cap is recorded as timed out and fails the run",
          hung.returncode == 1 and [r["status"] for r in hung_records] == ["timeout", "timeout"])

    # Refusals before anything runs.
    (scratch / "full").mkdir()
    (scratch / "full/leftover").write_text("")
    claim("a non-empty output directory is refused",
          drive("full").returncode != 0 and not (scratch / "full/manifest.json").exists())
    claim("an output directory inside the checkout is refused",
          subprocess.run([sys.executable, str(driver_path), "--exe", str(probe), "--backend", "cc",
                          "--out", str(driver_path.parent / "inside")], env=env,
                         capture_output=True).returncode != 0
          and not (driver_path.parent / "inside").exists())
    claim("duplicate arm labels are refused",
          drive("dup", "--arm", "a=1", "--arm", "a=2").returncode != 0)
    claim("a malformed arm is refused", drive("malformed", "--arm", "no label").returncode != 0)
    claim("an odd round count is refused before any cell runs",
          drive("odd", "--rounds", "3").returncode != 0 and not (scratch / "odd").exists())

if failed_claims:
    raise SystemExit(f"FAIL: {len(failed_claims)} claim(s) failed")
