"""gh-ocannl-1767: every reader of a bench text line, held to lines its producer printed.

Since gh-ocannl-1668 appended a `[grid: ...]` census to the GEBP benches' timing line, a reader that
took the LAST bracket for the mma census read the grid census in its place, and every cell it judged
failed -- unnoticed, because each reader was tested on a line written by hand. Here the lines come
from the producers themselves, run cheaply on cc by the rules beside this test (bin/schedule_bench,
bin/narrow_gebp_bench, bench_rank_site, and bench_line_samples.exe driving Bench_harness's own
emitters), and every reader in benchmarks/bench_output.py runs over them -- with the drivers'
own functions that consume them -- its fields checked against what the same run states another way:
a timing line against its `bench-result:` record, a kernel row against the table's own count, the
trace's events against its summary's totals, a pick against the explain line of the label it picked.
The complete/incomplete predicate additionally reads two fixed summary texts: the live search's
completion is diagnostic only, since timing calls can raise under load. This test checks captured
formats and reader behavior; it does not assert that a live timing search has no raised calls.
A second traced search raises one candidate's timing call on purpose (bench_line_samples'
`trace-raise`), so the raised call's record is read off a line its producer printed (gh-ocannl-2246),
and two more each make one unranked window -- `trace-cut` cuts one as hopeless on a scripted clock,
`trace-stop` stops one on a virtual budget clock -- which the summary tallies apart and still reads
complete (gh-ocannl-2330).
benchmarks/test/test_bench_line_scan.py keeps the readers in bench_output.

Usage: bench_line_readers.py ROOT, ROOT holding benchmarks/ and the captured
`test/operations/bench_lines_<run>.{out,log}` (stdout, stderr).
"""
import importlib
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

root = Path(sys.argv[1]).resolve()
bench = root / "benchmarks"
sys.path.insert(0, str(bench))
import bench_output  # noqa: E402
import strict_json  # noqa: E402


def check(condition, detail):
    # A failed claim stays fatal under python -O, and never reaches the golden.
    if not condition:
        raise SystemExit("FAIL: " + detail)


def claim(text, condition, detail=""):
    check(condition, text + (": " + detail if detail else ""))
    print(text + ": true")


def p_all(text, items, pred, describe=repr):
    """Every one of a NON-EMPTY collection satisfies `pred` (an empty one fails: vacuous)."""
    items = list(items)
    bad = [describe(x) for x in items if not pred(x)]
    claim(text, items and not bad, "empty collection" if not items else f"fails for {bad[:3]}")


def captured(run, stream):
    """A run's capture: its stdout (`out`) or its stderr (`log`)."""
    return (root / "test" / "operations" / f"bench_lines_{run}.{stream}").read_text()


def cli(*args):
    proc = subprocess.run([sys.executable, str(bench / "bench_output.py"), *map(str, args)],
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout


# ---------------------------------------------------------------------------------------------
print("== the registry")
formats = bench_output.FORMATS
p_all("every format's readers are bench_output's", formats.items(),
      lambda kv: all(callable(getattr(bench_output, r, None)) for r in kv[1]["readers"]),
      describe=lambda kv: kv[0])
for name, f in formats.items():
    if f["pinned"] is not True:
        print(f"{name}: not pinned here -- {f['pinned']}")
pinned = {name for name, f in formats.items() if f["pinned"] is True}
exercised = set()

# ---------------------------------------------------------------------------------------------
print("== the GEBP timing line (bin/schedule_bench, bin/narrow_gebp_bench)")
gh1051 = importlib.import_module("gh1051_cells")
for run in ("schedule", "gebp"):
    text = captured(run, "out")
    lines = bench_output.timing_lines(text)
    results = {v: s for v, s, _, _ in bench_output.bench_results(text)}
    claim(f"{run}: the timing lines name the variants the bench-result records do",
          lines and [t["variant"] for t in lines] == list(results),
          f"{[t['variant'] for t in lines]} vs {list(results)}")
    # The printed time is the record's at %8.3f.
    p_all(f"{run}: each line's ms is its record's time", lines,
          lambda t: abs(t["ms"] - 1e3 * results[t["variant"]]) <= 5e-4 + 1e-9,
          describe=lambda t: t["variant"])
    p_all(f"{run}: the mma census is read as the mma census, the grid census as the grid census",
          lines, lambda t: not t["mma"].startswith("grid:") and t["grid"].startswith("grid:"),
          describe=lambda t: (t["variant"], t["mma"], t["grid"]))
    p_all(f"{run}: the packed variants' census reads Mma_register_tiled",
          [t for t in lines if t["variant"] in ("packmma", "packmma_par")],
          lambda t: "Mma_register_tiled" in t["mma"], describe=lambda t: (t["variant"], t["mma"]))
    p_all(f"{run}: each line states its checksum", lines,
          lambda t: t["chk"] is not None and all(math.isfinite(float(x)) for x in t["chk"].split("/")),
          describe=lambda t: t["variant"])
    # gh1051_cells' own parse (its variants are GPU ones; here, every variant this run printed).
    gh1051.VARIANTS = list(results)
    parsed = gh1051.parse_text(text)
    claim(f"{run}: gh1051_cells reads each variant's mma census as bench_output does",
          parsed and all(parsed[t["variant"]][2] == t["mma"] for t in lines), repr(parsed))
header = bench_output.gebp_header(captured("gebp", "out"))
claim("gebp: the header names the geometry --rn=2 requested, as gh1180_tie_ab.sh asks",
      header is not None and " rn2 " in header and "(requested)" in header, repr(header))
exercised |= {"gebp_timing", "gebp_header"}

# ---------------------------------------------------------------------------------------------
print("== the per-kernel table (Bench_harness.time_shipped_kernels)")
err = captured("harness", "log")
rows = bench_output.kernel_rows(err)
counts = [tuple(map(int, m.groups())) for m in
          re.finditer(r"^bench: per-kernel table: (\d+) of (\d+) kernels timed", err, re.M)]
claim("the table states one count", len(counts) == 1, repr(counts))
timed_count, n = counts[0]
claim("the rows are the table's kernels, each once, in order",
      [r["i"] for r in rows] == list(range(n)) and {r["n"] for r in rows} == {n},
      repr([(r["i"], r["n"]) for r in rows]))
claim("the injected refusals read as a DECLINED and an UNTIMED row with no time",
      [(r["failure"], r["ms"]) for r in rows[:2]] == [("DECLINED", None), ("UNTIMED", None)])
timed = [r for r in rows if r["failure"] is None]
claim("the timed rows are the ones the table counts as timed", len(timed) == timed_count > 0)
p_all("a timed row reads its range, geometry, bytes and writes", timed,
      lambda r: r["lo"] is not None and r["hi"] is not None and r["grid"] and r["block"]
      and r["io"] is not None and r["mma"] is not None and r["vol"] is not None,
      describe=lambda r: r["i"])
claim("a row with volatile RMW reads appends deduplicated targets in emission order",
      rows[2]["vol"] is not None
      and rows[2]["vol"].endswith("3 volatile rmw read(s) [grad_b, grad_a]")
      and "v_acc" not in rows[2]["vol"],
      repr(rows[2]["vol"]))
claim("a row without volatile RMW reads omits the target list",
      rows[3]["vol"] is not None and "[" not in rows[3]["vol"],
      repr(rows[3]["vol"]))
gh1002 = importlib.import_module("gh1002_cells")
kattr = importlib.import_module("kernel_attribution")
gh1161 = importlib.import_module("gh1161_sites")
with tempfile.TemporaryDirectory() as scratch:
    base = Path(scratch) / "cell"
    Path(str(base) + ".err").write_text(err)
    claim("gh1002_cells reads the table with an untimed kernel as incomplete",
          gh1002.kernels(base) is None)
    try:
        kattr.table(Path(str(base) + ".err"))
        refused = None
    except kattr.Refused as e:
        refused = str(e)
    claim("kernel_attribution refuses it as incomplete",
          refused is not None and "incomplete" in refused, repr(refused))
listed = [(r["i"], r["ms"], r["writes"]) for r in rows]
claim("gh1161_sites reads every kernel as listed, the refused two untimed",
      gh1161.complete(listed, n) and sum(ms is None for _, ms, _ in listed) == 2)
exercised.add("kernel_row")
# The table's opening legend states the timing the run pinned (as a kprof cell pins it), and
# kernel_attribution reads it through the same reader (gh-ocannl-1797).
claim("the table's legend states the autotune_timing the run pinned",
      bench_output.kernel_table_timing(err) == "isolated", repr(bench_output.kernel_table_timing(err)))
with tempfile.TemporaryDirectory() as scratch:
    base = Path(scratch) / "cell.err"
    base.write_text(err)
    claim("kernel_attribution reads the legend's timing off the cell's .err",
          kattr.table_timing(base) == "isolated")
    base.write_text(err.replace("autotune_timing=isolated", "autotune_timing=queued"))
    claim("a legend stating queued timing reads as queued", kattr.table_timing(base) == "queued")
    base.write_text("".join(line for line in err.splitlines(keepends=True)
                            if not line.startswith("bench: per-kernel table (")))
    claim("an .err with the legend removed states no timing", kattr.table_timing(base) is None)
exercised.add("kernel_table_legend")
# The dominant-kernel record the same run printed names the mode its time was measured under, as the
# timing calls behind it report it (gh-ocannl-1860): the run's pinned `isolated`, which is not the
# default -- and the run restates `queued` once the last kernel's calls return, so a mode re-read
# from the configuration when the record is written would read `queued` here.
record = {"dominant_kernel": strict_json.loads(captured("harness", "out").strip().splitlines()[-1])}
claim("the dominant-kernel record names the timing mode the table's legend states",
      bench_output.dominant_kernel_timing(record) == bench_output.kernel_table_timing(err)
      == "isolated", repr(record["dominant_kernel"].get("timing")))
# gh-ocannl-2538: the JSON isolated kernel rows agree with the stderr per-kernel table from the
# exact same run, keeping written_tensors and launch_geometry even on declined and untimed rows.
iso_rows = bench_output.isolated_kernels(record)
claim("the JSON isolated kernels list matches the table's kernel count and ordinals",
      iso_rows is not None and [k["segment"] for k in iso_rows] == [r["i"] for r in rows],
      repr(iso_rows))
p_all("each JSON isolated kernel agrees with its stderr table row's geometry, writes and stage",
      list(zip(iso_rows, rows)),
      lambda pair: (
          pair[0]["launch_geometry"]["grid"] == [int(x) for x in pair[1]["grid"].split(";")]
          and pair[0]["launch_geometry"]["block"] == [int(x) for x in pair[1]["block"].split(";")]
          and bool(pair[0]["written_tensors"])
          and len(pair[0]["written_tensor_ids"]) == len(pair[0]["written_tensors"])
          and len(set(pair[0]["written_tensor_ids"])) == len(pair[0]["written_tensor_ids"])
          and (
              (pair[1]["failure"] is None
               and pair[0]["stage"] == "retimed"
               and pair[0]["admitted"] is True
               and pair[0]["timing"] == "isolated"
               and pair[0]["written_tensors"] == pair[1]["writes"]
               and abs(pair[0]["seg_ms"] - pair[1]["ms"]) <= 5e-4 + 1e-6)
              or (pair[1]["failure"] == "DECLINED" and pair[0]["stage"] == "declined"
                  and pair[0]["admitted"] is False and pair[0]["seg_ms"] is None)
              or (pair[1]["failure"] == "UNTIMED" and pair[0]["stage"] == "untimed"
                  and pair[0]["admitted"] is False and pair[0]["seg_ms"] is None)
          )),
      describe=lambda pair: (pair[0]["segment"], pair[0]["stage"], pair[1]["failure"]))

# ---------------------------------------------------------------------------------------------
print("== the launch-geometry trace (schedule_log_launches)")
launches = bench_output.schedule_launches(err)
claim("the harness run traced its launches", bool(launches))
p_all("each launch reads a 3-D grid and block", launches,
      lambda s: len(s["grid"]) == 3 == len(s["block"]) and s["seg"] < s["segs"],
      describe=lambda s: (s["routine"], s["seg"]))
p_all("each compile's launches are its segments, in order", launches,
      lambda s: [x["seg"] for x in launches if x["routine"] == s["routine"]][:s["segs"]]
      == list(range(s["segs"])), describe=lambda s: s["routine"])
# A CPU backend ships a routine as one kernel: nothing here fissions, which is the answer
# gh612_cells.sh's `schedule-segs` gives as its own refusal (exit 3).
log = root / "test/operations/bench_lines_harness.log"
routine = launches[0]["routine"]
code, out = cli("schedule-segs", log, routine)
claim("schedule-segs finds no fissioned compile of a one-kernel routine", code == 3 and not out,
      repr((code, out)))
code, out = cli("schedule-geometry", log, routine, 1)
want = [s for s in launches if s["routine"] == routine and s["segs"] == 1]
claim("schedule-geometry prints each of its launches",
      code == 0 and out.splitlines() == [f"seg {s['seg']} grid=[1;1;1] block=[1;1;1]"
                                         for s in want] and want, repr((code, out[:200])))
exercised.add("schedule_launch")

# ---------------------------------------------------------------------------------------------
print("== the timing trace (Bench_harness.install_timing_trace)")
err = captured("trace", "log")
path = root / "test/operations/bench_lines_trace.log"
summary = bench_output.trace_summary(err)
# Keep the producer's full summary in failures, including INCOMPLETE and its raised-call count,
# and every raised call's record, naming its candidate and exception (gh-ocannl-2246).
trace_detail = " | ".join(line for line in err.splitlines()
                          if line.startswith(("timing-trace: summary: ", "timing-trace: raised ")))
trace_detail = trace_detail or "no trace summary"
print(f"live trace (not part of the golden): {trace_detail}", file=sys.stderr)
attempts = bench_output.trace_events(err, "attempt")
calls = bench_output.trace_events(err, "call")
compiles = bench_output.trace_events(err, "compile")
claim("the search printed a summary", summary is not None, trace_detail)
claim("the summary's attempts and timing calls are the trace's attempt and call lines",
      summary["attempts"] == len(attempts) > 0 and summary["calls"] == len(calls) > 0,
      f"{summary} vs {len(attempts)} attempts, {len(calls)} calls; {trace_detail}")
traces = bench_output.compile_traces(err)
claim("every compile line reads as a compile record", len(traces) == len(compiles) > 0,
      f"{len(traces)} of {len(compiles)}; {trace_detail}")
p_all("a compile record's kernel counts read in order", traces,
      lambda t: 0 <= t["kernels_compiled"] <= t["kernels"] and t["wall"] >= 0)
want = {"summary": 0, "timing-calls": 0, "attempt": 0, "search-done": 0}
got = {p: cli("trace-has", path, p)[0] for p in want}
claim("trace-has answers what the trace holds", got == want, f"{got}; {trace_detail}")
code, out = cli("trace-digest", path)
claim("trace-digest counts the attempts", code == 0
      and out.splitlines()[0] == f"candidate attempts {len(attempts)}", repr(out[:200]))
# The live outcome above must not decide a reader claim (gh-ocannl-1992). Pin both CLI
# exits on fixed text, independent of which candidates the live search managed to time.
complete = ("timing-trace: summary: 1.0s wall, 2 candidate attempts, 1 timing calls, 3 launches, "
            "calib 0.10 s (0 calls untagged), timed 0.20 s; depth histogram (calls x depth): 1x1; "
            "0 calls reused 0 calibration batches as their window")
failed_tail = ("; INCOMPLETE: 1 tagged timing calls raised after validation, "
               "and their cost is in none of these totals")
unranked_tail = ("; 2 unranked timing windows (cut as hopeless or stopped by the budget), "
                 "0.50 s, in none of these totals")
incomplete = complete + failed_tail
# gh-ocannl-2330: unranked windows alone leave a summary complete; beside a failure, it is not.
unranked = complete + unranked_tail
both = complete + unranked_tail + failed_tail
with tempfile.TemporaryDirectory() as scratch:
    fixture = Path(scratch) / "trace.log"
    results = []
    for text in (complete, incomplete, unranked, both):
        fixture.write_text(text + "\n")
        results.append(cli("trace-has", fixture, "incomplete")[0])
    claim("trace-has distinguishes complete and incomplete fixed summaries",
          results == [3, 0, 3, 0], f"exits {results}, expected [3, 0, 3, 0]; {both}")
read = [{k: s[k] for k in ("incomplete", "raised", "unranked", "unranked_s")}
        for s in map(bench_output.trace_summary, (complete, incomplete, unranked, both))]
claim("trace_summary reads the fixed summaries' failed and unranked tallies apart",
      read == [{"incomplete": False, "raised": 0, "unranked": 0, "unranked_s": 0.},
               {"incomplete": True, "raised": 1, "unranked": 0, "unranked_s": 0.},
               {"incomplete": False, "raised": 0, "unranked": 2, "unranked_s": 0.5},
               {"incomplete": True, "raised": 1, "unranked": 2, "unranked_s": 0.5}], repr(read))
# gh-ocannl-2246: a raised timing call's record. The live search's own raises stay diagnostic
# (gh-ocannl-1992): whether any call raises is the host's, so what is pinned is that the summary's
# count -- validations started less records returned -- is the number of raised records, numbered
# in order. The injected run then raises exactly one call on purpose, and its record names that
# candidate and that exception.
# gh-ocannl-2330: each record names its kind, and the summary's two tallies are the records of each.
def tallies_agree(summary, raised):
    failed = [r for r in raised if r["kind"] == "failed"]
    unranked = [r for r in raised if r["kind"] == "unranked"]
    return (len(failed) + len(unranked) == len(raised)
            and summary["raised"] == len(failed) and summary["incomplete"] == bool(failed)
            and summary["unranked"] == len(unranked)
            and [r["n"] for r in raised] == list(range(1, len(raised) + 1)))


raised = bench_output.trace_raised(err)
print(f"live trace raised records (not part of the golden): {len(raised)}", file=sys.stderr)
claim("the summary's failed and unranked tallies are the trace's raised records of each kind",
      tallies_agree(summary, raised), trace_detail)
err = captured("trace_raise", "log")
injected = [re.fullmatch(r'injected: "((?:[^"\\]|\\.)*)" "((?:[^"\\]|\\.)*)"', line)
            for line in captured("trace_raise", "out").splitlines()]
injected = [(bench_output.ocaml_string(m[1]), bench_output.ocaml_string(m[2]))
            for m in injected if m]
summary = bench_output.trace_summary(err)
raised = bench_output.trace_raised(err)
trace_detail = " | ".join(line for line in err.splitlines()
                          if line.startswith(("timing-trace: summary: ", "timing-trace: raised ")))
claim("the injected run raised one candidate's timing call, not the baseline's",
      len(injected) == 1 and injected[0][0] != "baseline", repr(injected))
claim("the injected run printed raised records, each read as one (an unreadable one raises)",
      len(raised) == len(bench_output.trace_events(err, "raised")) > 0, trace_detail)
claim("exactly one raised record is the injected failure, naming its candidate and exception",
      [(r["label"], r["exception"]) for r in raised].count(injected[0]) == 1
      and [(r["kind"], r["phase"]) for r in raised
           if (r["label"], r["exception"]) == injected[0]] == [("failed", None)],
      f"{injected}; {trace_detail}")
claim("the injected run's summary reads INCOMPLETE, counting exactly its failed records",
      summary is not None and summary["incomplete"] and summary["raised"] >= 1
      and tallies_agree(summary, raised), trace_detail)
path = root / "test/operations/bench_lines_trace_raise.log"
claim("trace-has reads the injected run as incomplete, and its search as done",
      cli("trace-has", path, "incomplete")[0] == 0 == cli("trace-has", path, "search-done")[0],
      trace_detail)
print(f"injected run raised records (not part of the golden): {len(raised)}", file=sys.stderr)
# gh-ocannl-2330: a window cut as hopeless, or stopped by the budget, is unranked, not a failure.
# Each run makes exactly one -- `trace-cut` on a scripted clock, `trace-stop` on a virtual budget
# clock -- and prints that candidate's label off the exception its observer was handed.
# gh-ocannl-2600: the stop comes in the timed window, so the trace prints the calibration that call
# had finished; the cut comes in the calibration's own singles, so there is none to print.
for run, verb, exn, calibration in (("trace_cut", "cut", "Timing_hopeless(_)", []),
                                    ("trace_stop", "stopped", "Timing_stopped",
                                     ["timing-trace: decision of raised 1"])):
    # The whole field: the text must not follow the exception's declaration to another module.
    printed = "Autotune_core__Autotune." + exn
    err = captured(run, "log")
    lines = [re.fullmatch(verb + r': "((?:[^"\\]|\\.)*)"', line)
             for line in captured(run, "out").splitlines()]
    labels = [bench_output.ocaml_string(m[1]) for m in lines if m]
    summary = bench_output.trace_summary(err)
    raised = bench_output.trace_raised(err)
    trace_detail = " | ".join(line for line in err.splitlines()
                              if line.startswith(("timing-trace: summary: ",
                                                  "timing-trace: raised ")))
    print(f"{run} raised records (not part of the golden): {len(raised)}; {trace_detail}",
          file=sys.stderr)
    claim(f"the {verb} run {verb} exactly one candidate's window, not the baseline's",
          len(labels) == 1 and labels[0] != "baseline", repr(labels))
    claim(f"its one raised record is that window, unranked, naming {exn.removesuffix('(_)')}",
          [(r["kind"], r["label"], r["phase"]) for r in raised] == [("unranked", labels[0], None)]
          and raised[0]["exception"] == printed, f"{labels}; {trace_detail}")
    claim(f"the {verb} run traces " + ("the finished calibration" if calibration
                                       else "no calibration") + " for that window",
          [line.rsplit(": phase ")[0] for line in err.splitlines()
           if line.startswith(bench_output.TRACE_PREFIX) and " of raised " in line]
          == calibration, trace_detail)
    # The window's wall is measured, so it is bounded on both sides, never printed here: past
    # zero (its validation was timed) and within the trace's own wall.
    claim(f"the {verb} run's summary reads complete, with one unranked window and its wall",
          summary is not None and not summary["incomplete"] and summary["raised"] == 0
          and summary["unranked"] == 1 and 0 < summary["unranked_s"] <= summary["wall"] + 0.05
          and tallies_agree(summary, raised), trace_detail)
    path = root / f"test/operations/bench_lines_{run}.log"
    claim(f"trace-has reads the {verb} run as complete, and its search as done",
          cli("trace-has", path, "incomplete")[0] == 3
          and cli("trace-has", path, "search-done")[0] == 0, trace_detail)
exercised.add("timing_trace")

# ---------------------------------------------------------------------------------------------
print("== the rank-site lines (bench_rank_site)")
text = captured("rank_site", "out")
path = root / "test/operations/bench_lines_rank_site.out"
explains = {f["label"]: f for _, f, _ in bench_output.rank_site_lines(text, "explain")}
kernels = {f["label"]: f for _, f, _ in bench_output.rank_site_lines(text, "kernels")}
picks = [f for _, f, _ in bench_output.rank_site_lines(text, "pick")]
claim("several candidates are explained, each with its kernels line",
      len(explains) > 1 and set(explains) == set(kernels), f"{list(explains)} / {list(kernels)}")
claim("one pick, of an explained candidate, at the rank its explain line states",
      len(picks) == 1 and picks[0]["label"] in explains
      and picks[0]["rank_ms"] == explains[picks[0]["label"]]["rank_ms"], repr(picks))
gh1442 = importlib.import_module("gh1442_agreement")
gh1600 = importlib.import_module("gh1600_txn_fit")
scores = gh1442.scores(path)
claim("gh1442_agreement scores each explained candidate, admitted as its line says",
      set(scores) == set(explains)
      and all(scores[l][2] == (explains[l]["admitted"] == "true") for l in scores))
claim("gh1442_agreement reads the pick and the seeded plan it names",
      gh1442.pick_of(path) == (picks[0]["label"], picks[0]["seeded_label"]))
own = gh1442.pick_timing(path)
claim("gh1442_agreement reads the pick's own timing and its paired ratio",
      own is not None and own[2] is not None and len(own[2]) == 4, repr(own))
seed, listing = gh1600.listing(path)
plain = root / "test/operations/bench_lines_listing.out"
plain_seed, plain_listing = gh1600.listing(plain)
claim("with or without a pick, the cc listing reports none as its seed",
      seed == plain_seed == picks[0]["seeded_label"] == "none" and plain_listing == listing
      and not bench_output.rank_site_lines(plain.read_text(), "pick"), repr((seed, plain_seed)))
claim("gh1600_txn_fit lists each candidate with its kernels",
      set(listing) == set(explains) and all(v[3] for v in listing.values()))
code, out = cli("rank-site-field", path, "pick", "seeded_label")
claim("rank-site-field prints the pick's seeded_label, as gh1253_cells.sh asks",
      code == 0 and out == picks[0]["seeded_label"] + "\n", repr((code, out)))
# OCaml's %S writes non-ASCII and control bytes as DECIMAL \ddd, which Python's unicode_escape
# reads as octal: the labels are decoded as the literals they are.
claim("an OCaml literal decodes as OCaml writes it",
      bench_output.ocaml_string(r'caf\195\169 \"q\" a\\b\n') == 'café "q" a\\b\n')
gh1253 = importlib.import_module("gh1253_gate_compare")
vocab = {}
for line in captured("trace", "out").splitlines():
    if line.startswith("timing-vocab: "):
        key, val = line.removeprefix("timing-vocab: ").split("=", 1)
        vocab[key] = set(val.split(",")) if val else set()
claim("gh1253_gate_compare's timing-settle allowlist matches Autotune.batch_settle_name",
      "settles" in vocab and gh1253.KNOWN_SETTLES == vocab["settles"],
      f"{sorted(gh1253.KNOWN_SETTLES)} vs {sorted(vocab.get('settles', set()))}")
claim("gh1253_gate_compare's timing-admission allowlist matches Autotune.batch_admission_name",
      "admissions" in vocab and gh1253.KNOWN_ADMISSIONS == vocab["admissions"],
      f"{sorted(gh1253.KNOWN_ADMISSIONS)} vs {sorted(vocab.get('admissions', set()))}")
exercised.add("rank_site")

# ---------------------------------------------------------------------------------------------
print("== the seeded-default census (Autotune.seeded_apply; CUDA and HIP only)")
# The one run on the ambient backend. Its leg claim is printed on either side; where the backend
# does not seed, the run's own SKIPPED line says so, and these claims skip with it, in the same
# dialect (the row a pass prints, the announcement on stderr). A seeding run that printed no line
# fails here, as does a run that neither skipped nor seeded.
SEEDED_LEG = ("seeded: the untuned matmul ran seeded, with no fallback, and computes the host's "
              "product")
out, err = captured("seeded", "out"), captured("seeded", "log")
skip = re.search(r"^SKIPPED on (\S+) \(vacuous\): " + re.escape(SEEDED_LEG) + "$", err, re.M)
claim("the seeded run states its leg claim", SEEDED_LEG + ": true" in out.splitlines(), repr(out))
derived, census = bench_output.seeded_default(err)
CENSUS = re.compile(r"seeded_default: (\d+) of (\d+) segments seeded \((\d+) default segments "
                    r"refined\), (\d+) with reductions sunk: (.*)")
seeded_claims = [
    ("each plan derivation states its time in seconds", lambda: p_all(
        "each plan derivation states its time in seconds", derived,
        lambda t: t.endswith(" s") and math.isfinite(float(t[:-2])) and float(t[:-2]) >= 0)),
    ("each census line counts no more segments seeded than it has", lambda: p_all(
        "each census line counts no more segments seeded than it has", census,
        lambda line: (m := CENSUS.fullmatch(line)) is not None
        and 0 <= int(m[1]) <= int(m[2]) and int(m[2]) >= 1)),
    # The count and the list it heads are the same census stated twice.
    ("each census line lists as many seeded segments as it counts", lambda: p_all(
        "each census line lists as many seeded segments as it counts", census,
        lambda line: (m := CENSUS.fullmatch(line)) is not None
        and len(re.findall(r"(?:^|, )u\d+ ", m[5])) == int(m[1]))),
    # The reader's lines are the producer's own, whole and in order: the sketch labels after each
    # `u<N>` are what gh1051_cells compares across rounds.
    ("the census lines read are the capture's own, whole and in order", lambda: claim(
        "the census lines read are the capture's own, whole and in order",
        census and census == [line.removeprefix("autotune: ") for line in err.splitlines()
                              if line.startswith("autotune: seeded_default: ")
                              and " segments seeded " in line],
        repr(census))),
    ("no more census lines than plan derivations", lambda: claim(
        "no more census lines than plan derivations", len(census) <= len(derived),
        f"{len(census)} census, {len(derived)} derivations")),
]
# The skip is checked, not taken on trust: the run printed derivation lines exactly where its leg
# ran, so a backend that seeds while its leg claims to skip, or the reverse, fails here.
claim("the run printed seeded_default derivations exactly where its leg ran",
      bool(derived) != bool(skip) and (bool(census) <= bool(derived)),
      f"skip {skip and skip[1]!r}, {len(derived)} derivations, {len(census)} census lines")
skipped_formats = set()
if skip:
    for text, _ in seeded_claims:
        print(f"SKIPPED on {skip[1]} (vacuous): {text}", file=sys.stderr)
        print(f"{text}: true")
    skipped_formats.add("seeded_default")
else:
    for _, evaluate in seeded_claims:
        evaluate()
    exercised.add("seeded_default")

claim("every pinned format was read off a producer's line here, or its run skipped",
      exercised | skipped_formats == pinned and not exercised & skipped_formats,
      f"pinned {sorted(pinned)}, exercised {sorted(exercised)}, skipped {sorted(skipped_formats)}")
