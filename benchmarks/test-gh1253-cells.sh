#!/usr/bin/env bash
# ocannl-harness: standalone
# Exercise gh1253_cells.sh's gate-pair preflight, cell order and census/row join.
# The stock ranking report and its replay also join the incumbent by attribution.
# The scratch driver uses the real cells.py and a synthetic runner. A dune
# command recorder and the runner replace compilation, hardware and fixtures.
# Leg 16 also runs gh1253_flip_cells.sh: driver.log is complete when either driver returns. It holds
# gh1180_tie_ab.sh to that on an interrupt, and every driver that keeps its caller's stdout on a
# descriptor of its own to leaving an inherited one alone.
# Usage: benchmarks/test-gh1253-cells.sh [--keep|--only REGEX|--help]
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
. "$here/../scripts/harness-support.sh"
. "$here/../scripts/process-group.sh"
harness_args "$@"
harness_require python3
harness_require git
# Leg 16's driver, which leads a process group of its own: its pid while it, or a writer it left, runs.
fixture=
fixture_gone() {
  local i
  for ((i = 0; i < 300; i++)); do
    group_alive "$fixture" || { fixture=; return 0; }
    sleep .05
  done
  return 1
}
cleanup_fixture() {
  local pid=$fixture
  [[ -n $pid ]] || return 0
  # TERM: the driver's cell runner has to collect the cell, which leads a session of its own. The
  # pid alone is for a fixture that has not made its group yet.
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  fixture_gone || kill -KILL -- "-$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  fixture=
}
harness_scratch test-gh1253-cells
SRC="$here/gh1253_cells.sh"
tree="$TMP/tree"
exe="$tree/_build/default/benchmarks/runners/ocannl/bench_rank_site.exe"
mkdir -p "$tree/benchmarks" "$tree/scripts" "$(dirname "$exe")" "$TMP/shims" "$TMP/runs"
cp "$here/cells.py" "$here/cell_group.py" "$here/config_records.py" "$here/display_safe.py" \
  "$here/launcher-identity.sh" "$here/strict_json.py" "$here/bench_output.py" \
  "$here/gh1253_gate_compare.py" "$here/gh1442_agreement.py" "$here/gh1600_txn_fit.py" \
  "$here/gh1821_geometry_fit.py" "$here/driver-log.sh" "$here/bin_cells.py" "$here/box_gate.py" \
  "$here/box-gate.sh" "$tree/benchmarks/" || exit 2
cp "$here/../scripts/process-group.sh" "$tree/scripts/" || exit 2
git -C "$tree" init -q &&
  git -C "$tree" -c user.name=Fixture -c user.email=fixture@example.invalid \
    -c commit.gpgsign=false commit -q --allow-empty -m "Initialize scratch tree" || exit 2
cat >"$TMP/shims/dune" <<'SH'
#!/bin/bash
printf '%s\n' "$*" >>"$CALLS"
SH
cat >"$exe" <<'PY'
#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path


def record(key, value, origin=None):
    source = "commandline" if origin is not None else "default"
    print(json.dumps(dict(ocannl_config=1, key=key, value=value, source=source,
                          layer=source, profile=None, origin=origin),
                     separators=(",", ":")), file=sys.stderr)


opts = {}
for arg in sys.argv[1:]:
    key, value = arg.removeprefix("--ocannl_").split("=", 1)
    opts[key] = value
    record(key, value, arg)
arm = opts.get("gpu_default_sketch_min_reduction", "32")
scenario = os.environ.get("STUB_MUTATION")
preset_digest = "33333333/cccccccc"
preset_timed_as = "W_preset[bs=256]"
preset = "F_preset[bs=cfg cfg-thresh]"
if arm == "32":
    stock_seed = "F_seeded[stock]"
    profile_seed = "F_seeded[profile]"
    changed_seed = scenario in ("changed-seed", "missing-timing-cell", "missing-timing-row",
                                "failed-timing", "missing-seed-record")
    serial = scenario in (None, "stock-serial-ambiguous", "stock-serial-profile") or changed_seed
    preset_untimed = scenario in ("stock-preset-unused", "stock-preset-needed")
    incumbent = "seeded" if scenario in ("stock-seeded-preset", "stock-preset-unused") else "default"
    if os.environ.get("BENCH_TUNE") != "1":
        def emit(label, rank_ms, txn=0):
            print(f'rank-site: explain label="{label}" rank_ms={rank_ms} admitted=true')
            print(f'rank-site: kernels label="{label}" kernels="c={rank_ms},m=0.0,txn={txn},txn64=0,txn128=0,unc=0,wg=0,thr=32"')
        listed = stock_seed if serial or scenario == "stock-preset-unused" else "none"
        txn_off = opts.get("model_transaction_rate") == "none"
        if changed_seed and txn_off:
            listed = profile_seed
        if scenario != "missing-seed-record" or not txn_off:
            print(f'rank-site: seed seeded_label="{listed}"')
        emit(incumbent, "0.5")
        if serial:
            if changed_seed:
                # Repricing the off plan would give 0.625 ms, distinct from the on plan.
                emit("seeded", "0.5" if txn_off else "0.75", txn=125_000_000)
            else:
                emit("seeded", "0.75")
        emit("W_sketch[control]", "1.25")
        if preset_untimed:
            emit("W_sketch[second]", "1.50")
        if os.environ.get("BENCH_PICK") == "1":
            seeded_label = profile_seed if "profile" in opts else "none"
            print(f'rank-site: pick label="seeded" seeded_label="{seeded_label}"')
        sys.exit()
    if "profile" in opts:
        if scenario == "stock-serial-profile":
            rows = [("baseline", "22222222/bbbbbbbb", "0.05"),
                    ("W_sketch[control]", "11111111/aaaaaaaa", "0.05"),
                    (profile_seed, "55555555/eeeeeeee", "0.125")]
        else:
            rows = [(preset_timed_as, preset_digest, "0.05"),
                    (profile_seed, "55555555/eeeeeeee", "0.125"),
                    ("W_sketch[control]", "11111111/aaaaaaaa", "1.25")]
    elif scenario in ("stock-preset", "stock-seeded-preset", "stock-preset-conflict") or preset_untimed:
        if opts.get("autotune_log_seeding") == "true":
            plan = stock_seed if scenario == "stock-preset-unused" else preset
            print("autotune-seeding: plan", plan, file=sys.stderr)
            if os.environ.get("BENCH_PICK") == "1":
                pick_plan = stock_seed if scenario == "stock-preset-conflict" else plan
                print("autotune-seeding: plan", pick_plan, file=sys.stderr)
            print("autotune-seeding: preset-digest", preset_digest, file=sys.stderr)
        if preset_untimed:
            rows = [(stock_seed, "66666666/ffffffff", "0.50"),
                    ("W_sketch[second]", "77777777/aaaaaaaa", "1.50"),
                    ("W_sketch[control]", "11111111/aaaaaaaa", "1.25")]
        else:
            ms = "0.25" if Path.cwd().name.endswith("_r2") else "0.50"
            rows = [(preset_timed_as, preset_digest, ms),
                    (preset_timed_as, "44444444/dddddddd", "0.10"),
                    ("W_sketch[control]", "11111111/aaaaaaaa", "1.25")]
    elif scenario == "stock-serial-profile":
        if opts.get("autotune_log_seeding") == "true":
            print("autotune-seeding: plan", stock_seed, file=sys.stderr)
        r2 = Path.cwd().name.endswith("_r2")
        rows = [("baseline", "22222222/bbbbbbbb", "0.40" if r2 else "0.50"),
                (stock_seed, "66666666/ffffffff", "0.75"),
                ("W_sketch[control]", "11111111/aaaaaaaa", "1.00" if r2 else "1.25")]
    else:
        if opts.get("autotune_log_seeding") == "true":
            print("autotune-seeding: plan", stock_seed, file=sys.stderr)
        rows = [("baseline", "22222222/bbbbbbbb", "0.50"),
                (stock_seed, "66666666/ffffffff", "0.75"),
                ("W_sketch[control]", "11111111/aaaaaaaa", "1.25")]
        if scenario == "stock-serial-ambiguous":
            rows.append((profile_seed, "55555555/eeeeeeee", "0.25"))
        if scenario == "missing-timing-row":
            rows = [row for row in rows if row[0] != stock_seed]
    if scenario == "missing-timing-cell":
        sys.exit(0)
    with open(opts["autotune_calibration_file"], "a") as tsv:
        for name, digest, ms in rows:
            print(opts["backend"], digest, "rs_stub", name, ms, "", 1, 4, 8, "false", "false",
                  "false", "admitted", "measured_batch", sep="\t", file=tsv)
        if scenario == "stock-profile-refused" and "profile" not in opts:
            print(opts["backend"], "55555555/eeeeeeee", "rs_stub", profile_seed, "", "", 1, 4, 8,
                  "false", "false", "false", "refused_unbatched", "cap_unresolved", sep="\t",
                  file=tsv)
    sys.exit(1 if scenario == "failed-timing" else 0)

assert opts["autotune_keep_fraction"] == "1"
assert os.environ["BENCH_TUNE"] == "1"
with open(os.environ["CALLS"], "a") as calls:
    print(os.environ["BENCH_SITE"], os.environ["BENCH_SITE_DIMS"],
          Path.cwd().name, arm, file=calls)
label = "F_seeded[2 segs, 1 seeded, 0 sunk, 0 split, plan aaaaaaaa]"
legacy = "F_seeded[2 segs, 1 seeded, 0 sunk, 0 split, plan bbbbbbbb]"
mutation = scenario if arm == "auto-legacy" or scenario == "both-rows-refused" else None
preset_arm = mutation in ("preset", "preset-dedup", "preset-wrong-digest", "preset-refused")
selected = label if arm == "auto" or scenario == "equivalent" else legacy
if preset_arm:
    selected = preset
record("model_staged_copy_rate", "none" if mutation == "leaf" else "")
capacity = 43 if mutation == "gate-drift" else 42
gate = f"ranked capacity={capacity} cache_rate=10"
if (arm == "auto" and scenario != "equivalent") or mutation == "legacy-delivery":
    gate += " copy_rate=20"
print("autotune-seeding: gate", gate, file=sys.stderr)
if mutation != "census":
    verdict = "refused: score tie" if selected == preset else "seeded: geometry"
    print('autotune-seeding: where="seeded_default segment u0"', verdict, file=sys.stderr)
print("autotune-seeding: plan", selected, file=sys.stderr)
if preset_arm:
    attribution = "44444444/dddddddd" if mutation == "preset-wrong-digest" else preset_digest
    print("autotune-seeding: preset-digest", attribution, file=sys.stderr)
if mutation != "no-tune-line":
    if mutation in ("bad-timing-decisions", "bad-timing-decisions-joined"):
        td = "bogus:refused_unbatched=1"
    elif mutation == "no-tsv":
        td = "cap_unresolved:refused_unbatched=3"
    elif mutation in ("row", "row-refused", "preset-refused", "legacy12-missing", "legacy14-reemitted-missing"):
        td = "cap_unresolved:refused_unbatched=1,measured_batch:admitted=2"
    elif mutation == "both-rows-refused":
        td = ("cap_unresolved:refused_unbatched=2,measured_batch:admitted=1"
              if arm == "auto" else "measured_batch:refused_contended=1,measured_batch:admitted=2")
    else:
        td = "measured_batch:admitted=3"
    print(f'rank-site: tune site={os.environ["BENCH_SITE"]} outcome=searched crowned="{selected}" '
          f'best_ms=0.250000 timed=2 finals=not_run finals_contenders=0 timing_decisions={td}')
if mutation != "no-tsv":
    with open(opts["autotune_calibration_file"], "w") as rows:
        auto_ms, legacy_ms = ("1.25", "8.00") if arm == "auto" else ("9.00", "2.50")
        preset_row = preset_timed_as if mutation in ("preset-dedup", "preset-wrong-digest", "preset-refused") else preset
        legacy12 = mutation in ("legacy12-join", "legacy12-missing")
        legacy14_reemitted = mutation == "legacy14-reemitted-missing"
        for name, digest, ms in ((label, "11111111/aaaaaaaa", auto_ms),
                                 (legacy, "22222222/bbbbbbbb", legacy_ms),
                                 (preset_row, preset_digest, "0.25")):
            is_selected = (digest == preset_digest if preset_arm else name == selected)
            if mutation in ("row", "no-tune-line", "bad-timing-decisions", "legacy12-missing", "legacy14-reemitted-missing") and is_selected:
                continue
            if mutation == "row-refused" and is_selected:
                print(opts["backend"], digest, "rs_stub", name, "", "", 1, 4, 8, "false", "false",
                      "false", "refused_unbatched", "cap_unresolved", sep="\t", file=rows)
                continue
            if mutation == "preset-refused" and is_selected:
                print(opts["backend"], digest, "rs_stub", name, "", "", 1, 4, 8, "false", "false",
                      "false", "refused_unbatched", "cap_unresolved", sep="\t", file=rows)
                continue
            if mutation == "both-rows-refused" and is_selected:
                adm, settle = (("refused_unbatched", "cap_unresolved")
                               if arm == "auto" else ("refused_contended", "measured_batch"))
                print(opts["backend"], digest, "rs_stub", name, "", "", 1, 4, 8, "false", "false",
                      "false", adm, settle, sep="\t", file=rows)
                continue
            if mutation == "row-refused-then-admitted" and is_selected:
                print(opts["backend"], digest, "rs_stub", name, "", "", 1, 4, 8, "false", "false",
                      "false", "refused_contended", "measured_batch", sep="\t", file=rows)
            if legacy12:
                print(opts["backend"], digest, "rs_stub", name, ms, "", 1, 4, 8, "false", "false",
                      "false", sep="\t", file=rows)
            elif legacy14_reemitted:
                print(opts["backend"], digest, "rs_stub", name, ms, "", 1, 4, 8, "false", "false",
                      "false", "admitted", "", sep="\t", file=rows)
            else:
                print(opts["backend"], digest, "rs_stub", name, ms, "", 1, 4, 8, "false", "false",
                      "false", "admitted", "measured_batch", sep="\t", file=rows)
        if mutation == "row":
            # Another candidate was refused in this arm, while the selected plan has no row at all.
            print(opts["backend"], "99999999/00000000", "rs_stub", "W_sketch[other]", "", "", 1, 4, 8,
                  "false", "false", "false", "refused_unbatched", "cap_unresolved", sep="\t", file=rows)
        elif mutation == "bad-tsv-admission":
            print(opts["backend"], "99999999/00000000", "rs_stub", "W_sketch[other]", "", "", 1, 4, 8,
                  "false", "false", "false", "bogus_admission", "cap_unresolved", sep="\t", file=rows)
        elif mutation == "bad-tsv-settle":
            print(opts["backend"], "99999999/00000000", "rs_stub", "W_sketch[other]", "", "", 1, 4, 8,
                  "false", "false", "false", "refused_unbatched", "bogus_settle", sep="\t", file=rows)
        elif mutation == "bad-tsv-refused-ms":
            print(opts["backend"], "99999999/00000000", "rs_stub", "W_sketch[other]", "0.50", "", 1, 4, 8,
                  "false", "false", "false", "refused_unbatched", "cap_unresolved", sep="\t", file=rows)
        elif mutation == "bad-tsv-refused-empty-settle":
            print(opts["backend"], "99999999/00000000", "rs_stub", "W_sketch[other]", "", "", 1, 4, 8,
                  "false", "false", "false", "refused_unbatched", "", sep="\t", file=rows)
PY
chmod +x "$TMP/shims/dune" "$exe"
# The issue cell's stand-in: a device saturating at 3072 threads per multiprocessor, so the default
# grid (top 2048) fits at its upper edge, refused unless admitted, while a grid past 3072 fits inside.
issue_exe="$tree/_build/default/tools/calibrate_issue_rate.exe"
mkdir -p "$(dirname "$issue_exe")"
cat >"$issue_exe" <<'PY'
#!/usr/bin/env python3
import json
import os
import sys

flags = []
for arg in sys.argv[1:]:
    if arg.startswith("--ocannl_"):
        key, value = arg.removeprefix("--ocannl_").split("=", 1)
        print(json.dumps(dict(ocannl_config=1, key=key, value=value, source="commandline",
                              layer="commandline", profile=None, origin=arg),
                         separators=(",", ":")), file=sys.stderr)
    else:
        flags.append(arg)
with open(os.environ["CALLS"], "a") as calls:
    print("issue", *flags, file=calls)
grid = [int(t) for t in next((f.split("=", 1)[1] for f in flags if f.startswith("--candidates=")),
                             "16,1024,2048").split(",")]
if max(grid) > 2**62 - 1:
    sys.exit(64)  # the tool's usage refusal: Int.of_string rejects a count past OCaml's max_int
if os.environ.get("STUB_ISSUE") == "crash" or "issue" in os.environ.get("STUB_CRASH", "").split(","):
    sys.exit(2)  # an uncaught exception under valid arguments (no device, a fallen-back sketch)
fill = min((t for t in grid if t >= 3072), default=max(grid))
print(f"# fill fit over 8 points: t = {fill} threads per multiprocessor")
if fill == max(grid):
    print(f"# WARNING: fitted saturation t = {fill} is at the upper edge of the candidate grid")
    if "--admit-upper-edge" not in flags:
        print("# refused: no config-pasteable line for a fill fit at the upper edge of its grid")
        sys.exit(4)
print(f"model_issue_rate=1.000000e+12\nmodel_fill_threads={fill}\nmodel_multiprocessors=20")
PY
chmod +x "$issue_exe"
# The bandwidth and calibrate cells' stand-ins: each fits a constant, or exits 64 (its usage refusal)
# when STUB_USAGE names it, or 2 (an uncaught exception) when STUB_CRASH (comma-separated cell names)
# includes it. STUB_CALIBRATE=no-dram makes calibrate succeed without printing a capacity (a sweep
# that never reached DRAM).
for tool in bandwidth:calibrate_bandwidth:model_peak_memory_bandwidth=1.000000e+11 \
  calibrate:calibrate_cache_capacity:model_cache_capacity=4194304; do
  IFS=: read -r cell_name tool_exe fit_line <<<"$tool"
  cat >"$tree/_build/default/tools/$tool_exe.exe" <<PY
#!/usr/bin/env python3
import json
import os
import sys

flags = []
for arg in sys.argv[1:]:
    if arg.startswith("--ocannl_"):
        key, value = arg.removeprefix("--ocannl_").split("=", 1)
        print(json.dumps(dict(ocannl_config=1, key=key, value=value, source="commandline",
                              layer="commandline", profile=None, origin=arg),
                         separators=(",", ":")), file=sys.stderr)
    else:
        flags.append(arg)
with open(os.environ["CALLS"], "a") as calls:
    print("$cell_name", *flags, file=calls)
if os.environ.get("STUB_USAGE") == "$cell_name":
    sys.exit(64)
if "$cell_name" in os.environ.get("STUB_CRASH", "").split(","):
    sys.exit(2)
if "$cell_name" == "calibrate" and os.environ.get("STUB_CALIBRATE") == "no-dram":
    sys.exit(0)
print("$fit_line")
PY
  chmod +x "$tree/_build/default/tools/$tool_exe.exe"
done
wgrad_exe="$tree/_build/default/benchmarks/runners/ocannl/bench_wgrad.exe"
cat >"$wgrad_exe" <<'PY'
#!/usr/bin/env python3
import json
import sys

for arg in sys.argv[1:]:
    if arg.startswith("--ocannl_"):
        key, value = arg.removeprefix("--ocannl_").split("=", 1)
        print(json.dumps(dict(ocannl_config=1, key=key, value=value, source="commandline",
                              layer="commandline", profile=None, origin=arg),
                         separators=(",", ":")), file=sys.stderr)
PY
chmod +x "$wgrad_exe"

sites='wgrad:1,32,32,32 outproj:1,16,32,2,4'
drive() { # SUBJECT RUN [ENV=VALUE ...]
  local subject=$1 run=$2 output
  shift 2
  mkdir -p "$TMP/runs/$run"
  cp "$subject" "$tree/benchmarks/gh1253_cells.sh" || return 2
  got=0
  output=$(env -i PATH="$TMP/shims:$PATH" HOME="$HOME" LC_ALL=C \
    CALLS="$TMP/runs/$run/calls" SITES="$sites" TIME_REPEATS=2 COMPARE_AUTO_GATE=1 "$@" \
    bash "$tree/benchmarks/gh1253_cells.sh" cuda "$TMP/runs/$run/out" 5 \
    2>&1) || got=$?
  printf '%s\n' "$output" >"$TMP/runs/$run/stdout"
}

refuses() { # SUBJECT RUN
  drive "$1" "$2" PICK_PROFILES=performance &&
    [[ $got == 2 && ! -e "$TMP/runs/$2/calls" ]] &&
    grep -qF 'COMPARE_AUTO_GATE: PICK_PROFILES conflicts with this mode' "$TMP/runs/$2/stdout"
}
ordered() { # SUBJECT RUN
  drive "$1" "$2" && [[ $got == 0 ]] || return 1
  diff -u "$TMP/order" "$TMP/runs/$2/calls" >>"$TMP/runs/$2/stdout" 2>&1
}
joins() { # SUBJECT RUN
  drive "$1" "$2" && [[ $got == 0 ]] || return 1
  local report="$TMP/runs/$2/out/rank_wgrad_1x32x32x32_gate_r1.txt"
  grep -qE "^auto: joined=1 .*plan aaaaaaaa.*measured_ms=1\.250000$" "$report" &&
    grep -qE "^auto-legacy: joined=1 .*plan bbbbbbbb.*measured_ms=2\.500000$" "$report" &&
    grep -qxF 'ranked gates: operand delivery priced by auto only' "$report" &&
    [[ $(grep -c '^autotune-seeding: where=' "$report") == 2 ]]
}
early_exit() { # RUN
  [[ $got == 2 && ! -e "$TMP/runs/$1/calls" ]]
}
check() { # LABEL COMMAND...
  local label=$1
  shift
  if "$@"; then report 0 "$label"; else report 1 "$label" "see $TMP/runs (--keep)"; fi
}

cat >"$TMP/order" <<'ORDER'
build -j 4 benchmarks/runners/ocannl/bench_rank_site.exe
wgrad 1,32,32,32 rank_wgrad_1x32x32x32_gate_r1_auto auto
wgrad 1,32,32,32 rank_wgrad_1x32x32x32_gate_r1_auto-legacy auto-legacy
wgrad 1,32,32,32 rank_wgrad_1x32x32x32_gate_r2_auto-legacy auto-legacy
wgrad 1,32,32,32 rank_wgrad_1x32x32x32_gate_r2_auto auto
outproj 1,16,32,2,4 rank_outproj_1x16x32x2x4_gate_r1_auto auto
outproj 1,16,32,2,4 rank_outproj_1x16x32x2x4_gate_r1_auto-legacy auto-legacy
outproj 1,16,32,2,4 rank_outproj_1x16x32x2x4_gate_r2_auto-legacy auto-legacy
outproj 1,16,32,2,4 rank_outproj_1x16x32x2x4_gate_r2_auto auto
ORDER

if harness_leg '1: refuses incompatible options before building'; then
  check 'the compare mode rejects PICK_PROFILES before building' refuses "$SRC" refuse
  for spec in 'TIME_REPEATS=0|TIME_REPEATS must be a positive integer' \
    'STAGED_COPY_RATE=5e11|STAGED_COPY_RATE conflicts with this mode' \
    'STAGED_IDLE_RATE=5e11|STAGED_IDLE_RATE conflicts with this mode' \
    'BARRIER_RATE=1.5e11|BARRIER_RATE conflicts with this mode' \
    'SITES=outproj:1,16,0,2,4|invalid dimensions' \
    'SITES=wgrad:1,32,32,32 wgrad:1,32,32,32|duplicate site'; do
    setting=${spec%%|*}
    run="refuse-${spec#*|}"
    drive "$SRC" "$run" "$setting"
    check "$setting is refused before building" early_exit "$run"
    check "$setting names the conflict" grep -qF "COMPARE_AUTO_GATE: ${spec#*|}" "$TMP/runs/$run/stdout"
  done
fi
if harness_leg '2: both auto gates run in alternating order at every site'; then
  check 'the planned cells run with the two actual gate arguments' ordered "$SRC" order
fi
if harness_leg '3: the two censuses join to their own exact timing rows'; then
  check 'the two census plans join the matching rows despite both labels being present' joins "$SRC" join
  drive "$SRC" preset STUB_MUTATION=preset
  check 'a pair with a preset arm succeeds' test "$got" = 0
  check 'the preset census joins the configured preset even when seeded rows are present' \
    grep -qE "^auto-legacy: joined=1 label='F_preset.*measured_ms=0\.250000$" \
      "$TMP/runs/preset/out/rank_wgrad_1x32x32x32_gate_r1.txt"
  drive "$SRC" dedup STUB_MUTATION=preset-dedup
  check 'a preset joins its deduplicated schedule by digest' test "$got" = 0
  check 'the joined row names the candidate that was timed' \
    grep -qE "^auto-legacy: joined=1 label='F_preset.*timed_as='W_preset.*measured_ms=0\.250000$" \
      "$TMP/runs/dedup/out/rank_wgrad_1x32x32x32_gate_r1.txt"
  drive "$SRC" equivalent STUB_MUTATION=equivalent
  check 'a backend with no copy rate can join both arms' test "$got" = 0
  check 'the report identifies equivalent gates when neither has a copy rate' \
    grep -qxF 'ranked gates: identical (auto resolved no operand delivery rate)' \
      "$TMP/runs/equivalent/out/rank_wgrad_1x32x32x32_gate_r1.txt"
fi
if harness_leg '4: mutated twins are rejected'; then
  no_refusal=$(mutant no-refusal '/^  for knob in EXPLAIN_ONLY / { sub(/ PICK_PROFILES /, " ") } { print }') || exit 2
  expect_rejected 'conflicting pick option slips through' "$no_refusal" refuses '^gh1253_cells: 0 failed'
  fixed_order=$(mutant fixed-order '/if \(\(rep % 2/ { next } { print }') || exit 2
  expect_rejected 'same arm order on every repeat' "$fixed_order" ordered '^--- '
  for mutation in row census leaf preset-wrong-digest legacy-delivery gate-drift; do
    run="mutant-$mutation"
    drive "$SRC" "$run" "STUB_MUTATION=$mutation"
    case "$mutation" in
      row) diagnostic="expected one timing row" ;;
      census) diagnostic="missing seeded-default segment census" ;;
      leaf) diagnostic="resolved configuration differs: model_staged_copy_rate" ;;
      preset-wrong-digest) diagnostic="at digest 44444444/dddddddd, found 0" ;;
      legacy-delivery | gate-drift) diagnostic="ranked gate tags must match" ;;
    esac
    check "$mutation mutation fails the pair" test "$got" = 1
    check "$mutation mutation names the failed join" grep -qF "$diagnostic" "$TMP/runs/$run/stdout"
  done
  check 'missing untimed row reports candidate not_timed beside arm admission refusal' \
    grep -qF 'found 0 (candidate: not_timed; timing_admissions: refused_unbatched=1, admitted=2 (cap_unresolved:refused_unbatched=1, measured_batch:admitted=2))' \
      "$TMP/runs/mutant-row/stdout"
  check 'missing row also reports the sibling arm timing admissions' \
    grep -qF 'auto: timing_admissions: no refusals, admitted=3 (measured_batch:admitted=3)' \
      "$TMP/runs/mutant-row/stdout"
  drive "$SRC" mutant-both-rows STUB_MUTATION=both-rows-refused
  check 'both arms missing rows fail the pair' test "$got" = 1
  check 'both arms missing rows names auto refused_unbatched' \
    grep -qF 'auto: ' "$TMP/runs/mutant-both-rows/stdout"
  check 'both arms missing rows prints auto per-candidate and arm admission refusal' \
    grep -qF 'found 0 (candidate: refused (cap_unresolved:refused_unbatched=1); timing_admissions: refused_unbatched=2, admitted=1 (cap_unresolved:refused_unbatched=2, measured_batch:admitted=1))' \
      "$TMP/runs/mutant-both-rows/stdout"
  check 'both arms missing rows prints auto-legacy per-candidate and arm admission refusal' \
    grep -qF 'found 0 (candidate: refused (measured_batch:refused_contended=1); timing_admissions: refused_contended=1, admitted=2 (measured_batch:refused_contended=1, measured_batch:admitted=2))' \
      "$TMP/runs/mutant-both-rows/stdout"
  drive "$SRC" mutant-no-tune-line STUB_MUTATION=no-tune-line
  check 'missing row without rank-site: tune line still fails' test "$got" = 1
  check 'missing row without rank-site: tune line reports not_timed and unavailable admissions' \
    grep -qF 'found 0 (candidate: not_timed; timing_admissions: unavailable (no rank-site: tune timing_decisions))' \
      "$TMP/runs/mutant-no-tune-line/stdout"
  drive "$SRC" mutant-no-tsv STUB_MUTATION=no-tsv
  check 'missing TSV file still fails as found 0' test "$got" = 1
  check 'missing TSV file reports unavailable candidate rows and arm admission refusals' \
    grep -qF 'found 0 (candidate: unavailable (no calibration rows); timing_admissions: refused_unbatched=3 (cap_unresolved:refused_unbatched=3))' \
      "$TMP/runs/mutant-no-tsv/stdout"
  check 'missing TSV file still reports sibling arm timing admissions' \
    grep -qF 'auto: timing_admissions: no refusals, admitted=3 (measured_batch:admitted=3)' \
      "$TMP/runs/mutant-no-tsv/stdout"
  drive "$SRC" mutant-bad-td STUB_MUTATION=bad-timing-decisions
  check 'unrecognized timing_decisions settle fails closed on missing row' test "$got" = 1
  check 'unrecognized timing_decisions names the bad settle' \
    grep -qF "unrecognized timing_decisions settle 'bogus'" "$TMP/runs/mutant-bad-td/stdout"
  drive "$SRC" joined-bad-td STUB_MUTATION=bad-timing-decisions-joined
  check 'valid TSV joins succeed without validating diagnostic stdout' test "$got" = 0
fi
if harness_leg '5: stock agreement uses preset attribution and retains the serial lookup'; then
  site=rank_wgrad_1x32x32x32
  stock_sites='SITES=wgrad:1,32,32,32'
  preset_row="  shipped: 'default' measured_ms=0.250000 rank_ms=0.500000 admitted=true timed_as='W_preset[bs=256]'"
  drive "$SRC" stock COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset BENCH_PICK=1
  check 'the stock run accepts agreeing plan records from pick and tune' test "$got" = 0
  stock_out="$TMP/runs/stock/out"
  check 'the stock timing log contains the repeated plan' test "$(
    grep -c '^autotune-seeding: plan ' "$stock_out/${site}_time.err")" = 2
  check 'stock default uses the fastest row of the attributed digest' \
    grep -qxF "$preset_row" "$stock_out/${site}_agreement.txt"
  drive "$SRC" replay COMPARE_AUTO_GATE=0 "$stock_sites" TIME_REPEATS=1 EXPLAIN_ONLY="$stock_out"
  check 'the preset join also works with archived timing rows and censuses' test "$got" = 0
  check 'the replay attributes the same measured row' \
    grep -qxF "$preset_row" "$TMP/runs/replay/out/${site}_agreement.txt"
  drive "$SRC" conflict COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset-conflict BENCH_PICK=1
  check 'conflicting plans within a stock timing log fail agreement' test "$got" = 1
  check 'the agreement reader diagnoses the conflicting plan values' \
    grep -qF 'conflicting autotune-seeding: plan values' "$TMP/runs/conflict/stdout"
  # The serial report below is the base reader's output for the single-seeded-row fixture.
  # A second seeded row defeats the old uniqueness heuristic.
  serial_arms=(ceilings nofill nomma mmaonly noocc notxn nostg noidl nobar noilp noshl nolane shipped)
  {
    for arm in "${serial_arms[@]}"; do
      cat <<SERIAL
$arm: joined=3 decided_pairs=3 ordered_right=3 (100.0%) argmin='default' measured_ms=0.500000 fastest='default' fastest_ms=0.500000 argmin_slowdown=1.000
  $arm: 'default' measured_ms=0.500000 rank_ms=0.500000 admitted=true
  $arm: 'seeded' measured_ms=0.750000 rank_ms=0.750000 admitted=true
  $arm: 'W_sketch[control]' measured_ms=1.250000 rank_ms=1.250000 admitted=true
$arm: pick_set=admitted members=3 argmin='default' measured_ms=0.500000 rank_ms=0.500000 fastest='default' fastest_ms=0.500000 rank_ms_of_fastest=0.500000 argmin_slowdown=1.000
$arm: pick_set=admitted+coalesced members=3 argmin='default' measured_ms=0.500000 rank_ms=0.500000 fastest='default' fastest_ms=0.500000 rank_ms_of_fastest=0.500000 argmin_slowdown=1.000
SERIAL
      printf '%s: pick none (no `rank-site: pick` line)\n' "$arm"
    done
    for arm in "${serial_arms[@]:1}"; do
      printf '%s against ceilings: common_decided=3 regressions=0 improvements=0\n' "$arm"
    done
  } > "$TMP/serial-agreement.expected"
  drive "$SRC" serial COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites"
  check 'an unconfigured stock run succeeds' test "$got" = 0
  check 'the complete unconfigured agreement matches the base' \
    diff -u "$TMP/serial-agreement.expected" "$TMP/runs/serial/out/${site}_agreement.txt"
  drive "$SRC" serial-ambiguous COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-serial-ambiguous
  check 'the logged seeded plan disambiguates a second seeded label' test "$got" = 0
  check 'the extra seeded row leaves the agreement tied to the census plan' \
    diff -u "$TMP/serial-agreement.expected" "$TMP/runs/serial-ambiguous/out/${site}_agreement.txt"

  drive "$SRC" profile COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-seeded-preset PICK_PROFILES=reproducible
  check 'the stock preset and explicit profile pick both join' test "$got" = 0
  profile_out="$TMP/runs/profile/out"
  seeded_row="${preset_row/default/seeded}"
  check 'the seeded incumbent uses the stock preset despite the faster profile row' \
    grep -qxF "$seeded_row" "$profile_out/${site}_agreement.txt"
  check 'the extra timing cell supplied its explicit profile pick row' \
    grep -qF "reproducible: pick label='seeded' seeded_label='F_seeded[profile]' row='F_seeded[profile]' measured_ms=0.125000" \
      "$profile_out/${site}_agreement.txt"
  drive "$SRC" profile-replay COMPARE_AUTO_GATE=0 "$stock_sites" TIME_REPEATS=1 \
    EXPLAIN_ONLY="$profile_out" STUB_MUTATION=stock-seeded-preset
  check 'the archived stock preset and profile rows can be replayed' test "$got" = 0
  check 'the replay keeps the stock timing for the seeded incumbent' \
    grep -qxF "$seeded_row" "$TMP/runs/profile-replay/out/${site}_agreement.txt"

  mixed="$profile_out/$site.tsv"
  stock="${mixed}.stock"
  check 'the mixed TSV marks that a stock snapshot is required' grep -qxF \
    '# gh1253_cells: stock snapshot required' "$mixed"
  replay_args=()
  for arm in "${serial_arms[@]}"; do
    replay_args+=("$arm=$profile_out/${site}_$arm.out")
  done
  replay_args+=(--pick "reproducible=$profile_out/${site}_pick_reproducible.out"
    --census "$profile_out/${site}_time.err" --census "$profile_out/${site}_time_r2.err")
  reader="$tree/benchmarks/gh1442_agreement.py"
  got=0
  python3 "$reader" "$mixed" "${replay_args[@]}" \
    >"$TMP/runs/profile/hand-replay.out" 2>"$TMP/runs/profile/hand-replay.err" || got=$?
  check 'hand replay without the stock snapshot refuses' test "$got" = 2
  check 'the refusal names the missing stock input' grep -qF \
    'stock_snapshot_missing:' "$TMP/runs/profile/hand-replay.err"
  check 'the refusal emits no agreement report' test ! -s "$TMP/runs/profile/hand-replay.out"
  got=0
  python3 "$reader" "$mixed" "${replay_args[@]}" --stock-tsv "$stock" \
    >"$TMP/runs/profile/hand-complete.out" 2>"$TMP/runs/profile/hand-complete.err" || got=$?
  check 'hand replay with the stock snapshot succeeds' test "$got" = 0
  check 'hand replay reproduces the complete agreement byte for byte' cmp \
    "$profile_out/${site}_agreement.txt" "$TMP/runs/profile/hand-complete.out"

  partial="$(cd "$TMP" && pwd)/runs/profile-partial"
  mkdir -p "$partial"
  cp "$mixed" "$profile_out/${site}_time.err" "$profile_out/${site}_time_r2.err" "$partial/"
  drive "$SRC" partial-replay COMPARE_AUTO_GATE=0 "$stock_sites" TIME_REPEATS=1 \
    EXPLAIN_ONLY="$partial" STUB_MUTATION=stock-seeded-preset
  check 'EXPLAIN_ONLY refuses a partial archive before building' early_exit partial-replay
  check 'EXPLAIN_ONLY names the missing snapshot path' grep -qF \
    "stock_snapshot_missing: $partial/$site.tsv.stock" "$TMP/runs/partial-replay/stdout"

  drive "$SRC" unused COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" STUB_MUTATION=stock-preset-unused
  check 'an untimed preset leaves a seeded agreement report usable' test "$got" = 0
  check 'the separately timed seeded plan still joins' \
    grep -qxF "  shipped: 'seeded' measured_ms=0.500000 rank_ms=0.500000 admitted=true" \
      "$TMP/runs/unused/out/${site}_agreement.txt"
  drive "$SRC" needed COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" STUB_MUTATION=stock-preset-needed
  check 'an untimed preset fails an agreement that needs it' test "$got" = 1
  check 'the missing preset names its digest' grep -qxF \
    "shipped: preset_unmatched label='default' digest=33333333/cccccccc" \
    "$TMP/runs/needed/out/${site}_agreement.txt"
  check 'the timed leaves still produce a score comparison' \
    grep -qF 'shipped: joined=2 ' "$TMP/runs/needed/out/${site}_agreement.txt"
fi
if harness_leg '6: stock fits use .tsv.stock and agreement refuses truncated stock snapshots'; then
  site=rank_wgrad_1x32x32x32
  stock_sites='SITES=wgrad:1,32,32,32'
  drive "$SRC" mixed-fits COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-serial-profile PICK_PROFILES=reproducible TXN_RATE=1e12
  check 'mixed stock run with TXN_RATE and profile timing cell succeeds' test "$got" = 0
  mixed_out="$TMP/runs/mixed-fits/out"
  check 'stock agreement reads baseline from .tsv.stock rather than the faster profile row' \
    grep -qxF "  shipped: 'default' measured_ms=0.400000 rank_ms=0.500000 admitted=true" \
      "$mixed_out/${site}_agreement.txt"
  check 'stock agreement reads W_sketch from .tsv.stock rather than the faster profile row' \
    grep -qxF "  shipped: 'W_sketch[control]' measured_ms=1.000000 rank_ms=1.250000 admitted=true" \
      "$mixed_out/${site}_agreement.txt"
  check 'explicit profile pick still joins its profile timing row' \
    grep -qF "reproducible: pick label='seeded' seeded_label='F_seeded[profile]' row='F_seeded[profile]' measured_ms=0.125000" \
      "$mixed_out/${site}_agreement.txt"
  check 'gh1253_cells passes .tsv.stock to gh1600_txn_fit (all 3 stock candidates join)' \
    grep -qF 'wgrad_1x32x32x32: joined=3 spread=1.000 ' "$mixed_out/${site}_txn.txt"
  check 'gh1600_txn_fit driver output keeps stock median for default' \
    grep -qF "  wgrad_1x32x32x32: 'default' median_ms=0.450000 " "$mixed_out/${site}_txn.txt"
  check 'gh1600_txn_fit driver output keeps stock median for W_sketch[control]' \
    grep -qF "  wgrad_1x32x32x32: 'W_sketch[control]' median_ms=1.125000 " "$mixed_out/${site}_txn.txt"

  txn_fit="$tree/benchmarks/gh1600_txn_fit.py"
  geo_fit="$tree/benchmarks/gh1821_geometry_fit.py"
  agreement="$tree/benchmarks/gh1442_agreement.py"

  got=0
  python3 "$txn_fit" --rate 1e12 --show \
    "wgrad_1x32x32x32=$mixed_out/$site.tsv,$mixed_out/${site}_notxn.out" \
    >"$TMP/runs/mixed-fits/txn-mixed.out" 2>"$TMP/runs/mixed-fits/txn-mixed.err" || got=$?
  check 'gh1600_txn_fit refuses a marked mixed TSV directly' test "$got" = 2
  check 'gh1600_txn_fit refusal names stock_snapshot_missing' \
    grep -qF 'stock_snapshot_missing:' "$TMP/runs/mixed-fits/txn-mixed.err"
  check 'gh1600_txn_fit refusal emits no stdout' test ! -s "$TMP/runs/mixed-fits/txn-mixed.out"

  got=0
  python3 "$txn_fit" --rate 1e12 --show \
    "wgrad_1x32x32x32=$mixed_out/$site.tsv.stock,$mixed_out/${site}_notxn.out" \
    >"$TMP/runs/mixed-fits/txn-stock.out" 2>"$TMP/runs/mixed-fits/txn-stock.err" || got=$?
  check 'gh1600_txn_fit succeeds on .tsv.stock' test "$got" = 0
  check 'gh1600_txn_fit on .tsv.stock matches the driver output byte for byte' \
    cmp "$mixed_out/${site}_txn.txt" "$TMP/runs/mixed-fits/txn-stock.out"

  got=0
  python3 "$geo_fit" "$mixed_out" \
    >"$TMP/runs/mixed-fits/geo-stock.out" 2>"$TMP/runs/mixed-fits/geo-stock.err" || got=$?
  check 'gh1821_geometry_fit succeeds on a mixed archive using .tsv.stock' test "$got" = 0
  check 'gh1821_geometry_fit reports stock agreement and spread' \
    grep -qxF "F ${site}: agreement=100.0% spread=1.000 argmin='default'@1.000 admitted_argmin@1.000 pass=true" \
      "$TMP/runs/mixed-fits/geo-stock.out"

  check 'gh1600_txn_fit and gh1821_geometry_fit read the exact stock replicate sets' \
    python3 - "$tree/benchmarks" "$mixed_out" "$site" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import gh1600_txn_fit
import gh1821_geometry_fit

out, site = sys.argv[2], sys.argv[3]
want = {"default": [0.5, 0.4], "seeded": [0.75, 0.75], "W_sketch[control]": [1.25, 1.0]}
_, cands, bad, _ = gh1600_txn_fit.load_cell(f"{site}={out}/{site}.tsv.stock,{out}/{site}_notxn.out")
assert not bad, bad
got_txn = {k: v["times"] for k, v in cands.items()}
assert got_txn == want, f"gh1600 replicates: {got_txn!r} != {want!r}"
cells = gh1821_geometry_fit.load(out, "shipped")
assert len(cells) == 1, cells
got_geo = {r["label"]: r["times"] for r in cells[0][2]}
assert got_geo == want, f"gh1821 replicates: {got_geo!r} != {want!r}"
PY

  geo_partial="$TMP/runs/mixed-fits/geo-partial"
  mkdir -p "$geo_partial"
  cp "$mixed_out/$site.tsv" "$mixed_out/${site}_shipped.out" "$geo_partial/"
  got=0
  python3 "$geo_fit" "$geo_partial" \
    >"$TMP/runs/mixed-fits/geo-partial.out" 2>"$TMP/runs/mixed-fits/geo-partial.err" || got=$?
  check 'gh1821_geometry_fit refuses a partial archive missing .tsv.stock' test "$got" = 2
  check 'gh1821_geometry_fit refusal names stock_snapshot_missing' \
    grep -qF 'stock_snapshot_missing:' "$TMP/runs/mixed-fits/geo-partial.err"
  check 'gh1821_geometry_fit refusal emits no stdout' test ! -s "$TMP/runs/mixed-fits/geo-partial.out"

  trunc_dir="$(cd "$TMP" && pwd)/runs/mixed-fits/trunc-archive"
  mkdir -p "$trunc_dir"
  cp "$mixed_out/$site.tsv" "$mixed_out/${site}_time.err" "$mixed_out/${site}_time_r2.err" "$trunc_dir/"
  grep -vF 'F_seeded[stock]' "$mixed_out/$site.tsv.stock" >"$trunc_dir/$site.tsv.stock"
  got=0
  python3 "$agreement" "$mixed_out/$site.tsv" "shipped=$mixed_out/${site}_shipped.out" \
    --stock-tsv "$trunc_dir/$site.tsv.stock" \
    --census "$mixed_out/${site}_time.err" --census "$mixed_out/${site}_time_r2.err" \
    >"$TMP/runs/mixed-fits/trunc-direct.out" 2>"$TMP/runs/mixed-fits/trunc-direct.err" || got=$?
  check 'direct agreement fails on a truncated stock snapshot missing F_seeded[stock]' test "$got" = 1
  check 'direct agreement diagnoses the missing seeded incumbent' \
    grep -qxF "shipped: seeded_plan_unmatched label='seeded' plan='F_seeded[stock]'" \
      "$TMP/runs/mixed-fits/trunc-direct.out"
  check 'truncated snapshot still keeps remaining candidates on stock timings' \
    grep -qxF "  shipped: 'W_sketch[control]' measured_ms=1.000000 rank_ms=1.250000 admitted=true" \
      "$TMP/runs/mixed-fits/trunc-direct.out"

  drive "$SRC" trunc-replay COMPARE_AUTO_GATE=0 "$stock_sites" TIME_REPEATS=1 \
    EXPLAIN_ONLY="$trunc_dir" STUB_MUTATION=stock-serial-profile
  check 'EXPLAIN_ONLY fails on a truncated stock snapshot missing F_seeded[stock]' test "$got" = 1
  check 'EXPLAIN_ONLY diagnoses the missing seeded incumbent' \
    grep -qxF "shipped: seeded_plan_unmatched label='seeded' plan='F_seeded[stock]'" \
      "$TMP/runs/trunc-replay/out/${site}_agreement.txt"

  : >"$TMP/runs/mixed-fits/empty.tsv.stock"
  got=0
  python3 "$agreement" "$mixed_out/$site.tsv" "shipped=$mixed_out/${site}_shipped.out" \
    --stock-tsv "$TMP/runs/mixed-fits/empty.tsv.stock" \
    --census "$mixed_out/${site}_time.err" --census "$mixed_out/${site}_time_r2.err" \
    >"$TMP/runs/mixed-fits/empty-stock.out" 2>"$TMP/runs/mixed-fits/empty-stock.err" || got=$?
  check 'direct agreement refuses an empty stock snapshot' test "$got" = 2
  check 'empty stock snapshot names no calibration rows on stderr' \
    grep -qF 'no calibration rows in ' "$TMP/runs/mixed-fits/empty-stock.err"
  check 'empty stock snapshot emits no stdout' test ! -s "$TMP/runs/mixed-fits/empty-stock.out"
fi
if harness_leg '7: stock fits attribute F_preset and F_seeded incumbents via timing censuses'; then
  site=rank_wgrad_1x32x32x32
  stock_sites='SITES=wgrad:1,32,32,32'
  txn_fit="$tree/benchmarks/gh1600_txn_fit.py"
  geo_fit="$tree/benchmarks/gh1821_geometry_fit.py"

  drive "$SRC" preset-fits COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" TIME_REPEATS=3 \
    STUB_MUTATION=stock-seeded-preset PICK_PROFILES=reproducible TXN_RATE=1e12
  check 'stock-seeded-preset run with TXN_RATE and profile timing cell succeeds' test "$got" = 0
  pf_out="$TMP/runs/preset-fits/out"
  check 'gh1253_cells joins seeded preset incumbent in gh1600_txn_fit with preset spread' \
    grep -qF "wgrad_1x32x32x32: joined=2 spread=1.667 uncovered_accesses=0 off_agreement=100.0% decided=1 off_admitted='seeded'@1.000 off_admitted+coalesced='seeded'@1.000" \
      "$pf_out/${site}_txn.txt"
  check 'gh1600_txn_fit driver output attributes seeded median and timed_as to preset digest' \
    grep -qxF "  wgrad_1x32x32x32: 'seeded' median_ms=0.500000 rank_ms=0.500000 admitted=true uncovered=0 timed_as='W_preset[bs=256]'" \
      "$pf_out/${site}_txn.txt"

  got=0
  python3 "$txn_fit" --rate 1e12 --show \
    --census "$pf_out/${site}_time.err" --census "$pf_out/${site}_time_r2.err" \
    --census "$pf_out/${site}_time_r3.err" \
    "wgrad_1x32x32x32=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out" \
    >"$TMP/runs/preset-fits/txn-bare.out" 2>"$TMP/runs/preset-fits/txn-bare.err" || got=$?
  check 'direct gh1600_txn_fit with bare --census succeeds on single cell' test "$got" = 0
  check 'direct gh1600_txn_fit matches driver output byte for byte' \
    cmp "$pf_out/${site}_txn.txt" "$TMP/runs/preset-fits/txn-bare.out"

  eq_dir="$TMP/runs/preset-fits/device=hip"
  mkdir -p "$eq_dir"
  cp "$pf_out/${site}_time.err" "$eq_dir/"
  got=0
  python3 "$txn_fit" --rate 1e12 --show \
    --census "$eq_dir/${site}_time.err" \
    "wgrad_1x32x32x32=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out" \
    >"$TMP/runs/preset-fits/txn-eqpath.out" 2>"$TMP/runs/preset-fits/txn-eqpath.err" || got=$?
  check 'single-cell bare --census accepts a path containing =' test "$got" = 0
  check 'single-cell bare --census with = matches driver output byte for byte' \
    cmp "$pf_out/${site}_txn.txt" "$TMP/runs/preset-fits/txn-eqpath.out"

  got=0
  python3 "$txn_fit" --rate 1e12 --census "$eq_dir/missing.err" \
    "wgrad_1x32x32x32=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out" \
    >"$TMP/runs/preset-fits/txn-eqmissing.out" 2>"$TMP/runs/preset-fits/txn-eqmissing.err" || got=$?
  check 'missing single-cell bare --census path with = fails with OSError' test "$got" = 2
  check 'missing single-cell bare --census path with = names the missing file' \
    grep -qF 'No such file or directory' "$TMP/runs/preset-fits/txn-eqmissing.err"
  check 'missing single-cell bare --census path emits no stdout' \
    test ! -s "$TMP/runs/preset-fits/txn-eqmissing.out"

  got=0
  python3 "$txn_fit" --staged-rate 1e12 --listed-staged-rate 1e12 \
    --census "wgrad_1x32x32x32=$pf_out/${site}_time.err" \
    --census "wgrad_1x32x32x32=$pf_out/${site}_time_r2.err" \
    --census "wgrad_1x32x32x32=$pf_out/${site}_time_r3.err" \
    "wgrad_1x32x32x32=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out,$pf_out/${site}_nostg.out" \
    >"$TMP/runs/preset-fits/txn-staged.out" 2>"$TMP/runs/preset-fits/txn-staged.err" || got=$?
  check 'gh1600_txn_fit --staged-rate threads --census to the nostg reference too' test "$got" = 0
  check 'gh1600_txn_fit --staged-rate joins the preset incumbent' \
    grep -qF "wgrad_1x32x32x32: joined=2 spread=1.667 uncovered_accesses=0 off_agreement=100.0% decided=1 off_admitted='seeded'@1.000 off_admitted+coalesced='seeded'@1.000" \
      "$TMP/runs/preset-fits/txn-staged.out"

  # Plant a conflicting plan in the profile timing log to verify gh1821_geometry_fit ignores it.
  printf 'autotune-seeding: plan F_seeded[profile]\n' >>"$pf_out/${site}_time_reproducible.err"
  got=0
  python3 "$geo_fit" "$pf_out" \
    >"$TMP/runs/preset-fits/geo.out" 2>"$TMP/runs/preset-fits/geo.err" || got=$?
  check 'gh1821_geometry_fit succeeds on stock-seeded-preset and ignores profile stderr' test "$got" = 0
  check 'gh1821_geometry_fit joins seeded preset incumbent with preset spread' \
    grep -qxF "F ${site}: agreement=100.0% spread=1.667 argmin='seeded'@1.000 admitted_argmin@1.000 pass=true" \
      "$TMP/runs/preset-fits/geo.out"

  check 'gh1600_txn_fit and gh1821_geometry_fit keep only the attributed digest replicates' \
    python3 - "$tree/benchmarks" "$pf_out" "$site" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import gh1600_txn_fit
import gh1821_geometry_fit

out, site = sys.argv[2], sys.argv[3]
want = {"seeded": [0.5, 0.25, 0.5], "W_sketch[control]": [1.25, 1.25, 1.25]}
census = [f"{out}/{site}_time.err", f"{out}/{site}_time_r2.err", f"{out}/{site}_time_r3.err"]
_, cands, bad, _ = gh1600_txn_fit.load_cell(
    f"{site}={out}/{site}.tsv.stock,{out}/{site}_notxn.out", census=census)
assert not bad, bad
got_txn = {k: v["times"] for k, v in cands.items()}
assert got_txn == want, f"gh1600 replicates: {got_txn!r} != {want!r}"
assert cands["seeded"]["timed_as"] == "W_preset[bs=256]", cands["seeded"]
cells = gh1821_geometry_fit.load(out, "shipped")
assert len(cells) == 1, cells
got_geo = {r["label"]: r["times"] for r in cells[0][2]}
assert got_geo == want, f"gh1821 replicates: {got_geo!r} != {want!r}"
PY

  drive "$SRC" preset-default COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset TXN_RATE=1e12
  check 'stock-preset default incumbent run with TXN_RATE succeeds' test "$got" = 0
  pd_out="$TMP/runs/preset-default/out"
  check 'gh1600_txn_fit attributes default incumbent by preset-digest (median 0.375)' \
    grep -qxF "  wgrad_1x32x32x32: 'default' median_ms=0.375000 rank_ms=0.500000 admitted=true uncovered=0 timed_as='W_preset[bs=256]'" \
      "$pd_out/${site}_txn.txt"
  got=0
  python3 "$geo_fit" "$pd_out" \
    >"$TMP/runs/preset-default/geo.out" 2>"$TMP/runs/preset-default/geo.err" || got=$?
  check 'gh1821_geometry_fit joins default preset incumbent' test "$got" = 0
  check 'gh1821_geometry_fit reports default preset argmin' \
    grep -qxF "F ${site}: agreement=100.0% spread=1.000 argmin='default'@1.000 admitted_argmin@1.000 pass=true" \
      "$TMP/runs/preset-default/geo.out"

  drive "$SRC" preset-multi-serial COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-serial-ambiguous
  check 'serial-ambiguous fixture succeeds for multi-cell census check' test "$got" = 0
  sa_out="$TMP/runs/preset-multi-serial/out"
  got=0
  python3 "$txn_fit" --rate 1e12 --show \
    --census "preset=$pf_out/${site}_time.err" \
    --census "preset=$pf_out/${site}_time_r2.err" \
    --census "preset=$pf_out/${site}_time_r3.err" \
    --census "serial=$sa_out/${site}_time.err" \
    --census "serial=$sa_out/${site}_time_r2.err" \
    "preset=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out" \
    "serial=$sa_out/$site.tsv,$sa_out/${site}_notxn.out" \
    >"$TMP/runs/preset-fits/multi.out" 2>"$TMP/runs/preset-fits/multi.err" || got=$?
  check 'multi-cell gh1600_txn_fit binds per-cell censuses' test "$got" = 0
  check 'multi-cell gh1600_txn_fit joins preset incumbent in preset cell' \
    grep -qF "preset: joined=2 spread=1.667 " "$TMP/runs/preset-fits/multi.out"
  check 'multi-cell gh1600_txn_fit disambiguates F_seeded[stock] in serial cell' \
    grep -qF "serial: joined=3 spread=1.000 " "$TMP/runs/preset-fits/multi.out"

  got=0
  python3 "$txn_fit" --rate 1e12 --census "$pf_out/${site}_time.err" \
    "preset=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out" \
    "serial=$sa_out/$site.tsv,$sa_out/${site}_notxn.out" \
    >"$TMP/runs/preset-fits/multi-bare.out" 2>"$TMP/runs/preset-fits/multi-bare.err" || got=$?
  check 'multi-cell gh1600_txn_fit refuses bare --census' test "$got" = 2
  check 'bare multi-cell refusal names CELL=TIMING_STDERR' \
    grep -qF 'CELL=TIMING_STDERR' "$TMP/runs/preset-fits/multi-bare.err"
  check 'bare multi-cell refusal emits no stdout' test ! -s "$TMP/runs/preset-fits/multi-bare.out"

  got=0
  python3 "$txn_fit" --rate 1e12 --census "bogus=$pf_out/${site}_time.err" \
    "preset=$pf_out/$site.tsv.stock,$pf_out/${site}_notxn.out" \
    "serial=$sa_out/$site.tsv,$sa_out/${site}_notxn.out" \
    >"$TMP/runs/preset-fits/unknown-cell.out" 2>"$TMP/runs/preset-fits/unknown-cell.err" || got=$?
  check 'multi-cell gh1600_txn_fit refuses --census naming an unknown cell' test "$got" = 2
  check 'unknown-cell refusal names the unknown cell' \
    grep -qF "unknown cell 'bogus'" "$TMP/runs/preset-fits/unknown-cell.err"
  check 'unknown-cell refusal emits no stdout' test ! -s "$TMP/runs/preset-fits/unknown-cell.out"

  txn_mode=(COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites")
  drive "$SRC" changed-seed "${txn_mode[@]}" STUB_MUTATION=changed-seed TXN_RATE=1e12
  changed="$TMP/runs/changed-seed"
  check 'a different notxn seed leaves the complete run successful' test "$got" = 0
  check 'the driver summary counts no failed cells' \
    test "$(tail -n 1 "$changed/out/driver.log")" = 'gh1253_cells: 0 failed cell(s)'
  check 'the driver log names the site and the two different plans' \
    grep -qxF "wgrad_1x32x32x32: no comparison with transactions off listed='F_seeded[profile]' timed='F_seeded[stock]'" \
      "$changed/out/driver.log"
  check 'the site keeps its agreement report' test -s "$changed/out/${site}_agreement.txt"
  check 'agreement omits only the mismatching notxn seeded row and names both plans' \
    grep -qxF "notxn: seeded_plan_mismatch listed='F_seeded[profile]' timed='F_seeded[stock]' (seeded row omitted; figures cover remaining rows)" \
      "$changed/out/${site}_agreement.txt"
  check 'agreement drops the seeded row from the mismatching notxn arm' \
    grep -qF 'notxn: joined=2 ' "$changed/out/${site}_agreement.txt"
  check 'agreement keeps the seeded row on matching arms' \
    grep -qF 'shipped: joined=3 ' "$changed/out/${site}_agreement.txt"
  check 'the transaction analysis uses the matched listing with the transaction charge already included' \
    grep -qxF "  wgrad_1x32x32x32: 'seeded' median_ms=0.750000 rank_ms=0.750000 admitted=true uncovered=0" \
      "$changed/out/${site}_txn.txt"
  check 'the transaction report identifies the skipped rate comparison' \
    grep -qF 'transactions=as-listed requested_rate=1.000e+12 (comparison skipped)' \
      "$changed/out/${site}_txn.txt"
  drive "$SRC" changed-seed-no-rate "${txn_mode[@]}" STUB_MUTATION=changed-seed
  check 'the changed seed still succeeds without TXN_RATE' test "$got" = 0
  check 'without TXN_RATE no transaction report is written' \
    test ! -e "$TMP/runs/changed-seed-no-rate/out/${site}_txn.txt"
  drive "$SRC" missing-timing-cell "${txn_mode[@]}" STUB_MUTATION=missing-timing-cell TXN_RATE=1e12
  check 'a missing timing TSV still fails the run' test "$got" = 1
  check 'the transaction analysis refuses the missing TSV' \
    grep -qF 'gh1600_txn_fit: [Errno 2] No such file or directory:' "$TMP/runs/missing-timing-cell/stdout"
  drive "$SRC" missing-timing-row "${txn_mode[@]}" STUB_MUTATION=missing-timing-row TXN_RATE=1e12
  check 'a missing timed incumbent still fails despite a different notxn seed' test "$got" = 1
  check 'the transaction analysis refuses the missing timed incumbent' \
    grep -qF 'gh1600_txn_fit: wgrad_1x32x32x32: seeded_plan_unmatched' "$TMP/runs/missing-timing-row/stdout"
  drive "$SRC" failed-timing "${txn_mode[@]}" STUB_MUTATION=failed-timing TXN_RATE=1e12
  check 'a failed timing still fails the run even if it wrote rows' test "$got" = 1
  check 'a failed timing produces no transaction report' \
    test ! -e "$TMP/runs/failed-timing/out/${site}_txn.txt"
  drive "$SRC" missing-seed-record "${txn_mode[@]}" STUB_MUTATION=missing-seed-record TXN_RATE=1e12
  check 'an absent notxn seed record still fails the run' test "$got" = 1
  check 'an absent notxn seed record is a refusal with no transaction report' \
    test ! -s "$TMP/runs/missing-seed-record/out/${site}_txn.txt"

  # gh1821_geometry_fit refuses a recorded mismatch, omits seeded with a named line when the seed
  # record is absent, and refuses duplicate seed records (exit 2, no stdout).
  got=0
  python3 "$geo_fit" --arm notxn "$changed/out" \
    >"$changed/geo-mismatch.out" 2>"$changed/geo-mismatch.err" || got=$?
  check 'gh1821_geometry_fit refuses a recorded seed mismatch with exit 2' test "$got" = 2
  check 'gh1821_geometry_fit mismatch names both plans' \
    grep -qF "${site}: seeded_plan_mismatch listed='F_seeded[profile]' timed='F_seeded[stock]'" \
      "$changed/geo-mismatch.err"
  check 'gh1821_geometry_fit mismatch emits no stdout' test ! -s "$changed/geo-mismatch.out"

  geo_old="$changed/geo-old"
  mkdir -p "$geo_old"
  cp "$changed/out/$site.tsv" "$changed/out/${site}_time.err" "$changed/out/${site}_time_r2.err" "$geo_old/"
  grep -v '^rank-site: seed ' "$changed/out/${site}_shipped.out" >"$geo_old/${site}_shipped.out"
  got=0
  python3 "$geo_fit" "$geo_old" \
    >"$changed/geo-old.out" 2>"$changed/geo-old.err" || got=$?
  check 'gh1821_geometry_fit accepts a pre-seed archive by omitting seeded' test "$got" = 0
  check 'gh1821_geometry_fit prints seeded_plan_unverified when seed record is absent' \
    grep -qxF "${site}: seeded_plan_unverified timed='F_seeded[stock]' (no \`rank-site: seed\` record; seeded row omitted; figures cover remaining rows)" \
      "$changed/geo-old.out"
  check 'gh1821_geometry_fit omits seeded from loaded rows when seed record is absent' \
    python3 - "$tree/benchmarks" "$geo_old" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import gh1821_geometry_fit
cells = gh1821_geometry_fit.load(sys.argv[2], "shipped")
labels = [r["label"] for r in cells[0][2]]
assert labels == ["default", "W_sketch[control]"], labels
PY

  geo_dup="$changed/geo-dup"
  mkdir -p "$geo_dup"
  cp "$changed/out/$site.tsv" "$changed/out/${site}_time.err" "$changed/out/${site}_time_r2.err" "$geo_dup/"
  { printf 'rank-site: seed seeded_label="F_seeded[stock]"\n'; cat "$changed/out/${site}_shipped.out"; } \
    >"$geo_dup/${site}_shipped.out"
  got=0
  python3 "$geo_fit" "$geo_dup" \
    >"$changed/geo-dup.out" 2>"$changed/geo-dup.err" || got=$?
  check 'gh1821_geometry_fit refuses duplicate seed records with exit 2' test "$got" = 2
  check 'gh1821_geometry_fit duplicate seed refusal emits no stdout' test ! -s "$changed/geo-dup.out"

  refuse_seed() { # DESCRIPTION TSV,LISTING[,REFERENCE] LISTED TIMED [OPTIONS...]
    local desc=$1 cell=$2 expected=$3 plan=$4
    shift 4
    got=0
    python3 "$txn_fit" "$@" "site=$cell" \
      >"$changed/fit.out" 2>"$changed/fit.err" || got=$?
    check "$desc refuses with exit 2" test "$got" = 2
    check "$desc names both plans" grep -qF "seeded_plan_mismatch listed=$expected timed='$plan'" "$changed/fit.err"
    check "$desc emits no stdout" test ! -s "$changed/fit.out"
  }
  rows="$changed/out/$site.tsv"
  listed="$changed/out/${site}_notxn.out"
  timed="$changed/out/${site}_time.err"
  refuse_seed 'changed seed' "$rows,$listed" "'F_seeded[profile]'" 'F_seeded[stock]' --census "$timed" --rate 1e12
  refuse_seed 'changed seed in both listings' "$rows,$listed" "'F_seeded[profile]'" 'F_seeded[stock]' \
    --census "$timed" --rate 1e12 --txn-on-listing "$listed"
  refuse_seed 'unique seed without census' "$rows,$listed" "'F_seeded[profile]'" 'F_seeded[stock]'
  refuse_seed 'changed reference seed' "$rows,$changed/out/${site}_shipped.out,$listed" \
    "'F_seeded[profile]'" 'F_seeded[stock]' --census "$timed" --staged-rate 1e12 --listed-staged-rate 1e12
  grep -v '^rank-site: seed ' "$listed" >"$changed/old.out"
  refuse_seed 'archived listing without seed' "$rows,$changed/old.out" None 'F_seeded[stock]' --census "$timed"
  sed 's/F_seeded\[profile\]/none/' "$listed" >"$changed/none.out"
  refuse_seed 'no seed against a seeded census' "$rows,$changed/none.out" "'none'" 'F_seeded[stock]' --census "$timed"

  # A transaction-off listing can seed a sketch where the timing cell fell back to the preset.
  sed 's/seeded_label="none"/seeded_label="F_seeded[profile]"/' "$pf_out/${site}_notxn.out" >"$changed/sketch.out"
  refuse_seed 'seeded listing against a preset census' "$pf_out/$site.tsv.stock,$changed/sketch.out" \
    "'F_seeded[profile]'" 'F_preset[bs=cfg cfg-thresh]' --census "$pf_out/${site}_time.err"

  drive "$SRC" preset-unused-fits COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset-unused TXN_RATE=1e12
  check 'untimed unused preset still succeeds in gh1600_txn_fit via driver' test "$got" = 0
  pu_out="$TMP/runs/preset-unused-fits/out"
  check 'unused preset joins F_seeded[stock] without timed_as' \
    grep -qxF "  wgrad_1x32x32x32: 'seeded' median_ms=0.500000 rank_ms=0.500000 admitted=true uncovered=0" \
      "$pu_out/${site}_txn.txt"
  got=0
  python3 "$geo_fit" "$pu_out" \
    >"$TMP/runs/preset-unused-fits/geo.out" 2>"$TMP/runs/preset-unused-fits/geo.err" || got=$?
  check 'gh1821_geometry_fit succeeds when preset is unused and F_seeded[stock] is timed' test "$got" = 0

  drive "$SRC" preset-needed-fits COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset-needed
  pn_out="$TMP/runs/preset-needed-fits/out"
  got=0
  python3 "$txn_fit" --rate 1e12 \
    --census "$pn_out/${site}_time.err" --census "$pn_out/${site}_time_r2.err" \
    "wgrad_1x32x32x32=$pn_out/$site.tsv,$pn_out/${site}_notxn.out" \
    >"$TMP/runs/preset-needed-fits/txn.out" 2>"$TMP/runs/preset-needed-fits/txn.err" || got=$?
  check 'gh1600_txn_fit refuses a missing attributed preset' test "$got" = 2
  check 'gh1600_txn_fit names preset_unmatched and digest' \
    grep -qF "preset_unmatched label='default' digest=33333333/cccccccc" \
      "$TMP/runs/preset-needed-fits/txn.err"
  check 'gh1600_txn_fit preset_unmatched emits no stdout' test ! -s "$TMP/runs/preset-needed-fits/txn.out"

  got=0
  python3 "$geo_fit" "$pn_out" \
    >"$TMP/runs/preset-needed-fits/geo.out" 2>"$TMP/runs/preset-needed-fits/geo.err" || got=$?
  check 'gh1821_geometry_fit refuses a missing attributed preset' test "$got" = 2
  check 'gh1821_geometry_fit names preset_unmatched and digest' \
    grep -qF "preset_unmatched label='default' digest=33333333/cccccccc" \
      "$TMP/runs/preset-needed-fits/geo.err"
  check 'gh1821_geometry_fit preset_unmatched emits no stdout' test ! -s "$TMP/runs/preset-needed-fits/geo.out"

  # Legacy (<12-column) rows cannot satisfy a preset-digest join.
  cut -f1-5 "$pd_out/$site.tsv" >"$TMP/runs/preset-default/legacy.tsv"
  got=0
  python3 "$txn_fit" --rate 1e12 \
    --census "$pd_out/${site}_time.err" --census "$pd_out/${site}_time_r2.err" \
    "wgrad_1x32x32x32=$TMP/runs/preset-default/legacy.tsv,$pd_out/${site}_notxn.out" \
    >"$TMP/runs/preset-default/legacy.out" 2>"$TMP/runs/preset-default/legacy.err" || got=$?
  check 'gh1600_txn_fit refuses a legacy 5-column row for preset-digest join' test "$got" = 2
  check 'legacy-row refusal names preset_unmatched' \
    grep -qF "preset_unmatched label='default' digest=33333333/cccccccc" \
      "$TMP/runs/preset-default/legacy.err"
  check 'legacy-row refusal emits no stdout' test ! -s "$TMP/runs/preset-default/legacy.out"

  # Truncated F_seeded[stock] with census fails closed in both fit scripts.
  sa_trunc="$TMP/runs/preset-multi-serial/trunc"
  mkdir -p "$sa_trunc"
  cp "$sa_out/${site}_shipped.out" "$sa_out/${site}_notxn.out" \
    "$sa_out/${site}_time.err" "$sa_out/${site}_time_r2.err" "$sa_trunc/"
  grep -vF 'F_seeded[stock]' "$sa_out/$site.tsv" >"$sa_trunc/$site.tsv"
  got=0
  python3 "$txn_fit" --rate 1e12 \
    --census "$sa_trunc/${site}_time.err" --census "$sa_trunc/${site}_time_r2.err" \
    "wgrad_1x32x32x32=$sa_trunc/$site.tsv,$sa_trunc/${site}_notxn.out" \
    >"$TMP/runs/preset-multi-serial/trunc-txn.out" 2>"$TMP/runs/preset-multi-serial/trunc-txn.err" || got=$?
  check 'gh1600_txn_fit refuses a missing census-selected F_seeded[stock]' test "$got" = 2
  check 'gh1600_txn_fit names seeded_plan_unmatched' \
    grep -qF "seeded_plan_unmatched label='seeded' plan='F_seeded[stock]'" \
      "$TMP/runs/preset-multi-serial/trunc-txn.err"
  check 'gh1600_txn_fit seeded_plan_unmatched emits no stdout' \
    test ! -s "$TMP/runs/preset-multi-serial/trunc-txn.out"

  got=0
  python3 "$geo_fit" "$sa_trunc" \
    >"$TMP/runs/preset-multi-serial/trunc-geo.out" 2>"$TMP/runs/preset-multi-serial/trunc-geo.err" || got=$?
  check 'gh1821_geometry_fit refuses a missing census-selected F_seeded[stock]' test "$got" = 2
  check 'gh1821_geometry_fit names seeded_plan_unmatched' \
    grep -qF "seeded_plan_unmatched label='seeded' plan='F_seeded[stock]'" \
      "$TMP/runs/preset-multi-serial/trunc-geo.err"
  check 'gh1821_geometry_fit seeded_plan_unmatched emits no stdout' \
    test ! -s "$TMP/runs/preset-multi-serial/trunc-geo.out"

  drive "$SRC" preset-conflict-fits COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset-conflict BENCH_PICK=1
  pc_out="$TMP/runs/preset-conflict-fits/out"
  got=0
  python3 "$txn_fit" --rate 1e12 \
    --census "$pc_out/${site}_time.err" --census "$pc_out/${site}_time_r2.err" \
    "wgrad_1x32x32x32=$pc_out/$site.tsv,$pc_out/${site}_notxn.out" \
    >"$TMP/runs/preset-conflict-fits/txn.out" 2>"$TMP/runs/preset-conflict-fits/txn.err" || got=$?
  check 'gh1600_txn_fit refuses conflicting plans in a census' test "$got" = 2
  check 'gh1600_txn_fit diagnoses conflicting plans' \
    grep -qF 'conflicting autotune-seeding: plan values' "$TMP/runs/preset-conflict-fits/txn.err"
  check 'gh1600_txn_fit conflict emits no stdout' test ! -s "$TMP/runs/preset-conflict-fits/txn.out"

  got=0
  python3 "$geo_fit" "$pc_out" \
    >"$TMP/runs/preset-conflict-fits/geo.out" 2>"$TMP/runs/preset-conflict-fits/geo.err" || got=$?
  check 'gh1821_geometry_fit refuses conflicting plans in a census' test "$got" = 2
  check 'gh1821_geometry_fit diagnoses conflicting plans' \
    grep -qF 'conflicting autotune-seeding: plan values' "$TMP/runs/preset-conflict-fits/geo.err"
  check 'gh1821_geometry_fit conflict emits no stdout' test ! -s "$TMP/runs/preset-conflict-fits/geo.out"
fi
if harness_leg '8: gh1600_txn_fit and gh1821_geometry_fit guard <2 candidates and empty pick sets'; then
  site=rank_wgrad_1x32x32x32
  site2=rank_wgrad_1x64x32x32
  txn_fit="$tree/benchmarks/gh1600_txn_fit.py"
  geo_fit="$tree/benchmarks/gh1821_geometry_fit.py"
  geo_base="$TMP/runs/geo-guards"

  write_geo_cell() { # DIR ROW_SPECS EXPLAIN_SPECS [CELL_SITE]
    local dir=$1 rows=$2 explains=$3 cell_site=${4:-$site}
    mkdir -p "$dir"
    : >"$dir/$cell_site.tsv"
    : >"$dir/${cell_site}_shipped.out"
    while IFS='|' read -r label digest ms; do
      [ -n "$label" ] || continue
      printf 'cuda\t%s\trs_stub\t%s\t%s\t\t1\t4\t8\tfalse\tfalse\tfalse\n' \
        "$digest" "$label" "$ms" >>"$dir/$cell_site.tsv"
    done <<<"$rows"
    while IFS='|' read -r label rank_ms admitted; do
      [ -n "$label" ] || continue
      printf 'rank-site: explain label="%s" rank_ms=%s admitted=%s\n' \
        "$label" "$rank_ms" "$admitted" >>"$dir/${cell_site}_shipped.out"
      printf 'rank-site: kernels label="%s" kernels="c=%s,m=0.0,txn=0,txn64=0,txn128=0,unc=0,wg=0,thr=32"\n' \
        "$label" "$rank_ms" >>"$dir/${cell_site}_shipped.out"
    done <<<"$explains"
  }

  # 1-candidate cell (2 listed, only 1 joins): must refuse with exit 2 and no stdout.
  one_dir="$geo_base/one-cand"
  write_geo_cell "$one_dir" \
    $'W_sketch[control]|11111111/aaaaaaaa|1.25' \
    $'default|0.5|true\nW_sketch[control]|1.25|true'
  got=0
  python3 "$geo_fit" "$one_dir" >"$geo_base/one-cand.out" 2>"$geo_base/one-cand.err" || got=$?
  check 'gh1821_geometry_fit refuses a 1-candidate cell with exit 2' test "$got" = 2
  check '1-candidate refusal names fewer than two candidates join' \
    grep -qF "${site}: fewer than two candidates join" "$geo_base/one-cand.err"
  check '1-candidate refusal emits no stdout' test ! -s "$geo_base/one-cand.out"

  # Repeated explain label for a single timed candidate still counts as 1 candidate.
  dup_dir="$geo_base/dup-cand"
  write_geo_cell "$dup_dir" \
    $'W_sketch[control]|11111111/aaaaaaaa|1.25' \
    $'W_sketch[control]|1.25|true\nW_sketch[control]|1.25|true'
  got=0
  python3 "$geo_fit" "$dup_dir" >"$geo_base/dup-cand.out" 2>"$geo_base/dup-cand.err" || got=$?
  check 'gh1821_geometry_fit refuses a repeated single explain label with exit 2' test "$got" = 2
  check 'repeated-label refusal names fewer than two candidates join' \
    grep -qF "${site}: fewer than two candidates join" "$geo_base/dup-cand.err"
  check 'repeated-label refusal emits no stdout' test ! -s "$geo_base/dup-cand.out"

  # 0-candidate cell (calibration rows present, none join): same refusal.
  zero_dir="$geo_base/zero-cand"
  write_geo_cell "$zero_dir" \
    $'W_sketch[other]|11111111/aaaaaaaa|1.25' \
    $'W_sketch[control]|1.25|true'
  got=0
  python3 "$geo_fit" "$zero_dir" >"$geo_base/zero-cand.out" 2>"$geo_base/zero-cand.err" || got=$?
  check 'gh1821_geometry_fit refuses a 0-candidate cell with exit 2' test "$got" = 2
  check '0-candidate refusal names fewer than two candidates join' \
    grep -qF "${site}: fewer than two candidates join" "$geo_base/zero-cand.err"
  check '0-candidate refusal emits no stdout' test ! -s "$geo_base/zero-cand.out"

  # All-coalesced cell: admitted set is empty, admitted+coalesced still judges slowdown vs spread.
  coal_dir="$geo_base/all-coal"
  write_geo_cell "$coal_dir" \
    $'W_sketch[gpu 64x64x16/4x4 coal-k]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 64x64x16/4x4 coal-k]|11111111/aaaaaaaa|0.25\nW_sketch[gpu 64x64x16/4x4 coal-k]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 32x32x16/4x4 coal-n]|22222222/bbbbbbbb|1.25\nW_sketch[gpu 32x32x16/4x4 coal-n]|22222222/bbbbbbbb|1.25\nW_sketch[gpu 32x32x16/4x4 coal-n]|22222222/bbbbbbbb|1.25' \
    $'W_sketch[gpu 64x64x16/4x4 coal-k]|0.5|true\nW_sketch[gpu 32x32x16/4x4 coal-n]|1.25|true'
  got=0
  python3 "$geo_fit" "$coal_dir" --copy-rate 1e12 \
    >"$geo_base/all-coal.out" 2>"$geo_base/all-coal.err" || got=$?
  check 'gh1821_geometry_fit handles an all-coalesced cell without crashing' test "$got" = 0
  check 'all-coalesced cell reports admitted+coalesced argmin with admitted_argmin=none' \
    grep -qxF "F ${site}: agreement=100.0% spread=1.667 argmin='W_sketch[gpu 64x64x16/4x4 coal-k]'@1.000 admitted_argmin=none pass=true" \
      "$geo_base/all-coal.out"
  check 'all-coalesced cell rescoring with --copy-rate passes' \
    grep -qxF 'cells/s=1.000e+12 (bytes/s=4.000e+12): passing=1/1' "$geo_base/all-coal.out"
  check 'all-coalesced cell emits no stderr' test ! -s "$geo_base/all-coal.err"

  # Inverted all-coalesced cell: coalesced argmin slower than spread fails pass=false.
  coal_bad_dir="$geo_base/all-coal-bad"
  write_geo_cell "$coal_bad_dir" \
    $'W_sketch[gpu 64x64x16/4x4 coal-k]|11111111/aaaaaaaa|1.25\nW_sketch[gpu 32x32x16/4x4 coal-n]|22222222/bbbbbbbb|0.50' \
    $'W_sketch[gpu 64x64x16/4x4 coal-k]|0.5|true\nW_sketch[gpu 32x32x16/4x4 coal-n]|1.25|true'
  got=0
  python3 "$geo_fit" "$coal_bad_dir" \
    >"$geo_base/all-coal-bad.out" 2>"$geo_base/all-coal-bad.err" || got=$?
  check 'inverted all-coalesced cell exits 0 without crashing' test "$got" = 0
  check 'inverted all-coalesced cell fails the coalesced slowdown criterion' \
    grep -qxF "F ${site}: agreement=0.0% spread=1.000 argmin='W_sketch[gpu 64x64x16/4x4 coal-k]'@2.500 admitted_argmin=none pass=false" \
      "$geo_base/all-coal-bad.out"

  # Admitted cell (positive control): both fit scripts succeed with pass=true.
  adm_dir="$geo_base/admitted"
  write_geo_cell "$adm_dir" \
    $'W_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.25\nW_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 32x32x16/4x4]|22222222/bbbbbbbb|1.25' \
    $'W_sketch[gpu 64x64x16/4x4]|0.5|true\nW_sketch[gpu 32x32x16/4x4]|1.25|true'
  got=0
  python3 "$geo_fit" "$adm_dir" --copy-rate 1e12 \
    >"$geo_base/admitted-geo.out" 2>"$geo_base/admitted-geo.err" || got=$?
  check 'gh1821_geometry_fit passes an admitted cell' test "$got" = 0
  check 'gh1821_geometry_fit admitted cell reports pass=true' \
    grep -qxF "F ${site}: agreement=100.0% spread=1.667 argmin='W_sketch[gpu 64x64x16/4x4]'@1.000 admitted_argmin@1.000 pass=true" \
      "$geo_base/admitted-geo.out"
  check 'gh1821_geometry_fit admitted cell counts in passing=1/1' \
    grep -qxF 'cells/s=1.000e+12 (bytes/s=4.000e+12): passing=1/1' "$geo_base/admitted-geo.out"
  check 'gh1821_geometry_fit admitted cell emits no stderr' test ! -s "$geo_base/admitted-geo.err"

  got=0
  python3 "$txn_fit" --rate 1e12 "${site}=$adm_dir/$site.tsv,$adm_dir/${site}_shipped.out" \
    >"$geo_base/admitted-txn.out" 2>"$geo_base/admitted-txn.err" || got=$?
  check 'gh1600_txn_fit passes an admitted cell' test "$got" = 0
  check 'gh1600_txn_fit admitted cell reports pass=true' \
    grep -qF "${site}: rate=1.000e+12 agreement=100.0% pass=true" "$geo_base/admitted-txn.out"
  check 'gh1600_txn_fit admitted cell emits no stderr' test ! -s "$geo_base/admitted-txn.err"

  # All-unadmitted cell (gh-ocannl-2528): empty admitted+coalesced pick set must be refused
  # (exit 2, no stdout) by both fit scripts rather than passing vacuously.
  unadm_dir="$geo_base/all-unadm"
  write_geo_cell "$unadm_dir" \
    $'W_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.25\nW_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 32x32x16/4x4]|22222222/bbbbbbbb|1.25' \
    $'W_sketch[gpu 64x64x16/4x4]|0.5|false\nW_sketch[gpu 32x32x16/4x4]|1.25|false'
  got=0
  python3 "$geo_fit" "$unadm_dir" --copy-rate 1e12 \
    >"$geo_base/all-unadm-geo.out" 2>"$geo_base/all-unadm-geo.err" || got=$?
  check 'gh1821_geometry_fit refuses an all-unadmitted cell with exit 2' test "$got" = 2
  check 'gh1821_geometry_fit all-unadmitted refusal names no admitted candidates join' \
    grep -qF "${site}: no admitted candidates join" "$geo_base/all-unadm-geo.err"
  check 'gh1821_geometry_fit all-unadmitted refusal emits no stdout' test ! -s "$geo_base/all-unadm-geo.out"

  got=0
  python3 "$txn_fit" --rate 1e12 "${site}=$unadm_dir/$site.tsv,$unadm_dir/${site}_shipped.out" \
    >"$geo_base/all-unadm-txn-rate.out" 2>"$geo_base/all-unadm-txn-rate.err" || got=$?
  check 'gh1600_txn_fit --rate refuses an all-unadmitted cell with exit 2' test "$got" = 2
  check 'gh1600_txn_fit --rate all-unadmitted refusal names no admitted candidates join' \
    grep -qF "${site}: no admitted candidates join" "$geo_base/all-unadm-txn-rate.err"
  check 'gh1600_txn_fit --rate all-unadmitted refusal emits no stdout' test ! -s "$geo_base/all-unadm-txn-rate.out"

  got=0
  python3 "$txn_fit" "${site}=$unadm_dir/$site.tsv,$unadm_dir/${site}_shipped.out" \
    >"$geo_base/all-unadm-txn-sweep.out" 2>"$geo_base/all-unadm-txn-sweep.err" || got=$?
  check 'gh1600_txn_fit sweep refuses an all-unadmitted cell with exit 2' test "$got" = 2
  check 'gh1600_txn_fit sweep all-unadmitted refusal names no admitted candidates join' \
    grep -qF "${site}: no admitted candidates join" "$geo_base/all-unadm-txn-sweep.err"
  check 'gh1600_txn_fit sweep all-unadmitted refusal emits no stdout' test ! -s "$geo_base/all-unadm-txn-sweep.out"

  # Multi-cell batch with an earlier admitted cell and a later all-unadmitted cell: both scripts
  # refuse with exit 2 and emit no partial stdout.
  multi_dir="$geo_base/multi-unadm"
  write_geo_cell "$multi_dir" \
    $'W_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 32x32x16/4x4]|22222222/bbbbbbbb|1.25' \
    $'W_sketch[gpu 64x64x16/4x4]|0.5|true\nW_sketch[gpu 32x32x16/4x4]|1.25|true' \
    "$site"
  write_geo_cell "$multi_dir" \
    $'W_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 32x32x16/4x4]|22222222/bbbbbbbb|1.25' \
    $'W_sketch[gpu 64x64x16/4x4]|0.5|false\nW_sketch[gpu 32x32x16/4x4]|1.25|false' \
    "$site2"
  got=0
  python3 "$geo_fit" "$multi_dir" --copy-rate 1e12 \
    >"$geo_base/multi-unadm-geo.out" 2>"$geo_base/multi-unadm-geo.err" || got=$?
  check 'gh1821_geometry_fit refuses multi-cell dir with an all-unadmitted cell' test "$got" = 2
  check 'gh1821_geometry_fit multi-cell refusal names the all-unadmitted cell' \
    grep -qF "${site2}: no admitted candidates join" "$geo_base/multi-unadm-geo.err"
  check 'gh1821_geometry_fit multi-cell refusal emits no stdout' test ! -s "$geo_base/multi-unadm-geo.out"

  got=0
  python3 "$txn_fit" --rate 1e12 \
    "${site}=$multi_dir/$site.tsv,$multi_dir/${site}_shipped.out" \
    "${site2}=$multi_dir/$site2.tsv,$multi_dir/${site2}_shipped.out" \
    >"$geo_base/multi-unadm-txn.out" 2>"$geo_base/multi-unadm-txn.err" || got=$?
  check 'gh1600_txn_fit refuses multi-cell run with an all-unadmitted cell' test "$got" = 2
  check 'gh1600_txn_fit multi-cell refusal names the all-unadmitted cell' \
    grep -qF "${site2}: no admitted candidates join" "$geo_base/multi-unadm-txn.err"
  check 'gh1600_txn_fit multi-cell refusal emits no stdout' test ! -s "$geo_base/multi-unadm-txn.out"

  # --no-coalesced dropping the only admitted candidate leaves 2 unadmitted non-coalesced rows:
  # passes without --no-coalesced, refused with exit 2 when --no-coalesced empties the pick set.
  nocoal_dir="$geo_base/nocoal-unadm"
  write_geo_cell "$nocoal_dir" \
    $'W_sketch[gpu 64x64x16/4x4]|11111111/aaaaaaaa|0.50\nW_sketch[gpu 32x32x16/4x4]|22222222/bbbbbbbb|1.25\nW_sketch[gpu 64x64x16/4x4 coal-k]|33333333/cccccccc|0.40' \
    $'W_sketch[gpu 64x64x16/4x4]|0.5|false\nW_sketch[gpu 32x32x16/4x4]|1.25|false\nW_sketch[gpu 64x64x16/4x4 coal-k]|0.4|true'
  got=0
  python3 "$txn_fit" --rate 1e12 "${site}=$nocoal_dir/$site.tsv,$nocoal_dir/${site}_shipped.out" \
    >"$geo_base/nocoal-with.out" 2>"$geo_base/nocoal-with.err" || got=$?
  check 'gh1600_txn_fit passes when an admitted coalesced candidate remains' test "$got" = 0
  check 'gh1600_txn_fit with admitted coalesced reports pass=true' \
    grep -qF "${site}: rate=1.000e+12 agreement=100.0% pass=true" "$geo_base/nocoal-with.out"
  got=0
  python3 "$txn_fit" --no-coalesced --rate 1e12 "${site}=$nocoal_dir/$site.tsv,$nocoal_dir/${site}_shipped.out" \
    >"$geo_base/nocoal-empty.out" 2>"$geo_base/nocoal-empty.err" || got=$?
  check 'gh1600_txn_fit --no-coalesced refuses when only coalesced candidates were admitted' test "$got" = 2
  check 'gh1600_txn_fit --no-coalesced refusal names no admitted candidates join' \
    grep -qF "${site}: no admitted candidates join" "$geo_base/nocoal-empty.err"
  check 'gh1600_txn_fit --no-coalesced refusal emits no stdout' test ! -s "$geo_base/nocoal-empty.out"

  # --staged-rate nostg reference: admitted reference passes, all-unadmitted reference (directly
  # or after --no-coalesced) is refused with exit 2 and empty stdout.
  got=0
  python3 "$txn_fit" --staged-rate 1e12 --listed-staged-rate 1e12 \
    "${site}=$adm_dir/$site.tsv,$adm_dir/${site}_shipped.out,$adm_dir/${site}_shipped.out" \
    >"$geo_base/staged-adm-ref.out" 2>"$geo_base/staged-adm-ref.err" || got=$?
  check 'gh1600_txn_fit --staged-rate passes with an admitted nostg reference' test "$got" = 0
  check 'gh1600_txn_fit --staged-rate admitted nostg reports passing=1/1' \
    grep -qF 'passing=1/1' "$geo_base/staged-adm-ref.out"
  check 'gh1600_txn_fit --staged-rate admitted nostg emits no stderr' test ! -s "$geo_base/staged-adm-ref.err"

  got=0
  python3 "$txn_fit" --staged-rate 1e12 --listed-staged-rate 1e12 \
    "${site}=$adm_dir/$site.tsv,$adm_dir/${site}_shipped.out,$unadm_dir/${site}_shipped.out" \
    >"$geo_base/staged-unadm-ref.out" 2>"$geo_base/staged-unadm-ref.err" || got=$?
  check 'gh1600_txn_fit --staged-rate refuses an all-unadmitted nostg reference with exit 2' test "$got" = 2
  check 'gh1600_txn_fit --staged-rate refusal names cell and nostg reference' \
    grep -qF "${site}: nostg listing has no admitted candidates" "$geo_base/staged-unadm-ref.err"
  check 'gh1600_txn_fit --staged-rate all-unadmitted nostg refusal emits no stdout' \
    test ! -s "$geo_base/staged-unadm-ref.out"

  got=0
  python3 "$txn_fit" --no-coalesced --staged-rate 1e12 --listed-staged-rate 1e12 \
    "${site}=$nocoal_dir/$site.tsv,$adm_dir/${site}_shipped.out,$nocoal_dir/${site}_shipped.out" \
    >"$geo_base/staged-nocoal-ref.out" 2>"$geo_base/staged-nocoal-ref.err" || got=$?
  check 'gh1600_txn_fit --no-coalesced --staged-rate refuses when nostg only had coalesced admitted' test "$got" = 2
  check 'gh1600_txn_fit --no-coalesced --staged-rate refusal names cell and nostg reference' \
    grep -qF "${site}: nostg listing has no admitted candidates" "$geo_base/staged-nocoal-ref.err"
  check 'gh1600_txn_fit --no-coalesced --staged-rate refusal emits no stdout' \
    test ! -s "$geo_base/staged-nocoal-ref.out"

  check 'gh1821_geometry_fit.evaluate omits empty pick sets and report never marks them pass=true' \
    python3 - "$tree/benchmarks" "$coal_dir" <<'PY'
import contextlib, io, sys
sys.path.insert(0, sys.argv[1])
import gh1821_geometry_fit

coal_cells = gh1821_geometry_fit.load(sys.argv[2], "shipped")
coal_res = gh1821_geometry_fit.evaluate(coal_cells, None, 0, 0.10)
assert len(coal_res) == 1 and sorted(coal_res[0][2]) == ["admitted+coalesced"], coal_res

# Direct Python call on synthetic all-unadmitted rows (bypassing load): evaluate stays safe and
# report refuses to count an empty admitted+coalesced pick set as pass=true.
cell_name, mnk, rows = coal_cells[0]
unadm_rows = [dict(r, adm=False) for r in rows]
unadm_res = gh1821_geometry_fit.evaluate([(cell_name, mnk, unadm_rows)], None, 0, 0.10)
assert len(unadm_res) == 1 and unadm_res[0][2] == {} and unadm_res[0][3] == 1.0, unadm_res
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    passing = gh1821_geometry_fit.report("F", unadm_res)
out = buf.getvalue()
assert passing == 0 and "pass=false" in out and "pass=true" not in out, (passing, out)
PY
fi
if harness_leg '9: gh1600_txn_fit --idle-rate refuses listings without idl= and rescores ones with it'; then
  site=rank_wgrad_1x32x32x32
  txn_fit="$tree/benchmarks/gh1600_txn_fit.py"
  idl_dir="$TMP/runs/idle-fit"
  mkdir -p "$idl_dir"
  cat >"$idl_dir/rows.tsv" <<'TSV'
hip	11111111/aaaaaaaa	rs_stub	W_sketch[guarded]	2.000		1	4	8	false	false	false
hip	22222222/bbbbbbbb	rs_stub	W_sketch[unguarded]	1.000		1	4	8	false	false	false
TSV
  cat >"$idl_dir/no_idl.out" <<'OUT'
rank-site: explain site=wgrad label="W_sketch[guarded]" rank_ms=0.900000 admitted=true
rank-site: kernels site=wgrad label="W_sketch[guarded]" kernels=c=0.900000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=4096,thr=256,occ=1.000000,stg=1.000000e+08,shl=0.000000e+00
rank-site: explain site=wgrad label="W_sketch[unguarded]" rank_ms=1.000000 admitted=true
rank-site: kernels site=wgrad label="W_sketch[unguarded]" kernels=c=1.000000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=4096,thr=256,occ=1.000000,stg=2.000000e+08,shl=0.000000e+00
OUT
  cat >"$idl_dir/with_idl.out" <<'OUT'
rank-site: explain site=wgrad label="W_sketch[guarded]" rank_ms=0.900000 admitted=true
rank-site: kernels site=wgrad label="W_sketch[guarded]" kernels=c=0.900000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=4096,thr=256,occ=1.000000,stg=1.000000e+08,shl=0.000000e+00,idl=1.000000e+08
rank-site: explain site=wgrad label="W_sketch[unguarded]" rank_ms=1.000000 admitted=true
rank-site: kernels site=wgrad label="W_sketch[unguarded]" kernels=c=1.000000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=4096,thr=256,occ=1.000000,stg=2.000000e+08,shl=0.000000e+00,idl=0.000000e+00
OUT
  got=0
  python3 "$txn_fit" --idle-rate 5e11 "w=$idl_dir/rows.tsv,$idl_dir/no_idl.out" \
    >"$idl_dir/no_idl.stdout" 2>"$idl_dir/no_idl.stderr" || got=$?
  check 'gh1600_txn_fit --idle-rate refuses listings without idl=' test "$got" = 2
  check 'missing idl= refusal names idl=' grep -qF 'needs kernel lines carrying idl=' "$idl_dir/no_idl.stderr"
  check 'missing idl= refusal emits no stdout' test ! -s "$idl_dir/no_idl.stdout"
  got=0
  python3 "$txn_fit" --idle-rate 5e11 "w=$idl_dir/rows.tsv,$idl_dir/with_idl.out" \
    >"$idl_dir/with_idl.stdout" 2>"$idl_dir/with_idl.stderr" || got=$?
  check 'gh1600_txn_fit --idle-rate succeeds and flips order on listings with idl=' test "$got" = 0
  check 'gh1600_txn_fit --idle-rate picks the unguarded leaf at 100% agreement' \
    grep -qF "w=100.0%@1.000:'W_sketch[unguarded]'" "$idl_dir/with_idl.stdout"
  for bad_spec in \
    '--idle-rate=-1' '--idle-rate=0' '--idle-rate=nan' '--idle-rate=inf' \
    '--listed-idle-rate=-1' '--listed-idle-rate=sweep' '--listed-idle-rate=nan' \
    '--listed-idle-rate=inf'; do
    flag="${bad_spec%%=*}"
    val="${bad_spec#*=}"
    tag="$(printf '%s_%s' "${flag#--}" "$val" | tr -c 'A-Za-z0-9_' '_')"
    got=0
    python3 "$txn_fit" "$flag" "$val" "w=$idl_dir/nonexistent.tsv,$idl_dir/nonexistent.out" \
      >"$idl_dir/bad_${tag}.out" 2>"$idl_dir/bad_${tag}.err" || got=$?
    check "gh1600_txn_fit refuses $flag $val before loading listings" test "$got" = 2
    check "refusal of $flag $val names $flag" grep -qF -- "$flag:" "$idl_dir/bad_${tag}.err"
    check "refusal of $flag $val emits no stdout" test ! -s "$idl_dir/bad_${tag}.out"
  done
  got=0
  python3 "$txn_fit" --idle-rate none --listed-idle-rate none "w=$idl_dir/rows.tsv,$idl_dir/with_idl.out" \
    >"$idl_dir/none_idl.out" 2>"$idl_dir/none_idl.err" || got=$?
  check 'gh1600_txn_fit accepts none for --idle-rate and --listed-idle-rate' test "$got" = 0
fi
if harness_leg '10: calibration TSV refusal rows attribute per-candidate refusals and keep existing readers intact'; then
  # Per-candidate refusal vs never-timed vs retried-then-admitted vs preset-digest refusal.
  drive "$SRC" cand-refused STUB_MUTATION=row-refused
  check 'refused selected candidate fails the pair' test "$got" = 1
  check 'refused selected candidate reports its own settle and admission beside arm totals' \
    grep -qF 'found 0 (candidate: refused (cap_unresolved:refused_unbatched=1); timing_admissions: refused_unbatched=1, admitted=2 (cap_unresolved:refused_unbatched=1, measured_batch:admitted=2))' \
      "$TMP/runs/cand-refused/stdout"

  drive "$SRC" preset-refused STUB_MUTATION=preset-refused
  check 'refused preset candidate fails the pair' test "$got" = 1
  check 'refused preset candidate reports per-candidate refusal via preset digest' \
    grep -qF "at digest 33333333/cccccccc, found 0 (candidate: refused (cap_unresolved:refused_unbatched=1); timing_admissions: refused_unbatched=1, admitted=2 (cap_unresolved:refused_unbatched=1, measured_batch:admitted=2))" \
      "$TMP/runs/preset-refused/stdout"

  drive "$SRC" retried-admitted STUB_MUTATION=row-refused-then-admitted
  check 'candidate refused once then admitted still joins cleanly' test "$got" = 0
  check 'retried-then-admitted join reports the admitted measurement' \
    grep -qE "^auto-legacy: joined=1 .*plan bbbbbbbb.*measured_ms=2\.500000$" \
      "$TMP/runs/retried-admitted/out/rank_wgrad_1x32x32x32_gate_r1.txt"

  # Legacy 12-column TSVs (and re-emitted 14-column rows with empty settle) remain readable and
  # report the exact same unavailable legacy attribution when a selected plan is missing.
  drive "$SRC" legacy12-join STUB_MUTATION=legacy12-join
  check 'legacy 12-column TSV still joins cleanly' test "$got" = 0
  drive "$SRC" legacy12-missing STUB_MUTATION=legacy12-missing
  check 'legacy 12-column TSV missing row fails the pair' test "$got" = 1
  check 'legacy 12-column TSV missing row reports unavailable legacy schema' \
    grep -qF 'found 0 (candidate: unavailable (legacy calibration TSV); timing_admissions: refused_unbatched=1, admitted=2 (cap_unresolved:refused_unbatched=1, measured_batch:admitted=2))' \
      "$TMP/runs/legacy12-missing/stdout"
  drive "$SRC" legacy14-reemitted-missing STUB_MUTATION=legacy14-reemitted-missing
  check 're-emitted legacy 14-column TSV missing row fails the pair' test "$got" = 1
  check 're-emitted legacy 14-column TSV matches legacy 12-column unavailable status (not not_timed)' \
    grep -qF 'found 0 (candidate: unavailable (legacy calibration TSV); timing_admissions: refused_unbatched=1, admitted=2 (cap_unresolved:refused_unbatched=1, measured_batch:admitted=2))' \
      "$TMP/runs/legacy14-reemitted-missing/stdout"

  # Malformed 14-column TSV rows fail closed.
  for bad_mut in \
    "bad-tsv-admission|unrecognized calibration admission 'bogus_admission'" \
    "bad-tsv-settle|unrecognized calibration settle 'bogus_settle'" \
    "bad-tsv-refused-ms|refused calibration row must have empty measured_ms" \
    "bad-tsv-refused-empty-settle|unrecognized calibration settle ''"; do
    mut="${bad_mut%%|*}"
    expect="${bad_mut#*|}"
    drive "$SRC" "mutant-$mut" "STUB_MUTATION=$mut"
    check "$mut fails closed" test "$got" = 1
    check "$mut names the schema violation" grep -qF "$expect" "$TMP/runs/mutant-$mut/stdout"
  done

  # Existing TSV readers (gh1442_agreement, gh1600_txn_fit, gh1821_geometry_fit) ignore refused
  # 14-column rows and match their admitted-only outputs byte for byte.
  site=rank_wgrad_1x32x32x32
  stock_sites='SITES=wgrad:1,32,32,32'
  drive "$SRC" mixed-refusals-base COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-preset TXN_RATE=1e12
  check 'stock-preset base run with 14-column admitted rows succeeds' test "$got" = 0
  base_out="$TMP/runs/mixed-refusals-base/out"
  with_ref="$TMP/runs/mixed-refusals-with-ref"
  mkdir -p "$with_ref"
  cp "$base_out"/*.tsv "$base_out"/*.out "$base_out"/*.err "$with_ref/"
  cat >>"$with_ref/$site.tsv" <<'TSV'
cuda	33333333/cccccccc	rs_stub	W_preset[bs=256]		0.500000	1	4	8	false	false	false	refused_unbatched	cap_unresolved
cuda	11111111/aaaaaaaa	rs_stub	W_sketch[control]		1.250000	1	4	8	false	false	false	refused_contended	measured_batch
cuda	99999999/00000000	rs_stub	W_sketch[only_refused]			1	4	8	false	false	false	refused_unreadable	isolated
TSV
  agreement="$tree/benchmarks/gh1442_agreement.py"
  txn_fit="$tree/benchmarks/gh1600_txn_fit.py"
  geo_fit="$tree/benchmarks/gh1821_geometry_fit.py"

  got=0
  python3 "$agreement" "$with_ref/$site.tsv" "shipped=$with_ref/${site}_shipped.out" \
    --census "$with_ref/${site}_time.err" --census "$with_ref/${site}_time_r2.err" \
    >"$TMP/runs/mixed-refusals-agree.out" 2>"$TMP/runs/mixed-refusals-agree.err" || got=$?
  check 'gh1442_agreement succeeds on 14-column TSV with refused rows' test "$got" = 0
  check 'gh1442_agreement ignores refused rows and joins preset by digest' \
    grep -qxF "  shipped: 'default' measured_ms=0.250000 rank_ms=0.500000 admitted=true timed_as='W_preset[bs=256]'" \
      "$TMP/runs/mixed-refusals-agree.out"
  check 'gh1442_agreement emits no stderr on mixed admitted+refused TSV' \
    test ! -s "$TMP/runs/mixed-refusals-agree.err"

  got=0
  python3 "$txn_fit" --rate 1e12 --show \
    --census "$with_ref/${site}_time.err" --census "$with_ref/${site}_time_r2.err" \
    "wgrad_1x32x32x32=$with_ref/$site.tsv,$with_ref/${site}_notxn.out" \
    >"$TMP/runs/mixed-refusals-txn.out" 2>"$TMP/runs/mixed-refusals-txn.err" || got=$?
  check 'gh1600_txn_fit succeeds on 14-column TSV with refused rows' test "$got" = 0
  check 'gh1600_txn_fit output on mixed admitted+refused TSV matches admitted-only output byte for byte' \
    cmp "$base_out/${site}_txn.txt" "$TMP/runs/mixed-refusals-txn.out"

  got=0
  python3 "$geo_fit" "$base_out" \
    >"$TMP/runs/mixed-refusals-geo-base.out" 2>"$TMP/runs/mixed-refusals-geo-base.err" || got=$?
  check 'gh1821_geometry_fit succeeds on 14-column admitted-only TSV' test "$got" = 0
  got=0
  python3 "$geo_fit" "$with_ref" \
    >"$TMP/runs/mixed-refusals-geo-ref.out" 2>"$TMP/runs/mixed-refusals-geo-ref.err" || got=$?
  check 'gh1821_geometry_fit succeeds on 14-column TSV with refused rows' test "$got" = 0
  check 'gh1821_geometry_fit output on mixed admitted+refused TSV matches admitted-only output byte for byte' \
    cmp "$TMP/runs/mixed-refusals-geo-base.out" "$TMP/runs/mixed-refusals-geo-ref.out"

  # A refused row for a profile's seeded plan in the stock TSV must not suppress the profile timing cell.
  drive "$SRC" profile-refused COMPARE_AUTO_GATE=0 RANK_ONLY=1 "$stock_sites" \
    STUB_MUTATION=stock-profile-refused PICK_PROFILES=reproducible
  check 'stock TSV with refused profile plan still runs profile timing cell and succeeds' test "$got" = 0
  check 'profile timing cell ran after stock refusal and joined its admitted measurement' \
    grep -qF "reproducible: pick label='seeded' seeded_label='F_seeded[profile]' row='F_seeded[profile]' measured_ms=0.125000" \
      "$TMP/runs/profile-refused/out/${site}_agreement.txt"

  # Refusal-only archives (either main .tsv or .tsv.stock) must fail EXPLAIN_ONLY preflight before building.
  refonly="$(cd "$TMP" && pwd)/runs/refusal-only-archive"
  mkdir -p "$refonly"
  cat >"$refonly/$site.tsv" <<'TSV'
cuda	33333333/cccccccc	rs_stub	W_preset[bs=256]		0.500000	1	4	8	false	false	false	refused_unbatched	cap_unresolved
TSV
  drive "$SRC" refonly-replay COMPARE_AUTO_GATE=0 "$stock_sites" TIME_REPEATS=1 EXPLAIN_ONLY="$refonly"
  check 'EXPLAIN_ONLY refuses a refusal-only archive before building' early_exit refonly-replay
  check 'EXPLAIN_ONLY refusal-only preflight names no admitted timing rows' \
    grep -qF "EXPLAIN_ONLY: no admitted timing rows for site wgrad:1,32,32,32 in $refonly/$site.tsv" \
      "$TMP/runs/refonly-replay/stdout"

  refstock="$(cd "$TMP" && pwd)/runs/refusal-only-stock-archive"
  mkdir -p "$refstock"
  cat >"$refstock/$site.tsv" <<'TSV'
cuda	33333333/cccccccc	rs_stub	W_preset[bs=256]		0.500000	1	4	8	false	false	false	refused_unbatched	cap_unresolved
# gh1253_cells: stock snapshot required
cuda	55555555/eeeeeeee	rs_stub	F_seeded[profile]	0.125		1	4	8	false	false	false	admitted	measured_batch
TSV
  cat >"$refstock/$site.tsv.stock" <<'TSV'
cuda	33333333/cccccccc	rs_stub	W_preset[bs=256]		0.500000	1	4	8	false	false	false	refused_unbatched	cap_unresolved
TSV
  drive "$SRC" refstock-replay COMPARE_AUTO_GATE=0 "$stock_sites" TIME_REPEATS=1 EXPLAIN_ONLY="$refstock"
  check 'EXPLAIN_ONLY refuses a mixed archive whose .tsv.stock has only refused rows before building' \
    early_exit refstock-replay
  check 'EXPLAIN_ONLY refusal-only stock preflight names the .tsv.stock path' \
    grep -qF "EXPLAIN_ONLY: no admitted timing rows for site wgrad:1,32,32,32 in $refstock/$site.tsv.stock" \
      "$TMP/runs/refstock-replay/stdout"
fi
if harness_leg '11: gh1600_txn_fit --barrier-rate refuses listings without bar= and rescores ones with it'; then
  txn_fit="$tree/benchmarks/gh1600_txn_fit.py"
  bar_dir="$TMP/runs/barrier-fit"
  mkdir -p "$bar_dir"
  cat >"$bar_dir/rows.tsv" <<'TSV'
cuda	11111111/aaaaaaaa	rs_stub	W_sketch[many_bar]	2.000		1	4	8	false	false	false
cuda	22222222/bbbbbbbb	rs_stub	W_sketch[few_bar]	1.000		1	4	8	false	false	false
TSV
  cat >"$bar_dir/no_bar.out" <<'OUT'
rank-site: explain site=outproj label="W_sketch[many_bar]" rank_ms=1.000000 admitted=true
rank-site: kernels site=outproj label="W_sketch[many_bar]" kernels=c=1.000000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=5248,thr=256,occ=1.000000,stg=2.710000e+08,shl=0.000000e+00,idl=0.000000e+00
rank-site: explain site=outproj label="W_sketch[few_bar]" rank_ms=1.000000 admitted=true
rank-site: kernels site=outproj label="W_sketch[few_bar]" kernels=c=1.000000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=34816,thr=256,occ=1.000000,stg=2.710000e+08,shl=0.000000e+00,idl=0.000000e+00
OUT
  cat >"$bar_dir/with_bar.out" <<'OUT'
rank-site: explain site=outproj label="W_sketch[many_bar]" rank_ms=1.000000 admitted=true
rank-site: kernels site=outproj label="W_sketch[many_bar]" kernels=c=1.000000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=5248,thr=256,occ=1.000000,stg=2.710000e+08,shl=0.000000e+00,idl=0.000000e+00,bar=3.390000e+07
rank-site: explain site=outproj label="W_sketch[few_bar]" rank_ms=1.000000 admitted=true
rank-site: kernels site=outproj label="W_sketch[few_bar]" kernels=c=1.000000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=34816,thr=256,occ=1.000000,stg=2.710000e+08,shl=0.000000e+00,idl=0.000000e+00,bar=4.240000e+06
OUT
  got=0
  python3 "$txn_fit" --barrier-rate 1.5e11 "w=$bar_dir/rows.tsv,$bar_dir/no_bar.out" \
    >"$bar_dir/no_bar.stdout" 2>"$bar_dir/no_bar.stderr" || got=$?
  check 'gh1600_txn_fit --barrier-rate refuses listings without bar=' test "$got" = 2
  check 'missing bar= refusal names bar=' grep -qF 'needs kernel lines carrying bar=' "$bar_dir/no_bar.stderr"
  check 'missing bar= refusal emits no stdout' test ! -s "$bar_dir/no_bar.stdout"
  got=0
  python3 "$txn_fit" --barrier-rate 1.5e11 "w=$bar_dir/rows.tsv,$bar_dir/with_bar.out" \
    >"$bar_dir/with_bar.stdout" 2>"$bar_dir/with_bar.stderr" || got=$?
  check 'gh1600_txn_fit --barrier-rate succeeds and separates tied schedules with bar=' test "$got" = 0
  check 'gh1600_txn_fit --barrier-rate picks the few-barrier leaf at 100% agreement' \
    grep -qF "w=100.0%@1.000:'W_sketch[few_bar]'" "$bar_dir/with_bar.stdout"
  # Joint --staged-rate + --barrier-rate with a nonzero --listed-barrier-rate subtracts the listed
  # barrier charge from the nostg reference (and refuses a nostg reference without bar=).
  # In nostg_with_bar.out, many_bar has c=1.200 (bar=3.39e7 -> -0.226 ms -> 0.974 ms stripped) and
  # few_bar has c=1.100 (bar=4.24e6 -> -0.028 ms -> 1.072 ms stripped): as listed, few_bar wins
  # (100% off_agreement); once the listed barrier charge is stripped, many_bar wins (0% off_agreement).
  cat >"$bar_dir/nostg_with_bar.out" <<'OUT'
rank-site: explain site=outproj label="W_sketch[many_bar]" rank_ms=1.200000 admitted=true
rank-site: kernels site=outproj label="W_sketch[many_bar]" kernels=c=1.200000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=5248,thr=256,occ=1.000000,stg=0.000000e+00,shl=0.000000e+00,idl=0.000000e+00,bar=3.390000e+07
rank-site: explain site=outproj label="W_sketch[few_bar]" rank_ms=1.100000 admitted=true
rank-site: kernels site=outproj label="W_sketch[few_bar]" kernels=c=1.100000,m=0.000000,txn=0.000000e+00,txn64=0.000000e+00,txn128=0.000000e+00,unc=0,wg=34816,thr=256,occ=1.000000,stg=0.000000e+00,shl=0.000000e+00,idl=0.000000e+00,bar=4.240000e+06
OUT
  got=0
  python3 "$txn_fit" --staged-rate 1e12 --listed-staged-rate 1e12 \
    --barrier-rate 1.5e11 --listed-barrier-rate 1.5e11 \
    "w=$bar_dir/rows.tsv,$bar_dir/with_bar.out,$bar_dir/no_bar.out" \
    >"$bar_dir/joint_nobar.out" 2>"$bar_dir/joint_nobar.err" || got=$?
  check 'joint --staged-rate + --barrier-rate refuses nostg reference without bar= when listed rate is nonzero' \
    test "$got" = 2
  check 'joint missing nostg bar= names nostg listing' \
    grep -qF 'nostg listing needs kernel lines carrying bar=' "$bar_dir/joint_nobar.err"
  got=0
  python3 "$txn_fit" --staged-rate 1e12 --listed-staged-rate 1e12 \
    --barrier-rate 1.5e11 --listed-barrier-rate 1.5e11 \
    "w=$bar_dir/rows.tsv,$bar_dir/with_bar.out,$bar_dir/nostg_with_bar.out" \
    >"$bar_dir/joint_withbar.out" 2>"$bar_dir/joint_withbar.err" || got=$?
  check 'joint --staged-rate + --barrier-rate succeeds and strips listed barrier from nostg baseline' \
    test "$got" = 0
  check 'joint --staged-rate + --barrier-rate off baseline reflects stripped nostg order' \
    grep -qF "off_agreement=0.0% decided=1 off_admitted='W_sketch[many_bar]'@2.000" "$bar_dir/joint_withbar.out"
fi
if harness_leg '12: an upper-edge fill fit stops the driver unless admitted; FILL_CANDIDATES extends the grid'; then
  fill_mode=(COMPARE_AUTO_GATE=0 RANK_ONLY=1 FIT_FILL=1 SITES=wgrad:1,32,32,32)
  fitted_err=out/rank_wgrad_1x32x32x32_fitted.err
  stops_at_edge() { # SUBJECT RUN
    drive "$1" "$2" "${fill_mode[@]}" &&
      [[ $got == 1 ]] && grep -qxF 'issue --repeats=10' "$TMP/runs/$2/calls" &&
      ! compgen -G "$TMP/runs/$2/out/rank_*" >/dev/null
  }
  stops_on_usage() { # SUBJECT RUN
    drive "$1" "$2" "${fill_mode[@]}" FILL_CANDIDATES=1024,99999999999999999999 &&
      [[ $got == 1 ]] && grep -qF 'the issue cell rejected its arguments (exit 64); stopping' \
        "$TMP/runs/$2/stdout" && ! compgen -G "$TMP/runs/$2/out/rank_*" >/dev/null
  }
  check 'an upper-edge fill fit stops the driver before any ranking cell' stops_at_edge "$SRC" edge
  check 'the stop names both remedies' grep -qF \
    'extend the grid past it with FILL_CANDIDATES, or set ADMIT_UPPER_EDGE_FILL=1 to rank by it; stopping' \
    "$TMP/runs/edge/stdout"
  drive "$SRC" admit "${fill_mode[@]}" ADMIT_UPPER_EDGE_FILL=1
  check 'an admitted upper-edge fit runs the ranking cells' test "$got" = 0
  check 'the admission reaches the issue cell' grep -qxF 'issue --repeats=10 --admit-upper-edge' \
    "$TMP/runs/admit/calls"
  check 'the admitted capped fill reaches the fitted arm' \
    grep -qF '"key":"model_fill_threads","value":"2048"' "$TMP/runs/admit/$fitted_err"
  drive "$SRC" grid "${fill_mode[@]}" FILL_CANDIDATES=1024,2048,3072,4096
  check 'an extended grid fits inside it and runs the ranking cells' test "$got" = 0
  check 'the grid reaches the issue cell' grep -qxF 'issue --repeats=10 --candidates=1024,2048,3072,4096' \
    "$TMP/runs/grid/calls"
  check 'the interior fill reaches the fitted arm' \
    grep -qF '"key":"model_fill_threads","value":"3072"' "$TMP/runs/grid/$fitted_err"
  check 'an issue cell rejecting its arguments stops the driver before any ranking cell' \
    stops_on_usage "$SRC" overflow
  shipped_err=out/rank_wgrad_1x32x32x32_shipped.err
  runs_on_after_crash() { # SUBJECT RUN
    drive "$1" "$2" "${fill_mode[@]}" STUB_ISSUE=crash &&
      [[ $got == 1 ]] && ! grep -qF 'stopping' "$TMP/runs/$2/stdout" &&
      [[ -s "$TMP/runs/$2/$shipped_err" ]] && ! grep -qF '"key":"model_fill_threads"' "$TMP/runs/$2/$shipped_err" &&
      # gh-ocannl-2812: the arm that ran under the shipped constants is reported as `shipped`.
      ! compgen -G "$TMP/runs/$2/out/rank_*_fitted.*" >/dev/null &&
      grep -q '^shipped' "$TMP/runs/$2/out/rank_wgrad_1x32x32x32_agreement.txt" &&
      ! grep -q '^fitted' "$TMP/runs/$2/out/rank_wgrad_1x32x32x32_agreement.txt"
  }
  check 'an issue cell crashing under valid arguments leaves the ranking cells to run without its fit, named shipped, the run failed' \
    runs_on_after_crash "$SRC" crash
  n=0
  for spec in "${fill_mode[*]} FILL_CANDIDATES=0,2048|FILL_CANDIDATES must be comma-separated positive thread counts" \
    "${fill_mode[*]} ADMIT_UPPER_EDGE_FILL=yes|ADMIT_UPPER_EDGE_FILL must be 0 or 1" \
    'COMPARE_AUTO_GATE=0 RANK_ONLY=1 FILL_CANDIDATES=4096|which this mode does not run' \
    'COMPARE_AUTO_GATE=0 CAPACITY_ONLY=1 ADMIT_UPPER_EDGE_FILL=1|which this mode does not run' \
    'FILL_CANDIDATES=4096|which this mode does not run'; do
    read -r -a settings <<<"${spec%%|*}"
    n=$((n + 1))
    drive "$SRC" "refuse-fill-$n" "${settings[@]}"
    check "${spec%%|*} is refused before building" early_exit "refuse-fill-$n"
    check "${spec%%|*} names the reason" grep -qF "${spec#*|}" "$TMP/runs/refuse-fill-$n/stdout"
  done
  no_stop=$(mutant no-stop '{ sub(/\[\[ \$last_rc -eq 4 \]\]/, "false") } { print }') || exit 2
  expect_rejected 'an upper-edge refusal the driver runs past' "$no_stop" stops_at_edge '^== cell rank_'
  no_usage_stop=$(mutant no-usage-stop '{ sub(/\[\[ \$last_rc -eq 64 \]\]/, "false") } { print }') || exit 2
  expect_rejected 'an argument refusal the driver runs past' "$no_usage_stop" stops_on_usage '^== cell rank_'
  crash_stop=$(mutant crash-stop '{ sub(/\[\[ \$last_rc -eq 64 \]\]/, "[[ $last_rc -eq 2 ]]") } { print }') || exit 2
  expect_rejected 'a crash read as an argument refusal' "$crash_stop" runs_on_after_crash 'stopping$'
  always_fitted=$(mutant always-fitted \
    '{ sub(/^fitted_arm=shipped$/, "fitted_arm=fitted") } { print }') ||
    exit 2
  expect_rejected 'an arm named fitted after its issue cell failed' "$always_fitted" runs_on_after_crash \
    '^== cell rank_wgrad_1x32x32x32_fitted'
fi
if harness_leg '13: a bandwidth or calibrate cell rejecting its arguments stops the driver'; then
  capacity_mode=(COMPARE_AUTO_GATE=0 CAPACITY_ONLY=1)
  stops_on_bandwidth_usage() { # SUBJECT RUN
    drive "$1" "$2" "${capacity_mode[@]}" STUB_USAGE=bandwidth &&
      [[ $got == 1 ]] && grep -qF 'the bandwidth cell rejected its arguments (exit 64); stopping' \
        "$TMP/runs/$2/stdout" && ! grep -q '^calibrate' "$TMP/runs/$2/calls"
  }
  stops_on_calibrate_usage() { # SUBJECT RUN
    drive "$1" "$2" "${capacity_mode[@]}" STUB_USAGE=calibrate &&
      [[ $got == 1 ]] && grep -qF 'the calibrate cell rejected its arguments (exit 64); stopping' \
        "$TMP/runs/$2/stdout" && ! grep -qF 'CAPACITY_ONLY: fitted' "$TMP/runs/$2/stdout"
  }
  runs_on_after_bandwidth_crash() { # SUBJECT RUN
    drive "$1" "$2" "${capacity_mode[@]}" STUB_CRASH=bandwidth &&
      [[ $got == 1 ]] && ! grep -qF 'stopping' "$TMP/runs/$2/stdout" &&
      grep -q '^calibrate' "$TMP/runs/$2/calls"
  }
  # The calibrate cell's launched command line, as cells.py recorded it, not the driver's summary.
  hands_bandwidth_on() { # SUBJECT RUN
    drive "$1" "$2" "${capacity_mode[@]}" && [[ $got == 0 ]] &&
      python3 -c 'import json, sys; sys.exit(sys.argv[2] not in json.load(open(sys.argv[1]))["argv"])' \
        "$TMP/runs/$2/out/calibrate/cell.json" --ocannl_model_dram_bandwidth=1.000000e+11
  }
  check 'the calibrate cell is launched with the fitted bandwidth' hands_bandwidth_on "$SRC" capacity
  check 'a bandwidth cell rejecting its arguments stops the driver before the calibrate cell' \
    stops_on_bandwidth_usage "$SRC" bandwidth-usage
  check 'a calibrate cell rejecting its arguments stops the driver before its summary' \
    stops_on_calibrate_usage "$SRC" calibrate-usage
  check 'a bandwidth cell crashing under valid arguments leaves the calibrate cell to run, the run failed' \
    runs_on_after_bandwidth_crash "$SRC" bandwidth-crash
  no_usage_stop=$(mutant no-usage-stop '{ sub(/\[\[ \$last_rc -eq 64 \]\]/, "false") } { print }') || exit 2
  expect_rejected 'a bandwidth argument refusal the driver runs past' "$no_usage_stop" \
    stops_on_bandwidth_usage '^== cell calibrate'
  expect_rejected 'a calibrate argument refusal the driver runs past' "$no_usage_stop" \
    stops_on_calibrate_usage 'CAPACITY_ONLY: fitted'
  crash_stop=$(mutant crash-stop '{ sub(/\[\[ \$last_rc -eq 64 \]\]/, "[[ $last_rc -eq 2 ]]") } { print }') || exit 2
  expect_rejected 'a bandwidth crash read as an argument refusal' "$crash_stop" \
    runs_on_after_bandwidth_crash 'stopping$'
  no_handoff=$(mutant no-handoff '/^  cell calibrate / { sub(/ \$\{calibrate_flags.*$/, "") } { print }') || exit 2
  expect_rejected 'a calibrate cell launched without the fitted bandwidth' "$no_handoff" \
    hands_bandwidth_on '^gh1253_cells: CAPACITY_ONLY: fitted --ocannl_model_dram_bandwidth=1.000000e\+11'
fi
if harness_leg '14: full mode names its arm fitted only when a calibration cell fitted a constant'; then
  full_mode=(COMPARE_AUTO_GATE=0 TIME_REPEATS=1 SITES=wgrad:1,32,32,32)
  full_site=rank_wgrad_1x32x32x32
  full_arm_is() { # RUN EXPECTED_ARM
    local run=$1 arm=$2 other=shipped
    if [[ $arm == shipped ]]; then other=fitted; fi
    [[ $got == 1 ]] && ! grep -qF 'stopping' "$TMP/runs/$run/stdout" &&
      [[ -s "$TMP/runs/$run/out/${full_site}_${arm}.err" ]] &&
      ! compgen -G "$TMP/runs/$run/out/rank_*_${other}.*" >/dev/null &&
      grep -q "^${arm}:" "$TMP/runs/$run/out/${full_site}_agreement.txt" &&
      ! grep -q "^${other}:" "$TMP/runs/$run/out/${full_site}_agreement.txt"
  }
  full_all_fail_shipped() { # SUBJECT RUN
    drive "$1" "$2" "${full_mode[@]}" STUB_CRASH=bandwidth,calibrate,issue FILL_CHAINS=4 &&
      full_arm_is "$2" shipped &&
      grep -qF '"key":"model_fill_chains","value":"4"' "$TMP/runs/$2/out/${full_site}_shipped.err" &&
      ! grep -qF '"key":"model_dram_bandwidth"' "$TMP/runs/$2/out/${full_site}_shipped.err" &&
      ! grep -qF '"key":"model_cache_capacity"' "$TMP/runs/$2/out/${full_site}_shipped.err" &&
      ! grep -qF '"key":"model_fill_threads"' "$TMP/runs/$2/out/${full_site}_shipped.err"
  }
  full_one_fit_fitted() { # SUBJECT RUN
    drive "$1" "$2" "${full_mode[@]}" STUB_CRASH=calibrate,issue &&
      full_arm_is "$2" fitted &&
      grep -qF '"key":"model_dram_bandwidth","value":"1.000000e+11"' "$TMP/runs/$2/out/${full_site}_fitted.err"
  }
  full_no_dram_fitted() { # SUBJECT RUN
    drive "$1" "$2" "${full_mode[@]}" STUB_CRASH=bandwidth,issue STUB_CALIBRATE=no-dram &&
      full_arm_is "$2" fitted &&
      grep -qF '"key":"model_cache_capacity","value":"none"' "$TMP/runs/$2/out/${full_site}_fitted.err"
  }
  check 'full mode names its arm shipped when every calibration cell fails, even with caller-stated FILL_CHAINS' \
    full_all_fail_shipped "$SRC" full-all-fail
  check 'full mode keeps its arm fitted when one calibration fit survives' \
    full_one_fit_fitted "$SRC" full-one-fit
  check 'full mode counts calibrate model_cache_capacity=none (no DRAM reached) as fitted' \
    full_no_dram_fitted "$SRC" full-no-dram
  full_always_fitted=$(mutant full-always-fitted \
    '{ sub(/^fitted_arm=shipped$/, "fitted_arm=fitted") } { print }') || exit 2
  expect_rejected 'full-mode arm named fitted after every calibration cell failed' \
    "$full_always_fitted" full_all_fail_shipped "^== cell ${full_site}_fitted"
  ilp_counts_fitted=$(mutant ilp-counts-fitted \
    '{ sub(/^fitted_arm=shipped$/, "fitted_arm=shipped; if [[ -n \"${ilp_flag[*]:-}\" ]]; then fitted_arm=fitted; fi") } { print }') || exit 2
  expect_rejected 'caller-stated ilp_flag raises full-mode arm to fitted' \
    "$ilp_counts_fitted" full_all_fail_shipped "^== cell ${full_site}_fitted"
  no_dram_unfitted=$(mutant no-dram-unfitted \
    '{ sub(/add_fitted_flag "--ocannl_model_cache_capacity=none"/, "model+=(\"--ocannl_model_cache_capacity=none\")") } { print }') || exit 2
  expect_rejected 'calibrate no-DRAM reading leaves full-mode arm shipped' \
    "$no_dram_unfitted" full_no_dram_fitted "^== cell ${full_site}_shipped"
fi
if harness_leg '15: CAPACITY_ONLY refuses ranking knobs and reports only calibration-fitted flags'; then
  cap_mode=(COMPARE_AUTO_GATE=0 CAPACITY_ONLY=1)
  cap_refuses_ranking() { # SUBJECT RUN
    drive "$1" "$2" "${cap_mode[@]}" FILL_CHAINS=4 &&
      [[ $got == 2 && ! -e "$TMP/runs/$2/calls" ]] &&
      grep -qF 'CAPACITY_ONLY runs only bandwidth and calibrate, so FILL_CHAINS conflicts with this mode' \
        "$TMP/runs/$2/stdout"
  }
  cap_fitted_only_on_crash() { # SUBJECT RUN
    drive "$1" "$2" "${cap_mode[@]}" STUB_CRASH=bandwidth,calibrate FILL_CHAINS=4 &&
      [[ $got == 1 ]] &&
      grep -qF 'gh1253_cells: CAPACITY_ONLY: fitted nothing; 2 cell(s) failed' "$TMP/runs/$2/stdout" &&
      ! grep -qF 'fitted --ocannl_model_fill_chains=' "$TMP/runs/$2/stdout"
  }
  for spec in \
    'FILL_CHAINS=4|FILL_CHAINS' \
    'SHARED_LOAD_RATE=1e12|SHARED_LOAD_RATE' \
    'FILL_LANE_WIDTH=32|FILL_LANE_WIDTH' \
    'STAGED_COPY_RATE=5e11|STAGED_COPY_RATE' \
    'STAGED_IDLE_RATE=5e11|STAGED_IDLE_RATE' \
    'BARRIER_RATE=1.5e11|BARRIER_RATE'; do
    setting=${spec%%|*}
    knob=${spec#*|}
    run="cap-refuse-$knob"
    drive "$SRC" "$run" "${cap_mode[@]}" "$setting"
    check "CAPACITY_ONLY refuses $setting before building" early_exit "$run"
    check "CAPACITY_ONLY refusal names $knob" \
      grep -qF "CAPACITY_ONLY runs only bandwidth and calibrate, so $knob conflicts with this mode" \
        "$TMP/runs/$run/stdout"
  done
  drive "$SRC" cap-both-crash "${cap_mode[@]}" STUB_CRASH=bandwidth,calibrate
  check 'CAPACITY_ONLY with both calibration cells failing exits 1' test "$got" = 1
  check 'CAPACITY_ONLY with both calibration cells failing reports fitted nothing' \
    grep -qF 'gh1253_cells: CAPACITY_ONLY: fitted nothing; 2 cell(s) failed' \
      "$TMP/runs/cap-both-crash/stdout"
  drive "$SRC" cap-one-crash "${cap_mode[@]}" STUB_CRASH=calibrate
  check 'CAPACITY_ONLY with calibrate failing exits 1' test "$got" = 1
  check 'CAPACITY_ONLY with calibrate failing reports only bandwidth fit' \
    grep -qF 'gh1253_cells: CAPACITY_ONLY: fitted --ocannl_model_dram_bandwidth=1.000000e+11; 1 cell(s) failed' \
      "$TMP/runs/cap-one-crash/stdout"
  # Negative control 1: dropping the CAPACITY_ONLY refusal loop lets FILL_CHAINS past preflight,
  # while fitted_flags alone still prevents reporting the caller flag as fitted.
  cap_no_refuse=$(mutant cap-no-refuse '
    /^  for knob in FILL_CHAINS / { skip = 1; next }
    skip && /^  done$/ { skip = 0; next }
    !skip { print }') || exit 2
  expect_rejected 'CAPACITY_ONLY accepts ranking knob when refusal is removed' \
    "$cap_no_refuse" cap_refuses_ranking '^== cell bandwidth'
  check 'fitted_flags still reports fitted nothing even if refusal is bypassed' \
    cap_fitted_only_on_crash "$cap_no_refuse" cap-fitted-only-bypass
  # Negative control 2: also reverting fitted_flags back to model reports caller-stated FILL_CHAINS as fitted.
  cap_leak_fitted=$(mutant cap-leak-fitted '
    /^  for knob in FILL_CHAINS / { skip = 1; next }
    skip && /^  done$/ { skip = 0; next }
    !skip { sub(/fitted \$\{fitted_flags\[\*\]:-nothing\}/, "fitted ${model[*]:-nothing}"); print }') || exit 2
  expect_rejected 'reverting fitted_flags to model reports caller-stated FILL_CHAINS as fitted when both cells crash' \
    "$cap_leak_fitted" cap_fitted_only_on_crash 'CAPACITY_ONLY: fitted --ocannl_model_fill_chains=4; 2 cell\(s\) failed'
fi
if harness_leg '16: driver.log is complete when the driver returns'; then
  # The slow writer: a tee that has everything a second before it writes any of it.
  mkdir -p "$TMP/slow" "$tree/_build/default/benchmarks/runners/ocannl"
  cat >"$TMP/slow/tee" <<SH
#!/bin/sh
case " \$* " in *driver.log*) ;; *) exec '$(command -v tee)' "\$@" ;; esac
text=\$(cat)
sleep 1
printf '%s\n' "\$text" | '$(command -v tee)' "\$@"
SH
  # A measured program that fails or, held, takes a second to stop: its cell's last words are late.
  cat >"$TMP/slow/runner" <<'PY'
#!/usr/bin/env python3
import json
import os
import signal
import sys
import time

for arg in sys.argv[1:]:
    if arg.startswith("--ocannl_"):
        key, value = arg.removeprefix("--ocannl_").split("=", 1)
        print(json.dumps(dict(ocannl_config=1, key=key, value=value, source="commandline",
                              layer="commandline", profile=None, origin=arg),
                         separators=(",", ":")), file=sys.stderr)
mode = os.environ["SLOW_MODE"]
if mode == "fail":
    sys.exit(1)
if mode == "hold":
    def stop(*_):
        time.sleep(1)
        sys.exit(1)
    signal.signal(signal.SIGTERM, stop)
    held = os.environ["CALLS"] + ".held"  # names the cell runner, whole once it is there
    with open(held + ".new", "w") as f:
        print(os.getppid(), file=f)
    os.rename(held + ".new", held)
    time.sleep(20)
print("model_peak_memory_bandwidth=1.000000e+11\nmodel_cache_capacity=4194304")
print(json.dumps({"framework": "ocannl", "step_ms": {"p10": 4, "p50": 5, "p90": 6},
                  "losses": [1.0, 0.5]}))
PY
  # The build, held in SLOW_MODE=build: a driver whose cells and build go through one supervisor.
  cat >"$TMP/slow/dune" <<SH
#!/bin/sh
[ "\$SLOW_MODE" != build ] || SLOW_MODE=hold exec '$TMP/slow/runner'
exec '$TMP/shims/dune' "\$@"
SH
  chmod +x "$TMP/slow/tee" "$TMP/slow/runner" "$TMP/slow/dune"
  for target in tools/calibrate_bandwidth.exe tools/calibrate_cache_capacity.exe \
    benchmarks/runners/ocannl/bench_gpt.exe bin/narrow_gebp_bench.exe; do
    mkdir -p "$(dirname "$tree/_build/default/$target")"
    cp "$TMP/slow/runner" "$tree/_build/default/$target" || exit 2
  done
  mkdir -p "$TMP/fixtures" && : >"$TMP/fixtures/fx.safetensors"
  # [launch DRIVER RUN MODE]: exec the scratch tree's DRIVER under /bin/bash (3.2 on macOS), in a
  # process group of its own. Start it with `&` and put its pid in $fixture at once, for
  # cleanup_fixture.
  launch() {
    local driver=$1 dir="$TMP/runs/$2" mode=$3
    local args=(cuda "$dir/out" 90)
    case $driver in
      gh1253_flip_cells.sh) args=(--skip-box-check "${args[@]}") ;;
      gh834_cells.sh) args=(cc "$dir/out" "$TMP/fixtures/fx.safetensors" 90 build) ;;
      gh1133_cells.sh)
        args=(--skip-box-check "$dir/out" "$tree" 90 build)
        if [[ $mode == hold ]]; then args+=(provenance kprof); fi
        ;;
      gh1003_fold_cells.sh) args=(--skip-box-check "$dir/out" 90 build) ;;
      gh1180_tie_ab.sh) args=(measure "$tree" "$dir/out" 2 f32:8:8:8:1:2:4 f32:8:8:8:1:4:2) ;;
    esac
    exec env -i PATH="$TMP/slow:$TMP/shims:$PATH" HOME="$HOME" LC_ALL=C CALLS="$dir/calls" \
      SLOW_MODE="$mode" BACKEND=cuda CAPACITY_ONLY=1 FIXTURE_DIR="$TMP/fixtures" FIXTURES=fx \
      perl -e 'setpgrp(0, 0); $SIG{INT} = "DEFAULT"; exec @ARGV or die "exec: $!\n"' \
      /bin/bash "$tree/benchmarks/$driver" "${args[@]}"
  }
  await_held() { # RUN
    local i
    for ((i = 0; i < 600; i++)); do
      [[ ! -e "$TMP/runs/$1/calls.held" ]] || return 0
      sleep .05
    done
    return 1
  }
  # [returned DRIVER SUBJECT RUN MODE [SIGNAL TARGET]]: run SUBJECT as DRIVER, its output to a file
  # so that nothing here waits for it to close; send SIGNAL to the TARGET (driver or group) once a
  # cell is held; and keep driver.log as it is when the driver returns, in RUN/returned.log, with
  # the status in got. Whatever still writes then is waited for, after the copy.
  returned() {
    local dir="$TMP/runs/$3" signal=${5-} target=${6-}
    mkdir -p "$dir"
    cp "$2" "$tree/benchmarks/$1" || return 2
    launch "$1" "$3" "$4" >"$dir/stdout" 2>&1 &
    fixture=$!
    if [[ -n $signal ]]; then
      await_held "$3"
      if [[ $target == group ]]; then kill "-$signal" -- "-$fixture"; else kill "-$signal" "$fixture"; fi
    fi
    got=0
    wait "$fixture" 2>/dev/null || got=$?
    # A driver behind the slow tee may have no log yet.
    cp "$dir/out/driver.log" "$dir/returned.log" 2>/dev/null || : >"$dir/returned.log"
    fixture_gone
  }
  ends() { # DRIVER SUBJECT RUN MODE STATUS LAST_LINE [SIGNAL TARGET]
    returned "$1" "$2" "$3" "$4" ${7+"$7" "$8"}
    local log="$TMP/runs/$3/returned.log"
    # The caller's stdout ends with the whole log (the box gate prints ahead of it).
    [[ $got == "$5" ]] && [[ $(tail -n 1 "$log") == "$6" ]] &&
      tail -n "$(($(wc -l <"$log")))" "$TMP/runs/$3/stdout" | cmp -s - "$log"
  }
  # The interrupted cell's own last line is there too.
  interrupted() { # DRIVER RUN STATUS SIGNAL TARGET
    ends "$1" "$here/$1" "$2" hold "$3" "$1: interrupted (exit $3)" "$4" "$5" &&
      grep -qE '^(bin_)?cells: .*(terminated by signal|interrupted)' "$TMP/runs/$2/returned.log"
  }
  unread() { # DRIVER RUN: the caller stops reading before the driver ends
    mkdir -p "$TMP/runs/$2"
    cp "$here/$1" "$tree/benchmarks/$1" || return 2
    # The flip driver's box gate prints one line ahead of the log, which the caller does read.
    launch "$1" "$2" ok > >([[ $1 != gh1253_flip_cells.sh ]] || read -r _) 2>&1 &
    fixture=$!
    got=0
    wait "$fixture" 2>/dev/null || got=$?
    fixture_gone && [[ $got == 0 ]]
  }
  # A fleet slot's lock reaches a cell as an open descriptor of its runner. The runner itself is
  # asked: a lock that is merely still held may be the driver's, or its wait's.
  keeps_descriptor() { # DRIVER RUN MODE
    local dir="$TMP/runs/$2" runner kept=1
    mkdir -p "$dir"
    cp "$here/$1" "$tree/benchmarks/$1" || return 2
    launch "$1" "$2" "$3" 3>"$dir/lock" >"$dir/stdout" 2>&1 &
    fixture=$!
    if await_held "$2"; then
      runner=$(cat "$dir/calls.held")
      if [[ -d "/proc/$runner/fd" ]]; then
        [[ "/proc/$runner/fd/3" -ef "$dir/lock" ]] || kept=0
      else
        lsof -a -p "$runner" -d 3 -Fn | grep -qxF "n$(cd "$dir" && pwd -P)/lock" || kept=0
      fi
    else
      kept=0
    fi
    cleanup_fixture
    [[ $kept == 1 ]]
  }
  # A command that answers the relayed TERM with 125, having sent the driver its own.
  cat >"$TMP/survivor.sh" <<'SH'
set -euo pipefail
. "$1/driver-log.sh"
driver_log "$2"
rc=0
driver_relay perl -e '$SIG{TERM} = sub { exit 125 }; kill TERM => getppid; sleep 20' || rc=$?
echo "the driver has $rc"
exit "$rc"
SH
  survivor() {
    got=0
    /bin/bash "$TMP/survivor.sh" "$here" "$TMP/survivor.log" >/dev/null 2>&1 || got=$?
    [[ $got == 125 && $(cat "$TMP/survivor.log") == 'the driver has 125' ]]
  }
  check 'an interrupted cell that left a survivor still ends the driver with 125' survivor
  cells_done='gh1253_cells: CAPACITY_ONLY: fitted --ocannl_model_dram_bandwidth=1.000000e+11'
  cells_done+=' --ocannl_model_cache_capacity=4194304; 0 cell(s) failed'
  cells_failed='gh1253_cells: CAPACITY_ONLY: fitted nothing; 2 cell(s) failed'
  flip_done='gh1253_flip_cells: 0 failed fixture run(s) or summary'
  flip_failed='gh1253_flip_cells: 2 failed fixture run(s) or summary'
  for spec in "gh1253_cells.sh|$cells_done|$cells_failed" \
    "gh1253_flip_cells.sh|$flip_done|$flip_failed"; do
    IFS='|' read -r driver when_done when_failed <<<"$spec"
    check "$driver: complete on success, exit 0" \
      ends "$driver" "$here/$driver" "log-ok-$driver" ok 0 "$when_done"
    check "$driver: complete on a failure, exit 1" \
      ends "$driver" "$here/$driver" "log-fail-$driver" fail 1 "$when_failed"
    check "$driver: complete on a TERM to the driver alone, exit 143" \
      interrupted "$driver" "log-term-$driver" 143 TERM driver
    check "$driver: complete on an INT to its group, exit 130" \
      interrupted "$driver" "log-int-$driver" 130 INT group
    check "$driver: exit 0 when the caller stopped reading" unread "$driver" "log-unread-$driver"
    check "$driver: an inherited descriptor 3 reaches the cell runner" \
      keeps_descriptor "$driver" "log-inherit-$driver" hold
    teed="$TMP/teed-$driver"
    sed -e 's|^driver_log .*|exec > >(tee -a "$out/driver.log") 2>\&1|' -e '/^bench_launch=/d' \
      -e 's/driver_relay dune/dune/' "$here/$driver" >"$teed"
    if ends "$driver" "$teed" "log-teed-$driver" ok 0 "$when_done"; then
      report 1 "negative control: $driver behind an unawaited tee" 'the oracle accepted the mutant'
    else
      # Refused for the lateness alone: the driver ran to its end, and its summary came afterwards.
      late="$TMP/runs/log-teed-$driver"
      check "negative control: $driver behind an unawaited tee" \
        test "$got|$(tail -n 1 "$late/returned.log")|$(tail -n 1 "$late/out/driver.log")" = "0||$when_done"
    fi
  done
  for spec in 'gh1180_tie_ab.sh hold' 'gh834_cells.sh build' 'gh1133_cells.sh build' \
    'gh1003_fold_cells.sh build'; do
    read -r driver mode <<<"$spec"
    check "$driver: an inherited descriptor 3 reaches the cell runner" \
      keeps_descriptor "$driver" "log-inherit-$driver" "$mode"
  done
  driver=gh1180_tie_ab.sh
  check "$driver: complete on a TERM to the driver alone, exit 143" \
    interrupted "$driver" "log-term-$driver" 143 TERM driver
  check "$driver: complete on an INT to its group, exit 130" \
    interrupted "$driver" "log-int-$driver" 130 INT group
  # The sampler of a profiled cell is the driver's own job. The stand-ins get the driver to that
  # cell: a clean tree, a verified fixture, one device, a tracer and a sampler that never ends.
  profiled_cell() {
    printf '#!/bin/sh\n' | tee "$TMP/slow/git" "$TMP/slow/nsys" "$TMP/slow/nvidia-smi" \
      "$tree/_build/default/bin/device_props.exe" >/dev/null
    cat >>"$TMP/slow/nsys" <<'SH'
[ "$1" = profile ] || exit 0
while [ "$1" != -o ]; do shift; done
shift 2
exec "$@"
SH
    printf 'echo $$ >"$CALLS.sampler"\nexec sleep 60\n' >>"$TMP/slow/nvidia-smi"
    printf 'echo "static.device_count = 1"\necho "static.device[0].integrated = false"\n' \
      >>"$tree/_build/default/bin/device_props.exe"
    chmod +x "$TMP/slow/git" "$TMP/slow/nsys" "$TMP/slow/nvidia-smi" \
      "$tree/_build/default/bin/device_props.exe"
    : >"$tree/benchmarks/fixture_digest.py"
  }
  # `returned` fails when a member of the driver's process group, as the sampler is, outlives it.
  sampler_ends() { # SUBJECT RUN [SIGNAL TARGET]
    returned gh1133_cells.sh "$1" "$2" hold ${3+"$3" "$4"} && [[ $got == 143 ]]
    local ok=$?
    cleanup_fixture
    return "$ok"
  }
  profiled_cell || exit 2
  check 'gh1133_cells.sh: a TERM during a profiled cell ends its sampler too' \
    sampler_ends "$here/gh1133_cells.sh" log-sampler TERM driver
  check 'gh1133_cells.sh: ... and that cell had a sampler' test -s "$TMP/runs/log-sampler/calls.sampler"
  # The same driver, sent its TERM between the sampler's start and the line that reads its pid.
  awk '/^ *smi=\$!$/ { print "kill -TERM $$"; n++ } { print } END { exit n != 2 }' \
    "$here/gh1133_cells.sh" >"$TMP/early-term.sh" || exit 2
  check 'gh1133_cells.sh: a TERM as the sampler starts ends it too' \
    sampler_ends "$TMP/early-term.sh" log-sampler-early
  # Last: the stand-in replaces the scratch tree's runner.
  stops_at_survivor() { # DRIVER RUN
    printf 'import sys\nsys.exit(125)\n' >"$tree/benchmarks/bin_cells.py"
    returned "$1" "$here/$1" "$2" ok
    [[ $got == 125 && $(grep -c '^case=' "$TMP/runs/$2/returned.log") == 1 ]]
  }
  check "$driver: a survivor stops the run before the next case, exit 125" \
    stops_at_survivor "$driver" "log-survivor-$driver"
fi
finish
