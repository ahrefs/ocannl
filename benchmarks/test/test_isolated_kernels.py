"""gh-ocannl-2538: isolated kernel identity (written tensors + launch geometry) and written-tensor
comparison across arms, independent of launch ordinal."""

import tempfile
import unittest
from pathlib import Path

import bench_output
import orchestrate
import strict_json

HERE = Path(__file__).resolve().parent.parent
GOLDEN = HERE.parent / "test/operations/bench_result_line.expected"


_DEFAULT_TENSOR_UIDS = {}


def _default_ids(written_tensors):
    counts = {}
    out = []
    for name in written_tensors:
        base = _DEFAULT_TENSOR_UIDS.setdefault(name, 1000 + len(_DEFAULT_TENSOR_UIDS) * 10)
        occ = counts.get(name, 0)
        counts[name] = occ + 1
        out.append(base + occ)
    return out


def _kernel(segment, written_tensors, grid, block, seg_ms, timing="queued", stage="retimed",
            seg_ms_lo=None, seg_ms_hi=None, written_tensor_ids=None, scratch_tensors=(),
            ambiguous_tensors=(), admitted=None):
    if admitted is None:
        admitted = stage in ("retimed", "rescreened", "screened")
    written = list(written_tensors)
    ids = _default_ids(written) if written_tensor_ids is None else list(written_tensor_ids)
    return {
        "segment": segment,
        "written_tensors": written,
        "written_tensor_ids": ids,
        "scratch_tensors": list(scratch_tensors),
        "ambiguous_tensors": list(ambiguous_tensors),
        "launch_geometry": {"grid": list(grid), "block": list(block)},
        "seg_ms": seg_ms,
        "seg_ms_lo": seg_ms_lo,
        "seg_ms_hi": seg_ms_hi,
        "timing": timing,
        "stage": stage,
        "admitted": admitted,
    }


def _result(kernels, verdict="exact", segments=None, segment=None):
    dk = {"verdict": verdict, "kernels": kernels}
    if segments is not None:
        dk["segments"] = segments
    elif isinstance(kernels, list):
        dk["segments"] = len(kernels)
    if segment is not None:
        dk["segment"] = segment
    return {"dominant_kernel": dk}


class IsolatedKernelsTest(unittest.TestCase):
    def _golden_dominant_kernels(self):
        out = {}
        for line in GOLDEN.read_text().splitlines():
            if line.startswith("dominant_kernel "):
                name, _, obj = line[len("dominant_kernel "):].partition(": ")
                out[name] = strict_json.loads(obj)
        return out

    def test_emitted_golden_records_parse_through_isolated_kernels(self):
        emitted = self._golden_dominant_kernels()
        census = {"dominant_kernel": emitted["exact, census"]}
        rows = bench_output.isolated_kernels(census)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["segment"] for r in rows], [0, 1, 2])
        self.assertEqual(rows[0]["written_tensors"], ["conv2_b.grad", "pool1.grad", "stage_buf"])
        self.assertEqual(rows[0]["written_tensor_ids"], [100, 101, 102])
        self.assertEqual(rows[0]["scratch_tensors"], ["stage_buf"])
        self.assertEqual(rows[0]["ambiguous_tensors"], [])
        self.assertEqual(rows[0]["launch_geometry"], {"grid": [16, 1, 1], "block": [1, 1, 1]})
        self.assertEqual(rows[0]["stage"], "retimed")
        self.assertTrue(rows[0]["admitted"])
        self.assertEqual(rows[1]["written_tensors"], ["conv2_w.grad", "'b1'"])
        self.assertEqual(rows[1]["written_tensor_ids"], [103, 104])
        self.assertEqual(rows[1]["ambiguous_tensors"], ["'b1'"])
        self.assertEqual(rows[1]["stage"], "screened")
        self.assertFalse(rows[1]["admitted"])
        self.assertEqual(rows[2]["written_tensor_ids"], [105])
        self.assertEqual(rows[2]["stage"], "declined")
        self.assertFalse(rows[2]["admitted"])
        self.assertIsNone(rows[2]["seg_ms"])
        self.assertIsNone(rows[2]["timing"])

        # Refusal control: attaching a 3-entry kernels list to the 12-segment `exact` fixture
        # (`segments=12, segment=3`) is demonstrably incomplete and must be refused.
        truncated = {"dominant_kernel": dict(emitted["exact"], kernels=emitted["exact, census"]["kernels"])}
        with self.assertRaises(ValueError):
            bench_output.isolated_kernels(truncated)

        no_kernel = {"dominant_kernel": emitted["no-kernel"]}
        self.assertIsNone(bench_output.isolated_kernels(no_kernel))
        self.assertIsNone(emitted["no-kernel"]["written_tensors"])
        self.assertIsNone(emitted["no-kernel"]["written_tensor_ids"])
        self.assertIsNone(emitted["no-kernel"]["launch_geometry"])
        self.assertIsNone(emitted["no-kernel"]["kernels"])

    def test_absent_or_legacy_fields_return_none(self):
        self.assertIsNone(bench_output.isolated_kernels({"dominant_kernel": None}))
        self.assertIsNone(bench_output.isolated_kernels({}))
        self.assertIsNone(bench_output.isolated_kernels({"dominant_kernel": {"verdict": "exact"}}))
        self.assertIsNone(bench_output.isolated_kernels({"dominant_kernel": {"verdict": "no-kernel", "kernels": None}}))
        self.assertEqual(bench_output.isolated_kernels({"dominant_kernel": {"verdict": "no-kernel", "segments": 0, "kernels": []}}), [])

    def test_malformed_or_incomplete_isolated_kernel_entries_are_refused(self):
        valid = _kernel(0, ["w.grad"], [16, 1, 1], [32, 1, 1], 1.25)
        valid1 = _kernel(1, ["b.grad"], [16, 1, 1], [32, 1, 1], 0.5)
        bad_cases = [
            ("non-dict entry", _result(["not-a-dict"])),
            ("negative segment", _result([dict(valid, segment=-1)])),
            ("bool segment", _result([dict(valid, segment=True)])),
            ("duplicate segment", _result([valid, dict(valid)])),
            ("non-positional gap", _result([valid, dict(valid1, segment=2)])),
            ("swapped ordinals", _result([valid1, valid])),
            ("segments count mismatch", _result([valid], segments=2)),
            ("selected segment out of range", _result([valid], segments=1, segment=1)),
            ("string written_tensors", _result([dict(valid, written_tensors="w.grad")])),
            ("empty tensor name", _result([dict(valid, written_tensors=[""])])),
            ("missing written_tensor_ids",
             _result([{k: v for k, v in valid.items() if k != "written_tensor_ids"}])),
            ("written_tensor_ids length mismatch", _result([dict(valid, written_tensor_ids=[1, 2])])),
            ("duplicate written_tensor_ids",
             _result([_kernel(0, ["a", "b"], [1, 1, 1], [1, 1, 1], 1.0, written_tensor_ids=[7, 7])])),
            ("bool written_tensor_id", _result([dict(valid, written_tensor_ids=[True])])),
            ("scratch not subset of written", _result([dict(valid, scratch_tensors=["other"])])),
            ("ambiguous not subset of written", _result([dict(valid, ambiguous_tensors=["other"])])),
            ("non-list scratch_tensors", _result([dict(valid, scratch_tensors=None)])),
            ("zero grid dim", _result([dict(valid, launch_geometry={"grid": [0, 1, 1], "block": [1, 1, 1]})])),
            ("2d block", _result([dict(valid, launch_geometry={"grid": [1, 1, 1], "block": [32, 1]})])),
            ("unknown stage", _result([dict(valid, stage="mystery")])),
            ("missing admitted", _result([{k: v for k, v in valid.items() if k != "admitted"}])),
            ("non-bool admitted", _result([dict(valid, admitted=1)])),
            ("retimed not admitted", _result([dict(valid, stage="retimed", admitted=False)])),
            ("timed stage with null ms", _result([dict(valid, seg_ms=None)])),
            ("timed stage with missing timing", _result([dict(valid, timing=None)])),
            ("timed stage with sentinel timing", _result([dict(valid, timing=bench_output.TIMING_NOT_RECORDED)])),
            ("declined stage with non-null ms",
             _result([dict(valid, stage="declined", seg_ms=1.0, timing=None, admitted=False)])),
            ("declined stage admitted",
             _result([dict(valid, stage="declined", seg_ms=None, timing=None, admitted=True)])),
            ("untimed stage with non-null timing",
             _result([dict(valid, stage="untimed", seg_ms=None, timing="queued", admitted=False)])),
        ]
        for label, record in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    bench_output.isolated_kernels(record)

    def test_companion_moving_between_launches_joins_by_written_tensor_not_ordinal(self):
        # PR #2415 (gh-ocannl-2507) LeNet scenario: pool1.grad moves from the conv2_b.grad launch
        # to the conv2_w.grad launch, conv2_b.grad collapses from 16 lanes to 1 thread (4.074 ->
        # 13.979 ms), and the two launches also swap ordinals across arms.
        base = _result([
            _kernel(0, ["conv2_b.grad", "pool1.grad"], [16, 1, 1], [1, 1, 1], 4.074),
            _kernel(1, ["conv2_w.grad"], [16, 6, 1], [25, 1, 1], 0.336),
        ])
        head = _result([
            _kernel(0, ["conv2_w.grad", "pool1.grad"], [16, 6, 1], [25, 1, 1], 0.310),
            _kernel(1, ["conv2_b.grad"], [1, 1, 1], [1, 1, 1], 13.979),
        ])

        # Sanity: ordinal matching would pair base seg 1 (conv2_w.grad, 0.336 ms) with head seg 1
        # (conv2_b.grad, 13.979 ms) and blame the slowdown on conv2_w.grad.
        self.assertEqual(base["dominant_kernel"]["kernels"][1]["written_tensors"], ["conv2_w.grad"])
        self.assertEqual(head["dominant_kernel"]["kernels"][1]["written_tensors"], ["conv2_b.grad"])

        diff = bench_output.compare_isolated_kernels(base, head)
        self.assertEqual(diff["unattributed_base"], [])
        self.assertEqual(diff["unattributed_head"], [])
        by = {row["tensor"]: row for row in diff["by_tensor"]}
        self.assertEqual(set(by), {"conv2_b.grad", "conv2_w.grad", "pool1.grad"})

        bias = by["conv2_b.grad"]
        self.assertEqual(bias["base_segments"], [0])
        self.assertEqual(bias["head_segments"], [1])
        self.assertEqual(bias["status"], "companions_changed")
        self.assertEqual(bias["companions_removed"], ["pool1.grad"])
        self.assertEqual(bias["companions_added"], [])
        self.assertTrue(bias["geometry_changed"])
        self.assertTrue(bias["comparable"])
        self.assertAlmostEqual(bias["base_ms"], 4.074)
        self.assertAlmostEqual(bias["head_ms"], 13.979)
        self.assertAlmostEqual(bias["delta_ms"], 13.979 - 4.074)

        weight = by["conv2_w.grad"]
        self.assertEqual(weight["base_segments"], [1])
        self.assertEqual(weight["head_segments"], [0])
        self.assertEqual(weight["status"], "companions_changed")
        self.assertEqual(weight["companions_removed"], [])
        self.assertEqual(weight["companions_added"], ["pool1.grad"])
        self.assertFalse(weight["geometry_changed"])
        self.assertTrue(weight["comparable"])
        self.assertAlmostEqual(weight["delta_ms"], 0.310 - 0.336)

        pool = by["pool1.grad"]
        self.assertEqual(pool["base_segments"], [0])
        self.assertEqual(pool["head_segments"], [0])
        self.assertEqual(pool["status"], "companions_changed")
        self.assertEqual(pool["companions_removed"], ["conv2_b.grad"])
        self.assertEqual(pool["companions_added"], ["conv2_w.grad"])
        self.assertTrue(pool["geometry_changed"])

    def test_minted_staging_tiles_do_not_break_tensor_join(self):
        base = _result([
            _kernel(0, ["w1.grad", "tile__n5_tile_q"], [8, 8, 1], [32, 1, 1], 1.0),
        ])
        head = _result([
            _kernel(0, ["w1.grad", "tile__n19_tile_q"], [8, 8, 1], [32, 1, 1], 0.8),
        ])
        by = {r["tensor"]: r for r in bench_output.compare_isolated_kernels(base, head)["by_tensor"]}
        self.assertEqual(list(by), ["w1.grad"])
        self.assertEqual(by["w1.grad"]["status"], "matched")
        self.assertFalse(by["w1.grad"]["geometry_changed"])
        self.assertAlmostEqual(by["w1.grad"]["delta_ms"], -0.2)

    def test_multi_launch_tensor_sums_launches_and_flags_split_change(self):
        base = _result([
            _kernel(0, ["w.grad"], [4, 1, 1], [32, 1, 1], 0.1),
            _kernel(1, ["w.grad"], [16, 1, 1], [32, 1, 1], 1.5),
        ])
        head = _result([
            _kernel(0, ["w.grad"], [16, 1, 1], [32, 1, 1], 1.2),
        ])
        by = {r["tensor"]: r for r in bench_output.compare_isolated_kernels(base, head)["by_tensor"]}
        w = by["w.grad"]
        self.assertEqual(w["status"], "companions_changed")
        self.assertEqual(w["base_segments"], [0, 1])
        self.assertEqual(w["head_segments"], [0])
        self.assertTrue(w["geometry_changed"])
        self.assertTrue(w["comparable"])
        self.assertAlmostEqual(w["base_ms"], 1.6)
        self.assertAlmostEqual(w["head_ms"], 1.2)
        self.assertAlmostEqual(w["delta_ms"], -0.4)

    def test_timing_mode_mismatch_and_untimed_kernels_are_not_subtracted(self):
        base = _result([
            _kernel(0, ["a.grad"], [4, 1, 1], [32, 1, 1], 1.0, timing="isolated", stage="screened"),
            _kernel(1, ["b.grad"], [4, 1, 1], [32, 1, 1], None, timing=None, stage="declined"),
            _kernel(2, ["only_a"], [1, 1, 1], [1, 1, 1], 0.2, timing="queued", stage="retimed"),
            _kernel(3, [], [1, 1, 1], [1, 1, 1], 0.05, timing="queued", stage="retimed"),
        ])
        head = _result([
            _kernel(0, ["a.grad"], [4, 1, 1], [32, 1, 1], 2.0, timing="queued", stage="retimed"),
            _kernel(1, ["b.grad"], [4, 1, 1], [32, 1, 1], 0.5, timing="queued", stage="retimed"),
            _kernel(2, ["only_b"], [1, 1, 1], [1, 1, 1], 0.3, timing="queued", stage="retimed"),
        ])
        diff = bench_output.compare_isolated_kernels(base, head)
        self.assertEqual(len(diff["unattributed_base"]), 1)
        self.assertEqual(diff["unattributed_head"], [])
        by = {r["tensor"]: r for r in diff["by_tensor"]}

        self.assertFalse(by["a.grad"]["comparable"])
        self.assertIsNone(by["a.grad"]["delta_ms"])
        self.assertIn("isolated", by["a.grad"]["incomparable_reason"])
        self.assertIn("queued", by["a.grad"]["incomparable_reason"])

        self.assertFalse(by["b.grad"]["comparable"])
        self.assertIsNone(by["b.grad"]["delta_ms"])
        self.assertIn("declined or untimed", by["b.grad"]["incomparable_reason"])

        self.assertEqual(by["only_a"]["status"], "only_base")
        self.assertFalse(by["only_a"]["comparable"])
        self.assertEqual(by["only_b"]["status"], "only_head")
        self.assertFalse(by["only_b"]["comparable"])

    def test_compare_refuses_missing_or_incomplete_isolated_kernel_lists(self):
        ok = _result([_kernel(0, ["w.grad"], [1, 1, 1], [1, 1, 1], 1.0)])
        with self.assertRaises(ValueError):
            bench_output.compare_isolated_kernels({"dominant_kernel": None}, ok)
        with self.assertRaises(ValueError):
            bench_output.compare_isolated_kernels(ok, {"dominant_kernel": {"verdict": "exact"}})
        with self.assertRaises(ValueError):
            bench_output.compare_isolated_kernels(
                {"dominant_kernel": {"verdict": "no-kernel", "kernels": None}}, ok)
        empty = {"dominant_kernel": {"verdict": "no-kernel", "kernels": []}}
        diff = bench_output.compare_isolated_kernels(empty, empty)
        self.assertEqual(diff["by_tensor"], [])

    def test_refused_screening_reading_is_excluded_from_delta(self):
        base = _result([
            _kernel(0, ["w.grad"], [16, 1, 1], [32, 1, 1], 2.5,
                    timing="queued", stage="rescreened", admitted=False),
        ])
        head = _result([
            _kernel(0, ["w.grad"], [16, 1, 1], [32, 1, 1], 1.0,
                    timing="queued", stage="retimed", admitted=True),
        ])
        by = {r["tensor"]: r for r in bench_output.compare_isolated_kernels(base, head)["by_tensor"]}
        w = by["w.grad"]
        self.assertEqual(w["status"], "matched")
        self.assertFalse(w["comparable"])
        self.assertIsNone(w["base_ms"])
        self.assertAlmostEqual(w["head_ms"], 1.0)
        self.assertIsNone(w["delta_ms"])
        self.assertIn("not admitted", w["incomparable_reason"])

    def test_ambiguous_tensor_label_refuses_aggregation_without_tainting_companions(self):
        # Both cross-kernel and same-kernel duplicate labels keep every writer's distinct uid
        # in the census and refuse aggregation without tainting unambiguous companions.
        base = _result([
            _kernel(0, ["mean", "mean", "w.grad"], [8, 1, 1], [32, 1, 1], 1.0,
                    written_tensor_ids=[10, 11, 20], ambiguous_tensors=["mean"]),
            _kernel(1, ["mean"], [4, 1, 1], [32, 1, 1], 0.4,
                    written_tensor_ids=[12], ambiguous_tensors=["mean"]),
        ])
        head = _result([
            _kernel(0, ["mean", "w.grad"], [8, 1, 1], [32, 1, 1], 0.8,
                    written_tensor_ids=[10, 20]),
        ])
        parsed = bench_output.isolated_kernels(base)
        self.assertEqual(parsed[0]["written_tensors"], ["mean", "mean", "w.grad"])
        self.assertEqual(parsed[0]["written_tensor_ids"], [10, 11, 20])
        by = {r["tensor"]: r for r in bench_output.compare_isolated_kernels(base, head)["by_tensor"]}
        self.assertEqual(by["mean"]["status"], "ambiguous")
        self.assertFalse(by["mean"]["comparable"])
        self.assertIsNone(by["mean"]["base_ms"])
        self.assertIsNone(by["mean"]["head_ms"])
        self.assertIsNone(by["mean"]["delta_ms"])
        self.assertIsNone(by["mean"]["geometry_changed"])
        self.assertIn("ambiguous", by["mean"]["incomparable_reason"])

        # Companion `w.grad` is not tainted by `mean`'s ambiguity (and detects the second `mean`
        # writer leaving via multiplicity-preserving writer signatures).
        self.assertEqual(by["w.grad"]["status"], "companions_changed")
        self.assertTrue(by["w.grad"]["comparable"])
        self.assertAlmostEqual(by["w.grad"]["delta_ms"], -0.2)

        # Defense in depth: distinct written_tensor_ids for one label still mark ambiguous even if
        # ambiguous_tensors was omitted.
        unflagged = _result([
            _kernel(0, ["dup", "dup"], [4, 1, 1], [1, 1, 1], 0.5, written_tensor_ids=[1, 2]),
        ])
        single = _result([
            _kernel(0, ["dup"], [4, 1, 1], [1, 1, 1], 0.5, written_tensor_ids=[1]),
        ])
        by_dup = {
            r["tensor"]: r
            for r in bench_output.compare_isolated_kernels(unflagged, single)["by_tensor"]
        }
        self.assertEqual(by_dup["dup"]["status"], "ambiguous")
        self.assertFalse(by_dup["dup"]["comparable"])

    def test_allocation_id_shift_and_scratch_only_kernels_stay_unattributed(self):
        # An allocation shift between arms can reuse the same anonymous default-namespace number
        # (`n42`) for an unrelated kernel; scratch-only kernels likewise have no trusted cross-arm
        # key. Both stay in the census with their launch geometry, but remain unattributed instead
        # of falsely reporting `matched` / `comparable=True`.
        base = _result([
            _kernel(0, ["n42"], [8, 1, 1], [32, 1, 1], 1.2),
            _kernel(1, ["local_stage"], [4, 1, 1], [32, 1, 1], 0.3,
                    scratch_tensors=["local_stage"]),
            _kernel(2, ["w1.grad", "n43.grad"], [16, 1, 1], [32, 1, 1], 2.0),
        ])
        head = _result([
            _kernel(0, ["n42"], [16, 1, 1], [64, 1, 1], 0.4),
            _kernel(1, ["local_stage"], [4, 1, 1], [32, 1, 1], 0.9,
                    scratch_tensors=["local_stage"]),
            _kernel(2, ["w1.grad", "n99.grad"], [16, 1, 1], [32, 1, 1], 1.5),
        ])
        self.assertEqual(len(bench_output.isolated_kernels(base)), 3)
        self.assertEqual(bench_output.isolated_kernels(base)[0]["launch_geometry"],
                         {"grid": [8, 1, 1], "block": [32, 1, 1]})
        diff = bench_output.compare_isolated_kernels(base, head)
        self.assertEqual([r["segment"] for r in diff["unattributed_base"]], [0, 1])
        self.assertEqual([r["segment"] for r in diff["unattributed_head"]], [0, 1])
        by = {r["tensor"]: r for r in diff["by_tensor"]}
        self.assertEqual(list(by), ["w1.grad"])
        self.assertEqual(by["w1.grad"]["status"], "matched")
        self.assertTrue(by["w1.grad"]["comparable"])
        self.assertAlmostEqual(by["w1.grad"]["delta_ms"], -0.5)

    def test_swapped_multi_writer_order_does_not_flag_companion_or_geometry_change(self):
        base = _result([
            _kernel(0, ["w.grad"], [4, 1, 1], [32, 1, 1], 0.2),
            _kernel(1, ["w.grad", "c.grad"], [16, 1, 1], [32, 1, 1], 1.0),
        ])
        head = _result([
            _kernel(0, ["w.grad", "c.grad"], [16, 1, 1], [32, 1, 1], 0.9),
            _kernel(1, ["w.grad"], [4, 1, 1], [32, 1, 1], 0.25),
        ])
        by = {r["tensor"]: r for r in bench_output.compare_isolated_kernels(base, head)["by_tensor"]}
        w = by["w.grad"]
        self.assertEqual(w["status"], "matched")
        self.assertFalse(w["geometry_changed"])
        self.assertEqual(w["base_segments"], [0, 1])
        self.assertEqual(w["head_segments"], [0, 1])
        self.assertTrue(w["comparable"])
        self.assertAlmostEqual(w["delta_ms"], 1.15 - 1.2)

        # Swapping geometries across distinct companion-sets still flags geometry_changed.
        swapped_geo = _result([
            _kernel(0, ["w.grad", "c.grad"], [4, 1, 1], [32, 1, 1], 0.9),
            _kernel(1, ["w.grad"], [16, 1, 1], [32, 1, 1], 0.25),
        ])
        by_geo = {
            r["tensor"]: r
            for r in bench_output.compare_isolated_kernels(base, swapped_geo)["by_tensor"]
        }
        self.assertTrue(by_geo["w.grad"]["geometry_changed"])

    def test_explicit_scratch_excluded_while_legitimate_double_underscore_label_kept(self):
        base = _result([
            _kernel(0, ["layer__n2out", "local_stage"], [8, 1, 1], [32, 1, 1], 1.0,
                    scratch_tensors=["local_stage"]),
        ])
        head = _result([
            _kernel(0, ["layer__n2out", "other_stage"], [8, 1, 1], [32, 1, 1], 0.75,
                    scratch_tensors=["other_stage"]),
        ])
        by = {r["tensor"]: r for r in bench_output.compare_isolated_kernels(base, head)["by_tensor"]}
        self.assertEqual(list(by), ["layer__n2out"])
        self.assertEqual(by["layer__n2out"]["status"], "matched")
        self.assertFalse(by["layer__n2out"]["geometry_changed"])
        self.assertAlmostEqual(by["layer__n2out"]["delta_ms"], -0.25)

    def test_results_jsonl_preserves_isolated_kernels_for_comparison(self):
        emitted = self._golden_dominant_kernels()["exact, census"]
        base_dk = dict(emitted, segment=0, segments=2, kernels=[
            _kernel(0, ["conv2_b.grad", "pool1.grad"], [16, 1, 1], [1, 1, 1], 4.0),
            _kernel(1, ["conv2_w.grad"], [16, 6, 1], [25, 1, 1], 0.3),
        ])
        head_dk = dict(emitted, segment=1, segments=2, kernels=[
            _kernel(0, ["conv2_w.grad", "pool1.grad"], [16, 6, 1], [25, 1, 1], 0.25),
            _kernel(1, ["conv2_b.grad"], [1, 1, 1], [1, 1, 1], 14.0),
        ])
        row_base = {
            "workload": "lenet", "framework": "ocannl", "backend": "metal", "variant": "default",
            "precision": "f32", "losses": [2.3, 2.2, 2.1], "compile_s": 1.0,
            "step_ms": {"p10": 5.0, "p50": 5.0, "p90": 5.0}, "queued_step_ms": 5.0,
            "dominant_kernel": base_dk,
        }
        row_head = dict(row_base, variant="materialized", dominant_kernel=head_dk)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rows = [row_base, row_head]
            orchestrate.parity_check(rows)
            orchestrate.report(rows, out)
            saved = [strict_json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
        diff = bench_output.compare_isolated_kernels(saved[0], saved[1])
        by = {r["tensor"]: r for r in diff["by_tensor"]}
        self.assertAlmostEqual(by["conv2_b.grad"]["delta_ms"], 10.0)
        self.assertEqual(by["conv2_b.grad"]["base_segments"], [0])
        self.assertEqual(by["conv2_b.grad"]["head_segments"], [1])


if __name__ == "__main__":
    unittest.main()
