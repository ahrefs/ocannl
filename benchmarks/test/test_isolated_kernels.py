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


def _kernel(segment, written_tensors, grid, block, seg_ms, timing="queued", stage="retimed",
            seg_ms_lo=None, seg_ms_hi=None):
    return {
        "segment": segment,
        "written_tensors": list(written_tensors),
        "launch_geometry": {"grid": list(grid), "block": list(block)},
        "seg_ms": seg_ms,
        "seg_ms_lo": seg_ms_lo,
        "seg_ms_hi": seg_ms_hi,
        "timing": timing,
        "stage": stage,
    }


def _result(kernels, verdict="exact"):
    return {"dominant_kernel": {"verdict": verdict, "kernels": kernels}}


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
        exact = {"dominant_kernel": emitted["exact"]}
        rows = bench_output.isolated_kernels(exact)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["segment"] for r in rows], [0, 1, 2])
        self.assertEqual(rows[0]["written_tensors"], ["conv2_b.grad", "pool1.grad"])
        self.assertEqual(rows[0]["launch_geometry"], {"grid": [16, 1, 1], "block": [1, 1, 1]})
        self.assertEqual(rows[0]["stage"], "retimed")
        self.assertEqual(rows[1]["written_tensors"], ["conv2_w.grad", "'b1'"])
        self.assertEqual(rows[1]["stage"], "screened")
        self.assertEqual(rows[2]["stage"], "declined")
        self.assertIsNone(rows[2]["seg_ms"])
        self.assertIsNone(rows[2]["timing"])

        no_kernel = {"dominant_kernel": emitted["no-kernel"]}
        self.assertEqual(bench_output.isolated_kernels(no_kernel), [])
        self.assertIsNone(emitted["no-kernel"]["written_tensors"])
        self.assertIsNone(emitted["no-kernel"]["launch_geometry"])

    def test_absent_or_legacy_fields_return_none(self):
        self.assertIsNone(bench_output.isolated_kernels({"dominant_kernel": None}))
        self.assertIsNone(bench_output.isolated_kernels({}))
        self.assertIsNone(bench_output.isolated_kernels({"dominant_kernel": {"verdict": "exact"}}))

    def test_malformed_isolated_kernel_entries_are_refused(self):
        valid = _kernel(0, ["w.grad"], [16, 1, 1], [32, 1, 1], 1.25)
        bad_cases = [
            ("non-dict entry", ["not-a-dict"]),
            ("negative segment", [dict(valid, segment=-1)]),
            ("bool segment", [dict(valid, segment=True)]),
            ("duplicate segment", [valid, dict(valid)]),
            ("string written_tensors", [dict(valid, written_tensors="w.grad")]),
            ("empty tensor name", [dict(valid, written_tensors=[""])]),
            ("zero grid dim", [dict(valid, launch_geometry={"grid": [0, 1, 1], "block": [1, 1, 1]})]),
            ("2d block", [dict(valid, launch_geometry={"grid": [1, 1, 1], "block": [32, 1]})]),
            ("unknown stage", [dict(valid, stage="mystery")]),
            ("timed stage with null ms", [dict(valid, seg_ms=None)]),
            ("timed stage with missing timing", [dict(valid, timing=None)]),
            ("timed stage with sentinel timing", [dict(valid, timing=bench_output.TIMING_NOT_RECORDED)]),
            ("declined stage with non-null ms",
             [dict(valid, stage="declined", seg_ms=1.0, timing=None)]),
            ("untimed stage with non-null timing",
             [dict(valid, stage="untimed", seg_ms=None, timing="queued")]),
        ]
        for label, kernels in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    bench_output.isolated_kernels(_result(kernels))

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

    def test_compare_refuses_missing_isolated_kernel_lists(self):
        ok = _result([_kernel(0, ["w.grad"], [1, 1, 1], [1, 1, 1], 1.0)])
        with self.assertRaises(ValueError):
            bench_output.compare_isolated_kernels({"dominant_kernel": None}, ok)
        with self.assertRaises(ValueError):
            bench_output.compare_isolated_kernels(ok, {"dominant_kernel": {"verdict": "exact"}})

    def test_results_jsonl_preserves_isolated_kernels_for_comparison(self):
        emitted = self._golden_dominant_kernels()["exact"]
        base_dk = dict(emitted, kernels=[
            _kernel(0, ["conv2_b.grad", "pool1.grad"], [16, 1, 1], [1, 1, 1], 4.0),
            _kernel(1, ["conv2_w.grad"], [16, 6, 1], [25, 1, 1], 0.3),
        ])
        head_dk = dict(emitted, kernels=[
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
