"""Compile trace compatibility for captures before and after the link-floor field."""

import unittest

from bench_output import compile_traces


class CompileTracesTest(unittest.TestCase):
    def test_legacy_and_current_records_with_and_without_device_time(self):
        for floor_text, floor in (("", None), ("floor 0.007486, ", 0.007486)):
            for device_text, device in (("0.125", 0.125), ("none", None)):
                with self.subTest(floor=floor, device=device):
                    line = (
                        'timing-trace: compile 1 at 0.5s: candidate "whole preset" compiled, '
                        f"0.500 s (lower 0.020, {floor_text}transform 0.030, codegen 0.040, "
                        f"device {device_text}, link 0.050), 2 of 3 kernels compiled | "
                        "totals: 1 compiles, 0.50 s, device 0.13 s, 2 of 3 kernels compiled"
                    )
                    self.assertEqual(compile_traces(line), [{
                        "stage": "candidate",
                        "label": "whole preset",
                        "verdict": "compiled",
                        "wall": 0.5,
                        "lower": 0.02,
                        "floor": floor,
                        "transform": 0.03,
                        "codegen": 0.04,
                        "device": device,
                        "link": 0.05,
                        "kernels_compiled": 2,
                        "kernels": 3,
                    }])
