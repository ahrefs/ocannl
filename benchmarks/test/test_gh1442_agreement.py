"""Ordered candidate comparison, independent of calibration rows and picks."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "gh1442_agreement.py"


def row(label, rank="1.000000", admitted="true"):
    return f'rank-site: explain site=outproj label="{label}" rank_ms={rank} admitted={admitted}\n'


class ListingComparisonTest(unittest.TestCase):
    def compare(self, before, after, *options, status=0):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "before", Path(directory) / "after"
            a.write_text(before)
            if after is not None:
                b.write_text(after)
            result = subprocess.run(
                [sys.executable, SCRIPT, "--compare", a, b, *options],
                text=True, capture_output=True)
        self.assertEqual(result.returncode, status, result)
        return result.stderr if status == 2 else result.stdout

    def test_equal_ignores_seed_and_preserves_all_rows(self):
        rows = row("a") + row("a") + row("b c", "n/a", "false")
        seed = 'rank-site: seed site=outproj seeded_label="other"\n'
        self.assertEqual(self.compare(rows, seed + rows, "--winner", "b c"),
                         "equal (3 candidates)\n")

    def test_swap_reports_only_first_difference(self):
        out = self.compare(row("a") + row("b") + row("c"),
                           row("a") + row("c") + row("b"), status=1)
        self.assertEqual(out, "different at position 2: before label='b' admitted=true "
                         "rank_ms=1.000000, after label='c' admitted=true rank_ms=1.000000\n")

    def test_repeated_label(self):
        out = self.compare(row("a") * 2, row("a"), status=1)
        self.assertIn("position 2", out)
        self.assertIn("after ended", out)

    def test_unscored_against_scored(self):
        out = self.compare(row("a") + row("b", "n/a"), row("a") + row("b"), status=1)
        self.assertIn("position 2", out)
        self.assertIn("rank_ms=n/a", out)
        self.assertIn("rank_ms=1.000000", out)

    def test_admission_and_optional_score(self):
        self.compare(row("a"), row("a", admitted="false"), status=1)
        self.compare(row("a"), row("a", "2.000000"))
        self.compare(row("a"), row("a", "2.000000"), "--scores", status=1)

    def test_missing_winners_even_when_rows_agree(self):
        out = self.compare(row("a"), row("a"), "--winner", "b", "--winner", "a",
                           "--winner", "c", status=1)
        self.assertEqual(out.splitlines()[1:], ["missing winner in second listing: 'b'",
                                              "missing winner in second listing: 'c'"])

    def test_bad_input(self):
        for after, reason in (
            ("", "no explain rows"),
            ('rank-site: pick label="a"\n', "no explain rows"),
            (None, "[Errno 2]"),
            ('rank-site: explain label="a"\n', "explain row 1 needs"),
        ):
            with self.subTest(after=after):
                diagnostic = self.compare(row("a"), after, status=2).splitlines()[-1]
                self.assertIn("after", diagnostic)
                self.assertIn(reason, diagnostic)
