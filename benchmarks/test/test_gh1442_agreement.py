"""Ordered candidate comparison and seed-identity checks for agreement and geometry fits."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


BENCH_DIR = Path(__file__).resolve().parents[1]
SCRIPT = BENCH_DIR / "gh1442_agreement.py"
GEO_SCRIPT = BENCH_DIR / "gh1821_geometry_fit.py"
TXN_SCRIPT = BENCH_DIR / "gh1600_txn_fit.py"

SCALAR_SEED = "F_seeded[2 segs, 1 seeded, 0 sunk, 0 split, plan 8396df18]"
MATRIX_SEED = "F_seeded[2 segs, 1 seeded, 0 sunk, 0 split, plan d0a7c480]"
PRESET_PLAN = "F_preset[bs=cfg cfg-thresh]"
PRESET_DIGEST = "33333333/cccccccc"
PRESET_ROW = "W_preset[bs=256]"


def row(label, rank="1.000000", admitted="true"):
    return f'rank-site: explain site=outproj label="{label}" rank_ms={rank} admitted={admitted}\n'


def explain_with_kernels(label, rank, *, admitted="true", mma_work="n/a", gathers="n/a"):
    return (
        f'rank-site: explain site=wgrad label="{label}" rank_ms={rank} admitted={admitted}'
        f' mma_work={mma_work} gathers={gathers}\n'
        f'rank-site: kernels site=wgrad label="{label}"'
        f' kernels=c={rank},m=0.0,txn=0,txn64=0,txn128=0,unc=0,wg=0,thr=32\n'
    )


def tsv_row(label, ms, digest="11111111/aaaaaaaa"):
    return (
        f"cuda\t{digest}\trs_stub\t{label}\t{ms}\t\t1\t4\t8\tfalse\tfalse\tfalse"
        "\tadmitted\tmeasured_batch\n"
    )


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


class SeedIdentityTest(unittest.TestCase):
    def run_cmd(self, script, *args, status=0):
        result = subprocess.run(
            [sys.executable, script, *args], text=True, capture_output=True)
        self.assertEqual(result.returncode, status, result)
        return result

    def write_stock_fixture(self, directory, *, preset=False, with_census=True):
        cell = "rank_wgrad_1x32x32x32"
        tsv = Path(directory) / f"{cell}.tsv"
        census = Path(directory) / f"{cell}_time.err"
        if preset:
            tsv.write_text(
                tsv_row(PRESET_ROW, "0.50", digest=PRESET_DIGEST)
                + tsv_row("W_sketch[a]", "1.00", digest="22222222/bbbbbbbb")
                + tsv_row("W_sketch[b]", "2.00", digest="44444444/dddddddd")
            )
            if with_census:
                census.write_text(
                    f"autotune-seeding: plan {PRESET_PLAN}\n"
                    f"autotune-seeding: preset-digest {PRESET_DIGEST}\n"
                )
        else:
            tsv.write_text(
                tsv_row("baseline", "0.50", digest="22222222/bbbbbbbb")
                + tsv_row(SCALAR_SEED, "0.75", digest="66666666/ffffffff")
                + tsv_row("W_sketch[a]", "1.25", digest="11111111/aaaaaaaa")
                + tsv_row("W_sketch[b]", "2.50", digest="44444444/dddddddd")
            )
            if with_census:
                census.write_text(f"autotune-seeding: plan {SCALAR_SEED}\n")
        return cell, tsv, census if with_census else None

    def make_listing(self, seed_labels, *, preset=False, mma=False, invert_seeded=False):
        lines = []
        for label in seed_labels:
            if label is None:
                lines.append("rank-site: seed site=wgrad\n")
            else:
                lines.append(f'rank-site: seed site=wgrad seeded_label="{label}"\n')
        if not preset:
            lines.append(explain_with_kernels("default", "0.500000"))
        seeded_rank = "3.000000" if invert_seeded else ("0.500000" if preset else "0.750000")
        if mma:
            lines.append(explain_with_kernels(
                "seeded", seeded_rank, mma_work="7.500000e+09", gathers="0.000000e+00"))
            lines.append(explain_with_kernels(
                "W_sketch[a]", "1.250000", mma_work="2.500000e+09", gathers="0.000000e+00"))
            lines.append(explain_with_kernels("W_sketch[b]", "2.500000"))
        else:
            lines.append(explain_with_kernels("seeded", seeded_rank))
            lines.append(explain_with_kernels("W_sketch[a]", "1.250000"))
            lines.append(explain_with_kernels("W_sketch[b]", "2.500000"))
        return "".join(lines)

    def test_gh1442_matching_mismatching_preset_absent_and_multi_arm(self):
        with tempfile.TemporaryDirectory() as d:
            _, tsv, census = self.write_stock_fixture(d, preset=False, with_census=True)
            matched = Path(d) / "matched.out"
            mismatched = Path(d) / "mismatched.out"
            absent = Path(d) / "absent.out"
            none_seed = Path(d) / "none_seed.out"
            matched.write_text(self.make_listing([SCALAR_SEED]))
            mismatched.write_text(self.make_listing([MATRIX_SEED]))
            absent.write_text(self.make_listing([]))
            none_seed.write_text(self.make_listing(["none"]))

            # Multi-arm: matching shipped + mismatching notxn + absent legacy + none-seed arm.
            res = self.run_cmd(
                SCRIPT, tsv,
                f"shipped={matched}", f"notxn={mismatched}", f"legacy={absent}", f"noseed={none_seed}",
                "--census", census, status=0)
            self.assertEqual(res.stderr, "")
            out = res.stdout
            self.assertIn("shipped: joined=4 decided_pairs=6 ordered_right=6 (100.0%)", out)
            self.assertIn("  shipped: 'seeded' measured_ms=0.750000", out)
            self.assertNotIn("shipped: seeded_plan_", out)

            self.assertIn(
                f"notxn: seeded_plan_mismatch listed={MATRIX_SEED!r} timed={SCALAR_SEED!r}"
                " (seeded row omitted; figures cover remaining rows)", out)
            self.assertIn("notxn: joined=3 decided_pairs=3 ordered_right=3 (100.0%)", out)
            self.assertNotIn("  notxn: 'seeded' ", out)
            self.assertIn("notxn against shipped: common_decided=3 regressions=0 improvements=0", out)

            self.assertIn(
                f"legacy: seeded_plan_unverified timed={SCALAR_SEED!r}"
                " (no `rank-site: seed` record; seeded row omitted; figures cover remaining rows)",
                out)
            self.assertIn("legacy: joined=3 decided_pairs=3 ordered_right=3 (100.0%)", out)
            self.assertNotIn("  legacy: 'seeded' ", out)

            self.assertIn(
                f"noseed: seeded_plan_mismatch listed='none' timed={SCALAR_SEED!r}"
                " (seeded row omitted; figures cover remaining rows)", out)
            self.assertIn("noseed: joined=3 ", out)

            # Without census (unique F_seeded row in TSV): matching joins, mismatch & absent omit.
            res_nc = self.run_cmd(
                SCRIPT, tsv, f"shipped={matched}", f"notxn={mismatched}", f"legacy={absent}",
                status=0)
            self.assertIn("shipped: joined=4 ", res_nc.stdout)
            self.assertIn(f"notxn: seeded_plan_mismatch listed={MATRIX_SEED!r} timed={SCALAR_SEED!r}",
                          res_nc.stdout)
            self.assertIn("notxn: joined=3 ", res_nc.stdout)
            self.assertIn(f"legacy: seeded_plan_unverified timed={SCALAR_SEED!r}", res_nc.stdout)
            self.assertIn("legacy: joined=3 ", res_nc.stdout)

    def test_gh1442_preset_and_preset_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            _, tsv, census = self.write_stock_fixture(d, preset=True, with_census=True)
            preset_ok = Path(d) / "preset_ok.out"
            preset_bad = Path(d) / "preset_bad.out"
            preset_absent = Path(d) / "preset_absent.out"
            default_only_old = Path(d) / "default_only_old.out"
            preset_ok.write_text(self.make_listing(["none"], preset=True))
            preset_bad.write_text(self.make_listing([MATRIX_SEED], preset=True))
            preset_absent.write_text(self.make_listing([], preset=True))
            default_only_old.write_text(
                explain_with_kernels("default", "0.500000")
                + explain_with_kernels("W_sketch[a]", "1.250000")
            )

            res = self.run_cmd(
                SCRIPT, tsv,
                f"ok={preset_ok}", f"bad={preset_bad}", f"old={preset_absent}",
                f"defonly={default_only_old}", "--census", census, status=0)
            out = res.stdout
            self.assertIn("ok: joined=3 ", out)
            self.assertIn(f"  ok: 'seeded' measured_ms=0.500000 rank_ms=0.500000 admitted=true"
                          f" timed_as={PRESET_ROW!r}", out)
            self.assertNotIn("ok: seeded_plan_", out)
            self.assertIn(
                f"bad: seeded_plan_mismatch listed={MATRIX_SEED!r} timed={PRESET_PLAN!r}"
                " (seeded row omitted; figures cover remaining rows)", out)
            self.assertIn("bad: joined=2 ", out)
            self.assertNotIn("  bad: 'seeded' ", out)
            self.assertIn(f"old: seeded_plan_unverified timed={PRESET_PLAN!r}", out)
            self.assertIn("old: joined=2 ", out)
            self.assertIn("defonly: joined=2 ", out)
            self.assertNotIn("defonly: seeded_plan_", out)

    def test_gh1442_fit_mma_omits_mismatched_and_absent_seed(self):
        with tempfile.TemporaryDirectory() as d:
            _, tsv, census = self.write_stock_fixture(d, preset=False, with_census=True)
            matched = Path(d) / "matched.out"
            mismatched = Path(d) / "mismatched.out"
            absent = Path(d) / "absent.out"
            matched.write_text(self.make_listing([SCALAR_SEED], mma=True))
            mismatched.write_text(self.make_listing([MATRIX_SEED], mma=True))
            absent.write_text(self.make_listing([], mma=True))

            # Matching listing includes 'seeded' (7.5e9 / 0.75e-3 = 1e13) and W_sketch[a]
            # (2.5e9 / 1.25e-3 = 2e12) -> 2 leaves, geom mean sqrt(2e25) = 4.472136e+12.
            res_ok = self.run_cmd(
                SCRIPT, tsv, f"shipped={matched}", "--fit-mma", matched, "--census", census)
            self.assertIn("model_mma_rate=4.472136e+12  # from 2 leaves without device gathers",
                          res_ok.stdout)
            self.assertIn("  mma-fit: 'seeded' ", res_ok.stdout)
            self.assertNotIn("mma-fit: seeded_plan_", res_ok.stdout)

            # Mismatch omits 'seeded' from --fit-mma -> only W_sketch[a] (2.000000e+12).
            res_bad = self.run_cmd(
                SCRIPT, tsv, f"shipped={matched}", "--fit-mma", mismatched, "--census", census)
            self.assertIn(
                f"mma-fit: seeded_plan_mismatch listed={MATRIX_SEED!r} timed={SCALAR_SEED!r}"
                " (seeded row omitted; figures cover remaining rows)", res_bad.stdout)
            self.assertIn("model_mma_rate=2.000000e+12  # from 1 leaves without device gathers",
                          res_bad.stdout)
            self.assertNotIn("  mma-fit: 'seeded' ", res_bad.stdout)

            # Absent seed record omits 'seeded' from --fit-mma too.
            res_abs = self.run_cmd(
                SCRIPT, tsv, f"shipped={matched}", "--fit-mma", absent, "--census", census)
            self.assertIn(
                f"mma-fit: seeded_plan_unverified timed={SCALAR_SEED!r}"
                " (no `rank-site: seed` record; seeded row omitted; figures cover remaining rows)",
                res_abs.stdout)
            self.assertIn("model_mma_rate=2.000000e+12  # from 1 leaves without device gathers",
                          res_abs.stdout)
            self.assertNotIn("  mma-fit: 'seeded' ", res_abs.stdout)

            # Preset-planned listing ('none') includes 'seeded' via preset-digest in --fit-mma.
            _, p_tsv, p_census = self.write_stock_fixture(d, preset=True, with_census=True)
            p_ok = Path(d) / "p_ok.out"
            p_ok.write_text(self.make_listing(["none"], preset=True, mma=True))
            res_p = self.run_cmd(
                SCRIPT, p_tsv, f"shipped={p_ok}", "--fit-mma", p_ok, "--census", p_census)
            self.assertIn("  mma-fit: 'seeded' measured_ms=0.500000", res_p.stdout)
            self.assertIn("# from 2 leaves without device gathers", res_p.stdout)

    def test_gh1442_duplicate_or_malformed_seed_is_error_and_pick_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            _, tsv, census = self.write_stock_fixture(d, preset=False, with_census=True)
            matched = Path(d) / "matched.out"
            matched.write_text(self.make_listing([SCALAR_SEED]))
            for tag, seeds in (
                ("dup-same", [SCALAR_SEED, SCALAR_SEED]),
                ("dup-diff", [SCALAR_SEED, MATRIX_SEED]),
                ("empty-label", [""]),
                ("missing-label", [None]),
            ):
                bad = Path(d) / f"{tag}.out"
                bad.write_text(self.make_listing(seeds))
                with self.subTest(arm=tag):
                    res = self.run_cmd(
                        SCRIPT, tsv, f"good={matched}", f"bad={bad}", "--census", census, status=2)
                    self.assertEqual(res.stdout, "")
                    self.assertIn("expected one seed record with seeded_label", res.stderr)
                with self.subTest(fit_mma=tag):
                    res = self.run_cmd(
                        SCRIPT, tsv, f"good={matched}", "--fit-mma", bad, "--census", census,
                        status=2)
                    self.assertEqual(res.stdout, "")
                    self.assertIn("expected one seed record with seeded_label", res.stderr)

            # report_pick keeps using the pick line's own seeded_label even on an arm with mismatch.
            with_pick = Path(d) / "with_pick.out"
            with_pick.write_text(
                self.make_listing([MATRIX_SEED])
                + f'rank-site: pick site=wgrad label="seeded" seeded_label="{MATRIX_SEED}"\n'
            )
            res = self.run_cmd(SCRIPT, tsv, f"arm={with_pick}", "--census", census, status=0)
            self.assertIn(f"arm: seeded_plan_mismatch listed={MATRIX_SEED!r}", res.stdout)
            self.assertIn(
                f"arm: pick label='seeded' seeded_label={MATRIX_SEED!r} (that plan untimed here)"
                " pick_over_seeded=1.000 (the same plan)", res.stdout)

    def test_gh1442_arm_reduced_below_two_keeps_other_arms_and_unknown_stock_seed(self):
        with tempfile.TemporaryDirectory() as d:
            _, tsv, census = self.write_stock_fixture(d, preset=False, with_census=True)
            two_match = Path(d) / "two_match.out"
            two_mismatch = Path(d) / "two_mismatch.out"
            two_match.write_text(
                f'rank-site: seed site=wgrad seeded_label="{SCALAR_SEED}"\n'
                + explain_with_kernels("seeded", "0.750000")
                + explain_with_kernels("W_sketch[a]", "1.250000")
            )
            two_mismatch.write_text(
                f'rank-site: seed site=wgrad seeded_label="{MATRIX_SEED}"\n'
                + explain_with_kernels("seeded", "0.750000")
                + explain_with_kernels("W_sketch[a]", "1.250000")
            )
            two_match_inv = Path(d) / "two_match_inv.out"
            two_match_inv.write_text(
                f'rank-site: seed site=wgrad seeded_label="{SCALAR_SEED}"\n'
                + explain_with_kernels("seeded", "1.500000")
                + explain_with_kernels("W_sketch[a]", "0.500000")
            )
            # Dropping seeded from a 2-row FIRST arm keeps that arm as the comparison baseline
            # (later arms compare against it with 0 common pairs, never silently against each other).
            res = self.run_cmd(
                SCRIPT, tsv,
                f"ceilings={two_mismatch}", f"nofill={two_match}", f"shipped={two_match_inv}",
                "--census", census, status=0)
            self.assertEqual(res.stderr, "")
            self.assertIn(
                f"ceilings: seeded_plan_mismatch listed={MATRIX_SEED!r} timed={SCALAR_SEED!r}"
                " (seeded row omitted; figures cover remaining rows)", res.stdout)
            self.assertIn(
                "ceilings: joined=1 (fewer than two remaining candidates; no pairs to compare)",
                res.stdout)
            self.assertIn("nofill: joined=2 decided_pairs=1 ordered_right=1 (100.0%)", res.stdout)
            self.assertIn("shipped: joined=2 decided_pairs=1 ordered_right=0 (0.0%)", res.stdout)
            self.assertIn("nofill against ceilings: common_decided=0 regressions=0 improvements=0",
                          res.stdout)
            self.assertIn("shipped against ceilings: common_decided=0 regressions=0 improvements=0",
                          res.stdout)
            self.assertNotIn("against nofill", res.stdout)

            # Without a census and with zero or multiple F_seeded rows in the stock TSV, the stock
            # seed is unknown (unverified, not a mismatch) in both gh1442 and gh1821.
            for tag, extra_rows in (
                ("zero-seeded", ""),
                ("multi-seeded", tsv_row(SCALAR_SEED, "0.75") + tsv_row(MATRIX_SEED, "0.60")),
            ):
                with self.subTest(unknown_stock=tag), tempfile.TemporaryDirectory() as ud:
                    cell = "rank_wgrad_1x32x32x32"
                    utsv = Path(ud) / f"{cell}.tsv"
                    utsv.write_text(
                        tsv_row("baseline", "0.50")
                        + extra_rows
                        + tsv_row("W_sketch[a]", "1.25")
                        + tsv_row("W_sketch[b]", "2.50")
                    )
                    listing_path = Path(ud) / f"{cell}_shipped.out"
                    listing_path.write_text(self.make_listing([SCALAR_SEED], invert_seeded=True))

                    res_a = self.run_cmd(SCRIPT, utsv, f"shipped={listing_path}", status=0)
                    self.assertIn(
                        f"shipped: seeded_plan_unverified listed={SCALAR_SEED!r} timed=None"
                        " (no unique timed stock seed; seeded row omitted;"
                        " figures cover remaining rows)", res_a.stdout)
                    self.assertIn("shipped: joined=3 decided_pairs=3 ordered_right=3 (100.0%)",
                                  res_a.stdout)

                    res_g = self.run_cmd(GEO_SCRIPT, ud, status=0)
                    self.assertEqual(res_g.stderr, "")
                    self.assertIn(
                        f"{cell}: seeded_plan_unverified listed={SCALAR_SEED!r} timed=None"
                        " (no unique timed stock seed; seeded row omitted;"
                        " figures cover remaining rows)", res_g.stdout)
                    self.assertIn(f"F {cell}: agreement=100.0% ", res_g.stdout)

                    # gh1600_txn_fit still refuses when the stock seed identity is unknown.
                    res_t = self.run_cmd(TXN_SCRIPT, f"{cell}={utsv},{listing_path}", status=2)
                    self.assertEqual(res_t.stdout, "")
                    self.assertIn(
                        f"{cell}: seeded_plan_mismatch listed={SCALAR_SEED!r} timed=None",
                        res_t.stderr)

    def test_gh1821_matching_mismatching_preset_absent_and_duplicate(self):
        # Matching seeded listing (with census): inverted seeded rank makes agreement 50%, proving
        # seeded IS joined when matching.
        with tempfile.TemporaryDirectory() as d:
            cell, _, _ = self.write_stock_fixture(d, preset=False, with_census=True)
            (Path(d) / f"{cell}_shipped.out").write_text(
                self.make_listing([SCALAR_SEED], invert_seeded=True))
            res = self.run_cmd(GEO_SCRIPT, d, status=0)
            self.assertEqual(res.stderr, "")
            self.assertNotIn("seeded_plan_", res.stdout)
            self.assertIn(f"F {cell}: agreement=66.7% ", res.stdout)

        # Matching without census (unique F_seeded row in TSV).
        with tempfile.TemporaryDirectory() as d:
            cell, _, _ = self.write_stock_fixture(d, preset=False, with_census=False)
            (Path(d) / f"{cell}_shipped.out").write_text(
                self.make_listing([SCALAR_SEED], invert_seeded=True))
            res = self.run_cmd(GEO_SCRIPT, d, status=0)
            self.assertEqual(res.stderr, "")
            self.assertIn(f"F {cell}: agreement=66.7% ", res.stdout)

        # Preset-planned listing ('none' against F_preset[...] census): joins via preset-digest.
        with tempfile.TemporaryDirectory() as d:
            cell, _, _ = self.write_stock_fixture(d, preset=True, with_census=True)
            (Path(d) / f"{cell}_shipped.out").write_text(self.make_listing(["none"], preset=True))
            res = self.run_cmd(GEO_SCRIPT, d, status=0)
            self.assertEqual(res.stderr, "")
            self.assertNotIn("seeded_plan_", res.stdout)
            self.assertIn(f"F {cell}: agreement=100.0% spread=1.000 argmin='seeded'@1.000",
                          res.stdout)

        # Recorded mismatches refuse with exit 2 and no stdout.
        for label, preset, with_census, listed, expected_timed in (
            ("digest-diff", False, True, MATRIX_SEED, SCALAR_SEED),
            ("digest-diff-no-census", False, False, MATRIX_SEED, SCALAR_SEED),
            ("none-vs-seeded", False, True, "none", SCALAR_SEED),
            ("seeded-vs-preset", True, True, MATRIX_SEED, PRESET_PLAN),
        ):
            with self.subTest(mismatch=label), tempfile.TemporaryDirectory() as d:
                cell, _, _ = self.write_stock_fixture(d, preset=preset, with_census=with_census)
                (Path(d) / f"{cell}_shipped.out").write_text(
                    self.make_listing([listed], preset=preset))
                res = self.run_cmd(GEO_SCRIPT, d, status=2)
                self.assertEqual(res.stdout, "")
                self.assertIn(
                    f"{cell}: seeded_plan_mismatch listed={listed!r} timed={expected_timed!r}",
                    res.stderr)

        # Absent seed record omits seeded (agreement jumps from 66.7% to 100.0%) and prints named
        # line on stdout, with and without census.
        for with_census in (True, False):
            with self.subTest(absent_with_census=with_census), tempfile.TemporaryDirectory() as d:
                cell, _, _ = self.write_stock_fixture(d, preset=False, with_census=with_census)
                (Path(d) / f"{cell}_shipped.out").write_text(
                    self.make_listing([], invert_seeded=True))
                res = self.run_cmd(GEO_SCRIPT, d, status=0)
                self.assertEqual(res.stderr, "")
                self.assertIn(
                    f"{cell}: seeded_plan_unverified timed={SCALAR_SEED!r}"
                    " (no `rank-site: seed` record; seeded row omitted; figures cover remaining rows)",
                    res.stdout)
                self.assertIn(f"F {cell}: agreement=100.0% ", res.stdout)

        # Absent seed record in cell 1 + mismatch in cell 2 still emits NO stdout on exit 2.
        with tempfile.TemporaryDirectory() as d:
            cell1, _, _ = self.write_stock_fixture(d, preset=False, with_census=True)
            (Path(d) / f"{cell1}_shipped.out").write_text(self.make_listing([]))
            cell2 = "rank_wgrad_1x64x32x32"
            (Path(d) / f"{cell2}.tsv").write_text((Path(d) / f"{cell1}.tsv").read_text())
            (Path(d) / f"{cell2}_time.err").write_text((Path(d) / f"{cell1}_time.err").read_text())
            (Path(d) / f"{cell2}_shipped.out").write_text(self.make_listing([MATRIX_SEED]))
            res = self.run_cmd(GEO_SCRIPT, d, status=2)
            self.assertEqual(res.stdout, "")
            self.assertIn(f"{cell2}: seeded_plan_mismatch", res.stderr)

        # Absent seed record leaving < 2 candidates refuses with exit 2, empty stdout, and
        # preserves the seeded_plan_unverified diagnosis on stderr.
        with tempfile.TemporaryDirectory() as d:
            cell, _, _ = self.write_stock_fixture(d, preset=False, with_census=True)
            (Path(d) / f"{cell}_shipped.out").write_text(
                explain_with_kernels("seeded", "0.750000")
                + explain_with_kernels("W_sketch[a]", "1.250000")
            )
            res = self.run_cmd(GEO_SCRIPT, d, status=2)
            self.assertEqual(res.stdout, "")
            self.assertIn(f"{cell}: fewer than two candidates join", res.stderr)
            self.assertIn(f"{cell}: seeded_plan_unverified timed={SCALAR_SEED!r}", res.stderr)

        # Absent seed record removing the only admitted candidate refuses with exit 2, empty
        # stdout, and preserves the seeded_plan_unverified diagnosis on stderr.
        with tempfile.TemporaryDirectory() as d:
            cell, _, _ = self.write_stock_fixture(d, preset=False, with_census=True)
            (Path(d) / f"{cell}_shipped.out").write_text(
                explain_with_kernels("seeded", "0.750000", admitted="true")
                + explain_with_kernels("W_sketch[a]", "1.250000", admitted="false")
                + explain_with_kernels("W_sketch[b]", "2.500000", admitted="false")
            )
            res = self.run_cmd(GEO_SCRIPT, d, status=2)
            self.assertEqual(res.stdout, "")
            self.assertIn(f"{cell}: no admitted candidates join", res.stderr)
            self.assertIn(f"{cell}: seeded_plan_unverified timed={SCALAR_SEED!r}", res.stderr)

        # Duplicate and malformed seed records refuse with exit 2 and no stdout.
        for tag, seeds in (("dup", [SCALAR_SEED, SCALAR_SEED]), ("empty", [""]), ("missing", [None])):
            with self.subTest(geo_bad_seed=tag), tempfile.TemporaryDirectory() as d:
                cell, _, _ = self.write_stock_fixture(d, preset=False, with_census=True)
                (Path(d) / f"{cell}_shipped.out").write_text(self.make_listing(seeds))
                res = self.run_cmd(GEO_SCRIPT, d, status=2)
                self.assertEqual(res.stdout, "")
                self.assertIn("expected one seed record with seeded_label", res.stderr)

        # gh1600_txn_fit shares the same check: still refuses absent and mismatching seeds.
        with tempfile.TemporaryDirectory() as d:
            cell, tsv, census = self.write_stock_fixture(d, preset=False, with_census=True)
            bad = Path(d) / "bad.out"
            bad.write_text(self.make_listing([MATRIX_SEED]))
            res = self.run_cmd(TXN_SCRIPT, "--census", census, f"{cell}={tsv},{bad}", status=2)
            self.assertEqual(res.stdout, "")
            self.assertIn(
                f"{cell}: seeded_plan_mismatch listed={MATRIX_SEED!r} timed={SCALAR_SEED!r}",
                res.stderr)
