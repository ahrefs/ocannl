#!/usr/bin/env bash
# Detect persistent skip-coverage and bypass-rate streaks across consecutive
# saved sweep reports (gh-ocannl-2424).
#
# A single-night skip or contention bypass can come from a box outage or a busy
# host, while the same claim skipped on every box, the same claim UNVERIFIED, or
# the same unit at 100% bypass across N consecutive sweeps (default N = 3) is
# coverage that silently stopped. This script compares saved reports in
# chronological order and flags any trailing streak of length >= N.
#
# What it reads, as a fail-closed allowlist:
# - Machine-readable verdict summaries (schema 1, preferred for new runs):
#   - `*-skip-coverage.tsv` produced by `tools/aggregate-skips.sh --summary`:
#     `schema<TAB>1`, `kind<TAB>skip-coverage`, two `dimension` rows (`backend`
#     and `environment`) with mutually consistent status/result/counts,
#     matching `finding` rows (`FAIL` or `POTENTIAL`), an `evaluated-total` row
#     (`distinct_claims`, `total_evaluations`), and matching `evaluated` rows
#     recording per-claim `OCANNL_TOOL_VERDICT_EVALUATED` counts across the
#     supplied runs (disjoint from findings).
#   - `*-bypass-rates.tsv` produced by `tools/aggregate-bypasses.sh --summary`:
#     `schema<TAB>1`, `kind<TAB>bypass-rates`, one `result` row, one `unit` row
#     per declared unit, and `claim` rows for every reached hatched claim per
#     unit (including 0%-bypass checked claims where `bypassed == 0` and
#     `checked > 0`). Declared unit totals and unverified counts must exactly
#     match the `claim` rows.
# - Legacy saved text reports (kept for older runs that have no `.tsv` summary):
#   - `*-skip-coverage.txt` produced by `tools/aggregate-skips.sh` (optionally
#     prefixed with `tools/sweep.sh`'s header lines; legacy pre-environment
#     reports are accepted with the environment dimension unjudged).
#   - `*-bypass-rates.txt` produced by `tools/aggregate-bypasses.sh` (optionally
#     prefixed with `tools/sweep.sh`'s header line).
# - When reading directories (`--logs-dir`, `--skip-logs-dir`,
#   `--bypass-logs-dir`), only regular files matching
#   `YYYYMMDDTHHMMSSZ-skip-coverage.(tsv|txt)` and
#   `YYYYMMDDTHHMMSSZ-bypass-rates.(tsv|txt)` (up to `--up-to STAMP` if given)
#   are read, in bytewise UTC stamp order; when both `.tsv` and `.txt` exist
#   for a stamp, `.tsv` is selected and a malformed `.tsv` never falls back to
#   `.txt`. Other files (staging files, logs, run records) are ignored.
# - Explicit `--skip-report FILE` and `--bypass-report FILE` accept either a
#   `.tsv` summary or a legacy `.txt` report, reading the named file itself.
# Any unrecognized or truncated line, missing required section, duplicate unit
# or claim within one report, count mismatch, unreadable file or directory, or
# invalid option fails closed with exit 2 for explicit `--skip-report` /
# `--bypass-report` inputs, for directory runs without `--up-to`, and always
# for the report matching `--up-to STAMP` (validated first across both selected
# families). When `--up-to STAMP` is given and an OLDER historical report
# (`< STAMP`) fails parsing (including a corrupted `.tsv`, which still never
# falls back to a sibling `.txt`), that older report is treated as inconclusive
# (neither advancing nor clearing any streak, and if trailing not activating an
# earlier streak), emits `WARNING: malformed history <file> (<reason>)` in the
# report (with control and non-ASCII bytes escaped as `\xHH`) plus a stderr
# diagnostic, and lets streak detection continue across all remaining valid
# reports so one stale or corrupted file never blinds the detector
# (gh-ocannl-2554). I/O and CLI errors always exit 2.
#
# Streak rules (default min-streak N = 3; minimum permitted N = 2):
# Note on cadence: N counts consecutive judged REPORTS in each family, not
# calendar nights. Bypass-rate reports are written by every unscoped sweep
# (daily, so N = 3 is ~3 nights); skip-coverage reports are written only by
# forced unscoped sweeps (weekly on Sundays, so N = 3 is ~3 forced sweeps / ~3
# weeks at the current cadence). Same-day reruns each write a report and count
# as one sweep in that family's sequence (not collapsed by UTC date).
# 1. `skipped on every box`: `FAIL: skipped on every declared box: ...` and
#    `FAIL: skipped on every required sweep box: ...` normalize to one box-skip
#    dimension so streaks spanning `--unswept-box` adoption do not split.
#    - `environment status: complete`: listed FAIL claims advance (+1); all
#      other claims clear (0).
#    - `environment status: partial`: claims listed in `POTENTIAL` are
#      inconclusive (neither advance nor clear); claims absent from `POTENTIAL`
#      were evaluated on some completed box, so they clear (0).
#    - `environment status: insufficient`/`unavailable` or legacy report:
#      inconclusive for all claims.
# 2. `skipped on every known backend`: `FAIL: skipped on every known backend: ...`
#    follows the symmetric rules under `status:` and backend `POTENTIAL`.
# 3. `unit at 100% bypass`: `<unit>: <B> of <R> ... (<P>%), <C> checked` with
#    `R > 0`, `B == R`, and `C == 0` (judged on exact counts, never the rounded
#    percentage, so `199 of 200 (100%), 1 checked` clears).
#    - `B == R && C == 0`: advances (+1).
#    - `C > 0`: clears (0).
#    - `<unit>: no hatched claim reached`, unit absent, or `NOT AGGREGATED`:
#      inconclusive for that unit.
# 4. `UNVERIFIED bypassed claim`: a hatched claim bypassed on every unit that
#    reached it (`checked == 0` across all reaching units), keyed by
#    `<exe>: <claim>`.
#    - From `.tsv` summaries (which record every reached claim, including
#      0%-bypass checked claims):
#      - Reached with `checked == 0` (`UNVERIFIED`): advances (+1).
#      - Reached with `checked > 0` (including 0%-bypass): clears (0).
#      - Unreached (absent from the summary, e.g. cached in an incremental
#        sweep) or `CLEAR_NONE`/`NOT_AGGREGATED`: inconclusive (neither
#        advances nor clears).
#    - From legacy `.txt` reports without `.tsv`:
#      - Listed under `UNVERIFIED:`: advances (+1).
#      - `result: CLEAR -- no hatched claim was reached` or `NOT AGGREGATED`:
#        inconclusive for all claims.
#      - `result: CLEAR -- every hatched claim reached was checked on some unit`,
#        or `result: UNVERIFIED` not naming the claim: clears (0), since the
#        text report omits `  bypassed` detail lines when `b == 0`.
# Activation: a streak is flagged only when the LATEST report in that family is
# itself a hit for the item and its trailing judged streak is >= N. Intervening
# inconclusive reports neither advance nor reset a streak, and a run that did
# not observe the item (e.g. `--only cc` or a partial sweep) does not alert.
#
# What it deliberately does not do: read raw `*.verdict-records`, sweep logs,
# `history.tsv`, or `unit-state/`; open or update GitHub issues (the scheduled
# sweep routine files/updates one standing issue per streak for the CI-red
# triage routine to read); or fail `tools/sweep.sh` on a finding.
#
# Usage:
#   tools/sweep-streaks.sh [--min-streak N] --logs-dir DIR [--up-to STAMP]
#   tools/sweep-streaks.sh [--min-streak N] \
#     [--skip-logs-dir DIR] [--bypass-logs-dir DIR] [--up-to STAMP]
#   tools/sweep-streaks.sh [--min-streak N] \
#     [--skip-report FILE]... [--bypass-report FILE]...
#
# Exit 0 when no streak reached min-streak and no malformed older historical
# reports were encountered (including when no reports were supplied);
# 1 when one or more streaks reached min-streak (even if malformed older
# historical reports were also skipped, in which case both `STREAK:` and
# `WARNING: malformed history` lines are emitted);
# 2 on CLI/I/O error or a malformed report when `--up-to` is omitted or on the
# `--up-to STAMP` report itself (writes no stdout report);
# 3 when `--up-to STAMP` is given, no streak reached min-streak, and one or
# more older historical reports (< STAMP) were malformed (the report is still
# written with `WARNING: malformed history` lines, reporting `CLEAR WITH
# WARNINGS` over any valid reports or `NOT CHECKED` when none were valid).

set -uo pipefail
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C

exec perl -e '
use strict;
use warnings;

our $CATCH_MALFORMED = 0;

sub sanitize_text {
  my ($s) = @_;
  # Escape control and non-ASCII bytes so GNU grep in UTF-8 locales never
  # treats $stamp-streaks.txt as binary and hides WARNING/STREAK lines.
  $s =~ s/([^\x20-\x7e])/sprintf("\\x%02x", ord($1))/ge;
  return $s;
}

sub die_input {
  my ($msg) = @_;
  print STDERR "sweep-streaks: " . sanitize_text($msg) . "\n";
  exit 2;
}

sub die_malformed {
  my ($msg) = @_;
  if ($CATCH_MALFORMED) {
    die bless { msg => $msg }, "MalformedReport";
  }
  print STDERR "sweep-streaks: " . sanitize_text($msg) . "\n";
  exit 2;
}

sub write_line {
  my ($line) = @_;
  print STDOUT "$line\n" or die_input("cannot write report");
}

my $min_streak = 3;
my $logs_dir;
my $skip_logs_dir;
my $bypass_logs_dir;
my $up_to;
my @skip_reports;
my @bypass_reports;
my %seen_skip_arg;
my %seen_bypass_arg;

my $i = 0;
while ($i < @ARGV) {
  my $arg = $ARGV[$i++];
  if ($arg eq "--min-streak") {
    $i < @ARGV or die_input("--min-streak needs an integer >= 2");
    my $val = $ARGV[$i++];
    $val =~ /^[0-9]{1,9}$/ && $val >= 2
      or die_input("--min-streak must be an integer >= 2, not '\''$val'\''");
    $min_streak = int($val);
  } elsif ($arg eq "--logs-dir") {
    $i < @ARGV or die_input("--logs-dir needs a directory");
    defined $logs_dir and die_input("--logs-dir given more than once");
    $logs_dir = $ARGV[$i++];
    $logs_dir ne "" or die_input("--logs-dir needs a non-empty path");
  } elsif ($arg eq "--skip-logs-dir") {
    $i < @ARGV or die_input("--skip-logs-dir needs a directory");
    defined $skip_logs_dir and die_input("--skip-logs-dir given more than once");
    $skip_logs_dir = $ARGV[$i++];
    $skip_logs_dir ne "" or die_input("--skip-logs-dir needs a non-empty path");
  } elsif ($arg eq "--bypass-logs-dir") {
    $i < @ARGV or die_input("--bypass-logs-dir needs a directory");
    defined $bypass_logs_dir and die_input("--bypass-logs-dir given more than once");
    $bypass_logs_dir = $ARGV[$i++];
    $bypass_logs_dir ne "" or die_input("--bypass-logs-dir needs a non-empty path");
  } elsif ($arg eq "--up-to") {
    $i < @ARGV or die_input("--up-to needs a UTC stamp");
    defined $up_to and die_input("--up-to given more than once");
    $up_to = $ARGV[$i++];
    $up_to =~ /^[0-9]{8}T[0-9]{6}Z$/
      or die_input("--up-to must be a UTC stamp YYYYMMDDTHHMMSSZ, not '\''$up_to'\''");
  } elsif ($arg eq "--skip-report") {
    $i < @ARGV or die_input("--skip-report needs a file path");
    my $path = $ARGV[$i++];
    $path ne "" or die_input("--skip-report needs a non-empty path");
    die_input("duplicate --skip-report '\''$path'\''") if $seen_skip_arg{$path}++;
    push @skip_reports, $path;
  } elsif ($arg eq "--bypass-report") {
    $i < @ARGV or die_input("--bypass-report needs a file path");
    my $path = $ARGV[$i++];
    $path ne "" or die_input("--bypass-report needs a non-empty path");
    die_input("duplicate --bypass-report '\''$path'\''") if $seen_bypass_arg{$path}++;
    push @bypass_reports, $path;
  } else {
    die_input("unknown argument: $arg");
  }
}

if (defined $logs_dir) {
  die_input("cannot combine --logs-dir with --skip-logs-dir or --bypass-logs-dir")
    if defined $skip_logs_dir || defined $bypass_logs_dir;
  $skip_logs_dir = $logs_dir;
  $bypass_logs_dir = $logs_dir;
}

die_input("cannot combine --skip-logs-dir/--logs-dir with --skip-report")
  if defined $skip_logs_dir && @skip_reports;
die_input("cannot combine --bypass-logs-dir/--logs-dir with --bypass-report")
  if defined $bypass_logs_dir && @bypass_reports;
die_input("--up-to requires --logs-dir, --skip-logs-dir, or --bypass-logs-dir")
  if defined $up_to && !defined $skip_logs_dir && !defined $bypass_logs_dir;

sub discover_reports {
  my ($dir, $base, $limit) = @_;
  opendir(my $dh, $dir) or die_input("cannot open logs directory $dir: $!");
  my %by_stamp;
  while (defined(my $entry = readdir($dh))) {
    next unless $entry =~ /^([0-9]{8}T[0-9]{6}Z)\Q$base\E\.(tsv|txt)$/;
    my ($stamp, $ext) = ($1, $2);
    next if defined $limit && $stamp gt $limit;
    my $full = "$dir/$entry";
    next unless -f $full;
    if ($ext eq "tsv" || !exists $by_stamp{$stamp}) {
      $by_stamp{$stamp} = { path => $full, stamp => $stamp, format => $ext };
    }
  }
  closedir($dh);
  return map { $by_stamp{$_} } sort keys %by_stamp;
}

my @skip_items;
my @bypass_items;
if (defined $skip_logs_dir) {
  @skip_items = discover_reports($skip_logs_dir, "-skip-coverage", $up_to);
} else {
  @skip_items = map { { path => $_, stamp => undef, format => undef } } @skip_reports;
}
if (defined $bypass_logs_dir) {
  @bypass_items = discover_reports($bypass_logs_dir, "-bypass-rates", $up_to);
} else {
  @bypass_items = map { { path => $_, stamp => undef, format => undef } } @bypass_reports;
}

sub read_lines {
  my ($path) = @_;
  open(my $fh, "<", $path) or die_input("cannot read $path: $!");
  my @lines;
  while (my $line = <$fh>) {
    chomp $line;
    push @lines, $line;
  }
  close($fh) or die_input("cannot close $path: $!");
  return \@lines;
}

sub detect_format {
  my ($path, $lines) = @_;
  return "tsv" if $path =~ /\.tsv$/;
  return "txt" if $path =~ /\.txt$/;
  return "tsv" if @$lines > 0 && $lines->[0] =~ /^schema\t/;
  return "txt";
}

sub parse_skip_tsv {
  my ($path, $lines) = @_;
  @$lines > 0 or die_malformed("malformed skip report $path: empty file");
  @$lines >= 5 or die_malformed("malformed skip report $path: truncated summary");
  $lines->[0] eq "schema\t1"
    or die_malformed("malformed skip report $path:1: expected schema 1 header");
  $lines->[1] eq "kind\tskip-coverage"
    or die_malformed("malformed skip report $path:2: expected kind skip-coverage");

  my (%dim_seen, %dim_status, %dim_result, %dim_comp, %dim_expected, %dim_count);
  my (%b_fail, %b_pot, %e_fail, %e_pot);
  my ($seen_eval_total, $eval_exp_distinct, $eval_exp_total) = (0, 0, 0);
  my ($eval_distinct, $eval_total) = (0, 0);
  my (%eval_seen, %eval_identity);
  my $cur_dim;

  for (my $idx = 2; $idx < @$lines; $idx++) {
    my $lno = $idx + 1;
    my @f = split(/\t/, $lines->[$idx], -1);
    my $tag = $f[0];

    if ($tag eq "dimension") {
      die_malformed("malformed skip report $path:$lno: dimension row after evaluated section") if $seen_eval_total;
      @f == 7 or die_malformed("malformed skip report $path:$lno: dimension row must have 7 fields");
      my ($dim, $status, $result, $comp_s, $known_s, $cnt_s) = @f[1..6];
      ($dim eq "backend" || $dim eq "environment")
        or die_malformed("malformed skip report $path:$lno: unknown dimension '\''$dim'\''");
      die_malformed("malformed skip report $path:$lno: duplicate dimension '\''$dim'\''")
        if $dim_seen{$dim}++;
      if (defined $cur_dim) {
        die_malformed("malformed skip report $path:$lno: $cur_dim finding count mismatch (expected $dim_expected{$cur_dim}, got $dim_count{$cur_dim})")
          unless $dim_count{$cur_dim} == $dim_expected{$cur_dim};
      }
      ($comp_s =~ /^[0-9]+$/ && $known_s =~ /^[0-9]+$/ && $cnt_s =~ /^[0-9]+$/)
        or die_malformed("malformed skip report $path:$lno: non-integer count in dimension row");
      my ($comp, $known, $cnt) = (int($comp_s), int($known_s), int($cnt_s));
      $comp <= $known
        or die_malformed("malformed skip report $path:$lno: completed ($comp) exceeds known ($known)");

      if ($dim eq "backend") {
        if ($status eq "complete") {
          $known >= 2 && $comp == $known
            or die_malformed("malformed skip report $path:$lno: inconsistent complete backend counts");
          ($result eq "PASS" || $result eq "FAIL")
            or die_malformed("malformed skip report $path:$lno: invalid complete backend result '\''$result'\''");
        } elsif ($status eq "partial") {
          $comp >= 2 && $comp < $known
            or die_malformed("malformed skip report $path:$lno: inconsistent partial backend counts");
          ($result eq "CLEAR" || $result eq "POTENTIAL")
            or die_malformed("malformed skip report $path:$lno: invalid partial backend result '\''$result'\''");
        } elsif ($status eq "insufficient") {
          $known >= 1 && $comp < 2
            or die_malformed("malformed skip report $path:$lno: inconsistent insufficient backend counts");
          $result eq "NOT_AGGREGATED"
            or die_malformed("malformed skip report $path:$lno: invalid insufficient backend result '\''$result'\''");
        } else {
          die_malformed("malformed skip report $path:$lno: invalid backend status '\''$status'\''");
        }
      } else {
        if ($status eq "unavailable") {
          $comp == 0 && $known == 0
            or die_malformed("malformed skip report $path:$lno: inconsistent unavailable environment counts");
          $result eq "NOT_AGGREGATED"
            or die_malformed("malformed skip report $path:$lno: invalid unavailable environment result '\''$result'\''");
        } elsif ($status eq "complete") {
          $known >= 1 && $comp == $known
            or die_malformed("malformed skip report $path:$lno: inconsistent complete environment counts");
          ($result eq "PASS" || $result eq "FAIL")
            or die_malformed("malformed skip report $path:$lno: invalid complete environment result '\''$result'\''");
        } elsif ($status eq "partial") {
          $comp >= 2 && $comp < $known
            or die_malformed("malformed skip report $path:$lno: inconsistent partial environment counts");
          ($result eq "CLEAR" || $result eq "POTENTIAL")
            or die_malformed("malformed skip report $path:$lno: invalid partial environment result '\''$result'\''");
        } elsif ($status eq "insufficient") {
          $comp < 2 && $comp < $known
            or die_malformed("malformed skip report $path:$lno: inconsistent insufficient environment counts");
          $result eq "NOT_AGGREGATED"
            or die_malformed("malformed skip report $path:$lno: invalid insufficient environment result '\''$result'\''");
        } else {
          die_malformed("malformed skip report $path:$lno: invalid environment status '\''$status'\''");
        }
      }

      if ($result eq "FAIL" || $result eq "POTENTIAL") {
        $cnt >= 1 or die_malformed("malformed skip report $path:$lno: $result count must be >= 1");
      } else {
        $cnt == 0 or die_malformed("malformed skip report $path:$lno: $result count must be 0");
      }

      $dim_status{$dim} = $status;
      $dim_result{$dim} = $result;
      $dim_comp{$dim} = $comp;
      $dim_expected{$dim} = $cnt;
      $dim_count{$dim} = 0;
      $cur_dim = $dim;
      next;
    }

    if ($tag eq "finding") {
      die_malformed("malformed skip report $path:$lno: finding row after evaluated section") if $seen_eval_total;
      @f == 5 or die_malformed("malformed skip report $path:$lno: finding row must have 5 fields");
      my ($dim, $verdict, $exe, $claim) = @f[1..4];
      defined $cur_dim && $dim eq $cur_dim
        or die_malformed("malformed skip report $path:$lno: finding for '\''$dim'\'' outside its dimension");
      ($verdict eq "FAIL" || $verdict eq "POTENTIAL") && $verdict eq $dim_result{$dim}
        or die_malformed("malformed skip report $path:$lno: finding verdict '\''$verdict'\'' mismatches dimension result '\''$dim_result{$dim}'\''");
      ($exe ne "" && $claim ne "" && $exe !~ /[\x00-\x1f\x7f]/ && $claim !~ /[\x00-\x1f\x7f]/)
        or die_malformed("malformed skip report $path:$lno: invalid executable or claim in finding");
      my $key = "$exe: $claim";
      if ($dim eq "backend") {
        my $target = $verdict eq "FAIL" ? \%b_fail : \%b_pot;
        die_malformed("malformed skip report $path:$lno: duplicate backend $verdict claim") if $target->{$key}++;
      } else {
        my $target = $verdict eq "FAIL" ? \%e_fail : \%e_pot;
        die_malformed("malformed skip report $path:$lno: duplicate environment $verdict claim") if $target->{$key}++;
      }
      $dim_count{$dim}++;
      next;
    }

    if ($tag eq "evaluated-total") {
      die_malformed("malformed skip report $path:$lno: duplicate evaluated-total row") if $seen_eval_total;
      @f == 3 or die_malformed("malformed skip report $path:$lno: evaluated-total row must have 3 fields");
      for my $dim ("backend", "environment") {
        $dim_seen{$dim}
          or die_malformed("malformed skip report $path:$lno: evaluated-total before $dim dimension");
        $dim_count{$dim} == $dim_expected{$dim}
          or die_malformed("malformed skip report $path:$lno: $dim finding count mismatch (expected $dim_expected{$dim}, got $dim_count{$dim})");
      }
      my ($dist_s, $tot_s) = @f[1..2];
      ($dist_s =~ /^[0-9]+$/ && $tot_s =~ /^[0-9]+$/)
        or die_malformed("malformed skip report $path:$lno: non-integer count in evaluated-total row");
      ($eval_exp_distinct, $eval_exp_total) = (int($dist_s), int($tot_s));
      ($eval_exp_distinct == 0 && $eval_exp_total == 0) || ($eval_exp_distinct >= 1 && $eval_exp_total >= $eval_exp_distinct)
        or die_malformed("malformed skip report $path:$lno: inconsistent evaluated-total counts ($eval_exp_distinct/$eval_exp_total)");
      if ($dim_comp{backend} == 0) {
        $dim_comp{environment} == 0
          or die_malformed("malformed skip report $path:$lno: zero completed backends cannot have completed boxes");
        ($eval_exp_distinct == 0 && $eval_exp_total == 0)
          or die_malformed("malformed skip report $path:$lno: zero completed backends cannot have evaluated claims");
      }
      $seen_eval_total = 1;
      $cur_dim = undef;
      next;
    }

    if ($tag eq "evaluated") {
      $seen_eval_total or die_malformed("malformed skip report $path:$lno: evaluated row before evaluated-total");
      @f == 4 or die_malformed("malformed skip report $path:$lno: evaluated row must have 4 fields");
      my ($exe, $claim, $cnt_s) = @f[1..3];
      ($exe ne "" && $claim ne "" && $exe !~ /[\x00-\x1f\x7f]/ && $claim !~ /[\x00-\x1f\x7f]/)
        or die_malformed("malformed skip report $path:$lno: invalid executable or claim in evaluated row");
      $cnt_s =~ /^[0-9]+$/ && int($cnt_s) >= 1
        or die_malformed("malformed skip report $path:$lno: evaluated count must be >= 1");
      my $cnt = int($cnt_s);
      my $raw_id = "$exe\0$claim";
      my $key = "$exe: $claim";
      if (exists $eval_identity{$key} && $eval_identity{$key} ne $raw_id) {
        die_malformed("malformed skip report $path:$lno: ambiguous evaluated claim display key '\''$key'\''");
      }
      $eval_identity{$key} = $raw_id;
      die_malformed("malformed skip report $path:$lno: duplicate evaluated claim '\''$key'\''")
        if $eval_seen{$raw_id}++;
      die_malformed("malformed skip report $path:$lno: evaluated claim '\''$key'\'' contradicts skip finding")
        if $b_fail{$key} || $b_pot{$key} || $e_fail{$key} || $e_pot{$key};
      $eval_distinct++;
      $eval_total += $cnt;
      next;
    }

    die_malformed("malformed skip report $path:$lno: unknown summary record '\''$tag'\''");
  }

  for my $dim ("backend", "environment") {
    $dim_seen{$dim}
      or die_malformed("malformed skip report $path: missing $dim dimension");
    $dim_count{$dim} == $dim_expected{$dim}
      or die_malformed("malformed skip report $path: $dim finding count mismatch (expected $dim_expected{$dim}, got $dim_count{$dim})");
  }
  $seen_eval_total
    or die_malformed("malformed skip report $path: missing evaluated-total row");
  ($eval_distinct == $eval_exp_distinct && $eval_total == $eval_exp_total)
    or die_malformed("malformed skip report $path: evaluated count mismatch (expected $eval_exp_distinct/$eval_exp_total, got $eval_distinct/$eval_total)");

  return {
    b_status => $dim_status{backend},
    b_fail   => \%b_fail,
    b_pot    => \%b_pot,
    e_status => $dim_status{environment},
    e_fail   => \%e_fail,
    e_pot    => \%e_pot,
  };
}

sub parse_skip_txt {
  my ($path, $lines) = @_;
  @$lines > 0 or die_malformed("malformed skip report $path: empty file");

  my $phase = "header";
  my ($seen_header_for, $seen_rerun) = (0, 0);
  my ($seen_comp_b, $seen_miss_b, $b_status, $b_result, $b_expected) = (0, 0, undef, undef, 0);
  my ($seen_comp_e, $seen_miss_e, $seen_unswept, $seen_undeclared) = (0, 0, 0, 0);
  my ($e_status, $e_result, $e_expected, $e_box_every) = (undef, undef, 0, undef);
  my (%b_fail, %b_pot, %e_fail, %e_pot);
  my ($b_count, $e_count) = (0, 0);

  my $lno = 0;
  for my $line (@$lines) {
    $lno++;
    if ($phase eq "header") {
      if ($line =~ /^skip coverage for [0-9a-f]+ \(.+; forced execution\)$/) {
        die_malformed("malformed skip report $path:$lno: duplicate header") if $seen_header_for || $seen_rerun;
        $seen_header_for = 1;
        next;
      }
      if ($line =~ /^red units counted after a clean serial rerun: .+$/) {
        die_malformed("malformed skip report $path:$lno: duplicate rerun header") if $seen_rerun;
        $seen_rerun = 1;
        next;
      }
      if ($line =~ /^completed backends: .+$/) {
        $seen_comp_b = 1;
        $phase = "backend_meta";
        next;
      }
      die_malformed("malformed skip report $path:$lno: unexpected line before completed backends");
    }

    if ($phase eq "backend_meta") {
      if (!$seen_miss_b && $line =~ /^missing backends: .+$/) {
        $seen_miss_b = 1;
        next;
      }
      if ($seen_miss_b && !defined $b_status && $line =~ /^status: (complete|partial|insufficient) \(.+\)$/) {
        $b_status = $1;
        next;
      }
      if (defined $b_status && !defined $b_result) {
        if ($b_status eq "insufficient" && $line eq "result: NOT AGGREGATED") {
          $b_result = "NOT_AGGREGATED";
          $phase = "after_backend";
          next;
        }
        if ($b_status eq "complete" && $line =~ /^result: PASS -- .+$/) {
          $b_result = "PASS";
          $phase = "after_backend";
          next;
        }
        if ($b_status eq "complete" && $line =~ /^result: FAIL -- ([0-9]+) claim\(s\) skipped on every known backend$/ && $1 >= 1) {
          $b_result = "FAIL";
          $b_expected = int($1);
          $phase = "backend_findings";
          next;
        }
        if ($b_status eq "partial" && $line =~ /^result: CLEAR across completed backends -- .+$/) {
          $b_result = "CLEAR";
          $phase = "after_backend";
          next;
        }
        if ($b_status eq "partial" && $line =~ /^result: POTENTIAL -- ([0-9]+) claim\(s\) skipped on every completed backend; .+$/) {
          die_malformed("malformed skip report $path:$lno: POTENTIAL count must be >= 1") unless $1 >= 1;
          $b_result = "POTENTIAL";
          $b_expected = int($1);
          $phase = "backend_findings";
          next;
        }
      }
      die_malformed("malformed skip report $path:$lno: unexpected backend metadata line");
    }

    if ($phase eq "backend_findings") {
      if ($b_result eq "FAIL" && $line =~ /^FAIL: skipped on every known backend: (.+)$/) {
        my $claim = $1;
        die_malformed("malformed skip report $path:$lno: duplicate backend FAIL claim") if $b_fail{$claim}++;
        $b_count++;
        next;
      }
      if ($b_result eq "POTENTIAL" && $line =~ /^POTENTIAL: skipped on every completed backend: (.+)$/) {
        my $claim = $1;
        die_malformed("malformed skip report $path:$lno: duplicate backend POTENTIAL claim") if $b_pot{$claim}++;
        $b_count++;
        next;
      }
      die_malformed("malformed skip report $path:$lno: backend finding count mismatch (expected $b_expected, got $b_count)")
        unless $b_count == $b_expected;
      $phase = "after_backend";
      # fall through to handle this line in after_backend
    }

    if ($phase eq "after_backend") {
      if ($line =~ /^completed boxes: .+$/) {
        $seen_comp_e = 1;
        $phase = "env_meta";
        next;
      }
      if ($line =~ /^outside the sweep: .+ -- (?:owned by .+|owner not recorded \(a swept commit predating gh-ocannl-926\))$/) {
        $phase = "outside";
        next;
      }
      die_malformed("malformed skip report $path:$lno: unexpected line after backend section");
    }

    if ($phase eq "env_meta") {
      if (!$seen_miss_e && $line =~ /^missing boxes: .+$/) {
        $seen_miss_e = 1;
        next;
      }
      if ($seen_miss_e && !defined $e_status && !$seen_unswept && !$seen_undeclared &&
          $line =~ /^unswept declared boxes \(excluded from required matrix\): .+$/) {
        $seen_unswept = 1;
        next;
      }
      if ($seen_miss_e && !defined $e_status && !$seen_undeclared &&
          $line =~ /^undeclared boxes \(their executions count, their absence does not\): .+$/) {
        $seen_undeclared = 1;
        next;
      }
      if ($seen_miss_e && !defined $e_status &&
          $line =~ /^environment status: (complete|partial|insufficient|unavailable) \(.+\)$/) {
        $e_status = $1;
        next;
      }
      if (defined $e_status && !defined $e_result) {
        if (($e_status eq "insufficient" || $e_status eq "unavailable") &&
            $line eq "environment result: NOT AGGREGATED") {
          $e_result = "NOT_AGGREGATED";
          $phase = "outside";
          next;
        }
        if ($e_status eq "complete" &&
            $line =~ /^environment result: PASS -- no claim was skipped on (every declared box|every required sweep box)$/) {
          $e_result = "PASS";
          $e_box_every = $1;
          $phase = "outside";
          next;
        }
        if ($e_status eq "complete" &&
            $line =~ /^environment result: FAIL -- ([0-9]+) claim\(s\) skipped on (every declared box|every required sweep box)$/) {
          die_malformed("malformed skip report $path:$lno: environment FAIL count must be >= 1") unless $1 >= 1;
          $e_result = "FAIL";
          $e_expected = int($1);
          $e_box_every = $2;
          $phase = "env_findings";
          next;
        }
        if ($e_status eq "partial" && $line =~ /^environment result: CLEAR across completed boxes -- .+$/) {
          $e_result = "CLEAR";
          $phase = "outside";
          next;
        }
        if ($e_status eq "partial" &&
            $line =~ /^environment result: POTENTIAL -- ([0-9]+) claim\(s\) skipped on every completed box; .+$/) {
          die_malformed("malformed skip report $path:$lno: environment POTENTIAL count must be >= 1") unless $1 >= 1;
          $e_result = "POTENTIAL";
          $e_expected = int($1);
          $phase = "env_findings";
          next;
        }
      }
      die_malformed("malformed skip report $path:$lno: unexpected environment metadata line");
    }

    if ($phase eq "env_findings") {
      if ($e_result eq "FAIL" && $line =~ /^FAIL: skipped on \Q$e_box_every\E: (.+)$/) {
        my $claim = $1;
        die_malformed("malformed skip report $path:$lno: duplicate environment FAIL claim") if $e_fail{$claim}++;
        $e_count++;
        next;
      }
      if ($e_result eq "POTENTIAL" && $line =~ /^POTENTIAL: skipped on every completed box: (.+)$/) {
        my $claim = $1;
        die_malformed("malformed skip report $path:$lno: duplicate environment POTENTIAL claim") if $e_pot{$claim}++;
        $e_count++;
        next;
      }
      die_malformed("malformed skip report $path:$lno: environment finding count mismatch (expected $e_expected, got $e_count)")
        unless $e_count == $e_expected;
      $phase = "outside";
      # fall through to handle this line in outside
    }

    if ($phase eq "outside") {
      if ($line =~ /^outside the sweep: .+ -- (?:owned by .+|owner not recorded \(a swept commit predating gh-ocannl-926\))$/) {
        next;
      }
      die_malformed("malformed skip report $path:$lno: unexpected trailing line");
    }
  }

  die_malformed("malformed skip report $path: missing backend result") unless defined $b_result;
  if ($b_result eq "FAIL" || $b_result eq "POTENTIAL") {
    die_malformed("malformed skip report $path: backend finding count mismatch (expected $b_expected, got $b_count)")
      unless $b_count == $b_expected;
  }
  if ($seen_comp_e) {
    die_malformed("malformed skip report $path: incomplete environment section") unless defined $e_result;
    if ($e_result eq "FAIL" || $e_result eq "POTENTIAL") {
      die_malformed("malformed skip report $path: environment finding count mismatch (expected $e_expected, got $e_count)")
        unless $e_count == $e_expected;
    }
  }

  return {
    b_status => $b_status,
    b_fail   => \%b_fail,
    b_pot    => \%b_pot,
    e_status => $e_status, # undef for legacy pre-environment reports
    e_fail   => \%e_fail,
    e_pot    => \%e_pot,
  };
}

sub parse_bypass_tsv {
  my ($path, $lines) = @_;
  @$lines > 0 or die_malformed("malformed bypass report $path: empty file");
  @$lines >= 3 or die_malformed("malformed bypass report $path: truncated summary");
  $lines->[0] eq "schema\t1"
    or die_malformed("malformed bypass report $path:1: expected schema 1 header");
  $lines->[1] eq "kind\tbypass-rates"
    or die_malformed("malformed bypass report $path:2: expected kind bypass-rates");

  my @rf = split(/\t/, $lines->[2], -1);
  @rf == 4 && $rf[0] eq "result"
    or die_malformed("malformed bypass report $path:3: expected result row with 4 fields");
  my ($res_kind, $unit_exp_s, $unver_exp_s) = @rf[1..3];
  ($unit_exp_s =~ /^[0-9]+$/ && $unver_exp_s =~ /^[0-9]+$/)
    or die_malformed("malformed bypass report $path:3: non-integer count in result row");
  my ($unit_exp, $unver_exp) = (int($unit_exp_s), int($unver_exp_s));

  if ($res_kind eq "NOT_AGGREGATED") {
    $unit_exp == 0 && $unver_exp == 0
      or die_malformed("malformed bypass report $path:3: inconsistent NOT_AGGREGATED counts");
  } elsif ($res_kind eq "CLEAR_NONE" || $res_kind eq "CLEAR_CHECKED") {
    $unit_exp >= 1 && $unver_exp == 0
      or die_malformed("malformed bypass report $path:3: inconsistent $res_kind counts");
  } elsif ($res_kind eq "UNVERIFIED") {
    $unit_exp >= 1 && $unver_exp >= 1
      or die_malformed("malformed bypass report $path:3: inconsistent UNVERIFIED counts");
  } else {
    die_malformed("malformed bypass report $path:3: invalid result kind '\''$res_kind'\''");
  }

  my (@unit_order, %unit_decl, %unit_state, %unit_sum_b, %unit_sum_c);
  my (%seen_unit_claim, %claim_identity, %claim_checked, %claim_unit_reach);
  my $seen_claim = 0;

  for (my $idx = 3; $idx < @$lines; $idx++) {
    my $lno = $idx + 1;
    my @f = split(/\t/, $lines->[$idx], -1);
    my $tag = $f[0];

    if ($tag eq "unit") {
      die_malformed("malformed bypass report $path:$lno: unit row after claim row") if $seen_claim;
      @f == 4 or die_malformed("malformed bypass report $path:$lno: unit row must have 4 fields");
      my ($u, $b_s, $c_s) = @f[1..3];
      ($u ne "" && $u !~ /[ \t:,\x00-\x1f\x7f]/)
        or die_malformed("malformed bypass report $path:$lno: invalid unit '\''$u'\''");
      die_malformed("malformed bypass report $path:$lno: duplicate unit '\''$u'\''")
        if exists $unit_decl{$u};
      ($b_s =~ /^[0-9]+$/ && $c_s =~ /^[0-9]+$/)
        or die_malformed("malformed bypass report $path:$lno: non-integer unit counts");
      my ($b, $c) = (int($b_s), int($c_s));
      my $r = $b + $c;
      push @unit_order, $u;
      $unit_decl{$u} = [$b, $c];
      if ($r == 0) {
        $unit_state{$u} = { kind => "inconclusive" };
      } elsif ($c == 0) {
        $unit_state{$u} = { kind => "hit", detail => "$b of $r bypassed, 0 checked" };
      } else {
        $unit_state{$u} = { kind => "cleared" };
      }
      next;
    }

    if ($tag eq "claim") {
      $seen_claim = 1;
      @f == 6 or die_malformed("malformed bypass report $path:$lno: claim row must have 6 fields");
      my ($u, $exe, $claim, $b_s, $c_s) = @f[1..5];
      exists $unit_decl{$u}
        or die_malformed("malformed bypass report $path:$lno: claim names undeclared unit '\''$u'\''");
      ($exe ne "" && $claim ne "" && $exe !~ /[\x00-\x1f\x7f]/ && $claim !~ /[\x00-\x1f\x7f]/)
        or die_malformed("malformed bypass report $path:$lno: invalid executable or claim");
      ($b_s =~ /^[0-9]+$/ && $c_s =~ /^[0-9]+$/)
        or die_malformed("malformed bypass report $path:$lno: non-integer claim counts");
      my ($b, $c) = (int($b_s), int($c_s));
      my $r = $b + $c;
      $r >= 1 or die_malformed("malformed bypass report $path:$lno: claim row must have at least 1 reach");
      my $raw_id = "$exe\0$claim";
      my $key = "$exe: $claim";
      if (exists $claim_identity{$key} && $claim_identity{$key} ne $raw_id) {
        die_malformed("malformed bypass report $path:$lno: ambiguous claim display key '\''$key'\''");
      }
      $claim_identity{$key} = $raw_id;
      die_malformed("malformed bypass report $path:$lno: duplicate claim for unit '\''$u'\''")
        if $seen_unit_claim{"$u\0$raw_id"}++;
      $unit_sum_b{$u} += $b;
      $unit_sum_c{$u} += $c;
      $claim_checked{$key} += $c;
      $claim_unit_reach{$key}{$u} = "$u $b of $r";
      next;
    }

    die_malformed("malformed bypass report $path:$lno: unknown summary record '\''$tag'\''");
  }

  scalar(@unit_order) == $unit_exp
    or die_malformed("malformed bypass report $path: unit count mismatch (expected $unit_exp, got " . scalar(@unit_order) . ")");

  for my $u (@unit_order) {
    my ($db, $dc) = @{$unit_decl{$u}};
    my $sb = $unit_sum_b{$u} // 0;
    my $sc = $unit_sum_c{$u} // 0;
    ($sb == $db && $sc == $dc)
      or die_malformed("malformed bypass report $path: unit '\''$u'\'' claim totals ($sb/$sc) mismatch declared ($db/$dc)");
  }

  my $any_reached = scalar(keys %claim_checked) > 0;
  if ($res_kind eq "NOT_AGGREGATED" || $res_kind eq "CLEAR_NONE") {
    die_malformed("malformed bypass report $path: $res_kind contradicts reached claims") if $any_reached;
  } else {
    die_malformed("malformed bypass report $path: $res_kind contradicts zero reached claims") unless $any_reached;
  }

  my (%unverified, %checked_claims);
  for my $key (keys %claim_checked) {
    if ($claim_checked{$key} == 0) {
      my @reaches = map { $claim_unit_reach{$key}{$_} } grep { exists $claim_unit_reach{$key}{$_} } @unit_order;
      $unverified{$key} = join(", ", @reaches);
    } else {
      $checked_claims{$key} = 1;
    }
  }

  scalar(keys %unverified) == $unver_exp
    or die_malformed("malformed bypass report $path: UNVERIFIED count mismatch (expected $unver_exp, got " . scalar(keys %unverified) . ")");

  return {
    res_kind           => $res_kind,
    units              => \%unit_state,
    unverified         => \%unverified,
    checked_claims     => \%checked_claims,
    has_claim_coverage => 1,
  };
}

sub parse_bypass_txt {
  my ($path, $lines) = @_;
  @$lines > 0 or die_malformed("malformed bypass report $path: empty file");

  my $phase = "header";
  my $seen_header_for = 0;
  my $units_none = 0;
  my %declared_units;
  my @declared_order;
  my %seen_units;
  my %unit_state;  # unit -> { kind => "hit"|"cleared"|"inconclusive", detail => ... }
  my $any_reached = 0;
  my $cur_unit;
  my $cur_expected_b = 0;
  my $cur_sum_b = 0;
  my ($res_kind, $u_expected, $u_count) = (undef, 0, 0);
  my %unverified; # claim -> reach_list

  my $finish_unit = sub {
    my ($ctx_lno) = @_;
    return unless defined $cur_unit;
    if ($cur_sum_b != $cur_expected_b) {
      die_malformed("malformed bypass report $path:$ctx_lno: unit $cur_unit bypassed total mismatch (expected $cur_expected_b, got $cur_sum_b)");
    }
    $cur_unit = undef;
    $cur_expected_b = 0;
    $cur_sum_b = 0;
  };

  my $lno = 0;
  for my $line (@$lines) {
    $lno++;
    if ($phase eq "header") {
      if ($line =~ /^bypass rates for [0-9a-f]+ \((?:forced|incremental) execution\)$/) {
        die_malformed("malformed bypass report $path:$lno: duplicate header") if $seen_header_for;
        $seen_header_for = 1;
        next;
      }
      if ($line eq "units: <none>") {
        $units_none = 1;
        $phase = "result_only";
        next;
      }
      if ($line =~ /^units: (.+)$/) {
        my @parts = split(/, /, $1, -1);
        @parts > 0 or die_malformed("malformed bypass report $path:$lno: empty units list");
        for my $u (@parts) {
          $u ne "" && $u !~ /[ \t:]/ or die_malformed("malformed bypass report $path:$lno: invalid unit '\''$u'\''");
          die_malformed("malformed bypass report $path:$lno: duplicate unit '\''$u'\'' in units line")
            if $declared_units{$u}++;
          push @declared_order, $u;
        }
        $phase = "units";
        next;
      }
      die_malformed("malformed bypass report $path:$lno: unexpected line before units");
    }

    if ($phase eq "result_only") {
      if ($line eq "result: NOT AGGREGATED -- no unit'\''s verdict records were supplied") {
        $res_kind = "NOT_AGGREGATED";
        $phase = "done";
        next;
      }
      die_malformed("malformed bypass report $path:$lno: expected NOT AGGREGATED after units: <none>");
    }

    if ($phase eq "units") {
      if ($line =~ /^  bypassed ([0-9]+) of ([0-9]+) \(([0-9]+)%\): (.+): (.+) \[(.+)\]$/) {
        defined $cur_unit && $cur_expected_b > 0
          or die_malformed("malformed bypass report $path:$lno: detail line outside bypassed unit");
        my ($b, $r, $p) = (int($1), int($2), int($3));
        $b >= 1 && $b <= $r or die_malformed("malformed bypass report $path:$lno: invalid bypass counts");
        my $want_p = int((200 * $b + $r) / (2 * $r));
        $p == $want_p or die_malformed("malformed bypass report $path:$lno: inconsistent percent $p% (expected $want_p%)");
        $cur_sum_b += $b;
        next;
      }

      if ($line =~ /^result: (.+)$/) {
        $finish_unit->($lno);
        for my $u (@declared_order) {
          die_malformed("malformed bypass report $path:$lno: missing summary for declared unit '\''$u'\''")
            unless $seen_units{$u};
        }
        my $rest = $1;
        if ($rest eq "CLEAR -- no hatched claim was reached") {
          die_malformed("malformed bypass report $path:$lno: CLEAR no-reached contradicts unit reaches") if $any_reached;
          $res_kind = "CLEAR_NONE";
          $phase = "done";
          next;
        }
        if ($rest eq "CLEAR -- every hatched claim reached was checked on some unit") {
          die_malformed("malformed bypass report $path:$lno: CLEAR checked contradicts zero unit reaches") unless $any_reached;
          $res_kind = "CLEAR_CHECKED";
          $phase = "done";
          next;
        }
        if ($rest =~ /^UNVERIFIED -- ([0-9]+) hatched claim\(s\) bypassed on every unit that reached them$/) {
          die_malformed("malformed bypass report $path:$lno: UNVERIFIED contradicts zero unit reaches") unless $any_reached;
          die_malformed("malformed bypass report $path:$lno: UNVERIFIED count must be >= 1") unless $1 >= 1;
          $res_kind = "UNVERIFIED";
          $u_expected = int($1);
          $phase = "unverified";
          next;
        }
        die_malformed("malformed bypass report $path:$lno: unexpected result line");
      }

      if ($line =~ /^([^ \t][^:]*): no hatched claim reached$/) {
        $finish_unit->($lno);
        my $u = $1;
        $declared_units{$u} or die_malformed("malformed bypass report $path:$lno: undeclared unit '\''$u'\''");
        die_malformed("malformed bypass report $path:$lno: duplicate unit '\''$u'\''") if $seen_units{$u}++;
        $unit_state{$u} = { kind => "inconclusive" };
        $cur_unit = $u;
        $cur_expected_b = 0;
        $cur_sum_b = 0;
        next;
      }

      if ($line =~ /^([^ \t][^:]*): ([0-9]+) of ([0-9]+) hatched claim reach\(es\) bypassed \(([0-9]+)%\), ([0-9]+) checked$/) {
        $finish_unit->($lno);
        my ($u, $b, $r, $p, $c) = ($1, int($2), int($3), int($4), int($5));
        $declared_units{$u} or die_malformed("malformed bypass report $path:$lno: undeclared unit '\''$u'\''");
        die_malformed("malformed bypass report $path:$lno: duplicate unit '\''$u'\''") if $seen_units{$u}++;
        $r >= 1 && $b + $c == $r or die_malformed("malformed bypass report $path:$lno: inconsistent unit counts for '\''$u'\''");
        my $want_p = int((200 * $b + $r) / (2 * $r));
        $p == $want_p or die_malformed("malformed bypass report $path:$lno: inconsistent percent $p% (expected $want_p%)");
        $any_reached = 1;
        if ($b == $r && $c == 0) {
          $unit_state{$u} = { kind => "hit", detail => "$b of $r bypassed, 0 checked" };
        } else {
          $unit_state{$u} = { kind => "cleared" };
        }
        $cur_unit = $u;
        $cur_expected_b = $b;
        $cur_sum_b = 0;
        next;
      }

      die_malformed("malformed bypass report $path:$lno: unexpected line in units section");
    }

    if ($phase eq "unverified") {
      if ($line =~ /^UNVERIFIED: bypassed on every unit that reached it: (.+) \(([^()]+)\)$/) {
        my ($claim, $reaches) = ($1, $2);
        $claim =~ /^.+: .+$/ or die_malformed("malformed bypass report $path:$lno: UNVERIFIED claim missing executable separator");
        my @items = split(/, /, $reaches, -1);
        @items > 0 or die_malformed("malformed bypass report $path:$lno: empty UNVERIFIED unit list");
        for my $item (@items) {
          $item =~ /^([^ \t:]+) ([0-9]+) of ([0-9]+)$/
            or die_malformed("malformed bypass report $path:$lno: malformed UNVERIFIED reach '\''$item'\''");
          my ($ru, $rb, $rr) = ($1, int($2), int($3));
          $declared_units{$ru} or die_malformed("malformed bypass report $path:$lno: UNVERIFIED names undeclared unit '\''$ru'\''");
          $rb >= 1 && $rb == $rr or die_malformed("malformed bypass report $path:$lno: UNVERIFIED reach must be all bypassed");
        }
        die_malformed("malformed bypass report $path:$lno: duplicate UNVERIFIED claim") if exists $unverified{$claim};
        $unverified{$claim} = $reaches;
        $u_count++;
        next;
      }
      die_malformed("malformed bypass report $path:$lno: unexpected line after result: UNVERIFIED");
    }

    if ($phase eq "done") {
      die_malformed("malformed bypass report $path:$lno: unexpected trailing line after result");
    }
  }

  die_malformed("malformed bypass report $path: missing result line") unless defined $res_kind;
  if ($res_kind eq "UNVERIFIED") {
    die_malformed("malformed bypass report $path: UNVERIFIED count mismatch (expected $u_expected, got $u_count)")
      unless $u_count == $u_expected;
  }

  return {
    res_kind           => $res_kind,
    units              => \%unit_state,
    unverified         => \%unverified,
    checked_claims     => {},
    has_claim_coverage => 0,
  };
}

sub parse_skip_item {
  my ($item) = @_;
  my $path = $item->{path};
  my $lines = read_lines($path);
  my $fmt = $item->{format} // detect_format($path, $lines);
  return $fmt eq "tsv" ? parse_skip_tsv($path, $lines) : parse_skip_txt($path, $lines);
}

sub parse_bypass_item {
  my ($item) = @_;
  my $path = $item->{path};
  my $lines = read_lines($path);
  my $fmt = $item->{format} // detect_format($path, $lines);
  return $fmt eq "tsv" ? parse_bypass_tsv($path, $lines) : parse_bypass_txt($path, $lines);
}

sub validate_current_stamp {
  my ($items_ref, $parser) = @_;
  return unless defined $up_to;
  for my $item (@$items_ref) {
    next unless defined $item->{stamp} && $item->{stamp} eq $up_to;
    local $CATCH_MALFORMED = 0;
    $item->{parsed} = $parser->($item);
  }
}

sub parse_family {
  my ($items_ref, $parser, $warnings_ref, $stderr_warnings_ref) = @_;
  my @parsed;
  my $valid_count = 0;
  for my $item (@$items_ref) {
    if (exists $item->{parsed}) {
      push @parsed, $item->{parsed};
      $valid_count++;
    } else {
      my $is_old = defined $up_to && defined $item->{stamp} && $item->{stamp} lt $up_to;
      if ($is_old) {
        my $parsed_item;
        my $ok = eval {
          local $CATCH_MALFORMED = 1;
          $parsed_item = $parser->($item);
          1;
        };
        if ($ok) {
          push @parsed, $parsed_item;
          $valid_count++;
        } else {
          my $err = $@;
          die $err unless ref($err) eq "MalformedReport";
          my $raw_msg = $err->{msg};
          my $path = $item->{path};
          my $stderr_msg = $raw_msg;
          $stderr_msg =~ s/^malformed /malformed historical /;
          push @$stderr_warnings_ref, sanitize_text($stderr_msg);
          my $detail = $raw_msg;
          if ($detail =~ s/^malformed (?:skip|bypass) report \Q$path\E:([0-9]+): //) {
            $detail = "line $1: $detail";
          } elsif ($detail =~ s/^malformed (?:skip|bypass) report \Q$path\E: //) {
            # $detail already holds the reason
          }
          push @$warnings_ref,
            "WARNING: malformed history " . sanitize_text($path) . " (" . sanitize_text($detail) . ")";
          push @parsed, { malformed => 1 };
        }
      } else {
        local $CATCH_MALFORMED = 0;
        push @parsed, $parser->($item);
        $valid_count++;
      }
    }
  }
  return ($valid_count, \@parsed);
}

# When --up-to STAMP is set, validate the current-stamp report in BOTH selected
# families before reading either family'\''s older history (exit 2 if malformed),
# so a malformed older skip report can never mask a malformed current bypass
# summary (or vice versa).
validate_current_stamp(\@skip_items, \&parse_skip_item);
validate_current_stamp(\@bypass_items, \&parse_bypass_item);

my (@warnings, @stderr_warnings);
my ($valid_skips, $parsed_skips_ref) =
  parse_family(\@skip_items, \&parse_skip_item, \@warnings, \@stderr_warnings);
my ($valid_bypass, $parsed_bypass_ref) =
  parse_family(\@bypass_items, \&parse_bypass_item, \@warnings, \@stderr_warnings);
my @parsed_skips  = @$parsed_skips_ref;
my @parsed_bypass = @$parsed_bypass_ref;

# Compute trailing streaks for skip-coverage dimensions.
my (%box_streak, %box_latest, %backend_streak, %backend_latest);
for my $idx (0 .. $#parsed_skips) {
  my $r = $parsed_skips[$idx];
  next if $r->{malformed};
  my $is_last = ($idx == $#parsed_skips);

  # Box (environment) dimension.
  if (defined $r->{e_status}) {
    if ($r->{e_status} eq "complete") {
      my %next_streak;
      for my $c (keys %{$r->{e_fail}}) {
        $next_streak{$c} = ($box_streak{$c} // 0) + 1;
        $box_latest{$c} = 1 if $is_last;
      }
      %box_streak = %next_streak;
    } elsif ($r->{e_status} eq "partial") {
      # Any claim NOT in POTENTIAL was evaluated on some completed box -> cleared.
      for my $c (keys %box_streak) {
        delete $box_streak{$c} unless $r->{e_pot}{$c};
      }
    }
  }

  # Backend dimension.
  if ($r->{b_status} eq "complete") {
    my %next_streak;
    for my $c (keys %{$r->{b_fail}}) {
      $next_streak{$c} = ($backend_streak{$c} // 0) + 1;
      $backend_latest{$c} = 1 if $is_last;
    }
    %backend_streak = %next_streak;
  } elsif ($r->{b_status} eq "partial") {
    for my $c (keys %backend_streak) {
      delete $backend_streak{$c} unless $r->{b_pot}{$c};
    }
  }
}

# Compute trailing streaks for bypass-rate dimensions.
my (%unit_streak, %unit_latest_detail, %unver_streak, %unver_latest_units);
for my $idx (0 .. $#parsed_bypass) {
  my $r = $parsed_bypass[$idx];
  next if $r->{malformed};
  my $is_last = ($idx == $#parsed_bypass);

  # Per-unit 100% bypass dimension.
  for my $u (keys %{$r->{units}}) {
    my $st = $r->{units}{$u};
    if ($st->{kind} eq "hit") {
      $unit_streak{$u} = ($unit_streak{$u} // 0) + 1;
      $unit_latest_detail{$u} = $st->{detail} if $is_last;
    } elsif ($st->{kind} eq "cleared") {
      delete $unit_streak{$u};
    }
  }

  # Cross-unit UNVERIFIED claim dimension.
  if ($r->{has_claim_coverage}) {
    # TSV summary records every reached claim (including 0%-bypass checked):
    # UNVERIFIED advances, checked > 0 clears, unreached/absent is inconclusive.
    for my $c (keys %{$r->{unverified}}) {
      $unver_streak{$c} = ($unver_streak{$c} // 0) + 1;
      $unver_latest_units{$c} = $r->{unverified}{$c} if $is_last;
    }
    for my $c (keys %{$r->{checked_claims}}) {
      delete $unver_streak{$c};
    }
  } else {
    # Legacy .txt report without per-claim 0%-bypass rows: CLEAR_CHECKED and
    # UNVERIFIED clear claims not listed as UNVERIFIED.
    if ($r->{res_kind} eq "UNVERIFIED") {
      my %next_streak;
      for my $c (keys %{$r->{unverified}}) {
        $next_streak{$c} = ($unver_streak{$c} // 0) + 1;
        $unver_latest_units{$c} = $r->{unverified}{$c} if $is_last;
      }
      %unver_streak = %next_streak;
    } elsif ($r->{res_kind} eq "CLEAR_CHECKED") {
      %unver_streak = ();
    }
  }
}

my @alerts;
for my $c (sort keys %box_latest) {
  my $n = $box_streak{$c} // 0;
  push @alerts, "STREAK: skipped on every box ($n consecutive sweeps): $c" if $n >= $min_streak;
}
for my $c (sort keys %backend_latest) {
  my $n = $backend_streak{$c} // 0;
  push @alerts, "STREAK: skipped on every known backend ($n consecutive sweeps): $c" if $n >= $min_streak;
}
for my $u (sort keys %unit_latest_detail) {
  my $n = $unit_streak{$u} // 0;
  push @alerts, "STREAK: unit at 100% bypass ($n consecutive sweeps): $u ($unit_latest_detail{$u})" if $n >= $min_streak;
}
for my $c (sort keys %unver_latest_units) {
  my $n = $unver_streak{$c} // 0;
  push @alerts, "STREAK: UNVERIFIED bypassed claim ($n consecutive sweeps): $c ($unver_latest_units{$c})" if $n >= $min_streak;
}

for my $w (@stderr_warnings) {
  print STDERR "sweep-streaks: $w\n";
}

write_line("min-streak: $min_streak");
write_line("skip reports: $valid_skips");
write_line("bypass reports: $valid_bypass");
if (@warnings > 0) {
  write_line("malformed historical reports: " . scalar(@warnings));
}

my $rc = 0;
my $n_valid = $valid_skips + $valid_bypass;
my $n_warn  = scalar(@warnings);
if ($n_valid == 0 && $n_warn == 0) {
  write_line("result: NOT CHECKED -- no skip or bypass reports supplied");
} elsif ($n_valid == 0) {
  write_line("result: NOT CHECKED -- no valid reports ($n_warn malformed historical report(s))");
  $rc = 3;
} elsif (@alerts == 0 && $n_warn == 0) {
  write_line("result: CLEAR -- no streak reached $min_streak consecutive sweeps");
} elsif (@alerts == 0) {
  write_line("result: CLEAR WITH WARNINGS -- no streak reached $min_streak consecutive sweeps ($n_warn malformed historical report(s) treated as inconclusive)");
  $rc = 3;
} else {
  my $warn_suffix = $n_warn > 0 ? " ($n_warn malformed historical report(s) treated as inconclusive)" : "";
  write_line("result: ALERT -- " . scalar(@alerts) . " streak(s) reached $min_streak consecutive sweeps$warn_suffix");
  for my $a (@alerts) {
    write_line($a);
  }
  $rc = 1;
}

for my $w (@warnings) {
  write_line($w);
}

close(STDOUT) or die_input("cannot write report");
exit $rc;
' -- "$@"
