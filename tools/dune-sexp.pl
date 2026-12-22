# Shared Perl reader for Dune-printed s-expressions (`dune describe ...`,
# `dune rules`, etc.), used by tools/affected-tests.sh and
# tools/test-comment-only-check.sh (compiled under `perl -c` by
# @test/operations/scans).
#
# Dialect (closed allowlist, fail-closed):
#   - Whitespace (`\s+`), balanced `(` / `)`, unquoted atoms (`[^\s()"]+`),
#     and double-quoted strings (`"..."`).
#   - Quoted-string escapes: `\\`, `\"`, `\'`, `\%`, `\n`, `\r`, `\t`, `\b`,
#     3-digit decimal `\DDD` (000..255, matching Dune's OCaml lexer and
#     tools/dune_sexp.py), and 2-digit hex `\xHH`.
#   - Unknown escapes, truncated numeric/hex escapes, decimal escapes > 255,
#     unterminated strings, and unbalanced parentheses fail closed with byte
#     offsets and surrounding-context snippets.
#   - Deliberately NOT covered (owned by Dune source parsers such as
#     affected-tests.sh's `parse_dune`): `;` end-of-line comments, `"\|` /
#     `"\>` multiline block strings, and `\<newline>` line continuations,
#     which Dune's s-expression printer never emits.
#
# API (exported into the caller via `DuneSexp->import()`):
#   around($s, $pos)          120-byte window around $pos with `\n` escaped
#   parse_sexp($s, $what [, $at])
#                             parse top-level forms; if $at is an arrayref,
#                             push each top-level item's start byte offset
#   pair($entry, $what)       unpack a 2-element list whose head is an atom
#   atom($val, $what)         check and return a defined non-ref scalar
#
# Error reporting: calls the configured handler (defaults to `die "$msg\n"`).
# Callers with their own refusal handler (e.g., affected-tests.sh's `fail`)
# call `DuneSexp::set_fail(\&fail)`.

package DuneSexp;
use strict;
use warnings;
use Exporter 'import';

our @EXPORT = qw(around parse_sexp pair atom);
my $FAIL = sub { die "$_[0]\n" };

sub set_fail {
  $FAIL = $_[0];
}

sub _fail {
  $FAIL->($_[0]);
}

sub around {
  my ($s, $p) = @_;
  my $from = $p > 60 ? $p - 60 : 0;
  (substr($s, $from, 120) =~ s/\n/\\n/gr);
}

sub _decode_quoted {
  my ($s, $raw, $str_start, $what) = @_;
  my $out = "";
  pos($raw) = 0;
  while (pos($raw) < length $raw) {
    if ($raw =~ /\G([^\\]+)/gc) {
      $out .= $1;
      next;
    }
    my $esc_pos = $str_start + pos($raw);
    if ($raw =~ /\G\\([\\"'%nrtb])/gc) {
      my $e = $1;
      $out .= $e eq "n" ? "\n"
            : $e eq "r" ? "\r"
            : $e eq "t" ? "\t"
            : $e eq "b" ? "\b"
            : $e;
      next;
    }
    if ($raw =~ /\G\\([0-9]{3})/gc) {
      my $code = 0 + $1;
      $code <= 255
        or _fail("out-of-range decimal escape \\$1 in $what at byte $esc_pos: ..." . around($s, $esc_pos) . "...");
      $out .= chr($code);
      next;
    }
    if ($raw =~ /\G\\x([0-9a-fA-F]{2})/gc) {
      $out .= chr(hex($1));
      next;
    }
    _fail("invalid escape sequence in $what at byte $esc_pos: ..." . around($s, $esc_pos) . "...");
  }
  return $out;
}

sub parse_sexp {
  my ($s, $what, $at) = @_;
  my @stack = ([]);
  pos($s) = 0;
  while (pos($s) < length $s) {
    if ($s =~ /\G\s+/gc) { next }
    my $tok_pos = pos($s);
    push @$at, $tok_pos if $at && @stack == 1;
    if ($s =~ /\G\(/gc) { push @stack, []; next }
    if ($s =~ /\G\)/gc) {
      @stack > 1
        or _fail("unbalanced output from $what at byte " . (pos($s) - 1) . ": ..." . around($s, pos($s) - 1) . "...");
      my $l = pop @stack;
      push @{$stack[-1]}, $l;
      next;
    }
    if ($s =~ /\G"((?:[^"\\]++|\\.)*+)"/gcs) {
      push @{$stack[-1]}, _decode_quoted($s, $1, $tok_pos + 1, $what);
      next;
    }
    if ($s =~ /\G([^\s()"]+)/gc) { push @{$stack[-1]}, $1; next }
    _fail("unreadable output from $what at byte " . pos($s) . ": ..." . around($s, pos($s)) . "...");
  }
  @stack == 1
    or _fail("unbalanced output from $what (" . (@stack - 1) . " list(s) left open) at byte " . length($s) . ": ..." . around($s, length($s)) . "...");
  return $stack[0];
}

sub atom {
  my ($v, $what) = @_;
  defined $v && !ref $v or _fail("expected an atom in $what");
  return $v;
}

sub pair {
  my ($e, $what) = @_;
  ref $e && @$e == 2 && !ref $e->[0] or _fail("unexpected entry in $what");
  return @$e;
}

1;
