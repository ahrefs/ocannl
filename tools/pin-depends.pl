# Shared Perl reader for the `pin-depends` field of an opam file: tools/switch-floors.pl compares
# the pins with the active switch, tools/affected-tests.sh compares them across a change
# (gh-ocannl-3208).
#
# Read (closed): one top-level `pin-depends:` whose value is a list of pairs,
#   [ ["NAME.VERSION" "git+https://HOST/PATH#REF"] ... ]
#   with `#` comments outside strings, no escape inside one, and REF
#     - a commit, 40 lower-case hexadecimal digits, or
#     - a version tag, dotted numbers with an optional `v` before them.
#   A pair whose second string is anything else (another scheme, a branch, no REF, a user part, a
#   query) still names its package: it comes back with no `ref`.
#   Any other value of the field, and a second field, is not read at all.
#
# API (exported into the caller via `PinDepends->import()`):
#   read_pins($text)   (undef, WHY) when the field is not read; else ([PIN...]), empty with no
#                      field. PIN: { name, id, ref, commit }: `id` the version and the second
#                      string as written, equal for two pins that say the same (it may hold a
#                      credential, so for comparing and never for printing); `ref` undef, or REF;
#                      `commit` true when REF is a commit.
package PinDepends;
use strict;
use warnings;
use Exporter 'import';

our @EXPORT = qw(read_pins);

sub read_pins {
  my ($text) = @_;
  my ($depth, @fields, @tokens) = (0);
  pos($text) = 0;
  while (pos($text) < length $text) {
    next if $text =~ /\G(?:\s+|#[^\n]*)/gc;
    if ($text =~ /\G"""/gc) {
      $text =~ /\G.*?"""/gcs or return (undef, "an unterminated string");
      push @tokens, "?";
    }
    elsif ($text =~ /\G"((?:[^"\\]|\\.)*)"/gcs) { push @tokens, \"$1" }
    elsif ($text =~ /\G([\[\]{}()])/gc) { push @tokens, $1 }
    elsif ($text =~ /\G([\w+-]+)\s*:(?!=)/gc) { push @tokens, "$1:" }
    elsif ($text =~ /\G(?:[\w+-]+|.)/gcs) { push @tokens, "?" }
  }
  for my $i (0 .. $#tokens) {
    my $t = $tokens[$i];
    next if ref $t;
    if ($t =~ /\A[\[{(]\z/) { $depth++ }
    elsif ($t =~ /\A[\]})]\z/) { $depth-- }
    elsif ($t eq "pin-depends:" && !$depth) { push @fields, $i }
  }
  return ([]) unless @fields;
  return (undef, "more than one pin-depends field") if @fields > 1;
  my $i = $fields[0] + 1;
  my $is = sub { defined $tokens[$i] && !ref $tokens[$i] && $tokens[$i] eq $_[0] };
  my $other = "a pin-depends value that is not a list of pairs of strings";
  $is->("[") or return (undef, $other);
  $i++;
  my @pins;
  while (!$is->("]")) {
    $is->("[") && ref $tokens[$i + 1] && ref $tokens[$i + 2] or return (undef, $other);
    my ($package, $source) = map { $$_ } @tokens[$i + 1, $i + 2];
    $i += 3;
    $is->("]") && $package =~ /\A([\w+-]+)\.(.+)\z/s or return (undef, $other);
    my ($name, $version) = ($1, $2);
    $i++;
    my ($ref) = $source =~ m{\Agit\+https://[^\s\@?#\\]+#([0-9a-f]{40}|v?[0-9]+(?:\.[0-9]+)+)\z};
    push @pins, { name => $name, id => "$version $source", ref => $ref, commit => ($ref // "") =~ /\A[0-9a-f]{40}\z/ ? 1 : 0 };
  }
  return (\@pins);
}

1;
