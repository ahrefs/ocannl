# Compare the version floors a tree declares with what the active opam switch has, so that a
# switch that lags them is named before a build meets it as a compile error (gh-ocannl-2611).
#
#   perl tools/switch-floors.pl TREE     # TREE: the directory holding the dune-project to read
#
# Callers: tools/merge-build-check.sh (on the merged tree), tools/test-run.sh (`affected`, which
# `prepush` asks) and scripts/setup-ocaml-env.sh. It reads files only: no opam or dune process,
# and nothing is written. Everything it prints goes to stderr.
#
# Exit status: 1 when a package lags or a required one is absent, each named on its own line;
# 2 a usage error; else 0. A 0 is no claim that every floor is met: what could not be compared is
# listed, and the build stays the judge of it.
#
# Floors read (closed), from the `(package ...)` stanzas of TREE/dune-project:
#   - `(depends ...)` and `(depopts ...)` entries `(NAME (>= V))`, alone or under `(and ...)`;
#   - `(conflicts ...)` entries `(NAME (< V))`, alone or under `(and ...)` with filters: the same
#     floor for a package that may be absent. A conflict of two bounds or more excludes an
#     interval, which is no floor, and is unread;
#   - `(lang dune V)`, for a `dune` the switch holds.
#   The highest floor of a package counts. `(< V)`, `(<= V)` and `(<> V)` in a dependency, and
#   `(> V)` and `(>= V)` in a conflict, are no floors: a switch that is too NEW is not looked for.
#   A dependency applies as a build of this repository with its tests needs it: `:with-test`
#   holds, `:with-doc` and `:with-dev-setup` do not (setup-ocaml-env.sh and fmt-check.sh name a
#   wrong ocamlformat themselves), `(= :os NAME)` is this host's, `and`/`or` combine them, and a
#   conjunct that does not hold makes the dependency not apply.
#   Any other spelling is printed as unread. A package is required when a `depends` entry that
#   applies names it, whichever declaration its floor comes from; an unread entry requires
#   nothing. `dune` is never reported absent: it may come from outside the switch. The packages the tree itself defines are skipped, and
#   the generated *.opam files are not read.
#
# What the switch has, in this order:
#   - a package found in a directory of OCAMLPATH ahead of the switch's own is what dune will link
#     (the scratch prefix of build-and-test.md's dependency-candidate recipe): not compared;
#   - else the version opam's switch-state records as installed, when it starts with a digit
#     (after an optional `v`), in opam's own version order;
#   - else (`dev`) the ref the installed package was fetched at, when it is a dotted number such
#     as `#0.8.0`;
#   - else, a branch or a commit: accepted, and listed as not compared. The version in the
#     installed META is deliberately not used: `dune subst` writes `git describe` there, a bare
#     hash or a count from an old tag.
# The active switch is the one whose bin/ holds the `ocamlc` PATH finds, else OPAM_SWITCH_PREFIX.
# With neither, nothing is compared, and a line says so.
use strict;
use warnings;
use File::Basename qw(basename dirname);
use File::Spec;

require(File::Spec->rel2abs(dirname(__FILE__)) . "/dune-sexp.pl");
DuneSexp->import();

my $me = "switch-floors";
my $note = "docs/agent-notes/build-and-test.md#a-switch-that-lags-the-trees-version-floors";
sub say_err { print STDERR "$me: $_[0]\n" }

sub slurp {
  my ($path) = @_;
  open my $fh, "<", $path or return undef;
  local $/;
  my $text = <$fh>;
  return $text;
}

# opam's order (Debian's): digit runs by value, the rest by character, `~` before the end of the
# string, letters before other characters.
sub char_rank {
  my ($c) = @_;
  return 0 if $c eq "";
  return -1 if $c eq "~";
  return $c =~ /[A-Za-z]/ ? ord $c : ord($c) + 256;
}
sub version_cmp {
  my ($x, $y) = @_;
  while ($x ne "" || $y ne "") {
    $x =~ s/\A([^0-9]*)//; my $xs = $1;
    $y =~ s/\A([^0-9]*)//; my $ys = $1;
    while ($xs ne "" || $ys ne "") {
      my $c = char_rank(substr $xs, 0, 1) <=> char_rank(substr $ys, 0, 1);
      return $c if $c;
      $xs = substr $xs, 1 if $xs ne "";
      $ys = substr $ys, 1 if $ys ne "";
    }
    $x =~ s/\A0*([0-9]*)//; my $xn = $1;
    $y =~ s/\A0*([0-9]*)//; my $yn = $1;
    my $c = length $xn <=> length $yn || $xn cmp $yn;
    return $c if $c;
  }
  return 0;
}

# How many version bounds a constraint holds, filters left out.
sub bounds {
  my ($f) = @_;
  return 0 if !ref $f || defined filter_value($f);
  return 1 if $f->[0] ne "and";
  my $count = 0;
  $count += bounds($_) for @$f[1 .. $#$f];
  return $count;
}

sub show { my ($e) = @_; ref $e ? "(" . join(" ", map { show($_) } @$e) . ")" : $e }

my $os = $^O eq "darwin" ? "macos" : $^O =~ /\A(?:msys|cygwin|MSWin32)\z/ ? "win32" : $^O;
my %filter = (":with-test" => 1, ":with-doc" => 0, ":with-dev-setup" => 0);

# filter_value FORM: 1 or 0 for a filter on this host, undef for anything else.
sub filter_value {
  my ($f) = @_;
  return $filter{$f} if !ref $f;
  my ($op, @args) = @$f;
  return undef if !defined $op || ref $op || !@args;
  return $args[1] eq $os ? 1 : 0 if $op eq "=" && @args == 2 && !ref $args[1] && $args[0] eq ":os";
  return undef unless $op eq "and" || $op eq "or";
  my @values = map { filter_value($_) } @args;
  return undef if grep { !defined } @values;
  my $true = grep { $_ } @values;
  return $op eq "and" ? ($true == @values ? 1 : 0) : ($true ? 1 : 0);
}
# constraint FORM FLOOR_OP: (applies, floors...) of a dependency's constraint, or () when it is
# spelled a way the header does not list.
sub constraint {
  my ($f, $floor_op) = @_;
  my $value = filter_value($f);
  return ($value) if defined $value;
  return () if !ref $f || !@$f || ref $f->[0];
  my ($op, @args) = @$f;
  if ($op eq "and") {
    my ($unread, @floors) = (0);
    for my $arg (@args) {
      my ($applies, @more) = constraint($arg, $floor_op);
      if (!defined $applies) { $unread = 1; next }
      return (0) unless $applies;    # does not apply, whatever the other conjuncts say
      push @floors, @more;
    }
    return $unread ? () : (1, @floors);
  }
  return () if @args != 1 || ref $args[0] || $args[0] =~ /\A:/;
  return (1, $args[0]) if $op eq $floor_op;
  return (1) if grep { $op eq $_ } $floor_op eq ">=" ? qw(< <= <>) : qw(> >=);
  return ();
}

@ARGV == 1 && $ARGV[0] !~ /\A-/ or do { print STDERR "usage: perl tools/switch-floors.pl TREE\n"; exit 2 };
my $project = "$ARGV[0]/dune-project";
my $text = slurp($project);
defined $text or do { say_err("cannot read $project, so no version floor was compared"); exit 0 };
# DuneSexp reads what dune prints, which has no comments.
$text =~ s/("(?:[^"\\]|\\.)*")|;[^\n]*/defined $1 ? $1 : ""/gse;
my $forms = eval { parse_sexp($text, $project) };
$forms or do { chomp(my $why = $@); say_err("no version floor was compared: $why"); exit 0 };

my (%floor, %required, %local, @unread);
sub add_floor {
  my ($name, $version) = @_;
  $floor{$name} = $version if !defined $floor{$name} || version_cmp($version, $floor{$name}) > 0;
}
my @packages;
for my $form (@$forms) {
  next unless ref $form && @$form && !ref $form->[0];
  push @packages, $form if $form->[0] eq "package";
  add_floor("dune", $form->[2])
    if $form->[0] eq "lang" && @$form == 3 && !ref $form->[1] && $form->[1] eq "dune" && !ref $form->[2];
}
for my $package (@packages) {
  for my $field (@$package) {
    $local{$field->[1]} = 1 if ref $field && @$field == 2 && !ref $field->[0] && $field->[0] eq "name";
  }
}
for my $package (@packages) {
  for my $field (@$package) {
    next unless ref $field && @$field && !ref $field->[0] && $field->[0] =~ /\A(?:depends|depopts|conflicts)\z/;
    my ($kind, @entries) = @$field;
    for my $entry (@entries) {
      if (!ref $entry) { $required{$entry} = 1 if $kind eq "depends"; next }
      my ($name, @formula) = @$entry;
      next if defined $name && !ref $name && $local{$name};
      my ($applies, @floors) = @formula == 1 && !ref $name
        ? constraint($formula[0], $kind eq "conflicts" ? "<" : ">=") : ();
      undef $applies if $applies && $kind eq "conflicts" && @floors && bounds($formula[0]) > 1;
      if (!defined $applies) { push @unread, show($entry); next }
      next unless $applies;
      $required{$name} = 1 if $kind eq "depends";
      add_floor($name, $_) for @floors;
    }
  }
}
my %seen;
@unread = grep { !$seen{$_}++ } @unread;
say_err("unread in dune-project, so not compared: " . join(", ", @unread)) if @unread;
exit 0 unless %floor;

sub is_switch { defined $_[0] && $_[0] ne "" && -f "$_[0]/.opam-switch/switch-state" }
my $prefix;
for my $dir (split /:/, $ENV{PATH} // "") {
  next unless $dir ne "" && (-x "$dir/ocamlc" || -x "$dir/ocamlc.exe");
  $prefix = dirname($dir);
  last;
}
$prefix = $ENV{OPAM_SWITCH_PREFIX} unless is_switch($prefix);
my $state = is_switch($prefix) ? slurp("$prefix/.opam-switch/switch-state") : undef;
my ($installed) = defined $state ? $state =~ /^installed:\s*\[(.*?)\]/ms : ();
defined $installed or do {
  say_err("no opam switch with a readable switch-state is active, so no version floor was compared");
  exit 0;
};
my %have = map { /\A([^.]+)\.(.+)\z/s ? ($1 => $2) : () } $installed =~ /"([^"]*)"/g;
my $switch = basename($prefix) eq "_opam" ? $prefix : basename($prefix);

# Windows separates OCAMLPATH with `;`, since its paths hold a `:`.
my $path_sep = $os eq "win32" && ($ENV{OCAMLPATH} // "") =~ /;|\A[A-Za-z]:[\\\/]/ ? qr/;/ : qr/:/;
sub same_dir {
  my @a = stat $_[0] or return 0;
  my @b = stat $_[1] or return 0;
  return $a[0] == $b[0] && $a[1] == $b[1];
}
my @ahead;
for my $dir (split $path_sep, $ENV{OCAMLPATH} // "") {
  next if $dir eq "";
  last if same_dir($dir, "$prefix/lib");
  push @ahead, $dir;
}
sub overriding_dir {
  my ($name) = @_;
  for my $dir (@ahead) {
    return $dir if grep { -f "$dir/$_" } "$name/META", "$name/dune-package", "META.$name";
  }
  return undef;
}
# The source the INSTALLED package was built from; `opam pin list` names a later pin as well.
sub source_of {
  my ($name) = @_;
  my $opam = slurp("$prefix/.opam-switch/packages/$name.$have{$name}/opam") // "";
  my ($url) = $opam =~ /^url\s*\{(.*?)^\}/ms or return undef;
  my ($src) = $url =~ /^\s*(?:src|git|http|archive):\s*"([^"]*)"/m or return undef;
  # Never print a credential: neither the user part nor a query.
  $src =~ s{//[^/@]*@}{//};
  $src =~ s{\?[^#]*}{};
  return $src;
}

my (@absent, @unsettled, $lag);
for my $name (sort keys %floor) {
  my $need = $floor{$name};
  my $dir = overriding_dir($name);
  if (defined $dir) { push @unsettled, "$name (>= $need) from OCAMLPATH $dir"; next }
  if (!defined $have{$name}) { push @absent, "$name (>= $need)" if $required{$name} && $name ne "dune"; next }
  my $version = $have{$name};
  my $source = $version =~ /\Av?[0-9]/ ? undef : source_of($name);
  my ($compared, $floor) = ($version, $need);
  if ($version !~ /\Av?[0-9]/) {
    my ($tag) = ($source // "") =~ /#v?([0-9]+(?:\.[0-9]+)+)\z/;
    if (!defined $tag) {
      push @unsettled, "$name (>= $need) at $version" . (defined $source ? " from $source" : "");
      next;
    }
    ($compared, $floor) = ($tag, $need =~ s/\Av//r);
  }
  next if version_cmp($compared, $floor) >= 0;
  $lag = 1;
  say_err("$name: switch $switch has $compared" . (defined $source ? " ($version from $source)" : "") .
    ", this tree needs >= $need; update the switch first: $note");
}
say_err("accepted without a version to compare: " . join(", ", @unsettled)) if @unsettled;
say_err("switch $switch lacks, and this tree needs: " . join(", ", @absent) .
  "; install them first: $note") if @absent;
exit($lag || @absent ? 1 : 0);
