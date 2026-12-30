# Compare the version floors and the pins a tree declares with what the active opam switch has, so
# that a switch that lags them is named before a build meets it as a compile error
# (gh-ocannl-2611) or a test as a failure (gh-ocannl-3208).
#
#   perl tools/switch-floors.pl TREE     # TREE: the directory holding the dune-project to read
#
# Callers: tools/merge-build-check.sh (on the merged tree), tools/test-run.sh (`affected`, which
# `prepush` asks), scripts/setup-ocaml-env.sh and tools/sweep.sh (on each box, before its first
# build). It reads files, and asks git about the sources opam keeps: no opam or dune process, no
# network, and nothing is written. Everything it prints goes to stderr. The sweep tells a refusal
# from a check that broke by `this tree needs`, which every refusing line and no note says, and a
# run with nothing to compare by `no version floor was compared`.
#
# Exit status: 1 when a package lags or a required one is absent, each named on its own line;
# 2 a usage error; else 0. A 0 is no claim that every floor and pin is met: what could not be
# compared is listed, and the build stays the judge of it.
#
# Floors read (closed), from the `(package ...)` stanzas of TREE/dune-project:
#   - `(depends ...)` and `(depopts ...)` entries `(NAME (>= V))`, alone or under `(and ...)`;
#   - `(lang dune V)`, for a `dune` the switch holds.
#   The highest floor of a package counts. `(< V)`, `(<= V)` and `(<> V)` are no floors: a switch
#   that is too NEW is not looked for.
#   No floor is taken from `(conflicts ...)`. An entry there is passed over only when it is exactly
#   `(NAME (< V))` and V is the floor read for NAME, wherever the two stand in the file; every
#   other entry is printed as unread.
#   A dependency applies as a build of this repository with its tests needs it: `:with-test`
#   holds, `:with-doc` and `:with-dev-setup` do not (setup-ocaml-env.sh and fmt-check.sh name a
#   wrong ocamlformat themselves), `(= :os NAME)` is this host's, `and`/`or` combine them, and a
#   conjunct that does not hold makes the dependency not apply.
#   Any other spelling is printed as unread. A package is required when a `depends` entry that
#   applies names it, whichever declaration its floor comes from; an unread entry requires
#   nothing. `dune` is never reported absent: it may come from outside the switch. Dependencies on
#   the packages the tree itself defines are skipped, and the generated *.opam files are not read.
#
# What the switch has, in this order:
#   - a package found in a directory of OCAMLPATH ahead of the switch's own is what dune will link
#     (the scratch prefix of build-and-test.md's dependency-candidate recipe): not compared;
#   - else the version opam's switch-state records as installed, when it starts with a digit
#     (after an optional `v`), in opam's own version order;
#   - else (`dev`) the ref the installed package was fetched at, when it is a dotted number such
#     as `#0.8.0`;
#   - else (a branch or a commit) the version the installed source states, below;
#   - else accepted, and listed as not compared. The version in the installed META is deliberately
#     not taken for the package's: `dune subst` writes `git describe` there, a bare hash or a count
#     from an old tag.
#
# Pins read (closed): the entries tools/pin-depends.pl reads in TREE/*.opam.template. A package two
# templates pin differently is reported and not compared, and so is a pin of another form.
#
# The installed source of a package built from git (closed), one opam records as `dev` or, where the
# package's own opam file states a version, one whose source is `git+...`. Every `version` in PREFIX/lib/NAME/META has to
# be the same one, V, which `dune subst` wrote there when the package was built. The commit is
#   - the one V names, when V is an abbreviated hash or ends in `-gHASH`; or
#   - the HEAD of opam's clone, when V is a tag of that commit.
#   The clone is PREFIX/.opam-switch/sources/NAME. Its HEAD alone says nothing about what is
#   installed, and neither does `opam pin list`: both move without a build.
#   The version the source states is the `(version ...)` of dune-project AT that commit.
#   Anything else (no META, a `-dirty` V, no clone, no git) is "cannot tell".
#
# How the two compare. A clone that is not shallow holds the whole history of each of its commits,
# so a pinned commit it lacks is one the installed source was built without. That is the usual
# state of an old package: its clone was fetched before the pinned commit was made.
#   - the installed commit is the pinned one, or contains it: a note, since a switch is normally
#     a merge ahead;
#   - it does not contain it: a lag, also where upstream rewrote its history;
#   - a pin to a tag the clone has is a pin to the tag's commit. With any other tag, the stated
#     version, or where none was read the one opam records, is a lag below it. A tag that only
#     extends that version, 0.9.0.1 for 0.9.0, is no evidence: the packages are tagged so with
#     their dune-project unchanged;
#   - cannot tell, and a release where a commit is pinned: a note.
#
# The active switch is the one whose bin/ holds the `ocamlc` PATH finds, else OPAM_SWITCH_PREFIX.
# With neither, nothing is compared, and a line says so.
use strict;
use warnings;
use File::Basename qw(basename dirname);
use File::Spec;

my $tools = File::Spec->rel2abs(dirname(__FILE__));
require "$tools/dune-sexp.pl";
DuneSexp->import();
require "$tools/pin-depends.pl";
PinDepends->import();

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
# constraint FORM: (applies, floors...) of a dependency's constraint, or () when it is
# spelled a way the header does not list.
sub constraint {
  my ($f) = @_;
  my $value = filter_value($f);
  return ($value) if defined $value;
  return () if !ref $f || !@$f || ref $f->[0];
  my ($op, @args) = @$f;
  if ($op eq "and") {
    my ($unread, @floors) = (0);
    for my $arg (@args) {
      my ($applies, @more) = constraint($arg);
      if (!defined $applies) { $unread = 1; next }
      return (0) unless $applies;    # does not apply, whatever the other conjuncts say
      push @floors, @more;
    }
    return $unread ? () : (1, @floors);
  }
  return () if @args != 1 || ref $args[0] || $args[0] =~ /\A:/;
  return (1, $args[0]) if $op eq ">=";
  return (1) if grep { $op eq $_ } qw(< <= <>);
  return ();
}

@ARGV == 1 && $ARGV[0] !~ /\A-/ or do { print STDERR "usage: perl tools/switch-floors.pl TREE\n"; exit 2 };
my $project = "$ARGV[0]/dune-project";
my $text = slurp($project);
defined $text or do { say_err("cannot read $project, so no version floor was compared"); exit 0 };
sub parse_project {   # TEXT WHAT: the forms of a dune-project; dies on one that does not parse
  my ($text, $what) = @_;
  # DuneSexp reads what dune prints, which has no comments.
  $text =~ s/("(?:[^"\\]|\\.)*")|;[^\n]*/defined $1 ? $1 : ""/gse;
  return parse_sexp($text, $what);
}
my $forms = eval { parse_project($text, $project) };
$forms or do { chomp(my $why = $@); say_err("no version floor was compared: $why"); exit 0 };

my (%floor, %required, %local, @conflicts, @unread);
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
    if ($kind eq "conflicts") { push @conflicts, @entries; next }
    for my $entry (@entries) {
      if (!ref $entry) { $required{$entry} = 1 if $kind eq "depends"; next }
      my ($name, @formula) = @$entry;
      next if defined $name && !ref $name && $local{$name};
      my ($applies, @floors) = @formula == 1 && !ref $name ? constraint($formula[0]) : ();
      if (!defined $applies) { push @unread, show($entry); next }
      next unless $applies;
      $required{$name} = 1 if $kind eq "depends";
      add_floor($name, $_) for @floors;
    }
  }
}
# Read last, when every floor is known, so the order of the fields does not matter.
for my $entry (@conflicts) {
  my $restated = ref $entry && @$entry == 2 && !ref $entry->[0] && ref $entry->[1] ? $floor{$entry->[0]} : undef;
  push @unread, "conflicts " . show($entry)
    unless defined $restated && show($entry->[1]) eq "(< $restated)";
}
my %seen;
@unread = grep { !$seen{$_}++ } @unread;
say_err("unread in dune-project, so not compared: " . join(", ", @unread)) if @unread;
my @templates;
if (opendir my $dh, $ARGV[0]) { @templates = grep { /\A[^.].*\.opam\.template\z/ } sort readdir $dh }
my %pin;   # name -> its pin, or undef where it is not compared
for my $file (@templates) {
  my ($pins, $why) = read_pins(slurp("$ARGV[0]/$file") // "");
  $pins or do { say_err("the pins of $file are unread, so not compared: $why"); next };
  push @{$pin{$_->{name}}{$_->{id}}}, $_ for @$pins;
}
for my $name (sort keys %pin) {
  my ($p, $other) = map { $_->[0] } values %{$pin{$name}};
  $pin{$name} = !$other && defined $p->{ref} ? $p : undef;
  say_err("the templates pin $name " . ($other ? "differently" : "to something else than a commit or a version tag")
    . ", so the pin is not compared") unless defined $pin{$name};
}
exit 0 unless %floor || %pin;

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

# git CLONE ARG...: (exit status, output). Asked of that clone alone, whatever repository the
# caller's GIT_* variables name, and never of a remote.
sub git {
  my ($clone, @args) = @_;
  local %ENV = map { /\AGIT_/ ? () : ($_ => $ENV{$_}) } keys %ENV;
  @ENV{qw(GIT_OPTIONAL_LOCKS GIT_NO_LAZY_FETCH GIT_NO_REPLACE_OBJECTS GIT_TERMINAL_PROMPT)} = (0, 1, 1, 0);
  my $pid = open my $fh, "-|";
  defined $pid or return (127, "");
  if (!$pid) {
    open STDERR, ">", File::Spec->devnull;
    { no warnings "exec"; exec "git", "--git-dir=$clone/.git", @args }
    require POSIX;
    POSIX::_exit(127);
  }
  my $out = do { local $/; <$fh> } // "";
  close $fh;
  chomp $out;
  return ($? >> 8 || ($? ? 128 : 0), $out);
}
sub commit_of {   # CLONE REV: the full commit REV names there, or undef
  my ($clone, $rev) = @_;
  my ($rc, $out) = git($clone, qw(rev-parse --verify -q --end-of-options), "$rev^{commit}");
  return $rc == 0 && $out =~ /\A[0-9a-f]{40}\z/ ? $out : undef;
}
sub short { substr $_[0], 0, 7 }
# What the installed package was built from: { clone, commit (maybe abbreviated), full, stated }, as
# much of it as the header's rules establish, and `why` when there is no commit. The caller adds
# `recorded`, the version opam has for it, which is not what the source states.
sub built_from {
  my ($name) = @_;
  my %meta = map { $_ => 1 } (slurp("$prefix/lib/$name/META") // "") =~ /^\s*version\s*=\s*"([^"]*)"/mg;
  my ($v) = keys %meta;
  return { why => "its META states " . (%meta ? "several versions" : "no version") } unless keys %meta == 1;
  my $clone = "$prefix/.opam-switch/sources/$name";
  $clone = undef unless -d "$clone/.git";
  my ($hash) = $v =~ /(?:\A|-g)([0-9a-f]{7,40})\z/;
  my %b = (clone => $clone, commit => $hash);
  if (defined $clone && defined $hash) { $b{full} = commit_of($clone, $hash) }
  elsif (defined $clone && $v =~ /\Av?[0-9]+(?:\.[0-9]+)*\z/) {
    my $head = commit_of($clone, "HEAD");
    $b{commit} = $b{full} = $head
      if defined $head && grep { defined && $_ eq $head } map { commit_of($clone, "refs/tags/$_") } $v, "v$v";
  }
  $b{why} = "its META version $v names no commit" . (defined $clone ? "" : ", and opam keeps no clone of it")
    unless defined $b{commit};
  if (defined $b{full}) {
    my ($rc, $project) = git($clone, "show", "$b{full}:dune-project");
    my $forms = $rc == 0 ? eval { parse_project($project, "dune-project of $name") } : undef;
    my @stated = map { $_->[1] } grep { ref $_ && @$_ == 2 && !ref $_->[0] && $_->[0] eq "version" && !ref $_->[1] } @{$forms // []};
    $b{stated} = $stated[0] if @stated == 1 && $stated[0] =~ /\Av?[0-9]/;
  }
  return \%b;
}
# compare_pin PIN BUILT: ("lag" or "note", what the installed source is beside the pin).
sub compare_pin {
  my ($p, $b) = @_;
  my $ref = $p->{commit} ? short($p->{ref}) : $p->{ref};
  my $commit = $b->{commit};
  my $at = defined $commit ? short($commit) : undef;
  # An abbreviation was unique when the package was built, not for ever: it stands for the pinned
  # commit only where no clone is kept to read it in.
  return ("note", "$at, at the pin") if $p->{commit}
    && (defined $b->{full} ? $b->{full} eq $p->{ref} : defined $commit && !defined $b->{clone} && index($p->{ref}, $commit) == 0);
  my $want = $p->{commit} ? $p->{ref} : undef;
  if (defined $b->{full}) {
    ($want) = grep { defined } map { commit_of($b->{clone}, $_) } "refs/tags/$p->{ref}", "refs/remotes/opam-ref-$p->{ref}"
      unless $p->{commit};
    my $pinned = $p->{commit} || !defined $want ? $ref : "$ref (" . short($want) . ")";
    if (defined $want) {
      return ("note", "$at, at the pin $pinned") if $want eq $b->{full};
      my $has = defined commit_of($b->{clone}, $want);
      my ($rc) = $has ? git($b->{clone}, qw(merge-base --is-ancestor), $want, $b->{full}) : (1);
      return ("note", "$at, ahead of the pin $pinned") if $rc == 0;
      my ($shallow_rc, $shallow) = git($b->{clone}, qw(rev-parse --is-shallow-repository));
      return ("lag", "was built from $at, which does not contain the pinned $pinned") if $rc == 1 && $shallow_rc == 0 && $shallow eq "false";
      return ("note", "$at beside the pin $pinned, cannot tell: " . ($rc == 1 ? "opam's clone of it is shallow" : "git does not compare them"));
    }
  }
  my $said = $b->{stated} // $b->{recorded};
  if (!$p->{commit} && defined $said) {
    my ($version, $tag) = map { s/\Av//r } $said, $p->{ref};
    my $source = !defined $at ? "version $said" : "$at, which " . (defined $b->{stated} ? "states" : "opam records as") . " $said";
    return ("lag", (defined $at ? "was built from $source" : "has $source") . ", older than the pinned $ref")
      if version_cmp($version, $tag) < 0 && index($tag, "$version.") != 0;
    # Only a commit found in the clone had the tag looked up there.
    return ("note", "$source, beside the pin $ref" . (defined $b->{full} ? ", a tag opam's clone does not have" : ""));
  }
  return ("note", ($at // "unknown") . " beside the pin $ref, cannot tell: "
    . ($b->{why} // (defined $b->{clone} ? "opam's clone does not hold " . $at : "opam keeps no clone of it")));
}

my (@absent, @unsettled, @pinned, $lag);
for my $name (sort keys %{{ %floor, %pin }}) {
  my $need = $floor{$name};
  my $named = $name . (defined $need ? " (>= $need)" : "");
  my $dir = overriding_dir($name);
  if (defined $dir) { push @unsettled, "$named from OCAMLPATH $dir"; next }
  if (!defined $have{$name}) { push @absent, $named if defined $need && $required{$name} && $name ne "dune"; next }
  my $version = $have{$name};
  my $built = $version eq "dev" || (source_of($name) // "") =~ /\Agit\+/ ? built_from($name) : { why => "release $version" };
  $built->{recorded} = $version if $version =~ /\Av?[0-9]/;
  if (defined $pin{$name}) {
    my ($verdict, $what) = compare_pin($pin{$name}, $built);
    if ($verdict eq "lag") {
      $lag = 1;
      say_err("$name: switch $switch $what, and this tree needs it; update the switch first: $note");
    }
    else { push @pinned, "$name $what" }
  }
  next unless defined $need;
  my $source = $version =~ /\Av?[0-9]/ ? undef : source_of($name);
  my ($compared, $floor) = ($version, $need);
  if ($version !~ /\Av?[0-9]/) {
    my ($tag) = ($source // "") =~ /#v?([0-9]+(?:\.[0-9]+)+)\z/;
    $tag //= $built->{stated} =~ s/\Av//r if defined $built->{stated};
    if (!defined $tag) {
      push @unsettled, "$named at $version" . (defined $source ? " from $source" : "");
      next;
    }
    ($compared, $floor) = ($tag, $need =~ s/\Av//r);
  }
  next if version_cmp($compared, $floor) >= 0;
  $lag = 1;
  say_err("$name: switch $switch has $compared" . (defined $source ? " ($version from $source)" : "") .
    ", this tree needs >= $need; update the switch first: $note");
}
say_err("pinned packages: " . join("; ", @pinned)) if @pinned;
say_err("accepted without a version to compare: " . join(", ", @unsettled)) if @unsettled;
say_err("switch $switch lacks, and this tree needs: " . join(", ", @absent) .
  "; install them first: $note") if @absent;
exit($lag || @absent ? 1 : 0);
