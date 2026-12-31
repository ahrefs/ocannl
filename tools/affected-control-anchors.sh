#!/usr/bin/env bash
# Whether every negative control of tools/affected-tests.sh's harness still
# quotes text that occurs exactly once in that script, in seconds, with no dune
# and no fixture (gh-ocannl-3291). Run it as
#
#   tools/test-affected-tests.sh --check-anchors
#
# The anchors are read where the controls state them, and judged by the check
# each control makes when its leg runs: run_affected_mutant, stopped before it
# runs the mutant. Each control that fails is named with its FILE:LINE.
#
# What is read, in tools/test-affected-tests-*.sh:
#   - a call of run_affected_mutant, or of a function whose body calls it (at any
#     depth), where a command starts: at the start of a line, or after `if`,
#     `!`, `then`, `else`, `do`, `{`, `(`, `;`, `&` or `|`, with or without
#     assignments ahead of it. The body handed to harness_leg_run is a leg, whose
#     calls are read; any other calling function is a wrapper, run on its callers'
#     arguments.
#   - the assignments of the variables those calls expand, the last one above the
#     call in file order. A value that runs a command or is an array, a loop
#     variable, or a variable another file sets is unknown: it expands to
#     <$NAME>, so an anchor built from it fails here rather than passes unread.
#     A $(command) in a call is not run either: it reads as :computed:.
# What is not: a call spelled any other way, one on a line ending in
# `# anchors: synthetic` (the harness's own tests of the check), and the controls
# of other harnesses, which do not go through run_affected_mutant. A control
# passing here can still fail when its leg runs: only its text was checked.
#
# Writes only in a fresh temporary directory, removed on exit.
# Exit: 0 every control's text occurs once; 1 one does not, or a call was read
# but never reached the check; 2 the files could not be read, or hold no control.
export LC_ALL=C
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
me=affected-control-anchors
[ $# = 0 ] || { echo "$me: takes no argument" >&2; exit 2; }
work=$(mktemp -d "${TMPDIR:-/tmp}/affected-anchors.XXXXXX") || exit 2
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'rm -rf -- "${work:?}"' EXIT
mkdir -p "$work/tools" && cp "$here/affected-tests.sh" "$work/tools/" || exit 2

# Prints a script: the harness's wrappers as it defines them, its other functions
# as no-ops, then the assignments and the calls in file order.
cat >"$work/read.pl" <<'PERL'
use strict; use warnings;
my ($common, $member) = @ARGV;
sub slurp { open my $h, "<", $_[0] or die "cannot open $_[0]: $!\n"; local $/; my $t = <$h>; $t }
# The readers below start at pos and return undef on a form they do not know.
my ($t, %vars, @runs); # the text; what the command just read expands, and where it runs another
sub var { $vars{$1} = 1 if $t =~ /\G\$\{?[#!]?([A-Za-z_]\w*)/ }
sub quoted { # "..."
  my $from = pos $t;
  $t =~ /\G"/gc;
  until ($t =~ /\G"/gc) {
    next if $t =~ /\G(?:\\.|[^\\"\$`]+)/gcs;
    if ($t =~ /\G(?=\$\()/) { substitution() // return; next }
    var();
    $t =~ /\G\$/gc or return;
  }
  substr $t, $from, pos($t) - $from;
}
sub substitution { # $(...)
  my $from = pos $t;
  $t =~ /\G\$\(/gc;
  until ($t =~ /\G\)/gc) {
    next if $t =~ /\G(?:\\.|'[^']*'|[^\\'"\$()]+)/gcs;
    if ($t =~ /\G"/) { quoted() // return; next }
    if ($t =~ /\G\$\(/) { substitution() // return; next }
    var();
    $t =~ /\G\$/gc or return;
  }
  # The outermost one spans those in it.
  @runs = ((grep { $_->[0] < $from } @runs), [$from, pos $t]);
  substr $t, $from, pos($t) - $from;
}
sub command { # its words, as written
  my ($w, @w) = "";
  %vars = @runs = ();
  while (1) {
    if ($t =~ /\G(?:[ \t]|\\\n)+/gc) { push @w, $w if length $w; $w = ""; next }
    last if $t =~ /\G(?:[;\n|&)]|\z)/ || $w eq "" && $t =~ /\G#/;
    if ($t =~ /\G(\$'(?:\\.|[^\\'])*'|'[^']*'|\\.|[^\s'"\\\$`;|&()<>]+)/gcs) { $w .= $1; next }
    if ($t =~ /\G"/) { $w .= quoted() // return; next }
    if ($t =~ /\G\$\(/) { $w .= substitution() // return; next }
    var();
    $t =~ /\G(\$(?:\{[^{}]*\}|\w+|[\@#?*]))/gc or return;
    $w .= $1;
  }
  push @w, $w if length $w;
  \@w;
}
my (%def, %leg, @range);
for my $file ($common, $member) {
  $t = slurp($file);
  $leg{$1} = 1 while $t =~ /^harness_leg_run '[^']*' (\w+)$/mg;
  while ($t =~ /^([ \t]*)(\w+)\(\) \{/mg) {
    my ($in, $name, $at, $body) = ($1, $2, $-[0], pos $t);
    $t =~ /\G[^\n]*\}[ \t]*\n|\G.*?^\Q$in\E\}[ \t]*\n/gcms or die "$file: no end of $name()\n";
    $def{$name} = substr $t, $at, pos($t) - $at;
    push @range, [$name, $at, pos $t] if $file eq $member;
    pos($t) = $body; # a leg's body may define wrappers
  }
}
my $start = qr/(?:^|[;&|({!]|\b(?:if|then|else|do)\b)[ \t]*/;
my $assign = qr/[A-Za-z_]\w*=/;
my $ahead = qr/$assign(?:'[^']*'|"(?:\\.|[^"\\])*"|\\.|[^\s'"\\])*[ \t]+/;
my $unread = qr/^\s*#|# anchors: synthetic$/;
my (%wraps, $names) = (run_affected_mutant => 1);
sub call { $_[0] =~ /$start(?:$ahead)*($names)[ \t]/ ? ($-[0], $-[1], $1) : () }
for (my $n = 0; $n != keys %wraps;) {
  $n = keys %wraps;
  $names = join "|", sort keys %wraps;
  for my $f (grep { !$leg{$_} } keys %def) {
    $wraps{$f} = 1 if grep { $_ !~ $unread && call($_) } split /\n/, $def{$f};
  }
}
$t = slurp($member);
@range = grep { $wraps{$_->[0]} } @range;
my (@item, %used);
# Set below, to one scratch subject: the harness points them at its fixtures.
my %own = map { $_ => 1 } qw(TMP repo hrepo out err rc self_check pending_mutant);
while ($t =~ /\G([^\n]*)/gc) {
  my ($l, $at) = ($1, $-[0]);
  unless ($l =~ $unread || grep { $at >= $_->[1] && $at < $_->[2] } @range) {
    my $end = pos $t;
    my ($c_at, $c_from, $c_name) = call($l);
    if ($l =~ /$start(?:local[ \t]+)?($assign)/ && (!defined $c_at || $-[0] < $c_at)) {
      pos($t) = $at + $-[1];
      my ($first, $w) = (substr($1, 0, -1), command());
      if (!$w) { # an array, say
        push @item, { set => $first, text => "unset $first", vars => {} };
        pos($t) = $end;
      } elsif (!grep { !/^$assign/ } @$w) { # else they are the command's alone
        for (@$w) { /^(\w+)/; push @item, { set => $1, text => @runs ? "unset $1" : $_, vars => {%vars} } }
      }
      next;
    } elsif ($l =~ /${start}for[ \t]+(\w+)[ \t]/) {
      push @item, { set => $1, text => "unset $1", vars => {} };
      pos($t) = $at + $+[0];
      next;
    } elsif (defined $c_from) {
      my $from = pos($t) = $at + $c_from;
      my $no = 1 + (substr($t, 0, $from) =~ tr/\n//);
      command() or die "$member:$no: cannot read this call of $c_name\n";
      my $call = substr $t, $from, pos($t) - $from;
      substr $call, $_->[0] - $from, $_->[1] - $_->[0], ":computed:" for reverse @runs;
      push @item, { text => "ca_site $no\n$call\nca_site_end", vars => {%vars} };
      $used{$_} = 1 for keys %vars;
      next;
    }
  }
  $t =~ /\G\n/gc or last;
}
# What a needed value itself expands is needed too.
for (my $n = -1; $n != keys %used;) {
  $n = keys %used;
  $used{$_} = 1 for map { keys %{$_->{vars}} } grep { $_->{set} && $used{$_->{set}} } @item;
}
print "$_() { :; }\n" for grep { !$wraps{$_} } sort keys %def;
print map { $def{$_} } grep { $def{$_} } sort keys %wraps;
for my $i (grep { !$_->{set} || $used{$_->{set}} && !$own{$_->{set}} } @item) {
  print map({ "ca_known $_\n" } sort keys %{$i->{vars}}), "$i->{text}\n";
}
PERL

report() { # RC LABEL DETAIL, of which only the check's own count
  [ "${FUNCNAME[1]}" = run_affected_mutant ] || return 0
  ca_result=bad
  printf 'BAD  %s:%s: %s\n     %s\n' "$ca_member" "$ca_line" "$2" "$3" >&3
}
ca_known() { [ -n "${!1+x}" ] || printf -v "$1" '<$%s>' "$1"; }
ca_site() { ca_line=$1 ca_result= anchors_only=pending; }
ca_site_end() {
  ca_read=$((ca_read + 1))
  [ "$anchors_only" = checked ] && [ -z "$ca_result" ] && return
  ca_bad=$((ca_bad + 1))
  [ -n "$ca_result" ] ||
    printf 'BAD  %s:%s: this call never reached the anchor check\n' "$ca_member" "$ca_line" >&3
}

read=0 bad=0
for path in "$here"/test-affected-tests-*.sh; do
  member=tools/${path##*/}
  [ "$member" != tools/test-affected-tests-common.sh ] || continue
  perl "$work/read.pl" "$here/test-affected-tests-common.sh" "$path" >"$work/calls.sh" &&
    "$BASH" -n "$work/calls.sh" || { echo "$me: $member: its controls could not be read" >&2; exit 2; }
  rm -f "$work/count"
  (
    # The names in %own above.
    set +u
    TMP=$work repo=$work hrepo=$work out=$work/out err=$work/err rc=0 self_check=0 pending_mutant=
    ca_member=$member ca_read=0 ca_bad=0
    . "$work/calls.sh" </dev/null >/dev/null 2>"$work/stderr"
    echo "$ca_read $ca_bad" >"$work/count"
  ) 3>&1
  read -r n b <"$work/count" || { tail -n 5 "$work/stderr" >&2; echo "$me: $member: a call ended the reading" >&2; exit 2; }
  read=$((read + n)) bad=$((bad + b))
done
[ "$read" -gt 0 ] || { echo "$me: no control was read" >&2; exit 2; }
echo "$me: $read control calls read, $bad bad"
[ "$bad" = 0 ]
