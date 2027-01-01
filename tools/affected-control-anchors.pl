#!/usr/bin/env perl
# The quoted text of the negative controls of tools/affected-tests.sh's harness
# (gh-ocannl-3291). Two callers, one check (mutate, below):
#
#   affected-control-anchors.pl --mutate SUBJECT NOOP FROM TO [FROM TO]...
#     run_affected_mutant's edit of the subject, printed; a FROM that is empty, equal
#     to its TO or not there exactly once is refused. NOOP 1 prints the subject as is.
#   affected-control-anchors.pl --check    (tools/test-affected-tests.sh --check-anchors)
#     an early warning: names, from their text alone, the controls written in a form
#     below whose FROM that check refuses. It runs nothing and writes nothing.
#
# A control it misses is still caught when its leg runs, by the same check.
#
# Recognised forms (closed), in the members beside this file, which are every
# test-affected-tests-*.sh but the shared test-affected-tests-common.sh:
#   - A call: run_affected_mutant or a wrapper's name, then LABEL FROM TO, then any of
#     --edit FROM TO (not to a wrapper), --noop-refuses X, --cwd X, --stops X. It may
#     follow anything on its line, unless that line starts with `#`; its words are
#     apart by blanks, which a backslash at a line's end may follow.
#   - A word: plain characters, '...' and "...", joined; a quoted part may hold lines
#     that start with `#`. In "..." a backslash quotes one of \ " $ `, and $name
#     stands for a variable. The LABEL is only printed.
#   - A variable in a FROM or TO: its bare name occurs once in the member, above the
#     call, in an assignment of a word without variables that is a line of its own.
#     Other than an assignment, a mention in a line that starts with `#` does not
#     count; one in a comment after code does.
#   - A wrapper: a function whose first line reads `NAME() { # LABEL FROM TO`, in the
#     member or in test-affected-tests-common.sh, and is the only one of that name
#     there. The line of its own call ends in `# anchors: from the caller`.
# Refused, with its line: any other mention of those names before a blank (prose
# included), and an option with a quoted part.
# Not covered: a name in quotes or before anything but a blank; a call in a line that
# starts with `#`, in quotes or not; an option that a variable supplies; an assignment
# that is text of a string or heredoc, or that some branch or function above the call may
# not have run; a variable changed without its bare name; a wrapper that changes what it
# was given; a line ending in `# anchors: synthetic` (the harness's own tests of the
# check); and the controls of other harnesses.
#
# Exit of --check: 0 none is bad; 1 one was refused; 2 a file or a wrapper could not
# be read, or no control was found.
use strict;
use warnings;

sub mutate { # SUBJECT-TEXT NOOP FROM TO... -> the edited text; dies on a bad anchor
  my ($text, $noop, @edits) = @_;
  while (@edits) {
    my ($from, $to) = splice @edits, 0, 2;
    die "empty mutant anchor\n" if $from eq "";
    die "no-op mutant edit: FROM and TO are identical [$from]\n" if $from eq $to;
    my $replacement = $noop ? $from : $to;
    my $count = $text =~ s/\Q$from\E/$replacement/g;
    die "expected one match for [$from], got ", $count || 0, "\n" unless $count == 1;
  }
  $text;
}
sub slurp {
  open my $h, "<", $_[0] or die "cannot open $_[0]: $!\n";
  local $/;
  my $text = <$h>;
  defined $text ? $text : "";
}

my $mode = @ARGV ? shift : "";
if ($mode eq "--mutate" && @ARGV >= 4 && @ARGV % 2 == 0) {
  my ($path, $noop, @edits) = @ARGV;
  print mutate(slurp($path), $noop, @edits) or die "cannot write mutant: $!\n";
  close STDOUT or die "cannot close mutant: $!\n";
  exit 0;
}
unless ($mode eq "--check" && !@ARGV) {
  print STDERR "usage: affected-control-anchors.pl --check | --mutate SUBJECT NOOP FROM TO [FROM TO]...\n";
  exit 2;
}

my $blank = qr/[ \t]+(?:\\\n[ \t]*)*/;
# The word at pos: { raw, parts => [[text] | [undef, variable]]... }, or undef.
sub word {
  my ($t) = @_;
  my ($from, @parts) = pos $$t;
  until ($$t =~ /\G(?:[\s;&|)]|\z)/) {
    if ($$t =~ /\G'([^']*)'/gc || $$t =~ /\G([\w.,:\/\@%+=-]+)/gc) { push @parts, [$1]; next }
    $$t =~ /\G"/gc or return;
    push @parts, [""];
    until ($$t =~ /\G"/gc) {
      if ($$t =~ /\G([^\\"\$`]+)/gc || $$t =~ /\G\\([\\"\$`])/gc || $$t =~ /\G(\\)(?!\n)/gc) { push @parts, [$1] }
      elsif ($$t =~ /\G\$(\w+)/gc) { push @parts, [undef, $1] }
      else { return }
    }
  }
  @parts ? { raw => substr($$t, $from, pos($$t) - $from), parts => \@parts } : undef;
}
# The value of a word used at $at, or undef. $code: the text without comment lines.
sub value {
  my ($t, $code, $word, $at) = @_;
  my $value = "";
  for my $p (@{$word->{parts}}) {
    if (defined $p->[0]) { $value .= $p->[0]; next }
    my ($name, @mentions) = $p->[1];
    pos($$_) = 0 for $t, $code;
    push @mentions, $-[0] while $$code =~ /(?<![\w\$])(?<!\$\{)$name(?!\w)|\$\{$name:?=/g;
    my $sets = () = $$t =~ /(?<![\w\$])(?<!\$\{)$name\+?=|\$\{$name:?=/g;
    return unless @mentions == 1 && $sets == 1 && $mentions[0] < $at;
    my $line = 1 + rindex $$t, "\n", $mentions[0];
    return if substr($$t, 0, $line) =~ /\\\n\z/;
    pos($$t) = $line;
    my $set = $$t =~ /\G[ \t]*$name=/gc && word($t);
    return if !$set || $$t !~ /\G[ \t]*(?:\n|\z)/ || grep { !defined $_->[0] } @{$set->{parts}};
    $value .= $_->[0] for @{$set->{parts}};
  }
  $value;
}
# The call whose name ends at pos: (undef, LABEL, FROM, TO...), or why it does not read.
sub call {
  my ($t, $wrapper) = @_;
  my $next = sub { $$t =~ /\G$blank/gc ? word($t) : undef };
  my @w = map { scalar $next->() } 1 .. 3;
  return "not LABEL FROM TO in words this reads" if grep { !$_ } @w;
  while ($$t =~ /\G$blank(?=\S)/gc) {
    return ("an option with a quoted part", @w) if $$t =~ /\G(?=\S*['"\\\$`])['"\\\$`]*-/;
    last unless $$t =~ /\G--(edit|noop-refuses|cwd|stops)(?=[ \t])/gc;
    my $edit = $1 eq "edit";
    return ("an --edit to a wrapper", @w) if $edit && $wrapper;
    my @o = map { scalar $next->() } 1 .. ($edit ? 2 : 1);
    return ("an option in words this does not read", @w) if grep { !$_ } @o;
    push @w, @o if $edit;
  }
  (undef, @w);
}
sub code { # TEXT -> it with the lines that start with `#` blanked, each offset kept
  my ($t) = @_;
  $t =~ s/^([ \t]*#[^\n]*)/" " x length $1/gme;
  $t;
}

(my $here = $0) =~ s{[^/\\]*\z}{};
$here = "./" if $here eq "";
my $me = "affected-control-anchors";
my ($read, $bad) = (0, 0);
eval {
  my $subject = slurp("${here}affected-tests.sh");
  my $shared = "${here}test-affected-tests-common.sh";
  my $common = slurp($shared);
  for my $path (grep { $_ ne $shared } sort glob "'${here}test-affected-tests-*.sh'") {
    my $member = slurp($path);
    my $code = code($member);
    (my $shown = $path) =~ s{.*/}{tools/};
    my $both = code($common) . "\n$code";
    my %wrapper = map { $_ => 1 } $both =~ /^[ \t]*(\w+)\(\) \{ # LABEL FROM TO\b/mg;
    for my $name (sort keys %wrapper) {
      my $n = () = $both =~ /^[ \t]*(?:function[ \t]+)?$name[ \t]*\(\)/mg;
      die "$shown: the wrapper $name is defined $n times\n" if $n != 1;
    }
    my $names = join "|", "run_affected_mutant", sort keys %wrapper;
    for ([code($common), "tools/test-affected-tests-common.sh"], [$code, $shown]) {
      my ($t, $file) = @$_;
      while ($t =~ /(?<![\w'"\$.\/-])($names)(?=[ \t])/g) {
        my ($name, $at, $end) = ($1, $-[0], pos $t);
        my $line = 1 + (substr($t, 0, $at) =~ tr/\n//);
        my ($rest) = $t =~ /\G([^\n]*)/gc;
        pos($t) = $end;
        next if $rest =~ /# anchors: synthetic$/;
        if ($rest =~ /# anchors: from the caller$/) {
          my ($first) = substr($t, 0, $at) =~ /.*^([ \t]*\w+\(\) \{[^\n]*)/ms;
          next if defined $first && $first =~ /\{ # LABEL FROM TO\b/;
          die "$file:$line: marked as a wrapper's own call, and in none\n";
        }
        die "$file:$line: a call of $name that is not marked as a wrapper's own\n" if $file ne $shown;
        $read++;
        pos($member) = $end;
        my ($why, $label, @edits) = call(\$member, $name ne "run_affected_mutant");
        unless (defined $why) {
          my @v = map { scalar value(\$member, \$code, $_, $at) } @edits;
          my ($unknown) = map { $edits[$_]{raw} } grep { !defined $v[$_] } 0 .. $#v;
          $why = "the value of $unknown is not known here" if defined $unknown;
          defined $unknown or eval { mutate($subject, 0, @v); 1 } or chomp($why = $@);
        }
        next unless defined $why;
        $bad++;
        print "BAD  $shown:$line: $name", $label ? " $label->{raw}" : "", "\n     $why\n";
      }
    }
  }
  1;
} or do { print STDERR "$me: $@"; exit 2 };
unless ($read) { print STDERR "$me: no control was read\n"; exit 2 }
print "$me: $read control calls read, $bad bad\n";
exit($bad ? 1 : 0);
