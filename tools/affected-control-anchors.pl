#!/usr/bin/env perl
# The quoted text of the negative controls of tools/affected-tests.sh's harness
# (gh-ocannl-3291). Two callers, one check (mutate, below):
#
#   affected-control-anchors.pl --mutate SUBJECT NOOP FROM TO [FROM TO]...
#     run_affected_mutant's edit of the subject, printed; a FROM that is empty, equal
#     to its TO or not there exactly once is refused. NOOP 1 prints the subject as is.
#   affected-control-anchors.pl --check    (tools/test-affected-tests.sh --check-anchors)
#     the same refusals for every control at once, from the text of the members
#     beside this file. No shell, dune or fixture is started, and nothing is written.
#
# What --check reads:
#   - A call is any mention of run_affected_mutant, or of a wrapper, followed by a
#     blank, whatever stands before it. A wrapper is a function, of the member or of
#     test-affected-tests-common.sh, that hands arguments of its own on as a FROM or
#     TO; its call inside is read with each caller's arguments. A mention that does
#     not read as LABEL FROM TO [--edit FROM TO]... is reported, prose included.
#   - A word is plain characters, '...', "..." and \x, with $name or ${name} in double
#     quotes. A variable's value is the assignment that is the last mention of its
#     name above, in file order: branches, loops and subshells are not followed.
#   - Anything else (a command, another expansion, a variable last set another way or
#     in another file) is unknown, and a FROM or TO that needs it is reported.
# What it does not: comment lines, a name in quotes, lines ending in
# `# anchors: synthetic` (the harness's own tests of the check), and the controls of
# other harnesses. It judges text only: a leg can still fail where its control passes.
#
# Exit of --check: 0 every FROM occurs once; 1 one does not, or could not be read;
# 2 a file, or a call in test-affected-tests-common.sh, could not be read, or no control
# was found.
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

my $blank = qr/(?:[ \t]|\\\n)+/;
# The word at pos: { raw, parts => [[text] | [undef, variable, quoted]] }, or undef.
sub word {
  my ($t) = @_;
  my ($from, @parts) = pos $$t;
  until ($$t =~ /\G(?:[\s;&|)]|\\\n|\z)/) {
    if ($$t =~ /\G'([^']*)'/gc || $$t =~ /\G([\w.,:\/\@%+=-]+)/gc || $$t =~ /\G\\([^\n])/gc) { push @parts, [$1] }
    elsif ($$t =~ /\G\$(\w+)/gc || $$t =~ /\G\$\{(\w+)\}/gc) { push @parts, [undef, $1, 0] }
    elsif ($$t =~ /\G"/gc) {
      push @parts, [""];
      until ($$t =~ /\G"/gc) {
        if ($$t =~ /\G([^\\"\$`]+)/gc || $$t =~ /\G\\([\\"\$`])/gc) { push @parts, [$1] }
        elsif ($$t =~ /\G\\\n/gc) { }
        elsif ($$t =~ /\G(\\)/gc) { push @parts, [$1] }
        elsif ($$t =~ /\G\$(\w+)/gc || $$t =~ /\G\$\{(\w+)\}/gc) { push @parts, [undef, $1, 1] }
        else { return }
      }
    } else { return }
  }
  @parts ? { raw => substr($$t, $from, pos($$t) - $from), parts => \@parts } : undef;
}
sub load { # FILE -> its text with comment lines blanked, and its functions' extents
  my $t = slurp($_[0]);
  $t =~ s/^([ \t]*#[^\n]*)/" " x length $1/gme;
  my @fn;
  while ($t =~ /^([ \t]*)(\w+)\(\) \{/mg) {
    my ($in, $body) = ($1, pos $t);
    my $f = { name => $2, from => $-[0] };
    $f->{to} = $t =~ /\G(?:[^\n]*\}[ \t]*$|.*?^\Q$in\E\}[ \t]*$)/gcms ? pos $t : length $t;
    push @fn, $f;
    pos($t) = $body;
  }
  { text => \$t, fn => \@fn };
}
sub inside { # FILE POS -> the innermost function there
  my ($file, $at) = @_;
  (grep { $_->{from} <= $at && $at < $_->{to} } @{$file->{fn}})[-1];
}
# The value of a word where it stands, or undef. $scope: file, at, and in a wrapper
# its function and the arguments it was called with.
sub value {
  my ($word, $scope, $assigned) = @_;
  my $v = "";
  for my $p (@{$word->{parts}}) {
    my $part = defined $p->[0] ? $p->[0] : $p->[2] || $assigned ? variable($p->[1], $scope) : undef;
    return unless defined $part;
    $v .= $part;
  }
  $v;
}
sub variable {
  my ($name, $scope) = @_;
  my ($t, $fn) = ($scope->{file}{text}, $scope->{fn});
  my $from = $fn ? $fn->{from} : 0;
  my $above = substr $$t, $from, $scope->{at} - $from;
  if ($name =~ /^\d+$/) {
    return if !$fn || $name !~ /^[1-9]$/ || $above =~ /(?<!\w)(?:shift|set)(?!\w)/;
    return $scope->{args}[$name - 1];
  }
  my $last;
  $last = $from + $-[0] while $above =~ /(?<![\w\$\{#!-])$name(?!\w)|\$\{$name:?=/g;
  return unless defined $last;
  my $owner = inside($scope->{file}, $last);
  return if $owner && $scope->{at} >= $owner->{to};
  # That mention has to be of a line that starts with assignments and nothing else.
  my $line = rindex($$t, "\n", $last - 1) + 1;
  return if $line >= 2 && substr($$t, $line - 2, 2) eq "\\\n";
  pos($$t) = $line;
  $$t =~ /\G[ \t]*(?:local$blank)?/gc;
  my $word;
  while ($$t =~ /\G(\w+)=/gc) {
    my $here = $-[0] == $last && $1 eq $name;
    my $w = $$t =~ /\G(?=[\s;&|])/ ? { parts => [[""]] } : word($t);
    return unless $w;
    $word = $w if $here;
    $$t =~ /\G$blank/gc;
  }
  return unless $word && $$t =~ /\G(?:\n|;|&&|\|\||\z)/;
  value($word, { %$scope, at => $last }, 1);
}
# The call whose name ends at pos: its label and its FROM and TO words, or undef.
sub call {
  my ($t) = @_;
  my @w;
  for (1 .. 3) { $$t =~ /\G$blank/gc or return; push @w, word($t) || return }
  my ($label, @edits) = @w;
  my $more = 0;
  while ($$t =~ /\G$blank--(edit|noop-refuses|cwd|stops)$blank/gc) {
    my $option = $1;
    push @w, word($t) || return;
    next unless $option eq "edit";
    $$t =~ /\G$blank/gc or return;
    push @edits, $w[-1], word($t) || return;
    $more = 1;
  }
  { label => $label, edits => \@edits, more => $more };
}

(my $here = $0) =~ s{[^/\\]*\z}{};
$here = "./" if $here eq "";
my $me = "affected-control-anchors";
my ($read, $bad) = (0, 0);
eval {
  my $subject = slurp("${here}affected-tests.sh");
  my $common = load("${here}test-affected-tests-common.sh");
  my @members = grep { !/-common\.sh\z/ } sort glob "'${here}test-affected-tests-*.sh'";
  for my $path (@members) {
    my $member = load($path);
    (my $shown = $path) =~ s{.*/}{tools/};
    my %wrapper;
    my $names;
    my $mentions = sub { # FILE FROM TO -> [name, offset, pos after it]...
      my ($file, $from, $to) = @_;
      my ($t, @found) = $file->{text};
      pos($$t) = $from;
      while ($$t =~ /(?<![\w'"\$.\/-])($names)(?=[ \t]|\\\n)/g) {
        my ($name, $at, $end) = ($1, $-[0], pos $$t);
        last if $at >= $to;
        $$t =~ /\G([^\n]*)/gc;
        push @found, [$name, $at, $end] unless $1 =~ /# anchors: synthetic$/;
        pos($$t) = $end;
      }
      @found;
    };
    # Its calls of the check, with the arguments a caller gave: [error] or [undef, label, edits].
    my $resolve; $resolve = sub {
      my ($file, $m, $fn, $args) = @_;
      my ($name, $at, $end) = @$m;
      pos(${$file->{text}}) = $end;
      my $c = call($file->{text}) or return [$fn ? "$name in $fn->{name}: not a call this reads" : "not a call this reads", $name];
      my $scope = { file => $file, at => $at, fn => $fn, args => $args };
      my $label = value($c->{label}, $scope);
      $label = $c->{label}{raw} unless defined $label;
      my @v = map { scalar value($_, $scope) } @{$c->{edits}};
      if ($name eq "run_affected_mutant") {
        my ($unknown) = map { $c->{edits}[$_]{raw} } grep { !defined $v[$_] } 0 .. $#v;
        return [defined $unknown ? "its text is not known: $unknown" : undef, $label, @v];
      }
      return ["$name: an --edit through a wrapper is not read", $label] if $c->{more};
      my $w = $wrapper{$name};
      map { $resolve->($w->{file}, $_, $w, [$label, @v]) }
        grep { inside($w->{file}, $_->[1]) == $w } $mentions->($w->{file}, $w->{from}, $w->{to});
    };
    for (my $n = -1; $n != keys %wrapper;) {
      $n = keys %wrapper;
      $names = join "|", "run_affected_mutant", sort keys %wrapper;
      for my $file ($common, $member) {
        for my $m ($mentions->($file, 0, length ${$file->{text}})) {
          my $fn = inside($file, $m->[1]) or next;
          pos(${$file->{text}}) = $m->[2];
          my $c = call($file->{text}) or next;
          my $scope = { file => $file, at => $m->[1], fn => $fn, args => [("\0") x 9] };
          ($fn->{file}, $wrapper{$fn->{name}}) = ($file, $fn) if grep { defined && /\0/ } map { scalar value($_, $scope) } @{$c->{edits}};
        }
      }
    }
    for my $m ($mentions->($common, 0, length ${$common->{text}})) {
      my $fn = inside($common, $m->[1]);
      die "test-affected-tests-common.sh: cannot read the call of $m->[0] in " . ($fn ? "$fn->{name}()" : "no function") . "\n"
        unless $fn && $fn->{file};
    }
    for my $m ($mentions->($member, 0, length ${$member->{text}})) {
      my $fn = inside($member, $m->[1]);
      next if $fn && $fn->{file}; # a wrapper's own call
      $read++;
      my @why;
      for my $r ($resolve->($member, $m)) {
        my ($why, $label, @edits) = @$r;
        unless (defined $why) { eval { mutate($subject, 0, @edits); 1 } or chomp($why = $@) }
        push @why, "$label\n     $why" if defined $why;
      }
      next unless @why;
      $bad++;
      my $line = 1 + (substr(${$member->{text}}, 0, $m->[1]) =~ tr/\n//);
      print "BAD  $shown:$line: $_\n" for @why;
    }
  }
  1;
} or do { print STDERR "$me: $@"; exit 2 };
unless ($read) { print STDERR "$me: no control was read\n"; exit 2 }
print "$me: $read control calls read, $bad bad\n";
exit($bad ? 1 : 0);
