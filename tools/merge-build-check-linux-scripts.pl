use strict; use warnings;
# Filter git diff -z paths for merge-build-check.sh's quoted-path fallback.
# Accepts (ROOT, MB, BASE, HEAD, GLOB...) where each GLOB uses `*` and `?`
# (case-sensitive, `*` crossing `/` and newlines); any empty glob or `[`, `]`,
# `\` metacharacter fails closed (nonzero exit) rather than guessing.
my ($root, $mb, $base, $head, @globs) = @ARGV;
die "usage: merge-build-check-linux-scripts.pl ROOT MB BASE HEAD GLOB...\n"
  unless defined $head && @globs;
my @glob_res;
for my $g (@globs) {
  die "unsupported shell glob: $g\n" if $g eq "" || $g =~ /[\[\]\\]/;
  my $re = join '.*', map { join '.', map { quotemeta } split /\?/, $_, -1 } split /\*/, $g, -1;
  push @glob_res, qr/\A$re\z/s;
}
my $matches = sub {
  my ($x) = @_;
  for my $re (@glob_res) { return 1 if $x =~ $re; }
  return 0;
};
sub read_z {
  my ($side, $a, $b) = @_;
  my $failed = sub {
    print STDERR "merge-build-check-linux-scripts.pl: could not read the paths the $side side changed (git diff $_[0])\n";
    exit 1;
  };
  open my $fh, "-|", "git", "-C", $root, "diff", "-z", "-M", "--name-status", $a, $b
    or $failed->("did not start: $!");
  local $/; my $raw = <$fh>;
  close $fh or $failed->($? & 127 ? "signal " . ($? & 127) : $? ? "exit " . ($? >> 8) : "pipe: $!");
  my @toks = split /\0/, (defined $raw ? $raw : "");
  my (@paths, @pairs);
  my $i = 0;
  while ($i < @toks) {
    my $st = $toks[$i++]; last if !defined $st || $st eq "";
    if ($st =~ /^[RC]/) {
      my ($old, $new) = ($toks[$i++], $toks[$i++]);
      push @paths, $old, $new;
      push @pairs, [$old, $new];
    } else {
      push @paths, $toks[$i++];
    }
  }
  return (\@paths, \@pairs);
}
my (undef, $bpairs) = read_z("base", $mb, $base);
my ($hpaths, undef) = read_z("head", $mb, $head);
my (%seen_h, %seen_r, %seen_u);
my $clean = sub { my ($x) = @_; $x =~ m{\A[A-Za-z0-9_./-]+\z} && $x !~ m{\A[-/]} && $x !~ m{(?:\A|/)\.\.(?:/|\z)} };
my $escape = sub {
  my ($x) = @_;
  $x =~ s/\\/\\\\/g;
  $x =~ s/"/\\"/g;
  $x =~ s/\t/\\t/g;
  $x =~ s/\r/\\r/g;
  $x =~ s/\n/\\n/g;
  $x =~ s/([^\x20-\x7e])/sprintf("\\x%02x", ord($1))/ge;
  return $x;
};
for my $p (@$hpaths) {
  if ($matches->($p)) {
    if ($clean->($p)) { $seen_h{$p} = 1; } else { $seen_u{$escape->($p)} = 1; }
  }
  for my $pr (@$bpairs) {
    my $other = $pr->[0] eq $p ? $pr->[1] : $pr->[1] eq $p ? $pr->[0] : undef;
    next unless defined $other && $matches->($other);
    if ($clean->($other)) { $seen_r{$other} = 1; } else { $seen_u{$escape->($other)} = 1; }
  }
}
print "UNASKABLE\t$_\n" for sort keys %seen_u;
print "HEAD\t$_\n" for sort keys %seen_h;
print "RENAME\t$_\n" for sort keys %seen_r;
