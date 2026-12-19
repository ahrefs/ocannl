    use strict; use warnings;
    my ($root, $mb, $base, $head) = @ARGV;
    sub read_z {
      my ($a, $b) = @_;
      open my $fh, "-|", "git", "-C", $root, "diff", "-z", "-M", "--name-status", $a, $b or exit 1;
      local $/; my $raw = <$fh>; close $fh or exit 1;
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
    my (undef, $bpairs) = read_z($mb, $base);
    my ($hpaths, undef) = read_z($mb, $head);
    my (%seen_h, %seen_r, $unaskable);
    my $clean = sub { my ($x) = @_; $x =~ m{\A[A-Za-z0-9_./-]+\z} && $x !~ m{\A[-/]} && $x !~ m{(?:\A|/)\.\.(?:/|\z)} };
    for my $p (@$hpaths) {
      if ($p =~ /\.sh\z/) {
        if ($clean->($p)) { $seen_h{$p} = 1; } else { $unaskable = 1; }
      }
      for my $pr (@$bpairs) {
        my $other = $pr->[0] eq $p ? $pr->[1] : $pr->[1] eq $p ? $pr->[0] : undef;
        next unless defined $other && $other =~ /\.sh\z/;
        if ($clean->($other)) { $seen_r{$other} = 1; } else { $unaskable = 1; }
      }
    }
    print "UNASKABLE\n" if $unaskable;
    print "HEAD\t$_\n" for sort keys %seen_h;
    print "RENAME\t$_\n" for sort keys %seen_r;
