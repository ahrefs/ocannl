    use strict; use warnings;
    use Fcntl qw(O_RDONLY O_WRONLY O_CREAT O_EXCL);
    use File::Path qw(make_path);

    my ($mode, $cache_dir, $implicit, $key, $tests_dir, @rest) = @ARGV;
    my $fail_rc = ($mode eq "load") ? 1 : 0;
    sub bail { exit $fail_rc; }

    my %scalar_tags = map { $_ => 1 } qw(
      tests tests_verdict tests_incomplete has_ask_first
      tests_owed train_why linux_why linux_leg_args
    );
    my %valid_tests = map { $_ => 1 } qw(list owed);
    my %valid_verdict = map { $_ => 1 } ("ok", "incomplete", "cross-cutting", "cross-cutting,incomplete");
    my %valid_bit = map { $_ => 1 } qw(0 1);

    sub valid_need {
      my ($v) = @_;
      return defined $v && (
        $v eq "runtest" || $v eq "train" || $v eq "linux:harnesses"
        || $v =~ m{\A@[^\s]+/train-[^\s]+\z}
        || $v =~ m{\Alinux:member:[^\s]+\z}
        || $v =~ m{\Alinux:@[^\s]+\z}
      );
    }
    sub valid_list  { my ($v) = @_; return defined $v && $v =~ m{\A@[^\s]+\z}; }
    sub valid_reason {
      my ($v) = @_;
      return defined $v && $v =~ /\Aaffected: (?:CROSS-CUTTING|comment-only) reason: /;
    }
    sub valid_dep   { my ($v) = @_; return defined $v && $v =~ m{\Aaffected: .+: named as a dependency by the rule of @[^\s]+\z}; }
    sub valid_dir {
      my @dst = lstat($cache_dir);
      return 0 unless @dst;
      return $implicit
        ? (-d _ && !-l _ && $dst[4] == $< && (($dst[2] & 0022) == 0))
        : (-d $cache_dir);
    }

    bail() unless defined $key && $key =~ /\A[0-9a-f]{64}\z/;
    my $entry = "$cache_dir/reach-$key.v1";

    if ($mode eq "load") {
      bail() unless valid_dir();
      my @lst = lstat($entry);
      bail() unless @lst && -f _ && !-l _ && $lst[4] == $< && (($lst[2] & 0022) == 0);

      my $flags = O_RDONLY;
      my $nofollow = eval { Fcntl::O_NOFOLLOW() };
      $flags |= $nofollow if defined $nofollow;
      sysopen(my $fh, $entry, $flags) or bail();
      binmode $fh;
      my @fst = stat($fh);
      bail() unless @fst && -f _ && $fst[0] == $lst[0] && $fst[1] == $lst[1]
                 && $fst[4] == $< && (($fst[2] & 0022) == 0);

      local $/;
      my $raw = <$fh>;
      close $fh or bail();
      bail() unless defined $raw && length($raw) > 0 && index($raw, "\0") < 0 && $raw =~ /\n\z/;

      my @lines = split /\n/, $raw, -1;
      pop @lines;
      bail() unless @lines >= 3 && $lines[0] eq "schema\tv1" && $lines[1] eq "key\t$key"
                 && $lines[-1] eq "end\tv1";

      my (%scalars, @needs, @list, @sweep, @reasons, @deps);
      for my $i (2 .. $#lines - 1) {
        my $ln = $lines[$i];
        my $tab = index($ln, "\t");
        bail() if $tab < 1;
        my $tag = substr($ln, 0, $tab);
        my $val = substr($ln, $tab + 1);
        if ($scalar_tags{$tag}) {
          bail() if exists $scalars{$tag};
          $scalars{$tag} = $val;
        } elsif ($tag eq "need") {
          bail() unless valid_need($val);
          push @needs, $val;
        } elsif ($tag eq "list") {
          bail() unless valid_list($val);
          push @list, $val;
        } elsif ($tag eq "sweep") {
          bail() unless valid_list($val);
          push @sweep, $val;
        } elsif ($tag eq "reason_line") {
          bail() unless valid_reason($val);
          push @reasons, $val;
        } elsif ($tag eq "dep") {
          bail() unless valid_dep($val);
          push @deps, $val;
        } else {
          bail();
        }
      }

      for my $req (keys %scalar_tags) { bail() unless exists $scalars{$req}; }
      bail() unless $valid_tests{$scalars{tests}} && $valid_verdict{$scalars{tests_verdict}}
                 && $valid_bit{$scalars{tests_incomplete}} && $valid_bit{$scalars{has_ask_first}};
      bail() if $scalars{tests_verdict} eq "cross-cutting" && $scalars{tests} eq "list"
             && $scalars{tests_incomplete} eq "0" && !@list;

      sub write_lines {
        my ($path, $arr) = @_;
        open my $oh, ">", $path or bail();
        binmode $oh;
        for my $x (@$arr) { print $oh $x, "\n" or bail(); }
        close $oh or bail();
      }

      write_lines("$tests_dir/list", \@list);
      write_lines("$tests_dir/sweep-list", \@sweep);
      if ($scalars{has_ask_first} eq "1") {
        write_lines("$tests_dir/ask", \@reasons);
        write_lines("$tests_dir/ask-first", \@deps);
      } else {
        unlink "$tests_dir/ask-first";
        write_lines("$tests_dir/ask", [@reasons, @deps]);
      }

      open my $mh, ">", "$tests_dir/cache-meta" or bail();
      binmode $mh;
      for my $k (qw(tests tests_verdict tests_incomplete tests_owed train_why linux_why linux_leg_args)) {
        print $mh "$k=$scalars{$k}\n" or bail();
      }
      for my $n (@needs) { print $mh "need=$n\n" or bail(); }
      close $mh or bail();

      # Best-effort LRU touch so actively reused entries stay fresh.
      utime(undef, undef, $entry);
      exit 0;
    }

    bail() unless $mode eq "store";
    my ($has_ask_first, $tests, $tests_verdict, $tests_incomplete,
        $tests_owed, $train_why, $linux_why, $linux_leg_args, @needs) = @rest;

    bail() unless $valid_tests{$tests} && $valid_verdict{$tests_verdict}
               && $valid_bit{$tests_incomplete} && $valid_bit{$has_ask_first};
    for my $s ($tests_owed, $train_why, $linux_why, $linux_leg_args, @needs) {
      bail() if !defined $s || index($s, "\n") >= 0 || index($s, "\0") >= 0;
    }
    for my $n (@needs) { bail() unless valid_need($n); }

    my (@list, @sweep);
    for my $f (["list", \@list], ["sweep-list", \@sweep]) {
      my ($name, $aliases) = @$f;
      next unless -f "$tests_dir/$name";
      open my $lh, "<", "$tests_dir/$name" or bail();
      binmode $lh;
      while (my $ln = <$lh>) {
        $ln =~ s/\r?\n\z//;
        next unless length($ln);
        bail() if index($ln, "\0") >= 0 || !valid_list($ln);
        push @$aliases, $ln;
      }
      close $lh;
    }
    bail() if $tests_verdict eq "cross-cutting" && $tests eq "list"
           && $tests_incomplete eq "0" && !@list;

    my @reasons;
    if (-f "$tests_dir/ask") {
      open my $ah, "<", "$tests_dir/ask" or bail();
      binmode $ah;
      while (my $ln = <$ah>) {
        $ln =~ s/\r?\n\z//;
        next unless valid_reason($ln);
        bail() if index($ln, "\0") >= 0;
        push @reasons, $ln;
      }
      close $ah;
    }

    my @deps;
    my $dep_file = $has_ask_first eq "1" ? "$tests_dir/ask-first" : "$tests_dir/ask";
    if (-f $dep_file) {
      open my $dh, "<", $dep_file or bail();
      binmode $dh;
      while (my $ln = <$dh>) {
        $ln =~ s/\r?\n\z//;
        next unless valid_dep($ln);
        bail() if index($ln, "\0") >= 0;
        push @deps, $ln;
      }
      close $dh;
    }

    # Ensure cache_dir exists; newly created directories get 0700.
    umask 0077;
    if (!-e $cache_dir) {
      eval { make_path($cache_dir, { mode => 0700 }) };
      bail() if $@;
    }
    bail() unless valid_dir();

    my ($fh, $tmp_path);
    for my $try (1 .. 16) {
      my $cand = sprintf("%s/.ocannl-reach-tmp.%s.%d.%06d", $cache_dir, $key, $$, int(rand(1000000)));
      if (sysopen($fh, $cand, O_WRONLY | O_CREAT | O_EXCL, 0600)) {
        $tmp_path = $cand;
        last;
      }
    }
    bail() unless defined $tmp_path;
    binmode $fh;
    my $ok = 1;
    $ok &&= print $fh "schema\tv1\n";
    $ok &&= print $fh "key\t$key\n";
    $ok &&= print $fh "tests\t$tests\n";
    $ok &&= print $fh "tests_verdict\t$tests_verdict\n";
    $ok &&= print $fh "tests_incomplete\t$tests_incomplete\n";
    $ok &&= print $fh "has_ask_first\t$has_ask_first\n";
    $ok &&= print $fh "tests_owed\t$tests_owed\n";
    $ok &&= print $fh "train_why\t$train_why\n";
    $ok &&= print $fh "linux_why\t$linux_why\n";
    $ok &&= print $fh "linux_leg_args\t$linux_leg_args\n";
    for my $n (@needs) { $ok &&= print $fh "need\t$n\n"; }
    for my $l (@list) { $ok &&= print $fh "list\t$l\n"; }
    for my $l (@sweep) { $ok &&= print $fh "sweep\t$l\n"; }
    for my $r (@reasons) { $ok &&= print $fh "reason_line\t$r\n"; }
    for my $d (@deps) { $ok &&= print $fh "dep\t$d\n"; }
    $ok &&= print $fh "end\tv1\n";
    $ok &&= close $fh;
    if (!$ok || !rename($tmp_path, $entry)) {
      unlink $tmp_path;
      bail();
    }

    # Best-effort retention: prune only owner-matching files in this tool's exact staging and
    # entry filename formats (stale staging >1h, entries >14d, cap at 256 entries).
    if (opendir my $cdh, $cache_dir) {
      my $now = time();
      my @entries;
      while (my $name = readdir($cdh)) {
        if ($name =~ /\A\.ocannl-reach-tmp\.[0-9a-f]{64}\.[0-9]+\.[0-9]{6}\z/) {
          my @st = lstat("$cache_dir/$name");
          unlink "$cache_dir/$name" if @st && -f _ && !-l _ && $st[4] == $< && ($now - $st[9]) > 3600;
        } elsif ($name =~ /\Areach-[0-9a-f]{64}\.v1\z/) {
          my @st = lstat("$cache_dir/$name");
          next unless @st && -f _ && !-l _ && $st[4] == $<;
          if (($now - $st[9]) > 14 * 86400) {
            unlink "$cache_dir/$name";
          } else {
            push @entries, [$st[9], $name];
          }
        }
      }
      closedir $cdh;
      if (@entries > 256) {
        @entries = sort { $b->[0] <=> $a->[0] } @entries;
        for my $i (256 .. $#entries) {
          unlink "$cache_dir/$entries[$i][1]";
        }
      }
    }
