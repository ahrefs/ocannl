# Companion Perl helpers for tools/codegen-corpus-diff.sh (gh-ocannl-2798;
# extracted into a standalone file compiled by @test/operations/scans under
# perl -c, following row T3 / gh-ocannl-2940).
#
# Closed subcommand dispatch (unknown subcommands or wrong arity exit 2):
#   resolve-out BASE_CORPUS OUT         verify OUT does not lie inside BASE_CORPUS
#   capture-env                         print sorted, escaped reaching OCANNL_* env
#   check-worktree-path DIR P1 P2       print yes/no if any file under DIR holds P1/P2
#   validate-base-key KEY SHA BE MODES ENV_FILE ALIAS_FILE
#                                       fail-closed validation of base.key
#   canon FILE                          canonicalize minted counters by first appearance
#   status-log-tail ME ROLE LOG MAX     print bounded ANSI-stripped tail to STDERR
#   classify-nocorpus MODE ALIAS PLAIN_OK BLOG HLOG
#                                       classify NO CORPUS dune logs against the closed
#                                       allowlist documented in tools/codegen-corpus-diff.sh
#
# Does not modify any file or directory on disk (reads inputs, prints to STDOUT/STDERR).

use strict;
use warnings;
use Cwd qw(abs_path);
use File::Find qw(find);
use File::Spec ();

sub slurp_lines {
  my ($path) = @_;
  open my $fh, "<", $path or die "cannot read $path: $!\n";
  my @l = <$fh>;
  close $fh;
  chomp @l;
  return @l;
}

sub cmd_resolve_out {
  @_ == 2 or do { print STDERR "usage: resolve-out BASE_CORPUS OUT\n"; exit 2; };
  my ($bc, $out_path) = @_;
  my $bc_real = abs_path($bc);
  die "cannot resolve --base-corpus '$bc'\n" unless defined $bc_real;
  $bc_real =~ s{/+$}{} unless $bc_real eq "/";
  my $abs = File::Spec->rel2abs($out_path);
  my $cur = "/";
  for my $c (split m{/}, $abs) {
    next if $c eq "" || $c eq ".";
    if ($c eq "..") {
      if (-e $cur) {
        my $up = abs_path("$cur/..");
        die "cannot resolve parent of --out '$out_path'\n" unless defined $up;
        $cur = $up;
      } else {
        $cur =~ s{/[^/]+$}{};
        $cur = "/" if $cur eq "";
      }
    } else {
      my $next = ($cur eq "/" ? "" : $cur) . "/$c";
      if (-e $next || -l $next) {
        my $res = abs_path($next);
        $cur = defined $res ? $res : $next;
      } else {
        $cur = $next;
      }
    }
  }
  $cur =~ s{/+$}{} unless $cur eq "/";
  if ($cur eq $bc_real || ($bc_real eq "/" ? 1 : index($cur, "$bc_real/") == 0)) {
    die "--out '$out_path' lies inside --base-corpus '$bc' (read-only base cannot hold --out)\n";
  }
  print "$cur\n";
}

sub cmd_capture_env {
  @_ == 0 or do { print STDERR "usage: capture-env\n"; exit 2; };
  for my $k (sort keys %ENV) {
    next unless $k =~ /^ocannl_/i;
    next if $k eq "OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY" || $k eq "OCANNL_AUTOTUNE_SEARCH";
    my $v = $ENV{$k};
    $v =~ s/\\/\\\\/g;
    $v =~ s/\n/\\n/g;
    $v =~ s/\r/\\r/g;
    $v =~ s/\0/\\0/g;
    print "env $k=$v\n";
  }
}

sub cmd_check_worktree_path {
  @_ == 3 or do { print STDERR "usage: check-worktree-path DIR P1 P2\n"; exit 2; };
  my ($dir, $p1, $p2) = @_;
  my $found = 0;
  find({
    no_chdir => 1,
    wanted => sub {
      return if $found || !-f $_;
      open my $fh, "<:raw", $_ or die "cannot read $_: $!\n";
      local $/;
      my $buf = <$fh>;
      close $fh;
      if (defined $buf && (
            ($p1 ne "" && index($buf, $p1) >= 0) ||
            ($p2 ne "" && index($buf, $p2) >= 0))) {
        $found = 1;
      }
    },
  }, $dir);
  print $found ? "yes\n" : "no\n";
}

sub cmd_validate_base_key {
  @_ == 6 or do {
    print STDERR "usage: validate-base-key KEY_FILE SHA BACKEND MODES ENV_FILE ALIAS_FILE\n";
    exit 2;
  };
  my ($key_file, $want_sha, $want_backend, $want_modes, $env_file, $alias_file) = @_;
  my @lines = slurp_lines($key_file);
  my (%seen, %scalar, %seen_env, %seen_alias, @got_env, @got_aliases);
  my $state = "scalars";
  my ($expect_env, $expect_aliases);
  for my $i (0 .. $#lines) {
    my $l = $lines[$i];
    if ($state eq "env") {
      if (@got_env < $expect_env) {
        $l =~ /^env ([^=]+)=(.*)$/ or die "corrupt base.key: expected env line at line " . ($i + 1) . "\n";
        die "corrupt base.key: duplicate env $1\n" if $seen_env{$1}++;
        push @got_env, $l;
        next;
      }
      $state = "after_env";
    }
    if ($state eq "aliases") {
      if (@got_aliases < $expect_aliases) {
        $l =~ /^alias (\@.+)$/ or die "corrupt base.key: expected alias line at line " . ($i + 1) . "\n";
        die "corrupt base.key: duplicate alias $1\n" if $seen_alias{$1}++;
        push @got_aliases, $1;
        next;
      }
      die "corrupt base.key: trailing line at line " . ($i + 1) . "\n";
    }
    $l =~ /^([a-z_]+)=(.*)$/ or die "corrupt base.key: malformed line " . ($i + 1) . "\n";
    my ($k, $v) = ($1, $2);
    die "corrupt base.key: duplicate field $k\n" if $seen{$k}++;
    if ($k =~ /^(?:format|base_sha|backend|modes|worktree_path_embedded)$/) {
      $state eq "scalars" or die "corrupt base.key: out-of-order field $k\n";
      $scalar{$k} = $v;
    } elsif ($k eq "env_count") {
      $state eq "scalars" or die "corrupt base.key: out-of-order field env_count\n";
      $v =~ /^(?:0|[1-9][0-9]*)$/ or die "corrupt base.key: invalid env_count '$v'\n";
      $expect_env = $v;
      $state = $v > 0 ? "env" : "after_env";
    } elsif ($k eq "alias_count") {
      ($state eq "after_env" || ($state eq "env" && @got_env == $expect_env))
        or die "corrupt base.key: out-of-order field alias_count\n";
      $v =~ /^(?:0|[1-9][0-9]*)$/ or die "corrupt base.key: invalid alias_count '$v'\n";
      $expect_aliases = $v;
      $state = "aliases";
    } else {
      die "corrupt base.key: unknown field $k\n";
    }
  }
  for my $req (qw(format base_sha backend modes worktree_path_embedded env_count alias_count)) {
    die "corrupt base.key: missing field $req\n" unless $seen{$req};
  }
  die "corrupt base.key: env_count=$expect_env but found " . scalar(@got_env) . " env line(s)\n"
    unless @got_env == $expect_env;
  die "corrupt base.key: alias_count=$expect_aliases but found " . scalar(@got_aliases) . " alias line(s)\n"
    unless @got_aliases == $expect_aliases;
  die "format mismatch: base corpus has format=$scalar{format}, expected 2\n"
    unless $scalar{format} eq "2";
  die "base_sha mismatch: base corpus has $scalar{base_sha}, current run has $want_sha\n"
    unless $scalar{base_sha} eq $want_sha;
  die "backend mismatch: base corpus has $scalar{backend}, current run has $want_backend\n"
    unless $scalar{backend} eq $want_backend;
  die "backend unresolved (auto): pin OCANNL_BACKEND or supply test/config/ocannl_config to reuse a base corpus\n"
    if $scalar{backend} eq "auto" || $want_backend eq "auto";
  die "modes mismatch: base corpus has '$scalar{modes}', current run has '$want_modes'\n"
    unless $scalar{modes} eq $want_modes;
  die "worktree_path_embedded mismatch: base corpus has worktree_path_embedded=$scalar{worktree_path_embedded} (cannot reuse a base corpus that embeds its worktree path at another path)\n"
    unless $scalar{worktree_path_embedded} eq "no";
  my @want_env = slurp_lines($env_file);
  my %ge = map { /^env ([^=]+)=(.*)$/ ? ($1 => $2) : () } @got_env;
  my %we = map { /^env ([^=]+)=(.*)$/ ? ($1 => $2) : () } @want_env;
  my %all_env = map { $_ => 1 } (keys %ge, keys %we);
  for my $k (sort keys %all_env) {
    my $gv = exists $ge{$k} ? "'$ge{$k}'" : "<unset>";
    my $wv = exists $we{$k} ? "'$we{$k}'" : "<unset>";
    die "ocannl_env mismatch ($k): base corpus had $gv, current run has $wv\n"
      if $gv ne $wv;
  }
  my @want_aliases = slurp_lines($alias_file);
  my %ga = map { $_ => 1 } @got_aliases;
  my %wa = map { $_ => 1 } @want_aliases;
  my @only_cur = grep { !$ga{$_} } @want_aliases;
  my @only_base = grep { !$wa{$_} } @got_aliases;
  if (@only_cur || @only_base) {
    my @parts;
    if (@only_cur) {
      my $sample = join(", ", @only_cur[0 .. ($#only_cur < 2 ? $#only_cur : 2)]);
      $sample .= ", ..." if @only_cur > 3;
      push @parts, scalar(@only_cur) . " added in current run ($sample)";
    }
    if (@only_base) {
      my $sample = join(", ", @only_base[0 .. ($#only_base < 2 ? $#only_base : 2)]);
      $sample .= ", ..." if @only_base > 3;
      push @parts, scalar(@only_base) . " only in base corpus ($sample)";
    }
    die "aliases mismatch: " . join("; ", @parts) . "\n";
  }
}

sub cmd_canon {
  @_ == 1 or do { print STDERR "usage: canon FILE\n"; exit 2; };
  my ($file) = @_;
  open my $fh, "<:raw", $file or die "cannot read $file: $!\n";
  local $/;
  my $text = <$fh>;
  close $fh or die "cannot close $file: $!\n";
  return unless defined $text;
  my (%i, %v, $n);
  my $re_i = qr/\b(?|()i(0|[1-9]\d*)(?=\b|_(?:chunk|lo|hi)\b)|((?:[lw]red_(?:v|partials)|vred_total)_)i(0|[1-9]\d*)(?=__\b)|(vred_)i(0|[1-9]\d*)(?=_(?:0|[1-9]\d*)_(?:0|[1-9]\d*)__\b))/;
  my $re_v = qr/\b(?|(v)(0|[1-9]\d*)(?=_)|(ocannl_acc_touched_)(0|[1-9]\d*)\b)/;
  (my $code = $text) =~ s{"(?:\\.|[^"\\\n])*"|/\*.*?\*/|//[^\n]*}{ }gs;
  $n = 0; $i{$2} //= $n++ while $code =~ /$re_i/g;
  $n = 0; $v{$2} //= $n++ while $code =~ /$re_v/g;
  $text =~ s/$re_i/exists $i{$2} ? "$1\0i$i{$2}" : "$1i$2"/ge;
  $text =~ s/$re_v/exists $v{$2} ? "\0$1$v{$2}" : "$1$2"/ge;
  binmode STDOUT;
  print $text;
}

sub cmd_status_log_tail {
  @_ == 4 or do { print STDERR "usage: status-log-tail ME ROLE LOG MAX\n"; exit 2; };
  my ($me, $role, $log, $max) = @_;
  open my $fh, "<", $log or do { print STDERR "$me:   $role log: (unreadable: $!)\n"; return; };
  my @ring;
  my $total = 0;
  while (my $l = <$fh>) {
    $l =~ s/\e\[[0-9;]*[A-Za-z]//g;
    $l =~ s/\r?\n\z//;
    $total++;
    push @ring, $l;
    shift @ring if @ring > $max;
  }
  close $fh;
  if ($total == 0) {
    print STDERR "$me:   $role log: (empty)\n";
    return;
  }
  if ($total > $max) {
    print STDERR "$me:   $role log (last $max of $total line(s)):\n";
  } else {
    print STDERR "$me:   $role log ($total line(s)):\n";
  }
  for my $l (@ring) {
    print STDERR "$me:     | $l\n";
  }
}

sub classify_one_nocorpus {
  my ($path, $dir, $base, $plain_ok) = @_;
  open my $fh, "<", $path or return "unclassified";
  local $/;
  my $txt = <$fh>;
  close $fh;
  return "unclassified" unless defined $txt;
  $txt =~ s/\e\[[0-9;]*[A-Za-z]//g;
  $txt =~ s/\r//g;
  $txt =~ s/\A(?:Entering directory '[^']*'\n)+//;
  $txt =~ s/(?:\nLeaving directory '[^']*')+\s*\z//;
  $txt =~ s/\A\s+//;
  $txt =~ s/\s+\z//;
  return "unclassified" if $txt eq "";
  if ($txt =~ /\AError:\s+Alias\s+"\Q$base\E"\s+specified\s+on\s+the\s+command\s+line\s+is\s+empty\.\s+It\s+is\s+not\s+defined\s+in\s+\Q$dir\E\s+or\s+any\s+of\s+its\s+descendants\.(?:\s+Hint:\s+did\s+you\s+mean[^\n]*)?\z/s) {
    return "empty-alias";
  }
  if ($txt =~ /\AFile "[^"]+\.expected", line [0-9]+, characters [0-9]+-[0-9]+:\n(?:(?:(?:\(cd (?:\x27[^\x27\n]+\x27|[^\s\x27\n]+) && )?(?:\x27(?:[^\x27\n]*\/)?git\x27|(?:[^\s\x27\n]*\/)?git) --no-pager diff --no-index [^\n]*\n)|(?:\(cd (?:\x27[^\x27\n]+\x27|[^\s\x27\n]+) && (?:\x27(?:[^\x27\n]*\/)?diff\x27|(?:[^\s\x27\n]*\/)?diff) -u [^\n]*\)\n)|(?:(?:\x27(?:[^\x27\n]*\/)?diff\x27|(?:[^\s\x27\n]*\/)?diff) -u [^\n]*\n))?(?:diff --git |--- )/s
      && $txt !~ /^Error:/m) {
    return $plain_ok ? "unlogged-golden" : "test-failure";
  }
  if ($txt =~ /\AFile "(?:[^"]*\/)?dune", lines? [0-9]+(?:-[0-9]+)?, characters [0-9]+-[0-9]+:\n(?:[0-9]+ \|[^\n]*\n)+(?:[ \t]*\^+\n)?/s
      && $txt !~ /^Error:/m) {
    if ($plain_ok && $txt =~ /^(?:FAIL|FAILED):/m) {
      return "unlogged-golden";
    }
    return "test-failure";
  }
  return "unclassified";
}

sub cmd_classify_nocorpus {
  @_ == 5 or do {
    print STDERR "usage: classify-nocorpus MODE ALIAS PLAIN_OK BLOG HLOG\n";
    exit 2;
  };
  my ($mode, $alias, $plain_ok, $blog, $hlog) = @_;
  my $bare = $alias;
  $bare =~ s/^\@//;
  my ($dir, $base);
  if ($bare =~ m{^(.*)/([^/]+)$}) {
    ($dir, $base) = ($1, $2);
  } else {
    ($dir, $base) = (".", $bare);
  }
  my $bk = classify_one_nocorpus($blog, $dir, $base, $plain_ok);
  my $hk = classify_one_nocorpus($hlog, $dir, $base, $plain_ok);
  print((($bk eq $hk && $bk ne "unclassified") ? $bk : "unclassified"), "\n");
}

my %dispatch = (
  "resolve-out"         => \&cmd_resolve_out,
  "capture-env"         => \&cmd_capture_env,
  "check-worktree-path" => \&cmd_check_worktree_path,
  "validate-base-key"   => \&cmd_validate_base_key,
  "canon"               => \&cmd_canon,
  "status-log-tail"     => \&cmd_status_log_tail,
  "classify-nocorpus"   => \&cmd_classify_nocorpus,
);

my $cmd = shift @ARGV;
if (!defined $cmd || !exists $dispatch{$cmd}) {
  my $shown = defined $cmd ? "'$cmd'" : "(none)";
  print STDERR "codegen-corpus-diff.pl: unknown subcommand $shown\n";
  exit 2;
}
$dispatch{$cmd}->(@ARGV);
