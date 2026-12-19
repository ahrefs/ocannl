    use strict; use warnings;
    use Cwd qw(realpath);
    use Digest::SHA ();
    use File::Basename qw(dirname);

    my ($root, $base, $head, $mb, $tests_max, $host_os, $host_arch,
        $dune_bin, $ocamlc_bin, $linux_scope_err, $linux_harness_all, @rest) = @ARGV;

    sub take_list {
      my $n = shift @rest;
      exit 1 unless defined $n && $n =~ /\A[0-9]+\z/ && @rest >= $n;
      return splice @rest, 0, $n;
    }
    my @scripts = take_list();
    my @renamed_scripts = take_list();
    my @linux_members = take_list();
    exit 1 if @rest;

    sub git_capture {
      my (@args) = @_;
      open my $fh, "-|", "git", "-C", $root, @args or exit 1;
      binmode $fh;
      local $/;
      my $out = <$fh>;
      close $fh or return (0, "");
      return (1, defined $out ? $out : "");
    }

    my ($ok_tree, $tree) = git_capture("rev-parse", "--verify", "--quiet", "HEAD^{tree}");
    exit 1 unless $ok_tree;
    $tree =~ s/\r?\n\z//;
    exit 1 unless $tree =~ /\A[0-9a-f]{40}\z/;

    # Refuse octopus merges (more than two parents).
    my ($has_p3) = git_capture("rev-parse", "--verify", "--quiet", "HEAD^3^{commit}");
    exit 1 if $has_p3;

    # Working tree and index must match HEAD^{tree} cleanly (no staged, modified, or untracked
    # non-ignored files, and no assume-unchanged/skip-worktree index flags that hide edits).
    my ($ok_st, $st_out) = git_capture("status", "--porcelain", "-z", "--untracked-files=normal");
    exit 1 unless $ok_st && length($st_out) == 0;
    my ($ok_ls, $ls_out) = git_capture("ls-files", "-v", "-z");
    exit 1 unless $ok_ls;
    for my $ent (split /\0/, $ls_out) {
      next unless length($ent);
      exit 1 unless $ent =~ /\AH /;
    }

    # Ignored non-directory files that affected-tests.sh copies into its probe (e.g.
    # dune-workspace, /ocannl_config). Any symlink or non-regular/unreadable ignored file bypasses.
    my ($ok_ig, $ig_out) = git_capture("ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory");
    exit 1 unless $ok_ig;
    my @ig_files = sort grep { length($_) && !m{/\z} } split /\0/, $ig_out;

    my $sha = Digest::SHA->new(256);
    sub feed { $sha->add(join("\0", @_), "\n"); }
    sub hash_file_bytes {
      my ($path) = @_;
      open my $fh, "<", $path or exit 1;
      binmode $fh;
      my $fsha = Digest::SHA->new(256);
      $fsha->addfile($fh);
      close $fh or exit 1;
      return $fsha->hexdigest;
    }

    feed("schema", "merge-build-reach-v3");
    feed("tests_max", $tests_max);
    feed("base", $base);
    feed("head", $head);
    feed("mb", $mb);
    feed("tree", $tree);
    feed("host_os", $host_os);
    feed("host_arch", $host_arch);
    feed("linux_scope_err", $linux_scope_err);
    feed("linux_harness_all", $linux_harness_all);
    feed("scripts", scalar(@scripts), @scripts);
    feed("renamed_scripts", scalar(@renamed_scripts), @renamed_scripts);
    feed("linux_members", scalar(@linux_members), @linux_members);

    for my $rel (@ig_files) {
      my $p = "$root/$rel";
      my @lst = lstat($p);
      exit 1 unless @lst && -f _ && !-l _ && -r $p;
      feed("ignored", $rel, hash_file_bytes($p));
    }

    my %prefixes;
    sub add_prefix {
      my ($dir) = @_;
      return unless defined $dir && length($dir) && -d $dir;
      my $rp = realpath($dir);
      $prefixes{$rp} = 1 if defined $rp && length($rp);
    }

    sub fingerprint_tool {
      my ($tag, $bin) = @_;
      if (!defined $bin || !length($bin)) {
        feed("tool", $tag, "absent");
        return;
      }
      my $rp = realpath($bin);
      exit 1 unless defined $rp && -f $rp && -r $rp;
      my @st = stat($rp);
      exit 1 unless @st;
      my $content = $st[7] <= 65536 ? hash_file_bytes($rp) : "-";
      feed("tool", $tag, $rp, $st[0], $st[1], $st[7], $st[9], $content);
      if ($rp =~ m{\A(.+)/bin/[^/]+\z}) {
        my $cand = $1;
        add_prefix($cand) if -d "$cand/.opam-switch" || -d "$cand/lib";
      }
    }

    fingerprint_tool("dune", $dune_bin);
    fingerprint_tool("ocamlc", $ocamlc_bin);
    add_prefix($ENV{OPAM_SWITCH_PREFIX}) if defined $ENV{OPAM_SWITCH_PREFIX};

    sub fingerprint_ext_file {
      my ($tag, $path) = @_;
      if (!defined $path || !length($path)) {
        feed("ext", $tag, "unset");
        return;
      }
      if (!-e $path && !-l $path) {
        feed("ext", $tag, "absent");
        return;
      }
      exit 1 unless -f $path && -r $path;
      feed("ext", $tag, hash_file_bytes($path));
    }

    my %scanned_lib_dirs;
    sub scan_lib_dir {
      my ($tag, $dir) = @_;
      if (!-d $dir) {
        feed("libdir", $tag, $dir, "absent");
        return;
      }
      my $rp = realpath($dir);
      exit 1 unless defined $rp;
      if ($scanned_lib_dirs{$rp}++) {
        feed("libdir_dup", $tag, $rp);
        return;
      }
      opendir my $dh, $rp or exit 1;
      my @entries = sort grep { $_ ne "." && $_ ne ".." } readdir($dh);
      closedir $dh;
      feed("libdir", $tag, $rp, scalar(@entries));
      for my $e (@entries) {
        my $ep = "$rp/$e";
        if ($e eq "dune-package" || $e eq "findlib.conf" || $e =~ /\AMETA(?:\..+)?\z/) {
          exit 1 unless -f $ep && -r $ep;
          feed("pkgflat", $tag, $e, hash_file_bytes($ep));
          next;
        }
        next unless -d $ep;
        for my $name ("dune-package", "META") {
          my $f = "$ep/$name";
          next unless -e $f || -l $f;
          exit 1 unless -f $f && -r $f;
          feed("pkgmeta", $tag, $e, $name, hash_file_bytes($f));
        }
      }
    }

    sub scan_findlib_conf {
      my ($tag, $path) = @_;
      fingerprint_ext_file($tag, $path);
      return unless defined $path && length($path) && -f $path && -r $path;
      my $conf_rp = realpath($path);
      exit 1 unless defined $conf_rp;
      my $conf_dir = dirname($conf_rp);
      open my $fh, "<", $conf_rp or exit 1;
      binmode $fh;
      local $/;
      my $body = <$fh>;
      close $fh or exit 1;
      return unless defined $body;
      my $i = 0;
      while ($body =~ /^\s*path\s*=\s*"([^"]*)"/mg) {
        for my $d (split /:/, $1, -1) {
          $i++;
          next unless length($d);
          $d = "$conf_dir/$d" unless $d =~ m{\A/};
          scan_lib_dir("$tag:path:$i", $d);
        }
      }
    }

    for my $pref (sort keys %prefixes) {
      feed("switch_prefix", $pref);
      for my $sf ("switch-state", "switch-config", "environment") {
        fingerprint_ext_file("opam:$pref:$sf", "$pref/.opam-switch/$sf");
      }
      scan_lib_dir("switch:$pref", "$pref/lib");
      scan_findlib_conf("switch_findlib:$pref", "$pref/lib/findlib.conf") if -e "$pref/lib/findlib.conf" || -l "$pref/lib/findlib.conf";
    }

    if (defined $ENV{OCAMLPATH} && length($ENV{OCAMLPATH})) {
      my $i = 0;
      for my $dir (split /:/, $ENV{OCAMLPATH}, -1) {
        $i++;
        next unless length($dir);
        scan_lib_dir("ocamlpath:$i", $dir);
      }
    }

    scan_findlib_conf("ocamlfind_conf", $ENV{OCAMLFIND_CONF});
    if (defined $ENV{DUNE_WORKSPACE} && length($ENV{DUNE_WORKSPACE})) {
      my $ws = $ENV{DUNE_WORKSPACE};
      $ws = "$root/$ws" unless $ws =~ m{\A/};
      fingerprint_ext_file("dune_workspace_env", $ws);
    } else {
      feed("ext", "dune_workspace_env", "unset");
    }

    my $dune_user_cfg;
    if (defined $ENV{XDG_CONFIG_HOME} && $ENV{XDG_CONFIG_HOME} =~ m{\A/}) {
      $dune_user_cfg = "$ENV{XDG_CONFIG_HOME}/dune/config";
    } elsif (defined $ENV{HOME} && $ENV{HOME} =~ m{\A/}) {
      $dune_user_cfg = "$ENV{HOME}/.config/dune/config";
    }
    fingerprint_ext_file("dune_user_config", $dune_user_cfg);

    my %keep_exact = map { $_ => 1 } qw(
      OPAM_SWITCH_PREFIX OPAMSWITCH OPAMROOT OCAMLFIND_CONF OCAMLPATH
      CAML_LD_LIBRARY_PATH OCAMLPARAM INSIDE_DUNE
      OCANNL_TOOL_AFFECTED_PROBE OCANNL_TOOL_AFFECTED_ARGS
    );
    my %skip_dune = map { $_ => 1 } qw(
      DUNE_BUILD_DIR DUNE_ROOT DUNE_TRACE
      DUNE_CACHE DUNE_CACHE_ROOT DUNE_CACHE_STORAGE_MODE DUNE_CACHE_TRANSPORT
    );
    for my $k (sort keys %ENV) {
      my $keep = 0;
      if ($keep_exact{$k}) {
        $keep = 1;
      } elsif ($k =~ /\ADUNE_/ && !$skip_dune{$k}) {
        $keep = 1;
      } elsif ($k =~ /\AOCANNL_/ && $k !~ /\AOCANNL_TOOL_/) {
        $keep = 1;
      }
      feed("env", $k, $ENV{$k}) if $keep;
    }

    print $sha->hexdigest, "\n";
