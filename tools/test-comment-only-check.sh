#!/usr/bin/env bash
# Controls for tools/comment-only-check.sh, the comment-and-whitespace equivalence check
# (gh-ocannl-2798), over a planted repository.
#
#   tools/test-comment-only-check.sh          # run every leg
#   tools/test-comment-only-check.sh --keep   # keep the scratch directory
#
# Its history: `base`; `comments`, where only comments, doc comments, whitespace and Markdown
# change; then, each from `comments`, one commit per thing a comment stripper can get wrong.
# Leg 1 is the point of the tool: the comment-only commits exit 0, each file classed as SAME,
# MOVED or PROSE, through a nested comment holding a string that closes a comment and a comment
# after a character literal holding a double quote. Leg 2 holds the negative controls, each a code
# edit a hand-rolled stripper can take for a comment or for whitespace, each exiting 1 with the
# file named CODE: a renamed identifier, an edit inside a string that reads like a comment, an
# edit inside a quoted string, two tokens merged by deleting the space between them. Leg 3 is the
# fail-closed allowlist: a dune file's comment, an added source, a mode change, a Markdown file's
# mode change or replacement by a symlink, and a source that no longer parses are not
# comment-only. Leg 4 narrows the diff with a pathspec and defaults HEAD to the checked-out
# commit. Leg 5 refuses what is no verdict, exit 2: an empty diff and the usage errors. Leg 6
# calls the engine itself with usage errors (exit 64) vs an unreadable file (exit 2), and pins
# that comment-only-check.sh distinguishes engine exit 64 from engine exit 2. Leg 7 holds the line directives: one
# naming another file is CODE; one moving the lines, one alone in an otherwise empty file (its
# quoted file name compared byte for byte), and one inserted restating the physical line are
# DIRECTIVE, exit 1; an unchanged one above a comment edit leaves the file MOVED, exit 0. Leg 8
# plants a file whose name holds a newline followed by a class name: escaped, it is one UNCHECKED
# row and counts as nothing else. Every leg checks the planted repository is left as it was and
# the subject's scratch directory removed.
#
# It needs git, dune and perl, and the engine (ppxlib and the repository's test_scan library) built
# in this checkout; without them every leg is a counted skip.
# affected-reads: tools/comment_only_check.ml tools/usage_refusal.ml test/support/scan_attempt.ml tools/dune-sexp.pl

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/comment-only-check.sh"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
harness_scratch test-comment-only-check
# A CI step does not carry setup-ocaml's switch on its PATH: load it as the other toolchain
# harnesses do, leaving a host with no opam to the counted skips below.
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null
harness_require git dune perl
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the build below scrubs them as the subject does.
# shellcheck source=credential-env.sh
. "$script_dir/credential-env.sh" || harness_abandon_run "cannot read $script_dir/credential-env.sh"
eval "$(credential_env_scrub_text)" ||
  harness_abandon_run "cannot remove credential variables:$credential_env_left"
# The engine the subject builds, built here first. Whether the host has the project's dependencies
# is asked apart from any build: the required external closure of `tools/comment_only_check` (its
# own `external_deps` plus those of every in-repository library reachable through `required`
# `internal_deps`) is derived from `dune describe external-lib-deps --context=default`, with
# `dune describe package-entries --context=default` mapping public libraries' local names to their
# public names (a workspace library with no dependencies of its own, such as `usage_refusal`, is
# omitted from `external-lib-deps` and contributes no externals). Every library in that closure
# must appear as installed in `dune installed-libraries`; any missing one is a host without the
# project's dependencies (CI's toolchain job), and skips every leg. With all of them installed,
# any failure of the build -- a type error, missing module, or undeclared dependency -- is a FAIL.
# Boundary: this gate reads only required library/ppx dependencies in `external-lib-deps` (not
# optional dependencies, rule-action executables or external CLI tools), and `external-lib-deps`
# classifies any library name absent from the workspace as external (so a misspelt library name is
# treated as missing here and fails under OCANNL_TOOL_HARNESS_STRICT=1 rather than reaching `dune
# build`; disabled `(optional)` public libraries are absent from `package-entries` and, if ever
# named locally, reach `dune build`). A dune holding the lock is no verdict.
# The builds go to a directory of this run's own, which the subject inherits through
# DUNE_BUILD_DIR: a dune busy in the checkout's _build (another harness, the caller's build) holds
# that directory's lock, and the libraries are then restored from the dune cache rather than shared.
root=$(CDPATH= cd -- "$script_dir/.." && pwd)
export DUNE_BUILD_DIR="$TMP/engine-build-dir"
engine_dir=$DUNE_BUILD_DIR
engine=$engine_dir/default/tools/comment_only_check.exe
lock_held() { # LOG
  grep -qE 'Another Dune instance is currently running|instance has locked the (_build|build) directory|Build requests require a watch-mode server' "$1"
}
if ! dune installed-libraries --root "$root" >"$TMP/installed" 2>"$TMP/installed.err"; then
  lock_held "$TMP/installed.err" &&
    harness_abandon_run "another dune holds the build directory's lock, so installed libraries could not be listed: run this again when that dune is done"
  report 1 "dune lists the installed libraries" "$(tr '\n' '|' <"$TMP/installed.err")"
  finish
fi
if ! dune describe external-lib-deps --context=default --display=quiet --root "$root" \
  >"$TMP/ext-deps" 2>"$TMP/ext-deps.err"; then
  lock_held "$TMP/ext-deps.err" &&
    harness_abandon_run "another dune holds the build directory's lock, so external library dependencies could not be described: run this again when that dune is done"
  report 1 "dune describes external library dependencies" "$(tr '\n' '|' <"$TMP/ext-deps.err")"
  finish
fi
if ! dune describe package-entries --context=default --display=quiet --root "$root" \
  >"$TMP/pkg-entries" 2>"$TMP/pkg-entries.err"; then
  lock_held "$TMP/pkg-entries.err" &&
    harness_abandon_run "another dune holds the build directory's lock, so package library names could not be described: run this again when that dune is done"
  report 1 "dune describes package entries" "$(tr '\n' '|' <"$TMP/pkg-entries.err")"
  finish
fi
engine_missing_external_libs() { # EXT_DEPS PKG_ENTRIES INSTALLED
  perl -e '
    use strict;
    use warnings;

    sub fail { die "engine external closure: $_[0]\n" }

    my ($sexp_pl, $ext_path, $pkg_path, $installed_path) = @ARGV;
    require $sexp_pl;
    DuneSexp->import();
    DuneSexp::set_fail(\&fail);

    sub slurp {
      open my $fh, "<", $_[0] or fail("cannot read $_[0]: $!");
      local $/;
      my $s = <$fh>;
      defined $s ? $s : "";
    }

    sub list_val {
      my ($v, $what) = @_;
      defined $v && ref $v or fail("expected a list in $what");
      return @$v;
    }

    sub fields_of {
      my ($v, $what) = @_;
      my %f;
      for my $e (list_val($v, $what)) {
        my ($k, $val) = pair($e, $what);
        $f{$k} = $val;
      }
      return \%f;
    }

    my $ext_top = parse_sexp(slurp($ext_path), "dune describe external-lib-deps");
    @$ext_top == 1 or fail("dune describe external-lib-deps printed " . scalar(@$ext_top) . " contexts, expected 1");
    my ($ctx, $entries) = pair($ext_top->[0], "dune describe external-lib-deps");
    $ctx eq "default" or fail("dune describe external-lib-deps reported context '\''$ctx'\'', expected '\''default'\''");

    my %lib;
    my @starts;
    for my $e (list_val($entries, "dune describe external-lib-deps")) {
      my ($kind, $raw_fields) = pair($e, "dune describe external-lib-deps");
      my $f = fields_of($raw_fields, "dune describe external-lib-deps ($kind)");
      if ($kind eq "library") {
        my @names = map { atom($_, "library names") } list_val($f->{names}, "library names");
        @names == 1 or fail("expected 1 library name in external-lib-deps, got " . scalar(@names));
        !exists $lib{$names[0]} or fail("duplicate library '\''$names[0]'\'' in external-lib-deps");
        $lib{$names[0]} = $f;
      } elsif ($kind eq "executables") {
        my $dir = atom($f->{source_dir}, "executables source_dir");
        my @names = map { atom($_, "executables names") } list_val($f->{names}, "executables names");
        if ($dir eq "tools" && grep { $_ eq "comment_only_check" } @names) {
          push @starts, $f;
        }
      }
    }
    @starts == 1 or fail("expected 1 tools/comment_only_check stanza in external-lib-deps, got " . scalar(@starts));

    my $pkg_top = parse_sexp(slurp($pkg_path), "dune describe package-entries");
    @$pkg_top == 1 or fail("dune describe package-entries printed " . scalar(@$pkg_top) . " top-level forms, expected 1");
    my %local_to_pub;
    for my $pkg_entry (list_val($pkg_top->[0], "dune describe package-entries")) {
      my ($pkg, $items) = pair($pkg_entry, "dune describe package-entries");
      for my $it (list_val($items, "package '\''$pkg'\'' entries")) {
        my $top = fields_of($it, "package '\''$pkg'\'' item");
        my $ent = fields_of($top->{entry}, "package '\''$pkg'\'' entry");
        next unless defined $ent->{section} && !ref $ent->{section} && $ent->{section} eq "LIB";
        my $src = $ent->{src};
        next unless defined $src && ref $src && @$src == 2 && !ref $src->[0] && $src->[0] eq "In_build_dir" && !ref $src->[1];
        my $dst = atom($ent->{dst}, "package '\''$pkg'\'' entry dst");
        next if $dst =~ m{^__private__/} || $dst =~ m{(?:^|/)\.};
        if ($src->[1] =~ m{^\Q$ctx\E/(?:.+/)?\.([^/]+)\.objs/}) {
          my $local = $1;
          my $pub = $dst =~ m{^(.+)/[^/]+$} ? do { (my $sub = $1) =~ s{/}{.}g; "$pkg.$sub" } : $pkg;
          $local_to_pub{$local}{$pub} = 1;
        }
      }
    }

    my @queue = ($starts[0]);
    my %seen_lib;
    my %ext_req;
    while (@queue) {
      my $node = shift @queue;
      for my $d (list_val($node->{external_deps}, "external_deps")) {
        my ($name, $kind) = pair($d, "external_deps");
        $kind = atom($kind, "external_deps kind");
        if ($kind eq "required") { $ext_req{$name} = 1 }
        elsif ($kind ne "optional") { fail("unexpected external_deps kind '\''$kind'\'' for '\''$name'\''") }
      }
      for my $d (list_val($node->{internal_deps}, "internal_deps")) {
        my ($name, $kind) = pair($d, "internal_deps");
        $kind = atom($kind, "internal_deps kind");
        next if $kind eq "optional";
        $kind eq "required" or fail("unexpected internal_deps kind '\''$kind'\'' for '\''$name'\''");
        my $canon = $name;
        if (!exists $lib{$canon} && exists $local_to_pub{$canon}) {
          my @pubs = sort keys %{$local_to_pub{$canon}};
          @pubs == 1 or fail("local library name '\''$canon'\'' maps to multiple public names: " . join(", ", @pubs));
          $canon = $pubs[0];
        }
        next if $seen_lib{$canon}++;
        push @queue, $lib{$canon} if exists $lib{$canon};
      }
    }
    keys %ext_req or fail("tools/comment_only_check resolved to an empty required external closure");

    open my $ifh, "<", $installed_path or fail("cannot read $installed_path: $!");
    my %installed;
    while (my $line = <$ifh>) {
      next if $line =~ /\(unavailable\b/;
      $installed{$1} = 1 if $line =~ /^([^\s(]+)(?:\s|$)/;
    }
    for my $lib (sort keys %ext_req) {
      print "$lib\n" unless $installed{$lib};
    }
  ' "$script_dir/dune-sexp.pl" "$1" "$2" "$3"
}
if ! engine_missing_external_libs "$TMP/ext-deps" "$TMP/pkg-entries" "$TMP/installed" >"$TMP/missing-libs" 2>"$TMP/closure.err"; then
  report 1 "the engine's external library closure is computed" "$(tr '\n' '|' <"$TMP/closure.err")"
  finish
fi
if [ -s "$TMP/missing-libs" ]; then
  missing_libs=$(tr '\n' ' ' <"$TMP/missing-libs" | sed 's/ $//')
  skip "every leg: the engine needs ppxlib and the repository's test_scan library built" \
    "dune lists no installed external library required by the engine's closure: $missing_libs"
  finish
fi
if ! dune build --root "$root" tools/comment_only_check.exe >"$TMP/engine-build" 2>&1; then
  lock_held "$TMP/engine-build" &&
    harness_abandon_run "another dune holds the build directory's lock, so the engine could not be built: run this again when that dune is done"
  report 1 "the engine builds" "$(tail -n 12 "$TMP/engine-build" | tr '\n' '|')"
  finish
fi

# The fixture's own git: no ambient configuration, identity or repository selection.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

R=$TMP/repo
mkdir -p "$R/src" "$TMP/subject-tmp"
cat >"$R/src/a.ml" <<'EOF'
(* A planted module. *)
let total x y = x + y (* the sum *)
let banner = "(* not a comment *)"
let quoted = {|kept (* verbatim *)|}
let quote_char = '"'
let apply f x = f x
EOF
cat >"$R/src/a.mli" <<'EOF'
val total : int -> int -> int
(** [total x y] adds. *)

val banner : string
EOF
printf '# Notes\n\nOne line.\n' >"$R/notes.md"
printf '; a dune comment\n(library (name a))\n' >"$R/src/dune"
commit() { # TAG MESSAGE
  git -C "$R" add -A && git -C "$R" commit -q -m "$2" && git -C "$R" tag "$1"
}
edit() { # FILE FROM TO: replace the one line FROM of FILE by TO
  harness_line_mutant "$R/$1" "$TMP/edit" "$2" "$3" && mv "$TMP/edit" "$R/$1"
}
fixture_ok=1
{ git -C "$R" init -q && commit base 'base'; } || fixture_ok=0
# Comment-only: an edited comment on a code line (positions kept), a doc comment moved above its
# value (positions moved), a nested comment holding a string that closes a comment, a reflowed
# expression, and prose.
{ edit src/a.ml 'let total x y = x + y (* the sum *)' 'let total x y = x + y (* the sum, edited *)' &&
  edit src/a.ml "let quote_char = '\"'" "let quote_char = '\"' (* a double quote *)" &&
  edit src/a.ml 'let apply f x = f x' '(* apply: "*)" (* nested *) *)
let apply f
    x = f x' &&
  printf '(** [total x y] adds [x] and [y]. *)\nval total : int -> int -> int\n\nval banner : string\n' \
    >"$R/src/a.mli" &&
  printf '# Notes\n\nTwo lines\nnow.\n' >"$R/notes.md" &&
  commit comments 'comments only'; } || fixture_ok=0
from_comments() { # TAG MESSAGE FILE FROM TO: one edit on top of `comments`
  git -C "$R" checkout -q comments && edit "$3" "$4" "$5" && commit "$1" "$2"
}
from_comments renamed 'an identifier renamed' src/a.ml 'let total x y = x + y (* the sum, edited *)' \
  'let total x z = x + z (* the sum, edited *)' || fixture_ok=0
from_comments in_string 'a string that reads like a comment' src/a.ml 'let banner = "(* not a comment *)"' \
  'let banner = "(* not a comment! *)"' || fixture_ok=0
from_comments in_quoted 'a quoted string' src/a.ml 'let quoted = {|kept (* verbatim *)|}' \
  'let quoted = {|kept (* verbatim, edited *)|}' || fixture_ok=0
from_comments merged 'two tokens merged' src/a.ml '    x = f x' '    x = fx' || fixture_ok=0
from_comments inplace 'a comment edited in place' src/a.ml 'let total x y = x + y (* the sum, edited *)' \
  'let total x y = x + y (* the total *)' || fixture_ok=0
from_comments dune_comment 'a dune comment' src/dune '; a dune comment' '; ocannl-backend: cc -- planted' ||
  fixture_ok=0
{ git -C "$R" checkout -q comments && printf 'let b = 1\n' >"$R/src/b.ml" && commit added 'a source added'; } ||
  fixture_ok=0
{ git -C "$R" checkout -q comments && chmod +x "$R/src/a.ml" && commit mode 'a mode change'; } || fixture_ok=0
{ git -C "$R" checkout -q comments && chmod +x "$R/notes.md" && commit md_mode 'a Markdown mode change'; } ||
  fixture_ok=0
{ git -C "$R" checkout -q comments && rm "$R/notes.md" && ln -s src/a.ml "$R/notes.md" &&
  commit md_link 'Markdown replaced by a symlink'; } || fixture_ok=0
from_comments unparsed 'a source that does not parse' src/a.ml 'let apply f' 'let apply f (' || fixture_ok=0
{ git -C "$R" checkout -q comments && printf '# 1 "a.ml"\nlet source = __FILE__\n' >"$R/src/d.ml" &&
  commit dir_a 'a source under a line directive'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_a && printf '# 1 "b.ml"\nlet source = __FILE__\n' >"$R/src/d.ml" &&
  commit dir_b 'the directive names another file'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_a && printf '# 5 "a.ml"\nlet source = __FILE__\n' >"$R/src/d.ml" &&
  commit dir_c 'the directive moves the lines'; } || fixture_ok=0
{ git -C "$R" checkout -q comments && printf '# 1 "x.ml"\n' >"$R/src/e.ml" &&
  commit dir_empty_a 'a source holding only a line directive'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_empty_a && printf '# 1 "y.ml"\n' >"$R/src/e.ml" &&
  commit dir_empty_b 'the lone directive names another file'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_empty_a && printf '# 1 "a  b.ml"\n' >"$R/src/e.ml" &&
  commit dir_space_a 'a lone directive whose file name holds two blanks'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_space_a && printf '# 1 "a b.ml"\n' >"$R/src/e.ml" &&
  commit dir_space_b 'the file name holds one blank'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_empty_a && printf '# 1 "x.ml" 1 3\n' >"$R/src/e.ml" &&
  commit dir_flags_a 'a lone directive with cpp flags'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_flags_a && printf '# 1 "x.ml" 1\t3\n' >"$R/src/e.ml" &&
  commit dir_flags_b 'a tab between its flags'; } || fixture_ok=0
{ git -C "$R" checkout -q comments && printf 'let n = __LINE__\n' >"$R/src/n.ml" &&
  commit line_a 'a source reading its line'; } || fixture_ok=0
{ git -C "$R" checkout -q line_a && printf '# 2 "src/n.ml"\nlet n = __LINE__\n' >"$R/src/n.ml" &&
  commit line_b 'a directive inserted, restating the physical line'; } || fixture_ok=0
{ git -C "$R" checkout -q dir_a && printf '# 1 "a.ml"\n(* a comment *)\nlet source = __FILE__\n' >"$R/src/d.ml" &&
  commit dir_moved 'a comment under an unchanged directive'; } || fixture_ok=0
{ git -C "$R" checkout -q comments && printf 'x\n' >"$R/notes
PROSE" && commit newline_path 'a file whose name holds a newline'; } || fixture_ok=0
git -C "$R" checkout -q comments || fixture_ok=0
snapshot() {
  git -C "$R" rev-parse HEAD
  git -C "$R" status --porcelain --untracked-files=all
}
snapshot >"$TMP/before" 2>&1 || fixture_ok=0

out="$TMP/out" err="$TMP/err"
run() { # run the subject on the planted repository; status in $rc, stdout in $out, stderr in $err
  rc=0
  TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" "$@" >"$out" 2>"$err" || rc=$?
}
expect_rc() { # LABEL WANT [STDERR-REASON]; exit 2 and 64 always need their reason
  if [ "$rc" = "$2" ] &&
    { { [ "$2" != 2 ] && [ "$2" != 64 ]; } || { [ -n "${3:-}" ] && grep -qF -- "$3" "$err"; }; }; then
    report 0 "$1 exits $2${3:+: $3}"
  else report 1 "$1 exits $2${3:+: $3}" "exited $rc; stdout: $(head -n 12 "$out" | tr '\n' '|') stderr: $(tail -n 12 "$err" | tr '\n' '|')"
  fi
}
has() { # LABEL FILE FIXED-LINE: FILE carries exactly this line
  if grep -qxF -- "$3" "$2"; then report 0 "$1"
  else report 1 "$1" "no line '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  fi
}
untouched() { # the planted repository as the fixture left it, the subject's scratch removed
  snapshot >"$TMP/after" 2>&1
  if cmp -s "$TMP/before" "$TMP/after"; then report 0 "the planted repository is left as it was"
  else report 1 "the planted repository is left as it was" "$(diff "$TMP/before" "$TMP/after" | tr '\n' '|')"
  fi
  if [ -z "$(ls -A "$TMP/subject-tmp")" ]; then report 0 "the subject's scratch directory is removed"
  else report 1 "the subject's scratch directory is removed" "left: $(ls -A "$TMP/subject-tmp" | tr '\n' ' ')"
  fi
}
fixture() { # abandon the leg when the shared fixture is not what its checks assume
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted repository could not be built"; return 1; }
}
short() { git -C "$R" rev-parse --short=12 "$1"; }

leg1() {
  fixture || return
  run base comments
  expect_rc "a comment-only commit" 0
  has "the moved doc comment shifts the interface: MOVED, with no position reader" "$out" \
    'MOVED     src/a.mli  (position readers: -)'
  has "the implementation's new comment lines move its code: MOVED" "$out" \
    'MOVED     src/a.ml  (position readers: -)'
  has "Markdown is PROSE" "$out" 'PROSE     notes.md'
  has "the verdict counts them" "$err" \
    "comment-only-check: comment-only: 3 file(s) between $(short base) and $(short comments): 0 SAME, 2 MOVED, 1 PROSE"
  untouched
  run comments inplace
  expect_rc "a comment edited in place" 0
  has "leaves its code where it was: SAME" "$out" 'SAME      src/a.ml'
  untouched
}
harness_leg_run '1: comment-only commits exit 0, their files SAME, MOVED or PROSE' leg1

leg2() {
  fixture || return
  local tag line
  for tag in renamed in_string in_quoted merged; do
    run comments "$tag"
    expect_rc "negative control: $(git -C "$R" log -1 --format=%s "$tag")" 1
    line=$(grep -F 'src/a.ml' "$out")
    case $line in
      'CODE      src/a.ml  (first difference: base line '*) report 0 "  and names src/a.ml CODE" ;;
      *) report 1 "  and names src/a.ml CODE" "report: $(tr '\n' '|' <"$out")" ;;
    esac
  done
  run comments renamed
  has "the first difference is located on both sides" "$out" \
    'CODE      src/a.ml  (first difference: base line 2, head line 2)'
  has "the verdict says NOT comment-only" "$err" \
    "comment-only-check: NOT comment-only: 1 file(s) between $(short comments) and $(short renamed): 0 SAME, 0 MOVED, 0 PROSE; 1 CODE, 0 DIRECTIVE, 0 ADDED, 0 DELETED, 0 MODE, 0 UNPARSED, 0 UNCHECKED"
  untouched
}
harness_leg_run '2: negative controls: a code edit hidden among comment syntax exits 1 as CODE' leg2

leg3() {
  fixture || return
  run comments dune_comment
  expect_rc "a dune file's comment" 1
  has "is UNCHECKED: comments outside OCaml can carry meaning" "$out" 'UNCHECKED src/dune'
  run comments added
  expect_rc "an added source" 1
  has "is ADDED" "$out" 'ADDED     src/b.ml'
  run comments mode
  expect_rc "a mode change" 1
  has "is MODE" "$out" 'MODE      src/a.ml'
  run comments md_mode
  expect_rc "a Markdown file's mode change" 1
  has "is MODE, not PROSE" "$out" 'MODE      notes.md'
  run comments md_link
  expect_rc "a Markdown file replaced by a symlink" 1
  has "is UNCHECKED, not PROSE" "$out" 'UNCHECKED notes.md'
  run comments unparsed
  expect_rc "a source that no longer parses" 1
  if grep -q '^UNPARSED  src/a.ml  (head: ' "$out"; then report 0 "is UNPARSED, its side named"
  else report 1 "is UNPARSED, its side named" "$(tr '\n' '|' <"$out")"
  fi
  untouched
}
harness_leg_run '3: outside the allowlist, added, re-moded or unparsable files are not comment-only' leg3

leg4() {
  fixture || return
  run base renamed -- notes.md src/a.mli
  expect_rc "a pathspec leaving the code edit out" 0
  has "counts only what it selects" "$err" \
    "comment-only-check: comment-only: 2 file(s) between $(short base) and $(short renamed): 0 SAME, 1 MOVED, 1 PROSE"
  run base
  expect_rc "HEAD defaulting to the checked-out commit" 0
  has "which is comments" "$err" \
    "comment-only-check: comment-only: 3 file(s) between $(short base) and $(short comments): 0 SAME, 2 MOVED, 1 PROSE"
  untouched
}
harness_leg_run '4: a pathspec narrows the diff, and HEAD defaults to the checked-out commit' leg4

leg5() {
  fixture || return
  run comments comments
  expect_rc "a revision against itself" 2 \
    "comment-only-check: no file changed between $(short comments) and $(short comments): nothing to check"
  run base comments -- src/none.ml
  expect_rc "a pathspec matching no change" 2 "nothing to check"
  run
  expect_rc "no revision" 2 "comment-only-check: usage: tools/comment-only-check.sh"
  run base comments renamed
  expect_rc "three revisions" 2 "comment-only-check: usage: tools/comment-only-check.sh"
  run base no-such-revision
  expect_rc "an unresolvable revision" 2 'comment-only-check: HEAD does not resolve to a commit: no-such-revision'
  run --frobnicate base
  expect_rc "an unknown option" 2 "comment-only-check: unknown option '--frobnicate'"
  untouched
}
harness_leg_run '5: an empty diff and usage errors exit 2' leg5

leg6() {
  fixture || return
  printf 'let x = 1\n' >"$TMP/x.ml"
  rc=0
  "$engine" a.ml "$TMP/x.ml" >"$out" 2>"$err" || rc=$?
  expect_rc "the engine given an incomplete triple" 64 \
    "comment_only_check: usage: comment_only_check.exe (PATH BASE-FILE HEAD-FILE)..."
  rc=0
  "$engine" a.sh "$TMP/x.ml" "$TMP/x.ml" >"$out" 2>"$err" || rc=$?
  expect_rc "the engine given a path outside .ml and .mli" 64 "comment_only_check: not an .ml or .mli path: a.sh"
  rc=0
  "$engine" a.ml "$TMP/x.ml" "$TMP/none.ml" >"$out" 2>"$err" || rc=$?
  expect_rc "the engine given a file it cannot read" 2 "comment_only_check: $TMP/none.ml"
  rc=0
  "$engine" "$(printf 'a\tb.ml')" "$TMP/x.ml" "$TMP/x.ml" >"$out" 2>"$err" || rc=$?
  expect_rc "the engine given a PATH holding a tab" 64 'comment_only_check: a PATH holds a tab or a newline: a\tb.ml'

  # Wrapper distinguishes engine exit 64 (usage refusal) from engine exit 2 (runtime failure/crash).
  local stub_bin="$TMP/leg6-stubs" stub_build="$TMP/leg6-build" stub_eng
  stub_eng="$stub_build/default/tools/comment_only_check.exe"
  mkdir -p "$stub_bin" "$(dirname "$stub_eng")"
  printf '#!/bin/sh\nexit 0\n' >"$stub_bin/dune"
  printf '#!/bin/sh\necho "comment_only_check: planted refusal" >&2\nexit "${STUB_ENGINE_RC}"\n' >"$stub_eng"
  chmod +x "$stub_bin/dune" "$stub_eng"
  rc=0
  PATH="$stub_bin:$PATH" DUNE_BUILD_DIR="$stub_build" STUB_ENGINE_RC=64 \
    TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" base comments >"$out" 2>"$err" || rc=$?
  expect_rc "wrapper when engine exits 64" 64 "refused its arguments (exit 64)"
  rc=0
  PATH="$stub_bin:$PATH" DUNE_BUILD_DIR="$stub_build" STUB_ENGINE_RC=2 \
    TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" base comments >"$out" 2>"$err" || rc=$?
  expect_rc "wrapper when engine exits 2" 2 "failed (exit 2)"
  untouched
}
harness_leg_run '6: engine usage refusals exit 64 (unreadable stays 2) and wrapper tells them apart' leg6

leg7() {
  fixture || return
  run dir_a dir_b
  expect_rc "a line directive naming another file" 1
  has "is CODE" "$out" 'CODE      src/d.ml  (first difference: base line 1, head line 1)'
  run dir_a dir_c
  expect_rc "a line directive moving the lines" 1
  has "is DIRECTIVE, not MOVED" "$out" 'DIRECTIVE src/d.ml'
  run dir_empty_a dir_empty_b
  expect_rc "a lone directive naming another file, the tree empty on both sides" 1
  has "is DIRECTIVE, not SAME" "$out" 'DIRECTIVE src/e.ml'
  run dir_space_a dir_space_b
  expect_rc "a lone directive's file name losing a blank" 1
  has "is DIRECTIVE: the quoted name is compared byte for byte" "$out" 'DIRECTIVE src/e.ml'
  run dir_flags_a dir_flags_b
  expect_rc "a tab instead of a blank between a directive's flags" 0
  has "is SAME: the flags are compared field by field" "$out" 'SAME      src/e.ml'
  run line_a line_b
  expect_rc "a directive inserted that restates the physical line" 1
  has "is DIRECTIVE, not MOVED" "$out" 'DIRECTIVE src/n.ml'
  run dir_a dir_moved
  expect_rc "a comment added under an unchanged directive" 0
  has "is MOVED: the directive itself did not change" "$out" 'MOVED     src/d.ml  (position readers: __FILE__ x1)'
  untouched
}
harness_leg_run '7: a line directive edited, inserted or emptied is no comment edit; one kept is' leg7

leg8() {
  fixture || return
  run comments newline_path
  expect_rc "a file whose name holds a newline and a class name" 1
  has "is one UNCHECKED row, its newline escaped" "$out" 'UNCHECKED notes\nPROSE'
  has "and counts as nothing else" "$err" \
    "comment-only-check: NOT comment-only: 1 file(s) between $(short comments) and $(short newline_path): 0 SAME, 0 MOVED, 0 PROSE; 0 CODE, 0 DIRECTIVE, 0 ADDED, 0 DELETED, 0 MODE, 0 UNPARSED, 1 UNCHECKED"
  untouched
}
harness_leg_run '8: a path holding a newline is escaped, one row, one count' leg8

leg9() {
  local sdir="$TMP/leg9-sexp"
  mkdir -p "$sdir"
  printf '()\n' >"$sdir/pkg"
  : >"$sdir/installed"
  # Fixture covering every Dune quoted-string escape form (\\, \", \', \%, \n, \r, \t, \b,
  # 3-digit decimal \065='A', 2-digit hex \x42='B', and \\n non-double-decoding): the
  # executable's internal_deps uses the escaped forms, while the library's names uses the
  # equivalent literal/alternate forms, so needed_ext_lib is reached iff every escape decodes
  # identically.
  perl -e '
    my $esc = q{"e_\\\\_\\"_\\'\''_\\%_\\n_\\r_\\t_\\b_\\065_\\x42_\\\\n"};
    my $lit = "\"e_\\092_\\x22_\x27_%_\n_\r_\t_\b_A_B_\\092n\"";
    print "(default (\n";
    print "  (executables ((names (comment_only_check)) (source_dir tools) (external_deps ()) (internal_deps (($esc required)))))\n";
    print "  (library ((names ($lit)) (source_dir support) (external_deps ((needed_ext_lib required))) (internal_deps ())))\n";
    print "))\n";
  ' >"$sdir/ext-ok"
  rc=0
  engine_missing_external_libs "$sdir/ext-ok" "$sdir/pkg" "$sdir/installed" >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = needed_ext_lib ]; then
    report 0 "closure reader decodes every Dune escape form identically across internal_deps and library names"
  else
    report 1 "closure reader decodes every Dune escape form identically across internal_deps and library names" \
      "rc=$rc out=$(cat "$out" | tr '\n' '|') err=$(cat "$err" | tr '\n' '|')"
  fi

  # Negative controls: unknown escape, out-of-range decimal escape, and unbalanced paren
  # all fail closed with byte-offset and context diagnostics.
  printf '(default ((executables ((names ("bad\\q"))))))\n' >"$sdir/ext-badesc"
  rc=0
  engine_missing_external_libs "$sdir/ext-badesc" "$sdir/pkg" "$sdir/installed" >"$out" 2>"$err" || rc=$?
  if [ "$rc" != 0 ] && grep -qF 'invalid escape sequence in dune describe external-lib-deps at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 "closure reader refuses unknown escape with byte offset and context"
  else
    report 1 "closure reader refuses unknown escape with byte offset and context" "rc=$rc err=$(cat "$err" | tr '\n' '|')"
  fi

  printf '(default ((executables ((names ("bad\\256"))))))\n' >"$sdir/ext-baddec"
  rc=0
  engine_missing_external_libs "$sdir/ext-baddec" "$sdir/pkg" "$sdir/installed" >"$out" 2>"$err" || rc=$?
  if [ "$rc" != 0 ] && grep -qF 'out-of-range decimal escape \256 in dune describe external-lib-deps at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 "closure reader refuses out-of-range decimal escape with byte offset and context"
  else
    report 1 "closure reader refuses out-of-range decimal escape with byte offset and context" "rc=$rc err=$(cat "$err" | tr '\n' '|')"
  fi

  printf '(default ())\n)\n' >"$sdir/ext-unbal"
  rc=0
  engine_missing_external_libs "$sdir/ext-unbal" "$sdir/pkg" "$sdir/installed" >"$out" 2>"$err" || rc=$?
  if [ "$rc" != 0 ] && grep -qF 'unbalanced output from dune describe external-lib-deps at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 "closure reader refuses unbalanced paren with byte offset and context"
  else
    report 1 "closure reader refuses unbalanced paren with byte offset and context" "rc=$rc err=$(cat "$err" | tr '\n' '|')"
  fi

  printf '(default (\n' >"$sdir/ext-unclosed"
  rc=0
  engine_missing_external_libs "$sdir/ext-unclosed" "$sdir/pkg" "$sdir/installed" >"$out" 2>"$err" || rc=$?
  if [ "$rc" != 0 ] && grep -qF 'unbalanced output from dune describe external-lib-deps (2 list(s) left open) at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 "closure reader refuses unclosed list with byte offset and context"
  else
    report 1 "closure reader refuses unclosed list with byte offset and context" "rc=$rc err=$(cat "$err" | tr '\n' '|')"
  fi
}
harness_leg_run '9: shared Dune sexp reader decodes every escape form and keeps offset diagnostics' leg9

finish
