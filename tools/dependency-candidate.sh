#!/usr/bin/env bash
# Try a commit of a GPU binding package against master and the consumer checkout, without changing
# the opam switch: the recipe of docs/agent-notes/build-and-test.md ("Testing a dependency
# candidate"), as one command per machine (gh-ocannl-3240).
# Usage: tools/dependency-candidate.sh [-C CONSUMER] [-j N] [--source REPO] [--master REV] --out DIR PACKAGE REV
#
# PACKAGE is cudajit, hipjit or metal, on a box with that package's toolkit and device. REV is a
# commit, tag or branch of it, cloned from github.com/lukstafi, or from REPO (a URL or an absolute
# path). The candidate is built and installed into DIR/prefix, where DIR must not exist yet, and
# put first on OCAMLPATH. CONSUMER defaults to the repository holding this script; its HEAD commit
# is what is tried, so one with uncommitted changes is refused. Master is the branch's tip, fetched
# from CONSUMER's remote for lukstafi/ocannl-staging, or REV of --master, as CONSUMER has it.
#
# Each of the two is checked out in a throwaway worktree and built there through its own
# tools/test-run.sh, from an empty build directory, in the dev profile and without dune's cache. Per
# tree, each of these must hold:
#   build         `@check` and bin/device_props.exe build
#   alerts        and print no deprecation alert
#   compile       the commands compiling arrayjit's backend library name PACKAGE's directories
#   link          the command linking bin/device_props.exe names archives (.cmxa) of PACKAGE. In both,
#                 and in every other command of the build, each path through a `lib/PACKAGE` directory
#                 lies in the prefix
#   stand-in      `@arrayjit/vendor_stubs/PACKAGE/runtest` compares the checked-in interfaces with the
#                 candidate's and agrees. Master's verbatim copies may differ instead, and nothing
#                 else there may fail, which the table says: then the pin and the promoted copies land
#                 together. A hand-written stand-in the candidate no longer fits (metal's runtime.mli,
#                 hipjit's hip_ffi.mli) fails in master too: that is for the PR to explain
#   device_props  that executable answers for the backend, within a minute (ten on macOS, whose
#                 malware scan can hold a fresh executable's start for minutes)
# `ocamlfind query PACKAGE` must name the prefix too. A check that was not made fails like one that
# did not hold, whatever the reason.
#
# stdout is the evidence for the PR, in Markdown, also kept as DIR/evidence.md; stderr the progress.
# The builds' own output is in DIR, and their logs in the run records it names.
#
# Exit status: 0 everything holds, 1 something does not, 2 no evidence: a usage error, a refusal
# above, or a candidate that does not resolve, build or install.
#
# Boundary: the three packages above, which have a backend and a stand-in; the recipe's text is for
# any other. It reads paths as dune prints them for an opam or `dune install` layout, `.../lib/PACKAGE`.
# It installs nothing outside DIR, promotes nothing, and runs no test but the stand-in check: the
# tests the change affects are to be run against the same prefix, which is why DIR stays.
# On a fleet box run it in a GPU slot (`fleet-worker.sh execution slot --`, without --cpu): it
# queries the device. The worktree and both builds go under TMPDIR, else /var/tmp
# (tools/scratch-worktree.sh).
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=dependency-candidate
die() { echo "$me: $*" >&2; exit 2; }
usage="usage: tools/dependency-candidate.sh [-C CONSUMER] [-j N] [--source REPO] [--master REV] --out DIR PACKAGE REV"
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
repo=$here/.. jobs=4 source= master_rev= out= words=()
while [ $# -gt 0 ]; do
  case $1 in
    -C | -j | --source | --master | --out)
      [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value; $usage"
      case $1 in
        -C) repo=$2 ;;
        -j) case $2 in *[!0-9]* | 0) die "-j needs a positive count, not '$2'" ;; esac; jobs=$2 ;;
        --source) source=$2 ;;
        --master) master_rev=$2 ;;
        --out) out=$2 ;;
      esac
      shift ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option '$1'; $usage" ;;
    *) words+=("$1") ;;
  esac
  shift
done
[ "${#words[@]}" = 2 ] && [ -n "$out" ] || die "$usage"
pkg=${words[0]} rev=${words[1]}
case $pkg in
  cudajit) backend=cuda ;;
  hipjit) backend=hip ;;
  metal) backend=metal ;;
  *) die "PACKAGE is cudajit, hipjit or metal, not '$pkg'" ;;
esac
[ -n "$source" ] || source=https://github.com/lukstafi/ocaml-$pkg.git

command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null
for tool in git dune ocamlc ocamlfind opam perl; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on PATH"
done
# shellcheck source=scratch-worktree.sh
. "$here/scratch-worktree.sh" || die "cannot read $here/scratch-worktree.sh"
# shellcheck source=device-probe.sh
. "$here/device-probe.sh" && [ -n "${probe_perl:-}" ] || die "cannot read $here/device-probe.sh"
repo=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die "not a git repository: $repo"
[ -z "$(git -C "$repo" status --porcelain)" ] ||
  die "$repo has uncommitted changes, which a build of its HEAD commit would leave out: commit them first"
consumer=$(git -C "$repo" rev-parse --verify --quiet 'HEAD^{commit}') || die "$repo has no commit"
if [ -n "$master_rev" ]; then
  master=$(git -C "$repo" rev-parse --verify --quiet "${master_rev}^{commit}") ||
    die "--master does not resolve to a commit: $master_rev"
else
  remote=$(git -C "$repo" remote -v |
    awk '$3 == "(fetch)" && $2 ~ /[:\/]lukstafi\/ocannl-staging(\.git)?$/ { print $1; exit }')
  [ -n "$remote" ] || die "$repo has no remote for lukstafi/ocannl-staging: pass --master REV"
  git -C "$repo" fetch --quiet "$remote" master || die "cannot fetch master from $remote"
  master=$(git -C "$repo" rev-parse --verify --quiet 'FETCH_HEAD^{commit}') || die "cannot read the fetched master"
fi

[ ! -e "$out" ] || die "--out $out already exists: a candidate's prefix must be a fresh one"
mkdir -p "$out" && out=$(CDPATH= cd -- "$out" && pwd -P) || die "cannot create $out"
# The prefix is an element of OCAMLPATH and is looked for in dune's printed commands.
case $out in *[!A-Za-z0-9/._+@,=-]*) die "--out $out: use letters, digits and /._+@,=- only" ;; esac
prefix=$out/prefix
git clone --quiet --no-checkout "$source" "$out/dependency" || die "cannot clone $source"
# A branch is the source's, before a tag or a commit spelled the same.
candidate=$(git -C "$out/dependency" rev-parse --verify --quiet "refs/remotes/origin/$rev^{commit}" ||
  git -C "$out/dependency" rev-parse --verify --quiet "$rev^{commit}") || die "$source has no commit $rev"
git -C "$out/dependency" checkout --quiet --detach "$candidate" || die "cannot check out $candidate"

# After the last use of git's credentials, before the first dune, which records its environment in
# its trace (gh-ocannl-1280).
# shellcheck source=credential-env.sh
. "$here/credential-env.sh" || die "cannot read $here/credential-env.sh"
eval "$(credential_env_scrub_text)" || die "cannot remove credential variables:$credential_env_left"
# A release profile would hide the deprecation alerts.
unset DUNE_BUILD_DIR DUNE_PROFILE
echo "$me: building $pkg $candidate" >&2
(cd "$out/dependency" && dune build --root . @install -j "$jobs" && dune install --root . --prefix "$prefix") \
  >"$out/install.out" 2>&1 || { tail -n 40 "$out/install.out" >&2; die "$pkg $candidate does not build and install"; }
export OCAMLPATH="$prefix/lib${OCAMLPATH:+:$OCAMLPATH}"

checks="build alerts compile link standin device"
failed=
fail() { failed=1; echo "$me: NOT OK: $*" >&2; }
# cell TREE CHECK TEXT: what the check found, for the table. One never set is a check never made.
cell() { printf -v "cell_$1_$2" '%s' "$3"; }

# package_paths FILE: one `compile PATH`, `link PATH` or `outside PATH` line for each path through a
# lib/$pkg directory that the commands in FILE name; a link's search paths are no evidence of what
# it linked, so only its archives are named.
package_paths() {
  perl -e '
    my ($pkg, $backend, $prefix, $file) = @ARGV;
    my $name = quotemeta $pkg;
    my $in = quotemeta "$prefix/lib/$pkg";
    my %seen;
    open my $log, "<", $file or die "$file: $!\n";
    while (my $line = <$log>) {
      next unless $line =~ /^Running\[/;
      my @kinds;
      push @kinds, "compile" if $line =~ m{ -o arrayjit/lib/\.${backend}_backend\.objs/\S+/${backend}_backend\.cm[iox]\b};
      push @kinds, "link" if $line =~ m{ -o bin/device_props\.exe\b};
      while ($line =~ m{(/[^\s\x27"()]*/lib/$name(?:/[^\s\x27"()]*)?)(?=[\s\x27"()])}g) {
        my $path = $1;
        $seen{"$_ $path"} = 1 for $path =~ m{^$in(?:/|$)} ? grep({ $_ eq "compile" || $path =~ /\.cmxa$/ } @kinds) : ("outside");
      }
    }
    print "$_\n" for sort keys %seen;
  ' "$pkg" "$backend" "$prefix" "$1"
}

# only_copies_differ LOG: the diagnostics in LOG are diffs of checked-in interfaces with the installed
# ones, one or more, and nothing else.
only_copies_differ() {
  awk -v file="^File \"arrayjit/vendor_stubs/$pkg/[a-z_]+[.]mli\", line 1, characters 0-0:\$" '
    /^File "/ { files++; if ($0 !~ file) other = 1 }
    /^[+][+][+] .*[.]mli[.]installed/ { diffs++ }
    /^Error/ { other = 1 }
    END { exit !(files && files == diffs && !other) }' "$1"
}

# built TREE STEP TARGET...: build the targets through the tree's own runner. Its output goes to
# $out/TREE-STEP.out, its status to $rc and its log, empty when it started no build, to $log.
built() {
  local tree=$1 name=$1-$2
  shift 2
  rc=0
  (cd "$wt" && tools/test-run.sh run build "$@" --build-dir "$tmp/build-$tree" \
    --display verbose --cache=disabled -j "$jobs") >"$out/$name.out" 2>&1 </dev/null || rc=$?
  log=$(sed -n 's/^log:  *//p' "$out/$name.out" | tail -n 1)
  [ -f "$log" ] || log=/dev/null
  records="$records
- $name: exit $rc, \`$log\`"
}

records=
tree_checks() { # TREE SHA
  local tree=$1 rc log n kind paths how
  echo "$me: $tree $2" >&2
  scratch_worktree_checkout "$tree" "$2"

  built "$tree" build @check ./bin/device_props.exe
  cell "$tree" build "exit $rc"
  [ "$rc" = 0 ] || fail "$tree: the build exits $rc ($out/$tree-build.out)"
  n=$(grep -cE '^(Alert deprecated|Error \(alert deprecated\))' "$log")
  cell "$tree" alerts "$n"
  [ "$n" = 0 ] || fail "$tree: $n deprecation alerts ($log)"
  package_paths "$log" >"$out/$tree.paths" || die "cannot read $log"
  for kind in compile link; do
    paths=$(sed -n "s|^$kind $prefix/|\`\$prefix/|p" "$out/$tree.paths" | sed 's/$/`/' | paste -sd ' ' -)
    cell "$tree" "$kind" "${paths:-none}"
    [ -n "$paths" ] || fail "$tree: no $kind command names $prefix/lib/$pkg ($log)"
  done
  if grep -q '^outside ' "$out/$tree.paths"; then
    paths=$(sed -n 's/^outside //p' "$out/$tree.paths" | paste -sd ' ' -)
    fail "$tree: paths outside the prefix: $paths"
    cell "$tree" compile "OUTSIDE THE PREFIX: $paths"
  fi

  built "$tree" standin "@arrayjit/vendor_stubs/$pkg/runtest"
  if [ "$log" = /dev/null ]; then how="exit $rc, not run"
  elif grep -q 'SKIPPED' "$log"; then how="skipped: $pkg not found"
  elif [ "$rc" = 0 ]; then how=agrees
  elif [ "$rc" = 1 ] && only_copies_differ "$log"; then how=differs
  else how="exit $rc"
  fi
  case $tree:$how in
    *:agrees) ;;
    master:differs) how="differs: the pin and the copies land together" ;;
    consumer:differs) fail "consumer: the stand-in check: differs: copy the interfaces from $prefix/lib/$pkg and commit them" ;;
    *) fail "$tree: the stand-in check: $how ($out/$tree-standin.out)" ;;
  esac
  cell "$tree" standin "$how"

  # From test/config, as the runners' own device query is made.
  how=$(cd "$wt/test/config" && perl -e "$probe_perl" "$probe_cap" "$out/$tree-device_props.out" \
    "$tmp/build-$tree/default/bin/device_props.exe" "--ocannl_backend=$backend" </dev/null)
  case $how in
    "exit 0 "*) grep -qx "backend = $backend" "$out/$tree-device_props.out" || how="another backend" ;;
  esac
  case $how in
    "exit 0 "*) how="exit 0, $(sed -n 's/.*\.device\[0\]\.[a-z_]*name = //p' "$out/$tree-device_props.out" | head -n 1)" ;;
    *) fail "$tree: device_props: $how ($out/$tree-device_props.out)" ;;
  esac
  cell "$tree" device "$how"
  rm -rf "${tmp:?}/build-$tree"
}

probe_cap=$DEVICE_PROBE_CAP_DEFAULT
[ "$(uname -s)" != Darwin ] || probe_cap=600
scratch_worktree_open
found=$(ocamlfind query "$pkg" 2>&1)
[ "$found" = "$prefix/lib/$pkg" ] || fail "ocamlfind query $pkg names $found"
tree_checks master "$master"
tree_checks consumer "$consumer"
scratch_worktree_remove

table() {
  local tree check name sha
  echo "| tree | build | deprecation alerts | backend compiled with | \`device_props\` linked with | stand-in check | \`device_props\` run |"
  echo "|---|---|---|---|---|---|---|"
  for tree in master consumer; do
    sha=$master
    [ "$tree" = master ] || sha=$consumer
    printf '| %s %s |' "$tree" "$sha"
    for check in $checks; do
      name=cell_${tree}_$check
      printf ' %s |' "${!name:-NOT CHECKED}"
    done
    echo
  done
}
table=$(table)
case $table in *"NOT CHECKED"*) fail "a check was not made" ;; esac
{
  echo "$pkg $candidate on $(uname -n), OCaml $(ocamlc -version), switch $(opam switch show 2>/dev/null) unchanged."
  echo "\`\$prefix\` is \`$prefix\`; \`ocamlfind query $pkg\`: \`$found\`."
  echo
  printf '%s\n' "$table"
  printf '%s\n\n' "$records"
  [ -n "$failed" ] && echo "$me: FAILED" || echo "$me: PASSED"
} >"$out/evidence.md"
cat "$out/evidence.md"
[ -z "$failed" ]
