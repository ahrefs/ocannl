#!/usr/bin/env bash
# Run the CLI on a planted Git history. Substitute the build and select just
# the smallest real set so all coverage checks run on their production count.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
. "$here/../scripts/harness-support.sh"
harness_args "$@"
harness_require git python3
harness_scratch test-row-solver-diff

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid
unset FAULT RESOLVED
repo=$TMP/repo
mkdir -p "$repo/tools" "$TMP/shims"
export PATH="$TMP/shims:$PATH" TABLES="$TMP"
cp "$here/row-solver-diff.sh" "$here/credential-env.sh" "$repo/tools/"
cp "$here/row_solver_diff.py" "$repo/tools/subject.py"
cat >"$repo/tools/row_solver_diff.py" <<'PY'
import subject
subject.SETS = {"later-eq": subject.SETS["later-eq"]}
subject.cli()
PY
cat >"$TMP/shims/dune" <<'SH'
#!/bin/sh
set -eu
[ "$OCANNL_BACKEND" = cc ] && [ -z "${ocannl_fixture:-}" ] || exit 9
if [ "$(cat side)" = head ]; then
  case ${FAULT:-} in
    build) echo 'head build refused' >&2; exit 1 ;;
    signal) kill -TERM "$PPID"; exit 0 ;;
  esac
fi
mkdir -p _build/default/test/einsum _build/default/test/config
[ "${FAULT:-}" = config ] || : >_build/default/test/einsum/ocannl_config
reader=_build/default/test/config/ocannl_read_config.exe
printf '#!/bin/sh\necho "${RESOLVED:-cc}"\n' >"$reader"
chmod +x "$reader"
SH
chmod +x "$TMP/shims/dune"
cat >"$repo/tools/build-scratch-probe.py" <<'PY'
import sys
from pathlib import Path
source = Path(sys.argv[sys.argv.index("--src") + 1])
if source.read_text().strip() != "head":
    sys.exit("wrong driver")
probe = Path(sys.argv[sys.argv.index("--out") + 1])
probe.write_text('#!/bin/sh\ncp "$TABLES/$(cat ../../../../side)" "$1/later-eq.tsv"\n')
probe.chmod(0o755)
PY
git -C "$repo" init -q
for side in base head launch; do
  echo "$side" >"$repo/side"
  echo "$side" >"$repo/tools/row_solver_probe.ml"
  git -C "$repo" add .
  git -C "$repo" commit -qm "$side"
done
before=$(git -C "$repo" worktree list --porcelain)
log=$TMP/result
check_revisions() {
  local label=$1 status=$2 pattern=$3 rc=0 state
  state=$(git -C "$repo" status --porcelain)
  shift 3
  env OCANNL_BACKEND=cuda ocannl_fixture=dirty "$repo/tools/row-solver-diff.sh" \
    "$@" >"$log" 2>&1 || rc=$?
  if [ "$rc" = "$status" ] && grep -qF -- "$pattern" "$log" &&
     [ "$(git -C "$repo" worktree list --porcelain)" = "$before" ] &&
     [ "$(git -C "$repo" status --porcelain)" = "$state" ]; then
    report 0 "$label"
  else
    report 1 "$label" "exit $rc: $(cat "$log")"
  fi
}
check() {
  local label=$1 status=$2 pattern=$3
  shift 3
  check_revisions "$label" "$status" "$pattern" --base HEAD~~ --head HEAD~ "$@"
}
table() {
  printf 'shape\tfirst\t%s\n' "$1"
  for i in 2 3 4 5 6 7 8; do printf 'shape\t%s\tpending\n' "$i"; done
}
pair() {
  table "$1" >"$TMP/base"
  table "$2" >"$TMP/head"
}
if harness_leg 'solutions and refusals'; then
  pair '[2]' refused
  check 'lost solution' 1 $'later-eq\tlost\tshape\tfirst\t[2]\trefused'
  pair '[2]' '[3]'
  check 'changed solution' 1 $'later-eq\tchanged\tshape\tfirst\t[2]\t[3]'
  check 'expected change' 0 'changed=1' --expect-changed 1
  check 'too few changes' 1 'changed: got 1, expected 2' --expect-changed 2
  pair refused '[2]'
  check 'new solution' 0 $'later-eq\tnew\tshape\tfirst\trefused\t[2]'
  pair 'refused before' 'refused after'
  check 'changed refusal' 0 $'later-eq\trefusal-text\tshape\tfirst\trefused before\trefused after'
  pair 'refused (Row_var 2) $11 $2:x ((id 12)(name ()))' 'refused (Row_var 7) $9 $3:x ((id 17)(name ()))'
  check 'process-local numbers' 0 'lost=0 changed=0 new=0 refusal-text=0 unresolved-changed=0'
  pair 'refused $2:x needs 5' 'refused $3:x needs 6'
  check 'sizes in diagnostics remain significant' 0 'refusal-text=1'
fi
if harness_leg 'unresolved coverage'; then
  pair 'other exception' 'other exception'
  check 'unchanged unresolved base' 0 'later-eq base solved=0 refused=0 unresolved=8'
  check 'unchanged unresolved head' 0 'later-eq head solved=0 refused=0 unresolved=8'
  pair 'pending b=[] o=[2] i=[] c=? s=-' 'pending b=[] o=[3] i=[] c=? s=-'
  check 'partial answers stay visible' 0 $'unresolved-changed\tshape\tfirst\tpending b=[] o=[2] i=[] c=? s=-\tpending b=[] o=[3] i=[] c=? s=-'
  pair pending 'other exception'
  check 'unresolved change' 0 'refusal-text=0 unresolved-changed=1'
  pair '[2]' pending
  check 'loss to pending' 1 'lost=1'
fi
if harness_leg 'coverage failures'; then
  pair refused refused
  sed 's/first/second/' "$TMP/base" >"$TMP/head"
  check 'different keys' 2 'key only in base'
  sed 's/first/2/' "$TMP/base" >"$TMP/head"
  check 'duplicate key' 2 'duplicate key'
  sed '1d' "$TMP/base" >"$TMP/head"
  cp "$TMP/head" "$TMP/base"
  check 'both one short' 2 'got 7, expected 8'
fi
if harness_leg 'worktree cleanup'; then
  pair refused refused
  FAULT=build check 'failed head build' 2 'head build refused'
  FAULT=signal check 'interrupted head build' 2 'interrupted by signal'
  check 'existing output refused' 2 'File exists' --out "$TMP/base"
fi
if harness_leg 'revision and configuration guards'; then
  pair refused refused
  check_revisions 'non-ancestor' 2 'base is not an ancestor' --base HEAD --head HEAD~
  ancestor=$(git -C "$repo" rev-parse HEAD~)
  check_revisions 'merge base selected' 0 "base=$ancestor head=$ancestor" --base HEAD --head HEAD~ --merge-base
  FAULT=config check 'missing configuration' 2 'no test/einsum/ocannl_config'
  RESOLVED=cuda check 'wrong backend' 2 "resolved backend 'cuda'"
  echo dirty >"$repo/side"
  check_revisions 'dirty implicit head' 2 'uncommitted changes' --base HEAD~~
  check 'dirty explicit head' 0 'later-eq head solved=0 refused=1 unresolved=7'
fi
finish
