#!/usr/bin/env bash
# Sourced by fake-dune harnesses after harness-support.sh, which supplies
# report for the argv assertions. Sourcing only defines functions.

# Write the fake-dune argv-protocol prelude to DEST (default
# `$TMP/fake-dune-prelude.sh`) and export HARNESS_FAKE_DUNE_PRELUDE to it.
# Closed destination boundary: accepts only an absent path or an existing
# regular non-symlink file; refuses symlinks, directories, FIFOs, devices,
# sockets and descriptor paths (return 1, writing nothing).
# Fakes source `"$HARNESS_FAKE_DUNE_PRELUDE"` to share tools/test-run.sh's
# runner-injected argv rules:
#   - `own_trace WORD`: 0 iff WORD is `--trace-file=<run dir>/trace.csexp`
#     where `<run dir>` holds `wt`, `cap` and `log` (gh-ocannl-1448).
#   - `harness_fake_dune_strip [--keep-boundary] [--] ARGV...`: strips at most
#     one `own_trace` at $2 (saving its path in `harness_fake_dune_trace`,
#     empty if absent) and, unless `--keep-boundary` is passed, at most one
#     `--always-show-command-line` at the following $2, both only after a
#     subcommand test-run.sh injects them on (`build|runtest|test|exec`),
#     storing the remaining words in `harness_fake_dune_argv`.
#   - `harness_fake_dune_strip_wrapped [--keep-boundary] [--] ARGV...`: same
#     rule applied to the first `*/dune <subcommand>` inside a wrapper's argv
#     (such as a fake fleet-worker.sh), preserving the surrounding wrapper words.
harness_fake_dune_prelude() { # [DEST]
  local dest=${1:-${TMP:+$TMP/fake-dune-prelude.sh}}
  if [ -z "$dest" ]; then
    echo "harness_fake_dune_prelude: destination path required (TMP is unset)" >&2
    return 1
  fi
  case $dest in
    /*) ;;
    *) dest=$PWD/$dest ;;
  esac
  case $dest in
    /dev/fd/* | /proc/self/fd/* | /proc/[0-9]*/fd/*)
      echo "harness_fake_dune_prelude: refusing descriptor path '$dest'" >&2
      return 1 ;;
  esac
  if [ -L "$dest" ] || { [ -e "$dest" ] && [ ! -f "$dest" ]; }; then
    echo "harness_fake_dune_prelude: refusing non-regular destination '$dest'" >&2
    return 1
  fi
  cat >"$dest" <<'FAKE_DUNE_PRELUDE' || return 1
# Runner-injected dune argv protocol (shared by fake dune and wrapper scripts).
# Kept in sync with tools/test-run.sh's `_resolve` launch sequence.
harness_fake_dune_subcommand() { # <word>
  case ${1:-} in build | runtest | test | exec) return 0 ;; *) return 1 ;; esac
}
own_trace() { # <word>; 0 iff it is --trace-file=<a run directory>/trace.csexp
  local d
  case ${1:-} in --trace-file=*/trace.csexp) ;; *) return 1 ;; esac
  d=${1#--trace-file=}
  d=${d%/trace.csexp}
  [ -f "$d/wt" ] && [ -f "$d/cap" ] && [ -f "$d/log" ]
}
harness_fake_dune_strip() { # [--keep-boundary] [--] <dune-argv...>
  local keep_boundary=0 sub
  while [ $# -gt 0 ]; do
    case $1 in
      --keep-boundary) keep_boundary=1; shift ;;
      --) shift; break ;;
      *) break ;;
    esac
  done
  harness_fake_dune_trace=
  harness_fake_dune_argv=()
  if [ $# -ge 2 ] && harness_fake_dune_subcommand "$1" && own_trace "$2"; then
    harness_fake_dune_trace=${2#--trace-file=}
    sub=$1
    shift 2
    set -- "$sub" "$@"
  fi
  if [ "$keep_boundary" = 0 ] && [ $# -ge 2 ] && harness_fake_dune_subcommand "$1" &&
     [ "$2" = --always-show-command-line ]; then
    sub=$1
    shift 2
    set -- "$sub" "$@"
  fi
  if [ $# -gt 0 ]; then
    harness_fake_dune_argv=("$@")
  fi
}
harness_fake_dune_strip_wrapped() { # [--keep-boundary] [--] <wrapper-argv...>
  local keep_arg=() prefix=()
  while [ $# -gt 0 ]; do
    case $1 in
      --keep-boundary) keep_arg=(--keep-boundary); shift ;;
      --) shift; break ;;
      *) break ;;
    esac
  done
  harness_fake_dune_trace=
  harness_fake_dune_argv=()
  while [ $# -gt 0 ]; do
    if [ "${1##*/}" = dune ] && [ $# -ge 2 ] && harness_fake_dune_subcommand "$2"; then
      prefix+=("$1")
      shift
      harness_fake_dune_strip ${keep_arg[@]+"${keep_arg[@]}"} -- "$@"
      harness_fake_dune_argv=(${prefix[@]+"${prefix[@]}"} ${harness_fake_dune_argv[@]+"${harness_fake_dune_argv[@]}"})
      return 0
    fi
    prefix+=("$1")
    shift
  done
  harness_fake_dune_argv=(${prefix[@]+"${prefix[@]}"})
}
FAKE_DUNE_PRELUDE
  export HARNESS_FAKE_DUNE_PRELUDE=$dest
}

# Assert that a recorded argv (ASCII whitespace-separated words: space, tab,
# newline, CR, VT, FF) contains or lacks one exact literal word, reporting the
# failing argv in the failure detail. Intended for new legs; WORD must be one
# non-empty word with none of those ASCII whitespace bytes (an empty or
# whitespace-containing WORD is a FAIL in both directions so harness_lacks
# cannot pass vacuously).
harness_argv_contains() { # ARGV WORD
  local argv=$1 word=$2 line w
  local -a words
  while IFS= read -r line || [ -n "$line" ]; do
    words=()
    IFS=$' \t\r\v\f' read -r -a words <<<"$line" || :
    for w in ${words[@]+"${words[@]}"}; do
      [ "$w" = "$word" ] && return 0
    done
  done <<<"$argv"
  return 1
}
harness_argv_assert() { # FN WANT LABEL ARGV WORD
  local fn=$1 want=$2
  shift 2
  local label=${1-} argv=${2-} word=${3-} found=0
  if [ $# -ne 3 ]; then
    report 1 "${label:-$fn}" "$fn expects 3 arguments (LABEL ARGV WORD), got $#"
    return 0
  fi
  case $word in
    '' | *' '* | *$'\t'* | *$'\n'* | *$'\r'* | *$'\v'* | *$'\f'*)
      report 1 "$label" "$fn requires one non-empty word without whitespace, got '$word'"
      return 0 ;;
  esac
  ! harness_argv_contains "$argv" "$word" || found=1
  if [ "$found" = "$want" ]; then
    report 0 "$label"
  elif [ "$want" = 1 ]; then
    report 1 "$label" "expected word '$word' in argv: ${argv:-<empty>}"
  else
    report 1 "$label" "unexpected word '$word' in argv: ${argv:-<empty>}"
  fi
}
harness_has() { harness_argv_assert harness_has 1 "$@"; }
harness_lacks() { harness_argv_assert harness_lacks 0 "$@"; }
