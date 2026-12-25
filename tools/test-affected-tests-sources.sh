#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: a source edit reaches no harness of this
# repository that only spells its path in fixture text.
# Usage: tools/test-affected-tests-sources.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
harness_fixture

if harness_leg 'source-only reach'; then
  # gh-ocannl-2292: a source edit selects no harness that only spells its path
  # in fixture text. Fake diagnostics, trace locations and executables, table
  # labels, fixture repositories' dune files and PATH stubs spelled each of
  # these; they now use fixture-only paths and basenames. Each is spelled here
  # in two parts (`DIR/STEM EXT`), so this harness's own text names none of
  # them. Independent expectations, as in the isolated-addition leg: a path defaults to
  # no harness, the judgment that none reads it; a harness that reads one
  # (a declaration included) gets its line in the case below.
  ld=lib'/dune' bd=bin'/dune' rw=tensor/row'.ml' sj=test/einsum/surjectivity'.ml'
  for path in "$sj" "$rw" "$ld" "$bd"; do printf '%s\n' "$path"; done >"$TMP/source-only"
  for src in 'tensor/tensor .ml' 'tensor/shape .ml' 'arrayjit/lib/low_level .ml' 'arrayjit/lib/autotune .ml' \
    'arrayjit/lib/metal_backend .ml' 'arrayjit/lib/backends .ml' 'arrayjit/lib/online_softmax .ml' \
    'test/support/ll_test .ml' 'test/support/generated .ml' 'test/training/cifar_conv .ml' \
    'test/training/fsm_transformer .ml' 'test/operations/online_softmax .ml' 'test/operations/env_var_deps .ml' \
    'test/operations/cc_march_census .ml' 'test/operations/cc_temp_ownership .ml' \
    'test/operations/sweep_harness_driver .ml' 'test/operations/placement_store .ml' \
    'benchmarks/test_orchestrate .py'; do
    printf '%s\n' "${src% *}${src#* }"
  done >>"$TMP/source-only"
  while IFS= read -r path; do
    raffected --files "$path"
    case $path in
      benchmarks/*.py) printf '%s\n' "tools/test-merge-build-check-compile.sh --only '#compile-output'" >"$TMP/want" ;;
      *) : >"$TMP/want" ;;
    esac
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then report 0 "$path alone selects only the harnesses reading it"
    else report 1 "$path alone selects only the harnesses reading it" "exit $rc; got [$(tr '\n' '|' <"$out")]"; fi
  done <"$TMP/source-only"
  # gh-ocannl-2380 / gh-ocannl-2432: printf fixture strings and direct
  # truncating output-redirected fixture/stub writers stop reaching the named
  # source paths (covering direct-redirect forms of #2303's fixture lib/dune +
  # test/operations/dune writes and an inline-redirect rewrite of #2295's
  # dispatcher manifest), while variable assignments (#2295's actual
  # `local manifest=$target/tools/test-harnesses.sh` form) and non-fixture calls
  # intentionally stay fail-closed.
  od=test/operations'/dune' th=tools/test-'harnesses.sh'
  stem=${sj##*/} stem=${stem%.ml}
  mkdir -p "$hrepo/${ld%/*}" "$hrepo/${bd%/*}" "$hrepo/${rw%/*}" "$hrepo/${sj%/*}" "$hrepo/${od%/*}" || exit 2
  for f in "$ld" "$bd" "$rw" "$sj" "$od"; do : >"$hrepo/$f" || exit 2; done
  for form in \
    "$ld|a quoted diagnostic location|printf 'File \"$ld\", line 3, characters 1-20:\\n'" \
    "$ld|a fixture repository's file under a variable prefix|cat >\"\$repo/$ld\" <<'DUNE'" \
    "$ld|a direct-redirect fixture library dune (#2303)|printf '(library (name gate))\\n' >\"\$real_co/$ld\"" \
    "$od|a direct-redirect fixture operations dune (#2303)|printf '(alias (name scans))\\n' >\"\$real_co/$od\"" \
    "$th|an inline-redirect fixture dispatcher manifest (inline form of #2295)|printf 'printf \"%%s\\\\n\" tools/first.sh\\n' >\"\$target/$th\"" \
    "$rw|a trace location|printf 'debug solve_row_ineq begin \"$rw\":4164:31:\\n'" \
    "$sj|a bare basename|printf '(diff? $stem.ml $stem.ml.corrected)\\n'" \
    "$bd|a PATH stub|cat >\"\$TMP/$bd\" <<'SH'"; do
    IFS='|' read -r path what text <<<"$form"
    printf '%s\n' '#!/usr/bin/env bash' "$text" >"$hrepo/tools/test-c.sh"
    haffected --harnesses --files "$path"
    hexpect "$what no longer reaches its harness ($path)" 0
    haffected --harness-census tools/test-c.sh
    hexpect "and the census records only self for $what ($path)" 0 \
      "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')"
  done
  printf '%s\n' '#!/usr/bin/env bash' \
    "local manifest=\$target/$th" \
    'printf '\''printf "%%s\\n" tools/first.sh\n'\'' >"$manifest"' >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$th"
  hexpect "fail-closed: #2295's variable-assigned manifest path still reaches its harness ($th)" 0 tools/test-c.sh
  printf '%s\n' '#!/usr/bin/env bash' "finish('./$stem.exe', b + 'test', 6, [])" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$sj"
  hexpect "the module's executable in a non-fixture call still reaches its harness ($sj)" 0 tools/test-c.sh
  hc_restore
  for f in "$ld" "$bd" "$rw" "$sj" "$od"; do unlink "$hrepo/$f" || exit 2; done
  rmdir "$hrepo/${ld%/*}" "$hrepo/${bd%/*}" "$hrepo/${rw%/*}" "$hrepo/${sj%/*}" "$hrepo/${od%/*}" "$hrepo/test" || exit 2
fi

affected_close no-controls
