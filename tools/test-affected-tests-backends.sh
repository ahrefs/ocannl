#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: GPU gating, backend markers, sweep-driver
# rules and CROSS-CUTTING advice, each on a small project of its own.
# Usage: tools/test-affected-tests-backends.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
unset OCANNL_TOOL_AFFECTED_PROBE

if harness_leg 'GPU-gated reach'; then
  repo=$TMP/gpu-project
  mkdir -p "$repo/tools" "$repo/lib" "$repo/tests"
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/"
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  (cd "$repo/lib" && printf '(library (name gpu_core) (modules gpu_core))\n' >dune)
  printf 'let used = 1\nlet other = 2\n' >"$repo/lib/gpu_core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name gpu) (modules gpu) (libraries gpu_core))
(test (name shared) (modules shared) (libraries gpu_core))
(test (name cuda_leg) (modules cuda_leg) (libraries gpu_core))
(test (name skipped_gpu) (modules skipped_gpu) (libraries gpu_core))
(test (name cpu_leg) (modules cpu_leg) (libraries gpu_core))
(test (name leg) (modules leg) (libraries gpu_core))
(test (name seeded_leg) (modules seeded_leg) (libraries gpu_core))
(test (name seeded_gated) (modules seeded_gated) (libraries gpu_core))
(test (name seeded_ungated) (modules seeded_ungated) (libraries gpu_core))
(test (name marked) (modules marked)
 (libraries gpu_core
  ; ocannl-backend: cc, cuda, hip -- nested field and spaced backend list
 ))
(test (name plain) (modules plain) (libraries gpu_core)
 ; ocannl-backend: cc -- CPU marker is a negative control
)
(test (name bad_marker) (modules bad_marker) (libraries gpu_core)
 ; ocannl-backend: cuda,bogus -- malformed backend vocabulary must be ignored
)
(test (name contra_marker) (modules contra_marker) (libraries gpu_core)
 (deps (env_var OCANNL_BACKEND))
 ; ocannl-backend: cuda -- contradictory env_var and marker must be ignored
)
(test (name unrelated) (modules unrelated) (libraries gpu_core))
(test (name env_var_gpu) (modules env_var_gpu) (libraries gpu_core)
 (deps (env_var OCANNL_BACKEND)))
(test (name pin_none) (modules pin_none) (libraries gpu_core)
 ; ocannl-backend: none -- opens no device despite GPU token in source
)
(test (name pin_cc) (modules pin_cc) (libraries gpu_core)
 ; ocannl-backend: cc -- CPU-only test despite GPU token in source
)
(test (name pin_multidev) (modules pin_multidev) (libraries gpu_core)
 ; ocannl-backend: multidev_cc -- host multidev test despite GPU token in source
)
(test (name pin_mixed) (modules pin_mixed) (libraries gpu_core)
 ; ocannl-backend: cc,cuda -- runs on CPU and CUDA
)
(test (name pin_bad) (modules pin_bad) (libraries gpu_core)
 ; ocannl-backend: cc,bogus -- malformed backend must not exclude GPU source
)
(test (name pin_dup) (modules pin_dup) (libraries gpu_core)
 ; ocannl-backend: cc -- first pin
 ; ocannl-backend: none -- repeated pin must fail closed
)
(test (name pin_contra) (modules pin_contra) (libraries gpu_core)
 (deps (env_var OCANNL_BACKEND))
 ; ocannl-backend: cc -- marker beside env_var must fail closed
)
(executable (name runner) (modules runner) (libraries gpu_core))
(rule (alias runtest-rule) (action (run %{exe:runner.exe}))
 ; ocannl-backend: metal -- marker on the alias's own rule
)
(rule (alias runtest-bad_rule) (action (run %{exe:runner.exe}))
 ; ocannl-backend: metal
)
(executable (name gpu_runner) (modules gpu_runner) (libraries gpu_core))
(rule (alias runtest-rule_pin_none) (action (run %{exe:gpu_runner.exe}))
 ; ocannl-backend: none -- rule-only pin excludes GPU source
)
(executable (name two_cc) (modules two_cc) (libraries gpu_core)
 ; ocannl-backend: cc -- first owner pinned off-GPU
)
(executable (name two_open) (modules two_open) (libraries gpu_core))
(rule (alias runtest-two_owners)
 (action (progn (run %{exe:two_cc.exe}) (run %{exe:two_open.exe}))))
(executable (name exec_cc) (modules exec_cc) (libraries gpu_core)
 ; ocannl-backend: cc -- executable pinned to cc
)
(rule (alias runtest-exec_cc_rule_cuda) (action (run %{exe:exec_cc.exe}))
 ; ocannl-backend: cuda -- rule pin overrides executable cc pin
)
(rule (alias runtest-exec_cc_rule_any) (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:exec_cc.exe})))
(executable (name exec_cuda) (modules exec_cuda) (libraries gpu_core)
 ; ocannl-backend: cuda -- executable pinned to cuda
)
(rule (alias runtest-exec_cuda_rule_cc) (action (run %{exe:exec_cuda.exe}))
 ; ocannl-backend: cc -- rule pin overrides executable cuda pin
)
(test (name env_sibling) (modules env_sibling) (libraries gpu_core)
 (deps (env_var OCANNL_BACKEND)))
(rule
 ; ocannl-backend: cc -- CPU-pinned sibling variant must not exclude runtest-env_sibling
 (target env_sibling_cc.actual)
 (action (with-stdout-to %{target} (run %{exe:env_sibling.exe}))))
(rule (alias runtest-env_sibling_cc)
 (action (diff env_sibling_cc.expected env_sibling_cc.actual)))
(test (name dot_sibling) (modules dot_sibling) (libraries gpu_core)
 (deps (env_var OCANNL_BACKEND)))
(rule
 ; ocannl-backend: cc -- dotted CPU-pinned sibling variant must not exclude runtest-dot_sibling
 (target dot_sibling.cc.actual)
 (action (with-stdout-to %{target} (run %{exe:dot_sibling.exe}))))
(rule (alias runtest-dot_sibling-cc)
 (action (diff dot_sibling.cc.expected dot_sibling.cc.actual)))
(rule
 ; ocannl-backend: cuda -- target reached only through an alias stanza deps field
 (target alias_gpu_res.actual)
 (action (with-stdout-to %{target} (run %{exe:runner.exe}))))
(alias (name runtest-alias_dep_gpu) (deps alias_gpu_res.actual))
(executable (name split_cc) (modules split_cc) (libraries gpu_core))
(executable (name split_open) (modules split_open) (libraries gpu_core))
(rule (alias runtest-split_rules) (action (run %{exe:split_cc.exe}))
 ; ocannl-backend: cc -- pins only the first rule sharing this alias
)
(rule (alias runtest-split_rules) (action (run %{exe:split_open.exe})))
(rule (alias runtest-split_subdir) (action (run %{exe:split_cc.exe}))
 ; ocannl-backend: cc -- pins only the child-file rule sharing this alias
)
(rule (alias runtest-split_helper) (action (run %{exe:split_cc.exe}))
 ; ocannl-backend: cc -- pins only the direct rule; helper alias runs split_open
)
(rule (alias helper_gpu) (action (run %{exe:split_open.exe})))
(alias (name runtest-split_helper) (deps (alias helper_gpu)))
(rule (action (with-stdout-to split_inferred.actual (run %{exe:split_open.exe}))))
(rule (alias runtest-split_inferred) (action (diff split_inferred.expected split_inferred.actual)))
(rule (alias runtest-split_inferred) (action (run %{exe:split_cc.exe}))
 ; ocannl-backend: cc -- pins only the direct rule; inferred producer runs split_open
)
(rule (target ocannl_config)
 (action (with-stdout-to %{target} (echo "")))
 ; ocannl-backend: none -- generated config file is exempt from indirect-dep disqualification
)
(rule (target split_gen_dep.out)
 (action (with-stdout-to %{target} (run %{exe:split_open.exe}))))
(rule (target split_gen_dep.js)
 (action (with-stdout-to %{target} (run %{exe:split_open.exe}))))
(rule (alias runtest-split_gen_dep) (deps split_gen_dep.out)
 (action (run %{exe:split_cc.exe}))
 ; ocannl-backend: cc -- pins consumer only; generated dep producer runs split_open
)
(rule (alias helper_cuda) (action (run %{exe:exec_cc.exe}))
 ; ocannl-backend: cuda -- helper alias runs cc-marked exec_cc on CUDA
)
(rule (alias runtest-split_adep) (deps (alias helper_cuda))
 (action (run %{exe:split_open.exe}))
 ; ocannl-backend: cc -- pins consumer only; helper alias runs on CUDA
)
(rule (target payload.actual) (deps split_gen_dep.out)
 (action (with-stdout-to %{target} (run %{exe:split_open.exe})))
 ; ocannl-backend: cc -- pins producer only; generated dep also runs split_open
)
(rule (alias runtest-nested)
 (action (diff nested.expected payload.actual)))
(rule (target js_payload.actual) (deps split_gen_dep.js)
 (action (with-stdout-to %{target} (run %{exe:split_open.exe})))
 ; ocannl-backend: cc -- pins producer only; artifact-named generated dep also runs split_open
)
(rule (alias runtest-js_nested)
 (action (diff js_nested.expected js_payload.actual)))
(rule (alias runtest-attached_adep_cc)
 (action (run %{exe:exec_cc.exe}))
 ; ocannl-backend: cc -- pins consumer rule only; attached alias runs helper_cuda
)
(alias (name runtest-attached_adep_cc) (deps (alias helper_cuda)))
(rule (target attached_env_cc.out) (deps (env_var OCANNL_BACKEND))
 (action (with-stdout-to %{target} (run %{exe:exec_cc.exe}))))
(alias (name runtest-attached_env_cc) (deps attached_env_cc.out))
(test (name cond_pin_cc) (modules cond_pin_cc) (libraries gpu_core)
 (enabled_if true)
 ; ocannl-backend: cc -- conditional owner must stay selected
)
(test (name test_gen_dep) (modules test_gen_dep) (libraries gpu_core)
 (deps split_gen_dep.out)
 ; ocannl-backend: cc -- generated dependency disqualifies owner exclusion
)
(test (name action_gen_dep) (modules action_gen_dep) (libraries gpu_core)
 (action (run %{test} %{dep:split_gen_dep.out}))
 ; ocannl-backend: cc -- custom action with generated dep must stay selected even probe-off
)
(test (name cfg_only_cc) (modules cfg_only_cc) (libraries gpu_core)
 (deps ocannl_config)
 ; ocannl-backend: cc -- generated ocannl_config alone is exempt and stays excluded
)
(test (name cfg_plus_gen_cc) (modules cfg_plus_gen_cc) (libraries gpu_core)
 (deps ocannl_config split_gen_dep.out)
 ; ocannl-backend: cc -- ocannl_config beside another generated dep stays selected
)
(rule (alias runtest-two_rules_pin) (target two_rules_pin.actual)
 (action (with-stdout-to %{target} (run %{exe:split_open.exe})))
 ; ocannl-backend: cc -- two rules on one alias must stay selected
)
(rule (alias runtest-two_rules_pin)
 (action (diff two_rules_pin.expected two_rules_pin.actual)))
(rule (alias runtest-env_sibling) (enabled_if false)
 ; ocannl-backend: cc -- disabled rule must not suppress active ambient test
 (action (run %{exe:runner.exe})))
(test (name test_cuda_extra_cc) (modules test_cuda_extra_cc) (libraries gpu_core)
 ; ocannl-backend: cuda -- test itself runs on CUDA
)
(rule (alias runtest-test_cuda_extra_cc) (action (run %{exe:runner.exe}))
 ; ocannl-backend: cc -- extra cc rule must not suppress independent CUDA test marker
)
DUNE
  # Marker-free parent dune file adding an unmarked rule via (subdir tests ...).
  cat >"$repo/dune" <<'DUNE'
(subdir tests
 (rule (alias runtest-split_subdir) (action (run %{exe:split_open.exe}))))
DUNE
  printf 'let on_gpu = false\nlet () = if on_gpu then ignore Gpu_core.used\n' >"$repo/tests/gpu.ml"
  printf 'let leg ~when_:_ ~on:_ () = ()\nlet backend = "cc"\nlet () = leg ~when_:(backend = "cuda") ~on:backend (); ignore Gpu_core.used\n' >"$repo/tests/leg.ml"
  cat >"$repo/tests/shared.ml" <<'ML'
module Ir = struct
  module Backend_intf = struct let binds_hardware_grid () = true end
end
let has_shared = Ir.Backend_intf.binds_hardware_grid ()
let () = if has_shared then ignore Gpu_core.used
ML
  printf 'module Verdict = struct let leg ~when_:_ ~on:_ () = () end\nlet on_cuda = true\nlet () = Verdict.leg ~when_:on_cuda ~on:"runtime" (); ignore Gpu_core.used\n' >"$repo/tests/cuda_leg.ml"
  printf 'module Verdict = struct let leg ~when_:_ ~on:_ () = () end\nlet on_cpu = true\nlet () = Verdict.leg ~when_:on_cpu ~on:"runtime" (); ignore Gpu_core.used\n' >"$repo/tests/cpu_leg.ml"
  printf 'module Verdict = struct let skipped ~backend:_ _ = () end\nlet backend = "cc"\nlet () = if backend <> "cuda" then Verdict.skipped ~backend "GPU claim" else ignore Gpu_core.used\n' >"$repo/tests/skipped_gpu.ml"
  cat >"$repo/tests/seeded_leg.ml" <<'ML'
module Autotune = struct let seeded_default_backend _ = true end
module Verdict = struct
  let leg ~when_:_ ~on:_ () = ()
  let in_leg ~leg:_ _ f = f ""
end
let backend = "runtime"
let seeds_here = Autotune.seeded_default_backend ()
let seeded_leg = Verdict.leg ~when_:seeds_here ~on:backend ()
let () = Verdict.in_leg ~leg:seeded_leg "seeded claim" (fun _ -> ignore Gpu_core.used)
ML
  cat >"$repo/tests/seeded_gated.ml" <<'ML'
type facts = { seeds_untuned_default : bool }
module Verdict = struct let gated ~when_:_ ~on:_ _ _ = () end
let backend = "runtime"
let facts = { seeds_untuned_default = true }
let () = Verdict.gated ~when_:facts.seeds_untuned_default ~on:backend "seeded claim" (ignore Gpu_core.used; true)
ML
  cat >"$repo/tests/seeded_ungated.ml" <<'ML'
type facts = { seeds_untuned_default : bool }
module Autotune = struct let seeded_default_backend f = f.seeds_untuned_default end
let facts = { seeds_untuned_default = true }
let leg = Autotune.seeded_default_backend facts
let gated = facts.seeds_untuned_default
let () = ignore (leg && gated); ignore Gpu_core.used
ML
  printf 'let () = ignore Gpu_core.used\n' >"$repo/tests/marked.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/bad_marker.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/contra_marker.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/runner.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/test_cuda_extra_cc.ml"
  # Keep the GPU token ONLY in split_open.ml (never split_cc.ml) so the pinned sibling cannot satisfy split controls.
  cp "$repo/tests/marked.ml" "$repo/tests/split_cc.ml"
  printf '(* on_gpu; binds_hardware_grid; leg in_leg skipped "cuda" *)\nlet text = "on_gpu binds_hardware_grid leg in_leg skipped cuda"\nlet () = ignore Gpu_core.used\n' >"$repo/tests/plain.ml"
  printf 'let on_gpu = false\nlet () = if on_gpu then ignore Gpu_core.other\n' >"$repo/tests/unrelated.ml"
  for f in env_var_gpu pin_none pin_cc cond_pin_cc pin_multidev pin_mixed pin_bad pin_dup pin_contra \
           test_gen_dep action_gen_dep cfg_only_cc cfg_plus_gen_cc gpu_runner two_cc two_open exec_cc exec_cuda env_sibling dot_sibling split_open; do
    cp "$repo/tests/gpu.ml" "$repo/tests/$f.ml"
  done
  : >"$repo/tests/env_sibling_cc.expected"
  : >"$repo/tests/dot_sibling.cc.expected"
  : >"$repo/tests/split_inferred.expected"
  : >"$repo/tests/nested.expected"
  : >"$repo/tests/js_nested.expected"
  : >"$repo/tests/cfg_only_cc.expected"
  : >"$repo/tests/cfg_plus_gen_cc.expected"
  : >"$repo/tests/two_rules_pin.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2
  printf 'let used = 3\nlet other = 2\n' >"$repo/lib/gpu_core.ml"
  gpu_evidence() {
    sed -n 's/^affected: gpu-gated: \([^:]*\):.*/\1/p' "$err" | sort >"$TMP/evidence"
    sort "$out" >"$TMP/selected"
    if cmp -s "$TMP/evidence" "$TMP/selected"; then
      report 0 'GPU evidence names exactly the selected aliases'
    else report 1 'GPU evidence names exactly the selected aliases' "$(cat "$TMP/evidence")"; fi
  }
  affected --gpu-gated --referenced-only HEAD
  gpu_evidence
  expect 'a changed function lists its GPU-gated callers, not CPU, off-GPU pinned, ungated predicate, or unrelated callers' 0 \
    @tests/runtest-action_gen_dep @tests/runtest-alias_dep_gpu @tests/runtest-attached_adep_cc @tests/runtest-attached_env_cc @tests/runtest-cfg_plus_gen_cc @tests/runtest-cond_pin_cc @tests/runtest-cuda_leg @tests/runtest-dot_sibling @tests/runtest-env_sibling @tests/runtest-env_var_gpu @tests/runtest-exec_cc_rule_any @tests/runtest-exec_cc_rule_cuda @tests/runtest-gpu @tests/runtest-js_nested @tests/runtest-leg @tests/runtest-marked @tests/runtest-nested @tests/runtest-pin_bad @tests/runtest-pin_contra @tests/runtest-pin_dup @tests/runtest-pin_mixed @tests/runtest-rule @tests/runtest-seeded_gated @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu @tests/runtest-split_adep @tests/runtest-split_gen_dep @tests/runtest-split_helper @tests/runtest-split_inferred @tests/runtest-split_rules @tests/runtest-split_subdir @tests/runtest-test_cuda_extra_cc @tests/runtest-test_gen_dep @tests/runtest-two_owners @tests/runtest-two_rules_pin
  if grep -qxF 'affected: gpu-gated: @tests/runtest-two_owners: tests/two_open.ml names on_gpu' "$err"; then
    report 0 'a two-owner alias excludes only the cc-pinned owner and selects from the unpinned owner source'
  else
    report 1 'a two-owner alias excludes only the cc-pinned owner and selects from the unpinned owner source' \
      "$(grep '^affected: gpu-gated: @tests/runtest-two_owners:' "$err")"
  fi
  if grep -qxF 'affected: gpu-gated: @tests/runtest-split_subdir: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-split_helper: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-split_inferred: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-split_gen_dep: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-split_adep: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-nested: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-js_nested: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-two_rules_pin: tests/split_open.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-cond_pin_cc: tests/cond_pin_cc.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-test_gen_dep: tests/test_gen_dep.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-action_gen_dep: tests/action_gen_dep.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-cfg_plus_gen_cc: tests/cfg_plus_gen_cc.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-attached_adep_cc: tests/exec_cc.ml names on_gpu' "$err" &&
     grep -qxF 'affected: gpu-gated: @tests/runtest-attached_env_cc: tests/exec_cc.ml names on_gpu' "$err"; then
    report 0 'indirect deps, artifact-named deps, custom actions, multiple rules, conditional owners, and attached/subdir rules keep GPU evidence selected'
  else
    report 1 'indirect deps, artifact-named deps, custom actions, multiple rules, conditional owners, and attached/subdir rules keep GPU evidence selected' \
      "$(grep -E '^affected: gpu-gated: @tests/runtest-(split_(subdir|helper|inferred|gen_dep|adep)|nested|js_nested|two_rules_pin|cond_pin_cc|test_gen_dep|action_gen_dep|cfg_plus_gen_cc|attached_(adep|env)_cc):' "$err" | tr '\n' '|')"
  fi
  if grep -qxF 'affected: gpu-gated: @tests/runtest-test_cuda_extra_cc: a GPU ocannl-backend marker on its owner' "$err"; then
    report 0 'an extra cc rule sharing runtest-<test> does not suppress the test stanza CUDA marker'
  else
    report 1 'an extra cc rule sharing runtest-<test> does not suppress the test stanza CUDA marker' \
      "$(grep '^affected: gpu-gated: @tests/runtest-test_cuda_extra_cc:' "$err")"
  fi
  affected HEAD --gpu-gated
  expect 'default GPU reach retains the link-only GPU consumer' 0 \
    @tests/runtest-action_gen_dep @tests/runtest-alias_dep_gpu @tests/runtest-attached_adep_cc @tests/runtest-attached_env_cc @tests/runtest-cfg_plus_gen_cc @tests/runtest-cond_pin_cc @tests/runtest-cuda_leg @tests/runtest-dot_sibling @tests/runtest-env_sibling @tests/runtest-env_var_gpu @tests/runtest-exec_cc_rule_any @tests/runtest-exec_cc_rule_cuda @tests/runtest-gpu @tests/runtest-js_nested @tests/runtest-leg @tests/runtest-marked @tests/runtest-nested @tests/runtest-pin_bad @tests/runtest-pin_contra @tests/runtest-pin_dup @tests/runtest-pin_mixed @tests/runtest-rule @tests/runtest-seeded_gated @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu @tests/runtest-split_adep @tests/runtest-split_gen_dep @tests/runtest-split_helper @tests/runtest-split_inferred @tests/runtest-split_rules @tests/runtest-split_subdir @tests/runtest-test_cuda_extra_cc @tests/runtest-test_gen_dep @tests/runtest-two_owners @tests/runtest-two_rules_pin @tests/runtest-unrelated
  # Remove the call, keeping the gate: reach must come from the changed function.
  printf 'let on_gpu = false\nlet () = if on_gpu then ignore Gpu_core.other\n' >"$repo/tests/gpu.ml"
  affected --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml
  expect 'removing the changed function call removes that gated test from the first tier' 0 \
    @tests/runtest-action_gen_dep @tests/runtest-alias_dep_gpu @tests/runtest-attached_adep_cc @tests/runtest-attached_env_cc @tests/runtest-cfg_plus_gen_cc @tests/runtest-cond_pin_cc @tests/runtest-cuda_leg @tests/runtest-dot_sibling @tests/runtest-env_sibling @tests/runtest-env_var_gpu @tests/runtest-exec_cc_rule_any @tests/runtest-exec_cc_rule_cuda @tests/runtest-js_nested @tests/runtest-leg @tests/runtest-marked @tests/runtest-nested @tests/runtest-pin_bad @tests/runtest-pin_contra @tests/runtest-pin_dup @tests/runtest-pin_mixed @tests/runtest-rule @tests/runtest-seeded_gated @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu @tests/runtest-split_adep @tests/runtest-split_gen_dep @tests/runtest-split_helper @tests/runtest-split_inferred @tests/runtest-split_rules @tests/runtest-split_subdir @tests/runtest-test_cuda_extra_cc @tests/runtest-test_gen_dep @tests/runtest-two_owners @tests/runtest-two_rules_pin
  # Without the probe, owner-stanza off-GPU pins still apply (only for eligible aliases) while rule-level exclusion fails closed.
  OCANNL_TOOL_AFFECTED_PROBE=0 affected --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml
  if [ "$rc" = 0 ] &&
     ! grep -qxF '@tests/runtest-pin_none' "$out" &&
     ! grep -qxF '@tests/runtest-pin_cc' "$out" &&
     ! grep -qxF '@tests/runtest-pin_multidev' "$out" &&
     ! grep -qxF '@tests/runtest-cfg_only_cc' "$out" &&
     grep -qxF '@tests/runtest-cond_pin_cc' "$out" &&
     grep -qxF '@tests/runtest-test_gen_dep' "$out" &&
     grep -qxF '@tests/runtest-action_gen_dep' "$out" &&
     grep -qxF '@tests/runtest-cfg_plus_gen_cc' "$out" &&
     grep -qxF '@tests/runtest-env_sibling_cc' "$out" &&
     grep -qxF '@tests/runtest-dot_sibling-cc' "$out"; then
    report 0 'without the probe, owner-stanza off-GPU pins exclude while rule-level off-GPU exclusion fails closed'
  else
    report 1 'without the probe, owner-stanza off-GPU pins exclude while rule-level off-GPU exclusion fails closed' \
      "exit $rc; out: $(tr '\n' ' ' <"$out")"
  fi
  gpu_pin_excl_label='negative control: removing off-GPU pin exclusion brings back none/cc/multidev_cc and rule-pinned aliases'
  if run_affected_mutant "$gpu_pin_excl_label" \
      'if (!$rule_pins_off_gpu && !$owner_pins_off_gpu) {' \
      'if (1) {' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF '@tests/runtest-pin_none' "$out" &&
       grep -qxF '@tests/runtest-pin_cc' "$out" &&
       grep -qxF '@tests/runtest-pin_multidev' "$out" &&
       grep -qxF '@tests/runtest-cfg_only_cc' "$out" &&
       grep -qxF '@tests/runtest-rule_pin_none' "$out" &&
       grep -qxF '@tests/runtest-exec_cuda_rule_cc' "$out" &&
       grep -qxF '@tests/runtest-env_sibling_cc' "$out" &&
       grep -qxF '@tests/runtest-dot_sibling-cc' "$out"; then
      report_mutant 0 "$gpu_pin_excl_label"
    else
      report_mutant 1 "$gpu_pin_excl_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  gpu_single_exec_label='negative control: dropping the single-execution gate lets a cc rule suppress split_open.ml on runtest-split_rules'
  if run_affected_mutant "$gpu_single_exec_label" \
      'return undef unless $single_execution;' \
      'return undef unless 1;' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       ! grep -qxF '@tests/runtest-split_rules' "$out"; then
      report_mutant 0 "$gpu_single_exec_label"
    else
      report_mutant 1 "$gpu_single_exec_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  gpu_pred_label='negative control: matching GPU-only capability predicates is what lists predicate-gated owners'
  if run_affected_mutant "$gpu_pred_label" \
      '|| $ids =~ $gpu_capability_pred_re)' \
      '|| 0)' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    expect_mutant "$gpu_pred_label" 0 \
      @tests/runtest-action_gen_dep @tests/runtest-alias_dep_gpu @tests/runtest-attached_adep_cc @tests/runtest-attached_env_cc @tests/runtest-cfg_plus_gen_cc @tests/runtest-cond_pin_cc @tests/runtest-cuda_leg @tests/runtest-dot_sibling @tests/runtest-env_sibling @tests/runtest-env_var_gpu @tests/runtest-exec_cc_rule_any @tests/runtest-exec_cc_rule_cuda @tests/runtest-js_nested @tests/runtest-leg @tests/runtest-marked @tests/runtest-nested @tests/runtest-pin_bad @tests/runtest-pin_contra @tests/runtest-pin_dup @tests/runtest-pin_mixed @tests/runtest-rule @tests/runtest-shared @tests/runtest-skipped_gpu @tests/runtest-split_adep @tests/runtest-split_gen_dep @tests/runtest-split_helper @tests/runtest-split_inferred @tests/runtest-split_rules @tests/runtest-split_subdir @tests/runtest-test_cuda_extra_cc @tests/runtest-test_gen_dep @tests/runtest-two_owners @tests/runtest-two_rules_pin
  fi
  gpu_gated_comb_label='negative control: matching Verdict.gated* combinators with ~when_ is what lists gated-only GPU owners'
  if run_affected_mutant "$gpu_gated_comb_label" \
      'my $gpu_when_combinator_re = qr/\b(?:leg|sub_leg|gated|gated_all|gated_alli|gated_exists)\b/;' \
      'my $gpu_when_combinator_re = qr/\b(?:leg)\b/;' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    expect_mutant "$gpu_gated_comb_label" 0 \
      @tests/runtest-action_gen_dep @tests/runtest-alias_dep_gpu @tests/runtest-attached_adep_cc @tests/runtest-attached_env_cc @tests/runtest-cfg_plus_gen_cc @tests/runtest-cond_pin_cc @tests/runtest-cuda_leg @tests/runtest-dot_sibling @tests/runtest-env_sibling @tests/runtest-env_var_gpu @tests/runtest-exec_cc_rule_any @tests/runtest-exec_cc_rule_cuda @tests/runtest-js_nested @tests/runtest-leg @tests/runtest-marked @tests/runtest-nested @tests/runtest-pin_bad @tests/runtest-pin_contra @tests/runtest-pin_dup @tests/runtest-pin_mixed @tests/runtest-rule @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu @tests/runtest-split_adep @tests/runtest-split_gen_dep @tests/runtest-split_helper @tests/runtest-split_inferred @tests/runtest-split_rules @tests/runtest-split_subdir @tests/runtest-test_cuda_extra_cc @tests/runtest-test_gen_dep @tests/runtest-two_owners @tests/runtest-two_rules_pin
  fi
  gpu_label='negative control: disabling gate discovery loses the expected GPU aliases'
  # Keep the later reporting branch intact so the cut isolates discovery.
  gpu_discovery='
  for my $a (grep { !$hidden{$_->{name}} && $tier{$_->{name}} } @al) {'
  if run_affected_mutant "$gpu_label" 'if ($gpu_gated) {'"$gpu_discovery" 'if (0) {'"$gpu_discovery" \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    expect_mutant "$gpu_label" 0
  fi
  gpu_bad_label='negative control: ignoring affected_bad_backend_marker leaks malformed GPU markers into --gpu-gated'
  if run_affected_mutant "$gpu_bad_label" \
      'return "bad" if defined dfield($ds->{x}, "affected_bad_backend_marker");' \
      'return "bad" if 0;' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    if [ "$rc" = 0 ] && grep -qxF '@tests/runtest-bad_marker' "$out" &&
       grep -qxF '@tests/runtest-bad_rule' "$out"; then
      report_mutant 0 "$gpu_bad_label"
    else
      report_mutant 1 "$gpu_bad_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  gpu_contra_label='negative control: bypassing stanza_backend_decl leaks malformed and contradictory GPU markers into --gpu-gated'
  if run_affected_mutant "$gpu_contra_label" \
      'my $decl = stanza_backend_decl($ds);' \
      'my $decl = [ map { @$_ } dfields($ds->{x}, $ds->{kind} eq "rule" ? "affected_rule_backends" : "affected_stanza_backends") ];' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    if [ "$rc" = 0 ] && grep -qxF '@tests/runtest-bad_marker' "$out" &&
       grep -qxF '@tests/runtest-contra_marker' "$out" &&
       grep -qxF '@tests/runtest-bad_rule' "$out"; then
      report_mutant 0 "$gpu_contra_label"
    else
      report_mutant 1 "$gpu_contra_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
fi

if harness_leg 'backend-default markers'; then
  repo=$TMP/backend-default-project
  mkdir -p "$repo/tools" "$repo/lib" "$repo/other_lib" "$repo/tests" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/lib/dune" <<'DUNE'
(library
 ; ocannl-backend-default: plan = cuda,hip Gpu_core.gate -- GPU default seeding gate
 ; ocannl-backend-default: cpu-plan = cc Gpu_core.gate -- CPU default plan
 ; ocannl-backend-default: mixed-plan = cc,cuda Gpu_core.gate -- mixed CPU/CUDA default plan
 (name gpu_core)
 (modules gpu_core))
DUNE
  printf 'let gate = 1\nlet used = 2\n' >"$repo/lib/gpu_core.ml"
  cat >"$repo/other_lib/dune" <<'DUNE'
(library
 (name other_core)
 (modules gpu_core))
DUNE
  printf 'let gate = 100\nlet other_used = 200\n' >"$repo/other_lib/gpu_core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(
 ; ocannl-backend-default: plan -- marker immediately after opening paren, before head atom
 test
 (name declared)
 (modules declared)
 (libraries gpu_core other_core))
(test
 (name undeclared)
 (modules undeclared)
 (libraries gpu_core))
(test
 ; ocannl-backend-default: cpu-plan -- reads CPU default plan
 (name declared_cc)
 (modules declared_cc)
 (libraries gpu_core))
(test
 ; ocannl-backend: cc -- CPU-pinned reader of a cc,cuda default stays out of --gpu-gated
 ; ocannl-backend-default: mixed-plan -- reads mixed plan on cc only
 (name cc_mixed)
 (modules cc_mixed)
 (libraries gpu_core))
(test
 ; ocannl-backend: cc,bogus -- malformed owner marker must not suppress mixed-plan GPU routing
 ; ocannl-backend-default: mixed-plan -- reads mixed plan with malformed owner marker
 (name bad_owner_mixed)
 (modules bad_owner_mixed)
 (libraries gpu_core))
(executable
 ; ocannl-backend-default: plan -- slow runner inherits from executable owner
 (name exec_reader)
 (modules exec_reader)
 (libraries gpu_core))
(rule
 (alias slow-exec_reader)
 (action (run %{exe:exec_reader.exe})))
(test
 ; ocannl-backend-default: plan -- default test reads GPU plan
 (name variant_owner)
 (modules variant_owner)
 (libraries gpu_core))
(rule
 ; CPU variant: ocannl-backend: cc -- prose-prefixed CPU-only override does not inherit GPU default marker
 (target variant_owner-cc.actual)
 (action (with-stdout-to %{target} (run %{exe:variant_owner.exe}))))
(rule
 (alias runtest-variant_owner-cc)
 (action (diff variant_owner-cc.expected variant_owner-cc.actual)))
(rule
 ; ocannl-backend: cc
 (target variant_owner-badcc.actual)
 (action (with-stdout-to %{target} (run %{exe:variant_owner.exe}))))
(rule
 (alias runtest-variant_owner-badcc)
 (action (diff variant_owner-badcc.expected variant_owner-badcc.actual)))
(rule
 ; ocannl-backend: cc -- enabled conditional CPU variant still overrides GPU default
 (enabled_if true)
 (target variant_owner-cc_cond.actual)
 (action (with-stdout-to %{target} (run %{exe:variant_owner.exe}))))
(rule
 (alias runtest-variant_owner-cc_cond)
 (action (diff variant_owner-cc_cond.expected variant_owner-cc_cond.actual)))
DUNE
  for f in declared undeclared declared_cc cc_mixed bad_owner_mixed exec_reader variant_owner; do
    printf 'let () = ignore Gpu_core.used\n' >"$repo/tests/$f.ml"
  done
  : >"$repo/tests/variant_owner-cc.expected"
  : >"$repo/tests/variant_owner-badcc.expected"
  : >"$repo/tests/variant_owner-cc_cond.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2
  # 1. Diff inside `gate`: declared GPU readers route under --gpu-gated --referenced-only;
  # undeclared, CPU-only default, and CPU-pinned variant rule stay out, while malformed
  # owner/rule ocannl-backend markers are treated as absent so GPU defaults still route.
  printf 'let gate = 10\nlet used = 2\n' >"$repo/lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  sed -n 's/^affected: gpu-gated: \([^:]*\):.*/\1/p' "$err" | sort >"$TMP/bd-evidence"
  sort "$out" >"$TMP/bd-selected"
  if cmp -s "$TMP/bd-evidence" "$TMP/bd-selected"; then
    report 0 'backend-default GPU evidence names exactly the selected aliases'
  else report 1 'backend-default GPU evidence names exactly the selected aliases' "$(cat "$TMP/bd-evidence")"; fi
  expect 'a diff inside a declared gate routes declared GPU readers (including malformed-marker readers, not undeclared, cc-default, or cc-pinned variant)' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-declared @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 2. --why explains the backend-default promotion.
  affected --why @tests/runtest-declared HEAD
  if [ "$rc" = 0 ] && grep -q '^affected: why @tests/runtest-declared: REFERENCED:' "$err" &&
     grep -q 'backend-default marker `plan` (cuda,hip) matches changed definition(s) Gpu_core\.gate' "$err"; then
    report 0 '--why explains a backend-default promotion with the default name and matched definition'
  else report 1 '--why explains a backend-default promotion with the default name and matched definition' "$(cat "$err")"; fi
  # 3. Plain --referenced-only promotes both GPU and CPU default readers (including cc-pinned reader of cc,cuda), keeping undeclared link-only.
  affected --referenced-only HEAD
  expect 'a CPU-only backend-default and cc-pinned mixed-default reader promote to first tier without entering --gpu-gated' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-cc_mixed @tests/runtest-declared @tests/runtest-declared_cc @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 4. Unfiltered --gpu-gated still omits undeclared, declared_cc, and the cc-pinned variant.
  affected --gpu-gated HEAD
  expect 'unfiltered --gpu-gated omits undeclared, CPU-only default, and cc-pinned variant' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-declared @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 5. Mutant negative controls: neutralizing declared_touch drops routed readers; reading raw
  #    owner/rule backend markers instead of validated declarations drops malformed-marker GPU readers.
  bd_label='negative control: disabling declared_touch drops the backend-default GPU readers'
  if run_affected_mutant "$bd_label" \
      'sub declared_touch {   # reached owner index -> arrayref of matched default records' \
      'sub declared_touch { return [];' \
      --gpu-gated --referenced-only HEAD; then
    expect_mutant "$bd_label" 0
  fi
  bd_owner_label='negative control: reading raw owner backend markers lets malformed cc,bogus suppress mixed-plan GPU routing'
  if run_affected_mutant "$bd_owner_label" \
      'stanza_bks => @pinned_bks ? { map { $_ => 1 } @pinned_bks } : undef,' \
      'stanza_bks => do { my @sb = map { @$_ } dfields($ds->{x}, "affected_stanza_backends"); @sb ? { map { $_ => 1 } @sb } : undef },' \
      --gpu-gated --referenced-only HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] && ! grep -qxF '@tests/runtest-bad_owner_mixed' "$out"; then
      report_mutant 0 "$bd_owner_label"
    else
      report_mutant 1 "$bd_owner_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  bd_rule_label='negative control: reading raw rule backend markers lets reasonless cc suppress plan GPU routing'
  if run_affected_mutant "$bd_rule_label" \
      'push @rule_backend_stanzas, { %$ds, pinned_bks => \@pinned_bks } if $ds->{kind} eq "rule" && @pinned_bks;' \
      'push @rule_backend_stanzas, { %$ds, pinned_bks => [ map { @$_ } dfields($ds->{x}, "affected_rule_backends") ] } if $ds->{kind} eq "rule" && defined dfield($ds->{x}, "affected_rule_backends");' \
      --gpu-gated --referenced-only HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] && ! grep -qxF '@tests/runtest-variant_owner-badcc' "$out"; then
      report_mutant 0 "$bd_rule_label"
    else
      report_mutant 1 "$bd_rule_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  # 6. Diff inside sibling definition `used` only: plan only lists `gate`, so no GPU routing.
  printf 'let gate = 1\nlet used = 20\n' >"$repo/lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  expect 'a diff in an undeclared sibling definition routes no backend-default reader under --gpu-gated' 0
  # 7. Comment-only diff in gpu_core.ml: touches no definition, so no routing.
  printf '(* harmless comment *)\nlet gate = 1\nlet used = 2\n' >"$repo/lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  expect 'a comment-only diff routes no backend-default reader' 0
  git_q checkout -q -- lib/gpu_core.ml || exit 2
  # 7b. Same-named module in another library (`other_lib/gpu_core.ml`): must NOT route `lib`'s default.
  printf 'let gate = 999\nlet other_used = 200\n' >"$repo/other_lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  expect 'a same-named module edit in another library routes no reader of the declaring library default' 0
  git_q checkout -q -- other_lib/gpu_core.ml || exit 2
  # 8. Whole-module --files: conservatively covers every definition of Gpu_core.
  affected --gpu-gated --referenced-only --files lib/gpu_core.ml
  expect 'a whole-module --files change routes declared GPU readers and still excludes undeclared and cc-only' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-declared @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 9. Malformed or undefined backend-default marker refuses fail-closed (exit 2).
  printf '(test\n ; ocannl-backend-default: unknown-plan -- reads undefined default\n (name bad)\n (modules bad))\n' >>"$repo/tests/dune"
  printf 'let () = ()\n' >"$repo/tests/bad.ml"
  affected --files lib/gpu_core.ml
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -q 'names `unknown-plan`, which no `(library)` stanza defines' "$err"; then
    report 0 'an undefined backend-default reader name fails closed (exit 2)'
  else report 1 'an undefined backend-default reader name fails closed (exit 2)' "exit $rc; $(cat "$err")"; fi
fi

if harness_leg 'sweep-driver rules emit reached-by-sweep-driver lines for literal .sh deps alone #sweep-driver'; then
  repo=$TMP/sweep-driver-repo
  mkdir -p "$repo/tools" "$repo/test/operations" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/test/operations/dune" <<'DUNE'
(executable (name sweep_harness_driver) (modules sweep_harness_driver))
(rule
 (alias runtest-sweep_probe)
 (deps probe.sh data.txt)
 (action (run %{dep:sweep_harness_driver.exe} %{dep:probe.sh})))
(rule
 (alias runtest-other)
 (deps probe.sh)
 (action (progn)))
DUNE
  printf 'let () = ()\n' >"$repo/test/operations/sweep_harness_driver.ml"
  printf '#!/bin/sh\n:\n' >"$repo/test/operations/probe.sh"
  printf 'data\n' >"$repo/test/operations/data.txt"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm sweep-driver-fixture || exit 2
  affected --files test/operations/probe.sh
  if [ "$rc" = 0 ] &&
     grep -qxF 'affected: test/operations/probe.sh: reached by sweep driver alias @test/operations/runtest-sweep_probe' "$err" &&
     ! grep -qF 'reached by sweep driver alias @test/operations/runtest-other' "$err" &&
     grep -qxF 'affected: test/operations/probe.sh: named as a dependency by the rule of @test/operations/runtest-other' "$err"; then
    report 0 'a sweep-driver rule emits reached-by-sweep-driver for its literal .sh dep; a non-sweep rule does not'
  else
    report 1 'a sweep-driver rule emits reached-by-sweep-driver for its literal .sh dep; a non-sweep rule does not' \
      "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"
  fi
  affected --files test/operations/data.txt
  if [ "$rc" = 0 ] && ! grep -qF 'reached by sweep driver alias' "$err"; then
    report 0 'a non-shell dep of a sweep-driver rule emits no reached-by-sweep-driver line'
  else
    report 1 'a non-shell dep of a sweep-driver rule emits no reached-by-sweep-driver line' \
      "exit $rc; stderr: $(cat "$err")"
  fi
  OCANNL_TOOL_AFFECTED_PROBE=0 affected --files test/operations/probe.sh
  if [ "$rc" = 0 ] &&
     grep -qxF 'affected: test/operations/probe.sh: sweep-driver reach unavailable (dune probe did not run)' "$err"; then
    report 0 'disabling the Dune probe reports sweep-driver reach unavailable for a changed .sh file'
  else
    report 1 'disabling the Dune probe reports sweep-driver reach unavailable for a changed .sh file' \
      "exit $rc; stderr: $(cat "$err")"
  fi
  sweep_label='negative control: disabling runs_sweep_driver drops the sweep-driver reach line'
  if run_affected_mutant "$sweep_label" \
      'if runs_sweep_driver($by_name{$n});' \
      'if 0;' --files test/operations/probe.sh; then
    if [ "$rc" = 0 ] && ! grep -qF 'reached by sweep driver alias' "$err"; then
      report_mutant 0 "$sweep_label"
    else
      report_mutant 1 "$sweep_label" "exit $rc; $(cat "$err")"
    fi
  fi
fi

if harness_leg 'CROSS-CUTTING advice names ppx-output-diff for a changed ppx driver source'; then
  repo=$TMP/ppx-advice-repo
  # Split the script filename so harness-census does not treat this leg as executing it.
  ppx_diff_cmd="tools/ppx-output-diff"".sh"
  mkdir -p "$repo/tools" "$repo/ppx" "$repo/lib" "$repo/tests" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/ppx/dune" <<'DUNE'
(library
 (name demo_ppx)
 (kind ppx_rewriter)
 (modules demo_ppx))
(library
 (name narrow_ppx)
 (kind ppx_deriver)
 (modules narrow_ppx))
DUNE
  printf 'let x = 1\n' >"$repo/ppx/demo_ppx.ml"
  printf 'let y = 1\n' >"$repo/ppx/narrow_ppx.ml"
  cat >"$repo/lib/dune" <<'DUNE'
(library
 (name core_lib)
 (modules core))
DUNE
  printf 'let v = 1\n' >"$repo/lib/core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name t1) (modules t1) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t2) (modules t2) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t3) (modules t3) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t4) (modules t4) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t5) (modules t5) (libraries core_lib) (preprocess (pps narrow_ppx)))
DUNE
  for n in t1 t2 t3 t4 t5; do
    printf 'let () = ignore Core.v\n' >"$repo/tests/$n.ml"
  done
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

  # 1. Changed ppx_rewriter source reaching most of the suite -> CROSS-CUTTING + ppx advice naming the diff tool.
  affected --files ppx/demo_ppx.ml
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=cross-cutting' "$err" &&
     grep -qFx "affected: CROSS-CUTTING ppx advice: changed ppx driver source(s) (ppx/demo_ppx.ml): run \`$ppx_diff_cmd [--expect-source-changes] BASE HEAD\` to verify expanded-source reach" "$err"; then
    report 0 'CROSS-CUTTING change to a ppx_rewriter source emits ppx advice naming ppx-output-diff'
  else
    report 1 'CROSS-CUTTING change to a ppx_rewriter source emits ppx advice naming ppx-output-diff' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  # 2. Negative control: CROSS-CUTTING change to a plain library does NOT emit ppx advice.
  affected --files lib/core.ml
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=cross-cutting' "$err" &&
     ! grep -qF "$ppx_diff_cmd" "$err"; then
    report 0 'CROSS-CUTTING change to a non-ppx library omits ppx-output-diff advice'
  else
    report 1 'CROSS-CUTTING change to a non-ppx library omits ppx-output-diff advice' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  # 3. Non-CROSS-CUTTING change to a narrow ppx_deriver does NOT emit CROSS-CUTTING ppx advice.
  affected --files ppx/narrow_ppx.ml
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=ok' "$err" &&
     ! grep -qF 'CROSS-CUTTING ppx advice' "$err"; then
    report 0 'non-CROSS-CUTTING ppx change omits CROSS-CUTTING ppx advice'
  else
    report 1 'non-CROSS-CUTTING ppx change omits CROSS-CUTTING ppx advice' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  # 4. CROSS-CUTTING change to a library alongside a comment-only edit to a ppx_deriver still emits ppx advice.
  printf 'let v = 2\n' >"$repo/lib/core.ml"
  printf '\n(* Comment-only ppx driver edit. *)\n' >>"$repo/ppx/narrow_ppx.ml"
  affected HEAD
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=cross-cutting' "$err" &&
     grep -qFx "affected: CROSS-CUTTING ppx advice: changed ppx driver source(s) (ppx/narrow_ppx.ml): run \`$ppx_diff_cmd [--expect-source-changes] BASE HEAD\` to verify expanded-source reach" "$err"; then
    report 0 'CROSS-CUTTING change beside a comment-only ppx_deriver edit still emits ppx advice'
  else
    report 1 'CROSS-CUTTING change beside a comment-only ppx_deriver edit still emits ppx advice' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi
fi

if harness_leg 'CROSS-CUTTING advice names reached slow- and train- aliases including link-only'; then
  saved_repo=$repo
  repo=$TMP/cc-slow-train-repo
  mkdir -p "$repo/tools" "$repo/lib" "$repo/other" "$repo/tests" "$repo/test/training" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/lib/dune" <<'DUNE'
(library (name core_lib) (modules core helper))
DUNE
  printf 'let used = 1\nlet untouched = 2\n' >"$repo/lib/helper.ml"
  printf 'let v = Helper.used\nlet u = Helper.untouched\n' >"$repo/lib/core.ml"
  cat >"$repo/other/dune" <<'DUNE'
(library (name other_lib) (modules other))
DUNE
  printf 'let k = 1\n' >"$repo/other/other.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name t1) (modules t1) (libraries core_lib))
(test (name t2) (modules t2) (libraries core_lib))
(test (name t3) (modules t3) (libraries core_lib))
(test (name t4) (modules t4) (libraries core_lib))
(executable (name s_direct) (modules s_direct) (libraries core_lib))
(rule (target s_direct.actual) (action (with-stdout-to %{target} (run ./s_direct.exe))))
(rule (alias slow-direct) (action (diff s_direct.expected s_direct.actual)))
(executable (name s_link) (modules s_link) (libraries core_lib))
(rule (target s_link.actual) (action (with-stdout-to %{target} (run ./s_link.exe))))
(rule (alias slow-link) (action (diff s_link.expected s_link.actual)))
(executable (name s_other) (modules s_other) (libraries other_lib))
(rule (target s_other.actual) (action (with-stdout-to %{target} (run ./s_other.exe))))
(rule (alias slow-other) (action (diff s_other.expected s_other.actual)))
DUNE
  for n in t1 t2 t3 t4; do
    printf 'let () = ignore Core_lib.Helper.used\n' >"$repo/tests/$n.ml"
    : >"$repo/tests/$n.expected"
  done
  printf 'let () = ignore Core_lib.Helper.used\n' >"$repo/tests/s_direct.ml"
  printf 'let () = ignore Core_lib.Helper.untouched\n' >"$repo/tests/s_link.ml"
  printf 'let () = ignore Other_lib.Other.k\n' >"$repo/tests/s_other.ml"
  : >"$repo/tests/s_direct.expected"
  : >"$repo/tests/s_link.expected"
  : >"$repo/tests/s_other.expected"
  cat >"$repo/test/training/dune" <<'DUNE'
(executable (name tr_direct) (modules tr_direct) (libraries core_lib))
(rule (target tr_direct.actual) (action (with-stdout-to %{target} (run ./tr_direct.exe))))
(rule (alias train-direct) (action (diff tr_direct.expected tr_direct.actual)))
(executable (name tr_link) (modules tr_link) (libraries core_lib))
(rule (target tr_link.actual) (action (with-stdout-to %{target} (run ./tr_link.exe))))
(rule (alias train-link) (action (diff tr_link.expected tr_link.actual)))
(executable (name tr_other) (modules tr_other) (libraries other_lib))
(rule (target tr_other.actual) (action (with-stdout-to %{target} (run ./tr_other.exe))))
(rule (alias train-other) (action (diff tr_other.expected tr_other.actual)))
DUNE
  printf 'let () = ignore Core_lib.Helper.used\n' >"$repo/test/training/tr_direct.ml"
  printf 'let () = ignore Core_lib.Helper.untouched\n' >"$repo/test/training/tr_link.ml"
  printf 'let () = ignore Other_lib.Other.k\n' >"$repo/test/training/tr_other.ml"
  : >"$repo/test/training/tr_direct.expected"
  : >"$repo/test/training/tr_link.expected"
  : >"$repo/test/training/tr_other.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

  # 1. Edit only `Helper.used`: t1..t4, slow-direct, train-direct rank first (6 of 10 -> first-tier CROSS-CUTTING);
  #    slow-link and train-link are link-only. Both direct and link-only slow-/train- aliases are named.
  printf 'let used = 2\nlet untouched = 2\n' >"$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qF 'build @runtest @train -j 4' "$err" &&
     grep -qF '(including its 2 owed train- alias(es), listed below)' "$err" &&
     grep -qF 'but its 2 slow- alias(es) (listed below)' "$err" &&
     grep -qF 'build @runtest @train <slow-alias>...' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-link' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-link' "$err" &&
     ! grep -qF '@tests/slow-other' "$err" &&
     ! grep -qF '@test/training/train-other' "$err"; then
    report 0 'CROSS-CUTTING advice recommends build @runtest @train and names direct and link-only slow- and train- aliases'
  else
    report 1 'CROSS-CUTTING advice recommends build @runtest @train and names direct and link-only slow- and train- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 2. --referenced-only on a first-tier CROSS-CUTTING change still names link-only slow- and train- aliases.
  affected --referenced-only HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     ! grep -qxF '@tests/slow-link' "$out" && ! grep -qxF '@test/training/train-link' "$out" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-link' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-link' "$err"; then
    report 0 'CROSS-CUTTING advice under --referenced-only still names link-only slow- and train- aliases'
  else
    report 1 'CROSS-CUTTING advice under --referenced-only still names link-only slow- and train- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 3. Mixed change with a comment-only edit on other_lib excludes comment-only link-only slow-/train- aliases.
  printf '\n(* Comment-only edit on other_lib. *)\n' >>"$repo/other/other.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qF '(including its 2 owed train- alias(es), listed below)' "$err" &&
     grep -qF 'but its 2 slow- alias(es) (listed below)' "$err" &&
     ! grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-other' "$err" &&
     ! grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-other' "$err"; then
    report 0 'CROSS-CUTTING advice excludes comment-only link-only slow- and train- aliases'
  else
    report 1 'CROSS-CUTTING advice excludes comment-only link-only slow- and train- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- other/other.ml || exit 2

  # 4. CROSS-CUTTING + INCOMPLETE directs the worker to resolve UNMAPPED and re-plan before requesting a run,
  #    while still listing known train- and slow- aliases.
  affected --files lib/helper.ml nowhere/ghost.ml
  trailer
  if [ "$rc" = 3 ] && [ "$verdict" = 'cross-cutting,incomplete' ] &&
     grep -qF 'the merge gate refuses CROSS-CUTTING+INCOMPLETE until the UNMAPPED path is resolved; resolve it and re-plan before requesting an owed run (known 2 train- and 2 slow- alias(es) listed below)' "$err" &&
     ! grep -qF 'tools/owed-run''.sh record' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-link' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-link' "$err"; then
    report 0 'CROSS-CUTTING + INCOMPLETE advice directs resolving UNMAPPED before requesting a run while listing known train-/slow- aliases'
  else
    report 1 'CROSS-CUTTING + INCOMPLETE advice directs resolving UNMAPPED before requesting a run while listing known train-/slow- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 5. Non-CROSS-CUTTING change reaching slow- and train- aliases omits CROSS-CUTTING slow/train lines.
  git_q checkout -q -- lib/helper.ml || exit 2
  affected --files other/other.ml
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     ! grep -q '^affected: CROSS-CUTTING' "$err"; then
    report 0 'non-CROSS-CUTTING change reaching slow- and train- aliases emits no CROSS-CUTTING slow/train lines'
  else
    report 1 'non-CROSS-CUTTING change reaching slow- and train- aliases emits no CROSS-CUTTING slow/train lines' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 6. CROSS-CUTTING + INCOMPLETE with zero reached train- aliases also directs resolving UNMAPPED first.
  repo=$saved_repo
  affected --files dune-project nowhere/ghost.ml
  trailer
  if [ "$rc" = 3 ] && [ "$verdict" = 'cross-cutting,incomplete' ] &&
     grep -qF 'the merge gate refuses CROSS-CUTTING+INCOMPLETE until the UNMAPPED path is resolved; resolve it and re-plan before requesting an owed run (known 2 slow- alias(es) listed below)' "$err" &&
     ! grep -qF 'tools/owed-run''.sh record' "$err" &&
     ! grep -q '^affected: CROSS-CUTTING train:' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t2/slow-gen' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t5/slow-usesh' "$err"; then
    report 0 'CROSS-CUTTING + INCOMPLETE with no reached train- aliases directs resolving UNMAPPED before requesting a run'
  else
    report 1 'CROSS-CUTTING + INCOMPLETE with no reached train- aliases directs resolving UNMAPPED before requesting a run' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi
fi

if harness_leg 'own_tokens flag audit'; then
  # gh-ocannl-2966: own_tokens reuses stanza_open_flags so test/executable owners
  # share the fail-closed compiler-flag audit (expanding checked-in (:include ...)
  # flag files on stanza and enclosing env stanzas, and refusing enclosing dune
  # includes).
  repo=$TMP/own-tokens-flags-repo
  mkdir -p "$repo/tools" "$repo/flaglib" "$repo/tenv_open" "$repo/tenv_safe" \
    "$repo/tstanza_open" "$repo/tstanza_safe" "$repo/tinc_open" "$repo/tgen_flag" "$repo/tnonlit/cases" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  printf '(library (name flaglib) (modules flaglib))\n' >"$repo/flaglib/dune"
  printf 'let used = 1\nlet other = 2\n' >"$repo/flaglib/flaglib.ml"
  cat >"$repo/tenv_open/dune" <<'DUNE'
(env (_ (flags (:standard (:include flags.sexp)))))
(test (name t_env_open) (modules t_env_open) (libraries flaglib))
DUNE
  printf '(-open Flaglib)\n' >"$repo/tenv_open/flags.sexp"
  printf 'let () = ignore used\n' >"$repo/tenv_open/t_env_open.ml"
  : >"$repo/tenv_open/t_env_open.expected"
  cat >"$repo/tenv_safe/dune" <<'DUNE'
(env (_ (flags (:standard (:include flags.sexp)))))
(test (name t_env_safe) (modules t_env_safe) (libraries flaglib))
DUNE
  printf '(-w -a)\n' >"$repo/tenv_safe/flags.sexp"
  printf 'let () = ()\n' >"$repo/tenv_safe/t_env_safe.ml"
  : >"$repo/tenv_safe/t_env_safe.expected"
  cat >"$repo/tstanza_open/dune" <<'DUNE'
(test (name t_stanza_open) (modules t_stanza_open) (libraries flaglib) (flags (:standard (:include flags.sexp))))
DUNE
  printf '(-open Flaglib)\n' >"$repo/tstanza_open/flags.sexp"
  printf 'let () = ignore used\n' >"$repo/tstanza_open/t_stanza_open.ml"
  : >"$repo/tstanza_open/t_stanza_open.expected"
  cat >"$repo/tstanza_safe/dune" <<'DUNE'
(test (name t_stanza_safe) (modules t_stanza_safe) (libraries flaglib) (flags (:standard (:include flags.sexp))))
DUNE
  printf '(-w -a)\n' >"$repo/tstanza_safe/flags.sexp"
  printf 'let () = ()\n' >"$repo/tstanza_safe/t_stanza_safe.ml"
  : >"$repo/tstanza_safe/t_stanza_safe.expected"
  cat >"$repo/tinc_open/dune" <<'DUNE'
(include extra.inc)
(test (name t_inc_open) (modules t_inc_open) (libraries flaglib))
DUNE
  printf '(env (_ (flags (:standard -open Flaglib))))\n' >"$repo/tinc_open/extra.inc"
  printf 'let () = ignore used\n' >"$repo/tinc_open/t_inc_open.ml"
  : >"$repo/tinc_open/t_inc_open.expected"
  cat >"$repo/tgen_flag/dune" <<'DUNE'
(rule (mode promote) (target flags.sexp) (action (write-file %{target} "(-open Flaglib)")))
(test (name t_gen_flag) (modules t_gen_flag) (libraries flaglib) (flags (:standard (:include flags.sexp))))
DUNE
  # Stale promoted copy in the source tree looks safe, while the rule generates -open.
  printf '(-w -a)\n' >"$repo/tgen_flag/flags.sexp"
  printf 'let () = ()\n' >"$repo/tgen_flag/t_gen_flag.ml"
  : >"$repo/tgen_flag/t_gen_flag.expected"
  # Nonliteral (:include ...) operands whose `..` would cancel a dynamic `%{...}`
  # or opaque `\x01` block-string component against a safe child flags.sexp while
  # Dune resolves to the parent directory's `-open` flags.sexp.
  printf '(-open Flaglib)\n' >"$repo/tnonlit/flags.sexp"
  printf '(-w -a)\n' >"$repo/tnonlit/cases/flags.sexp"
  cat >"$repo/tnonlit/cases/dune" <<'DUNE'
(test (name t_var_inc) (modules t_var_inc) (libraries flaglib)
 (flags (:standard (:include %{env:FLAGS_DIR=.}/../flags.sexp))))
(test (name t_blk_inc) (modules t_blk_inc) (libraries flaglib)
 (flags (:standard (:include
  "\| ./../flags.sexp
 ))))
DUNE
  printf 'let () = ignore used\n' >"$repo/tnonlit/cases/t_var_inc.ml"
  : >"$repo/tnonlit/cases/t_var_inc.expected"
  printf 'let () = ignore used\n' >"$repo/tnonlit/cases/t_blk_inc.ml"
  : >"$repo/tnonlit/cases/t_blk_inc.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

  printf 'let used = 2\nlet other = 2\n' >"$repo/flaglib/flaglib.ml"
  affected --referenced-only HEAD \
    --why @tenv_open/runtest-t_env_open --why @tinc_open/runtest-t_inc_open \
    --why @tenv_safe/runtest-t_env_safe --why @tgen_flag/runtest-t_gen_flag \
    --why @tnonlit/cases/runtest-t_var_inc --why @tnonlit/cases/runtest-t_blk_inc
  expect 'env/stanza (:include) with -open, promoted/nonliteral (:include), and enclosing (include) read as unknown while safe source (:include) stays known' 0 \
    @tenv_open/runtest-t_env_open @tgen_flag/runtest-t_gen_flag @tinc_open/runtest-t_inc_open @tnonlit/cases/runtest-t_blk_inc @tnonlit/cases/runtest-t_var_inc @tstanza_open/runtest-t_stanza_open
  if grep -qF 'unlisted compiler flag -open in env above tests t_env_open (tenv_open)' "$err" &&
     grep -qF 'enclosing dune include above tests t_inc_open (tinc_open)' "$err" &&
     grep -qF 'unreadable compiler flags in tests t_gen_flag (tgen_flag)' "$err" &&
     grep -qF 'unreadable compiler flags in tests t_var_inc (tnonlit/cases)' "$err" &&
     grep -qF 'unreadable compiler flags in tests t_blk_inc (tnonlit/cases)' "$err" &&
     grep -qF 'affected: why @tenv_safe/runtest-t_env_safe: LINK-ONLY:' "$err"; then
    report 0 '--why names stanza_open_flags reasons for unknown/promoted/nonliteral owners and keeps safe source (:include) link-only'
  else
    report 1 '--why names stanza_open_flags reasons for unknown/promoted/nonliteral owners and keeps safe source (:include) link-only' \
      "$(grep '^affected: why ' "$err" | tr '\n' '|')"
  fi
  nonlit_flag_label='negative control: rejecting nonliteral (:include) operands before rpath keeps %{...}/.. and block-string/.. fail-closed'
  if run_affected_mutant "$nonlit_flag_label" \
      'if ($raw_inc eq "" || $raw_inc =~ /^\x01/ || $raw_inc =~ /%\{/ || $raw_inc =~ /[\x00-\x1f\x7f]/) {' \
      'if (0) {' \
      --referenced-only HEAD; then
    expect_mutant "$nonlit_flag_label" 0 \
      @tenv_open/runtest-t_env_open @tgen_flag/runtest-t_gen_flag @tinc_open/runtest-t_inc_open @tstanza_open/runtest-t_stanza_open
  fi
  gen_flag_label='negative control: rejecting rule-generated (:include) flag files keeps stale promoted copies fail-closed'
  if run_affected_mutant "$gen_flag_label" \
      'if (!defined $inc || !-f $inc || -l $inc || $seen_inc->{$inc} || !is_source_only_flag_file($inc)) {' \
      'if (!defined $inc || !-f $inc || -l $inc || $seen_inc->{$inc}) {' \
      --referenced-only HEAD; then
    expect_mutant "$gen_flag_label" 0 \
      @tenv_open/runtest-t_env_open @tinc_open/runtest-t_inc_open @tnonlit/cases/runtest-t_blk_inc @tnonlit/cases/runtest-t_var_inc @tstanza_open/runtest-t_stanza_open
  fi
  own_flags_label='negative control: auditing own_tokens through stanza_open_flags keeps env/stanza (:include -open), promoted (:include), and enclosing (include) first-tier'
  if run_affected_mutant "$own_flags_label" \
      '    if (defined(my $flag_why = stanza_open_flags($i))) {' \
      '    if (defined(my $flag_why = undef)) {' \
      --referenced-only HEAD; then
    expect_mutant "$own_flags_label" 0
  fi
fi

affected_close
