#!/usr/bin/env bash
# Controls for tools/tuner-trace-parity.sh, the base/head comparison of the scripted autotuner
# tests' diagnostic traces (gh-ocannl-2881), over a planted repository: a dune project whose
# `test/support` defines a stub `scripted_search` library, whose `test/config` builds a stand-in
# configuration reader, and whose `test/operations` builds two derived scripted tests
# (`tuner_alpha` as `(test)` with a fixture `setenv` action calling `Scripted_search.scripted`,
# `tuner_beta` as `(executable)` with a primary `(rule ...)` passing fixture CLI flags calling
# `Scripted_search.search`), one helper-only test (`helper_only`, linking `scripted_search` only
# for `with_observed_identity`, plus false-positive comment/string/quoted-string/identifier-prefix
# references), one unrelated plain test (`other_plain`), and expected-noise tests.
#
#   tools/test-tuner-trace-parity.sh          # run every leg
#   tools/test-tuner-trace-parity.sh --keep   # keep the scratch directory
#
# Every run increments per-test clock files so both scripted tests emit distinct wall/compile/
# plan-derivation durations, hex digests, pids, census device MiB, dispersed counters and (on odd
# runs) host-contention lines, while preserving candidate labels, counts, attempt order, stages,
# verdicts, outcomes, scripted best_ms and stdout claims.
#
# Revisions off `base`: `same` (unrelated README edit), `reordered` (two candidates attempted in
# opposite order; stdout unchanged), `dropped_stage` (one `event=stage` line dropped; stdout
# unchanged), `plan_changed` (derived seeded plan changes from `none` to `F_seeded`),
# `unbatched_ctrl` (untuned-default control reports a non-contention unbatched refusal),
# `stdout_diff` (stdout text changes, even a wall-like string), `status_diff` (exit status changes
# with same output), `added_test` (adds a third scripted test `tuner_gamma`), `empty_tests`
# (removes all derived scripted tests), `silent_both` (`tuner_alpha` emits no tuner stream lines),
# `structural_only` (`tuner_alpha` emits only structural `autotune: seeded_default:` lines),
# `block_str` (`test/operations/dune` contains a Dune `"\|` block string with an unmatched `(`),
# `sleeper` (`tuner_alpha` records its PID and sleeps for cancellation testing), `broken`
# (`tuner_alpha` fails to compile), `noconfig` (no `ocannl_config` copied), `liar_backend` (reader
# resolves cuda), `liar_log` (reader resolves autotune_log=false), `baddune` (unbalanced parens),
# `helper_to_scripted` (`helper_only` starts calling `Scripted_search.search`), `missing_ml`
# (stanza linking `scripted_search` with no `.ml` file), `unterm_comment` (unterminated OCaml
# comment in a `scripted_search`-linked test source), `quoted_ext_code` (`helper_only` carrying
# `{%example|...|}` / `{%%example.item tag|...|tag}` quoted extensions in code), `clock_driver`
# (adds `tuner_clock` linking `scripted_search` for `with_observed_identity` and installing a
# scripted clock via `Autotune.Seam.with_value Autotune.on_batch_wall`), `unlinked_clock` (adds
# `tuner_unlinked_clock` installing `Autotune.on_batch_wall` without linking `scripted_search`),
# `silenced_test` (adds `tuner_silenced_both` whose every search/tune call passes
# `~log:false ~progress:false`), `silenced_to_live` (`tuner_silenced_both` drops
# `~log:false ~progress:false` and emits a trace), `mixed_silenced` (adds `tuner_mixed`,
# `tuner_nested_silenced`, `tuner_one_stream` which must stay compared), `dune_gen_ml` (adds
# `copy_files` and `(select ...)` test stanzas), and `missing_unlinked_ml` (unlinked stanza with
# missing `.ml`).
#
# Cancellation boundary: cancelling a parity run is tested for the fork window, a stopped leader,
# and several leaders polled in one pass. How a process reaper other than init treats an already
# dead grandchild is not tested.
#
# It needs git, dune, ocamlc and perl; without them every leg is a counted skip.

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/tuner-trace-parity.sh"
. "$script_dir/../scripts/harness-support.sh"
. "$script_dir/../scripts/process-group.sh"
harness_args "$@"
harness_scratch test-tuner-trace-parity
# A CI step does not carry setup-ocaml's switch on its PATH: load it as the other toolchain
# harnesses do, leaving a host with no opam to the counted skips below.
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null
harness_require git dune ocamlc perl

# The fixture's own git: no ambient configuration, identity or repository selection.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid
# The harness's own settings never reach the subject through the caller.
unset OCANNL_BACKEND OCANNL_AUTOTUNE_LOG OCANNL_AUTOTUNE_PROGRESS OCANNL_LOG_LEVEL

R=$TMP/repo
# Planted directories by variable, and expected-noise stems split so tools/affected-tests.sh
# never links this harness to the repository's own test sources.
ops=$R/test/operations cfg=$R/test/config sup=$R/test/support
noise_disp=autotune_dispersion_attribution
noise_fiss=autotune_fission_sketch
noise_seeded=autotune_seeded_singles
mkdir -p "$ops" "$cfg" "$sup" "$TMP/subject-tmp"
printf '(lang dune 3.0)\n' >"$R/dune-project"
printf '_build/\n' >"$R/.gitignore"
printf 'a planted repository\n' >"$R/README"
printf '(library (name scripted_search) (modules scripted_search))\n(library (name autotune) (modules autotune))\n' >"$sup/dune"
cat >"$sup/scripted_search".ml <<'EOF'
let scripted ?measure:_ f = f ()
let search ?log:_ ?progress:_ ?measure:_ f = f ()
let with_observed_identity f = f ()
let scripted_helper () = ()
EOF
cat >"$sup/autotune".ml <<'EOF'
module Seam = struct
  let get _ = ()
  let set _ _ = ()
  let with_value _ _ f = f ()
end
let on_batch_wall = ()
let tune ?keep_fraction:_ ?log:_ ?progress:_ f = f ()
let tune_deferred ?keep_fraction:_ ?log:_ ?progress:_ f = f ()
EOF
printf '(executable (name ocannl_read_config))\n' >"$cfg/dune"
printf 'backend=cc\n' >"$cfg/ocannl_config"
cat >"$cfg/ocannl_read_config".ml <<'EOF'
let env k = match Sys.getenv_opt k with Some v -> v | None -> "unset"
let () =
  if Array.exists (( = ) "--read=backend") Sys.argv then print_endline (env "OCANNL_BACKEND")
  else if Array.exists (( = ) "--read=autotune_log") Sys.argv then print_endline (env "OCANNL_AUTOTUNE_LOG")
  else if Array.exists (( = ) "--read=autotune_progress") Sys.argv then print_endline (env "OCANNL_AUTOTUNE_PROGRESS")
  else (prerr_endline "unknown key"; exit 2)
EOF
cat >"$ops/dune" <<EOF
(copy_files (files ../config/ocannl_config))
(test
 (name tuner_alpha)
 (modules tuner_alpha)
 (libraries scripted_search)
 (action
  (setenv FIXTURE_VEC_BYTES 16
   (run %{test} "--ocannl_autotune_log=crown"))))
(executable
 (name tuner_beta)
 (modules tuner_beta)
 (libraries scripted_search))
(rule
 (target tuner_beta.actual)
 (action
  (with-stdout-to
   %{target}
   (run %{dep:tuner_beta.exe} "--ocannl_backend=cc" "--fixture-min-work=32768"))))
(test
 (name helper_only)
 (modules helper_only)
 (libraries scripted_search autotune))
(test
 (name other_plain)
 (modules other_plain))
(test
 (name ${noise_disp})
 (modules ${noise_disp})
 (libraries scripted_search))
(test
 (name ${noise_seeded})
 (modules ${noise_seeded})
 (libraries scripted_search))
(executable
 (name ${noise_fiss})
 (modules ${noise_fiss})
 (libraries scripted_search))
EOF
cat >"$ops/tuner_alpha".ml <<'EOF'
let env k = match Sys.getenv_opt k with Some v -> v | None -> "unset"
let next_tick () =
  let f = Sys.getenv "TUNER_PARITY_FIXTURE_CLOCK_A" in
  let n = try let ic = open_in f in let v = int_of_string (input_line ic) in close_in ic; v with _ -> 0 in
  let oc = open_out f in Printf.fprintf oc "%d\n" (n + 1); close_out oc; n + 1
let () = Scripted_search.scripted (fun () ->
  let n = next_tick () in
  let h1 = Printf.sprintf "%08x" (0x1a2b3c40 + n) in
  let h2 = Printf.sprintf "%08x" (0x5e6f7a80 + n) in
  let h32 = Printf.sprintf "a1b2c3d4e5f60718293a4b5c%08x" (0xdead0000 + n) in
  let has_crown_arg = Array.exists (( = ) "--ocannl_autotune_log=crown") Sys.argv in
  Printf.printf "alpha ok: backend=%s log=%s prog=%s cfg=%b amb=%s vec=%s crown_arg=%b\n"
    (env "OCANNL_BACKEND") (env "OCANNL_AUTOTUNE_LOG") (env "OCANNL_AUTOTUNE_PROGRESS")
    (Sys.file_exists "ocannl_config") (env "OCANNL_LOG_LEVEL") (env "FIXTURE_VEC_BYTES") has_crown_arg;
  Printf.eprintf "autotune-progress: wall_s=%d.%d event=stage routine=\"r_a\" elapsed_s=0.%d stage=seed_enumeration attempts=0 compile_s=0.%d timing_s=0.%d\n" n (n mod 10) (n mod 10) (n mod 10) (n mod 10);
  Printf.eprintf "autotune: seeded untuned plan derived in 0.%03d s: none\n" (10 + n);
  Printf.eprintf "autotune: seeded_default: plan derived in 0.%03d s\n" (20 + n);
  Printf.eprintf "autotune: seeded split: x: re-derived in 0.%03d s as F_seeded[1 seg]\n" (30 + n);
  if n mod 2 = 1 then (
    Printf.eprintf "autotune: admitted a dispersed window (spread 2.%02dx, foreign load -1.%02d cores): the routine's own variance, not a co-tenant (gh-ocannl-1558)\n" (n mod 90) (n mod 90);
    Printf.eprintf "autotune: a dispersed window (spread 3.%02dx) under a co-tenant (foreign load 12.%02d cores): refused as host contention\n" (n mod 90) (n mod 90);
    Printf.eprintf "autotune: queued timing retry: contention refused the first window (5 samples)\n");
  Printf.eprintf "autotune: candidate_one: 1.0000 ms (digest %s/%s)\n" h1 h2;
  Printf.eprintf "autotune: candidate_two: 2.0000 ms (digest %s/%s)\n" h2 h1;
  Printf.eprintf "autotune: F_saved[2 segs from %s/%s]+seg0:Unroll: 0.9000 ms\n" h1 h2;
  Printf.eprintf "autotune: structural digest %s artifact_pid%d_n%04x_run1 pid=%d\n" h32 (1000 + n) (0xa000 + n) (1000 + n);
  Printf.eprintf "autotune: W_preset[bs=cfg]: compile compiled in 0.%03d s (lower 0.001, transform 0.002, codegen 0.003, device 0.%03d, link 0.001; 1 of 1 kernels compiled, 0 reused)\n" (10 + n) (5 + n);
  Printf.eprintf "autotune: baseline: compile lowered in 0.%03d s (lower 0.001, transform 0.000, codegen 0.000, device none, link 0.000; 0 of 0 kernels compiled, 0 reused)\n" (1 + n);
  if n mod 2 = 1 then
    Printf.eprintf "autotune: untuned-default in-process control: 0.%04d ms\n" (5 + n)
  else
    Printf.eprintf "autotune: untuned-default in-process control: refused (host contention made the sample window unusable)\n";
  Printf.eprintf "autotune: census after W_preset[bs=cfg]: pools 0 live | device 0.%d MiB\n" (n mod 9);
  Printf.eprintf "autotune-progress: wall_s=%d.%d event=search_done routine=\"r_a\" elapsed_s=0.%d outcome=searched timed=2 contended=0 timings_retried=0 dispersed=%d attempts=2 compile_s=0.%d timing_s=0.%d best_ms=1.0000 best=\"candidate_one\"\n" n (n mod 10) (n mod 10) (n mod 3) (n mod 10) (n mod 10);
  Printf.eprintf "autotune-crown: routine=\"r_a\" outcome=searched crowned=\"candidate_one\" best_ms=1.0000\n")
EOF
cat >"$ops/tuner_beta".ml <<'EOF'
let next_tick () =
  let f = Sys.getenv "TUNER_PARITY_FIXTURE_CLOCK_B" in
  let n = try let ic = open_in f in let v = int_of_string (input_line ic) in close_in ic; v with _ -> 0 in
  let oc = open_out f in Printf.fprintf oc "%d\n" (n + 1); close_out oc; n + 1
let () = Scripted_search.search (fun () ->
  let n = next_tick () in
  let args = Array.to_list (Array.sub Sys.argv 1 (Array.length Sys.argv - 1)) in
  Printf.printf "beta ok: claims hold args=%s\n" (String.concat "," args);
  Printf.eprintf "autotune-progress: wall_s=0.%d event=stage routine=\"r_b\" elapsed_s=0.%d stage=base_compile attempts=0 compile_s=0.0 timing_s=0.0\n" (n mod 10) (n mod 10);
  Printf.eprintf "autotune-progress: wall_s=0.%d event=stage routine=\"r_b\" elapsed_s=0.%d stage=winner_compile attempts=1 compile_s=0.0 timing_s=0.0\n" (n mod 10) (n mod 10);
  Printf.eprintf "autotune-crown: routine=\"r_b\" outcome=searched crowned=\"F_sketch[mma-cpu 16x0x16]\" best_ms=3.2500\n")
EOF
cat >"$ops/helper_only".ml <<'EOF'
(* Nested comment with false positives: (* Scripted_search.scripted *) "Scripted_search.search" '"'
   {%example|*) Scripted_search.search |}
   {%%example.item tag|*) Scripted_search.scripted |tag} *)
module Other = struct
  module Scripted_search = struct
    let search () = ()
    let scripted () = ()
  end
  module Autotune = struct
    module Seam = struct
      let with_value _ _ f = f ()
    end
  end
end
let _ = '"'
let _ = "Scripted_search.scripted"
let _ = {|Scripted_search.search|}
let _ = Scripted_search.scripted_helper ()
let _ = Other. Scripted_search.search ()
let _ = Other.(* comment *)Scripted_search.scripted ()
let _ = Other. Autotune.Seam.with_value Autotune.on_batch_wall () (fun () -> ())
let _ = Autotune.Seam.get Autotune.on_batch_wall
let () =
  Scripted_search.with_observed_identity (fun () ->
    let oc = open_out (Sys.getenv "TUNER_PARITY_HELPER_RAN") in
    output_string oc "ran\n"; close_out oc;
    prerr_endline "helper_only should never run")
EOF
cat >"$ops/other_plain".ml <<'EOF'
let () =
  let oc = open_out (Sys.getenv "TUNER_PARITY_PLAIN_RAN") in
  output_string oc "ran\n"; close_out oc;
  prerr_endline "autotune: plain should never run"
EOF
for nm in "$noise_disp" "$noise_seeded"; do
  cat >"$ops/$nm".ml <<'EOF'
let () =
  Scripted_search.scripted (fun () ->
    let oc = open_out (Sys.getenv "TUNER_PARITY_NOISE_RAN") in
    output_string oc "ran\n"; close_out oc;
    prerr_endline "autotune: noise should never run")
EOF
done
cat >"$ops/$noise_fiss".ml <<'EOF'
(* References Scripted_search.search only in a comment; links scripted_search for identity only. *)
let () =
  Scripted_search.with_observed_identity (fun () ->
    let oc = open_out (Sys.getenv "TUNER_PARITY_NOISE_RAN") in
    output_string oc "ran\n"; close_out oc;
    prerr_endline "autotune: noise should never run")
EOF

commit() { # TAG MESSAGE
  git -C "$R" add -A && git -C "$R" commit -q -m "$2" && git -C "$R" tag "$1"
}
variant() { # TAG FILE EXTENSION PERL-EXPR MESSAGE
  git -C "$R" checkout -q base &&
    perl -0777 -pe "$4" "$2$3" >"$TMP/v" && mv "$TMP/v" "$2$3" &&
    commit "$1" "$5"
}
fixture_ok=1
{ git -C "$R" init -q && commit base 'base'; } || fixture_ok=0
variant same "$R/README" '' 's/planted/planted, edited/' 'unrelated edit' || fixture_ok=0
variant reordered "$ops/tuner_alpha" .ml \
  's|(Printf\.eprintf "autotune: candidate_one:[^\n]+\n)(  Printf\.eprintf "autotune: candidate_two:[^\n]+\n)|$2$1|' \
  'swap candidate attempt order in trace only' || fixture_ok=0
variant dropped_stage "$ops/tuner_beta" .ml \
  's/  Printf\.eprintf "autotune-progress:[^\n]+stage=winner_compile[^\n]+\n//' \
  'drop one stage line in trace only' || fixture_ok=0
variant plan_changed "$ops/tuner_alpha" .ml \
  's/seeded untuned plan derived in 0\.%03d s: none/seeded untuned plan derived in 0.%03d s: F_seeded[1 seg]/' \
  'change derived seeded plan while wall time normalizes' || fixture_ok=0
variant unbatched_ctrl "$ops/tuner_alpha" .ml \
  's/if n mod 2 = 1 then\n    Printf\.eprintf "autotune: untuned-default in-process control:[^\n]+\n  else\n    Printf\.eprintf "autotune: untuned-default in-process control:[^\n]+/Printf.eprintf "autotune: untuned-default in-process control: refused (queued calibration measured no batch within the target)\\n";/' \
  'untuned-default control hits non-contention refusal' || fixture_ok=0
variant parent_swapped "$ops/tuner_alpha" .ml \
  's/F_saved\[2 segs from %s\/%s\]\+seg0:Unroll: 0\.9000 ms\\n" h1 h2;/F_saved[2 segs from %s\/%s]+seg0:Unroll: 0.9000 ms\\n" h2 h1;/' \
  'swap F_saved parent digest tag in trace only' || fixture_ok=0
variant retried_changed "$ops/tuner_alpha" .ml \
  's/timings_retried=0/timings_retried=1/' \
  'change deterministic timings_retried count on cc' || fixture_ok=0
variant stdout_diff "$ops/tuner_alpha" .ml \
  's/alpha ok:/alpha ok wall_s=1.0:/' \
  'change stdout with a wall_s-looking token' || fixture_ok=0
variant status_diff "$ops/tuner_beta" .ml \
  's/best_ms=3\.2500\\n"\)$/best_ms=3.2500\\n"; exit 1)/' \
  'exit 1 with identical output' || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name tuner_gamma)
 (modules tuner_gamma)
 (libraries scripted_search))
EOF
  cat >"$ops/tuner_gamma".ml <<'EOF'
let () = Scripted_search.scripted (fun () ->
  print_endline "gamma ok";
  prerr_endline "autotune-crown: routine=\"r_g\" outcome=searched crowned=\"baseline\" best_ms=5.0000")
EOF
  commit added_test 'add a third scripted test'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/dune" <<EOF
(copy_files (files ../config/ocannl_config))
(test
 (name other_plain)
 (modules other_plain))
EOF
  commit empty_tests 'revision with no scripted tuner test'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/tuner_alpha".ml <<'EOF'
let () = Scripted_search.scripted (fun () ->
  print_endline "alpha silent";
  prerr_endline "plain non-tuner stderr")
EOF
  commit silent_both 'silence tuner streams in alpha'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/tuner_alpha".ml <<'EOF'
let () = Scripted_search.scripted (fun () ->
  print_endline "alpha structural only";
  prerr_endline "autotune: seeded_default: 1 reduction(s) split: synthetic_cuda")
EOF
  commit structural_only 'alpha emits only structural seeded_default diagnostic'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/tuner_alpha".ml <<'EOF'
let () = Scripted_search.scripted (fun () ->
  print_endline "alpha menu only";
  prerr_endline "autotune: menu: the per-unit cap (32) trimmed 4 candidates")
EOF
  commit menu_only 'alpha emits only autotune: menu: structural diagnostic'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/tuner_alpha".ml <<'EOF'
let () = Scripted_search.scripted (fun () ->
  print_endline "alpha model_default only";
  prerr_endline "autotune: model_default: placement search picked default")
EOF
  commit model_default_only 'alpha emits only autotune: model_default: structural diagnostic'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(rule
 (alias block_str_note)
 (action
  (echo
   "\| (unmatched open paren inside a Dune block string
   "\| second line
  )))
EOF
  commit block_str 'dune file with Dune block string holding unmatched paren'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/tuner_alpha".ml <<'EOF'
let () = Scripted_search.scripted (fun () ->
  let oc = open_out (Sys.getenv "TUNER_PARITY_SLEEPER_PID") in
  Printf.fprintf oc "%d\n" (Unix.getpid ());
  close_out oc;
  (* Spawn a sleeping grandchild in the same process group (models Fresh_process.run in
     autotune_pin_dir) and record its PID so the harness checks descendant cleanup too. *)
  let gpid =
    match Unix.fork () with
    | 0 ->
        let goc = open_out (Sys.getenv "TUNER_PARITY_GRANDCHILD_PID") in
        Printf.fprintf goc "%d\n" (Unix.getpid ());
        close_out goc;
        Unix.sleep 30;
        exit 0
    | p -> p
  in
  ignore (Unix.waitpid [] gpid);
  prerr_endline "autotune-crown: routine=\"r_a\" outcome=searched crowned=\"baseline\" best_ms=1.0000")
EOF
  cat >"$ops/tuner_beta".ml <<'EOF'
let () = Scripted_search.search (fun () ->
  (match Sys.getenv_opt "TUNER_PARITY_SLEEPER_B_PID" with
  | Some p when p <> "" ->
      let oc = open_out p in
      Printf.fprintf oc "%d\n" (Unix.getpid ());
      close_out oc;
      Unix.sleep 30
  | _ -> ());
  prerr_endline "autotune-crown: routine=\"r_b\" outcome=searched crowned=\"baseline\" best_ms=2.0000")
EOF
  perl -0777 -pe 's/\(libraries scripted_search\)/(libraries unix scripted_search)/g' "$ops/dune" >"$TMP/v" &&
    mv "$TMP/v" "$ops/dune" &&
  commit sleeper 'alpha spawns a sleeping grandchild and beta sleeps when requested'; } || fixture_ok=0
variant broken "$ops/tuner_alpha" .ml 's/^let env k =/let = broken\nlet env k =/' \
  'alpha fails to compile' || fixture_ok=0
variant noconfig "$ops/dune" '' 's/\(copy_files[^\n]+\n//' 'drop ocannl_config copy' || fixture_ok=0
variant liar_backend "$cfg/ocannl_read_config" .ml \
  's/print_endline \(env "OCANNL_BACKEND"\)/print_endline "cuda"/' 'reader lies about backend' || fixture_ok=0
variant liar_log "$cfg/ocannl_read_config" .ml \
  's/print_endline \(env "OCANNL_AUTOTUNE_LOG"\)/print_endline "false"/' 'reader lies about autotune_log' || fixture_ok=0
variant baddune "$ops/dune" '' 's/$/\n(unclosed/' 'unbalanced dune file' || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/helper_only".ml <<'EOF'
let () = Scripted_search.search (fun () ->
  print_endline "helper now scripted";
  prerr_endline "autotune-crown: routine=\"r_h\" outcome=searched crowned=\"baseline\" best_ms=1.0000")
EOF
  commit helper_to_scripted 'helper_only starts calling Scripted_search.search'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name phantom_scripted)
 (modules phantom_scripted)
 (libraries scripted_search))
EOF
  commit missing_ml 'stanza linking scripted_search with missing ml source'; } || fixture_ok=0
variant unterm_comment "$ops/helper_only" .ml 's/$/\n(* unterminated comment/' \
  'unterminated comment in helper_only source' || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/helper_only".ml <<'EOF'
let _ = {%example|Scripted_search.scripted|}
let _ = {%%example.item tag|Scripted_search.search|tag}
let () = Scripted_search.with_observed_identity (fun () -> ())
EOF
  commit quoted_ext_code 'helper_only with quoted extensions in code'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name tuner_clock)
 (modules tuner_clock)
 (libraries scripted_search autotune))
EOF
  cat >"$ops/tuner_clock".ml <<'EOF'
let () =
  Scripted_search.with_observed_identity (fun () ->
    Autotune.Seam.with_value Autotune.on_batch_wall (fun () -> ()) (fun () ->
      print_endline "clock ok";
      prerr_endline "autotune-crown: routine=\"r_c\" outcome=searched crowned=\"baseline\" best_ms=12.0000"))
EOF
  commit clock_driver 'add scripted-clock test installing Autotune.on_batch_wall'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name tuner_unlinked_clock)
 (modules tuner_unlinked_clock)
 (libraries autotune))
EOF
  cat >"$ops/tuner_unlinked_clock".ml <<'EOF'
let () =
  Autotune.Seam.with_value Autotune.on_batch_wall (fun () -> ()) (fun () ->
    print_endline "unlinked clock ok";
    prerr_endline "autotune-crown: routine=\"r_uc\" outcome=searched crowned=\"baseline\" best_ms=9.0000")
EOF
  commit unlinked_clock 'add on_batch_wall test without linking scripted_search'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name tuner_silenced_both)
 (modules tuner_silenced_both)
 (libraries scripted_search autotune))
EOF
  cat >"$ops/tuner_silenced_both".ml <<'EOF'
let run_silenced () =
  Scripted_search.search ~log:false ~progress:false (fun () -> ());
  Scripted_search.scripted ~measure:(fun () -> ()) (fun () ->
    Autotune.tune ~log:false ~progress:false (fun () -> ()));
  Scripted_search.scripted ~measure:(fun () -> ()) @@ fun () ->
  let _ = 1 in
  Autotune.tune_deferred ~keep_fraction:1e-3 ~log:false ~progress:false (fun () -> ())
let () =
  run_silenced ();
  let oc = open_out (Sys.getenv "TUNER_PARITY_SILENCED_RAN") in
  output_string oc "ran\n"; close_out oc;
  print_endline "silenced should never run"
EOF
  commit silenced_test 'add scripted test silencing both tuner streams on every search'; } || fixture_ok=0
{ git -C "$R" checkout -q silenced_test &&
  cat >"$ops/tuner_silenced_both".ml <<'EOF'
let () =
  Scripted_search.search (fun () ->
    print_endline "now live";
    prerr_endline "autotune-crown: routine=\"r_sl\" outcome=searched crowned=\"baseline\" best_ms=4.0000")
EOF
  commit silenced_to_live 'unsilence tuner_silenced_both so it becomes compared'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name tuner_mixed)
 (modules tuner_mixed)
 (libraries scripted_search autotune))
(test
 (name tuner_nested_silenced)
 (modules tuner_nested_silenced)
 (libraries scripted_search))
(test
 (name tuner_one_stream)
 (modules tuner_one_stream)
 (libraries scripted_search))
(test
 (name tuner_positional_ho)
 (modules tuner_positional_ho)
 (libraries scripted_search))
(test
 (name tuner_enclosing_let)
 (modules tuner_enclosing_let)
 (libraries scripted_search autotune))
(test
 (name tuner_infix_dollar)
 (modules tuner_infix_dollar)
 (libraries scripted_search))
(test
 (name tuner_enclosing_and)
 (modules tuner_enclosing_and)
 (libraries scripted_search autotune))
(test
 (name tuner_enclosing_match)
 (modules tuner_enclosing_match)
 (libraries scripted_search autotune))
EOF
  cat >"$ops/tuner_mixed".ml <<'EOF'
let () =
  Scripted_search.search ~log:false ~progress:false (fun () -> ());
  Scripted_search.search (fun () ->
    print_endline "mixed ok";
    prerr_endline "autotune-crown: routine=\"r_m\" outcome=searched crowned=\"baseline\" best_ms=6.0000")
EOF
  cat >"$ops/tuner_nested_silenced".ml <<'EOF'
let helper ~log:_ ~progress:_ = ()
let () =
  Scripted_search.search ~measure:(fun () -> helper ~log:false ~progress:false) (fun () ->
    print_endline "nested ok";
    prerr_endline "autotune-crown: routine=\"r_ns\" outcome=searched crowned=\"baseline\" best_ms=7.0000")
EOF
  cat >"$ops/tuner_one_stream".ml <<'EOF'
let () =
  Scripted_search.search ~log:false (fun () ->
    print_endline "one stream ok";
    prerr_endline "autotune-progress: wall_s=0.1 event=search_done routine=\"r_os\" elapsed_s=0.1 outcome=searched")
EOF
  cat >"$ops/tuner_positional_ho".ml <<'EOF'
let run (f : ?log:bool -> ?progress:bool -> ?measure:(unit -> unit) -> (unit -> unit) -> unit)
    ~log:_ ~progress:_ =
  f (fun () ->
    print_endline "positional ho ok";
    prerr_endline "autotune-crown: routine=\"r_ho\" outcome=searched crowned=\"baseline\" best_ms=5.0000")
let () = run Scripted_search.search ~log:false ~progress:false
EOF
  cat >"$ops/tuner_enclosing_let".ml <<'EOF'
let live_helper () =
  print_endline "enclosing let ok";
  prerr_endline "autotune-crown: routine=\"r_el\" outcome=searched crowned=\"baseline\" best_ms=5.5000"
let () =
  let _ = Scripted_search.scripted ~measure:(fun () -> ()) @@ fun () -> live_helper () in
  Autotune.tune ~log:false ~progress:false (fun () -> ())
EOF
  cat >"$ops/tuner_infix_dollar".ml <<'EOF'
let ( $ ) x f = f x
let report ~log:_ ~progress:_ _ = ()
let () =
  Scripted_search.search (fun () ->
    print_endline "infix dollar ok";
    prerr_endline "autotune-crown: routine=\"r_dlr\" outcome=searched crowned=\"baseline\" best_ms=6.5000")
  $ report ~log:false ~progress:false
EOF
  cat >"$ops/tuner_enclosing_and".ml <<'EOF'
let live_helper () =
  print_endline "enclosing and ok";
  prerr_endline "autotune-crown: routine=\"r_ea\" outcome=searched crowned=\"baseline\" best_ms=5.6000"
let () =
  let _ = Scripted_search.scripted ~measure:(fun () -> ()) @@ fun () -> live_helper ()
  and _ = Autotune.tune ~log:false ~progress:false (fun () -> ())
  in ()
EOF
  cat >"$ops/tuner_enclosing_match".ml <<'EOF'
let live_helper () =
  print_endline "enclosing match ok";
  prerr_endline "autotune-crown: routine=\"r_em\" outcome=searched crowned=\"baseline\" best_ms=5.7000"
let run flag =
  match flag with
  | true -> Scripted_search.scripted ~measure:(fun () -> ()) @@ fun () -> live_helper ()
  | false -> Autotune.tune ~log:false ~progress:false (fun () -> ())
let () = run true
EOF
  commit mixed_silenced 'add partially silenced, nested, one-stream, positional HO, infix-$, and enclosing-let/and/match tests'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$ops/helper_only".ml <<'EOF'
let () =
  Scripted_search.search ~log:false ~progress:false (fun () -> ())
EOF
  commit helper_to_silenced 'helper_only becomes a derived-silenced scripted test'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$cfg/copied_plain".ml <<'EOF'
let () = print_endline "copied plain ok"
EOF
  cat >"$ops/selected_clock.real".ml <<'EOF'
let () =
  Autotune.Seam.with_value Autotune.on_batch_wall (fun () -> ()) (fun () ->
    print_endline "selected clock ok";
    prerr_endline "autotune-crown: routine=\"r_sc\" outcome=searched crowned=\"baseline\" best_ms=8.0000")
EOF
  cat >"$ops/selected_clock.missing".ml <<'EOF'
let () = print_endline "missing arm"
EOF
  cat >>"$ops/dune" <<'EOF'
(copy_files (files ../config/copied_plain.ml))
(test
 (name copied_plain)
 (modules copied_plain))
(test
 (name selected_clock)
 (modules selected_clock)
 (libraries
  (select selected_clock.ml from
   (autotune -> selected_clock.real.ml)
   (-> selected_clock.missing.ml))))
EOF
  commit dune_gen_ml 'add copy_files and select-backed test stanzas'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$ops/dune" <<'EOF'
(test
 (name phantom_unlinked)
 (modules phantom_unlinked))
EOF
  commit missing_unlinked_ml 'unlinked stanza with missing ml source'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  git -C "$R" checkout -q --orphan orphan_branch &&
  printf 'orphan history\n' >"$R/README" &&
  commit orphan 'orphan history with identical tests' &&
  git -C "$R" checkout -q base &&
  git -C "$R" branch -q -D orphan_branch; } || fixture_ok=0
git -C "$R" checkout -q base || fixture_ok=0

for t in same reordered dropped_stage plan_changed unbatched_ctrl parent_swapped retried_changed stdout_diff status_diff added_test empty_tests silent_both structural_only menu_only model_default_only block_str sleeper broken noconfig liar_backend liar_log baddune helper_to_scripted missing_ml unterm_comment quoted_ext_code clock_driver unlinked_clock silenced_test silenced_to_live mixed_silenced helper_to_silenced dune_gen_ml missing_unlinked_ml orphan; do
  [ "$(git -C "$R" rev-parse "$t^{tree}" 2>/dev/null)" != "$(git -C "$R" rev-parse "base^{tree}" 2>/dev/null)" ] ||
    fixture_ok=0
done

snapshot() {
  git -C "$R" rev-parse HEAD
  git -C "$R" status --porcelain --untracked-files=all
  git -C "$R" worktree list --porcelain
}
snapshot >"$TMP/before" 2>&1 || fixture_ok=0
export TUNER_PARITY_FIXTURE_CLOCK_A=$TMP/clock_a
export TUNER_PARITY_FIXTURE_CLOCK_B=$TMP/clock_b
export TUNER_PARITY_PLAIN_RAN=$TMP/plain_ran
export TUNER_PARITY_NOISE_RAN=$TMP/noise_ran
export TUNER_PARITY_HELPER_RAN=$TMP/helper_ran
export TUNER_PARITY_SILENCED_RAN=$TMP/silenced_ran
export TUNER_PARITY_SLEEPER_PID=$TMP/sleeper_pid
export TUNER_PARITY_GRANDCHILD_PID=$TMP/grandchild_pid

out="$TMP/out" err="$TMP/err"
run_with() { # SUBJECT ARG...
  local s=$1
  shift
  rc=0
  TMPDIR="$TMP/subject-tmp" harness_dune_colour "$s" -C "$R" "$@" >"$out" 2>"$err" || rc=$?
}
run() { run_with "$subject" "$@"; }
run_hooked() { # SUBJECT
  rc=0
  (cd "$R" && GIT_DIR=$R/.git GIT_WORK_TREE=$R TMPDIR="$TMP/subject-tmp" \
    "$1" -C "$R" base reordered) >"$out" 2>"$err" || rc=$?
}
expect_rc() { # LABEL WANT [STDERR-REASON]
  if [ "$rc" = "$2" ] &&
    { [ "$2" != 2 ] || { [ -n "${3:-}" ] && grep -qF -- "$3" "$err"; }; }; then
    report 0 "$1 exits $2${3:+: $3}"
  else
    report 1 "$1 exits $2${3:+: $3}" "exited $rc; stdout: $(head -n 12 "$out" | tr '\n' '|') stderr: $(tail -n 12 "$err" | tr '\n' '|')"
  fi
}
has() { # LABEL FILE FIXED-LINE
  if grep -qxF -- "$3" "$2"; then report 0 "$1"
  else report 1 "$1" "no line '$3' in: $(head -n 20 "$2" | tr '\n' '|')"
  fi
}
has_sub() { # LABEL FILE FIXED-SUBSTR
  if grep -qF -- "$3" "$2"; then report 0 "$1"
  else report 1 "$1" "no substring '$3' in: $(head -n 20 "$2" | tr '\n' '|')"
  fi
}
lacks() { # LABEL FILE FIXED-TEXT
  if grep -qF -- "$3" "$2"; then report 1 "$1" "a line carries '$3' in: $(head -n 20 "$2" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
no_diff() { # LABEL
  if [ -s "$out" ]; then report 1 "$1" "$(head -n 8 "$out" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
untouched() {
  snapshot >"$TMP/after" 2>&1
  if cmp -s "$TMP/before" "$TMP/after"; then report 0 "the planted repository is left as it was"
  else report 1 "the planted repository is left as it was" "$(diff "$TMP/before" "$TMP/after" | tr '\n' '|')"
  fi
  if [ -z "$(ls -A "$TMP/subject-tmp")" ]; then report 0 "the subject's scratch directory is removed"
  else report 1 "the subject's scratch directory is removed" "left: $(ls -A "$TMP/subject-tmp" | tr '\n' ' ')"
  fi
}
fixture() {
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted repository could not be built"; return 1; }
}
short() { git -C "$R" rev-parse --short=12 "$1"; }
mutated() { # NAME FROM TO
  mkdir -p "$TMP/$1" && cp "$script_dir/credential-env.sh" "$script_dir/opam-env.sh" "$TMP/$1/" &&
    harness_line_mutant "$subject" "$TMP/$1/tuner-trace-parity.sh" "$2" "$3" &&
    chmod +x "$TMP/$1/tuner-trace-parity.sh" && printf '%s' "$TMP/$1/tuner-trace-parity.sh"
}

leg1() {
  fixture || return
  rm -f "$TUNER_PARITY_PLAIN_RAN" "$TUNER_PARITY_NOISE_RAN" "$TUNER_PARITY_HELPER_RAN"
  run --list base base
  expect_rc "--list base base" 0
  has "--list prints tuner_alpha" "$out" 'tuner_alpha'
  has "--list prints tuner_beta" "$out" 'tuner_beta'
  lacks "--list excludes plain test" "$out" 'other_plain'
  lacks "--list excludes helper-only test" "$out" 'helper_only'
  lacks "--list excludes expected-noise dispersion test" "$out" "$noise_disp"
  lacks "--list excludes expected-noise GPU-gated seeded test" "$out" "$noise_seeded"
  has_sub "--list reports expected-noise dispersion test on stderr" "$err" "tuner-trace-parity: EXPECTED_NOISE  $noise_disp --"
  has_sub "--list reports expected-noise seeded test on stderr" "$err" "tuner-trace-parity: EXPECTED_NOISE  $noise_seeded --"
  has_sub "--list reports expected-noise fission test on stderr" "$err" "tuner-trace-parity: EXPECTED_NOISE  $noise_fiss --"
  has "--list reports helper-only test in one line on stderr" "$err" \
    'tuner-trace-parity: HELPER_ONLY (1 skipped, no Scripted_search.scripted/search or Autotune.on_batch_wall): helper_only'

  run --out "$TMP/kept1" base base
  expect_rc "base against itself (first run)" 0
  no_diff "no diff on first base-vs-base run"
  has_sub "tuner_alpha is SAME" "$err" 'tuner-trace-parity: SAME     tuner_alpha (exit 0,'
  has_sub "tuner_beta is SAME" "$err" 'tuner-trace-parity: SAME     tuner_beta (exit 0,'
  has "verdict reports 2 tests, 3 expected-noise, 1 helper-only" "$err" \
    "tuner-trace-parity: no difference between $(short base) and $(short base) over 2 test(s) (backend cc; 3 expected-noise skipped; 1 helper-only skipped)"
  lacks "no perl exec warning on stderr" "$err" 'Statement unlikely to be reached'
  has "preserves Dune setenv and omits conflicting --ocannl_autotune_log=crown" "$TMP/kept1/head/tuner_alpha.stdout" \
    'alpha ok: backend=cc log=true prog=true cfg=true amb=unset vec=16 crown_arg=false'
  has "preserves Dune rule CLI flag and omits conflicting --ocannl_backend=cc" "$TMP/kept1/head/tuner_beta.stdout" \
    'beta ok: claims hold args=--fixture-min-work=32768'
  has "normalizes seeded untuned plan derivation wall time and keeps derived plan" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: seeded untuned plan derived in <S> s: none'
  has "normalizes seeded_default plan derivation wall time" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: seeded_default: plan derived in <S> s'
  has "normalizes seeded split re-derivation wall time and keeps plan" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: seeded split: x: re-derived in <S> s as F_seeded[1 seg]'
  has "narrow normalizer preserves candidate labels and scripted best_ms" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: candidate_one: 1.0000 ms (digest <HASH#1>)'
  has "narrow normalizer preserves parent digest identity across lines" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: F_saved[2 segs from <HASH#1>]+seg0:Unroll: 0.9000 ms'
  has "narrow normalizer preserves device none vs numeric device_s" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: baseline: compile lowered in <S> s (lower <S>, transform <S>, codegen <S>, device none, link <S>; 0 of 0 kernels compiled, 0 reused)'
  has "narrow normalizer normalizes pids and hashes" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: structural digest <LONGHASH#1> artifact_pid<PID>_n<NONCE>_run1 pid=<PID>'
  has "narrow normalizer normalizes census device MiB" "$TMP/kept1/head/tuner_alpha.stderr" \
    'autotune: census after W_preset[bs=cfg]: pools 0 live | device <MIB> MiB'
  lacks "host-contention dispersed line dropped" "$TMP/kept1/head/tuner_alpha.stderr" 'admitted a dispersed window'
  lacks "host-contention cotenant line dropped" "$TMP/kept1/head/tuner_alpha.stderr" 'refused as host contention'
  lacks "host-contention retry line dropped" "$TMP/kept1/head/tuner_alpha.stderr" 'queued timing retry'

  run -j 2 base base
  expect_rc "base against itself (second run, -j 2)" 0
  no_diff "no diff on second base-vs-base run"
  run base same
  expect_rc "base against unrelated edit" 0
  no_diff "no diff on base vs same"
  if [ ! -e "$TUNER_PARITY_PLAIN_RAN" ]; then report 0 "non-scripted test other_plain was never run"
  else report 1 "non-scripted test other_plain was never run" "sentinel file created"; fi
  if [ ! -e "$TUNER_PARITY_NOISE_RAN" ]; then report 0 "expected-noise tests were never run"
  else report 1 "expected-noise tests were never run" "sentinel file created"; fi
  if [ ! -e "$TUNER_PARITY_HELPER_RAN" ]; then report 0 "helper-only test helper_only was never run"
  else report 1 "helper-only test helper_only was never run" "sentinel file created"; fi
  untouched

  # Negative control: a mutant that stops dropping contention lines must fail on base vs base.
  local m
  m=$(mutated keepcontend \
    '  next if $s =~ /^autotune: (?:admitted a dispersed window \(spread |a dispersed window \(spread |queued timing retry: contention refused the first window )/;' \
    '  # mutant: keep contention lines') ||
    { harness_abandon "cannot write keepcontend mutant"; return; }
  run_with "$m" base base
  expect_rc "mutant keeping host-contention lines" 1
  has_sub "mutant flags tuner_alpha" "$err" 'tuner-trace-parity: DIFFERS  tuner_alpha'
  untouched

  # Unset-locale startup guard (gh-ocannl-2484) and TMPDIR with spaces.
  mkdir -p "$TMP/dir with space"
  rc=0
  env -u LANG -u LC_ALL TMPDIR="$TMP/dir with space" "$subject" -C "$R" base same >"$out" 2>"$err" || rc=$?
  expect_rc "comparison under unset LANG/LC_ALL and TMPDIR with spaces" 0
  if [ -z "$(ls -A "$TMP/dir with space")" ]; then report 0 "scratch directory under spaced TMPDIR is removed"
  else report 1 "scratch directory under spaced TMPDIR is removed" "left: $(ls -A "$TMP/dir with space")"; fi
  untouched

  # Dune block strings (`"\|`) holding an unmatched paren parse cleanly.
  run base block_str
  expect_rc "Dune block string with unmatched paren parses cleanly" 0
  untouched
}
harness_leg_run '1: base vs self twice (-j 2, same, --list, Dune actions, block strings, spaced TMPDIR, unset locale) exits 0' leg1

leg2() {
  fixture || return
  run base reordered
  expect_rc "planted candidate reorder (trace-only)" 1
  has_sub "names tuner_alpha as DIFFERS (stderr)" "$err" 'tuner-trace-parity: DIFFERS  tuner_alpha (exit 0 at base, 0 at head; stderr)'
  has_sub "tuner_beta stays SAME" "$err" 'tuner-trace-parity: SAME     tuner_beta (exit 0,'
  has "diff removes candidate_one before candidate_two" "$out" '-autotune: candidate_one: 1.0000 ms (digest <HASH#1>)'
  has "diff adds candidate_one after candidate_two" "$out" '+autotune: candidate_one: 1.0000 ms (digest <HASH#2>)'
  has "diff header carries no mtime" "$out" '--- base/tuner_alpha.stderr'
  has "verdict counts 1 of 2 differing" "$err" \
    "tuner-trace-parity: 1 of 2 test(s) differ between $(short base) and $(short reordered) (backend cc; 1 DIFFERS, 0 ADDED, 0 REMOVED; 3 expected-noise skipped; 1 helper-only skipped)"
  untouched

  run base dropped_stage
  expect_rc "planted dropped stage line (trace-only)" 1
  has_sub "names tuner_beta as DIFFERS (stderr)" "$err" 'tuner-trace-parity: DIFFERS  tuner_beta (exit 0 at base, 0 at head; stderr)'
  has_sub "tuner_alpha stays SAME" "$err" 'tuner-trace-parity: SAME     tuner_alpha (exit 0,'
  has_sub "diff shows dropped winner_compile stage" "$out" '-autotune-progress: wall_s=<S> event=stage routine="r_b" elapsed_s=<S> stage=winner_compile'
  untouched

  run base plan_changed
  expect_rc "changed derived seeded plan is preserved across wall-time normalization" 1
  has "diff shows new derived plan" "$out" '+autotune: seeded untuned plan derived in <S> s: F_seeded[1 seg]'
  untouched

  run base unbatched_ctrl
  expect_rc "non-contention control refusal remains visible" 1
  has "diff shows unbatched refusal" "$out" '+autotune: untuned-default in-process control: refused (queued calibration measured no batch within the target)'
  untouched

  run base parent_swapped
  expect_rc "swapped F_saved parent digest identity is caught (trace-only)" 1
  has "diff shows F_saved parent moved from <HASH#1> to <HASH#2>" "$out" '+autotune: F_saved[2 segs from <HASH#2>]+seg0:Unroll: 0.9000 ms'
  untouched

  run base retried_changed
  expect_rc "changed deterministic timings_retried count on cc is caught (trace-only)" 1
  has_sub "diff shows timings_retried=1" "$out" 'timings_retried=1'
  untouched

  # Hook environment isolation (GIT_DIR/GIT_WORK_TREE).
  run_hooked "$subject"
  expect_rc "trace-only diff under hook GIT_DIR and GIT_WORK_TREE" 1
  has_sub "still names tuner_alpha" "$err" 'tuner-trace-parity: DIFFERS  tuner_alpha'
  untouched

  local m caller_at
  m=$(mutated hooked 'unset $git_local_vars' ':') ||
    { harness_abandon "cannot write hooked mutant"; return; }
  run_hooked "$m"
  caller_at=$(git -C "$R" rev-parse HEAD)
  if [ "$rc" = 0 ] || [ "$caller_at" != "$(git -C "$R" rev-parse base)" ]; then
    report 0 "mutant keeping git local vars either misses the diff or moves caller HEAD"
  else
    report 1 "mutant keeping git local vars either misses the diff or moves caller HEAD" "rc=$rc caller_at=$caller_at"
  fi
  git -C "$R" checkout -q base
  untouched
}
harness_leg_run '2: planted trace-only changes (reorder, dropped stage, plan change, non-contention refusal) exit 1, also under hook GIT_DIR' leg2

leg3() {
  fixture || return
  run base stdout_diff
  expect_rc "stdout change (even wall_s-shaped text) is compared raw" 1
  has_sub "flags tuner_alpha stdout" "$err" 'tuner-trace-parity: DIFFERS  tuner_alpha (exit 0 at base, 0 at head; stdout)'
  has_sub "diff shows raw stdout token" "$out" '+alpha ok wall_s=1.0:'
  untouched

  run base status_diff
  expect_rc "exit status change with same output" 1
  has_sub "flags tuner_beta status" "$err" 'tuner-trace-parity: DIFFERS  tuner_beta (exit 0 at base, 1 at head; status)'
  untouched

  run base added_test
  expect_rc "added scripted test on head" 1
  has "reports tuner_gamma as ADDED" "$err" 'tuner-trace-parity: ADDED    tuner_gamma (exit 0 at head only)'
  has "verdict counts 1 ADDED" "$err" \
    "tuner-trace-parity: 1 of 3 test(s) differ between $(short base) and $(short added_test) (backend cc; 0 DIFFERS, 1 ADDED, 0 REMOVED; 3 expected-noise skipped; 1 helper-only skipped)"
  untouched

  run --allow-non-ancestor added_test base
  expect_rc "removed scripted test on head" 1
  has "reports tuner_gamma as REMOVED" "$err" 'tuner-trace-parity: REMOVED  tuner_gamma (exit 0 at base only)'
  untouched

  # Adding the first scripted tests or removing the last ones reports ADDED/REMOVED, not exit 2.
  run --allow-non-ancestor empty_tests base
  expect_rc "adding first scripted tests (empty base vs non-empty head)" 1
  has "reports tuner_alpha ADDED from empty base" "$err" 'tuner-trace-parity: ADDED    tuner_alpha (exit 0 at head only)'
  has "reports tuner_beta ADDED from empty base" "$err" 'tuner-trace-parity: ADDED    tuner_beta (exit 0 at head only)'
  untouched

  run base empty_tests
  expect_rc "removing last scripted tests (non-empty base vs empty head)" 1
  has "reports tuner_alpha REMOVED to empty head" "$err" 'tuner-trace-parity: REMOVED  tuner_alpha (exit 0 at base only)'
  untouched

  run empty_tests empty_tests
  expect_rc "empty union on both sides refuses" 2 'no scripted tuner test found'
  untouched
}
harness_leg_run '3: raw stdout diff, exit status diff, and ADDED/REMOVED tests (including empty side) exit 1' leg3

leg4() {
  fixture || return
  run silent_both silent_both
  expect_rc "empty tuner trace on both sides refuses" 2 'tuner-trace-parity: empty tuner trace'
  has_sub "names tuner_alpha in empty-trace refusal" "$err" 'tuner_alpha'
  untouched

  run structural_only structural_only
  expect_rc "structural seeded_default line alone does not satisfy search-trace guard" 2 'tuner-trace-parity: empty tuner trace'
  has_sub "names tuner_alpha for structural-only refusal" "$err" 'tuner_alpha'
  untouched

  run menu_only menu_only
  expect_rc "structural autotune: menu: line alone does not satisfy search-trace guard" 2 'tuner-trace-parity: empty tuner trace'
  has_sub "names tuner_alpha for menu-only refusal" "$err" 'tuner_alpha'
  untouched

  run model_default_only model_default_only
  expect_rc "structural autotune: model_default: line alone does not satisfy search-trace guard" 2 'tuner-trace-parity: empty tuner trace'
  has_sub "names tuner_alpha for model_default-only refusal" "$err" 'tuner_alpha'
  untouched

  printf '# comment\n\ntuner_beta\n' >"$TMP/only_beta"
  run --tests "$TMP/only_beta" base reordered
  expect_rc "--tests FILE scopes comparison to listed tests only" 0
  has "verdict covers 1 test and 0 expected-noise" "$err" \
    "tuner-trace-parity: no difference between $(short base) and $(short reordered) over 1 test(s) (backend cc; 0 expected-noise skipped; 0 helper-only skipped)"
  untouched
}
harness_leg_run '4: empty and structural-only traces exit 2; --tests FILE scopes tests' leg4

leg5() {
  fixture || return
  run base broken
  expect_rc "build failure on head" 2 'tuner-trace-parity: head: dune failed to build'
  untouched

  run --allow-non-ancestor noconfig base
  expect_rc "missing ocannl_config on base" 2 'dune failed to build'
  untouched

  run --allow-non-ancestor liar_backend base
  expect_rc "misresolved backend" 2 "configuration resolves backend 'cuda' where 'cc' was pinned"
  untouched

  run --allow-non-ancestor liar_log base
  expect_rc "misresolved autotune_log" 2 "configuration resolves autotune_log 'false' where 'true' was pinned"
  untouched

  run --allow-non-ancestor baddune base
  expect_rc "unbalanced dune file" 2 "cannot parse ${ops#"$R"/}/dune"
  untouched

  # Ambient OCANNL_* scrubbing (case-insensitive) while pinning BACKEND/AUTOTUNE_LOG/AUTOTUNE_PROGRESS.
  rc=0
  OCANNL_LOG_LEVEL=9 OCANNL_BACKEND=cuda TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" --out "$TMP/kept_amb" base same >"$out" 2>"$err" || rc=$?
  expect_rc "ambient OCANNL_LOG_LEVEL scrubbed and OCANNL_BACKEND overridden" 0
  if grep -qE '^tuner-trace-parity: ambient settings removed:( [A-Za-z0-9_]+)* OCANNL_LOG_LEVEL( |$)' "$err" &&
    ! grep -qE '^tuner-trace-parity: ambient settings removed:.* OCANNL_BACKEND( |$)' "$err"; then
    report 0 "reports dropped ambient OCANNL_LOG_LEVEL and not pinned OCANNL_BACKEND"
  else
    report 1 "reports dropped ambient OCANNL_LOG_LEVEL and not pinned OCANNL_BACKEND" "$(head -n 8 "$err" | tr '\n' '|')"
  fi
  has "test saw cc, true, true, ambient unset, vec 16" "$TMP/kept_amb/head/tuner_alpha.stdout" \
    'alpha ok: backend=cc log=true prog=true cfg=true amb=unset vec=16 crown_arg=false'
  untouched

  # Negative-control mutant: dropping export OCANNL_AUTOTUNE_LOG=true must be refused by reader check.
  local m
  m=$(mutated nolog 'export OCANNL_AUTOTUNE_LOG=true' ':') ||
    { harness_abandon "cannot write nolog mutant"; return; }
  run_with "$m" base same
  expect_rc "mutant that does not pin OCANNL_AUTOTUNE_LOG" 2 "configuration resolves autotune_log 'unset' where 'true' was pinned"
  untouched
}
harness_leg_run '5: build/config/parse failures exit 2 and ambient OCANNL_* scrubbing is enforced' leg5

leg6() {
  fixture || return
  # Dirty checkout refused when HEAD is omitted, allowed when HEAD is explicit.
  printf 'dirty\n' >>"$R/README"
  run base
  expect_rc "dirty checkout with implicit HEAD" 2 'has uncommitted changes'
  run base HEAD
  expect_rc "dirty checkout with explicit HEAD" 0
  git -C "$R" checkout -- README
  untouched

  run
  expect_rc "no revision" 2 'tuner-trace-parity: usage: tools/tuner-trace-parity.sh'
  run base same extra
  expect_rc "three revisions" 2 'tuner-trace-parity: usage: tools/tuner-trace-parity.sh'
  run no-such-rev same
  expect_rc "unresolvable BASE" 2 'BASE does not resolve to a commit: no-such-rev'
  run base no-such-rev
  expect_rc "unresolvable HEAD" 2 'HEAD does not resolve to a commit: no-such-rev'
  run -j 0 base same
  expect_rc "zero job count" 2 "-j needs a positive count, not '0'"
  run --list --out "$TMP/list_out" base same
  expect_rc "--list with --out" 2 '--list builds nothing: --out has nothing to keep'

  # --out destination kinds: existing dir, existing regular file, dangling symlink all refused.
  mkdir -p "$TMP/out_dir"
  run --out "$TMP/out_dir" base same
  expect_rc "existing --out directory" 2 "--out $TMP/out_dir already exists"
  : >"$TMP/out_file"
  run --out "$TMP/out_file" base same
  expect_rc "existing --out regular file" 2 "--out $TMP/out_file already exists"
  ln -s "$TMP/no_such_target" "$TMP/out_dangling"
  run --out "$TMP/out_dangling" base same
  expect_rc "existing --out dangling symlink" 2 "--out $TMP/out_dangling already exists"

  # Relative --out resolves under caller's directory.
  mkdir -p "$TMP/caller"
  rc=0
  (cd "$TMP/caller" && TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" --out kept_rel base reordered) >"$out" 2>"$err" || rc=$?
  expect_rc "relative --out under caller cwd" 1
  if cmp -s "$TMP/caller/kept_rel/trace.diff" "$out"; then
    report 0 "kept trace.diff matches stdout"
  else
    report 1 "kept trace.diff matches stdout" "mismatch"
  fi
  untouched
}
harness_leg_run '6: dirty checkout, usage errors, --out destination kinds, and relative --out' leg6

leg7() {
  fixture || return
  rm -f "$TUNER_PARITY_SLEEPER_PID" "$TUNER_PARITY_GRANDCHILD_PID"
  TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" sleeper sleeper >"$out" 2>"$err" &
  local spid=$! waited=0 child_pid= gchild_pid=
  while [ "$waited" -lt 150 ]; do
    if [ -s "$TUNER_PARITY_SLEEPER_PID" ] && [ -s "$TUNER_PARITY_GRANDCHILD_PID" ]; then
      child_pid=$(cat "$TUNER_PARITY_SLEEPER_PID")
      gchild_pid=$(cat "$TUNER_PARITY_GRANDCHILD_PID")
      break
    fi
    sleep 0.1
    waited=$((waited + 1))
  done
  if [ -n "$child_pid" ] && [ -n "$gchild_pid" ]; then
    report 0 "sleeper child ($child_pid) and grandchild ($gchild_pid) started"
    kill -TERM "$spid" 2>/dev/null || :
    rc=0
    wait "$spid" || rc=$?
    if [ "$rc" = 143 ]; then report 0 "TERM cancels parity run promptly (exit 143)"
    else report 1 "TERM cancels parity run promptly (exit 143)" "exited $rc"; fi
    if pid_alive "$child_pid"; then
      kill -KILL "$child_pid" 2>/dev/null || :
      report 1 "TERM terminated and reaped the sleeping test child" "child $child_pid still alive"
    else
      report 0 "TERM terminated and reaped the sleeping test child"
    fi
    if pid_alive "$gchild_pid"; then
      kill -KILL "$gchild_pid" 2>/dev/null || :
      report 1 "TERM terminated the sleeping grandchild process" "grandchild $gchild_pid still alive"
    else
      report 0 "TERM terminated the sleeping grandchild process"
    fi
  else
    kill -TERM "$spid" 2>/dev/null || :
    wait "$spid" 2>/dev/null || :
    report 1 "sleeper child and grandchild started" "pid files never appeared"
  fi
  untouched

  # Stopped-leader cancellation control: SIGSTOP the test leader before sending TERM to the
  # parity script. Bounded nonblocking reaping must escalate to KILL instead of hanging.
  rm -f "$TUNER_PARITY_SLEEPER_PID" "$TUNER_PARITY_GRANDCHILD_PID"
  TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" sleeper sleeper >"$out" 2>"$err" &
  spid=$!; waited=0; child_pid=; gchild_pid=
  while [ "$waited" -lt 150 ]; do
    if [ -s "$TUNER_PARITY_SLEEPER_PID" ] && [ -s "$TUNER_PARITY_GRANDCHILD_PID" ]; then
      child_pid=$(cat "$TUNER_PARITY_SLEEPER_PID")
      gchild_pid=$(cat "$TUNER_PARITY_GRANDCHILD_PID")
      break
    fi
    sleep 0.1
    waited=$((waited + 1))
  done
  if [ -n "$child_pid" ] && [ -n "$gchild_pid" ]; then
    report 0 "stopped-leader control started child ($child_pid) and grandchild ($gchild_pid)"
    kill -STOP "$child_pid" 2>/dev/null || :
    kill -TERM "$spid" 2>/dev/null || :
    rc=0
    wait "$spid" || rc=$?
    if [ "$rc" = 143 ]; then report 0 "TERM escalates to KILL on a SIGSTOP'd leader (exit 143)"
    else report 1 "TERM escalates to KILL on a SIGSTOP'd leader (exit 143)" "exited $rc"; fi
    if pid_alive "$child_pid"; then
      kill -KILL "$child_pid" 2>/dev/null || :
      report 1 "KILL escalation terminated the SIGSTOP'd leader" "child $child_pid still alive"
    else
      report 0 "KILL escalation terminated the SIGSTOP'd leader"
    fi
    if pid_alive "$gchild_pid"; then
      kill -KILL "$gchild_pid" 2>/dev/null || :
      report 1 "KILL escalation terminated the grandchild of a SIGSTOP'd leader" "grandchild $gchild_pid still alive"
    else
      report 0 "KILL escalation terminated the grandchild of a SIGSTOP'd leader"
    fi
  else
    kill -TERM "$spid" 2>/dev/null || :
    wait "$spid" 2>/dev/null || :
    report 1 "stopped-leader control started child and grandchild" "pid files never appeared"
  fi
  untouched

  # Fork-window cancellation control (gh-ocannl-1141): wait briefly after fork() in the parent
  # so the child has exec'd and published its PID, then inject TERM BEFORE %running{$pid} is
  # recorded. With POSIX::sigprocmask intact, TERM is deferred until the parent registers the
  # child and its pgid, so the child and grandchild are terminated and reaped.
  local m_fork m_nomask fchild
  m_fork=$(mutated forkwin \
    '    POSIX::setpgid($pid, $pid);' \
    '    select(undef, undef, undef, 0.3); kill "TERM", $$; POSIX::setpgid($pid, $pid);') ||
    { harness_abandon "cannot write fork-window probe"; return; }
  rm -f "$TUNER_PARITY_SLEEPER_PID" "$TUNER_PARITY_GRANDCHILD_PID"
  run_with "$m_fork" sleeper sleeper
  expect_rc "masked fork-window TERM reports pool cancellation" 2 'tuner-trace-parity: base: test runner pool failed (exit 143)'
  if [ -s "$TUNER_PARITY_SLEEPER_PID" ]; then
    fchild=$(cat "$TUNER_PARITY_SLEEPER_PID")
    if pid_alive "$fchild"; then
      kill -KILL -"$fchild" "$fchild" 2>/dev/null || :
      report 1 "masked fork-window TERM terminated and reaped child started before TERM" "child $fchild still alive"
    else
      report 0 "masked fork-window TERM terminated and reaped child $fchild started before TERM"
    fi
  else
    report 1 "masked fork-window probe reached child startup before injected TERM" "pid file never written"
  fi
  if [ -s "$TUNER_PARITY_GRANDCHILD_PID" ] && pid_alive "$(cat "$TUNER_PARITY_GRANDCHILD_PID")"; then
    fchild=$(cat "$TUNER_PARITY_GRANDCHILD_PID")
    kill -KILL "$fchild" 2>/dev/null || :
    report 1 "masked fork-window TERM leaves no live grandchild" "grandchild $fchild still alive"
  else
    report 0 "masked fork-window TERM leaves no live grandchild"
  fi
  untouched

  # Negative control: removing the signal block before fork lets that exact TERM fire before
  # %running{$pid} is set, orphaning the live child.
  m_nomask=$(mutated nomask \
    '    POSIX::sigprocmask(POSIX::SIG_BLOCK(), $fork_signals, $old_mask)' \
    '    1') ||
    { harness_abandon "cannot write nomask mutant"; return; }
  harness_line_mutant "$m_nomask" "$m_nomask.2" \
    '    POSIX::setpgid($pid, $pid);' \
    '    select(undef, undef, undef, 0.3); kill "TERM", $$; POSIX::setpgid($pid, $pid);' &&
    mv "$m_nomask.2" "$m_nomask" && chmod +x "$m_nomask" ||
    { harness_abandon "cannot inject fork-window TERM into nomask mutant"; return; }
  rm -f "$TUNER_PARITY_SLEEPER_PID" "$TUNER_PARITY_GRANDCHILD_PID"
  run_with "$m_nomask" sleeper sleeper
  expect_rc "unmasked fork-window mutant reports pool cancellation" 2 'tuner-trace-parity: base: test runner pool failed (exit 143)'
  waited=0
  while [ "$waited" -lt 30 ] && [ ! -s "$TUNER_PARITY_SLEEPER_PID" ]; do
    sleep 0.1
    waited=$((waited + 1))
  done
  if [ -s "$TUNER_PARITY_SLEEPER_PID" ]; then
    fchild=$(cat "$TUNER_PARITY_SLEEPER_PID")
    if pid_alive "$fchild"; then
      report 0 "unmasked fork-window mutant orphans a live test child (proves mask is load-bearing)"
      kill -KILL -"$fchild" "$fchild" 2>/dev/null || :
    else
      report 1 "unmasked fork-window mutant orphans a live test child (proves mask is load-bearing)" "child $fchild not alive"
    fi
  else
    report 1 "unmasked fork-window mutant orphans a live test child (proves mask is load-bearing)" "no orphan pid recorded"
  fi
  if [ -s "$TUNER_PARITY_GRANDCHILD_PID" ]; then
    fchild=$(cat "$TUNER_PARITY_GRANDCHILD_PID")
    kill -KILL "$fchild" 2>/dev/null || :
  fi
  untouched

  # Parallel (-j 2) cancellation with a retained zombie in the first process group:
  # verify every later registered leader is still polled and reaped on each pass, and prove
  # with a negative-control mutant that short-circuiting `$poll_all` skips reaping the second
  # leader.
  local m_zprobe m_zshort reaped_file=$TMP/reaped_summary beta_pid=
  m_zprobe=$(mutated zprobe \
    '      $alive = 1 if !$reaped{$p} || kill(0, -$p);' \
    '      $alive = 1 if !$reaped{$p} || $p == $pids[0] || kill(0, -$p);') ||
    { harness_abandon "cannot write retained-zombie probe"; return; }
  harness_line_mutant "$m_zprobe" "$m_zprobe.2" \
    '  exit $stopping;' \
    "  if (open my \$rf, '>', '$reaped_file') { print \$rf scalar(keys %reaped), '/', scalar(@pids), \"\\n\"; close \$rf; } exit \$stopping;" &&
    mv "$m_zprobe.2" "$m_zprobe" && chmod +x "$m_zprobe" ||
    { harness_abandon "cannot instrument retained-zombie probe"; return; }

  rm -f "$TUNER_PARITY_SLEEPER_PID" "$TUNER_PARITY_GRANDCHILD_PID" "$TMP/sleeper_b_pid" "$reaped_file"
  TUNER_PARITY_SLEEPER_B_PID="$TMP/sleeper_b_pid" TMPDIR="$TMP/subject-tmp" \
    "$m_zprobe" -C "$R" -j 2 sleeper sleeper >"$out" 2>"$err" &
  spid=$!; waited=0; child_pid=; gchild_pid=; beta_pid=
  while [ "$waited" -lt 150 ]; do
    if [ -s "$TUNER_PARITY_SLEEPER_PID" ] && [ -s "$TUNER_PARITY_GRANDCHILD_PID" ] && [ -s "$TMP/sleeper_b_pid" ]; then
      child_pid=$(cat "$TUNER_PARITY_SLEEPER_PID")
      gchild_pid=$(cat "$TUNER_PARITY_GRANDCHILD_PID")
      beta_pid=$(cat "$TMP/sleeper_b_pid")
      break
    fi
    sleep 0.1
    waited=$((waited + 1))
  done
  if [ -n "$child_pid" ] && [ -n "$gchild_pid" ] && [ -n "$beta_pid" ]; then
    report 0 "parallel (-j 2) retained-zombie control started alpha ($child_pid), grandchild ($gchild_pid), beta ($beta_pid)"
    kill -TERM "$spid" 2>/dev/null || :
    rc=0
    wait "$spid" || rc=$?
    if [ "$rc" = 143 ]; then report 0 "parallel retained-zombie control exits 143"
    else report 1 "parallel retained-zombie control exits 143" "exited $rc"; fi
    if [ "$(cat "$reaped_file" 2>/dev/null)" = "2/2" ]; then
      report 0 "all 2/2 direct leaders were reaped despite a surviving first group"
    else
      report 1 "all 2/2 direct leaders were reaped despite a surviving first group" "got: $(cat "$reaped_file" 2>/dev/null)"
    fi
    if pid_alive "$child_pid" || pid_alive "$gchild_pid" || pid_alive "$beta_pid"; then
      kill -KILL "$child_pid" "$gchild_pid" "$beta_pid" 2>/dev/null || :
      report 1 "no parallel child or grandchild remains alive" "still alive"
    else
      report 0 "no parallel child or grandchild remains alive"
    fi
  else
    kill -TERM "$spid" 2>/dev/null || :
    wait "$spid" 2>/dev/null || :
    report 1 "parallel (-j 2) retained-zombie control started all 3 processes" "pid files missing"
  fi
  untouched

  # Negative control: short-circuiting `$poll_all` with `return 1` leaves the second leader unreaped.
  m_zshort=$(mutated zshort \
    '      $alive = 1 if !$reaped{$p} || kill(0, -$p);' \
    '      return 1 if !$reaped{$p} || $p == $pids[0] || kill(0, -$p);') ||
    { harness_abandon "cannot write short-circuit mutant"; return; }
  harness_line_mutant "$m_zshort" "$m_zshort.2" \
    '  exit $stopping;' \
    "  if (open my \$rf, '>', '$reaped_file') { print \$rf scalar(keys %reaped), '/', scalar(@pids), \"\\n\"; close \$rf; } exit \$stopping;" &&
    mv "$m_zshort.2" "$m_zshort" && chmod +x "$m_zshort" ||
    { harness_abandon "cannot instrument short-circuit mutant"; return; }
  rm -f "$TUNER_PARITY_SLEEPER_PID" "$TUNER_PARITY_GRANDCHILD_PID" "$TMP/sleeper_b_pid" "$reaped_file"
  TUNER_PARITY_SLEEPER_B_PID="$TMP/sleeper_b_pid" TMPDIR="$TMP/subject-tmp" \
    "$m_zshort" -C "$R" -j 2 sleeper sleeper >"$out" 2>"$err" &
  spid=$!; waited=0; child_pid=; gchild_pid=; beta_pid=
  while [ "$waited" -lt 150 ]; do
    if [ -s "$TUNER_PARITY_SLEEPER_PID" ] && [ -s "$TUNER_PARITY_GRANDCHILD_PID" ] && [ -s "$TMP/sleeper_b_pid" ]; then
      child_pid=$(cat "$TUNER_PARITY_SLEEPER_PID")
      gchild_pid=$(cat "$TUNER_PARITY_GRANDCHILD_PID")
      beta_pid=$(cat "$TMP/sleeper_b_pid")
      break
    fi
    sleep 0.1
    waited=$((waited + 1))
  done
  if [ -n "$child_pid" ] && [ -n "$beta_pid" ]; then
    kill -TERM "$spid" 2>/dev/null || :
    wait "$spid" 2>/dev/null || :
    if [ "$(cat "$reaped_file" 2>/dev/null)" = "1/2" ]; then
      report 0 "short-circuit mutant leaves second leader unreaped (1/2, proves full-pass poll is load-bearing)"
    else
      report 1 "short-circuit mutant leaves second leader unreaped (1/2, proves full-pass poll is load-bearing)" "got: $(cat "$reaped_file" 2>/dev/null)"
    fi
    kill -KILL "$child_pid" "$gchild_pid" "$beta_pid" 2>/dev/null || :
  else
    kill -TERM "$spid" 2>/dev/null || :
    wait "$spid" 2>/dev/null || :
    report 1 "short-circuit mutant started both leaders" "pid files missing"
  fi
  untouched
}
harness_leg_run '7: TERM forwards to process groups, escalates on SIGSTOP, reaps all parallel leaders, and masks the fork window (gh-ocannl-1141)' leg7

leg8() {
  fixture || return
  # Diverged commits (reordered and same both branch from base): default refuses immediately.
  run reordered same
  expect_rc "non-ancestor BASE refuses by default" 2 'is not an ancestor of HEAD'
  has_sub "non-ancestor refusal names merge-base" "$err" "their merge-base $(short base)"
  has_sub "non-ancestor refusal suggests --merge-base" "$err" '--merge-base'
  has_sub "non-ancestor refusal suggests --allow-non-ancestor" "$err" '--allow-non-ancestor'
  untouched

  # --merge-base resolves reordered+same to base and compares base vs same (identical, exit 0).
  run --merge-base reordered same
  expect_rc "--merge-base compares merge-base against HEAD" 0
  no_diff "no diff when --merge-base resolves reordered+same to base"
  has_sub "--merge-base announces resolved merge-base" "$err" \
    "tuner-trace-parity: --merge-base: comparing with merge-base $(short base)"
  has "verdict names resolved merge-base" "$err" \
    "tuner-trace-parity: no difference between $(short base) and $(short same) over 2 test(s) (backend cc; 3 expected-noise skipped; 1 helper-only skipped)"
  untouched

  # --allow-non-ancestor compares reordered vs same directly (differs, exit 1), proving --merge-base moved BASE.
  run --allow-non-ancestor reordered same
  expect_rc "--allow-non-ancestor compares diverged commits directly" 1
  has_sub "--allow-non-ancestor catches trace diff between reordered and same" "$err" \
    'tuner-trace-parity: DIFFERS  tuner_alpha'
  untouched

  # --merge-base works with --list too.
  run --merge-base --list reordered same
  expect_rc "--merge-base --list on diverged commits" 0
  has "--merge-base --list lists tuner_alpha" "$out" 'tuner_alpha'
  untouched

  # Mutually exclusive flags refused.
  run --merge-base --allow-non-ancestor base same
  expect_rc "--merge-base and --allow-non-ancestor together refused" 2 \
    '--merge-base and --allow-non-ancestor are mutually exclusive'
  untouched

  # Unrelated (orphan) history: default refuses naming no common ancestor, --merge-base refuses,
  # --allow-non-ancestor succeeds.
  run orphan base
  expect_rc "orphan BASE refuses by default" 2 '(no common ancestor)'
  run --merge-base orphan base
  expect_rc "--merge-base with orphan history refuses" 2 'share no common ancestor'
  run --allow-non-ancestor orphan base
  expect_rc "--allow-non-ancestor compares orphan history directly" 0
  no_diff "no diff between orphan and base tests"
  untouched

  # Negative control: disabling the ancestry guard lets diverged reordered vs same run instead of refusing.
  local m
  m=$(mutated noanc 'elif [ "$allow_non_ancestor" = 0 ]; then' 'elif false; then') ||
    { harness_abandon "cannot write noanc mutant"; return; }
  run_with "$m" reordered same
  expect_rc "mutant without ancestry guard runs diverged comparison instead of refusing" 1
  untouched
}
harness_leg_run '8: non-ancestor BASE refusal, --merge-base resolution, --allow-non-ancestor override, and orphan history' leg8

leg9() {
  fixture || return
  # A helper-only test that transitions to calling Scripted_search.search on head is compared as
  # ADDED rather than listed as skipped helper-only.
  run base helper_to_scripted
  expect_rc "helper_only transitioning to scripted on head" 1
  has "reports helper_only as ADDED when head calls Scripted_search.search" "$err" \
    'tuner-trace-parity: ADDED    helper_only (exit 0 at head only)'
  lacks "does not print HELPER_ONLY when helper_only is compared as ADDED" "$err" \
    'tuner-trace-parity: HELPER_ONLY'
  has "verdict reports 0 helper-only skipped when transitioned to ADDED" "$err" \
    "tuner-trace-parity: 1 of 3 test(s) differ between $(short base) and $(short helper_to_scripted) (backend cc; 0 DIFFERS, 1 ADDED, 0 REMOVED; 3 expected-noise skipped; 0 helper-only skipped)"
  untouched

  # Fail-closed source errors on stanzas linking scripted_search.
  run base missing_ml
  expect_rc "stanza linking scripted_search with missing .ml file refuses" 2 \
    'no test/operations/phantom_scripted.ml'
  untouched

  run base unterm_comment
  expect_rc "unterminated OCaml comment in scripted_search-linked source refuses" 2 \
    'unterminated comment in test/operations/helper_only.ml'
  untouched

  # Quoted extensions in code (isolated on quoted_ext_code vs itself, which has no comment decoy,
  # and checked via --list since plain ocamlc has no ppx for %example).
  run --list quoted_ext_code quoted_ext_code
  expect_rc "--list excludes helper_only with quoted extensions in code" 0
  lacks "--list excludes quoted_ext_code helper_only" "$out" 'helper_only'
  has "--list reports quoted_ext_code helper_only on HELPER_ONLY line" "$err" \
    'tuner-trace-parity: HELPER_ONLY (1 skipped, no Scripted_search.scripted/search or Autotune.on_batch_wall): helper_only'
  untouched

  # Positive scripted-clock driver fixture: links scripted_search for with_observed_identity and
  # installs a scripted clock via Autotune.Seam.with_value Autotune.on_batch_wall.
  run clock_driver clock_driver
  expect_rc "scripted-clock driver fixture compares SAME against itself" 0
  has_sub "tuner_clock is SAME" "$err" 'tuner-trace-parity: SAME     tuner_clock (exit 0,'
  has "verdict reports 3 tests (including tuner_clock) and 1 helper-only" "$err" \
    "tuner-trace-parity: no difference between $(short clock_driver) and $(short clock_driver) over 3 test(s) (backend cc; 3 expected-noise skipped; 1 helper-only skipped)"
  untouched

  run base clock_driver
  expect_rc "adding scripted-clock driver fixture on head" 1
  has "reports tuner_clock as ADDED" "$err" 'tuner-trace-parity: ADDED    tuner_clock (exit 0 at head only)'
  untouched

  # Negative control 1: disabling the source-call filter (selecting solely by linking
  # scripted_search) includes helper_only, runs it, and refuses base vs base on its empty trace.
  local m_linkonly m_nostrip m_nodot m_noqext m_noclock
  m_linkonly=$(mutated linkonly \
    '    if ($matched) {' \
    '    if ($matched || $is_linked{$name}) {') ||
    { harness_abandon "cannot write linkonly mutant"; return; }
  run_with "$m_linkonly" --list base base
  expect_rc "link-only mutant --list exits 0" 0
  has "link-only mutant falsely includes helper_only in --list" "$out" 'helper_only'
  rm -f "$TUNER_PARITY_HELPER_RAN"
  run_with "$m_linkonly" base base
  expect_rc "link-only mutant refuses base vs base on helper_only empty trace" 2 \
    'tuner-trace-parity: empty tuner trace'
  has_sub "link-only mutant names helper_only in empty-trace refusal" "$err" 'helper_only'
  if [ -e "$TUNER_PARITY_HELPER_RAN" ]; then
    report 0 "link-only mutant actually executed helper_only (proves source filter is load-bearing)"
  else
    report 1 "link-only mutant actually executed helper_only (proves source filter is load-bearing)" "sentinel not created"
  fi
  rm -f "$TUNER_PARITY_HELPER_RAN"
  untouched

  # Negative control 2: skipping OCaml comment/string stripping causes comments and strings in
  # helper_only.ml to falsely match Scripted_search.scripted/search.
  m_nostrip=$(mutated nostrip \
    '    my $code = strip_ocaml($src, "$path at $short_sha");' \
    '    my $code = $src;') ||
    { harness_abandon "cannot write nostrip mutant"; return; }
  run_with "$m_nostrip" --list base base
  expect_rc "no-strip mutant --list exits 0" 0
  has "no-strip mutant falsely includes helper_only via comment/string references (proves lexer strip is load-bearing)" \
    "$out" 'helper_only'
  untouched

  # Negative control 3: dropping the across-whitespace leading-dot guard lets
  # `Other. Scripted_search.search` / `Other.(* comment *)Scripted_search.scripted` match.
  m_nodot=$(mutated nodot \
    '      if (substr($code, 0, $-[0]) !~ /\.\s*\z/) {' \
    '      if (1) {') ||
    { harness_abandon "cannot write nodot mutant"; return; }
  run_with "$m_nodot" --list base base
  expect_rc "no-leading-dot mutant --list exits 0" 0
  has "no-leading-dot mutant falsely includes helper_only via Other. Scripted_search (proves leading-dot guard is load-bearing)" \
    "$out" 'helper_only'
  untouched

  # Negative control 4: restricting match_quoted_opener to plain `{tag|...|tag}` lets quoted
  # extensions inside comments (`(* {%example|*) Scripted_search.search |} *)`) and in code
  # (`{%example|Scripted_search.scripted|}`) falsely match helper_only.
  m_noqext=$(mutated noqext \
    '  if ($$s_ref =~ /\G\{(?:%%?[ \t\r\n]*[A-Za-z_][A-Za-z0-9_'\'']*(?:\.[A-Za-z_][A-Za-z0-9_'\'']*)*(?:[ \t\r\n]+([a-z_]*)|[ \t\r\n]*)|([a-z_]*))\|/g) {' \
    '  if ($$s_ref =~ /\G\{([a-z_]*)\|/g) {') ||
    { harness_abandon "cannot write noqext mutant"; return; }
  run_with "$m_noqext" --list base base
  expect_rc "no-quoted-ext mutant --list on base (comment form)" 0
  has "no-quoted-ext mutant falsely includes helper_only via quoted extension in comment" \
    "$out" 'helper_only'
  run_with "$m_noqext" --list quoted_ext_code quoted_ext_code
  expect_rc "no-quoted-ext mutant --list on quoted_ext_code (isolated code form)" 0
  has "no-quoted-ext mutant falsely includes helper_only via quoted extension in code" \
    "$out" 'helper_only'
  untouched

  # Negative control 5: dropping the Autotune.on_batch_wall clock-installation arm drops
  # tuner_clock into HELPER_ONLY instead of comparing it.
  m_noclock=$(mutated noclock \
    'my $scripted_re = qr/(?<![A-Za-z0-9_'\''])(?:Scripted_search\s*\.\s*(?:scripted|search)|Autotune\s*\.\s*Seam\s*\.\s*(?:with_value|set)\s+Autotune\s*\.\s*on_batch_wall)(?![A-Za-z0-9_'\''])/;' \
    'my $scripted_re = qr/(?<![A-Za-z0-9_'\''])Scripted_search\s*\.\s*(?:scripted|search)(?![A-Za-z0-9_'\''])/;') ||
    { harness_abandon "cannot write noclock mutant"; return; }
  run_with "$m_noclock" --list clock_driver clock_driver
  expect_rc "no-clock-arm mutant --list on clock_driver" 0
  lacks "no-clock-arm mutant drops tuner_clock from --list (proves clock-driver arm is load-bearing)" \
    "$out" 'tuner_clock'
  has_sub "no-clock-arm mutant misclassifies tuner_clock as HELPER_ONLY" "$err" 'tuner_clock'
  untouched
}
harness_leg_run '9: source-based Scripted_search derivation, helper-only skipping, fail-closed errors, and negative controls' leg9

leg10() {
  fixture || return
  # 1. Unlinked Autotune.on_batch_wall test (does not link scripted_search) is compared.
  run --list unlinked_clock unlinked_clock
  expect_rc "--list unlinked_clock includes tuner_unlinked_clock" 0
  has "--list prints tuner_unlinked_clock" "$out" 'tuner_unlinked_clock'
  run unlinked_clock unlinked_clock
  expect_rc "unlinked on_batch_wall test compares SAME against itself" 0
  has_sub "tuner_unlinked_clock is SAME" "$err" 'tuner-trace-parity: SAME     tuner_unlinked_clock (exit 0,'
  has "verdict reports 3 tests (including unlinked on_batch_wall test)" "$err" \
    "tuner-trace-parity: no difference between $(short unlinked_clock) and $(short unlinked_clock) over 3 test(s) (backend cc; 3 expected-noise skipped; 1 helper-only skipped)"
  untouched

  run base unlinked_clock
  expect_rc "adding unlinked on_batch_wall test on head" 1
  has "reports tuner_unlinked_clock as ADDED" "$err" 'tuner-trace-parity: ADDED    tuner_unlinked_clock (exit 0 at head only)'
  untouched

  # Negative control: restricting the candidate pool back to scripted_search linkers drops
  # tuner_unlinked_clock.
  local m_linkgate
  m_linkgate=$(mutated linkgate \
    '  filter_expected_noise "$tmp/base.all" "$tmp/base.candidates"' \
    '  filter_expected_noise "$tmp/base.linked" "$tmp/base.candidates"') ||
    { harness_abandon "cannot write linkgate mutant"; return; }
  harness_line_mutant "$m_linkgate" "$m_linkgate.2" \
    '  filter_expected_noise "$tmp/head.all" "$tmp/head.candidates"' \
    '  filter_expected_noise "$tmp/head.linked" "$tmp/head.candidates"' &&
    mv "$m_linkgate.2" "$m_linkgate" && chmod +x "$m_linkgate" ||
    { harness_abandon "cannot finish linkgate mutant"; return; }
  run_with "$m_linkgate" --list unlinked_clock unlinked_clock
  expect_rc "link-gated mutant --list exits 0" 0
  lacks "link-gated mutant drops tuner_unlinked_clock (proves unlinked pool is load-bearing)" \
    "$out" 'tuner_unlinked_clock'
  untouched

  # 2. Planted silenced test (every search/tune call passes ~log:false ~progress:false) is derived
  # as expected noise without appearing in expected_noise_reason, and is never executed.
  rm -f "$TUNER_PARITY_SILENCED_RAN"
  run --list silenced_test silenced_test
  expect_rc "--list silenced_test exits 0" 0
  lacks "--list excludes derived silenced test tuner_silenced_both" "$out" 'tuner_silenced_both'
  has "--list reports derived silenced test on EXPECTED_NOISE stderr line" "$err" \
    'tuner-trace-parity: EXPECTED_NOISE  tuner_silenced_both -- derived: every search call passes ~log:false ~progress:false, silencing both tuner streams'
  run silenced_test silenced_test
  expect_rc "silenced_test against itself exits 0 (derived expected noise, not exit 2)" 0
  has "verdict counts derived silenced test in expected-noise (4 total)" "$err" \
    "tuner-trace-parity: no difference between $(short silenced_test) and $(short silenced_test) over 2 test(s) (backend cc; 4 expected-noise skipped; 1 helper-only skipped)"
  if [ ! -e "$TUNER_PARITY_SILENCED_RAN" ]; then
    report 0 "derived silenced test tuner_silenced_both was never run"
  else
    report 1 "derived silenced test tuner_silenced_both was never run" "sentinel file created"
  fi
  untouched

  # Transitioning from silenced at base to unsilenced at head compares as ADDED and does not
  # report EXPECTED_NOISE for the transitioned test.
  run silenced_test silenced_to_live
  expect_rc "silenced test transitioning to live on head exits 1" 1
  has "reports tuner_silenced_both as ADDED when head unsilences it" "$err" \
    'tuner-trace-parity: ADDED    tuner_silenced_both (exit 0 at head only)'
  lacks "does not report tuner_silenced_both as EXPECTED_NOISE when compared as ADDED" "$err" \
    'EXPECTED_NOISE  tuner_silenced_both'
  untouched

  # Negative control: disabling silenced-stream derivation runs tuner_silenced_both and dies with
  # exit 2 on its empty trace.
  local m_nosil
  m_nosil=$(mutated nosil \
    '    if ($all_matched_silenced) {' \
    '    if (0) {') ||
    { harness_abandon "cannot write nosil mutant"; return; }
  run_with "$m_nosil" --list silenced_test silenced_test
  expect_rc "no-silenced-derivation mutant --list exits 0" 0
  has "no-silenced-derivation mutant falsely includes tuner_silenced_both" "$out" 'tuner_silenced_both'
  rm -f "$TUNER_PARITY_SILENCED_RAN"
  run_with "$m_nosil" silenced_test silenced_test
  expect_rc "no-silenced-derivation mutant refuses silenced_test with empty tuner trace" 2 \
    'tuner-trace-parity: empty tuner trace'
  has_sub "no-silenced-derivation mutant names tuner_silenced_both" "$err" 'tuner_silenced_both'
  rm -f "$TUNER_PARITY_SILENCED_RAN"
  untouched

  # 3. Tests with at least one unsilenced search, nested ~log:false ~progress:false inside a
  # callback argument, only one silenced stream, positional higher-order reference, custom infix
  # operator `$`, or enclosing `let ... in` / `and` / `match` boundaries MUST stay compared.
  run mixed_silenced mixed_silenced
  expect_rc "mixed/nested/one-stream/positional-HO/infix-$/enclosing-let/and/match tests all compare SAME" 0
  has_sub "tuner_mixed (one silenced + one live search) is compared" "$err" 'tuner-trace-parity: SAME     tuner_mixed (exit 0,'
  has_sub "tuner_nested_silenced (silenced labels only inside ~measure callback) is compared" "$err" 'tuner-trace-parity: SAME     tuner_nested_silenced (exit 0,'
  has_sub "tuner_one_stream (only ~log:false, progress still on) is compared" "$err" 'tuner-trace-parity: SAME     tuner_one_stream (exit 0,'
  has_sub "tuner_positional_ho (positional higher-order Scripted_search.search) is compared" "$err" 'tuner-trace-parity: SAME     tuner_positional_ho (exit 0,'
  has_sub "tuner_enclosing_let (@@ body ends before enclosing in) is compared" "$err" 'tuner-trace-parity: SAME     tuner_enclosing_let (exit 0,'
  has_sub "tuner_infix_dollar (custom infix $ stops application before report's labels) is compared" "$err" 'tuner-trace-parity: SAME     tuner_infix_dollar (exit 0,'
  has_sub "tuner_enclosing_and (@@ body ends before enclosing and) is compared" "$err" 'tuner-trace-parity: SAME     tuner_enclosing_and (exit 0,'
  has_sub "tuner_enclosing_match (@@ body ends before enclosing match arm |) is compared" "$err" 'tuner-trace-parity: SAME     tuner_enclosing_match (exit 0,'
  has "verdict reports 10 compared tests and 3 expected-noise" "$err" \
    "tuner-trace-parity: no difference between $(short mixed_silenced) and $(short mixed_silenced) over 10 test(s) (backend cc; 3 expected-noise skipped; 1 helper-only skipped)"
  untouched

  # Negative control: dropping signed scientific-exponent parsing in scan_app_args breaks
  # derivation on `~keep_fraction:1e-3` before `~log:false ~progress:false`.
  local m_nosci
  m_nosci=$(mutated nosci \
    '      if ($code =~ /\G(?:0[xX][0-9a-fA-F][0-9a-fA-F_]*(?:\.[0-9a-fA-F_]*)?(?:[pP][+-]?[0-9][0-9_]*)?[lLn]?|0[oO][0-7][0-7_]*[lLn]?|0[bB][01][01_]*[lLn]?|[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][+-]?[0-9][0-9_]*)?[lLn]?)/g) {' \
    '      if ($code =~ /\G[0-9][0-9A-Za-z_.]*/g) {') ||
    { harness_abandon "cannot write nosci mutant"; return; }
  run_with "$m_nosci" --list silenced_test silenced_test
  expect_rc "no-sci-float mutant --list exits 0" 0
  has "no-sci-float mutant stops at 1e-3 minus and fails to derive tuner_silenced_both" "$out" 'tuner_silenced_both'
  untouched

  # Transitioning from helper_only at base to derived-silenced at head reports EXPECTED_NOISE once
  # and does not double-count in HELPER_ONLY.
  run --list base helper_to_silenced
  expect_rc "--list base helper_to_silenced exits 0" 0
  has "reports helper_only as derived EXPECTED_NOISE when head silences it" "$err" \
    'tuner-trace-parity: EXPECTED_NOISE  helper_only -- derived: every search call passes ~log:false ~progress:false, silencing both tuner streams'
  lacks "does not double-count helper_only in HELPER_ONLY when head silences it" "$err" \
    'tuner-trace-parity: HELPER_ONLY'
  untouched

  # Negative control: matching ANY silenced call instead of EVERY call falsely drops tuner_mixed.
  local m_anysil
  m_anysil=$(mutated anysil \
    '    return 0 unless $t->{silenced};' \
    '    return 1 if $t->{silenced};') ||
    { harness_abandon "cannot write anysil mutant"; return; }
  run_with "$m_anysil" --list mixed_silenced mixed_silenced
  expect_rc "any-silenced mutant --list exits 0" 0
  lacks "any-silenced mutant falsely drops tuner_mixed (proves all-calls check is load-bearing)" \
    "$out" 'tuner_mixed'
  untouched

  # 4. Dune-generated sources (`copy_files` and `(select ...)`) resolve cleanly, and an unlinked
  # stanza with a missing `.ml` still fails closed.
  run dune_gen_ml dune_gen_ml
  expect_rc "copy_files and (select ...) stanzas resolve cleanly" 0
  has_sub "select-backed on_batch_wall test selected_clock is compared" "$err" 'tuner-trace-parity: SAME     selected_clock (exit 0,'
  untouched

  run base missing_unlinked_ml
  expect_rc "unlinked stanza with missing .ml file refuses" 2 'no test/operations/phantom_unlinked.ml'
  untouched
}
harness_leg_run '10: unlinked on_batch_wall pool, derived silenced-stream expected noise, mixed/nested controls, and Dune-generated sources' leg10

finish
