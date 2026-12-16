(* gh-ocannl-2895: GPU-free test of the real-stall Metal opt-in guard in [Gpu_recovery], shared by
   metal_gpu_hang_failure and metal_wait_bound_real_hang. Exercises unset, empty, wrong values and
   the exact opt-in value on a stand-in dispatch without touching any GPU or setting the real
   environment variable. *)

open Base
open Verdict.Claims

let run_stand_in ~getenv =
  let calls = ref 0 in
  let seen_names = ref [] in
  let lookup name =
    seen_names := name :: !seen_names;
    getenv name
  in
  let result =
    Gpu_recovery.with_stall_opt_in ~getenv:lookup (fun () ->
        Int.incr calls;
        `Dispatched)
  in
  (result, !calls, List.rev !seen_names)

(* Independent literals matching the documented hand-run command, so renaming the helper's variable
   or changing its accepted value without updating the docs reddens these claims. *)
let expected_opt_in_var = "OCANNL_TOOL_TEST_ALLOW_METAL_STALL"
let expected_opt_in_value = "1"

let () =
  let unset_res, unset_calls, unset_names = run_stand_in ~getenv:(fun _ -> None) in
  p "unset opt-in variable does not dispatch" (Option.is_none unset_res && unset_calls = 0);
  p "opt-in guard queries the named tool variable"
    (List.equal String.equal unset_names [ expected_opt_in_var ]);
  let empty_res, empty_calls, _ = run_stand_in ~getenv:(fun _ -> Some "") in
  p "empty opt-in variable does not dispatch" (Option.is_none empty_res && empty_calls = 0);
  let wrong_values = [ "0"; "01"; "true"; "TRUE"; "yes"; "2"; " 1"; "1 "; "1\n"; "on" ] in
  p_all "wrong opt-in values do not dispatch" wrong_values ~f:(fun wrong ->
      let res, calls, _ = run_stand_in ~getenv:(fun _ -> Some wrong) in
      Option.is_none res && calls = 0);
  let other_var_res, other_var_calls, _ =
    run_stand_in ~getenv:(fun name ->
        if String.equal name expected_opt_in_var then None else Some expected_opt_in_value)
  in
  p "setting a different variable does not dispatch"
    (Option.is_none other_var_res && other_var_calls = 0);
  let exact_res, exact_calls, _ =
    run_stand_in ~getenv:(fun name ->
        Option.some_if (String.equal name expected_opt_in_var) expected_opt_in_value)
  in
  p "exact opt-in value dispatches once and returns the stand-in result"
    (Poly.equal exact_res (Some `Dispatched) && exact_calls = 1);
  let aliases =
    [
      "test/operations/manual-metal_gpu_hang_failure";
      "test/operations/manual-metal_wait_bound_real_hang";
    ]
  in
  p_all "skip reason names the opt-in variable, exact value, hand-run command and user condition"
    aliases ~f:(fun alias ->
      let reason = Gpu_recovery.stall_skip_reason ~alias in
      let expected_command =
        Printf.sprintf "env OCANNL_BACKEND=metal %s=%s dune build @%s" expected_opt_in_var
          expected_opt_in_value alias
      in
      String.is_substring reason ~substring:(expected_opt_in_var ^ "=" ^ expected_opt_in_value)
      && String.is_substring reason ~substring:expected_command
      && String.is_substring reason ~substring:"Mac's user present and agreeing")
