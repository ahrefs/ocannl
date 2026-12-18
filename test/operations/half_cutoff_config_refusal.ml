(* gh-ocannl-2648: malformed [check_half_prec_constants_cutoff] (such as a locale comma typo
   [16384,0], non-numeric text, [nan], or an empty commandline value) is refused at [Utils]
   initialization with [Utils.Invalid_config_value] naming the key, rather than silently disabling
   the fp16 constant check. [inf] is the documented off switch; the [Utils.settings] field stays a
   [float option] so tests can still assign [None] in process.

   Also pins the sibling startup settings [print_decimals_precision] and [fixed_state_for_init],
   which now raise [Utils.Invalid_config_value] naming the key instead of a bare [Failure
   "Int.of_string"], and verifies that a standalone tool linking [arrayjit.utils]
   ([tools/routine_artifact.exe]) surfaces the full startup refusal message on stderr. *)

open Base
open Stdio
open Verdict.Claims

let lower_large_fp16_constant () =
  let dst =
    Ll_builders.node_factory ~prec:Ir.Ops.half ~first_id:26480 ~dims:[| 1 |] () "hccr_dst"
  in
  Ll_builders.materialize dst;
  let llc = Ll_builders.set dst [| Ll_builders.fixed 0 |] (Ir.Low_level.Constant 70000.) in
  ignore (Ir.Low_level.simplify_llc [] llc : Ir.Low_level.t)

let read_registered_canonical (kind : Utils.config_value_kind) ~arg_name =
  match kind with
  | Flag -> Bool.to_string (Utils.registered_flag ~arg_name)
  | Integer | Exact_integer -> Int.to_string (Utils.registered_int ~arg_name)
  | Integer_or_unset ->
      Option.value_map (Utils.registered_int_or_unset ~arg_name) ~default:"" ~f:Int.to_string
  | Float_number -> Float.to_string (Utils.registered_float ~arg_name)
  | Keyword -> Utils.registered_keyword ~arg_name ~expected:"anything" ~parse:Option.some
  | Text -> Utils.registered_text ~arg_name
  | Positive_float_or_unset -> (
      match Utils.registered_positive_float_or_unset ~arg_name with
      | None -> ""
      | Some f -> Float.to_string f)
  | Float_at_least _ -> Float.to_string (Utils.registered_float_at_least ~arg_name)

let check_eager_defaults () =
  let eager_defaults =
    List.filter Utils.config_key_defaults ~f:(fun (key, _) -> Set.mem Utils.eager_config_keys key)
  in
  if List.length eager_defaults < 2 then (
    eprintf "expected at least 2 eager registered defaults, found %d\n%!"
      (List.length eager_defaults);
    Stdlib.exit 12);
  List.iter eager_defaults ~f:(fun (key, (kind, default)) ->
      if Option.is_some (Utils.profile_key_source key) then (
        eprintf "eager key %s was overridden instead of resolving from its built-in default\n%!" key;
        Stdlib.exit 12);
      let got = read_registered_canonical kind ~arg_name:key in
      match Utils.canonical_config_value kind default with
      | Some expected when String.equal got expected -> ()
      | expected ->
          eprintf "eager key %s read %S, expected %s\n%!" key got
            (Option.value expected ~default:"<unparsable>");
          Stdlib.exit 12);
  printf "EAGER_DEFAULTS_OK:%d\n%!" (List.length eager_defaults);
  Stdlib.exit 0

let run_child mode =
  match mode with
  | "eager-defaults" -> check_eager_defaults ()
  | "lower-large-fp16" -> (
      match lower_large_fp16_constant () with
      | () ->
          printf "ADMITTED\n%!";
          Stdlib.exit 0
      | exception Utils.User_error msg when String.is_substring msg ~substring:"is too big for FP16"
        ->
          printf "REFUSED_FP16\n%!";
          Stdlib.exit 0
      | exception exn ->
          eprintf "OTHER_EXN %s\n%!" (Exn.to_string exn);
          Stdlib.exit 11)
  | "dump-settings" ->
      let seed =
        match Utils.settings.fixed_state_for_init with None -> "none" | Some n -> Int.to_string n
      in
      printf "prec=%d seed=%s\n%!" Utils.settings.print_decimals_precision seed;
      Stdlib.exit 0
  | other ->
      eprintf "unknown probe mode: %s\n%!" other;
      Stdlib.exit 3

let clean_env = Fresh_process.strip_ocannl_env (Unix.environment ())

let run_probe ?exe ?(extra_env = []) args =
  let env = Array.append clean_env (Array.of_list extra_env) in
  Fresh_process.run ?exe ~env args

let refused_at_startup ~label ~key ~value ~expected ((_, stdout, _) as result) =
  let expected_msg =
    Printf.sprintf "OCANNL: invalid setting ocannl_%s=%S: expected %s" key (String.strip value)
      expected
  in
  let ok =
    String.is_empty stdout
    && Fresh_process.matches ~stream:`Stderr ~exit:2 ~contains:[ expected_msg ] result
  in
  if not ok then Fresh_process.report ~label result;
  ok

let succeeded_with ~label ~stdout_substring result =
  let ok = Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ stdout_substring ] result in
  if not ok then Fresh_process.report ~label result;
  ok

let run_parent routine_artifact_exe =
  (* 1. Registered defaults match the settings record. *)
  p "check_half_prec_constants_cutoff is registered as Float_number with default 16384.0"
    (match Utils.registered_config_default "check_half_prec_constants_cutoff" with
    | Some (Utils.Float_number, "16384.0") -> true
    | _ -> false);
  p "print_decimals_precision is registered as Integer with default 2"
    (match Utils.registered_config_default "print_decimals_precision" with
    | Some (Utils.Integer, "2") -> true
    | _ -> false);
  p "every registered startup key resolves from its built-in default in a clean child process"
    (succeeded_with ~label:"eager-defaults" ~stdout_substring:"EAGER_DEFAULTS_OK:"
       (run_probe [ "--probe"; "eager-defaults"; "--ocannl_no_config_file=true" ]));

  (* 2. Default and empty env var refuse the large fp16 constant; inf disables the check. *)
  p "default check_half_prec_constants_cutoff refuses a large fp16 constant"
    (succeeded_with ~label:"default" ~stdout_substring:"REFUSED_FP16"
       (run_probe [ "--probe"; "lower-large-fp16" ]));
  p "empty OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF counts as unset and still refuses"
    (succeeded_with ~label:"empty-env" ~stdout_substring:"REFUSED_FP16"
       (run_probe
          ~extra_env:[ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=" ]
          [ "--probe"; "lower-large-fp16" ]));
  p_all "check_half_prec_constants_cutoff=inf disables the check and admits the large fp16 constant"
    [
      ("env-inf", [ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=inf" ], []);
      ("cmdline-inf", [], [ "--ocannl_check_half_prec_constants_cutoff=inf" ]);
    ]
    ~f:(fun (label, extra_env, extra_args) ->
      succeeded_with ~label ~stdout_substring:"ADMITTED"
        (run_probe ~extra_env ("--probe" :: "lower-large-fp16" :: extra_args)));
  p "assigning Utils.settings.check_half_prec_constants_cutoff <- None in process admits it"
    (let saved = Utils.settings.check_half_prec_constants_cutoff in
     Exn.protect
       ~finally:(fun () -> Utils.settings.check_half_prec_constants_cutoff <- saved)
       ~f:(fun () ->
         Utils.settings.check_half_prec_constants_cutoff <- None;
         match lower_large_fp16_constant () with () -> true | exception _ -> false));

  (* 3. Malformed check_half_prec_constants_cutoff is refused at startup with the full message. *)
  p_all "malformed check_half_prec_constants_cutoff is refused at startup naming the key and value"
    [
      ("env-comma", "16384,0", [ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=16384,0" ], []);
      ("env-abc", "abc", [ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=abc" ], []);
      ("env-nan", "nan", [ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=nan" ], []);
      ("env-spaces", "   ", [ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=   " ], []);
      ("cmdline-comma", "16384,0", [], [ "--ocannl_check_half_prec_constants_cutoff=16384,0" ]);
      ("cmdline-empty", "", [], [ "--ocannl_check_half_prec_constants_cutoff=" ]);
    ]
    ~f:(fun (label, value, extra_env, extra_args) ->
      refused_at_startup ~label ~key:"check_half_prec_constants_cutoff" ~value ~expected:"a number"
        (run_probe ~extra_env ("--probe" :: "lower-large-fp16" :: extra_args)));

  (* 4. A standalone tool linking arrayjit.utils surfaces the full startup refusal message. *)
  p "tools/routine_artifact.exe succeeds under clean env (control)"
    (let ((_, stdout, _) as result) =
       run_probe ~exe:routine_artifact_exe [ "--routine"; "hccr_probe"; "--ext"; ".c" ]
     in
     let ok =
       Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ "hccr_probe.c" ] result
       && not (String.is_empty (String.strip stdout))
     in
     if not ok then Fresh_process.report ~label:"routine_artifact-clean" result;
     ok);
  p
    "tools/routine_artifact.exe refuses OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=16384,0 with full \
     message"
    (refused_at_startup ~label:"routine_artifact-comma" ~key:"check_half_prec_constants_cutoff"
       ~value:"16384,0" ~expected:"a number"
       (run_probe ~exe:routine_artifact_exe
          ~extra_env:[ "OCANNL_CHECK_HALF_PREC_CONSTANTS_CUTOFF=16384,0" ]
          [ "--routine"; "hccr_probe"; "--ext"; ".c" ]));

  (* 5. Sibling startup settings print_decimals_precision and fixed_state_for_init use the same
     Invalid_config_value shape. *)
  p_all "malformed print_decimals_precision and fixed_state_for_init are refused naming the key"
    [
      ("prec-abc", "print_decimals_precision", "abc", [ "OCANNL_PRINT_DECIMALS_PRECISION=abc" ], []);
      ( "prec-cmdline-empty",
        "print_decimals_precision",
        "",
        [],
        [ "--ocannl_print_decimals_precision=" ] );
      ("seed-abc", "fixed_state_for_init", "abc", [ "OCANNL_FIXED_STATE_FOR_INIT=abc" ], []);
      ("seed-spaces", "fixed_state_for_init", "   ", [ "OCANNL_FIXED_STATE_FOR_INIT=   " ], []);
    ]
    ~f:(fun (label, key, value, extra_env, extra_args) ->
      refused_at_startup ~label ~key ~value ~expected:"an integer"
        (run_probe ~extra_env ("--probe" :: "dump-settings" :: extra_args)));
  p_all "valid print_decimals_precision and fixed_state_for_init (and empty seed) still work"
    [
      ( "stripped-ints",
        [ "OCANNL_PRINT_DECIMALS_PRECISION= 4 "; "OCANNL_FIXED_STATE_FOR_INIT= 7 " ],
        [],
        "prec=4 seed=7" );
      ("cmdline-empty-seed", [], [ "--ocannl_fixed_state_for_init=" ], "prec=2 seed=none");
    ]
    ~f:(fun (label, extra_env, extra_args, expected_out) ->
      succeeded_with ~label ~stdout_substring:expected_out
        (run_probe ~extra_env ("--probe" :: "dump-settings" :: extra_args)))

let () =
  let argv = Stdlib.Sys.argv in
  if Array.length argv >= 3 && String.equal argv.(1) "--probe" then run_child argv.(2)
  else if Array.length argv < 2 then (
    eprintf "usage: %s <routine_artifact.exe>\n%!" argv.(0);
    Stdlib.exit 2)
  else run_parent argv.(1)
