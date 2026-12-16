(* gh-ocannl-2623: malformed tuner settings fail one way -- [Utils.Invalid_config_value] naming the
   key and, for mode keys, the accepted modes.

   Each probe runs in a fresh child process with a typo stated on its command line and any ambient
   [OCANNL_*] variables stripped from the child's environment, so every test exercises the real
   startup configuration walk and the real read site: - [tune_flip_ordering] through
   [Autotune.placement_surface] (and through [Autotune.model_default] when
   [model_default_placements=1]); - [model_default_placements] through [Autotune.model_default]; -
   [tune_inline_flips] through [Train.tune_placements]; - [autotune_timing] through [Autotune.tune]
   and [Ir.Schedule_cache.objective_tag].

   Explicit-override probes confirm that passing [?timing], [?ordering] or [?inline_flips] does not
   read the corresponding ambient setting, so an unparsable value there does not break callers that
   pinned their own choice. Positive-control probes confirm that valid spellings (including case-
   and space-insensitive ones) are still accepted. *)

open Base
open Stdio
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let n = 8

let make_problem () =
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "tcr_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "tcr_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let%op t2 = relu mc in
  (t2, Train.forward t2)

let read_state key =
  if List.exists (Utils.resolved_config ()) ~f:(fun r -> String.equal r.Utils.key key) then "read"
  else "unread"

let describe_surface (s : Autotune.placement_surface) =
  match (s.ps_ordering, s.ps_profit) with
  | `Cost, None -> "cost"
  | `Enablement, None -> "enablement"
  | `Enablement, Some _ -> "profitable"
  | `Cost, Some _ -> "profitable->cost"

let run_probe_action f =
  match f () with
  | label ->
      printf "OK:%s\n%!" label;
      Stdlib.exit 0
  | exception (Utils.Invalid_config_value { key; value; expected } as exn) ->
      eprintf "INVALID_CONFIG key=%s value=%S expected=%s printed=%s\n%!" key value expected
        (Exn.to_string exn);
      Stdlib.exit 10
  | exception exn ->
      eprintf "OTHER_EXN %s\n%!" (Exn.to_string exn);
      Stdlib.exit 11

let run_child mode =
  match mode with
  | "flip-ordering" ->
      run_probe_action (fun () ->
          let _, comp = make_problem () in
          let s = Autotune.placement_surface (Context.cpu ()) comp Ir.Indexing.Empty in
          describe_surface s)
  | "flip-ordering-override" ->
      run_probe_action (fun () ->
          let _, comp = make_problem () in
          let s =
            Autotune.placement_surface ~ordering:`Cost (Context.cpu ()) comp Ir.Indexing.Empty
          in
          Printf.sprintf "%s %s" (describe_surface s) (read_state "tune_flip_ordering"))
  | "model-default-placements" ->
      run_probe_action (fun () ->
          let _, comp = make_problem () in
          let ctx, _routine = Autotune.model_default (Context.cpu ()) comp Ir.Indexing.Empty in
          Context.release ctx;
          "compiled")
  | "tune-inline-flips" ->
      run_probe_action (fun () ->
          let t2, comp = make_problem () in
          let ctx, _routine =
            Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
              ~placement_store:false ~log:false ~progress:false (Context.cpu ()) t2 comp
              Ir.Indexing.Empty
          in
          Context.release ctx;
          "tuned")
  | "tune-inline-flips-override" ->
      run_probe_action (fun () ->
          let t2, comp = make_problem () in
          let ctx, _routine =
            Train.tune_placements ~inline_flips:0 ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
              ~placement_store:false ~log:false ~progress:false (Context.cpu ()) t2 comp
              Ir.Indexing.Empty
          in
          Context.release ctx;
          Printf.sprintf "tuned %s" (read_state "tune_inline_flips"))
  | "autotune-timing-tune" ->
      run_probe_action (fun () ->
          let _, comp = make_problem () in
          let ctx, _routine =
            Autotune.tune ~search:false ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
              (Context.cpu ()) comp Ir.Indexing.Empty
          in
          Context.release ctx;
          "tuned")
  | "autotune-timing-override" ->
      run_probe_action (fun () ->
          let _, comp = make_problem () in
          let ctx, _routine =
            Autotune.tune ~timing:Autotune.Isolated ~search:false ~beam_width:1 ~rounds:0 ~repeats:1
              ~cache_dir:"" (Context.cpu ()) comp Ir.Indexing.Empty
          in
          Context.release ctx;
          Printf.sprintf "tuned %s" (read_state "autotune_timing"))
  | "autotune-timing-cache" -> run_probe_action (fun () -> Ir.Schedule_cache.objective_tag ())
  | other ->
      eprintf "unknown probe mode: %s\n%!" other;
      Stdlib.exit 2

(* Strip ambient [OCANNL_*] variables so the child reads only the test's [ocannl_config] and the
   flags this probe passes explicitly. *)
let clean_env =
  Array.filter (Unix.environment ()) ~f:(fun binding ->
      not (String.is_prefix binding ~prefix:"OCANNL_"))

let run_probe mode extra_args = Fresh_process.run ~env:clean_env ("--probe" :: mode :: extra_args)

let refused_with ~label ~key ~expected_substrings result =
  let ok =
    Fresh_process.matches ~stream:`Stderr ~exit:10
      ~contains:(("INVALID_CONFIG key=" ^ key) :: ("ocannl_" ^ key) :: expected_substrings)
      result
  in
  if not ok then Fresh_process.report ~label result;
  ok

let succeeded_with ~label ~stdout_substring result =
  let ok = Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ stdout_substring ] result in
  if not ok then Fresh_process.report ~label result;
  ok

let run_parent () =
  (* 1. Malformed settings: each key set to a typo in a fresh process is refused with
     [Utils.Invalid_config_value] naming the key and, for modes, the accepted values. *)
  p "tune_flip_ordering=profit is refused with Invalid_config_value naming the key and modes"
    (refused_with ~label:"tune_flip_ordering=profit" ~key:"tune_flip_ordering"
       ~expected_substrings:[ "profitable"; "enablement"; "cost" ]
       (run_probe "flip-ordering" [ "--ocannl_tune_flip_ordering=profit" ]));
  p "model_default_placements=two is refused with Invalid_config_value naming the key"
    (refused_with ~label:"model_default_placements=two" ~key:"model_default_placements"
       ~expected_substrings:[ "an integer" ]
       (run_probe "model-default-placements"
          [ "--ocannl_model_peak_flops=1e12"; "--ocannl_model_default_placements=two" ]));
  p
    "model_default with model_default_placements=1 refuses tune_flip_ordering=profit with \
     Invalid_config_value"
    (refused_with ~label:"model_default+flip_ordering=profit" ~key:"tune_flip_ordering"
       ~expected_substrings:[ "profitable"; "enablement"; "cost" ]
       (run_probe "model-default-placements"
          [
            "--ocannl_model_peak_flops=1e12";
            "--ocannl_model_default_placements=1";
            "--ocannl_tune_flip_ordering=profit";
          ]));
  p "tune_inline_flips=two is refused with Invalid_config_value naming the key"
    (refused_with ~label:"tune_inline_flips=two" ~key:"tune_inline_flips"
       ~expected_substrings:[ "an integer" ]
       (run_probe "tune-inline-flips" [ "--ocannl_tune_inline_flips=two" ]));
  p
    "autotune_timing=batched at Autotune.tune is refused with Invalid_config_value naming the key \
     and modes"
    (refused_with ~label:"autotune_timing=batched (tune)" ~key:"autotune_timing"
       ~expected_substrings:[ "isolated"; "queued" ]
       (run_probe "autotune-timing-tune" [ "--ocannl_autotune_timing=batched" ]));
  p
    "autotune_timing=batched at Schedule_cache.objective_tag is refused with Invalid_config_value \
     naming the key and modes"
    (refused_with ~label:"autotune_timing=batched (objective_tag)" ~key:"autotune_timing"
       ~expected_substrings:[ "isolated"; "queued" ]
       (run_probe "autotune-timing-cache" [ "--ocannl_autotune_timing=batched" ]));
  (* 2. Explicit overrides: passing [?timing], [?ordering] or [?inline_flips] does not read the
     ambient key. *)
  p "Autotune.tune ~timing does not read ambient autotune_timing even when it is malformed"
    (succeeded_with ~label:"autotune-timing-override" ~stdout_substring:"OK:tuned unread"
       (run_probe "autotune-timing-override" [ "--ocannl_autotune_timing=batched" ]));
  p "Autotune.placement_surface ~ordering does not read ambient tune_flip_ordering when malformed"
    (succeeded_with ~label:"flip-ordering-override" ~stdout_substring:"OK:cost unread"
       (run_probe "flip-ordering-override" [ "--ocannl_tune_flip_ordering=profit" ]));
  p "Train.tune_placements ~inline_flips does not read ambient tune_inline_flips when malformed"
    (succeeded_with ~label:"tune-inline-flips-override" ~stdout_substring:"OK:tuned unread"
       (run_probe "tune-inline-flips-override" [ "--ocannl_tune_inline_flips=two" ]));
  (* 3. Positive controls: valid spellings (including surrounding spaces and case) succeed. *)
  p_all "tune_flip_ordering accepts profitable, enablement and cost (case- and space-insensitive)"
    [ ("profitable", "OK:profitable"); ("enablement", "OK:enablement"); (" COST ", "OK:cost") ]
    ~f:(fun (value, expected_out) ->
      succeeded_with ~label:("tune_flip_ordering=" ^ value) ~stdout_substring:expected_out
        (run_probe "flip-ordering" [ "--ocannl_tune_flip_ordering=" ^ value ]));
  p_all "autotune_timing accepts queued and isolated (case- and space-insensitive)"
    [ ("queued", "OK:queued"); (" ISOLATED ", "OK:isolated") ]
    ~f:(fun (value, expected_out) ->
      succeeded_with ~label:("autotune_timing=" ^ value) ~stdout_substring:expected_out
        (run_probe "autotune-timing-cache" [ "--ocannl_autotune_timing=" ^ value ]));
  p_all "model_default_placements accepts stripped integers" [ "0"; " 1 " ] ~f:(fun value ->
      succeeded_with
        ~label:("model_default_placements=" ^ value)
        ~stdout_substring:"OK:compiled"
        (run_probe "model-default-placements"
           [ "--ocannl_model_peak_flops=1e12"; "--ocannl_model_default_placements=" ^ value ]));
  p "tune_inline_flips accepts a stripped integer"
    (succeeded_with ~label:"tune_inline_flips= 0 " ~stdout_substring:"OK:tuned"
       (run_probe "tune-inline-flips" [ "--ocannl_tune_inline_flips= 0 " ]))

let () =
  let argv = Stdlib.Sys.argv in
  let probe_mode = ref None in
  for i = 1 to Array.length argv - 2 do
    if String.equal argv.(i) "--probe" then probe_mode := Some argv.(i + 1)
  done;
  match !probe_mode with Some mode -> run_child mode | None -> run_parent ()
