(* Pin that [Autotune.model_explain] validates its envelope settings ([model_peak_flops] /
   [model_peak_memory_bandwidth]) BEFORE asking for a routine name or lowering the program
   (follow-up from lukstafi/ocannl-staging#2804, row G12).

   Note: [model_peak_flops] is a process-lifetime [Ranking_override] lazy, so forcing it with a
   malformed value belongs in its own test executable. *)

open Base
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments
open Verdict.Claims

let () =
  let n = 8 in
  let av =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:1. ~stride:0.5)
  in
  let bv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:1. ~stride:0.25)
  in
  let a = TDSL.ndarray av ~label:[ "ameo_a" ] ~output_dims:[ n; n ] () in
  let b = TDSL.ndarray bv ~label:[ "ameo_b" ] ~output_dims:[ n; n ] () in
  let%op c = a + b in
  (* A real computation with no [Block_comment] wrapper, so lowering without [~name] would raise
     [Invalid_argument] from [Assignments.get_name_exn] if it ran before envelope validation. *)
  let nameless =
    Tensor.consume_forward_code c
    |> Ir.Assignments.with_requests [ (c.Tensor.value, Ir.Tnode.Materialize) ]
  in
  p "setup: computation carries no derivable name"
    (match Asgns.get_name_exn nameless.Asgns.asgns with
    | _ -> false
    | exception Invalid_argument _ -> true);

  let program_name_calls = ref 0
  and lowered_for_decisions_calls = ref 0
  and lowered_transform_input_calls = ref 0 in
  let module Counting_driver : module type of Autotune.Context_driver = struct
    include Autotune.Context_driver

    let program_name prog =
      Int.incr program_name_calls;
      Autotune.Context_driver.program_name prog

    let lowered_for_decisions ?name ?requests ?decisions ?facts ?limits ?accum_prec ctx comp
        bindings =
      Int.incr lowered_for_decisions_calls;
      Autotune.Context_driver.lowered_for_decisions ?name ?requests ?decisions ?facts ?limits
        ?accum_prec ctx comp bindings

    let lowered_transform_input opt =
      Int.incr lowered_transform_input_calls;
      Autotune.Context_driver.lowered_transform_input opt
  end
  in
  let module Wrapped = Autotune.Make (Counting_driver) in
  let ctx = Context.cpu () in
  let raised_malformed_setting f =
    Utils.with_stated_config
      [ ("model_peak_flops", "not-a-float") ]
      (fun () ->
        match f () with
        | _ -> false
        | exception Utils.Invalid_config_value { key; _ } -> String.equal key "model_peak_flops"
        | exception _ -> false)
  in
  let wrapped_refused =
    raised_malformed_setting (fun () -> Wrapped.model_explain ctx nameless Ir.Indexing.Empty)
  in
  p "Wrapped.model_explain rejects malformed model_peak_flops with Invalid_config_value"
    wrapped_refused;
  p "Wrapped.model_explain never called D.program_name before validating settings"
    (!program_name_calls = 0);
  p "Wrapped.model_explain never called D.lowered_for_decisions before validating settings"
    (!lowered_for_decisions_calls = 0);
  p "Wrapped.model_explain never called D.lowered_transform_input before validating settings"
    (!lowered_transform_input_calls = 0);

  let direct_refused =
    raised_malformed_setting (fun () -> Autotune.model_explain ctx nameless Ir.Indexing.Empty)
  in
  p "Autotune.model_explain rejects malformed model_peak_flops on nameless comp before lowering"
    direct_refused;
  Context.release ctx
