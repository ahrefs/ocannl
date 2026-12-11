(* A comparison inlined straight into [Max] / [Min] at each float precision (gh-ocannl-2729).

   MSL spells a comparison as a C++ [bool] expression, and [fmax] / [fmin] have [float] and [half]
   overloads only, so [fmax(bool, bool)] -- what a virtualized comparison feeding [Max] rendered --
   was an ambiguous call Apple's compiler rejects. The comparison's value is a [0] / [1] at its
   node's precision, and the Metal backend now spells it at that type.

   CUDA and HIP still render the truth as a [bool], and their half and bfloat16 [Max] / [Min] call
   [__hmax] / [__hmin], which a [bool] operand reaches through more than one conversion: those two
   precisions are a leg closed there. Single precision calls [fmaxf] / [fminf] on every backend.

   The operands differ per element so that each result row has both a [0] and a [1]: a constant
   result could not tell a wrong comparison from a right one. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Tn = Ir.Tnode

(* The [%op] DSL has no binary pointwise [Max] / [Min]; [%cd] spells the assignment directly. *)
let%cd max_asn ~t ~t1 ~t2 ~projections = v =: max v1 v2
let%cd min_asn ~t ~t1 ~t2 ~projections = v =: min v1 v2
let no_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp

let pointwise op_label op_asn =
  Tensor.binop ~op_label ~compose_op:Shape.Pointwise_bin ~op_asn ~grad_asn:no_grad
    ~grad_spec:Tensor.Prohibit_grad

let base_ctx = Context.auto ()
let backend_name = String.lowercase (Context.backend_name base_ctx)
let bool_truth_backend = List.mem [ "cuda"; "hip" ] backend_name ~equal:String.equal

let () =
  let ctx = ref base_ctx in
  List.iter [ Ir.Ops.single; Ir.Ops.half; Ir.Ops.bfloat16 ] ~f:(fun prec ->
      let name = Ir.Ops.prec_string prec in
      let leg =
        Verdict.leg
          ~when_:(Ir.Ops.equal_prec prec Ir.Ops.single || not bool_truth_backend)
          ~on:"cuda and hip, whose __hmax / __hmin of a bool truth is ambiguous" ()
      in
      let comparisons =
        lazy
          (let a = TDSL.ndarray [| 1.; 2.; 3.; 4. |] ~label:[ "a" ] ~output_dims:[ 4 ] () in
           let b = TDSL.ndarray [| 2.; 2.; 1.; 4. |] ~label:[ "b" ] ~output_dims:[ 4 ] () in
           let%op lt = a < b in
           let%op gt = b < a in
           let%op le = a <= b in
           let%op ge = b <= a in
           let mx = pointwise "max" max_asn lt gt () in
           let mn = pointwise "min" min_asn le ge () in
           List.iter [ lt; gt; le; ge; mx; mn ] ~f:(fun t -> Tn.update_prec t.Tensor.value prec);
           ctx := Train.forward_once !ctx mx;
           ctx := Train.forward_once !ctx mn;
           let placements = Context.placements !ctx in
           ( List.map [ lt; gt; le; ge ] ~f:(fun t ->
                 Tn.Placements.known_virtual placements t.Tensor.value),
             Context.get_values !ctx mx.Tensor.value,
             Context.get_values !ctx mn.Tensor.value ))
      in
      (* Inlined, the comparison is the [fmax] / [fmin] operand itself: what the issue is about. *)
      List.iteri [ "a < b"; "b < a"; "a <= b"; "b <= a" ] ~f:(fun i what ->
          Verdict.in_leg ~leg (Printf.sprintf "%s: %s is virtual" name what) (fun label ->
              let virtual_flags, _, _ = Lazy.force comparisons in
              p label (List.nth_exn virtual_flags i)));
      (* [max (a < b) (b < a)] is [a <> b]; [min (a <= b) (b <= a)] is [a = b]. *)
      Verdict.in_leg ~leg (name ^ ": max (a < b) (b < a) is a <> b") (fun label ->
          let _, got, _ = Lazy.force comparisons in
          p_all2 label got [| 1.; 0.; 1.; 0. |] ~f:Float.equal);
      Verdict.in_leg ~leg (name ^ ": min (a <= b) (b <= a) is a = b") (fun label ->
          let _, _, got = Lazy.force comparisons in
          p_all2 label got [| 0.; 1.; 0.; 1. |] ~f:Float.equal))
