(* A comparison inlined straight into [Max] / [Min] at each float precision (gh-ocannl-2729).

   MSL spells a comparison as a C++ [bool] expression, and [fmax] / [fmin] have [float] and [half]
   overloads only, so [fmax(bool, bool)] -- what a virtualized comparison feeding [Max] rendered --
   was an ambiguous call Apple's compiler rejects. The comparison's value is a [0] / [1] at its
   node's precision, and the Metal backend now spells it at that type.

   CUDA and HIP still render the truth as a [bool], and their half and bfloat16 [Max] / [Min] call
   [__hmax] / [__hmin], which a [bool] operand reaches through more than one conversion: those two
   precisions are a leg closed there. Single precision calls [fmaxf] / [fminf] on every backend.

   The pairs are asymmetric, so the expected rows tell the comparisons apart: spelling [<] or [<=]
   as any other comparison, or swapping [Max] with [Min], changes a row, and each row holds both a
   [0] and a [1], so a constant result fails too. *)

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
           let c = TDSL.ndarray [| 0.; 3.; 0.; 0. |] ~label:[ "c" ] ~output_dims:[ 4 ] () in
           let%op lt_ab = a < b in
           let%op lt_ac = a < c in
           let%op le_ab = a <= b in
           let%op le_ca = c <= a in
           let mx = pointwise "max" max_asn lt_ab lt_ac () in
           let mn = pointwise "min" min_asn le_ab le_ca () in
           List.iter [ lt_ab; lt_ac; le_ab; le_ca; mx; mn ] ~f:(fun t ->
               Tn.update_prec t.Tensor.value prec);
           ctx := Train.forward_once !ctx mx;
           ctx := Train.forward_once !ctx mn;
           let placements = Context.placements !ctx in
           ( List.map [ lt_ab; lt_ac; le_ab; le_ca ] ~f:(fun t ->
                 Tn.Placements.known_virtual placements t.Tensor.value),
             Context.get_values !ctx mx.Tensor.value,
             Context.get_values !ctx mn.Tensor.value ))
      in
      (* Inlined, the comparison is the [fmax] / [fmin] operand itself: what the issue is about. *)
      List.iteri [ "a < b"; "a < c"; "a <= b"; "c <= a" ] ~f:(fun i what ->
          Verdict.in_leg ~leg (Printf.sprintf "%s: %s is virtual" name what) (fun label ->
              let virtual_flags, _, _ = Lazy.force comparisons in
              p label (List.nth_exn virtual_flags i)));
      (* a = [1; 2; 3; 4], b = [2; 2; 1; 4], c = [0; 3; 0; 0]: [a < b] = [1; 0; 0; 0], [a < c] = [0;
         1; 0; 0], [a <= b] = [1; 1; 0; 1], [c <= a] = [1; 0; 1; 1]. *)
      Verdict.in_leg ~leg (name ^ ": max (a < b) (a < c) is [1; 1; 0; 0]") (fun label ->
          let _, got, _ = Lazy.force comparisons in
          p_all2 label got [| 1.; 1.; 0.; 0. |] ~f:Float.equal);
      Verdict.in_leg ~leg (name ^ ": min (a <= b) (c <= a) is [1; 0; 0; 1]") (fun label ->
          let _, _, got = Lazy.force comparisons in
          p_all2 label got [| 1.; 0.; 0.; 1. |] ~f:Float.equal))
