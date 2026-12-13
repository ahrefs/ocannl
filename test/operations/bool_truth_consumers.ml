(* A comparison's truth inlined into each arithmetic consumer, at every scalar precision, on the
   running backend.

   The C-family dialects spell a comparison as a C/C++ [bool] expression, and a consumer that
   receives the comparison inlined sees that [bool] rather than a value of the node's type. That
   seam broke one consumer per issue: [fmax(bool, bool)] on Metal (gh-ocannl-2729), and
   [__hmax(bool, bool)] at half / bfloat16 plus [fmax(bool, bool)] at double on CUDA and HIP
   (gh-ocannl-2808, pinned by [cmp_into_max_min]). This test probes the seam as a whole: [Add],
   [Mul] and [Max] over two inlined comparisons, and a comparison inlined as a [Where] condition,
   across [Ir.Ops.scalar_precs], the integer precisions (whose [Max] calls the [ocannl_max]
   templates on Metal, CUDA and HIP) and fp8 included. The rows guard silent defects as well as
   rejected kernels: without gh-ocannl-2808's conversion, CUDA computed the half / bfloat16 [Add]
   row wrong rather than rejecting it.

   Each consumer builds its own comparisons, so every comparison has exactly one consumer and is
   virtual (the inlined form the seam is about); the "is virtual" claims keep it so. The rows tell
   the comparisons apart: with a = [1; 2; 3; 4], b = [2; 2; 1; 5], c = [0; 3; 0; 5], [a < b] = [1;
   0; 0; 1], [a < c] = [0; 1; 0; 1], [a <= b] = [1; 1; 0; 1] and [c <= a] = [1; 0; 1; 0]. The [Add]
   row holds a [2], which a truth combined as a [bool] (an [||]) would clip to [1]; [Max]'s operands
   take all four truth pairs, so its last lane tells it from [Add]; [Where]'s row differs from its
   swapped branches'. Every value is a small integer exact at every precision. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Tn = Ir.Tnode

(* The [%op] DSL has no binary pointwise [Max]; [%cd] spells the assignment directly. *)
let%cd max_asn ~t ~t1 ~t2 ~projections = v =: max v1 v2
let no_grad ~t:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ = Ir.Assignments.empty_comp

let pointwise_max =
  Tensor.binop ~op_label:"max" ~compose_op:Shape.Pointwise_bin ~op_asn:max_asn ~grad_asn:no_grad
    ~grad_spec:Tensor.Prohibit_grad

let base_ctx = Context.auto ()
let backend_name = String.lowercase (Context.backend_name base_ctx)
let supports_f64 = (Context.codegen_capabilities base_ctx).supports_f64
let f64_leg = Verdict.leg ~when_:supports_f64 ~on:backend_name ()
let () = Stdio.eprintf "bool_truth_consumers: backend %s (not part of the golden)\n%!" backend_name

(* A consumer: its label, the comparisons it builds from [a], [b], [c], the result over them, and
   the expected values. *)
type consumer = {
  what : string;
  build : Tensor.t -> Tensor.t -> Tensor.t -> Tensor.t list * Tensor.t;
  expected : float array;
}

let consumers =
  [
    {
      what = "add (a < b) (a <= b)";
      build =
        (fun a b _c ->
          let%op lt_ab = a < b in
          let%op le_ab = a <= b in
          let%op sum = lt_ab + le_ab in
          ([ lt_ab; le_ab ], sum));
      expected = [| 2.; 1.; 0.; 2. |];
    };
    {
      what = "mul (a <= b) (c <= a)";
      build =
        (fun a b c ->
          let%op le_ab = a <= b in
          let%op le_ca = c <= a in
          let%op prod = le_ab *. le_ca in
          ([ le_ab; le_ca ], prod));
      expected = [| 1.; 0.; 0.; 0. |];
    };
    {
      what = "max (a < b) (a < c)";
      build =
        (fun a b c ->
          let%op lt_ab = a < b in
          let%op lt_ac = a < c in
          ([ lt_ab; lt_ac ], pointwise_max lt_ab lt_ac ()));
      expected = [| 1.; 1.; 0.; 1. |];
    };
    {
      what = "where (a < b) a c";
      build =
        (fun a b c ->
          let%op lt_ab = a < b in
          let%op sel = where lt_ab a c in
          ([ lt_ab ], sel));
      expected = [| 1.; 3.; 0.; 4. |];
    };
  ]

let () =
  let ctx = ref base_ctx in
  List.iter Ir.Ops.scalar_precs ~f:(fun prec ->
      let name = Ir.Ops.prec_string prec in
      (* Double is the one precision a backend may lack; every other claim holds everywhere. *)
      let claim label make =
        if Ir.Ops.equal_prec prec Ir.Ops.double then Verdict.in_leg ~leg:f64_leg label make
        else make label
      in
      List.iter consumers ~f:(fun { what; build; expected } ->
          (* A probe: a consumer that fails to compile at one precision must not hide the rest. *)
          Verdict.case (Printf.sprintf "%s: %s" name what) @@ fun () ->
          let run =
            lazy
              (let a =
                 TDSL.ndarray ~prec [| 1.; 2.; 3.; 4. |] ~label:[ "a" ] ~output_dims:[ 4 ] ()
               in
               let b =
                 TDSL.ndarray ~prec [| 2.; 2.; 1.; 5. |] ~label:[ "b" ] ~output_dims:[ 4 ] ()
               in
               let c =
                 TDSL.ndarray ~prec [| 0.; 3.; 0.; 5. |] ~label:[ "c" ] ~output_dims:[ 4 ] ()
               in
               let comparisons, result = build a b c in
               List.iter (result :: comparisons) ~f:(fun t -> Tn.update_prec t.Tensor.value prec);
               ctx := Train.forward_once !ctx result;
               let placements = Context.placements !ctx in
               ( List.map comparisons ~f:(fun t ->
                     Tn.Placements.known_virtual placements t.Tensor.value),
                 Context.get_values !ctx result.Tensor.value ))
          in
          claim (Printf.sprintf "%s: %s: comparisons are virtual" name what) (fun label ->
              let virtual_flags, _ = Lazy.force run in
              p_all label virtual_flags ~f:Fn.id);
          claim
            (Printf.sprintf "%s: %s is [%s]" name what
               (String.concat ~sep:"; "
                  (Array.to_list (Array.map expected ~f:(fun v -> Int.to_string (Float.to_int v))))))
            (fun label ->
              let _, got = Lazy.force run in
              if not (Array.equal Float.equal got expected) then
                Stdio.eprintf "%s: got [%s] (not part of the golden)\n%!" label
                  (String.concat_array ~sep:"; " (Array.map got ~f:Float.to_string));
              p_all2 label got expected ~f:Float.equal)))
