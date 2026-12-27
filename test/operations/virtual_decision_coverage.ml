(* gh-ocannl-805: the assertion at the [virtual_llc] / cleanup boundary.

   The broken shape cannot be produced by the complete optimizer today -- that is the invariant the
   assertion protects -- so the negative control honestly injects hand-built IR into the exposed
   seam validator with a fresh placement table. The positive control sends the same read through
   [Ll_test.optimize], proving the normal analysis + virtualization path decides it and reaches
   cleanup without tripping the seam. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
open Verdict.Claims

let () =
  let node = Ll_test.node_factory ~first_id:10600 ~dims:[| 1 |] () in
  let source = node "vdc_source" in
  let candidate = node "vdc_candidate" in
  let output = node "vdc_output" in
  let requests = Ll_test.stored output in
  (* Setter first, reader second: without the seam, cleanup can commit [candidate] Virtual and drop
     its setter before its read asks for Never_virtual -- the order-dependent collision #805 is
     about. The source read also proves the positive path checks inside the inlined scope body. *)
  let program =
    Ll_test.seq
      (Ll_test.set_at candidate (Ll_test.fixed 0) (Ll_test.get source [| Ll_test.fixed 0 |]))
      (Ll_test.set_at output (Ll_test.fixed 0) (Ll_test.get candidate [| Ll_test.fixed 0 |]))
  in

  let undecided_ctx = Ll_test.admit ~requests (LL.empty_optimize_ctx ()) in
  let rejection =
    match LL.validate_virtualization_decision_coverage undecided_ctx.LL.placements program with
    | () -> None
    | exception Invalid_argument msg -> Some msg
  in
  p "the seam rejects a surviving read with no virtualization decision" (Option.is_some rejection);
  let says substring =
    Option.value_map rejection ~default:false ~f:(String.is_substring ~substring)
  in
  p "the seam refusal names the pass boundary" (says "virtual_llc decision-coverage seam");
  p "the seam refusal names the undecided node"
    (Option.exists rejection
       ~f:
         (String.is_substring
            ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name candidate))));
  p "the seam refusal states the missing decision" (says "no virtualization decision");
  p "the seam refusal states which reads carry the obligation" (says "Get / Get_dynamic");

  let optimized = Ll_test.optimize ~requests ~materialized:[ output ] ~name:"vdc_normal" program in
  p "normal optimization virtualizes the producer" (Ll_test.known_virtual optimized candidate);
  p "normal optimization replaces the candidate read" (Ll_test.count_get optimized candidate = 0);
  p "normal optimization decides the source read nested in the inlined body"
    (Ll_test.known_non_virtual optimized source && Ll_test.count_get optimized source = 1);

  (* Before cleanup, the candidate already has a virtual decision and its setter is gone. Inject the
     surviving read at the post-virtualization boundary. *)
  let committed =
    Ll_test.admit ~requests:(Ll_test.inlined candidate @ requests) (LL.empty_optimize_ctx ())
  in
  let placement = Tn.Placements.debug committed.placements candidate in
  let residual =
    Ll_test.set_at output (Ll_test.fixed 0) (Ll_test.get candidate [| Ll_test.fixed 0 |])
  in
  let named_refusal =
    match
      LL.post_virtualization_pipeline committed.placements
        (Map.empty (module Tn))
        ~input_scopes:(Set.empty (module LL.Scope_id))
        ~static_indices:[] residual
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"survived inlining"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name candidate))
        && String.is_substring msg ~substring:placement
  in
  p "cleanup names the surviving virtual read and its placement" named_refusal
