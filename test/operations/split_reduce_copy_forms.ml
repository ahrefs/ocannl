(* gh-ocannl-2851: [Split_reduce] refuses a top-level statement holding more than one reachable copy
   of its reduction loop up front, before anything is minted — leaving the caller's placements table
   and traced store unchanged and consuming no process-wide tile id (following
   [schedule_refusal_mints]'s bracketing check).

   Two multi-copy shapes live here: - Static + scatter copies inside one enclosing loop: a
   materializing [Unroll] of an enclosing loop followed by guard folding can leave a static
   accumulation beside a scatter over the same reduction symbol. Previously [rewrite_loop] visited
   both copies, minted partials for each, and kept only the last visited copy's combine (and scatter
   zeroing), silently dropping the other copy's partials. - Statement-level + [Local_scope]-nested
   copies inside one statement: [find_loop ~in_scopes:false] locates the statement via the
   statement-level copy, while [rewrite_loop] descends into scalar [Local_scope] bodies too — so the
   copy count must use [find_loops]'s default [~in_scopes:true] to refuse before either copy is
   rewritten. *)

open Base
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome
open Verdict.Claims

let is_tile (tn : Tn.t) = Test_utils.Node_lookup.in_namespace tn Sched.tile_namespace

let snapshot (opt : LL.optimized) =
  ( Sexp.to_string (Tn.Placements.sexp_of_open_ opt.LL.optimize_ctx.placements),
    Map.keys opt.LL.traced_store
    |> List.map ~f:(fun (tn : Tn.t) ->
        Test_utils.Node_lookup.namespace tn ^ "/" ^ Int.to_string tn.Tn.id)
    |> List.sort ~compare:String.compare )

let tiles (opt : LL.optimized) = Map.keys opt.LL.traced_store |> List.filter ~f:is_tile

(* A single-copy reduction program and its [Split_reduce] op, prepared ahead of the refusal it
   brackets so optimization cannot shift the process-wide tile-id counter inside the bracket. *)
let single_copy_split ~first_id name =
  let open Ll_test in
  let node = node_factory ~first_id ~dims:[| 4; 3 |] () in
  let target = node (name ^ "_target") in
  let x = node ~dims:[| 4; 8 |] (name ^ "_x") in
  let i = sym () and k = sym () in
  let opt =
    optimize ~materialized:[ target; x ] ~name
      (loop_n i 4
         (loop_n k 8
            (set target
               [| iter i; fixed 0 |]
               (add_own (get target [| iter i; fixed 0 |]) (get x [| iter i; iter k |])))))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  (opt, op)

let minted_tile_id (opt, op) =
  let before = tiles opt in
  match
    List.filter
      (tiles (Sched.or_raise_transform (Sched.apply_classified [ op ] opt)))
      ~f:(fun tn -> not (List.mem before tn ~equal:Tn.equal))
  with
  | [ tile ] -> Some tile.Tn.id
  | _ -> None

let refuses_cleanly ~what ~bracket_id (opt : LL.optimized) op =
  let first = single_copy_split ~first_id:bracket_id (what ^ "_before")
  and second = single_copy_split ~first_id:(bracket_id + 10) (what ^ "_after") in
  let before_id = minted_tile_id first in
  let before = snapshot opt in
  let refusal =
    match Sched.apply_classified [ op ] opt with
    | Error (Outcome.Illegal_schedule { check; detail }) -> Some (check, detail)
    | Ok _ | Error _ -> None
  in
  let after = snapshot opt in
  let after_id = minted_tile_id second in
  p
    (what ^ ": refused as Illegal_schedule naming copy count and remedy")
    (Option.exists refusal ~f:(fun (check, d) ->
         String.equal check "Schedule.apply"
         && String.is_substring d ~substring:"2 copies"
         && String.is_substring d
              ~substring:"apply Split_reduce before materializing Unroll or Partition"));
  p (what ^ ": the placements table is unchanged") (String.equal (fst before) (fst after));
  p (what ^ ": the traced store is unchanged") (List.equal String.equal (snd before) (snd after));
  p
    (what ^ ": no tile id was consumed")
    (match (before_id, after_id) with Some a, Some b -> b = a + 1 | _ -> false);
  (* Keep legality/hoist probes outside the tile-id bracket: persistence protects the caller's
     placements, not the process-wide tile counter if a probe were ever to mint. *)
  p
    (what ^ ": op_legality reports Op_illegal")
    (match Sched.op_legality opt op with Sched.Op_illegal _ -> true | _ -> false);
  p_empty
    (what ^ ": split_reduce_hoist returns empty")
    ~over:(Ll_test.loop_sites opt.LL.llc) (Sched.split_reduce_hoist opt op)

(* Case 1: static copy followed by scatter copy inside one enclosing loop. *)
let () =
  let open Ll_test in
  let node = node_factory ~first_id:27410 ~dims:[| 4; 3 |] () in
  let target = node "srcf_target" in
  let x = node ~dims:[| 4; 8 |] "srcf_x" in
  let g = node ~dims:[| 8 |] "srcf_g" in
  let ids = node_factory ~prec:Ir.Ops.uint32 ~first_id:27420 ~dims:[| 8 |] () "srcf_ids" in
  (* The copies share their loop symbol, as a materializing [Unroll]'s copies do. [optimize] refuses
     that at its entry, and a [Set_dynamic] too (a scatter reaches it lowered), so [raw] -- the same
     nodes read by static accumulations, a symbol per loop -- builds the record, and the
     shared-symbol program replaces its code. *)
  let i = sym () and k = sym () and k' = sym () in
  let static_copy k =
    loop_n k 8
      (set target
         [| iter i; fixed 0 |]
         (add_own (get target [| iter i; fixed 0 |]) (get x [| iter i; iter k |])))
  in
  let scatter_copy k =
    let cell = [| iter i; fixed 0 |] and dyn_value = (get ids [| iter k |], Ir.Ops.uint32) in
    loop_n k 8
      (scatter ~tn:target ~idcs:cell ~dyn_axis:1 ~dyn_value
         (add_own (gather ~tn:target ~idcs:cell ~dyn_axis:1 ~dyn_value) (get g [| iter k |])))
  in
  let raw =
    loop_n i 4
      (LL.unflat_lines
         [
           static_copy k;
           loop_n k' 8
             (set target
                [| iter i; fixed 0 |]
                (add_own
                   (get target [| iter i; fixed 0 |])
                   (add_own (get g [| iter k' |]) (get ids [| iter k' |]))));
         ])
  in
  let opt =
    optimize_scoped
      ~requests:[ (target, Materialize); (x, Materialize); (g, Materialize); (ids, Materialize) ]
      ~name:"srcf_copies" ~raw
      (loop_n i 4 (LL.unflat_lines [ static_copy k; scatter_copy k ]))
  in
  p "static + scatter program holds two copies of the reduction loop"
    (count_loops ~in_scopes:false k opt.LL.llc = 2);
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"static + scatter" ~bracket_id:27430 opt op

(* Case 2: one statement-level copy and one [Local_scope]-nested copy inside the same statement. *)
let () =
  let open Ll_test in
  let node = node_factory ~first_id:27460 ~dims:[| 4; 3 |] () in
  let target = node "srcf_mixed_target" in
  let sink = node ~dims:[| 4 |] "srcf_mixed_sink" in
  let x = node ~dims:[| 4; 8 |] "srcf_mixed_x" in
  let tmp = node ~dims:[| 1 |] "srcf_mixed_tmp" in
  let i = sym () and k = sym () and k' = sym () in
  let id = LL.get_scope tmp in
  let static_copy k =
    loop_n k 8
      (set target
         [| iter i; fixed 0 |]
         (add_own (get target [| iter i; fixed 0 |]) (get x [| iter i; iter k |])))
  in
  let scope_copy k =
    set sink
      [| iter i |]
      (scope_of id
         (seq
            (LL.Set_local (id, c 0.))
            (loop_n k 8 (LL.Set_local (id, add_own (LL.Get_local id) (get x [| iter i; iter k |]))))))
  in
  let raw =
    loop_n i 4
      (LL.unflat_lines
         [
           static_copy k;
           loop_n k' 8
             (set sink [| iter i |] (add_own (get sink [| iter i |]) (get x [| iter i; iter k' |])));
         ])
  in
  let opt =
    optimize_scoped
      ~requests:
        [ (target, Materialize); (sink, Materialize); (x, Materialize); (tmp, Require_virtual) ]
      ~name:"srcf_mixed" ~raw
      (loop_n i 4 (LL.unflat_lines [ static_copy k; scope_copy k ]))
  in
  p "mixed program holds one statement-level copy and two reachable copies of the reduction loop"
    (count_loops ~in_scopes:false k opt.LL.llc = 1 && count_loops ~in_scopes:true k opt.LL.llc = 2);
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"statement + scope" ~bracket_id:27470 opt op
