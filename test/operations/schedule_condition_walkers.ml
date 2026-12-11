(* gh-ocannl-2721: four read-only walkers of [Schedule] -- [refresh_scopes]' scope collection,
   [written_nodes], [Privatize]'s [bound_inside] and [Tensorize]'s [touches_outside_tile] -- once
   entered an [If]'s body but not its condition, and [touches_outside_tile] also stopped at a
   [Get_dynamic] of another node without reading its [dyn_value]. Each walker now folds the children
   [Low_level.fold_stmt_children] / [exists_stmt_children] fold. One case per walker, each with the
   condition or [dyn_value] the walker must see.

   [refresh_scopes], through a materializing [Unroll]: a pure [Local_scope] in the condition of the
   unrolled body's guard. Each copy needs a scope id of its own, as the copies' body scopes get; on
   the base the two copies shared the condition's id.

   [written_nodes], called directly: a scope body in a condition writing a node. Unreachable through
   a schedule (scope purity, gh-ocannl-584 and gh-ocannl-2314, keeps tensor writes out of every
   scope body, so no scalar position holds one), so the case pins the walker itself.

   [Privatize]'s [bound_inside]: a loop binding a symbol inside a condition's scope, with a guarded
   read of the target under it. Not reproduced: a guard naming that symbol sits inside the scope, so
   an access under it is a read only (purity again), and the accumulator's write outside it sits
   under different guards -- [Privatize] refuses for that, before and after the change. The pin
   keeps that refusal.

   [touches_outside_tile], through [Tensorize]'s accumulator contraction: a serial loop around the
   tensorized nest whose guard condition, or whose gather's [dyn_value], reads the accumulator
   between the nest's runs. Contracting around that loop keeps the accumulator in a fragment while
   the read sees memory; the contraction must refuse there and leave the program uncontracted. On
   the base both reads went unseen and the loop was contracted, computing different values. The
   control guards on another node: it is contracted, and its values match.

   Values are small integers, compared exactly, through [Ll_test.interpret] (a [Tile_mma] through
   its scalar fallback). *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule

let node = node_factory ~first_id:2721000 ~dims:[| 2 |] ()
let seq_all = function [] -> LL.Noop | s :: tl -> List.fold tl ~init:s ~f:seq

let scope_ids llc =
  let ids = ref [] in
  walk llc ~on_scope:(fun (id : LL.scope_id) -> ids := id :: !ids);
  List.rev !ids

(* The interpreter does not take a [Tile_mma]; its scalar fallback computes the same cells. *)
let rec unmma (llc : LL.t) : LL.t =
  match llc with
  | LL.Tile_mma { fallback; _ } -> unmma fallback
  | _ -> LL.map_stmt_bodies ~stmt:unmma llc

let interpreted ~inputs ~read llc =
  let memory = interp_memory inputs in
  interpret memory (unmma llc);
  Array.concat (List.map read ~f:(fun tn -> Array.copy (Hashtbl.find_exn memory tn)))

let refusal f =
  match f () with
  | _ -> None
  | exception Invalid_argument msg ->
      Stdio.eprintf "%s (not part of the golden)\n%!" msg;
      Some msg

(* [refresh_scopes]: [out[r] = 2; if (scope { local = 0; for t: local += r + t } < 2) out[r] = 1]
   over [r < 2]. The scope's loop keeps it from collapsing into its reader once [r] is a
   constant. *)
let () =
  let out = node "unroll_out" and tmp = node "unroll_cond" in
  materialize out;
  virtualize tmp;
  let r = sym () and t = sym () in
  let id = LL.get_scope tmp in
  let sum =
    scope_of id
      (seq
         (LL.Set_local (id, c 0.))
         (loop_n t 2 (LL.Set_local (id, add (LL.Get_local id) (add (embed r) (embed t))))))
  in
  let program cond =
    loop_n r 2
      (seq
         (set out [| iter r |] (c 2.))
         (if_ (cmp_at Ops.single Ops.Cmplt cond (c 2.)) (set out [| iter r |] (c 1.))))
  in
  let raw = program (add (embed r) (embed r)) and scoped = program sum in
  let opt = optimize_scoped ~name:"scw_unroll" ~raw scoped in
  let unrolled = Sched.apply [ Sched.Unroll { axis = r; materialize = true } ] opt in
  let ids = scope_ids unrolled.LL.llc in
  pf "the unrolled program keeps the condition's scope in both copies (%d)" (List.length ids)
    (List.length ids = 2);
  p "the copies' condition scopes have distinct ids"
    (not (List.contains_dup ids ~compare:LL.Scope_id.compare));
  let want = interpreted ~inputs:[] ~read:[ out ] scoped in
  p_all2 "the original takes both branches" want [| 1.; 2. |] ~f:Float.equal;
  p_all2 "the unrolled program matches the original"
    (interpreted ~inputs:[] ~read:[ out ] unrolled.LL.llc)
    want ~f:Float.equal

(* [written_nodes]: a node written only inside a scope body in a guard's condition. *)
let () =
  let w = node "cond_written" and other = node "cond_other" and tmp = node "cond_scope" in
  let id = LL.get_scope tmp in
  let cond = scope_of id (seq (set w [| fixed 0 |] (c 1.)) (LL.Set_local (id, c 1.))) in
  let written = Sched.written_nodes (if_ cond (set other [| fixed 0 |] (c 1.))) in
  p "written_nodes counts a write inside a guard condition's scope body" (Set.mem written w);
  p "written_nodes still counts the guarded body's write" (Set.mem written other)

(* [bound_inside]: [for over: acc[0] += 1; if (scope { local = 0; for s: if (s < 1) local += acc[0]
   } < 100) obs[over] = 1]. The guarded read sits under [s < 1], the write under no guard. *)
let () =
  let acc = node ~dims:[| 1 |] "priv_acc" and obs = node "priv_obs" and tmp = node "priv_scope" in
  List.iter [ acc; obs ] ~f:materialize;
  virtualize tmp;
  let over = sym () and s = sym () in
  let id = LL.get_scope tmp in
  let program cond =
    loop_n over 2
      (seq_all
         [
           set acc [| fixed 0 |] (add (get acc [| fixed 0 |]) (c 1.));
           set obs [| iter over |] (c 0.);
           if_ (cmp_at Ops.single Ops.Cmplt cond (c 100.)) (set obs [| iter over |] (c 1.));
         ])
  in
  let scoped =
    program
      (scope_of id
         (seq
            (LL.Set_local (id, c 0.))
            (loop_n s 2
               (if_idx
                  (lt (embed s) (ic 1))
                  (LL.Set_local (id, add (LL.Get_local id) (get acc [| fixed 0 |])))))))
  in
  let opt = optimize_scoped ~name:"scw_privatize" ~raw:(program (get acc [| fixed 0 |])) scoped in
  let refused =
    refusal (fun () -> Sched.apply [ Sched.privatize ~accum_prec:Fn.id ~target:acc ~over ] opt)
  in
  p "Privatize refuses a target read under a guard bound inside a condition's scope"
    (Option.exists refused ~f:(String.is_substring ~substring:"sit under differing If guards"));
  p_all2 "the program reads the accumulator inside the condition"
    (interpreted ~inputs:[ (acc, [| 0. |]) ] ~read:[ acc; obs ] scoped)
    [| 2.; 1.; 1. |] ~f:Float.equal

(* [touches_outside_tile]: [for r: (d += a * b over i, j, k); obs[r] = <a read of d>], tensorized at
   [i, j, k]. The read of [d] between the nest's runs is either a guard's condition or a gather's
   [dyn_value]. *)
let () =
  let tensorized ~name ~read_of_d =
    let d = node ~dims:[| 2; 2 |] (name ^ "_d") and a = node ~dims:[| 2; 2 |] (name ^ "_a") in
    let b = node ~dims:[| 2; 2 |] (name ^ "_b") and obs = node (name ^ "_obs") in
    List.iter [ d; a; b; obs ] ~f:materialize;
    let r = sym () and i = sym () and j = sym () and k = sym () in
    let nest =
      loop_n i 2
        (loop_n j 2
           (loop_n k 2
              (set d
                 [| iter i; iter j |]
                 (add
                    (get d [| iter i; iter j |])
                    (mul (get a [| iter i; iter k |]) (get b [| iter k; iter j |]))))))
    in
    let llc = loop_n r 2 (seq nest (read_of_d ~d ~a ~obs ~r)) in
    let opt = optimize ~name llc in
    let lane = sym () in
    let refused = ref None in
    let result =
      match Sched.apply [ Sched.Tensorize { i; j; k; lane; simd_width = 1; tile = None } ] opt with
      | result -> result
      | exception Invalid_argument msg ->
          refused := Some msg;
          opt
    in
    (opt, result, !refused, d, a, b, obs)
  in
  let guard_read ~limit ~src ~obs ~r =
    seq
      (set obs [| iter r |] (c 0.))
      (if_
         (cmp_at Ops.single Ops.Cmplt (c limit) (get src [| fixed 0; fixed 0 |]))
         (set obs [| iter r |] (c 1.)))
  in
  let contracted (o : LL.optimized) =
    not (Set.is_empty o.LL.simdgroup_fragments && Set.is_empty o.LL.masked_fragments)
  in
  let seeds ~d ~a ~b =
    [ (d, [| 0.; 0.; 0.; 0. |]); (a, [| 1.; 2.; 3.; 4. |]); (b, [| 5.; 6.; 7.; 8. |]) ]
  in
  let opt, result, refused, d, a, b, obs =
    tensorized ~name:"scw_guard" ~read_of_d:(fun ~d ~a:_ ~obs ~r ->
        guard_read ~limit:20. ~src:d ~obs ~r)
  in
  p "Tensorize applies to the guarded program" (Option.is_none refused);
  p "the accumulator is not contracted around a loop whose guard condition reads it"
    (not (contracted result));
  let inputs = seeds ~d ~a ~b in
  let want = interpreted ~inputs ~read:[ d; obs ] opt.LL.llc in
  (* d[0][0] is 19 after the first run and 38 after the second: the guard takes both branches. *)
  p_all2 "the original takes both branches of the guard" want [| 38.; 44.; 86.; 100.; 0.; 1. |]
    ~f:Float.equal;
  p_all2 "the tensorized program matches the original"
    (interpreted ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal;
  (* The control: the same guard reading [a] instead, which the contraction may hold [d] across. *)
  let opt, result, refused, d, a, b, obs =
    tensorized ~name:"scw_guard_control" ~read_of_d:(fun ~d:_ ~a ~obs ~r ->
        guard_read ~limit:0.5 ~src:a ~obs ~r)
  in
  p "control: Tensorize applies to the program guarded on another node" (Option.is_none refused);
  p "control: the accumulator is contracted around a loop whose guard reads another node"
    (contracted result);
  let inputs = seeds ~d ~a ~b in
  let want = interpreted ~inputs ~read:[ d; obs ] opt.LL.llc in
  p_all2 "control: the original computes the product and takes the guard" want
    [| 38.; 44.; 86.; 100.; 1.; 1. |] ~f:Float.equal;
  p_all2 "control: the contracted program matches the original"
    (interpreted ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal;
  (* The gathered row of [a] is [d[0][0] > 20]: row 0 after the first run, row 1 after the
     second. *)
  let gather_read ~d ~a ~obs ~r =
    set obs
      [| iter r |]
      (gather ~tn:a
         ~idcs:[| fixed 0; fixed 0 |]
         ~dyn_axis:0
         ~dyn_value:(cmp_at Ops.single Ops.Cmplt (c 20.) (get d [| fixed 0; fixed 0 |]), Ops.single))
  in
  let opt, result, refused, d, a, b, obs = tensorized ~name:"scw_gather" ~read_of_d:gather_read in
  p "Tensorize applies to the gathering program" (Option.is_none refused);
  p "the accumulator is not contracted around a loop whose gather's dyn_value reads it"
    (not (contracted result));
  let inputs = seeds ~d ~a ~b in
  let want = interpreted ~inputs ~read:[ d; obs ] opt.LL.llc in
  p_all2 "the original gathers rows 0 and 1" want [| 38.; 44.; 86.; 100.; 1.; 3. |] ~f:Float.equal;
  p_all2 "the tensorized gathering program matches the original"
    (interpreted ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal
