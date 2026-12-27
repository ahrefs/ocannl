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

   The walkers that still enter only an [If]'s body state why beside it; these cases pin those
   invariants, each walker on its own route. The loop locators: a loop bound only in a condition's
   scope is no schedule target, refused by [Split] ([rewrite_loop]), by [partition_breakpoints]
   ([find_loops_env]) and by [Split_reduce]'s statement lookup ([find_loop ~in_scopes:false]); past
   that lookup, [enclosing_path] finds a reduction loop in a guarded body, beside another loop in
   the guard's condition, and [Split_reduce] reaches its guarded-path refusal. The contraction's
   walkers ([matching_tiles], [lane_extent], [bound_symbols], [fallback_indices], [path_to_lane]): a
   condition's scope binding a loop of its own does not keep the accumulator from being contracted,
   and a tensor write inside a condition's scope -- the one way a tile or a write could sit there --
   is refused at the schedule's entry. The nest-spine walkers: a guard whose only loop is in its
   condition is no nest in [aligned_chains]' inventory ([is_nest]), and the GPU preset maps a
   guarded nest's loop while the condition's loop stays [Serial] ([path_loops]).

   Values are small integers, compared exactly, through [Ll_test.interpret] (a [Tile_mma] through
   its scalar fallback); [interpret_gather_parity] pins its gather reading to a compiled routine. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule

let node = node_factory ~first_id:2721000 ~dims:[| 2 |] ()

let scope_ids llc =
  let ids = ref [] in
  walk llc ~on_scope:(fun (id : LL.scope_id) -> ids := id :: !ids);
  List.rev !ids

let interpreted ?(merge_inputs = []) ~inputs ~read llc =
  let memory = interp_memory inputs in
  interpret ~merge_inputs memory (scalar_fallbacks llc);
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
  let opt =
    optimize_scoped
      ~requests:[ (out, Materialize); (tmp, Require_virtual) ]
      ~name:"scw_unroll" ~raw scoped
  in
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
   } < 2) obs[over] = 1]. The guarded read sits under [s < 1], the write under no guard. The scope
   reads 1, then 2, so the guard takes both branches only if the read happens. *)
let () =
  let acc = node ~dims:[| 1 |] "priv_acc" and obs = node "priv_obs" and tmp = node "priv_scope" in
  let over = sym () and s = sym () in
  let id = LL.get_scope tmp in
  let program cond =
    loop_n over 2
      (LL.unflat_lines
         [
           set acc [| fixed 0 |] (add (get acc [| fixed 0 |]) (c 1.));
           set obs [| iter over |] (c 0.);
           if_ (cmp_at Ops.single Ops.Cmplt cond (c 2.)) (set obs [| iter over |] (c 1.));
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
  let opt =
    optimize_scoped
      ~requests:[ (acc, Materialize); (obs, Materialize); (tmp, Require_virtual) ]
      ~name:"scw_privatize"
      ~raw:(program (get acc [| fixed 0 |]))
      scoped
  in
  let refused =
    refusal (fun () -> Sched.apply [ Sched.privatize ~accum_prec:Fn.id ~target:acc ~over ] opt)
  in
  p "Privatize refuses a target read under a guard bound inside a condition's scope"
    (Option.exists refused ~f:(String.is_substring ~substring:"sit under differing If guards"));
  p_all2 "the program reads the accumulator inside the condition"
    (interpreted ~inputs:[ (acc, [| 0. |]) ] ~read:[ acc; obs ] scoped)
    [| 2.; 1.; 0. |] ~f:Float.equal

(* [touches_outside_tile]: [for r: (d += a * b over i, j, k); obs[r] = <a read of d>], tensorized at
   [i, j, k]. The read of [d] between the nest's runs is either a guard's condition or a gather's
   [dyn_value]. *)
let () =
  let tensorized ?scoped_read ~name ~read_of_d () =
    let d = node ~dims:[| 2; 2 |] (name ^ "_d") and a = node ~dims:[| 2; 2 |] (name ^ "_a") in
    let b = node ~dims:[| 2; 2 |] (name ^ "_b") and obs = node (name ^ "_obs") in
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
    let program read = loop_n r 2 (seq nest (read ~d ~a ~obs ~r)) in
    let opt =
      match scoped_read with
      | None ->
          optimize
            ~requests:[ (d, Materialize); (a, Materialize); (b, Materialize); (obs, Materialize) ]
            ~name (program read_of_d)
      | Some scoped ->
          optimize_scoped
            ~requests:[ (d, Materialize); (a, Materialize); (b, Materialize); (obs, Materialize) ]
            ~name ~raw:(program read_of_d) (program scoped)
    in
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
    tensorized ~name:"scw_guard"
      ~read_of_d:(fun ~d ~a:_ ~obs ~r -> guard_read ~limit:20. ~src:d ~obs ~r)
      ()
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
    tensorized ~name:"scw_guard_control"
      ~read_of_d:(fun ~d:_ ~a ~obs ~r -> guard_read ~limit:0.5 ~src:a ~obs ~r)
      ()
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
  let opt, result, refused, d, a, b, obs =
    tensorized ~name:"scw_gather" ~read_of_d:gather_read ()
  in
  p "Tensorize applies to the gathering program" (Option.is_none refused);
  p "the accumulator is not contracted around a loop whose gather's dyn_value reads it"
    (not (contracted result));
  let inputs = seeds ~d ~a ~b in
  let want = interpreted ~inputs ~read:[ d; obs ] opt.LL.llc in
  p_all2 "the original gathers rows 0 and 1" want [| 38.; 44.; 86.; 100.; 1.; 3. |] ~f:Float.equal;
  p_all2 "the tensorized gathering program matches the original"
    (interpreted ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal;
  (* The guard's condition is a scope summing row 0 of [a] over a loop of its own: [1 + 2 > 2.5],
     which neither iteration alone passes. The unscoped twin [optimize] sees sums it inline. *)
  let scoped_guard ~d:_ ~a ~obs ~r =
    let tmp =
      node ~kind:(Minted { role = Minted_virtual; by = Site "99:test-setup" }) "scoped_guard_scope"
    in
    let s = sym () in
    let id = LL.get_scope tmp in
    let sum =
      scope_of id
        (seq
           (LL.Set_local (id, c 0.))
           (loop_n s 2 (LL.Set_local (id, add (LL.Get_local id) (get a [| fixed 0; iter s |])))))
    in
    seq
      (set obs [| iter r |] (c 0.))
      (if_ (cmp_at Ops.single Ops.Cmplt (c 2.5) sum) (set obs [| iter r |] (c 1.)))
  in
  let inline_guard ~d:_ ~a ~obs ~r =
    let sum = add (get a [| fixed 0; fixed 0 |]) (get a [| fixed 0; fixed 1 |]) in
    seq
      (set obs [| iter r |] (c 0.))
      (if_ (cmp_at Ops.single Ops.Cmplt (c 2.5) sum) (set obs [| iter r |] (c 1.)))
  in
  let opt, result, refused, d, a, b, obs =
    tensorized ~name:"scw_scoped_guard" ~scoped_read:scoped_guard ~read_of_d:inline_guard ()
  in
  p "Tensorize applies to the program whose guard condition's scope binds a loop"
    (Option.is_none refused);
  p "the accumulator is contracted around a loop whose guard condition's scope binds a loop"
    (contracted result);
  let inputs = seeds ~d ~a ~b in
  let want = interpreted ~inputs ~read:[ d; obs ] opt.LL.llc in
  p_all2 "the original sums the scope's loop and takes the guard" want
    [| 38.; 44.; 86.; 100.; 1.; 1. |] ~f:Float.equal;
  p_all2 "the contracted scoped-guard program matches the original"
    (interpreted ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal;
  (* gh-ocannl-2827, gh-ocannl-2870: a merge-buffer read of the accumulator between the nest's runs
     blocks the contraction around that loop, as [Fuse_epilogue]'s sole-consumer check refuses it;
     one naming another node does not. The refusal is conservative today because [Get_merge_buffer]
     reads a separate [Copy]-filled staging buffer rather than [d]'s own storage (a wrongly
     contracted program would compute the same values), while the value controls below pin that the
     scheduled programs preserve the original's values and read the merge buffer rather than the
     node's own cells. The tile must survive, so a refusal of the whole Tensorize cannot pass for a
     declined contraction. *)
  let merge_read ~src ~obs ~r =
    set obs [| iter r |] (LL.Get_merge_buffer (src, Idx.Index_vec.of_list [ iter r; iter r ]))
  in
  let opt, result, refused, d, a, b, obs =
    tensorized ~name:"scw_merge" ~read_of_d:(fun ~d ~a:_ ~obs ~r -> merge_read ~src:d ~obs ~r) ()
  in
  p "Tensorize applies to the program merge-reading the accumulator" (Option.is_none refused);
  p "its result keeps the tile"
    (count_stmt result.LL.llc ~f:(function LL.Tile_mma _ -> true | _ -> false) > 0);
  p "the accumulator is not contracted around a loop that merge-reads it" (not (contracted result));
  let inputs = seeds ~d ~a ~b in
  (* Differs from [d]'s initial [0;0;0;0], intermediate [19;22;43;50] and final [38;44;86;100]
     values in every cell. *)
  let merge_d = [| 71.; 72.; 73.; 74. |] in
  let want = interpreted ~merge_inputs:[ (d, merge_d) ] ~inputs ~read:[ d; obs ] opt.LL.llc in
  p_all2 "the original merge-reads the accumulator's merge buffer rather than its cells" want
    [| 38.; 44.; 86.; 100.; 71.; 74. |]
    ~f:Float.equal;
  p_all2 "the tensorized program merge-reading the accumulator matches the original"
    (interpreted ~merge_inputs:[ (d, merge_d) ] ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal;
  let swapped_obs =
    interpreted ~merge_inputs:[ (d, [| 0.; 0.; 0.; 0. |]) ] ~inputs ~read:[ obs ] result.LL.llc
  in
  p_all2
    "negative control: swapping the merge buffer for the accumulator's own seed changes every \
     observed cell"
    swapped_obs [| 71.; 74. |] ~f:(fun x y -> Float.(x <> y));
  let missing_merge_faulted =
    match interpreted ~inputs ~read:[ d; obs ] opt.LL.llc with
    | _ -> false
    | exception Interp_fault msg ->
        Stdio.eprintf "%s (not part of the golden)\n%!" msg;
        String.is_substring msg ~substring:"a Get_merge_buffer"
  in
  p "interpret faults on a Get_merge_buffer whose node has no ~merge_inputs entry"
    missing_merge_faulted;
  let opt, result, refused, d, a, b, obs =
    tensorized ~name:"scw_merge_control"
      ~read_of_d:(fun ~d:_ ~a ~obs ~r -> merge_read ~src:a ~obs ~r)
      ()
  in
  p "control: Tensorize applies to the program merge-reading another node" (Option.is_none refused);
  p "control: the accumulator is contracted around a loop that merge-reads another node"
    (contracted result);
  let inputs = seeds ~d ~a ~b in
  let merge_a = [| 81.; 82.; 83.; 84. |] in
  let want = interpreted ~merge_inputs:[ (a, merge_a) ] ~inputs ~read:[ d; obs ] opt.LL.llc in
  p_all2 "control: the original computes the product and reads the other node's merge buffer" want
    [| 38.; 44.; 86.; 100.; 81.; 84. |]
    ~f:Float.equal;
  p_all2 "control: the contracted program merge-reading another node matches the original"
    (interpreted ~merge_inputs:[ (a, merge_a) ] ~inputs ~read:[ d; obs ] result.LL.llc)
    want ~f:Float.equal;
  let swapped_obs =
    interpreted ~merge_inputs:[ (a, [| 1.; 2.; 3.; 4. |]) ] ~inputs ~read:[ obs ] result.LL.llc
  in
  p_all2
    "control negative control: swapping the merge buffer for the node's own seed changes every \
     observed cell"
    swapped_obs [| 81.; 84. |] ~f:(fun x y -> Float.(x <> y))

(* The premise of the contraction's walkers: a write inside a condition's scope -- where a tile or
   the target's write would have to sit for those walkers to miss it -- is refused at the schedule's
   entry, before any op runs. *)
let () =
  let w = node "entry_written" and out = node "entry_out" and tmp = node "entry_scope" in
  let r = sym () in
  let id = LL.get_scope tmp in
  let cond = scope_of id (seq (set w [| fixed 0 |] (c 1.)) (LL.Set_local (id, c 1.))) in
  let raw = loop_n r 2 (set out [| iter r |] (c 1.)) in
  let opt =
    optimize_scoped
      ~requests:[ (w, Materialize); (out, Materialize); (tmp, Require_virtual) ]
      ~name:"scw_entry" ~raw
      (loop_n r 2 (if_ cond (set out [| iter r |] (c 1.))))
  in
  let split, _, _ = Sched.split ~axis:r ~factor:2 ~outer:LL.Serial ~inner:LL.Serial in
  p "a schedule refuses at its entry a write inside a guard condition's scope"
    (Option.exists
       (refusal (fun () -> Sched.apply [ split ] opt))
       ~f:(String.is_substring ~substring:"impure scope body"))

(* The loop locators: [out[r] = 2; if (scope { local = 0; for t: local += r + t } < 2) out[r] = 1]
   over [r < 2], the loop over [t] bound only inside the condition. *)
let () =
  let out = node "locator_out" and tmp = node "locator_scope" in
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
  let opt =
    optimize_scoped
      ~requests:[ (out, Materialize); (tmp, Require_virtual) ]
      ~name:"scw_locator"
      ~raw:(program (add (embed r) (embed r)))
      (program sum)
  in
  let split, _, _ = Sched.split ~axis:t ~factor:2 ~outer:LL.Serial ~inner:LL.Serial in
  p "Split refuses a loop bound only inside a guard condition's scope"
    (Option.exists
       (refusal (fun () -> Sched.apply [ split ] opt))
       ~f:(String.is_substring ~substring:"no For_loop with index"));
  (* [find_loops_env] on its own: [Split] above goes through [rewrite_loop]. *)
  p "partition_breakpoints finds no loop bound only inside a guard condition's scope"
    (Option.exists
       (refusal (fun () -> Sched.partition_breakpoints ~axis:t opt.LL.llc))
       ~f:(String.is_substring ~substring:"no For_loop with index"));
  let split_reduce, _, _, _ = Sched.split_reduce ~axis:t ~target:out ~num_blocks:2 in
  p "Split_reduce's statement lookup refuses a loop bound only inside a guard condition's scope"
    (Option.exists
       (refusal (fun () -> Sched.apply [ split_reduce ] opt))
       ~f:(String.is_substring ~substring:"no statement-level For_loop with index"))

(* [Split_reduce]'s [enclosing_path] past the statement lookup: [if (scope { local = 0; for t: local
   += t } < 5) for k: acc[0] = acc[0] + x[k]], a static reduction over [k] in the guarded body with
   another loop in the condition. The path to [k] runs through the guard, so the op reaches its
   guarded-path refusal. *)
let () =
  let acc = node ~dims:[| 1 |] "path_acc" and x = node "path_x" and tmp = node "path_scope" in
  let k = sym () and t = sym () in
  let id = LL.get_scope tmp in
  let sum =
    scope_of id
      (seq
         (LL.Set_local (id, c 0.))
         (loop_n t 2 (LL.Set_local (id, add (LL.Get_local id) (embed t)))))
  in
  let program cond =
    if_
      (cmp_at Ops.single Ops.Cmplt cond (c 5.))
      (loop_n k 2 (set acc [| fixed 0 |] (add (get acc [| fixed 0 |]) (get x [| iter k |]))))
  in
  let opt =
    optimize_scoped
      ~requests:[ (acc, Materialize); (x, Materialize); (tmp, Require_virtual) ]
      ~name:"scw_path"
      ~raw:(program (c 1.))
      (program sum)
  in
  let split_reduce, _, _, _ = Sched.split_reduce ~axis:k ~target:acc ~num_blocks:2 in
  p "Split_reduce finds the guarded reduction loop and refuses its guard"
    (Option.exists
       (refusal (fun () -> Sched.apply [ split_reduce ] opt))
       ~f:(String.is_substring ~substring:"the reduction loop sits under an If guard"))

(* [is_nest] on its own: [if (scope { local = 0; for t: local += a[t] } > 2.5) flag = 1; for r:
   out[r] = a[r]]. The guard's only loop is in its condition, so the kernel's nest inventory
   ({!Sched.aligned_chains}) holds the loop over [r] alone. *)
let () =
  let a = node "inventory_a"
  and out = node "inventory_out"
  and flag = node ~dims:[| 1 |] "inventory_flag" in
  (* The guard's body is a bare local statement: a write of a local, not of a tensor. *)
  let tmp = node "inventory_scope" in
  let r = sym () and t = sym () in
  let id = LL.get_scope tmp in
  let sum =
    scope_of id
      (seq
         (LL.Set_local (id, c 0.))
         (loop_n t 2 (LL.Set_local (id, add (LL.Get_local id) (get a [| iter t |])))))
  in
  let program cond =
    seq
      (if_ (cmp_at Ops.single Ops.Cmplt (c 2.5) cond) (LL.Set_local (LL.get_scope flag, c 1.)))
      (loop_n r 2 (set out [| iter r |] (get a [| iter r |])))
  in
  let opt =
    optimize_scoped
      ~requests:
        [ (a, Materialize); (out, Materialize); (tmp, Require_virtual); (flag, Require_virtual) ]
      ~name:"scw_inventory"
      ~raw:(program (add (get a [| fixed 0 |]) (get a [| fixed 1 |])))
      (program sum)
  in
  match Sched.aligned_chains opt with
  | None -> fail "aligned_chains bailed on the kernel"
  | Some nests ->
      let heads =
        List.map nests ~f:(fun (stmt, _) ->
            match stmt with LL.For_loop { index; _ } -> Some index | _ -> None)
      in
      pf "the nest inventory holds one nest (%d)" (List.length nests) (List.length nests = 1);
      p_all "the inventory's nest is the loop over r" heads
        ~f:(Option.exists ~f:(Ir.Indexing.equal_symbol r))

(* The nest-spine walkers: [if (scope { local = 0; for t: local += a[t] } > 2.5) for r: out[r] =
   a[r]], with [a = [1; 2]]: neither iteration of [t] alone passes the guard. The GPU preset maps
   the nest's loop over [r]; the condition's loop over [t] stays [Serial], and the values match. *)
let () =
  let a = node "spine_a" and out = node "spine_out" and tmp = node "spine_scope" in
  let r = sym () and t = sym () in
  let id = LL.get_scope tmp in
  let sum =
    scope_of id
      (seq
         (LL.Set_local (id, c 0.))
         (loop_n t 2 (LL.Set_local (id, add (LL.Get_local id) (get a [| iter t |])))))
  in
  let program cond =
    if_
      (cmp_at Ops.single Ops.Cmplt (c 2.5) cond)
      (loop_n r 2 (set out [| iter r |] (get a [| iter r |])))
  in
  let opt =
    optimize_scoped
      ~requests:[ (a, Materialize); (out, Materialize); (tmp, Require_virtual) ]
      ~name:"scw_spine"
      ~raw:(program (add (get a [| fixed 0 |]) (get a [| fixed 1 |])))
      (program sum)
  in
  let sched = Sched.default_gpu ~min_parallel:1 ~limits:Ir.Backend_intf.no_hardware_limits opt in
  let result = Sched.apply sched opt in
  let loop_axes = ref [] in
  walk result.LL.llc ~on_stmt:(function
    | LL.For_loop { index; axis; _ } -> loop_axes := (index, axis) :: !loop_axes
    | _ -> ());
  let axis_of s = List.Assoc.find !loop_axes s ~equal:Ir.Indexing.equal_symbol in
  p "the GPU preset maps a loop of the guarded nest"
    (List.exists !loop_axes ~f:(fun (_, axis) -> not (LL.equal_axis_type axis LL.Serial)));
  p "the condition's loop stays Serial"
    (Option.exists (axis_of t) ~f:(LL.equal_axis_type LL.Serial));
  let inputs = [ (a, [| 1.; 2. |]) ] in
  let want = interpreted ~inputs ~read:[ out ] opt.LL.llc in
  p_all2 "the original takes the guard" want [| 1.; 2. |] ~f:Float.equal;
  p_all2 "the mapped program matches the original"
    (interpreted ~inputs ~read:[ out ] result.LL.llc)
    want ~f:Float.equal
