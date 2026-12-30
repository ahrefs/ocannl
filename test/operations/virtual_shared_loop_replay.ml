(* gh-ocannl-2510: shared-loop read of a virtual value before a sibling setter updates it.

   1. Extent-20 reduction fixture (probe 20261126T174901Z-38521): [loc] settles [Local] (reduction
   extent 20 exceeds [max_inline_reduction = 16]); [v_loc] is virtual and fed by [loc]; a
   shared-loop setter [v_reader] reads [v_loc] before a sibling setter updates [v_loc]; a consumer
   [out] reads [v_reader] in the same routine. On base this aborts at [Low_level.virtual_llc
   decision-coverage seam] for the surviving [les_v_loc] read.

   2. Shared-versus-split comparison (deferred from gh-ocannl-2493): two distinct dependency writes
   run in shared versus split loops. Each stored reader is inspected for a retained [Get] versus a
   captured [Local_scope], and executed host reads (and same-routine reads) are compared against
   both producer-time and replay-time materialized references with discriminating producers.

   3. Observable-scope retraction inside [optim_ctx.computations] (gh-ocannl-2562): a downstream
   virtual node [w] written after an observable [v_reader]'s final write retracts its stored
   [Local_scope(v_reader)] to [Get(v_reader)], verified structurally and by executing follow-on
   routines (both covering [loc] and direct) and [Context.get_values] against materialized
   producer-time and post-W2 references.

   4. Dead-arm mid-write read control [165:capture-mid-write-read] and nested inner-loop candidates
   under an outer shared loop (gh-ocannl-2551), verified against materialized oracles. *)

open Base
open Stdio
open Verdict.Claims
module L = Ll_test
module LL = Ir.Low_level
module Tn = Ir.Tnode

let with_pinned_virtualize_settings f =
  L.with_virtualize_settings
    {
      (L.virtualize_settings_snapshot ()) with
      max_visits = 2;
      max_inline_reduction = 16;
      max_inline_fanin = 8;
    }
    f

let n = 4
let node = L.node_factory ~first_id:2510000 ~dims:[| n |] ()
let exact = Array.equal Float.equal

(* Count [Get]s of [dep] and [Local_scope]s for [dep] inside [self]'s own setters across all stored
   components of [self]. *)
let stored_reader_shape (ctx : LL.optimize_ctx) ~self ~dep =
  let comps = Map.find_multi ctx.LL.computations self in
  let direct_gets = ref 0 and captured_scopes = ref 0 in
  let inspect_rhs llsc =
    let stub = L.set_at self (L.fixed 0) llsc in
    direct_gets :=
      !direct_gets
      + L.count_scalar stub ~f:(function
        | LL.Get (tn, _) | LL.Get_dynamic { tn; _ } -> Tn.equal tn dep
        | _ -> false);
    captured_scopes :=
      !captured_scopes
      + L.count_scalar stub ~f:(function
        | LL.Local_scope { id; _ } -> Tn.equal id.tn dep
        | _ -> false)
  in
  List.iter comps ~f:(fun (_, body) ->
      L.walk ~in_scopes:false body ~on_stmt:(function
        | LL.Set { tn; llsc; _ } when Tn.equal tn self -> inspect_rhs llsc
        | LL.Set_from_vec { tn; arg = a, _; _ } when Tn.equal tn self -> inspect_rhs a
        | _ -> ()));
  (!direct_gets, !captured_scopes)

(* Shared extent-20 producer prefix (Part 1 and Part 10): loc[i] = 210 + 20*i (settles Local because
   reduction extent 20 > max_inline_reduction = 16); W1: v_loc[i] = loc[i] + (1 + i) = 211 + 21*i;
   shared loop: v_reader[i] = v_loc[i] + 10 (optional [between_writes i] hook), then W2: v_loc[i] =
   loc[i] + (2 + 2*i) = 212 + 22*i. *)
let extent20_shared_loop_prefix ?between_writes ~loc ~v_loc ~v_reader () =
  let i1 = L.sym () and r = L.sym () and i2 = L.sym () and i3 = L.sym () in
  let read_v = L.set_at v_reader (L.iter i3) (L.add (L.get v_loc [| L.iter i3 |]) (L.c 10.)) in
  let update_v =
    L.set_at v_loc (L.iter i3)
      (L.add (L.get loc [| L.iter i3 |]) (L.add (L.c 2.) (L.mul (L.c 2.) (L.embed i3))))
  in
  let shared_body =
    match between_writes with
    | Some mk -> L.seq read_v (L.seq (mk i3) update_v)
    | None -> L.seq read_v update_v
  in
  [
    L.loop ~upto:(n - 1) i1
      (L.seq
         (L.set_at loc (L.iter i1) (L.c 0.))
         (L.loop ~upto:19 r
            (L.set_at loc (L.iter i1)
               (L.add (L.get loc [| L.iter i1 |]) (L.add (L.tick i1) (L.embed r))))));
    L.loop ~upto:(n - 1) i2
      (L.set_at v_loc (L.iter i2) (L.add (L.get loc [| L.iter i2 |]) (L.tick i2)));
    L.loop ~upto:(n - 1) i3 shared_body;
  ]

(* === Part 1: extent-20 reduction fixture (probe 20261126T174901Z-38521) === *)
let case_local_shared_loop ~label ~tag ~in_loop_out ~observable_reader =
  let build ~materialized_extra =
    let loc = node (tag ^ "_loc") in
    let v_loc = node (tag ^ "_les_v_loc") in
    let v_reader = node (tag ^ "_v_reader") in
    let out = node (tag ^ "_out") in
    let out_replay = node (tag ^ "_out_replay") in
    let requests =
      L.stored out @ L.stored out_replay
      @ if observable_reader then [ (v_reader, Tn.Observe) ] else []
    in
    let i4 = L.sym () and i5 = L.sym () in
    let between_writes =
      if in_loop_out then Some (fun i3 -> L.set_at out (L.iter i3) (L.get v_reader [| L.iter i3 |]))
      else None
    in
    let llc =
      LL.unflat_lines
      @@ extent20_shared_loop_prefix ?between_writes ~loc ~v_loc ~v_reader ()
      @ (if in_loop_out then []
         else
           [ L.loop ~upto:(n - 1) i4 (L.set_at out (L.iter i4) (L.get v_reader [| L.iter i4 |])) ])
      @ [
          L.loop ~upto:(n - 1) i5
            (L.set_at out_replay (L.iter i5) (L.add (L.get v_loc [| L.iter i5 |]) (L.c 10.)));
        ]
    in
    let materialized =
      List.filter_map materialized_extra ~f:(function
        | `V_loc -> Some v_loc
        | `V_reader -> Some v_reader)
    in
    (loc, v_loc, v_reader, out, out_replay, materialized, requests, llc)
  in
  let loc, v_loc, v_reader, out, out_replay, _, requests, llc = build ~materialized_extra:[] in
  let o =
    with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:("vslr_" ^ tag) llc)
  in
  let ctx = L.run ~ctx:(Context.auto ()) ~name:("vslr_" ^ tag) o ~seed:[] in
  (* Expected values: loc[i] = 210 + 20*i W1: v_loc[i] = loc[i] + (1 + i) = 211 + 21*i =>
     producer-time out = 221 + 21*i W2: v_loc[i] = loc[i] + (2 + 2*i) = 212 + 22*i => replay-time
     out = 222 + 22*i *)
  let expected_producer = Array.init n ~f:(fun i -> Float.of_int (221 + (21 * i))) in
  let expected_replay = Array.init n ~f:(fun i -> Float.of_int (222 + (22 * i))) in
  let _, _, _, out_m, out_replay_m, mat, requests, llc_m =
    build ~materialized_extra:[ `V_loc; `V_reader ]
  in
  let o_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests ~materialized:mat ~name:("vslr_" ^ tag ^ "_mat") llc_m)
  in
  let got_m = L.execute ~name:("vslr_" ^ tag ^ "_mat") o_m ~seed:[] ~read:[ out_m; out_replay_m ] in
  let mat_producer, mat_replay = match got_m with [ a; b ] -> (a, b) | _ -> assert false in
  p
    (label ^ ": materialized producer-time reference matches closed form")
    (exact mat_producer expected_producer);
  p
    (label ^ ": materialized replay-time reference matches closed form")
    (exact mat_replay expected_replay);
  p (label ^ ": loc settles Local") (L.linked_local ctx loc);
  p (label ^ ": v_loc stays Virtual") (L.known_virtual o v_loc);
  let direct_gets, captured_scopes =
    stored_reader_shape o.LL.optimize_ctx ~self:v_reader ~dep:v_loc
  in
  p
    (label ^ ": stored v_reader retains Get(v_loc) and no Local_scope(v_loc)")
    (direct_gets = 1 && captured_scopes = 0);
  if observable_reader then (
    p
      (label ^ ": observable v_reader materializes On_device")
      (match Context.observability ctx v_reader with Context.Stored -> true | _ -> false);
    p
      (label ^ ": same-routine out retracts to a buffer read of observable v_reader")
      (L.count_get o v_reader = 1);
    p
      (label ^ ": observable v_reader matches producer-time reference (captured before sibling W2)")
      (exact (Context.get_values ctx v_reader) mat_producer))
  else (
    p (label ^ ": v_reader stays Virtual") (L.known_virtual o v_reader);
    let has_local_path ctx =
      match Context.observability ctx v_reader with
      | Context.Unobservable_local path -> List.equal Tn.equal path [ v_reader; v_loc; loc ]
      | _ -> false
    in
    p
      (label ^ ": observability reports Unobservable_local [v_reader; v_loc; loc]")
      (has_local_path ctx);
    let seeded = Context.set_values ctx v_loc (L.blank n) in
    p
      (label ^ ": seeding v_loc keeps the Unobservable_local path to loc")
      (Context.mem seeded v_loc && has_local_path seeded));
  if in_loop_out || observable_reader then
    p
      (label
      ^
      if observable_reader then
        ": out agrees with observable v_reader buffer (producer-time reference)"
      else ": in-loop out before sibling W2 matches producer-time reference")
      (exact (Context.get_values ctx out) mat_producer)
  else
    p
      (label ^ ": out matches replay-time reference")
      (exact (Context.get_values ctx out) mat_replay);
  p
    (label ^ ": out_replay matches replay-time reference")
    (exact (Context.get_values ctx out_replay) mat_replay)

(* === Part 2: shared vs split loops with two distinct dependency writes (deferred from #2493)
   === *)
let case_shared_vs_split () =
  let early_vals = Array.init n ~f:(fun i -> Float.of_int (1 + (3 * i))) in
  (* W1: dep[i] = early[i] + (5 + i) = 6 + 4*i => producer-time tap = 16 + 4*i W2: dep[i] = early[i]
     + (6 + 2*i) = 7 + 5*i => replay-time tap = 17 + 5*i *)
  let expected_producer = Array.init n ~f:(fun i -> Float.of_int (16 + (4 * i))) in
  let expected_replay = Array.init n ~f:(fun i -> Float.of_int (17 + (5 * i))) in
  let run_variant ~name ~shared ~shield ~stored ~same_routine_out =
    let early = node (name ^ "_early") in
    let dep = node (name ^ "_dep") in
    let tap = node (name ^ "_tap") in
    let forward = node (name ^ "_forward") in
    let out = node (name ^ "_out") in
    let tap_at_read = node (name ^ "_tap_at_read") in
    let requests =
      L.stored early @ L.stored forward
      @ [ (tap, Tn.Observe) ]
      @ (if shield then [ (dep, Tn.Observe) ] else [])
      @ (if same_routine_out then L.stored out else [])
      @ if stored then [ (tap_at_read, Tn.Observe) ] else []
    in
    let at tn i = L.get tn [| L.iter i |] in
    let w1 i = L.add (at early i) (L.add (L.c 5.) (L.embed i)) in
    let w2 i = L.add (at early i) (L.add (L.c 6.) (L.mul (L.c 2.) (L.embed i))) in
    let tap_expr i = L.add (at dep i) (L.c 10.) in
    let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () and i4 = L.sym () in
    let i5 = L.sym () and i6 = L.sym () in
    let middle =
      if shared then
        [
          L.loop_n i2 n
            (L.seq (L.set_at tap (L.iter i2) (tap_expr i2)) (L.set_at dep (L.iter i2) (w2 i2)));
        ]
      else
        [
          L.loop_n i2 n (L.set_at tap (L.iter i2) (tap_expr i2));
          L.loop_n i3 n (L.set_at dep (L.iter i3) (w2 i3));
        ]
    in
    let forward_rhs i =
      let dep_val =
        if shield then
          L.gather ~tn:dep ~idcs:[| L.iter i |] ~dyn_axis:0 ~dyn_value:(L.embed i, L.iprec ())
        else at dep i
      in
      L.add (at early i) dep_val
    in
    let llc =
      LL.unflat_lines
      @@ [ L.loop_n i1 n (L.set_at dep (L.iter i1) (w1 i1)) ]
      @ middle
      @ (if same_routine_out then [ L.loop_n i4 n (L.set_at out (L.iter i4) (at tap i4)) ] else [])
      @ [ L.loop_n i5 n (L.set_at forward (L.iter i5) (forward_rhs i5)) ]
      @ if stored then [ L.loop_n i6 n (L.set_at tap_at_read (L.iter i6) (tap_expr i6)) ] else []
    in
    let materialized = if stored then [ dep; tap; tap_at_read ] else [] in
    let o =
      with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name ~materialized llc)
    in
    let direct_gets, captured_scopes = stored_reader_shape o.LL.optimize_ctx ~self:tap ~dep in
    let ctx = L.run ~ctx:(Context.auto ()) ~name o ~seed:[ (early, early_vals) ] in
    (o, ctx, dep, tap, out, tap_at_read, direct_gets, captured_scopes)
  in
  let _, ref_ctx, _, ref_tap_prod, _, ref_tap_replay, _, _ =
    run_variant ~name:"svs_ref" ~shared:true ~shield:false ~stored:true ~same_routine_out:false
  in
  let ref_producer = Context.get_values ref_ctx ref_tap_prod in
  let ref_replay = Context.get_values ref_ctx ref_tap_replay in
  p "shared vs split: materialized producer-time reference matches closed form"
    (exact ref_producer expected_producer);
  p "shared vs split: materialized replay-time reference matches closed form"
    (exact ref_replay expected_replay);

  (* Split loops, virtual dep: stored tap captures Local_scope(dep), host read matches
     producer-time *)
  let o_sp, ctx_sp, dep_sp, tap_sp, out_sp, _, gets_sp, scopes_sp =
    run_variant ~name:"svs_split_virt" ~shared:false ~shield:false ~stored:false
      ~same_routine_out:true
  in
  p "split (virtual dep): tap and dep stay virtual"
    (L.known_virtual o_sp tap_sp && L.known_virtual o_sp dep_sp);
  p "split (virtual dep): stored tap captures Local_scope(dep) and retains no Get(dep)"
    (gets_sp = 0 && scopes_sp = 1);
  p "split (virtual dep): host read of tap matches producer-time reference"
    (exact (Context.get_values ctx_sp tap_sp) ref_producer);
  p "split (virtual dep): same-routine out matches producer-time reference"
    (exact (Context.get_values ctx_sp out_sp) ref_producer);

  (* Split loops, materialized shield: stored tap captures Local_scope(dep) which retracts to
     buffer, so host read and same-routine out match replay-time *)
  let o_sps, ctx_sps, dep_sps, tap_sps, out_sps, _, gets_sps, scopes_sps =
    run_variant ~name:"svs_split_shield" ~shared:false ~shield:true ~stored:false
      ~same_routine_out:true
  in
  p "split (materialized shield): tap stays virtual and dep is non-virtual"
    (L.known_virtual o_sps tap_sps && L.known_non_virtual o_sps dep_sps);
  p "split (materialized shield): stored tap captured Local_scope(dep) (retracted at consumption)"
    (gets_sps = 0 && scopes_sps = 1);
  p "split (materialized shield): host read of tap matches replay-time reference"
    (exact (Context.get_values ctx_sps tap_sps) ref_replay);
  p "split (materialized shield): same-routine out matches replay-time reference"
    (exact (Context.get_values ctx_sps out_sps) ref_replay);

  (* gh-ocannl-2551: split-loop materialized shield where [dep]'s first write uses a producer
     top-level [Declare_local tmp], captured into [tap]'s stored [Local_scope(dep)] before the late
     gather materializes [dep]. A second routine reading [tap] without declaring [tmp] retracts
     [Local_scope(dep)] to a buffer read and must not reject [tap] with [19:declare-local]. *)
  let early_sl = node "svs_shield_loc_early"
  and dep_sl = node "svs_shield_loc_dep"
  and tap_sl = node "svs_shield_loc_tap"
  and forward_sl = node "svs_shield_loc_fwd"
  and out2_sl = node "svs_shield_loc_out2"
  and tmp_sl_tn = node ~dims:[| 1 |] "svs_shield_loc_tmp" in
  let tmp_sl = LL.get_scope tmp_sl_tn in
  let at tn i = L.get tn [| L.iter i |] in
  let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () and i5 = L.sym () and i6 = L.sym () in
  let llc_sl_r1 =
    LL.unflat_lines
      (L.define_local tmp_sl (L.c 5.)
      @ [
          L.loop_n i1 n
            (L.set_at dep_sl (L.iter i1)
               (L.add (at early_sl i1) (L.add (LL.Get_local tmp_sl) (L.embed i1))));
          L.loop_n i2 n (L.set_at tap_sl (L.iter i2) (L.add (at dep_sl i2) (L.c 10.)));
          L.loop_n i3 n
            (L.set_at dep_sl (L.iter i3)
               (L.add (at early_sl i3) (L.add (L.c 6.) (L.mul (L.c 2.) (L.embed i3)))));
          L.loop_n i5 n
            (L.set_at forward_sl (L.iter i5)
               (L.add (at early_sl i5)
                  (L.gather ~tn:dep_sl
                     ~idcs:[| L.iter i5 |]
                     ~dyn_axis:0
                     ~dyn_value:(L.embed i5, L.iprec ()))));
        ])
  in
  let o_sl_r1 =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in
          ~requests:
            (L.stored early_sl @ L.stored forward_sl @ L.inlined tmp_sl_tn
            @ [ (dep_sl, Tn.Observe) ])
          (LL.empty_optimize_ctx ()) ~name:"svs_shield_loc_r1" llc_sl_r1)
  in
  let gets_sl, scopes_sl = stored_reader_shape o_sl_r1.LL.optimize_ctx ~self:tap_sl ~dep:dep_sl in
  p
    "split (materialized shield, retracted producer local): tap virtual, dep non-virtual, stored \
     Local_scope(dep)"
    (L.known_virtual o_sl_r1 tap_sl
    && L.known_non_virtual o_sl_r1 dep_sl
    && gets_sl = 0 && scopes_sl = 1);
  let ctx_sl_r1 =
    L.run ~ctx:(Context.auto ()) ~name:"svs_shield_loc_r1" o_sl_r1 ~seed:[ (early_sl, early_vals) ]
  in
  let llc_sl_r2 = L.loop_n i6 n (L.set_at out2_sl (L.iter i6) (at tap_sl i6)) in
  let o_sl_r2 =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in ~requests:(L.stored out2_sl)
          (L.linked_state ctx_sl_r1 o_sl_r1)
          ~name:"svs_shield_loc_r2" llc_sl_r2)
  in
  p
    "split (materialized shield, retracted producer local): R2 without tmp retracts dep scope to \
     buffer read"
    (L.count_get o_sl_r2 tap_sl = 0 && L.count_get o_sl_r2 dep_sl = 1);
  let got_sl_r2 =
    List.hd_exn
      (L.execute ~ctx:ctx_sl_r1 ~name:"svs_shield_loc_r2" o_sl_r2
         ~seed:[ (out2_sl, L.blank n) ]
         ~read:[ out2_sl ])
  in
  p "split (materialized shield, retracted producer local): R2 out2 matches replay-time reference"
    (exact got_sl_r2 ref_replay);

  (* Shared loop, virtual dep, host read only (no same-routine consumer of tap) *)
  let o_sh, ctx_sh, dep_sh, tap_sh, _, _, gets_sh, scopes_sh =
    run_variant ~name:"svs_shared_virt_host" ~shared:true ~shield:false ~stored:false
      ~same_routine_out:false
  in
  p "shared (virtual dep, host only): tap and dep stay virtual"
    (L.known_virtual o_sh tap_sh && L.known_virtual o_sh dep_sh);
  p "shared (virtual dep, host only): stored tap retains Get(dep) and no Local_scope(dep)"
    (gets_sh = 1 && scopes_sh = 0);
  p "shared (virtual dep, host only): host read of tap matches replay-time reference"
    (exact (Context.get_values ctx_sh tap_sh) ref_replay);

  (* Shared loop, virtual dep, WITH same-routine consumer of tap *)
  let o_shr, ctx_shr, dep_shr, tap_shr, out_shr, _, gets_shr, scopes_shr =
    run_variant ~name:"svs_shared_virt_same" ~shared:true ~shield:false ~stored:false
      ~same_routine_out:true
  in
  p "shared (virtual dep, same-routine read): tap and dep stay virtual"
    (L.known_virtual o_shr tap_shr && L.known_virtual o_shr dep_shr);
  p "shared (virtual dep, same-routine read): stored tap retains Get(dep) and no Local_scope(dep)"
    (gets_shr = 1 && scopes_shr = 0);
  p "shared (virtual dep, same-routine read): host read of tap matches replay-time reference"
    (exact (Context.get_values ctx_shr tap_shr) ref_replay);
  p "shared (virtual dep, same-routine read): same-routine out matches replay-time reference"
    (exact (Context.get_values ctx_shr out_shr) ref_replay);

  (* Shared loop, materialized shield *)
  let o_shs, ctx_shs, dep_shs, tap_shs, out_shs, _, gets_shs, scopes_shs =
    run_variant ~name:"svs_shared_shield" ~shared:true ~shield:true ~stored:false
      ~same_routine_out:true
  in
  p "shared (materialized shield): tap stays virtual and dep is non-virtual"
    (L.known_virtual o_shs tap_shs && L.known_non_virtual o_shs dep_shs);
  p "shared (materialized shield): stored tap retains Get(dep) and no Local_scope(dep)"
    (gets_shs = 1 && scopes_shs = 0);
  p "shared (materialized shield): host read of tap matches replay-time reference"
    (exact (Context.get_values ctx_shs tap_shs) ref_replay);
  p "shared (materialized shield): same-routine out matches replay-time reference"
    (exact (Context.get_values ctx_shs out_shs) ref_replay)

(* === Part 3: multi-hop retained chain in one shared loop === *)
let case_retained_chain () =
  let x_vals = Array.init n ~f:(fun i -> Float.of_int (10 + (3 * i))) in
  let build ~tag =
    let x = node (tag ^ "_x") and a = node (tag ^ "_a") and b = node (tag ^ "_b") in
    let c = node (tag ^ "_c") and out = node (tag ^ "_out") in
    let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () in
    let at tn i = L.get tn [| L.iter i |] in
    let llc =
      LL.unflat_lines
        [
          L.loop_n i1 n
            (L.seq
               (L.set_at b (L.iter i1) (L.add (at x i1) (L.c 1.)))
               (L.set_at c (L.iter i1) (L.add (at x i1) (L.c 2.))));
          L.loop_n i2 n
            (L.seq
               (L.set_at a (L.iter i2) (L.add (at b i2) (L.c 10.)))
               (L.seq
                  (L.set_at b (L.iter i2) (L.add (at c i2) (L.c 20.)))
                  (L.set_at c (L.iter i2) (L.add (at x i2) (L.c 30.)))));
          L.loop_n i3 n (L.set_at out (L.iter i3) (at a i3));
        ]
    in
    (x, a, b, c, out, llc)
  in
  let x, a, b, c, out, llc = build ~tag:"rc" in
  let o =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:(L.stored x @ L.stored out) ~name:"vslr_chain" llc)
  in
  p "retained chain: a, b, and c stay virtual"
    (L.known_virtual o a && L.known_virtual o b && L.known_virtual o c);
  p "retained chain: no buffer reads of a, b, or c survive"
    (L.count_get o a = 0 && L.count_get o b = 0 && L.count_get o c = 0);
  let got = L.execute ~name:"vslr_chain" o ~seed:[ (x, x_vals) ] ~read:[ out ] in
  let xm, am, bm, cm, outm, llcm = build ~tag:"rc_m" in
  let o_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize
          ~requests:(L.stored xm @ L.stored outm)
          ~materialized:[ am; bm; cm ] ~name:"vslr_chain_mat" llcm)
  in
  let got_m = L.execute ~name:"vslr_chain_mat" o_m ~seed:[ (xm, x_vals) ] ~read:[ outm ] in
  (* Producer-time (materialized): a reads b before b's sibling update, so a = (x + 1) + 10 = x +
     11. Replay-time (virtual): c = x + 30, b = c + 20 = x + 50, a = b + 10 = x + 60. The two
     readings legitimately differ under recompute-at-read. *)
  let expected_mat = Array.map x_vals ~f:(fun v -> v +. 11.) in
  let expected_replay = Array.map x_vals ~f:(fun v -> v +. 60.) in
  p "retained chain: materialized reference matches producer-time closed form (x + 11)"
    (exact (List.hd_exn got_m) expected_mat);
  p "retained chain: virtual executed out matches replay-time closed form (x + 60)"
    (exact (List.hd_exn got) expected_replay)

(* === Part 4: mutual retained-read cycle across two shared loops === *)
let case_cyclic_retained_reads () =
  let x_vals = Array.init n ~f:(fun i -> Float.of_int (20 + (5 * i))) in
  let build ~tag ~declare_a_virtual =
    let x = node (tag ^ "_x") and a = node (tag ^ "_a") and b = node (tag ^ "_b") in
    let out = node (tag ^ "_out") in
    let requests = L.stored x @ L.stored out @ if declare_a_virtual then L.inlined a else [] in
    let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () and i4 = L.sym () in
    let at tn i = L.get tn [| L.iter i |] in
    let llc =
      LL.unflat_lines
        [
          L.loop_n i1 n
            (L.seq
               (L.set_at a (L.iter i1) (L.add (at x i1) (L.c 1.)))
               (L.set_at b (L.iter i1) (L.add (at x i1) (L.c 2.))));
          L.loop_n i2 n
            (L.seq
               (L.set_at a (L.iter i2) (L.add (at b i2) (L.c 10.)))
               (L.set_at b (L.iter i2) (L.add (at x i2) (L.c 3.))));
          L.loop_n i3 n
            (L.seq
               (L.set_at b (L.iter i3) (L.add (at a i3) (L.c 20.)))
               (L.set_at a (L.iter i3) (L.add (at x i3) (L.c 4.))));
          L.loop_n i4 n (L.set_at out (L.iter i4) (at a i4));
        ]
    in
    (x, a, b, out, requests, llc)
  in
  let x, a, b, out, requests, llc = build ~tag:"cyc_u" ~declare_a_virtual:false in
  let o = with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_cyc_u" llc) in
  p "cyclic retained reads (undecided): cycle breaks by materializing a with 162"
    (Option.equal Tn.equal_provenance (L.rejection_code o a)
       (Some (Tn.Site "162:cyclic-virtual-replay"))
    && L.known_virtual o b);
  let got = L.execute ~name:"vslr_cyc_u" o ~seed:[ (x, x_vals) ] ~read:[ out ] in
  let xm, am, bm, outm, requests, llcm = build ~tag:"cyc_m" ~declare_a_virtual:false in
  let o_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests ~materialized:[ am; bm ] ~name:"vslr_cyc_m" llcm)
  in
  let got_m = L.execute ~name:"vslr_cyc_m" o_m ~seed:[ (xm, x_vals) ] ~read:[ outm ] in
  let expected = Array.map x_vals ~f:(fun v -> v +. 4.) in
  p "cyclic retained reads (undecided): executed out matches materialized run and closed form"
    (exact (List.hd_exn got) expected && exact (List.hd_exn got) (List.hd_exn got_m));

  let _, av, _, _, requests, llc_v = build ~tag:"cyc_v" ~declare_a_virtual:true in
  let refused =
    match
      with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_cyc_v" llc_v)
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"cyclic virtual replay"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name av))
  in
  p "cyclic retained reads (declared virtual): raises named User_error" refused

(* === Part 5: cross-routine retained read when routine B also updates the dependency === *)
let case_inherited_updated_dep () =
  let early = node "iud_early" and dep = node "iud_dep" and tap = node "iud_tap" in
  let out_before = node "iud_out_before" and out_after = node "iud_out_after" in
  let early_vals = Array.init n ~f:(fun i -> Float.of_int (2 + (3 * i))) in
  let at tn i = L.get tn [| L.iter i |] in
  let i1 = L.sym () and i2 = L.sym () in
  let llc_a =
    LL.unflat_lines
      [
        L.loop_n i1 n (L.set_at dep (L.iter i1) (L.add (at early i1) (L.c 5.)));
        L.loop_n i2 n
          (L.seq
             (L.set_at tap (L.iter i2) (L.add (at dep i2) (L.c 10.)))
             (L.set_at dep (L.iter i2) (L.add (at early i2) (L.c 6.))));
      ]
  in
  let i3 = L.sym () and i4 = L.sym () and i5 = L.sym () in
  let llc_b =
    LL.unflat_lines
      [
        L.loop_n i3 n (L.set_at out_before (L.iter i3) (at tap i3));
        L.loop_n i4 n (L.set_at dep (L.iter i4) (L.add (at early i4) (L.c 90.)));
        L.loop_n i5 n (L.set_at out_after (L.iter i5) (at tap i5));
      ]
  in
  let ctx = LL.empty_optimize_ctx () in
  let o_a, o_a_next =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_chain ~requests:(L.stored early) ctx ~name:"vslr_iud_a" llc_a)
  in
  let o_b =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in
          ~requests:(List.concat_map [ early; out_before; out_after ] ~f:L.stored)
          o_a_next ~name:"vslr_iud_b" llc_b)
  in
  p "inherited updated dep: routine A defers both tap and dep"
    (L.known_virtual o_a tap && L.known_virtual o_a dep);
  let got =
    L.execute ~name:"vslr_iud_b" o_b ~seed:[ (early, early_vals) ] ~read:[ out_before; out_after ]
  in
  let got_before, got_after = match got with [ a; b ] -> (a, b) | _ -> assert false in
  p "inherited updated dep: read before local update sees routine A's final dep (early + 16)"
    (exact got_before (Array.map early_vals ~f:(fun v -> v +. 16.)));
  p "inherited updated dep: read after local update sees routine B's dep (early + 100)"
    (exact got_after (Array.map early_vals ~f:(fun v -> v +. 100.)))

(* === Part 6: Codex P1 -- in-loop read before a later sibling initializes a materialized input
   === *)
let case_inloop_uninit_input_after_read () =
  let base = node "p1_base" in
  let dep = node "p1_dep" in
  let reader = node "p1_reader" in
  let late_x = node "p1_late_x" in
  let out_before = node "p1_out_before" in
  let out_after = node "p1_out_after" in
  let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () in
  let at tn i = L.get tn [| L.iter i |] in
  let llc =
    LL.unflat_lines
      [
        L.loop_n i1 n (L.set_at dep (L.iter i1) (L.add (at base i1) (L.tick i1)));
        L.loop_n i2 n
          (LL.unflat_lines
             [
               L.set_at reader (L.iter i2) (L.add (at dep i2) (L.c 10.));
               L.set_at out_before (L.iter i2) (at reader i2);
               L.set_at late_x (L.iter i2) (L.ramp 100. i2);
               L.set_at dep (L.iter i2) (L.add (at late_x i2) (L.c 90.));
             ]);
        L.loop_n i3 n (L.set_at out_after (L.iter i3) (at reader i3));
      ]
  in
  let base_vals = Array.init n ~f:(fun i -> Float.of_int (5 + (2 * i))) in
  let o =
    with_pinned_virtualize_settings (fun () ->
        L.optimize
          ~requests:(List.concat_map [ base; late_x; out_before; out_after ] ~f:L.stored)
          ~name:"vslr_p1" llc)
  in
  p "in-loop late input: dep and reader stay virtual"
    (L.known_virtual o dep && L.known_virtual o reader);
  p "in-loop late input: late_x is not read before write" (not (L.read_before_write o late_x));
  let got =
    L.execute ~name:"vslr_p1" o
      ~seed:[ (base, base_vals); (late_x, L.blank n) ]
      ~read:[ out_before; out_after ]
  in
  let got_before, got_after = match got with [ a; b ] -> (a, b) | _ -> assert false in
  (* Producer-time before late_x: base[i] + (1 + i) + 10 = 16 + 3*i Replay-time after late_x: (100 +
     i) + 90 + 10 = 200 + i *)
  let expected_before = Array.init n ~f:(fun i -> Float.of_int (16 + (3 * i))) in
  let expected_after = Array.init n ~f:(fun i -> Float.of_int (200 + i)) in
  p "in-loop late input: out_before sees pre-loop dep and never reads uninitialized late_x"
    (exact got_before expected_before);
  p "in-loop late input: out_after sees updated dep after late_x is initialized"
    (exact got_after expected_after)

(* === Part 7: mid-write read between two setters of the same candidate in one shared loop === *)
let case_mid_write_read () =
  let build ~tag ~declare_a_virtual =
    let late_x = node (tag ^ "_late_x") and a = node (tag ^ "_a") in
    let out = node (tag ^ "_out") and out_after = node (tag ^ "_out_after") in
    let requests =
      List.concat_map [ late_x; out; out_after ] ~f:L.stored
      @ if declare_a_virtual then L.inlined a else []
    in
    let i1 = L.sym () and i2 = L.sym () in
    let at tn i = L.get tn [| L.iter i |] in
    let llc =
      LL.unflat_lines
        [
          L.loop_n i1 n
            (LL.unflat_lines
               [
                 L.set_at a (L.iter i1) (L.ramp 11. i1);
                 L.set_at out (L.iter i1) (at a i1);
                 L.set_at late_x (L.iter i1) (L.ramp 100. i1);
                 L.set_at a (L.iter i1) (L.add (at late_x i1) (L.c 50.));
               ]);
          L.loop_n i2 n (L.set_at out_after (L.iter i2) (at a i2));
        ]
    in
    (late_x, a, out, out_after, requests, llc)
  in
  let late_x, a, out, out_after, requests, llc = build ~tag:"mw" ~declare_a_virtual:false in
  let o = with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_mw" llc) in
  p "mid-write read (undecided): candidate materializes with 163"
    (Option.equal Tn.equal_provenance (L.rejection_code o a)
       (Some (Tn.Site "163:shared-loop-mid-write-read")));
  let got = L.execute ~name:"vslr_mw" o ~seed:[ (late_x, L.blank n) ] ~read:[ out; out_after ] in
  let got_mid, got_after = match got with [ a; b ] -> (a, b) | _ -> assert false in
  p "mid-write read (undecided): in-loop out sees first write (11 + i)"
    (exact got_mid (Array.init n ~f:(fun i -> Float.of_int (11 + i))));
  p "mid-write read (undecided): post-loop out_after sees second write (150 + i)"
    (exact got_after (Array.init n ~f:(fun i -> Float.of_int (150 + i))));

  let _, av, _, _, requests, llc_v = build ~tag:"mw_v" ~declare_a_virtual:true in
  let refused =
    match
      with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_mw_v" llc_v)
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"shared-loop mid-write read"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name av))
  in
  p "mid-write read (declared virtual): raises named User_error" refused

(* === Part 8: Codex P2 -- dead-arm declared-virtual cycle deferred during speculative capture
   === *)
let case_dead_arm_local_cycle () =
  let x = node "dac_x" and a = node "dac_a" and b = node "dac_b" in
  let w = node "dac_w" and out = node "dac_out" in
  let x_vals = Array.init n ~f:(fun i -> Float.of_int (30 + (4 * i))) in
  let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () and i4 = L.sym () and i5 = L.sym () in
  let at tn i = L.get tn [| L.iter i |] in
  let llc =
    LL.unflat_lines
      [
        L.loop_n i1 n
          (L.seq
             (L.set_at a (L.iter i1) (L.add (at x i1) (L.c 1.)))
             (L.set_at b (L.iter i1) (L.add (at x i1) (L.c 2.))));
        L.loop_n i2 n
          (L.seq
             (L.set_at a (L.iter i2) (L.add (at b i2) (L.c 10.)))
             (L.set_at b (L.iter i2) (L.add (at x i2) (L.c 3.))));
        L.loop_n i3 n
          (L.seq
             (L.set_at b (L.iter i3) (L.add (at a i3) (L.c 20.)))
             (L.set_at a (L.iter i3) (L.add (at x i3) (L.c 4.))));
        L.loop_n i4 n
          (L.set_at w (L.iter i4)
             (L.where_ (L.lt (L.embed i4) (L.ic n)) (L.add (at x i4) (L.c 7.)) (at a i4)));
        L.loop_n i5 n (L.set_at out (L.iter i5) (at w i5));
      ]
  in
  let o =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:(L.stored x @ L.stored out @ L.inlined a) ~name:"vslr_dac" llc)
  in
  p "dead-arm local cycle: undecided capture falls back to 164 and compiles"
    (Option.equal Tn.equal_provenance (L.rejection_code o w)
       (Some (Tn.Rejected (At_capture Capture_cyclic_replay))));
  let got = L.execute ~name:"vslr_dac" o ~seed:[ (x, x_vals) ] ~read:[ out ] in
  p "dead-arm local cycle: live arm executes to x + 7"
    (exact (List.hd_exn got) (Array.map x_vals ~f:(fun v -> v +. 7.)))

(* === Part 9: Codex P2 -- disjoint cell replay a[1,i] -> b[i] -> a[0,i] is not a cycle === *)
let case_disjoint_cell_replay () =
  let mk2 = L.node_factory ~first_id:2510900 ~dims:[| 2; n |] () in
  let x = node "dcr_x" and b = node "dcr_b" and out = node "dcr_out" in
  let a = mk2 "dcr_a" in
  let x_vals = Array.init n ~f:(fun i -> Float.of_int (40 + (3 * i))) in
  let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () and i4 = L.sym () in
  let at1 tn i = L.get tn [| L.iter i |] in
  let at2 row i = L.get a [| L.fixed row; L.iter i |] in
  let set2 row i v = L.set a [| L.fixed row; L.iter i |] v in
  let llc =
    LL.unflat_lines
      [
        L.loop_n i1 n (set2 0 i1 (L.add (at1 x i1) (L.c 1.)));
        L.loop_n i2 n
          (L.seq
             (L.set_at b (L.iter i2) (L.add (at2 0 i2) (L.c 10.)))
             (set2 0 i2 (L.add (at1 x i2) (L.c 2.))));
        L.loop_n i3 n
          (L.seq
             (set2 1 i3 (L.add (at1 b i3) (L.c 20.)))
             (L.set_at b (L.iter i3) (L.add (at1 b i3) (L.c 1.))));
        L.loop_n i4 n (L.set_at out (L.iter i4) (at2 1 i4));
      ]
  in
  let o =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:(L.stored x @ L.stored out @ L.inlined a) ~name:"vslr_dcr" llc)
  in
  p "disjoint cell replay: both a and b stay virtual with no false cycle"
    (L.known_virtual o a && L.known_virtual o b && L.count_get o a = 0 && L.count_get o b = 0);
  let got = L.execute ~name:"vslr_dcr" o ~seed:[ (x, x_vals) ] ~read:[ out ] in
  (* a[0,i] replay = x[i] + 2; b[i] replay = (a[0,i] + 10) + 1 = x[i] + 13; a[1,i] = b[i] + 20 =
     x[i] + 33 *)
  p "disjoint cell replay: executed out matches closed form (x + 33)"
    (exact (List.hd_exn got) (Array.map x_vals ~f:(fun v -> v +. 33.)));

  (* gh-ocannl-2551 (confirm #6 finding #5): observable [tap] retaining [a[1,i]] where [a[0,i]]
     reads a producer-local [Declare_local tmp]. Because [replay_local_deps] tracks active [Set]
     components per node (matching [close_replay_scalar]), revisiting [a] at disjoint row 0
     discovers [tmp]: undecided observable [tap] commits [On_device] ([Observed_reader_reads_local])
     and executes cleanly in a second routine without [tmp] against the materialized oracle, while
     declared-virtual observable [tap] is refused in Routine 1 with [19:declare-local]. *)
  let build_dcr_local ~tag ~declare_tap_virtual ~materialize_tap =
    let x = node (tag ^ "_x") and b = node (tag ^ "_b") in
    let tap = node (tag ^ "_tap") and out2 = node (tag ^ "_out2") in
    let a = mk2 (tag ^ "_a") and tmp_tn = node ~dims:[| 1 |] (tag ^ "_tmp") in
    let requests =
      L.stored x @ L.inlined a @ L.inlined tmp_tn
      @
      if materialize_tap then L.stored tap
      else [ (tap, Tn.Observe) ] @ if declare_tap_virtual then L.inlined tap else []
    in
    let tmp = LL.get_scope tmp_tn in
    let i1 = L.sym () and i2 = L.sym () and i3 = L.sym () and i4 = L.sym () in
    let at1 tn i = L.get tn [| L.iter i |] in
    let at2 row i = L.get a [| L.fixed row; L.iter i |] in
    let set2 row i v = L.set a [| L.fixed row; L.iter i |] v in
    let llc1 =
      LL.unflat_lines
        (L.define_local tmp (L.c 2.)
        @ [
            L.loop_n i1 n (set2 0 i1 (L.add (at1 x i1) (L.c 1.)));
            L.loop_n i2 n
              (L.seq
                 (L.set_at b (L.iter i2) (L.add (at2 0 i2) (L.c 10.)))
                 (set2 0 i2 (L.add (at1 x i2) (LL.Get_local tmp))));
            L.loop_n i3 n
              (LL.unflat_lines
                 [
                   set2 1 i3 (L.add (at1 b i3) (L.c 20.));
                   L.set_at b (L.iter i3) (L.add (at1 b i3) (L.c 1.));
                   L.set_at tap (L.iter i3) (at2 1 i3);
                 ]);
          ])
    in
    let llc2 = L.loop_n i4 n (L.set_at out2 (L.iter i4) (at1 tap i4)) in
    (requests, llc1, llc2, x, tap, out2)
  in
  let requests, llc1_u, llc2_u, x_u, tap_u, out2_u =
    build_dcr_local ~tag:"dcrlu" ~declare_tap_virtual:false ~materialize_tap:false
  in
  let o1_u =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"vslr_dcrlu_r1" llc1_u)
  in
  p
    "disjoint cell replay (local): undecided observable tap commits On_device \
     (Observed_reader_reads_local)"
    (Option.equal Tn.equal_provenance (L.rejection_code o1_u tap_u)
       (Some Tn.Observed_reader_reads_local)
    && L.known_non_virtual o1_u tap_u
    && not (L.known_local o1_u tap_u));
  let ctx1_u = L.run ~name:"vslr_dcrlu_r1" o1_u ~seed:[ (x_u, x_vals) ] in
  let o2_u =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in ~requests:(L.stored out2_u) (L.linked_state ctx1_u o1_u) ~name:"vslr_dcrlu_r2"
          llc2_u)
  in
  p "disjoint cell replay (local): R2 reads tap from buffer without tmp" (L.count_get o2_u tap_u = 1);
  let got_u =
    List.hd_exn
      (L.execute ~ctx:ctx1_u ~name:"vslr_dcrlu_r2" o2_u
         ~seed:[ (out2_u, L.blank n) ]
         ~read:[ out2_u ])
  in
  let requests, llc1_m, llc2_m, x_m, _, out2_m =
    build_dcr_local ~tag:"dcrlm" ~declare_tap_virtual:false ~materialize_tap:true
  in
  let o1_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"vslr_dcrlm_r1" llc1_m)
  in
  let ctx1_m = L.run ~name:"vslr_dcrlm_r1" o1_m ~seed:[ (x_m, x_vals) ] in
  let o2_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in ~requests:(L.stored out2_m) (L.linked_state ctx1_m o1_m) ~name:"vslr_dcrlm_r2"
          llc2_m)
  in
  let got_m =
    List.hd_exn
      (L.execute ~ctx:ctx1_m ~name:"vslr_dcrlm_r2" o2_m
         ~seed:[ (out2_m, L.blank n) ]
         ~read:[ out2_m ])
  in
  p "disjoint cell replay (local): R2 out2 agrees with materialized two-routine oracle"
    (exact got_u got_m);

  let requests, llc1_dv, _, _, tap_dv, _ =
    build_dcr_local ~tag:"dcrldv" ~declare_tap_virtual:true ~materialize_tap:false
  in
  let dv_rejected =
    match
      with_pinned_virtualize_settings (fun () ->
          L.optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"vslr_dcrldv_r1" llc1_dv)
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tap_dv))
  in
  p
    "disjoint cell replay (local): declared-virtual observable tap is refused in R1 with \
     19:declare-local"
    dv_rejected

(* === Part 10: gh-ocannl-2562 -- observable-scope retraction inside optim_ctx.computations === *)
let case_observable_retraction_in_computations () =
  let w_offset i = L.add (L.c 100.) (L.mul (L.c 3.) (L.embed i)) in
  let build_r1 ~tag =
    let loc = node (tag ^ "_loc") in
    let v_loc = node (tag ^ "_les_v_loc") in
    let v_reader = node (tag ^ "_v_reader") in
    let w = node (tag ^ "_w") in
    let out_replay = node (tag ^ "_out_replay") in
    let i4 = L.sym () and i5 = L.sym () in
    let llc =
      LL.unflat_lines
      @@ extent20_shared_loop_prefix ~loc ~v_loc ~v_reader ()
      @ [
          L.loop ~upto:(n - 1) i4
            (L.set_at w (L.iter i4) (L.add (L.get v_reader [| L.iter i4 |]) (w_offset i4)));
          L.loop ~upto:(n - 1) i5
            (L.set_at out_replay (L.iter i5)
               (L.add (L.add (L.get v_loc [| L.iter i5 |]) (L.c 10.)) (w_offset i5)));
        ]
    in
    (loc, v_loc, v_reader, w, out_replay, llc)
  in
  (* Expected values: loc[i] = 210 + 20*i W1: v_loc[i] = 211 + 21*i => producer-time v_reader[i] =
     221 + 21*i => producer-time w[i] = (221 + 21*i) + (100 + 3*i) = 321 + 24*i W2: v_loc[i] = 212 +
     22*i => post-W2 replay w[i] = (222 + 22*i) + (100 + 3*i) = 322 + 25*i *)
  let expected_producer_w = Array.init n ~f:(fun i -> Float.of_int (321 + (24 * i))) in
  let expected_replay_w = Array.init n ~f:(fun i -> Float.of_int (322 + (25 * i))) in
  let _, v_loc_m, v_reader_m, w_m, out_replay_m, llc_m = build_r1 ~tag:"orc_m" in
  let o_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize
          ~requests:(L.stored out_replay_m @ [ (v_reader_m, Tn.Observe); (w_m, Tn.Observe) ])
          ~materialized:[ v_loc_m; v_reader_m; w_m ] ~name:"vslr_orc_mat" llc_m)
  in
  let got_m = L.execute ~name:"vslr_orc_mat" o_m ~seed:[] ~read:[ w_m; out_replay_m ] in
  let mat_w, mat_replay_w = match got_m with [ a; b ] -> (a, b) | _ -> assert false in
  p "observable retraction (computations): materialized w reference matches closed form"
    (exact mat_w expected_producer_w);
  p "observable retraction (computations): materialized post-W2 reference matches closed form"
    (exact mat_replay_w expected_replay_w);

  let loc, v_loc, v_reader, w, out_replay, llc_r1 = build_r1 ~tag:"orc" in
  let o1 =
    with_pinned_virtualize_settings (fun () ->
        L.optimize_in
          ~requests:(L.stored out_replay @ [ (v_reader, Tn.Observe) ])
          (LL.empty_optimize_ctx ()) ~name:"vslr_orc_r1" llc_r1)
  in
  let ctx1 = L.run ~ctx:(Context.auto ()) ~name:"vslr_orc_r1" o1 ~seed:[] in
  p "observable retraction (computations): loc settles Local and v_loc stays Virtual"
    (L.linked_local ctx1 loc && L.known_virtual o1 v_loc);
  p "observable retraction (computations): v_reader materializes On_device and w stays Virtual"
    ((match Context.observability ctx1 v_reader with Context.Stored -> true | _ -> false)
    && L.known_virtual o1 w);
  let v_reader_gets, v_reader_scopes =
    stored_reader_shape o1.LL.optimize_ctx ~self:v_reader ~dep:v_loc
  in
  p
    "observable retraction (computations): stored v_reader retains Get(v_loc) and no \
     Local_scope(v_loc)"
    (v_reader_gets = 1 && v_reader_scopes = 0);
  let w_gets, w_scopes = stored_reader_shape o1.LL.optimize_ctx ~self:w ~dep:v_reader in
  p
    "observable retraction (computations): stored w retracts to Get(v_reader) and retains no \
     Local_scope(v_reader)"
    (w_gets = 1 && w_scopes = 0);
  p "observable retraction (computations): routine 1 out_replay witnesses post-W2 v_loc"
    (exact (Context.get_values ctx1 out_replay) mat_replay_w);

  (* Observable readers are classified together before v_reader shields w from loc. Observe alone
     would materialize w too. Keep the undecided arm above for the optimizer's choice and require
     that same virtual placement for the host read. *)
  case "observable-retraction-host-readback" (fun () ->
      let o_host =
        with_pinned_virtualize_settings (fun () ->
            L.optimize
              ~requests:
                (L.stored out_replay @ L.inlined w @ [ (v_reader, Tn.Observe); (w, Tn.Observe) ])
              ~name:"vslr_orc_host" llc_r1)
      in
      let ctx_host = L.run ~ctx:(Context.auto ()) ~name:"vslr_orc_host" o_host ~seed:[] in
      p "observable retraction (computations): w is Recomputable for host readback"
        (match Context.observability ctx_host w with Context.Recomputable -> true | _ -> false);
      p
        "observable retraction (computations): Context.get_values on w agrees with materialized \
         producer-time w"
        (exact (Context.get_values ctx_host w) mat_w));

  (* Second routine covering [loc] with the same producer value [210 + 20*i], on a fresh copy of
     routine 1's linked state: without retraction inside [optim_ctx.computations], [w] keeps
     [Local_scope(v_reader)] reading [loc], compiles cleanly because [loc] is covered, and silently
     computes post-W2 [322 + 25*i] instead of [v_reader]'s stored producer-time value [321 +
     24*i]. *)
  case "observable-retraction-r2-covered" (fun () ->
      let out_r2_recomp = node "orc_out_r2_recomp" in
      let llc_r2_recomp =
        let i_loc = L.sym () and i_out = L.sym () in
        LL.unflat_lines
          [
            L.loop_n i_loc n
              (L.set_at loc (L.iter i_loc) (L.add (L.c 210.) (L.mul (L.c 20.) (L.embed i_loc))));
            L.loop_n i_out n (L.set_at out_r2_recomp (L.iter i_out) (L.get w [| L.iter i_out |]));
          ]
      in
      let o2_recomp =
        with_pinned_virtualize_settings (fun () ->
            L.optimize_in ~requests:(L.stored out_r2_recomp) (L.linked_state ctx1 o1)
              ~name:"vslr_orc_r2_recomp" llc_r2_recomp)
      in
      let ctx2_recomp = L.run ~ctx:ctx1 ~name:"vslr_orc_r2_recomp" o2_recomp ~seed:[] in
      p
        "observable retraction (computations): routine 2 (with loc covered) replays w from \
         v_reader buffer"
        (L.count_get o2_recomp v_reader = 1 && L.count_get o2_recomp loc = 0);
      p
        "observable retraction (computations): routine 2 (with loc covered) agrees with \
         materialized producer-time w"
        (exact (Context.get_values ctx2_recomp out_r2_recomp) mat_w));

  (* Second routine without touching [loc], on its own copy of that state: succeeds only once [w]'s
     stored computation drops its [Local_scope(v_reader)] reference to [loc]. *)
  case "observable-retraction-r2-direct" (fun () ->
      let out_r2_direct = node "orc_out_r2_direct" in
      let llc_r2_direct =
        let i_out = L.sym () in
        L.loop_n i_out n (L.set_at out_r2_direct (L.iter i_out) (L.get w [| L.iter i_out |]))
      in
      let o2_direct =
        with_pinned_virtualize_settings (fun () ->
            L.optimize_in ~requests:(L.stored out_r2_direct) (L.linked_state ctx1 o1)
              ~name:"vslr_orc_r2_direct" llc_r2_direct)
      in
      let ctx2_direct = L.run ~ctx:ctx1 ~name:"vslr_orc_r2_direct" o2_direct ~seed:[] in
      p "observable retraction (computations): routine 2 (direct) replays w from v_reader buffer"
        (L.count_get o2_direct v_reader = 1 && L.count_get o2_direct loc = 0);
      p
        "observable retraction (computations): routine 2 (direct) agrees with materialized \
         producer-time w"
        (exact (Context.get_values ctx2_direct out_r2_direct) mat_w))

(* === Part 11: gh-ocannl-2551 -- dead-arm mid-write read (165:capture-mid-write-read) and inner
   loop candidates nested inside an outer shared loop === *)
let case_dead_arm_mid_write_read () =
  let x_vals = Array.init n ~f:(fun i -> Float.of_int (30 + (4 * i))) in
  let build ~tag ~outer_n ~cond_bound ~read_a_arm ~declare_a_virtual ~declare_w_virtual =
    let x = node (tag ^ "_x") in
    let a = node ~dims:[| outer_n |] (tag ^ "_a") in
    let b = node ~dims:[| outer_n |] (tag ^ "_b") in
    let w = node (tag ^ "_w") in
    let out_w = node (tag ^ "_out_w") in
    let out_a = node ~dims:[| outer_n |] (tag ^ "_out_a") in
    let out_b = node ~dims:[| outer_n |] (tag ^ "_out_b") in
    let requests =
      List.concat_map [ x; out_w; out_a; out_b ] ~f:L.stored
      @ (if declare_a_virtual then L.inlined a else [])
      @ if declare_w_virtual then L.inlined w else []
    in
    let at tn s = L.get tn [| L.iter s |] in
    let i = L.sym () and j = L.sym () and k1 = L.sym () and k2 = L.sym () and k3 = L.sym () in
    let live_w = L.add (at x j) (L.add (L.c 10.) (L.mul (L.c 2.) (L.embed j))) in
    let w_rhs =
      if read_a_arm then L.where_ (L.lt (L.embed j) (L.ic cond_bound)) live_w (at a i)
      else L.add (at w j) live_w
    in
    let llc =
      LL.unflat_lines
      @@ (if read_a_arm then [] else [ L.zero w ])
      @ [
          L.loop_n i outer_n
            (LL.unflat_lines
               [
                 L.set_at a (L.iter i) (L.add (at x i) (L.tick i));
                 L.set_at b (L.iter i) (L.add (at x i) (L.add (L.c 7.) (L.embed i)));
                 L.loop_n j n (L.set_at w (L.iter j) w_rhs);
                 L.set_at a (L.iter i)
                   (L.add (at x i) (L.add (L.c 50.) (L.mul (L.c 3.) (L.embed i))));
               ]);
          L.loop_n k1 n (L.set_at out_w (L.iter k1) (at w k1));
          L.loop_n k2 outer_n (L.set_at out_a (L.iter k2) (at a k2));
          L.loop_n k3 outer_n (L.set_at out_b (L.iter k3) (at b k3));
        ]
    in
    (x, a, b, w, out_w, out_a, out_b, requests, llc)
  in
  (* Expected values: x[i] = 30 + 4*i; W1: a[i] = 31 + 5*i; b[i] = 37 + 5*i; live w[j] = 40 + 6*j;
     W2: a[i] = 80 + 7*i. *)
  let expected_w_live = Array.init n ~f:(fun j -> Float.of_int (40 + (6 * j))) in
  let expected_a outer_n = Array.init outer_n ~f:(fun i -> Float.of_int (80 + (7 * i))) in
  let expected_b outer_n = Array.init outer_n ~f:(fun i -> Float.of_int (37 + (5 * i))) in

  (* 11a: dead arm (j < n), declared-virtual a, undecided w -> 165:capture-mid-write-read, compiles,
     and executes in parity with materialized oracle. *)
  let x, a, b, w, out_w, out_a, out_b, requests, llc =
    build ~tag:"dmw_dead" ~outer_n:n ~cond_bound:n ~read_a_arm:true ~declare_a_virtual:true
      ~declare_w_virtual:false
  in
  let o =
    with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_dmw_dead" llc)
  in
  p "dead-arm mid-write read: undecided inner w falls back to 165 and compiles"
    (Option.equal Tn.equal_provenance (L.rejection_code o w)
       (Some (Tn.Rejected (At_capture Capture_mid_write_read))));
  p "dead-arm mid-write read: outer candidates a and b stay virtual"
    (L.known_virtual o a && L.known_virtual o b);
  let got = L.execute ~name:"vslr_dmw_dead" o ~seed:[ (x, x_vals) ] ~read:[ out_w; out_a; out_b ] in
  let xm, am, bm, wm, out_wm, out_am, out_bm, requests, llc_m =
    build ~tag:"dmw_dead_m" ~outer_n:n ~cond_bound:n ~read_a_arm:true ~declare_a_virtual:false
      ~declare_w_virtual:false
  in
  let o_m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests ~materialized:[ am; bm; wm ] ~name:"vslr_dmw_dead_m" llc_m)
  in
  let got_m =
    L.execute ~name:"vslr_dmw_dead_m" o_m ~seed:[ (xm, x_vals) ] ~read:[ out_wm; out_am; out_bm ]
  in
  let gw, ga, gb = match got with [ a; b; c ] -> (a, b, c) | _ -> assert false in
  let mw, ma, mb = match got_m with [ a; b; c ] -> (a, b, c) | _ -> assert false in
  p "dead-arm mid-write read: executed w, a, b match closed forms and materialized oracle"
    (exact gw expected_w_live
    && exact ga (expected_a n)
    && exact gb (expected_b n)
    && exact gw mw && exact ga ma && exact gb mb);

  (* 11b: live-arm control (j < n - 1), declared-virtual a, undecided w -> raises named shared-loop
     mid-write error; materialized oracle executes and discriminates W1 from both the live arm and
     W2 at cell n - 1. *)
  let _, al, _, _, _, _, _, requests, llc_l =
    build ~tag:"dmw_live" ~outer_n:n ~cond_bound:(n - 1) ~read_a_arm:true ~declare_a_virtual:true
      ~declare_w_virtual:false
  in
  let live_refused =
    match
      with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_dmw_live" llc_l)
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"shared-loop mid-write read"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name al))
  in
  p "dead-arm mid-write read (live-arm control): raises named User_error" live_refused;
  let xlm, alm, blm, wlm, out_wlm, out_alm, out_blm, requests, llc_lm =
    build ~tag:"dmw_live_m" ~outer_n:n ~cond_bound:(n - 1) ~read_a_arm:true ~declare_a_virtual:false
      ~declare_w_virtual:false
  in
  let o_lm =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests ~materialized:[ alm; blm; wlm ] ~name:"vslr_dmw_live_m" llc_lm)
  in
  let got_lm =
    L.execute ~name:"vslr_dmw_live_m" o_lm
      ~seed:[ (xlm, x_vals) ]
      ~read:[ out_wlm; out_alm; out_blm ]
  in
  let mlw = List.hd_exn got_lm in
  let expected_w_live_arm =
    Array.init n ~f:(fun j ->
        if j < n - 1 then expected_w_live.(j) else Float.of_int (31 + (5 * (n - 1))))
  in
  p "dead-arm mid-write read (live-arm control): materialized oracle reads W1 at cell n - 1"
    (exact mlw expected_w_live_arm
    && (not (Float.equal mlw.(n - 1) expected_w_live.(n - 1)))
    && not (Float.equal mlw.(n - 1) (expected_a n).(n - 1)));

  (* 11c: dead arm with declared-virtual w -> raises named mid-write User_error. *)
  let _, av, _, _, _, _, _, requests, llc_v =
    build ~tag:"dmw_dv" ~outer_n:n ~cond_bound:n ~read_a_arm:true ~declare_a_virtual:true
      ~declare_w_virtual:true
  in
  let dv_refused =
    match
      with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_dmw_dv" llc_v)
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"shared-loop mid-write read"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name av))
  in
  p "dead-arm mid-write read (declared-virtual w): raises named User_error" dv_refused;

  (* 11d: without the mid-write read, accumulating w[j] += 40 + 6*j detects lost repetitions: a
     width-4 outer loop rejects w honestly as 147 (not bare-statement 9) and accumulates 4*(40 +
     6*j), while a width-1 outer loop virtualizes w alongside a and b and accumulates once. *)
  let x4, a4, b4, w4, out_w4, out_a4, out_b4, requests, llc4 =
    build ~tag:"dmw_w4" ~outer_n:n ~cond_bound:n ~read_a_arm:false ~declare_a_virtual:true
      ~declare_w_virtual:false
  in
  let o4 =
    with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_dmw_w4" llc4)
  in
  p "nested inner loop (width-4 outer, no mid-write read): w is rejected with 147 (not 9)"
    (Option.equal Tn.equal_provenance (L.rejection_code o4 w4)
       (Some (Tn.Rejected (At_capture Enclosing_repetition_loop)))
    && L.known_virtual o4 a4 && L.known_virtual o4 b4);
  let got4 =
    L.execute ~name:"vslr_dmw_w4" o4 ~seed:[ (x4, x_vals) ] ~read:[ out_w4; out_a4; out_b4 ]
  in
  let x4m, a4m, b4m, w4m, out_w4m, out_a4m, out_b4m, requests, llc4m =
    build ~tag:"dmw_w4m" ~outer_n:n ~cond_bound:n ~read_a_arm:false ~declare_a_virtual:false
      ~declare_w_virtual:false
  in
  let o4m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests ~materialized:[ a4m; b4m; w4m ] ~name:"vslr_dmw_w4m" llc4m)
  in
  let got4m =
    L.execute ~name:"vslr_dmw_w4m" o4m ~seed:[ (x4m, x_vals) ] ~read:[ out_w4m; out_a4m; out_b4m ]
  in
  let expected_w4 = Array.map expected_w_live ~f:(fun v -> Float.of_int n *. v) in
  let g4w, g4a, g4b = match got4 with [ a; b; c ] -> (a, b, c) | _ -> assert false in
  p
    "nested inner loop (width-4 outer, no mid-write read): accumulates all repetitions and matches \
     materialized oracle"
    (exact g4w expected_w4
    && exact g4a (expected_a n)
    && exact g4b (expected_b n)
    && Array.equal Float.equal (Array.concat got4) (Array.concat got4m));

  let x1, a1, b1, w1, out_w1, out_a1, out_b1, requests, llc1 =
    build ~tag:"dmw_w1" ~outer_n:1 ~cond_bound:n ~read_a_arm:false ~declare_a_virtual:true
      ~declare_w_virtual:false
  in
  let o1 =
    with_pinned_virtualize_settings (fun () -> L.optimize ~requests ~name:"vslr_dmw_w1" llc1)
  in
  p "nested inner loop (width-1 outer, no mid-write read): a, b, and w all stay virtual"
    (L.known_virtual o1 a1 && L.known_virtual o1 b1 && L.known_virtual o1 w1
    && L.count_get o1 w1 = 0);
  let got1 =
    L.execute ~name:"vslr_dmw_w1" o1 ~seed:[ (x1, x_vals) ] ~read:[ out_w1; out_a1; out_b1 ]
  in
  let x1m, a1m, b1m, w1m, out_w1m, out_a1m, out_b1m, requests, llc1m =
    build ~tag:"dmw_w1m" ~outer_n:1 ~cond_bound:n ~read_a_arm:false ~declare_a_virtual:false
      ~declare_w_virtual:false
  in
  let o1m =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests ~materialized:[ a1m; b1m; w1m ] ~name:"vslr_dmw_w1m" llc1m)
  in
  let got1m =
    L.execute ~name:"vslr_dmw_w1m" o1m ~seed:[ (x1m, x_vals) ] ~read:[ out_w1m; out_a1m; out_b1m ]
  in
  let g1w, g1a, g1b = match got1 with [ a; b; c ] -> (a, b, c) | _ -> assert false in
  p "nested inner loop (width-1 outer, no mid-write read): matches closed forms and materialized"
    (exact g1w expected_w_live
    && exact g1a (expected_a 1)
    && exact g1b (expected_b 1)
    && Array.equal Float.equal (Array.concat got1) (Array.concat got1m))

let () =
  case "local-shared-loop-downstream" (fun () ->
      case_local_shared_loop ~label:"local shared loop (downstream out)" ~tag:"lsd"
        ~in_loop_out:false ~observable_reader:false);
  case "local-shared-loop-inloop" (fun () ->
      case_local_shared_loop ~label:"local shared loop (in-loop out)" ~tag:"lsi" ~in_loop_out:true
        ~observable_reader:false);
  case "local-shared-loop-observable" (fun () ->
      case_local_shared_loop ~label:"local shared loop (observable reader)" ~tag:"lso"
        ~in_loop_out:false ~observable_reader:true);
  case "shared-vs-split" case_shared_vs_split;
  case "retained-chain" case_retained_chain;
  case "cyclic-retained-reads" case_cyclic_retained_reads;
  case "inherited-updated-dep" case_inherited_updated_dep;
  case "inloop-uninit-input-after-read" case_inloop_uninit_input_after_read;
  case "mid-write-read" case_mid_write_read;
  case "dead-arm-local-cycle" case_dead_arm_local_cycle;
  case "disjoint-cell-replay" case_disjoint_cell_replay;
  case "observable-retraction-in-computations" case_observable_retraction_in_computations;
  case "dead-arm-mid-write-read" case_dead_arm_mid_write_read;
  printf "%!"
