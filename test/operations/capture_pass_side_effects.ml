(* gh-ocannl-1551, item 2: what a capture walk (phase 1 of a shared [For_loop]'s candidate in
   [Low_level.virtual_llc]) does to code its template drops, executed against the reading where it
   cannot matter.

   Duplicate store: a node stored per statement INSIDE a capture walk -- possible only when every
   enclosing loop its index omits has width 1, or the store is refused as [147], and when its
   right-hand side reads no loop-varying operand, or it is refused as [9] -- was stored once per
   phase-1 walk and again by the emit walk, and [check_and_store_virtual] prepends components: a
   non-idempotent accumulation replayed once per walk. [zero y; for i<1 { w[i] := x[i] + 1; for j<4
   { y[j] := y[j] + k[0] } }]: [y] must hold exactly one accumulating component and execute to
   [k[0]], with one and three candidates sharing the width-1 loop, and with a later candidate
   reading [y] in the same body (the capture walk needs [y]'s computation while it walks, so the
   walk's own store of it cannot simply be skipped).

   Dead sibling arm: the capture walk holds the CANDIDATE's write-index loops opaque for every
   setter, so it walked a materialized sibling's arm that the emit walk decides dead -- inlining
   there committed a local producer it could not serve [Never_virtual] (placement), or registered an
   inherited template's reads as spliced (interface), for a read that never executes. The sibling
   [o2[i] := where (i < 4) x[i] r[i]] shares the loop with the candidate [w].

   Each case also executes against the same program with the node in question materialized. *)

open Base
open Ll_test
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode

let stored_nodes nodes = List.concat_map nodes ~f:stored
let dim = 4
let mk = node_factory ~first_id:15510 ~dims:[| dim |] ()
let x_vals = Array.init dim ~f:(fun i -> 40. +. Float.of_int i)
let k_val = 7.

let inputs (o : LL.optimized) =
  let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o) in
  ins

(* The [Set]s of [tn] across every component the lineage stored for it. *)
let stored_sets (ctx : LL.optimize_ctx) tn =
  Option.value_map (Map.find ctx.LL.computations tn) ~default:0 ~f:(fun comps ->
      List.sum
        (module Int)
        comps
        ~f:(fun (_, body) ->
          count_stmt ~f:(function LL.Set { tn = t; _ } -> Tn.equal t tn | _ -> false) body))

(* [zero y; for i<1 { w_1[i] := x[i] + 1; ...; w_n[i] := x[i] + n; for j<4 { y[j] += k[0] }; reader
   }; out_y[j] := y[j]; out_k[0] := w_k[0]], where the optional [reader] is a later candidate [r[i]
   := y[i] + 1] of the same loop. *)
let case_duplicate ~label ~tag ~candidates ~with_reader =
  let build ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k0 = mk ~dims:[| 1 |] (tag ^ "k") in
    let y = mk (tag ^ "y") in
    let out_y = mk (tag ^ "outy") in
    let ws = List.init candidates ~f:(fun k -> mk ~dims:[| 1 |] (tag ^ "w" ^ Int.to_string k)) in
    let outs =
      List.init candidates ~f:(fun k -> mk ~dims:[| 1 |] (tag ^ "outw" ^ Int.to_string k))
    in
    let r = mk ~dims:[| 1 |] (tag ^ "r") and out_r = mk ~dims:[| 1 |] (tag ^ "outr") in
    let requests =
      stored_nodes ([ x; k0; out_y; out_r ] @ outs) @ if materialize_y then stored y else []
    in
    let i = sym () and j = sym () and s2 = sym () in
    let setters =
      List.mapi ws ~f:(fun k w ->
          set w [| iter i |] (add (get x [| iter i |]) (c (Float.of_int (k + 1)))))
    in
    let acc = loop_n j dim (set y [| iter j |] (add (get y [| iter j |]) (get k0 [| fixed 0 |]))) in
    let reader =
      if with_reader then [ set r [| iter i |] (add (get y [| iter i |]) (c 1.)) ] else []
    in
    let reads =
      List.map2_exn ws outs ~f:(fun w out -> set out [| fixed 0 |] (get w [| fixed 0 |]))
      @ if with_reader then [ set out_r [| fixed 0 |] (get r [| fixed 0 |]) ] else []
    in
    let llc =
      List.reduce_exn ~f:seq
        ([
           zero y;
           loop ~upto:0 i (List.reduce_exn ~f:seq (setters @ [ acc ] @ reader));
           loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
         ]
        @ reads)
    in
    let seed =
      [ (x, [| 5. |]); (k0, [| k_val |]); (out_y, blank dim); (out_r, blank 1) ]
      @ List.map outs ~f:(fun o -> (o, blank 1))
    in
    let read = (out_y :: outs) @ if with_reader then [ out_r ] else [] in
    (requests, llc, y, r, seed, read)
  in
  let ctx = LL.empty_optimize_ctx () in
  let requests, llc, y, r, seed, read = build ~materialize_y:false in
  match
    try Ok (optimize_in ~requests ctx ~name:("cpse_" ^ tag) llc)
    with Utils.User_error msg -> Error msg
  with
  | Error msg -> p (label ^ ": the routine compiles (refused: " ^ msg ^ ")") false
  | Ok o ->
      p (label ^ ": y is deferred") (known_virtual o y);
      if with_reader then p (label ^ ": later reader r is deferred") (known_virtual o r);
      p
        (label ^ ": y holds exactly one accumulating component")
        (stored_sets o.LL.optimize_ctx y = 1);
      let got = execute ~name:("cpse_" ^ tag) o ~seed ~read in
      p_all
        (label ^ ": y executes to k, accumulated once")
        (Array.to_list (List.hd_exn got))
        ~f:(Float.equal k_val);
      let requests, llc_m, _, _, seed_m, read_m = build ~materialize_y:true in
      let got_m =
        execute
          ~name:("cpse_" ^ tag ^ "_m")
          (optimize ~requests ~name:("cpse_" ^ tag ^ "_m") llc_m)
          ~seed:seed_m ~read:read_m
      in
      p_all2
        (label ^ ": the deferred reading agrees with the materialized one")
        (Array.concat got) (Array.concat got_m) ~f:Float.equal

(* gh-ocannl-2551 (replacing gh-ocannl-1620's stated boundary): [zero y; for i<1 { w[i] := x[i] + 1;
   for j<4 { y[j] += k[j] } }], the accumulation of [case_duplicate] with a LOOP-VARYING operand.
   Outer Phase 1 defers nested-loop candidates ([nested_loop_candidates]) out of per-statement
   [store_statement] and retains reads of them in [store_pf], so Phase 2 captures [y] at its own
   loop [j] instead of rejecting the bare inner setter with [9:sibling-escaping-read-index]. Both
   [w] and [y] stay virtual, matching the [materialize_w] control and the materialized oracle. *)
let case_nested_under_width1 () =
  let label = "nested loop under a width-1 capture" and tag = "nw" in
  let k_vals = Array.init dim ~f:(fun j -> 3. +. (10. *. Float.of_int j)) in
  let build ~sfx ~materialize_w ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x" ^ sfx) and k = mk (tag ^ "k" ^ sfx) in
    let w = mk ~dims:[| 1 |] (tag ^ "w" ^ sfx) and y = mk (tag ^ "y" ^ sfx) in
    let out_y = mk (tag ^ "outy" ^ sfx) and out_w = mk ~dims:[| 1 |] (tag ^ "outw" ^ sfx) in
    let requests =
      stored_nodes [ x; k; out_y; out_w ]
      @ (if materialize_w then stored w else [])
      @ if materialize_y then stored y else []
    in
    let i = sym () and j = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          zero y;
          loop ~upto:0 i
            (seq
               (set w [| iter i |] (add (get x [| iter i |]) (c 1.)))
               (loop_n j dim (set y [| iter j |] (add (get y [| iter j |]) (get k [| iter j |])))));
          loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
          set out_w [| fixed 0 |] (get w [| fixed 0 |]);
        ]
    in
    let seed = [ (x, [| 5. |]); (k, k_vals); (out_y, blank dim); (out_w, blank 1) ] in
    (requests, llc, w, y, seed, [ out_y; out_w ])
  in
  let run ~sfx ~materialize_w ~materialize_y =
    let ctx = LL.empty_optimize_ctx () in
    let requests, llc, w, y, seed, read = build ~sfx ~materialize_w ~materialize_y in
    let o = optimize_in ~requests ctx ~name:("cpse_" ^ tag ^ sfx) llc in
    (o.LL.optimize_ctx, o, w, y, execute ~name:("cpse_" ^ tag ^ sfx) o ~seed ~read)
  in
  let ctx, o, w, y, got = run ~sfx:"" ~materialize_w:false ~materialize_y:false in
  p (label ^ ": w is deferred") (known_virtual o w);
  p (label ^ ": y is deferred at its own loop (not rejected by outer Phase 1)") (known_virtual o y);
  p
    (label ^ ": y holds exactly one accumulating component and no buffer read survives")
    (stored_sets ctx y = 1 && count_get o y = 0);
  p_all2 (label ^ ": y executes to k") (List.hd_exn got) k_vals ~f:Float.equal;
  let _, o_w, _, y_w, got_w = run ~sfx:"w" ~materialize_w:true ~materialize_y:false in
  p (label ^ ": with w materialized, y is captured at its own loop") (known_virtual o_w y_w);
  let _, _, _, _, got_m = run ~sfx:"m" ~materialize_w:false ~materialize_y:true in
  p_all2
    (label ^ ": every reading agrees with the materialized one")
    (Array.concat (got @ got_w))
    (Array.concat (got_m @ got_m))
    ~f:Float.equal

(* gh-ocannl-2551: loop-varying inner candidate [y[j] += k[j]] read by a later outer candidate [r[i]
   := y[i] + 1], plus a declared-virtual inner candidate (which crashed with [User_error] on base
   when outer Phase 1 ran bare-statement [store_statement]). *)
let case_nested_reader_and_declared_virtual () =
  let k_vals = Array.init dim ~f:(fun j -> 4. +. (11. *. Float.of_int j)) in
  let build_reader ~tag ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k = mk (tag ^ "k") in
    let w = mk ~dims:[| 1 |] (tag ^ "w") and y = mk (tag ^ "y") in
    let r = mk ~dims:[| 1 |] (tag ^ "r") in
    let out_y = mk (tag ^ "outy") and out_w = mk ~dims:[| 1 |] (tag ^ "outw") in
    let out_r = mk ~dims:[| 1 |] (tag ^ "outr") in
    let requests =
      stored_nodes [ x; k; out_y; out_w; out_r ] @ if materialize_y then stored y else []
    in
    let i = sym () and j = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          zero y;
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 set w [| iter i |] (add (get x [| iter i |]) (c 1.));
                 loop_n j dim (set y [| iter j |] (add (get y [| iter j |]) (get k [| iter j |])));
                 set r [| iter i |] (add (get y [| iter i |]) (c 1.));
               ]);
          loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
          set out_w [| fixed 0 |] (get w [| fixed 0 |]);
          set out_r [| fixed 0 |] (get r [| fixed 0 |]);
        ]
    in
    let seed =
      [ (x, [| 5. |]); (k, k_vals); (out_y, blank dim); (out_w, blank 1); (out_r, blank 1) ]
    in
    (requests, llc, w, y, r, seed, [ out_y; out_w; out_r ])
  in
  let label = "nested loop-varying inner candidate with later reader" in
  let ctx = LL.empty_optimize_ctx () in
  let requests, llc, w, y, r, seed, read = build_reader ~tag:"nlr" ~materialize_y:false in
  let o = optimize_in ~requests ctx ~name:"cpse_nlr" llc in
  p
    (label ^ ": w, y, and r all stay virtual")
    (known_virtual o w && known_virtual o y && known_virtual o r);
  p
    (label ^ ": y holds one accumulating component and no buffer reads of y or r survive")
    (stored_sets o.LL.optimize_ctx y = 1 && count_get o y = 0 && count_get o r = 0);
  let got = execute ~name:"cpse_nlr" o ~seed ~read in
  let requests, llc_m, _, _, _, seed_m, read_m = build_reader ~tag:"nlrm" ~materialize_y:true in
  let got_m =
    execute ~name:"cpse_nlrm" (optimize ~requests ~name:"cpse_nlrm" llc_m) ~seed:seed_m ~read:read_m
  in
  p_all2 (label ^ ": y executes to k") (List.hd_exn got) k_vals ~f:Float.equal;
  p (label ^ ": r executes to k[0] + 1") (Float.equal (List.nth_exn got 2).(0) (k_vals.(0) +. 1.));
  p_all2
    (label ^ ": deferred reading agrees with materialized oracle")
    (Array.concat got) (Array.concat got_m) ~f:Float.equal;

  let dv_label = "declared-virtual inner candidate under outer capture" in
  let build_dv ~tag ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k = mk (tag ^ "k") in
    let w = mk ~dims:[| 1 |] (tag ^ "w") and y = mk (tag ^ "y") in
    let out_y = mk (tag ^ "outy") and out_w = mk ~dims:[| 1 |] (tag ^ "outw") in
    let requests =
      stored_nodes [ x; k; out_y; out_w ] @ if materialize_y then stored y else inlined y
    in
    let i = sym () and j = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          loop ~upto:0 i
            (seq
               (set w [| iter i |] (add (get x [| iter i |]) (c 1.)))
               (loop_n j dim (set y [| iter j |] (add (get k [| iter j |]) (c 2.)))));
          loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
          set out_w [| fixed 0 |] (get w [| fixed 0 |]);
        ]
    in
    let seed = [ (x, [| 5. |]); (k, k_vals); (out_y, blank dim); (out_w, blank 1) ] in
    (requests, llc, w, y, seed, [ out_y; out_w ])
  in
  let requests, llc_dv, w_dv, y_dv, seed_dv, read_dv = build_dv ~tag:"ndv" ~materialize_y:false in
  let o_dv = optimize ~requests ~name:"cpse_ndv" llc_dv in
  p
    (dv_label ^ ": compiles and keeps both w and declared-virtual y virtual")
    (known_virtual o_dv w_dv && known_virtual o_dv y_dv && count_get o_dv y_dv = 0);
  let got_dv = execute ~name:"cpse_ndv" o_dv ~seed:seed_dv ~read:read_dv in
  let requests, llc_dvm, _, _, seed_dvm, read_dvm = build_dv ~tag:"ndvm" ~materialize_y:true in
  let got_dvm =
    execute ~name:"cpse_ndvm"
      (optimize ~requests ~name:"cpse_ndvm" llc_dvm)
      ~seed:seed_dvm ~read:read_dvm
  in
  p_all2
    (dv_label ^ ": executes in parity with materialized oracle")
    (Array.concat got_dv) (Array.concat got_dvm) ~f:Float.equal

(* gh-ocannl-2551: retained-read timing when a later inner loop overwrites [y] inside the same
   width-1 outer loop: [out_mid] (in-loop, before [j2]) observes producer-time [k1[0] + 1], while
   post-loop [out_after] observes shared-loop replay-time [k2[0] + 1]. *)
let case_nested_dependent_overwrite () =
  let label = "nested inner overwrite timing" in
  let k1_vals = Array.init dim ~f:(fun j -> 10. +. (3. *. Float.of_int j)) in
  let k2_vals = Array.init dim ~f:(fun j -> 100. +. (7. *. Float.of_int j)) in
  let build ~tag ~materialize_all =
    let k1 = mk (tag ^ "k1") and k2 = mk (tag ^ "k2") in
    let y = mk (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let out_mid = mk ~dims:[| 1 |] (tag ^ "mid") and out_after = mk ~dims:[| 1 |] (tag ^ "after") in
    let requests =
      stored_nodes [ k1; k2; out_mid; out_after ]
      @ if materialize_all then stored_nodes [ y; r ] else []
    in
    let i = sym () and j1 = sym () and j2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 loop_n j1 dim (set y [| iter j1 |] (get k1 [| iter j1 |]));
                 set r [| iter i |] (add (get y [| iter i |]) (c 1.));
                 set out_mid [| iter i |] (get r [| iter i |]);
                 loop_n j2 dim (set y [| iter j2 |] (get k2 [| iter j2 |]));
               ]);
          set out_after [| fixed 0 |] (get r [| fixed 0 |]);
        ]
    in
    let seed = [ (k1, k1_vals); (k2, k2_vals); (out_mid, blank 1); (out_after, blank 1) ] in
    (requests, llc, y, r, seed, [ out_mid; out_after ])
  in
  let requests, llc, y, r, seed, read = build ~tag:"now" ~materialize_all:false in
  let o = optimize ~requests ~name:"cpse_now" llc in
  p
    (label ^ ": both y and r stay virtual")
    (known_virtual o y && known_virtual o r && count_get o y = 0 && count_get o r = 0);
  let got = execute ~name:"cpse_now" o ~seed ~read in
  let got_mid, got_after = match got with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false in
  let requests, llc_m, _, _, seed_m, read_m = build ~tag:"nowm" ~materialize_all:true in
  let got_m =
    execute ~name:"cpse_nowm" (optimize ~requests ~name:"cpse_nowm" llc_m) ~seed:seed_m ~read:read_m
  in
  let mat_mid = (List.hd_exn got_m).(0) in
  (* Materialized replay-time reference for [out_after]: re-evaluates [r] from [y] after [j2]
     overwrites [y], matching shared-loop recompute-at-read semantics (as in
     [virtual_shared_loop_replay.ml]). *)
  let mat_after =
    let k1 = mk "nowrk1" and k2 = mk "nowrk2" in
    let y = mk "nowry"
    and r = mk ~dims:[| 1 |] "nowrr"
    and out_after = mk ~dims:[| 1 |] "nowrafter" in
    let requests = stored_nodes [ k1; k2; y; r; out_after ] in
    let i = sym () and j1 = sym () and j2 = sym () in
    let llc_r =
      List.reduce_exn ~f:seq
        [
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 loop_n j1 dim (set y [| iter j1 |] (get k1 [| iter j1 |]));
                 loop_n j2 dim (set y [| iter j2 |] (get k2 [| iter j2 |]));
                 set r [| iter i |] (add (get y [| iter i |]) (c 1.));
               ]);
          set out_after [| fixed 0 |] (get r [| fixed 0 |]);
        ]
    in
    let got_r =
      execute ~name:"cpse_nowr"
        (optimize ~requests ~name:"cpse_nowr" llc_r)
        ~seed:[ (k1, k1_vals); (k2, k2_vals); (out_after, blank 1) ]
        ~read:[ out_after ]
    in
    (List.hd_exn got_r).(0)
  in
  p
    (label ^ ": in-loop out_mid matches producer-time materialized reference (k1[0] + 1)")
    (Float.equal got_mid mat_mid && Float.equal got_mid (k1_vals.(0) +. 1.));
  p
    (label ^ ": post-loop out_after matches replay-time materialized reference (k2[0] + 1)")
    (Float.equal got_after mat_after && Float.equal got_after (k2_vals.(0) +. 1.))

(* gh-ocannl-1551: keep [provisional]/[restore_provisional] directly pinned on a bare non-loop-owned
   statement ([y[0] += k[0]] directly inside a width-1 shared loop, with no inner [For_loop]). *)
let case_bare_provisional_store () =
  let label = "bare provisional store under width-1 shared loop" in
  let build ~tag ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k0 = mk ~dims:[| 1 |] (tag ^ "k") in
    let w0 = mk ~dims:[| 1 |] (tag ^ "w0") and w1 = mk ~dims:[| 1 |] (tag ^ "w1") in
    let y = mk ~dims:[| 1 |] (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let out_y = mk ~dims:[| 1 |] (tag ^ "outy") and out_r = mk ~dims:[| 1 |] (tag ^ "outr") in
    let out_w0 = mk ~dims:[| 1 |] (tag ^ "outw0") and out_w1 = mk ~dims:[| 1 |] (tag ^ "outw1") in
    let requests =
      stored_nodes [ x; k0; out_y; out_r; out_w0; out_w1 ] @ if materialize_y then stored y else []
    in
    let i = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          zero y;
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 set w0 [| iter i |] (add (get x [| iter i |]) (c 1.));
                 set w1 [| iter i |] (add (get x [| iter i |]) (c 2.));
                 set y [| fixed 0 |] (add (get y [| fixed 0 |]) (get k0 [| fixed 0 |]));
                 set r [| iter i |] (add (get y [| fixed 0 |]) (c 1.));
               ]);
          set out_y [| fixed 0 |] (get y [| fixed 0 |]);
          set out_r [| fixed 0 |] (get r [| fixed 0 |]);
          set out_w0 [| fixed 0 |] (get w0 [| fixed 0 |]);
          set out_w1 [| fixed 0 |] (get w1 [| fixed 0 |]);
        ]
    in
    let seed =
      [
        (x, [| 5. |]);
        (k0, [| k_val |]);
        (out_y, blank 1);
        (out_r, blank 1);
        (out_w0, blank 1);
        (out_w1, blank 1);
      ]
    in
    (requests, llc, y, r, seed, [ out_y; out_r; out_w0; out_w1 ])
  in
  let ctx = LL.empty_optimize_ctx () in
  let requests, llc, y, r, seed, read = build ~tag:"bp" ~materialize_y:false in
  let o = optimize_in ~requests ctx ~name:"cpse_bp" llc in
  p
    (label ^ ": y and r stay virtual with one accumulating component")
    (known_virtual o y && known_virtual o r && stored_sets o.LL.optimize_ctx y = 1);
  let got = execute ~name:"cpse_bp" o ~seed ~read in
  let requests, llc_m, _, _, seed_m, read_m = build ~tag:"bpm" ~materialize_y:true in
  let got_m =
    execute ~name:"cpse_bpm" (optimize ~requests ~name:"cpse_bpm" llc_m) ~seed:seed_m ~read:read_m
  in
  p
    (label ^ ": y executes to k once and r to k + 1")
    (Float.equal (List.hd_exn got).(0) k_val && Float.equal (List.nth_exn got 1).(0) (k_val +. 1.));
  p_all2
    (label ^ ": agrees with materialized oracle")
    (Array.concat got) (Array.concat got_m) ~f:Float.equal

(* A local producer written cell by cell, [r[0] := ell[0] + 100; r[1] := ell[1] + 100] -- covered,
   so the raw analysis demands nothing of it -- read only in the sibling's dead arm. With
   [~extra_cell] [r] has a third cell nothing writes, so its fixed-cell components cannot be served
   at a loop-varying read ([13:call-site-index-mismatch]: their union does not cover [r], so the
   fixed positions' guards have no proved fallback, gh-ocannl-1735 / gh-ocannl-1795): the hazard, a
   capture walk committing [r] [Never_virtual] for a read that never executes. Without it the two
   components cover [r] together and it is servable (gh-ocannl-1795), the ordinary reading. *)
let case_dead_arm_placement ~extra_cell =
  let label =
    "dead sibling arm, local producer" ^ if extra_cell then ", unservable" else ", servable"
  and tag = if extra_cell then "dq" else "dp" in
  let n = 2 in
  let mk2 = node_factory ~first_id:(if extra_cell then 15650 else 15600) ~dims:[| n |] () in
  let x_vals = Array.sub x_vals ~pos:0 ~len:n in
  let build ~sfx ~materialize_r =
    let ell = mk2 (tag ^ "ell" ^ sfx) and x = mk2 (tag ^ "x" ^ sfx) in
    let r = mk2 ~dims:[| (if extra_cell then n + 1 else n) |] (tag ^ "r" ^ sfx) in
    let w = mk2 (tag ^ "w" ^ sfx) and o2 = mk2 (tag ^ "o2" ^ sfx) in
    let out = mk2 (tag ^ "out" ^ sfx) in
    let requests = stored_nodes [ ell; x; o2; out ] @ if materialize_r then stored r else [] in
    let s = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          set r [| fixed 0 |] (add (get ell [| fixed 0 |]) (c 100.));
          set r [| fixed 1 |] (add (get ell [| fixed 1 |]) (c 100.));
          loop_n s n
            (seq
               (set w [| iter s |] (add (get x [| iter s |]) (c 1.)))
               (set o2
                  [| iter s |]
                  (where_ (lt (embed s) (ic n)) (get x [| iter s |]) (get r [| iter s |]))));
          loop_n s2 n (set out [| iter s2 |] (get w [| iter s2 |]));
        ]
    in
    let seed =
      [
        (ell, Array.init n ~f:(fun i -> 9000. +. Float.of_int i));
        (x, x_vals);
        (o2, blank n);
        (out, blank n);
      ]
    in
    (requests, llc, r, w, seed, [ o2; out ])
  in
  let requests, llc, r, w, seed, read = build ~sfx:"" ~materialize_r:false in
  let o = optimize ~requests ~name:("cpse_" ^ tag) llc in
  p (label ^ ": the candidate w stays virtual") (known_virtual o w);
  p
    (label ^ ": r, read only where the sibling's arm is dead, is not materialized for it")
    (not (known_non_virtual o r));
  let got = execute ~name:("cpse_" ^ tag) o ~seed ~read in
  p_all2 (label ^ ": the sibling executes to its live arm") (List.hd_exn got) x_vals ~f:Float.equal;
  let requests, llc_m, _, _, seed_m, read_m = build ~sfx:"m" ~materialize_r:true in
  let got_m =
    execute
      ~name:("cpse_" ^ tag ^ "_m")
      (optimize ~requests ~name:("cpse_" ^ tag ^ "_m") llc_m)
      ~seed:seed_m ~read:read_m
  in
  p_all2
    (label ^ ": the reading agrees with the materialized one")
    (Array.concat got) (Array.concat got_m) ~f:Float.equal

(* Routine A defers [v := extra + 100]; routine B writes [extra] under a taken [If], reads it raw,
   and reads [v] only in the sibling's dead arm. [extra] must keep its raw guards-taken verdict: the
   strict splice verdict, which a guarded write does not satisfy, applies only to nodes read inside
   inlined bodies, and no inlined body survives here. *)
let case_dead_arm_splice () =
  let label = "dead sibling arm, inherited template" and tag = "ds" in
  let build ~v_materialized =
    let gflag = mk ~dims:[| 1 |] (tag ^ "gflag") and extra = mk (tag ^ "extra") in
    let v = mk (tag ^ "v") and x = mk (tag ^ "x") and w = mk (tag ^ "w") in
    let o2 = mk (tag ^ "o2") and ew_out = mk (tag ^ "ewout") and out = mk (tag ^ "out") in
    let requests =
      stored_nodes [ gflag; extra; x; o2; ew_out; out ] @ if v_materialized then stored v else []
    in
    let llc_a =
      let s = sym () in
      loop_n s dim (set v [| iter s |] (add (get extra [| iter s |]) (c 100.)))
    in
    let llc_b =
      let sg = sym () and sh = sym () and s = sym () and s2 = sym () in
      List.reduce_exn ~f:seq
        [
          if_ (get gflag [| fixed 0 |]) (loop_n sg dim (set extra [| iter sg |] (ramp 3. sg)));
          loop_n sh dim (set ew_out [| iter sh |] (get extra [| iter sh |]));
          loop_n s dim
            (seq
               (set w [| iter s |] (add (get x [| iter s |]) (c 1.)))
               (set o2
                  [| iter s |]
                  (where_ (lt (embed s) (ic dim)) (get x [| iter s |]) (get v [| iter s |]))));
          loop_n s2 dim (set out [| iter s2 |] (get w [| iter s2 |]));
        ]
    in
    let seed =
      [
        (gflag, [| 1. |]);
        (extra, blank dim);
        (x, x_vals);
        (o2, blank dim);
        (ew_out, blank dim);
        (out, blank dim);
      ]
    in
    (requests, llc_a, llc_b, v, extra, w, seed, [ ew_out; o2; out ])
  in
  let requests, llc_a, llc_b, v, extra, w, seed, read = build ~v_materialized:false in
  let ctx = LL.empty_optimize_ctx () in
  let o_a, o_a_next =
    optimize_chain ~requests:(stored extra) ctx ~name:("cpse_" ^ tag ^ "_a") llc_a
  in
  p (label ^ ": routine A defers v") (known_virtual o_a v);
  let o_b = optimize_in ~requests o_a_next ~name:("cpse_" ^ tag ^ "_b") llc_b in
  p (label ^ ": the candidate w stays virtual") (known_virtual o_b w);
  p
    (label ^ ": extra keeps its raw guards-taken verdict (not spliced, not an input)")
    ((not (read_before_write o_b extra))
    && (not (Set.mem o_b.LL.spliced_rbw extra))
    && not (Set.mem (inputs o_b) extra));
  let got = execute ~name:("cpse_" ^ tag ^ "_b") o_b ~seed ~read in
  p_all2
    (label ^ ": the sibling executes to its live arm")
    (List.nth_exn got 1) x_vals ~f:Float.equal;
  let requests, _, llc_bm, v_m, _, _, seed_m, read_m = build ~v_materialized:true in
  let got_m =
    execute
      ~name:("cpse_" ^ tag ^ "_m")
      (optimize ~requests ~name:("cpse_" ^ tag ^ "_m") llc_bm)
      ~seed:((v_m, Array.init dim ~f:(fun i -> 9000. +. Float.of_int i)) :: seed_m)
      ~read:read_m
  in
  p_all2
    (label ^ ": the reading agrees with the materialized one")
    (Array.concat got) (Array.concat got_m) ~f:Float.equal

(* gh-ocannl-2551 (local Codex review P2 #1): a width-1 outer loop declares and sets a block-local
   [Declare_local tmp] before a nested loop computes [y[j] := tmp + k[j]]. Replaying [y] outside the
   outer loop would lose [tmp]'s binder, so [enclosing_locals] rejects [y] with [19:declare-local]
   (instead of virtualizing an unbound [Get_local tmp] or spuriously hitting bare-statement
   [9:sibling-escaping-read-index]), and the routine compiles and executes in parity with the
   materialized oracle. *)
let case_nested_enclosing_local () =
  let label = "nested loop reading enclosing Declare_local" in
  let k_vals = Array.init dim ~f:(fun j -> 6. +. (9. *. Float.of_int j)) in
  let build ~tag ~materialize_w ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k = mk (tag ^ "k") in
    let w = mk ~dims:[| 1 |] (tag ^ "w") and y = mk (tag ^ "y") in
    let tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let out_y = mk (tag ^ "outy") and out_w = mk ~dims:[| 1 |] (tag ^ "outw") in
    let requests =
      stored_nodes [ x; k; out_y; out_w ]
      @ inlined tmp_tn
      @ (if materialize_w then stored w else [])
      @ if materialize_y then stored y else []
    in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () and j = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               ([ set w [| iter i |] (add (get x [| iter i |]) (c 1.)) ]
               @ define_local tmp (add (get x [| iter i |]) (c 5.))
               @ [ loop_n j dim (set y [| iter j |] (add (LL.Get_local tmp) (get k [| iter j |]))) ]
               ));
          loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
          set out_w [| fixed 0 |] (get w [| fixed 0 |]);
        ]
    in
    let seed = [ (x, [| 5. |]); (k, k_vals); (out_y, blank dim); (out_w, blank 1) ] in
    (requests, llc, y, seed, [ out_y; out_w ])
  in
  let expected_y = Array.map k_vals ~f:(fun v -> 10. +. v) in
  let requests, llc, y, seed, read = build ~tag:"nel" ~materialize_w:false ~materialize_y:false in
  let o = optimize ~requests ~name:"cpse_nel" llc in
  p
    (label ^ ": y falls back to buffer with 19:declare-local")
    (Option.equal Tn.equal_provenance (rejection_code o y)
       (Some (Tn.Rejected (At_capture Declare_local))));
  let got = execute ~name:"cpse_nel" o ~seed ~read in
  let requests, llc_w, y_w, seed_w, read_w =
    build ~tag:"nelw" ~materialize_w:true ~materialize_y:false
  in
  let o_w = optimize ~requests ~name:"cpse_nelw" llc_w in
  p
    (label ^ ": with w materialized, y still falls back with 19:declare-local")
    (Option.equal Tn.equal_provenance (rejection_code o_w y_w)
       (Some (Tn.Rejected (At_capture Declare_local))));
  let got_w = execute ~name:"cpse_nelw" o_w ~seed:seed_w ~read:read_w in
  let requests, llc_m, _, seed_m, read_m =
    build ~tag:"nelm" ~materialize_w:false ~materialize_y:true
  in
  let got_m =
    execute ~name:"cpse_nelm" (optimize ~requests ~name:"cpse_nelm" llc_m) ~seed:seed_m ~read:read_m
  in
  p_all2 (label ^ ": y executes to (x[0] + 5) + k") (List.hd_exn got) expected_y ~f:Float.equal;
  p_all2
    (label ^ ": every reading agrees with materialized oracle")
    (Array.concat (got @ got_w))
    (Array.concat (got_m @ got_m))
    ~f:Float.equal

(* gh-ocannl-2551 (local Codex review P2 #2): bare write [y[0] := 5.] followed by [r[i] := y[0] +
   1.] BEFORE a nested overwrite [for j<4 { y[j] := k[j] }]. Deferral is tracked in program order at
   the nested loop, so the earlier bare store still feeds [r]'s capture (producer-time 6.) while [y]
   stays virtual at [j]. *)
let case_provisional_before_nested_overwrite () =
  let label = "provisional bare write before nested overwrite" in
  let k_vals = Array.init dim ~f:(fun j -> 20. +. (5. *. Float.of_int j)) in
  let build ~tag ~materialize_all =
    let k = mk (tag ^ "k") and y = mk (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let out_r = mk ~dims:[| 1 |] (tag ^ "outr") and out_y = mk (tag ^ "outy") in
    let requests =
      stored_nodes [ k; out_r; out_y ] @ if materialize_all then stored_nodes [ y; r ] else []
    in
    let i = sym () and j = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 set y [| fixed 0 |] (c 5.);
                 set r [| iter i |] (add (get y [| fixed 0 |]) (c 1.));
                 loop_n j dim (set y [| iter j |] (get k [| iter j |]));
               ]);
          set out_r [| fixed 0 |] (get r [| fixed 0 |]);
          loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
        ]
    in
    let seed = [ (k, k_vals); (out_r, blank 1); (out_y, blank dim) ] in
    (requests, llc, y, r, seed, [ out_r; out_y ])
  in
  let requests, llc, y, r, seed, read = build ~tag:"pbn" ~materialize_all:false in
  let o = optimize ~requests ~name:"cpse_pbn" llc in
  p
    (label ^ ": both y and r stay virtual")
    (known_virtual o y && known_virtual o r && count_get o y = 0 && count_get o r = 0);
  let got = execute ~name:"cpse_pbn" o ~seed ~read in
  let requests, llc_m, _, _, seed_m, read_m = build ~tag:"pbnm" ~materialize_all:true in
  let got_m =
    execute ~name:"cpse_pbnm" (optimize ~requests ~name:"cpse_pbnm" llc_m) ~seed:seed_m ~read:read_m
  in
  let got_r, got_y = match got with [ a; b ] -> (a.(0), b) | _ -> assert false in
  p
    (label ^ ": post-loop r preserves producer-time 6. from earlier bare write")
    (Float.equal got_r 6. && not (Float.equal got_r (k_vals.(0) +. 1.)));
  p_all2 (label ^ ": y executes to k") got_y k_vals ~f:Float.equal;
  p_all2
    (label ^ ": agrees with materialized oracle")
    (Array.concat got) (Array.concat got_m) ~f:Float.equal

(* gh-ocannl-2551 (review round 1 / checkpoint #1): three-node transitive chain [y -> r -> s] where
   [r] retains [Get y] during outer Phase 1 and [s] inlines [r], routing [Get y] through
   [close_replay_scalar]. Sharing [is_deferred_read] between direct and replayed reads keeps [Get y]
   intact until Phase 2 stores [y], instead of raising [missing_computation_rejection]. *)
let case_nested_transitive_chain () =
  let label = "nested transitive chain (y -> r -> s)" in
  let k_vals = Array.init dim ~f:(fun j -> 12. +. (7. *. Float.of_int j)) in
  let build ~tag ~materialize_all =
    let k = mk (tag ^ "k") and y = mk (tag ^ "y") in
    let r = mk ~dims:[| 1 |] (tag ^ "r") and s = mk ~dims:[| 1 |] (tag ^ "s") in
    let out_y = mk (tag ^ "outy") and out_r = mk ~dims:[| 1 |] (tag ^ "outr") in
    let out_s = mk ~dims:[| 1 |] (tag ^ "outs") in
    let requests =
      stored_nodes [ k; out_y; out_r; out_s ]
      @ if materialize_all then stored_nodes [ y; r; s ] else []
    in
    let i = sym () and j = sym () and s2 = sym () in
    let llc =
      List.reduce_exn ~f:seq
        [
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 loop_n j dim (set y [| iter j |] (add (get k [| iter j |]) (c 1.)));
                 set r [| iter i |] (add (get y [| iter i |]) (c 10.));
                 set s [| iter i |] (add (get r [| iter i |]) (c 100.));
               ]);
          loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
          set out_r [| fixed 0 |] (get r [| fixed 0 |]);
          set out_s [| fixed 0 |] (get s [| fixed 0 |]);
        ]
    in
    let seed = [ (k, k_vals); (out_y, blank dim); (out_r, blank 1); (out_s, blank 1) ] in
    (requests, llc, y, r, s, seed, [ out_y; out_r; out_s ])
  in
  let requests, llc, y, r, s, seed, read = build ~tag:"ntc" ~materialize_all:false in
  let o = optimize ~requests ~name:"cpse_ntc" llc in
  p
    (label ^ ": y, r, and s all stay virtual with no surviving buffer reads")
    (known_virtual o y && known_virtual o r && known_virtual o s
    && count_get o y = 0
    && count_get o r = 0
    && count_get o s = 0);
  let got = execute ~name:"cpse_ntc" o ~seed ~read in
  let requests, llc_m, _, _, _, seed_m, read_m = build ~tag:"ntcm" ~materialize_all:true in
  let got_m =
    execute ~name:"cpse_ntcm" (optimize ~requests ~name:"cpse_ntcm" llc_m) ~seed:seed_m ~read:read_m
  in
  let gy, gr, gs = match got with [ a; b; c ] -> (a, b.(0), c.(0)) | _ -> assert false in
  p_all2 (label ^ ": y executes to k + 1") gy
    (Array.map k_vals ~f:(fun v -> v +. 1.))
    ~f:Float.equal;
  p
    (label ^ ": r executes to k[0] + 11 and s to k[0] + 111")
    (Float.equal gr (k_vals.(0) +. 11.) && Float.equal gs (k_vals.(0) +. 111.));
  p_all2
    (label ^ ": agrees with materialized oracle")
    (Array.concat got) (Array.concat got_m) ~f:Float.equal

(* gh-ocannl-2551 (review checkpoint #2 & confirm #2): top-level [Declare_local tmp] ahead of an
   outer loop cannot outlive Routine 1. Observable templates referencing it (directly or
   transitively through a retained [Get] of a virtual producer) are committed [On_device] with
   [Observed_reader_reads_local] by [materialize_observable_readers] ([replay_reads_local]), so
   Routine 1 writes them to their buffers and Routine 2 reads them cleanly against the materialized
   two-routine oracle. *)
let case_top_level_local_two_routines () =
  let label = "top-level Declare_local across two routines" in
  let k_vals = Array.init dim ~f:(fun j -> 8. +. (6. *. Float.of_int j)) in
  let expected_y = Array.map k_vals ~f:(fun v -> 10. +. v) in
  let build ~tag ~materialize_y =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k = mk (tag ^ "k") in
    let w = mk ~dims:[| 1 |] (tag ^ "w") and y = mk (tag ^ "y") in
    let tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let out_w = mk ~dims:[| 1 |] (tag ^ "outw") and out_y = mk (tag ^ "outy") in
    let requests =
      stored_nodes [ x; k; out_w ]
      @ inlined tmp_tn
      @ if materialize_y then stored y else [ (y, Tn.Observe) ]
    in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () and j = sym () and s2 = sym () in
    let llc1 =
      List.reduce_exn ~f:seq
        (define_local tmp (add (get x [| fixed 0 |]) (c 5.))
        @ [
            loop ~upto:0 i
              (seq
                 (set w [| iter i |] (add (get x [| iter i |]) (c 1.)))
                 (loop_n j dim (set y [| iter j |] (add (LL.Get_local tmp) (get k [| iter j |])))));
            set out_w [| fixed 0 |] (get w [| fixed 0 |]);
          ])
    in
    let llc2 = loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |])) in
    (requests, llc1, llc2, x, k, w, y, out_w, out_y)
  in
  let requests, llc1, llc2, x, k, w, y, out_w, out_y = build ~tag:"tlr" ~materialize_y:false in
  let opt_ctx = LL.empty_optimize_ctx () in
  let o1 = optimize_in ~requests opt_ctx ~name:"cpse_tlr_r1" llc1 in
  p
    (label
   ^ ": routine 1 commits observable y On_device (Observed_reader_reads_local) and keeps w virtual"
    )
    (Option.equal Tn.equal_provenance (rejection_code o1 y) (Some Tn.Observed_reader_reads_local)
    && known_virtual o1 w);
  let ctx1 = run ~name:"cpse_tlr_r1" o1 ~seed:[ (x, [| 5. |]); (k, k_vals); (out_w, blank 1) ] in
  p
    (label ^ ": routine 1 settles y On_device (not Local)")
    (known_non_virtual o1 y && not (known_local o1 y));
  let o2 = optimize_in ~requests:(stored out_y) (linked_state ctx1 o1) ~name:"cpse_tlr_r2" llc2 in
  p (label ^ ": routine 2 reads y from buffer") (count_get o2 y = 1);
  let got_y =
    List.hd_exn
      (execute ~ctx:ctx1 ~name:"cpse_tlr_r2" o2 ~seed:[ (out_y, blank dim) ] ~read:[ out_y ])
  in

  let requests, llc1m, llc2m, xm, km, _, _, out_wm, out_ym =
    build ~tag:"tlrm" ~materialize_y:true
  in
  let opt_ctx_m = LL.empty_optimize_ctx () in
  let o1m = optimize_in ~requests opt_ctx_m ~name:"cpse_tlrm_r1" llc1m in
  let ctx1m =
    run ~name:"cpse_tlrm_r1" o1m ~seed:[ (xm, [| 5. |]); (km, k_vals); (out_wm, blank 1) ]
  in
  let o2m =
    optimize_in ~requests:(stored out_ym) (linked_state ctx1m o1m) ~name:"cpse_tlrm_r2" llc2m
  in
  let got_ym =
    List.hd_exn
      (execute ~ctx:ctx1m ~name:"cpse_tlrm_r2" o2m ~seed:[ (out_ym, blank dim) ] ~read:[ out_ym ])
  in
  p_all2 (label ^ ": routine 2 out_y matches (x[0] + 5) + k") got_y expected_y ~f:Float.equal;
  p_all2 (label ^ ": routine 2 out_y agrees with materialized oracle") got_y got_ym ~f:Float.equal;

  (* Declared-virtual observable output referencing a top-level [Declare_local] (confirm #3 finding
     #2): [materialize_observable_readers] rejects the incompatible placement in Routine 1 with
     [19:declare-local] instead of publishing a virtual template that [Context.observability] could
     misclassify as recomputable before Routine 2 fails. *)
  let requests, llc1_dv, _, _, _, _, y_dv, _, _ = build ~tag:"tlrdv" ~materialize_y:false in
  let dv_r1_rejected =
    match
      optimize_in
        ~requests:(requests @ inlined y_dv)
        (LL.empty_optimize_ctx ()) ~name:"cpse_tlrdv_r1" llc1_dv
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name y_dv))
  in
  p
    (label ^ ": declared-virtual observable y referencing top-level local is rejected in R1")
    dv_r1_rejected;

  (* Transitive observable reader (confirm #2 finding #2): observable [r] retains [Get y] during
     outer Phase 1 while [y] is local-free, then a later post-loop statement overwrites [y] using
     top-level [Declare_local tmp]. [materialize_observable_readers] follows [r]'s retained [Get y]
     into [y]'s final components, commits [r] [On_device] ([Observed_reader_reads_local]), and
     Routine 2 reads [r] cleanly from its buffer in exact parity with the materialized oracle. *)
  let k2_tr_vals = Array.init dim ~f:(fun j -> 100. +. (7. *. Float.of_int j)) in
  let build_trans_obs ~tag ~materialize_r =
    let k1 = mk (tag ^ "k1") and k2 = mk (tag ^ "k2") in
    let y = mk (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let out_mid = mk ~dims:[| 1 |] (tag ^ "outmid")
    and out_after = mk ~dims:[| 1 |] (tag ^ "outafter") in
    let requests =
      stored_nodes [ k1; k2; out_mid ]
      @ inlined tmp_tn
      @ if materialize_r then stored r else [ (r, Tn.Observe) ]
    in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () and j1 = sym () and j2 = sym () in
    let llc1 =
      List.reduce_exn ~f:seq
        (define_local tmp (c 5.)
        @ [
            loop ~upto:0 i
              (List.reduce_exn ~f:seq
                 [
                   loop_n j1 dim (set y [| iter j1 |] (get k1 [| iter j1 |]));
                   set r [| iter i |] (add (get y [| iter i |]) (c 1.));
                   set out_mid [| iter i |] (get r [| iter i |]);
                 ]);
            loop_n j2 dim (set y [| iter j2 |] (add (get k2 [| iter j2 |]) (LL.Get_local tmp)));
          ])
    in
    let llc2 = set out_after [| fixed 0 |] (get r [| fixed 0 |]) in
    (requests, llc1, llc2, k1, k2, y, r, out_mid, out_after)
  in
  let requests, tllc1, tllc2, tk1, tk2, ty, tr, tout_mid, tout_after =
    build_trans_obs ~tag:"tlrto" ~materialize_r:false
  in
  let to1 = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"cpse_tlrto_r1" tllc1 in
  p
    (label
   ^ ": transitive observable r commits On_device (Observed_reader_reads_local) after late y local \
      write")
    (Option.equal Tn.equal_provenance (rejection_code to1 tr) (Some Tn.Observed_reader_reads_local)
    && known_non_virtual to1 tr
    && (not (known_local to1 tr))
    && known_virtual to1 ty);
  let tctx1 =
    run ~name:"cpse_tlrto_r1" to1 ~seed:[ (tk1, k_vals); (tk2, k2_tr_vals); (tout_mid, blank 1) ]
  in
  let to2 =
    optimize_in ~requests:(stored tout_after) (linked_state tctx1 to1) ~name:"cpse_tlrto_r2" tllc2
  in
  p (label ^ ": transitive observable R2 reads r from buffer") (count_get to2 tr = 1);
  let got_t =
    execute ~ctx:tctx1 ~name:"cpse_tlrto_r2" to2
      ~seed:[ (tout_after, blank 1) ]
      ~read:[ tout_mid; tout_after ]
  in
  let got_t_mid, got_t_after = match got_t with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false in
  let requests, tllc1m, tllc2m, tk1m, tk2m, _, _, tout_midm, tout_afterm =
    build_trans_obs ~tag:"tlrtom" ~materialize_r:true
  in
  let to1m = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"cpse_tlrtom_r1" tllc1m in
  let tctx1m =
    run ~name:"cpse_tlrtom_r1" to1m
      ~seed:[ (tk1m, k_vals); (tk2m, k2_tr_vals); (tout_midm, blank 1) ]
  in
  let to2m =
    optimize_in ~requests:(stored tout_afterm) (linked_state tctx1m to1m) ~name:"cpse_tlrtom_r2"
      tllc2m
  in
  let got_tm =
    execute ~ctx:tctx1m ~name:"cpse_tlrtom_r2" to2m
      ~seed:[ (tout_afterm, blank 1) ]
      ~read:[ tout_midm; tout_afterm ]
  in
  let got_tm_mid, got_tm_after =
    match got_tm with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false
  in
  p
    (label ^ ": transitive observable R1 out_mid and R2 out_after match k1[0] + 1 and oracle")
    (Float.equal got_t_mid (k_vals.(0) +. 1.)
    && Float.equal got_t_after (k_vals.(0) +. 1.)
    && Float.equal got_t_mid got_tm_mid
    && Float.equal got_t_after got_tm_after);

  let requests, tllc1_dv, _, _, _, _, tr_dv, _, _ =
    build_trans_obs ~tag:"tlrtodv" ~materialize_r:false
  in
  let tr_dv_rejected =
    match
      optimize_in
        ~requests:(requests @ inlined tr_dv)
        (LL.empty_optimize_ctx ()) ~name:"cpse_tlrtodv_r1" tllc1_dv
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tr_dv))
  in
  p
    (label ^ ": declared-virtual transitive observable r is rejected in R1 after late y local write")
    tr_dv_rejected;

  (* Planned persistent dependency before committed-virtual refusal (confirm #5 finding #6): same
     shape as [tr_dv] above, EXCEPT [y] is ALSO observable. [y] qualifies for [On_device]
     ([Observed_reader_reads_local]) in Routine 1, so declared-virtual observable [r] sees [y]'s
     planned persistent buffer, stays virtual, and Routine 2 reads the final buffered [y[0] + 1]
     ((k2[0] + 5) + 1) while R1's [out_mid] retains the pre-overwrite [k1[0] + 1]. *)
  let requests, tyllc1, tyllc2, tyk1, tyk2, tyy, tyr, tyout_mid, tyout_after =
    build_trans_obs ~tag:"tlrtoyo" ~materialize_r:false
  in
  let tyo1 =
    optimize_in
      ~requests:(requests @ [ (tyy, Tn.Observe) ] @ inlined tyr)
      (LL.empty_optimize_ctx ()) ~name:"cpse_tlrtoyo_r1" tyllc1
  in
  p
    (label
   ^ ": observable y commits On_device (Observed_reader_reads_local) so declared-virtual \
      observable r stays virtual")
    (Option.equal Tn.equal_provenance (rejection_code tyo1 tyy)
       (Some Tn.Observed_reader_reads_local)
    && known_non_virtual tyo1 tyy
    && (not (known_local tyo1 tyy))
    && known_virtual tyo1 tyr);
  let tyctx1 =
    run ~name:"cpse_tlrtoyo_r1" tyo1
      ~seed:[ (tyk1, k_vals); (tyk2, k2_tr_vals); (tyout_mid, blank 1) ]
  in
  let tyo2 =
    optimize_in ~requests:(stored tyout_after) (linked_state tyctx1 tyo1) ~name:"cpse_tlrtoyo_r2"
      tyllc2
  in
  p
    (label ^ ": R2 with observable y keeps r virtual and reads y from buffer")
    (known_virtual tyo2 tyr && count_get tyo2 tyr = 0 && count_get tyo2 tyy = 1);
  let got_ty =
    execute ~ctx:tyctx1 ~name:"cpse_tlrtoyo_r2" tyo2
      ~seed:[ (tyout_after, blank 1) ]
      ~read:[ tyout_mid; tyout_after ]
  in
  let got_ty_mid, got_ty_after =
    match got_ty with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false
  in
  let mat_ty_after =
    let km = mk "tlrtoyomk" and ym = mk "tlrtoyomy" and om = mk ~dims:[| 1 |] "tlrtoyomo" in
    let j = sym () in
    let llc_m =
      seq
        (loop_n j dim (set ym [| iter j |] (add (get km [| iter j |]) (c 5.))))
        (set om [| fixed 0 |] (add (get ym [| fixed 0 |]) (c 1.)))
    in
    (List.hd_exn
       (execute ~name:"cpse_tlrtoyom"
          (optimize ~requests:(stored_nodes [ km; ym; om ]) ~name:"cpse_tlrtoyom" llc_m)
          ~seed:[ (km, k2_tr_vals); (om, blank 1) ]
          ~read:[ om ])).(0)
  in
  p
    (label
   ^ ": observable y + declared-virtual r matches pre-overwrite out_mid and final buffered y[0] + 1"
    )
    (Float.equal got_ty_mid (k_vals.(0) +. 1.)
    && Float.equal got_ty_mid got_tm_mid
    && Float.equal got_ty_after (k2_tr_vals.(0) +. 5. +. 1.)
    && Float.equal got_ty_after mat_ty_after);

  (* Index-aware retained-read specialization (confirm #5 finding #5): declared-virtual (and
     undecided) observable [r] retains [Get (y, [| fixed 0 |])], and a later overwrite sets [y[j] :=
     Where(j < 1, k2[j], Get_local tmp)]. Every replay of [r] selects [k2[0]] (eliding the dead
     [Get_local tmp] arm), so Routine 1 keeps both [r] and [y] virtual, and Routine 2 with a changed
     [k2[0]] recomputes [r[0] = k2_vals2[0] + 1.] in exact parity with a materialized replay-time
     oracle. *)
  let k2_ia_vals2 = Array.init dim ~f:(fun j -> 250. +. (11. *. Float.of_int j)) in
  let check_index_aware_retained ~tag ~declare_r_virtual =
    let k1 = mk (tag ^ "k1") and k2 = mk (tag ^ "k2") in
    let y = mk (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let out_mid = mk ~dims:[| 1 |] (tag ^ "outmid")
    and out_after = mk ~dims:[| 1 |] (tag ^ "outafter") in
    let requests =
      stored_nodes [ k1; k2; out_mid ]
      @ inlined tmp_tn
      @ [ (r, Tn.Observe) ]
      @ if declare_r_virtual then inlined r else []
    in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () and j1 = sym () and j2 = sym () in
    let llc1 =
      List.reduce_exn ~f:seq
        (define_local tmp (c 5.)
        @ [
            loop ~upto:0 i
              (List.reduce_exn ~f:seq
                 [
                   loop_n j1 dim (set y [| iter j1 |] (get k1 [| iter j1 |]));
                   set r [| iter i |] (add (get y [| fixed 0 |]) (c 1.));
                   set out_mid [| iter i |] (get r [| iter i |]);
                 ]);
            loop_n j2 dim
              (set y
                 [| iter j2 |]
                 (where_ (lt (embed j2) (ic 1)) (get k2 [| iter j2 |]) (LL.Get_local tmp)));
          ])
    in
    let llc2 = set out_after [| fixed 0 |] (get r [| fixed 0 |]) in
    let o1 = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:("cpse_" ^ tag ^ "_r1") llc1 in
    p
      (label ^ " (" ^ tag ^ "): R1 keeps observable r and y virtual when retained y[0] elides tmp")
      (known_virtual o1 r && known_virtual o1 y);
    let ctx1 =
      run
        ~name:("cpse_" ^ tag ^ "_r1")
        o1
        ~seed:[ (k1, k_vals); (k2, k2_tr_vals); (out_mid, blank 1) ]
    in
    let got_r_host = Ir.Ndarray.get_as_float (Context.to_host ctx1 r) [| 0 |] in
    let o2 =
      optimize_in ~requests:(stored out_after) (linked_state ctx1 o1)
        ~name:("cpse_" ^ tag ^ "_r2")
        llc2
    in
    p
      (label ^ " (" ^ tag ^ "): R2 inlines r and y cleanly without tmp")
      (known_virtual o2 r && known_virtual o2 y && count_get o2 r = 0 && count_get o2 y = 0);
    let got =
      execute ~ctx:ctx1
        ~name:("cpse_" ^ tag ^ "_r2")
        o2
        ~seed:[ (k2, k2_ia_vals2); (out_after, blank 1) ]
        ~read:[ out_mid; out_after ]
    in
    let got_mid, got_after = match got with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false in
    let mat_after =
      let km = mk (tag ^ "mk2") and ym = mk (tag ^ "my") and om = mk ~dims:[| 1 |] (tag ^ "mo") in
      let jm = sym () in
      let llc_m =
        seq
          (loop_n jm dim
             (set ym [| iter jm |] (where_ (lt (embed jm) (ic 1)) (get km [| iter jm |]) (c 5.))))
          (set om [| fixed 0 |] (add (get ym [| fixed 0 |]) (c 1.)))
      in
      (List.hd_exn
         (execute
            ~name:("cpse_" ^ tag ^ "m")
            (optimize ~requests:(stored_nodes [ km; ym; om ]) ~name:("cpse_" ^ tag ^ "m") llc_m)
            ~seed:[ (km, k2_ia_vals2); (om, blank 1) ]
            ~read:[ om ])).(0)
    in
    p
      (label ^ " (" ^ tag ^ "): R1 out_mid matches k1[0] + 1 and R2 recomputes changed k2[0] + 1")
      (Float.equal got_mid (k_vals.(0) +. 1.)
      && Float.equal got_mid got_tm_mid
      && Float.equal got_r_host (k2_tr_vals.(0) +. 1.)
      && Float.equal got_after (k2_ia_vals2.(0) +. 1.)
      && Float.equal got_after mat_after)
  in
  check_index_aware_retained ~tag:"tlriav" ~declare_r_virtual:true;
  check_index_aware_retained ~tag:"tlriau" ~declare_r_virtual:false;

  (* Unspecialized [Local] scratch-buffer consistency with [Context.observability] (confirm #8
     finding #5): replace [Get_local tmp] in the unselected arm of [y[j]] with a small initialized
     [Never_virtual] scratch tensor that settles [Local]. Placement must still materialize the
     undecided observable [r] (matching [Context.observability]'s unspecialized [replay_facts] walk)
     so reading [r] directly through [Context.to_host] succeeds instead of raising
     [Unobservable_local], and matches the materialized oracle. *)
  let build_scratch_retained ~tag ~materialize_r =
    let k1 = mk (tag ^ "k1") and k2 = mk (tag ^ "k2") in
    let y = mk (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let scratch = mk ~dims:[| 1 |] (tag ^ "sc") in
    let out_mid = mk ~dims:[| 1 |] (tag ^ "outmid") in
    let requests =
      stored_nodes [ k1; k2; out_mid ] @ if materialize_r then stored r else [ (r, Tn.Observe) ]
    in
    let i = sym () and j1 = sym () and j2 = sym () in
    let llc1 =
      List.reduce_exn ~f:seq
        [
          set scratch [| fixed 0 |] (c 5.);
          loop ~upto:0 i
            (List.reduce_exn ~f:seq
               [
                 loop_n j1 dim (set y [| iter j1 |] (get k1 [| iter j1 |]));
                 set r [| iter i |] (add (get y [| fixed 0 |]) (c 1.));
                 set out_mid [| iter i |] (get r [| iter i |]);
               ]);
          loop_n j2 dim
            (set y
               [| iter j2 |]
               (where_ (lt (embed j2) (ic 1)) (get k2 [| iter j2 |]) (get scratch [| fixed 0 |])));
        ]
    in
    (requests, scratch, k1, k2, r, out_mid, llc1)
  in
  let requests, scratch, k1_sc, k2_sc, r_sc, out_mid_sc, llc_sc =
    build_scratch_retained ~tag:"tlriasc" ~materialize_r:false
  in
  let o_sc =
    optimize_in ~requests ~never_virtual:[ scratch ] (LL.empty_optimize_ctx ())
      ~name:"cpse_tlriasc_r1" llc_sc
  in
  p
    (label
   ^ " (tlriasc): undecided observable r materializes when unselected arm of retained y reads \
      Local scratch")
    (known_non_virtual o_sc r_sc);
  let ctx_sc =
    run ~name:"cpse_tlriasc_r1" o_sc
      ~seed:[ (k1_sc, k_vals); (k2_sc, k2_tr_vals); (out_mid_sc, blank 1) ]
  in
  let got_r_sc = Ir.Ndarray.get_as_float (Context.to_host ctx_sc r_sc) [| 0 |] in
  let got_mid_sc = Ir.Ndarray.get_as_float (Context.to_host ctx_sc out_mid_sc) [| 0 |] in
  Context.release ctx_sc;
  let requests, scratch, k1_scm, k2_scm, r_scm, out_mid_scm, llc_scm =
    build_scratch_retained ~tag:"tlriascm" ~materialize_r:true
  in
  let o_scm =
    optimize_in ~requests ~never_virtual:[ scratch ] (LL.empty_optimize_ctx ())
      ~name:"cpse_tlriascm_r1" llc_scm
  in
  let ctx_scm =
    run ~name:"cpse_tlriascm_r1" o_scm
      ~seed:[ (k1_scm, k_vals); (k2_scm, k2_tr_vals); (r_scm, blank 1); (out_mid_scm, blank 1) ]
  in
  let mat_r_sc = Ir.Ndarray.get_as_float (Context.to_host ctx_scm r_scm) [| 0 |] in
  let mat_mid_sc = Ir.Ndarray.get_as_float (Context.to_host ctx_scm out_mid_scm) [| 0 |] in
  Context.release ctx_scm;
  p
    (label
   ^ " (tlriasc): Context.to_host on observable r succeeds and matches materialized oracle (k1[0] \
      + 1)")
    (Float.equal got_r_sc mat_r_sc
    && Float.equal got_r_sc (k_vals.(0) +. 1.)
    && Float.equal got_mid_sc mat_mid_sc);

  (* Selected true-arm [Where] binder shared between placement and inherited replay (confirm #6
     finding #6): observable [r] retains [y[0]], with [y[j] := (Where(j < 1, Local_scope tmp { ...
     }, 0.) + Get_local tmp) + k2[j]] and top-level [tmp := 10.] in Routine 1. At cell 0 the
     selected arm supplies [tmp] (= 6.), so placement keeps [r] and [y] virtual, and Routine 2
     without a top-level [tmp] inlines [r[0]] cleanly using the same decided-arm binder analysis and
     matches the materialized replay-time oracle (12. + k2_vals2[0] + 1.). *)
  let check_selected_where_binder ~tag ~declare_r_virtual =
    let k1 = mk (tag ^ "k1") and k2 = mk (tag ^ "k2") in
    let y = mk (tag ^ "y") and r = mk ~dims:[| 1 |] (tag ^ "r") in
    let tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let out_mid = mk ~dims:[| 1 |] (tag ^ "outmid")
    and out_after = mk ~dims:[| 1 |] (tag ^ "outafter") in
    let requests =
      stored_nodes [ k1; k2; out_mid ]
      @ inlined tmp_tn
      @ [ (r, Tn.Observe) ]
      @ if declare_r_virtual then inlined r else []
    in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () and j1 = sym () and j2 = sym () in
    let arm_scope =
      scope_of
        ~orig_indices:[| fixed 0 |]
        tmp
        (seq (LL.Set_local (tmp, c 5.)) (LL.Set_local (tmp, add (LL.Get_local tmp) (c 1.))))
    in
    let llc1 =
      List.reduce_exn ~f:seq
        (define_local tmp (c 10.)
        @ [
            loop ~upto:0 i
              (List.reduce_exn ~f:seq
                 [
                   loop_n j1 dim (set y [| iter j1 |] (get k1 [| iter j1 |]));
                   set r [| iter i |] (add (get y [| fixed 0 |]) (c 1.));
                   set out_mid [| iter i |] (get r [| iter i |]);
                 ]);
            loop_n j2 dim
              (set y
                 [| iter j2 |]
                 (add
                    (add (where_ (lt (embed j2) (ic 1)) arm_scope (c 0.)) (LL.Get_local tmp))
                    (get k2 [| iter j2 |])));
          ])
    in
    let llc2 = set out_after [| fixed 0 |] (get r [| fixed 0 |]) in
    let o1 = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:("cpse_" ^ tag ^ "_r1") llc1 in
    p
      (label ^ " (" ^ tag ^ "): R1 keeps observable r and y virtual when selected arm supplies tmp")
      (known_virtual o1 r && known_virtual o1 y);
    let ctx1 =
      run
        ~name:("cpse_" ^ tag ^ "_r1")
        o1
        ~seed:[ (k1, k_vals); (k2, k2_tr_vals); (out_mid, blank 1) ]
    in
    let o2 =
      optimize_in ~requests:(stored out_after) (linked_state ctx1 o1)
        ~name:("cpse_" ^ tag ^ "_r2")
        llc2
    in
    p
      (label ^ " (" ^ tag ^ "): R2 without top-level tmp inlines r and y cleanly")
      (known_virtual o2 r && known_virtual o2 y && count_get o2 r = 0 && count_get o2 y = 0);
    let got =
      execute ~ctx:ctx1
        ~name:("cpse_" ^ tag ^ "_r2")
        o2
        ~seed:[ (k2, k2_ia_vals2); (out_after, blank 1) ]
        ~read:[ out_mid; out_after ]
    in
    let got_mid, got_after = match got with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false in
    let mat_after =
      let km = mk (tag ^ "mk2") and tm = mk ~dims:[| 1 |] (tag ^ "mt") in
      let ym = mk ~dims:[| 1 |] (tag ^ "my") and om = mk ~dims:[| 1 |] (tag ^ "mo") in
      let llc_m =
        List.reduce_exn ~f:seq
          [
            set tm [| fixed 0 |] (c 5.);
            set tm [| fixed 0 |] (add (get tm [| fixed 0 |]) (c 1.));
            set ym
              [| fixed 0 |]
              (add (add (get tm [| fixed 0 |]) (get tm [| fixed 0 |])) (get km [| fixed 0 |]));
            set om [| fixed 0 |] (add (get ym [| fixed 0 |]) (c 1.));
          ]
      in
      (List.hd_exn
         (execute
            ~name:("cpse_" ^ tag ^ "m")
            (optimize ~requests:(stored_nodes [ km; tm; ym; om ]) ~name:("cpse_" ^ tag ^ "m") llc_m)
            ~seed:[ (km, k2_ia_vals2); (om, blank 1) ]
            ~read:[ om ])).(0)
    in
    p
      (label ^ " (" ^ tag
     ^ "): R1 out_mid matches k1[0] + 1 and R2 true-arm replay matches oracle (12 + k2[0] + 1)")
      (Float.equal got_mid (k_vals.(0) +. 1.)
      && Float.equal got_mid got_tm_mid
      && Float.equal got_after (12. +. k2_ia_vals2.(0) +. 1.)
      && Float.equal got_after mat_after)
  in
  check_selected_where_binder ~tag:"tlrswv" ~declare_r_virtual:true;
  check_selected_where_binder ~tag:"tlrswu" ~declare_r_virtual:false;

  (* Unobservable unread y in Routine 1 stays virtual (so a later routine declaring the same
     [scope_id] can still inline it, as in [footprint_materialization]'s [inherited-local] case),
     while a second routine that does not declare [tmp_u] is refused cleanly with [19:declare-local]
     instead of emitting an unbound [Get_local]. *)
  let xu = mk ~dims:[| 1 |] "tlrux" and ku = mk "tlruk" in
  let wu = mk ~dims:[| 1 |] "tlruw" and yu = mk "tlruy" in
  let tmp_u_tn = mk ~dims:[| 1 |] "tlrutmp" and out_wu = mk ~dims:[| 1 |] "tlruoutw" in
  let out_yu = mk "tlruouty" in
  let tmp_u = LL.get_scope tmp_u_tn in
  let iu = sym () and ju = sym () and su2 = sym () in
  let llc_u =
    List.reduce_exn ~f:seq
      (define_local tmp_u (add (get xu [| fixed 0 |]) (c 5.))
      @ [
          loop ~upto:0 iu
            (seq
               (set wu [| iter iu |] (add (get xu [| iter iu |]) (c 1.)))
               (loop_n ju dim
                  (set yu [| iter ju |] (add (LL.Get_local tmp_u) (get ku [| iter ju |])))));
          set out_wu [| fixed 0 |] (get wu [| fixed 0 |]);
        ])
  in
  let llc_u2 = loop_n su2 dim (set out_yu [| iter su2 |] (get yu [| iter su2 |])) in
  let ou, ou_next =
    optimize_chain
      ~requests:(stored_nodes [ xu; ku; out_wu ] @ inlined tmp_u_tn)
      (LL.empty_optimize_ctx ()) ~name:"cpse_tlru" llc_u
  in
  p (label ^ ": unread unobservable y stays virtual in R1") (known_virtual ou yu);
  let u2_rejected =
    match optimize_in ~requests:(stored out_yu) ou_next ~name:"cpse_tlru_r2" llc_u2 with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yu))
  in
  p
    (label ^ ": R2 reading unread unobservable y without tmp is refused with 19:declare-local")
    u2_rejected;
  (* Superseding [yu] in Routine 2 with [Zero_out] + a fresh write drops the inherited [Get_local
     tmp_u] requirement, so Routine 2 compiles and executes cleanly without declaring [tmp_u]. *)
  let k2u = mk "tlruk2" and out_yu_sup = mk "tlruoutysup" in
  let ju2 = sym () and su3 = sym () in
  let llc_u_sup =
    List.reduce_exn ~f:seq
      [
        zero yu;
        loop_n ju2 dim (set yu [| iter ju2 |] (add (get k2u [| iter ju2 |]) (c 2.)));
        loop_n su3 dim (set out_yu_sup [| iter su3 |] (get yu [| iter su3 |]));
      ]
  in
  let ou_sup =
    optimize_in ~requests:(stored k2u @ stored out_yu_sup) ou_next ~name:"cpse_tlru_sup" llc_u_sup
  in
  p
    (label ^ ": R2 superseding unread unobservable y without tmp inlines cleanly")
    (known_virtual ou_sup yu && count_get ou_sup yu = 0);
  let k2_vals = Array.init dim ~f:(fun j -> 30. +. (5. *. Float.of_int j)) in
  let got_sup =
    List.hd_exn
      (execute ~name:"cpse_tlru_sup" ou_sup
         ~seed:[ (k2u, k2_vals); (out_yu_sup, blank dim) ]
         ~read:[ out_yu_sup ])
  in
  let yu_m = mk "tlruym" and k2u_m = mk "tlruk2m" and out_yu_sup_m = mk "tlruoutysupm" in
  let ju2m = sym () and su3m = sym () in
  let llc_u_sup_m =
    List.reduce_exn ~f:seq
      [
        zero yu_m;
        loop_n ju2m dim (set yu_m [| iter ju2m |] (add (get k2u_m [| iter ju2m |]) (c 2.)));
        loop_n su3m dim (set out_yu_sup_m [| iter su3m |] (get yu_m [| iter su3m |]));
      ]
  in
  let got_sup_m =
    List.hd_exn
      (execute ~name:"cpse_tlru_supm"
         (optimize
            ~requests:(stored_nodes [ yu_m; k2u_m; out_yu_sup_m ])
            ~name:"cpse_tlru_supm" llc_u_sup_m)
         ~seed:[ (k2u_m, k2_vals); (out_yu_sup_m, blank dim) ]
         ~read:[ out_yu_sup_m ])
  in
  p_all2
    (label ^ ": R2 superseded y executes to k2 + 2")
    got_sup
    (Array.map k2_vals ~f:(fun v -> v +. 2.))
    ~f:Float.equal;
  p_all2
    (label ^ ": R2 superseded y agrees with materialized oracle")
    got_sup got_sup_m ~f:Float.equal;

  (* Consumer [Local_scope] supplying [tmp_u] keeps [yu] in scope for inherited replay without a
     top-level [Declare_local tmp_u] in Routine 2. *)
  let out_yu_sc = mk ~dims:[| 1 |] "tlruoutysc" in
  let llc_u_sc =
    set out_yu_sc
      [| fixed 0 |]
      (scope_of
         ~orig_indices:[| fixed 0 |]
         tmp_u
         (seq (LL.Set_local (tmp_u, c 5.)) (LL.Set_local (tmp_u, get yu [| fixed 0 |]))))
  in
  let ou_sc = optimize_in ~requests:(stored out_yu_sc) ou_next ~name:"cpse_tlru_sc" llc_u_sc in
  p
    (label ^ ": R2 Local_scope supplying tmp_u inlines inherited y cleanly")
    (known_virtual ou_sc yu && count_get ou_sc yu = 0);
  let got_sc =
    (List.hd_exn
       (execute ~name:"cpse_tlru_sc" ou_sc
          ~seed:[ (ku, k_vals); (out_yu_sc, blank 1) ]
          ~read:[ out_yu_sc ])).(0)
  in
  let mat_add_k ~tag ~v =
    let km = mk (tag ^ "k") and tm = mk ~dims:[| 1 |] (tag ^ "t") in
    let ym = mk ~dims:[| 1 |] (tag ^ "y") and om = mk ~dims:[| 1 |] (tag ^ "o") in
    let llc_m =
      List.reduce_exn ~f:seq
        [
          set tm [| fixed 0 |] (c v);
          set ym [| fixed 0 |] (add (get tm [| fixed 0 |]) (get km [| fixed 0 |]));
          set om [| fixed 0 |] (get ym [| fixed 0 |]);
        ]
    in
    (List.hd_exn
       (execute ~name:("cpse_" ^ tag)
          (optimize ~requests:(stored_nodes [ km; tm; ym; om ]) ~name:("cpse_" ^ tag) llc_m)
          ~seed:[ (km, k_vals); (om, blank 1) ]
          ~read:[ om ])).(0)
  in
  let mat_sc = mat_add_k ~tag:"tlruscm" ~v:5. in
  p
    (label ^ ": R2 Local_scope supplying tmp_u matches materialized replay-time oracle (5 + k[0])")
    (Float.equal got_sc mat_sc && Float.equal got_sc (5. +. k_vals.(0)));

  (* Consumer [Local_scope] whose body declares [tmp_u] via [Declare_local] also supplies [tmp_u] in
     scope for inherited replay. *)
  let res_sc_tn = mk ~dims:[| 1 |] "tlruressc" and out_yu_sc2 = mk ~dims:[| 1 |] "tlruoutysc2" in
  let res_sc = LL.get_scope res_sc_tn in
  let llc_u_sc2 =
    set out_yu_sc2
      [| fixed 0 |]
      (scope_of
         ~orig_indices:[| fixed 0 |]
         res_sc
         (List.reduce_exn ~f:seq
            (define_local tmp_u (c 9.) @ [ LL.Set_local (res_sc, get yu [| fixed 0 |]) ])))
  in
  let ou_sc2 =
    optimize_in
      ~requests:(stored out_yu_sc2 @ inlined res_sc_tn)
      ou_next ~name:"cpse_tlru_sc2" llc_u_sc2
  in
  p
    (label ^ ": R2 Local_scope declaring tmp_u in body inlines inherited y cleanly")
    (known_virtual ou_sc2 yu && count_get ou_sc2 yu = 0);
  let got_sc2 =
    (List.hd_exn
       (execute ~name:"cpse_tlru_sc2" ou_sc2
          ~seed:[ (ku, k_vals); (out_yu_sc2, blank 1) ]
          ~read:[ out_yu_sc2 ])).(0)
  in
  let mat_sc2 = mat_add_k ~tag:"tlrusc2m" ~v:9. in
  p
    (label
   ^ ": R2 Local_scope declaring tmp_u in body matches materialized replay-time oracle (9 + k[0])")
    (Float.equal got_sc2 mat_sc2 && Float.equal got_sc2 (9. +. k_vals.(0)));

  (* Reversed-order declaration inside a consumer [Local_scope] body (gh-ocannl-2100): reading [yu]
     before [Declare_local tmp_u] in the same body must be refused with [19:declare-local]. *)
  let res_sc_rev_tn = mk ~dims:[| 1 |] "tlruresscrev"
  and out_yu_sc_rev = mk ~dims:[| 1 |] "tlruoutyscrev" in
  let res_sc_rev = LL.get_scope res_sc_rev_tn in
  let llc_u_sc_rev =
    set out_yu_sc_rev
      [| fixed 0 |]
      (scope_of
         ~orig_indices:[| fixed 0 |]
         res_sc_rev
         (List.reduce_exn ~f:seq
            (LL.Set_local (res_sc_rev, get yu [| fixed 0 |]) :: define_local tmp_u (c 9.))))
  in
  let sc_rev_rejected =
    match
      optimize_in
        ~requests:(stored out_yu_sc_rev @ inlined res_sc_rev_tn)
        ou_next ~name:"cpse_tlru_screv" llc_u_sc_rev
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yu))
  in
  p
    (label
   ^ ": R2 Local_scope reading y before Declare_local tmp_u is refused with 19:declare-local")
    sc_rev_rejected;

  (* Sibling [Local_scope] operand supplying [tmp_u] in the same statement (gh-ocannl-2258):
     [Local_scope tmp_u { tmp_u := 5; tmp_u := tmp_u + 1 } + yu[0]] (and reversed operand order)
     declares [tmp_u] in the statement's shared block, ordered by [C_syntax.pp_local_defs]. *)
  let sib_scope () =
    scope_of
      ~orig_indices:[| fixed 0 |]
      tmp_u
      (seq (LL.Set_local (tmp_u, c 5.)) (LL.Set_local (tmp_u, add (LL.Get_local tmp_u) (c 1.))))
  in
  let out_sib1 = mk ~dims:[| 1 |] "tlruoutsib1" and out_sib2 = mk ~dims:[| 1 |] "tlruoutsib2" in
  let llc_sib =
    seq
      (set out_sib1 [| fixed 0 |] (add (sib_scope ()) (get yu [| fixed 0 |])))
      (set out_sib2 [| fixed 0 |] (add (get yu [| fixed 0 |]) (sib_scope ())))
  in
  let o_sib =
    optimize_in ~requests:(stored out_sib1 @ stored out_sib2) ou_next ~name:"cpse_tlru_sib" llc_sib
  in
  p
    (label ^ ": R2 sibling Local_scope supplying tmp_u inlines inherited y cleanly")
    (known_virtual o_sib yu && count_get o_sib yu = 0);
  let got_sib =
    execute ~name:"cpse_tlru_sib" o_sib
      ~seed:[ (ku, k_vals); (out_sib1, blank 1); (out_sib2, blank 1) ]
      ~read:[ out_sib1; out_sib2 ]
  in
  let sib_expected = 6. +. (6. +. k_vals.(0)) in
  let got_sib1, got_sib2 = match got_sib with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false in
  let mat_sib =
    let km = mk "tlrusibmk" and tm = mk ~dims:[| 1 |] "tlrusibmt" in
    let ym = mk ~dims:[| 1 |] "tlrusibmy" and om = mk ~dims:[| 1 |] "tlrusibmo" in
    let llc_m =
      List.reduce_exn ~f:seq
        [
          set tm [| fixed 0 |] (c 5.);
          set tm [| fixed 0 |] (add (get tm [| fixed 0 |]) (c 1.));
          set ym [| fixed 0 |] (add (get tm [| fixed 0 |]) (get km [| fixed 0 |]));
          set om [| fixed 0 |] (add (get tm [| fixed 0 |]) (get ym [| fixed 0 |]));
        ]
    in
    (List.hd_exn
       (execute ~name:"cpse_tlru_sibm"
          (optimize ~requests:(stored_nodes [ km; tm; ym; om ]) ~name:"cpse_tlru_sibm" llc_m)
          ~seed:[ (km, k_vals); (om, blank 1) ]
          ~read:[ om ])).(0)
  in
  p
    (label
   ^ ": R2 sibling Local_scope matches materialized replay-time oracle in both operand orders")
    (Float.equal got_sib1 mat_sib && Float.equal got_sib2 mat_sib
   && Float.equal got_sib1 sib_expected);

  (* Footprint preference on sibling-bound inherited [yu] (confirm #4 finding #7): the prologue
     cannot see the read-site sibling [Local_scope tmp_u], so [footprint_prologue] reports
     [`Unsupported] instead of raising [19:declare-local] and [footprint_get] falls back to plain
     inlining at the read site in both operand orders against [mat_sib]. *)
  let out_sib_fp1 = mk ~dims:[| 1 |] "tlruoutsibfp1"
  and out_sib_fp2 = mk ~dims:[| 1 |] "tlruoutsibfp2" in
  let llc_sib_fp =
    seq
      (set out_sib_fp1 [| fixed 0 |] (add (sib_scope ()) (get yu [| fixed 0 |])))
      (set out_sib_fp2 [| fixed 0 |] (add (get yu [| fixed 0 |]) (sib_scope ())))
  in
  let fp_ctx = LL.decide_search ou_next [ (yu, Tn.Search_request.Footprint) ] in
  let o_sib_fp =
    optimize_in
      ~requests:(stored out_sib_fp1 @ stored out_sib_fp2)
      fp_ctx ~name:"cpse_tlru_sib_fp" llc_sib_fp
  in
  p
    (label ^ ": R2 footprint preference on sibling-bound inherited y falls back to clean inlining")
    (known_virtual o_sib_fp yu && count_get o_sib_fp yu = 0);
  let got_sib_fp =
    execute ~name:"cpse_tlru_sib_fp" o_sib_fp
      ~seed:[ (ku, k_vals); (out_sib_fp1, blank 1); (out_sib_fp2, blank 1) ]
      ~read:[ out_sib_fp1; out_sib_fp2 ]
  in
  let got_sib_fp1, got_sib_fp2 =
    match got_sib_fp with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false
  in
  p
    (label ^ ": R2 footprint preference on sibling-bound inherited y matches mat_sib in both orders")
    (Float.equal got_sib_fp1 mat_sib && Float.equal got_sib_fp2 mat_sib
    && Float.equal got_sib_fp1 sib_expected);

  (* Conditional sibling binder inside one [Where] arm (confirm #4 finding #6): observable [rw[i] :=
     (Where(i < 1, Local_scope tmp_cb { ... }, 0.) + Get_local tmp_cb) + k[i]] with [tmp_cb]
     declared in Routine 1 must NOT treat the conditional arm's binder as binding the sibling
     [Get_local tmp_cb] for all cells; Routine 1 commits [rw] [On_device]
     ([Observed_reader_reads_local]), and Routine 2 without [tmp_cb] reads the false-arm cell
     [rw[1]] cleanly from its buffer in parity with the materialized oracle. *)
  let cb_k_vals = [| 8.; 14. |] in
  let build_cond_binder ~tag ~materialize_r =
    let k = mk ~dims:[| 2 |] (tag ^ "k") in
    let r = mk ~dims:[| 2 |] (tag ^ "r") and tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let out_r = mk ~dims:[| 1 |] (tag ^ "outr") in
    let requests =
      stored_nodes [ k ] @ inlined tmp_tn @ if materialize_r then stored r else [ (r, Tn.Observe) ]
    in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () in
    let cond_scope =
      scope_of
        ~orig_indices:[| fixed 0 |]
        tmp
        (seq (LL.Set_local (tmp, c 5.)) (LL.Set_local (tmp, add (LL.Get_local tmp) (c 1.))))
    in
    let llc1 =
      List.reduce_exn ~f:seq
        (define_local tmp (c 10.)
        @ [
            loop_n i 2
              (set r
                 [| iter i |]
                 (add
                    (add (where_ (lt (embed i) (ic 1)) cond_scope (c 0.)) (LL.Get_local tmp))
                    (get k [| iter i |])));
          ])
    in
    let llc2 = set out_r [| fixed 0 |] (get r [| fixed 1 |]) in
    (requests, llc1, llc2, k, r, out_r)
  in
  let requests, cb_llc1, cb_llc2, cb_k, cb_r, cb_out =
    build_cond_binder ~tag:"tlrcb" ~materialize_r:false
  in
  let cb_o1 = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"cpse_tlrcb_r1" cb_llc1 in
  p
    (label
   ^ ": observable r with one-arm Where Local_scope commits On_device (Observed_reader_reads_local)"
    )
    (Option.equal Tn.equal_provenance (rejection_code cb_o1 cb_r)
       (Some Tn.Observed_reader_reads_local)
    && known_non_virtual cb_o1 cb_r
    && not (known_local cb_o1 cb_r));
  let cb_ctx1 = run ~name:"cpse_tlrcb_r1" cb_o1 ~seed:[ (cb_k, cb_k_vals) ] in
  let cb_o2 =
    optimize_in ~requests:(stored cb_out) (linked_state cb_ctx1 cb_o1) ~name:"cpse_tlrcb_r2" cb_llc2
  in
  p
    (label ^ ": R2 reading false-arm cell r[1] without tmp reads from buffer")
    (count_get cb_o2 cb_r = 1);
  let got_cb =
    (List.hd_exn
       (execute ~ctx:cb_ctx1 ~name:"cpse_tlrcb_r2" cb_o2
          ~seed:[ (cb_out, blank 1) ]
          ~read:[ cb_out ])).(0)
  in
  let requests, cb_llc1m, cb_llc2m, cb_km, _, cb_outm =
    build_cond_binder ~tag:"tlrcbm" ~materialize_r:true
  in
  let cb_o1m = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"cpse_tlrcbm_r1" cb_llc1m in
  let cb_ctx1m = run ~name:"cpse_tlrcbm_r1" cb_o1m ~seed:[ (cb_km, cb_k_vals) ] in
  let cb_o2m =
    optimize_in ~requests:(stored cb_outm) (linked_state cb_ctx1m cb_o1m) ~name:"cpse_tlrcbm_r2"
      cb_llc2m
  in
  let got_cbm =
    (List.hd_exn
       (execute ~ctx:cb_ctx1m ~name:"cpse_tlrcbm_r2" cb_o2m
          ~seed:[ (cb_outm, blank 1) ]
          ~read:[ cb_outm ])).(0)
  in
  p
    (label ^ ": R2 false-arm cell r[1] executes to 6. + k[1] (20.) and matches materialized oracle")
    (Float.equal got_cb (6. +. cb_k_vals.(1)) && Float.equal got_cb got_cbm);

  (* Intra-arm vs outer-sibling scope in an undecided [Where] (Codex round 8): inside the arm,
     [Where(flag[0], sib_scope () + yu[0], 0.)] binds [tmp_u] for [yu[0]] and executes in parity
     with [mat_sib]; outside the arm, [Where(flag[0], sib_scope (), 0.) + yu[0]] is refused with
     [19:declare-local]. *)
  let flag = mk ~dims:[| 1 |] "tlruflag" and out_arm = mk ~dims:[| 1 |] "tlruoutarm" in
  let out_arm_out = mk ~dims:[| 1 |] "tlruoutarmout" in
  let llc_in_arm =
    set out_arm
      [| fixed 0 |]
      (where_ (get flag [| fixed 0 |]) (add (sib_scope ()) (get yu [| fixed 0 |])) (c 0.))
  in
  let o_arm =
    optimize_in ~requests:(stored flag @ stored out_arm) ou_next ~name:"cpse_tlru_arm" llc_in_arm
  in
  p
    (label ^ ": R2 intra-arm sibling Local_scope inside undecided Where inlines inherited y cleanly")
    (known_virtual o_arm yu && count_get o_arm yu = 0);
  let got_arm =
    (List.hd_exn
       (execute ~name:"cpse_tlru_arm" o_arm
          ~seed:[ (flag, [| 1. |]); (ku, k_vals); (out_arm, blank 1) ]
          ~read:[ out_arm ])).(0)
  in
  p
    (label ^ ": R2 intra-arm sibling Local_scope matches mat_sib")
    (Float.equal got_arm mat_sib && Float.equal got_arm sib_expected);
  let llc_out_arm =
    set out_arm_out
      [| fixed 0 |]
      (add (where_ (get flag [| fixed 0 |]) (sib_scope ()) (c 0.)) (get yu [| fixed 0 |]))
  in
  let out_arm_rejected =
    match
      optimize_in
        ~requests:(stored flag @ stored out_arm_out)
        ou_next ~name:"cpse_tlru_arm_out" llc_out_arm
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yu))
  in
  p
    (label ^ ": R2 one-arm Where Local_scope does not authorize outer sibling read of y")
    out_arm_rejected;

  (* Statically open gate (Codex round 10): [Relu_gate(1., sib_scope ()) + yu[0]] provably evaluates
     its second operand, so [sib_scope ()] binds [tmp_u] for sibling [yu[0]] in the shared block. *)
  let out_open_gate = mk ~dims:[| 1 |] "tlruoutog" in
  let llc_open_gate =
    set out_open_gate
      [| fixed 0 |]
      (add
         (LL.Binop (Ir.Ops.Relu_gate, (c 1., Ir.Ops.single), (sib_scope (), Ir.Ops.single)))
         (get yu [| fixed 0 |]))
  in
  let o_open_gate =
    optimize_in ~requests:(stored out_open_gate) ou_next ~name:"cpse_tlru_og" llc_open_gate
  in
  p
    (label ^ ": R2 statically open Relu_gate sibling Local_scope inlines inherited y cleanly")
    (known_virtual o_open_gate yu && count_get o_open_gate yu = 0);
  let got_open_gate =
    (List.hd_exn
       (execute ~name:"cpse_tlru_og" o_open_gate
          ~seed:[ (ku, k_vals); (out_open_gate, blank 1) ]
          ~read:[ out_open_gate ])).(0)
  in
  p
    (label ^ ": R2 statically open Relu_gate matches mat_sib")
    (Float.equal got_open_gate mat_sib && Float.equal got_open_gate sib_expected);

  (* Statically open [Satur01_gate] (confirm #9 finding #5): [Satur01_gate(0.5, sib_scope ()) +
     yu[0]] provably satisfies [0 < 0.5 < 1], so [sib_scope ()] binds [tmp_u] for sibling [yu[0]] in
     the shared block. *)
  let out_open_sat01 = mk ~dims:[| 1 |] "tlruoutogs01" in
  let llc_open_sat01 =
    set out_open_sat01
      [| fixed 0 |]
      (add
         (LL.Binop (Ir.Ops.Satur01_gate, (c 0.5, Ir.Ops.single), (sib_scope (), Ir.Ops.single)))
         (get yu [| fixed 0 |]))
  in
  let o_open_sat01 =
    optimize_in ~requests:(stored out_open_sat01) ou_next ~name:"cpse_tlru_ogs01" llc_open_sat01
  in
  p
    (label ^ ": R2 statically open Satur01_gate sibling Local_scope inlines inherited y cleanly")
    (known_virtual o_open_sat01 yu && count_get o_open_sat01 yu = 0);
  let got_open_sat01 =
    (List.hd_exn
       (execute ~name:"cpse_tlru_ogs01" o_open_sat01
          ~seed:[ (ku, k_vals); (out_open_sat01, blank 1) ]
          ~read:[ out_open_sat01 ])).(0)
  in
  p
    (label ^ ": R2 statically open Satur01_gate matches mat_sib")
    (Float.equal got_open_sat01 mat_sib && Float.equal got_open_sat01 sib_expected);

  (* Rounded-literal [Satur01_gate] boundaries at [single] (gh-ocannl-2569): [1. -. 3. *. 0x1p-26]
     rounds to [1. -. 0x1p-24 < 1.] in single and inlines in parity with [mat_sib], whereas the
     midpoint [1. -. 0x1p-25] rounds to [1.0] and still refuses with [19:declare-local]; at the low
     end, [0x1p-126 -. 0x1p-150] rounds up to the smallest normal f32 [0x1p-126] and inlines, while
     [0x1p-126 -. 3. *. 0x1p-151] rounds to an f32 subnormal and refuses for FTZ soundness. *)
  let check_single_sat01_open ~tag ~desc gate_const =
    let out_tn = mk ~dims:[| 1 |] ("tlruout" ^ tag) in
    let llc =
      set out_tn
        [| fixed 0 |]
        (add
           (LL.Binop
              (Ir.Ops.Satur01_gate, (c gate_const, Ir.Ops.single), (sib_scope (), Ir.Ops.single)))
           (get yu [| fixed 0 |]))
    in
    let o = optimize_in ~requests:(stored out_tn) ou_next ~name:("cpse_" ^ tag) llc in
    p
      (label ^ ": R2 Satur01_gate (" ^ desc ^ ") inlines inherited y cleanly")
      (known_virtual o yu && count_get o yu = 0);
    let got =
      (List.hd_exn
         (execute ~name:("cpse_" ^ tag) o
            ~seed:[ (ku, k_vals); (out_tn, blank 1) ]
            ~read:[ out_tn ])).(0)
    in
    p
      (label ^ ": R2 Satur01_gate (" ^ desc ^ ") matches mat_sib")
      (Float.equal got mat_sib && Float.equal got sib_expected)
  in
  let check_single_sat01_refused ~tag ~desc ~expect_shut_mat gate_const =
    let out_tn = mk ~dims:[| 1 |] ("tlruout" ^ tag) in
    let llc =
      set out_tn
        [| fixed 0 |]
        (add
           (LL.Binop
              (Ir.Ops.Satur01_gate, (c gate_const, Ir.Ops.single), (sib_scope (), Ir.Ops.single)))
           (get yu [| fixed 0 |]))
    in
    let refused =
      match optimize_in ~requests:(stored out_tn) ou_next ~name:("cpse_" ^ tag) llc with
      | _ -> false
      | exception Utils.User_error msg ->
          String.is_substring msg ~substring:"19:declare-local"
          && String.is_substring msg
               ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yu))
    in
    p (label ^ ": R2 Satur01_gate (" ^ desc ^ ") refuses with 19:declare-local") refused;
    if expect_shut_mat then
      let km = mk (tag ^ "mk") and tm = mk ~dims:[| 1 |] (tag ^ "mt") in
      let ym = mk ~dims:[| 1 |] (tag ^ "my") and om = mk ~dims:[| 1 |] (tag ^ "mo") in
      let llc_m =
        List.reduce_exn ~f:seq
          [
            set tm [| fixed 0 |] (c 5.);
            set tm [| fixed 0 |] (add (get tm [| fixed 0 |]) (c 1.));
            set ym [| fixed 0 |] (add (get tm [| fixed 0 |]) (get km [| fixed 0 |]));
            set om
              [| fixed 0 |]
              (add
                 (LL.Binop
                    ( Ir.Ops.Satur01_gate,
                      (c gate_const, Ir.Ops.single),
                      (get tm [| fixed 0 |], Ir.Ops.single) ))
                 (get ym [| fixed 0 |]));
          ]
      in
      let got_mat =
        (List.hd_exn
           (execute
              ~name:("cpse_" ^ tag ^ "_mat")
              (optimize
                 ~requests:(stored_nodes [ km; tm; ym; om ])
                 ~name:("cpse_" ^ tag ^ "_mat")
                 llc_m)
              ~seed:[ (km, k_vals); (om, blank 1) ]
              ~read:[ om ])).(0)
      in
      p
        (label ^ ": R2 Satur01_gate (" ^ desc ^ ") materialized twin closes gate (mat_sib - 6.)")
        (Float.equal got_mat (mat_sib -. 6.) && Float.equal got_mat (6. +. k_vals.(0)))
  in
  check_single_sat01_open ~tag:"tlrus01rnd" ~desc:"single 1 - 3*2^-26 rounds below 1"
    (1. -. (3. *. 0x1p-26));
  check_single_sat01_refused ~tag:"tlrus01mid" ~desc:"single 1 - 2^-25 midpoint rounds to 1"
    ~expect_shut_mat:true (1. -. 0x1p-25);
  check_single_sat01_open ~tag:"tlrus01norm" ~desc:"single 2^-126 - 2^-150 rounds to normal"
    (0x1p-126 -. 0x1p-150);
  (* FTZ subnormal refusal has no cross-backend shut-gate execution twin: IEEE cc/HIP keep f32
     subnormals (gate open), while Metal and default CUDA (--ftz=true) flush them to zero. *)
  check_single_sat01_refused ~tag:"tlrus01sub" ~desc:"single 2^-126 - 3*2^-151 rounds to subnormal"
    ~expect_shut_mat:false
    (0x1p-126 -. (3. *. 0x1p-151));

  (* Narrow-precision [Satur01_gate] rounding controls (gh-ocannl-2569) for [half], [bfloat16] and
     [fp8]: each open case rounds strictly inside [(0, 1)] (and stays normal for [bfloat16]) and
     executes against its materialized oracle; each boundary case rounds to [0.0], [1.0], or a
     [bfloat16] subnormal and refuses with [19:declare-local]. All arithmetic operands (3, 4, 5, 1,
     6, 10, 16) are exact in every narrow float format, including e5m2 [fp8]. *)
  let check_narrow_sat01 ~prec ~first_id ~prefix ~prec_label ~open_cases ~refused_cases =
    let mk_p = node_factory ~prec ~first_id ~dims:[| 1 |] () in
    let kp = mk_p (prefix ^ "k") and yp = mk_p (prefix ^ "y") in
    let tmp_p_tn = mk_p (prefix ^ "tmp") in
    let tmp_p = LL.get_scope tmp_p_tn in
    let kp_vals = [| 4. |] in
    let llc_r1 =
      List.reduce_exn ~f:seq
        (define_local tmp_p (c 3.)
        @ [ set yp [| fixed 0 |] (add_own (LL.Get_local tmp_p) (get kp [| fixed 0 |])) ])
    in
    let _, ou_p_next =
      optimize_chain
        ~requests:(stored kp @ inlined tmp_p_tn)
        (LL.empty_optimize_ctx ())
        ~name:("cpse_" ^ prefix ^ "_r1")
        llc_r1
    in
    let sib_scope_p () =
      scope_of
        ~orig_indices:[| fixed 0 |]
        tmp_p
        (seq
           (LL.Set_local (tmp_p, c 5.))
           (LL.Set_local (tmp_p, add_own (LL.Get_local tmp_p) (c 1.))))
    in
    let expected = 6. +. (6. +. kp_vals.(0)) in
    let mat_p =
      let km = mk_p (prefix ^ "mk") and tm = mk_p (prefix ^ "mt") in
      let ym = mk_p (prefix ^ "my") and om = mk_p (prefix ^ "mo") in
      let llc_m =
        List.reduce_exn ~f:seq
          [
            set tm [| fixed 0 |] (c 5.);
            set tm [| fixed 0 |] (add_own (get tm [| fixed 0 |]) (c 1.));
            set ym [| fixed 0 |] (add_own (get tm [| fixed 0 |]) (get km [| fixed 0 |]));
            set om [| fixed 0 |] (add_own (get tm [| fixed 0 |]) (get ym [| fixed 0 |]));
          ]
      in
      (List.hd_exn
         (execute
            ~name:("cpse_" ^ prefix ^ "_m")
            (optimize
               ~requests:(stored_nodes [ km; tm; ym; om ])
               ~name:("cpse_" ^ prefix ^ "_m")
               llc_m)
            ~seed:[ (km, kp_vals); (om, blank 1) ]
            ~read:[ om ])).(0)
    in
    List.iter open_cases ~f:(fun (tag, desc, gate_const) ->
        let out_tn = mk_p (prefix ^ "o" ^ tag) in
        let llc =
          set out_tn
            [| fixed 0 |]
            (add_own
               (binop_own Ir.Ops.Satur01_gate (c gate_const) (sib_scope_p ()))
               (get yp [| fixed 0 |]))
        in
        let o =
          optimize_in ~requests:(stored out_tn) ou_p_next ~name:("cpse_" ^ prefix ^ tag) llc
        in
        p
          (label ^ ": R2 " ^ prec_label ^ " Satur01_gate (" ^ desc ^ ") inlines inherited y cleanly")
          (known_virtual o yp && count_get o yp = 0);
        let got =
          (List.hd_exn
             (execute
                ~name:("cpse_" ^ prefix ^ tag)
                o
                ~seed:[ (kp, kp_vals); (out_tn, blank 1) ]
                ~read:[ out_tn ])).(0)
        in
        p
          (label ^ ": R2 " ^ prec_label ^ " Satur01_gate (" ^ desc ^ ") matches materialized oracle")
          (Float.equal got mat_p && Float.equal got expected));
    List.iter refused_cases ~f:(fun (tag, desc, expect_shut_mat, gate_const) ->
        let out_tn = mk_p (prefix ^ "o" ^ tag) in
        let llc =
          set out_tn
            [| fixed 0 |]
            (add_own
               (binop_own Ir.Ops.Satur01_gate (c gate_const) (sib_scope_p ()))
               (get yp [| fixed 0 |]))
        in
        let refused =
          match
            optimize_in ~requests:(stored out_tn) ou_p_next ~name:("cpse_" ^ prefix ^ tag) llc
          with
          | _ -> false
          | exception Utils.User_error msg ->
              String.is_substring msg ~substring:"19:declare-local"
              && String.is_substring msg
                   ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yp))
        in
        p
          (label ^ ": R2 " ^ prec_label ^ " Satur01_gate (" ^ desc
         ^ ") refuses with 19:declare-local")
          refused;
        if expect_shut_mat then
          let km = mk_p (prefix ^ tag ^ "mk") and tm = mk_p (prefix ^ tag ^ "mt") in
          let ym = mk_p (prefix ^ tag ^ "my") and om = mk_p (prefix ^ tag ^ "mo") in
          let llc_m =
            List.reduce_exn ~f:seq
              [
                set tm [| fixed 0 |] (c 5.);
                set tm [| fixed 0 |] (add_own (get tm [| fixed 0 |]) (c 1.));
                set ym [| fixed 0 |] (add_own (get tm [| fixed 0 |]) (get km [| fixed 0 |]));
                set om
                  [| fixed 0 |]
                  (add_own
                     (binop_own Ir.Ops.Satur01_gate (c gate_const) (get tm [| fixed 0 |]))
                     (get ym [| fixed 0 |]));
              ]
          in
          let got_mat =
            (List.hd_exn
               (execute
                  ~name:("cpse_" ^ prefix ^ tag ^ "_mat")
                  (optimize
                     ~requests:(stored_nodes [ km; tm; ym; om ])
                     ~name:("cpse_" ^ prefix ^ tag ^ "_mat")
                     llc_m)
                  ~seed:[ (km, kp_vals); (om, blank 1) ]
                  ~read:[ om ])).(0)
          in
          p
            (label ^ ": R2 " ^ prec_label ^ " Satur01_gate (" ^ desc
           ^ ") materialized twin closes gate (mat - 6.)")
            (Float.equal got_mat (mat_p -. 6.) && Float.equal got_mat (6. +. kp_vals.(0))))
  in
  check_narrow_sat01 ~prec:Ir.Ops.half ~first_id:15950 ~prefix:"tlruh" ~prec_label:"half"
    ~open_cases:
      [
        ("hi", "1 - 3*2^-13 rounds below 1", 1. -. (3. *. 0x1p-13));
        ("sub", "2^-24 smallest subnormal", 0x1p-24);
      ]
    ~refused_cases:
      [
        ("himid", "1 - 2^-12 midpoint rounds to 1", true, 1. -. 0x1p-12);
        ("lo", "2^-25 midpoint rounds to 0", true, 0x1p-25);
      ];
  check_narrow_sat01 ~prec:Ir.Ops.bfloat16 ~first_id:16000 ~prefix:"tlrubf" ~prec_label:"bfloat16"
    ~open_cases:[ ("hi", "1 - 3*2^-10 rounds below 1", 1. -. (3. *. 0x1p-10)) ]
    ~refused_cases:
      [
        ("himid", "1 - 2^-9 midpoint rounds to 1", true, 1. -. 0x1p-9);
        ("sub", "2^-130 subnormal refused for FTZ", false, 0x1p-130);
      ];
  check_narrow_sat01 ~prec:Ir.Ops.fp8 ~first_id:16050 ~prefix:"tlrufp8" ~prec_label:"fp8"
    ~open_cases:
      [
        ("hi", "0.90625 rounds to 0.875 below 1", 0.90625);
        ("sub", "2^-16 smallest e5m2 subnormal", 0x1p-16);
      ]
    ~refused_cases:
      [
        ("himid", "0.9375 midpoint rounds to 1", true, 0.9375);
        ("lo", "2^-17 midpoint rounds to 0", true, 0x1p-17);
      ];

  (* Mixed-precision open gate on a declared-virtual observable [int32] output (gh-ocannl-2551):
     [Relu_gate(16777217, Local_scope tmp { ... }) + Get_local tmp], where literal [16777217.]
     carries its natural [single] annotation. At the operator's [int32] evaluation precision,
     [16777217] is exact and provably positive, whereas at [single] it exceeds the [2^24]
     exact-integer cutoff and widens to [top]. Placement must therefore evaluate [gate_open] at
     [int32] rather than [single] and keep [y_i32] virtual instead of raising [19:declare-local]. *)
  let mk_i32 = node_factory ~prec:Ir.Ops.int32 ~first_id:15900 ~dims:[| 1 |] () in
  let build_i32_open_gate ~tag ~materialize_y =
    let k_i32 = mk_i32 (tag ^ "k") and y_i32 = mk_i32 (tag ^ "y") in
    let out_i32 = mk_i32 (tag ^ "out") and tmp_i32_tn = mk_i32 (tag ^ "tmp") in
    let requests =
      stored k_i32 @ inlined tmp_i32_tn
      @ if materialize_y then stored y_i32 else inlined y_i32 @ [ (y_i32, Tn.Observe) ]
    in
    let tmp_i32 = LL.get_scope tmp_i32_tn in
    let tmp_scope =
      scope_of
        ~orig_indices:[| fixed 0 |]
        tmp_i32
        (LL.Set_local (tmp_i32, add_own (get k_i32 [| fixed 0 |]) (c 7.)))
    in
    let llc_r1 =
      set y_i32
        [| fixed 0 |]
        (add_own (binop_own Ir.Ops.Relu_gate (c 16777217.) tmp_scope) (LL.Get_local tmp_i32))
    in
    let llc_r2 = set out_i32 [| fixed 0 |] (get y_i32 [| fixed 0 |]) in
    (requests, k_i32, y_i32, out_i32, llc_r1, llc_r2)
  in
  let requests, k_i32, y_i32, out_i32, llc_i32_r1, llc_i32_r2 =
    build_i32_open_gate ~tag:"tlruogi32" ~materialize_y:false
  in
  let o_i32_r1, o_i32_r1_next =
    optimize_chain ~requests (LL.empty_optimize_ctx ()) ~name:"cpse_tlru_ogi32_r1" llc_i32_r1
  in
  p
    (label
   ^ ": mixed-precision int32 observable Relu_gate(16777217, Local_scope tmp) + tmp stays virtual \
      in R1")
    (known_virtual o_i32_r1 y_i32);
  let o_i32_r2 =
    optimize_in ~requests:(stored out_i32) o_i32_r1_next ~name:"cpse_tlru_ogi32_r2" llc_i32_r2
  in
  p
    (label ^ ": mixed-precision int32 observable Relu_gate(16777217, ...) inlines cleanly in R2")
    (known_virtual o_i32_r2 y_i32 && count_get o_i32_r2 y_i32 = 0);
  let got_i32 =
    (List.hd_exn
       (execute ~name:"cpse_tlru_ogi32_r2" o_i32_r2
          ~seed:[ (k_i32, [| 11. |]); (out_i32, blank 1) ]
          ~read:[ out_i32 ])).(0)
  in
  let requests, k_i32_m, y_i32_m, out_i32_m, llc_i32_m1, llc_i32_m2 =
    build_i32_open_gate ~tag:"tlruogi32m" ~materialize_y:true
  in
  let o_i32_m1 =
    optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:"cpse_tlru_ogi32_m1" llc_i32_m1
  in
  let ctx_i32_m =
    run ~name:"cpse_tlru_ogi32_m1" o_i32_m1 ~seed:[ (k_i32_m, [| 11. |]); (y_i32_m, blank 1) ]
  in
  let o_i32_m2 =
    optimize_in ~requests:(stored out_i32_m) (linked_state ctx_i32_m o_i32_m1)
      ~name:"cpse_tlru_ogi32_m2" llc_i32_m2
  in
  let mat_i32 =
    (List.hd_exn
       (execute ~ctx:ctx_i32_m ~name:"cpse_tlru_ogi32_m2" o_i32_m2
          ~seed:[ (out_i32_m, blank 1) ]
          ~read:[ out_i32_m ])).(0)
  in
  p
    (label ^ ": mixed-precision int32 open Relu_gate matches materialized oracle (2 * (11 + 7))")
    (Float.equal got_i32 mat_i32 && Float.equal got_i32 36.);

  (* [If] condition [Local_scope] supplying [tmp_u] for the guarded body (emitted in one enclosing
     block by [C_syntax.pp_ll]). *)
  let out_if = mk ~dims:[| 1 |] "tlruoutif" in
  let llc_if = if_ (sib_scope ()) (set out_if [| fixed 0 |] (get yu [| fixed 0 |])) in
  let o_if = optimize_in ~requests:(stored out_if) ou_next ~name:"cpse_tlru_if" llc_if in
  p
    (label ^ ": R2 If-condition Local_scope supplying tmp_u inlines inherited y in guarded body")
    (known_virtual o_if yu && count_get o_if yu = 0);
  let got_if =
    (List.hd_exn
       (execute ~name:"cpse_tlru_if" o_if
          ~seed:[ (ku, k_vals); (out_if, blank 1) ]
          ~read:[ out_if ])).(0)
  in
  let mat_if = mat_add_k ~tag:"tlruifm" ~v:6. in
  p
    (label ^ ": R2 If-condition Local_scope matches materialized replay-time oracle (6 + k[0])")
    (Float.equal got_if mat_if && Float.equal got_if (6. +. k_vals.(0)));

  (* [Scan_loop] initializer [Local_scope] (confirm #2 finding #7): [C_syntax.pp_ll] closes each
     carried initializer's local-definition block before entering the loop, so a [Local_scope] in
     [c.init] is NOT in scope inside [body] and reading [yu] there must be refused with
     [19:declare-local]. *)
  let scan_acc_tn = mk ~dims:[| 1 |] "tlruscanacc" and out_scan = mk ~dims:[| 1 |] "tlruoutscan" in
  let scan_cr = carry ~init:(sib_scope ()) scan_acc_tn in
  let scan_idx = sym () in
  let llc_scan =
    scan ~upto:0 scan_idx ~carried:[ scan_cr ]
      (seq (set_next scan_cr (prev scan_cr)) (set out_scan [| fixed 0 |] (get yu [| fixed 0 |])))
  in
  let scan_rejected =
    match
      optimize_in
        ~requests:(stored out_scan @ inlined scan_acc_tn)
        ou_next ~name:"cpse_tlru_scan" llc_scan
    with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yu))
  in
  p
    (label
   ^ ": R2 Scan_loop init Local_scope does not leak into body (refused with 19:declare-local)")
    scan_rejected;

  (* Transitive sibling [Local_scope] during [close_replay] and observable placement (confirm #2
     finding #5 & confirm #3 finding #6): Routine 1 captures observable [rt1]/[rt2] with a retained
     [Get yt] beside a sibling [Local_scope tmp_t] supplying [tmp_t] (both operand orders). Because
     [replay_local_deps] carries the read-site sibling binder into [yt]'s free locals, observable
     [rt1]/[rt2] stay virtual (NOT materialized [On_device]). Routine 2 runs with a DIFFERENT [kt]
     value ([kt_vals2]) and no external [tmp_t]; [close_replay]'s [Set_local] arm propagates the
     sibling [Local_scope] binder so [rt1]/[rt2] recompute with [kt_vals2] and match the
     materialized replay-time oracle rather than returning Routine 1's stale [k_vals]. *)
  let kt = mk "tlrtk" and yt = mk "tlrty" in
  let rt1 = mk ~dims:[| 1 |] "tlrtrt1" and rt2 = mk ~dims:[| 1 |] "tlrtrt2" in
  let tmp_t_tn = mk ~dims:[| 1 |] "tlrttmp" in
  let out_rt1 = mk ~dims:[| 1 |] "tlrtoutr1" and out_rt2 = mk ~dims:[| 1 |] "tlrtoutr2" in
  let tmp_t = LL.get_scope tmp_t_tn in
  let sib_t () =
    scope_of
      ~orig_indices:[| fixed 0 |]
      tmp_t
      (seq (LL.Set_local (tmp_t, c 5.)) (LL.Set_local (tmp_t, add (LL.Get_local tmp_t) (c 1.))))
  in
  let it = sym () and jt = sym () in
  let llc_t1 =
    List.reduce_exn ~f:seq
      (define_local tmp_t (c 10.)
      @ [
          loop ~upto:0 it
            (List.reduce_exn ~f:seq
               [
                 loop_n jt dim
                   (set yt [| iter jt |] (add (LL.Get_local tmp_t) (get kt [| iter jt |])));
                 set rt1 [| iter it |] (add (sib_t ()) (get yt [| iter it |]));
                 set rt2 [| iter it |] (add (get yt [| iter it |]) (sib_t ()));
               ]);
        ])
  in
  let ot1 =
    optimize_in
      ~requests:(stored kt @ inlined tmp_t_tn @ [ (rt1, Ir.Tnode.Observe); (rt2, Ir.Tnode.Observe) ])
      (LL.empty_optimize_ctx ()) ~name:"cpse_tlrt_r1" llc_t1
  in
  p
    (label ^ ": R1 keeps observable rt1 and rt2 virtual when sibling Local_scope supplies yt's tmp")
    (known_virtual ot1 rt1 && known_virtual ot1 rt2 && known_virtual ot1 yt);
  let ctx_t1 = run ~name:"cpse_tlrt_r1" ot1 ~seed:[ (kt, k_vals) ] in
  let llc_t2 =
    seq
      (set out_rt1 [| fixed 0 |] (get rt1 [| fixed 0 |]))
      (set out_rt2 [| fixed 0 |] (get rt2 [| fixed 0 |]))
  in
  let ot2 =
    optimize_in
      ~requests:(stored out_rt1 @ stored out_rt2)
      (linked_state ctx_t1 ot1) ~name:"cpse_tlrt_r2" llc_t2
  in
  p
    (label
   ^ ": R2 transitive close_replay with sibling Local_scope inlines observable rt1, rt2, and yt \
      cleanly")
    (known_virtual ot2 rt1 && known_virtual ot2 rt2 && known_virtual ot2 yt
    && count_get ot2 rt1 = 0
    && count_get ot2 rt2 = 0
    && count_get ot2 yt = 0);
  let kt_vals2 = Array.init dim ~f:(fun j -> 200. +. (9. *. Float.of_int j)) in
  let got_t =
    execute ~ctx:ctx_t1 ~name:"cpse_tlrt_r2" ot2
      ~seed:[ (kt, kt_vals2); (out_rt1, blank 1); (out_rt2, blank 1) ]
      ~read:[ out_rt1; out_rt2 ]
  in
  let got_t1, got_t2 = match got_t with [ a; b ] -> (a.(0), b.(0)) | _ -> assert false in
  let mat_sib_t2 =
    let km = mk "tlrtmk" and tm = mk ~dims:[| 1 |] "tlrtmt" in
    let ym = mk ~dims:[| 1 |] "tlrtmy" and om = mk ~dims:[| 1 |] "tlrtmo" in
    let llc_m =
      List.reduce_exn ~f:seq
        [
          set tm [| fixed 0 |] (c 5.);
          set tm [| fixed 0 |] (add (get tm [| fixed 0 |]) (c 1.));
          set ym [| fixed 0 |] (add (get tm [| fixed 0 |]) (get km [| fixed 0 |]));
          set om [| fixed 0 |] (add (get tm [| fixed 0 |]) (get ym [| fixed 0 |]));
        ]
    in
    (List.hd_exn
       (execute ~name:"cpse_tlrt_m"
          (optimize ~requests:(stored_nodes [ km; tm; ym; om ]) ~name:"cpse_tlrt_m" llc_m)
          ~seed:[ (km, kt_vals2); (om, blank 1) ]
          ~read:[ om ])).(0)
  in
  let sib_t2_expected = 6. +. (6. +. kt_vals2.(0)) in
  p
    (label
   ^ ": R2 observable rt1/rt2 recompute with updated kt and match replay-time oracle in both orders"
    )
    (Float.equal got_t1 mat_sib_t2 && Float.equal got_t2 mat_sib_t2
    && Float.equal got_t1 sib_t2_expected);

  (* Self-contained sibling [Local_scope] inside an inherited template: Routine 1 stores virtual
     [ys[0] := Local_scope tmp_s { tmp_s := 5; tmp_s := tmp_s + 1 } + Get_local tmp_s], and Routine
     2 reads [ys[0]] without any external declaration of [tmp_s]. *)
  let ys = mk ~dims:[| 1 |] "tlrsy" and tmp_s_tn = mk ~dims:[| 1 |] "tlrstmp" in
  let out_ys = mk ~dims:[| 1 |] "tlrsouty" in
  let tmp_s = LL.get_scope tmp_s_tn in
  let llc_s1 =
    set ys
      [| fixed 0 |]
      (add
         (scope_of
            ~orig_indices:[| fixed 0 |]
            tmp_s
            (seq
               (LL.Set_local (tmp_s, c 5.))
               (LL.Set_local (tmp_s, add (LL.Get_local tmp_s) (c 1.)))))
         (LL.Get_local tmp_s))
  in
  let _, os1_next =
    optimize_chain ~requests:(inlined tmp_s_tn) (LL.empty_optimize_ctx ()) ~name:"cpse_tlrs_r1"
      llc_s1
  in
  let llc_s2 = set out_ys [| fixed 0 |] (get ys [| fixed 0 |]) in
  let os2 = optimize_in ~requests:(stored out_ys) os1_next ~name:"cpse_tlrs_r2" llc_s2 in
  p
    (label ^ ": R2 reading self-contained sibling-scope template without tmp inlines cleanly")
    (known_virtual os2 ys && count_get os2 ys = 0);
  let got_s2 =
    (List.hd_exn (execute ~name:"cpse_tlrs_r2" os2 ~seed:[ (out_ys, blank 1) ] ~read:[ out_ys ])).(0)
  in
  let mat_s2 =
    let tm = mk ~dims:[| 1 |] "tlrsmt" and om = mk ~dims:[| 1 |] "tlrsmo" in
    let llc_sm =
      List.reduce_exn ~f:seq
        [
          set tm [| fixed 0 |] (c 5.);
          set tm [| fixed 0 |] (add (get tm [| fixed 0 |]) (c 1.));
          set om [| fixed 0 |] (add (get tm [| fixed 0 |]) (get tm [| fixed 0 |]));
        ]
    in
    (List.hd_exn
       (execute ~name:"cpse_tlrs_m"
          (optimize ~requests:(stored tm @ stored om) ~name:"cpse_tlrs_m" llc_sm)
          ~seed:[ (om, blank 1) ]
          ~read:[ om ])).(0)
  in
  p
    (label ^ ": R2 self-contained sibling-scope template matches materialized oracle")
    (Float.equal got_s2 mat_s2 && Float.equal got_s2 12.);

  (* Fixed-index component omission: Routine 1 stores [yf[0] := tmp_f + k[0]] and [yf[1] := 7.], and
     Routine 2 reads only [yf[1]] without declaring [tmp_f]. Because the [yf[0]] component is
     omitted at instantiation, [yf[1]] inlines cleanly and executes to 7. *)
  let kf = mk "tlrfk" and yf = mk "tlrfy" and tmp_f_tn = mk ~dims:[| 1 |] "tlrftmp" in
  let out_yf = mk ~dims:[| 1 |] "tlrfouty" in
  let tmp_f = LL.get_scope tmp_f_tn in
  let llc_f1 =
    List.reduce_exn ~f:seq
      (define_local tmp_f (c 11.)
      @ [
          set yf [| fixed 0 |] (add (LL.Get_local tmp_f) (get kf [| fixed 0 |]));
          set yf [| fixed 1 |] (c 7.);
        ])
  in
  let _, of1_next =
    optimize_chain
      ~requests:(stored kf @ inlined tmp_f_tn)
      (LL.empty_optimize_ctx ()) ~name:"cpse_tlrf_r1" llc_f1
  in
  let llc_f2 = set out_yf [| fixed 0 |] (get yf [| fixed 1 |]) in
  let of2 = optimize_in ~requests:(stored out_yf) of1_next ~name:"cpse_tlrf_r2" llc_f2 in
  p
    (label ^ ": R2 reading only fixed cell y[1] without tmp omits y[0] and inlines cleanly")
    (known_virtual of2 yf && count_get of2 yf = 0);
  let got_f2 =
    (List.hd_exn (execute ~name:"cpse_tlrf_r2" of2 ~seed:[ (out_yf, blank 1) ] ~read:[ out_yf ])).(0)
  in
  let mat_f2 =
    let yfm = mk "tlrfym" and out_yfm = mk ~dims:[| 1 |] "tlrfoutym" in
    let llc_fm =
      seq (set yfm [| fixed 1 |] (c 7.)) (set out_yfm [| fixed 0 |] (get yfm [| fixed 1 |]))
    in
    (List.hd_exn
       (execute ~name:"cpse_tlrf_m"
          (optimize ~requests:(stored yfm @ stored out_yfm) ~name:"cpse_tlrf_m" llc_fm)
          ~seed:[ (out_yfm, blank 1) ]
          ~read:[ out_yfm ])).(0)
  in
  p
    (label ^ ": R2 reading omitted-local cell y[1] matches materialized oracle (7.)")
    (Float.equal got_f2 mat_f2 && Float.equal got_f2 7.);

  (* Dead Where-arm elision: Routine 1 stores [yw[i] := where (i < 1) (Get_local tmp_w) 7.], and
     Routine 2 reads only [yw[1]] without declaring [tmp_w]. [close_replay] elides the dead arm
     before checking free locals, so [yw[1]] inlines cleanly and executes to 7. *)
  let yw = mk "tlrwy" and tmp_w_tn = mk ~dims:[| 1 |] "tlrwtmp" in
  let out_yw = mk ~dims:[| 1 |] "tlrwouty" in
  let tmp_w = LL.get_scope tmp_w_tn in
  let iw = sym () in
  let llc_w1 =
    List.reduce_exn ~f:seq
      (define_local tmp_w (c 13.)
      @ [
          loop_n iw dim
            (set yw [| iter iw |] (where_ (lt (embed iw) (ic 1)) (LL.Get_local tmp_w) (c 7.)));
        ])
  in
  let _, ow1_next =
    optimize_chain ~requests:(inlined tmp_w_tn) (LL.empty_optimize_ctx ()) ~name:"cpse_tlrw_r1"
      llc_w1
  in
  let llc_w2 = set out_yw [| fixed 0 |] (get yw [| fixed 1 |]) in
  let ow2 = optimize_in ~requests:(stored out_yw) ow1_next ~name:"cpse_tlrw_r2" llc_w2 in
  p
    (label ^ ": R2 reading dead-Where-arm cell yw[1] without tmp elides arm and inlines cleanly")
    (known_virtual ow2 yw && count_get ow2 yw = 0);
  let got_w2 =
    (List.hd_exn (execute ~name:"cpse_tlrw_r2" ow2 ~seed:[ (out_yw, blank 1) ] ~read:[ out_yw ])).(0)
  in
  let mat_w2 =
    let ywm = mk "tlrwym" and out_ywm = mk ~dims:[| 1 |] "tlrwoutym" in
    let iwm = sym () in
    let llc_wm =
      seq
        (loop_n iwm dim (set ywm [| iter iwm |] (where_ (lt (embed iwm) (ic 1)) (c 13.) (c 7.))))
        (set out_ywm [| fixed 0 |] (get ywm [| fixed 1 |]))
    in
    (List.hd_exn
       (execute ~name:"cpse_tlrw_m"
          (optimize ~requests:(stored ywm @ stored out_ywm) ~name:"cpse_tlrw_m" llc_wm)
          ~seed:[ (out_ywm, blank 1) ]
          ~read:[ out_ywm ])).(0)
  in
  p
    (label ^ ": R2 reading dead-Where-arm cell yw[1] matches materialized oracle (7.)")
    (Float.equal got_w2 mat_w2 && Float.equal got_w2 7.);

  (* Unobservable y read inside Routine 1 stays virtual for same-routine inlining (matching
     [flip_twins]), while a second routine in the same lineage that still attempts to read [y] is
     refused cleanly with [19:declare-local] rather than emitting an unbound [Get_local]. *)
  let xr = mk ~dims:[| 1 |] "tlrrx" and kr = mk "tlrrk" in
  let wr = mk ~dims:[| 1 |] "tlrrw" and yr = mk "tlrry" in
  let tmp_r_tn = mk ~dims:[| 1 |] "tlrrtmp" in
  let out_wr = mk ~dims:[| 1 |] "tlrroutw" in
  let out_yr1 = mk "tlrrouty1" and out_yr2 = mk "tlrrouty2" in
  let tmp_r = LL.get_scope tmp_r_tn in
  let ir = sym () and jr = sym () and s1 = sym () and s2 = sym () in
  let llc_r1 =
    List.reduce_exn ~f:seq
      (define_local tmp_r (add (get xr [| fixed 0 |]) (c 5.))
      @ [
          loop ~upto:0 ir
            (seq
               (set wr [| iter ir |] (add (get xr [| iter ir |]) (c 1.)))
               (loop_n jr dim
                  (set yr [| iter jr |] (add (LL.Get_local tmp_r) (get kr [| iter jr |])))));
          loop_n s1 dim (set out_yr1 [| iter s1 |] (get yr [| iter s1 |]));
          set out_wr [| fixed 0 |] (get wr [| fixed 0 |]);
        ])
  in
  let llc_r2 = loop_n s2 dim (set out_yr2 [| iter s2 |] (get yr [| iter s2 |])) in
  let or1, or1_next =
    optimize_chain
      ~requests:(stored_nodes [ xr; kr; out_wr; out_yr1 ] @ inlined tmp_r_tn)
      (LL.empty_optimize_ctx ()) ~name:"cpse_tlrr_r1" llc_r1
  in
  p (label ^ ": read-in-R1 unobservable y stays virtual in R1") (known_virtual or1 yr);
  let r2_rejected =
    match optimize_in ~requests:(stored out_yr2) or1_next ~name:"cpse_tlrr_r2" llc_r2 with
    | _ -> false
    | exception Utils.User_error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name yr))
  in
  p (label ^ ": R2 reading read-in-R1 unobservable y is refused with 19:declare-local") r2_rejected;

  (* Discarded sibling setter referencing a local (confirm #2 finding #8): (a) shared loop with
     top-level [Declare_local tmp] used ONLY by a materialized sibling [out_sib] keeps observable
     [v] (both undecided and declared-virtual) virtual across R1/R2; (b) shared inner loop under a
     width-1 loop with block-scoped [Declare_local tmp] used ONLY by [out_sib] keeps
     declared-virtual [v] virtual instead of falsely raising [19:declare-local]. *)
  let check_discarded_sibling_top ~tag ~declare_v_virtual =
    let build ~sfx ~materialize_v =
      let x = mk ~dims:[| 1 |] (tag ^ "x" ^ sfx) and k = mk (tag ^ "k" ^ sfx) in
      let v = mk (tag ^ "v" ^ sfx) and out_sib = mk (tag ^ "outsib" ^ sfx) in
      let out_v = mk (tag ^ "outv" ^ sfx) and tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp" ^ sfx) in
      let requests =
        stored_nodes [ x; k; out_sib ]
        @ inlined tmp_tn
        @
        if materialize_v then stored v
        else [ (v, Tn.Observe) ] @ if declare_v_virtual then inlined v else []
      in
      let tmp = LL.get_scope tmp_tn in
      let i = sym () and s = sym () in
      let llc1 =
        List.reduce_exn ~f:seq
          (define_local tmp (add (get x [| fixed 0 |]) (c 5.))
          @ [
              loop_n i dim
                (seq
                   (set v [| iter i |] (add (get k [| iter i |]) (c 2.)))
                   (set out_sib [| iter i |] (add (LL.Get_local tmp) (get k [| iter i |]))));
            ])
      in
      let llc2 = loop_n s dim (set out_v [| iter s |] (get v [| iter s |])) in
      (requests, llc1, llc2, x, k, v, out_sib, out_v)
    in
    let requests, llc1, llc2, x, k, v, out_sib, out_v = build ~sfx:"" ~materialize_v:false in
    let o1 = optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:("cpse_" ^ tag ^ "_r1") llc1 in
    p
      (label ^ " (" ^ tag ^ "): R1 keeps observable v virtual despite sibling local read")
      (known_virtual o1 v);
    let ctx1 =
      run
        ~name:("cpse_" ^ tag ^ "_r1")
        o1
        ~seed:[ (x, [| 5. |]); (k, k_vals); (out_sib, blank dim) ]
    in
    let o2 =
      optimize_in ~requests:(stored out_v) (linked_state ctx1 o1) ~name:("cpse_" ^ tag ^ "_r2") llc2
    in
    p
      (label ^ " (" ^ tag ^ "): R2 inlines observable v cleanly without tmp")
      (known_virtual o2 v && count_get o2 v = 0);
    let got =
      execute ~ctx:ctx1
        ~name:("cpse_" ^ tag ^ "_r2")
        o2
        ~seed:[ (out_v, blank dim) ]
        ~read:[ out_sib; out_v ]
    in
    let requests, llc1m, llc2m, xm, km, _, out_sibm, out_vm = build ~sfx:"m" ~materialize_v:true in
    let o1m =
      optimize_in ~requests (LL.empty_optimize_ctx ()) ~name:("cpse_" ^ tag ^ "m_r1") llc1m
    in
    let ctx1m =
      run
        ~name:("cpse_" ^ tag ^ "m_r1")
        o1m
        ~seed:[ (xm, [| 5. |]); (km, k_vals); (out_sibm, blank dim) ]
    in
    let o2m =
      optimize_in ~requests:(stored out_vm) (linked_state ctx1m o1m)
        ~name:("cpse_" ^ tag ^ "m_r2")
        llc2m
    in
    let got_m =
      execute ~ctx:ctx1m
        ~name:("cpse_" ^ tag ^ "m_r2")
        o2m
        ~seed:[ (out_vm, blank dim) ]
        ~read:[ out_sibm; out_vm ]
    in
    p_all2
      (label ^ " (" ^ tag ^ "): agrees with materialized two-routine oracle")
      (Array.concat got) (Array.concat got_m) ~f:Float.equal
  in
  check_discarded_sibling_top ~tag:"dsibu" ~declare_v_virtual:false;
  check_discarded_sibling_top ~tag:"dsibv" ~declare_v_virtual:true;

  let build_discarded_sibling_blk ~tag ~materialize_v =
    let x = mk ~dims:[| 1 |] (tag ^ "x") and k = mk (tag ^ "k") in
    let v = mk (tag ^ "v") and out_sib = mk (tag ^ "outsib") and out_v = mk (tag ^ "outv") in
    let tmp_tn = mk ~dims:[| 1 |] (tag ^ "tmp") in
    let requests =
      stored_nodes [ x; k; out_sib; out_v ]
      @ inlined tmp_tn
      @ if materialize_v then stored v else inlined v
    in
    let tmp = LL.get_scope tmp_tn in
    let o_idx = sym () and i = sym () and s = sym () in
    let llc =
      seq
        (loop ~upto:0 o_idx
           (List.reduce_exn ~f:seq
              (define_local tmp (add (get x [| fixed 0 |]) (c 5.))
              @ [
                  loop_n i dim
                    (seq
                       (set v [| iter i |] (add (get k [| iter i |]) (c 3.)))
                       (set out_sib [| iter i |] (add (LL.Get_local tmp) (get k [| iter i |]))));
                ])))
        (loop_n s dim (set out_v [| iter s |] (get v [| iter s |])))
    in
    ( requests,
      llc,
      v,
      [ (x, [| 5. |]); (k, k_vals); (out_sib, blank dim); (out_v, blank dim) ],
      [ out_sib; out_v ] )
  in
  let requests, bllc, bv, bseed, bread =
    build_discarded_sibling_blk ~tag:"dsibb" ~materialize_v:false
  in
  let ob = optimize ~requests ~name:"cpse_dsibb" bllc in
  p
    (label ^ ": block-scoped enclosing local in discarded sibling keeps declared-virtual v virtual")
    (known_virtual ob bv && count_get ob bv = 0);
  let got_b = execute ~name:"cpse_dsibb" ob ~seed:bseed ~read:bread in
  let requests, bllcm, _, bseedm, breadm =
    build_discarded_sibling_blk ~tag:"dsibbm" ~materialize_v:true
  in
  let got_bm =
    execute ~name:"cpse_dsibbm"
      (optimize ~requests ~name:"cpse_dsibbm" bllcm)
      ~seed:bseedm ~read:breadm
  in
  p_all2
    (label ^ ": block-scoped discarded sibling agrees with materialized oracle")
    (Array.concat got_b) (Array.concat got_bm) ~f:Float.equal

(* gh-ocannl-2551 (review checkpoint #3): two consecutive inner loops reusing the same symbol [j],
   the first writing a materialized [m[j]] and the second writing [y[j]]. [optimize_proc] runs
   [validate_loop_binders], which forbids reused loop symbols at entry, so this exercises the raw
   [analyze_proc] / [specialize_proc] entry points directly (as post-schedule IR can hold sibling
   loops sharing a symbol) and executes the specialized result via [prelowered]. Filtering
   [loop_candidates] by actual writers in each loop body keeps Phase 2 from claiming [y] at the
   first loop (which would raise [12:no-setter]). *)
let case_reused_inner_symbol () =
  let k_vals = Array.init dim ~f:(fun j -> 15. +. (4. *. Float.of_int j)) in
  let specialize_raw ~requests llc =
    LL.specialize_proc (admit ~requests (LL.empty_optimize_ctx ())) (LL.analyze_proc [] llc)
  in
  let run_variant ~label ~tag ~declare_y_virtual =
    let build ~sfx ~materialize_y =
      let x = mk ~dims:[| 1 |] (tag ^ "x" ^ sfx) and k = mk (tag ^ "k" ^ sfx) in
      let w = mk ~dims:[| 1 |] (tag ^ "w" ^ sfx) and m = mk (tag ^ "m" ^ sfx) in
      let y = mk (tag ^ "y" ^ sfx) in
      let out_w = mk ~dims:[| 1 |] (tag ^ "outw" ^ sfx) and out_y = mk (tag ^ "outy" ^ sfx) in
      let requests =
        stored_nodes [ x; k; m; out_w; out_y ]
        @ if materialize_y then stored y else if declare_y_virtual then inlined y else []
      in
      let i = sym () and j = sym () and s2 = sym () in
      let llc =
        List.reduce_exn ~f:seq
          [
            loop ~upto:0 i
              (List.reduce_exn ~f:seq
                 [
                   set w [| iter i |] (add (get x [| iter i |]) (c 1.));
                   loop_n j dim (set m [| iter j |] (add (get k [| iter j |]) (c 2.)));
                   loop_n j dim (set y [| iter j |] (add (get k [| iter j |]) (c 3.)));
                 ]);
            loop_n s2 dim (set out_y [| iter s2 |] (get y [| iter s2 |]));
            set out_w [| fixed 0 |] (get w [| fixed 0 |]);
          ]
      in
      let seed =
        [ (x, [| 5. |]); (k, k_vals); (m, blank dim); (out_y, blank dim); (out_w, blank 1) ]
      in
      (requests, llc, w, y, seed, [ m; out_y; out_w ])
    in
    let requests, llc, w, y, seed, read = build ~sfx:"" ~materialize_y:false in
    let o = specialize_raw ~requests llc in
    p
      (label ^ ": compiles and keeps w and y virtual")
      (known_virtual o w && known_virtual o y && count_get o y = 0);
    let got = execute ~name:("cpse_" ^ tag) o ~seed ~read in
    let requests, llc_m, _, _, seed_m, read_m = build ~sfx:"m" ~materialize_y:true in
    let got_m =
      execute ~name:("cpse_" ^ tag ^ "m") (specialize_raw ~requests llc_m) ~seed:seed_m ~read:read_m
    in
    p_all2 (label ^ ": m executes to k + 2") (List.hd_exn got)
      (Array.map k_vals ~f:(fun v -> v +. 2.))
      ~f:Float.equal;
    p_all2 (label ^ ": y executes to k + 3") (List.nth_exn got 1)
      (Array.map k_vals ~f:(fun v -> v +. 3.))
      ~f:Float.equal;
    p_all2
      (label ^ ": agrees with materialized oracle")
      (Array.concat got) (Array.concat got_m) ~f:Float.equal
  in
  run_variant ~label:"reused inner symbol j (declared-virtual y)" ~tag:"risv"
    ~declare_y_virtual:true;
  run_variant ~label:"reused inner symbol j (undecided y)" ~tag:"risu" ~declare_y_virtual:false

(* gh-ocannl-2958: [Low_level.decided_at_every_precision] tests a float slot only at the precisions
   backends can evaluate it at: [[ prec; Ops.single ]] for narrow floats ([half], [bfloat16], [fp8])
   and [double] (Metal renders [double]-annotated scalar [Where] conditions as [float]), and [[ prec
   ]] for [single]. - [single] comparisons outside [half]'s exact-int range ([Relu_gate(65537.,
   ...)], shut [Relu_gate(-65537., ...)], [Where(65536. < 65537., ...)]) now decide statically,
   inline the inherited template or elide the dead operand, and match the materialized oracle;
   [Where(16777216. < 16777217 + i, ...)] stays undecided above [single]'s 2^24 exact-int limit and
   its materialized twin takes the else arm at [i = 0]. - [double] [Relu_gate(65537., ...)] decides
   statically above [half]'s 2048 limit (gated by [supports_f64] because Metal has no double
   storage), while a [double]-annotated scalar [Where] condition [16777216. < 16777217 + i] on a
   [single] node stays undecided so Metal's float scalar guard cannot silently elide a live else
   arm. - [half] ([Relu_gate(500., ...)]) and [bfloat16] ([Relu_gate(16., ...)]) decide above
   narrower formats while remaining undecided where [prec] and widened [single] disagree ([half]
   [Where(2048. < 2049 + i, ...)] and [half] [Relu_gate(1e-8, ...)] in both open and shut
   shapes). *)
let case_float_precision_decisions () =
  let label = "float slot precision decisions" in
  let base_ctx = Context.auto () in
  let backend_name = String.lowercase (Context.backend_name base_ctx) in
  let supports_f64 = (Context.codegen_capabilities base_ctx).supports_f64 in
  let f64_leg = Verdict.leg ~when_:supports_f64 ~on:backend_name () in
  let metal_leg = Verdict.leg ~when_:(String.equal backend_name "metal") ~on:backend_name () in
  let native_half_mul3_leg =
    Verdict.leg
      ~when_:
        (String.equal backend_name "hip" || String.equal backend_name "cuda"
       || String.equal backend_name "metal")
      ~on:backend_name ()
  in
  let k_vals = [| 2.; 4.; 6.; 8. |] in
  let x_vals_p = [| 30.; 32.; 34.; 36. |] in
  let is_local_refusal tn = function
    | Ok _ -> false
    | Error msg ->
        String.is_substring msg ~substring:"19:declare-local"
        && String.is_substring msg
             ~substring:(Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
  in
  let try_opt ~requests ctx ~name llc =
    try Ok (optimize_in ~requests ctx ~name llc) with Utils.User_error msg -> Error msg
  in
  let setup_prec ~prec ~first_id ~prefix =
    let mk_p = node_factory ~prec ~first_id ~dims:[| dim |] () in
    let kp = mk_p (prefix ^ "k") and xp = mk_p (prefix ^ "x") and yp = mk_p (prefix ^ "y") in
    let tmp_tn = mk_p ~dims:[| 1 |] (prefix ^ "tmp") in
    let tmp = LL.get_scope tmp_tn in
    let i = sym () in
    let llc_r1 =
      List.reduce_exn ~f:seq
        (define_local tmp (c 3.)
        @ [ loop_n i dim (set yp [| iter i |] (add_own (LL.Get_local tmp) (get kp [| iter i |]))) ]
        )
    in
    let _, r1_next =
      optimize_chain
        ~requests:(stored kp @ stored xp @ inlined tmp_tn)
        (LL.empty_optimize_ctx ())
        ~name:("cpse_" ^ prefix ^ "_r1")
        llc_r1
    in
    let sib_scope () =
      scope_of
        ~orig_indices:[| fixed 0 |]
        tmp
        (seq (LL.Set_local (tmp, c 5.)) (LL.Set_local (tmp, add_own (LL.Get_local tmp) (c 1.))))
    in
    let mat_open ~tag gate_const =
      let km = mk_p (tag ^ "mk") and tm = mk_p ~dims:[| 1 |] (tag ^ "mt") in
      let ym = mk_p (tag ^ "my") and om = mk_p (tag ^ "mo") in
      let j1 = sym () and j2 = sym () in
      let llc_m =
        List.reduce_exn ~f:seq
          [
            set tm [| fixed 0 |] (c 5.);
            set tm [| fixed 0 |] (add_own (get tm [| fixed 0 |]) (c 1.));
            loop_n j1 dim
              (set ym [| iter j1 |] (add_own (get tm [| fixed 0 |]) (get km [| iter j1 |])));
            loop_n j2 dim
              (set om
                 [| iter j2 |]
                 (add_own
                    (binop_own Ir.Ops.Relu_gate (c gate_const) (get tm [| fixed 0 |]))
                    (get ym [| iter j2 |])));
          ]
      in
      List.hd_exn
        (execute
           ~name:("cpse_" ^ tag ^ "_mat")
           (optimize
              ~requests:(stored_nodes [ km; tm; ym; om ])
              ~name:("cpse_" ^ tag ^ "_mat")
              llc_m)
           ~seed:[ (km, k_vals); (om, blank dim) ]
           ~read:[ om ])
    in
    let expected_open = Array.map k_vals ~f:(fun v -> 6. +. (6. +. v)) in
    (mk_p, kp, xp, yp, r1_next, sib_scope, mat_open, expected_open)
  in
  let check_open_relu ~prec ~first_id ~prefix ~desc gate_const =
    let claim lbl f =
      if Ir.Ops.equal_prec prec Ir.Ops.double then Verdict.in_leg ~leg:f64_leg lbl f else f lbl
    in
    let result =
      lazy
        (let mk_p, kp, _, yp, r1_next, sib_scope, mat_open, expected =
           setup_prec ~prec ~first_id ~prefix
         in
         let out_tn = mk_p (prefix ^ "out") in
         let i = sym () in
         let llc =
           loop_n i dim
             (set out_tn
                [| iter i |]
                (add_own
                   (binop_own Ir.Ops.Relu_gate (c gate_const) (sib_scope ()))
                   (get yp [| iter i |])))
         in
         let o = optimize_in ~requests:(stored out_tn) r1_next ~name:("cpse_" ^ prefix) llc in
         let got =
           List.hd_exn
             (execute ~name:("cpse_" ^ prefix) o
                ~seed:[ (kp, k_vals); (out_tn, blank dim) ]
                ~read:[ out_tn ])
         in
         let mat = mat_open ~tag:prefix gate_const in
         (o, yp, got, mat, expected))
    in
    claim
      (label ^ ": " ^ desc ^ " stays virtual and inlines cleanly")
      (fun cl ->
        let o, yp, _, _, _ = Lazy.force result in
        p cl (known_virtual o yp && count_get o yp = 0));
    claim
      (label ^ ": " ^ desc ^ " matches materialized oracle")
      (fun cl ->
        let _, _, got, mat, _ = Lazy.force result in
        p_all2 cl got mat ~f:Float.equal);
    claim
      (label ^ ": " ^ desc ^ " executes to 6 + (6 + k)")
      (fun cl ->
        let _, _, got, _, expected = Lazy.force result in
        p_all2 cl got expected ~f:Float.equal)
  in

  (* [single]: open [Relu_gate(65537., ...)], shut [Relu_gate(-65537., ...)], decided [Where(65536.
     < 65537., ...)], and undecided [Where(16777216. < 16777217., ...)]. *)
  check_open_relu ~prec:Ir.Ops.single ~first_id:16200 ~prefix:"fpds_o"
    ~desc:"single Relu_gate(65537., ...)" 65537.;
  let mk_s, ks, xs, ys, os_next, _, _, _ =
    setup_prec ~prec:Ir.Ops.single ~first_id:16230 ~prefix:"fpds_e"
  in
  let out_shut = mk_s "fpds_shut_out" in
  let i_shut = sym () in
  let llc_shut =
    loop_n i_shut dim
      (set out_shut
         [| iter i_shut |]
         (add_own
            (get xs [| iter i_shut |])
            (binop_own Ir.Ops.Relu_gate (c (-65537.)) (get ys [| iter i_shut |]))))
  in
  let o_shut = optimize_in ~requests:(stored out_shut) os_next ~name:"cpse_fpds_shut" llc_shut in
  p
    (label ^ ": single shut Relu_gate(-65537., ...) elides dead operand cleanly")
    (known_virtual o_shut ys && count_get o_shut ys = 0);
  let got_shut =
    List.hd_exn
      (execute ~name:"cpse_fpds_shut" o_shut
         ~seed:[ (xs, x_vals_p); (out_shut, blank dim) ]
         ~read:[ out_shut ])
  in
  let mat_shut =
    let xm = mk_s "fpds_shutm_x" and ym = mk_s "fpds_shutm_y" and om = mk_s "fpds_shutm_o" in
    let jm = sym () in
    let llc_m =
      loop_n jm dim
        (set om
           [| iter jm |]
           (add_own
              (get xm [| iter jm |])
              (binop_own Ir.Ops.Relu_gate (c (-65537.)) (get ym [| iter jm |]))))
    in
    List.hd_exn
      (execute ~name:"cpse_fpds_shutm"
         (optimize ~requests:(stored_nodes [ xm; ym; om ]) ~name:"cpse_fpds_shutm" llc_m)
         ~seed:[ (xm, x_vals_p); (ym, k_vals); (om, blank dim) ]
         ~read:[ om ])
  in
  p_all2
    (label ^ ": single shut Relu_gate(-65537., ...) agrees with materialized oracle")
    got_shut mat_shut ~f:Float.equal;
  p_all2
    (label ^ ": single shut Relu_gate(-65537., ...) executes to x")
    got_shut x_vals_p ~f:Float.equal;

  let out_wh = mk_s "fpds_wh_out" in
  let i_wh = sym () in
  let llc_wh =
    loop_n i_wh dim
      (set out_wh
         [| iter i_wh |]
         (LL.Ternop
            ( Ir.Ops.Where,
              ( LL.Binop (Ir.Ops.Cmplt, (c 65536., Ir.Ops.single), (c 65537., Ir.Ops.single)),
                Ir.Ops.single ),
              (get xs [| iter i_wh |], Ir.Ops.single),
              (get ys [| iter i_wh |], Ir.Ops.single) )))
  in
  let o_wh = optimize_in ~requests:(stored out_wh) os_next ~name:"cpse_fpds_wh" llc_wh in
  p
    (label ^ ": single Where(65536. < 65537., ...) elides dead arm cleanly")
    (known_virtual o_wh ys && count_get o_wh ys = 0);
  let got_wh =
    List.hd_exn
      (execute ~name:"cpse_fpds_wh" o_wh
         ~seed:[ (xs, x_vals_p); (out_wh, blank dim) ]
         ~read:[ out_wh ])
  in
  let mat_wh =
    let xm = mk_s "fpds_whm_x" and ym = mk_s "fpds_whm_y" and om = mk_s "fpds_whm_o" in
    let jm = sym () in
    let llc_m =
      loop_n jm dim
        (set om
           [| iter jm |]
           (LL.Ternop
              ( Ir.Ops.Where,
                ( LL.Binop (Ir.Ops.Cmplt, (c 65536., Ir.Ops.single), (c 65537., Ir.Ops.single)),
                  Ir.Ops.single ),
                (get xm [| iter jm |], Ir.Ops.single),
                (get ym [| iter jm |], Ir.Ops.single) )))
    in
    List.hd_exn
      (execute ~name:"cpse_fpds_whm"
         (optimize ~requests:(stored_nodes [ xm; ym; om ]) ~name:"cpse_fpds_whm" llc_m)
         ~seed:[ (xm, x_vals_p); (ym, k_vals); (om, blank dim) ]
         ~read:[ om ])
  in
  p_all2
    (label ^ ": single Where(65536. < 65537., ...) agrees with materialized oracle")
    got_wh mat_wh ~f:Float.equal;
  p_all2
    (label ^ ": single Where(65536. < 65537., ...) executes to x")
    got_wh x_vals_p ~f:Float.equal;

  (* Above [single]'s 2^24 exact-int limit, [(float)(16777217 + i)] rounds [16777217] to [16777216.]
     at [i = 0], so [Where(16777216. < (float)(16777217 + i), x, y)] must stay undecided (refusing
     unbound [y]) and its materialized twin takes the else arm at [i = 0] and the then arm for [i =
     1..3]. Using [Embed_index] keeps [simplify_llc] from constant-folding the comparison in
     double. *)
  let out_s_ov = mk_s "fpds_ov_out" in
  let i_ov = sym () in
  let ov_cond sym_i =
    ( LL.Binop
        ( Ir.Ops.Cmplt,
          (c 16777216., Ir.Ops.single),
          (LL.Embed_index (aff [ (1, sym_i) ] 16777217), Ir.Ops.single) ),
      Ir.Ops.single )
  in
  let llc_s_ov =
    loop_n i_ov dim
      (set out_s_ov
         [| iter i_ov |]
         (LL.Ternop
            ( Ir.Ops.Where,
              ov_cond i_ov,
              (get xs [| iter i_ov |], Ir.Ops.single),
              (get ys [| iter i_ov |], Ir.Ops.single) )))
  in
  p
    (label ^ ": single Where(16777216. < 16777217 + i, ...) stays undecided and refuses")
    (is_local_refusal ys
       (try_opt ~requests:(stored out_s_ov) os_next ~name:"cpse_fpds_ov" llc_s_ov));
  let mat_s_ov =
    let xm = mk_s "fpds_ovm_x" and ym = mk_s "fpds_ovm_y" and om = mk_s "fpds_ovm_o" in
    let jm = sym () in
    let llc_m =
      loop_n jm dim
        (set om
           [| iter jm |]
           (LL.Ternop
              ( Ir.Ops.Where,
                ov_cond jm,
                (get xm [| iter jm |], Ir.Ops.single),
                (get ym [| iter jm |], Ir.Ops.single) )))
    in
    List.hd_exn
      (execute ~name:"cpse_fpds_ovm"
         (optimize ~requests:(stored_nodes [ xm; ym; om ]) ~name:"cpse_fpds_ovm" llc_m)
         ~seed:[ (xm, x_vals_p); (ym, k_vals); (om, blank dim) ]
         ~read:[ om ])
  in
  let expected_s_ov = [| k_vals.(0); x_vals_p.(1); x_vals_p.(2); x_vals_p.(3) |] in
  p_all2
    (label ^ ": single Where(16777216. < 16777217 + i, ...) materialized twin takes else at i=0")
    mat_s_ov expected_s_ov ~f:Float.equal;
  ignore ks;

  (* [double]: [Relu_gate(65537., ...)] decides above [half]'s 2048 limit (gated by [supports_f64]
     because Metal refuses double storage), while a [double]-annotated scalar [Where] condition
     [16777216. < 16777217 + i] on a [single] node stays undecided because Metal renders double
     scalar guards as [float] ([metal_backend.ml]). *)
  check_open_relu ~prec:Ir.Ops.double ~first_id:16280 ~prefix:"fpdd_o"
    ~desc:"double Relu_gate(65537., ...)" 65537.;

  let out_d_wh = mk_s "fpdd_wh_out" in
  let id_wh = sym () in
  let llc_d_wh =
    loop_n id_wh dim
      (set out_d_wh
         [| iter id_wh |]
         (LL.Ternop
            ( Ir.Ops.Where,
              ( LL.Binop
                  ( Ir.Ops.Cmplt,
                    (c 16777216., Ir.Ops.double),
                    (LL.Embed_index (aff [ (1, id_wh) ] 16777217), Ir.Ops.double) ),
                Ir.Ops.double ),
              (get xs [| iter id_wh |], Ir.Ops.single),
              (get ys [| iter id_wh |], Ir.Ops.single) )))
  in
  p
    (label
   ^ ": double Where(16777216. < 16777217 + i, ...) on single node stays undecided and refuses")
    (is_local_refusal ys
       (try_opt ~requests:(stored out_d_wh) os_next ~name:"cpse_fpdd_wh" llc_d_wh));

  (* Narrow floats: [half] decides at 500. (above [bfloat16]'s 256. limit) and [bfloat16] decides at
     16. (above [fp8]'s 8. limit). *)
  check_open_relu ~prec:Ir.Ops.half ~first_id:16320 ~prefix:"fpdh_o"
    ~desc:"half Relu_gate(500., ...)" 500.;
  check_open_relu ~prec:Ir.Ops.bfloat16 ~first_id:16360 ~prefix:"fpdbf_o"
    ~desc:"bfloat16 Relu_gate(16., ...)" 16.;

  (* Narrow-vs-single disagreement controls on [half]: 1. [Where(2048. < 2049 + i, x, y)] at [half]
     is false at [i = 0] in native [half] (2049 rounds-to-even to 2048) and true when widened to
     [single]; it must stay undecided (refusing unbound [y]). 2. [Relu_gate(1e-8, ...)] at [half] is
     shut in native [half] ((half)1e-8 == 0) and open when widened to [single]; both open-gate and
     shut-gate shapes must stay undecided. *)
  let mk_h, _, xh, yh, oh_next, sib_h, _, _ =
    setup_prec ~prec:Ir.Ops.half ~first_id:16400 ~prefix:"fpdh_u"
  in
  let out_h_cmp = mk_h "fpdh_cmp_out" in
  let ih1 = sym () in
  let llc_h_cmp =
    loop_n ih1 dim
      (set out_h_cmp
         [| iter ih1 |]
         (LL.Ternop
            ( Ir.Ops.Where,
              ( LL.Binop
                  ( Ir.Ops.Cmplt,
                    (c 2048., Ir.Ops.half),
                    (LL.Embed_index (aff [ (1, ih1) ] 2049), Ir.Ops.half) ),
                Ir.Ops.half ),
              (get xh [| iter ih1 |], Ir.Ops.half),
              (get yh [| iter ih1 |], Ir.Ops.half) )))
  in
  p
    (label ^ ": half Where(2048. < 2049 + i, ...) stays undecided and refuses")
    (is_local_refusal yh
       (try_opt ~requests:(stored out_h_cmp) oh_next ~name:"cpse_fpdh_cmp" llc_h_cmp));

  let out_h_open = mk_h "fpdh_1e8o_out" in
  let ih2 = sym () in
  let llc_h_open =
    loop_n ih2 dim
      (set out_h_open
         [| iter ih2 |]
         (add_own (binop_own Ir.Ops.Relu_gate (c 1e-8) (sib_h ())) (get yh [| iter ih2 |])))
  in
  p
    (label ^ ": half open Relu_gate(1e-8, ...) stays undecided and refuses")
    (is_local_refusal yh
       (try_opt ~requests:(stored out_h_open) oh_next ~name:"cpse_fpdh_1e8o" llc_h_open));

  let out_h_shut = mk_h "fpdh_1e8s_out" in
  let ih3 = sym () in
  let llc_h_shut =
    loop_n ih3 dim
      (set out_h_shut
         [| iter ih3 |]
         (add_own
            (get xh [| iter ih3 |])
            (binop_own Ir.Ops.Relu_gate (c 1e-8) (get yh [| iter ih3 |]))))
  in
  p
    (label ^ ": half shut Relu_gate(1e-8, ...) stays undecided and refuses")
    (is_local_refusal yh
       (try_opt ~requests:(stored out_h_shut) oh_next ~name:"cpse_fpdh_1e8s" llc_h_shut));

  (* Nested heterogeneous [Where] with a [double] guard inside a [single] [Relu_gate]
     (gh-ocannl-2958 review checkpoint #1): d = Embed_index(16777217 + i) - 16777216. (double) g =
     Where(d, Cmplt(65536., 65537.), 0.) (single) out[i] = Relu_gate(1. - g, payload) [interval_of]
     must evaluate [d] across [eval_prec_candidates Ops.double] (including [single] for Metal's
     float scalar guard fallback) rather than [double] alone: on Metal, [d = 0] at [i = 0], so [1 -
     g = 1] and the gate opens to [payload]. Both the refusal control (unbound [ys]) and the
     executed differential against the as-written expression must retain [payload]. *)
  let nested_where_gate sym_i payload =
    let d =
      LL.Binop
        ( Ir.Ops.Sub,
          (LL.Embed_index (aff [ (1, sym_i) ] 16777217), Ir.Ops.double),
          (c 16777216., Ir.Ops.double) )
    in
    let g =
      LL.Ternop
        ( Ir.Ops.Where,
          (d, Ir.Ops.double),
          ( LL.Binop (Ir.Ops.Cmplt, (c 65536., Ir.Ops.single), (c 65537., Ir.Ops.single)),
            Ir.Ops.single ),
          (c 0., Ir.Ops.single) )
    in
    let cond = LL.Binop (Ir.Ops.Sub, (c 1., Ir.Ops.single), (g, Ir.Ops.single)) in
    LL.Binop (Ir.Ops.Relu_gate, (cond, Ir.Ops.single), (payload, Ir.Ops.single))
  in
  let out_nw_ref = mk_s "fpdnw_ref_out" in
  let inw1 = sym () in
  let llc_nw_ref =
    loop_n inw1 dim
      (set out_nw_ref [| iter inw1 |] (nested_where_gate inw1 (get ys [| iter inw1 |])))
  in
  p
    (label ^ ": nested double-guarded Where in single Relu_gate stays undecided and refuses")
    (is_local_refusal ys
       (try_opt ~requests:(stored out_nw_ref) os_next ~name:"cpse_fpdnw_ref" llc_nw_ref));

  let mk_nw = node_factory ~prec:Ir.Ops.single ~first_id:16450 ~dims:[| dim |] () in
  let nw_x = mk_nw "fpdnw_x"
  and nw_out_opt = mk_nw "fpdnw_opt"
  and nw_out_raw = mk_nw "fpdnw_raw" in
  let build_nw out =
    let s = sym () in
    loop_n s dim (set out [| iter s |] (nested_where_gate s (get nw_x [| iter s |])))
  in
  let raw_carrier_1 ~out src =
    let s = sym () in
    loop_n s dim (set out [| iter s |] (get src [| iter s |]))
  in
  let o_nw_opt =
    optimize
      ~requests:(stored nw_x @ stored nw_out_opt)
      ~name:"cpse_fpdnw_opt" (build_nw nw_out_opt)
  in
  let o_nw_raw =
    optimize_scoped
      ~requests:(stored nw_x @ stored nw_out_raw)
      ~name:"cpse_fpdnw_raw"
      ~raw:(raw_carrier_1 ~out:nw_out_raw nw_x)
      (build_nw nw_out_raw)
  in
  p
    (label ^ ": nested double-guarded Where in single Relu_gate retains x read")
    (count_get o_nw_opt nw_x = 1);
  let got_nw_opt =
    List.hd_exn
      (execute ~name:"cpse_fpdnw_opt" o_nw_opt
         ~seed:[ (nw_x, x_vals_p); (nw_out_opt, blank dim) ]
         ~read:[ nw_out_opt ])
  in
  let got_nw_raw =
    List.hd_exn
      (execute ~name:"cpse_fpdnw_raw" o_nw_raw
         ~seed:[ (nw_x, x_vals_p); (nw_out_raw, blank dim) ]
         ~read:[ nw_out_raw ])
  in
  p_all2
    (label ^ ": nested double-guarded Where in single Relu_gate matches as-written")
    got_nw_opt got_nw_raw ~f:Float.equal;
  Verdict.in_leg ~leg:metal_leg (label ^ ": nested double-guarded Where on Metal opens gate at i=0")
    (fun claim -> p_all2 claim got_nw_opt [| x_vals_p.(0); 0.; 0.; 0. |] ~f:Float.equal);

  (* Native-half [Mul3] intermediate overflow (gh-ocannl-2958 review checkpoint #2): p = Mul3(500.,
     500., 0.) (half) out[i] = Relu_gate(1. - Cmpeq(p, 0.), payload) [Mul3] renders left-associated
     ([500 * 500 * 0]); in native [half], [500h * 500h] overflows to [+inf] and [+inf * 0h = NaN],
     so [p == 0] is false and the gate opens to [payload]. Passing the intermediate product through
     [at] in [interval_of] keeps the gate undecided so [payload] is never elided. *)
  let mul3_half_gate payload =
    let p_mul3 =
      LL.Ternop (Ir.Ops.Mul3, (c 500., Ir.Ops.half), (c 500., Ir.Ops.half), (c 0., Ir.Ops.half))
    in
    let eq0 = LL.Binop (Ir.Ops.Cmpeq, (p_mul3, Ir.Ops.half), (c 0., Ir.Ops.half)) in
    let cond = LL.Binop (Ir.Ops.Sub, (c 1., Ir.Ops.half), (eq0, Ir.Ops.half)) in
    LL.Binop (Ir.Ops.Relu_gate, (cond, Ir.Ops.half), (payload, Ir.Ops.half))
  in
  let out_m3_ref = mk_h "fpdm3_ref_out" in
  let im3 = sym () in
  let llc_m3_ref =
    loop_n im3 dim (set out_m3_ref [| iter im3 |] (mul3_half_gate (get yh [| iter im3 |])))
  in
  p
    (label ^ ": half Mul3(500., 500., 0.) Relu_gate stays undecided and refuses")
    (is_local_refusal yh
       (try_opt ~requests:(stored out_m3_ref) oh_next ~name:"cpse_fpdm3_ref" llc_m3_ref));

  let mk_m3 = node_factory ~prec:Ir.Ops.half ~first_id:16480 ~dims:[| dim |] () in
  let m3_x = mk_m3 "fpdm3_x"
  and m3_out_opt = mk_m3 "fpdm3_opt"
  and m3_out_raw = mk_m3 "fpdm3_raw" in
  let build_m3 out =
    let s = sym () in
    loop_n s dim (set out [| iter s |] (mul3_half_gate (get m3_x [| iter s |])))
  in
  let o_m3_opt =
    optimize
      ~requests:(stored m3_x @ stored m3_out_opt)
      ~name:"cpse_fpdm3_opt" (build_m3 m3_out_opt)
  in
  let o_m3_raw =
    optimize_scoped
      ~requests:(stored m3_x @ stored m3_out_raw)
      ~name:"cpse_fpdm3_raw"
      ~raw:(raw_carrier_1 ~out:m3_out_raw m3_x)
      (build_m3 m3_out_raw)
  in
  p (label ^ ": half Mul3(500., 500., 0.) Relu_gate retains x read") (count_get o_m3_opt m3_x = 1);
  let got_m3_opt =
    List.hd_exn
      (execute ~name:"cpse_fpdm3_opt" o_m3_opt
         ~seed:[ (m3_x, x_vals_p); (m3_out_opt, blank dim) ]
         ~read:[ m3_out_opt ])
  in
  let got_m3_raw =
    List.hd_exn
      (execute ~name:"cpse_fpdm3_raw" o_m3_raw
         ~seed:[ (m3_x, x_vals_p); (m3_out_raw, blank dim) ]
         ~read:[ m3_out_raw ])
  in
  p_all2
    (label ^ ": half Mul3(500., 500., 0.) Relu_gate matches as-written")
    got_m3_opt got_m3_raw ~f:Float.equal;
  Verdict.in_leg ~leg:native_half_mul3_leg
    (label ^ ": half Mul3(500., 500., 0.) on native-half GPU overflows to NaN and returns x")
    (fun claim -> p_all2 claim got_m3_opt x_vals_p ~f:Float.equal)

let () =
  case_duplicate ~label:"duplicate store, one candidate" ~tag:"d1" ~candidates:1 ~with_reader:false;
  case_duplicate ~label:"duplicate store, three candidates" ~tag:"d3" ~candidates:3
    ~with_reader:false;
  case_duplicate ~label:"duplicate store, later reader" ~tag:"dr" ~candidates:1 ~with_reader:true;
  case_dead_arm_placement ~extra_cell:false;
  case_dead_arm_placement ~extra_cell:true;
  case_dead_arm_splice ();
  case_nested_under_width1 ();
  case_nested_reader_and_declared_virtual ();
  case_nested_dependent_overwrite ();
  case_bare_provisional_store ();
  case_nested_enclosing_local ();
  case_provisional_before_nested_overwrite ();
  case_nested_transitive_chain ();
  case_top_level_local_two_routines ();
  case_reused_inner_symbol ();
  case_float_precision_decisions ()
