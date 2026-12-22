(* gh-ocannl-2915: [Fuse_epilogue] refuses a tail that reads its own output at a non-identity index
   tuple, refuses a plain-write site followed by a later write of the reduction output ([Zero_out],
   [Scan_loop] write, opaque [Staged_compilation], or a duplicate reduction binder under a later
   guard / distinct loop), and leaves [Indexing]'s symbol counter untouched in
   [fuse_epilogue_witness] even on an accepted whole-K [Tile_mma] probe.

   Every hazard is paired with an executed counterexample through [Ll_test.interpret] (unfused
   closed form vs hand-built relocation computing wrong values) and near-miss positive controls
   (identity self-read of [out], later [Zero_out]/[Scan_loop] writing an unrelated node) that still
   fuse with equal values. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule
module Idx = Ir.Indexing

let seq_all = function [] -> LL.Noop | s :: tl -> List.fold tl ~init:s ~f:seq
let lane_loop ~lane body = loop ~axis:LL.Workgroup ~upto:0 lane body
let sets_of tn = function LL.Set { tn = t; _ } -> Tn.equal t tn | _ -> false

(* Build the [LL.optimized] record handed to [Fuse_epilogue]: optimize a [Tile_mma]/[Staged]-free
   twin and restore the hand-built [llc] via [optimize_scoped] (which also validates restored
   [Scan_loop]s) so [optimize] cannot fold away the hazardous shape. *)
let make_opt ?base_llc ~name nodes llc =
  optimize_scoped ~materialized:nodes ~name
    ~raw:(Option.value base_llc ~default:(scalar_fallbacks llc))
    llc

let interp ~out ~seed llc =
  let memory = interp_memory seed in
  interpret memory (scalar_fallbacks llc);
  Array.copy (Hashtbl.find_exn memory out)

let refused_with ~what ~substring = function
  | Error msg ->
      Stdio.eprintf "%s: %s (not part of the golden)\n%!" what msg;
      String.is_substring msg ~substring:"Schedule.Fuse_epilogue"
      && String.is_substring msg ~substring
  | Ok _ -> false

(* --- Hazard 1: tail reading its own output [out] --- *)
let test_tail_self_read () =
  let dims = [| 2; 2 |] in
  let mk = node_factory ~first_id:2915000 ~dims () in
  let make_transposed ~relocated suffix =
    let d = mk ("d_tr_" ^ suffix) and out = mk ("out_tr_" ^ suffix) in
    let x = sym () and y = sym () and tx = sym () and ty = sym () in
    let prod_cell = set d [| iter x; iter y |] (tag x y) in
    let tail_cell a b = set out [| a; b |] (add (get d [| a; b |]) (get out [| b; a |])) in
    let llc =
      if relocated then loop_n y 2 (loop_n x 2 (seq prod_cell (tail_cell (iter x) (iter y))))
      else
        seq
          (loop_n y 2 (loop_n x 2 prod_cell))
          (loop_n tx 2 (loop_n ty 2 (tail_cell (iter tx) (iter ty))))
    in
    (d, out, llc)
  in
  let d, out, llc = make_transposed ~relocated:false "base" in
  let d_r, out_r, reloc_llc = make_transposed ~relocated:true "reloc" in
  let seed d_tn out_tn = [ (d_tn, Array.create ~len:4 (-99.)); (out_tn, Array.create ~len:4 0.) ] in
  let unfused_vals = interp ~out ~seed:(seed d out) llc in
  let reloc_vals = interp ~out:out_r ~seed:(seed d_r out_r) reloc_llc in
  p_all2 "hazard 1 transposed self-read: unfused computes [1, 2, 13, 12]" unfused_vals
    [| 1.; 2.; 13.; 12. |] ~f:Float.equal;
  p_all2 "hazard 1 transposed self-read: hand-relocated miscomputes [1, 13, 11, 12] (premise)"
    reloc_vals [| 1.; 13.; 11.; 12. |] ~f:Float.equal;
  let opt = make_opt ~name:"ep2915_h1_transposed" [ d; out ] llc in
  let res = Sched.fuse_epilogue_result ~target:d opt in
  p "hazard 1 transposed self-read: Fuse_epilogue refuses non-identity read of tail output"
    (refused_with ~what:"h1 transposed" ~substring:"tail's own output" res);
  p "hazard 1 transposed self-read: witness agrees"
    (Option.is_some (Sched.fuse_epilogue_witness ~target:d opt)
    && not (Sched.can_fuse_epilogue ~target:d opt));
  let cand_llc = match res with Ok f -> f.LL.llc | Error _ -> llc in
  p_all2 "hazard 1 transposed self-read: attempted fusion preserves unfused values"
    (interp ~out ~seed:(seed d out) cand_llc)
    unfused_vals ~f:Float.equal;

  (* Round_read wrapping transposed self-read out[y, x] is also refused. *)
  let d_rr = mk "d_rr" and out_rr = mk "out_rr" in
  let x = sym () and y = sym () and tx = sym () and ty = sym () in
  let rr_llc =
    seq
      (loop_n y 2 (loop_n x 2 (set d_rr [| iter x; iter y |] (tag x y))))
      (loop_n tx 2
         (loop_n ty 2
            (set out_rr
               [| iter tx; iter ty |]
               (add
                  (get d_rr [| iter tx; iter ty |])
                  (LL.Round_read
                     (LL.Read_get (out_rr, Idx.Index_vec.of_list [ iter ty; iter tx ]), Ops.single))))))
  in
  let rr_opt = make_opt ~name:"ep2915_h1_round_read" [ d_rr; out_rr ] rr_llc in
  p "hazard 1 Round_read transposed self-read: Fuse_epilogue refuses"
    (refused_with ~what:"h1 round_read" ~substring:"tail's own output"
       (Sched.fuse_epilogue_result ~target:d_rr rr_opt));

  (* Fixed-index self-read out[0, 0] is also refused. *)
  let d_fx = mk "d_fx" and out_fx = mk "out_fx" in
  let x = sym () and y = sym () and tx = sym () and ty = sym () in
  let fx_llc =
    seq
      (loop_n y 2 (loop_n x 2 (set d_fx [| iter x; iter y |] (tag x y))))
      (loop_n tx 2
         (loop_n ty 2
            (set out_fx
               [| iter tx; iter ty |]
               (add (get d_fx [| iter tx; iter ty |]) (get out_fx [| fixed 0; fixed 0 |])))))
  in
  let fx_opt = make_opt ~name:"ep2915_h1_fixed_self" [ d_fx; out_fx ] fx_llc in
  p "hazard 1 fixed-index self-read out[0, 0]: Fuse_epilogue refuses"
    (refused_with ~what:"h1 fixed" ~substring:"tail's own output"
       (Sched.fuse_epilogue_result ~target:d_fx fx_opt));

  (* Identity self-read alone does NOT satisfy the mandatory read of [target]. *)
  let d_no = mk "d_no_tgt" and out_no = mk "out_no_tgt" in
  let x = sym () and y = sym () and tx = sym () and ty = sym () in
  let no_llc =
    seq
      (loop_n y 2 (loop_n x 2 (set d_no [| iter x; iter y |] (tag x y))))
      (loop_n tx 2
         (loop_n ty 2
            (set out_no [| iter tx; iter ty |] (add (get out_no [| iter tx; iter ty |]) (c 1.)))))
  in
  let no_opt = make_opt ~name:"ep2915_h1_no_target" [ d_no; out_no ] no_llc in
  p "hazard 1 identity self-read without reading target: still refused"
    (refused_with ~what:"h1 no target" ~substring:"does not read the reduction output"
       (Sched.fuse_epilogue_result ~target:d_no no_opt));

  (* Near-miss positive control: identity self-read out[x, y] = d[x, y] + out[x, y] fuses with
     distinct nonzero prefill and matches unfused values. *)
  let d_id = mk "d_id" and out_id = mk "out_id" in
  let x = sym () and y = sym () and tx = sym () and ty = sym () in
  let id_llc =
    seq
      (loop_n y 2 (loop_n x 2 (set d_id [| iter x; iter y |] (tag x y))))
      (loop_n tx 2
         (loop_n ty 2
            (set out_id
               [| iter tx; iter ty |]
               (add (get d_id [| iter tx; iter ty |]) (get out_id [| iter tx; iter ty |])))))
  in
  let id_seed = [ (d_id, Array.create ~len:4 (-99.)); (out_id, [| 100.; 200.; 300.; 400. |]) ] in
  let id_unfused = interp ~out:out_id ~seed:id_seed id_llc in
  p_all2 "hazard 1 control identity self-read: unfused computes [101, 202, 311, 412]" id_unfused
    [| 101.; 202.; 311.; 412. |] ~f:Float.equal;
  let id_opt = make_opt ~name:"ep2915_h1_identity_ctrl" [ d_id; out_id ] id_llc in
  match Sched.fuse_epilogue_result ~target:d_id id_opt with
  | Error msg ->
      Stdio.eprintf "h1 identity ctrl unexpected refusal: %s (not part of the golden)\n%!" msg;
      p "hazard 1 control identity self-read: Fuse_epilogue admits" false
  | Ok fused ->
      p "hazard 1 control identity self-read: Fuse_epilogue admits" true;
      p_none "hazard 1 control identity self-read: removes original tail loops" [ tx; ty ]
        ~f:(fun s -> binds_loop s fused.LL.llc);
      p "hazard 1 control identity self-read: preserves output store"
        (count_stmt fused.LL.llc ~f:(sets_of out_id) = 1);
      p_all2 "hazard 1 control identity self-read: fused matches unfused"
        (interp ~out:out_id ~seed:id_seed fused.LL.llc)
        id_unfused ~f:Float.equal

(* --- Hazard 2: later write of reduction output [d] at plain sites (Leaf and After) --- *)
let test_later_target_writes () =
  let dims = [| 2 |] in
  let mk = node_factory ~first_id:2915100 ~dims () in
  let make_tail ~d ~out =
    let t = sym () in
    (t, loop_n t 2 (set out [| iter t |] (add (get d [| iter t |]) (c 10.))))
  in
  let check_refused ~label ~name ~d ~out ~llc ~reloc_llc ~want_unfused ~want_reloc =
    let seed = [ (d, Array.create ~len:2 (-99.)); (out, Array.create ~len:2 (-500.)) ] in
    let unfused_vals = interp ~out ~seed llc in
    let reloc_vals = interp ~out ~seed reloc_llc in
    p_all2 (label ^ ": unfused matches closed form") unfused_vals want_unfused ~f:Float.equal;
    p_all2 (label ^ ": hand-relocated miscomputes (premise)") reloc_vals want_reloc ~f:Float.equal;
    let opt = make_opt ~name [ d; out ] llc in
    let res = Sched.fuse_epilogue_result ~target:d opt in
    p
      (label ^ ": Fuse_epilogue refuses later write")
      (refused_with ~what:label ~substring:"written again after the site" res);
    p (label ^ ": witness agrees")
      (Option.is_some (Sched.fuse_epilogue_witness ~target:d opt)
      && not (Sched.can_fuse_epilogue ~target:d opt));
    let cand_llc = match res with Ok f -> f.LL.llc | Error _ -> llc in
    p_all2
      (label ^ ": attempted fusion preserves unfused values")
      (interp ~out ~seed cand_llc) unfused_vals ~f:Float.equal
  in

  (* 2a. Leaf: for x: { d[x] = x + 1; Zero_out d } followed by out[t] = d[t] + 10 *)
  let d = mk "d_leaf_zero" and out = mk "out_leaf_zero" in
  let x = sym () in
  let _, tail = make_tail ~d ~out in
  let set_d = set d [| iter x |] (tick x) in
  let tail_at_x = set out [| iter x |] (add (get d [| iter x |]) (c 10.)) in
  let llc = seq (loop_n x 2 (seq set_d (zero d))) tail in
  let reloc_llc = loop_n x 2 (seq_all [ set_d; tail_at_x; zero d ]) in
  check_refused ~label:"hazard 2a leaf Zero_out" ~name:"ep2915_h2a_leaf_zero" ~d ~out ~llc
    ~reloc_llc ~want_unfused:[| 10.; 10. |] ~want_reloc:[| 11.; 12. |];

  (* 2b. Leaf: for x: { d[x] = x + 1; scan s in 0..0: d[0] = 7 } followed by out[t] = d[t] + 10 *)
  let d = mk "d_leaf_scan" and out = mk "out_leaf_scan" in
  let x = sym () and s = sym () in
  let _, tail = make_tail ~d ~out in
  let set_d = set d [| iter x |] (tick x) in
  let tail_at_x = set out [| iter x |] (add (get d [| iter x |]) (c 10.)) in
  let scan_d = scan ~upto:0 s ~carried:[] (set d [| fixed 0 |] (c 7.)) in
  let llc = seq (loop_n x 2 (seq set_d scan_d)) tail in
  let reloc_llc = loop_n x 2 (seq_all [ set_d; tail_at_x; scan_d ]) in
  check_refused ~label:"hazard 2b leaf Scan_loop" ~name:"ep2915_h2b_leaf_scan" ~d ~out ~llc
    ~reloc_llc ~want_unfused:[| 17.; 12. |] ~want_reloc:[| 11.; 12. |];

  (* 2c. After: for x: { for k in 0..0: d[x] = x + 1; Zero_out d } *)
  let d = mk "d_after_zero" and out = mk "out_after_zero" in
  let x = sym () and k = sym () in
  let _, tail = make_tail ~d ~out in
  let red_k = loop_n k 1 (set d [| iter x |] (tick x)) in
  let tail_at_x = set out [| iter x |] (add (get d [| iter x |]) (c 10.)) in
  let llc = seq (loop_n x 2 (seq red_k (zero d))) tail in
  let reloc_llc = loop_n x 2 (seq_all [ red_k; tail_at_x; zero d ]) in
  check_refused ~label:"hazard 2c after Zero_out" ~name:"ep2915_h2c_after_zero" ~d ~out ~llc
    ~reloc_llc ~want_unfused:[| 10.; 10. |] ~want_reloc:[| 11.; 12. |];

  (* 2d. After: for x: { for k in 0..0: d[x] = x + 1; for k2 in 0..0: scan s: d[0] = 7 } *)
  let d = mk "d_after_scan" and out = mk "out_after_scan" in
  let x = sym () and k = sym () and k2 = sym () and s = sym () in
  let _, tail = make_tail ~d ~out in
  let red_k = loop_n k 1 (set d [| iter x |] (tick x)) in
  let tail_at_x = set out [| iter x |] (add (get d [| iter x |]) (c 10.)) in
  let later_k2 = loop_n k2 1 (scan ~upto:0 s ~carried:[] (set d [| fixed 0 |] (c 7.))) in
  let llc = seq (loop_n x 2 (seq red_k later_k2)) tail in
  let reloc_llc = loop_n x 2 (seq_all [ red_k; tail_at_x; later_k2 ]) in
  check_refused ~label:"hazard 2d after Scan_loop under distinct binder"
    ~name:"ep2915_h2d_after_scan" ~d ~out ~llc ~reloc_llc ~want_unfused:[| 17.; 12. |]
    ~want_reloc:[| 11.; 12. |];

  (* 2e. After spine guard: a later If or distinct For_loop wrapping a duplicate [red_loop] binder
     must be refused rather than trapping the relocated tail in the wrong scope. *)
  let d_if = mk "d_after_if_dup" and out_if = mk "out_after_if_dup" in
  let x = sym () and k = sym () and k_opt = sym () in
  let _, tail = make_tail ~d:d_if ~out:out_if in
  let red_k = loop_n k 1 (set d_if [| iter x |] (tick x)) in
  let guarded_dup_with s = if_idx (lt (embed x) (ic 1)) (loop_n s 1 (zero d_if)) in
  let llc_if = seq (loop_n x 2 (seq red_k (guarded_dup_with k))) tail in
  let base_if = seq (loop_n x 2 (seq red_k (guarded_dup_with k_opt))) tail in
  let opt_if = make_opt ~base_llc:base_if ~name:"ep2915_h2e_after_if_dup" [ d_if; out_if ] llc_if in
  p "hazard 2e after guarded duplicate binder: Fuse_epilogue refuses"
    (refused_with ~what:"h2e if dup" ~substring:"written again after the site"
       (Sched.fuse_epilogue_result ~target:d_if opt_if));

  let d_al = mk "d_after_alien_dup" and out_al = mk "out_after_alien_dup" in
  let x = sym () and k = sym () and k_opt = sym () and k2 = sym () in
  let _, tail = make_tail ~d:d_al ~out:out_al in
  let red_k = loop_n k 1 (set d_al [| iter x |] (tick x)) in
  let alien_dup_with s = loop_n k2 2 (loop_n s 1 (zero d_al)) in
  let llc_al = seq (loop_n x 2 (seq red_k (alien_dup_with k))) tail in
  let base_al = seq (loop_n x 2 (seq red_k (alien_dup_with k_opt))) tail in
  let opt_al =
    make_opt ~base_llc:base_al ~name:"ep2915_h2e_after_alien_dup" [ d_al; out_al ] llc_al
  in
  p "hazard 2e after alien-loop duplicate binder: Fuse_epilogue refuses"
    (refused_with ~what:"h2e alien dup" ~substring:"written again after the site"
       (Sched.fuse_epilogue_result ~target:d_al opt_al));

  (* 2g. Replacement output-spine bounds / axis-type mismatches on a duplicated spine (blocking
     finding on PR #2845): a shorter or shifted sibling loop sharing the output binder invalidates
     the bijective cover proved on the original [Set]'s loops, and a mismatched axis type bypasses
     [split_path]'s axis check. Equal bounds and axis types still fuse. *)
  let mk2 = node_factory ~first_id:2915150 ~dims:[| 1; 2 |] () in
  let make_dup_spine ~lo ~hi ?(x_axis = LL.Serial) ?(k_axis = LL.Serial) ?(relocated = false) suffix
      =
    let d = mk2 ("d_sp_" ^ suffix) and out = mk2 ("out_sp_" ^ suffix) in
    let z = sym () and x = sym () and k = sym () and s = sym () in
    let x_opt = sym () and k_opt = sym () and t = sym () and u = sym () in
    let first_nest = loop_n x 2 (loop_n k 1 (set d [| iter z; iter x |] (tick x))) in
    let scan_body sx =
      scan ~upto:0 s ~carried:[]
        (if_idx (lt (embed sx) (ic 2)) (set d [| iter z; iter sx |] (c 7.)))
    in
    let tail_at sx = set out [| iter z; iter sx |] (add (get d [| iter z; iter sx |]) (c 10.)) in
    let second_nest ~sx ~sk ~with_reloc =
      let k_loop = loop ~axis:k_axis ~upto:0 sk (scan_body sx) in
      loop ~from_:lo ~axis:x_axis ~upto:hi sx
        (if with_reloc then seq k_loop (tail_at sx) else k_loop)
    in
    let tail =
      loop_n t 1
        (loop_n u 2 (set out [| iter t; iter u |] (add (get d [| iter t; iter u |]) (c 10.))))
    in
    let llc =
      if relocated then loop_n z 1 (seq first_nest (second_nest ~sx:x ~sk:k ~with_reloc:true))
      else seq (loop_n z 1 (seq first_nest (second_nest ~sx:x ~sk:k ~with_reloc:false))) tail
    in
    let base_llc =
      seq (loop_n z 1 (seq first_nest (second_nest ~sx:x_opt ~sk:k_opt ~with_reloc:false))) tail
    in
    (d, out, [ t; u ], llc, base_llc)
  in
  let spine_seed d out = [ (d, Array.create ~len:2 (-99.)); (out, Array.create ~len:2 (-500.)) ] in
  (* Shorter sibling (lo=0, hi=0): unfused [17, 12], hand-relocated leaves out[0, 1] at -500. *)
  let d_sh, out_sh, _, llc_sh, base_sh = make_dup_spine ~lo:0 ~hi:0 "short" in
  let d_shr, out_shr, _, reloc_sh, _ = make_dup_spine ~lo:0 ~hi:0 ~relocated:true "short_r" in
  let unfused_sh = interp ~out:out_sh ~seed:(spine_seed d_sh out_sh) llc_sh in
  let reloc_sh_vals = interp ~out:out_shr ~seed:(spine_seed d_shr out_shr) reloc_sh in
  p_all2 "hazard 2g shorter replacement spine: unfused computes [17, 12]" unfused_sh [| 17.; 12. |]
    ~f:Float.equal;
  p_all2
    "hazard 2g shorter replacement spine: hand-relocated leaves second cell untouched (premise)"
    reloc_sh_vals [| 17.; -500. |] ~f:Float.equal;
  let opt_sh = make_opt ~base_llc:base_sh ~name:"ep2915_h2g_short" [ d_sh; out_sh ] llc_sh in
  let res_sh = Sched.fuse_epilogue_result ~target:d_sh opt_sh in
  p "hazard 2g shorter replacement spine: Fuse_epilogue refuses"
    (refused_with ~what:"h2g short" ~substring:"written again after the site" res_sh);
  let cand_sh = match res_sh with Ok f -> f.LL.llc | Error _ -> llc_sh in
  p_all2 "hazard 2g shorter replacement spine: attempted fusion preserves unfused values"
    (interp ~out:out_sh ~seed:(spine_seed d_sh out_sh) cand_sh)
    unfused_sh ~f:Float.equal;

  (* Shifted sibling (lo=1, hi=2): unfused [11, 17] stays in bounds; hand-relocated faults OOB. *)
  let d_sf, out_sf, _, llc_sf, base_sf = make_dup_spine ~lo:1 ~hi:2 "shift" in
  let d_sfr, out_sfr, _, reloc_sf, _ = make_dup_spine ~lo:1 ~hi:2 ~relocated:true "shift_r" in
  let unfused_sf = interp ~out:out_sf ~seed:(spine_seed d_sf out_sf) llc_sf in
  p_all2 "hazard 2g shifted replacement spine: unfused computes [11, 17]" unfused_sf [| 11.; 17. |]
    ~f:Float.equal;
  let reloc_faulted =
    match interp ~out:out_sfr ~seed:(spine_seed d_sfr out_sfr) reloc_sf with
    | _ -> false
    | exception Interp_fault _ -> true
  in
  p "hazard 2g shifted replacement spine: hand-relocated faults out of bounds (premise)"
    reloc_faulted;
  let opt_sf = make_opt ~base_llc:base_sf ~name:"ep2915_h2g_shift" [ d_sf; out_sf ] llc_sf in
  let res_sf = Sched.fuse_epilogue_result ~target:d_sf opt_sf in
  p "hazard 2g shifted replacement spine: Fuse_epilogue refuses"
    (refused_with ~what:"h2g shift" ~substring:"written again after the site" res_sf);
  let cand_sf_ok =
    match res_sf with
    | Error _ ->
        Array.equal Float.equal
          (interp ~out:out_sf ~seed:(spine_seed d_sf out_sf) llc_sf)
          unfused_sf
    | Ok f -> (
        match interp ~out:out_sf ~seed:(spine_seed d_sf out_sf) f.LL.llc with
        | vals -> Array.equal Float.equal vals unfused_sf
        | exception Interp_fault _ -> false)
  in
  p "hazard 2g shifted replacement spine: attempted fusion stays in bounds and preserves unfused"
    cand_sf_ok;

  (* Mismatched axis type on replacement output loop (Vectorized vs Serial) or reduction loop
     (Workgroup vs Serial). *)
  let d_ax, out_ax, _, llc_ax, base_ax =
    make_dup_spine ~lo:0 ~hi:1 ~x_axis:LL.Vectorized "x_axis"
  in
  let opt_ax = make_opt ~base_llc:base_ax ~name:"ep2915_h2g_x_axis" [ d_ax; out_ax ] llc_ax in
  p "hazard 2g mismatched output-spine axis type: Fuse_epilogue refuses"
    (refused_with ~what:"h2g x_axis" ~substring:"written again after the site"
       (Sched.fuse_epilogue_result ~target:d_ax opt_ax));

  let d_ka, out_ka, _, llc_ka, base_ka = make_dup_spine ~lo:0 ~hi:1 ~k_axis:LL.Workgroup "k_axis" in
  let opt_ka = make_opt ~base_llc:base_ka ~name:"ep2915_h2g_k_axis" [ d_ka; out_ka ] llc_ka in
  p "hazard 2g mismatched reduction-loop axis type: Fuse_epilogue refuses"
    (refused_with ~what:"h2g k_axis" ~substring:"written again after the site"
       (Sched.fuse_epilogue_result ~target:d_ka opt_ka));

  (* Equal-geometry duplicated-spine positive control (lo=0, hi=1, Serial): fuses with equal values
     [17, 17]. *)
  let d_eq, out_eq, tail_syms_eq, llc_eq, base_eq = make_dup_spine ~lo:0 ~hi:1 "equal" in
  let seed_eq = spine_seed d_eq out_eq in
  let unfused_eq = interp ~out:out_eq ~seed:seed_eq llc_eq in
  p_all2 "hazard 2g control equal-geometry replacement spine: unfused computes [17, 17]" unfused_eq
    [| 17.; 17. |] ~f:Float.equal;
  let opt_eq = make_opt ~base_llc:base_eq ~name:"ep2915_h2g_equal" [ d_eq; out_eq ] llc_eq in
  (match Sched.fuse_epilogue_result ~target:d_eq opt_eq with
  | Error msg ->
      Stdio.eprintf "h2g equal ctrl unexpected refusal: %s (not part of the golden)\n%!" msg;
      p "hazard 2g control equal-geometry replacement spine: Fuse_epilogue admits" false
  | Ok fused ->
      p "hazard 2g control equal-geometry replacement spine: Fuse_epilogue admits" true;
      p_none "hazard 2g control equal-geometry replacement spine: removes original tail loops"
        tail_syms_eq ~f:(fun s -> binds_loop s fused.LL.llc);
      p "hazard 2g control equal-geometry replacement spine: preserves output store"
        (count_stmt fused.LL.llc ~f:(sets_of out_eq) = 1);
      p_all2 "hazard 2g control equal-geometry replacement spine: fused matches unfused"
        (interp ~out:out_eq ~seed:seed_eq fused.LL.llc)
        unfused_eq ~f:Float.equal);

  (* 2f. Opaque Staged_compilation after plain Set is refused via [writes_target]. *)
  let d_st = mk "d_leaf_staged" and out_st = mk "out_leaf_staged" in
  let x = sym () in
  let _, tail = make_tail ~d:d_st ~out:out_st in
  let base_llc = seq (loop_n x 2 (set d_st [| iter x |] (tick x))) tail in
  let staged_llc =
    seq
      (loop_n x 2
         (seq (set d_st [| iter x |] (tick x)) (LL.Staged_compilation (fun () -> PPrint.empty))))
      tail
  in
  let opt_st = make_opt ~base_llc ~name:"ep2915_h2f_staged" [ d_st; out_st ] staged_llc in
  p "hazard 2f leaf Staged_compilation: Fuse_epilogue refuses"
    (refused_with ~what:"h2f staged" ~substring:"written again after the site"
       (Sched.fuse_epilogue_result ~target:d_st opt_st));

  (* Near-miss positive controls: later Zero_out and Scan_loop writing an UNRELATED node still fuse
     in both Leaf and After forms with equal values. *)
  let check_unrelated_control ~label ~name ~after =
    let d = mk ("d_ctrl_" ^ name)
    and out = mk ("out_ctrl_" ^ name)
    and other = mk ("other_ctrl_" ^ name) in
    let x = sym () and k = sym () and k2 = sym () and s = sym () in
    let t, tail = make_tail ~d ~out in
    let write_d =
      if after then loop_n k 1 (set d [| iter x |] (tick x)) else set d [| iter x |] (tick x)
    in
    let other_scan =
      let sc = scan ~upto:0 s ~carried:[] (set other [| fixed 0 |] (c 7.)) in
      if after then loop_n k2 1 sc else sc
    in
    let llc = seq (loop_n x 2 (seq_all [ write_d; zero other; other_scan ])) tail in
    let seed =
      [
        (d, Array.create ~len:2 (-99.));
        (out, Array.create ~len:2 (-500.));
        (other, Array.create ~len:2 (-77.));
      ]
    in
    let unfused_vals = interp ~out ~seed llc in
    p_all2 (label ^ ": unfused computes [11, 12]") unfused_vals [| 11.; 12. |] ~f:Float.equal;
    let opt = make_opt ~name:("ep2915_" ^ name) [ d; out; other ] llc in
    match Sched.fuse_epilogue_result ~target:d opt with
    | Error msg ->
        Stdio.eprintf "%s unexpected refusal: %s (not part of the golden)\n%!" label msg;
        p (label ^ ": Fuse_epilogue admits") false
    | Ok fused ->
        p (label ^ ": Fuse_epilogue admits") true;
        p (label ^ ": removes original tail loop") (not (binds_loop t fused.LL.llc));
        p (label ^ ": preserves output store") (count_stmt fused.LL.llc ~f:(sets_of out) = 1);
        p_all2
          (label ^ ": fused matches unfused")
          (interp ~out ~seed fused.LL.llc) unfused_vals ~f:Float.equal
  in
  check_unrelated_control ~label:"hazard 2 control leaf unrelated Zero_out/Scan_loop"
    ~name:"h2_ctrl_leaf" ~after:false;
  check_unrelated_control ~label:"hazard 2 control after unrelated Zero_out/Scan_loop"
    ~name:"h2_ctrl_after" ~after:true

(* --- Part 3: [fuse_epilogue_witness] does not leak symbols on accepted whole-K [Tile_mma] --- *)
let test_witness_symbol_hygiene () =
  let dims = [| 2; 2 |] in
  let mk = node_factory ~first_id:2915200 ~dims () in
  let acc = mk "acc_wk" and out = mk "out_wk" in
  let ma = mk "ma_wk" and mb = mk "mb_wk" in
  let lane = sym () and fi = sym () and fj = sym () and fk = sym () in
  let t0 = sym () and t1 = sym () in
  let cell = [| iter fi; iter fj |] in
  let fallback =
    loop_n fi 2
      (loop_n fj 2
         (loop_n fk 2
            (set acc cell
               (add (get acc cell)
                  (mul (get ma [| iter fi; iter fk |]) (get mb [| iter fk; iter fj |]))))))
  in
  let block =
    tile_mma ~m:2 ~n:2 ~k:2 ~lane
      ~d:(acc, [| fixed 0; fixed 0 |])
      ~a:(ma, [| fixed 0; fixed 0 |])
      ~b:(mb, [| fixed 0; fixed 0 |])
      fallback
  in
  let tail =
    loop_n t0 2
      (loop_n t1 2 (set out [| iter t0; iter t1 |] (add (get acc [| iter t0; iter t1 |]) (c 10.))))
  in
  let llc = seq_all [ zero acc; lane_loop ~lane block; tail ] in
  let opt = make_opt ~name:"ep2915_wk_witness" [ acc; out; ma; mb ] llc in
  let witness, witness_minted =
    Idx.discarding_symbols (fun () ->
        let (Idx.Symbol s0) = Idx.get_symbol () in
        let w = Sched.fuse_epilogue_witness ~target:acc opt in
        let (Idx.Symbol s1) = Idx.get_symbol () in
        (w, s1 - s0 - 1))
  in
  p "whole-K witness: accepted probe returns None" (Option.is_none witness);
  p "whole-K witness: accepted probe mints 0 symbols" (witness_minted = 0);
  let can_fuse, can_minted =
    Idx.discarding_symbols (fun () ->
        let (Idx.Symbol s0) = Idx.get_symbol () in
        let ok = Sched.can_fuse_epilogue ~target:acc opt in
        let (Idx.Symbol s1) = Idx.get_symbol () in
        (ok, s1 - s0 - 1))
  in
  p "whole-K can_fuse_epilogue: returns true and mints 0 symbols" (can_fuse && can_minted = 0);
  let (Idx.Symbol r0) = Idx.get_symbol () in
  let res = Sched.fuse_epilogue_result ~target:acc opt in
  let (Idx.Symbol r1) = Idx.get_symbol () in
  match res with
  | Error msg ->
      Stdio.eprintf
        "whole-K fuse_epilogue_result unexpected refusal: %s (not part of the golden)\n%!" msg;
      p "whole-K fuse_epilogue_result: succeeds and mints its two tile symbols" false
  | Ok fused ->
      p "whole-K fuse_epilogue_result: succeeds and mints its two tile symbols" (r1 - r0 - 1 = 2);
      p_none "whole-K fuse_epilogue_result: removes original tail loops" [ t0; t1 ] ~f:(fun s ->
          binds_loop s fused.LL.llc);
      let seed =
        [
          (acc, Array.create ~len:4 (-99.));
          (out, Array.create ~len:4 (-500.));
          (ma, [| 1.; 2.; 3.; 4. |]);
          (mb, [| 5.; 6.; 7.; 8. |]);
        ]
      in
      let unfused_vals = interp ~out ~seed llc in
      let fused_vals = interp ~out ~seed fused.LL.llc in
      p_all2 "whole-K fuse_epilogue_result: unfused computes [29, 32, 53, 60]" unfused_vals
        [| 29.; 32.; 53.; 60. |] ~f:Float.equal;
      p_all2 "whole-K fuse_epilogue_result: fused matches unfused" fused_vals unfused_vals
        ~f:Float.equal

let () =
  test_tail_self_read ();
  test_later_target_writes ();
  test_witness_symbol_hygiene ();
  Stdio.printf "epilogue_fusion_tail_hazards: done\n"
