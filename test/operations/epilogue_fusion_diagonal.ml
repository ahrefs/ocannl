(* gh-ocannl-2834: [Fuse_epilogue]'s bijective-cover check refuses a site whose axes share a loop
   symbol of extent > 1 (diagonal, partially diagonal, and block-diagonal writes), while exempting
   extent-1 symbols and admitting disjoint controls.

   Every executed backend case prefills both the materialized reduction target [d] and the tail
   output [out] with negative values clear of zero and every computed value, uses discriminating
   producers varying with every loop symbol, and compares both the unfused reference and the
   attempted fusion ([maybe_fused]: fused on [Ok], unfused fallback on [Error]) against an
   independent closed form. Without the cross-axis check, [Fuse_epilogue] admits the diagonal and
   partially diagonal sites and relocates the tail to write only the diagonal cells of [out],
   leaving the off-diagonal cells at their negative prefill.

   The fragment store-back and whole-K [Tile_mma] sites follow [epilogue_fusion_loop_dependence]'s
   hand-built IR pattern through [Ll_test.interpret], also pinning that a whole-K cover refusal
   mints no symbols. *)

(* cc-fp-contract: exact-operands -- small integer indices and sums far inside f32's exact range *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule
module Idx = Ir.Indexing
module Asgns = Ir.Assignments

let neg_prefill ~base n = Array.init n ~f:(fun k -> -.(base +. Float.of_int k))
let seq_all = function [] -> LL.Noop | s :: tl -> List.fold tl ~init:s ~f:seq
let lane_loop ~lane body = loop ~axis:LL.Workgroup ~upto:0 lane body
let sets_of tn = function LL.Set { tn = t; _ } -> Tn.equal t tn | _ -> false

let refused_shared ~what ~sym_ident = function
  | Error msg ->
      Stdio.eprintf "%s: %s (not part of the golden)\n%!" what msg;
      String.is_substring msg ~substring:"Schedule.Fuse_epilogue"
      && String.is_substring msg ~substring:"do not cover the output space bijectively"
      && String.is_substring msg ~substring:sym_ident
  | Ok _ -> false

let refused_shared_any ~what = function
  | Error msg ->
      Stdio.eprintf "%s: %s (not part of the golden)\n%!" what msg;
      String.is_substring msg ~substring:"Schedule.Fuse_epilogue"
      && String.is_substring msg ~substring:"do not cover the output space bijectively"
      && String.is_substring msg ~substring:"appears in more than one axis"
  | Ok _ -> false

let make_tail ~d ~out dims =
  let syms = Array.init (Array.length dims) ~f:(fun _ -> sym ()) in
  let idcs = Array.map syms ~f:iter in
  let leaf = set out idcs (add (get d idcs) (c 10.)) in
  let nest =
    Array.fold_right (Array.zip_exn syms dims) ~init:leaf ~f:(fun (s, n) body -> loop_n s n body)
  in
  (Array.to_list syms, nest)

type exec_case = {
  d : Tn.t;
  out : Tn.t;
  llc : LL.t;
  tail_syms : Idx.symbol list;
  expected : float array;
}

let check_exec_refused ~label ~name ~shared_sym (case : exec_case) =
  let opt = optimize ~materialized:[ case.d; case.out ] ~name:(name ^ "_opt") case.llc in
  let n_elems = Tn.num_elems case.d in
  let seed =
    [ (case.d, neg_prefill ~base:100. n_elems); (case.out, neg_prefill ~base:500. n_elems) ]
  in
  let ref_vals = List.hd_exn (execute ~name:(name ^ "_ref") opt ~seed ~read:[ case.out ]) in
  p_all2 (label ^ ": unfused reference matches closed form") ref_vals case.expected ~f:Float.equal;
  let res = Sched.fuse_epilogue_result ~target:case.d opt in
  p
    (label ^ ": Fuse_epilogue refuses, naming the shared symbol")
    (refused_shared ~what:label ~sym_ident:(Idx.symbol_ident shared_sym) res);
  let cand_opt = match res with Ok fused -> fused | Error _ -> opt in
  let cand_vals = List.hd_exn (execute ~name:(name ^ "_cand") cand_opt ~seed ~read:[ case.out ]) in
  p_all2
    (label ^ ": attempted fusion preserves every output cell")
    cand_vals ref_vals ~f:Float.equal

let check_exec_admitted ~label ~name (case : exec_case) =
  let opt = optimize ~materialized:[ case.d; case.out ] ~name:(name ^ "_opt") case.llc in
  let n_elems = Tn.num_elems case.d in
  let seed =
    [ (case.d, neg_prefill ~base:100. n_elems); (case.out, neg_prefill ~base:500. n_elems) ]
  in
  let ref_vals = List.hd_exn (execute ~name:(name ^ "_ref") opt ~seed ~read:[ case.out ]) in
  p_all2 (label ^ ": unfused reference matches closed form") ref_vals case.expected ~f:Float.equal;
  match Sched.fuse_epilogue_result ~target:case.d opt with
  | Error msg ->
      Stdio.eprintf "%s: unexpected refusal: %s (not part of the golden)\n%!" label msg;
      p (label ^ ": Fuse_epilogue admits the site") false
  | Ok fused ->
      p_none (label ^ ": Fuse_epilogue removes every original tail loop") case.tail_syms
        ~f:(fun s -> binds_loop s fused.LL.llc);
      p
        (label ^ ": Fuse_epilogue preserves the output store")
        (count_stmt fused.LL.llc ~f:(sets_of case.out) = 1);
      let fused_vals =
        List.hd_exn (execute ~name:(name ^ "_fused") fused ~seed ~read:[ case.out ])
      in
      p_all2 (label ^ ": fused values match unfused bitwise") fused_vals ref_vals ~f:Float.equal

(* --- 1. Plain Leaf diagonal d[i, i], plus hand-relocated premise on backend --- *)
let test_plain_leaf_diagonal () =
  let dims = [| 3; 3 |] in
  let mk = node_factory ~first_id:2834000 ~dims () in
  let d = mk "d_leaf_diag" and out = mk "out_leaf_diag" in
  let i = sym () in
  let tail_syms, tail = make_tail ~d ~out dims in
  let body = set d [| iter i; iter i |] (add (get d [| iter i; iter i |]) (tick i)) in
  let llc = seq_all [ zero d; loop_n i 3 body; tail ] in
  let expected =
    Array.init 9 ~f:(fun k ->
        let a = k / 3 and b = k % 3 in
        if a = b then Float.of_int (11 + a) else 10.)
  in
  check_exec_refused ~label:"leaf diagonal d[i, i]" ~name:"ep2834_leaf_diag" ~shared_sym:i
    { d; out; llc; tail_syms; expected };
  (* Premise: the hand-relocated partial tail (what base emits) leaves off-diagonal cells at their
     negative prefill instead of 10. *)
  let d_r = mk "d_leaf_reloc" and out_r = mk "out_leaf_reloc" in
  let ir = sym () in
  let reloc_llc =
    seq (zero d_r)
      (loop_n ir 3
         (seq
            (set d_r [| iter ir; iter ir |] (add (get d_r [| iter ir; iter ir |]) (tick ir)))
            (set out_r [| iter ir; iter ir |] (add (get d_r [| iter ir; iter ir |]) (c 10.)))))
  in
  let reloc_opt = optimize ~materialized:[ d_r; out_r ] ~name:"ep2834_leaf_reloc_opt" reloc_llc in
  let prefill_out = neg_prefill ~base:500. 9 in
  let seed = [ (d_r, neg_prefill ~base:100. 9); (out_r, prefill_out) ] in
  let reloc_vals =
    List.hd_exn (execute ~name:"ep2834_leaf_reloc" reloc_opt ~seed ~read:[ out_r ])
  in
  let off_diag_indices = List.filter (List.init 9 ~f:Fn.id) ~f:(fun k -> k / 3 <> k % 3) in
  p_all "leaf diagonal premise: partial relocation leaves every off-diagonal cell at prefill"
    off_diag_indices ~f:(fun k -> Float.equal reloc_vals.(k) prefill_out.(k))

(* --- 2. Plain After accumulation-nest diagonal d[i, i] with serial reduction loop k --- *)
let test_plain_after_diagonal () =
  let dims = [| 3; 3 |] in
  let mk = node_factory ~first_id:2834100 ~dims () in
  let d = mk "d_after_diag" and out = mk "out_after_diag" in
  let i = sym () and k = sym () in
  let tail_syms, tail = make_tail ~d ~out dims in
  let red =
    loop_n i 3
      (loop_n k 3 (set d [| iter i; iter i |] (add (get d [| iter i; iter i |]) (tag i k))))
  in
  let llc = seq_all [ zero d; red; tail ] in
  let expected =
    Array.init 9 ~f:(fun idx ->
        let a = idx / 3 and b = idx % 3 in
        if a = b then Float.of_int ((3 * (1 + (10 * a))) + 3 + 10) else 10.)
  in
  check_exec_refused ~label:"after diagonal d[i, i]" ~name:"ep2834_after_diag" ~shared_sym:i
    { d; out; llc; tail_syms; expected }

(* --- 3. Partially diagonal d[i, j, i] --- *)
let test_partial_diagonal () =
  let dims = [| 3; 4; 3 |] in
  let mk = node_factory ~first_id:2834200 ~dims () in
  let d = mk "d_partial" and out = mk "out_partial" in
  let i = sym () and j = sym () in
  let tail_syms, tail = make_tail ~d ~out dims in
  let prod =
    loop_n i 3
      (loop_n j 4
         (set d [| iter i; iter j; iter i |] (add (get d [| iter i; iter j; iter i |]) (tag i j))))
  in
  let llc = seq_all [ zero d; prod; tail ] in
  let expected =
    Array.init 36 ~f:(fun idx ->
        let a = idx / 12 and b = idx / 3 % 4 and cc = idx % 3 in
        if a = cc then Float.of_int (11 + (10 * a) + b) else 10.)
  in
  check_exec_refused ~label:"partial diagonal d[i, j, i]" ~name:"ep2834_partial_diag" ~shared_sym:i
    { d; out; llc; tail_syms; expected }

(* --- 4. High-level einsum reproducer (i=>ii, modeled on test_virtual_diagonal.ml) --- *)
let test_einsum_diagonal () =
  let named name (comp : Asgns.comp) : Asgns.comp =
    { comp with asgns = Asgns.Block_comment (name, comp.asgns) }
  in
  let build () =
    Tensor.unsafe_reinitialize ();
    (* Values 1..5 stay strictly clear of the zero initializer so even the first diagonal cell
       cannot pass by accident if its producer iteration were dropped. *)
    let input = TDSL.ndarray [| 1.; 2.; 3.; 4.; 5. |] ~label:[ "input" ] ~output_dims:[ 5 ] () in
    let%op diagonal = input ++ "i=>ii" in
    let%op consumer = diagonal + 10 in
    Train.set_materialized diagonal.value;
    (diagonal, consumer)
  in
  let run_arm name transform =
    let diag, out = build () in
    let ctx = Context.auto () in
    let ctx, routine =
      Context.compile
        ~lowered_transform:(fun o -> [ transform diag.value o ])
        ctx
        (named name (Train.forward out))
        Idx.Empty
    in
    let ctx = Context.set_values ctx diag.value (neg_prefill ~base:100. 25) in
    let ctx = Context.set_values ctx out.value (neg_prefill ~base:500. 25) in
    let ctx = Context.run ctx routine in
    Context.get_values ctx out.value
  in
  let expected =
    Array.init 25 ~f:(fun k ->
        let a = k / 5 and b = k % 5 in
        if a = b then Float.of_int (11 + a) else 10.)
  in
  let ref_vals = run_arm "ep2834_einsum_ref" (fun _ o -> o) in
  p_all2 "einsum i=>ii: unfused reference matches closed form" ref_vals expected ~f:Float.equal;
  let fuse_outcome = ref None in
  let cand_vals =
    run_arm "ep2834_einsum_cand" (fun target o ->
        let res = Sched.fuse_epilogue_result ~target o in
        fuse_outcome := Some res;
        match res with Ok fused -> fused | Error _ -> o)
  in
  p "einsum i=>ii: Fuse_epilogue refuses the materialized diagonal site"
    (match !fuse_outcome with
    | Some res -> refused_shared_any ~what:"einsum i=>ii" res
    | None -> false);
  p_all2 "einsum i=>ii: attempted fusion preserves every output cell" cand_vals ref_vals
    ~f:Float.equal

(* --- 5. Non-diagonal controls (2D Leaf, 2D After, 3D Leaf) --- *)
let test_non_diagonal_controls () =
  (* 2D Leaf: d[i, j] *)
  let dims2 = [| 3; 4 |] in
  let mk2 = node_factory ~first_id:2834300 ~dims:dims2 () in
  let d = mk2 "d_ctrl_2d" and out = mk2 "out_ctrl_2d" in
  let i = sym () and j = sym () in
  let tail_syms, tail = make_tail ~d ~out dims2 in
  let llc =
    seq_all
      [
        zero d;
        loop_n i 3
          (loop_n j 4 (set d [| iter i; iter j |] (add (get d [| iter i; iter j |]) (tag i j))));
        tail;
      ]
  in
  let expected2 = Array.init 12 ~f:(fun idx -> Float.of_int (11 + (10 * (idx / 4)) + (idx % 4))) in
  check_exec_admitted ~label:"control 2D leaf d[i, j]" ~name:"ep2834_ctrl_2d"
    { d; out; llc; tail_syms; expected = expected2 };
  (* 2D After: reduction k under i, j *)
  let d = mk2 "d_ctrl_after" and out = mk2 "out_ctrl_after" in
  let i = sym () and j = sym () and k = sym () in
  let tail_syms, tail = make_tail ~d ~out dims2 in
  let llc =
    seq_all
      [
        zero d;
        loop_n i 3
          (loop_n j 4
             (loop_n k 2
                (set d
                   [| iter i; iter j |]
                   (add (get d [| iter i; iter j |]) (add (tag i j) (tick k))))));
        tail;
      ]
  in
  let expected_after =
    Array.init 12 ~f:(fun idx ->
        let a = idx / 4 and b = idx % 4 in
        Float.of_int ((2 * (1 + (10 * a) + b)) + 3 + 10))
  in
  check_exec_admitted ~label:"control 2D after d[i, j]" ~name:"ep2834_ctrl_after"
    { d; out; llc; tail_syms; expected = expected_after };
  (* 3D Leaf: d[i, j, l] *)
  let dims3 = [| 3; 4; 3 |] in
  let mk3 = node_factory ~first_id:2834350 ~dims:dims3 () in
  let d = mk3 "d_ctrl_3d" and out = mk3 "out_ctrl_3d" in
  let i = sym () and j = sym () and l = sym () in
  let tail_syms, tail = make_tail ~d ~out dims3 in
  let llc =
    seq_all
      [
        zero d;
        loop_n i 3
          (loop_n j 4
             (loop_n l 3
                (set d
                   [| iter i; iter j; iter l |]
                   (add (get d [| iter i; iter j; iter l |]) (add (tag i j) (tick l))))));
        tail;
      ]
  in
  let expected3 =
    Array.init 36 ~f:(fun idx ->
        let a = idx / 12 and b = idx / 3 % 4 and cc = idx % 3 in
        Float.of_int (12 + (10 * a) + b + cc))
  in
  check_exec_admitted ~label:"control 3D leaf d[i, j, l]" ~name:"ep2834_ctrl_3d"
    { d; out; llc; tail_syms; expected = expected3 }

(* --- 6. Extent-1 exemption controls --- *)
let test_extent_one_controls () =
  (* 6a: d[u, j, u] with dims [| 1; 4; 1 |], u of extent 1 *)
  let dims_uju = [| 1; 4; 1 |] in
  let mk_uju = node_factory ~first_id:2834400 ~dims:dims_uju () in
  let d = mk_uju "d_uju" and out = mk_uju "out_uju" in
  let u = sym () and j = sym () in
  let tail_syms, tail = make_tail ~d ~out dims_uju in
  let llc =
    seq_all
      [
        zero d;
        loop_n u 1
          (loop_n j 4
             (set d
                [| iter u; iter j; iter u |]
                (add (get d [| iter u; iter j; iter u |]) (tick j))));
        tail;
      ]
  in
  let expected_uju = Array.init 4 ~f:(fun j -> Float.of_int (11 + j)) in
  check_exec_admitted ~label:"extent-1 shared d[u, j, u]" ~name:"ep2834_ext1_uju"
    { d; out; llc; tail_syms; expected = expected_uju };
  (* 6b: 1 x 1 diagonal d[u, u] *)
  let dims1 = [| 1; 1 |] in
  let mk1 = node_factory ~first_id:2834420 ~dims:dims1 () in
  let d = mk1 "d_1x1" and out = mk1 "out_1x1" in
  let u = sym () in
  let tail_syms, tail = make_tail ~d ~out dims1 in
  let llc =
    seq_all
      [
        zero d;
        loop_n u 1 (set d [| iter u; iter u |] (add (get d [| iter u; iter u |]) (tick u)));
        tail;
      ]
  in
  check_exec_admitted ~label:"extent-1 1x1 diagonal d[u, u]" ~name:"ep2834_ext1_1x1"
    { d; out; llc; tail_syms; expected = [| 11. |] };
  (* 6c: degenerate tile loop d[3*u + i, 4*u + j] with u of extent 1 *)
  let dims2 = [| 3; 4 |] in
  let mk2 = node_factory ~first_id:2834440 ~dims:dims2 () in
  let d = mk2 "d_degen_tile" and out = mk2 "out_degen_tile" in
  let u = sym () and i = sym () and j = sym () in
  let tail_syms, tail = make_tail ~d ~out dims2 in
  let idcs = [| aff [ (3, u); (1, i) ] 0; aff [ (4, u); (1, j) ] 0 |] in
  let llc =
    seq_all
      [
        zero d; loop_n u 1 (loop_n i 3 (loop_n j 4 (set d idcs (add (get d idcs) (tag i j))))); tail;
      ]
  in
  let expected2 = Array.init 12 ~f:(fun idx -> Float.of_int (11 + (10 * (idx / 4)) + (idx % 4))) in
  check_exec_admitted ~label:"extent-1 degenerate tile d[3u+i, 4u+j]" ~name:"ep2834_ext1_tile"
    { d; out; llc; tail_syms; expected = expected2 };
  (* 6d: equal-coefficient extent-1 term d[u + i, u + j] with u minted AFTER i and j so (1, i)
     precedes (1, u) in affine term order *)
  let d = mk2 "d_eq_coeff" and out = mk2 "out_eq_coeff" in
  let i = sym () and j = sym () and u = sym () in
  let tail_syms, tail = make_tail ~d ~out dims2 in
  let idcs = [| aff [ (1, i); (1, u) ] 0; aff [ (1, j); (1, u) ] 0 |] in
  let llc =
    seq_all
      [
        zero d; loop_n u 1 (loop_n i 3 (loop_n j 4 (set d idcs (add (get d idcs) (tag i j))))); tail;
      ]
  in
  check_exec_admitted ~label:"extent-1 equal-coeff d[u+i, u+j]" ~name:"ep2834_ext1_eqcoeff"
    { d; out; llc; tail_syms; expected = expected2 }

(* --- 7. Site 2 (Leaf) pad-guarded: shared block b refused, disjoint bi/bj admitted --- *)
let test_padded_leaf () =
  let dims = [| 3; 3 |] in
  let mk = node_factory ~first_id:2834500 ~dims () in
  let d = mk "d_pad_shared" and out = mk "out_pad_shared" in
  let b = sym () and ti = sym () and tj = sym () in
  let tail_syms, tail = make_tail ~d ~out dims in
  let r_idx = aff [ (2, b); (1, ti) ] 0 and c_idx = aff [ (2, b); (1, tj) ] 0 in
  let cell = [| r_idx; c_idx |] in
  let v = add (c 1.) (add (mul (c 10.) (embed_idx r_idx)) (embed_idx c_idx)) in
  let guarded_set =
    if_idx
      (lt (embed_idx r_idx) (ic 3))
      (if_idx (lt (embed_idx c_idx) (ic 3)) (set d cell (add (get d cell) v)))
  in
  let llc = seq_all [ zero d; loop_n b 2 (loop_n ti 2 (loop_n tj 2 guarded_set)); tail ] in
  let expected_shared =
    Array.init 9 ~f:(fun k ->
        let r = k / 3 and cc = k % 3 in
        if r / 2 = cc / 2 then Float.of_int (11 + (10 * r) + cc) else 10.)
  in
  check_exec_refused ~label:"padded leaf block-diagonal d[2b+ti, 2b+tj]" ~name:"ep2834_pad_shared"
    ~shared_sym:b
    { d; out; llc; tail_syms; expected = expected_shared };
  (* Disjoint padded control *)
  let d = mk "d_pad_ctrl" and out = mk "out_pad_ctrl" in
  let bi = sym () and bj = sym () and ti = sym () and tj = sym () in
  let tail_syms, tail = make_tail ~d ~out dims in
  let r_idx = aff [ (2, bi); (1, ti) ] 0 and c_idx = aff [ (2, bj); (1, tj) ] 0 in
  let cell = [| r_idx; c_idx |] in
  let v = add (c 1.) (add (mul (c 10.) (embed_idx r_idx)) (embed_idx c_idx)) in
  let guarded_set =
    if_idx
      (lt (embed_idx r_idx) (ic 3))
      (if_idx (lt (embed_idx c_idx) (ic 3)) (set d cell (add (get d cell) v)))
  in
  let llc =
    seq_all [ zero d; loop_n bi 2 (loop_n bj 2 (loop_n ti 2 (loop_n tj 2 guarded_set))); tail ]
  in
  let expected_ctrl = Array.init 9 ~f:(fun k -> Float.of_int (11 + (10 * (k / 3)) + (k % 3))) in
  check_exec_admitted ~label:"padded leaf control d[2bi+ti, 2bj+tj]" ~name:"ep2834_pad_ctrl"
    { d; out; llc; tail_syms; expected = expected_ctrl }

(* --- 8 & 9. Site 1 (fragment store-back, unguarded & pad-guarded) and Site 1b (whole-K Tile_mma)
   via Ll_test.interpret, following epilogue_fusion_loop_dependence.ml --- *)
let interpreted ~acc ~out ~inputs llc =
  let n_elems = Tn.num_elems out in
  let memory =
    interp_memory
      ((acc, neg_prefill ~base:100. n_elems) :: (out, neg_prefill ~base:500. n_elems) :: inputs)
  in
  interpret memory (scalar_fallbacks llc);
  Array.copy (Hashtbl.find_exn memory out)

let test_fragment_sites () =
  let mk_frag_case ~first_id ~dims ~guarded ~shared_block tag =
    let mk = node_factory ~first_id ~dims () in
    let acc = mk ("acc_" ^ tag) and out = mk ("out_" ^ tag) in
    let frag = mk ~dims:[| 2; 2 |] ("frag_" ^ tag) in
    let bi = sym () in
    let bj = if shared_block then bi else sym () in
    let tf_i = sym () and tf_j = sym () and ti = sym () and tj = sym () and lane = sym () in
    let r_idx = aff [ (2, bi); (1, ti) ] 0 and c_idx = aff [ (2, bj); (1, tj) ] 0 in
    let fill =
      loop_n tf_i 2
        (loop_n tf_j 2
           (set frag
              [| iter tf_i; iter tf_j |]
              (add (c 1.)
                 (add
                    (mul (c 10.) (embed_idx (aff [ (2, bi); (1, tf_i) ] 0)))
                    (embed_idx (aff [ (2, bj); (1, tf_j) ] 0))))))
    in
    let store_leaf = set acc [| r_idx; c_idx |] (get frag [| iter ti; iter tj |]) in
    let store_body =
      if guarded then
        if_idx
          (lt (embed_idx r_idx) (ic dims.(0)))
          (if_idx (lt (embed_idx c_idx) (ic dims.(1))) store_leaf)
      else store_leaf
    in
    let store = lane_loop ~lane (loop_n ti 2 (loop_n tj 2 store_body)) in
    let block_body = seq fill store in
    let nest =
      if shared_block then loop_n bi 2 block_body else loop_n bi 2 (loop_n bj 2 block_body)
    in
    let tail_syms, tail = make_tail ~d:acc ~out dims in
    let llc = seq_all [ zero acc; nest; tail ] in
    List.iter [ acc; out; frag ] ~f:materialize;
    let o = optimize ~name:("ep2834_frag_" ^ tag) (scalar_fallbacks llc) in
    let opt =
      {
        o with
        LL.llc;
        simdgroup_fragments =
          (if guarded then Set.empty (module Tn) else Set.singleton (module Tn) frag);
        masked_fragments =
          (if guarded then Set.singleton (module Tn) frag else Set.empty (module Tn));
      }
    in
    (opt, acc, out, bi, tail_syms)
  in
  (* 8a: Unguarded fragment store-back *)
  let opt, acc, out, b, _ =
    mk_frag_case ~first_id:2834600 ~dims:[| 4; 4 |] ~guarded:false ~shared_block:true "un_shared"
  in
  let res = Sched.fuse_epilogue_result ~target:acc opt in
  p "fragment unguarded block-diagonal: refused naming shared block symbol"
    (refused_shared ~what:"fragment unguarded" ~sym_ident:(Idx.symbol_ident b) res);
  let cand_llc = match res with Ok f -> f.LL.llc | Error _ -> opt.LL.llc in
  p_all2 "fragment unguarded block-diagonal: attempted fusion preserves values"
    (interpreted ~acc ~out ~inputs:[] cand_llc)
    (interpreted ~acc ~out ~inputs:[] opt.LL.llc)
    ~f:Float.equal;
  let opt, acc, out, _, tail_syms =
    mk_frag_case ~first_id:2834620 ~dims:[| 4; 4 |] ~guarded:false ~shared_block:false "un_ctrl"
  in
  (match Sched.fuse_epilogue_result ~target:acc opt with
  | Error msg ->
      Stdio.eprintf "fragment unguarded control: %s (not part of the golden)\n%!" msg;
      p "fragment unguarded control: Fuse_epilogue admits the site" false
  | Ok fused ->
      p_none "fragment unguarded control: removes every original tail loop" tail_syms ~f:(fun s ->
          binds_loop s fused.LL.llc);
      p "fragment unguarded control: preserves the output store"
        (count_stmt fused.LL.llc ~f:(sets_of out) = 1);
      p_all2 "fragment unguarded control: fused values equal unfused"
        (interpreted ~acc ~out ~inputs:[] fused.LL.llc)
        (interpreted ~acc ~out ~inputs:[] opt.LL.llc)
        ~f:Float.equal);
  (* 8b: Pad-guarded fragment store-back *)
  let opt, acc, out, b, _ =
    mk_frag_case ~first_id:2834640 ~dims:[| 3; 3 |] ~guarded:true ~shared_block:true "pad_shared"
  in
  let res = Sched.fuse_epilogue_result ~target:acc opt in
  p "fragment pad-guarded block-diagonal: refused naming shared block symbol"
    (refused_shared ~what:"fragment pad-guarded" ~sym_ident:(Idx.symbol_ident b) res);
  let cand_llc = match res with Ok f -> f.LL.llc | Error _ -> opt.LL.llc in
  p_all2 "fragment pad-guarded block-diagonal: attempted fusion preserves values"
    (interpreted ~acc ~out ~inputs:[] cand_llc)
    (interpreted ~acc ~out ~inputs:[] opt.LL.llc)
    ~f:Float.equal;
  let opt, acc, out, _, tail_syms =
    mk_frag_case ~first_id:2834660 ~dims:[| 3; 3 |] ~guarded:true ~shared_block:false "pad_ctrl"
  in
  match Sched.fuse_epilogue_result ~target:acc opt with
  | Error msg ->
      Stdio.eprintf "fragment pad-guarded control: %s (not part of the golden)\n%!" msg;
      p "fragment pad-guarded control: Fuse_epilogue admits the site" false
  | Ok fused ->
      p_none "fragment pad-guarded control: removes every original tail loop" tail_syms ~f:(fun s ->
          binds_loop s fused.LL.llc);
      p "fragment pad-guarded control: preserves the output store"
        (count_stmt fused.LL.llc ~f:(sets_of out) = 1);
      p_all2 "fragment pad-guarded control: fused values equal unfused"
        (interpreted ~acc ~out ~inputs:[] fused.LL.llc)
        (interpreted ~acc ~out ~inputs:[] opt.LL.llc)
        ~f:Float.equal

let test_wholek_site () =
  let mk_wholek_case ~first_id ~shared_block tag =
    let dims = [| 4; 4 |] in
    let mk = node_factory ~first_id ~dims () in
    let acc = mk ("acc_wk_" ^ tag) and out = mk ("out_wk_" ^ tag) in
    let ma = mk ~dims:[| 4; 2 |] ("ma_wk_" ^ tag) and mb = mk ~dims:[| 2; 4 |] ("mb_wk_" ^ tag) in
    let bi = sym () in
    let bj = if shared_block then bi else sym () in
    let lane = sym () and fi = sym () and fj = sym () and fk = sym () in
    let r_idx = aff [ (2, bi); (1, fi) ] 0 and c_idx = aff [ (2, bj); (1, fj) ] 0 in
    let cell = [| r_idx; c_idx |] in
    let fallback =
      loop_n fi 2
        (loop_n fj 2
           (loop_n fk 2
              (set acc cell
                 (add (get acc cell)
                    (mul (get ma [| r_idx; iter fk |]) (get mb [| iter fk; c_idx |]))))))
    in
    let block =
      tile_mma ~m:2 ~n:2 ~k:2 ~lane
        ~d:(acc, [| aff [ (2, bi) ] 0; aff [ (2, bj) ] 0 |])
        ~a:(ma, [| aff [ (2, bi) ] 0; fixed 0 |])
        ~b:(mb, [| fixed 0; aff [ (2, bj) ] 0 |])
        fallback
    in
    let nest =
      if shared_block then loop_n bi 2 (lane_loop ~lane block)
      else loop_n bi 2 (loop_n bj 2 (lane_loop ~lane block))
    in
    let tail_syms, tail = make_tail ~d:acc ~out dims in
    let llc = seq_all [ zero acc; nest; tail ] in
    List.iter [ acc; out; ma; mb ] ~f:materialize;
    let o = optimize ~name:("ep2834_wk_" ^ tag) (scalar_fallbacks llc) in
    let opt = { o with LL.llc } in
    let inputs =
      [
        (ma, Array.init 8 ~f:(fun k -> Float.of_int (k + 1)));
        (mb, Array.init 8 ~f:(fun k -> Float.of_int ((2 * k) + 1)));
      ]
    in
    (opt, acc, out, bi, tail_syms, inputs)
  in
  let opt, acc, out, b, _, inputs = mk_wholek_case ~first_id:2834700 ~shared_block:true "shared" in
  let res, minted =
    Idx.discarding_symbols (fun () ->
        let (Idx.Symbol s0) = Idx.get_symbol () in
        let res = Sched.fuse_epilogue_result ~target:acc opt in
        let (Idx.Symbol s1) = Idx.get_symbol () in
        (res, s1 - s0 - 1))
  in
  p "whole-K block-diagonal: refused naming shared block symbol"
    (refused_shared ~what:"whole-K block-diagonal" ~sym_ident:(Idx.symbol_ident b) res);
  p "whole-K block-diagonal: cover refusal mints no symbols" (minted = 0);
  let cand_llc = match res with Ok f -> f.LL.llc | Error _ -> opt.LL.llc in
  p_all2 "whole-K block-diagonal: attempted fusion preserves values"
    (interpreted ~acc ~out ~inputs cand_llc)
    (interpreted ~acc ~out ~inputs opt.LL.llc)
    ~f:Float.equal;
  let opt, acc, out, _, tail_syms, inputs =
    mk_wholek_case ~first_id:2834720 ~shared_block:false "ctrl"
  in
  match Sched.fuse_epilogue_result ~target:acc opt with
  | Error msg ->
      Stdio.eprintf "whole-K control: %s (not part of the golden)\n%!" msg;
      p "whole-K control: Fuse_epilogue admits the site" false
  | Ok fused ->
      p_none "whole-K control: removes every original tail loop" tail_syms ~f:(fun s ->
          binds_loop s fused.LL.llc);
      p "whole-K control: preserves the output store" (count_stmt fused.LL.llc ~f:(sets_of out) = 1);
      p_all2 "whole-K control: fused values equal unfused"
        (interpreted ~acc ~out ~inputs fused.LL.llc)
        (interpreted ~acc ~out ~inputs opt.LL.llc)
        ~f:Float.equal

let () =
  test_plain_leaf_diagonal ();
  test_plain_after_diagonal ();
  test_partial_diagonal ();
  test_einsum_diagonal ();
  test_non_diagonal_controls ();
  test_extent_one_controls ();
  test_padded_leaf ();
  test_fragment_sites ();
  test_wholek_site ();
  Stdio.printf "epilogue_fusion_diagonal: done\n"
