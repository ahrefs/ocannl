(* gh-ocannl-2644: Lowered_nests.unfold can receive hand-built IR. An index-rank mismatch must leave
   the read intact in both the counting and substitution passes. gh-ocannl-2731: Assignments
   lowering canonicalizes scalar projections before the attention rewrites inspect their
   definitions. *)

open Base
open Ll_builders
open Verdict.Claims
module LN = Ir.Lowered_nests
module Asgns = Ir.Assignments
module Online_softmax = Ir.Online_softmax

let mk = node_factory ~first_id:26440 ~dims:[||] ()

let with_softmax_gates ~on ~block ~bwd f =
  Online_softmax.set_enabled (Some on);
  Online_softmax.set_block (Some block);
  Online_softmax.set_backward_enabled (Some bwd);
  Exn.protect ~f ~finally:(fun () ->
      Online_softmax.set_enabled None;
      Online_softmax.set_block None;
      Online_softmax.set_backward_enabled None)

let scan_binders (llc : LL.t) =
  List.filter (LL.write_demand llc).binders ~f:(fun (b : LL.Access_fold.binder) ->
      Option.is_none b.axis)

let is_written tn (llc : LL.t) = List.mem (LL.write_demand llc).written tn ~equal:Tn.equal

let has_write_with_idcs tn expected_idcs (llc : LL.t) =
  let expected = Idx.Index_vec.of_array expected_idcs in
  List.exists (LL.flat_lines [ llc ]) ~f:(fun stmt ->
      match LN.nest_of stmt with
      | Some n -> Tn.equal n.tn tn && Idx.Index_vec.equal n.idcs expected
      | None -> false)

let has_read_with_idcs tn expected_idcs (llc : LL.t) =
  let expected = Idx.Index_vec.of_array expected_idcs in
  List.exists (LL.affine_accesses llc) ~f:(fun (a : Tn.t Ir.Affine.access) ->
      (not a.a_write) && Tn.equal a.a_tn tn && Idx.Index_vec.equal a.a_map expected)

let uses_unfolded_scale raw_scale llc =
  let input = get raw_scale [||] in
  let doubled = add input input in
  let open LL.Access_fold in
  let scalar ctx found value =
    Continue (found || ((not (List.is_empty ctx.loops)) && LL.equal_scalar_t value doubled))
  in
  fold ~policy:structural ~hooks:{ (hooks ()) with scalar } ~init:false llc

let has_nest_writing_and_reading ~target ~read_tn ~read_idcs (llc : LL.t) =
  List.exists (LL.flat_lines [ llc ]) ~f:(fun stmt ->
      match LN.nest_of stmt with
      | Some n when Tn.equal n.tn target -> has_read_with_idcs read_tn read_idcs stmt
      | _ -> false)

let debug_info spec : Idx.projections_debug = { spec; derived_for = Sexp.Atom spec; trace = [] }

let projections ~components ~lhs_dims ~rhs_dims ~project_lhs ~project_rhs spec =
  lazy
    Idx.
      {
        components;
        lhs_dims;
        rhs_dims;
        project_lhs;
        project_rhs;
        extent_syms = [];
        debug_info = debug_info spec;
      }

let accum_leaf ~accum ~lhs ~rhs ~components ~lhs_dims ~rhs_dims ~project_lhs ~project_rhs spec =
  let projections = projections ~components ~lhs_dims ~rhs_dims ~project_lhs ~project_rhs spec in
  Asgns.Leaf
    (Accum_op { initialize_neutral = false; accum; lhs; rhs; projections; projections_debug = spec })

let fetch_const tn c dims =
  Asgns.Leaf (Fetch { array = tn; fetch_op = Constant c; dims = lazy dims })

let seq_all stmts = List.fold stmts ~init:Asgns.Noop ~f:(fun acc s -> Asgns.Seq (acc, s))

(* {1 Leg 1: direct Lowered_nests.unfold} *)

let () =
  let raw_s = mk "lnur_raw_s" in
  let compound_s = mk "lnur_compound_s" in
  let leaf_s = mk "lnur_leaf_s" in
  let raw_v = mk ~dims:[| 4 |] "lnur_raw_v" in
  let vec = mk ~dims:[| 4 |] "lnur_vec" in
  let i = sym () in
  let j = sym () in
  let compound_rhs = add (get raw_s [||]) (c 0.5) in
  let leaf_rhs = LL.Constant_bits 42L in
  let llc =
    LL.unflat_lines
      [
        set compound_s [||] compound_rhs;
        set leaf_s [||] leaf_rhs;
        loop_n i 4 (set_at vec (iter i) (add (get raw_v [| iter i |]) (c 1.)));
      ]
  in
  let rt = LN.routine_of llc in
  let before = Array.length rt.stmts in
  (* 1a: rank-0 compound definition written at [||], read at [| Fixed_idx 0 |]. *)
  let read_s_fixed = get compound_s [| fixed 0 |] in
  p "rank-0 compound node read at [| Fixed_idx 0 |] declines unfolding cleanly"
    (match LN.unfold rt ~stop:[] ~before read_s_fixed with
    | Some { bindings = []; expr; defs = [] } -> LL.equal_scalar_t expr read_s_fixed
    | _ -> false);
  (* 1b: rank-0 leaf-scalar definition (skips [count], enters [go]'s [instantiate_nest] only). *)
  let read_leaf_fixed = get leaf_s [| fixed 0 |] in
  p "rank-0 leaf-scalar node read at [| Fixed_idx 0 |] declines unfolding cleanly"
    (match LN.unfold rt ~stop:[] ~before read_leaf_fixed with
    | Some { bindings = []; expr; defs = [] } -> LL.equal_scalar_t expr read_leaf_fixed
    | _ -> false);
  (* 1c: shared (refcount 2) rank-0 compound read at [| Fixed_idx 0 |]. *)
  let read_s_twice = add read_s_fixed read_s_fixed in
  p "shared rank-0 compound node read twice at [| Fixed_idx 0 |] declines cleanly"
    (match LN.unfold rt ~stop:[] ~before read_s_twice with
    | Some { bindings = []; expr; defs = [] } -> LL.equal_scalar_t expr read_s_twice
    | _ -> false);
  (* 1d: positive control — matching rank-0 read at [||] still unfolds. *)
  p "rank-0 compound node read at matching [||] unfolds its definition"
    (match LN.unfold rt ~stop:[] ~before (get compound_s [||]) with
    | Some { bindings = []; expr; defs = [ 0 ] } -> LL.equal_scalar_t expr compound_rhs
    | _ -> false);
  (* 1e: non-zero rank mismatch (1D definition read with 2 indices). *)
  let read_vec_2d = get vec [| iter j; fixed 0 |] in
  p "1D node read with 2D subscripts declines unfolding cleanly"
    (match LN.unfold rt ~stop:[] ~before read_vec_2d with
    | Some { bindings = []; expr; defs = [] } -> LL.equal_scalar_t expr read_vec_2d
    | _ -> false);
  (* 1f (gh-ocannl-2871): a blocked [Round_read] inside a definition aborts the whole unfold instead
     of falling back to an untouched [Get] with leaked [defs]/[bindings], and stays linear on a
     shared diamond. *)
  let a = mk "lnur_rr_a"
  and b = mk "lnur_rr_b"
  and shared_c = mk "lnur_rr_c"
  and x_meta = mk "lnur_rr_x"
  and x_shared = mk "lnur_rr_x_shared" in
  let rr_b = LL.Round_read (LL.Read_get (b, Idx.Index_vec.empty), Ops.half) in
  let llc_meta =
    LL.unflat_lines
      [
        set a [||] (c 1.);
        set b [||] (c 2.);
        set shared_c [||] (add (get raw_s [||]) (get raw_s [||]));
        set x_meta [||] (add (get a [||]) rr_b);
        set x_shared [||] (add (add (get shared_c [||]) (get shared_c [||])) rr_b);
      ]
  in
  let rt_meta = LN.routine_of llc_meta in
  let before_meta = Array.length rt_meta.stmts in
  p "blocked Round_read inside a definition aborts unfold without leaking defs"
    (Option.is_none (LN.unfold rt_meta ~stop:[] ~before:before_meta (get x_meta [||])));
  p "blocked Round_read after a shared compound operand aborts unfold without leaking bindings"
    (Option.is_none (LN.unfold rt_meta ~stop:[] ~before:before_meta (get x_shared [||])));
  p "Round_read over a stop node still unfolds surrounding definitions cleanly"
    (match LN.unfold rt_meta ~stop:[ b ] ~before:before_meta (get x_meta [||]) with
    | Some { bindings = []; expr; defs } ->
        LL.equal_scalar_t expr (add (c 1.) rr_b) && List.equal Int.equal defs [ 0; 3 ]
    | _ -> false);
  (* Diamond of depth 30: [x_0 = 1], [x_i = (x_{i-1} + x_{i-1}) + round16(b)] with [b = 2].
     Re-entering failed branches would take O(2^30) steps; aborting on first block is O(30). *)
  let depth = 30 in
  let b_diam = mk "lnur_diam_b" in
  let xs = Array.init (depth + 1) ~f:(fun k -> mk ("lnur_diam_x" ^ Int.to_string k)) in
  let diam_stmts =
    set b_diam [||] (c 2.)
    :: set xs.(0) [||] (c 1.)
    :: List.init depth ~f:(fun k ->
        let prev = get xs.(k) [||] in
        set
          xs.(k + 1)
          [||]
          (add (add prev prev)
             (LL.Round_read (LL.Read_get (b_diam, Idx.Index_vec.empty), Ops.half))))
  in
  let rt_diam = LN.routine_of (LL.unflat_lines diam_stmts) in
  p "blocked Round_read on a depth-30 shared diamond aborts cleanly in linear time"
    (Option.is_none
       (LN.unfold rt_diam ~stop:[] ~before:(Array.length rt_diam.stmts) (get xs.(depth) [||])))

(* The two scalar projection spellings address the same cell. Its buffer rank determines which
   spelling downstream IR consumers see. *)
let () =
  let scalar = mk "lnur_scalar" and singleton = mk ~dims:[| 1 |] "lnur_singleton" in
  let copy lhs rhs lhs_idcs rhs_idcs =
    accum_leaf ~accum:Ops.Arg2 ~lhs
      ~rhs:(Unop { op = Ops.Identity; rhs = Node rhs })
      ~components:[||] ~lhs_dims:(Ir.Tnode.dims_array lhs)
      ~rhs_dims:[| Ir.Tnode.dims_array rhs |]
      ~project_lhs:lhs_idcs ~project_rhs:[| rhs_idcs |] "scalar_copy"
  in
  let raw =
    Asgns.to_low_level
      (seq_all
         [ copy scalar singleton [| fixed 0 |] [||]; copy singleton scalar [||] [| fixed 0 |] ])
  in
  p "rank-0 scalar write uses []" (has_write_with_idcs scalar [||] raw);
  p "rank-0 scalar read uses []" (has_read_with_idcs scalar [||] raw);
  p "singleton write and read both use [0]"
    (has_write_with_idcs singleton [| fixed 0 |] raw
    && has_read_with_idcs singleton [| fixed 0 |] raw);
  p_all "every lowered copy access has the rank of its buffer" (LL.affine_accesses raw) ~f:(fun a ->
      Idx.Index_vec.length a.a_map = Array.length (Ir.Tnode.dims_array a.a_tn));
  p "a nonzero subscript on a rank-0 node still raises the indexing mismatch"
    (match Asgns.to_low_level (copy singleton scalar [||] [| fixed 1 |]) with
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"indexing mismatch for"
    | _ -> false);
  let bits = (node_factory ~prec:Ops.uint4x32 ~first_id:27310 ~dims:[||] ()) "lnur_bits" in
  let packed ?placements lhs project_lhs =
    let projections =
      projections ~components:[||] ~lhs_dims:(Tn.dims_array lhs) ~rhs_dims:[| [||] |] ~project_lhs
        ~project_rhs:[| [| fixed 0 |] |]
        "scalar_packed"
    in
    Asgns.to_low_level ?placements
      (Leaf
         (Set_vec_unop
            {
              op = Ops.Uint4x32_to_prec_uniform;
              lhs;
              rhs = Merge_buffer bits;
              projections;
              projections_debug = "scalar_packed";
            }))
  in
  p "rank-0 packed store and merge-buffer read both use []"
    (match packed scalar [| fixed 0 |] with
    | LL.Set_from_vec { tn; idcs; length = 1; arg = Get_merge_buffer (src, src_idcs), _; _ } ->
        Tn.equal tn scalar && Tn.equal src bits && Idx.Index_vec.is_empty idcs
        && Idx.Index_vec.is_empty src_idcs
    | _ -> false);
  let parent = mk ~dims:[| 3; 1 |] "lnur_parent" in
  let batch_idx, _ = Idx.get_static_symbol ~static_range:3 Idx.Empty in
  let alias plc view parent =
    match
      Tn.Placements.propose_alias plc view ~parent ~batch_idx ~provenance:(Site "99:test-setup")
    with
    | Ok p -> p
    | Error _ -> failwith "alias refused"
  in
  let placements = alias Tn.Placements.empty singleton parent in
  p "empty packed projection on a singleton slice writes parent[batch, 0]"
    (match packed ~placements singleton [||] with
    | LL.Set_from_vec { tn; idcs; length = 1; _ } -> (
        match Idx.Index_vec.to_list idcs with
        | [ Idx.Iterator i; Idx.Fixed_idx 0 ] ->
            Tn.equal tn parent && Idx.equal_symbol i batch_idx.static_symbol
        | _ -> false)
    | _ -> false);
  (* gh-ocannl-2768: scalar [set] and [get] conform at the view too, for both spellings: the empty
     projection on the [1] view, and [0] on a rank-0 view of a [3] parent. *)
  let scalar_view = mk "lnur_scalar_view" and vector_parent = mk ~dims:[| 3 |] "lnur_vec_parent" in
  let placements = alias placements scalar_view vector_parent in
  let b = iter batch_idx.static_symbol in
  let through_views =
    Asgns.to_low_level ~placements
      (seq_all
         [
           copy singleton scalar [||] [||];
           copy scalar singleton [||] [||];
           copy scalar_view scalar [| fixed 0 |] [||];
           copy scalar scalar_view [||] [| fixed 0 |];
         ])
  in
  p "empty get/set projections on a singleton slice address parent[batch, 0]"
    (has_write_with_idcs parent [| b; fixed 0 |] through_views
    && has_read_with_idcs parent [| b; fixed 0 |] through_views);
  p "[0] get/set projections on a rank-0 slice address parent[batch]"
    (has_write_with_idcs vector_parent [| b |] through_views
    && has_read_with_idcs vector_parent [| b |] through_views);
  p "no lowered access names a slice view itself"
    (Option.is_none
       (LL.slice_alias_violation ~alias_of:(Tn.Placements.alias_of_open placements) through_views))

(* {1 Legs 2 & 3: Assignments.to_low_level -> Online_softmax.rewrite} *)

type bwd_mode = No_bwd | Valid_d | Scale_d

type attention_handles = {
  scale : Tn.t;
  raw_scale : Tn.t;
  sr : Tn.t;
  dp : Tn.t;
  eg : Tn.t;
  lg : Tn.t;
  asgns : Asgns.t;
}

let build_attention_asgns ~(bwd : bwd_mode) () =
  let seq = 4 and dk = 2 and dv = 2 in
  let raw_scale = mk "lnur_raw_scale" in
  let scale = mk "lnur_scale" in
  let q = mk ~dims:[| seq; dk |] "lnur_q" in
  let k = mk ~dims:[| seq; dk |] "lnur_k" in
  let v = mk ~dims:[| seq; dv |] "lnur_v" in
  let sr = mk ~dims:[| seq; seq |] "lnur_sr" in
  let x = mk ~dims:[| seq; seq |] "lnur_x" in
  let m = mk ~dims:[| seq |] "lnur_m" in
  let n = mk ~dims:[| seq; seq |] "lnur_n" in
  let e = mk ~dims:[| seq; seq |] "lnur_e" in
  let l = mk ~dims:[| seq |] "lnur_l" in
  let prob = mk ~dims:[| seq; seq |] "lnur_p" in
  let o = mk ~dims:[| seq; dv |] "lnur_o" in
  let dp = mk ~dims:[| seq; seq |] "lnur_dp" in
  let eg = mk ~dims:[| seq; seq |] "lnur_eg" in
  let lg = mk ~dims:[| seq |] "lnur_lg" in
  let r_sr = sym () and t_sr = sym () and d_sr = sym () in
  let r_x = sym () and t_x = sym () in
  let r_m = sym () and t_m = sym () in
  let r_n = sym () and t_n = sym () in
  let r_e = sym () and t_e = sym () in
  let r_l = sym () and t_l = sym () in
  let r_p = sym () and t_p = sym () in
  let r_o = sym () and c_o = sym () and t_o = sym () in
  let base_stmts =
    [
      (* Rank-0 non-constant pointwise writer at [||]. *)
      accum_leaf ~accum:Ops.Arg2 ~lhs:scale
        ~rhs:(Binop { op = Ops.Add; rhs1 = Node raw_scale; rhs2 = Node raw_scale })
        ~components:[||] ~lhs_dims:[||] ~rhs_dims:[| [||]; [||] |] ~project_lhs:[||]
        ~project_rhs:[| [||]; [||] |] "scale_def";
      (* Score reduction: sr[r, t] += q[r, d] * k[t, d]. *)
      fetch_const sr 0. [| seq; seq |];
      accum_leaf ~accum:Ops.Add ~lhs:sr
        ~rhs:(Binop { op = Ops.Mul; rhs1 = Node q; rhs2 = Node k })
        ~components:[| [ (seq, r_sr) ]; [ (seq, t_sr) ]; [ (dk, d_sr) ] |]
        ~lhs_dims:[| seq; seq |]
        ~rhs_dims:[| [| seq; dk |]; [| seq; dk |] |]
        ~project_lhs:[| iter r_sr; iter t_sr |]
        ~project_rhs:[| [| iter r_sr; iter d_sr |]; [| iter t_sr; iter d_sr |] |]
        "sr_accum";
      (* Score scale: reads rank-0 [scale] at [| Fixed_idx 0 |], admitted by Assignments.ml. *)
      accum_leaf ~accum:Ops.Arg2 ~lhs:x
        ~rhs:(Binop { op = Ops.Mul; rhs1 = Node sr; rhs2 = Node scale })
        ~components:[| [ (seq, r_x) ]; [ (seq, t_x) ] |]
        ~lhs_dims:[| seq; seq |]
        ~rhs_dims:[| [| seq; seq |]; [||] |]
        ~project_lhs:[| iter r_x; iter t_x |]
        ~project_rhs:[| [| iter r_x; iter t_x |]; [| fixed 0 |] |]
        "x_scaled";
      (* Softmax normalizer chain: m, n, e, l. *)
      fetch_const m Float.neg_infinity [| seq |];
      accum_leaf ~accum:Ops.Max ~lhs:m
        ~rhs:(Unop { op = Ops.Identity; rhs = Node x })
        ~components:[| [ (seq, r_m) ]; [ (seq, t_m) ] |]
        ~lhs_dims:[| seq |]
        ~rhs_dims:[| [| seq; seq |] |]
        ~project_lhs:[| iter r_m |]
        ~project_rhs:[| [| iter r_m; iter t_m |] |]
        "m_max";
      accum_leaf ~accum:Ops.Arg2 ~lhs:n
        ~rhs:(Binop { op = Ops.Sub; rhs1 = Node x; rhs2 = Node m })
        ~components:[| [ (seq, r_n) ]; [ (seq, t_n) ] |]
        ~lhs_dims:[| seq; seq |]
        ~rhs_dims:[| [| seq; seq |]; [| seq |] |]
        ~project_lhs:[| iter r_n; iter t_n |]
        ~project_rhs:[| [| iter r_n; iter t_n |]; [| iter r_n |] |]
        "n_sub";
      accum_leaf ~accum:Ops.Arg2 ~lhs:e
        ~rhs:(Unop { op = Ops.Exp; rhs = Node n })
        ~components:[| [ (seq, r_e) ]; [ (seq, t_e) ] |]
        ~lhs_dims:[| seq; seq |]
        ~rhs_dims:[| [| seq; seq |] |]
        ~project_lhs:[| iter r_e; iter t_e |]
        ~project_rhs:[| [| iter r_e; iter t_e |] |]
        "e_exp";
      fetch_const l 0. [| seq |];
      accum_leaf ~accum:Ops.Add ~lhs:l
        ~rhs:(Unop { op = Ops.Identity; rhs = Node e })
        ~components:[| [ (seq, r_l) ]; [ (seq, t_l) ] |]
        ~lhs_dims:[| seq |]
        ~rhs_dims:[| [| seq; seq |] |]
        ~project_lhs:[| iter r_l |]
        ~project_rhs:[| [| iter r_l; iter t_l |] |]
        "l_sum";
      (* Probabilities and value pass: p = e / l; o += p * v. *)
      accum_leaf ~accum:Ops.Arg2 ~lhs:prob
        ~rhs:(Binop { op = Ops.Div; rhs1 = Node e; rhs2 = Node l })
        ~components:[| [ (seq, r_p) ]; [ (seq, t_p) ] |]
        ~lhs_dims:[| seq; seq |]
        ~rhs_dims:[| [| seq; seq |]; [| seq |] |]
        ~project_lhs:[| iter r_p; iter t_p |]
        ~project_rhs:[| [| iter r_p; iter t_p |]; [| iter r_p |] |]
        "p_div";
      fetch_const o 0. [| seq; dv |];
      accum_leaf ~accum:Ops.Add ~lhs:o
        ~rhs:(Binop { op = Ops.Mul; rhs1 = Node prob; rhs2 = Node v })
        ~components:[| [ (seq, r_o) ]; [ (dv, c_o) ]; [ (seq, t_o) ] |]
        ~lhs_dims:[| seq; dv |]
        ~rhs_dims:[| [| seq; seq |]; [| seq; dv |] |]
        ~project_lhs:[| iter r_o; iter c_o |]
        ~project_rhs:[| [| iter r_o; iter t_o |]; [| iter t_o; iter c_o |] |]
        "o_accum";
    ]
  in
  let extra_bwd =
    match bwd with
    | No_bwd -> []
    | Valid_d | Scale_d ->
        let d_o = mk ~dims:[| seq; dv |] "lnur_do" in
        let vg = mk ~dims:[| seq; dv |] "lnur_vg" in
        let ng = mk ~dims:[| seq; seq |] "lnur_ng" in
        let qg = mk ~dims:[| seq; dk |] "lnur_qg" in
        let kg = mk ~dims:[| seq; dk |] "lnur_kg" in
        let r_a = sym () and t_a = sym () and c_a = sym () in
        let r_b = sym () and t_b = sym () and c_b = sym () in
        let r_c1 = sym () and t_c1 = sym () in
        let r_d = sym () and t_d = sym () in
        let r_c2 = sym () and t_c2 = sym () in
        let r_e = sym () and t_e = sym () in
        let r_k = sym () and t_k = sym () and d_k = sym () in
        let r_l = sym () and t_l = sym () and d_l = sym () in
        let d_stmts =
          match bwd with
          | Valid_d ->
              let neg1 = mk ~dims:[| 1 |] "lnur_neg1" in
              let two = mk ~dims:[| 1 |] "lnur_two" in
              let neg_e = mk ~dims:[| seq; seq |] "lnur_neg_e" in
              let l2 = mk ~dims:[| seq |] "lnur_l2" in
              let u = mk ~dims:[| seq; seq |] "lnur_u" in
              let r_ne = sym () and t_ne = sym () in
              let r_l2 = sym () in
              let r_u = sym () and t_u = sym () in
              [
                fetch_const neg1 (-1.) [| 1 |];
                fetch_const two 2. [| 1 |];
                accum_leaf ~accum:Ops.Arg2 ~lhs:neg_e
                  ~rhs:(Binop { op = Ops.Mul; rhs1 = Node neg1; rhs2 = Node e })
                  ~components:[| [ (seq, r_ne) ]; [ (seq, t_ne) ] |]
                  ~lhs_dims:[| seq; seq |]
                  ~rhs_dims:[| [| 1 |]; [| seq; seq |] |]
                  ~project_lhs:[| iter r_ne; iter t_ne |]
                  ~project_rhs:[| [| fixed 0 |]; [| iter r_ne; iter t_ne |] |]
                  "bwd_neg_e";
                accum_leaf ~accum:Ops.Arg2 ~lhs:l2
                  ~rhs:(Binop { op = Ops.ToPowOf; rhs1 = Node l; rhs2 = Node two })
                  ~components:[| [ (seq, r_l2) ] |]
                  ~lhs_dims:[| seq |] ~rhs_dims:[| [| seq |]; [| 1 |] |]
                  ~project_lhs:[| iter r_l2 |]
                  ~project_rhs:[| [| iter r_l2 |]; [| fixed 0 |] |]
                  "bwd_l2";
                accum_leaf ~accum:Ops.Arg2 ~lhs:u
                  ~rhs:(Binop { op = Ops.Div; rhs1 = Node neg_e; rhs2 = Node l2 })
                  ~components:[| [ (seq, r_u) ]; [ (seq, t_u) ] |]
                  ~lhs_dims:[| seq; seq |]
                  ~rhs_dims:[| [| seq; seq |]; [| seq |] |]
                  ~project_lhs:[| iter r_u; iter t_u |]
                  ~project_rhs:[| [| iter r_u; iter t_u |]; [| iter r_u |] |]
                  "bwd_u";
                fetch_const lg 0. [| seq |];
                accum_leaf ~accum:Ops.Add ~lhs:lg
                  ~rhs:(Binop { op = Ops.Mul; rhs1 = Node dp; rhs2 = Node u })
                  ~components:[| [ (seq, r_d) ]; [ (seq, t_d) ] |]
                  ~lhs_dims:[| seq |]
                  ~rhs_dims:[| [| seq; seq |]; [| seq; seq |] |]
                  ~project_lhs:[| iter r_d |]
                  ~project_rhs:[| [| iter r_d; iter t_d |]; [| iter r_d; iter t_d |] |]
                  "bwd_d_valid";
              ]
          | Scale_d ->
              [
                (* A scalar scale in place of the softmax derivative factor. *)
                fetch_const lg 0. [| seq |];
                accum_leaf ~accum:Ops.Add ~lhs:lg
                  ~rhs:(Binop { op = Ops.Mul; rhs1 = Node dp; rhs2 = Node scale })
                  ~components:[| [ (seq, r_d) ]; [ (seq, t_d) ] |]
                  ~lhs_dims:[| seq |]
                  ~rhs_dims:[| [| seq; seq |]; [||] |]
                  ~project_lhs:[| iter r_d |]
                  ~project_rhs:[| [| iter r_d; iter t_d |]; [| fixed 0 |] |]
                  "bwd_d_scale";
              ]
          | No_bwd -> []
        in
        [
          (* Zero output gradients before the backward span, as backprop does. *)
          fetch_const vg 0. [| seq; dv |];
          fetch_const qg 0. [| seq; dk |];
          fetch_const kg 0. [| seq; dk |];
          (* A: dp[r, t] += d_o[r, c] * v[t, c]. *)
          fetch_const dp 0. [| seq; seq |];
          accum_leaf ~accum:Ops.Add ~lhs:dp
            ~rhs:(Binop { op = Ops.Mul; rhs1 = Node d_o; rhs2 = Node v })
            ~components:[| [ (seq, r_a) ]; [ (seq, t_a) ]; [ (dv, c_a) ] |]
            ~lhs_dims:[| seq; seq |]
            ~rhs_dims:[| [| seq; dv |]; [| seq; dv |] |]
            ~project_lhs:[| iter r_a; iter t_a |]
            ~project_rhs:[| [| iter r_a; iter c_a |]; [| iter t_a; iter c_a |] |]
            "bwd_a";
          (* B: vg[t, c] += prob[r, t] * d_o[r, c]. *)
          accum_leaf ~accum:Ops.Add ~lhs:vg
            ~rhs:(Binop { op = Ops.Mul; rhs1 = Node prob; rhs2 = Node d_o })
            ~components:[| [ (seq, t_b) ]; [ (dv, c_b) ]; [ (seq, r_b) ] |]
            ~lhs_dims:[| seq; dv |]
            ~rhs_dims:[| [| seq; seq |]; [| seq; dv |] |]
            ~project_lhs:[| iter t_b; iter c_b |]
            ~project_rhs:[| [| iter r_b; iter t_b |]; [| iter r_b; iter c_b |] |]
            "bwd_b";
          (* C1: eg[r, t] += dp[r, t] / l[r]. *)
          fetch_const eg 0. [| seq; seq |];
          accum_leaf ~accum:Ops.Add ~lhs:eg
            ~rhs:(Binop { op = Ops.Div; rhs1 = Node dp; rhs2 = Node l })
            ~components:[| [ (seq, r_c1) ]; [ (seq, t_c1) ] |]
            ~lhs_dims:[| seq; seq |]
            ~rhs_dims:[| [| seq; seq |]; [| seq |] |]
            ~project_lhs:[| iter r_c1; iter t_c1 |]
            ~project_rhs:[| [| iter r_c1; iter t_c1 |]; [| iter r_c1 |] |]
            "bwd_c1";
        ]
        @ d_stmts
        @ [
            (* C2: eg[r, t] += lg[r]. *)
            accum_leaf ~accum:Ops.Add ~lhs:eg
              ~rhs:(Unop { op = Ops.Identity; rhs = Node lg })
              ~components:[| [ (seq, r_c2) ]; [ (seq, t_c2) ] |]
              ~lhs_dims:[| seq; seq |] ~rhs_dims:[| [| seq |] |]
              ~project_lhs:[| iter r_c2; iter t_c2 |]
              ~project_rhs:[| [| iter r_c2 |] |]
              "bwd_c2";
            (* E: ng[r, t] += eg[r, t] * e[r, t]. *)
            fetch_const ng 0. [| seq; seq |];
            accum_leaf ~accum:Ops.Add ~lhs:ng
              ~rhs:(Binop { op = Ops.Mul; rhs1 = Node eg; rhs2 = Node e })
              ~components:[| [ (seq, r_e) ]; [ (seq, t_e) ] |]
              ~lhs_dims:[| seq; seq |]
              ~rhs_dims:[| [| seq; seq |]; [| seq; seq |] |]
              ~project_lhs:[| iter r_e; iter t_e |]
              ~project_rhs:[| [| iter r_e; iter t_e |]; [| iter r_e; iter t_e |] |]
              "bwd_e";
            (* K: qg[r, d] += ng[r, t] * k[t, d]. *)
            accum_leaf ~accum:Ops.Add ~lhs:qg
              ~rhs:(Binop { op = Ops.Mul; rhs1 = Node ng; rhs2 = Node k })
              ~components:[| [ (seq, r_k) ]; [ (dk, d_k) ]; [ (seq, t_k) ] |]
              ~lhs_dims:[| seq; dk |]
              ~rhs_dims:[| [| seq; seq |]; [| seq; dk |] |]
              ~project_lhs:[| iter r_k; iter d_k |]
              ~project_rhs:[| [| iter r_k; iter t_k |]; [| iter t_k; iter d_k |] |]
              "bwd_k";
            (* L: kg[t, d] += q[r, d] * ng[r, t]. *)
            accum_leaf ~accum:Ops.Add ~lhs:kg
              ~rhs:(Binop { op = Ops.Mul; rhs1 = Node q; rhs2 = Node ng })
              ~components:[| [ (seq, t_l) ]; [ (dk, d_l) ]; [ (seq, r_l) ] |]
              ~lhs_dims:[| seq; dk |]
              ~rhs_dims:[| [| seq; dk |]; [| seq; seq |] |]
              ~project_lhs:[| iter t_l; iter d_l |]
              ~project_rhs:[| [| iter r_l; iter d_l |]; [| iter r_l; iter t_l |] |]
              "bwd_l";
          ]
  in
  { scale; raw_scale; sr; dp; eg; lg; asgns = seq_all (base_stmts @ extra_bwd) }

let () =
  (* Leg 2: block fold (find_fold's unfold). *)
  let h_fold = build_attention_asgns ~bwd:No_bwd () in
  let raw = Asgns.to_low_level h_fold.asgns in
  p "score scale definition and use both lower at []"
    (has_write_with_idcs h_fold.scale [||] raw && has_read_with_idcs h_fold.scale [||] raw);
  let folded =
    with_softmax_gates ~on:true ~block:2 ~bwd:false (fun () ->
        Online_softmax.rewrite ~auto_block:2 raw)
  in
  p "Online_softmax block fold fires (2-block scan, sr eliminated) and unfolds the rank-0 scale"
    ((match scan_binders folded with [ b ] -> b.from_ = 0 && b.to_ = 1 | _ -> false)
    && (not (is_written h_fold.sr folded))
    && (not (is_written h_fold.scale folded))
    && uses_unfolded_scale h_fold.raw_scale folded);
  (* Leg 3a: fused backward positive control -- exercises pair's unfold on the rank-0 scale and
     proves [find_backward] fires end-to-end when [D] is valid (so Leg 3b genuinely reaches [D]). *)
  let h_valid = build_attention_asgns ~bwd:Valid_d () in
  let raw_valid = Asgns.to_low_level h_valid.asgns in
  let fused_valid =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~auto_block:0 raw_valid)
  in
  p
    "Online_softmax fused backward fires through pair unfold on rank-0 scale and eliminates \
     dp/eg/lg"
    ((match scan_binders fused_valid with [ b ] -> b.from_ = 0 && b.to_ = 3 | _ -> false)
    && (not (is_written h_valid.dp fused_valid))
    && (not (is_written h_valid.eg fused_valid))
    && (not (is_written h_valid.lg fused_valid))
    && uses_unfolded_scale h_valid.raw_scale fused_valid);
  (* Leg 3b: substituting scale for the derivative factor in D prevents fusion. *)
  let h_bwd = build_attention_asgns ~bwd:Scale_d () in
  let raw_bwd = Asgns.to_low_level h_bwd.asgns in
  let rewritten_bwd =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~auto_block:0 raw_bwd)
  in
  p "Online_softmax declines the scalar D factor and keeps lg reading the scale"
    ((match scan_binders rewritten_bwd with [ b ] -> b.from_ = 0 && b.to_ = 3 | _ -> false)
    && is_written h_bwd.dp rewritten_bwd && is_written h_bwd.eg rewritten_bwd
    && is_written h_bwd.lg rewritten_bwd
    && has_write_with_idcs h_bwd.scale [||] rewritten_bwd
    && has_nest_writing_and_reading ~target:h_bwd.lg ~read_tn:h_bwd.scale ~read_idcs:[||]
         rewritten_bwd)
