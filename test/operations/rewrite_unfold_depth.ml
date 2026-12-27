(* gh-ocannl-2643: the rewrite tier's unfold and chain depth bounds.

   Every recursion in [Lowered_nests.unfold], [Prefix_scan.eval] and [Prefix_scan.operand] follows a
   single writer at a strictly earlier statement position and already terminates without a numeric
   depth cap; [Online_softmax_backward.find_backward]'s gradient-link [chain] follows
   [outside_readers] forward and terminates via a visited-node set rather than a fixed cap.

   Legs: 1. [Online_softmax] block fold ([Lowered_nests.unfold] at [find_fold]): (a) a 10-step
   elementwise mask chain built from 1D ranges unfolds all the way to the ranges so zero [seq, seq]
   buffers are written; (b) a 9-step score chain reaches the score reduction so the block fold
   fires, with executed parity against the composed run. 2. [Online_softmax] fused backward: (a) a
   9-step score chain exercises [pair ~stop:[]]'s unfold past the old depth-8 cap so [dV] unfolds to
   the score reduction and no [seq, seq] buffer is written; (b) a 17-step score chain passes the old
   16-link [chain] cap with executed gradient parity against composed; (c) a 9-step
   denominator-gradient auxiliary chain exercises [D]'s unfold past depth 8; (d) a 2-node cycle in
   [outside_readers] of [n.grad] terminates and declines cleanly. 3. [Prefix_scan.eval]: (a) a
   10-step elementwise mask chain ([mask_of]), (b) a 9-step constant zero chain ([is_const]), and
   (c) a 25-deep diamond DAG mask (memoized evaluation and lazy tabulation of [D] avoid exponential
   blowup), each executed against composed and a host oracle. 4. [Prefix_scan.operand]: a 5-step
   elementwise copy chain over a [where]-masked [cummax] operand past the old depth-4 cap, executed
   against composed and a host oracle. *)

open Base
open Stdio
module Train = Ocannl.Train
module Nn_blocks = Ocannl.Nn_blocks
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing
module Online_softmax = Ir.Online_softmax
module Prefix_scan = Ir.Prefix_scan
module B = Ll_test

(* {1 Shared helpers} *)

let report label (got : float array) =
  eprintf "%s: %s (not part of the golden)\n%!" label
    (String.concat ~sep:" " (Array.to_list (Array.map got ~f:(Printf.sprintf "%.9g"))))

let close_tol ~tol w = Float.(tol *. max 1. (abs w))

let scans_of (llc : LL.t) =
  Ll_test.count_stmt llc ~f:(function LL.Scan_loop _ -> true | _ -> false)

let is_tile (tn : Tn.t) = Test_utils.Node_lookup.has_head_prefix tn ~prefix:"block_"

let written (llc : LL.t) =
  LL.affine_accesses llc
  |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) -> Option.some_if a.a_write a.a_tn)
  |> Set.of_list (module Tn)

let tiles (llc : LL.t) = Set.filter (written llc) ~f:is_tile

let square_buffers ~extent (llc : LL.t) =
  Set.filter (written llc) ~f:(fun tn ->
      (not (is_tile tn)) && Array.count (Tn.dims_array tn) ~f:(fun d -> d = extent) >= 2)

let rowdot_writes (llc : LL.t) =
  Ll_test.count_stmt llc ~f:(function
    | LL.Set { tn; _ } -> Test_utils.Node_lookup.has_head tn "bwd_rowdot"
    | _ -> false)

let with_softmax_gates ~on ~block ~bwd f =
  Online_softmax.set_enabled (Some on);
  Online_softmax.set_block (Some block);
  Online_softmax.set_backward_enabled (Some bwd);
  Exn.protect ~f ~finally:(fun () ->
      Online_softmax.set_enabled None;
      Online_softmax.set_block None;
      Online_softmax.set_backward_enabled None)

let with_prefix_gate ~on f =
  Prefix_scan.set_enabled (Some on);
  Exn.protect ~f ~finally:(fun () -> Prefix_scan.set_enabled None)

(* {1 Attention builder for Legs 1 and 2} *)

(* Distinct from every other extent ([leaf_heads = 2], [leaf_d = 4], [leaf_e = 6], [block = 4]), so
   nodes with two axes of [leaf_seq] are uniquely the [seq, seq] intermediates. *)
let leaf_seq = 12
let leaf_heads = 2
let leaf_d = 4
let leaf_e = 6
let leaf_block = 4

let wave salt idcs =
  let acc =
    Array.foldi idcs ~init:0. ~f:(fun k acc i ->
        acc +. (Float.of_int (i + 1) *. Float.of_int (k + 2)))
  in
  Float.(sin (acc +. salt) *. 0.45)

let make_causal_mask ~not_pairs () =
  let ri =
    TDSL.range_of_shape ~label:[ "ri" ] ~batch_dims:[ leaf_seq ] ~input_dims:[] ~output_dims:[] ()
  in
  let co =
    TDSL.range_of_shape ~label:[ "co" ] ~batch_dims:[] ~input_dims:[ leaf_seq ] ~output_dims:[] ()
  in
  let%op m0 = not (ri < co) in
  let rec apply n m =
    if n <= 0 then m
    else
      let%op m1 = not m in
      let%op m2 = not m1 in
      apply (n - 1) m2
  in
  apply not_pairs m0

(* [extra_score_ops] single-writer elementwise steps between the scaled score contraction and the
   [where] mask: each pair adds a distinct affine transform so the values depend on every step. *)
let apply_score_chain ~steps s =
  let rec go k s =
    if k >= steps then s
    else
      let s' =
        if k % 2 = 0 then
          let%op y = s *. !.0.97 in
          y
        else
          let%op y = s + !.0.02 in
          y
      in
      go (k + 1) s'
  in
  go 0 s

type attn_fwd = { values : float array; optimized : LL.optimized }

let run_attn_fwd ~name ~mask_not_pairs ~extra_score_ops ~on ~block () =
  Tensor.unsafe_reinitialize ();
  with_softmax_gates ~on ~block ~bwd:false (fun () ->
      let q =
        NTDSL.init ~l:"q" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_d ]
          ~f:(wave 0.1) ()
      in
      let k =
        NTDSL.init ~l:"k" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_d ]
          ~f:(wave 0.2) ()
      in
      let v =
        NTDSL.init ~l:"v" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_e ]
          ~f:(wave 0.3) ()
      in
      let mask = make_causal_mask ~not_pairs:mask_not_pairs () in
      let%op scores =
        (q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ]) /. sqrt (dim d)
      in
      Shape.set_dim h leaf_heads;
      Shape.set_dim d leaf_d;
      let scores = apply_score_chain ~steps:extra_score_ops scores in
      let%op masked = where mask scores !.Float.neg_infinity in
      let attn = Nn_blocks.softmax ~spec:" ... | t -> ..." () masked in
      let%op out = attn +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
      Shape.set_dim e leaf_e;
      let captured = ref None in
      let ctx = Context.auto () in
      let ctx, routine =
        Context.compile ~name
          ~kernels_transform:(fun o ->
            captured := Some o;
            Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
              ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
          ctx (Train.forward out) Ir.Indexing.Empty
      in
      let ctx = Context.run ctx routine in
      { values = Context.get_values ctx out.Tensor.value; optimized = Option.value_exn !captured })

type attn_bwd = {
  grads : (string * float array) list;
  optimized : LL.optimized;
  raw_step : LL.t;
  raw_ctx : LL.optimize_ctx;
  grad_tns : (string * Tn.t) list;
}

let intent_root (ctx : LL.optimize_ctx) =
  Ir.Online_softmax_core.intent_root_of_placements ctx.placements

let training_step leaves loss =
  let open Ir.Assignments in
  let requests =
    List.concat_map leaves ~f:(fun t -> B.stored (Option.value_exn t.Tensor.diff).Tensor.grad)
  in
  let update = with_requests requests (Train.grad_update loss) in
  let ctx = LL.empty_optimize_ctx () in
  let resolved = resolve_comp ctx update in
  let placements = resolved_placements resolved in
  (update, { ctx with placements }, to_low_level ~placements (resolved_code resolved))

let run_attn_bwd ~name ~extra_score_ops ~on ~bwd () =
  Tensor.unsafe_reinitialize ();
  with_softmax_gates ~on ~block:0 ~bwd (fun () ->
      let leaf_tensor name salt ~o =
        Ocannl.Operation.init ~l:name ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o ~f:(wave salt)
          ~grad_spec:Tensor.Require_grad ()
      in
      let q = leaf_tensor "q" 0.1 ~o:[ leaf_heads; leaf_d ] in
      let k = leaf_tensor "k" 0.2 ~o:[ leaf_heads; leaf_d ] in
      let v = leaf_tensor "v" 0.3 ~o:[ leaf_heads; leaf_e ] in
      let mask =
        NTDSL.init ~batch_alignment:`Suffix ~l:"leaf_mask" ~prec:Ir.Ops.single ~b:[ leaf_seq ]
          ~i:[ leaf_seq ] ~o:[]
          ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
          ()
      in
      let up =
        NTDSL.init ~l:"up" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_e ]
          ~f:(wave 0.4) ()
      in
      let%op scores =
        (q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ]) /. sqrt (dim d)
      in
      Shape.set_dim h leaf_heads;
      Shape.set_dim d leaf_d;
      let scores = apply_score_chain ~steps:extra_score_ops scores in
      let%op masked = where mask scores !.Float.neg_infinity in
      let attn = Nn_blocks.softmax ~spec:" ... | t -> ..." () masked in
      let%op o = attn +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
      Shape.set_dim e leaf_e;
      let%op loss = (o *. up) ++ "... | ... => 0" in
      let leaves = [ q; k; v ] in
      let update, raw_ctx, raw_step = training_step leaves loss in
      let captured = ref None in
      let ctx = Context.auto () in
      let ctx, routine =
        Context.compile ~name
          ~kernels_transform:(fun o ->
            captured := Some o;
            Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
              ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
          ctx update Ir.Indexing.Empty
      in
      let ctx = Context.run ctx routine in
      let grads =
        List.map leaves ~f:(fun t ->
            ( Test_utils.Node_lookup.stable_name t.Tensor.value,
              Context.get_values ctx (Option.value_exn t.Tensor.diff).Tensor.grad ))
      in
      let grad_tns =
        List.map leaves ~f:(fun t ->
            ( Test_utils.Node_lookup.stable_name t.Tensor.value,
              (Option.value_exn t.Tensor.diff).Tensor.grad ))
      in
      { grads; optimized = Option.value_exn !captured; raw_step; raw_ctx; grad_tns })

let grads_agree ~what got want =
  (* Use the same spelling for the check and its label. Windows %e pads the exponent to three
     digits, and concise_float drops the leading zero the golden keeps. *)
  let tol_label = "1e-05" in
  let tol = Float.of_string tol_label in
  List.iter2_exn got want ~f:(fun (name, g) (_, w) ->
      report (what ^ " d" ^ name) g;
      p_close
        (Printf.sprintf "%s: d%s matches composed within %s" what name tol_label)
        g w ~tol:(close_tol ~tol))

(* {1 Leg 1: Online_softmax block fold (find_fold's unfold)} *)

let () =
  printf "--- leg 1: online_softmax block fold past depth 8 ---\n";
  (* 1a: 10-step elementwise mask chain (5 double-nots over [not (ri < co)], 12 hops including
     [where]). Under the old depth-8 cap, unfold stopped inside the mask chain and left a [seq, seq]
     mask intermediate materialized. *)
  let comp_m =
    run_attn_fwd ~name:"rud_fwd_mask_comp" ~mask_not_pairs:5 ~extra_score_ops:0 ~on:false ~block:0
      ()
  in
  let fold_m =
    run_attn_fwd ~name:"rud_fwd_mask_fold" ~mask_not_pairs:5 ~extra_score_ops:0 ~on:true
      ~block:leaf_block ()
  in
  report "leg 1a mask chain, fold" fold_m.values;
  p "10-step mask chain: block fold fires (one scan, minted tiles)"
    (scans_of fold_m.optimized.LL.llc = 1 && not (Set.is_empty (tiles fold_m.optimized.LL.llc)));
  p "10-step mask chain: zero [seq, seq] buffers written after fold"
    (Set.is_empty (square_buffers ~extent:leaf_seq fold_m.optimized.LL.llc));
  p_close "10-step mask chain: fold output matches composed within 1e-5" fold_m.values comp_m.values
    ~tol:(close_tol ~tol:1e-5);
  (* 1b: 9-step score chain (scale + 8 affine ops + where = 10 hops from [nz.x] to [sr]). Under the
     old depth-8 cap, [find_fold] never reached [sr] and silently declined the block fold. *)
  let comp_s =
    run_attn_fwd ~name:"rud_fwd_score_comp" ~mask_not_pairs:0 ~extra_score_ops:8 ~on:false ~block:0
      ()
  in
  let fold_s =
    run_attn_fwd ~name:"rud_fwd_score_fold" ~mask_not_pairs:0 ~extra_score_ops:8 ~on:true
      ~block:leaf_block ()
  in
  report "leg 1b score chain, fold" fold_s.values;
  p "9-step score chain: block fold fires (one scan, minted tiles)"
    (scans_of fold_s.optimized.LL.llc = 1 && not (Set.is_empty (tiles fold_s.optimized.LL.llc)));
  p "9-step score chain: zero [seq, seq] buffers written after fold"
    (Set.is_empty (square_buffers ~extent:leaf_seq fold_s.optimized.LL.llc));
  p_close "9-step score chain: fold output matches composed within 1e-5" fold_s.values comp_s.values
    ~tol:(close_tol ~tol:1e-5)

(* {1 Leg 2: Online_softmax fused backward (unfold at pair and D, plus chain)} *)

let split_nest (stmt : LL.t) =
  let loops = ref [] and leaf = ref None and ok = ref true in
  B.walk ~in_scopes:false stmt ~on_stmt:(function
    | LL.For_loop { index; from_; to_; axis = LL.Serial; _ } ->
        loops := (index, from_, to_) :: !loops
    | LL.Set { tn; idcs; llsc; _ } when Option.is_none !leaf -> leaf := Some (tn, idcs, llsc)
    | _ -> ok := false);
  if !ok then Option.map !leaf ~f:(fun (tn, idcs, llsc) -> (List.rev !loops, tn, idcs, llsc))
  else None

let wrap_loops loops body =
  List.fold_right loops ~init:body ~f:(fun (index, from_, to_) body ->
      B.loop ~from_ ~upto:to_ index body)

let () =
  printf "--- leg 2: online_softmax fused backward past depth 8 and chain 16 ---\n";
  (* 2a: 9-step score chain (8 extra ops + scale + where = 10 ops): [chain] is 10 <= 16, isolating
     [pair ~stop:[]]'s [unfold] (which traverses p -> e -> n -> 10 score ops = 13 hops > 8). *)
  let comp9 = run_attn_bwd ~name:"rud_bwd9_comp" ~extra_score_ops:8 ~on:false ~bwd:false () in
  let fused9 = run_attn_bwd ~name:"rud_bwd9_fused" ~extra_score_ops:8 ~on:true ~bwd:true () in
  let rewritten9 =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root comp9.raw_ctx) comp9.raw_step)
  in
  let score_reduction_tn (llc : LL.t) =
    List.find_map_exn (LL.flat_lines [ llc ]) ~f:(fun stmt ->
        match split_nest stmt with
        | Some
            ( _,
              tn,
              _,
              LL.Binop
                ( Ir.Ops.Add,
                  (LL.Get (self, _), _),
                  (LL.Binop (Ir.Ops.Mul, (LL.Get (a, _), _), (LL.Get (b, _), _)), _) ) )
          when Tn.equal self tn
               && Array.count (Tn.dims_array tn) ~f:(fun d -> d = leaf_seq) >= 2
               && ((Test_utils.Node_lookup.has_name a "q" && Test_utils.Node_lookup.has_name b "k")
                  || (Test_utils.Node_lookup.has_name a "k" && Test_utils.Node_lookup.has_name b "q")
                  ) ->
            Some tn
        | _ -> None)
  in
  let sr9 = score_reduction_tn comp9.raw_step in
  let dv_reads_sr (llc : LL.t) sr =
    let dv_stmt =
      List.find_exn (LL.flat_lines [ llc ]) ~f:(fun stmt ->
          match stmt with
          | LL.For_loop _ ->
              List.exists (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
                  a.a_write && Test_utils.Node_lookup.has_name a.a_tn "v.grad")
          | _ -> false)
    in
    List.exists (LL.affine_accesses dv_stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
        (not a.a_write) && Tn.equal a.a_tn sr)
  in
  p "9-step score chain: fused backward fires" (rowdot_writes fused9.optimized.LL.llc = 1);
  p "9-step score chain: dV nest unfolds past the score chain to the score reduction"
    (dv_reads_sr rewritten9 sr9);
  p "9-step score chain: composed writes [seq, seq] buffers, fused writes none"
    ((not (Set.is_empty (square_buffers ~extent:leaf_seq comp9.optimized.LL.llc)))
    && Set.is_empty (square_buffers ~extent:leaf_seq fused9.optimized.LL.llc));
  grads_agree ~what:"9-step score chain" fused9.grads comp9.grads;
  (* 2b: 17-step score chain (16 extra ops + scale + where = 18 ops): exceeds both [unfold]'s old
     depth 8 and [chain]'s old cap 16. *)
  let comp17 = run_attn_bwd ~name:"rud_bwd17_comp" ~extra_score_ops:16 ~on:false ~bwd:false () in
  let fused17 = run_attn_bwd ~name:"rud_bwd17_fused" ~extra_score_ops:16 ~on:true ~bwd:true () in
  p "17-step score chain: fused backward fires past old chain cap 16"
    (rowdot_writes fused17.optimized.LL.llc = 1);
  p "17-step score chain: fused backward writes zero [seq, seq] buffers"
    (Set.is_empty (square_buffers ~extent:leaf_seq fused17.optimized.LL.llc));
  grads_agree ~what:"17-step score chain" fused17.grads comp17.grads;
  (* 2c: 9-step denominator-gradient auxiliary chain feeding [D: l.grad += dP * u]. Take the raw
     lowering of a standard leaf step, splice 9 single-writer copy nests ahead of [D], and rewrite
     [D] to read the tail copy. *)
  let base = run_attn_bwd ~name:"rud_bwd_base" ~extra_score_ops:0 ~on:false ~bwd:false () in
  let stmts = LL.flat_lines [ base.raw_step ] in
  (* Find [D]: the reduction [l.grad += dP * u] whose RHS is [Add (self, Mul (Get dp, Get u))]. *)
  let d_idx, d_loops, d_tn, d_idcs, dp_arg, u_tn, u_idcs, u_prec =
    List.find_mapi_exn stmts ~f:(fun i stmt ->
        match split_nest stmt with
        | Some (loops, tn, idcs, LL.Binop (Ir.Ops.Add, (LL.Get (self, _), _), (mul_rhs, _)))
          when Tn.equal self tn && Test_utils.Node_lookup.has_name_suffix tn ~suffix:".grad" -> (
            match mul_rhs with
            | LL.Binop (Ir.Ops.Mul, (LL.Get (a, ai), ap), (LL.Get (b, bi), bp)) ->
                let a_dims = Tn.dims_array a and b_dims = Tn.dims_array b in
                if
                  Array.count a_dims ~f:(fun d -> d = leaf_seq) >= 2
                  && Array.count b_dims ~f:(fun d -> d = leaf_seq) >= 2
                  && Test_utils.Node_lookup.has_name_suffix a ~suffix:".grad"
                then Some (i, loops, tn, idcs, (LL.Get (a, ai), ap), b, bi, bp)
                else if
                  Array.count a_dims ~f:(fun d -> d = leaf_seq) >= 2
                  && Array.count b_dims ~f:(fun d -> d = leaf_seq) >= 2
                  && Test_utils.Node_lookup.has_name_suffix b ~suffix:".grad"
                then Some (i, loops, tn, idcs, (LL.Get (b, bi), bp), a, ai, ap)
                else None
            | _ -> None)
        | _ -> None)
  in
  let u_dims = Tn.dims_array u_tn in
  let mk_u = B.node_factory ~prec:u_prec ~first_id:264300 ~dims:u_dims () in
  let copies, u_tail =
    List.fold (List.init 9 ~f:Fn.id) ~init:([], u_tn) ~f:(fun (acc, prev) k ->
        let next = mk_u ("aux_copy_" ^ Int.to_string k) in
        let syms = Array.map u_dims ~f:(fun d -> (B.sym (), 0, d - 1)) in
        let idcs = Array.map syms ~f:(fun (s, _, _) -> Idx.Iterator s) in
        let copy_stmt = wrap_loops (Array.to_list syms) (B.set next idcs (B.get prev idcs)) in
        (copy_stmt :: acc, next))
  in
  let copies = List.rev copies in
  let d_rewritten =
    let prec = Lazy.force d_tn.Tn.storage_prec in
    let d_idcs_arr = Idx.Index_vec.to_array d_idcs in
    let mul =
      LL.Binop (Ir.Ops.Mul, dp_arg, (B.get u_tail (Idx.Index_vec.to_array u_idcs), u_prec))
    in
    let add = LL.Binop (Ir.Ops.Add, (B.get d_tn d_idcs_arr, prec), (mul, prec)) in
    wrap_loops d_loops (B.set d_tn d_idcs_arr add)
  in
  let aux_llc =
    LL.unflat_lines
      (List.concat_mapi stmts ~f:(fun i s -> if i = d_idx then copies @ [ d_rewritten ] else [ s ]))
  in
  let aux_rewritten =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root base.raw_ctx) aux_llc)
  in
  p "9-step denominator-gradient auxiliary chain: fused backward fires"
    (rowdot_writes aux_rewritten = 1 && scans_of aux_rewritten = 1);
  p "9-step denominator-gradient auxiliary chain: rewrite is idempotent"
    (with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
         LL.equal
           (Online_softmax.rewrite ~intent_root:(intent_root base.raw_ctx) aux_rewritten)
           aux_rewritten));
  (* Flip just the multiplier of the row sum, keeping D's indices and the copy chain. *)
  let neg_l =
    List.find_map_exn stmts ~f:(fun stmt ->
        match split_nest stmt with
        | Some (_, tn, _, LL.Binop (Ir.Ops.Div, _, (LL.Get (den, _), _))) when Tn.equal tn u_tn ->
            Some den
        | _ -> None)
  in
  let wrong_sign =
    LL.unflat_lines
      (List.map (LL.flat_lines [ aux_llc ]) ~f:(fun stmt ->
           match split_nest stmt with
           | Some (loops, tn, idcs, LL.Binop (Ir.Ops.Mul, (_, prec), l)) when Tn.equal tn neg_l ->
               let positive = LL.Binop (Ir.Ops.Mul, (LL.Constant 1., prec), l) in
               wrap_loops loops (B.set tn (Idx.Index_vec.to_array idcs) positive)
           | _ -> stmt))
  in
  let declined =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root base.raw_ctx) wrong_sign)
  in
  claim "the opposite denominator-gradient sign prevents backward fusion"
    (rowdot_writes declined = 0 && scans_of declined = 1);
  let grad_read = List.map base.grad_tns ~f:snd in
  let _, comp_aux_vals =
    B.optimize_and_execute
      ~requests:(List.concat_map grad_read ~f:B.stored)
      ~name:"rud_aux_comp" aux_llc ~seed:[] ~read:grad_read
  in
  let _, fused_aux_vals =
    B.optimize_and_execute
      ~requests:(List.concat_map grad_read ~f:B.stored)
      ~name:"rud_aux_fused" aux_rewritten ~seed:[] ~read:grad_read
  in
  let named vals = List.map2_exn base.grad_tns vals ~f:(fun (n, _) v -> (n, v)) in
  grads_agree ~what:"9-step denom-grad aux" (named fused_aux_vals) (named comp_aux_vals);
  (* 2d: Cycle negative control for [find_backward]'s [chain]: replace the single reader of [n.grad]
     with a 2-node cycle [cyc_a += n.grad + cyc_b; cyc_b += cyc_a]. [chain] must terminate via its
     visited set and decline backward fusion without looping. *)
  let e_idx, ng_tn =
    List.find_mapi_exn stmts ~f:(fun i stmt ->
        match split_nest stmt with
        | Some (_, tn, _, LL.Binop (Ir.Ops.Add, _, (LL.Binop (Ir.Ops.Mul, _, _), _)))
          when Array.count (Tn.dims_array tn) ~f:(fun d -> d = leaf_seq) >= 2
               && Test_utils.Node_lookup.has_name_suffix tn ~suffix:".grad" ->
            let reads =
              LL.affine_accesses stmt
              |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) ->
                  Option.some_if (not a.a_write) a.a_tn)
            in
            if
              List.exists reads ~f:(fun r ->
                  Test_utils.Node_lookup.has_name_prefix r ~prefix:"exp_exp_vals"
                  && Test_utils.Node_lookup.has_name_suffix r ~suffix:".grad")
            then Some (i, tn)
            else None
        | _ -> None)
  in
  let ng_dims = Tn.dims_array ng_tn and ng_prec = Lazy.force ng_tn.Tn.storage_prec in
  let mk_cyc = B.node_factory ~prec:ng_prec ~first_id:264350 ~dims:ng_dims () in
  let cyc_a = mk_cyc "cyc_a" and cyc_b = mk_cyc "cyc_b" in
  let make_acc ~dst ~rhs_fn =
    let syms = Array.map ng_dims ~f:(fun d -> (B.sym (), 0, d - 1)) in
    let idcs = Array.map syms ~f:(fun (s, _, _) -> Idx.Iterator s) in
    let body =
      B.set dst idcs (LL.Binop (Ir.Ops.Add, (B.get dst idcs, ng_prec), (rhs_fn idcs, ng_prec)))
    in
    wrap_loops (Array.to_list syms) body
  in
  let cyc_stmts =
    [
      B.zero cyc_a;
      B.zero cyc_b;
      make_acc ~dst:cyc_a ~rhs_fn:(fun idcs ->
          LL.Binop (Ir.Ops.Add, (B.get ng_tn idcs, ng_prec), (B.get cyc_b idcs, ng_prec)));
      make_acc ~dst:cyc_b ~rhs_fn:(fun idcs -> B.get cyc_a idcs);
    ]
  in
  (* Keep everything through [e_idx] (the forward + A..E) and replace the rest with the cycle. *)
  let cyc_llc = LL.unflat_lines (List.take stmts (e_idx + 1) @ cyc_stmts) in
  let cyc_rewritten =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root base.raw_ctx) cyc_llc)
  in
  p "cycle in gradient chain: terminates and declines backward fusion (forward still scans)"
    (rowdot_writes cyc_rewritten = 0 && scans_of cyc_rewritten = 1)

(* {1 Legs 3 and 4: Prefix_scan eval (mask_of, is_const, diamond DAG) and operand} *)

let n = 21
let ints = Array.init n ~f:(fun k -> Float.of_int ((k * 7 % 11) - 4))

let prefix_oracle op fill xs =
  let s = ref fill in
  Array.map xs ~f:(fun x ->
      s := op !s x;
      !s)

let cumsum xs = prefix_oracle ( +. ) 0. xs

let square_writes_n (llc : LL.t) =
  LL.affine_accesses llc
  |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) -> Option.some_if a.a_write a.a_tn)
  |> Set.of_list (module Tn)
  |> Set.filter ~f:(fun tn -> Array.count (Tn.dims_array tn) ~f:(fun d -> d = n) >= 2)

let run_prefix_fwd ~name ~on build =
  Tensor.unsafe_reinitialize ();
  with_prefix_gate ~on (fun () ->
      let y = build () in
      let captured = ref None in
      let ctx = Context.auto () in
      let ctx, routine =
        Context.compile ~name
          ~kernels_transform:(fun o ->
            captured := Some o;
            Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
              ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
          ctx (Train.forward y) Ir.Indexing.Empty
      in
      let ctx = Context.run ctx routine in
      (Context.get_values ctx y.Tensor.value, Option.value_exn !captured))

let payload ~rws ~len =
  Array.init (rws * len) ~f:(fun cell ->
      Ll_test.weighted ~weights:[| 5; 7 |] ~modulus:13 ~offset:(-6.) ~stride:1.
        [| cell / len; cell % len |])

(* Build a hand-built [rws x n] triangular reduction with a custom prelude and operand over the base
   [ri], [rq], [m], [v] nodes. *)
let build_hand_prefix ~first_id ~rws ~op ~fill ~make_prelude ~make_operand () =
  let mk = B.node_factory ~first_id ~dims:[| 1 |] () in
  let ri = mk ~dims:[| n |] "ri" in
  let rq = mk ~dims:[| n |] "rq" in
  let m = mk ~dims:[| n; n |] "m" in
  let v = mk ~dims:[| rws; n |] "v" in
  let y = mk ~dims:[| rws; n |] "y" in
  let k = B.sym () and k' = B.sym () and a = B.sym () and b = B.sym () in
  let ri_def = B.loop_n k n (B.set_at ri (B.iter k) (B.embed k)) in
  let rq_def = B.loop_n k' n (B.set_at rq (B.iter k') (B.embed k')) in
  let m_def =
    B.loop_n a n
      (B.loop_n b n
         (B.set m
            [| B.iter a; B.iter b |]
            (B.binop_own Ir.Ops.Cmple (B.get ri [| B.iter a |]) (B.get rq [| B.iter b |]))))
  in
  let extra_stmts, extra_node = make_prelude ~m ~v in
  let fy = B.sym () and fq = B.sym () in
  let fill_y = B.loop_n fy rws (B.loop_n fq n (B.set y [| B.iter fy; B.iter fq |] (B.c fill))) in
  let row = B.sym () and q = B.sym () and r = B.sym () in
  let y_cell = [| B.iter row; B.iter q |] in
  let rhs =
    make_operand ~extra_node
      ~m_read:(B.get m [| B.iter r; B.iter q |])
      ~v_read:(B.get v [| B.iter row; B.iter r |])
      ~row ~r ~q
  in
  let nest =
    B.loop_n row rws
      (B.loop_n q n (B.loop_n r n (B.set y y_cell (B.binop_own op (B.get y y_cell) rhs))))
  in
  (LL.unflat_lines ([ ri_def; rq_def; m_def ] @ extra_stmts @ [ fill_y; nest ]), v, y)

let run_hand_prefix ?(cuts = []) ~name ~op_fn ~fill ~rws (llc, v, y) =
  let rewritten = Prefix_scan.rewrite llc in
  let pay = payload ~rws ~len:n in
  let requests =
    ((v, Tn.Materialize) :: B.stored y) @ List.map cuts ~f:(fun tn -> (tn, Tn.Materialize))
  in
  let seed = [ (v, pay); (y, B.blank (rws * n)) ] in
  let _, comp_vals =
    B.optimize_and_execute ~requests ~name:(name ^ "_comp") llc ~seed ~read:[ y ]
  in
  let o, scan_vals =
    B.optimize_and_execute ~requests ~name:(name ^ "_scan") rewritten ~seed ~read:[ y ]
  in
  let comp = List.hd_exn comp_vals and scan = List.hd_exn scan_vals in
  let want =
    Array.concat
      (List.init rws ~f:(fun row -> prefix_oracle op_fn fill (Array.sub pay ~pos:(row * n) ~len:n)))
  in
  report (name ^ ", rewritten") scan;
  pf "%s: emits one scan" name (scans_of rewritten = 1);
  pf "%s: scan survives optimization" name (scans_of o.LL.llc = 1);
  pf_all2 "%s: rewritten equals composed bitwise" name scan comp ~f:Float.equal;
  pf_all2 "%s: rewritten equals host oracle bitwise" name scan want ~f:Float.equal;
  pf "%s: rewrite is idempotent" name (LL.equal (Prefix_scan.rewrite rewritten) rewritten)

let () =
  printf "--- leg 3: prefix_scan eval past depth 8 (mask_of, is_const, diamond DAG) ---\n";
  (* cc-fp-contract: exact-operands -- legs 3 and 4 multiply small integers by exact 0/1 selectors
     and sums stay exact in f32 *)
  (* 3a: 10-step elementwise mask chain ([not] repeated 10 times over [not (co < ri)] = 11 defs >
     8). *)
  let build_deep_mask () =
    let x =
      Tensor.term_init ints ~label:[ "x" ] ~grad_spec:Tensor.Prohibit_grad ~output_dims:[ n ] ()
    in
    let ri = TDSL.range n and co = TDSL.range n in
    let%op tri0 = not (co ++ "j=>0j" < ri ++ "i=>i0") in
    let rec apply k m =
      if k <= 0 then m
      else
        let%op m1 = not m in
        let%op m2 = not m1 in
        apply (k - 1) m2
    in
    let tri = apply 5 tri0 in
    let%op y = x +* "i; i o => o" tri in
    y
  in
  let comp_v, comp_o = run_prefix_fwd ~name:"rud_pmask_comp" ~on:false build_deep_mask in
  let scan_v, scan_o = run_prefix_fwd ~name:"rud_pmask_scan" ~on:true build_deep_mask in
  let want = cumsum ints in
  report "leg 3a 10-step mask, rewritten" scan_v;
  p "10-step mask chain: composed has no scan, prefix_scan emits one scan"
    (scans_of comp_o.LL.llc = 0 && scans_of scan_o.LL.llc = 1);
  p "10-step mask chain: rewritten writes no [n, n] mask buffer"
    (Set.is_empty (square_writes_n scan_o.LL.llc));
  p_all2 "10-step mask chain: rewritten equals composed bitwise" scan_v comp_v ~f:Float.equal;
  p_all2 "10-step mask chain: rewritten equals host cumsum bitwise" scan_v want ~f:Float.equal;
  (* 3b: 9-step constant zero chain in [where(m, v, z_9)] ([is_const]). *)
  let llc_const =
    build_hand_prefix ~first_id:264400 ~rws:2 ~op:Ir.Ops.Add ~fill:0.
      ~make_prelude:(fun ~m:_ ~v:_ ->
        let mk = B.node_factory ~first_id:264420 ~dims:[| 1 |] () in
        let z0 = mk "z0" in
        let at = [| B.fixed 0 |] in
        let init = LL.Zero_out z0 in
        let stmts, z_last =
          List.fold (List.init 9 ~f:Fn.id) ~init:([ init ], z0) ~f:(fun (acc, prev) k ->
              let next = mk ("z_" ^ Int.to_string (k + 1)) in
              let s = B.set next at (B.add_own (B.get prev at) (B.c 0.)) in
              (s :: acc, next))
        in
        (List.rev stmts, z_last))
      ~make_operand:(fun ~extra_node:z_last ~m_read ~v_read ~row:_ ~r:_ ~q:_ ->
        B.where_own m_read v_read (B.get z_last [| B.fixed 0 |]))
      ()
  in
  run_hand_prefix ~name:"rud_const9" ~op_fn:( +. ) ~fill:0. ~rws:2 llc_const;
  (* 3c: 25-deep diamond DAG mask: [d_0 = m], [d_k = d_{k-1} * d_{k-1}] for [k = 1..25]. Unmemoized
     recursion or un-tabulated [D] would take 2^25 steps. Materialize the diamond nodes so the
     composed baseline executes them as 25 nests rather than virtualizing a 2^25 tree. *)
  let cuts = ref [] in
  let llc_diamond =
    build_hand_prefix ~first_id:264500 ~rws:2 ~op:Ir.Ops.Add ~fill:0.
      ~make_prelude:(fun ~m ~v:_ ->
        cuts := [ m ];
        let mk = B.node_factory ~first_id:264520 ~dims:[| n; n |] () in
        let stmts, d_last =
          List.fold (List.init 25 ~f:Fn.id) ~init:([], m) ~f:(fun (acc, prev) k ->
              let next = mk ("d_" ^ Int.to_string (k + 1)) in
              cuts := next :: !cuts;
              let a = B.sym () and b = B.sym () in
              let cell = [| B.iter a; B.iter b |] in
              let s =
                B.loop_n a n
                  (B.loop_n b n (B.set next cell (B.mul_own (B.get prev cell) (B.get prev cell))))
              in
              (s :: acc, next))
        in
        (List.rev stmts, d_last))
      ~make_operand:(fun ~extra_node:d_last ~m_read:_ ~v_read ~row:_ ~r ~q ->
        B.mul_own v_read (B.get d_last [| B.iter r; B.iter q |]))
      ()
  in
  run_hand_prefix ~cuts:!cuts ~name:"rud_diamond25" ~op_fn:( +. ) ~fill:0. ~rws:2 llc_diamond

let () =
  printf "--- leg 4: prefix_scan operand copy chain past depth 4 ---\n";
  let rws = 2 in
  let llc_op =
    build_hand_prefix ~first_id:264600 ~rws ~op:Ir.Ops.Max ~fill:Float.neg_infinity
      ~make_prelude:(fun ~m ~v ->
        let mk = B.node_factory ~first_id:264620 ~dims:[| rws; n; n |] () in
        let p0 = mk "p0" in
        let w = B.sym () and a = B.sym () and b = B.sym () in
        let init =
          B.loop_n w rws
            (B.loop_n a n
               (B.loop_n b n
                  (B.set p0
                     [| B.iter w; B.iter a; B.iter b |]
                     (B.where_own
                        (B.get m [| B.iter a; B.iter b |])
                        (B.get v [| B.iter w; B.iter a |])
                        (B.c Float.neg_infinity)))))
        in
        let stmts, p_last =
          List.fold (List.init 5 ~f:Fn.id) ~init:([ init ], p0) ~f:(fun (acc, prev) k ->
              let next = mk ("p_" ^ Int.to_string (k + 1)) in
              let w = B.sym () and a = B.sym () and b = B.sym () in
              let cell = [| B.iter w; B.iter a; B.iter b |] in
              let s =
                B.loop_n w rws (B.loop_n a n (B.loop_n b n (B.set next cell (B.get prev cell))))
              in
              (s :: acc, next))
        in
        (List.rev stmts, p_last))
      ~make_operand:(fun ~extra_node:p_last ~m_read:_ ~v_read:_ ~row ~r ~q ->
        B.get p_last [| B.iter row; B.iter r; B.iter q |])
      ()
  in
  run_hand_prefix ~name:"rud_operand5" ~op_fn:Float.max ~fill:Float.neg_infinity ~rws llc_op

(* {1 Leg 5: DAG size, shallow and deep diamonds, storage rounding, and input-overwrite guards} *)

let () =
  printf "--- leg 5: shared-producer unfolding, DAG bounds, and dV soundness guards ---\n";
  (* 5a-fwd: Shallow 1-stage [%op] score diamond ([t = scores * 0.95; masked = where mask (t * t)
     (-inf)]): [t] has refcount 2, so [unfold] binds [t] once into a local rather than declining or
     duplicating it; the block fold fires with zero [seq, seq] writes and matches composed. *)
  let run_shallow_diamond_fwd ~name ~on ~block () =
    Tensor.unsafe_reinitialize ();
    with_softmax_gates ~on ~block ~bwd:false (fun () ->
        let q =
          NTDSL.init ~l:"q" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_d ]
            ~f:(wave 0.1) ()
        in
        let k =
          NTDSL.init ~l:"k" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_d ]
            ~f:(wave 0.2) ()
        in
        let v =
          NTDSL.init ~l:"v" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_e ]
            ~f:(wave 0.3) ()
        in
        let mask = make_causal_mask ~not_pairs:0 () in
        let%op scores =
          (q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ]) /. sqrt (dim d)
        in
        Shape.set_dim h leaf_heads;
        Shape.set_dim d leaf_d;
        let%op t = scores *. !.0.95 in
        let%op masked = where mask (t *. t) !.Float.neg_infinity in
        let attn = Nn_blocks.softmax ~spec:" ... | t -> ..." () masked in
        let%op out = attn +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
        Shape.set_dim e leaf_e;
        let captured = ref None in
        let ctx = Context.auto () in
        let ctx, routine =
          Context.compile ~name
            ~kernels_transform:(fun o ->
              captured := Some o;
              Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
                ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
            ctx (Train.forward out) Ir.Indexing.Empty
        in
        let ctx = Context.run ctx routine in
        { values = Context.get_values ctx out.Tensor.value; optimized = Option.value_exn !captured })
  in
  let comp_sd = run_shallow_diamond_fwd ~name:"rud_sd_fwd_comp" ~on:false ~block:0 () in
  let fold_sd = run_shallow_diamond_fwd ~name:"rud_sd_fwd_fold" ~on:true ~block:leaf_block () in
  report "leg 5a shallow diamond, fold" fold_sd.values;
  p "shallow score diamond: block fold fires (one scan, minted tiles)"
    (scans_of fold_sd.optimized.LL.llc = 1 && not (Set.is_empty (tiles fold_sd.optimized.LL.llc)));
  p "shallow score diamond: zero [seq, seq] buffers written after fold"
    (Set.is_empty (square_buffers ~extent:leaf_seq fold_sd.optimized.LL.llc));
  p_close "shallow score diamond: fold output matches composed within 1e-5" fold_sd.values
    comp_sd.values ~tol:(close_tol ~tol:1e-5);
  (* 5a-bwd: Shallow 1-stage [%op] bias diamond ([b1 = not (ri < co); bias = (b1 * b1) * 0.1;
     scores2 = scores + bias]) in fused backward: [b1] has refcount 2, so [pair ~stop:[]] binds [b1]
     once into a local rather than leaving a counted [seq, seq] read. *)
  let run_shallow_diamond_bwd ~name ~on ~bwd () =
    Tensor.unsafe_reinitialize ();
    with_softmax_gates ~on ~block:0 ~bwd (fun () ->
        let leaf_tensor name salt ~o =
          Ocannl.Operation.init ~l:name ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o ~f:(wave salt)
            ~grad_spec:Tensor.Require_grad ()
        in
        let q = leaf_tensor "q" 0.1 ~o:[ leaf_heads; leaf_d ] in
        let k = leaf_tensor "k" 0.2 ~o:[ leaf_heads; leaf_d ] in
        let v = leaf_tensor "v" 0.3 ~o:[ leaf_heads; leaf_e ] in
        let b1 =
          let ri =
            NTDSL.range_of_shape ~label:[ "ri" ] ~batch_dims:[ leaf_seq ] ~input_dims:[]
              ~output_dims:[] ()
          in
          let co =
            NTDSL.range_of_shape ~label:[ "co" ] ~batch_dims:[] ~input_dims:[ leaf_seq ]
              ~output_dims:[] ()
          in
          NTDSL.O.(ri < co)
        in
        let bias = NTDSL.O.(b1 *. b1 *. !.0.1) in
        let mask =
          NTDSL.init ~batch_alignment:`Suffix ~l:"leaf_mask" ~prec:Ir.Ops.single ~b:[ leaf_seq ]
            ~i:[ leaf_seq ] ~o:[]
            ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
            ()
        in
        let up =
          NTDSL.init ~l:"up" ~prec:Ir.Ops.single ~b:[ leaf_seq ] ~o:[ leaf_heads; leaf_e ]
            ~f:(wave 0.4) ()
        in
        let%op scores =
          ((q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ]) /. sqrt (dim d))
          + bias
        in
        Shape.set_dim h leaf_heads;
        Shape.set_dim d leaf_d;
        let%op masked = where mask scores !.Float.neg_infinity in
        let attn = Nn_blocks.softmax ~spec:" ... | t -> ..." () masked in
        let%op o = attn +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
        Shape.set_dim e leaf_e;
        let%op loss = (o *. up) ++ "... | ... => 0" in
        let leaves = [ q; k; v ] in
        let update, raw_ctx, raw_step = training_step leaves loss in
        let captured = ref None in
        let ctx = Context.auto () in
        let ctx, routine =
          Context.compile ~name
            ~kernels_transform:(fun o ->
              captured := Some o;
              Ir.Schedule.default_schedule ~facts:(Context.backend_facts ctx)
                ~limits:(Context.hardware_limits ctx) ~static_indices:[] o)
            ctx update Ir.Indexing.Empty
        in
        let ctx = Context.run ctx routine in
        let grads =
          List.map leaves ~f:(fun t ->
              ( Test_utils.Node_lookup.stable_name t.Tensor.value,
                Context.get_values ctx (Option.value_exn t.Tensor.diff).Tensor.grad ))
        in
        (grads, Option.value_exn !captured, raw_step, raw_ctx, b1.Tensor.value))
  in
  let comp_sdb, _, raw_sdb, raw_ctx, b1_tn =
    run_shallow_diamond_bwd ~name:"rud_sd_bwd_comp" ~on:false ~bwd:false ()
  in
  let fused_sdb, opt_sdb, _, _, _ =
    run_shallow_diamond_bwd ~name:"rud_sd_bwd_fused" ~on:true ~bwd:true ()
  in
  let rewritten_sdb =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root raw_ctx) raw_sdb)
  in
  let dv_sdb =
    List.find_exn (LL.flat_lines [ rewritten_sdb ]) ~f:(fun stmt ->
        match stmt with
        | LL.For_loop _ ->
            List.exists (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
                a.a_write && Test_utils.Node_lookup.has_name a.a_tn "v.grad")
        | _ -> false)
  in
  let dv_binds_shared =
    B.count_stmt dv_sdb ~f:(function
      | LL.Declare_local { id; _ } ->
          Test_utils.Node_lookup.has_name_prefix id.tn ~prefix:"bwd_shared_"
      | _ -> false)
  in
  p "shallow bias diamond: fused backward fires" (rowdot_writes opt_sdb.LL.llc = 1);
  p "shallow bias diamond: dV binds the shared producer into one local" (dv_binds_shared = 1);
  p_none "shallow bias diamond: dV does not read [b1]" (LL.affine_accesses dv_sdb)
    ~f:(fun (a : Tn.t Ir.Affine.access) -> (not a.a_write) && Tn.equal a.a_tn b1_tn);
  grads_agree ~what:"shallow bias diamond" fused_sdb comp_sdb;
  (* 5b: 25-stage diamond DAG in [Online_softmax] block fold: [d_0 = score], [d_k = 0.5 * d_{k-1} +
     0.5 * d_{k-1}]. Binding each shared producer once into a local keeps [unfold] and emitted IR
     linear in the DAG, so the block fold fires with zero [seq, seq] writes and matches the base
     composed output. *)
  let base_fwd =
    run_attn_fwd ~name:"rud_leg5_fwd_base" ~mask_not_pairs:0 ~extra_score_ops:0 ~on:false ~block:0
      ()
  in
  let base = run_attn_bwd ~name:"rud_leg5_base" ~extra_score_ops:0 ~on:false ~bwd:false () in
  let base_stmts = LL.flat_lines [ base.raw_step ] in
  (* Locate the [where(mask, score, -inf)] nest in a raw attention routine. *)
  let find_where stmts =
    List.find_mapi_exn stmts ~f:(fun i stmt ->
        match split_nest stmt with
        | Some (_, _, _, LL.Ternop (Ir.Ops.Where, (LL.Get (m, _), _), (LL.Get (s, _), _), _)) ->
            Some (i, m, s)
        | _ -> None)
  in
  let w_idx, _, s_tn = find_where base_stmts in
  let s_dims = Tn.dims_array s_tn and s_prec = Lazy.force s_tn.Tn.storage_prec in
  let mk_d = B.node_factory ~prec:s_prec ~first_id:264700 ~dims:s_dims () in
  let half_c = (B.c 0.5, s_prec) in
  let diamond_stmts, d_last =
    List.fold (List.init 25 ~f:Fn.id) ~init:([], s_tn) ~f:(fun (acc, prev) k ->
        let next = mk_d ("score_dia_" ^ Int.to_string (k + 1)) in
        let syms = Array.map s_dims ~f:(fun d -> (B.sym (), 0, d - 1)) in
        let idcs = Array.map syms ~f:(fun (s, _, _) -> Idx.Iterator s) in
        let term = LL.Binop (Ir.Ops.Mul, half_c, (B.get prev idcs, s_prec)) in
        let body = B.set next idcs (LL.Binop (Ir.Ops.Add, (term, s_prec), (term, s_prec))) in
        (wrap_loops (Array.to_list syms) body :: acc, next))
  in
  (* Keep only the forward statements (through the value pass writing [o]) so the block fold removes
     the unread diamond definitions. *)
  let o_idx, o_tn =
    List.find_mapi_exn base_stmts ~f:(fun i stmt ->
        match split_nest stmt with
        | Some (_, tn, _, LL.Binop (Ir.Ops.Add, _, (LL.Binop (Ir.Ops.Mul, _, _), _)))
          when Test_utils.Node_lookup.has_name tn "o" ->
            Some (i, tn)
        | _ -> None)
  in
  let dia_ctx = B.admit ~requests:(B.stored o_tn) base.raw_ctx in
  let dia_fwd_stmts = List.take base_stmts (o_idx + 1) in
  let dia_llc =
    LL.unflat_lines
      (List.concat_mapi dia_fwd_stmts ~f:(fun i stmt ->
           if i = w_idx then List.rev diamond_stmts @ [ B.substitute ~from:s_tn ~to_:d_last stmt ]
           else [ stmt ]))
  in
  let dia_rewritten =
    with_softmax_gates ~on:true ~block:leaf_block ~bwd:false (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root dia_ctx) ~auto_block:leaf_block dia_llc)
  in
  let dia_scalars = B.count_scalar dia_rewritten ~f:(fun _ -> true) in
  let dia_folded =
    scans_of dia_rewritten = 1 && (not (Set.is_empty (tiles dia_rewritten))) && dia_scalars < 5000
  in
  p "25-stage score diamond: block fold fires with linear IR size (< 5000 scalar nodes) and tiles"
    dia_folded;
  (* Without the fold, virtualizing the diamond can duplicate its predecessors at every link. *)
  if dia_folded then (
    let dia_opt, dia_vals =
      B.optimize_and_execute ~requests:(B.stored o_tn) ~name:"rud_dia25_fold" dia_rewritten ~seed:[]
        ~read:[ o_tn ]
    in
    let dia_out = List.hd_exn dia_vals in
    report "leg 5b 25-stage score diamond, fold" dia_out;
    p "25-stage score diamond: zero [seq, seq] buffers written after fold"
      (Set.is_empty (square_buffers ~extent:leaf_seq dia_opt.LL.llc));
    p_close "25-stage score diamond: fold output matches base composed within 1e-5" dia_out
      base_fwd.values ~tol:(close_tol ~tol:1e-5));
  (* 5b: 20-step gradient chain where each link reads its predecessor twice: [g_k += 0.5 * prev +
     0.5 * prev]. Sequential [Set_local] updates keep emitted IR linear (whereas substituting into
     both reads would produce > 2^20 scalar nodes) and preserve gradients. *)
  let e_idx, ng_tn =
    List.find_mapi_exn base_stmts ~f:(fun i stmt ->
        match split_nest stmt with
        | Some (_, tn, _, LL.Binop (Ir.Ops.Add, _, (LL.Binop (Ir.Ops.Mul, _, _), _)))
          when Array.count (Tn.dims_array tn) ~f:(fun d -> d = leaf_seq) >= 2
               && Test_utils.Node_lookup.has_name_suffix tn ~suffix:".grad" ->
            let reads =
              LL.affine_accesses stmt
              |> List.filter_map ~f:(fun (a : Tn.t Ir.Affine.access) ->
                  Option.some_if (not a.a_write) a.a_tn)
            in
            if
              List.exists reads ~f:(fun r ->
                  Test_utils.Node_lookup.has_name_prefix r ~prefix:"exp_exp_vals"
                  && Test_utils.Node_lookup.has_name_suffix r ~suffix:".grad")
            then Some (i, tn)
            else None
        | _ -> None)
  in
  let ng_reader_idx =
    List.find_mapi_exn base_stmts ~f:(fun i stmt ->
        if i <= e_idx then None
        else if
          List.exists (LL.affine_accesses stmt) ~f:(fun (a : Tn.t Ir.Affine.access) ->
              (not a.a_write) && Tn.equal a.a_tn ng_tn)
        then Some i
        else None)
  in
  let ng_dims = Tn.dims_array ng_tn and ng_prec = Lazy.force ng_tn.Tn.storage_prec in
  let mk_g = B.node_factory ~prec:ng_prec ~first_id:264750 ~dims:ng_dims () in
  let half_g = (B.c 0.5, ng_prec) in
  let dbl_stmts, g_last =
    List.fold (List.init 20 ~f:Fn.id) ~init:([], ng_tn) ~f:(fun (acc, prev) k ->
        let next = mk_g ("dbl_grad_" ^ Int.to_string (k + 1)) in
        let syms = Array.map ng_dims ~f:(fun d -> (B.sym (), 0, d - 1)) in
        let idcs = Array.map syms ~f:(fun (s, _, _) -> Idx.Iterator s) in
        let term = LL.Binop (Ir.Ops.Mul, half_g, (B.get prev idcs, ng_prec)) in
        let rhs = LL.Binop (Ir.Ops.Add, (term, ng_prec), (term, ng_prec)) in
        let acc_body =
          B.set next idcs (LL.Binop (Ir.Ops.Add, (B.get next idcs, ng_prec), (rhs, ng_prec)))
        in
        (wrap_loops (Array.to_list syms) acc_body :: B.zero next :: acc, next))
  in
  let dbl_llc =
    LL.unflat_lines
      (List.concat_mapi base_stmts ~f:(fun i stmt ->
           if i = e_idx then stmt :: List.rev dbl_stmts
           else if i = ng_reader_idx then [ B.substitute ~from:ng_tn ~to_:g_last stmt ]
           else [ stmt ]))
  in
  let dbl_rewritten =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root base.raw_ctx) dbl_llc)
  in
  let scalar_nodes = B.count_scalar dbl_rewritten ~f:(fun _ -> true) in
  let dbl_fused = rowdot_writes dbl_rewritten = 1 && scalar_nodes < 5000 in
  p "20-link doubling gradient chain: fuses with linear IR size (< 5000 scalar nodes)" dbl_fused;
  (if dbl_fused then
     let grad_read = List.map base.grad_tns ~f:snd in
     let _, dbl_fused_vals =
       B.optimize_and_execute
         ~requests:(List.concat_map grad_read ~f:B.stored)
         ~name:"rud_dbl_fused" dbl_rewritten ~seed:[] ~read:grad_read
     in
     let named vals = List.map2_exn base.grad_tns vals ~f:(fun (n, _) v -> (n, v)) in
     grads_agree ~what:"20-link doubling grad" (named dbl_fused_vals) base.grads);
  (* 5c: Narrowing f16 intermediate in a deep score chain: [pair] checks unfolded producer
     precisions and declines backward fusion rather than bypassing the f16 store rounding. *)
  let comp9 = run_attn_bwd ~name:"rud_leg5_c9" ~extra_score_ops:8 ~on:false ~bwd:false () in
  let c9_stmts = LL.flat_lines [ comp9.raw_step ] in
  let w9_idx, m9_tn, s9_tn = find_where c9_stmts in
  let s9_dims = Tn.dims_array s9_tn in
  let h_copy = B.node_factory ~prec:Ir.Ops.half ~first_id:264800 ~dims:s9_dims () "narrow_s" in
  let h_stmt =
    let syms = Array.map s9_dims ~f:(fun d -> (B.sym (), 0, d - 1)) in
    let idcs = Array.map syms ~f:(fun (s, _, _) -> Idx.Iterator s) in
    wrap_loops (Array.to_list syms) (B.set h_copy idcs (B.get s9_tn idcs))
  in
  let narrow_llc =
    LL.unflat_lines
      (List.concat_mapi c9_stmts ~f:(fun i stmt ->
           if i = w9_idx then [ h_stmt; B.substitute ~from:s9_tn ~to_:h_copy stmt ] else [ stmt ]))
  in
  let narrow_rewritten =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root comp9.raw_ctx) narrow_llc)
  in
  p "narrowing f16 store in deep score chain: backward fusion declines (forward still scans)"
    (rowdot_writes narrow_rewritten = 0 && scans_of narrow_rewritten = 1);
  (* 5d: Mask overwritten between its deep score-chain read ([where]) and backward emission: [pair]
     checks inputs from their first composed read and declines backward fusion. *)
  let mask_overwrite = B.set m9_tn [| B.fixed 0; B.fixed 0 |] (B.c 0.) in
  let clobber_llc =
    LL.unflat_lines
      (List.concat_mapi c9_stmts ~f:(fun i stmt ->
           if i = w9_idx then [ stmt; mask_overwrite ] else [ stmt ]))
  in
  let clobber_rewritten =
    with_softmax_gates ~on:true ~block:0 ~bwd:true (fun () ->
        Online_softmax.rewrite ~intent_root:(intent_root comp9.raw_ctx) clobber_llc)
  in
  p "mask overwritten between score-chain read and backward emit: backward fusion declines"
    (rowdot_writes clobber_rewritten = 0 && scans_of clobber_rewritten = 1)
