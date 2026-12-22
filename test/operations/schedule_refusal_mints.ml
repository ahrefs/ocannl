(* gh-ocannl-2663, row G9 of gh-ocannl-2666; gh-ocannl-2852 (G9 remainder): a [Stage], [Privatize],
   [Fold_mma] or [Split_reduce] that refuses does so in its plan, before it mints anything, so a
   refused op applied WITHOUT a hermetic copy leaves the caller's placements and traced store as
   they were and consumes no tile id.

   Every refused application below runs on the optimized record itself, through
   [Schedule.apply_classified], and is checked three ways: the refusal is the expected typed one;
   the placements table and the traced store are unchanged; and the tile minted by a successful
   [Stage] right after it carries the id following the one minted right before it (tile ids come
   from one process-wide counter, so a refused op that minted would leave a gap).

   The cases. The rotor: a cooperative, pipelined [Stage] whose anchor is a [Grid] loop. Slot
   coverage: a shared [Stage] whose anchor does not enclose an active [Workgroup] loop. Both at
   once: the slot-coverage refusal, the earlier of the two, still wins; without the second slot the
   rotor refusal shows. The splice walk: the staged read sits in an [If] condition's scope, which
   the access walk reads and the splice's rewriting walk does not enter, so that walk finds no loop
   to splice at. [Privatize] over two copies of its loop: the rewrite visits the right copy first,
   so with a valid right copy and a left copy that does not access the target, the left copy's
   refusal used to come after the right copy's mint. Schedule ops are what duplicate a binder; the
   fixture splices the copies in after optimize ([Ll_test.optimize_scoped]), as
   [schedule_op_scope_purity] does. With both copies valid, each gets its own tile, the right copy's
   minted first. [Fold_mma] (gh-ocannl-2852): lowered block-fold fixtures where the value
   contraction is query-indexed, the score contraction breaks operand-role stride discipline, a
   contraction operand carries [Sub_axis], or the scan body holds an unexpected [Zero_out] — all
   formerly refused after minting the two workgroup-shared tiles. [Split_reduce] (gh-ocannl-2852):
   non-[Serial] reduction loop, nonzero start, non-RMW static write, unsupported accumulation
   operator, non-Add scatter write, and an inner-loop accumulation cell — all refused in
   [split_reduce_plan] before [partials] is minted. [Tensorize]: a transposed accumulator is refused
   at [resolve_mma_operands] before contraction runs, and [contract_tensorized_accumulator] itself
   refuses a pre-existing colliding-lane [Tile_mma] with [row_axis = rank - 1] before minting its
   fragment or symbols. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome

let node = node_factory ~first_id:2663000 ~dims:[| 2; 4 |] ()
let accumulate tn idcs v = set tn idcs (add (get tn idcs) v)
let is_tile (tn : Tn.t) = String.equal tn.Tn.namespace "tile"

(* What a refused op must leave alone. *)
let snapshot (opt : LL.optimized) =
  ( Sexp.to_string (Tn.Placements.sexp_of_open_ opt.LL.optimize_ctx.placements),
    Map.keys opt.LL.traced_store
    |> List.map ~f:(fun (tn : Tn.t) -> tn.Tn.namespace ^ "/" ^ Int.to_string tn.Tn.id)
    |> List.sort ~compare:String.compare )

let tiles (opt : LL.optimized) = Map.keys opt.LL.traced_store |> List.filter ~f:is_tile

let stage ?(shared = true) ?cooperative ?(pipeline_depth = 1) source tile_loops =
  Sched.Stage
    {
      source;
      tile_loops;
      shared;
      cooperative;
      hoisted = false;
      swizzle = None;
      pad_stride = None;
      pipeline_depth;
      tile_prec = None;
    }

(* A program a packing [Stage] applies to, and that stage. Optimized ahead of the refusal it
   brackets: optimizing can consume tile ids itself (the default schedule's probes mint). *)
let packing name =
  let src = node (name ^ "_src") and out = node ~dims:[| 2 |] (name ^ "_out") in
  let k = sym () and t = sym () in
  let opt =
    optimize ~materialized:[ src; out ] ~name
      (loop_n k 2 (loop_n t 4 (accumulate out [| iter k |] (get src [| iter k; iter t |]))))
  in
  (opt, stage ~shared:false src [ t ])

(* The id of the one tile the packing [Stage] mints. *)
let minted_tile_id (opt, op) =
  let before = tiles opt in
  match
    List.filter
      (tiles (Sched.or_raise_transform (Sched.apply_classified [ op ] opt)))
      ~f:(fun tn -> not (List.mem before tn ~equal:Tn.equal))
  with
  | [ tile ] -> Some tile.Tn.id
  | _ -> None

let refusal_detail f =
  match f () with
  | Ok (_ : LL.optimized) -> None
  | Error (Outcome.Illegal_schedule { detail; _ }) -> Some detail
  | Error cause ->
      failwith ("unexpected non-Illegal_schedule refusal: " ^ Outcome.detail_of_cause cause)

(* [op] refuses on [opt] with a detail starting [prefix] (and containing [substring], if given),
   leaving [opt] as it was and consuming no tile or symbol id. *)
let refuses_cleanly ?(substring = "") ?extra_detail_checks ~what ~prefix (opt : LL.optimized) op =
  let first = packing (what ^ "_before") and second = packing (what ^ "_after") in
  let before_id = minted_tile_id first in
  let before = snapshot opt in
  let s0, detail, minted_syms =
    Ir.Indexing.discarding_symbols (fun () ->
        let (Ir.Indexing.Symbol s0) = Ir.Indexing.get_symbol () in
        let detail = refusal_detail (fun () -> Sched.apply_classified [ op ] opt) in
        let (Ir.Indexing.Symbol s1) = Ir.Indexing.get_symbol () in
        (s0, detail, s1 - s0 - 1))
  in
  let after = snapshot opt in
  let after_id = minted_tile_id second in
  Option.iter detail ~f:(fun d -> Stdio.eprintf "%s: %s\n%!" what d);
  p
    (what ^ ": refused with the expected refusal")
    (Option.exists detail ~f:(fun d ->
         String.is_prefix d ~prefix
         && (String.is_empty substring || String.is_substring d ~substring)));
  Option.iter extra_detail_checks ~f:(fun f -> f ~s0 detail);
  p (what ^ ": the placements table is unchanged") (String.equal (fst before) (fst after));
  p (what ^ ": the traced store is unchanged") (List.equal String.equal (snd before) (snd after));
  p
    (what ^ ": no tile id was consumed")
    (match (before_id, after_id) with Some a, Some b -> b = a + 1 | _ -> false);
  p (what ^ ": no symbol id was consumed") (minted_syms = 0)

(* [out[k] += x[k, t]] under a [k] loop of [anchor_axis], [t] Serial; with [~second_slot], a sibling
   nest whose two [Workgroup] loops make slots 0 and 1 active in the kernel. *)
let rotor_program ~second_slot name =
  let x = node (name ^ "_x") and out = node ~dims:[| 2 |] (name ^ "_out") in
  let sink = node ~dims:[| 2; 2 |] (name ^ "_sink") in
  let k = sym () and t = sym () and w0 = sym () and w1 = sym () in
  let staged =
    loop_n ~axis:LL.Grid k 2 (loop_n t 4 (accumulate out [| iter k |] (get x [| iter k; iter t |])))
  in
  let sibling =
    if second_slot then
      loop_n ~axis:LL.Workgroup w1 2
        (loop_n ~axis:LL.Workgroup w0 2 (set sink [| iter w1; iter w0 |] (tick w0)))
    else loop_n ~axis:LL.Workgroup w0 2 (set sink [| fixed 0; iter w0 |] (tick w0))
  in
  (optimize ~materialized:[ x; out; sink ] ~name (seq staged sibling), x, t)

let rotor_prefix = "Schedule.Stage: pipeline_depth > 1 requires the staging anchor loop"
let slot_prefix = "Schedule.Stage: workgroup slot(s) 1 are active in this kernel"

let () =
  let opt, x, t = rotor_program ~second_slot:false "g9_rotor" in
  refuses_cleanly ~what:"rotor" ~prefix:rotor_prefix opt
    (stage ~cooperative:4 ~pipeline_depth:2 x [ t ]);
  let opt, x, t = rotor_program ~second_slot:true "g9_both" in
  refuses_cleanly ~what:"slot and rotor" ~prefix:slot_prefix opt
    (stage ~cooperative:4 ~pipeline_depth:2 x [ t ])

(* [for k { for w (Workgroup) { for t { out[k, w] += x[k, t] } } }]: the anchor [k] is outside [w],
   which is active in the kernel. *)
let () =
  let x = node "g9_slot_x" and out = node ~dims:[| 2; 2 |] "g9_slot_out" in
  let k = sym () and w = sym () and t = sym () in
  let opt =
    optimize ~materialized:[ x; out ] ~name:"g9_slot"
      (loop_n k 2
         (loop_n ~axis:LL.Workgroup w 2
            (loop_n t 4 (accumulate out [| iter k; iter w |] (get x [| iter k; iter t |])))))
  in
  refuses_cleanly ~what:"slot coverage"
    ~prefix:"Schedule.Stage: workgroup slot(s) 0 are active in this kernel" opt (stage x [ t ])

(* The splice walk's own refusal: [if (scope { local = 0; for t: local += a[t] } > 2.5) flag = 1;
   for r: out[r] = a[r]] (the [scw_inventory] fixture of [schedule_condition_walkers]). The staged
   read [a[t]] sits in the condition's scope, which the access walk reads; a shared, unanchored
   [Stage] over [t] wraps the statement holding its outermost tile loop, and that walk does not
   enter conditions, so it finds no loop over [t]. *)
let () =
  let a = node ~dims:[| 2 |] "g9_splice_a" and out = node ~dims:[| 2 |] "g9_splice_out" in
  let flag = node ~dims:[| 1 |] "g9_splice_flag" and tmp = node ~dims:[| 1 |] "g9_splice_scope" in
  List.iter [ a; out ] ~f:materialize;
  List.iter [ tmp; flag ] ~f:virtualize;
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
      (if_
         (cmp_at Ir.Ops.single Ir.Ops.Cmplt (c 2.5) cond)
         (LL.Set_local (LL.get_scope flag, c 1.)))
      (loop_n r 2 (set out [| iter r |] (get a [| iter r |])))
  in
  let opt =
    optimize_scoped ~name:"g9_splice"
      ~raw:(program (add (get a [| fixed 0 |]) (get a [| fixed 1 |])))
      (program sum)
  in
  refuses_cleanly ~what:"splice walk" ~prefix:"Schedule.Stage: no For_loop with index" opt
    (stage a [ t ])

(* Two copies of [for k { ... }]; the right copy accumulates [acc], the left one [acc] too when
   [both], else another node. *)
let privatize_program ~both name =
  let x = node ~dims:[| 4 |] (name ^ "_x") in
  let acc = node ~dims:[| 1 |] (name ^ "_acc") and other = node ~dims:[| 1 |] (name ^ "_other") in
  let k = sym () in
  let cell = [| fixed 0 |] in
  let copy tn = loop_n k 4 (accumulate tn cell (get x [| iter k |])) in
  let opt =
    optimize_scoped ~materialized:[ x; acc; other ] ~name
      ~raw:(seq (copy acc) (set other cell (get x [| fixed 0 |])))
      (seq (copy (if both then acc else other)) (copy acc))
  in
  (opt, Sched.Privatize { target = acc; over = k; acc_prec = Ir.Ops.single })

let () =
  let opt, privatize = privatize_program ~both:false "g9_priv_left" in
  refuses_cleanly ~what:"privatize, refusing left copy" ~prefix:"Schedule.Privatize: no accesses of"
    opt privatize;
  let opt, privatize = privatize_program ~both:true "g9_priv_both" in
  let applied = Sched.or_raise_transform (Sched.apply_classified [ privatize ] opt) in
  (* Tile ids in order of first appearance in the result: the left copy's first. *)
  let seen = ref [] in
  walk applied.LL.llc ~on_set:(fun tn ->
      if is_tile tn && not (List.mem !seen tn.Tn.id ~equal:Int.equal) then seen := tn.Tn.id :: !seen);
  p "privatize, two valid copies: each copy has its own tile, the right copy's minted first"
    (match List.rev !seen with [ left; right ] -> left = right + 1 | _ -> false)

(* --- Fold_mma (gh-ocannl-2852): every late refusal runs in [fold_mma_plan] before minting. --- *)

let fold_attention ~query_indexed_v ~name =
  let seq = 8 and heads = 2 and d_k = 4 and block = 4 in
  Tensor.unsafe_reinitialize ();
  Ir.Online_softmax.set_enabled (Some true);
  Ir.Online_softmax.set_block (Some block);
  Exn.protect
    ~finally:(fun () ->
      Ir.Online_softmax.set_enabled None;
      Ir.Online_softmax.set_block None)
    ~f:(fun () ->
      let wave salt idcs =
        Float.sin
          (salt *. Float.of_int (Array.foldi idcs ~init:0 ~f:(fun a acc i -> acc + ((a + 1) * i))))
      in
      let leaf l salt ~b ~o = NTDSL.init ~l ~prec:Ir.Ops.single ~b ~o ~f:(wave salt) () in
      let q = leaf (name ^ "_q") 0.1 ~b:[ seq ] ~o:[ heads; d_k ] in
      let k = leaf (name ^ "_k") 0.2 ~b:[ seq ] ~o:[ heads; d_k ] in
      let mask =
        NTDSL.init ~batch_alignment:`Suffix ~l:(name ^ "_mask") ~prec:Ir.Ops.single ~b:[ seq ]
          ~i:[ seq ] ~o:[]
          ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
          ()
      in
      let%op scores =
        (q +* k " ... s | h d; ... t | h d => ... s | t -> h" [ "h"; "d" ]) /. sqrt (dim d)
      in
      let%op masked = where mask scores !.Float.neg_infinity in
      let weights = Ocannl.Nn_blocks.softmax ~spec:" ... | t -> ..." () masked in
      let o, v_tn =
        if query_indexed_v then
          let v = leaf (name ^ "_v") 0.3 ~b:[ seq; seq ] ~o:[ heads; d_k ] in
          let%op o = weights +* v " ... s | t -> h; ... s t | h e => ... s | h e" [ "e" ] in
          (o, v.Tensor.value)
        else
          let v = leaf (name ^ "_v") 0.3 ~b:[ seq ] ~o:[ heads; d_k ] in
          let%op o = weights +* v " ... s | t -> h; ... t | h e => ... s | h e" [ "e" ] in
          (o, v.Tensor.value)
      in
      Ocannl.Train.set_materialized o.Tensor.value;
      let comp = Ocannl.Train.forward o in
      let opt =
        Ir.Assignments.lower (LL.empty_optimize_ctx ()) ~unoptim_ll_source:None ~ll_source:None
          ~cd_source:None ~name [] comp.Ir.Assignments.asgns
      in
      let query = Option.value_exn ~here:[%here] (find_loop_with_extent ~n:seq opt.LL.llc) in
      let op, _, _ = Sched.fold_mma ~query ~width:4 in
      (opt, op, q.Tensor.value, v_tn))

let map_scan_body (opt : LL.optimized) ~f =
  let rec go = function
    | LL.Scan_loop { index; from_; to_; direction; carried; body } ->
        scan ~from_ ~direction ~upto:to_ index ~carried (f body)
    | other -> LL.map_stmt_children ~stmt:go ~scalar:Fn.id other
  in
  { (LL.hermetic_copy opt) with LL.llc = go opt.LL.llc }

let () =
  (* Positive control: the plain lowered fold applies [Fold_mma] and mints two shared tiles. *)
  let valid_opt, valid_op, q_tn, v_tn = fold_attention ~query_indexed_v:false ~name:"g9_fm_ok" in
  let before_tiles = tiles valid_opt in
  let applied =
    Sched.or_raise_transform (Sched.apply_classified [ valid_op ] (LL.hermetic_copy valid_opt))
  in
  let minted =
    List.filter (tiles applied) ~f:(fun tn -> not (List.mem before_tiles tn ~equal:Tn.equal))
  in
  let mma_count = count_stmt applied.LL.llc ~f:(function LL.Tile_mma _ -> true | _ -> false) in
  p "fold_mma, valid fold: applies cleanly, minting two shared tiles and two Tile_mma statements"
    (List.length minted = 2
    && List.for_all minted ~f:(Set.mem applied.LL.workgroup_shared)
    && mma_count = 2);
  (* Refusal 1: value contraction operand depends on the query row (lane-dependent B operand). *)
  let qv_opt, qv_op, _, _ = fold_attention ~query_indexed_v:true ~name:"g9_fm_qv" in
  refuses_cleanly ~what:"fold_mma, query-indexed value"
    ~prefix:"Schedule.Tensorize: operands of the product must be indexed"
    ~extra_detail_checks:(fun ~s0 detail ->
      p
        "fold_mma, query-indexed value: diagnostic names prospective shared score tile via \
         Tn.get_debug_name"
        (Option.exists detail
           ~f:(String.is_substring ~substring:"the operands are shared_block_scores_"));
      let expected_syms =
        Printf.sprintf "with i=%s j=%s k=%s"
          (Ir.Indexing.symbol_ident (Ir.Indexing.Symbol (s0 + 6)))
          (Ir.Indexing.symbol_ident (Ir.Indexing.Symbol (s0 + 7)))
          (Ir.Indexing.symbol_ident (Ir.Indexing.Symbol (s0 + 8)))
      in
      p
        "fold_mma, query-indexed value: diagnostic preserves symbol numbering past score \
         contraction"
        (Option.exists detail ~f:(String.is_substring ~substring:expected_syms)))
    qv_opt qv_op;
  (* Refusal 2: score contraction operand breaks role stride discipline (non-unit coefficient on the
     contraction axis of [q]). *)
  let bad_score_opt =
    let rec double_last_q = function
      | LL.Get (tn, idcs) when Tn.equal tn q_tn ->
          let last = Ir.Indexing.Index_vec.length idcs - 1 in
          let idcs =
            match Ir.Indexing.Index_vec.get idcs last with
            | Ir.Indexing.Iterator s ->
                Ir.Indexing.Index_vec.with_axis idcs last
                  (Ir.Indexing.affine ~symbols:[ (2, s) ] ~offset:0)
            | _ -> idcs
          in
          LL.Get (tn, idcs)
      | other ->
          LL.map_scalar_children ~stmt:double_last_q_stmt ~scalar:double_last_q
            ~read:(LL.descend_read ~stmt:double_last_q_stmt ~scalar:double_last_q)
            other
    and double_last_q_stmt llc =
      LL.map_stmt_children ~stmt:double_last_q_stmt ~scalar:double_last_q llc
    in
    map_scan_body valid_opt ~f:double_last_q_stmt
  in
  refuses_cleanly ~what:"fold_mma, bad score operand"
    ~prefix:"Schedule.Tensorize: operands of the product must be indexed" bad_score_opt valid_op;
  (* Refusal 3: flattened [Sub_axis] index in a contraction operand. *)
  let sub_axis_opt =
    let rec flatten_v = function
      | LL.Get (tn, idcs) when Tn.equal tn v_tn ->
          (* Replace the head axis (index 1 of [t, h, e]) with [Sub_axis]; [t] and [e] stay intact
             so [find_fold_site] still recognizes the fold. *)
          LL.Get (tn, Ir.Indexing.Index_vec.with_axis idcs 1 Ir.Indexing.Sub_axis)
      | other ->
          LL.map_scalar_children ~stmt:flatten_v_stmt ~scalar:flatten_v
            ~read:(LL.descend_read ~stmt:flatten_v_stmt ~scalar:flatten_v)
            other
    and flatten_v_stmt llc = LL.map_stmt_children ~stmt:flatten_v_stmt ~scalar:flatten_v llc in
    map_scan_body valid_opt ~f:flatten_v_stmt
  in
  refuses_cleanly ~what:"fold_mma, flattened Sub_axis operand"
    ~prefix:"Schedule.Tensorize: a flattened (Sub_axis) micro-kernel access is unsupported (v1)"
    sub_axis_opt valid_op;
  (* Refusal 4: unexpected statement ([Zero_out]) in the scan body, caught before minting. *)
  let dummy = node ~dims:[| 4 |] "g9_fm_dummy" in
  let bad_stmt_opt = map_scan_body valid_opt ~f:(fun body -> LL.Seq (body, LL.Zero_out dummy)) in
  refuses_cleanly ~what:"fold_mma, unexpected statement in row body"
    ~prefix:"Schedule.Fold_mma: unexpected statement in the fold's row body" bad_stmt_opt valid_op

(* --- Split_reduce (gh-ocannl-2852): every late refusal runs in [split_reduce_plan] before minting.
   --- *)

let () =
  (* 1. Non-Serial reduction loop. *)
  let x = node "g9_sr_nonserial_x" and target = node ~dims:[| 2 |] "g9_sr_nonserial_tgt" in
  let i = sym () and k = sym () in
  let opt =
    optimize ~materialized:[ x; target ] ~name:"g9_sr_nonserial"
      (loop_n i 2
         (loop_n ~axis:LL.Grid k 4 (accumulate target [| iter i |] (get x [| iter i; iter k |]))))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"split_reduce, non-Serial loop"
    ~prefix:"Schedule.Split_reduce: the reduction loop must be Serial" opt op;
  (* 2. Nonzero loop start. *)
  let x = node "g9_sr_from_x" and target = node ~dims:[| 2 |] "g9_sr_from_tgt" in
  let i = sym () and k = sym () in
  let body = accumulate target [| iter i |] (get x [| iter i; iter k |]) in
  let opt =
    optimize_scoped ~materialized:[ x; target ] ~name:"g9_sr_from"
      ~raw:(loop_n i 2 (loop_n k 4 body))
      (loop_n i 2 (loop ~from_:1 ~upto:3 k body))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"split_reduce, nonzero start" ~prefix:"Schedule.Split_reduce: loop "
    ~substring:"must start at 0" opt op;
  (* 3. Unsupported static form: non-RMW write. *)
  let x = node "g9_sr_nonrmw_x" and target = node ~dims:[| 2 |] "g9_sr_nonrmw_tgt" in
  let i = sym () and k = sym () in
  let opt =
    optimize ~materialized:[ x; target ] ~name:"g9_sr_nonrmw"
      (loop_n i 2 (loop_n k 4 (set target [| iter i |] (get x [| iter i; iter k |]))))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"split_reduce, non-RMW write" ~prefix:"Schedule.Split_reduce: the write of "
    ~substring:"is not a read-modify-write accumulation" opt op;
  (* 4. Unsupported static accumulation operator (Div). *)
  let x = node "g9_sr_op_x" and target = node ~dims:[| 2 |] "g9_sr_op_tgt" in
  let i = sym () and k = sym () in
  let opt =
    optimize ~materialized:[ x; target ] ~name:"g9_sr_op"
      (loop_n i 2
         (loop_n k 4
            (set target
               [| iter i |]
               (LL.Binop
                  ( Ir.Ops.Div,
                    (get target [| iter i |], Ir.Ops.single),
                    (get x [| iter i; iter k |], Ir.Ops.single) )))))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"split_reduce, unsupported operator"
    ~prefix:"Schedule.Split_reduce: unsupported accumulation operator" opt op;
  (* 5. Unsupported dynamic (scatter) form: non-Add accumulation. *)
  let target = node ~dims:[| 2; 3 |] "g9_sr_scat_tgt" in
  let g = node ~dims:[| 4 |] "g9_sr_scat_g" in
  let ids = node_factory ~prec:Ir.Ops.uint32 ~first_id:2663500 ~dims:[| 4 |] () "g9_sr_scat_ids" in
  let i = sym () and k = sym () in
  let cell = [| iter i; fixed 0 |] and dyn_value = (get ids [| iter k |], Ir.Ops.uint32) in
  let opt =
    optimize_scoped ~materialized:[ target; g; ids ] ~name:"g9_sr_scat"
      ~raw:
        (loop_n i 2
           (loop_n k 4
              (set target cell
                 (add (get target cell) (add (get g [| iter k |]) (get ids [| iter k |]))))))
      (loop_n i 2
         (loop_n k 4
            (scatter ~tn:target ~idcs:cell ~dyn_axis:1 ~dyn_value
               (mul (gather ~tn:target ~idcs:cell ~dyn_axis:1 ~dyn_value) (get g [| iter k |])))))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"split_reduce, non-Add scatter"
    ~prefix:"Schedule.Split_reduce: the dynamic write of " ~substring:"is not an add-accumulation"
    opt op;
  (* 6. Static pinning discipline refusal (inner cell loop -> Split_reduce_inner_cell). *)
  let x = node "g9_sr_inner_x" and target = node ~dims:[| 2 |] "g9_sr_inner_tgt" in
  let i = sym () and k = sym () in
  let opt =
    optimize ~materialized:[ x; target ] ~name:"g9_sr_inner"
      (loop_n k 4 (loop_n i 2 (accumulate target [| iter i |] (get x [| iter i; iter k |]))))
  in
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  refuses_cleanly ~what:"split_reduce, inner cell loop"
    ~prefix:"Schedule.Split_reduce: the accumulation cell mentions " opt op;
  (* [Tensorize]: a transposed accumulator [d[j, i]] is refused at [resolve_mma_operands] before
     [contract_tensorized_accumulator] runs, and [contract_tensorized_accumulator] itself refuses a
     pre-existing colliding-lane [Tile_mma] whose fallback puts the row symbol on axis [rank -
     1]. *)
  let a = node ~dims:[| 2; 2 |] "g9_tz_tr_a"
  and b = node ~dims:[| 2; 2 |] "g9_tz_tr_b"
  and d = node ~dims:[| 2; 2 |] "g9_tz_tr_d" in
  let i = sym () and j = sym () and k = sym () and lane = sym () in
  let opt =
    optimize ~materialized:[ a; b; d ] ~name:"g9_tz_transposed"
      (loop_n i 2
         (loop_n j 2
            (loop_n k 2
               (accumulate d
                  [| iter j; iter i |]
                  (mul (get a [| iter i; iter k |]) (get b [| iter k; iter j |]))))))
  in
  let op = Sched.Tensorize { i; j; k; lane; simd_width = 8; tile = None } in
  refuses_cleanly ~what:"tensorize, transposed accumulator"
    ~prefix:"Schedule.Tensorize: accumulator "
    ~substring:"must be indexed [..., i, ..., j] with [j] on its last axis" opt op;
  let a1 = node ~dims:[| 2; 2 |] "g9_tz_row_a1"
  and b1 = node ~dims:[| 2; 2 |] "g9_tz_row_b1"
  and d1 = node ~dims:[| 2; 2 |] "g9_tz_row_d1"
  and a2 = node ~dims:[| 2; 2 |] "g9_tz_row_a2"
  and b2 = node ~dims:[| 2; 2 |] "g9_tz_row_b2"
  and d2 = node ~dims:[| 2; 2 |] "g9_tz_row_d2" in
  let r = sym () and lane = sym () in
  let i1 = sym () and j1 = sym () and k1 = sym () in
  let i2 = sym () and j2 = sym () and k2 = sym () in
  let transposed_fallback =
    loop_n i1 2
      (loop_n j1 2
         (loop_n k1 2
            (accumulate d1
               [| iter j1; iter i1 |]
               (mul (get a1 [| iter i1; iter k1 |]) (get b1 [| iter k1; iter j1 |])))))
  in
  let preexisting_mma =
    loop_n r 2
      (loop_n ~axis:LL.Workgroup lane 8
         (tile_mma ~m:2 ~n:2 ~k:2 ~lane
            ~d:(d1, [| fixed 0; fixed 0 |])
            ~a:(a1, [| fixed 0; fixed 0 |])
            ~b:(b1, [| fixed 0; fixed 0 |])
            transposed_fallback))
  in
  let valid_matmul =
    loop_n i2 2
      (loop_n j2 2
         (loop_n k2 2
            (accumulate d2
               [| iter i2; iter j2 |]
               (mul (get a2 [| iter i2; iter k2 |]) (get b2 [| iter k2; iter j2 |])))))
  in
  let opt =
    optimize_scoped ~materialized:[ a1; b1; d1; a2; b2; d2 ] ~name:"g9_tz_row_axis"
      ~raw:(seq transposed_fallback valid_matmul)
      (seq preexisting_mma valid_matmul)
  in
  let op = Sched.Tensorize { i = i2; j = j2; k = k2; lane; simd_width = 8; tile = None } in
  refuses_cleanly ~what:"tensorize, contraction row_axis = rank - 1"
    ~prefix:"Schedule.Tensorize: accumulator row axis must precede the minor column axis"
    opt op
