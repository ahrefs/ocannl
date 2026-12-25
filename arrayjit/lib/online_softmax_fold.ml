(* The block fold of the online-softmax rewrite; the contract is in the interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing
open Lowered_nests
open Rewrite_kit
open Online_softmax_core

(* {1 The block fold (gh-ocannl-1003)}

   With a positive block size [B] ([online_softmax_block]), a normalizer whose value pass the fold
   can see becomes ONE pass instead of the scan and the hoisted value pass: per query row (and per
   batch and head), a {!Ir.Low_level.t.Scan_loop} over the key blocks of [B] carrying the row's
   running max and rescaled sum, whose body computes the row's block of scores into a tile [S[B]] by
   the score reduction and its elementwise chain (scale, mask), the new max, the rescale factor
   [alpha], the exponentials [P = exp (S - m')] in place, the rescaled sum, and the row's numerator
   [U[d_v]] rescaled by [alpha] and accumulating [P * V] for the block -- FlashAttention-2's block
   recurrence (the gh-ocannl-1002/1003 record). The last key block writes [O = U / l]. [S] and [U]
   are minted tile nodes the body updates in place: undeclared carried state, sound because a write
   in a scan body is never a virtualization candidate ([Non_virtual 148], so [U] is never inlined
   across iterations; the tiles' inits ahead of the scan are refused too, [147]) and schedule
   transforms do not enter a scan body (nothing reorders the rescale against the accumulation). The
   query rows are the max's own loops around the scan, so the carried state is one scalar pair per
   row, and the tiles are the row's own scratch: first written whole ahead of its scan, which is
   what lets a pool-parallel CPU rendering privatize them per chunk and a GPU thread keep them
   private. The cooperative rendering of the two contractions on matrix units needs query blocks,
   and the block's rows in the tiles, shared across the lanes that own the rows; the scheduling side
   gives them that layout ([Schedule.Fold_mma], which recognizes the fold by its tiles:
   {!fold_tile_role}), not this pass.

   The pass reassociates the value contraction ([sum (P / l) * V] becomes [(sum P * V) / l], block
   by block) on top of the normalizer's summation: the same numerics gate. Masked and special-valued
   scores follow the two-pass recurrence's arithmetic -- the running max read through the
   lowest-finite floor, [-inf] never meeting itself, a NaN poisoning the row's sum and numerator --
   and a key tail (the key count not a multiple of [B]) pads the tile with [-inf] scores, zero
   weight, never zero scores; the reads a padded cell would make are guarded away. Final [(m, l)]
   land in the original nodes when anything else reads them (the composed or the fused backward,
   which then read what they read after the two-pass form), [O] in its own; the scores' own chain
   goes when nothing else reads it. *)

(* A tile: routine scratch a scan body updates in place. No memory mode is requested: that the tile
   is never virtual is the optimizer's own structural refusal -- every setter in a scan body is
   refused ([Non_virtual 148]), and so is the whole-tile init ahead of the scan, a write the
   enclosing row loops repeat ([147]) -- which is the soundness argument for carrying it through
   memory, so the test pins that decision, not a request of ours. Memoized like the scope-local
   nodes, per shape: a session sweeping the block size mints one tile per size.

   A tile's role is what the minting recorded for it, which no public field of a node can forge --
   the argument of [Online_softmax_backward]'s [reassociable] (gh-ocannl-1722); the labels are
   display names only. Keyed by the node for the same reason: a [reset] of the memo table must not
   strip the role from a tile already in some lowered code. *)
let tile_roles : [ `Scores | `Numerator ] Tn.Weak_table.t = Tn.Weak_table.create 16
let fold_tile_role (tn : Tn.t) = Tn.Weak_table.find_opt tile_roles tn
let retained_markers () = Tn.live_entries tile_roles

let tile_node ~role ~(like : Tn.t) ~dims prec =
  let label = match role with `Scores -> "block_scores" | `Numerator -> "block_numerator" in
  let key = label ^ ":" ^ String.concat_array ~sep:"x" (Array.map dims ~f:Int.to_string) in
  let tn = Minted.mint ~kind:Computed ~like ~key ~label ~dims:(lazy dims) prec in
  Tn.Weak_table.replace tile_roles tn role;
  tn

(* Whether a reduction nest writes every cell of its node: each target axis a distinct plain
   iterator of a live loop over the axis's whole extent (or the fixed index of a unit axis), the
   other loops live reduction loops. *)
let reduction_covers (n : nest) =
  let dims = Lazy.force n.tn.Tn.dims in
  let targets =
    Idx.Index_vec.to_list n.idcs
    |> List.filter_map ~f:(function Idx.Iterator s -> Some s | _ -> None)
  in
  Idx.Dims.length dims = Idx.Index_vec.length n.idcs
  && (not (List.contains_dup ~compare:Idx.compare_symbol targets))
  && Idx.Index_vec.for_alli n.idcs ~f:(fun a -> function
    | Idx.Fixed_idx k -> k = 0 && Idx.Dims.get dims a = 1
    | Idx.Iterator s -> (
        match List.find n.loops ~f:(fun lp -> Idx.equal_symbol lp.index s) with
        | Some lp -> lp.from_ = 0 && lp.to_ = Idx.Dims.get dims a - 1
        | None -> false)
    | _ -> false)
  && List.for_all n.loops ~f:(fun lp -> lp.from_ <= lp.to_)

type fold_match = {
  nz : normalizer;
  vp : value_pass;
  block : int;
  canon : (role * Indexing.symbol) list;
  chain : unfolded;
  sr : Tnode.t;
  sr_idcs : Indexing.Index_vec.t;
  sr_zero : int;
  sr_pos : int;
  sr_nest : nest;
  sr_rhs : Low_level.scalar_t;
  inputs : (Tnode.t * int) list;
  state : Tnode.t list;
  live_nodes : Tnode.t list;
  live_defs : int list;
  replaced : int list;
}

type fold = { f_consumed : int list; f_kept : int list; f_at : int; f_code : Low_level.t }

let idcs_at (sym : role -> Idx.axis_index) sg =
  Idx.Index_vec.of_array_map sg ~f:(function Fixed k -> Idx.Fixed_idx k | Role r -> sym r)

(* {2 The match} *)

let find_fold r (nz : normalizer) ~block : fold_match option =
  let* vp = find_value_pass r nz in
  let* z_o, o_accs = accumulated r vp.o_tn in
  let* () = Option.some_if (List.equal Int.equal (List.map o_accs ~f:pos_of) [ vp.v_pos ]) () in
  let f_at = vp.v_pos in
  let rows_roles = roles_of nz.sig_m in
  (* The scores' definition, instantiated at one canonical symbol per role, unfolded through the
     elementwise chain (the mask's [where], the scale) down to the score reduction. *)
  let canon = List.map (rows_roles @ [ Reduced ]) ~f:(fun r -> (r, Idx.get_symbol ())) in
  let canon_sym role = List.Assoc.find_exn canon ~equal:equal_role role in
  let* unfolded =
    unfold r ~stop:[] ~before:nz.a
      (LL.Get (nz.x, idcs_at (fun r -> Idx.Iterator (canon_sym r)) nz.sig_x))
  in
  let chain_defs = unfolded.defs in
  let* reads = unfolded_reads unfolded in
  (* The score reduction: the one node the chain reads that a single product accumulation defines,
     read at one cell. *)
  let is_score tn =
    match accumulated r tn with
    | Some (_, [ (_, _, rhs) ]) -> Option.is_some (product rhs)
    | _ -> false
  in
  let score_reads = List.filter reads ~f:(fun (tn, _) -> is_score tn) in
  let* sr, sr_idcs =
    match score_reads with
    | (sr, idcs) :: rest
      when List.for_all rest ~f:(fun (tn, i) -> Tn.equal tn sr && Idx.Index_vec.equal i idcs) ->
        Some (sr, idcs)
    | _ -> None
  in
  let* z_s, sr_accs = accumulated r sr in
  let* sr_pos, sr_nest, sr_rhs = one sr_accs in
  let* () = Option.some_if (reduction_covers sr_nest) () in
  let* (qa, _), (kb, _) = product sr_rhs in
  (* {2 The contract} *)
  let float_node (tn : Tn.t) = Ops.is_float (Lazy.force tn.Tn.storage_prec) in
  let leaves = List.filter_map reads ~f:(fun (tn, _) -> Option.some_if (not (Tn.equal tn sr)) tn) in
  (* Every node the fold reads is final where the composed form read it and stays so up to the fold:
     nothing writes the score's operands or the chain's leaves from their first composed read to the
     value pass, where the fold reads them ([v] is read where it always was). *)
  let first_read tn =
    List.filter (sr_pos :: chain_defs) ~f:(fun p -> Set.mem (reads_at r p) tn)
    |> List.fold ~init:nz.a ~f:Int.min
  in
  let inputs = List.map (qa :: kb :: leaves) ~f:(fun tn -> (tn, first_read tn)) in
  let is_input tn = List.exists inputs ~f:(fun (tn', _) -> Tn.equal tn tn') in
  let sr_first_read =
    List.filter chain_defs ~f:(fun p -> Set.mem (reads_at r p) sr)
    |> List.fold ~init:nz.a ~f:Int.min
  in
  let untouched_from lo tn = List.for_all (writers r tn) ~f:(fun w -> w < lo || w > f_at) in
  let lo = List.fold (z_s :: sr_pos :: chain_defs) ~init:nz.a ~f:Int.min in
  let consumed0 = [ nz.a_init; nz.a; nz.c_init; nz.c; z_o; f_at ] in
  let is_consumed0 p = List.mem consumed0 p ~equal:Int.equal in
  (* The pointwise definitions between the max and the value pass reading the row state -- the
     shifted scores, the exponentials, the probabilities, and whatever reads those in turn -- ran
     after the max in the composed order and read its final [m] and [l]; the fold writes those at
     the value pass, so the definitions move behind it (or go, if nothing reads them). *)
  let rec closure c_nodes c_defs =
    let watched = nz.m :: nz.l :: c_nodes in
    let fresh =
      List.filter_map
        (List.range (nz.a + 1) f_at)
        ~f:(fun p ->
          if is_consumed0 p || List.mem c_defs p ~equal:Int.equal then None
          else List.find watched ~f:(Set.mem (reads_at r p)) |> Option.map ~f:(fun tn -> (p, tn)))
    in
    if List.is_empty fresh then Some (c_nodes, c_defs)
    else
      let* added =
        List.map fresh ~f:(fun (p, tn) ->
            let movable =
              let* n = r.nests.(p) in
              let* dp, _ = definition r n.tn in
              Option.some_if (dp = p) (n.tn, p)
            in
            if Option.is_none movable then report_refusal ~rewrite:"block fold" (tn, Reader p);
            movable)
        |> Option.all
      in
      closure (c_nodes @ List.map added ~f:fst) (c_defs @ List.map added ~f:snd)
  in
  let* c_nodes, c_defs = closure [] [] in
  let c_defs = List.sort c_defs ~compare:Int.compare in
  let state = nz.m :: nz.l :: c_nodes in
  (* The fold serves dataflow readers. Observation intent instead protects the composed writers. *)
  let later_roots =
    List.filter_map state ~f:(fun tn ->
        List.find (readers r tn) ~f:(fun p -> p > f_at) |> Option.map ~f:(fun p -> (tn, Reader p)))
  in
  let rec liveness live =
    let more =
      List.filter c_defs ~f:(fun p ->
          Option.exists (target_of r p) ~f:(fun tn -> List.mem live tn ~equal:Tn.equal))
      |> List.concat_map ~f:(fun p ->
          List.filter state ~f:(fun tn ->
              Set.mem (reads_at r p) tn && not (List.mem live tn ~equal:Tn.equal)))
      |> List.dedup_and_sort ~compare:Tn.compare
    in
    if List.is_empty more then live else liveness (live @ more)
  in
  let live_nodes = liveness (List.map later_roots ~f:fst) in
  let is_live tn = List.mem live_nodes tn ~equal:Tn.equal in
  let live_defs = List.filter c_defs ~f:(fun p -> Option.exists (target_of r p) ~f:is_live) in
  let dead_defs = List.filter c_defs ~f:(fun p -> not (List.mem live_defs p ~equal:Int.equal)) in
  (* [O] must be written whole: the fold replaces its zeroing, and writes the cells the value pass's
     signature spans -- every role over its whole extent, a fixed index only on a unit axis. *)
  let covers_node (tn : Tn.t) (sg : signature) =
    let dims = Lazy.force tn.Tn.dims in
    Idx.Dims.length dims = Array.length sg
    && Array.for_alli sg ~f:(fun a slot ->
        match slot with
        | Fixed k -> k = 0 && Idx.Dims.get dims a = 1
        | Role role ->
            Option.equal Int.equal
              (List.Assoc.find vp.vp_voc.extents ~equal:equal_role role)
              (Some (Idx.Dims.get dims a - 1)))
    && not (List.contains_dup (roles_of sg) ~compare:compare_role)
  in
  let movable p =
    (* No scope locals: their writes are not in the census this motion check reads. *)
    Option.exists r.nests.(p) ~f:(fun n ->
        Option.is_some (map_scalar ~idx:Option.some ~get:(fun _ _ -> None) n.llsc))
    && Set.for_all (reads_at r p) ~f:(fun tn ->
        List.mem state tn ~equal:Tn.equal
        || List.for_all (writers r tn) ~f:(fun w -> w <= p || w > f_at))
  in
  let span_lo = List.fold consumed0 ~init:lo ~f:Int.min in
  let contract =
    List.for_all [ sr; qa; kb; vp.v_tn; vp.o_tn ] ~f:float_node
    (* The score accumulation must precede every reader of [sr] along the unfolded score chain. *)
    && sr_pos < sr_first_read
    (* The scores and unfolded score-chain intermediates are computed into a tile at the chain's
       state precision: the composed reduction and each intermediate store round to their own node,
       so every score-chain definition must stay at the chain's precision. *)
    && Ops.equal_prec (Lazy.force sr.Tn.storage_prec) (Lazy.force nz.x.Tn.storage_prec)
    && List.for_all chain_defs ~f:(fun pos ->
        Option.for_all (target_of r pos) ~f:(fun tn ->
            Ops.equal_prec (Lazy.force tn.Tn.storage_prec) (Lazy.force nz.x.Tn.storage_prec)))
    (* Likewise the probabilities: the composed value pass reads them rounded to their node, which
       the fold never stores; so the whole chain from the scores to [P] is at one precision (the
       normalizer's own contract already holds [m], [n], [e] and [l] there). *)
    && Ops.equal_prec (Lazy.force vp.p_tn.Tn.storage_prec) (Lazy.force nz.x.Tn.storage_prec)
    && List.for_all inputs ~f:(fun (tn, lo) -> untouched_from lo tn)
    && (not (is_input vp.o_tn))
    && (not (List.exists state ~f:is_input))
    (* Nothing reads [O] between its zeroing and the value pass. *)
    && List.for_all (readers r vp.o_tn) ~f:(fun p -> p <= z_o || p >= f_at)
    && covers_node vp.o_tn vp.sig_o
    (* Program order: the normalizer's sum, then the probabilities' definition, then the value pass
       -- a value pass reading probabilities an earlier call left (read before write) is not the
       pass over this call's normalizer. *)
    && nz.c < vp.p_pos
    && vp.p_pos < f_at
    && not (List.exists (List.range span_lo (f_at + 1)) ~f:(fun pos -> r.opaque.(pos)))
  in
  let* () = Option.some_if contract () in
  let* () =
    match List.find live_defs ~f:(fun p -> not (movable p)) with
    | None -> Some ()
    | Some p ->
        (if Utils.settings.log_level > 1 then
           let blocked = Option.value_exn (target_of r p) in
           List.iter later_roots ~f:(fun ((tn, _) as root) ->
               if List.mem (liveness [ tn ]) blocked ~equal:Tn.equal then
                 report_refusal ~rewrite:"block fold" root));
        None
  in
  Some
    {
      nz;
      vp;
      block;
      canon;
      chain = unfolded;
      sr;
      sr_idcs;
      sr_zero = z_s;
      sr_pos;
      sr_nest;
      sr_rhs;
      inputs;
      state;
      live_nodes;
      live_defs;
      replaced = consumed0 @ dead_defs;
    }

(* {2 Emission} *)

let emit_fold (m : fold_match) : LL.t option =
  let { nz; vp; block; canon; chain; sr; sr_idcs; sr_nest; sr_rhs; live_nodes; _ } = m in
  let rows_roles = roles_of nz.sig_m in
  let is_live tn = List.mem live_nodes tn ~equal:Tn.equal in
  (* The reduction's symbols: a target symbol maps to the chain's read of that axis, a reduction
     loop to a fresh symbol per instantiation. *)
  let red_loops = List.filter sr_nest.loops ~f:(fun lp -> not (mentions lp.index sr_nest.idcs)) in
  let sr_sub red s =
    match
      Idx.Index_vec.find_mapi sr_nest.idcs ~f:(fun a -> function
        | Idx.Iterator s' when Idx.equal_symbol s s' -> Some (Idx.Index_vec.get sr_idcs a)
        | _ -> None)
    with
    | Some i -> Some i
    | None ->
        List.find_map red ~f:(fun ((lp : loop), s') ->
            Option.some_if (Idx.equal_symbol lp.index s) (Idx.Iterator s'))
  in
  let open LL in
  let extent (voc : vocabulary) role = List.Assoc.find_exn voc.extents ~equal:equal_role role + 1 in
  let sk = extent nz.voc Reduced and dv = extent vp.vp_voc (Chan 0) in
  let bk = Int.min block sk in
  let nkb = (sk + bk - 1) / bk in
  let mp = state_prec nz.m in
  (* The numerator accumulates [p * v] into [O]'s values: at the wider of the two state precisions.
     The score tile stays at the scores' own. *)
  let prec =
    match (mp, state_prec vp.o_tn) with
    | (Ops.Double_prec _ as p), _ | _, (Ops.Double_prec _ as p) -> p
    | p, _ -> p
  in
  let s_tile = tile_node ~role:`Scores ~like:nz.x ~dims:[| bk |] mp in
  let u_tile = tile_node ~role:`Numerator ~like:vp.o_tn ~dims:[| dv |] prec in
  (* A tile past the stack threshold would resolve to an [On_device] buffer, one for every row the
     schedule runs in parallel: the rows would race on it. The fold needs thread-private tiles. *)
  let* () =
    Option.some_if
      (List.for_all [ s_tile; u_tile ] ~f:(fun tn ->
           Tn.equal_memory_mode (Tn.most_local_materialized_mode tn) Tn.Local))
      ()
  in
  let m_st = scalar_node ~label:"block_max" ~like:nz.m mp in
  let l_st = scalar_node ~label:"block_sum" ~like:nz.l mp in
  let local label like = get_scope (scalar_node ~label ~like mp) in
  let m = carried m_st (Constant Float.neg_infinity) in
  let l = carried l_st (Constant 0.) in
  let row_syms = List.map rows_roles ~f:(fun r -> (r, Idx.get_symbol ())) in
  let row_sym r = List.Assoc.find_exn row_syms ~equal:equal_role r in
  let tb = Idx.get_symbol () in
  (* The fold's index of each role, for the in-block key [j] and value channel [e]. *)
  let role_idx ~j ~e = function
    | Row _ as r -> Idx.Iterator (row_sym r)
    | Reduced -> Idx.affine ~symbols:[ (bk, tb); (1, j) ] ~offset:0
    | Chan _ -> Idx.Iterator e
  in
  let canon_sub ~j ~e s =
    List.find_map canon ~f:(fun (r, c) -> Option.some_if (Idx.equal_symbol c s) (role_idx ~j ~e r))
  in
  (* A placeholder for the [j] or [e] a role's index does not use. *)
  let none = Idx.get_symbol () in
  let binop op a b = apply_op (Ops.Binop op) [| a; b |] in
  let exp_ a = apply_op (Ops.Unop Ops.Exp) [| a |] in
  let set tn idcs llsc = Set { tn; idcs; llsc; debug = "" } in
  let loop_n n body_of =
    let s = Idx.get_symbol () in
    For_loop { index = s; from_ = 0; to_ = n - 1; body = body_of s; axis = Serial }
  in
  let iprec = Ops.index_prec () in
  let lt idx bound =
    Binop (Ops.Cmplt, (Embed_index idx, iprec), (Constant (Float.of_int bound), iprec))
  in
  let guard_if cond body = If { cond = (cond, iprec); body } in
  let key_guard ~j body =
    if sk % bk = 0 then body else guard_if (lt (role_idx ~j ~e:none Reduced) sk) body
  in
  let tile j = Idx.Index_vec.singleton (Idx.Iterator j) in
  (* One row's scan. *)
  let row_scan () =
    let* score_code =
      let j = Idx.get_symbol () in
      let red = List.map red_loops ~f:(fun lp -> (lp, Idx.get_symbol ())) in
      let at = tile j in
      let* term = subst_scalar (sr_sub red) sr_rhs in
      let* term = subst_scalar (canon_sub ~j ~e:none) term in
      let* binding_stmts, chained =
        bind_shared chain
          ~fresh:(fun { tn; scope_id } -> local (Printf.sprintf "block_shared_%d" scope_id) tn)
          ~idx:(Idx.subst_affine (canon_sub ~j ~e:none))
          ~get:(fun tn _ -> Option.some_if (Tn.equal tn sr) (Get (s_tile, at)))
      in
      let accumulate =
        List.fold_right red
          ~init:(set s_tile at (binop Ops.Add (Get (s_tile, at)) term))
          ~f:(fun ((lp : loop), s) body ->
            For_loop { index = s; from_ = lp.from_; to_ = lp.to_; body; axis = Serial })
      in
      let body =
        unflat_lines
          ([ set s_tile at (Constant 0.); accumulate ] @ binding_stmts @ [ set s_tile at chained ])
      in
      Some
        ((if sk % bk = 0 then []
          else [ loop_n bk (fun j -> set s_tile (tile j) (Constant Float.neg_infinity)) ])
        @ [
            For_loop { index = j; from_ = 0; to_ = bk - 1; body = key_guard ~j body; axis = Serial };
          ])
    in
    let bm = local "block_rowmax" nz.m and fm = local "block_floor" nz.m in
    let al = local "block_rescale" nz.l and rs = local "block_rowsum" nz.l in
    let lf = local "block_norm" nz.l in
    let s_ij j = Get (s_tile, tile j) in
    let u_ie e = Get (u_tile, tile e) in
    let v_read j e = Get (vp.v_tn, idcs_at (role_idx ~j ~e) vp.sig_v) in
    let decl id = Declare_local { id; needs_init = false } in
    let l_stored =
      apply_op (Ops.Ternop Ops.Where)
        [|
          Binop (Ops.Cmpeq, (Get_local m.next, mp), (Constant Float.neg_infinity, mp));
          Constant Float.nan;
          Get_local l.next;
        |]
    in
    let state_writes =
      (if is_live nz.m then
         [ set nz.m (idcs_at (role_idx ~j:none ~e:none) nz.sig_m) (Get_local m.next) ]
       else [])
      @
      if is_live nz.l then [ set nz.l (idcs_at (role_idx ~j:none ~e:none) nz.sig_l) (Get_local lf) ]
      else []
    in
    let last =
      Binop
        ( Ops.Cmpeq,
          (Embed_index (Idx.Iterator tb), iprec),
          (Constant (Float.of_int (nkb - 1)), iprec) )
    in
    let body =
      score_code
      @ [
          decl bm;
          Set_local (bm, Get_local m.prev);
          loop_n bk (fun j -> Set_local (bm, binop Ops.Max (Get_local bm) (s_ij j)));
          Set_local (m.next, Get_local bm);
          decl fm;
          Set_local (fm, floor_at mp (Get_local m.next));
          decl al;
          Set_local (al, exp_ (binop Ops.Sub (floor_at mp (Get_local m.prev)) (Get_local fm)));
          loop_n bk (fun j -> set s_tile (tile j) (exp_ (binop Ops.Sub (s_ij j) (Get_local fm))));
          decl rs;
          Set_local (rs, Constant 0.);
          loop_n bk (fun j -> Set_local (rs, binop Ops.Add (Get_local rs) (s_ij j)));
          Set_local
            (l.next, binop Ops.Add (binop Ops.Mul (Get_local l.prev) (Get_local al)) (Get_local rs));
          decl lf;
          Set_local (lf, l_stored);
          loop_n dv (fun e -> set u_tile (tile e) (binop Ops.Mul (u_ie e) (Get_local al)));
          loop_n dv (fun e ->
              loop_n bk (fun j ->
                  key_guard ~j
                    (set u_tile (tile e)
                       (binop Ops.Add (u_ie e) (binop Ops.Mul (s_ij j) (v_read j e))))));
        ]
      @ state_writes
      @ [
          guard_if last
            (loop_n dv (fun e ->
                 set vp.o_tn
                   (idcs_at (role_idx ~j:none ~e) vp.sig_o)
                   (binop Ops.Div (u_ie e) (Get_local lf))));
        ]
    in
    Some
      (Scan_loop
         {
           index = tb;
           from_ = 0;
           to_ = nkb - 1;
           direction = Forward;
           carried = [ m; l ];
           body = unflat_lines body;
         })
  in
  let* scan = row_scan () in
  (* Each row's tiles are first touched by a whole-tile write ahead of its scan, so a pool-parallel
     CPU rendering can give each chunk its own copy, and a GPU thread keeps them private. The row
     loops are the max's own: grouping the query rows into blocks buys the scalar form nothing, and
     a split query loop is what the GPU preset's chain selection would pair badly. *)
  let row =
    unflat_lines
      [
        loop_n dv (fun e -> set u_tile (tile e) (Constant 0.));
        loop_n bk (fun j -> set s_tile (tile j) (Constant 0.));
        scan;
      ]
  in
  let rows =
    List.map nz.rows ~f:(fun lp ->
        let role = Option.value_exn (role_of nz.voc.env lp.index) in
        { index = row_sym role; from_ = 0; to_ = lp.to_ })
  in
  Some (wrap rows row)

let build_fold ~is_alias_parent r (m : fold_match) : (fold, Tn.t * root) Result.t option =
  let* code = emit_fold m in
  let { vp; chain; sr_zero; sr_pos; inputs; state; live_defs; replaced; _ } = m in
  let f_at = vp.v_pos in
  let moved = List.map live_defs ~f:(fun p -> r.stmts.(p)) in
  (* The score chain the fold no longer reads -- the reduction, its zeroing, the scale and the
     mask's [where] -- goes too once nothing else reads it and nothing observes it: a node the
     recompute cap keeps would otherwise be computed into a [seq, seq] buffer for no reader. An
     observed score-chain producer stays in place along with its upstream dependencies while the
     fold still applies. *)
  let candidates = List.dedup_and_sort ~compare:Int.compare (sr_zero :: sr_pos :: chain.defs) in
  let rec dead removed =
    let gone p = List.mem removed p ~equal:Int.equal in
    let added =
      List.filter candidates ~f:(fun pos ->
          (not (gone pos))
          &&
          match target_of r pos with
          | Some tn ->
              let ws = writers r tn in
              is_unobserved ~is_alias_parent tn
              && List.for_all ws ~f:(fun w -> gone w || List.mem candidates w ~equal:Int.equal)
              && List.for_all (readers r tn) ~f:(fun p -> gone p || List.mem ws p ~equal:Int.equal)
          | None -> false)
    in
    if List.is_empty added then removed else dead (removed @ added)
  in
  let removed = dead replaced in
  (* The live definitions MOVE: their copies follow the fold, and their original positions go with
     the rest (consumed, not removed -- the copies still read the score chain). *)
  let consumed = removed @ live_defs in
  (* Nothing the fold reads may be written by a statement it consumes -- one it removes, or one it
     moves behind itself: a value operand that is also a node of the score chain or of the row state
     would lose its definition, or get it only after the fold read it. *)
  let* () =
    match
      List.find ((vp.v_tn, f_at) :: inputs) ~f:(fun (tn, _) ->
          List.exists (writers r tn) ~f:(List.mem consumed ~equal:Int.equal))
    with
    | None -> Some ()
    | Some (tn, pos) ->
        report_refusal ~rewrite:"block fold" (tn, Reader pos);
        None
  in
  let removed_scores, kept_scores =
    List.partition_tf candidates ~f:(List.mem removed ~equal:Int.equal)
  in
  Some
    (match
       List.find_map
         (state @ List.filter_map removed_scores ~f:(target_of r))
         ~f:(intent_root ~is_alias_parent)
     with
    | Some root -> Error root
    | None ->
        Ok
          {
            f_consumed = consumed;
            f_kept = kept_scores;
            f_at;
            f_code = LL.unflat_lines (code :: moved);
          })
