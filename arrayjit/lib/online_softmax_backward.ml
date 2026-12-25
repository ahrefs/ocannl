(* The fused backward of the online-softmax rewrite; the contract is in the interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing
open Lowered_nests
open Online_softmax_core

(* {1 The fused backward (gh-ocannl-1002)}

   The composed backward of [O = P v] with [P = e / l], in the training step that also holds the
   forward: A, [dP += dO * v] over the value width; B, [v.grad += P * dO]; C1, D and C2, the
   gradient of [e / l] into [e.grad] (with the per-row [l.grad] a reduction of [dP * (-1 * e / l **
   2)]); E, [n.grad = e.grad * e]; an elementwise chain from [n.grad] (the subtraction's
   pass-through, the mask, the score scale) to [dS]; K and L, [q.grad += dS * k] and [k.grad += q *
   dS]. [dP], [dS] and the chain between them are [seq, seq] buffers written and read once each.

   With [D = sum over the value width of dO * O] per row, [n.grad = P * (dP - D)] (the
   FlashAttention backward), so every pair's gradient is a function of [x], [m], [l], [dO], [v] and
   [D] alone: a per-row reduction into a minted node, then a nest over the query rows recomputing
   [p], [dp] and [ds] per key into scope locals and accumulating [q.grad], one over the keys doing
   the same and accumulating [k.grad], and one over the keys recomputing [p] alone and accumulating
   [v.grad]. Each nest's outer loops index what it writes, so none races, and each has one channel
   loop after its scalars (the shape the default GPU annotator gives lanes); the per-cell summation
   orders of the three gradients are the composed ones. *)

(* The fused backward's per-pair [dp] local (gh-ocannl-1124): its value-width accumulation is the
   one a lane geometry may reassociate, licensed by [online_softmax_backward] -- an approximate-tier
   gate, pinned off by the [reproducible] profile -- which is the only thing that mints it. *)
let dprob_label = "bwd_dprob"

(* The identities [mint_dprob] minted: the marker is membership here, which no public field of a
   node can forge (a node built with the rewrite's namespace and this label is not in it). Keyed by
   the node, so it lasts as long as the node: a [reset] of the memo table must not revoke the
   license of a node already in some lowered code, and a dropped node's goes with it. *)
let reassociable : unit Tn.Weak_table.t = Tn.Weak_table.create 16
let reassociable_local (tn : Tn.t) = Tn.Weak_table.mem reassociable tn

let mint_dprob ~like prec =
  let tn = scalar_node ~label:dprob_label ~like prec in
  Tn.Weak_table.replace reassociable tn ();
  tn

let retained_markers () = Tn.live_entries reassociable
let backward_provenance = Tn.Site "1002:fused-backward-row-dot"

(* The per-row [D]: a node of [m]'s shape two of the backward's nests read, so it is stored -- never
   virtual, which would replay its reduction at every pair; whether it is routine scratch or a
   buffer is the placements' call. *)
let row_node ~label ~(like : Tn.t) prec =
  Minted.mint
    ~kind:(Minted { role = Minted_scratch; by = backward_provenance })
    ~like ~key:label ~label
    ~dims:(lazy (Tn.dims_array like))
    prec

(* {2 Moving scalar expressions between nests}

   The fused nests re-instantiate the composed nests' own expressions -- the contributions, the
   elementwise chain, the probability's definition -- over their own loop symbols: a symbol maps to
   the one the new nest gives its role. Only plain iterators and fixed indices move; anything else
   declines. *)

(* Moving a nest's symbols to another nest's, through the roles [env] gives them. *)
let transplanting env (sym : role -> Idx.symbol) = function
  | Idx.Fixed_idx _ as i -> Some i
  | Idx.Iterator s -> Option.map (role_of env s) ~f:(fun r -> Idx.Iterator (sym r))
  | _ -> None

let transplant env sym ?(get = fun _ _ -> None) s =
  Option.map (map_scalar ~idx:(transplanting env sym) ~get s) ~f:fst

let transplant_idcs env sym idcs =
  Idx.Index_vec.to_list idcs
  |> List.map ~f:(transplanting env sym)
  |> Option.all
  |> Option.map ~f:Idx.Index_vec.of_list

type link = {
  link_pos : int;
  link_zero : int;
  link_env : env;
  link_rhs : Low_level.scalar_t;
  source : Tnode.t;
  target : Tnode.t;
}

type accumulation = { nest : nest; env : env; voc : vocabulary; sg : signature }

type backward_match = {
  nz : normalizer;
  vp : value_pass;
  dp_env : env;
  dp_rhs : Low_level.scalar_t;
  dp_tn : Tnode.t;
  do_tn : Tnode.t;
  links : link list;
  ds_tn : Tnode.t;
  constants : (Tnode.t * float) list;
  query_grad : accumulation;
  key_grad : accumulation;
  value_grad : accumulation;
  consumed : int list;
  kept : int list;
  emit : int;
}

(* {2 The match} *)

let find_backward ~is_alias_parent r (nz : normalizer) : backward_match option =
  let all_pos = List.range 0 (Array.length r.stmts) in
  let nests_where f =
    List.filter_map all_pos ~f:(fun pos -> Option.bind r.nests.(pos) ~f:(f pos))
  in
  let x_prec = Lazy.force nz.x.Tn.storage_prec in
  let rows_roles = roles_of nz.sig_m in
  let all_rows sg = List.for_all rows_roles ~f:(has_role sg) in
  let* vp = find_value_pass r nz in
  let { p_tn; sig_p; v_pos; vp_voc = voc; o_tn; sig_o; v_tn; sig_v; _ } = vp in
  let only_readers tn expected =
    let actual = outside_readers r tn in
    List.iter actual ~f:(fun pos ->
        if not (List.mem expected pos ~equal:Int.equal) then
          report_refusal ~rewrite:"backward fusion" (tn, Reader pos));
    List.equal Int.equal actual (List.sort expected ~compare:Int.compare)
  in
  (* 3. A: [dP += dO * v] over the value width, into a node of the scores' roles; its other operand,
     read with [O]'s roles, names [dO]. *)
  let* a_pos, a_env, a_rhs, dp_tn, sig_dp, do_tn =
    one
      (nests_where (fun pos n ->
           let* op, rhs = reduction n in
           let* () = Option.some_if (Ops.equal_binop op Ops.Add) () in
           let* vi, (d_o, doi) = factor rhs v_tn in
           let* () = Option.some_if (not (Tn.equal d_o o_tn)) () in
           let* env = reads_in voc n [ (sig_v, vi); (sig_o, doi) ] in
           let* sg = sign env n.idcs in
           Option.some_if (same_roles sg nz.sig_x) (pos, env, rhs, n.tn, sg, d_o)))
  in
  let* z_dp, dp_accs = accumulated r dp_tn in
  let* () = Option.some_if (List.equal Int.equal (List.map dp_accs ~f:pos_of) [ a_pos ]) () in
  (* 4. C1: [e.grad += dP / l]. *)
  let c1 =
    List.filter_map (outside_readers r dp_tn) ~f:(fun pos ->
        let* n = r.nests.(pos) in
        match reduction n with
        | Some (Ops.Add, LL.Binop (Ops.Div, (LL.Get (d', di), _), (LL.Get (l', li), _)))
          when Tn.equal d' dp_tn && Tn.equal l' nz.l ->
            let* env = reads_in voc n [ (sig_dp, di); (nz.sig_l, li) ] in
            let* sg = sign env n.idcs in
            Option.some_if (same_roles sg nz.sig_x) (pos, n.tn, sg)
        | _ -> None)
  in
  let* c1_pos, eg_tn, sig_eg = one c1 in
  (* D: [l.grad += dP * u] reducing the key axis, with [u] unfolding to [-1 * e / l ** 2] -- the
     division's gradient with respect to its denominator. *)
  let dn =
    List.filter_map (outside_readers r dp_tn) ~f:(fun pos ->
        let* n = r.nests.(pos) in
        match reduction n with
        | Some (Ops.Add, (LL.Binop (Ops.Mul, (a, _), (b, _)) as rhs)) ->
            let* di, _ = factor rhs dp_tn in
            let u = match a with LL.Get (d', _) when Tn.equal d' dp_tn -> b | _ -> a in
            let* env = reads_in voc n [ (sig_dp, di) ] in
            let* sg = sign env n.idcs in
            let* () = Option.some_if (same_roles sg nz.sig_m) () in
            (* Matched, never emitted, so no [bind_shared]: [-1 * e / l ** 2] reads each of its
               definitions once, and an expression with a shared one is not it. *)
            let* u_unfolded = unfold r ~stop:[ nz.e; nz.l; dp_tn ] ~before:pos u in
            let* () = Option.some_if (List.is_empty u_unfolded.bindings) () in
            let u = u_unfolded.expr and aux = u_unfolded.defs in
            let e_read = function
              | LL.Get (e', ei) -> Tn.equal e' nz.e && Option.is_some (bind env nz.sig_e ei)
              | _ -> false
            in
            let minus_e = function
              | LL.Binop (Ops.Mul, (LL.Constant c, _), (e, _))
              | LL.Binop (Ops.Mul, (e, _), (LL.Constant c, _)) ->
                  Float.equal c (-1.) && e_read e
              | _ -> false
            in
            let matches =
              match u with
              | LL.Binop
                  ( Ops.Div,
                    (num, _),
                    (LL.Binop (Ops.ToPowOf, (LL.Get (l', li), _), (LL.Constant 2., _)), _) ) ->
                  minus_e num && Tn.equal l' nz.l && Option.is_some (bind env nz.sig_l li)
              | _ -> false
            in
            Option.some_if matches (pos, n.tn, sg, aux)
        | _ -> None)
  in
  let* d_pos, lg_tn, sig_lg, aux = one dn in
  let* () = Option.some_if (only_readers dp_tn [ c1_pos; d_pos ]) () in
  (* C2: [e.grad += l.grad], broadcast over the key axis. *)
  let* z_lg, lg_accs = accumulated r lg_tn in
  let* () = Option.some_if (List.equal Int.equal (List.map lg_accs ~f:pos_of) [ d_pos ]) () in
  let* z_eg, eg_accs = accumulated r eg_tn in
  let* c2_pos =
    match List.map eg_accs ~f:pos_of with
    | [ p1; p2 ] when p1 = c1_pos || p2 = c1_pos -> (
        let c2 = if p1 = c1_pos then p2 else p1 in
        let* n = r.nests.(c2) in
        match reduction n with
        | Some (Ops.Add, LL.Get (lg', lgi)) when Tn.equal lg' lg_tn ->
            let* _ = reads_in voc n [ (sig_eg, n.idcs); (sig_lg, lgi) ] in
            Some c2
        | _ -> None)
    | _ -> None
  in
  let* () = Option.some_if (d_pos < c2_pos && only_readers lg_tn [ c2_pos ]) () in
  (* E: [n.grad += e.grad * e]. *)
  let* e_pos =
    match outside_readers r eg_tn with
    | [ pos ] -> Some pos
    | positions ->
        report_reader_shape ~expected:"one exponential-gradient reader" eg_tn positions;
        None
  in
  let* e_nest = r.nests.(e_pos) in
  let* ng_tn, sig_ng =
    match reduction e_nest with
    | Some (Ops.Add, rhs) ->
        let* egi, (e', ei) = factor rhs eg_tn in
        let* () = Option.some_if (Tn.equal e' nz.e) () in
        let* env = reads_in voc e_nest [ (sig_eg, egi); (nz.sig_e, ei) ] in
        let* sg = sign env e_nest.idcs in
        Option.some_if (same_roles sg nz.sig_x && c1_pos < e_pos && c2_pos < e_pos) (e_nest.tn, sg)
    | _ -> None
  in
  let* z_ng, ng_accs = accumulated r ng_tn in
  let* () = Option.some_if (List.equal Int.equal (List.map ng_accs ~f:pos_of) [ e_pos ]) () in
  (* 5. The elementwise chain from [n.grad]: each link the one reader of the previous gradient, an
     accumulation onto a zeroed node of the scores' roles; it ends at the node two contractions
     read, [dS]. A composed max gradient reads [n.grad] too and adds a second writer to the scores'
     gradient, so it declines here. [outside_readers] does not require increasing statement
     positions (out-of-order acyclic links are reported later by [complete_before_read]), so
     [visited] stops any reader cycle in at most one step per written node without a fixed cap. *)
  let rec chain cur sig_cur links visited =
    match outside_readers r cur with
    | [ pos ] ->
        let* n = r.nests.(pos) in
        let* () = Option.some_if (not (Set.mem visited n.tn)) () in
        let* z, accs = accumulated r n.tn in
        let* _, _, rhs = one accs in
        let gets = ref [] in
        let* _ =
          map_scalar ~idx:Option.some
            ~get:(fun tn i ->
              if Tn.equal tn cur then gets := i :: !gets;
              None)
            rhs
        in
        let* () = Option.some_if (not (List.is_empty !gets)) () in
        let* env = reads_in voc n (List.map !gets ~f:(fun i -> (sig_cur, i))) in
        let* sg = sign env n.idcs in
        let* () = Option.some_if (same_roles sg nz.sig_x) () in
        chain n.tn sg
          ({
             link_pos = pos;
             link_zero = z;
             link_env = env;
             link_rhs = rhs;
             source = cur;
             target = n.tn;
           }
          :: links)
          (Set.add visited n.tn)
    | [ p1; p2 ] -> Some (cur, sig_cur, List.rev links, p1, p2)
    | _ :: _ :: _ :: _ as positions ->
        report_reader_shape ~expected:"a gradient link or two terminal contractions" cur positions;
        None
    | _ -> None
  in
  let* ds_tn, sig_ds, links, p1, p2 = chain ng_tn sig_ng [] (Set.singleton (module Tn) ng_tn) in
  (* 6. K and L: [q.grad += dS * k] (its target has every row role) and [k.grad += q * dS] (the key
     role, not every row role), each over the head width [Chan 1]. *)
  let contraction pos =
    let* n = r.nests.(pos) in
    let* op, rhs = reduction n in
    let* () = Option.some_if (Ops.equal_binop op Ops.Add) () in
    let* dsi, (w, wi) = factor rhs ds_tn in
    let* voc1, env = with_channel voc [] n [ (sig_ds, dsi) ] 1 in
    let* sg = sign env n.idcs in
    let* sig_w = sign env wi in
    Some (pos, n, (voc1, env), sg, w, sig_w)
  in
  let is_dq (_, _, _, sg, _, sig_w) =
    all_rows sg && has_role sg (Chan 1) && (not (has_role sg Reduced)) && has_role sig_w Reduced
  in
  let is_dk (_, _, _, sg, _, sig_w) =
    has_role sg Reduced && has_role sg (Chan 1)
    && (not (all_rows sg))
    && all_rows sig_w
    && not (has_role sig_w Reduced)
  in
  let terminal_contractions =
    let* k1 = contraction p1 in
    let* k2 = contraction p2 in
    if is_dq k1 && is_dk k2 then Some (k1, k2)
    else if is_dq k2 && is_dk k1 then Some (k2, k1)
    else None
  in
  let* kq, kk =
    match terminal_contractions with
    | Some _ as matched -> matched
    | None ->
        report_reader_shape ~expected:"the query and key gradient contractions" ds_tn [ p1; p2 ];
        None
  in
  let kq_pos, kq_nest, (kq_voc, kq_env), sig_qg, k_op, _ = kq in
  let kk_pos, kk_nest, (kk_voc, kk_env), sig_kg, q_op, _ = kk in
  (* The two operands are the score reduction's, reached from [x] through elementwise
     definitions. *)
  let rec score_operands visited tn =
    if Set.mem visited tn then (visited, [])
    else
      let visited = Set.add visited tn in
      match definition r tn with
      | Some (pos, _) ->
          Set.fold (reads_at r pos) ~init:(visited, []) ~f:(fun (visited, acc) tn ->
              let visited, found = score_operands visited tn in
              (visited, found @ acc))
      | None -> (
          match accumulated r tn with
          | Some (_, [ (_, _, rhs) ]) -> (
              match product rhs with
              | Some ((a, _), (b, _)) -> (visited, [ (a, b) ])
              | None -> (visited, []))
          | _ -> (visited, []))
  in
  let _, operand_pairs = score_operands (Set.empty (module Tn)) nz.x in
  let* () =
    Option.some_if
      (List.exists operand_pairs ~f:(fun (a, b) ->
           (Tn.equal a q_op && Tn.equal b k_op) || (Tn.equal a k_op && Tn.equal b q_op)))
      ()
  in
  (* 7. B: [v.grad += P * dO], owned like [k.grad] by the key role. *)
  let key_roles sg =
    List.filter (roles_of sg) ~f:(function Chan _ -> false | _ -> true)
    |> List.sort ~compare:compare_role
  in
  let* b_pos, b_nest, b_env, sig_vg =
    one
      (List.filter_map (outside_readers r p_tn) ~f:(fun pos ->
           let* n = Option.some_if (pos <> v_pos) () |> Option.bind ~f:(fun () -> r.nests.(pos)) in
           let* op, rhs = reduction n in
           let* () = Option.some_if (Ops.equal_binop op Ops.Add) () in
           let* pi, (d_o, doi) = factor rhs p_tn in
           let* () = Option.some_if (Tn.equal d_o do_tn) () in
           let* env = reads_in voc n [ (sig_p, pi); (sig_o, doi) ] in
           let* sg = sign env n.idcs in
           Option.some_if
             (has_role sg (Chan 0) && List.equal equal_role (key_roles sg) (key_roles sig_kg))
             (pos, n, env, sg)))
  in
  (* {2 The contract} *)
  let intermediates = [ dp_tn; eg_tn; lg_tn; ng_tn ] @ List.map links ~f:(fun l -> l.target) in
  let nests =
    [ a_pos; b_pos; c1_pos; d_pos; c2_pos; e_pos ]
    @ List.map links ~f:(fun l -> l.link_pos)
    @ [ kq_pos; kk_pos ]
  in
  let zeros = [ z_dp; z_eg; z_lg; z_ng ] @ List.map links ~f:(fun l -> l.link_zero) in
  let emit = List.fold nests ~init:Int.max_value ~f:Int.min in
  let last = List.fold nests ~init:Int.min_value ~f:Int.max in
  let consumed_so_far = Set.of_list (module Int) (nests @ zeros) in
  let outputs = [ (kq_nest.tn, kq_pos); (kk_nest.tn, kk_pos); (b_nest.tn, b_pos) ] in
  let is_output tn = List.exists outputs ~f:(fun (g, _) -> Tn.equal g tn) in
  let before_emit tn = List.for_all (writers r tn) ~f:(fun w -> w < emit) in
  (* A scalar node the chain reads that is (re)filled after the fused nests' position -- the zero of
     a masked branch, say -- enters them as its storage-rounded constant so substitution preserves
     any narrowing store rounding. *)
  let round_storage_constant prec c =
    match prec with
    | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ -> Some (Ops.round_to_prec prec c)
    | Ops.Single_prec _ -> Some (Int32.float_of_bits (Int32.bits_of_float c))
    | Ops.Double_prec _ -> Some c
    | _ when Ops.is_integer prec && Float.equal c 0. -> Some 0.
    | _ -> None
  in
  let constant_of tn =
    match writers r tn with
    | [ pos ] -> (
        let prec = Lazy.force tn.Tn.storage_prec in
        match (r.stmts.(pos), r.nests.(pos)) with
        | LL.Zero_out _, _ when Ops.is_float prec || Ops.is_integer prec -> Some (0., pos)
        | _, Some ({ llsc = LL.Constant c; _ } as n) when covers_whole n ->
            Option.map (round_storage_constant prec c) ~f:(fun rounded -> (rounded, pos))
        | _ -> None)
    | _ -> None
  in
  let side_nodes =
    List.concat_map links ~f:(fun { link_rhs = rhs; source = cur; _ } ->
        let sides = ref [] in
        ignore
          (map_scalar ~idx:Option.some
             ~get:(fun tn _ ->
               if not (Tn.equal tn cur) then sides := tn :: !sides;
               None)
             rhs);
        !sides)
    |> List.dedup_and_sort ~compare:Tn.compare
  in
  let substituted = List.filter side_nodes ~f:(fun tn -> not (before_emit tn)) in
  let inputs = [ nz.x; nz.m; nz.l; v_tn; do_tn; o_tn; q_op; k_op ] @ side_nodes in
  let read_inputs =
    List.filter inputs ~f:(fun tn -> not (List.mem substituted tn ~equal:Tn.equal))
  in
  let grad_prec = Lazy.force dp_tn.Tn.storage_prec in
  let float_at prec tn =
    let prec' = Lazy.force tn.Tn.storage_prec in
    Ops.is_float prec' && Ops.equal_prec prec' prec
  in
  let untouched_between lo hi tn =
    List.for_all
      (List.range (lo + 1) hi)
      ~f:(fun pos ->
        Set.mem consumed_so_far pos
        || not (Set.mem (reads_at r pos) tn || List.mem (writers r tn) pos ~equal:Int.equal))
  in
  (* Program order, the class the matching above is blind to (it relates nests by what they read,
     not where they sit): every consumed gradient is complete before anything reads it -- a reader
     ahead of an accumulation consumed a partial or stale value the fused nests would not reproduce
     -- and a constant the chain reads in place of its node was filled before the link that read
     it. *)
  let complete_before_read tn =
    let accs = List.drop (writers r tn) 1 in
    match
      List.find (outside_readers r tn) ~f:(fun rd -> List.exists accs ~f:(fun w -> w >= rd))
    with
    | None -> true
    | Some pos ->
        report_reader_shape ~expected:"a complete gradient before the read" tn [ pos ];
        false
  in
  let filled_before_read =
    List.for_all links ~f:(fun { link_pos = pos; link_rhs = rhs; _ } ->
        List.for_all substituted ~f:(fun tn ->
            (not (LL.scalar_mentions_tn ~merge_buffer:true tn rhs))
            || Option.exists (constant_of tn) ~f:(fun (_, fill) -> fill < pos)))
  in
  let contract =
    List.for_all intermediates ~f:complete_before_read
    && filled_before_read
    (* Every matched denominator-gradient read of [l] or [e] must sit after the forward definition
       assumed by the fusion (not ahead of [l]'s init reading an entry value). *)
    && List.for_all (d_pos :: aux) ~f:(fun pos ->
        let reads = reads_at r pos in
        ((not (Set.mem reads nz.l)) || pos > nz.c) && ((not (Set.mem reads nz.e)) || pos > nz.e_pos))
    (* One precision per side: the probabilities and bypassed denominator-gradient auxiliaries at
       the scores' (the forward's chain), the gradient chain from dP to dS at one of its own -- a
       node narrower or wider than its neighbours rounds where the fused locals would not. *)
    && float_at x_prec p_tn
    && List.for_all aux ~f:(fun pos -> Option.for_all (target_of r pos) ~f:(float_at x_prec))
    && List.for_all intermediates ~f:(float_at grad_prec)
    (* [O] is the value pass alone, so that [D] is the row sum of [P * dP]. *)
    && Option.equal (List.equal Int.equal)
         (Option.map (accumulated r o_tn) ~f:(fun (_, accs) -> List.map accs ~f:pos_of))
         (Some [ v_pos ])
    (* Everything the fused nests read is final where they run... *)
    && List.for_all inputs ~f:(fun tn ->
        before_emit tn
        || (List.mem substituted tn ~equal:Tn.equal && Option.is_some (constant_of tn)))
    && (not (List.exists inputs ~f:is_output))
    && (not (List.exists inputs ~f:(List.mem intermediates ~equal:Tn.equal)))
    (* ...and nothing else touches a gradient they accumulate into between there and the composed
       contraction that did. *)
    && List.for_all outputs ~f:(fun (g, c) -> untouched_between emit c g)
    (* No code the census cannot see, and no fence, in the span. *)
    && not (List.exists (List.range emit (last + 1)) ~f:(fun pos -> r.opaque.(pos)))
  in
  let* () = Option.some_if contract () in
  (* The fusion has no writer for the gradients it represents as locals. *)
  let* () = allow_unobserved ~is_alias_parent ~rewrite:"backward fusion" intermediates in
  (* The definitions only the replaced nests read -- [l ** 2], [-1 * e] and their constants, the
     masked branch's zero -- go with them unless observed, in which case they and any auxiliary
     dependencies they read stay in place. *)
  let aux_candidates =
    List.dedup_and_sort ~compare:Int.compare
      (aux @ List.filter_map substituted ~f:(fun tn -> Option.map (constant_of tn) ~f:snd))
  in
  let rec closure consumed =
    let added =
      List.filter aux_candidates ~f:(fun pos ->
          (not (Set.mem consumed pos))
          &&
          match target_of r pos with
          | Some tn ->
              is_unobserved ~is_alias_parent tn
              && List.equal Int.equal (writers r tn) [ pos ]
              && List.for_all (readers r tn) ~f:(Set.mem consumed)
              && not (List.mem read_inputs tn ~equal:Tn.equal)
          | None -> false)
    in
    if List.is_empty added then consumed
    else closure (Set.union consumed (Set.of_list (module Int) added))
  in
  let consumed = closure consumed_so_far in
  let kept = List.filter aux_candidates ~f:(fun pos -> not (Set.mem consumed pos)) in
  Some
    {
      nz;
      vp;
      dp_env = a_env;
      dp_rhs = a_rhs;
      dp_tn;
      do_tn;
      links;
      ds_tn;
      constants =
        List.filter_map substituted ~f:(fun tn ->
            Option.map (constant_of tn) ~f:(fun (c, _) -> (tn, c)));
      query_grad = { nest = kq_nest; env = kq_env; voc = kq_voc; sg = sig_qg };
      key_grad = { nest = kk_nest; env = kk_env; voc = kk_voc; sg = sig_kg };
      value_grad = { nest = b_nest; env = b_env; voc; sg = sig_vg };
      consumed = Set.to_list consumed;
      kept;
      emit;
    }

(* {2 Emission} *)

let emit_backward r (m : backward_match) : LL.t option =
  let { nz; vp; dp_env = a_env; dp_rhs = a_rhs; dp_tn; do_tn; links; ds_tn; emit; _ } = m in
  let { p_tn; sig_p; vp_voc = voc; o_tn; sig_o; _ } = vp in
  let { nest = kq_nest; env = kq_env; voc = kq_voc; _ } = m.query_grad in
  let { nest = kk_nest; env = kk_env; voc = kk_voc; sg = sig_kg } = m.key_grad in
  let { nest = b_nest; env = b_env; sg = sig_vg; _ } = m.value_grad in
  let x_prec = Lazy.force nz.x.Tn.storage_prec in
  let rows_roles = roles_of nz.sig_m in
  let side_get cur expr tn _ =
    if Tn.equal tn cur then Some expr
    else List.Assoc.find m.constants ~equal:Tn.equal tn |> Option.map ~f:(fun c -> LL.Constant c)
  in
  let open LL in
  (* The locals at the wider of the two sides' state precisions: f32 under narrow storage, f64 where
     either side is double. *)
  let prec =
    match (state_prec nz.x, state_prec dp_tn) with
    | (Ops.Double_prec _ as p), _ | _, (Ops.Double_prec _ as p) -> p
    | p, _ -> p
  in
  let p_node = scalar_node ~label:"bwd_probability" ~like:p_tn prec in
  let dp_node = mint_dprob ~like:dp_tn prec in
  let ds_node = scalar_node ~label:"bwd_dscore" ~like:ds_tn prec in
  let acc_node = scalar_node ~label:"bwd_rowdot_acc" ~like:do_tn prec in
  let d_node = row_node ~label:"bwd_rowdot" ~like:nz.m prec in
  let extent (voc : vocabulary) role = List.Assoc.find_exn voc.extents ~equal:equal_role role in
  let fresh roles = List.map roles ~f:(fun r -> (r, Idx.get_symbol ())) in
  let symbols () = fresh (rows_roles @ [ Reduced; Chan 0; Chan 1 ]) in
  let sym_of syms r = List.Assoc.find_exn syms ~equal:equal_role r in
  let idcs_of sym sg =
    Idx.Index_vec.of_array_map sg ~f:(function
      | Fixed k -> Idx.Fixed_idx k
      | Role r -> Idx.Iterator (sym r))
  in
  let loop sym to_ body = For_loop { index = sym; from_ = 0; to_; body; axis = Serial } in
  let row_role (lp : loop) = Option.value_exn (role_of nz.voc.env lp.index) in
  let loops_over sym roles_extents body =
    List.fold_right roles_extents ~init:body ~f:(fun (r, to_) body -> loop (sym r) to_ body)
  in
  let rows_extents = List.map nz.rows ~f:(fun lp -> (row_role lp, lp.to_)) in
  let add a b = apply_op (Ops.Binop Ops.Add) [| a; b |] in
  let mul a b = apply_op (Ops.Binop Ops.Mul) [| a; b |] in
  let sub a b = apply_op (Ops.Binop Ops.Sub) [| a; b |] in
  let ext_v = extent voc (Chan 0) in
  (* [D] per row. *)
  let d_code =
    let syms = symbols () in
    let sym = sym_of syms in
    let acc = get_scope acc_node in
    loops_over sym rows_extents
      (unflat_lines
         [
           Declare_local { id = acc; needs_init = false };
           Set_local (acc, Constant 0.);
           loop (sym (Chan 0)) ext_v
             (Set_local
                ( acc,
                  add (Get_local acc)
                    (mul (Get (do_tn, idcs_of sym sig_o)) (Get (o_tn, idcs_of sym sig_o))) ));
           Set { tn = d_node; idcs = idcs_of sym nz.sig_m; llsc = Get_local acc; debug = "" };
         ])
  in
  (* One pair's scalars, outside the channel loop: [p] as the forward defines it, instantiated at
     this nest's subscripts down to [stop]; with [~grad], [dp] as A sums it and [ds] through the
     recovered chain. Each nest stops the instantiation at a different node of the probability's
     chain -- [e], [n], and past [x] to the scores' reduction -- because the visit cap counts a read
     in a [Set_local] (and exempts one in a [Set] at its own write position): the scan already reads
     [x], and a second counted read of any one node of the chain would store it as a [seq, seq]
     buffer. *)
  let pair ~stop ~grad sym =
    let p = get_scope p_node in
    let dp = get_scope dp_node in
    let ds = get_scope ds_node in
    let* unfolded =
      unfold r ~stop:(stop @ [ nz.m; nz.l ]) ~before:emit (Get (p_tn, idcs_of sym sig_p))
    in
    let p_defs = unfolded.defs in
    (* Every unfolded probability/score-chain producer must stay at [x_prec], or unfolding past a
       narrowing store would skip its storage rounding. *)
    let* () =
      Option.some_if
        (List.for_all p_defs ~f:(fun pos ->
             Option.for_all (target_of r pos) ~f:(fun tn ->
                 Ops.equal_prec (Lazy.force tn.Tn.storage_prec) x_prec)))
        ()
    in
    (* Read where the fused nests run: every remaining input must be untouched from its first
       composed read among [p_defs] through [emit] (not merely written before [emit], which would
       miss an overwrite between its original read and [emit]). *)
    let* p_reads = unfolded_reads unfolded in
    let first_read tn =
      List.filter p_defs ~f:(fun p -> Set.mem (reads_at r p) tn) |> List.fold ~init:emit ~f:Int.min
    in
    let* () =
      Option.some_if
        (List.for_all p_reads ~f:(fun (tn, _) ->
             let lo = first_read tn in
             List.for_all (writers r tn) ~f:(fun w -> w < lo)))
        ()
    in
    let* binding_stmts, p_val =
      bind_shared unfolded
        ~fresh:(fun { tn; scope_id } ->
          get_scope (scalar_node ~label:(Printf.sprintf "bwd_shared_%d" scope_id) ~like:tn prec))
        ~idx:Option.some
        ~get:(fun _ _ -> None)
    in
    let p_code =
      binding_stmts @ [ Declare_local { id = p; needs_init = false }; Set_local (p, p_val) ]
    in
    if not grad then Some (p_code, p, ds)
    else
      (* [dp]'s value-width loop binds a symbol of its own: one bound by two sibling loops makes the
         routine uncacheable. It sits in the lane-uniform preamble as a plain accumulation into a
         scope local -- the shape the default GPU annotator admits into a lane preamble
         ([Schedule.preamble_reduction], gh-ocannl-1124), where the lanes all-reduce it or each
         recompute it per [gpu_lane_preamble_reduction]. Keep it that shape: an inlined reduction in
         an expression would keep the nest off the lanes. *)
      let e_sym = Idx.get_symbol () in
      let dp_sym = function Chan 0 -> e_sym | r -> sym r in
      let* dp_term = transplant a_env dp_sym a_rhs in
      let ds0 = mul (Get_local p) (sub (Get_local dp) (Get (d_node, idcs_of sym nz.sig_m))) in
      (* Emit each gradient link sequentially into [ds] rather than substituting the previous
         expression at every read of [cur], so a link reading its predecessor twice stays O(links)
         instead of expanding exponentially. *)
      let* link_steps =
        List.map links ~f:(fun { link_env = env; link_rhs = rhs; source = cur; _ } ->
            let* v = transplant env sym ~get:(side_get cur (Get_local ds)) rhs in
            Some (Set_local (ds, v)))
        |> Option.all
      in
      Some
        ( p_code
          @ [
              Declare_local { id = dp; needs_init = false };
              Set_local (dp, Constant 0.);
              loop e_sym ext_v (Set_local (dp, add (Get_local dp) dp_term));
              Declare_local { id = ds; needs_init = false };
              Set_local (ds, ds0);
            ]
          @ link_steps,
          p,
          ds )
  in
  let accumulate env sym (n : nest) ~replaced ~by =
    let* idcs = transplant_idcs env sym n.idcs in
    let* llsc =
      transplant env sym
        ~get:(fun tn _ -> Option.some_if (Tn.equal tn replaced) (Get_local by))
        n.llsc
    in
    Some (Set { tn = n.tn; idcs; llsc; debug = "" })
  in
  (* Three nests, each owning what it writes, each with ONE channel loop after its scalars -- the
     shape the default GPU annotator's lane geometry reads (gh-ocannl-1003 stage 1). dQ: the query
     rows outer, the keys serial. *)
  let* dq_code =
    let sym = sym_of (symbols ()) in
    let* pair_code, _, ds = pair ~stop:[ nz.e ] ~grad:true sym in
    let* dq = accumulate kq_env sym kq_nest ~replaced:ds_tn ~by:ds in
    Some
      (loops_over sym rows_extents
         (loop (sym Reduced) (extent nz.voc Reduced)
            (unflat_lines (pair_code @ [ loop (sym (Chan 1)) (extent kq_voc (Chan 1)) dq ]))))
  in
  (* dK and dV: the key and the rows the target keeps outer, the other query rows serial. *)
  let key_nest ~target_env ~(target : nest) ~sg body_of =
    let sym = sym_of (symbols ()) in
    let outer =
      List.filter_map target.loops ~f:(fun lp ->
          match role_of target_env lp.index with
          | Some (Chan _) | None -> None
          | Some r -> Option.some_if (has_role sg r) (r, lp.to_))
    in
    let inner = List.filter rows_extents ~f:(fun (r, _) -> not (has_role sg r)) in
    let* body = body_of sym in
    Some (loops_over sym outer (loops_over sym inner (unflat_lines body)))
  in
  let* dk_code =
    key_nest ~target_env:kk_env ~target:kk_nest ~sg:sig_kg (fun sym ->
        let* pair_code, _, ds = pair ~stop:[ nz.n ] ~grad:true sym in
        let* dk = accumulate kk_env sym kk_nest ~replaced:ds_tn ~by:ds in
        Some (pair_code @ [ loop (sym (Chan 1)) (extent kk_voc (Chan 1)) dk ]))
  in
  (* dV needs [p] alone: a loop-free preamble wherever the scores' placement leaves [p]'s
     instantiation loop-free (the scores stored), hence lane-eligible. Its instantiation runs past
     [x] to the scores' reduction. *)
  let* dv_code =
    key_nest ~target_env:b_env ~target:b_nest ~sg:sig_vg (fun sym ->
        let* pair_code, p, _ = pair ~stop:[] ~grad:false sym in
        let* dv = accumulate b_env sym b_nest ~replaced:p_tn ~by:p in
        Some (pair_code @ [ loop (sym (Chan 0)) ext_v dv ]))
  in
  Some (unflat_lines [ d_code; dq_code; dk_code; dv_code ])
