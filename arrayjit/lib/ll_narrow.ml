open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_interval.For_low_level
open Ll_simplify.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_accum
open Ll_accum.For_low_level

let guard_symbols (cond : scalar_t) =
  match cond with
  | Binop (_, (a, _), (b, _)) ->
      List.concat_map [ a; b ] ~f:(function
        | Embed_index idx -> Indexing.symbols_of_index idx
        | _ -> [])
  | _ -> []

(* Rebuilds a sunk loop nest in [order], placing each guard just inside the innermost loop it
   mentions (or above the chain if it mentions none). *)
let rebuild_sunk_nest order guards leaf =
  let position s =
    List.findi order ~f:(fun _ (s', _) -> Indexing.equal_symbol s s') |> Option.map ~f:fst
  in
  let placed = Array.create ~len:(List.length order + 1) [] in
  List.iter guards ~f:(fun ((cond, _) as g) ->
      let at =
        List.filter_map (guard_symbols cond) ~f:position
        |> List.max_elt ~compare:Int.compare
        |> Option.value_map ~default:0 ~f:(fun p -> p + 1)
      in
      placed.(at) <- g :: placed.(at));
  let wrap gs body = List.fold gs ~init:body ~f:(fun body cond -> If { cond; body }) in
  let rec build i = function
    | [] -> leaf
    | (index, to_) :: rest ->
        For_loop
          { index; from_ = 0; to_; body = wrap placed.(i + 1) (build (i + 1) rest); axis = Serial }
  in
  wrap placed.(0) (build 0 order)

module Affine_window_frame = struct
  type frame = {
    axis : int;
    offset : int;
    early : Indexing.symbol;
    late : Indexing.symbol;
    a : int;
    i : Indexing.symbol;
    imax : int;
    b : int;
    j : Indexing.symbol;
    jmax : int;
    a_step : int;
    b_step : int;
    descending : bool;
  }

  type binding = {
    frame : frame;
    qmax : int;
    lo : int;
    hi : int;
    owner : Indexing.symbol;
    step : Indexing.symbol;
    i_terms : (int * Indexing.symbol) list;
    i_offset : int;
    j_terms : (int * Indexing.symbol) list;
    j_offset : int;
  }
end

exception Affine_window_unsupported

type checked_index_arith = {
  iprec : Ops.prec;
  checked : int -> int;
  add : int -> int -> int;
  mul : int -> int -> int;
}

let make_checked_index_arith () : checked_index_arith =
  let iprec = Ops.index_prec () in
  let limit =
    if Ops.equal_prec iprec Ops.int32 then Int.of_int32_exn Int32.max_value else Int.max_value / 4
  in
  let checked n = if n < -limit || n > limit then raise Affine_window_unsupported else n in
  let add a b = checked (checked a + checked b) in
  let mul a b =
    let a = checked a and b = checked b in
    if a <> 0 && abs b > limit / abs a then raise Affine_window_unsupported;
    a * b
  in
  { iprec; checked; add; mul }

let classify_affine_window_frames ~(arith : checked_index_arith) ~dims ~all ~di ~max_residue_nests :
    Affine_window_frame.frame list =
  let sym_eq = Indexing.equal_symbol in
  let loop_position s =
    match List.findi all ~f:(fun _ (s', _) -> sym_eq s s') with
    | Some (pos, (_, n)) -> (pos, arith.checked n)
    | None -> raise Affine_window_unsupported
  in
  let pairs_rev, write_syms =
    Indexing.Index_vec.foldi di ~init:([], []) ~f:(fun axis (pairs, syms) -> function
      | Indexing.Iterator s -> (pairs, s :: syms)
      | Fixed_idx _ -> (pairs, syms)
      | Affine { symbols = [ (a, i) ]; offset } when a > 0 ->
          let _, imax = loop_position i in
          ignore (arith.add (arith.mul a imax) offset : int);
          ignore (arith.checked (Indexing.Dims.get dims axis) : int);
          (pairs, i :: syms)
      | Affine { symbols = [ (a, i); (b, j) ]; offset } when a > 0 && b > 0 ->
          ((axis, (a, i), (b, j), offset) :: pairs, i :: j :: syms)
      | Affine _ | Sub_axis | Concat _ -> raise Affine_window_unsupported)
  in
  if List.contains_dup write_syms ~compare:Indexing.compare_symbol then
    raise Affine_window_unsupported;
  List.filter_map (List.rev pairs_rev) ~f:(fun (axis, (a, i), (b, j), offset) ->
      let pi, imax = loop_position i and pj, jmax = loop_position j in
      let (a, i, imax), (b, j, jmax) =
        if pi < pj then ((a, i, imax), (b, j, jmax)) else ((b, j, jmax), (a, i, imax))
      in
      let early = i and late = j in
      let g = Utils.gcd (arith.checked a) (arith.checked b) in
      ignore (arith.add (arith.mul a imax) (arith.mul b jmax) : int);
      ignore (arith.checked offset : int);
      ignore (arith.checked (Indexing.Dims.get dims axis) : int);
      let na = a / g and nb = b / g in
      if imax < nb || jmax < na then None
      else
        (* Each residue tuple duplicates the body. Choose the shorter-scan frame first (ties to
           fewer residues), then refuse if its residue count exceeds the cap rather than falling
           back to a high-scan frame that turns a linear nest into a quadratic guard scan. The
           product across axes is capped separately below. *)
        let qa = jmax / na and qb = imax / nb in
        let (a, i, imax), (b, j, jmax), descending =
          if qa < qb || (qa = qb && na <= nb) then ((a, i, imax), (b, j, jmax), true)
          else ((b, j, jmax), (a, i, imax), false)
        in
        let a_step = a / g and b_step = b / g in
        if a_step > max_residue_nests then raise Affine_window_unsupported;
        Some
          {
            Affine_window_frame.axis;
            offset;
            early;
            late;
            a;
            i;
            imax;
            b;
            j;
            jmax;
            a_step;
            b_step;
            descending;
          })

let enumerate_affine_window_residues ~(arith : checked_index_arith) ~dims ~max_residue_nests
    (frames : Affine_window_frame.frame list) =
  ignore
    (List.fold frames ~init:1 ~f:(fun prod f ->
         if prod > max_residue_nests / f.Affine_window_frame.a_step then
           raise Affine_window_unsupported
         else prod * f.Affine_window_frame.a_step)
      : int);
  let axis_residues =
    List.map frames ~f:(fun f ->
        List.filter_map (List.range 0 f.Affine_window_frame.a_step) ~f:(fun r ->
            let qmax = (f.Affine_window_frame.jmax - r) / f.Affine_window_frame.a_step in
            (* The intervals [b_step*q, b_step*q+imax] overlap, so their union has no holes. Clip
               the owner loop to the physical destination before the peel moves its accumulator
               transfers outside the update guards. *)
            let phase_offset =
              arith.add (arith.mul f.Affine_window_frame.b r) f.Affine_window_frame.offset
            in
            let lo = max 0 (-fdiv_int phase_offset f.Affine_window_frame.a) in
            let hi =
              min
                (arith.add f.Affine_window_frame.imax (arith.mul f.Affine_window_frame.b_step qmax))
                (fdiv_int
                   (arith.add
                      (Indexing.Dims.get dims f.Affine_window_frame.axis - 1)
                      (-phase_offset))
                   f.Affine_window_frame.a)
            in
            Option.some_if (lo <= hi) (f, r, qmax, lo, hi)))
  in
  List.fold_right axis_residues ~init:[ [] ] ~f:(fun rs acc ->
      List.concat_map rs ~f:(fun r -> List.map acc ~f:(fun rest -> r :: rest)))

let reparametrize_affine_window_phase ~(arith : checked_index_arith) ~dims ~all ~remaining
    ~single_phase ~is_write ~di ~guards ~llsc ~leaf combo : t =
  let sym_eq = Indexing.equal_symbol in
  let find loops s = List.Assoc.find loops s ~equal:sym_eq in
  let compare_index a b =
    (Binop (Ops.Cmple, (Embed_index a, arith.iprec), (Embed_index b, arith.iprec)), arith.iprec)
  in
  let bindings =
    List.map combo ~f:(fun (frame, r, qmax, lo, hi) ->
        let owner = Indexing.get_symbol () and step = Indexing.get_symbol () in
        let qdir, q0 = if frame.Affine_window_frame.descending then (-1, qmax) else (1, 0) in
        let i_terms = [ (1, owner); (-qdir * frame.Affine_window_frame.b_step, step) ] in
        let i_offset = arith.add lo (-arith.mul frame.Affine_window_frame.b_step q0) in
        let j_terms = [ (qdir * frame.Affine_window_frame.a_step, step) ] in
        let j_offset = arith.add r (arith.mul frame.Affine_window_frame.a_step q0) in
        {
          Affine_window_frame.frame;
          qmax;
          lo;
          hi;
          owner;
          step;
          i_terms;
          i_offset;
          j_terms;
          j_offset;
        })
  in
  let others =
    List.map remaining ~f:(fun (s, n) ->
        (s, ((if single_phase then s else Indexing.get_symbol ()), n)))
  in
  let writes = List.filter_map others ~f:(fun (s, l) -> Option.some_if (is_write s) l) in
  let owners =
    List.map bindings ~f:(fun b ->
        (b.Affine_window_frame.owner, b.Affine_window_frame.hi - b.Affine_window_frame.lo))
  in
  let cell_loops = writes @ owners in
  let reductions =
    List.filter_map all ~f:(fun (s, _) ->
        match List.find bindings ~f:(fun b -> sym_eq s b.Affine_window_frame.frame.early) with
        | Some b -> Some (b.Affine_window_frame.step, b.Affine_window_frame.qmax)
        | None ->
            if
              List.exists bindings ~f:(fun b -> sym_eq s b.Affine_window_frame.frame.late)
              || is_write s
            then None
            else find others s)
  in
  let order = cell_loops @ reductions in
  let range s = Option.map (find order s) ~f:(fun hi -> (0, hi)) in
  let subst s =
    match
      List.find_map bindings ~f:(fun b ->
          if sym_eq s b.Affine_window_frame.frame.i then
            Some (b.Affine_window_frame.i_terms, b.Affine_window_frame.i_offset)
          else if sym_eq s b.Affine_window_frame.frame.j then
            Some (b.Affine_window_frame.j_terms, b.Affine_window_frame.j_offset)
          else None)
    with
    | Some res -> res
    | None -> ([ (1, Option.value_map (find others s) ~default:s ~f:fst) ], 0)
  in
  let is_reparametrized s =
    List.exists bindings ~f:(fun b ->
        sym_eq s b.Affine_window_frame.owner || sym_eq s b.Affine_window_frame.step)
  in
  let normalize ~symbols ~offset =
    let index = Indexing.affine ~symbols ~offset in
    (* A translated expression must fit even on the rectangular iterations that its bounds guards
       discard. Count both signs to bound intermediate C arithmetic. *)
    (match index with
    | Indexing.Affine { symbols; offset }
      when List.exists symbols ~f:(fun (_, s) -> is_reparametrized s) ->
        ignore
          (List.fold symbols
             ~init:(abs (arith.checked offset))
             ~f:(fun sum (c, s) ->
               match find order s with
               | Some bound -> arith.add sum (abs (arith.mul c bound))
               | None -> raise Affine_window_unsupported)
            : int)
    | _ -> ());
    index
  in
  let fidx idx =
    let affine ~symbols ~offset =
      let symbols, offset =
        List.fold symbols ~init:([], offset) ~f:(fun (ts, off) (c, s) ->
            let by, delta = subst s in
            ( List.rev_append (List.map by ~f:(fun (k, t) -> (arith.mul c k, t))) ts,
              arith.add off (arith.mul c delta) ))
      in
      normalize ~symbols ~offset
    in
    match idx with
    | Indexing.Iterator s -> affine ~symbols:[ (1, s) ] ~offset:0
    | Affine { symbols; offset } -> affine ~symbols ~offset
    | Fixed_idx _ | Sub_axis -> idx
    | Concat _ -> raise Affine_window_unsupported
  in
  let rec read (r : read) : read =
    match r with
    | Read_get (tn, idx) -> Read_get (tn, Indexing.Index_vec.map idx ~f:fidx)
    | Read_constant _ | Read_constant_bits _ -> r
    | Read_round (inner, t) -> Read_round (read inner, t)
    | Read_get_dynamic _ | Read_merge_buffer _ | Read_local _ | Read_local_scope _ ->
        raise Affine_window_unsupported
  and scalar (v : scalar_t) : scalar_t =
    match v with
    | Get (tn, idx) -> Get (tn, Indexing.Index_vec.map idx ~f:fidx)
    | Embed_index idx -> Embed_index (fidx idx)
    | Round_read (r, t) -> Round_read (read r, t)
    | Unop (op, a) -> Unop (op, arg a)
    | Binop (op, a, b) -> Binop (op, arg a, arg b)
    | Ternop (op, a, b, c) -> Ternop (op, arg a, arg b, arg c)
    | Constant _ | Constant_bits _ -> v
    | Get_dynamic _ | Get_merge_buffer _ | Get_local _ | Local_scope _ ->
        raise Affine_window_unsupported
  and arg (v, p) = (scalar v, p) in
  let idcs = Indexing.Index_vec.map di ~f:fidx in
  let coords = Affine.view ~dims idcs in
  let cell_syms = List.map cell_loops ~f:fst in
  let is_cell_loop s = List.mem cell_syms s ~equal:sym_eq in
  let red_syms = List.map reductions ~f:fst in
  if
    Indexing.Index_vec.exists idcs ~f:(fun idx ->
        List.exists red_syms ~f:(fun s -> Indexing.axis_index_mentions_symbol s idx))
    || not
         (Affine.within_box ~range coords
         && Affine.separates ~range ~concurrent:is_cell_loop ~syms:cell_syms ~coords)
  then raise Affine_window_unsupported;
  let bound_guards =
    List.concat_map bindings ~f:(fun b ->
        let i_index =
          normalize ~symbols:b.Affine_window_frame.i_terms ~offset:b.Affine_window_frame.i_offset
        in
        [
          compare_index (Indexing.Fixed_idx 0) i_index;
          compare_index i_index (Indexing.Fixed_idx b.Affine_window_frame.frame.imax);
        ])
  in
  let guards = bound_guards @ List.map guards ~f:arg in
  let leaf =
    match leaf with Set r -> Set { r with idcs; llsc = scalar llsc } | _ -> assert false
  in
  rebuild_sunk_nest order guards leaf

(* Per-axis ownership and original contribution order (gh-ocannl-2423, gh-ocannl-2464). When [di]
   has plain [Iterator] axes, [Fixed_idx] axes and independent positive affine axes (all write
   symbols pairwise distinct), a single-term axis [a*i + c] fixes [i] and stays a cell loop.
   Classify each two-term axis [a_m*i_m + b_m*j_m + c_m] separately with [g_m = gcd(a_m, b_m)]: -
   Non-overlapping ([imax_m < b_m/g_m || jmax_m < a_m/g_m]): injective on [0..imax_m] x [0..jmax_m],
   so both iterators stay outer cell loops. - Overlapping ([imax_m >= b_m/g_m && jmax_m >=
   a_m/g_m]): set [j_m = r_m + (a_m/g_m)*q_m] and [p_m = i_m + (b_m/g_m)*q_m] (or the symmetric
   frame). The axis coordinate is [a_m*p_m + b_m*r_m + c_m], and since [gcd(a_m/g_m, b_m/g_m) = 1]
   and [|r - r'| < a_m/g_m], [(r_m, p_m)] determines it uniquely. A cell is a tuple of axis
   coordinates, so distinct residue tuples own pairwise disjoint cell sets, and within each tuple
   the cell loops determine every cell uniquely (certified on the rebuilt cell by
   [Affine.within_box], [Affine.separates] and absence of reduction symbols). Because [imax_m >=
   b_m/g_m], the union of [p_m] intervals over [q_m] has no holes, so clipping to [lo_m..hi_m] keeps
   the owner in bounds unconditionally for the peel.

   Contribution order: fix a cell [x] and two distinct guard-passing original tuples hitting [x].
   Their outermost differing position in the original loop list cannot be a plain or single-term
   write loop or either iterator of an injective pair (each is fixed by [x]), nor [late_m] of an
   overlapping pair ([early_m] precedes [late_m], and agreement on [early_m] fixes [late_m]). It
   must be a pure reduction or some [early_m]. Replacing each [early_m] in place by [step_m]
   oriented so [early_m] ascends with [step_m] (visiting [q_m] descending when [early_m = i_m],
   ascending when [early_m = j_m]), dropping each [late_m] and all write loops, and keeping pure
   reductions in place therefore preserves every cell's exact lexicographic contribution order for
   arbitrary interleaving. *)
let affine_window loops guards d di llsc leaf : t option =
  let arith = make_checked_index_arith () in
  let sym_eq = Indexing.equal_symbol in
  let all = List.map loops ~f:(fun (s, n, _) -> (s, n)) in
  let find loops s = List.Assoc.find loops s ~equal:sym_eq in
  try
    let dims = Lazy.force d.Tn.dims in
    if
      Indexing.Dims.length dims <> Indexing.Index_vec.length di
      || Indexing.Dims.exists dims ~f:(fun dim -> dim <= 0)
      || List.contains_dup (List.map all ~f:fst) ~compare:Indexing.compare_symbol
      || Option.is_none (accum_update_parts ~tn:d ~idcs:di llsc)
    then raise Affine_window_unsupported;
    let max_residue_nests = 64 in
    let frames = classify_affine_window_frames ~arith ~dims ~all ~di ~max_residue_nests in
    let is_write s = Indexing.Index_vec.exists di ~f:(Indexing.axis_index_mentions_symbol s) in
    match frames with
    | [] ->
        (* Every axis is injective, so interchange suffices. Reuse the generic separation proof,
           including the bounds the guarded peel will need. *)
        let writes, reductions = List.partition_tf all ~f:(fun (s, _) -> is_write s) in
        let range s = Option.map (find all s) ~f:(fun hi -> (0, hi)) in
        let coords = Affine.view ~dims di in
        if
          List.equal (fun (s, _) (s', _) -> sym_eq s s') all (writes @ reductions)
          || not
               (Affine.within_box ~range coords
               && Affine.separates ~range ~concurrent:is_write ~syms:(List.map writes ~f:fst)
                    ~coords)
        then None
        else Some (rebuild_sunk_nest (writes @ reductions) guards leaf)
    | _ :: _ ->
        let combos = enumerate_affine_window_residues ~arith ~dims ~max_residue_nests frames in
        if List.is_empty combos then None
        else
          let single_phase = List.length combos = 1 in
          let is_overlapping_sym s =
            List.exists frames ~f:(fun f ->
                sym_eq s f.Affine_window_frame.i || sym_eq s f.Affine_window_frame.j)
          in
          let remaining = List.filter all ~f:(fun (s, _) -> not (is_overlapping_sym s)) in
          Some
            (unflat_lines
               (List.map combos
                  ~f:
                    (reparametrize_affine_window_phase ~arith ~dims ~all ~remaining ~single_phase
                       ~is_write ~di ~guards ~llsc ~leaf)))
  with Affine_window_unsupported -> None

(* gh-ocannl-2362: the reduction sink for narrow-float accumulation targets. Backprop lowers a
   gradient over its FORWARD op's product space, the result's axes first, so a weight gradient
   [dw[i,j] += x[b,s,i] * dy[b,s,j]] runs [for b, s, j, i] -- its reduction loops OUTSIDE the loops
   of the cell it writes. Code generation localizes an accumulator only over reduction levels BELOW
   the cell's own loops ([peel_accum_nest]), so such a nest read-modify-writes its node at every
   step, and at narrow storage that rounds every step: against the [bf16_arithmetic] /
   [fp16_arithmetic] policies' wide residency, and against every [Privatize] tile, which the shared
   width decision ([decide_accum_width]) keeps at storage to match.

   The stage moves the written cell's loops above the reduction loops, each group in its original
   relative order (the order [Sketch_families.reduction_sink]'s swap chain reaches on the CUDA/HIP
   schedules, which leaves narrow sites alone for exactly this reason). Every cell then receives its
   contributions in the order it did, so the program's semantics are unchanged; what changes is that
   the reduction becomes a run of innermost levels code generation localizes at [accum_prec] and
   narrows once. At identity [accum_prec] (a narrow policy) a localized accumulator is exactly the
   read-modify-write (gh-ocannl-639), so values move only where the backend widens, which is the
   residency its policy promises.

   Fail-closed allowlist, per maximal perfect serial chain (each level ONE statement, every loop
   [Serial], starting at 0, not dead, distinct loop symbols), with a [Set] leaf: - the target's
   storage precision is a narrow float ([Ops.is_narrow_float]); f32, f64 and integer targets keep
   their lowered order. Kept narrow-only after paired exclusive [mac-studio] (Apple M4 Max) f32
   untuned backward A/Bs (gh-ocannl-2422; paired timings and spreads in
   [docs/agent-notes/backend-precision-and-simd.md]): ungating regressed cc on [gpt2_mini_train] and
   [cifar_resnet] (both plain-cell and overlapping-window sinking hurt CPU backward), while Metal
   gained on those two yet regressed on [lenet] under overlapping-window sinking. Because the
   optimizer is backend-independent, one ungated pass cannot replace the narrow-only gate plus the
   GPU schedule-time sink ([Autotune.reduction_sink]); - the leaf reads its target, and only at its
   own cell (no other cell, no [Get_dynamic], no [Local_scope] body mentioning it), so no step
   observes another cell's progress; - cell loops are plain iterators or belong to positive single-
   or two-iterator affine axes (gh-ocannl-2423, gh-ocannl-2464, gh-ocannl-2479) with
   pairwise-distinct write symbols across all axes. Each overlapping pair is reparametrized by
   residue and owner so the outer cell loops own all windows and the entire reduction can stay at
   [accum_prec]. The update must be an ordinary accumulation with remappable indices. Coupled affine
   pairs sharing an iterator, other affine forms, concatenation, residue products past the code-size
   cap and unproved bounds decline. Injective pairs keep both iterators as outer cell loops after
   the separation proof; - guards between levels are [pure_index_guard]s; each moves to just inside
   the innermost (new order) chain loop it mentions, or above the chain if it mentions none -- a
   pure guard filters tuples, so where it sits below its own loops changes neither which tuples run
   nor their order. [Set_dynamic] scatters, [Tile_mma], scans, sibling statements and every other
   leaf are left alone (narrow-float [Set_dynamic] add-scatters are widened by
   {!Ll_scatter.widen_narrow_scatters} in {!Low_level.specialize_proc}). Runs after
   [rewrite_one_hot_reductions], whose scatter match wants the vocabulary loop innermost as lowered
   (gh-ocannl-466). *)
let sink_narrow_reduction_loops (llc : t) : t =
  let only_self_reads d di =
    let rec go (s : scalar_t) =
      match s with
      | Get (g, i) -> (not (Tn.equal g d)) || Indexing.Index_vec.equal i di
      | Get_dynamic { tn = g; _ } when Tn.equal g d -> false
      | Local_scope { body; _ } -> not (code_mentions_tn ~merge_buffer:false d body)
      | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non go) s)
    in
    go
  in
  let rec reads_self d di (s : scalar_t) =
    match s with
    | Get (g, i) -> same_cell (d, di) (g, i)
    | Local_scope _ | Get_dynamic _ -> false
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:(reads_self d di) s
  in
  (* The chain from a loop down: loops outermost first, each with the guards found directly inside
     it (outermost first), and the leaf. [None] where the chain is not of the allowlisted shape. *)
  let rec chain (c : t) =
    match c with
    | For_loop { index; from_ = 0; to_; body; axis = Serial } when to_ >= 0 -> (
        match chain_body body with
        | Some (guards, loops, leaf) -> Some ((index, to_, guards) :: loops, leaf)
        | None -> None)
    | _ -> None
  and chain_body (c : t) =
    match c with
    | If { cond = (cond, _) as cond_arg; body } when pure_index_guard cond -> (
        match chain_body body with
        | Some (guards, loops, leaf) -> Some (cond_arg :: guards, loops, leaf)
        | None -> None)
    | For_loop _ -> Option.map (chain c) ~f:(fun (loops, leaf) -> ([], loops, leaf))
    | Set _ -> Some ([], [], c)
    | _ -> None
  in
  let sink (c : t) : t option =
    match chain c with
    | Some ((_ :: _ :: _ as loops), (Set { tn = d; idcs = di; llsc; _ } as leaf))
      when Ops.is_narrow_float (Lazy.force d.Tn.storage_prec)
           && reads_self d di llsc && only_self_reads d di llsc ->
        let syms = List.map loops ~f:(fun (s, _, _) -> s) in
        let mentions = Indexing.axis_index_mentions_symbol in
        let is_write s = Indexing.Index_vec.exists di ~f:(mentions s) in
        let plain s =
          Indexing.Index_vec.count di ~f:(mentions s) = 1
          && Indexing.Index_vec.exists di ~f:(Indexing.equal_axis_index (Indexing.Iterator s))
        in
        let guards = List.concat_map loops ~f:(fun (_, _, gs) -> gs) in
        if not (List.for_all syms ~f:(fun s -> (not (is_write s)) || plain s)) then
          affine_window loops guards d di llsc leaf
        else
          let writes, reductions = List.partition_tf loops ~f:(fun (s, _, _) -> is_write s) in
          let order = writes @ reductions in
          if List.equal Indexing.equal_symbol syms (List.map order ~f:(fun (s, _, _) -> s)) then
            None
          else Some (rebuild_sunk_nest (List.map order ~f:(fun (s, n, _) -> (s, n))) guards leaf)
    | _ -> None
  in
  let rec walk (c : t) : t =
    match c with
    | For_loop ({ body; _ } as r) -> (
        match sink c with Some sunk -> sunk | None -> For_loop { r with body = walk body })
    | Seq (a, b) -> Seq (walk a, walk b)
    | If ({ body; _ } as r) -> If { r with body = walk body }
    | _ -> c
  in
  walk llc

(* gh-ocannl-2542: canonicalize float subtractive self-accumulations inside reduction loops so the
   rest of the compiler sees a standard associative-commutative [Add] reduction.

   Closed allowlist: rewrites ONLY a static [Set] of the form [Set { tn; idcs; llsc = Binop
   (Ops.Sub, (Get (tn', idcs'), p_acc), (b, p_b)); _ }] where: - [Ops.is_float (Lazy.force
   tn.Tn.storage_prec)] (IEEE-754 negation is an exact sign-bit flip, so [a + (-b)] equals [a - b]
   across all finite values, signed zeros, and infinities, and preserves NaN-ness — IEEE arithmetic
   does not prescribe NaN sign/payload bits — while excluding signed-integer [-INT_MIN] UB and
   unsigned promotions); - [Tn.equal tn tn'] and [Array.equal Indexing.equal_axis_index idcs idcs']
   (left-operand self-accumulation [acc = acc - b]; right-operand [b - acc] is an alternating
   recurrence and is left alone); - [not (scalar_mentions_tn ~merge_buffer:false tn b)] ([b] does
   not read [tn]); - at least one enclosing live [For_loop] ([to_ >= from_]) binds a symbol not
   mentioned in [idcs] (so pointwise updates such as SGD [p =- lr * delta] and 0-D scalar updates
   stay [Sub]).

   Deliberately excluded: integer precisions, non-reduction/pointwise [Sub], right-hand [b - acc],
   self-referencing [b], [Set_local] inside pre-existing [Local_scope] (preserving the non-reduction
   recurrence boundary test/operations/accum_width.ml pins), [Set_dynamic] scatters, and raw
   [analyze_proc] / [specialize_proc] probes.

   The new [Unop (Ops.Neg, (b, p_b))] carries annotation [p_tn = Lazy.force tn.Tn.storage_prec],
   matching the homogeneous [Add] slot's storage precision so [validate_operand_precisions] accepts
   it at both gates. Because [Add] and [Neg] are homogeneous operators
   (docs/agent-notes/backend-precision-and-simd.md, "Storage and compute precision"), a localized
   widened accumulator under [Bf16_wide] evaluates the full update expression — including [b] and
   [Neg] — at the accumulator's widened precision (matching the intended [Bf16_wide] contract for
   additive reductions), whereas under [Bf16_narrow] on storage-resident backends it evaluates at
   storage precision. Running ahead of [cached_analyze_proc] ensures both virtualized and
   materialized placements receive the same [Ops.Add] reduction classification (accumulator
   residency and Metal's localized [volatile_serial_accumulation] protection). *)
let canonicalize_sub_accumulations (llc : t) : t =
  let rec go ~enclosing_for (c : t) : t =
    match c with
    | For_loop { index; from_; to_; _ } ->
        let enclosing_for = if to_ >= from_ then index :: enclosing_for else enclosing_for in
        map_stmt_bodies ~stmt:(go ~enclosing_for) c
    | Set ({ tn; idcs; llsc = Binop (Ops.Sub, (Get (tn', idcs'), p_acc), (b, p_b)); _ } as r) ->
        let p_tn = tn_prec tn in
        if
          Ops.is_float p_tn
          && same_cell (tn, idcs) (tn', idcs')
          && (not (scalar_mentions_tn ~merge_buffer:false tn b))
          && List.exists enclosing_for ~f:(fun s ->
              not (Indexing.Index_vec.exists idcs ~f:(axis_index_mentions_symbol s)))
        then
          Set
            {
              r with
              llsc = Binop (Ops.Add, (Get (tn', idcs'), p_acc), (Unop (Ops.Neg, (b, p_b)), p_tn));
            }
        else c
    (* A scan's binder is not an enclosing [For_loop]; scalars (scope bodies included) are not
       entered. *)
    | _ -> map_stmt_bodies ~stmt:(go ~enclosing_for) c
  in
  go ~enclosing_for:[] llc

(* gh-ocannl-2811: a narrow node's store whose value only selects -- a [Where] tree, through
   projections, whose leaves are each a read or a literal -- and selects at least one value that
   narrows into the node (a read {!narrows_into} its precision, or an integer literal it may not
   hold) rounds whichever value it selects, in either placement. Rounding commutes with selection,
   so the store's own rounding is a rounding of each read and integer leaf, and it is written here,
   in the producer's code, before any placement or reader sees it: every placement, every reader
   (whichever arms its replay elides) and every later write of the node then observes the stored
   value. A leaf of the node's own precision is rounded too, since it may read a virtual node whose
   arithmetic computes wider (gh-ocannl-2809 inlines it under the rounding). Each leaf converts
   directly, as a narrowing read does: a materialized store of an f64 or integer leaf used to
   convert through the compute precision first, rounding twice; an integer literal ([Constant_bits])
   keeps its int64 conversion, the backend's exact codec, and a [Constant] is rounded at lowering
   (gh-ocannl-2046). The tree is read as written, no condition consulted: a [Where] with an arm
   computing anything, a [Max] or a [Relu] included, is arithmetic, gh-ocannl-1965's, untouched,
   whether or not a condition can reach that arm. *)
let round_selected_reads (llc : t) : t =
  (* Whether [prec] holds the integer [b] exactly. Its odd part must fit the significand; then
     [Int64.to_float] is exact, and [Ops.round_to_prec] decides the exponent range. *)
  let int64_held ~prec b =
    Int64.equal b 0L
    ||
    let odd = Int64.shift_right b (Int64.ctz b) in
    let width = if Int64.equal odd (-1L) then 1 else 64 - Int64.clz (Int64.abs odd) in
    width <= Ops.significand_bits prec
    &&
    let x = Int64.to_float b in
    Float.equal (Ops.round_to_prec prec x) x
  in
  let selection ~prec v =
    (* [Some narrowing] over a [Where] tree of reads and literals, [None] for anything computed. The
       tree is read as written: no condition is consulted, so an arm computing anything makes the
       store arithmetic whether or not a condition reaches it. *)
    let rec leaves v =
      match strip_projections v with
      | Ternop (Where, _, (a, _), (b, _)) -> Option.map2 (leaves a) (leaves b) ~f:( || )
      | Constant _ -> Some false
      | Constant_bits b -> Some (not (int64_held ~prec b))
      | v -> Option.map (stored_read_prec v) ~f:(fun from -> narrows_into ~from ~to_:prec)
    in
    match strip_projections v with
    | Ternop (Where, _, _, _) -> Option.value (leaves v) ~default:false
    | _ -> false
  in
  let rec round_leaves ~prec ((v, ann) as a : scalar_arg) : scalar_arg =
    match v with
    | Ternop (Where, c, x, y) -> (Ternop (Where, c, round_leaves ~prec x, round_leaves ~prec y), ann)
    | Unop (Identity, x) -> (Unop (Identity, round_leaves ~prec x), ann)
    | Binop (Arg1, x, y) -> (Binop (Arg1, round_leaves ~prec x, y), ann)
    | Binop (Arg2, x, y) -> (Binop (Arg2, x, round_leaves ~prec y), ann)
    | Round_read (_, t) when Ops.equal_prec t prec -> a
    | Constant_bits b -> (Round_read (Read_constant_bits b, prec), prec)
    | _ when Option.is_some (stored_read_prec v) -> (
        match read_of_scalar v with Some r -> (Round_read (r, prec), prec) | None -> a)
    | _ -> a
  in
  let rec stmt (c : t) : t =
    match c with
    | Set ({ tn; llsc; _ } as set) when Ops.is_narrow_float (Lazy.force tn.Tn.storage_prec) ->
        let prec = Lazy.force tn.Tn.storage_prec in
        if selection ~prec llsc then Set { set with llsc = fst (round_leaves ~prec (llsc, prec)) }
        else c
    | Seq (a, b) -> Seq (stmt a, stmt b)
    | For_loop ({ body; _ } as l) -> For_loop { l with body = stmt body }
    | If ({ body; _ } as g) -> If { g with body = stmt body }
    | Scan_loop ({ body; _ } as l) -> Scan_loop { l with body = stmt body }
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Zero_out _ | Set _
    | Set_dynamic _ | Set_from_vec _ | Set_local _ | Declare_local _ | Tile_mma _ ->
        c
  in
  stmt llc

module For_low_level = struct
  let round_selected_reads = round_selected_reads
end
