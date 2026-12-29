open Base
module Tn = Tnode

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_PROJECTION_NESTS=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_PROJECTION_NESTS"]

(* gh-490 symbolic extents: wrap a loop body in [index < value] when the loop iterates a
   symbolic-extent axis AND the extent's symbol is among the routine's bindings (so the value is a
   kernel parameter). An unbound extent symbol keeps the maximum-extent semantics: the loop covers
   the whole (max-sized) buffer, exactly as if the extent were written concretely. *)
let bound_extent ~static_indices ~(projections : Indexing.projections) iter =
  match
    List.Assoc.find projections.extent_syms ~equal:(Option.equal Indexing.equal_symbol) (Some iter)
  with
  | Some sym when List.mem static_indices sym ~equal:Indexing.equal_static_symbol -> Some sym
  | _ -> None

let guard_below_extent ~index (sym : Indexing.static_symbol) body =
  let iprec = Ops.index_prec () in
  let cond =
    Low_level.Binop
      ( Ops.Cmplt,
        (Low_level.Embed_index (Indexing.Iterator index), iprec),
        (Low_level.Embed_index (Indexing.Iterator sym.Indexing.static_symbol), iprec) )
  in
  Low_level.If { cond = (cond, iprec); body }

let extent_guard ~static_indices ~(projections : Indexing.projections) ~index ~iter body =
  match bound_extent ~static_indices ~projections iter with
  | Some sym -> guard_below_extent ~index sym body
  | None -> body

(* Apply left padding offsets to convert from semantic to buffer indices. Semantic indices can be
   negative (e.g., -1 for convolution padding), but buffer indices must be non-negative. Adding
   left_padding converts semantic to buffer space.

   A [Concat] axis cannot arrive here: the loop nest around this access iterates a concatenation's
   segments one at a time, so what reaches an access index is the segment's own iterator. Shifting
   the axis would have to shift every segment's loop bounds instead, which is not a rewrite of one
   index -- hence the explicit refusal rather than a guess. *)
let apply_padding_offset (tn : Tn.t) (idcs : Indexing.Index_vec.t) : Indexing.Index_vec.t =
  match Tn.get_padding tn with
  | None -> idcs
  | Some (padding_arr, _) ->
      Indexing.Index_vec.mapi idcs ~f:(fun i idx ->
          if i >= Array.length padding_arr then idx
          else
            let left_pad = padding_arr.(i).Ops.left in
            if left_pad = 0 then idx
            else
              match idx with
              | Fixed_idx n -> Fixed_idx (n + left_pad)
              | Iterator s -> Indexing.affine ~symbols:[ (1, s) ] ~offset:left_pad
              | Affine { symbols; offset } -> Indexing.affine ~symbols ~offset:(offset + left_pad)
              | Sub_axis -> Sub_axis
              | Concat _ ->
                  raise
                  @@ Utils.User_error
                       (Stdlib.Format.asprintf
                          "Assignments.to_low_level: a concatenated axis cannot carry a padding \
                           shift (node %a, axis %d); the segments of a concatenation are iterated \
                           one loop each, so an access index is always a segment's own iterator"
                          Tn.Debug_name.pp (Tn.debug_name tn) i))

let is_padded tn = Option.is_some (Tn.get_padding tn)

(* gh-504 clamped windows: a padded ([=]-mode) max-family window spec registers no margin demand
   (see [Row_proj.solve_proj_equations]'s [clamp_padded]), so its semantic indices can escape the
   operand's valid region; the clamp is rendered here as a range guard on the accumulation statement
   — an out-of-range position contributes the accumulation identity, which is the same as not
   visiting it. [index_interval] bounds a semantic index over the loop ranges of its symbols;
   [`Unbounded] when a symbol's range is unknown (e.g. a static routine binding), leaving the access
   unguarded (conservative: such accesses are in-range by construction). A bound the host integer
   cannot represent is [`Overflow], never a wrapped range: a wrapped bound can look in range and
   drop a guard the access needs, so the caller keeps both guards. *)
let index_interval ~sizes (idx : Indexing.axis_index) =
  match Indexing.affine_terms idx with
  | None -> `Unbounded
  | Some form -> (
      match
        Indexing.affine_range
          ~range:(fun s -> Option.map (Map.find sizes s) ~f:(fun d -> (0, d - 1)))
          form
      with
      | Bounded range -> `Bounded range
      | Unbounded -> `Unbounded
      | Overflow -> `Overflow)

(* Range-guard conditions for the axes of an access at (semantic, pre-padding-shift) [idcs] that can
   escape the operand's valid region [0, N) — unless the escape is covered by committed margins
   holding this accumulation's neutral element (the physical-halo mechanism). A covered READ is
   exact: the margins hold the neutral element, so the escaped positions contribute the identity. A
   covered WRITE (a padded window's transpose: a padded convolution's input gradient) stores the
   padding positions' contributions into the margins; it stays unguarded so the hot loop carries no
   per-element test, and sets [covered_write], whose writer re-establishes the committed value after
   its loop nest (gh-ocannl-1496, [margin_restores]). *)
let clamp_conds ?covered_write ~accum ~sizes (tn : Tn.t) (idcs : Indexing.Index_vec.t) :
    Low_level.scalar_arg list =
  let padding = Tn.get_padding tn in
  let sem_dims = Tn.dims_without_padding tn in
  let idcs, sem_dims =
    if Indexing.Index_vec.exists idcs ~f:(function Indexing.Sub_axis -> true | _ -> false) then (
      (* Sub_axis indices describe one flat address, not independently bounded coordinates. The
         renderer retains each axis's stride while dropping Sub_axis's contribution. *)
      (match padding with
      | Some (pads, _) when Array.exists pads ~f:(fun p -> p.Ops.left <> 0 || p.Ops.right <> 0) ->
          raise
          @@ Utils.User_error
               "Flattened Sub_axis access to a padded tensor has no supported logical-to-physical \
                layout; materialize an unpadded copy before flattening"
      | _ -> ());
      let flat_idx = Indexing.reflect_projection ~dims:sem_dims ~projection:idcs in
      let flat_dim =
        (* Right-to-left order matches [reflect_projection]'s stride fold so a trailing zero
           dimension agrees with it instead of overflowing a prefix product. *)
        match Indexing.Checked.Int.product (List.rev (Array.to_list sem_dims)) with
        | Some n -> n
        | None ->
            invalid_arg
              (Printf.sprintf "Assignments.clamp_conds: flattened extent for dims %s overflows int"
                 (Indexing.dims_to_string sem_dims))
      in
      (Indexing.Index_vec.singleton flat_idx, [| flat_dim |]))
    else (idcs, sem_dims)
  in
  let iprec = Ops.index_prec () in
  let embed idx = (Low_level.Embed_index idx, iprec) in
  List.filter_mapi (Indexing.Index_vec.to_list idcs) ~f:(fun i idx ->
      if i >= Array.length sem_dims then None
      else
        match index_interval ~sizes idx with
        | `Unbounded -> None
        | (`Bounded _ | `Overflow) as range -> (
            let n = sem_dims.(i) in
            let below, above =
              match range with `Bounded (lo, hi) -> (lo < 0, hi >= n) | `Overflow -> (true, true)
            in
            if not (below || above) then None
            else
              let covered =
                match (padding, range) with
                | Some (pads, v), `Bounded (lo, hi) ->
                    i < Array.length pads
                    && Float.(v = Ops.neutral_elem accum)
                    && lo >= -pads.(i).Ops.left
                    && hi < n + pads.(i).Ops.right
                | _ -> false
              in
              if covered then (
                Option.iter covered_write ~f:(fun r -> r := true);
                None)
              else
                (* One canonical shape per role: a lower bound is a direct [0 <= idx], an upper
                   bound the strict [idx < n]. *)
                let lower =
                  if below then
                    Some (Low_level.Binop (Ops.Cmple, embed (Indexing.Fixed_idx 0), embed idx))
                  else None
                in
                let upper =
                  if above then
                    Some (Low_level.Binop (Ops.Cmplt, embed idx, embed (Indexing.Fixed_idx n)))
                  else None
                in
                match (lower, upper) with
                | Some l, Some u -> Some (Low_level.Binop (Ops.And, (l, iprec), (u, iprec)), iprec)
                | Some c, None | None, Some c -> Some (c, iprec)
                | None, None -> None))

let and_all (conds : Low_level.scalar_arg list) : Low_level.scalar_arg =
  List.reduce_exn conds ~f:(fun a b -> (Low_level.Binop (Ops.And, a, b), Ops.index_prec ()))

(* Redirect a slice-alias view to its parent: a read/write of the alias at [idcs] becomes a
   read/write of the parent at [batch_idx :: idcs] -- exactly the index the materializing copy loop
   used to build for its RHS. Recursive to cover (currently impossible) alias chains. The parent is
   unpadded by alias eligibility, so the downstream padding logic runs correctly against it
   (gh-ocannl-293 293a). *)
let rec resolve_alias ~placements (tn : Tn.t) (idcs : Indexing.Index_vec.t) :
    Tn.t * Indexing.Index_vec.t =
  match Tn.Placements.alias_of_open placements tn with
  | Some (parent, { static_symbol; _ }) ->
      resolve_alias ~placements parent
        (Indexing.Index_vec.append
           (Indexing.Index_vec.singleton (Indexing.Iterator static_symbol))
           idcs)
  | None -> (tn, idcs)

(* Scalar projections can spell the one cell as [] or [0]. Lowered accesses use the rank of the
   resolved buffer, so consumers can compare or substitute their indices. *)
let conform_rank (tn : Tn.t) (idcs : Indexing.Index_vec.t) =
  let dims = Lazy.force tn.dims in
  let idcs =
    match (Indexing.Index_vec.length idcs, Indexing.Dims.length dims) with
    | 0, 1 when Indexing.Dims.get dims 0 = 1 -> Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
    | 1, 0 when Indexing.equal_axis_index (Indexing.Index_vec.get idcs 0) (Fixed_idx 0) ->
        Indexing.Index_vec.empty
    | _ -> idcs
  in
  (if Indexing.Index_vec.length idcs <> Indexing.Dims.length dims then
     let dims = Indexing.Dims.to_string dims in
     let idcs = Sexp.to_string_hum ([%sexp_of: Indexing.Index_vec.t] idcs) in
     invalid_arg
       (Stdlib.Format.asprintf "Assignments.to_low_level: indexing mismatch for %a: shape %s vs. %s"
          Tn.Debug_name.pp (Tn.debug_name tn) dims idcs));
  idcs

(* Conform at the view, before [resolve_alias] prepends its batch index: the parent's rank is the
   view's plus one ([slice_alias_eligible]), so the empty projection on a [1] view of a [3; 1]
   parent addresses parent[batch, 0], and [0] on a rank-0 view of a [3] parent addresses
   parent[batch]. On a node that is no view this is [conform_rank] alone. *)
let resolve_view ~placements (tn : Tn.t) (idcs : Indexing.Index_vec.t) =
  resolve_alias ~placements tn (conform_rank tn idcs)

let set ~placements ?clamp ?margin_writes (tn : Tn.t) (idcs : Indexing.Index_vec.t)
    (llsc : Low_level.scalar_t) : Low_level.t =
  (* Write-through a slice-alias view goes to the parent buffer (gh-ocannl-293 293a). *)
  let tn, idcs = resolve_view ~placements tn idcs in
  Option.iter clamp ~f:(fun (accum, sizes, conds) ->
      let covered_write = ref false in
      conds := clamp_conds ~covered_write ~accum ~sizes tn idcs @ !conds;
      if !covered_write then
        Option.iter margin_writes ~f:(fun r ->
            if not (List.mem !r tn ~equal:Tn.equal) then r := tn :: !r));
  let idcs = if is_padded tn then apply_padding_offset tn idcs else idcs in
  Low_level.Set { tn; idcs; llsc; debug = "" }

let reset_padding_regions tn neutral_value : Low_level.t list =
  match Tn.get_padding tn with
  | None -> []
  | Some (padding_arr, _) ->
      Low_level.Comment
        (Stdlib.Format.asprintf "reset padding margins of %a to %s" Tnode.Debug_name.pp
           (Tnode.debug_name tn) (Float.to_string neutral_value))
      :: [
           Low_level.loop_over_padding_region ~dims:(Tn.dims_array tn) ~padding:padding_arr
             ~body:(fun idcs ->
               (* Leave [debug] blank so [C_syntax.resolve_store_source] renders padding-reset
                  stores through the batch-wide [Low_level.store_source_printer], matching the
                  node's other stores. *)
               Low_level.Set { tn; idcs; llsc = Low_level.Constant neutral_value; debug = "" });
         ]

(* The fill of a padded node's margins with its committed value; nothing for an unpadded node. *)
let margin_fill tn =
  match Tn.get_padding tn with Some (_, v) -> reset_padding_regions tn v | None -> []

(* gh-ocannl-1496: the margins a writer stored into through a covered (unguarded) window write --
   the padding positions' contributions of a padded window's transpose -- are restored to the
   committed value right after its loop nest, so that the contract the leading resets serve holds
   after the writer too: a padded node's margins hold its padding value whenever no writer is
   running. Without it a reader of the node through the same padded window (a [%cd] assignment
   reading a gradient through a padded convolution) read the contributions as data. Each node is
   restored once, with fresh loop symbols (a second [reset_padding_regions] call, never the leading
   resets' statements again: a binder shared by sibling loops is misread, gh-ocannl-1384), in the
   order the writes were lowered (gh-ocannl-1974: [margin_writes] is consed; a uid sort made the
   statements follow the order the nodes were created in). *)
let margin_restores (margin_writes : Tn.t list ref) : Low_level.t list =
  List.stable_dedup (List.rev !margin_writes) ~compare:Tn.compare |> List.concat_map ~f:margin_fill

(* An accumulation's nest between the margin fills of the nodes it writes ([padding_resets]) and the
   restores of the margins its window writes landed in. *)
let with_margin_fills ~padding_resets ~margin_writes for_loops =
  let restores = margin_restores margin_writes in
  if List.is_empty padding_resets && List.is_empty restores then for_loops
  else Low_level.unflat_lines (padding_resets @ [ for_loops ] @ restores)

let default_padding_before array llc = Low_level.unflat_lines @@ margin_fill array @ [ llc ]

(* [fill array dims value] stores [value idcs] at every cell of [array], after its margin fill. *)
let fill ~placements array dims value =
  default_padding_before array
  @@ Low_level.loop_over_dims dims ~body:(fun idcs -> set ~placements array idcs (value idcs))

(* The two accumulation walkers' statement, [loop_accum]'s and [loop_accum_rev]'s alike. A read
   clamped out of range ([rhs_conds]) contributes the accumulation identity: exactly the semantics
   of a padded window spec, so clamping is semantically exact (gh-504). The target [tn] is stored to
   when [store_only], else read ([current]) and accumulated into; an out-of-range write target
   ([lhs_conds], the transposed clamp of a backward scatter) skips the whole statement. *)
let accumulate ~placements ~accum ~fresh_sizes ~lhs_conds ~rhs_conds ~margin_writes ~store_only tn
    idcs ~current value : Low_level.t =
  let value =
    match !rhs_conds with
    | [] -> value
    | conds ->
        let cond, _ = and_all conds in
        Low_level.apply_op (Ops.Ternop Ops.Where)
          [| cond; value; Low_level.neutral_scalar (Lazy.force tn.Tn.storage_prec) accum |]
  in
  let clamp = (accum, fresh_sizes, lhs_conds) in
  let stmt =
    if store_only then set ~placements ~clamp ~margin_writes tn idcs value
    else
      set ~placements ~clamp ~margin_writes tn idcs
      @@ Low_level.apply_op (Ops.Binop accum) [| current (); value |]
  in
  match !lhs_conds with [] -> stmt | conds -> Low_level.If { cond = and_all conds; body = stmt }

(* gh-ocannl-764: the product-loop machinery, written once. [Empty_block] is raised while
   substituting an index that needs a product iterator the current block did not descend into -- the
   index belongs to a different concat segment, so this block contributes no statement for it. That
   is what a partial block is, and it cannot define an access that needs two segments at once:
   [loop_accum] refuses an operand no block reached (gh-ocannl-2017). A [Concat] index that does not
   list the block's segment is the same case (gh-ocannl-2087): [a^b^c => a^c] writes nothing from
   the [b] block, [a^c => a^b^c] has no operand there. *)
exception Empty_block

(* The per-block substitution from product iterators to this block's fresh loop symbols, plus the
   loop widths of those fresh symbols (the gh-504 clamp bounds). Fresh loop symbols are needed
   because product iterators may be shared across different operations/tensors, but each lowered
   operation needs private loop symbols to avoid conflicts in low_level.ml's symbol-to-tensor
   tracking. [block_iters] are the product iterators of the segments descended into, [rev_iters]
   their loop symbols in reverse (innermost-first) order.

   [on_concat] is the one policy the three walkers below legitimately disagree on: the two
   accumulation walkers RESOLVE a [Concat] index to its active segment plus that segment's offset
   (this is what eliminates [Concat] during lowering), while [Set_vec_unop] REJECTS one. Each index
   resolves by its own symbols, so two sides of an assignment may list the segments of one product
   component in different orders ([a^b^c => c^b^a]) or list different subsets of them ([a^b^c =>
   c^a]): a segment an index does not list is a block that index takes no part in. *)
let block_subst ~(iter_sizes : int Map.M(Indexing.Symbol).t) ~all_prod_iters ~on_concat
    ~(block_iters : Indexing.symbol array) ~(rev_iters : Indexing.symbol list) =
  let subst_map =
    let loop_iters = Array.of_list_rev rev_iters in
    Array.map2_exn block_iters loop_iters ~f:(fun block_iter loop_iter -> (block_iter, loop_iter))
    |> Array.to_list
    |> Map.of_alist_exn (module Indexing.Symbol)
  in
  (* The flat offset at which [active]'s segment starts within its concatenated axis. *)
  let concat_offset_for syms active =
    let _, offset =
      List.fold syms ~init:(0, None) ~f:(fun (cumul, found) s ->
          let size =
            match Map.find iter_sizes s with
            | Some v -> v
            | None ->
                raise
                @@ Utils.User_error
                     ("concat_offset_for: iterator symbol " ^ Indexing.symbol_ident s
                    ^ " absent from projection iter_sizes; a projection component was dropped")
          in
          if Indexing.equal_symbol s active then (cumul + size, Some cumul)
          else (cumul + size, found))
    in
    Option.value ~default:0 offset
  in
  let inactive s =
    Set.mem all_prod_iters s && not (Array.mem ~equal:Indexing.equal_symbol block_iters s)
  in
  let subst_index = function
    | (Indexing.Fixed_idx _ | Indexing.Sub_axis) as idx -> idx
    | Indexing.Iterator s when inactive s -> raise Empty_block
    | Indexing.Affine { symbols; _ } when List.exists symbols ~f:(fun (_, s) -> inactive s) ->
        raise Empty_block
    | (Indexing.Iterator _ | Indexing.Affine _) as idx ->
        Indexing.rename_symbols idx ~f:(fun s -> Option.value ~default:s (Map.find subst_map s))
    | Indexing.Concat syms -> (
        match on_concat with
        | `Reject who -> raise @@ Utils.User_error ("Concat indexing not supported in " ^ who)
        | `Resolve (role, (components : Indexing.component array)) -> (
            let owner s =
              Array.find_mapi components ~f:(fun i comp ->
                  Option.some_if (List.exists comp ~f:(fun (_, s') -> Indexing.equal_symbol s s')) i)
            in
            (* A segment has one loop symbol, so a concatenation listing it twice would read or
               write one of its copies only, at the last copy's offset. Shape refuses the spec; this
               refuses any other route to such an index. *)
            if List.contains_dup syms ~compare:Indexing.compare_symbol then
              raise
              @@ Utils.User_error
                   ("Concat index lists a segment twice during " ^ role
                  ^ " lowering: a segment has one loop symbol, so only one copy would be used");
            (* Find the active segment (the one this block descended into) and resolve to its loop
               symbol, shifted by the segment's offset within the concatenated axis. *)
            let active =
              List.find_map syms ~f:(fun s ->
                  if Array.mem ~equal:Indexing.equal_symbol block_iters s then
                    Option.map (Map.find subst_map s) ~f:(fun s' -> (s', concat_offset_for syms s))
                  else None)
            in
            match active with
            | Some (s', 0) -> Indexing.Iterator s'
            | Some (s', offset) -> Indexing.affine ~symbols:[ (1, s') ] ~offset
            | None -> (
                (* The index's segments are those of one product component, and the block descended
                   into another of its segments, which the index does not list: the index takes no
                   part in this block (gh-ocannl-2087). Any other unresolved [Concat] -- symbols of
                   several components, or of none -- is a projection inference got wrong, and
                   turning it into a skipped write would hide that. *)
                match List.map syms ~f:owner with
                | Some i :: rest when List.for_all rest ~f:(Option.equal Int.equal (Some i)) ->
                    raise Empty_block
                | _ ->
                    raise
                    @@ Utils.User_error
                         ("Concat index could not be resolved to an active component during " ^ role
                        ^ " lowering: its segments are not the segments of one product component")))
        )
  in
  let fresh_sizes =
    Map.fold subst_map
      ~init:(Map.empty (module Indexing.Symbol))
      ~f:(fun ~key ~data acc ->
        match Map.find iter_sizes key with Some d -> Map.set acc ~key:data ~data:d | None -> acc)
  in
  (subst_index, fresh_sizes)

let segment_width (projections : Indexing.projections) sym =
  Array.find_map projections.components
    ~f:(List.find_map ~f:(fun (d, s) -> Option.some_if (Indexing.equal_symbol s sym) d))

(* Which operand each segment of a single LHS [Concat] selects, when there is one per operand: the
   operand at the segment's position (Shape refuses operands out of order). An operand that names no
   segment is a width-1 one, whose axis indexes at [Fixed_idx 0]. Any other operand -- naming
   another segment, or none where its position's segment is wider -- makes the positions
   meaningless, and every operand takes part, so that blocks are told apart by what they can
   substitute and two viable operands are refused as ambiguous. *)
let block_selector ~arity (projections : Indexing.projections) =
  match
    Array.filter_map projections.project_lhs ~f:(function
      | Indexing.Concat syms -> Some syms
      | _ -> None)
  with
  | [| syms |] when List.length syms = arity ->
      let syms = Array.of_list syms in
      let selects i idcs =
        let names s = Array.exists idcs ~f:(Indexing.axis_index_mentions_symbol s) in
        (names syms.(i) || Option.equal Int.equal (segment_width projections syms.(i)) (Some 1))
        && not (Array.existsi syms ~f:(fun j s -> j <> i && names s))
      in
      Option.some_if (Array.for_alli projections.project_rhs ~f:selects) syms
  | _ -> None

(* The block a refusal names, for a user who knows the spec rather than the product space: the
   segment it descended into of each concatenated component, counted within the first slot whose
   index lists that component's segments -- the result's, else an operand's -- so that the count
   points at a label of that slot in the spec. *)
let describe_block ~(projections : Indexing.projections) block_iters =
  let slots =
    ("the result", projections.project_lhs)
    :: Array.to_list
         (Array.mapi projections.project_rhs ~f:(fun i idcs ->
              ("operand " ^ Int.to_string (i + 1), idcs)))
  in
  let segment active =
    List.find_map slots ~f:(fun (slot, idcs) ->
        Array.find_map idcs ~f:(function
          | Indexing.Concat syms ->
              Option.map
                (List.findi syms ~f:(fun _ s -> Indexing.equal_symbol s active))
                ~f:(fun (k, _) ->
                  [%string
                    "segment %{k + 1#Int} of %{List.length syms#Int} of %{slot}'s concatenated axis"])
          | _ -> None))
  in
  Array.to_list projections.components
  |> List.filter_map ~f:(fun comp ->
      if List.length comp < 2 then None
      else
        List.find_mapi comp ~f:(fun k (_, s) ->
            if Array.mem ~equal:Indexing.equal_symbol block_iters s then
              Some
                (Option.value (segment s)
                   ~default:
                     [%string
                       "segment %{k + 1#Int} of %{List.length comp#Int} of a concatenated product \
                        component"])
            else None))
  |> String.concat ~sep:" and "

(* The product-space loop nest of one assignment: one loop per SEGMENT of each component (a fresh
   symbol each, gh-ocannl-765), extent-guarded, calling [f] at the innermost level of every block --
   i.e. once per choice of concat segments. [f] receives the block's substitution, the fresh
   symbols' loop widths, and [is_allowed i], which says whether block buffer [i] is the one this
   block selects: a single LHS [Concat] whose segment count matches [arity] selects among the
   buffers, otherwise every buffer participates, and [describe_block] names the block in a refusal.
   [f] raising [Empty_block] -- directly, or from [subst_index] -- means this block contributes
   nothing. *)
let%track4_sexp with_product_loops ~static_indices ~(projections : Indexing.projections) ~lhs ~arity
    ~role ~f : Low_level.t =
  let all_prod_iters = Set.of_list (module Indexing.Symbol) (Indexing.all_iterators projections) in
  (* gh-ocannl-878: [extent_guard] above is per-iterator, so a bound extent whose axis has NO
     product iterator gets no guard at all -- the axis is indexed at [Fixed_idx 0] whatever the
     runtime extent is. A maximum-one symbolic axis is exactly that shape (gh-ocannl-817 retains its
     metadata under [None]), and it is reachable from ordinary [%op] code: reducing over a
     maximum-one axis bound to zero yields the operand instead of the accumulation's neutral
     element, a wrong value in an in-extent output cell.

     An enclosing [0 < extent] guard around the nest is NOT a local repair: with no product iterator
     the assignment is surjective and injective, so [can_skip_accumulation] drops the
     neutral-element initialization, and skipping the write would leave the target holding whatever
     preceded it rather than the empty reduction's zero. Making that sound means coupling the guard
     to the accumulation-elision decision, for a declaration whose symbol can only ever take the
     values 0 and 1. Refuse it loudly instead, as [Set_vec_unop] below does for its own unguardable
     extents. An extent absent from [static_indices] keeps the standing maximum-shape semantics. *)
  let unguardable =
    List.filter_map projections.extent_syms ~f:(fun (iter, extent) ->
        if
          List.mem static_indices extent ~equal:Indexing.equal_static_symbol
          && not (Option.exists iter ~f:(Set.mem all_prod_iters))
        then Some (Indexing.symbol_ident extent.Indexing.static_symbol)
        else None)
  in
  if not (List.is_empty unguardable) then
    raise
    @@ Utils.User_error
         (Stdlib.Format.asprintf
            "Accum_op (%s lowering) of %a: bound symbolic extent(s) %s have no iterator, so the \
             runtime extent cannot be guarded and the axis is read and written at element zero \
             whatever the extent is bound to. This is the maximum-one symbolic axis: use a \
             concrete dimension of 1, or leave the extent unbound to generate the declared maximum \
             shape"
            role Tn.Debug_name.pp (Tn.debug_name lhs)
            (String.concat ~sep:", " unguardable));
  let iter_sizes = Indexing.iterator_sizes projections in
  let selector = block_selector ~arity projections in
  let basecase block_iters rev_iters =
    let block_iters = Array.of_list_rev block_iters in
    let subst_index, fresh_sizes =
      block_subst ~iter_sizes ~all_prod_iters
        ~on_concat:(`Resolve (role, projections.components))
        ~block_iters ~rev_iters
    in
    let is_allowed i =
      match selector with
      | None -> true
      | Some syms -> Array.mem ~equal:Indexing.equal_symbol block_iters syms.(i)
    in
    try
      f ~subst_index ~fresh_sizes ~is_allowed ~describe_block:(fun () ->
          describe_block ~projections block_iters)
    with Empty_block -> Low_level.Noop
  in
  let rec for_loop block_iters rev_iters = function
    | [] -> basecase block_iters rev_iters
    | comp :: product ->
        Low_level.unflat_lines
        @@ List.map comp ~f:(fun (d, iter) ->
            (* One fresh symbol per SEGMENT, not per component: a concatenation component's segments
               become sibling loops with DIFFERENT bounds, and a shared binder makes every flat
               symbol-keyed scanner misread them -- [def_loop_ranges] keeps only the last segment's
               width, [affine_accesses] collects two ranges for one symbol, and the canonical render
               reports the second binder as shadowed, declining the routine for both digest caches
               (gh-ocannl-765). *)
            let index = Indexing.get_symbol () in
            Low_level.For_loop
              {
                index;
                from_ = 0;
                to_ = d - 1;
                body =
                  extent_guard ~static_indices ~projections ~index ~iter
                    (for_loop (iter :: block_iters) (index :: rev_iters) product);
                axis = Serial;
              })
  in
  for_loop [] [] (Array.to_list projections.components)
