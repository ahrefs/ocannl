open Base
open C_syntax_intf
module Tn = Tnode

(* Shared traversal for the pool-parallel Grid analyses below: fires [access] for every tensor-node
   access event in program order (a [Set]'s right-hand side fires before its write). [Tile_mma] is
   traversed through its scalar [fallback]: every rendering of the statement (intrinsics, register
   tiling, lane-0 fallback) touches exactly the fallback's tensors over the fallback's index ranges,
   so the fallback IS the statement's access footprint. [on_stmt] observes the statement-level
   events the locals analysis keys on (opaque statements, scope declarations). [kind] tells the
   affine queries how to interpret the index vector: [`Whole] for accesses whose cells are not
   statically known ([Zero_out]'s every-cell write, data-dependent [Set_dynamic]/[Get_dynamic]
   slots, fired with empty indices), [`Vec length] for vectorized writes whose index vector is the
   base of a [length]-cell run ({!Affine.vec_view}). *)
let iter_local_accesses ~access ~on_stmt (root : Low_level.t) : unit =
  let rec go () (llc : Low_level.t) =
    match llc with
    | Low_level.Staged_compilation _ | Workgroup_barrier -> on_stmt `Opaque
    | Scan_loop { carried; body; _ } ->
        (* The carried pair is declared by the construct itself, so under a pool-rendered [Grid]
           body it is per-chunk storage like a [Declare_local] there. *)
        List.iter carried ~f:(fun c ->
            on_stmt (`Declare_local c.Low_level.prev);
            on_stmt (`Declare_local c.Low_level.next);
            go_sc () c.Low_level.init);
        go () body
    | Zero_out tn -> access ~write:true ~kind:`Whole tn Indexing.Index_vec.empty
    | Set { tn; idcs; _ } ->
        descend llc;
        access ~write:true ~kind:`Exact tn idcs
    | Set_dynamic { tn; _ } ->
        descend llc;
        access ~write:true ~kind:`Whole tn Indexing.Index_vec.empty
    | Set_from_vec { tn; idcs; length; _ } ->
        descend llc;
        access ~write:true ~kind:(`Vec length) tn idcs
    | Set_local (id, _) ->
        on_stmt (`Set_local id);
        descend llc
    | Declare_local { id; _ } -> on_stmt (`Declare_local id)
    (* Exhaustive on statement effects so a new constructor forces a Grid-safety decision while
       shared child descent stays in [fold_stmt_children]. *)
    | Noop | Comment _ | Seq _ | For_loop _ | If _ | Tile_mma _ -> descend llc
  and go_sc () (llsc : Low_level.scalar_t) =
    (match llsc with
    | Local_scope { id; _ } -> on_stmt (`Declare_local id)
    | Get (tn, idcs) -> access ~write:false ~kind:`Exact tn idcs
    | Get_dynamic { tn; _ } -> access ~write:false ~kind:`Whole tn Indexing.Index_vec.empty
    (* Exhaustive on scalar buffer reads so a new read form cannot slip past
       [parallel_grid_safe]. *)
    | Get_local _ | Get_merge_buffer _ | Round_read _ | Constant _ | Constant_bits _ | Embed_index _
    | Unop _ | Binop _ | Ternop _ ->
        ());
    Low_level.fold_scalar_children ~stmt:go ~scalar:go_sc ~init:() llsc
  and descend llc = Low_level.fold_stmt_children ~stmt:go ~scalar:go_sc ~init:() llc in
  go () root

(* Per-local access info under a candidate pool-parallel Grid loop's body. *)
type grid_local_info = {
  gl_tn : Tn.t;
  mutable gl_written : bool;
  mutable gl_accs : (bool * [ `Exact | `Whole | `Vec of int ] * Indexing.Index_vec.t) list;
  mutable gl_count : int;
}

(* The privatization rule's write-dominance check: whether [tn]'s FIRST access (program order) under
   [body] is a standalone covering write — a [Zero_out], or an unguarded [Set] nest that rewrites
   the whole array and COMPLETES before any other access to [tn] executes. The completion
   requirement is structural (Codex P2 on PR #159): the covering [Set]'s per-axis coverage may only
   use loops that enclose NO other access to [tn] — descending from the body root, a loop stays
   usable while every access to [tn] in scope sits inside one child statement, and once siblings
   share the level (e.g. the pack nest followed by its consumer), the loops collected so far are
   discarded and coverage must come from the write's own nest. A write like [for x { tmp[x] = ..;
   use tmp[y] }] therefore declines: its only coverage loop [x] also interleaves the reads, which
   under per-chunk storage would observe missing prior iterations at chunk boundaries. Coverage per
   axis: a fresh usable-loop symbol of matching extent, or a mixed-radix affine combination of such
   symbols, each symbol used once across the index vector — the nest then enumerates every cell.
   Extra enclosing usable loops merely repeat the covering nest (required non-degenerate, or the
   write never executes).

   One guarded form is admitted (gh-ocannl-2568): [Schedule.lane0_loop]'s exact whole-workgroup
   initializer [for lane = 0..w-1 (Workgroup) { if (lane == 0) inner }] (with [w >= 1] and no
   sibling statement beside the [If]). This rule is consulted only by cc's pool Grid gate
   ([parallel_grid_safe]), where a [Workgroup] loop runs serially inside each chunk: [lane = 0]
   executes [inner] once before any following statement, and the other lanes do nothing. [inner] is
   judged with [lane] fixed at [0] for destination-index coverage and WITHOUT adding [lane] to the
   usable loops, so a write indexed by [lane] cannot claim the loop's extent. Every other [If] stays
   non-covering. *)
let first_access_standalone_covering (tn : Tn.t) (body : Low_level.t) : bool =
  let count_accesses (llc : Low_level.t) =
    let c = ref 0 in
    iter_local_accesses llc
      ~access:(fun ~write:_ ~kind:_ tn2 _ -> if tn2.Tn.uid = tn.Tn.uid then Int.incr c)
      ~on_stmt:(fun _ -> ());
    !c
  in
  let touches llc = count_accesses llc > 0 in
  let dims = Lazy.force tn.Tn.dims in
  (* Coverage by affine query ({!Affine.covers_box}): the nest enumerates every cell exactly once.
     Only the usable [loops] participate as the box environment — coverage through a loop that
     interleaves other accesses to [tn] must not count (see the completion requirement above).
     [fixed_zero] holds lane symbols fixed at [0] by a recognised [Schedule.lane0_loop] guard; they
     are substituted to [Fixed_idx 0] rather than added to [loops]. *)
  let covering ~loops ~fixed_zero (idcs : Indexing.Index_vec.t) =
    let idcs =
      match fixed_zero with
      | [] -> idcs
      | syms ->
          Indexing.Index_vec.map idcs ~f:(fun idx ->
              List.fold syms ~init:idx ~f:(fun acc s ->
                  Indexing.subst_symbol s ~by:(Indexing.Fixed_idx 0) acc))
    in
    let range s =
      List.find_map loops ~f:(fun (s', from_, to_) ->
          if Indexing.equal_symbol s s' then Some (from_, to_) else None)
    in
    Affine.covers_box ~range (Affine.view ~dims idcs)
  in
  let rec stmt (llc : Low_level.t) ~loops ~fixed_zero =
    match llc with
    | Low_level.Seq _ -> level (Low_level.flat_lines [ llc ]) ~loops ~fixed_zero
    | For_loop { index = lane; from_ = 0; to_; axis = Workgroup; body; _ } when to_ >= 0 -> (
        match Low_level.nonempty_stmts body with
        | [ If { cond = cond, _; body = inner } ] when Low_level.is_lane0_guard lane cond ->
            level (Low_level.flat_lines [ inner ]) ~loops ~fixed_zero:(lane :: fixed_zero)
        | _ -> level (Low_level.flat_lines [ body ]) ~loops:((lane, 0, to_) :: loops) ~fixed_zero)
    | For_loop { index; from_; to_; body; _ } ->
        to_ >= from_
        && level (Low_level.flat_lines [ body ]) ~loops:((index, from_, to_) :: loops) ~fixed_zero
    | Zero_out tn2 -> tn2.Tn.uid = tn.Tn.uid
    | Set { tn = tn2; idcs; _ } ->
        (* [count_accesses = 1]: the write itself, so the right-hand side does not read [tn] (a
           read-modify-write is not a covering first access). *)
        tn2.Tn.uid = tn.Tn.uid && count_accesses llc = 1 && covering ~loops ~fixed_zero idcs
    (* Every [If] other than [Schedule.lane0_loop] above is guarded (partial coverage);
       dynamic/vector writes, [Tile_mma] operand traffic and a scan's serial trajectory are
       conservatively never covering. *)
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | If _ | Set_dynamic _
    | Set_from_vec _ | Set_local _ | Declare_local _ | Tile_mma _ | Scan_loop _ ->
        false
  and level stmts ~loops ~fixed_zero =
    match List.filter stmts ~f:touches with
    | [] -> false
    | [ only ] -> stmt only ~loops ~fixed_zero
    | first :: _ :: _ ->
        (* Later siblings access [tn] too: they run after [first] completes, but the loops collected
           so far re-run them interleaved with [first] — coverage must come from [first]'s own
           nest. *)
        stmt first ~loops:[] ~fixed_zero
  in
  level (Low_level.flat_lines [ body ]) ~loops:[] ~fixed_zero:[]

(* Whether the body of an outermost [Grid] loop over [sym] tolerates its iterations being
   partitioned into chunks that execute on parallel CPU threads. Materialized accesses are the
   annotating pass's obligation: the default CPU preset proves the loop's own iterations independent
   ({!Schedule.default_cpu}'s per-nest hazard analysis over exactly this symbol), and the renderer's
   store-separation check ([refuse_unseparated_thread_write]) refuses a store this loop does not
   separate. Across statements nothing needs proving: nests execute as separate parallel loops with
   a join in between, and code outside [Grid] loops runs once on the calling thread — the fork-join
   model [validate_parallel ~fork_join] encodes (gh-ocannl-1458). The hazards are the stack arrays
   of [Local]-placement nodes: on GPU each thread gets a private copy, so a GPU-valid kernel may
   legally write them grid-invariantly (identical values per iteration) -- under one shared
   function-scope array that is a data race. A local written under the loop must satisfy one of:

   - Shared rule: every access to it (read or write) mentions [sym], and all accesses agree on every
   index component that mentions [sym] -- the same agreement rule as the default annotator's hazard
   analysis (mere mention is not enough, e.g. a stencil write [tmp[i]] + read [tmp[i-1]] both
   mention [sym] but reach across iterations). Distinct iterations then touch disjoint cells of one
   function-scope array. - Privatization rule: ALL of the node's accesses in the kernel sit inside
   the outermost [Grid] loops binding [sym] (gh-ocannl-2324: [Schedule.Partition] and
   [full_block_split] copy a [Grid] loop body without renaming its symbol), and in each such loop
   body accessing the node, its first access per iteration is a standalone covering write -- a
   whole-array rewrite that completes before any other access to it executes (the write-dominance
   check of [first_access_standalone_covering]) -- so no value flows between iterations or across
   sibling loops and each chunk can own a block-scope copy. This is what in-kernel packing [Stage]
   tiles and statement-site masked fragments satisfy (gh-ocannl-469, gh-ocannl-2324). Locals in
   [force_privatize] were privatized by a sibling loop binding [sym] and therefore have no
   function-scope declaration: they must pass the privatization rule here too instead of taking the
   shared rule. The combined per-chunk footprint of every privatized local in this loop is capped by
   [private_bytes_cap], checked once the whole footprint is known, so a decline states it
   (gh-ocannl-1668).

   Under [`Dispatch] (the blocks extension), a block cannot refer to a declaration with an array
   type at all -- even read-only -- but it captures pointers by value, so every non-privatized local
   accessed under the loop is recorded for a pointer-alias declaration ([current_local_ptr_alias]).
   [Set_local] scope locals must have their declaration within the loop body (block scope =
   per-chunk storage). Opaque statements and barriers disqualify.

   Returns [Ok (privatized, ptr_aliased, shared, private_bytes)] when the loop can render in
   parallel, and otherwise the first rule that failed. *)
let parallel_grid_safe ~is_local ~syntax ~private_bytes_cap ~sym ~grid_range
    ~(global_counts : int Hashtbl.M(Int).t) ~(group_counts : int Hashtbl.M(Int).t)
    ~(force_privatize : Set.M(Tn).t) (body : Low_level.t) :
    (Tn.t list * Tn.t list * Set.M(Tn).t * int, grid_serial_reason) Result.t =
  let mentions_comp = Indexing.axis_index_mentions_symbol sym in
  let loop_ident = Indexing.symbol_ident sym in
  let locals : grid_local_info Hashtbl.M(Int).t = Hashtbl.create (module Int) in
  (* The locals in the order the body first accesses them, latest first. They are judged in that
     order, and the privatized ones returned in it: the chunk's declarations, which of two
     equal-sized tiles keeps the stack ({!heap_locals}) and the first refusal are then the
     program's, where the table's order follows the nodes' uids, hence how many nodes the session
     minted before (gh-ocannl-1877). *)
  let locals_rev = ref [] in
  (* Keyed by the full scope id -- node and integer, the identity the rendered C name carries. *)
  let declared_scopes = Hash_set.create (module Low_level.Scope_id) in
  let ok = ref true in
  let opaque = ref false in
  let access ~write ~kind tn idcs =
    if is_local tn then (
      let info =
        Hashtbl.find_or_add locals tn.Tn.uid ~default:(fun () ->
            let info = { gl_tn = tn; gl_written = false; gl_accs = []; gl_count = 0 } in
            locals_rev := info :: !locals_rev;
            info)
      in
      info.gl_count <- info.gl_count + 1;
      info.gl_written <- info.gl_written || write;
      info.gl_accs <- (write, kind, idcs) :: info.gl_accs)
  in
  iter_local_accesses body ~access ~on_stmt:(function
    | `Opaque ->
        ok := false;
        opaque := true
    | `Declare_local id -> Hash_set.add declared_scopes id
    | `Set_local id -> if not (Hash_set.mem declared_scopes id) then ok := false);
  if not !ok then Error (if !opaque then Grid_opaque_body else Grid_scope_local_escapes)
  else
    let privatized = ref [] and ptr_aliased = ref [] and shared = ref (Set.empty (module Tn)) in
    let failed = ref None in
    let private_bytes = ref (Some 0) in
    (* The box environment for the affine conflict query: the Grid loop itself plus every loop bound
       under its body. Loops enclosing the Grid loop are shared across chunks (chunks of one
       dispatch execute under the same outer-iteration values, with a join before the next), which
       is exactly the query's treatment of unlisted symbols. *)
    let env = Affine.Loop_ranges.bind (Low_level.loop_ranges body) sym grid_range in
    let range = Affine.Loop_ranges.find env in
    let dup = Affine.Loop_ranges.mem env in
    (* Stops at the first local no rule admits, which records why in [failed]. *)
    let (_all_admitted : bool) =
      List.for_all (List.rev !locals_rev) ~f:(fun info ->
          (* The legacy procedural shared rule (every access mentions [sym] and all accesses agree
             on every mentioning component), kept for [legality_crosscheck]. *)
          let procedural_shared_ok () =
            (not info.gl_written)
            ||
            let maps = List.map info.gl_accs ~f:(fun (_, _, m) -> m) in
            List.for_all maps ~f:(fun idcs -> Indexing.Index_vec.exists idcs ~f:mentions_comp)
            &&
            let rank = List.fold maps ~init:0 ~f:(fun m a -> max m (Indexing.Index_vec.length a)) in
            let agree = ref true in
            for p = 0 to rank - 1 do
              let comps =
                List.map maps ~f:(fun a ->
                    if p < Indexing.Index_vec.length a then Indexing.Index_vec.get a p
                    else Indexing.Fixed_idx 0)
              in
              if List.exists comps ~f:mentions_comp then
                match comps with
                | [] -> ()
                | c0 :: rest ->
                    if not (List.for_all rest ~f:(Indexing.equal_axis_index c0)) then agree := false
            done;
            !agree
          in
          (* Shared rule by affine query: chunks share one function-scope array, so every access
             pair involving a write must have its conflicts confined to a single chunk of [sym]
             ([Same_thread]) or be disjoint outright — which also admits patterns the agreement rule
             could only decline (constant-offset or strided-disjoint cells). *)
          let shared_ok =
            (not (Set.mem force_privatize info.gl_tn))
            && ((not info.gl_written)
               ||
               (* The coordinate view (gh-ocannl-1162): a vector store's run is stated to the view,
                  never written into the map as a placeholder. *)
               let dims = Lazy.force info.gl_tn.Tn.dims in
               let interp (kind, idcs) =
                 match kind with
                 | `Whole -> None
                 | `Exact -> Some (Affine.view ~dims idcs)
                 | `Vec length ->
                     if Indexing.Index_vec.is_empty idcs then None
                     else Some (Affine.view ~range ~vec:(Affine.Run length) ~dims idcs)
               in
               let witness = ref "" in
               let q =
                 List.for_all info.gl_accs ~f:(fun (wx, kx, mx) ->
                     List.for_all info.gl_accs ~f:(fun (wy, ky, my) ->
                         (not (wx || wy))
                         ||
                         match (interp (kx, mx), interp (ky, my)) with
                         | Some l, Some r -> (
                             match
                               Affine.pair_conflict ~left_range:range ~right_range:range
                                 ~dup_left:dup ~dup_right:dup
                                 ~pairs:[ (sym, sym) ]
                                 ~left:l ~right:r
                             with
                             | Affine.Disjoint | Affine.Same_thread -> true
                             | Affine.Cross_thread wit ->
                                 witness := wit;
                                 false)
                         | _ ->
                             witness := "statically unknown cells (whole-node or dynamic access)";
                             false))
               in
               Affine.crosscheck ~site:"cc pool-parallel shared rule"
                 ~context:(fun () ->
                   Stdlib.Format.asprintf "%a under Grid loop %s" Tn.Debug_name.pp
                     (Tn.debug_name info.gl_tn) loop_ident)
                 ~procedural_safe:procedural_shared_ok
                 ~explained:(fun () ->
                   List.for_all info.gl_accs ~f:(fun (wx, kx, left) ->
                       List.for_all info.gl_accs ~f:(fun (wy, ky, right) ->
                           (not (wx || wy))
                           ||
                           match (kx, ky) with
                           | `Exact, `Exact ->
                               Affine.pinned_by_position ~left_range:range ~right_range:range
                                 ~pairs:[ (sym, sym) ]
                                 ~left ~right
                           | _ -> false)))
                 ~query_safe:q ~witness:!witness;
               q)
          in
          if shared_ok then (
            shared := Set.add !shared info.gl_tn;
            (match syntax with
            | `Dispatch -> ptr_aliased := info.gl_tn :: !ptr_aliased
            | `Openmp | `None -> ());
            true)
          else
            let all_inside =
              match
                ( Hashtbl.find global_counts info.gl_tn.Tn.uid,
                  Hashtbl.find group_counts info.gl_tn.Tn.uid )
              with
              | Some total, Some in_group -> total = in_group
              | _ -> false
            in
            if not all_inside then (
              failed :=
                Some
                  (Grid_local_accessed_outside
                     (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name info.gl_tn)));
              false)
            else if not (first_access_standalone_covering info.gl_tn body) then (
              failed :=
                Some
                  (Grid_local_not_covering
                     (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name info.gl_tn)));
              false)
            else (
              private_bytes :=
                Option.bind !private_bytes ~f:(fun total ->
                    Option.bind
                      (Tn.checked_size_in_bytes_peek info.gl_tn)
                      ~f:(Indexing.Checked.Int.add ~lo:0 total));
              privatized := info.gl_tn :: !privatized;
              true))
    in
    let cap = Lazy.force private_bytes_cap in
    match (!failed, !private_bytes) with
    | Some why, _ -> Error why
    | None, Some bytes when bytes <= cap -> Ok (List.rev !privatized, !ptr_aliased, !shared, bytes)
    | None, bytes ->
        (* Saturate only the diagnostic. An exact maximum fits a maximum cap, so the renderer can
           identify overflow when both numbers in a refusal are maximal. *)
        Error
          (Grid_private_over_cap { private_bytes = Option.value bytes ~default:Int.max_value; cap })

type first_index = First_index of int [@@unboxed]
type last_index = Last_index of int [@@unboxed]

(* An outermost [Grid] loop: a statement of the kernel, not a symbol, since several may bind one. No
   two fields have the same type, so exchanging any two is a type error: a crossed pair of bounds,
   or the loop's work estimated from its body alone, would misjudge the loop silently. *)
type occurrence = {
  index : Indexing.symbol;
  from_ : first_index;
  to_ : last_index;
  body : Low_level.t;
  updates : int Lazy.t;  (** One launch's estimated work, saturating at the launch floor. *)
  repeated : bool;  (** Whether an enclosing loop launches it more than once. *)
  mutable site : grid_site option;  (** The decision, for a loop of two or more iterations. *)
}

let multi_trip { from_ = First_index from_; to_ = Last_index to_; _ } = to_ > from_

(* The outermost [Grid] loops safe to render in parallel, with each symbol's privatized locals and
   (under [`Dispatch]) the pointer-aliased function-scope locals. Nested [Grid] loops render
   serially inside a chunk (still correct: write coverage holds per grid index). Every outermost
   [Grid] loop of two or more iterations is handed to [record], with the rule that kept it serial if
   one did (gh-ocannl-1668).

   All outermost [Grid] loops binding one index symbol are judged as one unit (gh-ocannl-2324):
   [Schedule.Partition] and [full_block_split] duplicate a [Grid] loop body without renaming its
   symbol, and a privatized local is omitted from function-scope declarations, so either every
   occurrence binding the symbol renders on the pool (each declaring its own chunk-private copy) or
   none does. Soundness and per-chunk footprint checks hold per occurrence; the launch floor holds
   for the group when at least one multi-trip occurrence reaches [cc_grid_min_updates], so a smaller
   sibling (e.g. a non-epilogue [k_full] segment or an asymmetric [full_block_split] copy) cannot
   serialize a sibling that clears the floor. *)
let collect ~is_local ~syntax ~min_updates ~private_bytes_cap ~record (llc : Low_level.t) :
    Set.M(Indexing.Symbol).t * Tn.t list Map.M(Indexing.Symbol).t * Set.M(Tn).t =
  (* Whole-kernel access counts per local, so [parallel_grid_safe] can tell when a local's accesses
     all sit inside the outermost [Grid] loops binding one symbol (the privatization rule). Same
     traversal, so the counts are comparable by construction. *)
  let global_counts : int Hashtbl.M(Int).t = Hashtbl.create (module Int) in
  iter_local_accesses llc
    ~access:(fun ~write:_ ~kind:_ tn _ -> if is_local tn then Hashtbl.incr global_counts tn.Tn.uid)
    ~on_stmt:(fun _ -> ());
  let syms = ref (Set.empty (module Indexing.Symbol)) in
  let privs = ref (Map.empty (module Indexing.Symbol)) in
  let aliases = ref (Set.empty (module Tn)) in
  let floor = min_updates in
  let occs_rev = ref [] in
  let rec collect_occs ~repeated (llc : Low_level.t) =
    match llc with
    | Low_level.For_loop { axis = Grid; index; from_; to_; body; _ } ->
        occs_rev :=
          {
            index;
            from_ = First_index from_;
            to_ = Last_index to_;
            body;
            updates = lazy (Cost_model.fork_join_updates ~cap:floor llc);
            repeated;
            site = None;
          }
          :: !occs_rev
    | For_loop { from_; to_; body; _ } -> collect_occs ~repeated:(repeated || to_ > from_) body
    | If { body; _ } -> collect_occs ~repeated body
    | Seq (a, b) ->
        collect_occs ~repeated a;
        collect_occs ~repeated b
    | _ -> ()
  in
  collect_occs ~repeated:false llc;
  let occs = List.rev !occs_rev in
  let group_order_rev = ref [] in
  let groups = Hashtbl.create (module Indexing.Symbol) in
  List.iter occs ~f:(fun ({ index; _ } as occ) ->
      if not (Hashtbl.mem groups index) then group_order_rev := index :: !group_order_rev;
      Hashtbl.add_multi groups ~key:index ~data:occ);
  List.iter (List.rev !group_order_rev) ~f:(fun sym ->
      let group_occs = List.rev (Hashtbl.find_exn groups sym) in
      if List.exists group_occs ~f:multi_trip then (
        let group_counts : int Hashtbl.M(Int).t = Hashtbl.create (module Int) in
        List.iter group_occs ~f:(fun { body; _ } ->
            iter_local_accesses body
              ~access:(fun ~write:_ ~kind:_ tn _ ->
                if is_local tn then Hashtbl.incr group_counts tn.Tn.uid)
              ~on_stmt:(fun _ -> ()));
        let eval_occ ~force_privatize { from_ = First_index from_; to_ = Last_index to_; body; _ } =
          if from_ <> 0 || to_ < from_ then Error (Grid_offset_range { from_; to_ })
          else
            parallel_grid_safe ~is_local ~syntax ~private_bytes_cap ~sym ~grid_range:(from_, to_)
              ~global_counts ~group_counts ~force_privatize body
        in
        let results =
          List.map group_occs ~f:(fun occ ->
              (occ, eval_occ ~force_privatize:(Set.empty (module Tn)) occ))
        in
        (* Cross-occurrence consistency: any local privatized by one occurrence leaves
           function-scope declarations, so every sibling occurrence accessing it must also privatize
           it (standalone covering write, counted in its chunk footprint). *)
        let results =
          if List.for_all results ~f:(fun (_, r) -> Result.is_ok r) then
            let group_priv =
              List.fold results
                ~init:(Set.empty (module Tn))
                ~f:(fun acc (_, r) ->
                  match r with
                  | Ok (priv, _, _, _) -> List.fold priv ~init:acc ~f:Set.add
                  | Error _ -> acc)
            in
            if Set.is_empty group_priv then results
            else
              List.map results ~f:(fun (occ, r) ->
                  match r with
                  | Ok (_, _, shared, _) when not (Set.is_empty (Set.inter shared group_priv)) ->
                      (occ, eval_occ ~force_privatize:group_priv occ)
                  | _ -> (occ, r))
          else results
        in
        match
          List.find_map results ~f:(fun (_, r) ->
              match r with Error why -> Some why | Ok _ -> None)
        with
        | None ->
            let max_updates =
              if floor <= 0 then 0
              else
                List.fold group_occs ~init:0 ~f:(fun acc occ ->
                    if multi_trip occ then Int.max acc (Lazy.force occ.updates) else acc)
            in
            if floor > 0 && max_updates < floor then
              List.iter results ~f:(fun (occ, _) ->
                  if multi_trip occ then
                    let updates = Lazy.force occ.updates in
                    occ.site <- Some (Grid_serial (Grid_below_min_updates { updates; floor })))
            else (
              syms := Set.add !syms sym;
              let seen_priv = Hash_set.create (module Int) in
              let merged_priv_rev = ref [] in
              List.iter results ~f:(fun (occ, r) ->
                  match r with
                  | Ok (priv, ptr_aliased, _, private_bytes) ->
                      List.iter priv ~f:(fun tn ->
                          if not (Hash_set.mem seen_priv tn.Tn.uid) then (
                            Hash_set.add seen_priv tn.Tn.uid;
                            merged_priv_rev := tn :: !merged_priv_rev));
                      aliases := List.fold ptr_aliased ~init:!aliases ~f:Set.add;
                      if multi_trip occ then occ.site <- Some (Grid_pool { private_bytes })
                  | Error _ -> assert false);
              let merged_priv = List.rev !merged_priv_rev in
              if not (List.is_empty merged_priv) then
                privs := Map.set !privs ~key:sym ~data:merged_priv)
        | Some first_why ->
            List.iter results ~f:(fun (occ, r) ->
                if multi_trip occ then
                  let why = match r with Error why -> why | Ok _ -> first_why in
                  occ.site <- Some (Grid_serial why))));
  List.iter occs ~f:(fun { index; repeated; site; _ } ->
      Option.iter site ~f:(record ~repeated index));
  (!syms, !privs, !aliases)
