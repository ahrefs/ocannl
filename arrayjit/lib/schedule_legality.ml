open Base
open Schedule_transforms

(** {2 The op-legality oracle}

    Contract in schedule.mli ([op_legality]). gh-494 waypoint 3: schedule ops consult the affine
    engine instead of every transform (and every candidate compile) embedding its own analysis. The
    autotuner prunes [Op_illegal] menu proposals before compiling them. *)

type op_verdict = Op_legal | Op_illegal of string | Op_unknown of string
[@@deriving sexp_of, equal]

(* Worst-of combination: Illegal > Unknown > Legal. *)
let combine_verdicts v1 v2 =
  match (v1, v2) with
  | (Op_illegal _ as v), _ | _, (Op_illegal _ as v) -> v
  | (Op_unknown _ as v), _ | _, (Op_unknown _ as v) -> v
  | Op_legal, Op_legal -> Op_legal

let mentions_axis axis (idx : Indexing.axis_index) =
  match idx with
  | Indexing.Iterator s -> Indexing.equal_symbol s axis
  | Indexing.Affine { symbols; _ } ->
      List.exists (Indexing.coalesce_affine_terms symbols) ~f:(fun (_, s) ->
          Indexing.equal_symbol s axis)
  | Indexing.Concat syms -> List.exists syms ~f:(Indexing.equal_symbol axis)
  | Indexing.Fixed_idx _ | Indexing.Sub_axis -> false

let acc_interpretable (a : _ Affine.access) =
  Option.is_none a.Affine.a_dyn_axis
  && (not a.a_whole) && (not a.a_vec_last)
  && not
       (Indexing.Index_vec.exists a.a_map ~f:(function
         | Indexing.Sub_axis | Indexing.Concat _ -> true
         | _ -> false))

(* Node accesses outside a given subtree: uid -> written-outside flag, and whether staged code runs
   outside it. Hardware annotations interleave sibling statements' threads with no grid-wide
   synchronization, so any node shared across the subtree boundary (with a write on either side)
   carries a cross-nest alignment obligation the single-op oracle does not model — and a
   [Staged_compilation] callback's accesses are not enumerated, so it may share any node. *)
let accesses_outside (llc : Low_level.t) ~(skip : Low_level.t) : (int, bool) Hashtbl.t * bool =
  let open Low_level in
  let outside = Hashtbl.create (module Int) in
  let staged = ref false in
  let note ~write (tn : Tn.t) =
    Hashtbl.update outside tn.Tn.uid ~f:(function None -> write | Some w -> w || write)
  in
  let rec stmt () (llc : Low_level.t) =
    if phys_equal llc skip then ()
    else (
      (match llc with
      | Tile_mma _ -> ()
      | Staged_compilation _ -> staged := true
      | _ -> Option.iter (direct_write llc) ~f:(note ~write:true));
      fold_stmt_children ~stmt ~scalar ~init:() llc)
  and scalar () (llsc : scalar_t) =
    Option.iter (direct_read llsc) ~f:(fun (tn, _, _) -> note ~write:false tn);
    fold_scalar_children ~stmt ~scalar ~init:() llsc
  in
  stmt () llc;
  (outside, !staged)

(* Iteration independence of one loop [loop] over [syms], proven over its access rows [accs] alone
   (each paired with itself: same-nest thread identity). [licensed w x] exempts a conflicting pair
   from the obligation (reduction reassociation under an explicit license). [outside] maps the uid
   of each node accessed outside [loop] to whether it is written there; a node it holds downgrades
   the proof to [Op_unknown] ({!loops_independent}'s [cross_nest]). Proven intra-nest violations
   stay [Op_illegal] regardless. *)
let access_rows_verdict ~(decision : Tn.t -> Tn.decision) ~(syms : Indexing.symbol list)
    ~(outside : (int, bool) Hashtbl.t) ~licensed ~(accs : Tn.t Affine.access list)
    (loop : Low_level.t) : op_verdict =
  let env = Low_level.loop_ranges loop in
  let range = Affine.Loop_ranges.find env in
  let dup = Affine.Loop_ranges.mem env in
  let pairs = List.map syms ~f:(fun s -> (s, s)) in
  let extent s = match range s with Some (lo, hi) -> hi - lo + 1 | None -> 1 in
  List.fold
    (Parallel_chains.accesses_by_node accs ~node:(fun a -> a.Affine.a_tn))
    ~init:Op_legal
    ~f:(fun v accs ->
      let tn = (List.hd_exn accs).Affine.a_tn in
      let uid = tn.Tn.uid in
      let writes = List.filter accs ~f:(fun a -> a.Affine.a_write) in
      let written_outside = Option.value (Hashtbl.find outside uid) ~default:false in
      if List.is_empty writes then
        if written_outside then
          combine_verdicts v
            (Op_unknown
               (Stdlib.Format.asprintf
                  "%a: written outside the parallelized statement (cross-nest alignment not \
                   modeled)"
                  Tn.Debug_name.pp (Tn.debug_name tn)))
        else v
      else
        let is_mat = Tn.equal_decision (decision tn) Tn.On_device in
        (* Proven violation: an unguarded, interpretable write of a materialized node whose map
           provably avoids some parallel symbol of extent > 1 — every iteration of that loop
           rewrites the same cells of genuinely shared memory. *)
        let illegal =
          is_mat
          && List.find writes ~f:(fun w ->
                 acc_interpretable w && (not w.a_guarded)
                 && (not (licensed w w))
                 && List.exists syms ~f:(fun s ->
                     extent s > 1 && not (Indexing.Index_vec.exists w.a_map ~f:(mentions_axis s))))
             |> Option.is_some
        in
        if illegal then
          combine_verdicts v
            (Op_illegal
               (Stdlib.Format.asprintf
                  "%a: a write provably independent of a parallelized loop rewrites the same cells \
                   on every iteration"
                  Tn.Debug_name.pp (Tn.debug_name tn)))
        else if not (List.for_all accs ~f:acc_interpretable) then
          combine_verdicts v
            (Op_unknown
               (Stdlib.Format.asprintf "%a: statically unknown access under the loop"
                  Tn.Debug_name.pp (Tn.debug_name tn)))
        else
          let node_v =
            List.fold writes ~init:Op_legal ~f:(fun nv w ->
                List.fold accs ~init:nv ~f:(fun nv x ->
                    if licensed w x then nv
                    else
                      let dims = Lazy.force tn.Tn.dims in
                      match
                        Affine.pair_conflict ~left_range:range ~right_range:range ~dup_left:dup
                          ~dup_right:dup ~pairs
                          ~left:(Affine.view ~dims w.Affine.a_map)
                          ~right:(Affine.view ~dims x.Affine.a_map)
                      with
                      | Affine.Disjoint | Affine.Same_thread -> nv
                      | Affine.Cross_thread wit ->
                          combine_verdicts nv
                            (Op_unknown
                               (Stdlib.Format.asprintf "%a: %s" Tn.Debug_name.pp (Tn.debug_name tn)
                                  wit))))
          in
          let node_v =
            if equal_op_verdict node_v Op_legal && Hashtbl.mem outside uid then
              Op_unknown
                (Stdlib.Format.asprintf
                   "%a: also accessed outside the parallelized statement (cross-nest alignment not \
                    modeled)"
                   Tn.Debug_name.pp (Tn.debug_name tn))
            else node_v
          in
          combine_verdicts v node_v)

(* {!access_rows_verdict} over the rows of the [For_loop] [loop] ([relations], its
   {!Low_level.affine_relations}), downgraded to [Op_unknown] where the access rows are not the
   whole proof: an effect of the loop carries a value or does memory work they do not enumerate
   (gh-ocannl-2822). Staged code's accesses are not enumerated at all. A local the loop body binds
   is fresh per iteration, so only its reads and writes within one iteration meet; a local bound
   outside the loop and written in it carries its value from one iteration into the next (and out of
   the loop), which is a dependency however the compiler treats scalars. A scope body's accesses are
   rows of their own, a merge-buffer read is an input the loop does not write, and a barrier or a
   [Tile_mma] hides no memory traffic (the latter's fallback accesses are its footprint): the
   renderer-facing refusals of those are {!loop_iterations_independent}'s. A proven violation stays
   [Op_illegal]. *)
let loop_verdict ~(decision : Tn.t -> Tn.decision) ~(syms : Indexing.symbol list)
    ~(outside : (int, bool) Hashtbl.t) ~licensed
    ~relations:((accs, effects) : Tn.t Affine.access list * Tn.t Affine.statement_effect list)
    (loop : Low_level.t) : op_verdict =
  match access_rows_verdict ~decision ~syms ~outside ~licensed ~accs loop with
  | (Op_illegal _ | Op_unknown _) as v -> v
  | Op_legal -> (
      let loop_index =
        match loop with
        | Low_level.For_loop { index; _ } -> index
        | _ -> invalid_arg "Schedule.loop_verdict: not a For_loop"
      in
      (* gh-ocannl-2872 / gh-ocannl-1463: query the loop's own [Local_declare] rows via the shared
         {!Low_level.local_binders_of_effects} helper (covering [Declare_local], [Local_scope] and
         [Scan_loop] carried pairs) rather than re-walking the IR. *)
      let binders = Low_level.local_binders_of_effects effects in
      let unenumerated (e : _ Affine.statement_effect) =
        match e.Affine.e_kind with
        | Affine.Staged -> Some "staged code, whose accesses are not enumerated"
        | Affine.Local_write { local_tn; local_id }
          when not
                 (Low_level.local_bound_in_loop binders ~loop_index
                    { Low_level.tn = local_tn; scope_id = local_id }) ->
            Some
              (Stdlib.Format.asprintf "a write of the scope local %a bound outside it"
                 Tn.Debug_name.pp (Tn.debug_name local_tn))
        | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Scope_body
        | Affine.Merge_read _ | Affine.Barrier | Affine.Mma ->
            None
      in
      match List.find_map effects ~f:unenumerated with
      | Some what -> Op_unknown ("the loop holds " ^ what)
      | None -> Op_legal)

(* {!loop_verdict} over every loop binding [syms]' first symbol. With [cross_nest] (hardware
   annotations, which interleave sibling statements' threads), a node shared across the loop's
   statement boundary with a write on either side downgrades the proof to [Op_unknown]: such pairs
   need the aligned-mapping analysis of the default annotator, which the single-op oracle does not
   model. Staged code outside the loop does too, its accesses being unknown. *)
let loops_independent (opt : Low_level.optimized) ~(syms : Indexing.symbol list) ~cross_nest
    ~licensed : op_verdict =
  let verdict_of loop =
    let outside, staged_outside =
      if cross_nest then accesses_outside opt.Low_level.llc ~skip:loop
      else (Hashtbl.create (module Int), false)
    in
    let v =
      loop_verdict
        ~decision:(Tn.Placements.seal_node opt.Low_level.optimize_ctx.placements)
        ~syms ~outside ~licensed ~relations:(Low_level.affine_relations loop) loop
    in
    if staged_outside && equal_op_verdict v Op_legal then
      Op_unknown
        "staged code outside the parallelized statement, whose accesses are not enumerated \
         (cross-nest alignment not modeled)"
    else v
  in
  (* The op annotates or rewrites EVERY loop binding the symbol (a materializing [Unroll] leaves one
     copy per step), so the obligation is the worst of their verdicts, not the first one's. *)
  match find_loops (List.hd_exn syms) opt.Low_level.llc with
  | [] -> Op_unknown ("no loop binds " ^ Indexing.symbol_ident (List.hd_exn syms))
  | loops -> List.fold loops ~init:Op_legal ~f:(fun v loop -> combine_verdicts v (verdict_of loop))

let loop_iterations_independent ~decision (loop : Low_level.t) : op_verdict =
  match loop with
  | Low_level.For_loop { index; _ } -> (
      (* Beyond {!loop_verdict}'s proof: a SIMD pragma's independence assertion cannot hold a
         workgroup barrier or a tile MMA construct, whatever their accesses. *)
      let construct (e : _ Affine.statement_effect) =
        match e.Affine.e_kind with
        | Affine.Barrier -> Some "a workgroup barrier"
        | Affine.Mma -> Some "a tile MMA construct"
        | Affine.Staged | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _
        | Affine.Scope_body | Affine.Merge_read _ ->
            None
      in
      let relations = Low_level.affine_relations loop in
      match List.find_map (snd relations) ~f:construct with
      | Some what -> Op_unknown ("the loop holds " ^ what)
      | None ->
          loop_verdict ~decision ~syms:[ index ]
            ~outside:(Hashtbl.create (module Int))
            ~licensed:(fun _ _ -> false)
            ~relations loop)
  | _ -> invalid_arg "Schedule.loop_iterations_independent: not a For_loop"

(* [Stage] legality: apply the op — [apply_stage]'s precondition surface (source unwritten and its
   staged reads statically through one index vector, tile loops enclosing/occurring with positive
   coefficients, the shared-mode workgroup-slot coverage rule, the hoisted/cooperative/swizzle
   contracts) is deterministic on the code, so a raising probe proves the candidate compile's apply
   raises too: [Op_illegal] with no transcription drift. The minted tile and its (key-weak)
   [Host_inits] entry become unreachable with the discarded result.

   On success, the op's implicit contract — the staged tile covers the reads it replaces within the
   staging scope — is the containment query: every remapped read of the fresh tile must be covered
   by the load nest's prior writes ([Affine.read_covered_before]; edge-guarded loads included,
   mirroring guards-taken analyses). The loads copy a source the routine never writes (checked by
   apply) through the same per-axis index decomposition the reads use, so a covering write holds
   exactly the source cell the original read fetched — cell coverage implies value correctness here.
   A covered non-shared (packing) stage only inserts a serial per-thread copy nest over a [Local]
   tile: [Op_legal]. Shared staging additionally relies on barrier placement and launch-geometry
   uniformity validated downstream by [Low_level.validate_parallel], and hoisted staging on the
   link-time host-side packing program — neither is modeled by the queries, so those report
   [Op_unknown] (never a rejection). *)
let stage_legality ~shared ~hoisted (opt : Low_level.optimized) (op : optop) : op_verdict =
  match probe_opt_op opt op with
  | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
  | Ok staged -> (
      if hoisted then
        Op_unknown "hoisted packing's link-time host-side program is not modeled by the queries"
      else
        (* Stage mints its tile during apply. Prefer the newest new node if a probe registers other
           nodes as well, so hash traversal cannot choose the proof target. *)
        let tile =
          Map.keys staged.Low_level.traced_store
          |> List.filter ~f:(fun tn -> not (Map.mem opt.Low_level.traced_store tn))
          |> List.max_elt ~compare:Tn.compare
        in
        match tile with
        | None -> Op_unknown "staged tile not found in the probe (oracle limitation)"
        | Some tile -> (
            let accs = Low_level.affine_accesses staged.Low_level.llc in
            let tile_accs = List.filter accs ~f:(fun a -> Tn.equal a.Affine.a_tn tile) in
            let writes = List.filter tile_accs ~f:(fun a -> a.Affine.a_write) in
            let reads = List.filter tile_accs ~f:(fun a -> not a.Affine.a_write) in
            let uncovered =
              List.find_map reads ~f:(fun read ->
                  match
                    Affine.read_covered_before ~dims:(Lazy.force tile.Tn.dims) ~read ~writes ()
                  with
                  | `Covered -> None
                  | `Unknown witness -> Some witness)
            in
            match uncovered with
            | Some witness ->
                Op_unknown
                  (Stdlib.Format.asprintf "%a: a staged read is not proven covered by the loads: %s"
                     Tn.Debug_name.pp (Tn.debug_name tile) witness)
            | None ->
                if shared then
                  Op_unknown
                    "shared staging's barrier placement and launch-geometry uniformity are \
                     validated downstream (validate_parallel)"
                else Op_legal))

(* gh-ocannl-1231: the staging scope's invariant. A pipelined tile ({!Low_level.pipelined_tile}) is
   rendered with a buffer-selection term rotated by its rotor loop's serial counter, so the IR is
   renderable only while (1) every loop binding the rotor symbol is [Serial] — the rotation renders
   off the serial counter, a retyped rotor would freeze the selection — and (2) every read of the
   tile sits inside a rotor loop, where there is a rotor value to select the copy with (writes
   outside it are the prologue load, which fills copy 0). These are exactly the two positional facts
   [C_syntax] checks while rendering; stating them here, over the applied IR, refuses a move that
   breaks them before it costs a candidate compile — whatever the move's shape: a [Split] or a
   materializing [Unroll] of the rotor removes the rotor binder, an [Unroll] in place or a retype
   changes its kind. The renderer's declines are built from this type too
   ({!pipeline_violation_cause}), so the two sides share one vocabulary and one wording. *)
type pipeline_violation =
  | Read_outside_rotor of { tile : Tn.t; rotor : Indexing.symbol }
  | Rotor_not_serial of { tile : Tn.t; rotor : Indexing.symbol; axis : Low_level.axis_type }
[@@deriving sexp_of, variants]

let pipeline_violation_feature = function
  | Read_outside_rotor _ -> "pipelined tile read outside its rotor loop"
  | Rotor_not_serial _ -> "pipelined tile whose rotor loop is not Serial"

let pipeline_violation_message = function
  | Read_outside_rotor { tile; rotor } ->
      Stdlib.Format.asprintf
        "pipelined tile %a is read outside its rotor loop %s (the buffer rotation only remaps \
         reads within the staging scope)"
        Tn.Debug_name.pp (Tn.debug_name tile) (Indexing.symbol_ident rotor)
  | Rotor_not_serial { tile; rotor; axis } ->
      Stdlib.Format.asprintf "the rotor loop %s of pipelined tile %a is no longer Serial (it is %s)"
        (Indexing.symbol_ident rotor) Tn.Debug_name.pp (Tn.debug_name tile)
        (Sexp.to_string (Low_level.sexp_of_axis_type axis))

let pipeline_violation_cause ~site v =
  Schedule_outcome.Unsupported
    { feature = pipeline_violation_feature v; detail = site ^ ": " ^ pipeline_violation_message v }

let pipeline_violation (opt : _ Low_level.optimized_over) : pipeline_violation option =
  if Map.is_empty opt.Low_level.pipelined then None
  else
    let tiles = Map.to_alist opt.Low_level.pipelined in
    (* Walk [For_loop] statements including inside [Scan_loop] bodies (matching [affine_accesses]
       and [pp_scan_loop]), while skipping [Tile_mma.fallback] and scalars. *)
    let find_rotor_loops rotor llc =
      let rec go acc = function
        | Low_level.For_loop { index; body; _ } as loop ->
            let acc = if Indexing.equal_symbol index rotor then loop :: acc else acc in
            go acc body
        | Scan_loop { body; _ } -> go acc body
        | Tile_mma _ -> acc
        | other -> Low_level.fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc other
      in
      List.rev (go [] llc)
    in
    let not_serial =
      List.find_map tiles ~f:(fun (tile, { Low_level.pt_rotor = rotor; _ }) ->
          List.find_map (find_rotor_loops rotor opt.Low_level.llc) ~f:(function
            | Low_level.For_loop { axis = Low_level.Serial; _ } -> None
            | Low_level.For_loop { axis; _ } -> Some (Rotor_not_serial { tile; rotor; axis })
            | _ -> None))
    in
    match not_serial with
    | Some _ -> not_serial
    | None ->
        let accesses = Low_level.affine_accesses opt.Low_level.llc in
        List.find_map tiles ~f:(fun (tile, { Low_level.pt_rotor = rotor; _ }) ->
            if
              List.exists accesses ~f:(fun (a : _ Affine.access) ->
                  Tn.equal a.a_tn tile && (not a.a_write)
                  && not (Affine.Loop_chain.mem a.a_loops rotor))
            then Some (Read_outside_rotor { tile; rotor })
            else None)

(* gh-ocannl-1342: the fragment scope. [contract_tensorized_accumulator] marks a simdgroup fragment
   ([Low_level.optimized.simdgroup_fragments]) and brackets the contracted loop chain with a lane-0
   load of the fragment and a lane-0 store-back. [C_syntax] maps such a region to persistent
   intrinsic fragments only when it recognizes it: {!Low_level.fragment_region} (shared with the
   renderer and the cost model) at the head of a statement sequence, over a marked fragment.
   Everything about the region the backend hooks then judge (precisions, operand layouts) is
   capability, not structure, and stays the renderer's. *)

(* The [Tile_mma] statements into a fragment satisfying [into] in [c], in program order; fallbacks
   are not entered (they render instead of, not beside, the statement). *)
let fragment_tiles ~(into : Tn.t -> bool) (c : Low_level.t) : Low_level.t list =
  let open Low_level in
  let rec go acc = function
    | Tile_mma { d = d, _; _ } as tm -> if into d then tm :: acc else acc
    | llc -> fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc llc
  in
  List.rev (go [] c)

let recognize_fragment_scope ~(fragments : Set.M(Tn).t) (c : Low_level.t) :
    Low_level.fragment_region option =
  Option.filter (Low_level.fragment_region c) ~f:(fun r ->
      Set.mem fragments r.Low_level.fr_fragment)

(* The invariant: every [Tile_mma] into a marked fragment is the one statement of a scope the
   renderer recognizes. The renderer declines a tile outside one to the lane-0 scalar fallback,
   which compiles and computes the same values, so a move that breaks the invariant costs a
   candidate timing 2-3x slower than its parent (#1229's CUDA probe: 17 of 1204 round-1 candidates,
   all a materializing [Unroll]). The reasons say where the tile is relative to the fragment's
   load/store-back bracket. *)
type fragment_scope_violation =
  | Tile_replicated of { fragment : Tn.t; tiles : int }
  | Scope_not_leading of { fragment : Tn.t }
  | Tile_unbracketed of { fragment : Tn.t }
[@@deriving sexp_of, variants, equal]

let fragment_scope_violation_message = function
  | Tile_replicated { fragment; tiles } ->
      Stdlib.Format.asprintf
        "the scope of simdgroup fragment %a holds %d Tile_mma statements (the renderer maps a \
         fragment scope to exactly one; a materializing Unroll or a Partition of a loop inside the \
         scope replicates it), so each renders as the lane-0 scalar fallback"
        Tn.Debug_name.pp (Tn.debug_name fragment) tiles
  | Scope_not_leading { fragment } ->
      Stdlib.Format.asprintf
        "the scope of simdgroup fragment %a is intact but does not lead its statement sequence \
         (the renderer recognizes a scope only at the head of a sequence and renders the \
         statements after a recognized scope one by one; a materializing Unroll of a loop around \
         the scope leaves its copies there), so its Tile_mma renders as the lane-0 scalar fallback"
        Tn.Debug_name.pp (Tn.debug_name fragment)
  | Tile_unbracketed { fragment } ->
      Stdlib.Format.asprintf
        "a Tile_mma into simdgroup fragment %a has no recognizable fragment load and store-back \
         around it (a retyped copy or lane loop of the transfers, or a statement moved out of the \
         bracket), so it renders as the lane-0 scalar fallback"
        Tn.Debug_name.pp (Tn.debug_name fragment)

(* One violation per [Tile_mma] into a marked fragment that no recognized scope covers, in program
   order. Coverage is decided the way [C_syntax.pp_ll] reaches the recognizer: on a [Seq], the whole
   flattened sequence is tried; a recognized scope covers its tile and its trailing statements are
   rendered one by one; an unrecognized [Seq] renders its two halves. *)
let fragment_scope_violations (opt : Low_level.optimized) : fragment_scope_violation list =
  let open Low_level in
  let fragments = opt.simdgroup_fragments in
  if Set.is_empty fragments then []
  else
    let marked tn = Set.mem fragments tn in
    let covered = ref [] in
    let rec walk () c =
      match c with
      | Tile_mma _ -> ()
      | Seq (c1, c2) -> (
          match recognize_fragment_scope ~fragments c with
          | Some r ->
              covered := r.fr_tile :: !covered;
              walk () r.fr_reduction;
              List.iter r.fr_rest ~f:(walk ())
          | None ->
              walk () c1;
              walk () c2)
      | _ -> fold_stmt_children ~stmt:walk ~scalar:(fun () _ -> ()) ~init:() c
    in
    walk () opt.llc;
    (* Each tile's bracket: the fragment's load and the next store-back of the same fragment among
       the siblings of one statement sequence, with how many tiles into it they enclose. *)
    let brackets = ref [] in
    let rec scan () c =
      match c with
      | Tile_mma _ -> ()
      | Seq _ ->
          let lines = Array.of_list (nonempty_stmts c) in
          let len = Array.length lines in
          Array.iteri lines ~f:(fun p s ->
              match Low_level.fragment_transfer ~into_fragment:true s with
              | Some (_, _, fragment, _, _, _) when marked fragment ->
                  let rec close q =
                    if q >= len then None
                    else
                      match Low_level.fragment_transfer ~into_fragment:false lines.(q) with
                      | Some (_, _, back, _, _, _) when Tn.equal back fragment -> Some q
                      | _ -> (
                          match Low_level.fragment_transfer ~into_fragment:true lines.(q) with
                          | Some (_, _, again, _, _, _) when Tn.equal again fragment -> None
                          | _ -> close (q + 1))
                  in
                  Option.iter
                    (close (p + 1))
                    ~f:(fun q ->
                      let tiles =
                        List.concat_map
                          (Array.to_list (Array.sub lines ~pos:(p + 1) ~len:(q - p - 1)))
                          ~f:(fragment_tiles ~into:(Tn.equal fragment))
                      in
                      let n = List.length tiles in
                      List.iter tiles ~f:(fun t -> brackets := (t, (fragment, n)) :: !brackets))
              | _ -> ());
          Array.iter lines ~f:(scan ())
      | _ -> fold_stmt_children ~stmt:scan ~scalar:(fun () _ -> ()) ~init:() c
    in
    scan () opt.llc;
    List.filter_map (fragment_tiles ~into:marked opt.llc) ~f:(fun tile ->
        if List.mem !covered tile ~equal:phys_equal then None
        else
          match List.Assoc.find !brackets tile ~equal:phys_equal with
          | Some (fragment, n) when n > 1 -> Some (Tile_replicated { fragment; tiles = n })
          | Some (fragment, _) -> Some (Scope_not_leading { fragment })
          | None ->
              let fragment = match tile with Tile_mma { d = d, _; _ } -> d | _ -> assert false in
              Some (Tile_unbracketed { fragment }))

(* Whether some [Local_scope] body holds a loop: the only programs in which an op can add a
   scope-grammar violation (gh-ocannl-1467). The mints wrap only annotation-free single-statement
   accumulation nests, and every op that could put a hardware loop or an effect into a scope body
   acts on a loop the body holds: a [Retype]/[Split]/[Privatize]/[Tensorize] of it, a [Stage] whose
   loads sit at its tile loops. *)
let scope_bodies_hold_loops (llc : Low_level.t) : bool =
  let open Low_level in
  let rec stmt ~in_scope (llc : t) =
    match llc with
    | (For_loop _ | Scan_loop _) when in_scope -> true
    | _ -> exists_stmt_children ~stmt:(stmt ~in_scope) ~scalar llc
  and scalar (llsc : scalar_t) = exists_scalar_children ~stmt:(stmt ~in_scope:true) ~scalar llsc in
  stmt ~in_scope:false llc

(* The scopes' invariants as one op verdict: [Some (Op_illegal _)] when [op], applied to [opt],
   leaves IR that violates one. Applicability itself stays the op's own arm's question ([None] on a
   raising apply). The op is applied once, unchecked, and all three invariants judge that one
   result.

   The scope grammar (gh-ocannl-1467) comes first, judged as {!apply_opt_op} judges it — a violation
   of a kind absent from the input. This probe assumes entry purity (see {!op_legality}); the
   non-empty chain checks it even when the menu has already probed the op. The race queries below
   would call such an op legal (a [Grid] retype of a scope-nested loop) or unknown. It is asked only
   where {!scope_bodies_hold_loops}. The staging scope (gh-ocannl-1231) is checked over the applied
   IR outright: the renderer cannot render a violation at all. The fragment scope (gh-ocannl-1342)
   refuses an op that leaves MORE uncovered fragment tiles than it found: the renderer's fallback
   still renders an uncovered tile, so an IR that already has one (e.g. a hand-written schedule)
   does not make every later move illegal, while a seeded chain — checked op by op from code with no
   fragment — is refused at the very move that first leaves one. The check is backend-agnostic: on
   the C backends a scope and a bare tile render alike (both register-tile), so the refusal costs
   them only the materializing unrolls inside a scope, whose in-place [Unroll] twins stay
   admitted. *)
let scope_verdict ?(static_indices = []) (opt : Low_level.optimized) (op : optop) :
    op_verdict option =
  let pipelined = not (Map.is_empty opt.Low_level.pipelined) in
  let fragmented = not (Set.is_empty opt.Low_level.simdgroup_fragments) in
  let privatized = not (List.is_empty opt.Low_level.privatized_tiles) in
  let scoped = scope_bodies_hold_loops opt.Low_level.llc in
  if not (pipelined || fragmented || privatized || scoped) then None
  else
    let before = if fragmented then fragment_scope_violations opt else [] in
    match
      apply_opt_op_unchecked ~app:(start_application ~static_indices opt.Low_level.llc) opt op
    with
    | Error _ -> None
    | Ok applied -> (
        let grammar =
          if scoped then scope_grammar_added ~before:opt.Low_level.llc ~after:applied.Low_level.llc
          else None
        in
        match grammar with
        | Some v -> Some (Op_illegal (scope_grammar_message ~op v))
        | None -> (
            match if privatized then privatize_tile_violation applied else None with
            | Some v -> Some (Op_illegal (privatize_tile_violation_message ~op v))
            | None -> (
                match if pipelined then pipeline_violation applied else None with
                | Some v -> Some (Op_illegal (pipeline_violation_message v))
                | None ->
                    if not fragmented then None
                    else
                      let after = fragment_scope_violations applied in
                      if List.length after <= List.length before then None
                      else
                        (* The first violation the op added: [after] minus [before], as
                           multisets. *)
                        let added =
                          List.fold before ~init:after ~f:(fun remaining v ->
                              let rec drop = function
                                | [] -> []
                                | x :: xs ->
                                    if equal_fragment_scope_violation x v then xs else x :: drop xs
                              in
                              drop remaining)
                        in
                        Option.map (List.hd added) ~f:(fun v ->
                            Op_illegal (fragment_scope_violation_message v)))))

let access_legality (opt : Low_level.optimized) (op : optop) : op_verdict =
  let open Low_level in
  let hardware = function Grid | Workgroup -> true | _ -> false in
  let vectorized = function Vectorized -> true | _ -> false in
  (* Under the reassociation license (Vectorized retypes; Swap's accumulation contract), a
     read-modify-write's conflicts with itself and with its own same-cell read are the reduction
     dependence the license permits. Same-cell means the statement's OWN rhs read at the write's
     position ([Affine.same_statement], gh-561): an [If] condition's read no longer shares the
     guarded body's write path, and a read nested in a [Local_scope] body (which used to share a
     non-[Seq] statement's bare path) is not the rmw carrier either. *)
  let rmw_license (w : _ Affine.access) (x : _ Affine.access) =
    w.Affine.a_rmw
    && (phys_equal w x
       || (not x.Affine.a_write)
          && Affine.same_statement w.a_path x.Affine.a_path
          && Indexing.Index_vec.equal w.a_map x.a_map)
  in
  let none _ _ = false in
  match op with
  | Retype { axis; ty } ->
      if hardware ty then loops_independent opt ~syms:[ axis ] ~cross_nest:true ~licensed:none
      else if vectorized ty then
        (* Vectorized (like Swap below) only reorders within the nest; sibling statements still
           execute in serial program order, so the intra-nest scope is the whole obligation. *)
        loops_independent opt ~syms:[ axis ] ~cross_nest:false ~licensed:rmw_license
      else if equal_axis_type ty Workgroup_reduce then
        Op_unknown "Workgroup_reduce is the tensorization pipeline's domain"
      else Op_legal
  | Split { axis; outer; inner; _ } ->
      if hardware outer || hardware inner then
        loops_independent opt ~syms:[ axis ] ~cross_nest:true ~licensed:none
      else if vectorized outer || vectorized inner then
        loops_independent opt ~syms:[ axis ] ~cross_nest:false ~licensed:rmw_license
      else Op_legal
  | Unroll _ -> Op_legal
  | Partition _ ->
      (* Pure index-set reindexing: the segments run in the original order over the same points,
         with no hardware annotation and no reordering. *)
      Op_legal
  | Pad _ ->
      (* The pad iterations are no-ops (every effectful leaf statement is guarded), so the padded
         loop runs the original iterations in the original order. *)
      Op_legal
  | Coalesce _ -> (
      (* Pure reindexing: the merged loop runs the pair's iterations in the original order at the
         original addresses, so only applicability is in question -- the recognition is a pure
         function of the code, probed like [Split_reduce] below. *)
      match probe_opt_op opt op with
      | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
      | Ok (_ : Low_level.optimized) -> Op_legal)
  | Swap { outer; inner } -> (
      (* Interchange reorders iterations; the optop contract licenses it for the
         associative-commutative accumulation patterns lowering emits (the rmw self-pairs). Beyond
         that license, prove that no write-involving pair can touch a common cell across different
         (outer, inner) iterations at all — then any order computes the same values. *)
      (* Interchange rewrites every copy of the outer loop, so every one of them must be the
         perfect nest the swap assumes. *)
      match find_loops outer opt.llc with
      | [] -> Op_unknown ("no loop binds " ^ Indexing.symbol_ident outer)
      | loops ->
          if
            List.for_all loops ~f:(function
              | Low_level.For_loop { body = Low_level.For_loop { index; _ }; _ } ->
                  Indexing.equal_symbol index inner
              | _ -> false)
          then loops_independent opt ~syms:[ outer; inner ] ~cross_nest:false ~licensed:rmw_license
          else Op_unknown "loops are not perfectly nested")
  | Tensorize { i; j; k; lane; simd_width; tile } -> (
      (* Role-assignment validity first: the micro-kernel recognition in [tensorize_llc] is a pure
         function of the code (given the routine's zero-fringe tiles), so probing it decides exactly
         whether the candidate compile's apply would raise — a proven [Op_illegal] with no
         transcription drift. This is the valuable pruner: of the role permutations the autotuner
         proposes per serial triple, the ones assigning the reduction loop to [i]/[j] (or an output
         loop to [k]) fail the accumulator/operand index discipline here — the [a_rmw]-carrying
         write must be indexed [..., i, j] with the [k] role absent, i.e. [k] is the only loop
         carrying the reduction dependence. Pad-guarded micro-kernels additionally require
         zero-fringe staged operands (gh-ocannl-485); the masked contraction's own site precondition
         is checked at apply, not probed here. *)
      match
        tensorize_llc
          ~zero_fringe:(Set.mem opt.Low_level.zero_fringe)
          ~i ~j ~k ~lane ~simd_width ~tile opt.llc
      with
      | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
      | Ok (_ : Low_level.t * pad_mask list) ->
          (* Structure proven; the legality dimension is the affine query: the [Tile_mma] block
             distributes the [i x j] tile across the fresh hardware lane loop (whatever fragment
             mapping the intrinsic picks) and reassociates the [k] reduction — the same license as
             [Vectorized] retypes, discharged by the accumulator's rmw self-pairs. Pairing [i]/[j]
             as thread identity must leave every write-involving pair Disjoint or Same_thread, and
             the lane is a hardware axis, so cross-statement node sharing downgrades to [Op_unknown]
             exactly as for hardware retypes. *)
          loops_independent opt ~syms:[ i; j ] ~cross_nest:true ~licensed:rmw_license)
  | Stage { shared; hoisted; _ } -> stage_legality ~shared ~hoisted opt op
  | Split_reduce _ -> (
      (* Probe hermetically like [Stage]: the recognition in [apply_split_reduce] is a pure function
         of the code, so a raising apply is a proven [Op_illegal]. On structural success the op is
         semantics-preserving under the reduction-reassociation license (the same license as [Swap]
         of accumulations): it mints no hardware annotation itself — the block loop's later
         annotation is race-free by construction (its index pins the partials row) and is checked as
         its own op — and the combine order is a fixed function of the schedule. *)
      match probe_opt_op opt op with
      | Error cause -> Op_illegal (Schedule_outcome.detail_of_cause cause)
      | Ok (_ : Low_level.optimized) -> Op_legal)
  | Privatize _ | Expand_zero _ | Fuse_epilogue _ | Fold_mma _ ->
      Op_unknown "not modeled by the oracle (the op's own preconditions apply)"

let facts_bind_kind (facts : Device_description.legality_facts) = function
  | `Grid -> facts.binds_grid
  | `Workgroup -> facts.binds_workgroup

let facts_bind_axis (facts : Device_description.legality_facts) = function
  | Low_level.Grid -> facts.binds_grid
  | Low_level.Workgroup | Low_level.Workgroup_reduce -> facts.binds_workgroup
  | Low_level.Serial | Low_level.Vectorized | Low_level.Unrolled -> false

let thread_storage ~(workgroup_shared : Set.M(Tn).t) ~(decision : Tn.t -> Tn.decision) (tn : Tn.t) :
    Low_level.thread_storage =
  if Set.mem workgroup_shared tn then `Shared
  else match decision tn with On_device -> `Device | Virtual | Local -> `Thread

let format_binding_race ~site ~tn ~idcs ~reason =
  let cell =
    Stdlib.Format.asprintf "%a[%s]" Tn.Debug_name.pp (Tn.debug_name tn)
      (String.concat ~sep:", "
         (List.map (Indexing.Index_vec.to_list idcs) ~f:Affine.axis_index_to_string))
  in
  site ^ " writes " ^ cell ^ " from more than one thread: " ^ reason
  ^ ". A store to storage the threads share must own its cell: every active hardware slot needs a \
     bound loop enclosing it, and the cell's index map has to separate those loops' symbols over \
     every loop symbol in scope. Mentioning an axis is not separating it (acc[i + j] under two \
     bound axes collides); a guard pinning an axis to a literal is one thread along that axis \
     alone, and a cell it pins may not be touched by other threads from other statements. Keep the \
     loop Serial, index the cell by the thread, or stage per-thread cells with a pinned final \
     store (gh-ocannl-959)"

(* Move-local hardware-binding checks enabled when [?facts] binds the axis kind introduced by a
   [Retype] or [Split] (gh-ocannl-1463): 1. Outer-local write in an active (own live extent > 1)
   bound loop, via the shared {!Low_level.outer_local_write_in_hardware_loop} helper. 2. Single-move
   store separation ({!Low_level.unseparated_thread_write} with [active = []], preserving enclosing
   guards and ranges while never checking sibling-nest coverage) for bound [Grid]/[Workgroup] moves.
   [Retype] needs no IR application; only [Split] uses pure {!apply_split}. *)
let hardware_move_verdict ~(facts : Device_description.legality_facts) (opt : Low_level.optimized)
    (op : optop) : op_verdict option =
  let storage =
    thread_storage ~workgroup_shared:opt.Low_level.workgroup_shared
      ~decision:(Tn.Placements.seal_node opt.Low_level.optimize_ctx.placements)
  in
  let bound_thread_of axes =
    let pairs =
      List.filter_map axes ~f:(fun (a : Low_level.hardware_axis_info) ->
          if facts_bind_kind facts a.ha_kind then Some (a.ha_index, (a.ha_kind, a.ha_slot))
          else None)
    in
    fun s -> List.Assoc.find pairs s ~equal:Indexing.equal_symbol
  in
  match op with
  | Retype { axis; ty } when facts_bind_axis facts ty -> (
      match
        Low_level.outer_local_write_in_hardware_loop ~reassociable:Online_softmax.reassociable_local
          ~active_loop:(fun ~index ~axis:_ ~from_ ~to_ ~body:_ ->
            if Indexing.equal_symbol index axis && to_ - from_ + 1 > 1 then Some ty else None)
          opt.Low_level.llc
      with
      | Some (loop, axis, local) ->
          Some
            (Op_illegal
               (Low_level.parallel_violation_message
                  (Low_level.Outer_local_write_in_hardware_loop { loop; axis; local })))
      | None -> (
          match ty with
          | Low_level.Grid | Low_level.Workgroup -> (
              let kind =
                match ty with
                | Low_level.Grid -> `Grid
                | Low_level.Workgroup -> `Workgroup
                | _ -> assert false
              in
              let existing = bound_thread_of (Low_level.hardware_axes opt.Low_level.llc) in
              let thread s = if Indexing.equal_symbol s axis then Some (kind, 0) else existing s in
              match
                Low_level.unseparated_thread_write ~active:[] ~thread
                  ~deferred:(fun s -> not (Indexing.equal_symbol s axis))
                  ~storage opt.Low_level.llc
              with
              | None -> None
              | Some (tn, idcs, reason) ->
                  Some
                    (Op_illegal
                       (format_binding_race
                          ~site:
                            ("Schedule.Retype: hardware binding of " ^ Indexing.symbol_ident axis)
                          ~tn ~idcs ~reason)))
          | Low_level.Workgroup_reduce | Low_level.Serial | Low_level.Vectorized
          | Low_level.Unrolled ->
              None))
  | Split { axis; factor; outer; inner; outer_index; inner_index }
    when facts_bind_axis facts outer || facts_bind_axis facts inner -> (
      if List.is_empty (find_loops axis opt.Low_level.llc) then None
      else
        match
          apply_split ~axis ~factor ~outer ~inner ~outer_index ~inner_index opt.Low_level.llc
        with
        | Error _ -> None
        | Ok split_llc -> (
            let outer_bound = facts_bind_axis facts outer in
            let inner_bound = facts_bind_axis facts inner in
            match
              Low_level.outer_local_write_in_hardware_loop
                ~reassociable:Online_softmax.reassociable_local
                ~active_loop:(fun ~index ~axis:_ ~from_ ~to_ ~body:_ ->
                  if to_ - from_ + 1 <= 1 then None
                  else if outer_bound && Indexing.equal_symbol index outer_index then Some outer
                  else if inner_bound && Indexing.equal_symbol index inner_index then Some inner
                  else None)
                split_llc
            with
            | Some (loop, axis, local) ->
                Some
                  (Op_illegal
                     (Low_level.parallel_violation_message
                        (Low_level.Outer_local_write_in_hardware_loop { loop; axis; local })))
            | None -> (
                let is_sep_axis = function
                  | Low_level.Grid | Low_level.Workgroup -> true
                  | Low_level.Workgroup_reduce | Low_level.Serial | Low_level.Vectorized
                  | Low_level.Unrolled ->
                      false
                in
                let newly_bound =
                  (if outer_bound && is_sep_axis outer then [ outer_index ] else [])
                  @ if inner_bound && is_sep_axis inner then [ inner_index ] else []
                in
                if List.is_empty newly_bound then None
                else
                  let thread = bound_thread_of (Low_level.hardware_axes split_llc) in
                  match
                    Low_level.unseparated_thread_write ~active:[] ~thread
                      ~deferred:(fun s -> not (List.mem newly_bound s ~equal:Indexing.equal_symbol))
                      ~storage split_llc
                  with
                  | None -> None
                  | Some (tn, idcs, reason) ->
                      Some
                        (Op_illegal
                           (format_binding_race
                              ~site:
                                ("Schedule.Split: hardware binding of " ^ Indexing.symbol_ident axis)
                              ~tn ~idcs ~reason)))))
  | _ -> None

(* The staging-scope invariant first: a move that breaks it is unrenderable whatever the access
   queries would say about its races. *)
let op_legality ?facts ?(static_indices = []) (opt : Low_level.optimized) (op : optop) : op_verdict
    =
  match scope_verdict ~static_indices opt op with
  | Some v -> v
  | None -> (
      let v = access_legality opt op in
      match facts with
      | None -> v
      | Some facts -> (
          match hardware_move_verdict ~facts opt op with
          | None -> v
          | Some hv -> combine_verdicts v hv))

let schedule_legality ?facts ?(static_indices = []) (opt : Low_level.optimized) (sched : schedule) :
    (optop * op_verdict) list =
  (* Applied the way {!apply_classified} applies it: an impure entry is refused before any op is
     probed (gh-ocannl-2314; untyped, so it propagates as the routine's fault rather than charging
     the first op with an [Op_illegal]), and every op sees the program the schedule started from as
     its [entry] ([Privatize] judges its tile width there). *)
  if not (List.is_empty sched) then
    check_entry_scope_purity ~caller:"Schedule.schedule_legality" opt.Low_level.llc;
  let app = start_application ~static_indices opt.Low_level.llc in
  let rec go opt acc = function
    | [] -> List.rev acc
    | op :: tl -> (
        let v = op_legality ?facts ~static_indices opt op in
        match v with
        | Op_illegal _ -> List.rev ((op, v) :: acc)
        | _ -> (
            match
              (* The fault seam, fired just before [apply_opt_op] as {!apply_classified}'s fold
                 fires it (gh-ocannl-2314); a returned [Error] reads as the op's own [Op_illegal]
                 and an untyped exception propagates. *)
              Result.bind (Stdlib.Domain.DLS.get transform_fault op) ~f:(fun () ->
                  apply_opt_op ~app opt op)
            with
            | Ok opt' -> go opt' ((op, v) :: acc) tl
            | Error cause ->
                (* Rendered as the exception {!apply} raises for it, so the message reads as before
                   gh-ocannl-1323; an untyped failure is a transform bug and propagates. *)
                let exn = Schedule_outcome.exception_of_cause cause in
                List.rev ((op, Op_illegal ("apply failed: " ^ Exn.to_string exn)) :: acc)))
  in
  go opt [] sched
