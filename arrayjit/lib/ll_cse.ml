open Base
module Tn = Tnode
open Ll_ir
open Ll_simplify.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_scope.For_low_level

(** Alpha-equivalence comparison for CSE: compare two [scalar_t] trees ignoring concrete [scope_id]
    integers and fresh iterator symbols BOUND WITHIN the compared trees, but verifying
    cross-reference consistency via renaming maps. Symbols and scope ids that are free in the
    compared trees (e.g. enclosing loop iterators) must be exactly equal: renaming them would
    conflate distinct runtime values -- the backward stale-local bug (a nested recomputation of a
    virtual node at inner loop indices was judged equal to the enclosing iteration's recomputation
    and replaced by a [Get_local] of the outer, stale local). *)
let cse_equal_scalar s1 s2 =
  let _, equal_scalar, _ = alpha_comparators () in
  equal_scalar s1 s2

let eliminate_common_subexpressions llc =
  (* CSE operates within a single scalar expression tree per statement. *)
  let cse_scalar llsc =
    (* Association list: (representative Local_scope scalar, its scope_id) *)
    let seen : (scalar_t * scope_id) list ref = ref [] in
    let with_saved_seen f =
      let saved = !seen in
      let res = f () in
      seen := saved;
      res
    in
    (* gh-ocannl-2052: the child maps visit operands left to right, so the first alpha-equal scope
       in program order is kept and later operands read the definition on their left. Pin:
       [operand_walk_order]. *)
    let rec loop_read (r : read) : read =
      match r with
      | Read_local_scope { id; body; orig_indices; mint } -> (
          (* First CSE within the body (bottom-up: inner scopes first); discard inner definitions so
             they do not leak to sibling subtrees. *)
          let body = with_saved_seen (fun () -> loop_proc body) in
          let result_read = Read_local_scope { id; body; orig_indices; mint } in
          let result_scalar = Local_scope { id; body; orig_indices; mint } in
          (* Search for an alpha-equivalent Local_scope already seen at this level *)
          let found =
            List.find_map !seen ~f:(fun (prev_scalar, prev_id) ->
                if cse_equal_scalar prev_scalar result_scalar then Some prev_id else None)
          in
          match found with
          | Some existing_id -> Read_local existing_id
          | None ->
              seen := (result_scalar, id) :: !seen;
              result_read)
      | _ -> map_read_children ~stmt:loop_proc ~scalar:loop_scalar ~read:loop_read r
    and loop_scalar (llsc : scalar_t) : scalar_t =
      match llsc with
      | Local_scope { id; body; orig_indices; mint } ->
          scalar_of_read (loop_read (Read_local_scope { id; body; orig_indices; mint }))
      | _ -> map_scalar_children ~stmt:loop_proc ~scalar:loop_scalar ~read:loop_read llsc
    (* Each statement gets its own scope: codegen wraps in { } when local defs exist, so sibling
       statements can't reference each other's Local_scope declarations. A scan's init and a guard's
       condition are each their own statement for scope-sharing purposes, like a [Set_local]; the
       guarded body is walked after the condition's definitions are dropped. Only these can occur in
       a scope body: a tensor write there ([Set_dynamic] included) is impure, refused by
       {!validate_scope_bodies} (ahrefs/ocannl#2744). *)
    and own_scope (llsc : scalar_t) : scalar_t = with_saved_seen (fun () -> loop_scalar llsc)
    and loop_proc (llc : t) : t =
      match llc with
      | Tile_mma _ -> llc (* Opaque: no CSE into the cooperative statement or its fallback. *)
      | _ -> map_stmt_children ~stmt:loop_proc ~scalar:own_scope llc
    in
    loop_scalar llsc
  in
  (* A [Set_dynamic]'s index and value get a scope each, though C_syntax renders their definitions
     in one block (ahrefs/ocannl#2744). The one-hot scatter's read-back gather repeats the scatter's
     index scope under the same id, which {!Scope_order.plan} defines once, so sharing would save no
     computation; it would only turn the gather's copy into a [Get_local], and the gather is the
     scatter's own read-modify-write only while the two indices are structurally equal
     ({!stmt_write_for_read}, gh-ocannl-1244). *)
  let rec loop_proc (llc : t) : t =
    match llc with
    | Tile_mma _ -> llc
    | _ -> map_stmt_children ~stmt:loop_proc ~scalar:cse_scalar llc
  in
  loop_proc llc

(** Collect all top-level [Local_scope] nodes from a scalar expression tree. Returns a list of
    [(local_scope_scalar, scope_id)] pairs. Does not recurse into nested [Local_scope] bodies. *)
let collect_local_scopes_in_scalar (llsc : scalar_t) : (scalar_t * scope_id) list =
  let rec loop acc (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; _ } -> (llsc, id) :: acc
    | _ -> fold_scalar_children ~stmt:(fun acc _ -> acc) ~scalar:loop ~init:acc llsc
  in
  List.rev (loop [] llsc)

(** The ids of the [Local_scope]s [collect_local_scopes_in_scalar] reports that sit outside every
    [Where] arm: C_syntax renders an arm's definitions under the select's condition
    (gh-ocannl-2145), and a gate's ahead of the statement. *)
let unconditional_scope_ids_in_scalar (llsc : scalar_t) : scope_id list =
  let rec loop acc (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; _ } -> id :: acc
    | Ternop (op, (s1, _), _, _) -> (
        match Ops.ternop_conditionality op with
        | Ops.Cond_and_one_arm -> loop acc s1
        | Ops.All_three -> fold_scalar_children ~stmt:(fun acc _ -> acc) ~scalar:loop ~init:acc llsc
        )
    | _ -> fold_scalar_children ~stmt:(fun acc _ -> acc) ~scalar:loop ~init:acc llsc
  in
  loop [] llsc

(** Collect all [Local_scope] candidates from a statement's scalar trees. *)
let collect_local_scopes_in_stmt (stmt : t) : (scalar_t * scope_id) list =
  match stmt with
  | Set { llsc; _ } -> collect_local_scopes_in_scalar llsc
  | Set_from_vec { arg = arg_scalar, _; _ } -> collect_local_scopes_in_scalar arg_scalar
  | Set_local (_, llsc) -> collect_local_scopes_in_scalar llsc
  | _ -> []

(** Replace all [Local_scope] nodes alpha-equivalent to [target] with [Get_local replacement] in a
    scalar expression tree. Also remaps [Get_local] nodes whose [scope_id] is in [stale_ids] to
    point to [replacement], since their original [Local_scope] is being hoisted -- inside the bodies
    of the scopes that stay as well: CSE replaces a copy nested in a sibling's body with a read of
    the statement's own scope, and left behind, such a read names a local nothing declares
    (gh-ocannl-1895). Only the reads move: a nested scope alpha-equivalent to [target] keeps its
    copy, like any nested scope [collect_local_scopes_in_scalar] does not report. *)
let replace_local_scope_in_scalar ~target ~(replacement : scope_id) ~(stale_ids : scope_id list)
    (llsc : scalar_t) : scalar_t =
  let remap_reads body =
    List.fold stale_ids ~init:body ~f:(fun body stale ->
        substitute_local_id_proc ~from:stale ~to_:replacement body)
  in
  let rec loop_read (r : read) : read =
    match r with
    | Read_local_scope _ when cse_equal_scalar (scalar_of_read r) target -> Read_local replacement
    | Read_local id when List.exists stale_ids ~f:(fun stale -> equal_scope_id id stale) ->
        Read_local replacement
    | _ -> map_read_children ~stmt:remap_reads ~scalar:loop ~read:loop_read r
  and loop (llsc : scalar_t) : scalar_t =
    match llsc with
    | Local_scope _ when cse_equal_scalar llsc target -> Get_local replacement
    | Get_local id when List.exists stale_ids ~f:(fun stale -> equal_scope_id id stale) ->
        Get_local replacement
    (* A surviving scope's body only has its reads remapped: [loop] is not re-entered there. *)
    | _ -> map_scalar_children ~stmt:remap_reads ~scalar:loop ~read:loop_read llsc
  in
  loop llsc

(** Replace matching [Local_scope] nodes in a statement's scalar children, and remap stale
    [Get_local] references. *)
let replace_local_scope_in_stmt ~target ~replacement ~stale_ids (stmt : t) : t =
  let repl = replace_local_scope_in_scalar ~target ~replacement ~stale_ids in
  match stmt with
  | Set { tn; idcs; llsc; debug } -> Set { tn; idcs; llsc = repl llsc; debug }
  | Set_from_vec { tn; idcs; length; vec_unop; arg = arg_scalar, arg_prec; debug } ->
      Set_from_vec { tn; idcs; length; vec_unop; arg = (repl arg_scalar, arg_prec); debug }
  | Set_local (id, llsc) -> Set_local (id, repl llsc)
  | other -> other

(* gh-ocannl-1050: [hoist_shared_locals]' hazard check is two queries over {!affine_relations} —
   what a hoisted body reads, and what a statement it is lifted over changes — rather than the four
   hand-rolled walkers it used to share with [Online_softmax]'s write census. *)

let scope_id_of_local (l : Tn.t Affine.local) : scope_id =
  { tn = l.local_tn; scope_id = l.local_id }

(** A [Local_scope] body's inputs: the tensor nodes it reads (a merge-buffer read counting as a read
    of its source node) and the scope locals it reads, at any depth — both halves, since a write to
    either between the hoist point and a later user would make that user read a stale value
    (gh-ocannl-584 review round 2). Over-approximate on purpose: the locals include those the body
    itself owns, which no sibling statement can write, and an enlarged input set only narrows
    hoisting. A projection's dead operand is never evaluated and contributes nothing. *)
let scope_body_inputs (body : t) : Set.M(Tn).t * scope_id list =
  let accs, effs = affine_relations body in
  let reads =
    List.fold accs
      ~init:(Set.empty (module Tn))
      ~f:(fun reads (a : _ Affine.access) -> if a.a_write then reads else Set.add reads a.a_tn)
  in
  List.fold effs ~init:(reads, []) ~f:(fun (reads, locals) (e : _ Affine.statement_effect) ->
      match e.e_kind with
      | Affine.Merge_read tn -> (Set.add reads tn, locals)
      | Affine.Local_read l -> (reads, scope_id_of_local l :: locals)
      | Affine.Local_write _ | Affine.Local_declare _ | Affine.Scope_body | Affine.Barrier
      | Affine.Staged | Affine.Mma ->
          (reads, locals))

(** What a statement changes that a hoisted body could read: the tensor nodes it writes, at any
    depth, and the scope locals it writes at STATEMENT level — [Set_local]s and a scan's carried
    [prev] (its initialization and rotation), inside loop, scan and guard bodies alike. A
    [Local_scope] body's local writes are left out, and must be: scope purity confines them to
    locals the body owns, which no other statement shares (gh-ocannl-584) — while the hoisted body's
    own copy in its first user writes exactly the locals its over-approximate input set names.
    [None] when the statement holds code the hazard check cannot see through or must not move work
    across: [Staged_compilation] (whose accesses are not enumerated), a barrier or a [Tile_mma] (the
    barrier split in [hoist_shared_locals] already keeps those out of a segment). *)
let statement_changes (stmt : t) : (Set.M(Tn).t * scope_id list) option =
  let accs, effs = affine_relations stmt in
  let writes =
    List.fold accs
      ~init:(Set.empty (module Tn))
      ~f:(fun writes (a : _ Affine.access) -> if a.a_write then Set.add writes a.a_tn else writes)
  in
  List.fold effs
    ~init:(Some (writes, []))
    ~f:(fun acc (e : _ Affine.statement_effect) ->
      Option.bind acc ~f:(fun (writes, locals) ->
          match e.e_kind with
          | Affine.Local_write l when not (Affine.in_scope_body e.e_path) ->
              Some (writes, scope_id_of_local l :: locals)
          | Affine.Staged | Affine.Barrier | Affine.Mma -> None
          | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Scope_body
          | Affine.Merge_read _ ->
              Some (writes, locals)))

(* [hoist_cross_statement_cse] over one flat list of sibling statements. *)
let rec hoist_shared_locals (stmts : t list) : t list =
  (* No code motion across a barrier: hoist within each barrier-delimited segment separately. The
     hazard check below refuses a barrier among the statements a body is lifted over, but not one
     inside the last user, whose shared computation can sit after it — so splitting here is what
     enforces the barrier's full-fence contract for cross-statement CSE. A statement merely
     *containing* a barrier (e.g. a loop with a barrier in its body) is a boundary too: hoisting a
     shared computation from after it to before it would move work across the barrier. *)
  match List.findi stmts ~f:(fun _ stmt -> contains_barrier stmt) with
  | Some (i, _) ->
      let before, rest = List.split_n stmts i in
      let boundary = List.hd_exn rest in
      hoist_shared_locals_segment before @ (boundary :: hoist_shared_locals (List.tl_exn rest))
  | None -> hoist_shared_locals_segment stmts

and hoist_shared_locals_segment (stmts : t list) : t list =
  (* Step 1: Collect all Local_scope candidates with their statement indices *)
  let candidates =
    List.concat_mapi stmts ~f:(fun stmt_idx stmt ->
        List.map (collect_local_scopes_in_stmt stmt) ~f:(fun (scalar, id) -> (stmt_idx, scalar, id)))
  in
  (* Step 2: Group by alpha-equivalence *)
  (* Each group is: (representative_scalar, representative_id, list of stmt indices,
     all scope_ids in the group) *)
  let groups : (scalar_t * scope_id * int list * scope_id list) list ref = ref [] in
  List.iter candidates ~f:(fun (stmt_idx, scalar, cand_id) ->
      let found =
        List.find_mapi !groups ~f:(fun group_idx (rep_scalar, _rep_id, _indices, _all_ids) ->
            if cse_equal_scalar rep_scalar scalar then Some group_idx else None)
      in
      match found with
      | Some group_idx ->
          groups :=
            List.mapi !groups ~f:(fun i (s, id, idxs, all_ids) ->
                if i = group_idx then (s, id, stmt_idx :: idxs, cand_id :: all_ids)
                else (s, id, idxs, all_ids))
      | None -> groups := (scalar, cand_id, [ stmt_idx ], [ cand_id ]) :: !groups);
  (* gh-ocannl-2145: the hoisted body runs unconditionally ahead of the first user, so a group is
     lifted only where some member runs unconditionally in its own statement too: its reads are then
     in range in this iteration anyway. A group living only in [Where] arms, which C_syntax renders
     under their conditions, stays where it is. *)
  let unconditional =
    List.concat_map stmts ~f:(function
      | Set { llsc; _ } | Set_local (_, llsc) | Set_from_vec { arg = llsc, _; _ } ->
          unconditional_scope_ids_in_scalar llsc
      | _ -> [])
  in
  (* Keep only groups with 2+ members *)
  let shared_groups =
    List.filter_map !groups ~f:(fun (scalar, id, indices, all_ids) ->
        let indices = List.dedup_and_sort indices ~compare:Int.compare in
        if
          List.length indices >= 2
          && List.exists all_ids ~f:(fun id -> List.mem unconditional id ~equal:equal_scope_id)
        then Some (scalar, id, indices, all_ids)
        else None)
  in
  if List.is_empty shared_groups then stmts
  else
    (* Step 3: Safety check + rewrite *)
    let stmts = Array.of_list stmts in
    let insertions : (int * t list) list ref = ref [] in
    List.iter shared_groups ~f:(fun (target_scalar, canonical_id, user_indices, all_ids) ->
        let first_user = List.hd_exn user_indices in
        let last_user = List.last_exn user_indices in
        (* Collect reads of the Local_scope body -- tensor nodes AND scope locals. Both are inputs
           to the body, so a write to either between the hoist point and a later user would make
           that user read a stale value (gh-ocannl-584 review round 2: the pipeline does produce
           bodies reading a local declared outside them, e.g. layer_norm_divided_mean, via
           [eliminate_common_subexpressions] and this pass's own [Get_local] rewrites). *)
        let body_reads, body_local_reads =
          match target_scalar with
          | Local_scope { body; _ } -> scope_body_inputs body
          | _ -> (Set.empty (module Tn), [])
        in
        (* Check for writes between first_user and last_user that could invalidate hoisting. Include
           writes from ALL statements (including user statements) from first_user up to but not
           including last_user. User statements perform tensor writes after evaluating their
           Local_scope, so earlier users' writes can affect what later users would read. *)
        (* gh-ocannl-584 review round 3: the pass guards its OWN precondition rather than trusting a
           gate at every door into it. This is the one pass that can move an effect out of a
           [Local_scope] -- lifting the body to a top-level [Declare_local] + body -- so an impure
           body reaching it would be laundered into a shape the codegen gate no longer recognizes,
           and the routine would compile silently changed (the write executing once ahead of the
           first user instead of once per user). Declining to hoist leaves the impure body inside
           its scope, where the exit gate refuses it: the program is REJECTED, never rewritten. This
           keeps the raw [analyze_proc] / [specialize_proc] probes usable on out-of-contract IR,
           which is why they do not validate. *)
        let pure_body = Option.is_none (scope_purity_violation_scalar target_scalar) in
        let safe =
          List.for_all (List.range first_user last_user) ~f:(fun i ->
              match statement_changes stmts.(i) with
              | None -> false
              | Some (writes, local_writes) ->
                  Set.is_empty (Set.inter body_reads writes)
                  && not
                       (List.exists local_writes ~f:(fun w ->
                            List.mem body_local_reads w ~equal:equal_scope_id)))
        in
        if safe && pure_body then (
          (* Extract body from canonical Local_scope *)
          let body =
            match target_scalar with Local_scope { body; _ } -> body | _ -> assert false
          in
          (* Replace all occurrences in all user statements, also remapping stale Get_local
             references that were created by intra-statement CSE pointing at Local_scope nodes that
             are now being hoisted away. *)
          List.iter user_indices ~f:(fun idx ->
              stmts.(idx) <-
                replace_local_scope_in_stmt ~target:target_scalar ~replacement:canonical_id
                  ~stale_ids:all_ids stmts.(idx));
          (* Record insertion: Declare_local + body before first user *)
          let needs_init = reads_scope_before_set canonical_id body in
          insertions :=
            (first_user, [ Declare_local { id = canonical_id; needs_init }; body ]) :: !insertions));
    (* Apply insertions (sorted by position, last first to preserve indices) *)
    let insertions = List.sort !insertions ~compare:(fun (a, _) (b, _) -> Int.descending a b) in
    let result = Array.to_list stmts in
    let result =
      List.fold insertions ~init:result ~f:(fun acc (pos, prefix) ->
          let before = List.take acc pos in
          let after = List.drop acc pos in
          before @ prefix @ after)
    in
    result

let hoist_cross_statement_cse llc =
  let rec loop_proc (llc : t) : t =
    match llc with
    | Seq _ ->
        let stmts = flat_lines [ llc ] in
        let stmts = List.map stmts ~f:loop_proc in
        hoist_shared_locals stmts |> unflat_lines
    (* gh-ocannl-696: hoisting within a scan body is the per-iteration case of the loop-body one;
       the rotation assigns the carried [prev]s after every body statement, so no statement of the
       body can be lifted across such a write. *)
    | For_loop _ | Scan_loop _ -> map_stmt_bodies ~stmt:loop_proc llc
    (* Never a guarded body (guard-relative simplification relies on it), a tile's fallback, or a
       scope body inside a scalar. *)
    | If _ | Tile_mma _ | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Set _
    | Set_dynamic _ | Set_from_vec _ | Set_local _ | Declare_local _ | Workgroup_barrier ->
        llc
  in
  loop_proc llc

module For_low_level = struct
  let cse_equal_scalar = cse_equal_scalar
end
