open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir

(* gh-ocannl-2196: where one evaluation reads a contributor -- the index expression of a [Get], or a
   gather's static indices with its spliced value. Two equal keys are one cell, so one setter. *)
module Read_site = struct
  module T = struct
    type direct =
      | Static of Indexing.Index_vec.t
      | Gather of { idcs : Indexing.Index_vec.t; dyn_axis : int; dyn_value : scalar_arg }
    [@@deriving compare, sexp_of]

    type t = Direct of direct | Iterated of direct [@@deriving compare]

    (* A direct site prints as its bare payload, as before [Direct] existed: traced records print
       [read_charge.sites], and the split is a typing move, not a format change. *)
    let sexp_of_t = function
      | Direct d -> sexp_of_direct d
      | Iterated d -> Sexp.List [ Sexp.Atom "Iterated"; sexp_of_direct d ]
  end

  include T
  include Comparator.Make (T)
end

(* Shared by [eval_reads_traversal] and [iter_buffer_accesses]. *)
let direct_read : scalar_t -> (Tn.t * Indexing.Index_vec.t * Read_site.direct) option = function
  | Get (tn, idcs) -> Some (tn, idcs, Read_site.Static idcs)
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      Some (tn, idcs, Read_site.Gather { idcs; dyn_axis; dyn_value })
  | Get_merge_buffer _ | Get_local _ | Local_scope _ | Round_read _ | Ternop _ | Binop _ | Unop _
  | Constant _ | Constant_bits _ | Embed_index _ ->
      None

let axis_index_mentions_symbol = Indexing.axis_index_mentions_symbol

let rec scalar_mentions_symbol (s : Indexing.symbol) (llsc : scalar_t) : bool =
  exists_scalar_children ~stmt:(proc_mentions_symbol s) ~scalar:(scalar_mentions_symbol s)
    ~idx:(axis_index_mentions_symbol s) llsc

and proc_mentions_symbol (s : Indexing.symbol) (llc : t) : bool =
  match llc with
  | Tile_mma { lane; _ } when Indexing.equal_symbol s lane -> true
  | _ ->
      exists_stmt_children ~stmt:(proc_mentions_symbol s) ~scalar:(scalar_mentions_symbol s)
        ~idx:(axis_index_mentions_symbol s) llc

let checked_loop_width lo hi =
  Option.bind (Indexing.Checked.Int.sub hi lo) ~f:(Indexing.Checked.Int.add 1)

let loop_trip_count lo hi = if hi < lo then Some 0 else checked_loop_width lo hi

let loop_trip_count_exn lo hi =
  match loop_trip_count lo hi with
  | Some n -> n
  | None -> invalid_arg "loop trip count exceeds the integer range"

(* The alpha-equivalence comparators of {!cse_equal_scalar} (documented there), over one set of
   renaming maps: a fresh call compares one pair of trees. Shared with the stored-template
   supersession of {!Ll_capture.For_low_level.check_and_store_virtual} (gh-ocannl-1653), which
   compares statements. *)
let alpha_comparators () =
  (* The renaming maps must be partial bijections, not just functions: alpha-equivalence requires an
     injective correspondence between bound variables. We therefore keep a reverse map alongside
     each forward map and reject when a target is already claimed by a different source (Bug 1: a
     forward-only map judged [t[i;j]] equal to [t[i;i]]). Renamings are registered ONLY at binder
     sites ([For_loop] indices; [Local_scope] / [Declare_local] scope ids); use sites look the
     mapping up and fall back to requiring exact equality for unmapped (free) names (Bug 2 -- the
     stale-local bug above). The maps are persistent for the whole comparison (no scope push/pop on
     entering binders): [Indexing.get_symbol] and [get_scope] are global counters, so symbols and
     scope ids are globally unique and no binder shadows another within a single tree. If the IR
     ever starts reusing symbol/scope ids, this assumption breaks and the maps would need
     scoping. *)
  let scope_renaming = Hashtbl.create (module Int) in
  let scope_renaming_rev = Hashtbl.create (module Int) in
  let sym_renaming = Hashtbl.create (module Indexing.Symbol) in
  let sym_renaming_rev = Hashtbl.create (module Indexing.Symbol) in
  let ids_bind (id1 : scope_id) (id2 : scope_id) =
    Tn.equal id1.tn id2.tn
    &&
    match
      (Hashtbl.find scope_renaming id1.scope_id, Hashtbl.find scope_renaming_rev id2.scope_id)
    with
    | Some mapped, _ -> Int.equal mapped id2.scope_id
    | None, Some _ -> false (* id2 already claimed by a different source scope id *)
    | None, None ->
        Hashtbl.set scope_renaming ~key:id1.scope_id ~data:id2.scope_id;
        Hashtbl.set scope_renaming_rev ~key:id2.scope_id ~data:id1.scope_id;
        true
  in
  let ids_equal (id1 : scope_id) (id2 : scope_id) =
    Tn.equal id1.tn id2.tn
    &&
    match Hashtbl.find scope_renaming id1.scope_id with
    | Some mapped -> Int.equal mapped id2.scope_id
    | None ->
        (* Free scope id: no renaming -- requires the identical id, which must not be claimed as a
           bound id of the other tree. *)
        (not (Hashtbl.mem scope_renaming_rev id2.scope_id)) && Int.equal id1.scope_id id2.scope_id
  in
  let sym_bind (s1 : Indexing.symbol) (s2 : Indexing.symbol) =
    match (Hashtbl.find sym_renaming s1, Hashtbl.find sym_renaming_rev s2) with
    | Some mapped, _ -> Indexing.equal_symbol mapped s2
    | None, Some _ -> false (* s2 already claimed by a different source symbol *)
    | None, None ->
        Hashtbl.set sym_renaming ~key:s1 ~data:s2;
        Hashtbl.set sym_renaming_rev ~key:s2 ~data:s1;
        true
  in
  let sym_equal (s1 : Indexing.symbol) (s2 : Indexing.symbol) =
    match Hashtbl.find sym_renaming s1 with
    | Some mapped -> Indexing.equal_symbol mapped s2
    | None ->
        (* Free symbol (bound outside the compared trees, e.g. an enclosing loop iterator): no
           renaming -- requires the identical symbol, not claimed as a bound symbol of the other
           tree. *)
        (not (Hashtbl.mem sym_renaming_rev s2)) && Indexing.equal_symbol s1 s2
  in
  (* [orig_indices] carry call-site metadata, not value semantics: [inline_computation] already
     substituted the call indices into the body, so body equality (with free symbols exact) alone
     guarantees value equality. Free symbols in [orig_indices] therefore keep the legacy bijective
     renaming -- consistently-renamed call sites of a producer whose body ignores an index (e.g. a
     broadcast) still merge -- in maps of their own, so an orig-position renaming never justifies
     renaming a free symbol inside a body. Bound symbols still follow the binder map. *)
  let orig_sym_renaming = Hashtbl.create (module Indexing.Symbol) in
  let orig_sym_renaming_rev = Hashtbl.create (module Indexing.Symbol) in
  let orig_sym_equal (s1 : Indexing.symbol) (s2 : Indexing.symbol) =
    match Hashtbl.find sym_renaming s1 with
    | Some mapped -> Indexing.equal_symbol mapped s2
    | None -> (
        (not (Hashtbl.mem sym_renaming_rev s2))
        &&
        match (Hashtbl.find orig_sym_renaming s1, Hashtbl.find orig_sym_renaming_rev s2) with
        | Some mapped, _ -> Indexing.equal_symbol mapped s2
        | None, Some _ -> false (* s2 already claimed by a different source symbol *)
        | None, None ->
            Hashtbl.set orig_sym_renaming ~key:s1 ~data:s2;
            Hashtbl.set orig_sym_renaming_rev ~key:s2 ~data:s1;
            true)
  in
  let idx_equal_gen sym_equal (i1 : Indexing.axis_index) (i2 : Indexing.axis_index) =
    match (i1, i2) with
    | Indexing.Iterator s1, Indexing.Iterator s2 -> sym_equal s1 s2
    | Fixed_idx n1, Fixed_idx n2 -> Int.equal n1 n2
    | Sub_axis, Sub_axis -> true
    | Affine { symbols = syms1; offset = o1 }, Affine { symbols = syms2; offset = o2 } ->
        Int.equal o1 o2
        && List.equal (fun (c1, s1) (c2, s2) -> Int.equal c1 c2 && sym_equal s1 s2) syms1 syms2
    | Concat ss1, Concat ss2 -> List.equal sym_equal ss1 ss2
    | _ -> false
  in
  let idx_equal = idx_equal_gen sym_equal in
  let orig_idx_equal = idx_equal_gen orig_sym_equal in
  let rec equal_t (a : t) (b : t) : bool =
    match (a, b) with
    | Noop, Noop -> true
    | Comment s1, Comment s2 -> String.equal s1 s2
    | Seq (a1, a2), Seq (b1, b2) -> equal_t a1 b1 && equal_t a2 b2
    | ( For_loop { index = i1; from_ = f1; to_ = t1; body = bd1; axis = ax1 },
        For_loop { index = i2; from_ = f2; to_ = t2; body = bd2; axis = ax2 } ) ->
        Int.equal f1 f2 && Int.equal t1 t2 && equal_axis_type ax1 ax2 && sym_bind i1 i2
        && equal_t bd1 bd2
    | Zero_out tn1, Zero_out tn2 -> Tn.equal tn1 tn2
    | Set { tn = tn1; idcs = i1; llsc = s1; _ }, Set { tn = tn2; idcs = i2; llsc = s2; _ } ->
        Tn.equal tn1 tn2 && Indexing.Index_vec.equal_by idx_equal i1 i2 && equal_scalar s1 s2
    | Set_local (id1, s1), Set_local (id2, s2) -> ids_equal id1 id2 && equal_scalar s1 s2
    | Declare_local { id = id1; _ }, Declare_local { id = id2; _ } -> ids_bind id1 id2
    (* Conservative: computations containing barriers are never judged alpha-equivalent --
       deduplicating them would delete a synchronization point. *)
    | Workgroup_barrier, _ -> false
    (* Conservative in v1: guarded statements are not deduplicated. *)
    | If _, _ -> false
    | _ -> false
  and equal_scalar (a : scalar_t) (b : scalar_t) : bool =
    match (a, b) with
    | ( Local_scope { id = id1; body = b1; orig_indices = oi1; mint = m1 },
        Local_scope { id = id2; body = b2; orig_indices = oi2; mint = m2 } ) ->
        (* Record the binder mapping through the checked path (Bug 3) before comparing the body, so
           the binder and its nested [Set_local] / [Get_local] uses all agree via [ids_equal]. *)
        equal_scope_mint m1 m2 && ids_bind id1 id2
        && Indexing.Index_vec.equal_by orig_idx_equal oi1 oi2
        && equal_t b1 b2
    | Get_local id1, Get_local id2 -> ids_equal id1 id2
    | Get (tn1, i1), Get (tn2, i2) ->
        Tn.equal tn1 tn2 && Indexing.Index_vec.equal_by idx_equal i1 i2
    | ( Get_dynamic { tn = tn1; idcs = i1; dyn_axis = da1; dyn_value = v1 },
        Get_dynamic { tn = tn2; idcs = i2; dyn_axis = da2; dyn_value = v2 } ) ->
        Tn.equal tn1 tn2 && Int.equal da1 da2
        && Indexing.Index_vec.equal_by idx_equal i1 i2
        && equal_arg v1 v2
    | Get_merge_buffer (tn1, i1), Get_merge_buffer (tn2, i2) ->
        Tn.equal tn1 tn2 && Indexing.Index_vec.equal_by idx_equal i1 i2
    | Round_read (r1, p1), Round_read (r2, p2) ->
        Ops.equal_prec p1 p2 && equal_scalar (scalar_of_read r1) (scalar_of_read r2)
    | Ternop (op1, a1, a2, a3), Ternop (op2, b1, b2, b3) ->
        Ops.equal_ternop op1 op2 && equal_arg a1 b1 && equal_arg a2 b2 && equal_arg a3 b3
    | Binop (op1, a1, a2), Binop (op2, b1, b2) ->
        Ops.equal_binop op1 op2 && equal_arg a1 b1 && equal_arg a2 b2
    | Unop (op1, a1), Unop (op2, b1) -> Ops.equal_unop op1 op2 && equal_arg a1 b1
    | Constant c1, Constant c2 -> Float.equal c1 c2
    | Constant_bits i1, Constant_bits i2 -> Int64.equal i1 i2
    | Embed_index idx1, Embed_index idx2 -> idx_equal idx1 idx2
    | _ -> false
  and equal_arg ((s1, p1) : scalar_arg) ((s2, p2) : scalar_arg) : bool =
    Ops.equal_prec p1 p2 && equal_scalar s1 s2
  in
  (equal_t, equal_scalar, idx_equal)

(* Loop symbols a scalar expression's value depends on, syntactically, resolving scalar scope-locals
   through [locals] — accumulated per-scope-id assignment symbols (see {!scope_value_syms}). *)
let scalar_value_syms ~(locals : (int, Indexing.symbol list) Hashtbl.t) (llsc : scalar_t) :
    Indexing.symbol list =
  let idx_syms acc idx = List.rev_append (Indexing.symbols_of_index idx) acc in
  let rec scalar acc (sc : scalar_t) =
    match sc with
    | Local_scope { body; _ } -> body_acc acc body
    | Get_local id ->
        List.rev_append (Hashtbl.find locals id.scope_id |> Option.value ~default:[]) acc
    | Get_merge_buffer _ -> acc
    (* The dead operand of a projection is never evaluated (codegen renders only the used one). *)
    | Binop (Ops.Arg1, (a, _), _) -> scalar acc a
    | Binop (Ops.Arg2, _, (b, _)) -> scalar acc b
    | _ -> fold_scalar_children ~stmt:body_acc ~scalar ~idx:idx_syms ~init:acc sc
  and body_acc acc (llc : t) = fold_stmt_children ~stmt:body_acc ~scalar ~init:acc llc in
  List.rev (scalar [] llsc)

(* Fixpoint over statement-level [Set_local]s; [local_scopes = Skip] leaves scope-internal flow to
   [scalar_value_syms]. *)
let scope_value_syms (llc : t) : (int, Indexing.symbol list) Hashtbl.t =
  let locals = Hashtbl.create (module Int) in
  let changed = ref true in
  let record id llsc =
    let s = scalar_value_syms ~locals llsc in
    let old = Hashtbl.find locals id.scope_id |> Option.value ~default:[] in
    let merged = List.dedup_and_sort ~compare:Indexing.compare_symbol (s @ old) in
    if List.length merged > List.length old then (
      Hashtbl.set locals ~key:id.scope_id ~data:merged;
      changed := true)
  in
  let open Access_fold in
  let policy =
    {
      discarded_operands = Visit;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Skip;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ () stmt ->
          (match stmt with Set_local (id, llsc) -> record id llsc | _ -> ());
          Continue ());
    }
  in
  while !changed do
    changed := false;
    fold ~policy ~hooks ~init:() llc
  done;
  locals

(* gh-ocannl-1244: the write map a read of a [Set]-family right-hand side records as its
   [a_stmt_write] — the position the read-modify-write exemption ({!rmw_exempt}) compares it with. A
   dynamic slot ([Get_dynamic]'s / [Set_dynamic]'s [dyn_axis]) holds a [Fixed_idx 0] placeholder,
   not a position, so the two maps are comparable only when the dynamic coordinates agree: both
   static, or both dynamic along the same axis with structurally equal runtime values (the
   embedding-gradient accumulation [g[?(id); e] := g[?(id); e] + ...]). Otherwise the read is at no
   position the statement's write is known to share — a gather [tbl[?; e]] inside [Set tbl[0; e]]
   can name any row, a static [tbl[0; e]] inside a scatter [tbl[?; e]] need not be the scattered row
   — and it records none. *)
let stmt_write_for_read ?(stmt_write : (Indexing.Index_vec.t * (int * scalar_arg) option) option)
    (read_dyn : (int * scalar_arg) option) : Indexing.Index_vec.t option =
  Option.bind stmt_write ~f:(fun (map, write_dyn) ->
      match (write_dyn, read_dyn) with
      | None, None -> Some map
      | Some (w_axis, w_value), Some (r_axis, r_value)
        when w_axis = r_axis && equal_scalar_arg w_value r_value ->
          Some map
      | _ -> None)

let affine_relations (llc : t) : Tn.t Affine.access list * Tn.t Affine.statement_effect list =
  let affine_local (id : scope_id) = { Affine.local_tn = id.tn; local_id = id.scope_id } in
  let rec reads_tn uid (llsc : scalar_t) =
    match llsc with
    | Get (tn, _) -> tn.Tn.uid = uid
    | Get_dynamic { tn; _ } when tn.Tn.uid = uid -> true
    | Binop (op, (a, _), (b, _)) -> (
        (* The dead operand of a projection is never evaluated (codegen renders only the used one),
           per {!Ops.binop_conditionality}. A gated operand can still evaluate, so it counts. *)
        match Ops.binop_conditionality op with
        | Ops.Only_first -> reads_tn uid a
        | Ops.Only_second -> reads_tn uid b
        | Ops.Both_operands | Ops.Gated_second -> reads_tn uid a || reads_tn uid b)
    | _ -> exists_scalar_children ~stmt:(body_reads uid) ~scalar:(reads_tn uid) llsc
  and body_reads uid (llc : t) =
    exists_stmt_children ~stmt:(body_reads uid) ~scalar:(reads_tn uid) llc
  in
  let acc = ref [] in
  let effs = ref [] in
  let add_effect ~loops ~path ~guarded ?(gated = false) kind =
    effs :=
      {
        Affine.e_kind = kind;
        e_loops = loops;
        e_guarded = guarded;
        e_gated = gated;
        e_path = List.rev path;
      }
      :: !effs
  in
  let add ~loops ~path ~guarded ?(gated = false) ?dyn_axis ?(whole = false) ?(vec_len = 0)
      ?(rmw = false) ?(val_syms = []) ?stmt_write ~write tn map =
    acc :=
      {
        Affine.a_tn = tn;
        a_map = map;
        a_write = write;
        a_dyn_axis = dyn_axis;
        a_whole = whole;
        a_vec_last = vec_len > 0;
        a_vec_len = vec_len;
        a_guarded = guarded;
        a_gated = gated;
        a_rmw = rmw;
        a_val_syms = val_syms;
        a_stmt_write = stmt_write;
        a_loops = loops;
        a_path = List.rev path;
      }
      :: !acc
  in
  let local_syms = lazy (scope_value_syms llc) in
  let scalar_syms llsc = scalar_value_syms ~locals:(Lazy.force local_syms) llsc in
  (* [stmt_write] threads the enclosing [Set]-family statement's write map through its right-hand
     side, and only there: [If] conditions and [Set_local] pass [None], and a [Local_scope] body's
     statements establish their own (its reads are subordinate to the inner setters, not to the
     statement the scope is inlined into). It travels with the write's dynamic coordinate
     ([Set_dynamic]'s axis and value; [None] for a static write), because a dynamic slot of either
     map holds a placeholder, not a position: a read records the write map ([a_stmt_write]) only
     when its own dynamic coordinate agrees with the write's ({!stmt_write_for_read},
     gh-ocannl-1244). *)
  let rec code ?(arm = false) ~loops ~path ~guarded (llc : t) =
    (* gh-561: paths gain an intra-statement component at each statement the traversal descends into
       — [Cond]/[Body] for [If], [Rhs]/[Write] for the [Set] family — so lexicographic path order is
       program order within a statement too: a guarded body's write no longer shares its condition's
       path, and a statement's write orders after its right-hand side (including [Local_scope]
       bodies inlined there, which used to need a prefix-exclusion rule in
       [Affine.read_covered_before]). Each statement's scalar tree carries an evaluation-position
       counter ([arg_c], shared across [Set_dynamic]'s dynamic index and value): every [Local_scope]
       occurrence extends the path with a distinct [Arg] component, so sibling scope bodies inlined
       into one statement never interleave their interior components — and [path_before]
       deliberately does not order across sibling [Arg]s. *)
    let arg_c = ref 0 in
    let stmt_effect kind = add_effect ~loops ~path:(Affine.Write :: path) ~guarded kind in
    match llc with
    | Noop | Comment _ -> ()
    | Staged_compilation _ -> stmt_effect Affine.Staged
    | Workgroup_barrier -> stmt_effect Affine.Barrier
    | Declare_local { id; _ } -> stmt_effect (Affine.Local_declare (affine_local id))
    | Seq _ ->
        List.iteri (flat_lines [ llc ]) ~f:(fun k stmt ->
            code ~arm ~loops ~path:(Affine.Stmt k :: path) ~guarded stmt)
    | For_loop { index; from_; to_; body; _ } ->
        code ~arm ~loops:(Affine.Loop_chain.enter_exn loops index (from_, to_)) ~path ~guarded body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        (* gh-ocannl-696: the carried declarations and inits are statement [0] of the construct (for
           each carried entry: [Declare_local prev], [Declare_local next], [Set_local (prev, init)],
           gh-ocannl-2872), and the body is statement [1] -- so every declaration and init read
           orders before every body access, and the scan index bounds the body like a loop index.
           gh-ocannl-1016: the carried state's rotations are statement [2], one [Set_local]-shaped
           position each, run per iteration (under the scan index). *)
        List.iteri carried ~f:(fun j c ->
            let base = Affine.Stmt j :: Affine.Stmt 0 :: path in
            add_effect ~loops
              ~path:(Affine.Write :: Affine.Stmt 0 :: base)
              ~guarded
              (Affine.Local_declare (affine_local c.prev));
            add_effect ~loops
              ~path:(Affine.Write :: Affine.Stmt 1 :: base)
              ~guarded
              (Affine.Local_declare (affine_local c.next));
            let init_path = Affine.Stmt 2 :: base in
            scalar ~loops ~path:(Affine.Rhs :: init_path) ~guarded ~gated:arm ~arm ~arg_c
              ?stmt_write:None c.init;
            add_effect ~loops ~path:(Affine.Write :: init_path) ~guarded
              (Affine.Local_write (affine_local c.prev)));
        let loops = Affine.Loop_chain.enter_exn loops index (from_, to_) in
        code ~arm ~loops ~path:(Affine.Stmt 1 :: path) ~guarded body;
        List.iteri carried ~f:(fun j c ->
            let path = Affine.Stmt j :: Affine.Stmt 2 :: path in
            add_effect ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm
              (Affine.Local_read (affine_local c.next));
            add_effect ~loops ~path:(Affine.Write :: path) ~guarded
              (Affine.Local_write (affine_local c.prev)))
    | If { cond = c, _; body } ->
        scalar ~loops ~path:(Affine.Cond :: path) ~guarded ~gated:arm ~arm ~arg_c ?stmt_write:None c;
        code ~arm ~loops ~path:(Affine.Body :: path) ~guarded:true body
    | Zero_out tn ->
        add ~loops ~path:(Affine.Write :: path) ~guarded ~whole:true ~write:true tn
          Indexing.Index_vec.empty
    | Set { tn; idcs; llsc; _ } ->
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c
          ~stmt_write:(idcs, None) llsc;
        add ~loops ~path:(Affine.Write :: path) ~guarded ~rmw:(reads_tn tn.Tn.uid llsc)
          ~val_syms:(scalar_syms llsc) ~write:true tn idcs
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value = (v, _) as dyn_value; llsc; _ } ->
        let stmt_write = (idcs, Some (dyn_axis, dyn_value)) in
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c ~stmt_write v;
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c ~stmt_write llsc;
        add ~loops ~path:(Affine.Write :: path) ~guarded ~dyn_axis
          ~rmw:(reads_tn tn.Tn.uid llsc || reads_tn tn.Tn.uid v)
          ~val_syms:(scalar_syms v @ scalar_syms llsc)
          ~write:true tn idcs
    | Set_from_vec { tn; idcs; length; arg = a, _; _ } ->
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c
          ~stmt_write:(idcs, None) a;
        add ~loops ~path:(Affine.Write :: path) ~guarded ~vec_len:length ~rmw:(reads_tn tn.Tn.uid a)
          ~val_syms:(scalar_syms a) ~write:true tn idcs
    | Set_local (id, llsc) ->
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c ?stmt_write:None
          llsc;
        stmt_effect (Affine.Local_write (affine_local id))
    | Tile_mma { fallback; _ } ->
        code ~arm ~loops ~path ~guarded fallback;
        stmt_effect Affine.Mma
  (* Thread [gated] and [arm] separately so descending into a [Local_scope] body resets [gated] to
     [arm] while leaving [arm] sticky across nested expressions. *)
  and scalar ?(arm = false) ~loops ~path ~guarded ~gated ~arg_c ?stmt_write (llsc : scalar_t) =
    let operand kind sub =
      match kind with
      | `Always -> scalar ~arm ~loops ~path ~guarded ~gated ~arg_c ?stmt_write sub
      | `Gated -> scalar ~arm ~loops ~path ~guarded ~gated:true ~arg_c ?stmt_write sub
      | `Arm -> scalar ~arm:true ~loops ~path ~guarded ~gated:true ~arg_c ?stmt_write sub
      | `Discarded -> ()
    in
    match llsc with
    | Local_scope { id; body; _ } ->
        let k = !arg_c in
        Int.incr arg_c;
        let path = Affine.Arg k :: path in
        add_effect ~loops ~path ~guarded Affine.Scope_body;
        add_effect ~loops ~path ~guarded (Affine.Local_declare (affine_local id));
        code ~arm ~loops ~path ~guarded body
    | Get_merge_buffer (tn, _) -> add_effect ~loops ~path ~guarded ~gated (Affine.Merge_read tn)
    | Get_local id -> add_effect ~loops ~path ~guarded ~gated (Affine.Local_read (affine_local id))
    | Constant _ | Constant_bits _ | Embed_index _ -> ()
    | Get (tn, idcs) ->
        add ~loops ~path ~guarded ~gated
          ?stmt_write:(stmt_write_for_read ?stmt_write None)
          ~write:false tn idcs
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value = (v, _) as dyn_value; _ } ->
        add ~loops ~path ~guarded ~gated ~dyn_axis
          ?stmt_write:(stmt_write_for_read ?stmt_write (Some (dyn_axis, dyn_value)))
          ~write:false tn idcs;
        operand `Always v
    | Ternop (op, (a, _), (b, _), (c, _)) ->
        let arms =
          match Ops.ternop_conditionality op with
          | Ops.All_three -> `Always
          | Ops.Cond_and_one_arm -> `Arm
        in
        operand `Always a;
        operand arms b;
        operand arms c
    | Binop (op, (a, _), (b, _)) -> (
        (* The dead operand of a projection is never evaluated (codegen renders only the used one),
           so it contributes no access; a gated operand can evaluate, and these accesses are the
           guards-taken upper bound, marked [a_gated] — both per {!Ops.binop_conditionality}. *)
        match Ops.binop_conditionality op with
        | Ops.Only_first -> operand `Always a
        | Ops.Only_second -> operand `Always b
        | Ops.Both_operands ->
            operand `Always a;
            operand `Always b
        | Ops.Gated_second ->
            operand `Always a;
            operand `Gated b)
    | Round_read (r, _) -> operand `Always (scalar_of_read r)
    | Unop (_, (a, _)) -> operand `Always a
  in
  code ~loops:Affine.Loop_chain.empty ~path:[] ~guarded:false llc;
  (List.rev !acc, List.rev !effs)

type local_binders = Indexing.Symbol.t Hash_set.t Hashtbl.M(Scope_id).t

let local_binders_of_effects (effects : Tn.t Affine.statement_effect list) : local_binders =
  let tbl = Hashtbl.create (module Scope_id) in
  List.iter effects ~f:(fun (e : _ Affine.statement_effect) ->
      match e.Affine.e_kind with
      | Affine.Local_declare { local_tn; local_id } ->
          let id = { tn = local_tn; scope_id = local_id } in
          let syms =
            Hashtbl.find_or_add tbl id ~default:(fun () -> Hash_set.create (module Indexing.Symbol))
          in
          List.iter (Affine.Loop_chain.to_alist e.Affine.e_loops) ~f:(fun (sym, _) ->
              Hash_set.add syms sym)
      | Affine.Local_write _ | Affine.Local_read _ | Affine.Scope_body | Affine.Merge_read _
      | Affine.Barrier | Affine.Staged | Affine.Mma ->
          ());
  tbl

let local_bound_in_loop (binders : local_binders) ~(loop_index : Indexing.symbol) (id : scope_id) :
    bool =
  match Hashtbl.find binders id with Some syms -> Hash_set.mem syms loop_index | None -> false

let affine_accesses (llc : t) : Tn.t Affine.access list = fst (affine_relations llc)

(* Whether the computation stored for [self] would replay a merge-buffer read when inlined: a
   shared-loop stored body carries SIBLING setters that [inline_computation] filters out, so only
   [self]'s own setters' right-hand sides (and shared control scalars — [If] conditions — which
   inlining keeps) can taint (review round 6). The body is the one [check_and_store_virtual] stored,
   with the operands that never evaluate elided there (gh-ocannl-625), so a merge read in an arm its
   condition never selects is gone before this scan, and before [record_spliced_reads] walks its
   instantiation. *)
let computation_reads_merge ~self code =
  (* gh-ocannl-1016: a query over the body's relations — a live merge-buffer read that no sibling
     setter's statement encloses ({!Affine.within_statement}: its right-hand side, [Local_scope]
     bodies inlined there included). *)
  let accs, effs = affine_relations code in
  let sibling_writes =
    List.filter_map accs ~f:(fun (a : _ Affine.access) ->
        Option.some_if (a.a_write && (not a.a_whole) && not (Tn.equal a.a_tn self)) a.a_path)
  in
  List.exists effs ~f:(fun (e : _ Affine.statement_effect) ->
      match e.e_kind with
      | Affine.Merge_read _ ->
          Affine.loops_live e.e_loops
          && not
               (List.exists sibling_writes ~f:(fun write -> Affine.within_statement ~write e.e_path))
      | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Scope_body
      | Affine.Barrier | Affine.Staged | Affine.Mma ->
          false)

(* gh-466, gh-ocannl-2827: the one owner of "does this code read or write [tn]", descending into
   [Local_scope] bodies and [Get_dynamic] index values. [merge_buffer]: whether a merge-buffer read
   counts, which names [tn] but reads a separate staging buffer, not [tn]'s own cells. *)
let rec scalar_mentions_tn ~merge_buffer (tn : Tn.t) (llsc : scalar_t) : bool =
  match llsc with
  | Get (g, _) -> Tn.equal g tn
  | Get_merge_buffer (g, _) -> merge_buffer && Tn.equal g tn
  | Get_dynamic { tn = g; _ } when Tn.equal g tn -> true
  | _ ->
      exists_scalar_children
        ~stmt:(code_mentions_tn ~merge_buffer tn)
        ~scalar:(scalar_mentions_tn ~merge_buffer tn)
        llsc

and code_mentions_tn ~merge_buffer (tn : Tn.t) (llc : t) : bool =
  match llc with
  | Zero_out g -> Tn.equal g tn
  | (Set { tn = g; _ } | Set_dynamic { tn = g; _ } | Set_from_vec { tn = g; _ }) when Tn.equal g tn
    ->
      true
  | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; _ }
    when Tn.equal d_tn tn || Tn.equal a_tn tn || Tn.equal b_tn tn ->
      true
  | _ ->
      exists_stmt_children
        ~stmt:(code_mentions_tn ~merge_buffer tn)
        ~scalar:(scalar_mentions_tn ~merge_buffer tn)
        llc

(* Whether a scalar reads the scope local [id], descending into nested scope bodies — certifies that
   an update's contribution or unwrapped selector index is free of the local it updates (the
   scope-local counterpart of {!scalar_mentions_tn} [~merge_buffer:false]). *)
let rec scalar_reads_scope ~id (s : scalar_t) =
  match s with
  | Get_local id' -> Scope_id.equal id id'
  | _ -> exists_scalar_children ~stmt:(code_reads_scope ~id) ~scalar:(scalar_reads_scope ~id) s

and code_reads_scope ~id (llc : t) =
  match llc with
  | Scan_loop { carried; _ } when List.exists carried ~f:(fun c -> Scope_id.equal id c.next) -> true
  (* [exists_stmt_children] enters [Tile_mma]'s [fallback]: that is what a backend without an MMA
     hook executes, so a local it reads is read. *)
  | _ -> exists_stmt_children ~stmt:(code_reads_scope ~id) ~scalar:(scalar_reads_scope ~id) llc

let reads_scope_before_set (target : scope_id) (body : t) : bool =
  let rec scalar_has_read (llsc : scalar_t) : bool =
    match llsc with
    | Get_local id -> equal_scope_id id target
    | _ -> exists_scalar_children ~stmt:proc_has_read ~scalar:scalar_has_read llsc
  and proc_has_read (llc : t) : bool =
    exists_stmt_children ~stmt:proc_has_read ~scalar:scalar_has_read llc
  in
  (* Three-valued scan: Read (found a get before first definite set), Written (found a definite set
     before any get), Neither. *)
  let rec scan (llc : t) : [ `Read | `Written | `Neither ] =
    match llc with
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier ->
        `Neither
    | Set { llsc; _ } -> if scalar_has_read llsc then `Read else `Neither
    | Set_dynamic { dyn_value = v, _; llsc; _ } ->
        if scalar_has_read v || scalar_has_read llsc then `Read else `Neither
    | Set_from_vec { arg = s, _; _ } -> if scalar_has_read s then `Read else `Neither
    | Set_local (id, llsc) ->
        if scalar_has_read llsc then `Read
        else if equal_scope_id id target then `Written
        else `Neither
    | Tile_mma { fallback; _ } -> if proc_has_read fallback then `Read else `Neither
    | Seq (a, b) -> (
        match scan a with `Read -> `Read | `Written -> `Written | `Neither -> scan b)
    | For_loop { body; from_; to_; _ } -> (
        match scan body with
        | `Read -> `Read
        | `Written -> if from_ <= to_ then `Written else `Neither
        | `Neither -> `Neither)
    | Scan_loop { carried; body; from_; to_; _ } -> (
        if List.exists carried ~f:(fun c -> scalar_has_read c.init) then `Read
        else
          match scan body with
          | `Read -> `Read
          | `Written -> if from_ <= to_ then `Written else `Neither
          | `Neither -> `Neither)
    | If { cond = c, _; body } -> (
        if
          (* A guarded write is never a definite write. *)
          scalar_has_read c
        then `Read
        else match scan body with `Read -> `Read | `Written | `Neither -> `Neither)
  in
  match scan body with `Written -> false | `Read | `Neither -> true

(** Shared walk for {!contains_barrier} and {!contains_explicit_barrier}: whether a statement tree
    contains a [Workgroup_barrier] anywhere (including inside [For_loop] bodies and [Local_scope]
    bodies of its scalar expressions), optionally treating [Tile_mma] itself as barrier-strength. *)
let rec contains_barrier_aux ~tile_mma_is_barrier (llc : t) : bool =
  match llc with
  | Workgroup_barrier -> true
  (* A cooperative tile statement is barrier-strength for code motion and [validate_parallel], while
     [contains_explicit_barrier] recurses only into [fallback] so bare CPU register-tiled schedules
     stay on the fork-join path. *)
  | Tile_mma _ when tile_mma_is_barrier -> true
  | _ ->
      exists_stmt_children
        ~stmt:(contains_barrier_aux ~tile_mma_is_barrier)
        ~scalar:(scalar_contains_barrier_aux ~tile_mma_is_barrier)
        llc

and scalar_contains_barrier_aux ~tile_mma_is_barrier (llsc : scalar_t) : bool =
  exists_scalar_children
    ~stmt:(contains_barrier_aux ~tile_mma_is_barrier)
    ~scalar:(scalar_contains_barrier_aux ~tile_mma_is_barrier)
    llsc

let contains_explicit_barrier (llc : t) : bool = contains_barrier_aux ~tile_mma_is_barrier:false llc
let contains_barrier (llc : t) : bool = contains_barrier_aux ~tile_mma_is_barrier:true llc

(* Whether a subtree holds a [Staged_compilation]: a callback emitting code no analysis can inspect
   -- a scan containing one has no checkable contract, and a kernel holding one may read any node it
   has a pointer to. *)
let rec has_staged_compilation (llc : t) : bool =
  match llc with
  | Staged_compilation _ -> true
  | _ -> exists_stmt_children ~stmt:has_staged_compilation ~scalar:scalar_has_staged llc

and scalar_has_staged (llsc : scalar_t) : bool =
  exists_scalar_children ~stmt:has_staged_compilation ~scalar:scalar_has_staged llsc

let rec contains_if (llc : t) : bool =
  match llc with
  | If _ -> true
  | _ -> exists_stmt_children ~stmt:contains_if ~scalar:scalar_contains_if llc

and scalar_contains_if (llsc : scalar_t) : bool =
  exists_scalar_children ~stmt:contains_if ~scalar:scalar_contains_if llsc

(* Whether the tree carries a read-modify-write accumulation: some [Set] (resp. [Set_local]) reads
   its own target — a loop-carried dependency through memory when the written cell does not vary
   with an enclosing loop. Conservative: [Local_scope] contents count as reading anything, and
   [Tile_mma] accumulates by construction. Used by the autotune menu and by codegen fallbacks that
   must not assert iteration independence (e.g. vectorization pragmas) over an accumulating body
   (gh-ocannl-468). *)
let has_accumulation (llc : t) : bool =
  let rec scalar_reads ~read (sc : scalar_t) =
    match sc with
    | Get (tn2, _) -> ( match read with `Tn tn -> Tnode.equal tn tn2 | `Local _ -> false)
    | Get_local id2 -> ( match read with `Local id -> equal_scope_id id id2 | `Tn _ -> false)
    | Local_scope _ -> true (* Conservative: opaque nested computation. *)
    | Get_dynamic { tn = tn2; _ }
      when match read with `Tn tn -> Tnode.equal tn tn2 | `Local _ -> false ->
        true
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:(scalar_reads ~read) sc
  in
  let rec loop (c : t) : bool =
    match classify_statement c with
    (* gh-ocannl-696: a loop-carried dependency by construction; gh-466: a dynamic scatter
       accumulates by construction; [Tile_mma] accumulates by construction. *)
    | Scan | Dynamic_write _ | Cooperative_write _ -> true
    | Indexed_write (tn, _) -> (
        match c with Set { llsc; _ } -> scalar_reads ~read:(`Tn tn) llsc | _ -> false)
    | Local_write -> (
        match c with Set_local (id, sc) -> scalar_reads ~read:(`Local id) sc | _ -> false)
    | Zero_write _ | Benign | Structural | Local_decl | Guard | Sync_effect | Opaque_effect ->
        exists_stmt_children ~stmt:loop ~scalar:(Fn.const false) c
  in
  loop llc

let loop_ranges (llc : t) : Affine.Loop_ranges.t =
  let open Access_fold in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ acc stmt ->
          Continue
            (match stmt with
            | For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ } ->
                Affine.Loop_ranges.bind acc index (from_, to_)
            | _ -> acc));
    }
  in
  fold ~policy:structural ~hooks ~init:Affine.Loop_ranges.empty llc

(** Calls [touch] on every tnode whose context buffer the statement reads or writes, [on_opaque] on
    [Staged_compilation] (its accesses cannot be enumerated). Scope-local reads/writes
    ([Get_local]/[Set_local]) own no buffer and are skipped; [Local_scope] bodies are descended
    into, since inlined virtual computations read materialized nodes; [Get_merge_buffer] reads the
    merge buffer, not the node's context buffer. The single source of buffer-access truth for the
    gh-ocannl-489 liveness passes ({!buffer_access_spans}, {!Ll_zero.sink_zero_outs}). *)
let iter_buffer_accesses ~(touch : Tn.t -> unit) ~(on_opaque : unit -> unit) (c : t) : unit =
  let open Access_fold in
  let statement _ () stmt =
    (match classify_statement stmt with
    | Zero_write tn | Indexed_write (tn, _) | Dynamic_write tn -> touch tn
    | Cooperative_write { d; a; b } ->
        (* Touch header operands in write-then-read order; [Access_fold] descends into [fallback]
           next. *)
        touch d;
        touch a;
        touch b
    | Opaque_effect -> on_opaque ()
    | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect -> ());
    Continue ()
  in
  let scalar _ () sc =
    Option.iter (direct_read sc) ~f:(fun (tn, _, _) -> touch tn);
    Continue ()
  in
  fold ~policy:structural ~hooks:{ (hooks ()) with statement; scalar } ~init:() c

(* gh-ocannl-1473, audit LL-17: the nodes {!code_mentions_tn} [~merge_buffer:false] reports, each
   once, in the order the code first touches them (a write before the reads of its own right-hand
   side). Delegates to {!iter_buffer_accesses} so buffer-access order has one owner across kernel
   parameters, liveness and layout planning. *)
let touched_tns_in_order (llc : t) : Tn.t list =
  let seen = Hash_set.create (module Tn) in
  let acc = ref [] in
  iter_buffer_accesses llc ~on_opaque:Fn.id ~touch:(fun tn ->
      if not (Hash_set.mem seen tn) then (
        Hash_set.add seen tn;
        acc := tn :: !acc));
  List.rev !acc

let buffer_access_spans ~stmt_serial (segments : t list) : (Tn.t, int * int) Base.Hashtbl.t option =
  let spans = Hashtbl.create (module Tn) in
  let opaque = ref false in
  let pos = ref 0 in
  let touch tn =
    Hashtbl.update spans tn ~f:(function None -> (!pos, !pos) | Some (lo, _) -> (lo, !pos))
  in
  List.iter segments ~f:(fun seg ->
      List.iter (flat_lines [ seg ]) ~f:(fun line ->
          iter_buffer_accesses ~touch ~on_opaque:(fun () -> opaque := true) line;
          if stmt_serial then Int.incr pos);
      if not stmt_serial then Int.incr pos);
  if !opaque then None else Some spans

(* Whether [s] mentions an embedded index syntactically (discarded operands included, [Local_scope]
   bodies excluded — a lowering guard splices its comparison in place, never behind a scope, and the
   only pass minting [Get_local] for an expression ([hoist_cross_statement_cse]) replaces
   [Local_scope]s, never a guard). Shared by {!Ll_tracing.speculable_select} and
   {!Ll_scope.unguarded_read_violation}'s [never_blends] check so both agree on which select/gate
   conditions never blend. *)
let rec cond_mentions_index (s : scalar_t) =
  match s with
  | Embed_index _ -> true
  | Local_scope _ -> false
  | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:cond_mentions_index s

(* task-73617488: true when [expr] is an embedded loop iterator [k] in either plain or unit-affine
   form. Shared by [Ll_one_hot.match_one_hot_cmpeq] and
   [Ll_tracing.is_one_hot_selector_assignment]. *)
let is_embedded_range_iterator (k : Indexing.symbol) (expr : scalar_t) : bool =
  match expr with
  | Embed_index (Indexing.Iterator k') -> Indexing.equal_symbol k k'
  | Embed_index (Indexing.Affine { symbols = [ (1, k') ]; offset = 0 }) ->
      Indexing.equal_symbol k k'
  | _ -> false

module For_low_level = struct
  let scalar_has_staged = scalar_has_staged
  let is_embedded_range_iterator = is_embedded_range_iterator
  let cond_mentions_index = cond_mentions_index
  let axis_index_mentions_symbol = axis_index_mentions_symbol
  let checked_loop_width = checked_loop_width
  let alpha_comparators = alpha_comparators
  let computation_reads_merge = computation_reads_merge
  let code_reads_scope = code_reads_scope
end
