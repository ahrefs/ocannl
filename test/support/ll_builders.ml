(** Pure IR builders shared by both packages (gh-ocannl-954). This library depends only on
    [arrayjit.ir] and [base]; execution and optimization helpers stay in [Ll_test]. *)

open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Ops = Ir.Ops
module Idx = Ir.Indexing

let single = Ops.single

(** {1 Tensor nodes} *)

(** [node_factory ~first_id ~dims ()] returns a maker of fresh single-precision tensor nodes with
    consecutive ids above [first_id] and default dimensions [dims] (overridable per node). Each test
    executable picks an id range of its own, so nodes stay distinguishable in debug output. *)
let node_factory ?(prec = single) ~first_id ~dims () =
  let next_id = ref first_id in
  fun ?(dims = dims) ?kind ?zero_valid label ->
    Int.incr next_id;
    Tn.create ?kind ?zero_valid (Tn.Specified prec) ~id:!next_id ~label:(Tn.Label.of_string label)
      ~unpadded_dims:(lazy dims)
      ~padding:(lazy None)
      ()

let alias_exn ~parent ~batch_idx plc view =
  match
    Tn.Placements.propose_alias plc view ~parent ~batch_idx ~provenance:(Site "99:test-setup")
  with
  | Ok next -> next
  | Error refusal -> failwith (Sexp.to_string_hum (Tn.Placements.sexp_of_refusal refusal))

(** The sealed form of a hand-built record, for code that renders it or validates its annotations
    without a compile: every node its store holds or its code touches is decided ({!LL.val-seal}
    covers the store alone, which such a record may leave empty). *)
let sealed (o : LL.optimized) : LL.sealed_routine =
  let nodes =
    Set.union (LL.store_nodes o) (Set.of_list (module Tn) (LL.touched_tns_in_order o.llc))
  in
  LL.with_placements o
    (Tn.Placements.seal o.optimize_ctx.placements ~nodes ~writers:(LL.routine_written_nodes o)
       ~provenance:(Site "99:test-setup"))

(** Request the producing run's stored result, including permission to read it. *)
let stored tn = [ (tn, Tn.Materialize); (tn, Tn.Observe) ]

(** Require virtualization without asking for a host read. *)
let inlined tn = [ (tn, Tn.Require_virtual) ]

let with_scratch_proposals ?(locals = []) ?(never_virtual = []) comp =
  let seeds mode nodes = List.map nodes ~f:(fun tn -> (tn, mode, Tn.Site "99:test-setup")) in
  Ir.Assignments.For_tests.with_seed_proposals
    (seeds `Local locals @ seeds `Never_virtual never_virtual)
    comp

(** Hand-built IR has no assignments to lower. Route its placement inputs through the same admission
    as a frontend computation, retaining the incoming lineage and computations. *)
let admit ?(requests = []) ?(locals = []) ?(never_virtual = []) (ctx : LL.optimize_ctx) =
  if List.is_empty requests && List.is_empty locals && List.is_empty never_virtual then ctx
  else
    let open Ir.Assignments in
    let comp =
      empty_comp |> with_requests requests |> with_scratch_proposals ~locals ~never_virtual
    in
    { ctx with placements = resolved_placements (resolve_comp ctx comp) }

(** Declares [tn] materialized and observable: the executed legs seed and read back exactly these
    nodes, and observability is also what forbids the buffer-aliasing planner from handing their
    bytes to another node. Both are declared intent, settled before optimization, so neither
    perturbs a structural pin — see {!virtualize} for what "declared intent" reaches. *)
let materialize tn =
  Tn.update_memory_mode tn Tn.On_device (Site "99:test-setup");
  Tn.set_observable tn

(** Declares [tn] virtual — the standing of the scope-local scalars a virtualizer-emitted
    [Local_scope] owns.

    This and {!materialize} write the tnode's DECLARED INTENT ([Tn.update_memory_mode], the
    [memory_mode_intent] field), not a lineage decision. Placement decisions live on the
    [optimize_ctx]'s placements table, and [Tn.Placements.get] falls back to the declared intent for
    a node the lineage has not decided — which is the whole reason a test can hand [optimize] a node
    that is ALREADY virtual (or already materialized) before the analyses run, and the reason the
    passes read it back as such. *)
let virtualize tn = Tn.update_memory_mode tn Tn.Virtual (Site "99:test-setup")

(** {1 Index and statement builders} *)

let sym () = Idx.get_symbol ()
let iter s : Idx.axis_index = Idx.Iterator s
let fixed n : Idx.axis_index = Idx.Fixed_idx n

(** [aff terms offset] is the affine index [sum (coeff * symbol) + offset]. *)
let aff terms offset : Idx.axis_index = Idx.affine ~symbols:terms ~offset

let set ?(debug = "") tn idcs llsc : LL.t =
  LL.Set { tn; idcs = Idx.Index_vec.of_array idcs; llsc; debug }

let get tn idcs : LL.scalar_t = LL.Get (tn, Idx.Index_vec.of_array idcs)
let zero tn : LL.t = LL.Zero_out tn
let seq a b : LL.t = LL.Seq (a, b)

(** [if_at prec cond body] guards [body] on [cond] being nonzero ({!Ir.Low_level.If}), the condition
    read at [prec] — the caller's claim, unchecked here. Prefer {!if_}, which reads the condition's
    own precision, or {!if_idx}. *)
let if_at prec cond body : LL.t = LL.If { cond = (cond, prec); body }

(** [if_ cond body] is {!if_at} with the condition read at its OWN precision
    ({!Ir.Low_level.scalar_precision}, the function the operand-precision check reads an operand's
    own precision with): a value read (the usual flag tensor or local) at its node's precision, and
    a comparison {!cmp} built at the index precision its operands carry. A fixed annotation could
    not serve both: under a [single] guard an index comparison evaluates at [single], and its
    [Constant] operands' index-precision annotation is neither that nor their own [single], which
    [optimize] refuses (gh-ocannl-1709). {!if_idx} pins index precision whatever the condition is.
*)
let if_ cond body : LL.t = if_at (LL.scalar_precision cond) cond body

(** [loop ~upto s body] iterates [s] over [0 .. upto] INCLUSIVE, mirroring
    {!Ir.Low_level.For_loop}'s own bounds; [upto < 0] is a dead loop, which is a case worth
    building. [~axis] declares the loop's hardware axis ({!Ir.Low_level.Serial} by default): the
    tests that judge a binding — a [Grid] block loop, a [Workgroup] lane, a [Workgroup_reduce]
    accumulation — name it here rather than spelling the record. *)
let loop ?(from_ = 0) ?(axis = LL.Serial) ~upto s body : LL.t =
  LL.For_loop { index = s; from_; to_ = upto; body; axis }

(** [loop_n s n body] iterates [s] over a range of WIDTH [n], i.e. [0 .. n-1]. *)
let loop_n ?axis s n body : LL.t = loop ?axis ~upto:(n - 1) s body

(** [set_at tn idx llsc] writes the single-axis cell [idx] — [set] over a one-element index array,
    which is the shape of every hand-built one-dimensional case. *)
let set_at tn idx llsc : LL.t = set tn [| idx |] llsc

(** [declare_local id] declares the scope-local scalar [id] ({!Ir.Low_level.Declare_local}) — the
    statement a virtualizer or [Privatize] emits ahead of the [Set_local]s of a lifted local.
    [~needs_init] (default [false], the computation writes the local before reading it) asks codegen
    to zero the declaration, which an accumulating local read on its first update needs. *)
let declare_local ?(needs_init = false) id : LL.t = LL.Declare_local { id; needs_init }

(** [set_from_vec ~length ~vec_unop tn idcs arg] stores [length] consecutive lanes of the vector
    operation [vec_unop] applied to [arg] into [tn], starting at the cell [idcs]
    ({!Ir.Low_level.Set_from_vec}) — the packed form the lowering mints for e.g. the
    [uint4x32]-counter uniform. [length] is explicit: it may be fewer than the operation's
    {!Ir.Ops.vec_unop_lanes} (a peeled tail store), and [arg] carries its OWN precision, typically
    [uint4x32] for a counter block. *)
let set_from_vec ?(debug = "") ~length ~vec_unop tn idcs (arg : LL.scalar_arg) : LL.t =
  LL.Set_from_vec { tn; idcs = Idx.Index_vec.of_array idcs; length; vec_unop; arg; debug }

(** {2 Scan loops}

    {!Ir.Low_level.Scan_loop} (gh-ocannl-696): a loop with declared loop-carried scalar state. A
    carried scalar is a pair of scope ids over one VIRTUAL node -- the state's name and precision,
    never a buffer -- read as [prev] and written as [next] inside the body, rotated [prev := next]
    after every iteration. The builders below mint the pair from a node the test declares
    {!virtualize}d, so a case cannot spell the two ids over different nodes or forget the
    declaration. *)

(** [carry ~init tn] is one carried scalar over the state node [tn], starting at [init] (a scalar
    that may read tensor nodes but no carried state). *)
let carry ~init tn : LL.carried =
  (* [next] is minted first, spelled (gh-ocannl-1974). *)
  let next = LL.get_scope tn in
  let prev = LL.get_scope tn in
  { prev; next; init }

(** [prev cr] reads the carried scalar's value from the previous iteration (its [init] on the
    first). *)
let prev (cr : LL.carried) : LL.scalar_t = LL.Get_local cr.prev

(** [next cr] reads the value the CURRENT iteration already assigned with {!set_next}: the rotation
    is phi-style, so old and new values coexist inside one body. *)
let next (cr : LL.carried) : LL.scalar_t = LL.Get_local cr.next

(** [set_next cr v] assigns the carried scalar's next value -- exactly once per carried scalar, as a
    top-level statement of the body, which is the contract {!Ir.Low_level.validate_scan_loops}
    enforces. *)
let set_next (cr : LL.carried) v : LL.t = LL.Set_local (cr.next, v)

(** [scan ~upto s ~carried body] iterates [s] over [from_ .. upto] INCLUSIVE like {!loop}, carrying
    [carried] across iterations; [~direction:Backward] counts down instead. *)
let scan ?(from_ = 0) ?(direction = LL.Forward) ~upto s ~carried body : LL.t =
  LL.Scan_loop { index = s; from_; to_ = upto; direction; carried; body }

(** {2 Statement-level scope locals} *)

(** [define_local id v] declares the scope local [id] and assigns it [v]: two statements, the
    [Declare_local] + [Set_local] pair a rewrite such as online softmax emits. Mint [id] once per
    local ({!Ir.Low_level.get_scope} returns a fresh id on every call) and read it with
    [Get_local id]. *)
let define_local id v : LL.t list =
  [ LL.Declare_local { id; needs_init = false }; LL.Set_local (id, v) ]

(** [scope tn v] is a [Local_scope] over [tn] whose body assigns [v] once: the inlined computation
    of [tn] (read at [orig_indices], default none), in the single-assignment form [simplify]
    collapses into its reader where the collapse is exact (gh-ocannl-1788). Mints a fresh scope id
    unless given [~id], one of [tn]'s: scopes reading each other's locals name their ids up front.
    Over a materialized [tn] the form exists only past the optimizer: build its program with
    [Ll_test.optimize_scoped]. *)
let scope ?(orig_indices = [||]) ?id tn v : LL.scalar_t =
  let id = match id with Some id -> id | None -> LL.get_scope tn in
  LL.Local_scope
    {
      id;
      body = LL.Set_local (id, v);
      orig_indices = Idx.Index_vec.of_array orig_indices;
      mint = LL.Inlined_computation;
    }

(** [scope_of id body] is the inlined computation over [id] (see {!scope}) with its body spelled
    out, for a body that is not a single assignment. *)
let scope_of ?(orig_indices = [||]) ?(mint = LL.Inlined_computation) id body : LL.scalar_t =
  LL.Local_scope { id; body; orig_indices = Idx.Index_vec.of_array orig_indices; mint }

(** {2 Dynamic indexing}

    The gather/scatter pair ({!Ir.Low_level.Get_dynamic} / {!Ir.Low_level.Set_dynamic}): a read or
    write whose row along ONE axis is a runtime value rather than an index expression. The ordinary
    pipeline never hands these to [optimize] — [Assignments] lowering emits neither, and the ones
    the pipeline does mint come from [rewrite_one_hot_reductions], which runs after both
    virtualization arms — so hand-built IR is the only way to put one in front of the analyses
    (gh-ocannl-734).

    Their [idcs] array is static everywhere except [dyn_axis], where the type's contract asks for a
    [Fixed_idx 0] placeholder standing in for the runtime row. The builders below PLANT that
    placeholder themselves: pass the static indices of the other axes at full array width (whatever
    sits at [dyn_axis] is overwritten) and a slot cannot be spelled wrong, nor a [dyn_axis] pointed
    outside the array. *)

(* Whatever the caller put at [dyn_axis] is replaced by the placeholder: the runtime row is
   [dyn_value]'s to supply, and a leftover index expression there would be silently ignored by
   codegen while still being reported as a read by the index-walking analyses. *)
let dyn_idcs ~idcs ~dyn_axis =
  if dyn_axis < 0 || dyn_axis >= Array.length idcs then
    invalid_arg
      ("Ll_test: dyn_axis " ^ Int.to_string dyn_axis ^ " is outside the "
      ^ Int.to_string (Array.length idcs)
      ^ " index slots of the node");
  Idx.Index_vec.init (Array.length idcs) ~f:(fun i -> if i = dyn_axis then fixed 0 else idcs.(i))

(** [gather ~tn ~idcs ~dyn_axis ~dyn_value] reads [tn] at [idcs] with the [dyn_axis] row taken from
    the runtime value [dyn_value] (an index-valued scalar paired with the precision it is read at —
    [iprec] for an index computation, the node's own precision for a row number stored in a tensor).
    Counts as a read of [tn], like {!get}. *)
let gather ~tn ~idcs ~dyn_axis ~(dyn_value : LL.scalar_arg) : LL.scalar_t =
  LL.Get_dynamic { tn; idcs = dyn_idcs ~idcs ~dyn_axis; dyn_axis; dyn_value }

(** [scatter ~tn ~idcs ~dyn_axis ~dyn_value llsc] writes [llsc] into that same cell: {!set} with the
    [dyn_axis] row supplied at runtime. Loops whose index reaches [dyn_value] carry a
    cross-iteration write dependency, so schedule analyses must treat the write as statically
    unknown — which is much of what makes this shape worth building by hand. *)
let scatter ~tn ~idcs ~dyn_axis ~(dyn_value : LL.scalar_arg) llsc : LL.t =
  LL.Set_dynamic { tn; idcs = dyn_idcs ~idcs ~dyn_axis; dyn_axis; dyn_value; llsc; debug = "" }

(** [scatter_add ~tn ~idcs ~dyn_axis ~dyn_value addend] is the accumulating form
    [tn[.., dyn_value, ..] += addend] — the shape [rewrite_one_hot_reductions] actually mints for
    the embedding-table gradient. The read-back is an explicit {!gather} of the written cell at the
    node's storage precision, which is what makes the accumulation visible to read-tracking and to
    [has_accumulation]; [addend] carries its OWN precision, as the matched gradient argument does
    there — a mixed-precision accumulation (an [f32] gradient into a [bf16] table) is a shape worth
    building, and relabelling the addend with the target's precision would build different IR from
    the one the pipeline mints. *)
let scatter_add ~tn ~idcs ~dyn_axis ~(dyn_value : LL.scalar_arg) (addend : LL.scalar_arg) : LL.t =
  let value_prec = Lazy.force tn.Tn.storage_prec in
  scatter ~tn ~idcs ~dyn_axis ~dyn_value
    (LL.Binop (Ops.Add, (gather ~tn ~idcs ~dyn_axis ~dyn_value, value_prec), addend))

(** {2 Cooperative tile multiply-accumulate}

    {!Ir.Low_level.Tile_mma}: [d[i,j] += Σ_{l<k} a[i,l] * b[l,j]] over a block of the declared
    extents, executed jointly by the threads of a [Workgroup] lane axis (tensor cores /
    [simdgroup_matrix] / the register-tiled CPU GEBP kernel), carrying a scalar micro-kernel
    [fallback] the renderer falls back to when it declines the block. Hand-built IR is the only way
    to put one in front of a pass: schedule transforms mint [Tile_mma] AFTER the optimization
    pipeline, and [Ir.Low_level.optimize] rejects one outright — so a test that wants a tile in a
    routine builds the scalar twin, optimizes THAT, and substitutes the tile into the result.

    [ldd]/[lda]/[ldb] default to the declared extents read as a contiguous row-major block —
    [ldd = n], [lda = if ta then m else k], [ldb = if tb then k else n] — a purely syntactic default
    off the tile's own geometry, NOT a read of the operands' dimensions: an operand whose tile is a
    window into a wider array, or whose tile major axis sits outside its minor two (a batched site,
    gh-ocannl-528), passes its stride explicitly. [lane] defaults to a fresh symbol and [tile] to
    [None], the renderer's own choice of C-tile geometry (gh-ocannl-619). *)
let tile_mma ?(ta = false) ?(tb = false) ?(m = 2) ?(n = 2) ?(k = 2) ?ldd ?lda ?ldb ?tile ?lane
    ~(d : Tn.t * Idx.axis_index array) ~(a : Tn.t * Idx.axis_index array)
    ~(b : Tn.t * Idx.axis_index array) (fallback : LL.t) : LL.t =
  let freeze (tn, idcs) = (tn, Idx.Index_vec.of_array idcs) in
  LL.Tile_mma
    {
      d = freeze d;
      a = freeze a;
      b = freeze b;
      ta;
      tb;
      m;
      n;
      k;
      ldd = Option.value ldd ~default:n;
      lda = Option.value lda ~default:(if ta then m else k);
      ldb = Option.value ldb ~default:(if tb then k else n);
      lane = (match lane with Some s -> s | None -> sym ());
      tile;
      fallback;
    }

(** {1 Scalar builders} *)

let c x : LL.scalar_t = LL.Constant x
let embed s : LL.scalar_t = LL.Embed_index (iter s)
let binop op a b : LL.scalar_t = LL.Binop (op, (a, single), (b, single))
let add a b = binop Ops.Add a b
let mul a b = binop Ops.Mul a b

(** [binop_own op a b] is {!binop} with each operand annotated at its OWN precision
    ({!Ir.Low_level.scalar_precision}), built by {!Ir.Low_level.apply_op}, the constructor the
    assignments lowering uses: what a store whose precision is not [single] takes. A binary operator
    computes at its destination's precision whatever its operands say, and [optimize] refuses an
    annotation that is neither that precision nor the operand's own (gh-ocannl-1709), so {!binop}'s
    [single] under a [half] or [bfloat16] store is refused while an own-precision annotation is
    accepted under every store. *)
let binop_own op a b = LL.apply_op (Ops.Binop op) [| a; b |]

let add_own a b = binop_own Ops.Add a b
let mul_own a b = binop_own Ops.Mul a b

(** {2 Index-precision scalars}

    The builders above are single-precision, which is what a value computation is. A GUARD is not: a
    comparison and its conjunctions are read at index precision, the same as an {!Ir.Low_level.If}'s
    condition and a [Where]'s selector, and building one at [single] misstates what the pass under
    test sees. Index precision is read at build time rather than captured once, because it is a
    configured setting. *)

let iprec () = Ops.index_prec ()

(** [embed_idx idx] embeds an arbitrary index expression, where {!embed} takes a symbol. *)
let embed_idx idx : LL.scalar_t = LL.Embed_index idx

(** [ic n] is the integer constant [n] as a scalar. *)
let ic n : LL.scalar_t = LL.Constant (Float.of_int n)

(** [cmp_at prec op a b] applies a comparison ([Cmplt], [Cmple], [Cmpeq], [Cmpne]) or a connective
    ([And], [Or]) computed at [prec] (gh-ocannl-1741): the precision of the store it feeds, as a
    homogeneous binop's operands are, so a flag kept in a [single] local is built with
    [cmp_at single] where {!cmp}'s index-precision annotation would be refused. *)
let cmp_at prec op a b : LL.scalar_t = LL.Binop (op, (a, prec), (b, prec))

(** [cmp op a b] is {!cmp_at} at index precision: a guard's comparison or connective. *)
let cmp op a b = cmp_at (iprec ()) op a b

let lt a b = cmp Ops.Cmplt a b
let le a b = cmp Ops.Cmple a b
let eq a b = cmp Ops.Cmpeq a b
let ne a b = cmp Ops.Cmpne a b
let conj a b = cmp Ops.And a b
let disj a b = cmp Ops.Or a b

(** [where_ cond then_ else_] is the [Where] ternop, its condition read at index precision and its
    arms at [single] — the shape a zero-fringe guard renders as. Under a store that is not [single],
    use {!where_own}. *)
let where_ cond then_ else_ : LL.scalar_t =
  LL.Ternop (Ops.Where, (cond, iprec ()), (then_, single), (else_, single))

(** [where_own cond then_ else_] is {!where_} with every operand at its OWN precision, as
    {!binop_own} builds a binop: the arms are accepted under any store, and the condition is read as
    {!if_} reads one (a {!cmp}-built comparison at index precision, a value read at its node's
    precision). *)
let where_own cond then_ else_ = LL.apply_op (Ops.Ternop Ops.Where) [| cond; then_; else_ |]

(** [if_idx cond body] is {!if_} with the condition read at INDEX precision whatever it is: the
    standing of a launch-extent or fringe guard. For a {!cmp}-built condition it builds what {!if_}
    builds; it differs on a value-read condition, which it converts to an index. *)
let if_idx cond body : LL.t = if_at (iprec ()) cond body
