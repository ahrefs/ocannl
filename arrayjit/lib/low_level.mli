(** {1 A for-loop-based array language and backend-agnostic optimization} *)

open Base

(** {2 Global references} *)

module Scope_id : sig
  type t = { tn : Tnode.t; scope_id : int } [@@deriving sexp_of, equal, hash, compare]
  type comparator_witness

  val comparator : (t, comparator_witness) Base.Comparator.t
end

type scope_id = Scope_id.t = { tn : Tnode.t; scope_id : int }
[@@deriving sexp_of, equal, hash, compare]

val get_scope : Tnode.t -> scope_id

val scope_local_prefix : int -> string
(** [scope_local_prefix n] is ["v<n>_"]: what a scope local of scope id [n] is spelled behind, ahead
    of its node's name. The one spelling of the convention: the C-family emitters' declarations and
    reads ({!scope_local_name} over the node's code name), the [.ll] printers, and every message
    naming a local (this prefix composed with the node's display name), while the node-name
    reservation reads it back through {!in_scope_local_namespace} (gh-ocannl-2102). *)

val scope_local_name : node:string -> scope_id -> string
(** [scope_local_name ~node id] is [scope_local_prefix id.scope_id ^ node], where [node] is
    [id.tn]'s code name: the identifier the local takes in emitted code. *)

val in_scope_local_namespace : string -> bool
(** Whether a name is spelled like a scope local: ["v"], one or more digits, ["_"], anything. The
    code-name minter reserves this namespace, so a node labelled after another node's scope local
    cannot shadow it (gh-ocannl-2012). Ordinary labels starting [v] are outside it. *)

(** {2 Low-level representation} *)

(** How a loop's iterations map to hardware; see docs/design/axis-types-for-loops.md. [Serial] is an
    ordinary for-loop. [Grid] / [Workgroup] bind the loop index to a GPU grid / workgroup (block,
    threadgroup) hardware index instead of looping; [Workgroup_reduce] is a [Workgroup] axis
    participating in a workgroup-cooperative reduction (see the contract below). [Unrolled] is
    emitted as the repeated body with substituted constants. [Vectorized] renders eligible bodies as
    explicit SIMD code — elementwise statements via vector extensions / packed loads (gh-ocannl-164
    / gh-ocannl-463), a single recognized accumulation as independent accumulator chains with a
    horizontal reduce at exit on CPU backends (gh-ocannl-468) — and everything else as a serial loop
    annotated with the backend's vectorization pragmas when it provides them (a plain, un-annotated
    serial loop for accumulating bodies, whose loop-carried dependency the pragmas would deny) —
    like the hardware kinds, the annotating pass asserts iteration independence or, for a recognized
    accumulation, licenses reassociating it. Hardware slots are positional: among a kernel's loops
    of one kind, the innermost binds [.x], then [.y], [.z]. Annotated loops must have [from_ = 0]
    and iterations with no cross-iteration dependencies ([Vectorized] accumulations again excepted).
    [Workgroup_reduce] is the labelled exception; its body must either stage its communication
    explicitly through workgroup-shared nodes and barriers (rendered by binding the index like
    [Workgroup]), or be a single accumulation statement [acc = op(acc, contrib)] over an
    associative-commutative [op] with the accumulator's indices free of the loop index — the
    renderer then owns the communication: warp/simdgroup shuffles on GPU backends (gh-ocannl-462),
    the plain serial loop on CPU backends. Like [Vectorized], the annotation licenses reassociating
    the (floating-point) reduction. *)
type axis_type = Serial | Grid | Workgroup | Workgroup_reduce | Unrolled | Vectorized
[@@deriving sexp, compare, equal, enumerate]

val axis_type_label : axis_type -> string
(** Loop keyword used by the human-readable printers: plain ["for"] for [Serial] (the legacy output,
    unchanged), ["for@<axis>"] otherwise. *)

(** Which pass minted a [Local_scope] (gh-ocannl-687). The construct has two producers, and a
    consumer that walks the IR looking for schedulable structure means only one of them:

    - [Inlined_computation] -- virtualization's inline of a virtual node's computation at a read
      site, and the rewrites that carry those scopes along. The loops inside such a body are the
      inlined node's own iteration space, re-instantiated per use site; no [Schedule] op has ever
      targeted them.
    - [Schedule_minted] -- the accumulator localization built by [Schedule]'s materializing [Unroll]
      and by [Partition] (gh-ocannl-639), and by [C_syntax.try_localize_serial_reduce]: a running
      value for a MATERIALIZED cell, whose body holds the very per-step / per-segment loops
      [Schedule.rewrite_loop] retargets.

    This is the fact [Autotune.collect_loops] needs: it enumerates loops inside [Schedule_minted]
    scopes only, so the action menu does not spend its per-unit budget proposing splits, swaps,
    unrolls and vectorize retypes for inlined interpolation and reduction loops that no schedule op
    has ever been able to reach.

    Deliberately NOT the mechanism behind the scope-target contract [input_scope_ids] serves: that
    one asks whether a scope was in the program a given {!optimize} call was HANDED, which is a
    per-call fact -- a virtualizer-minted scope handed back into a second [optimize] still carries
    [Inlined_computation] and still is not that call's to retract -- and hand-built IR has no honest
    way to spell "not mine". *)
type scope_mint = Inlined_computation | Schedule_minted [@@deriving sexp, compare, equal]

(** The iteration order of a {!t.Scan_loop} (gh-ocannl-696): [Forward] runs the index from [from_]
    up to [to_], [Backward] from [to_] down to [from_]. Part of the construct from day one because
    every adjoint of a forward scan is a backward scan over the same range. *)
type scan_direction = Forward | Backward [@@deriving sexp, compare, equal]

(** Cases: [t] -- code, [scalar_t] -- single number at some precision. *)
type t =
  | Noop
  | Comment of string
  | Staged_compilation of (unit -> PPrint.document)
      (** Source text the C-family renderers emit verbatim. Its accesses are invisible to every
          analysis, and nothing renames inside it: a node it references must be spelled as the
          dialect emits the node's identifier, its code name behind the backend's
          [Backend_intf.backend_facts.node_ident_prefix] ([t_<name>] on Metal, CUDA and HIP,
          gh-ocannl-1338). *)
  | Seq of t * t
  | For_loop of { index : Indexing.symbol; from_ : int; to_ : int; body : t; axis : axis_type }
  | Scan_loop of {
      index : Indexing.symbol;
      from_ : int;
      to_ : int;
      direction : scan_direction;
      carried : carried list;
      body : t;
    }
      (** A loop with declared loop-carried scalar state (gh-ocannl-696): the minimal recurrence
          construct behind cumulative ops, online softmax and top-k. Semantics, for [carried] =
          [c_1 .. c_n]: each [c.prev] is set to [c.init] once, before the first iteration; then for
          every value of [index] in [from_ .. to_] taken in [direction], [body] runs reading the
          previous iteration's state through [Get_local c.prev] and producing the next through
          [Set_local c.next]; after the body, every [c.prev] takes its [c.next] simultaneously
          (phi-style rotation, so a body may read any old value after any new one is written). A
          dead range ([to_ < from_]) is malformed and refused by the validator: a producer with no
          iterations emits [Noop], so no walker needs a dead-scan convention. The final state is not
          readable after the loop: a body that wants a trajectory or a final value writes it to a
          tensor node itself.

          Contract, enforced by {!validate_scan_loops} at both ends of the pipeline: [c.prev] and
          [c.next] are ids, pairwise distinct across [carried], over one node DECLARED virtual
          ([c.prev.tn == c.next.tn]), which names and types the state and is never a buffer;
          [c.next] is written exactly once, as a top-level statement of [body] (not under a guard or
          a nested loop), and read only by statements after that write; nothing writes [c.prev];
          [c.init] reads no carried local and does not mention [index]. The state is scalars only,
          of unbounded arity -- small fixed extents unroll into it; there is no dynamic indexing
          into state.

          Placement contract: a virtualization candidate whose captured computation contains a scan
          -- one written inside the body, one fed by a scan through a scope local, or one merely
          enclosing a sibling scan -- is refused ([Non_virtual 148]): a cell's value depends on the
          whole prefix through state the index does not parameterize, so per-cell recomputation at a
          read site is unbounded and wrong. Reads inside the body inline as usual (an independent
          producer replays soundly at any position of the scan). Schedule transforms neither target
          the scan's own index nor reach the loops inside its body (the loop is opaque to
          [Schedule.find_loops_env] / [rewrite_loop], so an op naming either symbol declines with
          the usual no-such-loop [Invalid_argument]); enclosing loops keep their full menu, since
          the state is per-iteration-of-the-enclosing-loop local scratch. The index is an ordinary
          affine loop symbol for footprint purposes ({!loop_ranges}, {!affine_accesses}, interval
          analysis) -- a scan's accesses stay affine and dense even though its values are serial. *)
  | Zero_out of Tnode.t
  | Set of { tn : Tnode.t; idcs : Indexing.Index_vec.t; llsc : scalar_t; debug : string }
  | Set_dynamic of {
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
          (** Static everywhere except [dyn_axis] (a [Fixed_idx 0] placeholder there). *)
      dyn_axis : int;  (** Which [idcs] slot is replaced by [dyn_value] at codegen time. *)
      dyn_value : scalar_arg;
          (** Integer-valued index spliced into the row-major offset at [dyn_axis]. A nested scalar:
              all recursive scalar traversals must descend into it. *)
      llsc : scalar_t;
      debug : string;
    }
      (** A scatter: like [Set] but the write lands at a runtime row of axis [dyn_axis] — the write
          counterpart of {!scalar_t.Get_dynamic}. gh-466: produced only by
          {!rewrite_one_hot_reductions} (transposed one-hot pattern, the embedding-table gradient);
          never constructed by [Assignments] lowering. The enclosing guard (when interval analysis
          has not discharged it) keeps [dyn_value] in range before the write executes. Schedule
          analyses must treat this write as statically unknown: loops whose index reaches
          [dyn_value] carry a cross-iteration write dependency and must stay serial (the
          deterministic no-atomics invariant). *)
  | Set_from_vec of {
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
      length : int;
      vec_unop : Ops.vec_unop;
      arg : scalar_arg;
      debug : string;
    }
  | Set_local of scope_id * scalar_t
  | Declare_local of { id : scope_id; needs_init : bool }
  | Workgroup_barrier
      (** Workgroup-scoped synchronization ([__syncthreads()] / [threadgroup_barrier]). An opaque
          effectful statement: no CSE, hoisting, or code motion across it. Grid-scoped
          synchronization is deliberately not representable. *)
  | If of { cond : scalar_arg; body : t }
      (** Guarded statement: [body] executes iff [cond] is nonzero (renders as
          [if (cond != 0) { body }]). Introduced by launch-extent guards on hardware-annotated loops
          whose extent is smaller than the per-slot launch dimension
          (docs/design/axis-types-for-loops.md §2); [simplify_llc] erases a guard whose condition an
          interval proves, and simplifies a surviving guard's body under the bounds the condition
          implies. A conditional write is never a definite write; virtualization treats guarded
          computations as non-inlineable in v1. *)
  | Tile_mma of {
      d : Tnode.t * Indexing.Index_vec.t;  (** Accumulator block base. *)
      a : Tnode.t * Indexing.Index_vec.t;
      b : Tnode.t * Indexing.Index_vec.t;
      ta : bool;
          (** [a] is stored transposed: its tile axes are [k, i]-major rather than [i, k]. *)
      tb : bool;
          (** [b] is stored transposed: its tile axes are [j, k]-major rather than [k, j]. *)
      m : int;
      n : int;
      k : int;  (** Covered block extents (multiples of the backend's intrinsic tile). *)
      ldd : int;
      lda : int;
      ldb : int;
          (** Leading-dimension strides in elements, recorded by {!Schedule.optop.Tensorize}: the
              address distance between consecutive tile-major-axis lines of each operand, the
              tnode's minor dim in the plain last-two-axes case, larger when interior batch axes sit
              between the tile roles (gh-ocannl-528). *)
      lane : Indexing.symbol;  (** The cooperating [Workgroup] axis (extent = SIMD width). *)
      tile : Register_tile.t option;
          (** The C-tile geometry the register-tiled CPU rendering must use (gh-ocannl-619), carried
              from {!Schedule.optop.Tensorize}; [None] lets the renderer choose. Ignored by the
              intrinsic (tensor-core) emissions. *)
      fallback : t;  (** Semantically equivalent scalar micro-kernel over fresh serial symbols. *)
    }
      (** Cooperative tile multiply-accumulate (docs/design/tensorize-mma.md):
          [d[i,j] += Σ_{l<k} a[i,l] * b[l,j]] for [i < m], [j < n], relative to the operands' base
          index vectors, executed jointly by the threads of the [lane] axis (tensor cores /
          [simdgroup_matrix]). Each operand's tile is a 2-D slice: minor tile axis on the tnode's
          last axis (stride 1), major tile axis at the recorded leading-dimension stride (with
          [ta]/[tb] the stored layout is the role's transpose and emissions use the hardware
          transpose flag — [simdgroup_load]'s [transpose_matrix], wmma's [col_major] — and swap the
          tile-offset arithmetic, while the scalar [fallback] keeps the original indexing). The
          per-lane ownership of tile elements is architecture-defined and deliberately opaque, so
          the base indices must not mention [lane]. Constructed by schedule transforms only
          ({!Schedule.optop.Tensorize}), after the optimization pipeline. A site no MMA intrinsic
          renders is register-tiled where the renderer can, else it renders [fallback]; either runs
          once per simdgroup, under an [if (lane == 0)] guard. Validates like {!Workgroup_barrier}
          (it is one for code-motion and divergence purposes) plus a write of [d] for the coverage
          rule; see {!validate_parallel}. *)
[@@deriving sexp_of, equal]

and scalar_t =
  | Local_scope of {
      id : scope_id;
      body : t;
      orig_indices : Indexing.Index_vec.t;
      mint : scope_mint;  (** Which pass built this scope; see {!scope_mint}. *)
    }
      (** An inlined sub-computation whose value is [body]'s final [Set_local] of [id].

          {b Scope purity} (gh-ocannl-584): [body]'s only effect is on the locals it owns — its own
          [id], plus ids [Declare_local]d lexically within it. Never a tensor node, never a sibling
          or enclosing scope's local, and no barrier or staged callback. A scope body does not
          execute where it is written: codegen hoists it ahead of the enclosing statement in an
          order of its own rather than the operand's syntactic position, [simplify_llc] collapses a
          single-assignment scope into the expression (moving its reads the other way), and
          [hoist_cross_statement_cse] lifts a body shared by sibling statements out of the statement
          entirely, to run once ahead of the first user. Purity is what makes all three placements
          unobservable from outside the body — the same assumption {!Affine.read_covered_before}
          makes when it declines to order sibling [Arg] positions. (It governs a body's effects, not
          its inputs: the hoist additionally needs the body's reads — tensor nodes and scope locals
          alike — untouched across the statements it is lifted over, which is its own hazard check's
          obligation.) Enforced by {!validate_scope_bodies}; the optimization pipeline satisfies it
          by construction.

          {b Scope target} (gh-ocannl-681): [id.tn] must be VIRTUAL for as long as [optimize] is
          looking at the scope, since the scope denotes that node's inlined computation. A scope
          over a materialized node is REJECTED, never rewritten — the optimizer would have to
          discard the body and read the buffer, which is what used to happen silently. Mind that a
          node with no setter is decided non-virtual, so a hand-built scope over a freshly created
          node is rejected too unless the node is declared virtual. AFTER [optimize] the shape is
          legal and means the opposite: [Schedule]'s materializing [Unroll] and [Partition] mints
          and [C_syntax.try_localize_serial_reduce] localize a materialized accumulator this way,
          and codegen renders it. Localization is codegen's business alone (gh-ocannl-693); IR
          already in that form reaches a backend through [Context.lowering_as_written], never
          through [optimize]. Only a scope [optimize] MINTED may be retracted to a [Get], and only
          by itself, when a later refusal materializes the node it had inlined — which happens
          (gh-ocannl-704): the virtualization walk is in source order, so a statement reached after
          a read that already minted can materialize the node under the scope. *)
  | Get_local of scope_id
  | Get of Tnode.t * Indexing.Index_vec.t
  | Get_dynamic of {
      tn : Tnode.t;  (** The gathered table; treated as a read of [tn], like [Get]. *)
      idcs : Indexing.Index_vec.t;  (** Static everywhere except [dyn_axis]. *)
      dyn_axis : int;  (** Which [idcs] slot is replaced by [dyn_value] at codegen time. *)
      dyn_value : scalar_arg;
          (** Integer-valued index spliced into the row-major offset at [dyn_axis]. A nested scalar:
              all recursive scalar traversals must descend into it. gh-343: produced only by
              {!rewrite_one_hot_reductions}; never escapes low-level / backend codegen. *)
    }
  | Get_merge_buffer of Tnode.t * Indexing.Index_vec.t
  | Round_read of read * Ops.prec
      (** [Round_read (r, t)]: the stored value [r] rounded to precision [t], in one step from where
          [r] stands, whatever precision the slot reading it computes at (gh-ocannl-1975,
          gh-ocannl-2871). Its operand is a closed {!read} so no rewriting pass can put arithmetic,
          a projection, or an [Embed_index] under a rounding. *)
  | Ternop of Ops.ternop * scalar_arg * scalar_arg * scalar_arg
  | Binop of Ops.binop * scalar_arg * scalar_arg
  | Unop of Ops.unop * scalar_arg
  | Constant of float
  | Constant_bits of int64  (** Direct bit representation, primarily for uint4x32 *)
  | Embed_index of Indexing.axis_index
[@@deriving sexp_of, equal, compare]

(** Stored-value operand of {!Round_read}: a tensor or dynamic load, a merge-buffer load, a local's
    read, a [Local_scope] (whose local holds its value at its node's precision), a literal, or
    another rounding (nested so multi-step narrowing preserves intermediate precisions in order). *)
and read =
  | Read_local_scope of {
      id : scope_id;
      body : t;
      orig_indices : Indexing.Index_vec.t;
      mint : scope_mint;
    }
  | Read_local of scope_id
  | Read_get of Tnode.t * Indexing.Index_vec.t
  | Read_get_dynamic of {
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
      dyn_axis : int;
      dyn_value : scalar_arg;
    }
  | Read_merge_buffer of Tnode.t * Indexing.Index_vec.t
  | Read_constant of float
  | Read_constant_bits of int64
  | Read_round of read * Ops.prec
[@@deriving sexp_of, equal, compare]

and scalar_arg = scalar_t * Ops.prec [@@deriving sexp_of, equal, compare]
(** The argument precision is preserved in heterogeneous precision operation arguments, and is
    ignored (overridden) in homogeneous precision operations. *)

and carried = { prev : scope_id; next : scope_id; init : scalar_t }
[@@deriving sexp_of, equal, compare]
(** One loop-carried scalar of a {!t.Scan_loop}: read as [prev], written as [next], rotated
    [prev := next] after each iteration, [prev := init] before the first. Both ids name the same
    virtual node, whose precision is the state's precision. *)

(** Ordered read-only Low_level traversal. Every policy decision is mandatory. Statements are
    visited before children and after their reads; Seq is left-to-right. Tile_mma descends through
    its equivalent fallback. A Prune skips children AND the after hook. Hooks may prune Tile_mma or
    Scan_loop when the consumer treats them as opaque.

    [Visit] discarded operands is structural; [Skip] follows rendering. Gated operands are visited
    in source order (both Where arms) by default. [Skip] gated operands skips the entire subtree,
    including hoisted definitions: it is NOT an execution floor. The arms of a
    {!Ops.Cond_and_one_arm} ternary -- exactly one of which evaluates per visit -- reach the
    [branches] hook as one continuation each (in source order, under [gated]), with the ternary
    itself as [select]; the default ({!Access_fold.val-hooks}'s) folds them in sequence, and a
    consumer with a branch algebra (a per-arm maximum, gh-ocannl-1451; the union of a select the
    backend blends, gh-ocannl-1775) supplies its own reduction there. Scope bodies reset [gated]
    because definitions hoist, while preserving statement guards. Dead-loop bodies visited
    structurally carry [live=false]; this does not evaluate constant guards or perform cleanup's
    placement-dependent setter elimination.

    Scan init assignments precede the body; rotation assignments follow it. With
    [scan_implicit = Skip], init expressions are still visited but synthetic Set_local events are
    absent. Scans must satisfy [validate_scan_loops] (in particular nonempty ranges). The fold
    visits a loop body once, not once per iteration; rotation events describe value dependencies
    rather than simulating simultaneous assignment. [implicit] identifies synthetic statements and
    their descendants; [scope_depth] counts Local_scope bodies; [loops] lists the enclosing
    [For_loop] / [Scan_loop] binders, innermost first (a scan's init expressions sit outside its
    binder, its body and rotations inside).

    [local_scopes = Emitted e] (gh-ocannl-2213) visits scope bodies in the order the renderer emits
    them instead of operand order. [C_syntax.pp_local_defs] emits a statement's top-level scope
    definitions ahead of the statement -- the unconditional ones, then the conditional ones under
    their [if]s -- in an order decided by {!Scope_order.val-plan}, and that order depends on the
    backend (which selects blend) and on the precision each scalar renders at, so it is [e]'s to
    give: {!Scope_order.emission} over the backend's {!Scope_order.oracle}. At each rendering unit
    -- a [Set], [Set_local] (a scan's init included), [Set_from_vec], an [If]'s condition, and a
    [Set_dynamic]'s index and value together -- the fold visits each top-level scope ONCE at its
    definition position, in [e]'s order: [scalar] and [after_scalar] see the [Local_scope] node
    there, with [placement] set, around its body. Then it walks the unit's operands in operand
    order, where a top-level [Local_scope] is a leaf no hook is shown again (its value is a read of
    the local). A definition under a condition is [gated]. [Emitted] refuses
    [discarded_operands = Visit] (an operand the renderer never renders has no emission position)
    and {!Access_fold.fold_scalar} (a bare expression is no rendering unit). *)
module Access_fold : sig
  type visit = Visit | Skip
  type guards = Track | Ignore
  type implicit = Explicit | Scan_init | Scan_rotate

  type binder = {
    index : Indexing.symbol;
    from_ : int;
    to_ : int;
    axis : axis_type option;  (** [None]: a [Scan_loop]'s index. *)
  }

  type placement =
    | Unconditional
    | Conditional of int
        (** Emitted under the [if] of the statement's [n]th conditional group, counted from 0:
            definitions of one group share its block. *)

  type emission = { order : t -> scalar_t list -> (int * placement) list }
  (** [order unit roots]: the scope ids of the top-level [Local_scope]s of the rendering unit
      [unit], whose scalars are [roots] (in operand order), in emission order with their placements.
  *)

  type scopes = Visit | Skip | Emitted of emission

  type policy = {
    discarded_operands : visit;
    gated_operands : visit;
    dead_loops : visit;
    local_scopes : scopes;
    guards : guards;
    scan_implicit : visit;
  }

  val structural : policy
  (** All-[Visit] structural policy ([discarded_operands = Visit], [gated_operands = Visit],
      [dead_loops = Visit], [local_scopes = Visit], [guards = Ignore], [scan_implicit = Skip]). *)

  type context = {
    live : bool;
    guards : scalar_arg list;
    gated : bool;
    arm : bool;
        (** Under a [Where] arm: unlike a gate's, the scope bodies there run under the select's
            condition (gh-ocannl-2145), so they stay [gated]. *)
    scope_depth : int;
    implicit : implicit;
    loops : binder list;
    placement : placement option;
        (** Under [Emitted]: the placement of the innermost scope definition the walk is at or
            inside. *)
  }

  type 'a descent = Continue of 'a | Prune of 'a

  type 'a hooks = {
    statement : context -> 'a -> t -> 'a descent;
    scalar : context -> 'a -> scalar_t -> 'a descent;
    after_statement : context -> 'a -> t -> 'a;
    after_scalar : context -> 'a -> scalar_t -> 'a;
    branches : context -> 'a -> select:scalar_t -> ('a -> 'a) list -> 'a;
  }

  val hooks : unit -> 'a hooks
  val fold : policy:policy -> hooks:'a hooks -> init:'a -> t -> 'a

  val fold_scalar : policy:policy -> hooks:'a hooks -> init:'a -> scalar_t -> 'a
  (** [fold] entered at an expression, in the top-level context. Not under [Emitted]. *)
end

(** Closed semantic classification of a {!t} statement's immediate effect (gh-ocannl-2536).

    Together with {!Access_fold.fold}'s descent, {!classify_statement} is the sole exhaustive match
    site on {!t} for shared analysis walks: this module's and [Schedule]'s effect-sensitive walks
    match exhaustively on {!statement_class} with no fail-open wildcard
    (test/operations/access_fold.ml pins the classification). *)
type statement_class =
  | Zero_write of Tnode.t  (** Whole-node zeroing ([Zero_out]). *)
  | Indexed_write of Tnode.t * Indexing.Index_vec.t
      (** Statically-indexed buffer write ([Set], [Set_from_vec]). *)
  | Dynamic_write of Tnode.t  (** Dynamically-indexed scatter ([Set_dynamic]). *)
  | Cooperative_write of { d : Tnode.t; a : Tnode.t; b : Tnode.t }
      (** Cooperative tile multiply-accumulate ([Tile_mma]), writing [d] and reading [a] and [b]
          directly in its header alongside its scalar [fallback]. *)
  | Benign  (** Inert statement with no runtime effect or children ([Noop], [Comment]). *)
  | Structural
      (** Unconditional structural composition or counted loop whose children {!Access_fold} visits
          ([Seq], [For_loop]). *)
  | Local_write  (** Assignment to a scope local ([Set_local]); owns no context buffer. *)
  | Local_decl
      (** Statement-level local declaration ([Declare_local]); owns no context buffer but blocks
          virtualization capture. *)
  | Guard  (** Conditional statement guard ([If]). *)
  | Scan  (** Loop with loop-carried state ([Scan_loop]). *)
  | Sync_effect
      (** Synchronization barrier/fence with no direct buffer access ([Workgroup_barrier]); blocks
          virtualization, speculation, and zero motion. *)
  | Opaque_effect
      (** Opaque effect whose buffer accesses cannot be enumerated ([Staged_compilation]); blocks
          virtualization, speculation, buffer-liveness aliasing, and zero motion. *)

val classify_statement : t -> statement_class
(** Classify the immediate effect of a statement (not recursively over sub-statements). *)

val direct_write : t -> Tnode.t option
(** The tensor node a statement writes itself (not through a sub-statement): [Set], [Set_dynamic],
    [Set_from_vec], [Zero_out], and a [Tile_mma]'s accumulator [d] (its [fallback] is the same
    write, spelled scalar). Derived directly from {!classify_statement}, so write classification has
    one owner (gh-ocannl-1451, gh-ocannl-2536). *)

val map_stmt_children :
  stmt:(t -> t) ->
  scalar:(scalar_t -> scalar_t) ->
  ?idx:(Indexing.axis_index -> Indexing.axis_index) ->
  t ->
  t
(** One-layer structural child map (gh-ocannl-2536): rebuilds a statement with [stmt] applied to its
    sub-statements, [scalar] to its scalar operands and, when given, [idx] to each of its
    {!Indexing.axis_index}es (write indices and a [Tile_mma]'s [d]/[a]/[b] base indices). Loop
    binders, [Tile_mma.lane] and every other field are copied. Exhaustive on {!t}, as
    {!map_scalar_children} is on {!scalar_t}, so adding a constructor breaks compilation in these
    two rather than in every rewriting pass that would otherwise duplicate the reconstruction: a
    rewriter intercepts the statement constructors it customizes (binder shadowing, hardware-loop
    elimination, replica remapping, [Tile_mma.lane] renaming) and delegates the rest here. [scalar]
    receives each scalar operand whole, so a rewrite inside expressions ([Embed_index] folding, say)
    belongs in the [scalar] callback, which delegates the rest to {!map_scalar_children}, as
    {!map_indices} does.

    Children are mapped left to right, in the order the constructor declares them (row D1 of
    gh-ocannl-2666): [Seq]'s first statement before its second, a [Scan_loop]'s carried initializers
    (in list order) before its body, an [If]'s condition before its body, a write's indices before
    its operands, a [Tile_mma]'s [d], [a], [b] indices before its [fallback]. An effectful callback
    (one minting symbols, scopes or nodes) can rely on it.

    Without [idx], a node with no mapped child (a leaf, a [Get], a [Get_merge_buffer]) is returned
    as it is, and a [Tile_mma] keeps its operand pairs. *)

val map_stmt_bodies : stmt:(t -> t) -> t -> t
(** The statement-position half of {!map_stmt_children} (row D3 of gh-ocannl-2666): maps only the
    sub-statements ([Seq]'s two, a loop's, a scan's or a guard's body, a [Tile_mma]'s [fallback]),
    left to right, and copies every scalar operand, carried initializer and index. A statement with
    no sub-statement is returned as it is. For walks that never enter scalar positions. *)

val scalar_of_read : read -> scalar_t
(** Total one-layer projection of a {!read} to its {!scalar_t} counterpart. *)

val read_of_scalar : scalar_t -> read option
(** Partial inverse of {!scalar_of_read}: [Some r] when the scalar is a stored-value form
    representable as a {!read}, [None] for arithmetic or [Embed_index]. *)

val map_read_children :
  stmt:(t -> t) ->
  scalar:(scalar_t -> scalar_t) ->
  read:(read -> read) ->
  ?idx:(Indexing.axis_index -> Indexing.axis_index) ->
  read ->
  read
(** One-layer structural child map over {!read}, matching {!map_scalar_children}'s left-to-right
    order: [Read_get_dynamic]'s indices before [dyn_value], [Read_local_scope]'s [body] before
    [orig_indices], and [Read_round]'s inner read via [read]. Without [idx], leaves with no mapped
    child are returned physically. *)

val descend_read :
  stmt:(t -> t) ->
  scalar:(scalar_t -> scalar_t) ->
  ?idx:(Indexing.axis_index -> Indexing.axis_index) ->
  read ->
  read
(** Recursive child descent over {!read} for passes that only rewrite indices, statements, or nested
    scalars (dynamic indices) without transforming {!read} constructors themselves. *)

val map_scalar_children :
  stmt:(t -> t) ->
  scalar:(scalar_t -> scalar_t) ->
  read:(read -> read) ->
  ?idx:(Indexing.axis_index -> Indexing.axis_index) ->
  scalar_t ->
  scalar_t
(** The scalar half of {!map_stmt_children}, with the same left-to-right contract: operands in
    order, a [Get_dynamic]'s indices before its [dyn_value], a [Local_scope]'s body before its
    [orig_indices], and a [Round_read]'s operand via [read] (which corresponds to the
    [scalar (scalar_of_read r)] visit in {!fold_scalar_children} and {!exists_scalar_children}).
    With [idx], an [Embed_index]'s index is mapped too. *)

val fold_stmt_children :
  stmt:('a -> t -> 'a) ->
  scalar:('a -> scalar_t -> 'a) ->
  ?idx:('a -> Indexing.axis_index -> 'a) ->
  init:'a ->
  t ->
  'a
(** The read-only twin of {!map_stmt_children} (row D1 of gh-ocannl-2666): folds over exactly the
    children the map maps, in the same order, one layer deep. A walker recurses through its own
    [stmt]/[scalar] and intercepts the constructors it decides on. A walker where a new constructor
    must force a decision keeps its exhaustive hand match instead. *)

val fold_scalar_children :
  stmt:('a -> t -> 'a) ->
  scalar:('a -> scalar_t -> 'a) ->
  ?idx:('a -> Indexing.axis_index -> 'a) ->
  init:'a ->
  scalar_t ->
  'a
(** The scalar half of {!fold_stmt_children}, the read-only twin of {!map_scalar_children}. *)

val exists_stmt_children :
  stmt:(t -> bool) -> scalar:(scalar_t -> bool) -> ?idx:(Indexing.axis_index -> bool) -> t -> bool
(** Short-circuiting existential twin of {!fold_stmt_children} (row D2 of gh-ocannl-2666): tests the
    same immediate children in the same left-to-right order and stops at the first [true]. *)

val exists_scalar_children :
  stmt:(t -> bool) ->
  scalar:(scalar_t -> bool) ->
  ?idx:(Indexing.axis_index -> bool) ->
  scalar_t ->
  bool
(** The scalar half of {!exists_stmt_children}. *)

val map_indices : fidx:(Indexing.axis_index -> Indexing.axis_index) -> t -> t
(** Recursively apply [fidx] to every {!Indexing.axis_index} occurrence in a statement tree
    ([Set]/[Set_dynamic]/[Set_from_vec] write indices, [Tile_mma] [d]/[a]/[b] base indices and
    [fallback], [Get]/[Get_dynamic]/[Get_merge_buffer] read indices, [Local_scope.orig_indices],
    [Scan_loop.carried] initializers, and [Embed_index]). Leaves [Tile_mma.lane] and loop binders
    unchanged (gh-ocannl-2536). *)

val map_scalar_indices : fidx:(Indexing.axis_index -> Indexing.axis_index) -> scalar_t -> scalar_t
(** Scalar entry point of {!map_indices}. *)

type write_demand = {
  written : Tnode.t list;  (** {!direct_write} of every statement reached, program order. *)
  binders : Access_fold.binder list;  (** Every loop and scan binder reached, program order. *)
}

val write_demand : t -> write_demand
(** The one statement-position walk (gh-ocannl-1451): loops, scans, guards and sequences, in source
    order; never an expression (so never a [Local_scope] body or a scan's synthetic local
    assignments) and never a [Tile_mma]'s fallback (the statement counts atomically as its write).
    Scan bodies are entered (gh-ocannl-1134); a scan binder is reported with [axis = None]. Dead
    loops are entered: the walk is structural. *)

(** gh-ocannl-2196: where one evaluation reads a contributor -- a [Get]'s index expression, or a
    gather's static indices with its dynamic axis and spliced value. Equal keys name one cell. *)
module Read_site : sig
  (** Where a [Get] or a gather reads, as {!direct_read} returns it: [Direct] in {!t} unless one
      evaluation iterates the site's index. *)
  type direct =
    | Static of Indexing.Index_vec.t
    | Gather of { idcs : Indexing.Index_vec.t; dyn_axis : int; dyn_value : scalar_arg }
  [@@deriving compare, sexp_of]

  type t =
    | Direct of direct
    | Iterated of direct
        (** The site's index mentions a loop one evaluation iterates -- inside the right-hand side,
            or an enclosing reduction loop absent from the written indices -- so it reads a cell per
            trip, and is charged every alternative. *)
  [@@deriving compare, sexp_of]

  include Comparator.S with type t := t
end

val direct_read : scalar_t -> (Tnode.t * Indexing.Index_vec.t * Read_site.direct) option
(** The tensor node a scalar expression reads itself (not through a sub-expression), with its static
    indices and {!Read_site.direct}, or [None] (gh-ocannl-1628). Exhaustive on {!scalar_t}, the
    scalar twin of {!direct_write}, and shared by the read collector ({!val-read_charge}) and the
    buffer-access walk, so buffer-read classification (such as a gather counting its table) cannot
    drift between them. [Get_merge_buffer] reads the merge buffer rather than the node's context
    buffer and returns [None]. *)

val same_cell : Tnode.t * Indexing.Index_vec.t -> Tnode.t * Indexing.Index_vec.t -> bool
(** The same node at syntactically equal indices. *)

val scalar_mentions_symbol : Indexing.symbol -> scalar_t -> bool
(** Whether the symbol occurs anywhere in the scalar, including merge-buffer indices and
    [Local_scope] bodies. *)

type read_charge = {
  loads : Set.M(Tnode).t;  (** Contributors loaded whichever way the selects below go. *)
  sites : Set.M(Read_site).t Map.M(Tnode).t;
      (** gh-ocannl-2196: per contributor of [loads], the distinct sites this level reads it at
          (this level: the statement, [Local_scope] bodies included, or one select arm). A node read
          at [k] sites evaluates [k] cells, so {!resolve_alternatives} charges it [k] of its
          alternatives -- counting only sites no enclosing level of the same evaluation (the
          statement, an arm holding this select) already read: those are the same cells
          (gh-ocannl-2228). *)
  selects : select_charge list;  (** The value selects met at this level, program order. *)
}
[@@deriving sexp_of]
(** One evaluation's fan-in contributors with its value selects left unresolved (gh-ocannl-1874):
    which arm a short-circuiting select is charged depends on what each arm's reads expand to, which
    only the transitive inline-fanin guard knows, so the arms are kept apart and {!resolve_charge}
    picks after expansion. The analysis is cached across backends, so the backend's reading of a
    select (gh-ocannl-1775) is applied at resolution too. *)

and select_charge = {
  speculable : bool;
      (** {!speculable_select} admits it: a backend that eagerly blends loaded arms renders it as a
          blend evaluating every arm. *)
  arms : read_charge list;  (** One per arm, in order; exactly one runs where it short-circuits. *)
}

val read_charge : ?iterated:Set.M(Indexing.Symbol).t -> self:Tnode.t -> scalar_t -> read_charge
(** The one read collector (gh-ocannl-1451): the tensor nodes one evaluation of [llsc], the
    right-hand side of a setter of [self], loads -- the transitive inline-fanin guard's contributors
    (gh-573), shared by [trace_node_facts]' per-setter [setter_groups] and the guard's replay of
    stored computations. [self] and merge-buffer reads are excluded, a gather counts its table,
    projection-discarded operands are not evaluated, and a [Where]'s arms are kept apart as a
    {!select_charge}, with whether {!speculable_select} admits it. Admission is judged at the arms'
    own annotations and ahead of inlining, an over-approximation of the renderer's (which also needs
    a float compute precision, and on HIP no NaN-literal arm) that errs toward the union only. And
    [Local_scope] bodies -- hoisted, unconditional -- charge the statement whichever arm they sit
    in. Dead loops replay nothing; a [Tile_mma] is opaque. *)

val read_charge_of_proc : self:Tnode.t -> t -> read_charge
(** {!val-read_charge} of a statement: one replay of a stored computation of [self]. *)

val resolve_charge :
  blends:bool ->
  expand:(Set.M(Tnode).t -> Tnode.t -> Set.M(Tnode).t) ->
  read_charge ->
  Set.M(Tnode).t list
(** gh-ocannl-1874: a charge's contributors, each load folded in by [expand] (the transitive guard
    expands a virtual dependency into its own fan-in; charging each load as itself is [Set.add]).
    With [blends] (when the backend charges an arm union, gh-ocannl-1775) an admitted select is
    charged the union of its arms: the blend evaluates both. Any other select evaluates one arm per
    visit and is charged one: the arm whose EXPANDED reads, joined with what the evaluation was
    already charged, are the most -- choosing on direct loads under-counts an arm whose few loads
    inline a large virtual computation. A level's loads are charged before its selects.

    gh-ocannl-2098: the result is every tied widest alternative (non-empty, all of one cardinality,
    deduplicated, in [Set.compare_direct] order), never the first arm on a tie, so a select's
    spelling (its predicate inverted, its arms swapped) cannot change it. The widest members of
    {!resolve_alternatives} with [expand] lifted to one set. *)

val max_fanin_alternatives : int
(** gh-ocannl-2128: the most alternatives {!resolve_alternatives} keeps, and the inline-fanin guard
    passes downstream per node -- the bound on the beam's growth (k successive incomparable selects
    otherwise hold up to 2^k). Past it the antichain, ordered by cardinality descending then
    [Set.compare_direct], keeps its first [max_fanin_alternatives - 1] members and unions the rest
    into one: a superset of real paths, so a capped charge can only be higher. *)

val resolve_alternatives :
  blends:bool ->
  expand:(Set.M(Tnode).t -> Tnode.t -> Set.M(Tnode).t list) ->
  read_charge ->
  Set.M(Tnode).t list
(** gh-ocannl-2128: every MAXIMAL alternative of the charge -- the antichain under inclusion, in the
    order {!max_fanin_alternatives} names, at most that many. [expand acc q] folds load [q] into the
    alternative [acc], one result per alternative of [q] (the transitive guard maps [acc] across a
    virtual dependency's own alternatives). Pruning to the antichain is exact, since [A ⊆ B] implies
    [A ∪ X ⊆ B ∪ X]: a narrower path is kept while it may still become the widest once the rest is
    joined. Reading and admission as for {!resolve_charge}. A load at a site an enclosing level
    already read is not expanded again (gh-ocannl-2228): every path entering the arm already carries
    that cell's alternative. A re-read in a sibling select or a sibling arm still is (a path carries
    one arm), the materializing direction. *)

type replay_facts = {
  replay_reads : Set.M(Tnode).t;
      (** Every tensor node one replay may load, [self] excluded — all operands, not the cost
          collector's wider arm ({!resolve_charge} of {!read_charge_of_proc} answers a cost
          question). *)
  replay_merge_reads : bool;
      (** The replay reads a merge buffer (the inliner's own taint predicate, or a merge read in
          [self]'s setters). *)
  replay_free_symbols : Set.M(Indexing.Symbol).t;
      (** Index symbols no loop of the replayed code binds: static (launch) indices of the routine
          that stored the computation. *)
}

val replay_facts : ?placements:Tnode.Placements.open_ -> self:Tnode.t -> t -> replay_facts
(** gh-ocannl-777: what one replay of a stored computation of [self] reads, for
    [Context.observability]. Only the statements the inliner's instantiation keeps are visited —
    loops (a dead one replays nothing), [self]'s own setters, scope-local assignments — so the
    sibling setters a shared-loop body carries cannot contribute a read or a symbol. With placement
    information, a scope cleanup retracts contributes its buffer target and original indices. *)

module Canonical_render : sig
  (** gh-563: the one canonical rendering of lowered code, shared by both digest consumers —
      {!analysis_cache_stats}' cache (keyed inside [optimize]) and [Schedule_cache.canonicalize]
      (schedule replay across sessions).

      The walk is the same for both: index / scalar / statement emission, loop-binder tokens,
      local-scope alpha renaming, comment skipping, opaque-statement handling. What deliberately
      differs is the identity {!policy} — the analysis cache keys tensor nodes and static symbols by
      identity (a hit reuses the stored code verbatim), the schedule cache alpha-renames everything
      (a hit replays a schedule onto a different-but-isomorphic lowering).

      Both digests are correctness-critical, so keep the split honest: a new {!t} / {!scalar_t}
      construct is rendered in the walk and only there (the matches are exhaustive, so omitting it
      breaks the build); a new digest-relevant {i fact} enters the walk if it belongs to the code
      itself, or exactly one {!policy} field / one consumer preamble if it is an identity choice or
      a consumer-specific companion. *)

  (** How [Tile_mma] enters the rendering. *)
  type mma_policy =
    | Opaque_mma
        (** Mark the rendering incomplete and emit a placeholder — the consumer's guarantees do not
            extend to the construct. *)
    | Structural_mma  (** Render operands, extents, lane and fallback body. *)

  type policy = {
    emit_tn : Tnode.t -> unit;  (** Render a tensor node reference. *)
    emit_free_sym : Indexing.symbol -> unit;
        (** Render a symbol that is in the scope of neither an enclosing loop binder nor
            {!initial_tokens} — including a reference after its loop exited (gh-ocannl-1403). *)
    on_bind_loop : Indexing.symbol -> id:int -> shadowed:bool -> unit;
        (** Called when a [For_loop] / [Scan_loop] binder mints the token ["b<id>"]. [shadowed] iff
            the symbol was bound before in this walk — by an enclosing binder, an exited one, or
            {!initial_tokens}: a duplicated binder makes symbol references ambiguous. *)
    mark_incomplete : unit -> unit;
        (** Called when an opaque construct makes the rendering an unfaithful summary of the code.
        *)
    mma : mma_policy;
    initial_tokens : (Indexing.symbol * string) list;
        (** Symbols pre-bound to a rendering token before the walk — the static indices, for the
            consumer that renders them positionally. *)
  }

  val emit : buf:Buffer.t -> policy -> t -> unit
  (** Appends the canonical rendering of the code to the buffer. Deterministic: the caller digests
      the buffer, usually after its own preamble and companion sections. *)
end

val is_pure_index_conjunction : scalar_t -> bool
(** Recognizes [And] or eager [Mul] of two signed-index comparisons (or folded 0/1 constants). This
    identifies the Boolean product used by range guards for narrowing and partitioning; arbitrary
    numeric multiplication is opaque. It does not prove that index arithmetic is total: the
    simplifier separately checks the active domains before replacing [And] with [Mul]. *)

val scalar_precision : scalar_t -> Ops.prec
(** The precision of a scalar value: its origin tensor node's storage precision for a read, a local
    or a scope, the precision annotating the (first) operand of an operation, [single] for a
    [Constant], [int64] for [Constant_bits] and the index precision for an [Embed_index]. *)

val operand_eval_precisions : eval:Ops.prec -> Ops.op -> Ops.prec array -> Ops.prec array
(** Evaluation precisions of the direct operands, in operand order. [eval] is the enclosing slot's
    precision, not the operator's annotation. Homogeneous operands inherit it; heterogeneous
    operands keep their annotations, except [Where]'s value arms, which inherit [eval]. Backend
    compute widening belongs to the renderer. Raises [Invalid_argument] if the array has the wrong
    arity. *)

val neutral_scalar : Ops.prec -> Ops.binop -> scalar_t
(** {!Ops.neutral_elem_at} as a scalar, a [Constant] or a [Constant_bits]. *)

val apply_op : Ops.op -> scalar_t array -> scalar_t
val flat_lines : t list -> t list

val unflat_lines : t list -> t
(** Right-nests the statements along {!Seq}, dropping every [Noop]; [Noop] when none remain. *)

val nonempty_stmts : t -> t list
(** Flattens [llc] along {!Seq} and drops [Noop] and [Comment _] statements. *)

val guarded_accum_scope : tn:Tnode.t -> idcs:Indexing.Index_vec.t -> scalar_t -> scope_id option
(** gh-ocannl-2500: [Some id] when the value of [Set { tn; idcs; llsc }] is a [Schedule_minted]
    [Local_scope] [id] whose body opens by loading [tn[idcs]] into [id] and whose remaining updates
    to [id] are not guaranteed to run (e.g. under a peeled [If] guard, or a dead loop). Writing such
    a scope back unconditionally stores an untouched cell, and narrowing a widened value back to
    storage can canonicalize NaN payloads (E5M2 [0x7d -> 0x7f] on cc) or saturate infinities (CUDA).
    [C_syntax] guards the store with a per-scope touched flag; [Schedule.Privatize] refuses a wide
    tile that would absorb such a scope (gh-ocannl-2546). *)

val loop_over_dims : int array -> body:(Indexing.Index_vec.t -> t) -> t
val unroll_dims : int array -> body:(Indexing.Index_vec.t -> offset:int -> t) -> t

val loop_over_padding_region :
  dims:int array -> padding:Ops.axis_padding array -> body:(Indexing.Index_vec.t -> t) -> t
(** Generate loops that iterate only over the padding margins of a tensor. For dimensions with
    padding, generates separate loops for left margin, middle (recursing), and right margin, each
    binding its own fresh symbol (gh-ocannl-1384). The middle region continues recursing to find
    padding in other dimensions. *)

val has_accumulation : t -> bool
(** Whether the tree carries a read-modify-write accumulation: some [Set] (resp. [Set_local]) reads
    its own target — a loop-carried dependency through memory when the written cell does not vary
    with an enclosing loop. Conservative: [Local_scope] contents count as reading anything, and
    [Tile_mma] and (gh-466) [Set_dynamic] accumulate by construction. Used by the autotune menu and
    by codegen fallbacks that must not assert iteration independence (e.g. vectorization pragmas)
    over an accumulating body (gh-ocannl-468). *)

val scalar_mentions_tn : merge_buffer:bool -> Tnode.t -> scalar_t -> bool
(** Whether the scalar reads the node anywhere, descending into scope bodies and dynamic index
    values (gh-ocannl-639, gh-466). [merge_buffer] decides whether a [Get_merge_buffer] read of the
    node counts: it names the node but reads a separate staging buffer, not the node's own cells.
    With [~merge_buffer:false] it certifies that an accumulation's contribution is free of the
    accumulator's storage, which licenses holding the accumulator out of memory across the
    reduction; a caller that must refuse anything naming the node passes [true] (gh-ocannl-2827). *)

val code_mentions_tn : merge_buffer:bool -> Tnode.t -> t -> bool
(** The statement-body counterpart of {!scalar_mentions_tn}: any read or write of the node, a
    [Tile_mma]'s [d], [a] and [b] included, with the same [merge_buffer] choice. Blind to a
    [Staged_compilation] callback's accesses: pair it with {!has_staged_compilation} wherever a "no"
    has to mean "never accessed". *)

val touched_tns_in_order : t -> Tnode.t list
(** The nodes {!code_mentions_tn} [~merge_buffer:false] reports, each once, in the order the code
    first touches them (gh-ocannl-1473). A function of the code alone, independent of node uids and
    of any hash-table traversal, so two fresh builds of one program list corresponding nodes at the
    same positions -- the order kernel parameters and local declarations are emitted in. Equally
    blind to [Staged_compilation]. *)

val has_staged_compilation : t -> bool
(** Whether the code holds a [Staged_compilation] anywhere, scalar positions included: a callback
    whose emitted code no analysis can inspect, so it may access any node. *)

val accum_update_parts :
  tn:Tnode.t -> idcs:Indexing.Index_vec.t -> scalar_t -> (Ops.binop * scalar_t) option
(** The accumulation-update statement shape [tn[idcs] = op(tn[idcs], contrib)] (or its FMA form)
    over an associative-commutative [op], with [contrib] free of [tn]; returns [(op, contrib)]. The
    single source of truth shared by [C_syntax]'s widened renderings and
    [Schedule.Unroll ~materialize:true]'s scope-form unrolling (gh-ocannl-639), so "what counts as
    an accumulation" cannot drift between the schedule transform and the emission. *)

val subst_accum_read :
  tn:Tnode.t -> idcs:Indexing.Index_vec.t -> id:scope_id -> scalar_t -> scalar_t
(** Retarget an {!accum_update_parts}-shaped update's read of [tn[idcs]] to the scope local [id].
    Raises on any other shape. *)

val scalar_reads_scope : id:scope_id -> scalar_t -> bool
(** Whether the scalar reads the scope local [id], descending into nested scope bodies — the
    scope-local counterpart of {!scalar_mentions_tn} [~merge_buffer:false]. Distinguishes a
    scope-opening init (a [Set_local] whose value is free of the local) from a self-referential
    update. *)

val accum_local_update_op : id:scope_id -> scalar_t -> Ops.binop option
(** The reduction operator of a scope-local update in either spelling: the plain
    {!accum_local_update_parts} form, or virtualization's guarded-read form
    [Where (index-only cond, update, Get_local id)] (possibly nested per guard condition). The
    residency classifier's recognizer (gh-ocannl-663): the guarded form is a reduction for
    accumulator-width purposes but does NOT decompose into an unguarded [(op, contrib)], so it is
    deliberately not part of {!accum_local_update_parts} or of [scope_updates_reduce_op]'s hoist
    license. *)

val select_arm_is_load_free : scalar_t -> bool
(** Whether evaluating the arm can be done using literals, indices and scalar locals
    (gh-ocannl-2427). Inspect evaluated operands and arm-local definitions. A definition in a
    [Where] arm can move outside its guard when the select blends. Opaque or effectful statements
    decline. *)

val speculable_select : cond:scalar_t -> arms:scalar_arg list -> bool
(** Whether a value select — a [Where], or a gated operator ([Relu_gate], [Satur01_gate]) — may
    evaluate every one of its [arms] whatever [cond] says, so that a backend can render it as a
    branchless blend (gh-ocannl-1622; [C_syntax]'s [select_blend_syntax] hook). Pass the arms at the
    select's result precision.

    The invariant it rests on: lowering emits a read that can be out of range only under a guard of
    its own, and every such guard either compares embedded indices — gh-504's clamp conditions,
    virtualization's range and unit-solve conditions, [Schedule]'s tile, fragment and pad masks — or
    protects a [Get_dynamic] (gh-343's gather guard, whose condition is a data value). So:
    - [cond] must not mention an [Embed_index] (read syntactically: a guard is spliced in place,
      never routed through a [Local_scope]); a select over an index comparison stays
      short-circuiting even when it is a user's mask, which is safe and only forgoes the blend;
    - no arm may contain a [Get_dynamic], nor a [Div] / [Mod] that renders at an integer precision
      (which can trap) — judged at the precision [C_syntax] renders each operand at, not at the
      operand's own annotation, which a homogeneous operator overrides;
    - a nested conditional operator is walked whole, arms included: evaluated eagerly, its own
      condition can hold where the enclosing one did not, so everything under it is reachable. (An
      index guard nested inside stays [?:] and still protects its read: its condition says exactly
      whether the read is in range, whatever the enclosing select says.)

    [Local_scope] bodies are hoisted ahead of the statement and run unconditionally already, so a
    scope reference is a plain local read. Admitting an instance evaluates an arm the classifiers
    ({!Ops.val-ternop_conditionality}, {!Ops.val-binop_conditionality}) call conditional: their
    floors stay floors, [Affine]'s [a_gated] stays a conservative over-approximation, and
    [Cost_model]'s upper walk, which charges both arms, stays an upper bound (flagged approximate:
    it reads no backend, and CUDA and Metal still short-circuit). The inline fan-in guard
    ({!resolve_charge}) charges a single arm, chosen after transitive expansion (gh-ocannl-1874),
    only where the backend can skip loaded arms. A backend that eagerly blends loaded arms charges
    an admitted select's arms by their union (gh-ocannl-1775). A load-free blend adds no loads to
    that charge. *)

val float_valued : scalar_t -> bool
(** gh-ocannl-1785: whether the expression, evaluated at an INTEGER compute precision, is
    float-valued -- the one reading of {!Ops.unop_integer_valuation} and its siblings over an
    expression tree. A real-valued operator is; an operator that follows its operands is when one of
    its value operands is; a projection is its selected operand; everything else (a leaf, a
    [Local_scope] read, a truth value, [Mod], the heterogeneous and refused operators) is not.
    [C_syntax] renders by it -- computing a float-valued subexpression in float and converting it
    once, at the store or scope holding it or at a [Mod] operand -- and the simplifier keeps the
    scope boundaries and folds that conversion depends on. Meaningless at a float precision, where
    every value is a float. *)

val rounded_read_prec : t -> Tnode.t -> Ops.prec option
(** The precision the code rounds some read of the node to ([Round_read]), if it does:
    (gh-ocannl-1975). What a schedule has to know about an operand a recognizer sees through. *)

val mentions_rng_conversion : scalar_t -> bool
(** Whether an RNG conversion occurs in the expression, stopping at scopes and dynamic indices. Such
    a conversion picks its result type and the random bits it consumes from the precision it renders
    at, so the expression renders at its target's storage precision and an accumulation carrying it
    keeps a storage-width accumulator. *)

val rendered_store_prec :
  comp_prec:(Ops.prec -> Ops.prec) -> store_prec:Ops.prec -> scalar_t -> Ops.prec
(** The precision at which a [Set] or [Set_dynamic] renders its value. An RNG conversion pins
    storage precision. A leaf, an explicit round, or a transparent wrapper around either also uses
    storage precision so a copy stays a copy. Other expressions use the backend's [comp_prec] to
    keep arithmetic intermediates wide. *)

val typed_at : prec:Ops.prec -> scalar_t -> bool
(** Whether the expression, rendered at the float precision [prec], has that precision's C type --
    the one owner of the question (gh-ocannl-1958). Rendered at a precision is not typed at it, and
    a local's declaration is a conversion the expression alone does not make, so a scope over a
    value rendered wider is not collapsed, by {!simplify_llc} (whatever the numerics) or by the
    renderer. [Recip], [Recip_sqrt], [Not] and the gates use their arithmetic precision's numeric
    type on every dialect. Narrow arithmetic is typed either way: at storage width its text rounds
    the result; under wide compute the local and expression agree on single. On cc, [Tanh_approx]
    uses [tanhf], which is a float at double, and the Threefry operators return packed integers
    rather than a float. A truth is C [int] (Metal [bool]) at every precision: the renderer, which
    sees no slot, leaves it, and {!simplify_llc} keeps it only under a [Div], where two would divide
    integers, since its conversion to float is exact. The operators are a list, not a default.
    [op_table_compile] checks the claim against every backend's compiler, through
    [C_syntax.Result_type_probes] (gh-ocannl-2117). *)

val narrowing_read : scope_prec:Ops.prec -> scalar_t -> bool
(** Whether a scope of precision [scope_prec] holding this value is a cast that rounds: a narrow
    float scope over a read -- of a tensor node or of another scope -- at a precision that does not
    widen exactly into it (gh-ocannl-1866). This is what a virtual cast twin lowers to, an identity
    of its master. {!simplify_llc} turns such a scope over a plain load, or over another rounding,
    into a [Round_read] in the expression (gh-ocannl-1975, gh-ocannl-2871), where the schedule's
    recognizers and the vectorizer see it, and keeps any other as a scope; code generation gives
    that its node's storage precision, so that the read rounds as the materialized node's store
    does, wherever compute is wider than storage. A [uint4x32] source is not a cast: a conversion
    from it is keyed by where it renders. Narrow arithmetic is not covered: it computes at the
    compute precision on purpose (gh-ocannl-517). *)

val accum_update_widens : tn:Tnode.t -> idcs:Indexing.Index_vec.t -> scalar_t -> bool
(** Whether code generation holds this update's accumulator at the backend's accumulator residency:
    an {!accum_update_parts} accumulation, free of RNG conversions ({!mentions_rng_conversion}),
    with routine logging off. Any other update — a non-reduction recurrence, a mixed-operator
    update, an RNG-bearing one — narrows to storage at every step in the serial rendering, and a
    [Schedule.Privatize] tile taking it over stays at storage precision too (gh-ocannl-1116). *)

val accum_base_widens :
  tn:Tnode.t ->
  idcs:Indexing.Index_vec.t ->
  [ `Update of scalar_t | `Scope of scope_id * t list ] ->
  bool
(** For a base {!peel_accum_nest} reached: whether code generation holds it at the accumulator
    residency — {!accum_update_widens} for a raw update; for a scope-form base, routine logging off
    and no RNG conversion in its scope local's assignments. *)

val accum_local_update_parts : id:scope_id -> scalar_t -> (Ops.binop * scalar_t) option
(** The reduce-shaped update of a scope LOCAL, [local = op(local, contrib)] (or its FMA form) with
    [contrib] free of the local — [subst_accum_read]'s output shape; returns [(op, contrib)]. The
    SIMD reduction rendering uses it to fold vector chains into a widened accumulator's scope local
    (gh-ocannl-639), and {!peel_accum_nest}'s scope-form validation is built on it. *)

type thread_storage = [ `Device | `Shared | `Thread ]
(** How a node's storage is shared across the threads a hardware binding creates: device-resident
    (every thread of the launch), workgroup-shared (the threads of one block), or thread-private (a
    per-thread local array, which no binding can race). The tags are spelled as the tile-MMA address
    space [C_syntax.mma_space] spells them, so the fragment-operand sites answer the same question
    by coercing this classifier rather than repeating it. *)

type thread_slot = [ `Grid | `Workgroup ] * int [@@deriving sexp_of, equal]
(** One coordinate of thread identity: the hardware dimension a bound loop occupies
    ({!hardware_axis_info}'s kind and slot). *)

val unseparated_thread_write :
  active:thread_slot list ->
  thread:(Indexing.symbol -> thread_slot option) ->
  deferred:(Indexing.symbol -> bool) ->
  storage:(Tnode.t -> thread_storage) ->
  t ->
  (Tnode.t * Indexing.Index_vec.t * string) option
(** The legality of a hardware binding, as a query on the written cell (gh-ocannl-959). [active] is
    the launch's thread identity, one coordinate per slot some register-bound loop of extent above
    one occupies; [thread] names every bound loop and its slot — the register-bound ones and cc's
    pool-parallel outermost [Grid] loops, a per-loop binding; [deferred] the bound loops whose
    separation another call judges (a reduce lane left to its own rendering: it still covers its
    slot). The first store in the kernel to storage the threads share that two threads may own, with
    the reason: an active slot with no bound loop enclosing the store (every coordinate of the slot
    executes it), or a cell whose index map does not {!Affine.separates} the enclosing thread
    symbols over every loop symbol in scope — mentioning a bound axis is not separating it
    ([acc[i + j]] under two bound axes, [acc[i + k]] under a bound [i] and a serial [k]). Guards
    narrow the environment as gh-ocannl-566's simplifier narrows it: [If (i < 16)] shrinks the range
    the radix argument sees and [If (i == 0)] pins [i] to one thread along that axis alone. A [Grid]
    axis is not a thread of workgroup-shared storage (one block, one copy). What is judged is the
    store's own threads: whether other statements' threads touch the cell across a barrier is
    dependence analysis, the obligation of whoever mints the pin or the binding, as it was for every
    store before this rule. Reads play no part: a store every thread performs to one cell is a
    write-write race whatever the values. A dead level and a false guard execute nothing; a
    [Set_dynamic] is judged by its static slots, a [Set_from_vec] by its aligned run blocks, a
    [Zero_out] as a store of every cell, a [Tile_mma] through its [fallback] with its own [lane]
    excused (gh-ocannl-960). The whole kernel is walked. The renderer asks this at every binding it
    emits: for the kernel's [Grid]/[Workgroup] axes before rendering, and for a [Workgroup_reduce]
    lane the warp shuffle cannot own, before falling through to the plain binding. *)

val has_accumulating_cell : t -> bool
(** Whether the tree holds a SELF-RECURRENCE: some [Set] whose value reads the very cell it writes
    (gh-ocannl-733). This is what makes the localizing peel a live question at a level, and it is
    the predicate the peel census gates on. Narrower than {!has_accumulation} in two ways, both
    deliberate: the recurrence is on the CELL rather than on the node, and a [Local_scope] counts
    only when its body actually reads that cell — {!has_accumulation} must count every scope
    conservatively, being the predicate that decides whether iteration independence may be asserted,
    and censusing on it recorded every non-reduction virtualized scope as a declined reduction site.
    A dynamic gather may recur unless unequal fixed indices outside its runtime axis prove the cells
    disjoint; symbolic slots remain potentially aliasing. The selector's reads count too. *)

(** What {!peel_accum_nest} decided about one [If] it peeled through (gh-ocannl-733). Two shapes
    that render identically can earn different verdicts here, which is the whole point of reporting
    them: a test pinning the rendered FORM cannot tell "the guard was confined to the peeled levels"
    from "the guard mentioned an enclosing lane and the cell separated it". *)
type peel_guard_verdict =
  | Guard_confined  (** [Affine.Confined_to_peel]: the guard mentions no enclosing loop symbol. *)
  | Guard_lane_private
      (** [Affine.Lane_private_if_separated], ADMITTED: the guard mentions enclosing loop symbols
          and the accumulated cell was shown to separate them (gh-ocannl-721). Appears only in a
          report that reached a base — separation is checked there, so nothing before it can earn
          this. *)
  | Guard_lane_private_unresolved
      (** The same guard in a report that REFUSED: the peel stopped before the base could settle
          whether the cell separates the enclosing symbols — because the cell shares them
          ([Refused_cell_shared]) or because the peel never reached a base at all. Distinct from
          {!Guard_lane_private} so that a refusing report cannot read as an admitted guard beside
          its own refusal. *)
[@@deriving sexp, equal, compare]

(** Why {!peel_accum_nest} stopped, when it did (gh-ocannl-733). *)
type peel_refusal =
  | Refused_not_a_nest
      (** The level's body is neither a single peelable loop, nor a pure-index-guarded [If], nor an
          accumulation base: a sibling statement, a data-dependent guard, a non-accumulating [Set].
      *)
  | Refused_dead_level  (** A level with [to_ < from_], which performs no accesses. *)
  | Refused_guard_fixed of string
      (** [Affine.Not_peelable] with its reason: the guard's truth is fixed for the whole nest. *)
  | Refused_cell_varies
      (** The accumulation base's cell mentions a peeled level, so it is not one cell across them.
      *)
  | Refused_cell_shared
      (** An admitted [Affine.Lane_private_if_separated] guard whose cell does not separate the
          enclosing symbols, or does not stay inside the node's box over their full ranges. *)
[@@deriving sexp, equal, compare]

type peel_report = {
  levels : int;  (** Loop levels peeled before the outcome. *)
  guards : peel_guard_verdict list;
      (** The verdict of each peeled [If], outermost first. A report carrying a [refusal] never
          carries an ADMITTED lane-private verdict: those resolve to
          {!Guard_lane_private_unresolved}, since separation is decided at the base the peel did not
          reach. *)
  refusal : peel_refusal option;
      (** [None] exactly when the peel reached an accumulation base, i.e. when {!peel_accum_nest}
          returned [Some]. *)
}
[@@deriving sexp_of]
(** What one {!peel_accum_nest} call decided, beyond whether it succeeded (gh-ocannl-733).
    {!peel_accum_nest_reported} returns it beside the result, success or refusal; [C_syntax] turns
    it (through {!decide_accum_width}) into the per-routine peel census, so that a test can pin
    which DECISION produced a kernel and not only which form was rendered. *)

val peel_accum_nest :
  ?extra_level:(Indexing.symbol -> axis_type -> bool) ->
  ?dominating_guards:scalar_arg list ->
  loop_ranges:Affine.Loop_ranges.t ->
  free_of:Indexing.symbol list ->
  t ->
  (Tnode.t
  * Indexing.Index_vec.t
  * [ `Update of scalar_t | `Scope of scope_id * t list ]
  * string
  * (t -> t))
  option
(** Peel a single-statement reduction nest down to its accumulation base (gh-ocannl-639). Levels are
    Serial/[Unrolled]/[Vectorized] loops, loops [extra_level] vouches for (codegen passes a
    predicate accepting hardware-annotated reduction loops its backend serializes — the schedule
    mints pass nothing, since wrapping a hardware-annotated loop in a scope at transform time would
    break the schedule on backends that do bind the hardware dimension), and pure-index-guarded
    [If]s (the gh-490 [If (i < s)] shape and its constant-bound sibling — data-dependent guards stay
    opaque), each containing nothing else; the base is a raw {!accum_update_parts}-shaped update
    ([`Update]) or the scope form a previous rewrite minted ([`Scope]: the scope id and the update
    statements after the opening init, validated to carry ONE reduction operator — mixed-operator
    sequences are not reductions and keep their per-iteration narrowing), with the accumulated cell
    invariant across the peeled levels ([free_of] seeds the invariance check with the caller's own
    loop). [dominating_guards] enclose the caller's entire level, including the localized transfers.
    Signed affine conditions there can prove those transfers in bounds on padded iterations.
    [rebuild] re-wraps a replacement base statement in the peeled levels. The ONE definition shared
    by [C_syntax]'s localizing serial fallback and the schedule mints, so transform and emission
    cannot drift.

    A DEAD level ([to_ < from_]) is never peeled, and that refusal is load-bearing rather than
    tidiness: the body of a dead loop performs no accesses at all — the routine-interface walk
    propagates liveness as [live && to_ >= from_], so a node reached only under one is absent from
    the parameters and need not be allocated — while every form this peel licenses reads and writes
    the accumulated cell OUTSIDE the levels, unconditionally. Peeling a dead level would invent
    accesses the program does not make, possibly on an identifier the interface never declared.

    Whether a GUARD may join the peeled levels is [Affine.peel_guard]'s and [Affine.separates]'s
    answer, not this function's (gh-ocannl-722) — [rebuild] keeps the guard around the accumulating
    update only, so the localized form loads and stores outside it, and the engine is where the two
    hazards that creates are stated: a guard mentioning no peeled symbol is fixed for the whole
    nest, so the hoist invents both accesses, and one mentioning an enclosing loop symbol selects
    among that level's iterations, so lanes the guard excludes would write their unchanged local
    back over the accumulating lane's result. The second is admitted when the accumulated cell
    SEPARATES those enclosing symbols — each instance then owning a distinct cell makes the invented
    load/store pair private and idempotent (gh-ocannl-721) — which is why the cell reaches the
    decision and the peel defers it to the base.

    [loop_ranges] is {!loop_ranges} of the enclosing program, and supplies both the classification
    and the ranges: a guard symbol in it that is not peeled is an enclosing level's index, while one
    outside it is a static index parameter or a runtime extent and is harmless — which is what keeps
    gh-490's runtime-extent guard ([Assignments.extent_guard]'s [i < s], whose bound is a static
    symbol rather than a constant) peelable. Required rather than defaulted, and derived from the
    program rather than certified by the caller, so that no call site can forget it: the mints of
    [Schedule] need it as much as codegen does, since a refused mint there turns segment seams into
    narrowing points instead of merely declining an optimization.

    {!peel_accum_nest_reported} also returns what was decided. *)

val peel_accum_nest_reported :
  ?extra_level:(Indexing.symbol -> axis_type -> bool) ->
  ?dominating_guards:scalar_arg list ->
  loop_ranges:Affine.Loop_ranges.t ->
  free_of:Indexing.symbol list ->
  t ->
  (Tnode.t
  * Indexing.Index_vec.t
  * [ `Update of scalar_t | `Scope of scope_id * t list ]
  * string
  * (t -> t))
  option
  * peel_report
(** {!peel_accum_nest}, with the {!peel_report} of what it decided beside the result — how many
    levels were peeled, which verdict each peeled guard earned, and the refusal where there was one
    (gh-ocannl-733). The result alone cannot answer that: two nests differing only in whether the
    accumulated cell mentions the enclosing index peel a different number of levels under a
    different guard verdict and render the same localized kernel. {!decide_accum_width} carries it
    to codegen's per-routine peel census. *)

(** Why {!decide_accum_width} declined a base {!peel_accum_nest} reached. *)
type accum_skip =
  | Skip_debug_logging
      (** [debug_log_from_routines]: the per-step [Set] form is kept so the trace stays
          node-addressed — each step logs the source assignment and the node's cell, where a
          localized scope's steps log a codegen-minted local (gh-ocannl-2111). *)
  | Skip_dead_level  (** The level being decided is dead ([to_ < from_]). *)
  | Skip_accum_pinned
      (** The base is an update mentioning an RNG conversion ({!mentions_rng_conversion}): it
          renders at storage precision, so localizing it would change the draw rather than move it
          (gh-ocannl-517, gh-ocannl-682). *)

(** How the accumulator of one reduction level is held: {!decide_accum_width}'s answer. *)
type accum_decision =
  | Accum_not_a_nest of peel_refusal
      (** {!peel_accum_nest} reached no accumulation base under the level. *)
  | Accum_base of {
      tn : Tnode.t;
      idcs : Indexing.Index_vec.t;
      base : [ `Update of scalar_t | `Scope of scope_id * t list ];
      debug : string;
      rebuild : t -> t;  (** {!peel_accum_nest}'s rebuild of the peeled levels. *)
      report : peel_report;  (** What the peel reported. *)
      pinned : accum_skip option;
          (** [None]: the serial rendering localizes the accumulator at this level, at the backend's
              accumulator residency. [Some]: every rendering of the level keeps the storage cell's
              width, for this reason. *)
    }

val decide_accum_width :
  ?dominating_guards:scalar_arg list ->
  extra_level:(Indexing.symbol -> axis_type -> bool) ->
  loop_ranges:Affine.Loop_ranges.t ->
  index:Indexing.symbol ->
  from_:int ->
  to_:int ->
  t ->
  accum_decision
(** The accumulator-width decision of the reduction level binding [index] over [from_..to_] with
    body [t] — {!peel_accum_nest} over the body, then the declines the serial rendering applies to
    the base it reaches ({!accum_skip}). The ONE owner of that decision (gh-ocannl-1151): code
    generation asks it at every level that can localize ([decide_accum_width], in the [pp_ll] group
    in [c_syntax.ml], whose warp-shuffle, SIMD-grid and localizing-serial renderings all consume the
    answer, gh-ocannl-754), and [Schedule.Privatize] asks it of the program it was handed to choose
    its tile's width. [extra_level] is the serialized-slot predicate: a hardware-annotated loop the
    backend renders serially (no hardware index for its slot) is a peelable level like any other —
    code generation passes its own ([serialized_hardware], in the [pp_ll] group in [c_syntax.ml]);
    [loop_ranges] is {!loop_ranges} of the enclosing program, as for {!peel_accum_nest}. Pure but
    for the routine-logging flag it reads. *)

val accumulating_writes : tn:Tnode.t -> t -> t list
(** The accumulating writes of [tn] in program order — a [Set] reading its own cell (raw or
    scope-form, {!has_accumulating_cell}), a [Set_dynamic] reading its node — through the statement
    positions {!serial_accum_widths} walks (loops, guards, sequences; never a [Tile_mma] or a scope
    body), so the two lists align entry by entry. *)

type serial_accum = {
  sa_level : Indexing.symbol option;
      (** The loop at which the serial rendering localizes the write's accumulator, if any. *)
  sa_widens : bool;
      (** Whether it holds the accumulator at the backend's residency (a localized base that
          [accum_decision_widens], or a scope-form write codegen's census types wide). *)
}

val serial_accum_widths :
  serialized:(Indexing.symbol -> axis_type -> bool) -> tn:Tnode.t -> t -> serial_accum list
(** For each of {!accumulating_writes} of [tn], in the same order, what the program's SERIAL
    rendering does with its accumulator — {!decide_accum_width} asked at exactly the levels
    [C_syntax.pp_ll] asks it at, top-down, with [serialized] as the serialized-slot predicate:
    Serial, [Unrolled] and [Vectorized] levels always, [Workgroup] / [Workgroup_reduce] levels where
    [serialized] says the backend renders them serially, [Grid] levels never. The first level whose
    decision localizes a base of [tn] answers for that base; a raw write no level localizes narrows
    per step, a scope-form one is typed at the residency by codegen's census all the same.
    [Schedule.Privatize] reads its tile width off this, asked of the program its schedule was
    applied to (gh-ocannl-1151). *)

val fused_accumulation : d:Tnode.t -> di:Indexing.Index_vec.t -> scalar_t -> scalar_t option
(** gh-ocannl-998: the accumulation into [d[di]] in the fused form a tile multiply-accumulate
    computes. An [FMA] accumulating into [d[di]] is returned as is and a floating plain add of a
    product is returned as the [FMA]; [None] for an integer accumulation (gh-ocannl-824) or no
    product accumulated into [d[di]]. The sketch seeding asks it whether the register tile can
    render a site (both forms can be tiled), and {!fuse_tile_fallback} applies it. *)

val fuse_tile_fallback : d:Tnode.t -> t -> t
(** A [Tile_mma] fallback with every accumulation into [d] in its {!fused_accumulation} form: what
    [C_syntax] renders a fallback as unless the backend's compile pins contraction off
    ([C_syntax_config.compiler_contraction_off], gh-ocannl-1457). [Schedule.Tensorize] leaves the
    fallback in the form the contraction licence left it, so under a contraction-off compile the
    tile and its fallback compute the serial loop's two roundings. *)

val zero_initializer_target : t -> Tnode.t option
(** A whole-node zero, or its unconditional covering positive-zero [Expand_zero] loop nest. *)

val zero_seed_candidate :
  ?allow_workgroup_barriers:bool ->
  Tnode.t ->
  t ->
  (Tnode.t Affine.access * Indexing.symbol list) option
(** The zero-forwarding proof shared by code generation and [Schedule.Privatize]: one unconditional
    same-cell RMW pair covering the whole node. Returns its write access and every loop that repeats
    a cell; the accepting accumulator scope must contain all those loops. [allow_workgroup_barriers]
    is for [Privatize], which retains the barriers while replacing the target accesses with
    private-tile accesses. Opaque effects and [Tile_mma] are always refused. *)

val zero_fill_target : t -> Tnode.t option
(** {!zero_initializer_target}, also admitting the launch-extent guards of a hardware-mapped zero
    nest: a guard bounding an enclosing loop's own symbol trims that loop's range before the
    covering query (gh-ocannl-1257). *)

val seed_first_write : tn:Tnode.t -> t -> t option
(** [seed_first_write ~tn stmt]: [stmt], the first statement to touch [tn] after a covering zero of
    it, rewritten so that its accumulation into [tn] opens from zero itself (gh-ocannl-1257) —
    value-identical, given that zero, down to the accumulator's residency. A constant zero where no
    loop repeats a cell; the localized scope form where code generation would localize, opening at
    zero or at the cell guarded by the first iteration of the repeating loops outside the scope;
    otherwise the opening read guarded by the first iteration of the repeating ([Serial]/[Unrolled])
    loops. A guard is placed only where the loops it ranges over iterate no more times than the node
    has cells: it costs an evaluation per iteration per cell to save one pass over the cells. [None]
    when {!zero_seed_candidate} refuses [stmt], when where code generation localizes depends on
    which hardware levels it serializes, when a needed guard does not pay, or when no form applies.
*)

val elide_covered_zeros : t list -> t option list
(** [elide_covered_zeros segments], over a routine's kernel bodies in launch order: drops every
    covering zero ({!zero_fill_target}) whose node's next access is a statement {!seed_first_write}
    accepts, rewriting that statement (gh-ocannl-1257). Nothing opaque may lie between the two.
    [None] marks a segment left with no statement. Post-schedule: the rewritten accumulations are no
    longer in the shapes schedule transforms and sketch detection expect. *)

(** {2 Hardware axis analyses}

    Phase B of docs/design/axis-types-for-loops.md: pure analyses of hardware-annotated loops.
    Hardware slot assignment is positional, not stored in the IR: among a kernel's annotated loops
    of one kind, the innermost binds [.x] (slot 0), the next [.y], then [.z] — a loop's slot is the
    maximum nesting depth of same-kind annotated loops strictly inside it, so sibling nests align
    positionally. [Grid] occupies the grid dimensions; [Workgroup] and [Workgroup_reduce] share the
    block/threadgroup slot space.

    [Grid] slots beyond the three hardware dimensions are legal (gh-ocannl-643: a rank-4 batched
    matmul's chain is two batch loops + row + column, four grid-annotated loops): slots [>= 2] all
    share the hardware [.z] dimension by folding. The launch's [.z] extent is their per-slot maxima
    multiplied out ({!val-launch_dims}), and each such loop binds [(z / stride) % cap]
    ({!grid_fold}; rendered by [C_syntax.hardware_binding]). The decode is a bijection between [.z]
    values and slot coordinate tuples, so thread identity and the coverage rule are unchanged; a
    nest whose extent at a slot is below the slot maximum keeps the ordinary [If] guard
    ({!guard_annotated_extents}). [Workgroup] slots stay capped at 3: threadgroup shape interacts
    with barriers and thread-id semantics, and no annotator emits deeper workgroup nests. *)

type launch_dims = { grid : int array; block : int array } [@@deriving sexp_of, equal]
(** Arrays of length 3 ([.x], [.y], [.z]); all-1s for all-[Serial] code. *)

type hardware_axis_info = {
  ha_index : Indexing.symbol;
  ha_kind : [ `Grid | `Workgroup ];
  ha_axis : axis_type;
      (** The loop's own annotation: [Workgroup] and [Workgroup_reduce] share the kind (and the slot
          space) but not the rendering, and the binding-legality check reads the difference. *)
  ha_slot : int;  (** Positional: the innermost same-kind loop binds [.x] = slot 0. *)
  ha_from_ : int;
  ha_extent : int;  (** [to_ - from_ + 1]. *)
}

val hardware_kind_of_axis : axis_type -> [ `Grid | `Workgroup ] option
(** The launch slot space a loop annotation binds: [Grid] the blocks, [Workgroup] and
    [Workgroup_reduce] the threads of a block, the rest none (iterated inside one work item). *)

val hardware_axes : t -> hardware_axis_info list
(** All hardware-annotated loops in pre-order, with their positional slots. *)

val hardware_depth : [ `Grid | `Workgroup ] -> t -> int
(** Maximum nesting depth of [kind]-annotated loops in statement position: the slot a loop of that
    kind around the code binds. *)

val slot_max_extent : hardware_axis_info list -> [ `Grid | `Workgroup ] -> int -> int
(** Maximum extent among axes matching [kind] and [slot], or [1] when none match. Shared by launch
    dimension derivation, [Schedule.decide_warp_reduce], and [C_syntax.try_lane_all_reduce]. *)

val scope_hardware_loop : t -> (Indexing.symbol * axis_type * scope_id) option
(** The first hardware-annotated ([Grid], [Workgroup], [Workgroup_reduce]) loop inside a
    [Local_scope] body anywhere in [llc] — a scope body is hoisted out of its position and is in no
    kernel's hardware-axis table — with the scope whose body holds it. The one predicate behind
    {!validate_parallel}'s rejection and [Schedule]'s refusal of the op that puts such a loop there
    (gh-ocannl-1467). *)

type lane_all_reduce_site = {
  lar_index : Indexing.symbol;  (** The [Workgroup_reduce] loop's symbol. *)
  lar_extent : int;
  lar_local : scope_id;  (** The scope local the reduction accumulates into. *)
  lar_cross_simdgroup : bool;
      (** Whether every lane of the workgroup is sure to reach the site, so it may stage
          per-simdgroup partials between barriers: the loop starts at 0, covers the whole [.x]
          dimension, the workgroup is one-dimensional, no workgroup loop encloses it, and every
          enclosing [If] condition reads only constants and index symbols no workgroup loop binds (a
          scope local or a memory read could carry a lane-dependent value, so either disqualifies
          the site). Decided per loop SYMBOL: copies of one body (a materializing [Unroll], a
          [Partition]) share their nested symbols, and a copy failing the check disqualifies every
          copy, since the renderer meets each loop by its symbol. *)
}

val lane_all_reduce_sites : reassociable:(Tnode.t -> bool) -> t -> lane_all_reduce_site list
(** The lane all-reduce sites of a kernel (gh-ocannl-1168), in pre-order: [Workgroup_reduce] loops
    whose body (past their own launch guard) is ONE reduce-shaped update of a scope local
    [reassociable] admits ([Online_softmax.reassociable_local]). [C_syntax.try_lane_all_reduce]
    renders a site across simdgroups only where [lar_cross_simdgroup] holds, and
    [Schedule.workgroup_memory_bytes] counts the partials of exactly those sites, so the estimate
    and the kernel read one predicate. *)

type inserted_collective_form =
  | Lane_all_reduce_partials
      (** [C_syntax.try_lane_all_reduce]'s cross-simdgroup form: partials of a reassociable scope
          local between two barriers. *)
  | Warp_reduce_partials
      (** [C_syntax.try_warp_reduce]'s multi-warp form: per-warp partials of an accumulation into a
          cell, a barrier, the first warp's combine, a barrier. *)
  | Lane_all_reduce_butterfly
      (** [C_syntax.try_lane_all_reduce]'s single-simdgroup form: an [ocannl_shfl_xor] butterfly, no
          barrier (gh-ocannl-1334). *)
  | Warp_reduce_shuffle
      (** [C_syntax.try_warp_reduce]'s single-warp form: an [ocannl_shfl_xor] tree, no barrier
          (gh-ocannl-1334). *)
[@@deriving sexp_of, equal]

type inserted_collective = {
  ic_index : Indexing.symbol;  (** The [Workgroup_reduce] loop's symbol. *)
  ic_extent : int;
  ic_form : inserted_collective_form;
  ic_uniform : bool;
      (** Whether control uniform across the lanes the collective spans reaches every copy of the
          loop. For a barrier form, the workgroup: no enclosing workgroup loop, and every enclosing
          [If] condition built from constants and index symbols no workgroup loop binds (the
          judgement [lar_cross_simdgroup] asks for, gh-ocannl-1168). For a shuffle-only form, the
          warp: the same rule, except that workgroup loops and symbols at slots above 0 are uniform
          within a warp, since both renderings span the whole [.x] dimension in whole warps
          (gh-ocannl-1334). *)
}

val inserted_collectives :
  reassociable:(Tnode.t -> bool) -> warp_size:int -> t -> inserted_collective list
(** gh-ocannl-1238 / gh-ocannl-1334: the statements of a kernel whose rendering emits a lane
    collective the IR does not contain -- a workgroup barrier, or warp shuffles -- on a backend
    whose warp shuffles span [warp_size] lanes ([[]] when [warp_size <= 0]: the C backends render
    neither). The ONE notion of "this statement renders a lane collective" shared by
    {!validate_parallel}, which refuses a non-uniform entry before anything renders, and by the
    renderers: [C_syntax.try_warp_reduce] and [C_syntax.try_lane_all_reduce] render their collective
    forms only for listed, uniform entries (computed once per kernel in [create_render_ctx]).

    Lane-form entries are listed where the admission holds: the butterfly at exactly one warp under
    warp-uniform control, the partials where [lar_cross_simdgroup] holds past one simdgroup. Both
    admissions ask for uniformity themselves, so the form declines to the serial loop under
    divergent control and the validator refuses none of its entries. Cell-form entries are every
    [Workgroup_reduce] loop whose body (past its own launch guard) is ONE accumulation statement
    into a cell invariant in the loop -- [C_syntax]'s shared accumulator decision at a single
    statement, asked of the same {!peel_accum_nest} -- uniform or not: that form has neither a
    barrier-free nor a shuffle-free rendering. Past one warp they are [Warp_reduce_partials], within
    one [Warp_reduce_shuffle]. An entry the renderer refuses for other reasons (partial warps, a
    narrow residency, ...) is listed too, so the list over-approximates only by statements that
    never render. *)

type warp_reduce_cell_site = {
  wrc_index : Indexing.symbol;  (** The [Workgroup_reduce] loop's symbol. *)
  wrc_extent : int;
  wrc_cell : Tnode.t;  (** The node whose cell the reduction accumulates into. *)
}

val warp_reduce_cell_sites : reassociable:(Tnode.t -> bool) -> t -> warp_reduce_cell_site list
(** gh-ocannl-1452: the cell-form statements of {!inserted_collectives}, in pre-order and at every
    extent, with the node each accumulates into: the [Workgroup_reduce] loops
    [C_syntax.try_warp_reduce] renders as a warp-shuffle tree (a duplicated copy is its own site).
    Past one warp each declares its per-warp partials in workgroup-shared memory, at the accumulator
    residency of the cell's storage precision; [Schedule.workgroup_memory_bytes] charges each
    through the backend's [warp_reduce_workgroup_bytes], which is 0 within one warp and wherever the
    renderer refuses the site. *)

val launch_dims : t -> launch_dims
(** Per-slot maximum extents over the kernel's annotated loops; [grid.(2)] is the product of the
    per-slot maxima of grid slots [>= 2] (the [.z] fold, see the section comment). *)

val launch_block_threads : launch_dims -> int
(** Total threads per workgroup of a launch ([block.(0) * block.(1) * block.(2)]). *)

val grid_fold : hardware_axis_info list -> slot:int -> int * int option
(** The binding arithmetic of a [Grid] loop at [slot >= 2] under the [.z] fold: [(stride, cap)] such
    that the loop binds [(z / stride) % cap] — [stride] the product of the per-slot maxima of grid
    slots in [\[2, slot)], [cap = Some m] with [m] the loop's own slot maximum when a higher grid
    slot exists in the kernel, [None] (no modulo) when this is the topmost folded slot, since then
    [z / stride < m] already. [(1, None)] — the bare [.z] register — for the common single-slot-2
    case. *)

val scope_purity_violation : t -> string option
(** gh-ocannl-584: the predicate form of {!validate_scope_bodies} — [None] when every [Local_scope]
    body in [llc] is pure, else a description of the first violation. [hoist_cross_statement_cse]
    uses it to guard its own precondition (it is the one pass that can move an effect out of a
    scope, so an impure body reaching it would be laundered past the codegen gate); tests use it to
    assert that a body was left where it was. *)

val validate_scope_bodies : t -> unit
(** gh-ocannl-584: enforces the scope-purity contract stated at {!scalar_t.Local_scope} — a scope
    body's only effect is on the locals it owns (its own scope id, plus ids [Declare_local]d
    lexically within it). Raises [Invalid_argument] on anything else inside a [Local_scope] body at
    any nesting depth: a tensor-node write ([Set], [Set_from_vec], [Set_dynamic], [Zero_out],
    [Tile_mma]), a [Set_local] of a sibling or enclosing scope's local, a [Workgroup_barrier], or a
    [Staged_compilation]. Applied at both ends of the pipeline — {!optimize} on the way in (before a
    pass can launder a violation out of any body) and [C_syntax.compile_proc] on the way out. The
    raw analysis entry points {!analyze_proc} / {!specialize_proc} deliberately do not validate,
    being the probes that must stay conservative on IR they may not trust. The optimization pipeline
    satisfies the contract by construction. *)

val unbound_local_violation : ?emission:Access_fold.emission -> t -> string option
(** gh-ocannl-1973: the predicate form of {!validate_local_binders} — [None] when every scope local
    the rendered code accesses has a binder, else a description of the first access without one,
    naming the local, the access, and the scope body it sits in with that scope's {!scope_mint}.
    [emission] (gh-ocannl-2213): the backend's scope emission order, under which an explicit
    declaration must precede its accesses in the order the code renders, hoisted definitions
    included, and a conditional definition's declarations are seen only inside its [if]; without it,
    a declaration inside a hoisted definition counts as preceding every access outside it. *)

val validate_local_binders : ?site:string -> ?emission:Access_fold.emission -> t -> unit
(** gh-ocannl-1973: every [Get_local] and [Set_local] the code renders names a local the routine
    binds SOMEWHERE — by a [Local_scope] of that {!type-scope_id} (the whole id, as codegen spells
    it), a [Declare_local], or a [Scan_loop]'s carried pair. Raises [Invalid_argument], prefixed
    with [site], on the first access that names none: the local a pass stranded by removing or
    renaming its binder, which would otherwise surface as the backend compiler's undeclared
    identifier.

    Under [emission] (the tree that renders), a [Local_scope] binder serves only the accesses that
    its statement and every scope body enclosing it enclose too (gh-ocannl-2258, gh-ocannl-2743: the
    renderer declares it inside those C blocks, so a sibling statement cannot read it); a
    [Declare_local] or scan-carried one must also be lexically visible and precede the access
    (gh-ocannl-2050, gh-ocannl-2100). It never checks that a [Local_scope] definition is emitted
    ahead of the access: that order belongs to [C_syntax.pp_local_defs], and a rule second-guessing
    it rejects valid pipeline output (gh-ocannl-584 review rounds 4-5). A projection's discarded
    operand is skipped on both sides, as the renderer skips it. Applied by [C_syntax.compile_proc]
    on the way out, where every pass and schedule transform has run and a as-written routine arrives
    too. *)

val unguarded_read_violation :
  ?inline_single_assignments:bool ->
  ?static_indices:Indexing.static_symbol list ->
  t ->
  string option
(** gh-ocannl-2258: the predicate form of {!validate_guarded_reads} -- [None] when every tensor read
    the loop ranges can place outside its node sits under an index guard that protects it where it
    renders, else a description of the first one, naming the node, the axis and its interval, the
    scope bodies it sits in and the construct each runs unprotected in. [inline_single_assignments]
    (default [false]): judge a single-assignment scope no [Get_local] reads as its value where it
    stands, as [C_syntax.collapse_exact_scopes] may render it -- the view of the tree ahead of the
    collapse, which [optimize_proc]'s entry gate reads; the exit gate reads the collapsed tree. *)

val validate_guarded_reads :
  ?site:string ->
  ?inline_single_assignments:bool ->
  ?static_indices:Indexing.static_symbol list ->
  t ->
  unit
(** gh-ocannl-2258: the invariant [speculable_select]'s blends and [C_syntax]'s gate hoisting rely
    on: lowering emits a read that can leave its node only under an index guard of its own -- an
    [If] or a [Where] arm whose condition tests an index and reads no scope local, or, for an inline
    read, any select or gated operator whose condition mentions an index (it never blends, so it
    short-circuits on every backend). A gate guards no definition (its definitions no select holds
    render ahead of its test), and a value condition guards nothing (a backend may blend it). Out of
    range is proved over the loop ranges and declared static ranges against the node's buffer
    extent, never presumed; protection is structural (a guard is not checked to imply the range).
    Raises [Invalid_argument], prefixed with [site]. Applied at both ends of the pipeline, like
    {!validate_scope_bodies}. The full boundary is at the implementation. *)

val validate_scan_loops : is_virtual:(Tnode.t -> bool) -> t -> unit
(** gh-ocannl-696: the well-formedness contract of {!t.Scan_loop} -- one state node DECLARED virtual
    per carried pair, ids pairwise distinct across the list, inits free of carried state and of the
    scan's own index, each [next] written exactly once as a top-level body statement and read only
    by later statements, no write of a [prev], no binder or reference of a carried id beyond its
    scan, no opaque callback inside, and a non-empty range. Raises [Invalid_argument] naming the
    scan and the clause. Like {!validate_scope_bodies} it runs at both ends of the pipeline:
    {!optimize} on the way in, backend codegen on the way out. *)

val slice_alias_violation : t -> string option
(** gh-ocannl-1485: the predicate form of {!validate_no_slice_aliases} — [None] when no storage
    access in the code names a slice-alias view ({!Tnode.is_alias}), else a description of the first
    one, naming the construct, the view and its parent. *)

val validate_no_slice_aliases : ?site:string -> t -> unit
(** gh-ocannl-1485: a slice-alias view owns no buffer, so every access of one must be rewritten to
    its parent ([Assignments.resolve_alias]); a path that forgets the rewrite reads or writes
    nothing, silently (gh-ocannl-1475). Raises [Invalid_argument], prefixed with [site], when any
    construct that addresses a node's buffer names a view: [Zero_out], [Set], [Set_dynamic],
    [Set_from_vec], [Get], [Get_dynamic], [Get_merge_buffer] (a view has no buffer to transfer) or
    any of a [Tile_mma]'s three nodes, at any depth. Scope ids name registers and are not checked.
    Applied at three points: per assignment in [Assignments.to_low_level] (naming the assignment
    whose lowering produced the access), by {!optimize} on the way in (covering the rewrite tier and
    hand-built IR), and in [C_syntax.compile_proc] on the way out (covering schedule transforms and
    an as-written routine that skipped {!optimize}). *)

val operand_precision_violation : t -> string option
(** gh-ocannl-1709: the predicate form of {!validate_operand_precisions} — [None] when every
    homogeneous operand slot's annotation is descriptive, else a description of the first one that
    is not. *)

val validate_operand_precisions : ?site:string -> t -> unit
(** gh-ocannl-1709: a homogeneous operator (every binop but [Uint4x32_to_prec_uniform_lane], every
    unop but [Uint4x32_to_prec_uniform1], [FMA], [Mul3], and [Where]'s two arms) evaluates its
    operands at its result precision — the destination node's for a [Set], the local's for a
    [Set_local], a [Where] condition's or a guard's own annotation inside one — so the precision a
    {!scalar_arg} carries there is never semantics. It may still describe: the evaluation precision
    itself, or the operand's own precision ({!scalar_precision}), which is what {!apply_op} and the
    assignments lowering write (an [f32] sum of [bf16] loads annotates its operands [bf16]). Any
    other annotation reads as a request to compute at that precision which the renderer would
    silently drop, so this raises [Invalid_argument], prefixed with [site], naming the destination
    node, the annotation, the evaluation and the operand's own precision, and the remedy (to compute
    at the annotated precision, store to a node or local of that precision). Heterogeneous slots (a
    [Where] condition, a guard, a [Get_dynamic] index, a [Set_from_vec] argument, the heterogeneous
    operators' operands) keep their annotation and are not checked against anything. Applied at two
    points: by {!optimize} on the way in (covering the assignments lowering, the rewrite tier and
    hand-built IR routed through {!optimize}), and in [C_syntax.compile_proc] on the way out
    (gh-ocannl-1739: covering the optimizer's own output, schedule transforms and an as-written
    routine that skipped {!optimize}). *)

val describe_operand_precisions : t -> t
(** gh-ocannl-1739: rewrites each homogeneous-slot annotation {!validate_operand_precisions} would
    refuse to the slot's evaluation precision, operands before the operators over them (an
    operator's own precision is read off its first operand's annotation); every other annotation is
    left as it is. The renderer never reads such an annotation, so this changes no emitted value.
    Sound only over code whose builder's annotations already passed the check, so that nothing it
    rewrites is a request: the optimizer applies it to its output (its input passed the entry gate),
    and [Schedule.apply] to a schedule's result when the program the schedule started from passes
    the check -- an as-written routine carrying a request is left for the exit gate to refuse. *)

val lane_bounds_violation : ?comp_prec:(Ops.prec -> Ops.prec) -> t -> string option
(** gh-ocannl-2412: the predicate form of {!validate_lane_bounds} — [None] when no
    [Uint4x32_to_prec_uniform_lane] carries a statically out-of-range fixed modulus, else a
    description of the first one with the same diagnostic as {!validate_lane_bounds} before the site
    prefix is added. *)

val validate_lane_bounds : ?site:string -> ?comp_prec:(Ops.prec -> Ops.prec) -> t -> unit
(** gh-ocannl-2412: static twin of [debug_check_lane_bounds]. Refuses any
    [Uint4x32_to_prec_uniform_lane] whose lane operand (after peeling transparent [Identity] /
    [Arg1] / [Arg2] wrappers) has the form [Mod (_, K)] where [K] is a fixed integer
    ([Embed_index (Fixed_idx K)], an integral finite [Constant] representable at the lane operand's
    evaluation precision, or [Constant_bits]) whose value after conversion to the lane operand's
    evaluation precision is strictly greater than {!Ops.vec_unop_lanes} of the precision the call
    renders at. [comp_prec] is the backend's [compute_prec] (used for heterogeneous guard and
    [Where]-condition slots; store and scope-local slots carrying an RNG conversion always render at
    storage precision).

    Boundary: this check judges only a fixed-modulus [Mod] operand. Dynamic lane operands (such as
    buffer reads, variable moduli, non-[Mod] expressions, or negative lanes) are left to the cc-only
    run-time [debug_check_lane_bounds] check. Void and [Uint4x32] target precisions are skipped here
    and left to [C_syntax.rng_binop_syntax].

    Raises [Utils.User_error], prefixed with [site], naming the node, modulus, rendered precision,
    lane count and first invalid lane. A virtualized packed [uniform] draw used as a [Where]
    condition can reach this check when the backend widens the condition even though the draw and
    destination have the same storage precision. Applied at the shared [Raise_backend.compile] site
    before rendering, on every backend and with no config key. *)

(** Structured violation returned by {!val-parallel_violation}, one constructor per
    hardware-annotation rule (gh-ocannl-1463, row Y3 of gh-ocannl-2666). *)
type parallel_violation =
  | Nonzero_start of { index : Indexing.symbol; from_ : int }
  | Too_many_workgroup_slots of { index : Indexing.symbol; slot : int }
  | Annotated_loop_in_local_scope
  | Barrier_workgroup_extent_mismatch of { slot : int; extent : int; max_extent : int }
  | Barrier_under_guard
  | Non_uniform_inserted_collective of {
      index : Indexing.symbol;
      form : inserted_collective_form;
      extent : int;
      warp_size : int;
    }
  | Outer_local_write_in_hardware_loop of {
      loop : Indexing.symbol;
      axis : axis_type;
      local : scope_id;
    }
  | Uncovered_materialized_write of {
      tn : Tnode.t;
      missing : thread_slot list;
      is_host_constant : bool;
    }
  | Zero_out_in_parallel of { tn : Tnode.t }
  | Tile_mma_lane_not_enclosing_workgroup of { lane : Indexing.symbol }
  | Tile_mma_base_mentions_lane of { lane : Indexing.symbol }
[@@deriving sexp_of, equal, variants]

val parallel_violation_message : parallel_violation -> string
(** The single exhaustive diagnostic renderer for {!type-parallel_violation}, shared by
    {!validate_parallel} and {!validate_parallel_classified}. *)

val parallel_violation :
  ?warp_size:int ->
  ?reassociable:(Tnode.t -> bool) ->
  ?fork_join:bool ->
  Tnode.Placements.sealed ->
  t ->
  parallel_violation option
(** The predicate form of {!validate_parallel}: [None] when the code passes every rule listed there,
    else the first structured {!type-parallel_violation} found. Only a violation is returned: an
    exception raised beneath the check (a broken internal invariant, a Base [_exn] in an analysis it
    calls) propagates. *)

val validate_parallel :
  ?warp_size:int ->
  ?reassociable:(Tnode.t -> bool) ->
  ?fork_join:bool ->
  Tnode.Placements.sealed ->
  t ->
  unit
(** Backend-independent well-formedness of hardware annotations (axis-types proposal §2); a no-op
    for all-[Serial] code. Raises [Invalid_argument], prefixed [Low_level.validate_parallel: ], on
    the first violation {!val-parallel_violation} finds: nonzero [from_], more than 3 [Workgroup]
    slots (any number of [Grid] slots is legal: slots [>= 2] fold onto [.z], see the hardware-axis
    section), annotated loops inside [Local_scope] bodies, a kernel containing a barrier anywhere (a
    [Workgroup_barrier], or a [Tile_mma], which is barrier-strength) whose [Workgroup] loops sharing
    a slot differ in extent (wherever the barrier sits relative to them: a barrier under divergent
    control flow is UB), a barrier under an [If] guard, a [Tile_mma] whose [lane] is not an
    enclosing [Workgroup] loop or whose base indices mention it, writes to materialized nodes not
    nested under annotated loops covering {e every} active (non-unit) hardware dimension — launch
    dimensions are global to the kernel, so an uncovered dimension executes the write once per
    hardware index — and whole-node [Zero_out] of materialized nodes in multi-threaded kernels
    (nesting never distributes it). With [warp_size] (and the lane all-reduce's [reassociable],
    [Online_softmax.reassociable_local]) it also refuses a lane collective the renderer inserts
    ({!inserted_collectives}) under control flow that is not uniform across the lanes it spans
    (gh-ocannl-1238 for barriers, gh-ocannl-1334 for warp shuffles); the default [warp_size] of 0 is
    a backend rendering no warp shuffles. Under hardware-thread mode ([fork_join = false]) it also
    refuses any active ([slot_max_extent > 1]), live ([to_ >= from_]) hardware-annotated loop whose
    body writes a scope local ({!Affine.Local_write}) bound outside that loop, except for a
    [Workgroup_reduce] loop recognized as a licensed reassociable lane all-reduce
    ([reassociable id.tn] and {!accum_local_update_parts}, gh-ocannl-1463). [fork_join] (default
    [false], hardware-thread semantics) states the C backends' execution model (gh-ocannl-1458):
    each pool-parallel [Grid] loop is one synchronous dispatch joined before the next statement
    ([Parallel_grid.parallel_grid_safe] declines escaping locals to serial), and code outside every
    [Grid] loop runs once, on the calling thread. Every other annotated loop renders serially, so no
    write can execute once per index of an uncovered dimension: the coverage rule and the
    outer-local hardware-loop rule count nothing, and of the write rules only a whole-node
    [Zero_out] of a materialized node under a [Grid] loop stays refused (every iteration zeroes the
    whole node). Does not prove iteration independence: an annotating pass proves it for the
    annotations it mints, and the renderer asks {!unseparated_thread_write} of every binding it
    actually emits. *)

val validate_parallel_classified :
  warp_size:int ->
  reassociable:(Tnode.t -> bool) ->
  fork_join:bool ->
  Tnode.Placements.sealed ->
  t ->
  unit
(** Internal backend-facing variant of {!validate_parallel}: raises the violation
    {!val-parallel_violation} finds as a typed {!Schedule_outcome.Illegal_schedule} under
    [Backend_codegen]. Any other exception from beneath the check, an [Invalid_argument] included,
    propagates unclassified: it is a bug, not a schedule to decline. [warp_size] and [reassociable]
    are required here: the callers are the ones about to render, or to rank candidates for a
    backend, and know its shuffle width. *)

val guard_annotated_extents : should_guard:([ `Grid | `Workgroup ] -> bool) -> t -> t
(** Wraps the body of each hardware-annotated loop whose extent is below its slot's launch dimension
    in an [If (index < extent)] guard at {!Ops.index_prec}, for the kinds [should_guard] selects
    ([Grid] maps to [`Grid]; [Workgroup] and [Workgroup_reduce] map to [`Workgroup] — backends
    binding the axis in hardware; a kind emitted as a serial loop iterates the true extent and needs
    no guard). Assumes [from_ = 0] per the annotated-loop contract ([extent = to_ + 1]); a loop
    whose extent equals its slot's launch dimension is left unguarded (no-op). Walks statement
    positions only (leaves [Tile_mma] fallbacks and [Local_scope] bodies untouched). *)

val strip_launch_guard : index:Indexing.symbol -> extent:int -> t -> t list
(** Flattens [body] to its non-empty statements ({!nonempty_stmts}) and, when that is a single
    vacuous launch guard [If (index < extent)] matching {!guard_annotated_extents}, returns the
    non-empty statements of the guarded body instead. Shared by [workgroup_reduce_sites],
    [Serial_workgroup], [C_syntax.try_lane_all_reduce] and [C_syntax.try_warp_reduce] so the four
    cannot drift apart. *)

val lane_all_reduce_local_stmts : reassociable:(Tnode.t -> bool) -> t list -> scope_id option
(** The scope local that a [Workgroup_reduce] body, given as {!strip_launch_guard} returns it,
    accumulates into, when it is one statement accumulating into a [reassociable] one: the licensed
    lane all-reduce. *)

val warp_reduce_cell_statement : index:Indexing.symbol -> t list -> Tnode.t option
(** The node that a [Workgroup_reduce] body, given as {!strip_launch_guard} returns it, accumulates
    into, when it is one [Set] accumulating into a cell free of [index]: the shape a warp shuffle or
    workgroup collective renders. *)

(** {2 Optimization} *)

type virtualize_settings = {
  mutable max_visits : int;
      (** Per-cell read multiplicity cap for inlining: a node with a cell read more than this many
          times (as bounded by the affine access relations, gh-554) is never virtualized unless the
          computation is simple or a one-hot selector producer. *)
  mutable max_inline_reduction : int;
      (** Recompute-cost cap for inlining: a node whose setters have enclosing reduction loops
          (loops not appearing in the setter's indices) with a trip-count product exceeding this
          value is never virtualized. Negative values disable the cap. *)
  mutable max_inline_fanin : int;
      (** Transitive fan-in cap for inlining (gh-573): a node whose fully-inlined computation would
          read more than this many distinct materialized nodes — accumulated through chains of
          virtual producers, per setter — is materialized instead. Bounds the per-consumer
          recomputation of accumulation chains (e.g. a transformer's residual stream), which the
          per-node visit and reduction caps cannot see. Negative values disable the cap. *)
  mutable inline_scalar_constexprs : bool;
  mutable inline_simple_computations : bool;
  mutable inline_complex_computations : bool;
  mutable footprint_materialization : bool;
      (** gh-ocannl-616 ([virtualize_footprint_materialization]): whether a node one of the caps
          above would materialize whole may instead be footprint-scoped when every read of it is an
          affine sub-image read — a fresh routine-private scratch shaped like the reader's iteration
          box, filled by a prologue instantiating the node's stored template over that box, right
          after the producer's last write (ahead of the reader for an inherited template) — and the
          total scratch cell count is below the node's element count. Also gates the [Footprint]
          third of the decision vector ([Context.decide_footprint]) and the consumer-side form for a
          node an earlier routine committed [Virtual]. *)
}

val virtualize_settings : unit -> virtualize_settings
(** The process-wide virtualization settings, resolved from configuration on first call so linking
    [arrayjit.ir] without compiling reads no [virtualize_*] / [inline_*] keys (gh-ocannl-2920). *)

val footprint_namespace : string
(** gh-ocannl-616: the namespace of the scratch nodes footprint-scoped materialization mints — how a
    test tells them from the program's own nodes in an [optimized] record's traced store. *)

val scatter_accum_namespace : string
(** gh-ocannl-2444: the namespace of the widened accumulator buffers {!widen_narrow_scatters} mints
    for narrow-float [Set_dynamic] add-scatters. *)

type traced_array = {
  tn : Tnode.t;
  has_assignment : bool;
      (** The code contains a [Set] or [Set_from_vec] of the node ([Zero_out] is tracked separately
          as [zeroed_out]). Structural replacement (gh-554) for the retired concrete-index tracer's
          per-cell assignment table; per-cell facts are answered by affine queries over the access
          relations instead. *)
  zero_initialized_by_code : bool;
  zeroed_out : bool;
  read_before_write : bool;
      (** The node is read before it is written (i.e. it is recurrent): its entry values are
          consumed, so it is an input of the routine ([input_and_output_nodes]) and not eligible for
          buffer aliasing. For a node that owns a buffer, the verdict is strict of the
          read-modify-write exemption (gh-ocannl-618): a read at its enclosing statement's write
          position still consumes the entry value unless a prior definite write covers its cells —
          the exemption applies to the visit-counting placement heuristics, not to the interface.
          The strict classification closes over the SETTLED placements (in [reconcile_traced_store],
          since placement and legality decisions after [decide_placements] can still flip a
          candidate non-virtual), and a flipped node is promoted [On_device] — an entry-consuming
          node must own a persistent buffer, not [Local] scratch; a node that stays virtual is
          exempt by construction — it has no interface, and the virtualizer's partial-write
          producers depend on that freedom. *)
  read_only : bool;
      (** Surprisingly, the notions of read-only and of constant memory mode come apart: small
          hosted constants are not read-only because they are initialized on devices by being
          assigned to; and a volatile memory mode is read-only from the devices' perspective. *)
  is_scalar_constexpr : bool;
      (** True only if the tensor node has all axes of dimension 1, is either zeroed-out or assigned
          before accessed, is assigned at most once, and from an expression involving only constants
          or tensor nodes that were at the time is_scalar_constexpr. *)
  is_accessing : bool;
      (** False only if the tensor node is built from index embeddings and scalar constant
          expressions. *)
  is_complex : bool;
      (** True only if the tensor node is built from a genuinely complex scalar computation (one
          that accesses other non-constexpr computations). Sharing a loop symbol with another tensor
          does not, by itself, make a node complex (see #134). *)
  prefers_virtual_one_hot : bool;
      (** True when at least one setter for this tensor is a one-hot selector assignment, i.e. a
          [Cmpeq] between the embedded range iterator and a loop-variable-free expression. When
          [has_non_one_hot_setter] is false this tensor is exempt from the visit-count
          [Never_virtual] rule (task-73617488). *)
  has_non_one_hot_setter : bool;
      (** True when at least one setter is NOT a one-hot selector (including [Set_from_vec]). A
          tensor with [prefers_virtual_one_hot && not has_non_one_hot_setter] is the candidate for
          the one-hot virtualizer exemption. *)
  is_range_producer : bool;
      (** True when at least one [Set] assigns this tensor from a bare [Embed_index] scalar, i.e.
          the tensor is a [Range_over_offsets] producer. Used by the indirect arm of
          [is_one_hot_selector_assignment] to prove that a [Get(rtn, [k])] will inline to
          [Embed_index k] rather than arbitrary values (task-73617488). *)
  inline_reduction_extent : int;
      (** The setter-side lower bound for [virtualize_settings.max_inline_reduction]: the largest
          product of trip counts of loops enclosing a setter without appearing in its indices. The
          replay can also retain loops whose indices the inliner could not bind at the read. *)
  read_by_other : bool;
      (** True when some statement other than the node's own setters reads the node. Unlike the
          read-multiplicity metric, same-cell reads count, while a setter's own read-modify-write
          does not. Gates the recompute-cost guard: a node never read in the routine has no inlining
          cost, so it must stay eligible for virtual dead-code elimination. *)
  setter_groups : read_charge list list;
      (** The node's setter statements ([Set]/[Set_from_vec]) as their right-hand sides' fan-in
          contributors ({!val-read_charge}) — including reads inside [Local_scope] bodies, excluding
          the node's own read-modify-write self-reads — grouped by write overlap (gh-ocannl-2228):
          two setters whose writes {!Affine.may_touch_same_cell} cannot prove disjoint share a
          group, transitively, each group in program order; a setter loading nothing joins no other.
          Analysis fact behind the transitive inline-fanin guard (gh-573): a read of one cell
          replays every setter of one group (an init and its updates), so a group is charged its
          setters in sequence and the guard takes the maximum across groups, which write disjoint
          cells — a Block/concat node written by one range-guarded setter per component costs one
          component per read. Grouping is conservative: a broad setter bridging disjoint ones, a
          setter under an [If], or two setters reading the same cell of a dependency charge more
          than one cell runs (the materializing direction). *)
  inline_fanin : int;
      (** The transitive inline fan-in [decide_placements] computed for this node under the current
          placements (at least 1). For a node outside a cycle it is the node's per-read charge: the
          widest alternative set of distinct materialized nodes one read of the fully-inlined node
          would load -- conservative, since the tied-maxima unions and capped alternative lists of
          the nodes it reads can only raise it. The members of a cycle of nodes headed for inlining
          share one count (gh-ocannl-1962): the union of the loads all members' setters expand to
          outside the cycle. Computed only while the fan-in cap is enabled
          ([virtualize_settings.max_inline_fanin >= 0]); with it disabled the field keeps its
          initial [1]. Multiplies into the proxy [fa_recompute_cost] (gh-ocannl-637: the fallback
          where the cost model's count is not exact), so the search and the memory-budget planner
          see the fan-in cost of re-inlining a node the fanin cap materialized. *)
}
[@@deriving sexp_of]

val default_traced_array : Tnode.t -> traced_array
(** Default immutable {!traced_array} record for [tn] (all boolean flags [false],
    [inline_reduction_extent = 1], [inline_fanin = 1], [setter_groups = []]). *)

val optimize_integer_pow : bool ref

type traced_store = traced_array Map.M(Tnode).t [@@deriving sexp_of]

type 'plc optimize_ctx_over = {
  computations : (Indexing.Index_vec.t option * t) list Map.M(Tnode).t;
      (** The computations (of the tensor node) are retrieved for optimization just as they are
          populated, so that the inlined code corresponds precisely to the changes to the arrays
          that would happen up till that point. Within the code blocks paired with an index tuple,
          all assignments and accesses must happen via the index tuple; if this is not the case for
          some assignment, the node cannot be virtual. Currently, we only allow for-loop symbols in
          assignment indices of virtual nodes.

          A stored computation is a NAMED COMPUTATION, NOT A SNAPSHOT (gh-617, decided as
          recompute-at-read): inlining evaluates it at the consumption site with whatever its
          materialized inputs hold at that moment, so a write to one of its leaves between the
          deferring routine and a consuming read is observed by the splice — whereas the
          materialized reading of the same program snapshots the leaf at the deferring routine's
          execution point. The recompute-vs-materialize semantics is deliberately not fixed at this
          level; users select the reading via the memory-mode intent and via routine boundaries
          (routine execution is manual). See "Recompute-at-read" in docs/lowering_and_inlining.md.

          Persistent since ahrefs/ocannl#1000 Slice 3 (row Y5b): {!optimize} and {!specialize_proc}
          never mutate the incoming [computations] map; callers obtain successor computations from
          the returned {!routine_over.optimize_ctx}. *)
  placements : 'plc;
      (** Per-compilation-lineage memory-mode resolution
          (docs/design/context-scoped-memory-modes.md): the pipeline's placement decisions (Virtual
          / Local / On_device) land here, seeded by and never written back to the tnodes' declared
          intent ({!Tnode.field-memory_mode_intent}).

          Persistent since ahrefs/ocannl#1000 Slice 4 (row Y1b): a pass, a schedule transform and
          kernel fission each return the state holding what they decided and leave the one they were
          given as it was, so a candidate that is dropped needs no rollback. A routine that follows
          another in a lineage must be given the state the first one returned.

          The type parameter is the compile's stage (Slice 6, row Y1c): {!Tnode.Placements.open_}
          while lowering, schedule transforms and the tuner may still decide, and
          {!Tnode.Placements.sealed} from the moment a routine is laid out and rendered. *)
  alias_candidates : Tnode.t_set;
      (** gh-ocannl-489 liveness-based buffer aliasing: nodes the memory planner may place at
          overlapping byte ranges within the routine's working pool (decided per compile, before
          codegen). Codegen must not emit the [restrict] qualifier for these parameters — whether a
          candidate pair actually shares bytes is settled only at link time, and an aliased
          [restrict] pair is a miscompile. Persistent since ahrefs/ocannl#1000 Slice 3 (row Y5b). *)
  inline_preferences : Tnode.t_set;
      (** gh-555: the [Inline] half of the per-lineage inlining decision vector. A node recorded
          here is exempt from the heuristic virtualization caps ([virtualize_max_visits],
          [virtualize_max_inline_reduction], [virtualize_max_inline_fanin]) — the caps are priors of
          the default decision policy, not legality; the legality rejections and observability
          pessimizations still apply. The [Materialize] half of the vector is a pre-seeded
          [On_device] decision in [placements] (see [Context.decide_materialized] /
          [Context.decide_inline]). *)
  footprint_preferences : Tnode.t_set;
      (** gh-ocannl-616: the [Footprint] third of the decision vector ([Context.decide_footprint]).
          A node recorded here is exempt from the heuristic caps like an inline preference, and its
          reads are served from footprint-scoped scratch where every one of them is footprintable
          (the scratch form {!virtualize_settings.footprint_materialization} defines); a read the
          virtualizer cannot serve that way falls back to inlining, and the legality rejections
          still apply. Exclusive with {!field-inline_preferences} per node: record either through
          {!prefer_inline} / {!prefer_footprint}, which withdraw the other, so the later request
          wins. Honored only under [virtualize_footprint_materialization]. *)
}
[@@deriving sexp_of]

type optimize_ctx = Tnode.Placements.open_ optimize_ctx_over [@@deriving sexp_of]

val empty_optimize_ctx : unit -> optimize_ctx

(** {2 The placement provenances this module reads back}

    The tags some code interrogates are {!Tnode.provenance} constructors, so both functions below
    are exhaustive matches rather than comparisons that can silently stop matching: adding a cap
    breaks them until its policy is stated. The one-site tags this module mints are [Site] literals
    at their raise sites, where the surrounding comment is the explanation. *)

val is_cap_provenance : Tnode.provenance -> bool
(** Whether the tag is one of [decide_placements]' three heuristic caps: a policy prior, which the
    decision-vector search may flip back to inlining ([`Inline]), rather than a legality rejection
    or an observability pessimization, which it must not flip. *)

val cap_provenance_setting : Tnode.provenance -> string option
(** The configuration key whose cap forced the decision, when a cap did — the setting to raise to
    try to keep the node virtual instead of materializing it, paying recompute instead of memory: a
    remedy a diagnostic advising materialization cannot otherwise mention (gh-ocannl-609). Every cap
    has a key: a policy prior nobody can change is not a prior. *)

val decide_materialized :
  ?provenance:Tnode.provenance -> optimize_ctx -> Tnode.t list -> optimize_ctx
(** Records an [On_device] decision for each node this lineage has not already resolved otherwise —
    the "materialize this node" move of the placement lattice, and the [Materialize] half of the
    inlining decision vector. Nodes already resolved to [Virtual] / [Local] / [Effectively_constant]
    keep their resolution: decisions are final within a lineage, since already-compiled routines
    depend on them. The argument is unchanged; the result holds the decisions as revisable
    proposals.

    [Context.decide_materialized] is the context-level form (it also commits the decisions,
    {!Tnode.Placements.commit}) and is what ordinary [Assignments] callers want. This raw form
    serves the paths holding an [optimize_ctx] directly: the analyze-only entry points, and
    hand-built [optimize] calls in tests — for which no context-level form can work, since the
    as-written seam replaces the context's lineage state with the optimized record's own
    [optimize_ctx]. *)

val place : optimize_ctx -> Tnode.t -> Tnode.memory_mode -> Tnode.provenance -> optimize_ctx
(** The context with {!Tnode.Placements.update} applied to its {!field-placements}. *)

val prefer_inline : optimize_ctx -> Tnode.t list -> optimize_ctx
(** The context with the [Inline] preference (gh-555) recorded for the nodes, and any [Footprint]
    preference they carried withdrawn: the two are one node's mutually exclusive readings, so the
    later request wins — a search trying a node's sibling flips one after the other must not
    accumulate them (gh-ocannl-616). *)

val prefer_footprint : optimize_ctx -> Tnode.t list -> optimize_ctx
(** The [Footprint] counterpart of {!prefer_inline}. *)

(** Granularity of the XOR remap applied to a swizzled node's minor axis (gh-ocannl-481 item 3, D1).
    Both flavors are per-row bijections of the minor axis, so the IR-level semantics are identical;
    they differ in the unit the XOR permutes and therefore in which access pattern they de-conflict.
*)
type swizzle_kind =
  | Swizzle_elem
      (** Element-granularity XOR: [P*C + col] renders as [P*C + (col lxor (P land (C-1)))]. Spreads
          same-column scalar reads of consecutive rows across banks; the flavor the scalar and
          register-blocktiled staged kernels want. *)
  | Swizzle_b128
      (** 16-byte-unit XOR: the column's 16-byte-unit index is XORed with the low bits of the row
          prefix, leaving the offset within the unit alone. This is the CUTLASS-style layout
          [ldmatrix] wants — its 8 per-phase row addresses are 16-byte-aligned, so only a remap that
          keeps 16-byte units intact can both de-conflict them and stay loadable. Requires the row's
          byte length to be a multiple of 16 and a power of two in 16-byte units. *)
[@@deriving sexp, compare, equal]

type reading = [ `Materialize | `Inline | `Footprint ] [@@deriving sexp, compare, equal]
(** gh-ocannl-616/1017: the three placements of a node in the inlining lattice — materialized (a
    full-domain buffer), inlined (recomputed at every read) and footprint-scoped (a routine-private
    scratch over the readers' footprint, filled right after the producer's last write). A flip moves
    a node from its default reading to another one. *)

val reading_to_string : reading -> string
(** The reading's lowercase name — ["materialize"], ["inline"] or ["footprint"] — for logs, arm
    labels and test output. *)

val partition_readings : (Tnode.t * reading) list -> Tnode.t list * Tnode.t list * Tnode.t list
(** Splits decided readings into the [(materialized, inline, footprint)] lists that
    [Context.lowered_for_decisions] takes, keeping the input order within each list. *)

type flip_alternative = {
  fa_flip : reading;  (** The reading the flip moves the node to. *)
  fa_recompute_cost : int;
      (** The recompute cost of the recompute reading the flip involves: the modeled op count of one
          instantiation ({!recompute_pricer}, gh-ocannl-637) when [fa_modeled], otherwise the traced
          proxy (reduction extent × transitive inline fan-in), times the number of instantiations
          that reading performs — the per-cell read multiplicity for an inlined reading, the scratch
          cell count for a footprint-scoped one (gh-ocannl-616). Without the fan-in factor a node
          the fanin cap materialized would rank among the cheapest to re-inline, and the
          memory-budget planner would prefer undoing exactly the guard's decision. *)
  fa_modeled : bool;
  fa_refused : string option;
      (** gh-ocannl-1093: the virtualizer's rejection code where the world {!recompute_pricer} is
          handed already shows the flip refused — the virtualizer's own walk refusing to store the
          node's computation (e.g. [9:sibling-escaping-read-index], a scalar reduction captured at
          its setter), which refuses an [`Inline] and a [`Footprint] flip alike, or a read site the
          inliner cannot serve (e.g. [13:call-site-index-mismatch]), which refuses the [`Inline]
          flip only. A refused flip replays to the materialized placement, so it stays on the
          surface to be inspected but is not a decision: [Autotune.rank_flip_candidates] and the
          memory-budget planner exclude it, and its [fa_recompute_cost] is the traced proxy of a
          reading that cannot happen. [None] is not a legality verdict — a flip's legality is
          settled only when the virtualizer replays — and a [`Materialize] flip is never refused. *)
}
[@@deriving sexp_of]
(** One reading a search can flip a {!flip_candidate}'s node to. *)

type flip_candidate = {
  fc_tn : Tnode.t;
  fc_default : reading;
      (** The reading the default policy decided for the node: [`Inline] for a node it left virtual,
          [`Footprint] for one it footprint-scoped (by this routine, over this routine's own
          producer or over a template an earlier routine of the lineage left virtual),
          [`Materialize] for one a heuristic cap materialized. *)
  fc_alternatives : flip_alternative list;
      (** The readings a search can flip the node to: non-empty, pairwise distinct, none equal to
          [fc_default], most expensive first. Per default reading: [`Inline] offers [`Materialize];
          [`Footprint] offers [`Materialize] and [`Inline] — [`Inline] alone when no routine of this
          specialization writes the node, since nothing would write the buffer; [`Materialize]
          offers [`Inline], plus [`Footprint] when every read is footprintable onto a footprint
          strictly smaller than the node. *)
}
[@@deriving sexp_of]
(** gh-555, one record per node since gh-ocannl-1017: one searchable inlining decision dimension of
    a compile — a node whose placement the default policy decided, with the reading it decided and
    the readings a search can flip it to. The alternatives are the node's mutually exclusive
    readings, so a consumer decides a candidate as a whole — keep the default, or take exactly one
    alternative — and a top-N cut counts candidates. The default is a field rather than an inference
    from which alternatives exist: an inherited footprint-scoped node and a cap-materialized node
    with no smaller footprint both offer [`Inline] alone, from opposite defaults.

    Applying a flip: [`Materialize] via [Context.decide_materialized], [`Inline] via
    [Context.decide_inline], [`Footprint] via [Context.decide_footprint]. An [`Inline] or
    [`Footprint] flip's legality is settled only when the virtualizer replays: a rejected flip
    reproduces the materialized placement. *)

val recompute_pricer :
  (static_indices:Indexing.static_symbol list ->
  (Tnode.t -> (Tnode.Placements.open_ * (Indexing.Index_vec.t option * t) list, string) Result.t) ->
  Tnode.t ->
  int option)
  ref
(** gh-ocannl-637, gh-ocannl-1011: the seam through which the cost model prices {!flip_candidate}s'
    alternatives — given the routine's static indices and, per node, the WORLD a read of it is
    instantiated in (placements and the node's computations), the exact op count of ONE read of a
    candidate ([None] when the model's count is only a bound, or the inliner cannot serve the read).
    [specialize_proc] supplies the world: a node's stored computations under the placements as the
    routine's walk left them (before cleanup commits its own reading), or, for a node a heuristic
    cap materialized before the walk, the computations the walk itself stores when it is not
    materialized — the walk re-run over the node's raw setter statements, with the node's own
    decision withdrawn — with the placements that re-run returned. Every reading prices that one
    instantiation, replayed by the inliner at a synthetic read ({!instantiate_at_synthetic_read}),
    so the guards it emits, its binding choices and the pipeline's rewrites are in the priced code.
    Exact for the most general in-bounds reader; what a particular reader folds away (a constant
    substituted for an index, a sub-image collapsing a loop) or shares (sibling readers whose
    instantiations [hoist_cross_statement_cse] merges) only lowers what executes, so the product
    with the per-cell read multiplicity is a bound in the same sense the traced proxy's is.
    [Cost_model] registers it at module initialization; the default prices nothing, so every
    candidate carries the traced proxy. A pricer must be pure and consume only the candidate node's
    world. [specialize_proc] resolves and validates each node's private world once per compile, also
    deciding [fa_refused]. Its scalar price is memoized across specializations sharing an
    [analysis], keyed by the resolved computations, effective placements and node facts, and current
    static domains. Replacing the registered function invalidates its prices. The memo retains no
    worlds. *)

val post_virtualization_pipeline :
  ?retractable_observable_scopes:Set.M(Scope_id).t ->
  Tnode.Placements.open_ ->
  traced_store ->
  input_scopes:Set.M(Scope_id).t ->
  static_indices:Indexing.static_symbol list ->
  t ->
  t * traced_store * Tnode.Placements.open_
(** gh-ocannl-1011: the passes virtualized code receives in [specialize_proc], in order —
    [cleanup_virtual_llc] (placement commitments; a scope over a node committed non-virtual after
    the scope was minted, or listed in [retractable_observable_scopes] for a post-final-write
    observable reader, retracts to a read), {!simplify_llc} under the static indices' interval
    environment, the hosted-constant link-time conversion (returning the updated
    {!type-traced_store}), {!rewrite_one_hot_reductions}, {!sink_narrow_reduction_loops},
    {!eliminate_common_subexpressions} and {!hoist_cross_statement_cse}. One function, so the
    routine and the flip-candidate pricer's synthetic instantiation cannot receive different
    pipelines. Returns the placements with cleanup's own added. *)

val instantiate_at_synthetic_read :
  placements:Tnode.Placements.open_ ->
  static_indices:Indexing.static_symbol list ->
  Tnode.t ->
  (Indexing.Index_vec.t option * t) list ->
  (t, string) Result.t
(** gh-ocannl-1011: the code ONE read of the node executes — the given computations (a stored
    template list, newest first) instantiated by [inline_computation]'s own core at a synthetic read
    site, wrapped as the scope a reader's statement carries ([Set_local] of it), and put through
    {!post_virtualization_pipeline}, all on the [placements] revised to make the node virtual. The
    read site is the most general in-bounds reader: a fresh symbol per axis, ranging over the axis,
    except where every value-carrying computation writes the same position free of non-static
    symbols (a fixed slice, a static index — the only position such a component can serve).
    Side-effect free: nothing is committed, and the symbols and scope ids it mints are negative,
    never from the counters generated code is numbered by. [Error] carries the inliner's rejection
    code (or the pipeline's message) where the read cannot be served. *)

type pipelined_tile = { pt_depth : int; pt_rotor : Indexing.symbol } [@@deriving sexp_of]
(** gh-487: a software-pipelined (double-buffered) staged tile — codegen allocates [pt_depth]
    rotating copies of the tile and renders every access with a buffer-selection term rotated by the
    [pt_rotor] loop counter: reads select copy [rotor mod depth], writes copy
    [(rotor + 1) mod depth] (the schedule emits the loads one iteration ahead), and writes outside
    the rotor loop (the prologue load) select copy 0. The IR keeps the tile's single-copy dims and
    indices — the rotation is a physical-layout choice like {!type-swizzle_kind}, invisible to
    IR-level semantics — so the pipelined rendering is bitwise identical to the unpipelined one. *)

type ('ctx, 'store) routine_over = {
  traced_store : 'store;
  optimize_ctx : 'ctx;
  llc : t;
  merge_node : Tnode.t option;
  workgroup_shared : Set.M(Tnode).t;
      (** [Local]-memory-mode nodes to be placed in workgroup-shared memory ([__shared__] /
          [threadgroup]) instead of kernel-local arrays. Populated by schedule transforms; empty for
          unscheduled code. See docs/design/axis-types-for-loops.md. *)
  simdgroup_fragments : Set.M(Tnode).t;
      (** [Local]-memory-mode accumulator tiles whose init-load, serial reduction and store-back
          form one per-simdgroup fragment lifetime, synthesized by [Schedule.Tensorize] when it
          contracts an enclosing serial reduction. Backends without a fragment rendering ignore the
          marking and use the ordinary local-array code; Metal maps the marked region to a
          persistent [simdgroup_matrix] array. *)
  masked_fragments : Set.M(Tnode).t;
      (** The pad-masked accumulator tiles [Schedule.Tensorize]'s contraction minted
          (gh-ocannl-485): the tile whose guarded transfers round-trip the valid region of a padded
          block through the accumulator. Such a tile is kept out of [simdgroup_fragments] (renderers
          read that set as persistent simdgroup matrices, which the guarded transfers are not), so
          this set is what identifies it -- [Schedule.Fuse_epilogue] recognizes a fragment
          store-back by membership here or in [simdgroup_fragments], never by the node's label
          (gh-ocannl-1721). On a staged GPU pipeline's loop-site contraction the tile is a
          workgroup-shared padded scratch tile staging an unmasked fragment, which is in
          [simdgroup_fragments] (gh-ocannl-1736). Read by scheduling only: no renderer consults it.
      *)
  swizzled : swizzle_kind Map.M(Tnode).t;
      (** Nodes stored in an XOR-swizzled layout (docs/design/tensorize-mma.md, "Swizzled staging"),
          keyed by the remap's granularity ({!type-swizzle_kind}): codegen remaps every element
          access [flat = P*C + col] (with [C] the minor dim, [P] the linearized prefix) to a per-row
          permutation of [col] — a bijection on the buffer, so the IR-level semantics are unchanged;
          only the physical layout differs, spreading same-column accesses across shared-memory
          banks. Populated by [Schedule.Stage ~swizzle]. Renderings that assume a row-major layout
          (vectorized/contiguous multi-element accesses, the register-tiled path) must decline
          swizzled nodes; the tile-MMA intrinsic arms decline [Swizzle_elem] and may consume
          [Swizzle_b128] through [ldmatrix]-style loads. *)
  pipelined : pipelined_tile Map.M(Tnode).t;
      (** gh-487: workgroup-shared staged tiles rendered as [pt_depth] rotating buffer copies (see
          {!type-pipelined_tile}). Populated by [Schedule.Stage ~pipeline_depth] with depth > 1;
          codegen multiplies the tile's allocation by the depth and rotates a buffer-selection
          offset with the [pt_rotor] loop counter. Renderings that assume single-copy storage
          (vectorized/contiguous multi-element accesses) must decline pipelined nodes. *)
  privatized_tiles : (Tnode.t * Tnode.t) list;
      (** gh-ocannl-1463: [(target, tile)] pairs minted by [Schedule.Privatize] (newest-first),
          persisted on [optimized] alongside [pipelined] and [simdgroup_fragments] so bare
          [Schedule.op_legality], multi-[apply] chains, and [Schedule.Validated.check] enforce every
          privatized tile's per-thread lifetime (gh-ocannl-1467). Registers only the privatized
          accumulator tile itself (never [acc_touched], [Stage] tiles, split-reduce partials, or
          fragments). *)
  zero_fringe : Set.M(Tnode).t;
      (** Schedule-minted staged tiles whose whole index space is safe to read: slots outside the
          staged source region (edge tiles of a non-dividing or padded staging, gh-ocannl-485) hold
          0 — the add-reduce accumulation identity — written by the load nest's [Where]-form edge
          guards or by the host-side constant packing. [Schedule.Tensorize] consults this to
          discharge pad guards on the intrinsic path. *)
  flip_candidates : flip_candidate list;
      (** gh-555: the searchable inlining decision dimensions of this compile, one per node, most
          expensive first by each node's most expensive alternative, equal costs in program order
          (the node's first access in the raw lowered code, gh-ocannl-1777; never node id, which
          follows construction order), as decided at the whole-routine specialization
          (schedule-transform copies inherit the whole-routine list). Excluded: nodes never assigned
          or never read (no decision to make), scalar constexprs and pure one-hot selector producers
          (they must stay virtual for their rewrites), and nodes placed by legality, intent or
          observability rather than the heuristic policy. *)
  spliced_rbw : Set.M(Tnode).t;
      (** gh-610 review round 6: the nodes whose [read_before_write] was set by the FINAL-code
          reconciliation (a spliced read preceding, or not definitely covered by, the routine's own
          writes) — as opposed to the raw analysis' uncovered-read classification, which also flags
          every pure input. [Backends]' prior-context demand keys on this set: a reconcile-flipped
          node's entry value must already live in the linked context, while raw-classified inputs
          keep the assignments layer's curated exclusions. *)
  source : t;
      (** The raw lowered code this specialization was decided over (gh-ocannl-786): the routine as
          [Assignments.lower] handed it to [optimize] — rewrites applied, no placement decided,
          every node still present as the statements that set and read it. Schedule transforms
          inherit it unchanged (they transform the decided program, not the decision problem).
          Together with the lineage's prior decisions it is the identity of the placement DECISION
          PROBLEM, which [Schedule_cache.canonicalize_source] renders: a decision recorded against
          that identity addresses its nodes by their first occurrence here, where a node the
          decision inlined is still visible — in [llc] it is not. *)
}
[@@deriving sexp_of]

type 'plc optimized_over = ('plc optimize_ctx_over, traced_store) routine_over [@@deriving sexp_of]
type kernel = (unit, Tnode.t_set) routine_over

type optimized = Tnode.Placements.open_ optimized_over [@@deriving sexp_of]
(** A routine whose placements are still open: what lowering returns, and what schedule transforms,
    the tuner and the cost model work on. *)

type sealed_routine = Tnode.Placements.sealed optimized_over [@@deriving sexp_of]
(** A routine every one of whose stored nodes has its storage decided (ahrefs/ocannl#1000 Slice 6,
    row Y1c): the only form that layout, code generation and linking take, so none of them can be
    handed a placement that is still being decided, and none of them can decide one. *)

val with_placements : _ optimized_over -> 'plc -> 'plc optimized_over

val store_nodes : _ optimized_over -> Tnode.t_set
(** The nodes of the routine's traced store. *)

val settled_by : Tnode.provenance
(** The provenance a seal records for the nodes it decides. *)

val seal : optimized -> sealed_routine
(** {!Tnode.Placements.seal} over the routine's own store. Private to the caller: it changes nothing
    in the argument and publishes nothing, so a check of a candidate, or a cache key, may seal what
    it was given. A compile seals once via {!Scheduled.seal} over the routine and all surviving
    kernels. *)

val reopen : sealed_routine -> optimized
(** The routine as the lineage's next compile would see it ({!Tnode.Placements.start}): every
    decision is inherited, so no transform can revise it. For the search and measurement helpers
    that take an open routine. *)

module Scheduled : sig
  type code = t

  type 'plc t
  (** One persistent state and one registry for a nonempty sequence of kernels. A kernel records
      membership only, so all views of a node use the same decision and record. *)

  type open_ = Tnode.Placements.open_ t
  type sealed = Tnode.Placements.sealed t

  val whole : optimized -> open_

  val build :
    optimize_ctx ->
    'a ->
    'a list ->
    f:(optimize_ctx -> traced_store -> 'a -> (optimized * 'b, 'e) Result.t) ->
    (open_ * 'b list, 'e) Result.t
  (** Apply steps in order, each receiving the preceding state and the records already registered. A
      step must derive its returned [optimize_ctx] from the one it receives, since that result
      becomes the state of the entire routine. It may add records but may not replace one. *)

  val build_exn :
    optimize_ctx -> 'a list -> f:(optimize_ctx -> traced_store -> 'a -> optimized) -> open_
  (** Raising form of {!build} without auxiliary results. Rejects an empty sequence. *)

  val cut : optimized -> code list -> open_
  (** Split code without changing store membership or placement. *)

  val segments : 'plc t -> 'plc optimized_over list
  val kernels : 'plc t -> kernel list

  val filter_map2 : open_ -> 'a list -> f:(kernel -> 'a -> kernel option) -> open_
  (** Rewrite code and narrow membership. Keep the original if all kernels disappear. *)

  val seal : lowered:optimized -> open_ -> sealed_routine * sealed * traced_store
  (** Return the lowering and schedule sealed with the same placement, followed by the lowering's
      store extended with the schedule's additions. The lowering itself keeps its original store. *)
end

type footprint = {
  fp_total : int;  (** [fp_working + fp_constants]: the number a memory budget is compared to. *)
  fp_working : int;
      (** Bytes of the working (non-constant) pool as the arena planner would lay it out. Equals
          [fp_dedicated] when there is no liveness plan (config [buffer_aliasing] off, code opaque
          to the liveness fold, or a layout over the per-pool cap). *)
  fp_constants : int;  (** Bytes of the constant / read-only pool, always bump-packed. *)
  fp_dedicated : int;  (** What [fp_working] would be with every node on its own bytes. *)
  fp_planned : int;  (** How many working nodes carried a live span, i.e. were arena-eligible. *)
  fp_nodes : int;  (** In-context nodes scored (working + constants). *)
}
[@@deriving sexp_of, equal]
(** gh-ocannl-498: the backend-agnostic byte footprint implied by an {!optimized} routine's
    placement vector. The allocator-side scorer lives in [Backends.score_footprint]. *)

val operand_read_precisions : _ optimized_over -> Ops.prec list
(** Storage and rounded read precisions that a contraction in a segment of this lowering can use. *)

val first_access_positions : t -> (Tnode.t, int) Base.Hashtbl.t
(** gh-ocannl-1777: each node's first buffer access in the code, in [iter_buffer_accesses]' walk
    order (a statement's write before its reads), numbered from 0 -- a key the program fixes, where
    a node's uid is fixed by when it was built. Blind to [Staged_compilation] callbacks. *)

val layout_order : _ optimized_over -> Tnode.t -> Tnode.t -> int
(** gh-ocannl-2051: the order the memory layout planners receive a routine's nodes in
    ([Backends.partition_layout_groups]): by {!first_access_positions} over the routine's raw code
    {!field-source}, which every schedule-transform copy inherits unchanged -- so the footprint
    scorer (over the whole routine and its segments' stores) and the allocator (over one segment, or
    the whole routine with the segments' stores folded back, minus what a context holds) derive one
    order, and the same program built with its nodes created in another order lays out the same.
    Nodes the raw code never touches -- the schedule's own minted nodes (a hoisted packed-constant
    tile), entries reached only inside a [Staged_compilation] -- come after, in uid order: the
    compile mints the former in its own walk; nothing in the program orders the latter. Partially
    apply it once per sort: the positions are computed at the first argument. *)

val optimize :
  ?blends_value_selects:bool ->
  ?accum_prec:(Ops.prec -> Ops.prec) ->
  optimize_ctx ->
  unoptim_ll_source:(PPrint.document -> unit) option ->
  ll_source:(PPrint.document -> unit) option ->
  name:string ->
  Indexing.static_symbol list ->
  t ->
  optimized
(** [blends_value_selects] states whether the backend can eagerly blend loaded arms
    ([Backends.lower_assignments] derives it from the policy). Where true, the inline fan-in guard
    charges a select {!speculable_select} admits by the union of its arms, which the backend's blend
    evaluates (gh-ocannl-1775). Default [false], the short-circuiting reading: hand-built IR
    optimized without a backend in mind.

    [accum_prec] is the backend's accumulator-residency resolver
    ({!Backend_intf.codegen_capabilities.accum_prec}; [Backends.lower_assignments] passes it):
    consumed by {!widen_narrow_scatters} (gh-ocannl-2444) to bracket narrow-float [Set_dynamic]
    add-scatters in an [accum_prec] accumulator buffer when it strictly widens the destination's
    storage. Default [Fn.id] (no widening).

    [optimize] leaves every store's [debug] field untouched. Under routine logging, [C_syntax]
    renders the [# ...] source line for every blank-[debug] store at codegen time through
    {!store_source_printer} (minted once over the batch with trailing ["__"] reserved), while
    keeping any explicit non-blank [debug] text verbatim.

    Updated stored computations and placements are returned functionally on the resulting
    {!routine_over.optimize_ctx} rather than mutated into the incoming [optimize_ctx]. *)

type analysis
(** Decision-independent analysis of a lowered routine (gh-555 step 1): the structural per-node
    facts and the lazily-materialized affine access metrics — everything the optimization pipeline
    consumes that does not depend on the lineage's placement decisions, plus a bounded memo of
    scalar recompute prices keyed by validated placement worlds (gh-ocannl-1113). *)

val analyze_proc : Indexing.static_symbol list -> t -> analysis
(** Compute the analysis once for a routine. [optimize] is [analyze_proc] followed by
    [specialize_proc] (plus the pretty-printing callbacks). *)

val specialize_proc :
  ?blends_value_selects:bool ->
  ?accum_prec:(Ops.prec -> Ops.prec) ->
  optimize_ctx ->
  analysis ->
  optimized
(** The decision-dependent tail of the pipeline: placement decisions ([decide_placements] under the
    given lineage's placements and inline preferences, and the backend's select rendering as in
    {!optimize}: the analysis keeps both charges, so one analysis serves either), virtualization,
    cleanup, simplification and CSE. Cheap to replay per candidate over one shared [analysis]
    (gh-555): sibling calls from one [optimize_ctx] produce independent [optimized] results — the
    persistent traced store, [computations] and [placements] are shared in O(1) and updated
    functionally on the returned {!routine_over.optimize_ctx}. *)

val validate_virtualization_decision_coverage :
  ?retractable_observable_scopes:Set.M(Scope_id).t -> Tnode.Placements.open_ -> t -> unit
(** The gh-ocannl-805 seam assertion run after virtualization and before cleanup: without mutating
    placements, verifies that every tensor-buffer read ([Get] / [Get_dynamic]) in a statement
    cleanup will keep — including reads inside a kept inlined [Local_scope] body — names a node with
    a placement decision, and raises [Invalid_argument] naming any undecided nodes. Mirrors
    cleanup's keep/drop decision: reads in a virtual candidate's [Set] / [Set_from_vec] setter are
    excluded (cleanup drops the whole setter without visiting its right-hand side), an [If] guard's
    condition is inspected only when some statement in its body will survive (cleanup elides an
    empty guard before visiting its condition), and bodies of scopes cleanup will retract (including
    those in [retractable_observable_scopes]) are skipped. [Get_merge_buffer] reads the transient
    merge buffer rather than the node's context buffer and carries no placement obligation.
    [Scan_loop] (carried inits and body), [Set_local], [Set_dynamic] (dynamic index and value), and
    [Tile_mma] ([fallback]) are always checked. Exposed so hand-built-IR tests can inject the
    otherwise-unreachable negative control directly at this boundary. *)

val alpha_digest : ?syms:Indexing.symbol list -> ?tn_token:(Tnode.t -> string) -> t -> string
(** A structural digest of [llc] that two lowerings of one routine agree on (gh-ocannl-1526): tensor
    nodes by identity ([uid]), or by [tn_token] when given (to rename the nodes a compile mints);
    loop binders, local-scope ids and free symbols -- each lowering mints its own -- alpha-renamed
    by first occurrence, [syms] pre-registered in order (to name the free index symbols of a stored
    computation's index tuple). Comments are skipped. *)

val analysis_cache_stats : unit -> int * int
(** gh-560: [(hits, misses)] of the process-global analysis cache consulted by [optimize]: sibling
    candidate compiles of one routine share one [analyze_proc] result — keyed by a canonical digest
    of the raw lowered code and the static indices (tensor nodes and static symbols by identity,
    loop binders and local-scope ids alpha-renamed) — and replay only [specialize_proc]. Cumulative
    counters, for tests and diagnostics. *)

val clear_analysis_cache : unit -> unit
(** Drops the analysis cache's entries (the stats persist). Entries retain their routines' lowered
    code, hence their tensor nodes; the cache clears itself before accessibility snapshots
    ({!Tnode.print_accessible_headers}) and callers that tear down a session
    ([Tensor.unsafe_reinitialize]) clear it to release the nodes promptly. Never needed for
    correctness: entries keyed by stale nodes cannot alias fresh ones ([Tnode.uid] is never reused).
*)

val local_reads : t -> int list
(** The distinct scope locals a statement reads when rendered, by [scope_id], ascending: at any
    depth (including [Local_scope] bodies, dead loops, gated operands, [Tile_mma] fallbacks, and
    [Scan_loop] carried inits and rotations), locals bound inside the statement included, and a
    projection's discarded operand excluded — [C_syntax.pp_scalar] never renders the discarded
    operand, so a dependency it does not have could reverse a valid emission order. *)

(** gh-ocannl-2213: the order a statement's scope definitions are emitted in, in one place for the
    renderer and the analyses. [C_syntax.pp_local_defs] renders {!Scope_order.val-plan} of the
    entries its [pp_scalar] collects; [Access_fold]'s [Emitted] mode walks the order of
    {!Scope_order.val-plan} of the entries {!Scope_order.entries} derives from the IR. The two
    derivations meet the same backend facts through an {!Scope_order.oracle}, and the renderer
    asserts on every statement it renders that they agree ([C_syntax.pp_local_defs]' consistency
    check), so they cannot drift silently.

    The emission order (gh-ocannl-2145, gh-ocannl-1895): the unconditional definitions, ascending by
    scope id except that a definition follows the sibling definitions its body reads; then the
    conditional ones' zero-initialized declarations, ascending; then the conditional bodies in one
    such dependency order, consecutive ones under the same conditions sharing one [if]. A definition
    runs under the disjunction of the conditions of its occurrences, of the reads of its local at
    operand position and, to a fixpoint, of the definitions reading it.

    The renderer partitions its conditions by their rendered tests ({!Scope_order.val-plan}'s
    [same]); the derivation keys them by IR, and the renderer's check holds the two to one partition
    ({!Scope_order.same_plan}). The IR key: the condition and the precision it renders at for a
    short-circuiting [Where] ({!Scope_order.key.Select}); the operator, its first operand, the
    precision that operand renders at and the operator's evaluation precision for a short-circuiting
    gate ({!Scope_order.key.Gate}, whose test is that the second operand matters: at an integer
    compute precision the operand renders at the integer precision and the test at a float one).
    Float constants compare by their bits. Two conditions keyed alike are one value: a condition
    reads no scope local (the [cond_defs] rule of {!arms}), and the bodies run before it write only
    their own locals. *)
module Scope_order : sig
  type key =
    | Select of { cond : scalar_t; prec : Ops.prec; unconverted : bool }
        (** [unconverted]: a float-valued operator condition at an integer compute precision, which
            [C_syntax]'s [integer_op] renders as it stands where the float path converts it to
            [prec]; any other renders alike on both paths. *)
    | Gate of { op : Ops.binop; prec : Ops.prec; first : scalar_t; first_prec : Ops.prec }

  val equal_key : ?comp_prec:(Ops.prec -> Ops.prec) -> key -> key -> bool
  (** Normalize heterogeneous operand annotations through the backend's [comp_prec] (identity by
      default). Projection-discarded operands are ignored; [Round_read] keeps its exact target. *)

  type 'p lit = { key : key; holds : bool; anywhere : bool; payload : 'p }
  (** One condition an occurrence is evaluated under: [holds] in the then-arm, not in the else-arm.
      [anywhere]: the condition can be evaluated in any iteration -- it reads no memory and no
      local, and divides nothing. [payload] is the caller's (the renderer's rendered test); equality
      ignores it. *)

  type ('p, 'd) entry = { scope : int; guard : 'p lit list; def : 'd option }
  (** A scope's definition ([def = Some _]) or, with [def = None], a read of its local at operand
      position, under [guard], outermost first. *)

  val evaluable_anywhere : scalar_t -> bool

  val arms :
    key:key ->
    payload:'p ->
    v1:scalar_t ->
    cond_defs:('p, 'd) entry list ->
    ('p, 'd) entry list ->
    ('p, 'd) entry list ->
    ('p, 'd) entry list
  (** The entries of a short-circuiting [Where]'s arms, under its condition [v1] (keyed [key]),
      whose own entries are [cond_defs]. A condition reading a scope local guards nothing: the arms
      keep only their conditions evaluable anywhere. *)

  val gate :
    key:key ->
    payload:(unit -> 'p) ->
    v1:scalar_t ->
    cond_defs:('p, 'd) entry list ->
    ('p, 'd) entry list ->
    ('p, 'd) entry list
  (** The entries of a short-circuiting gate's second operand: its definitions that run under a
      [Where]'s condition keep that condition behind the gate's test. *)

  type ('p, 'd) plan = {
    unconditional : (int * 'd) list;  (** In emission order. *)
    conditional : (int * 'd) list;  (** Ascending: the order of their zeroed declarations. *)
    groups : ('p lit list list * (int * 'd) list) list;
        (** In emission order: each group's conditions (a disjunction of conjunctions) and its
            definitions. *)
  }

  val plan :
    ?same:('p lit -> 'p lit -> bool) ->
    reads:('d -> int list) ->
    ('p, 'd) entry list ->
    ('p, 'd) plan
  (** [same] (default: equal {!type-key}s, polarity aside) tells which literals test one condition.
      The renderer passes equality of their rendered tests: what it emits is then partitioned by
      what it spells, and {!same_plan} checks the IR-keyed derivation against it. *)

  val same_plan :
    ?same_a:('p lit -> 'p lit -> bool) ->
    ?same_b:('q lit -> 'q lit -> bool) ->
    ('p, 'd) plan ->
    ('q, 'e) plan ->
    bool
  (** Equal orders, placements and declaration orders, and groups of the same shape and polarities
      whose literals are one condition under [same_a] exactly where they are under [same_b]. *)

  type oracle = {
    short_circuits : prec:Ops.prec -> scalar_t -> bool;
        (** Whether a [Where] or a [Relu_gate] / [Satur01_gate] node rendered at [prec]
            short-circuits rather than blending its arms (the renderer's [blend_for]); [true] at
            every integer precision. *)
    comp_prec : Ops.prec -> Ops.prec;
    int_math_prec : Ops.prec;
        (** The float precision a float-valued subexpression at an integer compute precision is
            computed in. *)
    root_precs : t -> Ops.prec list;
        (** The precision each scalar of a rendering unit renders at, in [Access_fold]'s root order:
            a [Set_dynamic]'s index, then its value. *)
  }
  (** The backend facts the emission order reads: [C_syntax]'s [scope_order_oracle]. *)

  val entries : oracle -> Ops.prec -> scalar_t -> (unit, int list Lazy.t) entry list
  (** The entries of a scalar rendered at a precision: the renderer's own descent. *)

  val derived_plan : oracle -> (Ops.prec * scalar_t) list -> (unit, int list Lazy.t) plan

  val emission : oracle -> Access_fold.emission
  (** [Access_fold]'s [Emitted] mode under [oracle]. *)
end

val reads_scope_before_set : scope_id -> t -> bool
(** [reads_scope_before_set id body] returns [false] iff [body] performs a definitely-executed
    [Set_local id] before any [Get_local id], and [true] otherwise (either [id] is read before any
    definite write, or [body] contains no definite write of [id] at all). Use this to decide whether
    a [Local_scope] or hoisted [Declare_local] declaration needs a zero initializer.

    Definiteness rules: a [For_loop] or [Scan_loop] body write counts as definite only when the loop
    bounds guarantee at least one iteration ([from_ <= to_]), while reads inside loop bodies (and in
    a [Scan_loop]'s carried initializers) always count conservatively; an [If]-guarded write is
    never definite (reads in its condition or body count); a [Tile_mma] checks its [fallback] for
    reads only (never a definite write). Read detection is structural over sub-expressions
    (including projection-discarded operands and nested [Local_scope] bodies). Nested [Local_scope]
    binders introduce distinct [scope_id]s, so there is no shadowing to handle. *)

(** The licences of the rounding-changing algebra over the reals (gh-ocannl-998), one field per
    licence, each true when that family of rewrites may run:
    - [contract]: fusing a floating [a * b + c] into one [FMA] (one rounding instead of two);
    - [reassociate]: constant reassociation through [Add]/[Mul], re-parenthesized subtraction
      chains, the multiplication/division interchanges, and unrolling known integer powers into
      multiplications;
    - [finite_math]: the zero identities [x + 0 = x], [0 - x = -x] and [0 * x = 0], which hold only
      for finite operands and ignoring the sign of zero.

    Integer precisions take every licence but the floating-only arms (the interchanges and
    contraction): reassociation is exact in wrapping arithmetic, and the index canonicalizer relies
    on it. *)
module Fp_licence : sig
  type t = { contract : bool; reassociate : bool; finite_math : bool }
  [@@deriving sexp, equal, compare]

  val exact : t
  (** No licence: only exact rewrites. *)

  val all : t

  val of_config : unit -> t
  (** The configured licences: the keys [fp_contract], [fp_reassociate] and [fp_finite_math]. *)

  val fields : t -> (string * bool) list
  (** Each licence under its config key, for reports. *)
end

val fp_algebra_step :
  ?eval:Ops.prec ->
  ?preserve_c_type:bool ->
  Fp_licence.t ->
  scalar_t * Ops.prec ->
  (scalar_t * Ops.prec) option
(** One step of the licensed algebra at the root of the expression: the first licensed rewrite that
    matches (first-match order matters), not yet re-simplified, or [None]. A [ToPowOf] is expected
    with its operands already simplified. [eval] is the precision the slot evaluates the expression
    at, by default its annotation: at an integer one, a rewrite that would mint a constant no leaf
    can hold does not match. When [preserve_c_type] is true, rewrites that would alter C arithmetic
    promotion width ([c_int_typed] or narrower rendering at [eval]) are declined; RNG conversions
    and integer-slot [float_valued] promotion are always preserved. *)

val simplify_llc : Indexing.static_symbol list -> t -> t
(** Top-down algebraic simplification with interval-driven comparison folding (in particular, it
    erases [If] guards whose conditions the loop extents prove). The interval environment is
    narrowed by every enclosing [If] condition that is a conjunction of integer-affine index
    comparisons (gh-ocannl-566), so a guard the statement guard proves folds too — what is
    simplified under a condition is valid only where that condition holds. Called internally by
    [optimize]; exposed for [Schedule.apply], whose transforms construct guards after the pipeline's
    simplify already ran (docs/design/schedule-ir-optops.md §2), and for testing. Pure and
    idempotent.

    Exact: every rewrite preserves IEEE results (the [x * 1] and [x - (+0)] identities, constant
    folding, guard folds); integer arithmetic is reassociated as {!fp_algebra_step} does with no
    licence. At an integer evaluation precision a constant is folded only where a leaf holds the
    result unchanged ({!Ops.integer_leaf_holds}); otherwise the operator stays, and computes what
    the renderer does. A single-assignment [Local_scope] is collapsed into its reader only where its
    rounding to its own precision is not part of the value (gh-ocannl-1788): the slot evaluates at
    the scope's precision, or the value is a load whose storage precision the scope's widens exactly
    ([Ops.widens_exactly]). An integer scope collapses only where the value provably stays the same
    (gh-ocannl-1884): such a load, the same unpromoted type with no truth in it, or machine values
    that agree at the scope's precision and at the slot's, so a sum C's integer promotion would
    carry past its storage width stays a scope. A leaf it does not rewrite keeps its annotation, so
    an as-written routine's request on a load still reaches {!validate_operand_precisions} at
    codegen. The licensed floating-point algebra runs once, on the raw lowering, in the rewrite tier
    member [Fp_algebra] (gh-ocannl-998), so neither this pass nor the schedule transforms that rerun
    it can contract or reassociate across an inlining boundary.

    It also refuses, on every call and whatever [check_half_prec_constants_cutoff] says, a
    [Constant] whose rendering precision is a scalar integer one but whose value converts there with
    no defined meaning ({!Ops.integer_constant_converts}), raising
    {!Unrepresentable_integer_constant}. The rendering precision is the slot's, as [C_syntax]
    renders it: a statement's value at its destination's storage precision, a homogeneous operand
    and a [Where] arm at the enclosing slot's, a [Where] condition, a heterogeneous operand, a
    [Round_read] operand, an [If] condition and a dynamic index at their own target or annotation --
    the discipline [simplify_llc] evaluates under, which the fp16 check shares (gh-ocannl-2112,
    gh-ocannl-2085). *)

exception
  Unrepresentable_integer_constant of {
    tn : Tnode.t option;
        (** The node the constant's value feeds: the destination of the statement it sits in,
            through any inlined computations, the node a user acts on; [None] in an [If] condition,
            which feeds no node. *)
    scope : Tnode.t option;
        (** The innermost inlined computation ([Local_scope]) the constant sits in, if any: an
            inlined literal is one at byte and uint16, whose scopes stay. *)
    prec : Ops.prec;  (** The scalar integer precision the constant would render at. *)
    value : float;
  }
(** A floating constant at an integer slot that is not finite, or whose truncation toward zero is
    outside the precision's range: C's conversion is undefined there, and the backends drop the
    store or produce garbage (gh-ocannl-2085). Raised by {!simplify_llc}, hence at lowering, before
    any code is generated; a printer is registered. *)

val without_node_bounds : (unit -> 'a) -> 'a
(** Runs the thunk with interval folding ({!simplify_llc} and the transforms' trailing
    simplification) blind to tensor nodes' bounds candidates, on the calling domain: a fold then
    rests on precisions, loop ranges and static indices alone, so the result is a function of the
    code (gh-ocannl-1480). A bounds candidate is process state that grows as routines link, and the
    autotuner's replay of a saved schedule must rebuild the very code it was saved against. Less
    folding is always sound: a guard left in place is only checked at run time. *)

val interval_of_loop_range : from_:int -> to_:int -> Interval.t
(** The integer interval of a loop with bounds [[from_, to_]]. A dead loop ([from_ > to_]) yields
    the singleton [Interval.of_int from_] -- the body never executes, so any interval is sound. *)

val static_intervals : Indexing.static_symbol list -> Interval.t Map.M(Indexing.Symbol).t
(** The values each static symbol can take, as bind-time validation admits them
    (docs/design/signed-index-precision.md): a symbol [used_as_extent] with [range >= 0] is a size,
    ranging over [[0, range]] (including singleton [[0, 0]] at [range = 0]); any other static with
    [range > 0] is an index, ranging over [[0, range - 1]]; an unbounded one (or an empty declared
    range: [range < 0], or [range <= 0] when not [used_as_extent]) is [Interval.top]. Single owner
    of the static-symbol range rule: interval folding, the inclusive integer-pair bounds used by
    [Affine] overlap/coverage queries, and [Schedule.Privatize]'s transfer-bounds totality all read
    it. *)

val interval_safe_at : Ops.prec -> Interval.t -> bool
(** Whether [iv] is an exact interval whose values survive {!Interval.at_prec} at [prec] unchanged
    (and, for non-exact integer upper bounds such as int64/uint64, strictly below the rounded-out
    endpoint). *)

val axis_index_total :
  prec:Ops.prec -> sym_interval:(Indexing.symbol -> Interval.t) -> Indexing.axis_index -> bool
(** Whether evaluating [idx] in {!Indexing.Doc_helpers.pp_axis_index} order is overflow-free at
    [prec]: checks each symbol interval, each [coeff * sym] product, every left-associated partial
    sum and the final offset (including [-offset] for negative offsets, matching [pp_axis_index]'s
    unary negation rendering). [Sub_axis] and [Concat] return [false]. Single owner shared by
    [index_comparisons_total] and [Schedule.Privatize]. *)

val eval_axis_index :
  prec:Ops.prec -> env:(Indexing.symbol * int64) list -> Indexing.axis_index -> int64 option
(** The concrete-value twin of {!axis_index_total}: the value of [idx] with each symbol at its value
    in [env], computed in {!Indexing.Doc_helpers.pp_axis_index} order with every symbol value,
    coefficient, product, left-associated partial sum and offset (and [-offset] for a negative one)
    checked to fit the signed [prec]. [None] when one does not, when a symbol is unbound, when
    [prec] is not [Int32]/[Int64], or for [Sub_axis] and [Concat].

    Parity, the one statement of it: on singleton symbol intervals, at an [Int32]/[Int64] [prec],
    and while every checked operand and intermediate -- each symbol value, coefficient, product and
    partial sum, the offset and its negation, and the result -- stays below
    {!Interval.exact_int_cutoff} in magnitude, it is [Some] exactly when {!axis_index_total} holds.
    Past that cutoff the interval analysis declines what this checked integer arithmetic still
    evaluates, even where the result itself is small (an offset of [2^53] cancelled by a negative
    symbol value). *)

val eval_index_condition :
  prec:Ops.prec -> env:(Indexing.symbol * int64) list -> scalar_t -> bool option
(** The value of an index condition at the signed integer [prec] (comparisons of index expressions
    and integral constants under [And]/[Or], with [Neg], [Add], [Sub] and [Mul] arithmetic), each
    embedded index evaluated by {!eval_axis_index} at [Ops.index_prec ()] and then checked to fit
    [prec]. [None] when any step overflows, a constant is not an exact integer, [prec] is not
    [Int32]/[Int64], or the expression has another form; an [And] with a false conjunct, or an [Or]
    with a true disjunct, is decided regardless of the other. *)

val canonicalize_sub_accumulations : t -> t
(** gh-ocannl-2542: rewrites a float subtractive self-accumulation [tn[idcs] := tn[idcs] - b] inside
    a reduction loop to [tn[idcs] := tn[idcs] + (-b)], so reduction analysis, localization, zero
    elision, sinking, split-reduce and accumulator residency treat it uniformly with [Ops.Add]. Run
    by [optimize_proc] immediately after the entry validation gates and before
    [cached_analyze_proc]; exposed for direct testing. Which accumulations qualify is the comment at
    the implementation. *)

val sink_narrow_reduction_loops : t -> t
(** In a serial nest updating a narrow-float node, puts the written cell's loops outside its
    reduction loops, preserving each cell's contribution order, so code generation can hold the
    whole reduction at [accum_prec] (gh-ocannl-2362). Part of {!post_virtualization_pipeline}, after
    {!rewrite_one_hot_reductions}. Which nests qualify (the fail-closed allowlist) is the comment at
    the implementation. *)

val widen_narrow_scatters :
  accum_prec:(Ops.prec -> Ops.prec) ->
  ?static_indices:Indexing.static_symbol list ->
  Tnode.Placements.open_ ->
  traced_store ->
  t ->
  t * traced_store
(** gh-ocannl-2444: accumulates an eligible multi-hit [Half_prec]/[Bfloat16_prec] [Set_dynamic]
    add-scatter into an [accum_prec] buffer (memoized weakly per target and precision in
    {!scatter_accum_namespace}, declared [On_device] and registered in the returned
    {!type-traced_store}), bracketed by an exact widening load and one narrowing store-back, so the
    target rounds once. Called by {!specialize_proc} directly after {!post_virtualization_pipeline};
    exposed for direct testing. Which statements qualify (the fail-closed allowlist) is the comment
    at the implementation. *)

val rewrite_one_hot_reductions : ?static_indices:Indexing.static_symbol list -> t -> t
(** gh-343: rewrites the narrow one-hot embedding pattern -- an [Add] reduction over a loop variable
    [k] whose body selects an embedding-table row via [k == index_expr] (a logical one-hot) -- into
    a guarded dynamic gather ({!Get_dynamic}) that reads the table row at [index_expr] directly,
    with an in-range guard returning 0 out of [\[0, vocab_size)] to preserve the one-hot semantics.
    The guard is constructed generically and interval analysis
    (docs/design/interval-analysis-scalar-t.md) erases the conjuncts it can prove -- from the index
    precision's machine range, loop extents seeded from [static_indices], and settled per-tensor
    bounds ({!Tnode.bounds_state}).

    gh-466: also rewrites the {e transposed} one-hot pattern -- the embedding-table gradient
    [for k in \[0, V): tn[.., k, ..] += (k == index_expr) * g] where the loop variable indexes the
    written tensor itself -- into a guarded dynamic scatter-accumulate ({!Set_dynamic}):
    [if in_range(index_expr): tn[.., index_expr, ..] += g], dropping the O(V) per-position work
    (llm.c's deterministic encoder backward, docs/research/llmc-lessons.md B5). The enclosing
    position loops keep their original serial order and the schedule analyses never parallelize over
    a dynamically-written node, preserving determinism without atomics.

    Unmatched or unsupported reductions are left unchanged. Called internally by [optimize] between
    [simplify_llc] and [eliminate_common_subexpressions]; exposed for testing. *)

val eliminate_common_subexpressions : t -> t
(** Eliminates common subexpressions within each statement's scalar expression tree. Replaces
    duplicate [Local_scope] nodes (structurally identical modulo [scope_id]) with [Get_local]
    references to the first occurrence. Called internally by [optimize]; exposed for testing. *)

val hoist_cross_statement_cse : t -> t
(** Hoists shared [Local_scope] computations from sibling statements to the enclosing scope. When
    two or more sibling statements share an alpha-equivalent [Local_scope] node, the computation is
    extracted as a [Declare_local] + body preceding the first user, and all occurrences are replaced
    with [Get_local]. *)

val alias_eligible : sealed_routine -> Tnode.t -> bool
(** gh-ocannl-489: whether the liveness planner may give the node bytes another node of the routine
    uses too, by the conditions that depend on the node and the whole-routine lowering only, never
    on the kernel sequence. A node failing it gets no live span in any schedule, so the arena keeps
    it apart from every other node and its kernel parameter keeps [restrict]. Shared by the planner,
    the device-memory floor ([Backends.link_floor], gh-ocannl-1554), which counts such nodes in
    full, and the schedule cache's key ([Schedule_cache.canonicalize]).

    Eligible: a node with its own buffer that the routine writes before any read and reads back in
    another statement; neither observable nor a buffer an observable virtual result replays from
    (gh-ocannl-2461), not host-initialized, not the merge node. Partially apply it once per routine:
    the replay walk is shared by the queries. *)

val input_and_output_nodes : sealed_routine -> (Set.M(Tnode).t * Set.M(Tnode).t) * Tnode.t option
(** Inputs are the materialized read-only and read-before-write (within the code) non-constant
    non-merge nodes. They are inputs in a broad sense, as they could be recurrent nodes or
    parameters. Outputs are all the materialized nodes written-to by the code. The last returned
    component is the input merge node, if used in the code. Reads entering the code only through a
    cross-routine inlined computation count: the traced store is completed from the final optimized
    code (gh-610). *)

val loop_ranges : t -> Affine.Loop_ranges.t
(** Every [For_loop] and [Scan_loop] binding within the code, ONE inclusive range per symbol: the
    hull of all its bindings. Loop symbols are not unique within a routine: [validate_loop_binders]
    holds only at [optimize]'s entry, and schedule rewrites emit sibling nests sharing a symbol by
    design (staging transfer nests, a materializing unroll's copies), with possibly different
    bounds. A per-binding list would let a first-binding lookup drop the siblings' values, the hole
    gh-ocannl-1282 went through (gh-ocannl-1305). The box environment for {!Affine} queries, and
    what {!peel_accum_nest} classifies its guard symbols against: one absent from it is bound
    outside every loop (a static index parameter, a runtime extent) and cannot select among any
    level's iterations. *)

val scope_value_syms : t -> (int, Indexing.symbol list) Base.Hashtbl.t
(** The value-dependence symbols of statement-level scalar scope-locals, whole-code: per scope id,
    the sorted, deduplicated union of the symbols its statement-level [Set_local] assignments (and
    [Scan_loop] implicit init/rotation assignments) depend on, transitively through [Get_local]
    references (such a local may be assigned in one statement and read in another — the
    shared-definition / CSE-hoisted pattern). Assignments inside [Local_scope] bodies are
    deliberately not recorded: a scope id is re-instantiated at every use site with per-site loop
    symbols, so a global union would import foreign statements' symbols into unrelated setters;
    scope-internal flow is covered lexically by {!scalar_value_syms} (over-approximating a
    [Local_scope]'s value by the union of symbols in its body's scalar expressions). Consumed by the
    setter value scans ({!affine_relations} and [Parallel_chains.scan_accesses]) so a value routed
    through a scope-local is not laundered of its symbols (gh-494 per-thread value-variance). *)

val scalar_value_syms :
  locals:(int, Indexing.symbol list) Base.Hashtbl.t -> scalar_t -> Indexing.symbol list
(** Loop symbols a scalar expression's value depends on syntactically — index symbols of reads,
    embedded indices, dynamic-index sub-expressions — resolving scope-locals through [locals] (from
    {!scope_value_syms}). *)

val affine_relations : t -> Tnode.t Affine.access list * Tnode.t Affine.statement_effect list
(** gh-494 waypoint 1: the routine's tensor-node accesses as explicit affine relations
    ({!Affine.access}), extracted from (typically optimized) code, in program order (a statement's
    right-hand-side reads precede its write; [Local_scope] bodies are descended into at their use
    site; [Tile_mma] is traversed through its scalar [fallback] — the statement's access footprint,
    as in the [Parallel_grid] traversal — followed by an [Mma] effect row). Projection-discarded
    operands ({!Ops.Only_first} / {!Ops.Only_second}) contribute no accesses or effects. Scalar
    gatedness ([a_gated] on tensor reads, [e_gated] on [Local_read] — including a [Scan_loop]'s
    synthetic rotation read — and [Merge_read] effects) is a conservative, backend-independent
    syntactic flag following the {!Access_fold} convention (not actual emission placement: a backend
    may blend a select, and {!Scope_order.val-plan} may emit a select-arm scope unconditionally when
    its local is also read outside the arm). Condition operands inherit enclosing gatedness without
    introducing it; the second operand of a binary gate ({!Ops.Gated_second}) and the arms of a
    select ({!Ops.Cond_and_one_arm}) mark their reads gated. Entering a [Local_scope] body resets
    gatedness to whether an enclosing select arm is active: a body under a binary gate alone clears
    gatedness, whereas one under a select arm stays gated (gh-ocannl-2145). Beside the accesses,
    from the same walk (gh-ocannl-1016), the {!Affine.statement_effect} rows: everything the code
    does that no tensor-node access carries — scope-local writes, reads and declarations (for
    [Declare_local], [Local_scope] and [Scan_loop]'s carried [prev]/[next], each named by its node
    and scope id, so both hazard and binder queries read the rows; gh-ocannl-2872), [Local_scope]
    bodies, barriers, opaque [Staged_compilation] (whose accesses are not enumerated: callers
    needing exhaustiveness check for the [Staged] row), [Tile_mma] as a construct, and merge-buffer
    reads. A "between two points, what else runs?" question is a query over the pair — never a fresh
    walk over the raw code. *)

type local_binders
(** Per-local enclosing binder sets extracted from {!Affine.Local_declare} rows of
    {!affine_relations}, shared by {!val-parallel_violation} and [Schedule.loop_verdict]
    (gh-ocannl-1463, gh-ocannl-2872). *)

val local_binders_of_effects : Tnode.t Affine.statement_effect list -> local_binders
(** Collects, for each declared scope local in [effects], every enclosing loop symbol in its
    [Affine.Local_declare] row(s). *)

val local_bound_in_loop : local_binders -> loop_index:Indexing.symbol -> scope_id -> bool
(** Whether [id] has a declaration enclosed by [loop_index] in [binders]. *)

val outer_local_write_in_hardware_loop :
  reassociable:(Tnode.t -> bool) ->
  active_loop:
    (index:Indexing.symbol -> axis:axis_type -> from_:int -> to_:int -> body:t -> axis_type option) ->
  t ->
  (Indexing.symbol * axis_type * scope_id) option
(** Shared single-pass outer-local write analysis (gh-ocannl-1463): returns the first live
    [(loop_symbol, axis, scope_id)] where a live [For_loop] selected by [active_loop] (returning
    [Some effective_axis]) contains a live [Set_local] to a scope local [id] not bound inside that
    loop ({!local_bound_in_loop}), exempting only [Workgroup_reduce] loops recognized by
    {!lane_all_reduce_local} for [id]. Extracts {!affine_relations} at most once, and only when
    [has_set_local] finds a candidate. Shared by {!val-parallel_violation} (which passes kernel-wide
    slot-maximum activity) and [Schedule.op_legality ?facts] (which gates strictly on the moved
    loop's own live extent [> 1]). *)

val has_set_local : t -> bool
(** Fast check whether [t] contains any [Set_local] statement (including inside [Local_scope]
    bodies), used to gate {!affine_relations} extraction in {!val-parallel_violation} and
    [Parallel_chains.nest_hazards]. *)

val lane_all_reduce_local :
  reassociable:(Tnode.t -> bool) -> index:Indexing.symbol -> extent:int -> t -> scope_id option
(** Recognizes a [Workgroup_reduce] body whose single statement (after stripping any synthetic
    launch guard) accumulates into a reassociable scope local. Shared by {!val-parallel_violation}
    and [Schedule.decide_warp_reduce]. *)

val affine_accesses : t -> Tnode.t Affine.access list
(** The access half of {!affine_relations}. *)

val reads_covered_query :
  ?guards_dominate:bool ->
  Indexing.static_symbol list ->
  Tnode.t Affine.access list ->
  Tnode.t ->
  [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]
(** The read-before-write fact behind the placement decisions and the routine interface: whether
    every read of a node in [accesses] (typically {!affine_accesses}) is covered by prior writes
    ([`Covered]), covered only thanks to the read-modify-write exemption — a read at its enclosing
    statement's own write position ([`Covered_rmw_exempt]) — or not covered ([`Unknown], with a
    witness). [~guards_dominate:true] lets a guarded write cover a read only where every [If] guard
    enclosing the write also encloses the read (default [false]: any write may). Exposed so
    hand-built IR tests can assert the verdict itself where the pipeline's later passes would mask a
    wrong one (gh-ocannl-1244). *)

val iter_buffer_accesses : touch:(Tnode.t -> unit) -> on_opaque:(unit -> unit) -> t -> unit
(** Calls [touch] on every node whose context buffer the statement reads or writes, [Local_scope]
    bodies included, and [on_opaque] on [Staged_compilation]. Scope locals and the merge buffer own
    no context buffer and are skipped. *)

val buffer_access_spans : stmt_serial:bool -> t list -> (Tnode.t, int * int) Base.Hashtbl.t option
(** gh-ocannl-489 liveness-based buffer aliasing: per-tnode access span over the final
    (post-schedule, post-fission) code of a routine, as a closed interval of positions; the input is
    the routine's kernels in execution order (a singleton when not fissioned).

    Position granularity is the soundness crux. With [stmt_serial:true] every top-level statement of
    every segment gets its own position — sound only for backends where consecutive top-level
    statements of one compiled procedure are fully synchronized (the C backends — parallel [Grid]
    dispatches join before the next statement); with [stmt_serial:false] all statements of a segment
    share one position, since on GPU backends a kernel's top-level statements have no grid-wide
    synchronization between them (that lack is exactly where fission cuts), so only segment
    boundaries — device-ordered by the fissioned routine's event chain — separate lifetimes.

    Accesses are collected structurally over context-buffer reads and writes (including inside
    [Local_scope] bodies and [Tile_mma] headers and fallbacks; excluding scope locals and
    [Get_merge_buffer]). Returns [None] when the code contains [Staged_compilation] (opaque
    accesses: no aliasing plan can be trusted). *)

val sink_zero_outs : t -> t
(** gh-ocannl-489 follow-up: sinks each top-level [Zero_out] to just before the first later
    top-level statement that accesses the zeroed node's buffer (or stops sinking as a barrier).
    [Train.grad_update] emits the surviving [Zero_out]s from [loss.zero_grads] in one up-front block
    (every gradient in the non-accumulating path; under [~accum_steps], trained leaves' zeroings are
    filtered out beforehand), which otherwise starts those gradients' live spans at that block,
    nesting the backprop chain's intervals so {!buffer_access_spans} finds nothing for the arena
    planner to overlay; after sinking, each sunk gradient's span starts at its first accumulation.

    Reordering soundness: a [Zero_out] commutes with any top-level statement that does not access
    the zeroed node's buffer (using the same structural buffer-access walk as
    {!buffer_access_spans}). Sinking stops before any access of the node, any statement containing
    [Staged_compilation] (opaque accesses), or any statement containing a [Workgroup_barrier] or
    [Tile_mma] ({!contains_barrier}: workgroup-scoped synchronization or cooperative matrix
    operations, top-level or nested in a loop, guard, scan or scope); multiple [Zero_out]s sunk to
    the same statement keep their original order. A [Zero_out] with no later access of the node and
    no later barrier (e.g. an export initializing the node for later routines) stays in place; if a
    barrier follows with no access, it sinks to just before that barrier. Apply to whole-routine
    code BEFORE scheduling/fission, so segment cuts and cross-nest merges see the sunk order. *)

(** {2 Printing}

    Both dumps render a [Constant] through {!Utils.decimal_float_literal}: a floating literal that
    parses back to exactly the double it names, so the dump distinguishes [-0.0] from [+0.0] and a
    constant whose 17th significant digit matters from one whose does not (gh-ocannl-713). The dumps
    are the surface a constant bug is chased on, so normalizing the values away there costs a
    session before anyone suspects the view. The C-dialect spellings — [INFINITY], the hexadecimal
    literal for an f32 tie — belong to [C_syntax.c_float_literal] and are deliberately not carried
    here: a dump is not C. *)

val get_ident_within_code :
  ?no_dots:bool ->
  ?blacklist:string list ->
  ?reserved_prefixes:string list ->
  ?reserved:(string -> bool) ->
  t array ->
  Tnode.t ->
  string
(** The code-name minter for the nodes [llcs] mention. A node whose label ident is in [blacklist],
    starts with one of [reserved_prefixes], or satisfies [reserved] (a namespace given by rule, such
    as the implementation's [__x] / [_X], gh-ocannl-1338), is treated as a repeating ident: it takes
    the disambiguated [n<id>_<label>] form rather than the bare label, so it cannot equal a name the
    emitter declares. A prefix reserves a namespace whose members are minted on the fly -- the
    C-family emitters' [ocannl_vec<lanes><suffix>] typedefs, one per lane count (gh-ocannl-1102) --
    which no finite blacklist can list.

    The minter also keeps out of its own namespace whatever the caller passes (gh-ocannl-2103): a
    label spelled like a name minted from a node id ([n5_x], [n5], or [<ns>__n5...], reserved by
    {!Tnode.Ident_minter}) is a repeat, and so, under the [_grad] gradient separator, is a
    non-gradient label [x_grad] when the code holds a gradient of ident [x], so no two nodes mint
    the same identifier. *)

val to_doc_cstyle :
  ?name:string -> ?static_indices:Indexing.static_symbol list -> unit -> t -> PPrint.document
(** Supported debugging dump of lowered code in C operator spellings ({!Ops.unop_c_syntax},
    {!Ops.binop_c_syntax}, {!Ops.ternop_c_syntax}, {!Ops.vec_unop_c_syntax}) dispatched on each
    statement's settled destination precision (and on condition / dynamic-index precisions in [If],
    [Set_dynamic], and [Get_dynamic]), before scheduling and backend rendering. Emits no implicit
    type casts (those belong to backend rendering in [C_syntax] through each backend's
    [convert_precision] hook, defaulting to {!Ops.c_convert_precision}). Pure, like {!to_doc}
    (writes no [debug] field, registers no code name, calls no [Staged_compilation] callback, and
    settles no precision): a statement whose node's precision is unsettled is shown at [single]
    precision and marked [/* precision unsettled */]. Operator spellings and precision threading are
    pinned by [test/operations/ll_printer_styles.ml]. *)

val to_doc :
  ?name:string -> ?static_indices:Indexing.static_symbol list -> unit -> t -> PPrint.document
(** Adheres to the %cd syntax. Pure: printing writes no [debug] field (routine-log source lines are
    rendered at codegen time by {!store_source_printer}), registers no code name (nodes are spelled
    as {!get_ident_within_code} spells them, without its registration), calls no
    [Staged_compilation] callback, printing [/* staged compilation */] in its place, and settles no
    precision: under [output_prec_in_ll_files] an unsettled node prints [<unsettled>]. The [.ll]
    dumps {!optimize} writes show the same text, except that there a [Staged_compilation] callback's
    output is printed; like {!to_doc}, they register no code names and force no unsettled precision.
*)

val store_source_printer : ?reserved:(string -> bool) -> t array -> t -> string
(** [store_source_printer ?reserved programs] mints display identifiers once over [programs] and
    returns a pure printer rendering a single statement in {!to_doc}'s [%cd] syntax. Used by
    [C_syntax] for every routine-logged store without an explicit non-blank [debug] annotation, so
    pre-schedule stores and post-schedule synthesized stores share one batch-wide naming. Passing
    the batch's programs with [reserved] matching emitter-temporary names ensures a node keeps one
    identifier across all segments, including segments serialized by
    [Serial_workgroup.serialize_workgroup_barriers]. Registers no code name, forces no precision,
    calls no [Staged_compilation] callback, and writes no [debug] field. *)

val is_lane0_guard : Indexing.symbol -> scalar_t -> bool
(** Whether a scalar condition is [Schedule.lane0_loop]'s lane-0 guard ([lane == 0] or [0 == lane])
    for [lane]. Shared by {!fragment_transfer}, {!lane_selected_writes}, [Schedule]'s fragment
    store-back matcher, and [C_syntax]'s privatization write-dominance check. *)

val fragment_transfer :
  into_fragment:bool ->
  t ->
  (Indexing.symbol * int * Tnode.t * Tnode.t * Indexing.Index_vec.t * Indexing.symbol list) option
(** One of the accumulator transfers [Schedule.contract_tensorized_accumulator] synthesizes around a
    persistent fragment's reduction —
    [lane { if lane == 0 { serial copy loops { fragment <- target } } }] for [into_fragment], the
    store back otherwise — as
    [(lane, lane width, fragment, target, target indices, copy symbols innermost-first)]. The
    renderer's fragment-scope recognition and the cost model's operand-load count (gh-ocannl-1254)
    both read regions through it.

    A pad-masked contraction's guarded transfers (the init's [Where], the store-back's [If]s) are
    not transfers, by design: the intrinsic loads and stores move whole tiles, which a padded target
    does not have. A staged GPU pipeline's masked loop-site contraction instead stages them through
    a padded scratch tile and wraps the reduction in a plain region whose target is that tile
    (gh-ocannl-1736, [Schedule.contract_tensorized_accumulator]); elsewhere the masked tile is never
    marked as a simdgroup fragment. A marked fragment's region that this function does not recognize
    is refused by [Schedule.fragment_scope_violations]. *)

val lane_selected_writes : ?shared:Set.M(Tnode).t -> t -> Tnode.t list
(** The nodes [llc] writes under a lane-selecting guard ([if lane == 0] of an enclosing [Workgroup]
    loop, the form of {!fragment_transfer}'s transfers): one hardware thread writing on behalf of
    its workgroup. Includes a workgroup leaf copying from [shared] and its paired tail, whose cells
    companions may read with a different lane partition after a barrier. Such a node carries values
    between threads within one kernel, which a no-alias kernel parameter rules out (gh-ocannl-1598):
    [C_syntax] leaves it unqualified. In first-write order, deduplicated. *)

type fragment_region = {
  fr_init : t;  (** The init transfer, fragment <- target. *)
  fr_reduction : t;
  fr_store : t;  (** The store transfer, target <- fragment. *)
  fr_rest : t list;  (** Statements following the region in the same body. *)
  fr_fragment : Tnode.t;
  fr_target : Tnode.t;  (** The backing target the transfers read and write. *)
  fr_target_base : Indexing.Index_vec.t;  (** The target's base indices at the tile origin. *)
  fr_target_ld : int;  (** [fragment_target_ld] of the target. *)
  fr_tile : t;  (** The one [Tile_mma] accumulating into the fragment in the reduction. *)
}

val fragment_region : t -> fragment_region option
(** The persistent-fragment region [Schedule.contract_tensorized_accumulator] synthesizes,
    recognized at the head of a statement sequence: init transfer, reduction, store transfer
    agreeing on fragment, target, lane, width and indices, with exactly one [Tile_mma] into the
    fragment. The renderer's recognition ([C_syntax], which also requires the fragment to be marked
    in [optimized.simdgroup_fragments]) and the cost model's operand-load count (gh-ocannl-1254)
    share it. *)

val mma_operand_layout :
  swizzle_kind option ->
  ld:int ->
  idcs:Indexing.Index_vec.t ->
  dims:Indexing.Dims.t ->
  [ `Plain | `Swizzled_b128 | `Decline of string ]
(** A tile-MMA operand's layout as the emission hooks receive it: [`Plain] unswizzled,
    [`Swizzled_b128] for a b128-swizzled rank-2 tile addressed from its origin with its minor dim as
    leading dimension; [`Decline] (with the reason) for any other swizzle, which renders the scalar
    fallback without reaching a hook. Shared by the renderer and the cost model (gh-ocannl-1254). *)

val contains_explicit_barrier : t -> bool
(** Whether [llc] contains an explicit {!t.Workgroup_barrier} statement (excluding bare
    {!t.Tile_mma} on CPU register-tiled schedules). *)

val contains_barrier : t -> bool
(** Whether [llc] contains an explicit {!t.Workgroup_barrier} or a {!t.Tile_mma} statement. *)

val contains_if : t -> bool
(** Whether [llc] contains an {!t.If} conditional statement (including inside nested
    {!scalar_t.Local_scope} bodies). *)
