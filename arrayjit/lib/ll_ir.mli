(** Lowered statements, scalar expressions and their structural operations. *)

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
    one asks whether a scope was in the program a given {!Low_level.optimize} call was HANDED, which
    is a per-call fact -- a virtualizer-minted scope handed back into a second [optimize] still
    carries [Inlined_computation] and still is not that call's to retract -- and hand-built IR has
    no honest way to spell "not mine". *)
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

          Contract, enforced by {!Low_level.validate_scan_loops} at both ends of the pipeline:
          [c.prev] and [c.next] are ids, pairwise distinct across [carried], over one node DECLARED
          virtual ([c.prev.tn == c.next.tn]), which names and types the state and is never a buffer;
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
          affine loop symbol for footprint purposes ({!Low_level.loop_ranges},
          {!Low_level.affine_accesses}, interval analysis) -- a scan's accesses stay affine and
          dense even though its values are serial. *)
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
          {!Low_level.rewrite_one_hot_reductions} (transposed one-hot pattern, the embedding-table
          gradient); never constructed by [Assignments] lowering. The enclosing guard (when interval
          analysis has not discharged it) keeps [dyn_value] in range before the write executes.
          Schedule analyses must treat this write as statically unknown: loops whose index reaches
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
          rule; see {!Low_level.validate_parallel}. *)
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
          obligation.) Enforced by {!Low_level.validate_scope_bodies}; the optimization pipeline
          satisfies it by construction.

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
              {!Low_level.rewrite_one_hot_reductions}; never escapes low-level / backend codegen. *)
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
    their [if]s -- in an order decided by {!Low_level.Scope_order.val-plan}, and that order depends
    on the backend (which selects blend) and on the precision each scalar renders at, so it is [e]'s
    to give: {!Low_level.Scope_order.emission} over the backend's {!Low_level.Scope_order.oracle}.
    At each rendering unit -- a [Set], [Set_local] (a scan's init included), [Set_from_vec], an
    [If]'s condition, and a [Set_dynamic]'s index and value together -- the fold visits each
    top-level scope ONCE at its definition position, in [e]'s order: [scalar] and [after_scalar] see
    the [Local_scope] node there, with [placement] set, around its body. Then it walks the unit's
    operands in operand order, where a top-level [Local_scope] is a leaf no hook is shown again (its
    value is a read of the local). A definition under a condition is [gated]. [Emitted] refuses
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

val same_cell : Tnode.t * Indexing.Index_vec.t -> Tnode.t * Indexing.Index_vec.t -> bool
(** The same node at syntactically equal indices. *)

val scalar_precision : scalar_t -> Ops.prec
(** The precision of a scalar value: its origin tensor node's storage precision for a read, a local
    or a scope, the precision annotating the (first) operand of an operation, [single] for a
    [Constant], [int64] for [Constant_bits] and the index precision for an [Embed_index]. *)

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

module For_low_level : sig
  val live : Access_fold.policy
  val in_order : Access_fold.context -> 'a -> select:scalar_t -> ('a -> 'a) list -> 'a

  val fold_statement_positions :
    ?track_guards:bool ->
    init:'a ->
    statement:(Access_fold.context -> 'a -> t -> 'a Access_fold.descent) ->
    t ->
    'a

  val tn_prec : Tnode.t -> Ops.prec
  val loop_over_extents : int list -> body:(Indexing.Index_vec.t -> t) -> t
  val is_get_cell : tn:Tnode.t -> idcs:Indexing.Index_vec.t -> scalar_t -> bool
end
