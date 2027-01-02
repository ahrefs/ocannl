(** Affine legality queries over access index vectors (gh-ocannl-494, manifesto §6 waypoints 1-2).

    Loop nests are generated from einsum projections, so every access in optimized [Low_level.t]
    code carries its affine index map ([Indexing.Index_vec.t]) natively. This module is the query
    engine over those maps: the procedural schedule-legality analyses (the default annotator's
    per-nest hazard agreement rule, the cross-nest alignment rule, the renderer's [Parallel_grid]
    shared rule, the covering checks) are conservative special cases of the decision procedures
    here, and are being re-derived as queries — one implementation of "is this access pattern
    race-free" instead of three.

    Scope: linear-integer reasoning over box domains — per-axis linear Diophantine equations with
    gcd/interval infeasibility and forced-equality derivation via the mixed-radix injectivity
    criterion (the same criterion as {!Indexing.affine_injective}). No full Presburger machinery:
    every query form needed so far is decided (or conservatively declined) at this level. The
    address queries read accesses through the coordinate view ({!type-coord}): a coordinate the
    caller does not know ([Unknown]: a dynamic axis, a vector run, a [Concat]) contributes no
    information, which errs on the side of declining — soundness is preserved by construction. *)

(** {2 The coordinate view}

    gh-ocannl-1162. [Indexing.Sub_axis] has one meaning in the IR: the axis contributes zero to the
    row-major flat offset while keeping its stride, so a [Sub_axis] run followed by a component
    makes that component a flattened index over the run's whole extent (lowering's flat stores).
    What a caller does NOT know about an access — a dynamic access's data-dependent axis, a vector
    store's run — is a different fact, stated out of band to {!view} rather than written into the
    map: "no information" is unsound for a flattened index, and folding a run into its following
    component is unsound for a placeholder, so the two must never share a spelling. The address
    queries take the view; [Sub_axis] never reaches them.

    A coordinate folds [span] consecutive physical axes whose extents multiply to [size]: a
    [Sub_axis] run with the component after it is one [Known] coordinate indexed by that component,
    a trailing [Sub_axis] is a [Known] zero of its own axis, every other axis is its own coordinate,
    and a group containing the dynamic axis or a [Concat] is [Unknown]. Pair queries re-coarsen both
    sides to the coarsest grouping either needs (mixed radix: an un-flattened [[h; e]] over [[H; E]]
    becomes [E·h + e]; any [Unknown] part makes the merged coordinate [Unknown]). Every coordinate
    is assumed in bounds — the assumption the per-axis reading always made of ordinary components —
    so two addresses coincide exactly when every coordinate does. *)

type coord = private
  | Known of { span : int; size : int; terms : (int * Indexing.symbol) list; offset : int }
      (** The index is the linear form [Σ c·s + offset] (coalesced), within [0 <= index < size]. *)
  | Unknown of { span : int; size : int }
[@@deriving sexp_of]

(** A vector store's opacity ([Set_from_vec]: [length] consecutive FLAT cells from the base). *)
type vec_view =
  | Run of int
      (** The run length: the minor coordinate (the innermost non-unit axis with the unit axes after
          it and a flattened run before it) becomes [Unknown] — or the whole map, when the run
          cannot be proved to stay inside it. *)
  | Blocks of int
      (** The separation form: a minor index divisible by the run length is replaced by its aligned
          quotient (distinct quotients are disjoint runs) when the runs cannot spill into an outer
          coordinate; otherwise as [Run]. *)
[@@deriving sexp_of]

val view :
  ?range:(Indexing.symbol -> (int * int) option) ->
  ?dyn_axis:int ->
  ?vec:vec_view ->
  dims:Indexing.Dims.t ->
  Indexing.Index_vec.t ->
  coord array
(** [view ~dims idcs]: the coordinates of the access map [idcs] into a node of physical [dims]
    (padding included: the buffer the map indexes). [?dyn_axis] names the data-dependent axis,
    [?vec] a vector store's run; [?range] (loop bounds) lets a run be proved not to spill. A map
    whose rank differs from [dims] is one [Unknown] coordinate. *)

val axis_extents : dims:Indexing.Dims.t -> Indexing.Index_vec.t -> int array
(** Per axis of a full-rank access, the extent of the coordinate its component indexes in the
    {!view}: a component after a [Sub_axis] run is a flattened index over the run's whole extent
    product, so an edge guard or an output mask on it compares against that product, never against
    its own axis's dim (gh-ocannl-1165). Every other axis — the run's own, ordinary components —
    keeps its dim; a map of another rank is answered with [dims]. A product that overflows [int]
    raises [Invalid_argument]. *)

val checked_axis_extents :
  dims:Indexing.Dims.t -> Indexing.Index_vec.t -> (int array, string) Result.t
(** {!axis_extents}, with the overflow as an [Error] saying which axes: for a caller that owes a
    typed refusal (gh-ocannl-1306). *)

val common_layout :
  dims:Indexing.Dims.t ->
  Indexing.Index_vec.t ->
  Indexing.Index_vec.t ->
  (Indexing.Index_vec.t * Indexing.Index_vec.t) option
(** [common_layout ~dims a b]: the two full-rank access maps re-expressed in one coordinate layout
    (gh-ocannl-1898). The {!view}s are re-coarsened to the coarsest grouping either side needs, and
    each coordinate is written back at the node's rank as [span - 1] [Sub_axis] entries followed by
    its composed row-major index ([[h; e]] over [[H; E]] against a flattened map becomes
    [[Sub_axis; E·h + e]]; a trailing [Sub_axis] becomes [Fixed_idx 0]). Both results carry
    [Sub_axis] at the same positions, and each addresses exactly the flat cells its original does. A
    side's own grouping is never refined: a flattened index is not split into per-axis components.
    [None] when a map is not of the node's rank or a common coordinate is [Unknown] (a [Concat]
    component). *)

(** {2 The pair-conflict query}

    Can two accesses touch a common cell from different "threads"? Thread identity is a tuple of
    parallel loop indices; the query works over two copies of the iteration space (the [`Left] and
    [`Right] access's enclosing loops), sharing the symbols that are equal across concurrently
    executing threads (static indices, loops enclosing the parallel region — a join separates their
    iterations). *)

type verdict =
  | Disjoint  (** The two accesses never touch a common cell at all. *)
  | Same_thread
      (** Common cells occur only when every paired parallel symbol is equal — conflicts are
          confined to a single thread, where program order applies. *)
  | Cross_thread of string
      (** A cross-thread conflict is possible, or the engine cannot rule one out; the payload is the
          witness/explanation (the axis or symbol pair that failed). *)
[@@deriving sexp_of]

val pair_conflict :
  left_range:(Indexing.symbol -> (int * int) option) ->
  right_range:(Indexing.symbol -> (int * int) option) ->
  dup_left:(Indexing.symbol -> bool) ->
  dup_right:(Indexing.symbol -> bool) ->
  pairs:(Indexing.symbol * Indexing.symbol) list ->
  left:coord array ->
  right:coord array ->
  verdict
(** [pair_conflict ~left_range ~right_range ~dup_left ~dup_right ~pairs ~left ~right]: verdict on
    whether the accesses viewed as [left] and [right] (over the same tensor node; re-coarsened to
    their common frame, declined when they span different axes) can touch a common cell from
    different threads. [left_range s] / [right_range s] give the inclusive iteration bounds of loop
    symbol [s] on that side ([None] for static/unknown symbols). Each side's occurrences of a symbol
    it iterates range over that side's OWN bounds — two sibling loops binding one symbol with
    different bounds must not lend either's bounds to the other (gh-ocannl-1282) — and a shared
    symbol, one value on both sides, over the hull of the bounds of the sides it is shared on. A
    same-nest analysis passes one environment as both. [dup_left]/[dup_right] select the symbols
    iterated independently by each side (its enclosing loops within the analyzed parallel region);
    other symbols are shared — equal across concurrently executing threads. [pairs] is the thread
    identity: the parallel symbols of the left copy paired with those of the right copy (for
    same-nest analyses, pairs of the form [(p, p)]).

    [Same_thread] can follow from a chain of per-coordinate equalities through shared and
    independently iterated variables. Each edge is an exact unit difference with zero offset or
    follows from mixed-radix injectivity on the per-pair combined bounds.

    Sound and conservative: [Disjoint] and [Same_thread] are proven; everything else is
    [Cross_thread]. *)

val separates :
  range:(Indexing.symbol -> (int * int) option) ->
  concurrent:(Indexing.symbol -> bool) ->
  syms:Indexing.symbol list ->
  coords:coord array ->
  bool
(** The separation query: does an access's view tell apart the iterations of a set of loop symbols?
    Where {!pair_conflict} asks whether two accesses of DIFFERENT program positions can collide,
    this asks the same engine about ONE access taken twice — the instance-vs-instance form of the
    question: two instances of the same statement, iterating [concurrent] symbols independently, can
    address a common cell of [idcs] only if they agree on every symbol of [syms].

    [concurrent] must cover every symbol whose value may differ between the two instances, not only
    those of [syms]: with [idcs = acc[w1 + w2]] and [syms = [w1]], holding [w2] equal would "prove"
    that a common cell forces [w1] equal, while instances [(0, 1)] and [(1, 0)] share [acc[1]].
    [syms] is then the subset the caller needs told apart. *)

(** {2 Loop ranges}

    Loop symbols are NOT unique within a routine: sibling loops (two nests, two inner loops of one
    nest, the copies a schedule op mints) may rebind one symbol with different bounds. A per-binding
    list invites [List.Assoc.find], whose first binding silently drops the siblings' values — the
    hole the within-nest form of gh-ocannl-1282 went through. [Loop_ranges.t] holds ONE range per
    symbol, the hull of every binding it was built from, so no lookup can see a part of it
    (gh-ocannl-1305). It is the box environment the queries here are ranged by ([Loop_ranges.find r]
    is a [~range]); [Low_level.loop_ranges] builds it for a program. *)

module Loop_ranges : sig
  type t

  val empty : t

  val bind : t -> Indexing.symbol -> int * int -> t
  (** [bind r s (lo, hi)]: [r] with [s]'s range widened to the hull of its current range and the
      inclusive [lo..hi]. *)

  val of_bindings : (Indexing.symbol * (int * int)) list -> t
  (** The hull, per symbol, of every binding in the list. *)

  val find : t -> Indexing.symbol -> (int * int) option
  (** The inclusive hull of every binding of the symbol; [None] for a symbol no loop binds. *)

  val mem : t -> Indexing.symbol -> bool

  val to_alist : t -> (Indexing.symbol * (int * int)) list
  (** One entry per bound symbol, in symbol order (not program order). *)
end

(** {2 Enclosing loop chains}

    An access or effect's enclosing loops form a single nested chain, outermost first. Unlike a
    routine's sibling loops ({!Loop_ranges}), a single enclosing chain cannot bind the same loop
    symbol twice: shadowing would make a symbol's range ambiguous between outer and inner binders.
    [Loop_chain.t] enforces binder uniqueness at construction with a typed refusal (gh-ocannl-1628).
*)
module Loop_chain : sig
  type t [@@deriving sexp_of, equal]

  type duplicate = { symbol : Indexing.symbol; outer : int * int; inner : int * int }
  [@@deriving sexp_of, equal]

  exception Duplicate_binder of duplicate [@@deriving sexp_of]

  val empty : t
  val is_empty : t -> bool
  val length : t -> int

  val enter : t -> Indexing.symbol -> int * int -> (t, duplicate) Result.t
  (** [enter chain s (lo, hi)]: appends an innermost binder [(s, (lo, hi))] to [chain] (ordered
      outermost first), refusing a symbol already bound in [chain]. *)

  val enter_exn : t -> Indexing.symbol -> int * int -> t
  (** As {!enter}, raising {!Duplicate_binder} on a duplicate symbol. *)

  val of_bindings : (Indexing.symbol * (int * int)) list -> (t, duplicate) Result.t
  (** Builds a chain from an outermost-first binding list, refusing the first duplicate symbol. *)

  val of_bindings_exn : (Indexing.symbol * (int * int)) list -> t
  (** As {!of_bindings}, raising {!Duplicate_binder} on a duplicate symbol. *)

  val map_symbols : t -> f:(Indexing.symbol -> Indexing.symbol) -> (t, duplicate) Result.t
  (** Renames each bound symbol in order, refusing any rename that collides two binders. *)

  val map_symbols_exn : t -> f:(Indexing.symbol -> Indexing.symbol) -> t
  (** As {!map_symbols}, raising {!Duplicate_binder} on a collision. *)

  val find : t -> Indexing.symbol -> (int * int) option
  val mem : t -> Indexing.symbol -> bool

  val to_alist : t -> (Indexing.symbol * (int * int)) list
  (** The enclosing binders, outermost first. *)

  val ranges : t -> Loop_ranges.t
  (** The chain viewed as a {!Loop_ranges.t} box environment. *)
end

val axis_index_to_string : Indexing.axis_index -> string
(** The rendering of one index component the engine's witnesses use, for messages that quote a cell
    beside a witness in one spelling. *)

val separation_failure :
  range:(Indexing.symbol -> (int * int) option) ->
  concurrent:(Indexing.symbol -> bool) ->
  syms:Indexing.symbol list ->
  coords:coord array ->
  string option
(** {!separates} with the engine's witness: [None] where the vector separates [syms], otherwise the
    explanation {!pair_conflict} gives for the cross-thread conflict — the symbol a common cell does
    not force equal — for a refusal message that names what failed. *)

val within_box : range:(Indexing.symbol -> (int * int) option) -> coord array -> bool
(** [within_box ~range coords]: does the viewed access address a cell INSIDE its node — every
    coordinate within [0 <= index < size] — for every valuation of its symbols within their ranges?
    The interval companion of {!covers_box}, which asks about a bijection onto the box; this asks
    only that nothing leaves it.

    Access validity, as distinct from the distinctness {!separates} proves. A symbol with no range
    (a static index parameter) and an [Unknown] coordinate both answer [false]: an unknown value can
    be anywhere, and this query is only ever used to license moving an access to where a guard no
    longer covers it. *)

(** {2 The peel-guard legality query}

    Whether a guard may join the levels that [Low_level.peel_accum_nest] peels down to the
    accumulation base — the one place the dead-level and lane-sharing hazards of hoisting the
    accumulated cell's open/close outside a guard are decided (gh-ocannl-722). The full hazard
    analysis, the [Lane_private_if_separated] escape and its required {!separates}/{!within_box}
    side conditions are documented in the implementation. *)

type peel_guard =
  | Confined_to_peel  (** Every symbol the guard mentions is peeled or bound outside every loop. *)
  | Lane_private_if_separated of Indexing.symbol list
      (** Legal exactly if the accumulated cell {!separates} these enclosing loop symbols. *)
  | Not_peelable of string  (** With the reason, for a decline log. *)

val peel_guard :
  loop_bound:(Indexing.symbol -> bool) ->
  peeled:(Indexing.symbol -> bool) ->
  guard_syms:Indexing.symbol list ->
  peel_guard

(** {2 The covering query} *)

val covers_box : range:(Indexing.symbol -> (int * int) option) -> coord array -> bool
(** [covers_box ~range coords]: whether the viewed access, as its symbols range over their (loop)
    bounds, enumerates every cell of its node exactly once — a bijection onto the box. This is the
    write-dominance building block: a covering unguarded write rewrites the whole array.
    Requirements: each symbol used at most once across the view; per coordinate, a zero-based
    full-extent iterator, a mixed-radix affine combination of zero-based symbols whose radix chain
    exactly composes to the coordinate's size, or [0] on a unit-size coordinate. Generalizes (and is
    checked against) the procedural per-axis rule of [first_access_standalone_covering]. *)

val union_covers_box :
  ?max_boxes:int ->
  ?budget:int ->
  ((Indexing.symbol -> (int * int) option) * coord array) list ->
  bool
(** [union_covers_box writes]: whether the viewed accesses TOGETHER touch every cell of their node,
    each as its symbols range over its own bounds — definite coverage of a node written piecewise
    (gh-ocannl-1795), with no exactly-once promise (that is {!covers_box}). Sound and conservative:
    an access is evidence only where its written set is proved to be a product of contiguous
    per-coordinate runs (in the views' common frame, no varying symbol shared by two coordinates,
    every symbol ranged, no dead range); [false] means "not proved", and so does exceeding
    [max_boxes] (default 4096) accesses or the sweep's strip [budget] (default 10^6). *)

(** {2 Counting} *)

val fiber_cardinality :
  domain:(Indexing.symbol * int) list -> Indexing.Index_vec.t -> [ `Exact of int | `At_least of int ]
(** [fiber_cardinality ~domain idcs]: how many points of the loop box [domain] (symbol, width pairs)
    map to one given cell in the image of the access map [idcs] — the per-cell visit count of a read
    access, and the recompute cost per read site of inlining a setter. Domain symbols absent from
    the map contribute the product of their widths; when the map is injective on its mentioned
    symbols ({!Indexing.affine_injective}) that product is the exact fiber size of every image cell
    (cells outside the image have zero), otherwise it is a lower bound. [Sub_axis] is read in its IR
    meaning — it pins and mentions nothing, while the flattened component after it pins its own
    symbols — which is exact: a coordinate group has one component, and injective coordinates give
    an injective address.

    Both fiber queries assume positive widths and a representable box size. They check the products
    they actually need, without validating the full box or the individual widths. An overflowing
    absent-symbol product gives [`At_least Int.max_value], never an exact count. *)

val fiber_cardinality_ub :
  domain:(Indexing.symbol * int) list ->
  Indexing.Index_vec.t ->
  [ `Exact of int | `At_most of int | `Unknown ]
(** Upper-bound companion of {!fiber_cardinality}: at most how many points of the loop box [domain]
    map to any single cell of the image of [idcs]. Domain symbols absent from the map contribute the
    product of their widths exactly; when the map is injective on its mentioned symbols that is the
    whole fiber and the bound is exact. Otherwise the mentioned symbols' contribution is bounded per
    component (see the implementation), and the smallest component-wise bound is taken. Under the
    same width and box preconditions as {!fiber_cardinality}, this always fits. If the bound's
    checked product overflows, the result is [`Unknown]. *)

val image_cardinality_lb :
  ?range:(Indexing.symbol -> (int * int) option) ->
  ?run:int ->
  domain:(Indexing.symbol * int) list ->
  coord array ->
  int
(** [image_cardinality_lb ~domain v]: a lower bound on the distinct cells an access whose view is
    [v] touches over the loop box [domain] (symbol, width pairs; a symbol absent from it reads as
    fixed). Per [Known] coordinate, its terms' sumset counted after dividing the coefficients by
    their gcd and adding the terms in ascending magnitude — an interval stays an interval while the
    next coefficient is at most its length, disjoint translates multiply, and otherwise the integer
    sumset bound [|S + T| >= |S| + |T| - 1] applies — capped by the coordinate's size (the in-bounds
    assumption of {!view}). Across coordinates, the best product over subsets whose varying symbols
    are pairwise disjoint (the image's projection onto them is a product); [Unknown] coordinates are
    left out. Exact on unit-stride and stride-at-most-window convolution windows ([s*o + k] with
    [s <= K] counts [s*(O-1) + K]); [0] on an empty box (gh-ocannl-1601).

    [?run] (gh-ocannl-1676): the access is a vector store's base, each instance writing [run]
    consecutive flat cells; [v] is then the view built WITHOUT [?vec], and [range] gives the
    symbols' ranges. The run is one more unit term of the coordinate it moves along — the minor one
    where it provably cannot spill out of it, the merged flat index otherwise — over a variable of
    width [run] that no other coordinate shares. Where that coordinate is not known, [v] is read as
    [view ~vec:(Run run)] reads it. *)

val image_cardinality_ub :
  ?range:(Indexing.symbol -> (int * int) option) ->
  ?run:int ->
  domain:(Indexing.symbol * int) list ->
  coord array ->
  int
(** The upper companion of {!image_cardinality_lb} over the same coordinates (and the same [?run]
    frame): the product of the coordinates' value-set counts, the image lying in their product
    whatever symbols they share. A [Known] coordinate's terms are added in the same gcd-normalized
    ascending walk as the lower bound's — exact on interval unions and disjoint translates, and
    [min (n*w) (span + 1)] where the translates may overlap in holes — capped by its size; an
    [Unknown] one takes its whole size. Never above the coordinates' value ranges ([span + 1] for
    [span = Σ |c|·(w - 1)]); the two bounds take the same branch at every step, so they meet
    wherever the walk is exact. An upper bound on the distinct cells under {!view}'s in-bounds
    assumption, for every value a dynamic coordinate takes. Saturates at [Int.max_value], the
    largest representable node cell count, so a caller's [min] with the node's cells keeps it a
    bound (gh-ocannl-1601, gh-ocannl-1676, gh-ocannl-1706). *)

(** {2 Projection-level predicates}

    Queries about the affine LHS map of a projection: {!is_surjective} decides whether every LHS
    position is written — used to elide zero-initialization before assignments; {!is_injective}
    whether no LHS position is written twice — used with {!is_surjective} to elide initialization
    entirely. *)

val segment_width : Indexing.projections -> Indexing.symbol -> int option
(** The width of the component segment this symbol iterates. *)

val block_selector : arity:int -> Indexing.projections -> Indexing.symbol array option
(** The segment each operand supplies of a single LHS concatenation, when there is one segment per
    operand and every operand agrees with its position; [None] when all operands take part. Lowering
    chooses a block's operands by it. *)

val is_surjective : Indexing.projections -> bool
(** Proves exact dense coverage of the row-major LHS buffer from the product-component extents.
    Handles signed affine sums, shared symbols, [Sub_axis] strides and independent complete
    concatenations. Returns [false] for holes, unknown/runtime extents, unsupported
    concat-coordinate mixtures or arithmetic outside the proof's safe integer range. Every target
    block must have a viable producer (segment-choice proof capped at 1024 combinations), so a
    nonempty target of no operands is never covered. [true] means that lowering stores every cell or
    refuses the assignment: where the LHS has one concatenation of a segment per operand, only the
    operand at the segment's position counts as a producer, and lowering, which may let others take
    part ({!block_selector}), always lets that one. So permuted operands that fill every segment are
    declined, and keep an initialization that an operand sharing the target's storage reads. *)

val is_injective : Indexing.projections -> bool

(** {2 Access records}

    The extraction target for [Low_level.affine_accesses] (gh-494 waypoint 1): each tensor-node
    access as an explicit affine relation — the enclosing loop box, the index map into the node's
    cells, and the program placement. ['tn] abstracts the tensor-node type to keep this module below
    [Tnode] in the dependency order. *)

(** gh-561: one component of an access's program position ({!field-a_path}). [Stmt] components are
    per-[Seq] statement indices; the other constructors encode {e intra-statement} order, which bare
    statement positions cannot express. Constructor order is execution order, so the derived compare
    makes lexicographic path comparison program order: a statement's [Cond] ([If] condition)
    evaluates before its [Body], and a [Set]-family statement's [Rhs] (right-hand side and
    dynamic-index reads, including [Local_scope] bodies inlined there) executes before its [Write].
    Every access path ends in [Cond], [Rhs] or [Write], and nothing extends a path past [Write]
    (writes have no interior), so a write's path is never a proper prefix of a read's. *)
type path_comp =
  | Stmt of int  (** Statement index at one [Seq] nesting level. *)
  | Arg of int
      (** A [Local_scope] occurrence's per-statement evaluation position: two scope bodies inlined
          into one statement's scalar tree extend {e distinct} bases, so their interior components
          never interleave. Sibling positions are deliberately {e incomparable} in the visibility
          rule: evaluation order among one statement's operands is not modeled, so no cross-operand
          ordering is claimed. *)
  | Cond  (** Inside an [If] statement's condition. *)
  | Body  (** Inside an [If] statement's guarded body. *)
  | Rhs  (** Inside a [Set]-family statement's right-hand side (or a [Set_local]'s). *)
  | Write  (** The [Set]-family or [Zero_out] statement's own write. *)
[@@deriving sexp_of, compare, equal]

val same_statement : path_comp list -> path_comp list -> bool
(** Whether two accesses sit in the same [Set]-family statement — their paths agree above their
    final component (the write's [Write] against the statement's own direct [Rhs]/[Cond] reads;
    reads nested deeper, e.g. in a [Local_scope] body's statements, have longer paths and do not
    match). This is the path-level counterpart of the [a_stmt_write] subordination. *)

val stmt_head : path_comp list -> int option
(** The path's leading [Stmt] component -- the index of its top-level statement -- or [None] when
    the whole routine is a single statement (its accesses' paths start with an intra-statement
    component; gh-ocannl-1451). A path component, not necessarily an index into [flat_lines]: a loop
    enclosing a sequence adds no component of its own. *)

type 'tn access = {
  a_tn : 'tn;
  a_map : Indexing.Index_vec.t;
      (** The affine map from the loop box into the node's cells. Empty and standing for every cell
          when [a_whole]. *)
  a_write : bool;
  a_dyn_axis : int option;
      (** The data-dependent axis of a dynamic gather/scatter ([Get_dynamic]/[Set_dynamic]'s
          [dyn_axis]); [None] for a static access. The map holds a placeholder there, so it is read
          through {!view} with [~dyn_axis] — that axis an [Unknown] coordinate, every other axis
          still known — never by interpreting the placeholder (gh-ocannl-1174). *)
  a_whole : bool;  (** A whole-node access ([Zero_out]). *)
  a_vec_last : bool;
      (** A vectorized write ([Set_from_vec]): the map is the base of a run of [a_vec_len]
          consecutive flat cells along the minor coordinate, not a single cell — viewed through
          {!vec_view}, never by writing a placeholder into the map. *)
  a_vec_len : int;
      (** The run length of a vectorized write along the minor axis; [0] unless [a_vec_last]. *)
  a_guarded : bool;  (** Under an [If] guard: executes conditionally, never a definite write. *)
  a_gated : bool;
      (** Under a SCALAR gate (gh-ocannl-1016): a read inside a [Where] arm or a gated operand
          ({!Ops.val-binop_conditionality} [Gated_second], {!Ops.val-ternop_conditionality}
          [Cond_and_one_arm]) — evaluated only when the gate selects it, a conditionality inside one
          statement that [a_guarded] (the [If] statement) does not carry. A [Local_scope] body under
          a gate clears it: its definition is hoisted out of the expression and executes
          unconditionally; one under a [Where] arm keeps it, since C_syntax renders the arm's
          definitions under the select's condition (gh-ocannl-2145). Always [false] for a write
          (statements are never gated). *)
  a_rmw : bool;
      (** The statement also reads [a_tn] on its right-hand side (an accumulation): the write
          carries a reduction dependence — an order-sensitive legality dimension (the determinism
          contract): a loop carrying only reduction edges may be reassociated (vectorized) under an
          explicit license, but never parallelized. *)
  a_val_syms : Indexing.symbol list;
      (** Writes only: loop symbols the written value depends on syntactically (index symbols of rhs
          reads, embedded indices, dynamic-index sub-expressions). Direct dependence only — a chain
          through another node's cells is not tracked. *)
  a_stmt_write : Indexing.Index_vec.t option;
      (** Reads only: the index map of the enclosing [Set]/[Set_from_vec]/[Set_dynamic] statement's
          write when the read occurs in that statement's right-hand side; [None] elsewhere ([If]
          conditions and [Local_scope] inner statements carry their own statements' writes), and
          [None] when the read's dynamic coordinate ([a_dyn_axis]) disagrees with the write's — one
          side static and the other dynamic, or two dynamic coordinates of different axes or runtime
          values — since a dynamic slot holds a placeholder, never a position (gh-ocannl-1244). The
          subject of the read-modify-write exemption ([Low_level.rmw_exempt]): matching by statement
          subordination rather than by program path, so a guarded body's write cannot alias its [If]
          condition's read (they share a path). *)
  a_loops : Loop_chain.t;
      (** Enclosing loops, outermost first, with inclusive iteration bounds and unique binders. *)
  a_path : path_comp list;
      (** Lexicographic program-order position: statement indices per [Seq] nesting level,
          interleaved with intra-statement components ({!path_comp}) at each statement the traversal
          descends into. *)
}
[@@deriving sexp_of]

(** {2 Statement effects}

    gh-ocannl-1016: the sibling view of {!type-access}, from the same walk
    ([Low_level.affine_relations]) — what a statement does that no tensor-node access carries. A
    "between two points, what else runs?" question is a query over the two lists: a tensor write is
    an access, everything else that can make code motion observable is a row here. A consumer
    classifies the kinds with an exhaustive match, so a new kind forces each consumer's decision. *)

type 'tn local = { local_tn : 'tn; local_id : int } [@@deriving sexp_of]
(** A scope local's identity, as [Low_level.scope_id] spells it: the node naming the local and its
    scope id. Two locals are the same local only when both agree. *)

type 'tn effect_kind =
  | Local_write of 'tn local
      (** A [Set_local], or a [Scan_loop]'s carried-state initialization or per-iteration rotation:
          the scope local changes value. *)
  | Local_read of 'tn local
      (** A [Get_local], or a [Scan_loop]'s per-iteration rotation reading the carried [next]
          (gh-ocannl-1050): the half of a scope body's inputs no tensor-node access carries. *)
  | Local_declare of 'tn local
      (** A scope local comes into scope: a [Declare_local], a [Local_scope]'s own local, or a
          [Scan_loop]'s carried [prev]/[next] (gh-ocannl-2872). *)
  | Scope_body
      (** A [Local_scope] occurrence: its body's statements run at this position, hoisted ahead of
          the statement whose expression holds it, unconditionally under a gate and under the
          condition of a [Where] arm holding it (gh-ocannl-2145). The body's own accesses and
          effects are rows too, under the path this row names ({!in_scope_body}). *)
  | Barrier  (** A [Workgroup_barrier]. *)
  | Staged  (** [Staged_compilation]: opaque code, whose accesses are not enumerated at all. *)
  | Mma
      (** A [Tile_mma]: its [fallback]'s accesses stand for its footprint, but the construct itself
          is emitted as one tensor-core operation — a code-motion barrier, not the loop nest the
          fallback spells. *)
  | Merge_read of 'tn
      (** A read of the merge buffer sourced from the node ([Get_merge_buffer]): a separate,
          transient input — not an access of the node's own buffer, which is why it is no
          {!type-access}. *)
[@@deriving sexp_of]

type 'tn statement_effect = {
  e_kind : 'tn effect_kind;
  e_loops : Loop_chain.t;  (** Enclosing loops, outermost first, as {!field-a_loops}. *)
  e_guarded : bool;  (** Under an [If] guard, as {!field-a_guarded}. *)
  e_gated : bool;
      (** Under a scalar gate, as {!field-a_gated}: only a [Merge_read] or a [Local_read] can be; a
          [Scope_body] is not, its body being hoisted ahead of the statement. *)
  e_path : path_comp list;
      (** The program position, in the components of {!field-a_path}: a statement-shaped effect
          (every kind but [Scope_body], [Merge_read], [Local_read], and a [Local_scope]'s own
          [Local_declare]) sits at its statement's [Write] — a [Set_local]'s right-hand-side reads
          at the same statement's [Rhs] order before it; a [Merge_read] or [Local_read] at its
          reading expression's position, like a read access (a scan rotation's read of [next] at the
          rotation's [Rhs]); a [Scope_body] and its own [Local_declare] at the base its body's rows
          extend (the [Arg] component). *)
}
[@@deriving sexp_of]

val loops_live : Loop_chain.t -> bool
(** Whether every enclosing loop of an access or effect executes: a row under a dead loop
    ([to_ < from_]) never happens. *)

val in_scope_body : path_comp list -> bool
(** Whether a path lies inside a [Local_scope] body (it crosses an [Arg] component). *)

val within_statement : write:path_comp list -> path_comp list -> bool
(** [within_statement ~write path]: whether [path] lies inside the [Set]-family statement whose own
    write sits at [write] — its right-hand side, the [Local_scope] bodies inlined there, or the
    write itself. [false] when [write] is not a write position. *)

val may_touch_same_cell :
  ?static_range:(Indexing.symbol -> (int * int) option) ->
  dims:Indexing.Dims.t ->
  'tn access ->
  'tn access ->
  bool
(** Whether two accesses (of the same node) can touch a common cell, each access taken over its
    whole loop box — the two sides' iterations paired independently, including iterations of loops
    the sides share (the accesses need not be simultaneous, so a shared loop's symbol varies
    independently between one side's visit and the other's). Symbols bound by neither side's loops
    (static indices) are shared parameters, equal on both sides, bounded by [static_range] when
    known. [dims] is the node's dims (the coordinate view's). Conservative: [false] only when
    {!pair_conflict} proves disjointness. A dynamic access's data-dependent axis is an [Unknown]
    coordinate of its view, so its other coordinates still decide (gh-ocannl-1174); a vectorized
    access is viewed as a [Run] of its length ({!vec_view}), its own loop bounds proving whether the
    run stays inside its minor coordinate; whole-node accesses count as overlapping. *)

val may_read_other_iteration : dims:Indexing.Dims.t -> read:'tn access -> write:'tn access -> bool
(** For accesses to one node in the same {!Low_level.affine_accesses} traversal, could [read] see a
    cell assigned by a different instance of [write]? Inside the write's statement (including an
    inlined scope), a common cell is safe only if it forces every enclosing loop index of the write
    to agree. Across statements only proven disjointness suffices. A caller checking for a clear
    visible even to the same iteration uses {!may_touch_same_cell}. *)

val vec_runs_disjoint : dims:Indexing.Dims.t -> 'tn access -> bool
(** Whether the runs of a vectorized access ([a_vec_last]) are pairwise disjoint in the node's flat
    cell space — the access then touches exactly [base image * a_vec_len] distinct cells
    (gh-ocannl-578). [dims] is the node's dims; the runs move along the minor coordinate of the
    view. Conservative: [false] when any of the sufficient conditions (documented in the
    implementation) is not proved. *)

val read_covered_before :
  ?thread:(Indexing.symbol -> bool) ->
  ?static_range:(Indexing.symbol -> (int * int) option) ->
  dims:Indexing.Dims.t ->
  read:'tn access ->
  writes:'tn access list ->
  unit ->
  [ `Covered | `Unknown of string ]
(** The containment query. [read_covered_before ~read ~writes ()]: is every cell the [read] access
    can touch necessarily written before the read executes — the dominance side of dependence
    analysis, and the fifth decision procedure (gh-494 waypoint 2). Unlike the ∃-flavored
    {!pair_conflict} (negated to prove disjointness), containment is a ∀∃ query — for every read
    instance there must exist a covering write instance. Visibility is same-common-iteration program
    order over {!path_comp} paths; loop-carried coverage is declined, conservatively. An [Unknown]
    read coordinate (a dynamic gather's row, gh-ocannl-1174) ranges over its whole extent; an
    [Unknown] write coordinate (a scatter's row) declines that write. With [?thread] naming the
    parallel (thread-identity) symbols, [`Covered] proves the cell side of the per-thread-copy
    transform. The full variable treatment, the cross-statement value side condition, and the union
    rule for partial covers are documented in the implementation.

    Guarded writes are the caller's choice: include them to mirror guards-taken analyses
    ([Low_level.trace_node_facts] and the coverage queries take guards unconditionally), pre-filter
    [a_guarded] for execution-accurate coverage. [writes] must be accesses of the same node as
    [read], whose dims are [dims]: each write is compared with the read in their views' common
    frame. *)

(** {2 Crosscheck}

    Config [legality_crosscheck]: when enabled, the call sites swapped onto the queries also run the
    legacy procedural analysis and compare. A difference raises {!Crosscheck_divergence}. A query
    stricter than the procedural answer is either a query precision regression or a latent
    unsoundness of the procedural rule, both needing eyes. A query more permissive than the
    procedural answer is silent when the caller's independent reason accounts for it
    ({!pinned_by_position} at both sites that have one, gh-ocannl-3166), and otherwise raises too:
    it may let a race through (gh-ocannl-3188). *)

exception Crosscheck_divergence of string
(** Two spellings of one analysis differ, for no known reason: the legality query and the procedural
    rule, or the two contraction matchers. Its own exception, which
    {!Schedule_outcome.is_process_fatal} names, because the tuner contains an [Invalid_argument] in
    places: as a candidate's decline without [strict_failure_classification], and in a placement arm
    or a diagnostic compile whatever that setting. *)

val crosscheck_enabled : bool lazy_t

val pinned_by_position :
  left_range:(Indexing.symbol -> (int * int) option) ->
  right_range:(Indexing.symbol -> (int * int) option) ->
  pairs:(Indexing.symbol * Indexing.symbol) list ->
  left:Indexing.Index_vec.t ->
  right:Indexing.Index_vec.t ->
  bool
(** The reason the affine query rightly accepts more than the procedural agreement rules: those want
    every axis mentioning a parallel symbol to agree, while one axis is enough. True when each pair
    [(s, s')] has an axis reading [c*s + r] on the left and [c*s' + r'] on the right, [c > 0], with
    [r - r'] always within [(-c, c)]: a common cell then forces [s = s']. [a[i; j]] against
    [a[k; k]] is pinned by axis 0, and [16*b + t] against [16*b' + t'] with [t, t'] in [0..15] by
    its block.

    Deliberately not a second solver: it reads the raw maps, not the {!view}s and equations
    {!pair_conflict} decides by, so a defect there cannot excuse itself. It declines maps of
    different ranks, [Sub_axis], [Concat] and remainders without known ranges, and says nothing
    about vectorized runs or data-dependent axes: the caller must not ask about those. *)

val crosscheck :
  site:string ->
  context:(unit -> string) ->
  procedural_safe:(unit -> bool) ->
  explained:(unit -> bool) ->
  query_safe:bool ->
  witness:string ->
  unit
