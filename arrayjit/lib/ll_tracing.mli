(** Structural tracing and evaluation read charges. *)

open Base
open Ll_ir
open Ll_routine

val read_charge : ?iterated:Set.M(Indexing.Symbol).t -> self:Tnode.t -> scalar_t -> read_charge
(** The one read collector (gh-ocannl-1451): the tensor nodes one evaluation of [llsc], the
    right-hand side of a setter of [self], loads -- the transitive inline-fanin guard's contributors
    (gh-573), shared by [trace_node_facts]' per-setter [setter_groups] and the guard's replay of
    stored computations. [self] and merge-buffer reads are excluded, a gather counts its table,
    projection-discarded operands are not evaluated, and a [Where]'s arms are kept apart as a
    {!Ll_routine.select_charge}, with whether {!speculable_select} admits it. Admission is judged at
    the arms' own annotations and ahead of inlining, an over-approximation of the renderer's (which
    also needs a float compute precision, and on HIP no NaN-literal arm) that errs toward the union
    only. And [Local_scope] bodies -- hoisted, unconditional -- charge the statement whichever arm
    they sit in. Dead loops replay nothing; a [Tile_mma] is opaque. *)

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

module For_low_level : sig
  type capture_candidate = { candidate_tn : Tnode.t; fixed_index_capture : bool }

  val is_complex_comp :
    is_scalar_constexpr:(Tnode.t -> bool) ->
    is_accessing:(Tnode.t -> bool) ->
    is_complex:(Tnode.t -> bool) ->
    scalar_t ->
    bool

  val same_position :
    ?dyn_axis:int ->
    statics_set:Set.M(Indexing.Symbol).t ->
    Indexing.Index_vec.t ->
    Indexing.Index_vec.t ->
    bool

  val cap_alternatives : Tnode.t_set list -> Tnode.t_set list * bool
  val widest_alternatives : Tnode.t_set list -> Tnode.t_set list

  val resolve_alternatives_from :
    blends:bool ->
    expand:(Tnode.t_set -> Tnode.t -> Tnode.t_set list) ->
    init:Tnode.t_set list ->
    read_charge ->
    Tnode.t_set list

  val write_overlap_groups :
    ('w * read_charge) list -> touch:('w -> 'w -> bool) -> read_charge list list

  val binder_widths : Access_fold.context -> int Map.M(Indexing.Symbol).t

  val trace_node_facts :
    static_indices:Indexing.static_symbol list ->
    t ->
    traced_store * capture_candidate list Map.M(Indexing.Symbol).t * Tnode.t option
end
