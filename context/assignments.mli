(** Assignment computations over tensor nodes. *)

open Base
open Ir

type init_data =
  | Broadcast of float
      (** Host-backed scalar fill of the inferred shape, including its committed padding. Unlike
          [Reshape], this does not constrain the number of elements. *)
  | Reshape of Ndarray.t
  | Keep_shape_no_padding of Ndarray.t
  | Padded of { data : Ndarray.t; padding : Ops.axis_padding array; padded_value : float }
[@@deriving sexp_of, equal]

type buffer = Node of Tnode.t | Merge_buffer of Tnode.t [@@deriving sexp_of, equal]

type fetch_op =
  | Constant of float
  | Constant_bits of int64
  | Constant_fill of float array
  | Range_over_offsets
  | Slice of { batch_idx : Indexing.static_symbol; sliced : Tnode.t }
  | Embed_symbol of Indexing.static_symbol
  | Embed_self_id
  | Embed_dim of Indexing.variable_ref
[@@deriving sexp_of, equal]

type accum_rhs =
  | Ternop of { op : Ops.ternop; rhs1 : buffer; rhs2 : buffer; rhs3 : buffer }
  | Binop of { op : Ops.binop; rhs1 : buffer; rhs2 : buffer }
  | Unop of { op : Ops.unop; rhs : buffer }
  | Block of { op : Ops.unop; rhses : buffer array }
  | Rev_sides of { op : Ops.unop; lhses : buffer option array }
      (** Reverse scatter: [None] skips a target without removing its operand position or
          projection. Skipped targets are neither read nor written, including initialization. *)
[@@deriving sexp_of, equal]

(** A statement: what a program executes, as opposed to the {!t} scaffolding that sequences and
    labels statements. *)
type leaf =
  | Accum_op of {
      initialize_neutral : bool;
      accum : Ops.binop;
      lhs : Tnode.t;
      rhs : accum_rhs;
      projections : Indexing.projections Utils.Lazy.t;
      projections_debug : string;
    }
  | Set_vec_unop of {
      op : Ops.vec_unop;
      lhs : Tnode.t;
      rhs : buffer;
      projections : Indexing.projections Utils.Lazy.t;
      projections_debug : string;
    }
  | Fetch of { array : Tnode.t; fetch_op : fetch_op; dims : int array Utils.Lazy.t }
[@@deriving sexp_of]

(** A program: statements sequenced and labelled. [Leaf] is the one way a statement enters a
    program, so a query over statements takes a {!leaf} and never sees this scaffolding, and a new
    statement kind is an exhaustiveness error exactly at the queries over statements
    (gh-ocannl-818). [sexp_of_t] prints a [Leaf] as its statement alone. *)
type t = Noop | Seq of t * t | Block_comment of string * t | Leaf of leaf [@@deriving sexp_of]

val fold_leaves : t -> init:'a -> f:('a -> leaf -> 'a) -> 'a
(** Folds [f] over the statements in execution order, descending through the [Seq] / [Block_comment]
    scaffolding. Descending is what this module's queries and the tests' finders used to each write
    for themselves, and forgetting to descend through a [Block_comment] loses statements silently --
    so the recursion is written once. *)

val find_map_leaves : t -> f:(leaf -> 'a option) -> 'a option
(** The first [Some] [f] returns over the statements in execution order, as {!fold_leaves} visits
    them; [f] is not called on any statement after it. [None] when every statement maps to [None] or
    there is none. *)

val filter_leaves : t -> f:(leaf -> bool) -> t
(** Keeps the statements for which [f] returns [true] and replaces the rest with {!Noop}, calling
    [f] in execution order while descending through and preserving the [Seq] / [Block_comment]
    scaffolding. *)

type side = Fwd | Bprop [@@deriving sexp, compare, equal]

(** A code fragment generated from a tensor, identified by its owner node and side (gh-ocannl-1724):
    [(t.value, Fwd)] is [t]'s forward code; [(t.grad, Bprop)] is [t]'s backprop code, the code
    propagating {i from} [t.grad] into its children's gradients. *)
module Fragment : sig
  type t = Tnode.t * side [@@deriving compare, sexp_of]
  type comparator_witness

  val comparator : (t, comparator_witness) Comparator.t

  val describe : t -> string
  (** E.g. "the backprop code propagating from grad_t", for refusal messages. *)
end

type comp = {
  asgns : t;
  embedded_nodes : Set.M(Tnode).t;
      (** The nodes in {!field-asgns} that are not in [embedded_nodes] need to already be in
          contexts linked with the {!type-comp} -- an initialization claim, not ownership. *)
  owned : Set.M(Fragment).t;
      (** The tensor-generated code fragments this computation carries. [Context.compile] refuses a
          computation owning a fragment some routine of its compilation lineage already owns. *)
  requires : Set.M(Fragment).t;
      (** The backprop fragments its gradient writes flow into that it does not carry itself.
          [Context.run] refuses the routine unless a routine of its own lineage (never a sibling)
          owns each one. *)
  zeroes : Set.M(Tnode).t;
      (** The gradients whose tensor-generated zeroing this computation carries (gh-ocannl-1744): a
          tensor's [zero_grads] and whatever is sequenced from it. *)
  accumulates : Set.M(Tnode).t;
      (** The gradients its tensor-generated backprop accumulates into (gh-ocannl-1744): the
          operands' gradients a tensor's own gradient code writes, and its embedded children's.
          [Context.compile] refuses a computation accumulating into a gradient that another routine
          of its lineage accumulates into, unless a zeroing compiled before both, and carried by
          neither, resets it; and one accumulating into a gradient whose propagation (its [Bprop]
          fragment) an earlier routine of the lineage already carries. *)
  accumulation_runs : int Map.M(Tnode).t;
      (** For a gradient in [accumulates] and not in [zeroes], the runs of this computation one
          reset of the gradient deliberately spans (gh-ocannl-1781); absent means one. [Context.run]
          refuses a routine that has already accumulated into such a gradient's buffer that many
          times since the buffer was last reset -- by a run of a routine zeroing it, or by a write
          from outside a run. [Train.grad_update ~accum_steps:k] states [k]: the explicit opt-in for
          gradient accumulation over micro-steps. *)
  persists : Set.M(Tnode).t;
      (** The nodes whose written value this computation means to last across runs -- an optimizer
          step ([Train.sgd_one] marks its parameter; {!persisting} marks a hand-written one),
          gh-ocannl-2027. [Context.compile] refuses a computation that itself re-establishes such a
          node ({!persists_undone}). [Context.run] refuses a run of a routine re-establishing such a
          node's buffer from its forward code without reading it ({!forward_recomputed}, over a node
          whose [Fwd] fragment the routine owns) while the buffer still holds a persisting write's
          value, which that run would silently undo; only a write from outside a run replaces the
          value deliberately. *)
  placement_requests : (Tnode.t * Tnode.request) list;
      (** Per-computation placement and observation requests carried from frontend construction to
          compilation (ahrefs/ocannl#1000 Slice 9). Normalized by node identity through
          {!Ir.Tnode.Request_map}. *)
  seed_proposals : (Tnode.t * Tnode.seed_proposal * Tnode.provenance) list;
      (** Test-only current-compile placement seeds (ahrefs/ocannl#1000 §3.5), attached via
          {!For_tests.with_seed_proposals}. *)
}
[@@deriving sexp_of]
(** Computations based on assignments. [Tensor] construction fills in all five sets; zeroing owns
    and requires nothing (it fills [zeroes] only), and initialization and hand-written [%cd]
    assignments fill none: a hand-written write to a gradient neither contributes nor resets. *)

val comp_nodes : comp -> Tnode.t_set * Tnode.t_set
(** All nodes of a computation, split to preserve the first stale-node diagnostic. The first set
    contains {!collect_mentioned}, embedded nodes, fragment owners and requirements, zeroes and
    accumulations. The second contains nodes named only by [persists], [accumulation_runs],
    [placement_requests], or [seed_proposals]. *)

val comp :
  ?owned:Set.M(Fragment).t ->
  ?requires:Set.M(Fragment).t ->
  ?zeroes:Set.M(Tnode).t ->
  ?accumulates:Set.M(Tnode).t ->
  ?accumulation_runs:int Map.M(Tnode).t ->
  ?persists:Set.M(Tnode).t ->
  ?placement_requests:(Tnode.t * Tnode.request) list ->
  ?seed_proposals:(Tnode.t * Tnode.seed_proposal * Tnode.provenance) list ->
  embedded:Set.M(Tnode).t ->
  t ->
  comp
(** The computation constructor; [owned], [requires], [zeroes], [accumulates], [accumulation_runs],
    [persists], [placement_requests] and [seed_proposals] default to empty. *)

val embed_node : Tnode.t -> comp
(** [embed_node node] records a node as embedded without adding an assignment, for an inline tensor
    declaration in a [%cd] operand. *)

val persisting : Tnode.t list -> comp -> comp
(** [persisting nodes c] adds [nodes] to [c]'s {!field-persists}: the writes [c] makes to them are
    meant to last, as a hand-written [%cd] optimizer step's are. *)

val with_requests : (Tnode.t * Tnode.request) list -> comp -> comp
(** [with_requests reqs c] attaches [reqs] to [c]'s {!field-placement_requests}, normalizing through
    {!Ir.Tnode.Request_map} (idempotent duplicates, order-independent [Footprint]-over-[Inline] on
    simultaneous soft preferences, and [Utils.User_error] on [Materialize] with [Require_virtual] on
    the same node). *)

val merge_requests_from : comp list -> comp -> comp
(** Merges [placement_requests] and [seed_proposals] from the given computations into [c] without
    adding their code or fragment ownership (for fragment assembly paths that omit inert code). *)

val require_virtual_nodes : comp -> Tnode.t_set
(** Nodes carrying [Tnode.Require_virtual] in [comp.placement_requests]. *)

module For_tests : sig
  val with_seed_proposals : (Tnode.t * Tnode.seed_proposal * Tnode.provenance) list -> comp -> comp
  (** Attaches current-compile placement seed proposals for test controls (ahrefs/ocannl#1000 §3.5),
      merging them with those [comp] carries by {!Ir.Tnode.normalize_seed_proposals}. Applied at
      lowering without sealing the node before fission. *)

  val without_requests : (Tnode.t -> bool) -> comp -> comp
  (** Drops placement requests matching the predicate, for opt-out test controls. *)
end

val no_fragments : Set.M(Fragment).t
val to_comp : t -> comp
val empty_comp : comp

val context_candidates : t -> Tnode.t_set
(** The nodes a routine of the code can need a context buffer for: every node its leaves write, read
    or fetch, a slice view's parent included. A superset, decided from the code alone: which of them
    a context holds is a question for the routine's sealed placements
    ({!Ir.Tnode.Placements.in_context}), asked by the compile. *)

val guess_materialized : t -> Tnode.t_set
(** The materialization guess: nodes written and not read elsewhere in a sequence, plus every
    [Fetch.Slice]'s view. A [Fetch.Slice]'s parent is treated as a read, never added unconditionally
    as a materialized output: confirmed alias views obtain parent storage through
    {!Ir.Tnode.Placements.propose_alias} during slice resolution, while copy-fallback slices keep
    the parent virtual when it is not otherwise materialized (ahrefs/ocannl#1000 Slice 9). This
    preserves the historical recursive [Seq] subtraction, not a source-value dependency analysis:
    use {!collect_value_reads} for dependencies and {!collect_mentioned} for every node named by the
    code. *)

val collect_mentioned : t -> Tnode.t_set
(** Every node the code mentions, including slice parents, views and written destinations, but
    excluding [Merge_buffer] operands. Syntactic: forces no dims, projections or precision. *)

val collect_value_reads : t -> Tnode.t_set
(** The source-value dependencies of the code (gh-ocannl-2205): the nodes whose values it reads as
    operands. These are an [Accum_op]'s [Node] right-hand-side buffers, or for [Rev_sides] its [lhs]
    (the source; its buffers are written); a [Set_vec_unop]'s [Node] operand; and a [Fetch.Slice]'s
    parent [sliced], whether the slice lowers to a copy or to an alias view -- the view itself is
    defined by that [Fetch], not read, so a reader of the view depends on the view and the view on
    its parent. A node the code writes and then reads is included: callers subtract what they
    provide or embed.

    Not included: a [Merge_buffer tn] operand, which reads another stream's transferred buffer and
    not [tn]'s value in this program; and the prior value an accumulation without
    [initialize_neutral] reads from its own [lhs], which is a write ({!collect_written}), so a
    gradient accumulation is not a dependency on its target. Syntactic: it forces no dims,
    projections or precision and marks no alias, so it is usable before shape inference closes. The
    materialization guess {!guess_materialized} is unaffected by it. *)

val collect_written : t -> Tnode.t_set

val slice_alias_eligible : array:Tnode.t -> sliced:Tnode.t -> bool
(** Whether the [Slice] of [sliced] into [array] may propose an alias (gh-ocannl-293).
    Lineage-independent; forces both nodes' shapes, so it belongs where lowering follows, not where
    shape inference may still be open. *)

val forward_fetched :
  ?fetched_elsewhere:(Tnode.t -> bool) ->
  ?view_aliases:(array:Tnode.t -> sliced:Tnode.t -> bool) ->
  comp ->
  Set.M(Tnode).t
(** The nodes whose forward code [comp] carries as a [Fetch] -- a [Fetch] into a node whose forward
    fragment [comp] owns (gh-ocannl-1876). Only [Tensor.term] emits such a [Fetch] for a leaf (a
    [Tensor.term_init] or literal with at most [limit_constant_fill_size] values, a range, an
    embedded symbol or id), as that leaf's whole forward code, and [Operation.slice] for a view; a
    gradient's zeroing [Fetch] has no forward fragment, and a parameter's initializer owns none
    ([Tensor.init_params]). These are the nodes every run re-establishes, so a write to one does not
    last: [Context.compile]'s refusal and [Train.sgd_update]'s are this one rule.

    A [Slice] counts unless the write through it lasts: a view [view_aliases] (by default, any) over
    a parent this [comp] does not fetch and [fetched_elsewhere] (by default, none) does not name.
    Forward code orders the parent first. A write through an alias reaches the parent and stays over
    data, and over a fetched parent is undone when the parent is fetched again; a copy is copied
    again whatever its parent. Pass the resolved alias lookup at admission; a caller before that
    leaves the copies to one after. *)

val accumulates_from_zero : comp -> Set.M(Tnode).t
(** The nodes [comp] first touches with an accumulation whose neutral element is zero and which
    resets nothing: [=+], [=-], [=||] (gh-ocannl-2013). The operator says the node builds on what it
    holds, and on a fresh buffer that is the neutral element, so the program states its own start. A
    reduction, [=:+], is not among them: it owes its init, and reading its target first means it
    lost it. Neither is a node something reads before accumulating into it, or that its own
    right-hand side reads. *)

val forward_recomputed : ?placements:Tnode.Placements.open_ -> comp -> Set.M(Tnode).t
(** The nodes [comp] re-establishes without using the value they had (gh-ocannl-1998): a node it
    writes whose resulting value is not built from its incoming value, directly or through the nodes
    it wrote on the way. Forward code that recomputes a node, or fetches one, is what this tells
    from a read-modify-write, a running statistic, which builds on whatever it found. Order counts:
    a read after a reset uses the new value, and a read of the old value that the node's own result
    does not reach (a delay line, [y =: s; s =: x]) does not save it. Takes the operators at their
    word: an operand {!Ir.Ops.val-binop_conditionality} leaves unevaluated is no use of a value, and
    assignments are not simplified, so [s =: s *. 0] does use [s]. Every write counts as covering
    its node, as whether a projection does cannot be asked before shapes settle.

    An initializing accumulation with an operand in its target's buffer is folded as a clear and
    then an accumulation, so it gets the verdict of the program that writes the clear as a statement
    ([va =: 0], then [va =+ ...]), imprecision included: a write through a view counts as one of the
    whole parent, which hides that other rows, or a copy, keep the old value (gh-ocannl-3265). A
    slice that copies has a buffer of its own: where no other operand is in the target's, reading it
    uses the old value. Views are recognized with [placements]; without them (the default) only the
    target itself is known to be in its buffer.

    A [Slice] counts exactly when its parent does, the view being taken as an alias of it; whether
    it is one is {!forward_fetched}'s question, for a caller with settled shapes. A slice that
    copies is taken so too: a read of it counts as a read of the parent's current value, though it
    holds the value from when it was taken (gh-ocannl-3265).

    Nothing here asks who owns a write, so a gradient's zeroing or a parameter's initializer in
    [comp] counts. [Context] asks it of each compiled routine, keeping the nodes whose [Fwd]
    fragment the routine owns -- the ones its forward code recomputes -- for {!field-persists}' run
    check (gh-ocannl-2027); {!persists_undone} asks it of a computation persisting a node. *)

val sequence : comp list -> comp
(** Runs the computations in order, uniting their nodes, fragments and gradient sets; a gradient two
    members state different [accumulation_runs] for keeps the smaller, a member accumulating into it
    without zeroing it and stating nothing counting as one. Raises [Utils.User_error], naming the
    fragment, when two members own the same fragment (gh-ocannl-1746): [owned] is a set, so the copy
    would otherwise run twice unseen -- for a backprop fragment, a double-counted gradient. *)

val persists_undone : ?placements:Tnode.Placements.open_ -> comp -> Set.M(Tnode).t
(** The nodes in [comp]'s {!field-persists} that [comp] itself re-establishes without reading them
    ({!forward_recomputed}, a view counting as its parent): every run of [comp] undoes the previous
    run's persisting write, or this run's own, whichever order its code takes. [Context.compile]
    refuses a computation with any (gh-ocannl-2027). *)

val collect_neutral_elem : t -> float option

val limit_constant_fill_size : unit -> int
(** The configured [limit_constant_fill_size]: the most values lowering unrolls for a
    [Constant_fill]. [Tensor]'s literals follow it: a literal of at least two values and at most the
    limit carries a [Constant_fill], one value within the limit a [Constant], no values no fetch,
    and a longer literal is host data. Raises [Utils.Invalid_config_value] when the setting is not
    an integer. *)

type resolved
(** The assignments and their optimization context after slice resolution. Lowering and optimization
    must use the same view redirects and backing storage as admission. *)

val resolve_slices : Low_level.optimize_ctx -> t -> resolved
(** Resolve slice storage after frontend admission. Eligibility forces shapes. *)

val resolve_comp : Low_level.optimize_ctx -> comp -> resolved
(** Apply [comp.placement_requests] and [comp.seed_proposals], resolve slice views against the
    resulting placement state, and redirect [Materialize]/[Observe] on confirmed views to their
    ultimate backing parent. Raises [Utils.User_error] on conflicting requests or incompatible
    sealed decisions. *)

val resolved_placements : resolved -> Tnode.Placements.open_
val resolved_code : resolved -> t

val to_low_level :
  ?placements:Tnode.Placements.open_ ->
  ?static_indices:Indexing.static_symbol list ->
  t ->
  Low_level.t
(** Raw lowering only. Confirmed views in [placements] redirect to their parents. Without a
    placement every slice fetch copies. *)

val to_low_level_doc : ?placements:Tnode.Placements.open_ -> t -> PPrint.document
(** Renders the same raw lowering as {!to_low_level}. During rendering, no code names are
    registered, and ephemeral loop symbols allocated for display lowering are discarded via
    {!Ir.Indexing.discarding_symbols} after lazy shapes and projections are forced. Forces shapes
    (projections and dims) and any storage precisions lowering itself reads (such as operand
    precisions for ops, neutral initializations, and vector unops). *)

val to_doc :
  ?name:string -> ?static_indices:Indexing.static_symbol list -> unit -> t -> PPrint.document
(** Adheres to the [%cd] syntax. Pure: registers no code names and forces no precision or shapes. *)

val to_string : t -> string
(** The code rendered as {!to_doc} renders it, at the layout {!get_name_exn}'s refusal prints. *)

val derived_name : t -> string option
(** The routine name the code's {!Block_comment}s derive (joined with [_then_] across a {!Seq}), or
    [None] when they derive none -- typically a bare [t.Tensor.forward], which [Train.forward] wraps
    in a comment naming the routine. Renders nothing. *)

val nameless_code_excerpt : t -> string
(** The code as {!to_string} renders it, cut to its first lines with a count of the rest: what a
    refusal of a nameless routine prints after its first line, to identify the comp. *)

val get_name_exn : t -> string
(** {!derived_name}, raising [Invalid_argument] where it is [None]. The message's first line names
    the fix, [Train.forward], and the compile's [?name]; a line [The code:] and the
    {!nameless_code_excerpt} follow it. A compile entry point taking no [?name] refuses through
    {!derived_name} instead, with only the fixes it can take ([Train.to_routine]). *)

val lower :
  ?rewrite_target:Rewrites.target ->
  ?blends_value_selects:bool ->
  ?accum_prec:(Ops.prec -> Ops.prec) ->
  Low_level.optimize_ctx ->
  unoptim_ll_source:(PPrint.document -> unit) option ->
  ll_source:(PPrint.document -> unit) option ->
  cd_source:(PPrint.document -> unit) option ->
  name:string ->
  Indexing.static_symbol list ->
  t ->
  Low_level.optimized
(** Resolves slices and calls {!lower_resolved}. [blends_value_selects] is whether the backend
    charges the union of a speculable select's arms, passed on to {!Ir.Low_level.optimize}
    (gh-ocannl-1775), and [accum_prec] its accumulator-residency resolver (gh-ocannl-2444);
    [Comp_lowering.lower_assignments] always states both. *)

val lower_resolved :
  ?rewrite_target:Rewrites.target ->
  ?blends_value_selects:bool ->
  ?accum_prec:(Ops.prec -> Ops.prec) ->
  unoptim_ll_source:(PPrint.document -> unit) option ->
  ll_source:(PPrint.document -> unit) option ->
  cd_source:(PPrint.document -> unit) option ->
  name:string ->
  Indexing.static_symbol list ->
  resolved ->
  Low_level.optimized
(** Lower and optimize in the context carried by {!resolved}, without resolving slices again. *)
