(** The nest view of raw lowered code shared by the recognizers of the algebraic-rewrite tier
    ({!Rewrites}): {!Online_softmax}, {!Prefix_scan} and {!Winograd} read a routine as its top-level
    statements, each either a perfect serial nest with one [Set] at the bottom or opaque to them,
    plus a census of who writes and reads which node. *)

val ( let* ) : 'a option -> ('a -> 'b option) -> 'b option

(** {1 Nests}

    Every [Accum_op] lowers to one top-level nest: serial loops from the outside in and a single
    [Set] at the bottom. A guard, a scan or a hardware-annotated loop anywhere in a statement makes
    it invisible to the recognizers. *)

type loop = { index : Indexing.symbol; from_ : int; to_ : int }

type nest = {
  loops : loop list;  (** Outermost first. *)
  tn : Tnode.t;
  idcs : Indexing.Index_vec.t;
  llsc : Low_level.scalar_t;
}

val nest_of : Low_level.t -> nest option

val wrap : loop list -> Low_level.t -> Low_level.t
(** Serial loops around a body, the first loop outermost. *)

val mentions : Indexing.symbol -> Indexing.Index_vec.t -> bool
(** Whether a plain iterator of the symbol is among the indices. *)

val is_loop : nest -> Indexing.symbol -> bool

val reduction : nest -> (Ops.binop * Low_level.scalar_t) option
(** The accumulation operator and the accumulated operand of a nest [lhs[i] := lhs[i] op rhs]
    (either operand order for [Add] and [Max]) whose [rhs] does not read [lhs]. *)

val pointwise : nest -> bool
(** An elementwise definition: the value reads no cell of its own target. *)

val map_scalar :
  idx:(Indexing.axis_index -> Indexing.axis_index option) ->
  get:(Tnode.t -> Indexing.Index_vec.t -> Low_level.scalar_t option) ->
  Low_level.scalar_t ->
  (Low_level.scalar_t * bool) option
(** The expression with every index rewritten by [idx] and every read [get] answers replaced, and
    whether any read was replaced. A scope, local, dynamic or merge-buffer read declines. *)

(** {1 Routines} *)

type routine = {
  stmts : Low_level.t array;  (** The top-level statements, in order. *)
  nests : nest option array;
  writers : (Tnode.t, int list) Base.Hashtbl.t;
  reads : Base.Set.M(Tnode).t array;
  opaque : bool array;
}
(** The census is read off each statement's relations (gh-ocannl-1050), which enter loop, scan,
    guard and scope bodies alike. A merge-buffer read counts as a read of its source node. *)

val routine_of : Low_level.t -> routine

val writers : routine -> Tnode.t -> int list
(** The positions of the statements writing the node, ascending. *)

val reads_at : routine -> int -> Base.Set.M(Tnode).t

val readers : routine -> Tnode.t -> int list
(** The positions of the statements reading the node, ascending. *)

val outside_readers : routine -> Tnode.t -> int list
(** {!readers} without the node's writers: an accumulation reads its own target. *)

val target_of : routine -> int -> Tnode.t option
(** The node the statement at a position zeroes, or its nest writes. *)

val accumulated : routine -> Tnode.t -> (int * (int * nest * Low_level.scalar_t) list) option
(** When the node's writers are a zeroing followed by accumulating nests, so that its value is the
    sum of their contributions: [(zeroing, [(position, nest, contribution)])]. *)

val definition : routine -> Tnode.t -> (int * nest) option
(** The one pointwise nest defining the node, if it is defined exactly once and elementwise. *)

val covers_whole : nest -> bool
(** Whether a nest writes every cell of its node once: instantiating a definition at arbitrary
    subscripts is sound only then. *)

type shared_binding = {
  id : Low_level.scope_id;
      (** Placeholder local [{ tn; scope_id = slot }] referencing the shared producer's [tn] and a
          dense slot [0, 1, ...] without minting a fresh [Tnode.t]. *)
  rhs : Low_level.scalar_t;
}

type unfolded = {
  bindings : shared_binding list;
      (** Shared compound definitions (read more than once at the same position and subscripts), in
          topological definition-before-use order. Later [rhs]s and [expr] reference them via
          [Low_level.Get_local b.id]. *)
  expr : Low_level.scalar_t;
  defs : int list;  (** Positions of all definitions unfolded (inline and shared alike). *)
}

val unfold : routine -> stop:Tnode.t list -> before:int -> Low_level.scalar_t -> unfolded option
(** The expression a read stands for, unfolded through single-writer elementwise definitions and
    constant fills (short of the [stop] nodes) that write their whole node in program order ahead of
    the statement reading them (top-level reads before [before]), with any shared compound
    definitions bound once into [bindings] and all unfolded definition positions in [defs]. Each
    recursive step follows a single writer at a position strictly below [before], and each shared
    [(pos, subscripts)] pair is unfolded once into [bindings], so unfolding terminates in linear
    time per distinct [(pos, subscripts)] without a depth cap or dropping shared intermediates. *)

val unfolded_reads : unfolded -> (Tnode.t * Indexing.Index_vec.t) list option
(** The node reads left in the bindings and the expression, the last one first, repeats included. *)

val bind_shared :
  unfolded ->
  fresh:(Low_level.scope_id -> Low_level.scope_id) ->
  idx:(Indexing.axis_index -> Indexing.axis_index option) ->
  get:(Tnode.t -> Indexing.Index_vec.t -> Low_level.scalar_t option) ->
  (Low_level.t list * Low_level.scalar_t) option
(** The code of an unfolded expression: the statements declaring and setting one scope local per
    binding, in the bindings' order, and the expression reading them. [fresh] names the local a
    placeholder stands for (called once per binding, in order, before anything is instantiated);
    [idx] and [get] instantiate the right-hand sides and the expression as in {!map_scalar}. *)

(** {1 Index arithmetic} *)

val subst_scalar :
  ?get:(Tnode.t -> Indexing.Index_vec.t -> Low_level.scalar_t option) ->
  (Indexing.symbol -> Indexing.axis_index option) ->
  Low_level.scalar_t ->
  Low_level.scalar_t option
