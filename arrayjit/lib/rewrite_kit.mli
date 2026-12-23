(** What a member of the algebraic-rewrite tier ({!Rewrites}) needs besides recognizing its pattern
    ({!Lowered_nests}): a gate, a memo of the nodes it mints, and the scope locals of a carried
    scalar. *)

(** {1 Gates} *)

module Gate : sig
  type t

  val make : (unit -> bool) -> t
  (** [make setting] is a gate [setting] decides unless overridden. The caller spells the
      configuration read, key literal included, inside [setting]: the consistency scans find a key
      by the literal at its read. *)

  val set : t -> bool option -> unit
  (** The programmatic override; [None] restores the setting. *)

  val enabled : t -> bool
end

(** {1 Minted nodes} *)

module Minted : sig
  (** One member's minted nodes, in a namespace of its own: every application numbers its nodes from
      0, and [Tnode.find_namespaced] and the name-only identifiers key on the (namespace, id) pair,
      so no two may share a namespace.

      Sibling lowerings of one program -- placement arms, autotune candidates -- must mint the SAME
      nodes, or the analysis cache, which keys nodes by identity, misses on every one of them. So a
      node is memoized by the source node it is minted for and a [Key], which tells apart whatever
      else the member mints for that source. The entries go with the source node (gh-ocannl-1859).

      Applying the functor registers the memo with {!reset_all}, so a member cannot forget to. A
      marker table a member keeps about its minted nodes is not a memo and is not reset: a reset
      must not revoke the marker of a node already in some lowered code. *)
  module Make (Member : sig
    val own_namespace : string

    module Key : Base.Hashtbl.Key.S
  end) : sig
    val mint :
      ?memory_mode:Tnode.memory_mode * Tnode.provenance ->
      like:Tnode.t ->
      key:Member.Key.t ->
      label:string ->
      dims:int array Lazy.t ->
      Ops.prec ->
      Tnode.t
    (** The node memoized for [like] and [key], or a fresh one of the given shape and precision,
        labelled [label] ahead of [like]'s label, with [memory_mode] requested. Everything a node is
        created from must be determined by [like] and [key]: a memoized node is returned as it is.
    *)

    val reset : unit -> unit
    val retained : unit -> int
  end

  val reset_all : unit -> unit
  (** Drops every member's memo, so that the next lowering mints afresh: the tier's session reset,
      also run ahead of an accessibility snapshot. *)
end

(** {1 Carried scalars} *)

val carried : Tnode.t -> Low_level.scalar_t -> Low_level.carried
(** The two scope locals of a scalar a {!Low_level.t.Scan_loop} carries, over the given state node
    and initial value. [next] is minted before [prev] (gh-ocannl-1974): scope ids reach the emitted
    names, and a record literal minting both would leave the order to field evaluation. *)
