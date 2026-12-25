(** The online-softmax rewrite's fourth shape: the single-pass block fold (gh-ocannl-1003). What it
    computes and when it declines is {!Online_softmax}'s contract; the block size is there too. *)

open Lowered_nests
open Online_softmax_core

type fold_match = {
  nz : normalizer;
  vp : value_pass;
  block : int;  (** The requested key block size, not yet capped at the key count. *)
  canon : (role * Indexing.symbol) list;
      (** The symbols the scores' definition is instantiated at, one per role. *)
  chain : unfolded;  (** That definition, unfolded down to the score reduction [sr]. *)
  sr : Tnode.t;
      (** The score reduction [q * k^T]: the one node [chain] reads that a single product
          accumulation defines. *)
  sr_idcs : Indexing.Index_vec.t;
      (** The one cell of [sr] the chain reads, in [canon]'s symbols. *)
  sr_zero : int;
  sr_pos : int;
  sr_nest : nest;
  sr_rhs : Low_level.scalar_t;  (** The accumulated product of [sr_nest]. *)
  inputs : (Tnode.t * int) list;
      (** The score's operands and the chain's leaves, each with the position of its first composed
          read. *)
  state : Tnode.t list;
      (** [m], [l] and the nodes defined from them between the max and the value pass. *)
  live_nodes : Tnode.t list;  (** The nodes of [state] a statement after the value pass needs. *)
  live_defs : int list;  (** The definitions of [live_nodes], which move behind the fold. *)
  replaced : int list;
      (** The statements the fold stands for whatever becomes of the score chain: the normalizer's,
          the value pass's, and the definitions of [state] nothing needs. *)
}

type fold = {
  f_consumed : int list;  (** The statements the fold replaces, moved definitions included. *)
  f_kept : int list;
      (** Optional score-chain producers kept in place for observation or readers. *)
  f_at : int;  (** Where it goes: the value pass's position. *)
  f_code : Low_level.t;  (** The fold, then the moved definitions. *)
}

val find_fold : routine -> normalizer -> block:int -> fold_match option
(** The attention the normalizer belongs to, when one pass over its key blocks preserves what it
    computes: recognition and contract. It mints only [canon]'s symbols. *)

val build_fold :
  is_alias_parent:(Tnode.t -> bool) ->
  routine ->
  fold_match ->
  (fold, Tnode.t * root) Result.t option
(** The fold's code, then which of the matched statements it replaces. [None] keeps the two-pass
    form: the code cannot be built, or the fold would consume a definition it reads. [Error] keeps
    the attention composed: a node it would no longer write is observed. The code is built first
    because an attention the fold cannot express takes the two-pass form, observed or not. *)

val fold_tile_role : Tnode.t -> [ `Scores | `Numerator ] option
(** {!Online_softmax.fold_tile_role}. *)

val retained_markers : unit -> int
(** The live {!fold_tile_role} markers. *)
