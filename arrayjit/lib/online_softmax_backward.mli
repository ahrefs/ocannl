(** The online-softmax rewrite's third shape: the fused backward (gh-ocannl-1002). What it computes
    and when it declines is {!Online_softmax}'s contract; the gate is there too. *)

open Lowered_nests
open Online_softmax_core

type link = {
  link_pos : int;
  link_zero : int;  (** Its target's zeroing. *)
  link_env : env;  (** The roles of its loops. *)
  link_rhs : Low_level.scalar_t;  (** The accumulated contribution, reading [source]. *)
  source : Tnode.t;  (** The gradient the link carries on, and the one it accumulates. *)
  target : Tnode.t;
}

type accumulation = {
  nest : nest;
  env : env;
  voc : vocabulary;
  sg : signature;  (** The target's. *)
}

type backward_match = {
  nz : normalizer;
  vp : value_pass;
  dp_env : env;  (** The roles of the loops of [dP += dO * v]. *)
  dp_rhs : Low_level.scalar_t;  (** [dO * v]. *)
  dp_tn : Tnode.t;
  do_tn : Tnode.t;
  links : link list;  (** The elementwise chain from [n.grad] to [dS], in order. *)
  ds_tn : Tnode.t;
      (** The score gradient the two contractions read; [n.grad] itself under no link. *)
  constants : (Tnode.t * float) list;
      (** The nodes the links read that are filled after [emit], with the storage-rounded constant
          each holds. *)
  query_grad : accumulation;  (** [q.grad += dS * k]. *)
  key_grad : accumulation;  (** [k.grad += q * dS]. *)
  value_grad : accumulation;  (** [v.grad += P * dO]. *)
  consumed : int list;  (** The statements the fused nests replace, zeroings included. *)
  kept : int list;  (** Optional auxiliary producers kept in place for observation or readers. *)
  emit : int;  (** Where the fused nests go: the first of the replaced nests. *)
}

val find_backward :
  is_alias_parent:(Tnode.t -> bool) -> routine -> normalizer -> backward_match option
(** The composed backward of the attention the normalizer belongs to, when the fusion preserves what
    it computes: recognition and contract, minting nothing. *)

val emit_backward : routine -> backward_match -> Low_level.t option
(** The per-row [D] and the three fused nests. It declines when a probability cannot be recomputed
    at [emit] (a producer rounding to another precision, an input overwritten since) or an index
    cannot move. *)

val reassociable_local : Tnode.t -> bool
(** {!Online_softmax.reassociable_local}. *)

val mint_dprob : like:Tnode.t -> Ops.prec -> Tnode.t
(** The per-pair [dp] scope local, marked {!reassociable_local}. Minting the marker is the license
    to reassociate, so callers run under [online_softmax_backward]: outside the library, where this
    module is not visible, {!Online_softmax.dprob_local} checks it. *)

val retained_markers : unit -> int
(** The live {!reassociable_local} markers. *)
