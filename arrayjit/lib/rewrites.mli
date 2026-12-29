(** The algebraic-rewrite tier over raw lowered code: pattern-directed substitutions that CHANGE the
    computation, where the schedule transforms only rearrange a fixed one. [Assignments.lower]
    applies the tier between [to_low_level] and [Low_level.optimize], ahead of the analyses, so the
    traced store and the placements see the rewritten routine. A member declines at a site where its
    replacement would leave an observed node without its definition. A node's declared non-virtual
    kind constraint, storage request, slice backing obligation or observation request protects that
    definition. Optimization decisions in a lineage's placement table are outside this check.

    Each member is gated by config keys of its own (the [approximate] profile is the umbrella that
    turns them all on), classified [Code_borne]: the rewritten code carries the decision, so no
    digest needs the key. The tier is a static list -- explicit order, and no registration that a
    dropped unreferenced module could silently skip.

    Members feed each other (a rewrite can expose another's pattern, in either order), so the tier
    runs the enabled members in order until the code stops changing, judged by structural equality.
    The contract that makes this terminate: a member is idempotent on its own output, and every
    application consumes at least one instance of its pattern. A member that keeps rewriting past
    {!max_rounds} rounds is refused as malformed rather than looped on. *)

type target = {
  online_softmax_auto_block : int;
  winograd_order : Winograd.order;
      (** [Registers] where a kernel binds a hardware grid of threads, [Tile_scratch] on a host. *)
}
(** Device economics needed before lowering analyses. Supplied by backend limits rather than
    selected by backend name; kept separate from [Backend_intf] to avoid an IR/interface dependency
    cycle. *)

val conservative_target : target
(** Backend-free lowerings decline automatic block folding, though explicit numeric sizes still
    apply, and take Winograd's host order. *)

type rewrite = {
  name : string;  (** The config key that gates it, or the keys when several do. *)
  enabled : unit -> bool;
  apply : intent_root:Online_softmax.intent_root_fn -> target -> Low_level.t -> Low_level.t;
  retained : unit -> int;
      (** How many entries the member's tables hold now. Whatever a member keeps about a node is
          keyed by that node ({!Tnode.Weak_table}), so a session's rewrite state goes with the
          graphs it drops, with no reset between them (gh-ocannl-1859). *)
}

val tier : rewrite list
(** The members, in application order: {!Online_softmax} (gh-ocannl-483), {!Winograd}
    (gh-ocannl-505), {!Prefix_scan} (gh-ocannl-1758), then {!Fp_algebra} (gh-ocannl-998) -- the
    recognizers first, the normalizing algebra last, since contraction would hide the value
    reduction the softmax hoist matches and the [d + a * b] accumulations the Winograd and
    triangular-mask recognizers match. *)

val max_rounds : int

val reset : unit -> unit
(** Drops every member's memo of minted nodes, for the session-reset boundary
    ([Tensor.unsafe_reinitialize]). It is {!Rewrite_kit.Minted.reset_all}: a member's memo registers
    itself by being made. *)

val retained : unit -> (string * int) list
(** Every member's [retained], by name: a diagnostic. *)

val apply :
  ?intent_root:Online_softmax.intent_root_fn -> ?target:target -> Low_level.t -> Low_level.t
(** The enabled members to a fixpoint; the identity when none is enabled. *)
