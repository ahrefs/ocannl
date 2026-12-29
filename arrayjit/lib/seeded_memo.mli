(** The tables behind {!Autotune_core.seeded_memo}: each distinct segment code's seed and sink
    decision, shared by the derivations of one search. A private module of the [autotune] library,
    so outside it [Autotune.seeded_memo] is abstract under every path: a caller shares a memo
    between derivations but cannot seed it with decisions of its own, which a derivation would trust
    as a hit instead of deciding again. *)

type t

val create : unit -> t

val seeds : t -> (string, Sketch_families.sketch_params option) Base.Hashtbl.t
(** Each distinct segment code's seed, keyed as {!Autotune_core.seeded_plan} decides it. *)

val sinks : t -> (string, int option) Base.Hashtbl.t
(** Each distinct segment code's reduction-sink decision, likewise keyed. *)
