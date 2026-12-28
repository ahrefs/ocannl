(** Widening narrow scatter accumulations. *)

open Ll_ir
open Ll_routine

val scatter_accum_namespace : string
(** gh-ocannl-2444: the namespace of the widened accumulator buffers {!widen_narrow_scatters} mints
    for narrow-float [Set_dynamic] add-scatters. *)

val widen_narrow_scatters :
  accum_prec:(Ops.prec -> Ops.prec) ->
  ?static_indices:Indexing.static_symbol list ->
  Tnode.Placements.open_ ->
  traced_store ->
  t ->
  t * traced_store
(** gh-ocannl-2444: accumulates an eligible multi-hit [Half_prec]/[Bfloat16_prec] [Set_dynamic]
    add-scatter into an [accum_prec] buffer (memoized weakly per target and precision in
    {!scatter_accum_namespace}, declared [On_device] and registered in the returned
    {!Ll_routine.type-traced_store}), bracketed by an exact widening load and one narrowing
    store-back, so the target rounds once. Called by {!Low_level.specialize_proc} directly after
    {!Low_level.post_virtualization_pipeline}; exposed for direct testing. Which statements qualify
    (the fail-closed allowlist) is the comment at the implementation. *)
