(** Serial execution of workgroup-scheduled code on a backend without hardware workgroups
    (gh-ocannl-678). A render-tier pass: [C_syntax] runs it on a scheduled procedure after
    [Low_level.validate_parallel] accepted it, just before rendering. *)

type serialized_workgroup = {
  sw_proc : Low_level.sealed_routine;
  sw_grid_loops : (Indexing.symbol * int) list;
      (** Outermost-first hoisted [Grid] slot loops [(sym, extent)] enclosing [sw_proc.llc]. Each
          loop iterates [0 .. extent - 1]; [C_syntax] emits them around workgroup-entry shared-tile
          poisoning and [sw_proc.llc]. *)
  sw_minted_tns : Tnode.t list;
      (** Fresh kernel-local arrays minted during serialization (replicated thread-private arrays,
          promoted barrier-crossing locals, and narrowing-rounding temporaries). They are in
          [sw_proc]'s traced store but not in its sealed placement, which only the compile's one
          seal decides: whoever asks the storage of a node of [sw_proc] answers [Local] for these
          first. Also passed to {!Kernel_code_cache.canonical_kernel} so repeated compilations hit
          the kernel cache. *)
}

val serialize_workgroup_barriers :
  scope_prec:(Low_level.scope_id -> Ops.prec) ->
  set_local_value_prec:(Low_level.scope_id -> Low_level.scalar_t -> Ops.prec) ->
  reassociable:(Tnode.t -> bool) ->
  Low_level.sealed_routine ->
  serialized_workgroup
(** gh-ocannl-678: lowers a GPU-scheduled procedure carrying [workgroup_shared] tiles,
    [simdgroup_fragments], and/or explicit [Workgroup_barrier]s into a serially-executable
    equivalent for backends without hardware workgroups or shared address spaces (such as [cc]).
    Hoists canonical [Grid] slot loops to the kernel root, binds every
    [Grid]/[Workgroup]/[Workgroup_reduce] loop to its positional slot coordinate (keeping
    reassociable lane all-reduces serial, lowering cell-target collective reductions completely
    before subsequent lane-zero reads, and guarding narrower extents), replicates thread-private
    [Local] arrays and barrier-crossing locals per workgroup thread (preserving assignment rounding
    precision), and fissions the workgroup loops strictly at reached synchronization points without
    inserting phantom barriers at serial loop back-edges or skipped conditional barriers. *)
