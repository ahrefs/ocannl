include Autotune_core

(** {2 The production instantiation}

    The only library in the autotuner stack depending on [context] (gh-ocannl-1754, gh-ocannl-2929):
    the adapter presenting {!Context} as a {!Driver}, and the [include] that makes [Autotune.tune]
    and its siblings the autotuner over it. gh-ocannl-852's move carries this library with
    [Context]. *)

module Context_driver = struct
  include Context

  type ctx = Context.t
  type program = Assignments.comp

  let backend_name ctx = Ir.Backend_intf.Backend_name.of_string (Context.backend_name ctx)
  let routine_name (r : routine) = r.name
  let routine_id (r : routine) = r.routine_id
  let routine_bindings (r : routine) = r.bindings
  let routine_grid (r : routine) = r.grid
  let routine_segments (r : routine) = r.segments
  let routine_mma (r : routine) = r.mma

  (* The name a compile given no [?name] derives ([Comp_lowering.lower_assignments]); [None] where
     none derives, for the compile itself to refuse. *)
  let program_name (comp : program) = Assignments.derived_name comp.asgns
  let program_nodes (comp : program) = Assignments.collect_mentioned comp.asgns
  let to_host = Context.snapshot_for_autotune
  let from_host = Context.restore_for_autotune

  let compile ?name ?lowered_transform ?kernels_transform ctx comp bindings =
    Context.compile ?name ?lowered_transform ?kernels_transform ctx comp bindings

  let compile_outcome ?name ?lowered_transform ~provenance ?candidate ctx comp bindings =
    Context.compile_outcome ?name ?lowered_transform ~provenance ?candidate ctx comp bindings

  let lower_outcome ?name ~provenance ?candidate ctx comp bindings =
    Context.lower_outcome ?name ~provenance ?candidate ctx comp bindings
end

include Make (Context_driver)
