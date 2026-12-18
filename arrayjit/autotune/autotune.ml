include Autotune_core

(** {2 The production instantiation}

    The only library in the autotuner stack depending on [context] (gh-ocannl-1754, gh-ocannl-2929):
    the adapter presenting {!Context} as a {!Driver}, and the [include] that makes [Autotune.tune]
    and its siblings the autotuner over it. gh-ocannl-852's move carries this library with
    [Context]. *)

module Context_driver = struct
  include Context

  type ctx = Context.t
  type program = Ir.Assignments.comp

  let routine_name (r : routine) = r.name
  let routine_id (r : routine) = r.routine_id
  let routine_bindings (r : routine) = r.bindings
  let routine_grid (r : routine) = r.grid
  let routine_segments (r : routine) = r.segments
  let routine_mma (r : routine) = r.mma

  (* The name a compile given no [?name] derives ([Backends.lower_assignments]); [None] where none
     derives, for the compile itself to refuse. *)
  let program_name (comp : program) = Ir.Assignments.derived_name comp.asgns
  let program_nodes (comp : program) = Ir.Assignments.collect_mentioned comp.asgns
end

include Make (Context_driver)
