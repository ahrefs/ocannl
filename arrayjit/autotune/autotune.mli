include module type of struct
  include Autotune_core
end

(** {!Context} as a {!Driver}: the only declarations of the autotuner interface naming [Context] or
    [Ir.Assignments] (gh-ocannl-1754, gh-ocannl-2929; gh-ocannl-852's move carries this library with
    [Context]). *)
module Context_driver :
  Driver
    with type ctx = Context.t
     and type routine = Context.routine
     and type program = Ir.Assignments.comp
     and type lowering = Context.lowering
     and type code = Context.code

include module type of Make (Context_driver)
(** The autotuner over {!Context}. *)
