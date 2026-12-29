(** Driver-free autotuner library (gh-ocannl-2929). Depends on [ir] and [utils], never on [context],
    so a direct [Context.] reference inside {!Make} or its helper modules fails [dune build @check].
    The production instantiation over [Context] lives in the [neural_nets_lib.context] library
    ([context/]). *)

include module type of struct
  include Autotune
end
