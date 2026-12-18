(** Driver-free autotuner library (gh-ocannl-2929). Depends on [ir] and [utils], never on [context],
    so a direct [Context.] reference inside {!Make} or its helper modules fails [dune build @check].
    The production instantiation over [Context] lives in the [arrayjit.autotune] library
    ([arrayjit/autotune/]). *)

include module type of struct
  include Autotune
end
