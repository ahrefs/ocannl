(** What the runtime code CUDA and HIP share asks of a vendor's driver binding and of the backend
    around it (gh-ocannl-2666, row H3).

    Like {!Backend_intf} it has no [.mli]. A difference between the vendors goes to one of three
    places:

    - {!S}, where only the spelling of a driver fact differs. Its submodules are the bindings' own
      ([cudajit]'s [Cuda], [hipjit]'s [Hip]), with their names, labels and types, so a backend's
      adapter is an [include] of its binding and {!S.error_of_exn}. No operation is wrapped by hand,
      which matters because several share a type and a swap would compile.
    - {!Backend}, for what the shared code reads from the backend's own [dev] record.
    - An argument of the shared module that needs it, where the behaviour differs.

    An operation enters {!S} with its first shared caller. *)

type error = {
  status : string;  (** The status as the binding prints it, e.g. ["CUDA_ERROR_OUT_OF_MEMORY"]. *)
  message : string;  (** The binding's name of the call the driver refused. *)
  out_of_memory : bool;  (** The driver refused device memory. *)
}

module type S = sig
  module Device : sig
    val get_free_and_total_mem : unit -> int * int
    (** Of the device [Backend.set_current] made current. *)
  end

  module Deviceptr : sig
    type t

    val mem_alloc : size_in_bytes:int -> t

    val mem_free : t -> unit
    (** A no-op on a pointer already freed. *)

    val is_freed : t -> bool
    (** False after a {!mem_free} the driver refused, true after one that raised past a successful
        free (the binding's call hook can). *)
  end

  module Stream : sig
    type t

    val memset_d8 : ?offset:int -> Deviceptr.t -> Unsigned.uchar -> length:int -> t -> unit
  end

  val error_of_exn : exn -> error option
  (** [Some] for the binding's own error exception, and only for it: an injected fault or an
      interrupt is not the driver's answer. *)
end

module type Backend = sig
  module Driver : S
  include Backend_intf.Device_types with type runner = Driver.Stream.t

  val set_current : dev -> unit
  (** Makes the device's primary context current for the calling domain. *)
end
