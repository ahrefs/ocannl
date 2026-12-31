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

  module Context : sig
    val synchronize : unit -> unit
    (** Waits for all the work of the current context, every stream's. *)
  end

  module Deviceptr : sig
    type t

    val mem_alloc : size_in_bytes:int -> t

    val mem_free : t -> unit
    (** A no-op on a pointer already freed. *)

    val is_freed : t -> bool
    (** False after a {!mem_free} the driver refused, true after one that raised past a successful
        free (the binding's call hook can). *)

    val string_of : t -> string
    (** Names the address, so two slabs held at once differ. *)

    type region
    (** An address inside an allocation. It keeps the allocation's pointer reachable. *)

    val offset : t -> bytes:int -> region
  end

  module Module : sig
    type func
    (** A kernel of a loaded module, which it keeps loaded. *)
  end

  module Stream : sig
    type t

    val create : ?non_blocking:bool -> ?lower_priority:int -> unit -> t
    (** In the current context. *)

    val memset_d8 : ?offset:int -> Deviceptr.t -> Unsigned.uchar -> length:int -> t -> unit

    val memcpy_H_to_D :
      ?host_offset:int ->
      ?length:int ->
      ?dst_offset:int ->
      dst:Deviceptr.t ->
      src:('a, 'b, 'c) Bigarray.Genarray.t ->
      t ->
      unit
    (** [host_offset] and [length] count elements, [dst_offset] bytes. The binding holds the array
        until the driver call returns, which for page-locked memory is before the copy is done. *)

    val memcpy_D_to_H :
      ?host_offset:int ->
      ?length:int ->
      ?src_offset:int ->
      dst:('a, 'b, 'c) Bigarray.Genarray.t ->
      src:Deviceptr.t ->
      t ->
      unit
    (** In the units of {!memcpy_H_to_D}. *)

    val memcpy_D_to_D :
      ?kind:('a, 'b) Bigarray.kind ->
      ?length:int ->
      ?size_in_bytes:int ->
      ?dst_offset:int ->
      ?src_offset:int ->
      dst:Deviceptr.t ->
      src:Deviceptr.t ->
      t ->
      unit
    (** Within one device. The size is [size_in_bytes], or [length] elements of [kind]. *)

    val synchronize : t -> unit
    (** Waits for the stream's work, and lets go of what its launches retained. *)

    val is_ready : t -> bool
    val destroy : t -> unit

    type kernel_param =
      | Tensor of Deviceptr.t
      | Tensor_at of Deviceptr.region
      | Int of int
      | Size_t of Unsigned.size_t
      | Single of float
      | Double of float

    val launch_kernel :
      Module.func ->
      grid_dim_x:int ->
      ?grid_dim_y:int ->
      ?grid_dim_z:int ->
      block_dim_x:int ->
      ?block_dim_y:int ->
      ?block_dim_z:int ->
      shared_mem_bytes:int ->
      t ->
      kernel_param list ->
      unit
    (** Returns once the launch is queued. The stream retains the kernel and the arguments of an
        accepted launch until it is synchronized or found ready. A freed pointer among the arguments
        raises. *)
  end

  module Graph : sig
    type t
    (** A captured graph: a template, not yet executable. *)

    type exec
    (** An instantiated graph. A launch retains it until its stream is synchronized. *)

    type capture_mode = GLOBAL | THREAD_LOCAL | RELAXED

    val begin_capture : ?mode:capture_mode -> Stream.t -> unit
    val end_capture : Stream.t -> t
    val instantiate : t -> exec
    val launch : exec -> Stream.t -> unit

    val destroy : t -> unit
    (** A no-op on a graph whose destruction was attempted before, refused or not. *)

    val exec_destroy : exec -> unit
    (** A no-op on an exec whose destruction was attempted before, refused or not. No launch of it
        may be pending. *)
  end

  val out_of_memory_status : string
  (** The [status] of a refusal of device memory. *)

  val error_of_exn : exn -> error option
  (** [Some] for the binding's own error exception, and only for it: an injected fault or an
      interrupt is not the driver's answer. *)
end

module type Backend = sig
  module Driver : S
  include Backend_intf.Device_types with type runner = Driver.Stream.t

  val set_current : dev -> unit
  (** Makes the device's primary context current for the calling domain. *)

  val display_name : string
  (** The vendor's name in messages, where [name] is the backend's. *)

  val error_prefix : string
  (** The backend's module, in the message of an invalid argument. *)

  val memcpy_peer :
    size_in_bytes:int ->
    dst_offset:int ->
    src_offset:int ->
    dst:Driver.Deviceptr.t ->
    dst_dev:dev ->
    src:Driver.Deviceptr.t ->
    src_dev:dev ->
    Driver.Stream.t ->
    unit
  (** A copy between two devices, offsets in bytes. CUDA names the two by their contexts, HIP by
      their devices. *)

  val graph_execs : dev -> Driver.Graph.exec Backend_impl.Weak_registry.t
  (** Every graph instantiated on the device, for as long as it is alive. *)
end
