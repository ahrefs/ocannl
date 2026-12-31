(** The devices of CUDA and HIP: opening each once, waiting for one, and what the finalizer frees
    (gh-ocannl-2666, row H3).

    Not here, because the vendors differ: the driver's initialization, the discovery of devices, and
    what a device's [dev] record holds. The order of release at exit is each backend's own too. *)

module Make
    (B : Cuda_like_driver.Backend)
    (_ :
      Backend_impl.Device_slab
        with type device = B.device
         and type buffer_ptr = B.Driver.Deviceptr.t)
    (_ : sig
      val num_devices : unit -> int
      (** Initializes the driver if nothing did. *)

      val connect : ordinal:int -> B.dev
      (** Reads what the backend keeps of a device, and leaves its primary context current. Creates
          nothing that has to be released if the rest of the opening fails. *)

      val printf_fifo_key : string
      (** The configuration key of the next field, for the refusal of its value. *)

      val printf_fifo_size : unit -> int option
      (** The configured size in bytes of the device-side [printf] buffer. *)

      val set_printf_fifo_size : int -> unit
      (** For the current context. A driver takes it before the first kernel that prints. *)

      val before_stream : unit -> unit
      (** Runs in each opening that reaches the creation of the stream, right before it. Openings of
          two devices can run it at once. *)
    end) : sig
  (** The second argument is the backend's slab. Each application has a table of its own; a backend
      applies it once. *)

  val get_device : ordinal:int -> B.device
  (** Opens the device, with its one compute stream, on the first call for the ordinal, and answers
      the same device afterwards. Raises {!Backend_intf.Backend_unavailable} if there is no device
      at all, and [Invalid_argument] for an ordinal past the last one.

      Several domains can ask at once. Openings of one ordinal run one after another, so one stream
      is created; openings of different ordinals do not wait for each other. A failed opening
      publishes nothing and the next call starts again, but does not set the [printf] buffer's size
      a second time.

      Lock order: [Utils.with_device_init_deadline], the ordinal's lock, the table's. The table's is
      held for lookups and inserts alone, never across a driver call or a function given here. *)

  val open_devices : unit -> B.device list
  (** The devices opened so far. Takes no lock, so an exit handler or a debug query can neither wait
      for an opening nor deadlock with one. *)

  val finalize : B.device -> unit
  (** What an opened device's finalizer runs: waits for the device's work and frees its constants'
      slabs. The stream is not destroyed. *)

  val await : B.device -> unit
  (** Waits for the stream's work. While routines log, for the context's instead: only that drains
      the device-side [printf], and a caller may close or restore the captured stdout next. *)

  val get_free_and_total_memory : B.device -> (int * int) option
end
