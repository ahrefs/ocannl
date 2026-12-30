(** The slab allocator CUDA and HIP share: a private [(device_id, pool_id) -> device pointer] table
    behind {!Backend_intf.Slab_alloc} (gh-ocannl-2666, row H3).

    {!Backend_impl.Make_slab} is another contract: it folds a location's offset into the pointer it
    resolves, and serves backends whose slabs the GC reclaims. *)

module Make (B : Cuda_like_driver.Backend) : sig
  (** Each application has a table of its own; a backend applies it once. Every access to the table
      is one transaction under its mutex, and no driver call, fault point or callback runs while the
      mutex is held. *)

  (** [resolve_pool] returns the slab's base and leaves the location's offset to the caller, whose
      driver calls take one. *)
  include
    Backend_impl.Device_slab with type device = B.device and type buffer_ptr = B.Driver.Deviceptr.t

  val used_memory : device -> int
  (** The bytes requested for the slabs the device holds now. *)

  val set_on_invalidate_merge_slab : (device -> unit) -> unit
  (** What runs before an existing merge slab is replaced, while it and its claims are still valid:
      the backend destroys the captured graphs that hold its address. Nothing until set. If it
      raises, the slab stays as it was. *)
end
