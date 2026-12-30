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
  (** What runs before a merge slab in the table is replaced: the backend destroys the captured
      graphs that hold its address. Nothing until set. The slab is still in the table while it runs,
      and if it raises, the slab and the device's merge claims stay as they were. Those claims need
      not be valid: a refused free leaves its slab in the table with none, and the next replacement
      runs this again. *)
end
