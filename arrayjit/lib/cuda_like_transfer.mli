(** Copies between host arrays and device memory, and between devices, on CUDA and HIP
    (gh-ocannl-2666, row H3). They are the backend's part of
    {!Backend_impl.No_buffer_retrieval_or_syncing}, whose contracts hold here. *)

module Make
    (B : Cuda_like_driver.Backend)
    (_ :
      Backend_impl.Device_slab
        with type device = B.device
         and type buffer_ptr = B.Driver.Deviceptr.t) : sig
  (** The second argument is the backend's slab. Each copy is queued on the stream of the context
      whose device it makes current: the destination's, or for {!to_host} the source's. *)

  val from_host :
    around:((unit -> unit) -> unit) ->
    dst:B.context ->
    dst_loc:Backend_intf.buffer_loc ->
    Ndarray.t ->
    unit
  (** [around] is given the copy and runs it once. A driver returns from a copy of pageable memory
      only when it has read the array; an [around] that page-locks the array has to wait for the
      stream itself, and to keep the array alive until then. It is not called for a location whose
      slab is missing. *)

  val to_host : src:B.context -> src_loc:Backend_intf.buffer_loc -> Ndarray.t -> unit

  val device_to_device :
    Tnode.t ->
    into_merge_buffer:Backend_intf.merge_buffer_use ->
    dst_loc:Backend_intf.buffer_loc option ->
    dst:B.context ->
    src_loc:Backend_intf.buffer_loc ->
    src:B.context ->
    unit
  (** With [Copy], first replaces the destination's merge slab if there is none or it is too small.
  *)
end
