open Base

module Make (B : Cuda_like_driver.Backend) = struct
  open Backend_intf
  module Driver = B.Driver

  type device = B.device
  type buffer_ptr = Driver.Deviceptr.t

  (* Requested sizes are tracked alongside the pointers so [get_used_memory] can report the bytes
     OCANNL allocated on the device (gh-ocannl-289): the driver's [get_free_and_total_mem] moves in
     allocation granules (~2 MiB on CUDA), which hides sub-granule effects such as the liveness
     planner's arena savings (gh-ocannl-489), and counts other processes' memory. On an APU sharing
     memory with the display that second effect dominates outright -- it is what made
     test/operations/buffer_aliasing report the planner INCREASING the training footprint on HIP
     while decreasing it everywhere else (gh-ocannl-542). *)
  let pools : (int * int, buffer_ptr * int) Hashtbl.Poly.t = Hashtbl.Poly.create ()

  (* gh-ocannl-2728: the table is shared by every device of the backend, and independent contexts on
     separate domains reach it at once (allocation, constant reclamation, address resolution,
     [get_used_memory]). A Base hashtable is not domain-safe -- a lookup racing an insert or a
     resize can miss an existing key, and concurrent inserts into one bucket can lose one -- so, as
     in [Backend_impl.Make_slab], every access goes through [pools_mutex]. No driver call runs while
     it is held: the driver's call hook is public, and a hook that reads the table (or waits on a
     domain that does) would re-enter the non-reentrant mutex or deadlock. *)
  let pools_mutex = Stdlib.Mutex.create ()
  let with_pools f = Stdlib.Mutex.protect pools_mutex f
  let on_invalidate_merge_slab : (device -> unit) ref = ref (fun _ -> ())
  let set_on_invalidate_merge_slab f = on_invalidate_merge_slab := f

  (* The removed entry owns the pointer exclusively across the driver call. A refusal clears the
     binding's flag, whereas a hook raising after success leaves it set. Restore only the table
     entry: for a replaced merge slab the location, capacity, writer and graphs remain invalid, so
     the next copy retries replacement before use. *)
  let free_removed ((device_id, pool_id) as key) ((ptr, _) as entry) =
    try
      let artifact = Resource_fault_injection.Pool { device_id; pool_id; constant = None } in
      Resource_fault_injection.hit ~artifact Gpu_slab_before_free;
      Driver.Deviceptr.mem_free ptr;
      Resource_fault_injection.hit ~artifact Gpu_slab_freed
    with exn ->
      let bt = Stdlib.Printexc.get_raw_backtrace () in
      if not (Driver.Deviceptr.is_freed ptr) then
        (* A concurrent install wins. Never replace its live mapping with the old pointer, whose
           binding finalizer can then retry the free. *)
        with_pools (fun () -> ignore (Hashtbl.add pools ~key ~data:entry : [ `Ok | `Duplicate ]));
      Stdlib.Printexc.raise_with_backtrace exn bt

  let alloc_pool (device : device) ~pool_id ~size_in_bytes =
    B.set_current device.dev;
    let key = (device.device_id, pool_id) in
    let size_in_bytes = max 1 size_in_bytes in
    (* Free-first replacement avoids requiring both merge slabs to fit. Invalidate the complete
       ownership transaction (including any cached graphs referencing the old merge slab) before the
       fallible free/allocation sequence. *)
    let is_merge_slab = Int.equal pool_id merge_buffer_pool_id in
    (* The graph-cache callback synchronizes the stream and destroys graphs, so it runs before
       [pools_mutex] is taken; the claim's removal is then one transaction under it, and the old
       slab is freed only after that made it unreachable, outside the mutex as in [Make_slab]. *)
    if is_merge_slab && with_pools (fun () -> Hashtbl.mem pools key) then
      !on_invalidate_merge_slab device;
    let old =
      with_pools (fun () ->
          let old = Hashtbl.find pools key in
          Option.iter old ~f:(fun _ ->
              if is_merge_slab then
                invalidate_merge_slab device ~remove_slab_claim:(fun () -> Hashtbl.remove pools key)
              else Hashtbl.remove pools key);
          old)
    in
    Option.iter old ~f:(free_removed key);
    if is_merge_slab then
      Resource_fault_injection.hit
        ~artifact:(Merge_slab { device_id = device.device_id; size_in_bytes })
        Merge_slab_before_allocate;
    let ptr =
      try Driver.Deviceptr.mem_alloc ~size_in_bytes
      with exn -> (
        let bt = Stdlib.Printexc.get_raw_backtrace () in
        match Driver.error_of_exn exn with
        | Some { status; message; out_of_memory = true } ->
            (* gh-ocannl-1326: typed here, where the refused size is known, so that every allocation
               site reports one backend-independent shape ([Schedule_outcome.protect] classifies
               it). *)
            let free =
              try Some (fst (Driver.Device.get_free_and_total_mem ()))
              with exn when Option.is_some (Driver.error_of_exn exn) -> None
            in
            raise
              (Schedule_outcome.Device_memory_exhausted
                 {
                   backend = B.name;
                   requested = size_in_bytes;
                   free;
                   detail = status ^ " raised by " ^ message;
                 })
        | _ -> Stdlib.Printexc.raise_with_backtrace exn bt)
    in
    with_pools (fun () ->
        if is_merge_slab then
          commit_merge_slab device ~size_in_bytes ~install_slab_claim:(fun () ->
              Hashtbl.set pools ~key ~data:(ptr, size_in_bytes))
        else Hashtbl.set pools ~key ~data:(ptr, size_in_bytes))

  let free_pool =
    Some
      (fun (device : device) ~pool_id ->
        let key = (device.device_id, pool_id) in
        (* Remove before freeing so nobody resolves or frees an in-flight slab. On refusal
           [finalize] retains the id and retries the restored entry. [free_pools_continuing] has no
           retry owner: a refused slab stays counted in [used_memory]. *)
        Option.iter (with_pools (fun () -> Hashtbl.find_and_remove pools key)) ~f:(free_removed key))

  let has_pool (device : device) ~pool_id =
    with_pools (fun () -> Hashtbl.mem pools (device.device_id, pool_id))

  let resolve_pool (device : device) { pool_id; offset = _ } : buffer_ptr =
    (* Return the slab base. The byte offset is NOT folded into the handle here; callers apply it
       via the bindings' ?offset / ?dst_offset / ?src_offset params or via [Deviceptr.offset]. *)
    with_pools (fun () -> fst (Hashtbl.find_exn pools (device.device_id, pool_id)))

  let used_memory (device : device) =
    with_pools (fun () ->
        Hashtbl.fold pools ~init:0 ~f:(fun ~key:(dev_id, _) ~data:(_, size) acc ->
            if dev_id = device.device_id then acc + size else acc))

  let zero_ranges (device : device) ranges =
    List.iter ranges ~f:(fun (loc, size_in_bytes) ->
        let base = resolve_pool device loc in
        if size_in_bytes > 0 then
          Driver.Stream.memset_d8 ~offset:loc.offset base Unsigned.UChar.zero ~length:size_in_bytes
            device.runner)
end
