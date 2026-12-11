open Base
module Cu = Cuda
module Impl = Cuda_backend.Impl

let available = true
let free_message = "cu_mem_free"
let device () = Impl.get_device ~ordinal:0
let alloc_pool ~pool_id ~size_in_bytes = Impl.alloc_pool (device ()) ~pool_id ~size_in_bytes

let free_pool ~pool_id =
  Option.value_exn Impl.free_pool ~message:"CUDA frees its slabs explicitly" (device ()) ~pool_id

let has_pool ~pool_id = Impl.has_pool (device ()) ~pool_id
let resolve ~pool_id = Impl.zero_ranges (device ()) [ ({ Ir.Backend_intf.pool_id; offset = 0 }, 0) ]
let used_memory () = Impl.get_used_memory (device ())

let with_driver_hook on_call f =
  let previous = !Cu.cuda_call_hook in
  Cu.cuda_call_hook :=
    Some
      (fun ~message ~status ->
        Option.iter previous ~f:(fun hook -> hook ~message ~status);
        on_call message ~succeeded:(Cu.is_success status));
  Exn.protect ~f ~finally:(fun () -> Cu.cuda_call_hook := previous)
