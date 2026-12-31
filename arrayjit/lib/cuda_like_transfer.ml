open Base
module Tn = Tnode

module Make
    (B : Cuda_like_driver.Backend)
    (Slab :
      Backend_impl.Device_slab
        with type device = B.device
         and type buffer_ptr = B.Driver.Deviceptr.t) =
struct
  open Backend_intf
  module Stream = B.Driver.Stream

  (* The length is always given: without it the bindings copy the array's size less the device
     offset, which is nothing at all for a node placed at an offset equal to its own size, as
     bump-packed nodes are. *)
  let length array =
    Bigarray.Genarray.size_in_bytes array
    / Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind array)

  let from_host ~around ~(dst : B.context) ~dst_loc hosted =
    let device = dst.device in
    B.set_current device.dev;
    let base = Slab.resolve_pool device dst_loc in
    around (fun () ->
        let f src =
          Stream.memcpy_H_to_D ~length:(length src) ~dst_offset:dst_loc.offset ~dst:base ~src
            device.runner
        in
        Ndarray.apply { f } hosted)

  let to_host ~(src : B.context) ~src_loc hosted =
    let device = src.device in
    B.set_current device.dev;
    let base = Slab.resolve_pool device src_loc in
    let f dst =
      Stream.memcpy_D_to_H ~length:(length dst) ~src_offset:src_loc.offset ~dst ~src:base
        device.runner
    in
    Ndarray.apply { f } hosted

  let device_to_device tn ~into_merge_buffer ~dst_loc ~(dst : B.context) ~src_loc ~(src : B.context)
      =
    let device = dst.device in
    let size_in_bytes = Tn.size_in_bytes_peek tn in
    let src_base = Slab.resolve_pool src.device src_loc in
    let copy_to (dst_loc : buffer_loc) =
      let dst_base = Slab.resolve_pool device dst_loc in
      let dst_offset = dst_loc.offset and src_offset = src_loc.offset in
      if device.ordinal = src.device.ordinal then
        Stream.memcpy_D_to_D ~size_in_bytes ~dst_offset ~src_offset ~dst:dst_base ~src:src_base
          device.runner
      else
        B.memcpy_peer ~size_in_bytes ~dst_offset ~src_offset ~dst:dst_base ~dst_dev:device.dev
          ~src:src_base ~src_dev:src.device.dev device.runner
    in
    match (into_merge_buffer, dst_loc) with
    | No, None -> invalid_arg (B.error_prefix ^ ".device_to_device: missing dst_loc")
    | No, Some dst_loc ->
        B.set_current device.dev;
        copy_to dst_loc
    | Copy, _ ->
        B.set_current device.dev;
        (* The merge buffer is the device's reserved single-tenant pool, grown in place when a
           larger node arrives. *)
        if device.merge_buffer_capacity < size_in_bytes || Option.is_none !(device.merge_buffer)
        then Slab.alloc_pool device ~pool_id:merge_buffer_pool_id ~size_in_bytes;
        copy_to (Option.value_exn ~here:[%here] !(device.merge_buffer))
end
