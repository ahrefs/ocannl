open Base

module Make
    (B : Cuda_like_driver.Backend)
    (Slab :
      Backend_impl.Device_slab
        with type device = B.device
         and type buffer_ptr = B.Driver.Deviceptr.t)
    (Vendor : sig
      val num_devices : unit -> int
      val connect : ordinal:int -> B.dev
      val printf_fifo_key : string
      val printf_fifo_size : unit -> int option
      val set_printf_fifo_size : int -> unit
      val before_stream : unit -> unit
    end) =
struct
  open Backend_intf
  module Driver = B.Driver
  module Device = Backend_impl.Device (B) (Slab)

  (* [printf_configured] outlives a failed opening: CUDA refuses the limit once a kernel that prints
     has launched, so a retry must not set it again (gh-ocannl-2693). *)
  type ordinal_init = { lock : Stdlib.Mutex.t; mutable printf_configured : bool }

  let devices_lock = Stdlib.Mutex.create ()
  let devices : (int, B.device) Hashtbl.t = Hashtbl.create (module Int)
  let published_devices : B.device list Atomic.t = Atomic.make []
  let ordinal_inits : (int, ordinal_init) Hashtbl.t = Hashtbl.create (module Int)
  let open_devices () = Atomic.get published_devices
  let find ordinal = Stdlib.Mutex.protect devices_lock (fun () -> Hashtbl.find devices ordinal)

  let ordinal_init_state ordinal =
    Stdlib.Mutex.protect devices_lock (fun () ->
        Hashtbl.find_or_add ordinal_inits ordinal ~default:(fun () ->
            { lock = Stdlib.Mutex.create (); printf_configured = false }))

  let publish ordinal device =
    Stdlib.Mutex.protect devices_lock (fun () ->
        Hashtbl.set devices ~key:ordinal ~data:device;
        Atomic.set published_devices (Hashtbl.data devices))

  let finalize (device : B.device) =
    B.set_current device.dev;
    Driver.Context.synchronize ();
    (* gh-ocannl-344: constants are bump-packed, so several cache entries share one constant pool
       slab. Freeing per entry would free a slab twice. *)
    Hashtbl.data device.constant_buffer_cache
    |> List.map ~f:(fun (loc : buffer_loc) -> loc.pool_id)
    |> List.dedup_and_sort ~compare:Int.compare
    |> List.iter ~f:(fun pool_id ->
        Option.iter Slab.free_pool ~f:(fun free -> free device ~pool_id))

  let configure_printf state =
    if Utils.debug_log_from_routines () && not state.printf_configured then
      Option.iter (Vendor.printf_fifo_size ()) ~f:(fun size ->
          if size <= 0 then
            raise
              (Utils.Invalid_config_value
                 {
                   key = Vendor.printf_fifo_key;
                   value = Int.to_string size;
                   expected = "a positive integer (bytes), or nothing to leave it unset";
                 });
          Vendor.set_printf_fifo_size size);
    state.printf_configured <- true

  let open_device state ordinal =
    let dev = Vendor.connect ~ordinal in
    configure_printf state;
    Vendor.before_stream ();
    let stream = Driver.Stream.create ~non_blocking:true () in
    let device = Device.make_device dev stream ~ordinal in
    Stdlib.Gc.finalise finalize device;
    publish ordinal device;
    device

  let get_device ~ordinal =
    let n = Vendor.num_devices () in
    (* No devices at all is "this backend is not available here" ([Context.auto] moves on); asking
       for an ordinal past an existing device is an ordinary caller error. A driver that fails to
       initialize propagates out of [num_devices] unchanged. *)
    if n = 0 then
      raise
      @@ Backend_unavailable
           {
             backend = B.name;
             detail = [%string "the driver reports no %{B.display_name} devices"];
           };
    if ordinal < 0 || n <= ordinal then
      invalid_arg [%string "Exec_as_%{B.name}.get_device %{ordinal#Int}: not enough devices"];
    match find ordinal with
    | Some device -> device
    | None ->
        let state = ordinal_init_state ordinal in
        Stdlib.Mutex.protect state.lock (fun () ->
            match find ordinal with Some device -> device | None -> open_device state ordinal)

  let await (device : B.device) =
    B.set_current device.dev;
    if Utils.debug_log_from_routines () then Driver.Context.synchronize ()
    else Driver.Stream.synchronize device.runner

  let get_free_and_total_memory (device : B.device) =
    B.set_current device.dev;
    Some (Driver.Device.get_free_and_total_mem ())
end
