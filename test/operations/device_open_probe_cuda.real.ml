open Base
module Cu = Cuda

let available = true

let with_open_hook ~init_barrier ~open_barrier f =
  let previous = !Cu.cuda_call_hook in
  let init_calls = Atomic.make 0 in
  let set_limit_calls = Atomic.make 0 in
  let set_limit_statuses = ref [] in
  let stream_create_calls = Atomic.make 0 in
  let active = Atomic.make true in
  let msg_lock = Stdlib.Mutex.create () in
  let messages = ref [] in
  let on_init_barrier, both_domains_reached_driver_init =
    Device_open_probe_common.make_rendezvous ~wait_s:0.15
  in
  let on_open_barrier, both_domains_reached_init =
    Device_open_probe_common.make_rendezvous ~wait_s:0.25
  in
  Cu.cuda_call_hook :=
    Some
      (fun ~message ~status ->
        Option.iter previous ~f:(fun hook -> hook ~message ~status);
        if Atomic.get active then (
          Stdlib.Mutex.protect msg_lock (fun () -> messages := message :: !messages);
          if String.equal message "cu_init" then (
            Atomic.incr init_calls;
            if init_barrier then on_init_barrier ());
          if String.is_substring message ~substring:"set_limit" then (
            Atomic.incr set_limit_calls;
            Stdlib.Mutex.protect msg_lock (fun () ->
                set_limit_statuses :=
                  Sexp.to_string (Cu.sexp_of_result status) :: !set_limit_statuses));
          if String.is_prefix message ~prefix:"cu_stream_create" then
            Atomic.incr stream_create_calls;
          if open_barrier && String.equal message "cu_mem_get_info" then on_open_barrier ()));
  Exn.protect
    ~f:(fun () ->
      let result = f () in
      Atomic.set active false;
      let counts : Device_open_probe_common.hook_counts =
        {
          init_calls = Atomic.get init_calls;
          both_domains_reached_driver_init = Atomic.get both_domains_reached_driver_init;
          set_limit_calls = Atomic.get set_limit_calls;
          set_limit_statuses =
            Stdlib.Mutex.protect msg_lock (fun () -> List.rev !set_limit_statuses);
          stream_create_calls = Atomic.get stream_create_calls;
          both_domains_reached_init = Atomic.get both_domains_reached_init;
          messages = Stdlib.Mutex.protect msg_lock (fun () -> List.rev !messages);
        }
      in
      (result, counts))
    ~finally:(fun () ->
      Atomic.set active false;
      Cu.cuda_call_hook := previous)

let live_streams () = Cu.Stream.get_total_live_streams ()

let printf_fifo_size ~ordinal =
  let dev = Cu.Device.get ~ordinal in
  Cu.Context.set_current (Cu.Context.get_primary dev);
  Cu.Context.get_limit Cu.Context.PRINTF_FIFO_SIZE

let num_devices () = Cuda_backend.Impl.num_devices ()
let get_device_id_unwrapped ~ordinal = (Cuda_backend.Impl.get_device ~ordinal).device_id
