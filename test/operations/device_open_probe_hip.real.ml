open Base
module H = Hip

let available = true

type hook_counts = {
  set_limit_calls : int;
  stream_create_calls : int;
  barrier_overlap : bool;
  messages : string list;
}

let with_open_hook ~barrier f =
  let previous = !H.hip_call_hook in
  let set_limit_calls = Atomic.make 0 in
  let stream_create_calls = Atomic.make 0 in
  let active = Atomic.make true in
  let msg_lock = Stdlib.Mutex.create () in
  let messages = ref [] in
  let barrier_lock = Stdlib.Mutex.create () in
  let barrier_domains = ref [] in
  let barrier_overlap = Atomic.make false in
  let on_barrier () =
    let self = (Stdlib.Domain.self () :> int) in
    let first_for_me, distinct_count =
      Stdlib.Mutex.protect barrier_lock (fun () ->
          if List.mem !barrier_domains self ~equal:Int.equal then
            (false, List.length !barrier_domains)
          else (
            barrier_domains := self :: !barrier_domains;
            (true, List.length !barrier_domains)))
    in
    if first_for_me then (
      if distinct_count >= 2 then Atomic.set barrier_overlap true
      else
        let deadline = Unix.gettimeofday () +. 0.25 in
        while
          Stdlib.Mutex.protect barrier_lock (fun () -> List.length !barrier_domains < 2)
          && Float.(Unix.gettimeofday () < deadline)
        do
          Unix.sleepf 0.005
        done;
        if Stdlib.Mutex.protect barrier_lock (fun () -> List.length !barrier_domains >= 2) then
          Atomic.set barrier_overlap true)
  in
  H.hip_call_hook :=
    Some
      (fun ~message ~status ->
        Option.iter previous ~f:(fun hook -> hook ~message ~status);
        if Atomic.get active then (
          Stdlib.Mutex.protect msg_lock (fun () -> messages := message :: !messages);
          if String.is_substring message ~substring:"set_limit" then Atomic.incr set_limit_calls;
          if String.is_prefix message ~prefix:"hip_stream_create" then
            Atomic.incr stream_create_calls;
          if
            barrier
            && (String.equal message "hip_ctx_set_current" || String.equal message "hip_set_device")
          then on_barrier ()));
  Exn.protect
    ~f:(fun () ->
      let result = f () in
      Atomic.set active false;
      let counts =
        {
          set_limit_calls = Atomic.get set_limit_calls;
          stream_create_calls = Atomic.get stream_create_calls;
          barrier_overlap = Atomic.get barrier_overlap;
          messages = Stdlib.Mutex.protect msg_lock (fun () -> List.rev !messages);
        }
      in
      (result, counts))
    ~finally:(fun () ->
      Atomic.set active false;
      H.hip_call_hook := previous)

let live_streams () = H.Stream.get_total_live_streams ()

let printf_fifo_size ~ordinal =
  let dev = H.Device.get ~ordinal in
  H.Context.set_current (H.Context.get_primary dev);
  H.Context.get_limit H.Context.PRINTF_FIFO_SIZE

let num_devices () = Hip_backend.Impl.num_devices ()
let get_device_id_unwrapped ~ordinal = (Hip_backend.Impl.get_device ~ordinal).device_id
