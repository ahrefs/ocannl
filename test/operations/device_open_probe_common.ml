open Base

type hook_counts = {
  init_calls : int;
  both_domains_reached_driver_init : bool;
  set_limit_calls : int;
  set_limit_statuses : string list;
      (** The driver's status for each [set_limit] call, in call order, as its sexp atom. *)
  stream_create_calls : int;
  both_domains_reached_init : bool;
  messages : string list;
}

let elapsed_s counter = Mtime.Span.to_float_ns (Mtime_clock.count counter) /. 1e9

(* Holds the first domain entering a driver-hook point for up to [wait_s] (monotonic clock) so a
   racing peer has time to enter before the first proceeds. Reports whether two distinct domains
   ever reached this hook point during the open window — intentionally stricter than wall-clock
   overlap, since on the cached fast path the second domain must not reach cold-init hooks at
   all. *)
let make_rendezvous ~wait_s =
  let lock = Stdlib.Mutex.create () in
  let domains = ref [] in
  let both_reached = Atomic.make false in
  let enter () =
    let self = (Stdlib.Domain.self () :> int) in
    let first_for_me, distinct_count =
      Stdlib.Mutex.protect lock (fun () ->
          if List.mem !domains self ~equal:Int.equal then (false, List.length !domains)
          else (
            domains := self :: !domains;
            (true, List.length !domains)))
    in
    if first_for_me then (
      if distinct_count >= 2 then Atomic.set both_reached true
      else
        let started = Mtime_clock.counter () in
        while
          Stdlib.Mutex.protect lock (fun () -> List.length !domains < 2)
          && Float.(elapsed_s started < wait_s)
        do
          Unix.sleepf 0.005
        done;
        if Stdlib.Mutex.protect lock (fun () -> List.length !domains >= 2) then
          Atomic.set both_reached true)
  in
  (enter, both_reached)
