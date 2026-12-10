open Base

type peer = Waiting | Creating | Finished | Not_seen
type counts = { queue_creations : int; peer : peer }

let available = true

let peer_name = function
  | Waiting -> "waiting"
  | Creating -> "creating"
  | Finished -> "finished"
  | Not_seen -> "not_seen"

let with_open_rendezvous f =
  let lock = Stdlib.Mutex.create () and seen = Stdlib.Condition.create () in
  let holder = ref None and queue_creations = ref 0 in
  (* Every outcome with its domain, newest first: a peer can find the lock held before the holder
     reaches queue creation, and that is already its answer. *)
  let events = ref [] in
  let self () = (Stdlib.Domain.self () :> int) in
  let note outcome =
    events := (self (), outcome) :: !events;
    Stdlib.Condition.broadcast seen
  in
  (* Under [lock]: the first outcome of a domain other than the holder. *)
  let peer () =
    match !holder with
    | None -> Not_seen
    | Some h ->
        List.rev !events
        |> List.find_map ~f:(fun (d, outcome) -> Option.some_if (not (Int.equal d h)) outcome)
        |> Option.value ~default:Not_seen
  in
  let previous = !Metal_backend.device_open_test_hook in
  Metal_backend.device_open_test_hook :=
    Some
      (fun event ->
        Option.iter previous ~f:(fun hook -> hook event);
        match event with
        | Metal_backend.Waiting_for_open -> Stdlib.Mutex.protect lock (fun () -> note Waiting)
        | Metal_backend.Creating_queue ->
            (* Unbounded: a hang is the parent's child cap to report, and any bound here would fail
               a serialized open whose peer the OS happened to deschedule past it. *)
            Stdlib.Mutex.protect lock (fun () ->
                Int.incr queue_creations;
                match !holder with
                | None ->
                    holder := Some (self ());
                    while
                      match peer () with Not_seen -> true | Waiting | Creating | Finished -> false
                    do
                      Stdlib.Condition.wait seen lock
                    done
                | Some _ -> note Creating));
  let racing open_ =
    Exn.protect ~f:open_ ~finally:(fun () -> Stdlib.Mutex.protect lock (fun () -> note Finished))
  in
  Exn.protect
    ~f:(fun () ->
      let result = f racing in
      ( result,
        Stdlib.Mutex.protect lock (fun () -> { queue_creations = !queue_creations; peer = peer () })
      ))
    ~finally:(fun () -> Metal_backend.device_open_test_hook := previous)
