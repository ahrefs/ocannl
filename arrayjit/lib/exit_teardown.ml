open Base

(** What {!bounded_exit_teardown} did with one resource. *)
type exit_teardown_outcome =
  | Torn_down
  | Disabled  (** [exit_stream_teardown_timeout] is [0] or negative. *)
  | Still_busy  (** Not idle within the bound: left to the driver, never waited on further. *)
  | Failed of exn  (** [is_idle] or [teardown] raised; the exception is swallowed. *)

(** The [exit_stream_teardown_timeout] in effect when the setting is absent or not a finite number.
*)
let default_exit_stream_teardown_timeout = 2.0

type exit_teardown_resource = { what : string; is_idle : unit -> bool; teardown : unit -> unit }
(** One resource for {!bounded_exit_teardown}: [what] names it in diagnostics. *)

let exit_teardown_observer : (what:string -> exit_teardown_outcome -> unit) option ref = ref None

(** Process-exit teardown of device resources (a GPU backend's streams), under ONE bound shared by
    all of them (gh-ocannl-1036). Meant to run from [Stdlib.at_exit]: polls every resource's
    [is_idle] in turn, calls a resource's [teardown] as soon as it is idle, and stops at
    [exit_stream_teardown_timeout] seconds after the call, leaving whatever is still busy to the
    driver -- so a process whose devices are hung is delayed at exit by at most the bound, however
    many there are, and is never held. [teardown] itself must therefore not wait for the device
    beyond what [is_idle] already established. Returns one outcome per resource, in order.

    Nothing escapes, diagnostics included (stderr may be closed or broken by exit time): an
    exception at exit would replace the program's own exit status or uncaught-exception report. A
    process that dies by a fatal signal never runs [at_exit] at all; one that ends on an uncaught
    exception does (the runtime runs [at_exit] before reporting it), which is why the bound, not an
    exit-status test, is what keeps a failing process from being held. *)
let bounded_exit_teardown_unobserved ~read_timeout (resources : exit_teardown_resource list) :
    exit_teardown_outcome list =
  let note fmt =
    Printf.ksprintf (fun line -> try Stdio.eprintf "OCANNL: %s\n%!" line with _ -> ()) fmt
  in
  let default = default_exit_stream_teardown_timeout in
  let setting = try Some (read_timeout ()) with _ -> None in
  (* A value that is not a finite number would break the bound ([inf] polls forever) or raise
     outside the handlers below; it falls back to the default instead. *)
  let timeout =
    match Option.bind setting ~f:Device_deadline.finite_seconds_of_string with
    | Some t -> t
    | None ->
        note "exit_stream_teardown_timeout=%s is not a finite number of seconds; using %g"
          (Option.value setting ~default:"<unreadable>")
          default;
        default
  in
  if Float.(timeout <= 0.) then List.map resources ~f:(fun _ -> Disabled)
  else
    let started = Mtime_clock.counter () in
    let elapsed () = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
    let resources = Array.of_list resources in
    let outcomes = Array.map resources ~f:(fun _ -> None) in
    let attempt i { what; is_idle; teardown } =
      match is_idle () with
      | false -> ()
      | true -> (
          match teardown () with
          | () -> outcomes.(i) <- Some Torn_down
          | exception e ->
              note "tearing down %s at process exit failed: %s" what (Exn.to_string e);
              outcomes.(i) <- Some (Failed e))
      | exception e ->
          note "polling %s at process exit failed: %s" what (Exn.to_string e);
          outcomes.(i) <- Some (Failed e)
    in
    let rec poll () =
      Array.iteri resources ~f:(fun i r -> if Option.is_none outcomes.(i) then attempt i r);
      if Array.exists outcomes ~f:Option.is_none then
        if Float.(elapsed () < timeout) then (
          (* A signal can interrupt the sleep (EINTR); the deadline, not the sleep, ends the
             wait. *)
          (try Unix.sleepf 0.001 with _ -> ());
          poll ())
        else
          Array.iteri resources ~f:(fun i { what; _ } ->
              if Option.is_none outcomes.(i) then (
                note
                  "%s still busy after %.3fs of process exit; left for the driver to reclaim \
                   (exit_stream_teardown_timeout=%g)"
                  what (elapsed ()) timeout;
                outcomes.(i) <- Some Still_busy))
    in
    poll ();
    Array.to_list outcomes |> List.map ~f:(Option.value ~default:Still_busy)

(* The observer runs after every outcome is settled, and like the rest of the teardown nothing it
   raises escapes. *)
let bounded_exit_teardown ~read_timeout resources =
  let outcomes = bounded_exit_teardown_unobserved ~read_timeout resources in
  Option.iter !exit_teardown_observer ~f:(fun observe ->
      List.iter2_exn resources outcomes ~f:(fun { what; _ } outcome ->
          try observe ~what outcome with _ -> ()));
  outcomes
