open Base

(* A setting giving a number of seconds, stripped, when it is finite: [inf] would make a bound wait
   forever. Its readers fall back to their default, saying so, on [None]. *)
let finite_seconds_of_string setting =
  Option.filter (Float.of_string_opt (String.strip setting)) ~f:Float.is_finite

external device_init_deadline_supported : unit -> bool = "ocannl_device_init_deadline_supported"
(** Whether this build can arm the device-init deadline at all (not on Windows, which has no
    SIGALRM): the predicate {!with_device_init_deadline}'s stubs are compiled under. *)

(** The fixed start of the diagnostic the deadline writes. [tools/test-run.sh]'s digest recognizes a
    wedged device by it, and [test/operations/device_init_deadline] checks that the two agree. *)
let device_init_deadline_tag = "OCANNL device_init_deadline:"

(** Test-only: when set, {!with_device_init_deadline} runs it inside the guarded region, before the
    guarded initialization -- so a test can simulate a stuck initialization (a sleep) and, by
    raising, skip the real one. *)
let device_init_test_stall : (unit -> unit) option ref = ref None

(** Test-only: when set, a GPU backend's one-time driver initialization (HIP's [hipInit]) runs it
    right before the driver call, inside that initialization's own guarded region -- so a test can
    simulate a driver whose initialization is stuck, wherever the initialization is forced from
    (gh-ocannl-1446). *)
let driver_init_test_stall : (unit -> unit) option ref = ref None

let default_device_init_deadline = 120.0

(** The C stubs for {!with_device_init_deadline} ([utils_stubs.c]). *)
module Device_init_deadline_internals = struct
  external arm : float -> string -> int = "ocannl_device_init_deadline_arm"
  (** A positive generation when armed, 0 when not armed, -1 when it could not be armed. *)

  external disarm : int -> unit = "ocannl_device_init_deadline_disarm"
  (** Takes back the deadline of the arm that returned this generation, and no other. *)
end

let parse_seconds setting =
  let default = default_device_init_deadline in
  match finite_seconds_of_string setting with
  | Some t -> t
  | None ->
      Stdio.eprintf
        "OCANNL: device_init_deadline=%s is not a finite number of seconds; using %g\n%!" setting
        default;
      default

(* gh-ocannl-2134: the shared body of a bounded device wait. Spins for the first
   [poll_spin_seconds], so a timing window's sub-millisecond waits keep their resolution (the
   CUDA/HIP drivers' own default synchronization spins too), then sleeps a millisecond between
   polls, at most 1% of any wait that long. [ready] is asked once more at the bound, so work that
   completed while the host was descheduled is never read as an expiry. *)

let poll_spin_seconds = 0.1

let poll_within ~seconds ready =
  ready ()
  ||
  let started = Mtime_clock.counter () in
  let elapsed () = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
  let rec loop () =
    ready ()
    ||
    let e = elapsed () in
    if Float.(e >= seconds) then ready ()
    else (
      if Float.(e >= poll_spin_seconds) then Unix.sleepf 0.001 else Stdlib.Domain.cpu_relax ();
      loop ())
  in
  loop ()

(** [with_device_init_deadline ~backend_name f] runs [f] -- a GPU backend's device discovery, device
    query or device opening -- under a deadline of [device_init_deadline] seconds (gh-ocannl-1281;
    [0] or negative disables; 120 when the setting is absent or not a finite number): if [f] has not
    returned by then, the process writes a diagnostic opening with {!device_init_deadline_tag},
    naming the backend and the key, and dies by SIGALRM (status 142), since a wedged driver never
    returns and nothing in-process can unwind out of it. The bound is a watchdog thread of the C
    stubs ([utils_stubs.c]), not a signal handler or the real-time timer, so the program's own
    timers, handlers and signal masks are left alone. The deadline is disarmed when [f] returns or
    raises, so it is never armed across user code, and it is not armed at all when SIGALRM does not
    have its default disposition (killing by it would have to override the program's own) or on
    Windows.

    Guarded regions are serialized process-wide, in the stubs: the watchdog holds one deadline at a
    time, and a region entered while another thread's is armed waits for it, bounded by its
    deadline. A region entered from inside the same thread's armed one runs under the outer
    deadline. A region's exit takes back its own deadline and no other: one a [fork] child inherited
    on its stack leaves alone a deadline the child armed meanwhile (gh-ocannl-1446).

    Boundary: the disposition of SIGALRM is read when a region arms. A handler a thread installs
    while the region runs is overridden only if the region outlives its bound, to die by the default
    action.

    A healthy device initializes in well under a second (the harness's device probe, a whole fresh
    process, answers in 0.2-0.6 s), so the default is generous for cold starts on loaded, WSL2 or
    freshly installed boxes. *)
let with_device_init_deadline ~seconds ~backend_name f =
  let module Stub = Device_init_deadline_internals in
  let generation =
    if Float.(seconds <= 0.) then 0
    else
      match
        Stub.arm seconds
          (Printf.sprintf
             "\n\
              %s %s device initialization or query did not finish within %gs; the device or driver \
              is likely wedged. Dying by SIGALRM. The bound is the config key device_init_deadline \
              (seconds; 0 disables; gh-ocannl-1281).\n"
             device_init_deadline_tag backend_name seconds)
      with
      | generation when generation >= 0 -> generation
      | _ ->
          (* Fail closed: a configured bound that cannot be armed is not "no bound". *)
          failwith
            (Printf.sprintf
               "OCANNL: cannot arm the %gs device_init_deadline before a %s driver call: its \
                watchdog thread could not be started (device_init_deadline=0 proceeds without the \
                bound; gh-ocannl-1281)"
               seconds backend_name)
  in
  Exn.protect
    ~f:(fun () ->
      Option.iter !device_init_test_stall ~f:(fun stall -> stall ());
      f ())
    ~finally:(fun () -> if generation > 0 then Stub.disarm generation)
