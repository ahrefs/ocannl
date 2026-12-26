(* gh-ocannl-1446: HIP's one-time driver initialization ([hipInit]) runs under the device-init
   deadline wherever it is forced from -- including [Hip_backend.Impl.hip_to_code] called directly,
   which forces it ahead of its own guarded device discovery and which no
   [Backends.With_device_init_deadline] wraps (test_hip_compile_failure_options is such a caller).

   gh-ocannl-2561: concurrent cold HIP metadata discovery across a guarded caller
   ([Context.timing_identity]) and an unwrapped caller ([Context.align_timing_queue]) must acquire
   the watchdog deadline before [Hip_backend.Impl]'s attributes cache mutex and share a single
   [hip_get_device_properties] driver read. The old lock order (acquiring the cache mutex before
   arming the watchdog) deadlocks the two domains until SIGALRM kills the process.

   Both cases re-run this executable as a fresh child process with [device_init_deadline] pinned on
   the child's commandline, and observe how the child ended. *)

open Base

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let child_driver_init () =
  Utils.driver_init_test_stall :=
    Some
      (fun () ->
        Stdio.printf "stall-began\n%!";
        Unix.sleepf 5.0);
  (match
     Hip_backend.Impl.hip_to_code ~name:"driver_init_deadline_probe"
       {|extern "C" __global__ void driver_init_deadline_probe() {}|}
   with
  | (_ : Hiprtc.compile_to_code_result) -> Stdio.printf "compiled\n%!"
  | exception exn -> Stdio.printf "raised %s\n%!" (Exn.to_string exn));
  Stdio.printf "survived\n%!"

let child_concurrent_metadata () =
  let prop_reads = Atomic.make 0 in
  Hip.hip_call_hook :=
    Some
      (fun ~message ~status:_ ->
        if String.equal message "hip_get_device_properties" then Atomic.incr prop_reads);
  let ctx = Context.hip () in
  let reads_after_open = Atomic.get prop_reads in
  let stall_calls = Atomic.make 0 in
  let sync_lock = Stdlib.Mutex.create () in
  let sync_cond = Stdlib.Condition.create () in
  let align_ready = ref false in
  let deadline_held = ref false in
  let align_starting = ref false in
  let rendezvous_ok = ref false in
  (* Hold the watchdog deadline in Domain A ([Context.timing_identity]) while Domain B
     ([Context.align_timing_queue], which is not wrapped in [With_device_init_deadline]) enters
     [device_attributes] on a cold cache. Under the old mutex-before-deadline lock order, Domain B
     takes the cache mutex and blocks waiting for Domain A's deadline, then Domain A blocks on the
     cache mutex until SIGALRM terminates the process. *)
  let align_domain =
    Stdlib.Domain.spawn (fun () ->
        Stdlib.Mutex.protect sync_lock (fun () ->
            align_ready := true;
            Stdlib.Condition.broadcast sync_cond;
            while not !deadline_held do
              Stdlib.Condition.wait sync_cond sync_lock
            done;
            align_starting := true;
            Stdlib.Condition.broadcast sync_cond);
        Context.align_timing_queue ctx ~await:(fun () -> Context.sync ctx))
  in
  (* Wait for Domain B to be running and parked before entering the watchdog region, so domain
     startup latency does not consume the stall window. *)
  Stdlib.Mutex.protect sync_lock (fun () ->
      while not !align_ready do
        Stdlib.Condition.wait sync_cond sync_lock
      done);
  Utils.device_init_test_stall :=
    Some
      (fun () ->
        if Atomic.fetch_and_add stall_calls 1 = 0 then (
          Stdlib.Mutex.protect sync_lock (fun () ->
              deadline_held := true;
              Stdlib.Condition.broadcast sync_cond;
              while not !align_starting do
                Stdlib.Condition.wait sync_cond sync_lock
              done);
          rendezvous_ok := true;
          Unix.sleepf 0.5));
  let identity =
    Exn.protect
      ~f:(fun () -> Context.timing_identity ctx)
      ~finally:(fun () ->
        Stdlib.Mutex.protect sync_lock (fun () ->
            deadline_held := true;
            Stdlib.Condition.broadcast sync_cond))
  in
  let phase = Stdlib.Domain.join align_domain in
  Utils.device_init_test_stall := None;
  let reads_after_concurrent = Atomic.get prop_reads in
  ignore (Context.thread_scratch_limit ctx : int option);
  let reads_after_scratch = Atomic.get prop_reads in
  Hip.hip_call_hook := None;
  let identity_present = Option.is_some identity in
  let expects_phase_probe =
    Option.exists identity ~f:(fun (id : Ir.Backend_intf.timing_identity) ->
        Stdio.eprintf "device_signature: %s\n%!" id.device_signature;
        String.is_substring id.device_signature ~substring:"timing_queue_phase")
  in
  let ready =
    Option.exists identity ~f:(fun id ->
        match id.toolchain_signature with
        | Some (Sexp.List fields) ->
            List.mem fields
              (Sexp.List [ Atom "timing_phase_probe"; Atom "ready" ])
              ~equal:Sexp.equal
        | _ -> false)
  in
  (* Shared hardware queues can yield a split the decoder legitimately declines. Require every
     workgroup to have written its ID even then. *)
  let read =
    match phase with
    | Some (Ok { ids; padding }) -> (
        let parity = Ir.Hip_timing_phase.parity_string ids in
        Stdio.eprintf "phase parity=%s padding=%s\n%!" parity
          (Option.value_map padding ~default:"declined" ~f:Int.to_string);
        ready
        && (not (Array.is_empty ids))
        && (not (Array.mem ids Ir.Hip_timing_phase.unread_sentinel ~equal:Poly.equal))
        &&
        match padding with
        | None -> true
        | Some _ -> (
            match Context.align_timing_queue ctx ~await:(fun () -> Context.sync ctx) with
            | Some (Ok { padding = Some n; _ }) ->
                Stdio.eprintf "phase after alignment=%d\n%!" n;
                n = 0
            | _ -> false))
    | _ -> false
  in
  Stdio.printf "phase_probe_state=%s\n%!"
    (match phase with
    | None when not ready -> "not-needed"
    | Some (Error _) -> "unavailable"
    | Some (Ok _) -> "read"
    | None -> "inconsistent");
  Stdio.printf "reads_after_open=%d\n%!" reads_after_open;
  Stdio.printf "reads_after_concurrent=%d\n%!" reads_after_concurrent;
  Stdio.printf "reads_after_scratch=%d\n%!" reads_after_scratch;
  Stdio.printf "rendezvous=%s\n%!" (if !rendezvous_ok then "ok" else "missed");
  Stdio.printf "stall_calls=%d\n%!" (Atomic.get stall_calls);
  Stdio.printf "identity=%s\n%!" (if identity_present then "present" else "absent");
  Stdio.printf "phase_probe_expected=%s\n%!" (if expects_phase_probe then "yes" else "no");
  Stdio.printf "phase_probe_read=%s\n%!" (if read then "yes" else "no");
  Stdio.printf "completed\n%!"

let child_inline_test_init_interrupt () =
  let module FI = Ir.Resource_fault_injection in
  let absorbed_ordinary =
    let hits = ref 0 in
    FI.with_callback
      (function
        | FI.Hip_driver_before_init ->
            Int.incr hits;
            failwith "gh2850 simulated HIP driver init failure"
        | _ -> ())
      ~f:(fun () -> Hip_backend.Impl.init_for_inline_tests ());
    !hits = 1
  in
  let break_escaped =
    let hits = ref 0 in
    match
      FI.with_callback
        (function
          | FI.Hip_driver_before_init ->
              Int.incr hits;
              raise Stdlib.Sys.Break
          | _ -> ())
        ~f:(fun () -> Hip_backend.Impl.init_for_inline_tests ())
    with
    | () -> false
    | exception Stdlib.Sys.Break -> !hits = 1
  in
  let uninjected_ok =
    let hits = ref 0 in
    FI.with_callback
      (function FI.Hip_driver_before_init -> Int.incr hits | _ -> ())
      ~f:(fun () -> Hip_backend.Impl.init_for_inline_tests ());
    !hits = 1 && Hip.Device.get_count () >= 1
  in
  let yn b = if b then "yes" else "no" in
  Stdio.printf "absorbed_ordinary=%s\n%!" (yn absorbed_ordinary);
  Stdio.printf "break_escaped=%s\n%!" (yn break_escaped);
  Stdio.printf "uninjected_ok=%s\n%!" (yn uninjected_ok)

let child_mapped_memory_release_interrupt () =
  let module FI = Ir.Resource_fault_injection in
  Hip_backend.Impl.init_for_inline_tests ();
  let uninjected_ok =
    let release = Hip_backend.Impl.allocate_mapped_phase_memory_for_test 4 in
    release ();
    true
  in
  let ordinary_failure_released =
    let saw_release = ref false in
    match
      FI.with_callback
        (function
          | FI.Hip_mapped_memory_before_device_ptr ->
              failwith "gh2850 simulated hipHostGetDevicePointer failure"
          | FI.Hip_mapped_memory_after_release -> saw_release := true
          | _ -> ())
        ~f:(fun () ->
          ignore (Hip_backend.Impl.allocate_mapped_phase_memory_for_test 4 : unit -> unit))
    with
    | () -> false
    | exception Failure msg -> !saw_release && String.is_substring msg ~substring:"gh2850 simulated"
  in
  let break_escaped =
    let saw_release = ref false in
    match
      FI.with_callback
        (function
          | FI.Hip_mapped_memory_before_device_ptr ->
              failwith "gh2850 simulated hipHostGetDevicePointer failure"
          | FI.Hip_mapped_memory_after_release ->
              saw_release := true;
              raise Stdlib.Sys.Break
          | _ -> ())
        ~f:(fun () ->
          ignore (Hip_backend.Impl.allocate_mapped_phase_memory_for_test 4 : unit -> unit))
    with
    | () -> false
    | exception Stdlib.Sys.Break -> !saw_release
    | exception _ -> false
  in
  let yn b = if b then "yes" else "no" in
  Stdio.printf "uninjected_ok=%s\n%!" (yn uninjected_ok);
  Stdio.printf "ordinary_failure_released=%s\n%!" (yn ordinary_failure_released);
  Stdio.printf "break_escaped=%s\n%!" (yn break_escaped)

let read_lines path =
  Exn.protect
    ~f:(fun () -> Stdio.In_channel.read_lines path)
    ~finally:(fun () -> Stdlib.Sys.remove path)

let run_child ?(extra_flags = []) ?(extra_env = []) ~deadline ~mode () =
  let exe = Stdlib.Sys.executable_name in
  let out = Stdlib.Filename.temp_file "ocannl-hip-init-" ".out" in
  let err = Stdlib.Filename.temp_file "ocannl-hip-init-" ".err" in
  let open_w path = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let fd_out = open_w out and fd_err = open_w err in
  let argv =
    Array.of_list
      ((exe :: ("--ocannl_device_init_deadline=" ^ deadline) :: extra_flags) @ [ "child"; mode ])
  in
  let env = Array.append (Array.of_list extra_env) (Unix.environment ()) in
  let pid = Unix.create_process_env exe argv env Unix.stdin fd_out fd_err in
  Unix.close fd_out;
  Unix.close fd_err;
  let _, status = Unix.waitpid [] pid in
  let out = read_lines out and err = read_lines err in
  List.iter (out @ err) ~f:(Stdio.eprintf "child[%s]: %s (not part of the golden)\n%!" mode);
  (status, out, err)

let hip_to_code_dies_by_deadline () =
  let status, out, err = run_child ~deadline:"0.5" ~mode:"driver-init" () in
  let by_sigalrm = match status with Unix.WSIGNALED s -> s = Stdlib.Sys.sigalrm | _ -> false in
  let says line = List.mem out line ~equal:String.equal in
  let diagnostic =
    List.exists err
      ~f:(String.is_prefix ~prefix:(Utils.device_init_deadline_tag ^ " hip device initialization"))
  in
  by_sigalrm && says "stall-began" && (not (says "survived")) && diagnostic

let concurrent_metadata_single_read () =
  (* Retry a fresh child up to three times only on a demonstrated missed cold-cache overlap (healthy
     exit with [stall_calls=2], meaning Domain B hit the warm cache); any other count, a missing
     counter, a SIGALRM death, or an extra driver read fails immediately. Requiring [stall_calls=3]
     guarantees the cold-cache overlap actually ran. *)
  let rec attempt n =
    let status, out, err =
      (* One visible device: a timing identity reads every device's attributes once, so the
         single-read pin is per device, and a second GPU would count its own. *)
      run_child
        ~extra_flags:[ "--ocannl_hip_scratch_validation=true" ]
        ~extra_env:[ "HIP_VISIBLE_DEVICES=0" ] ~deadline:"4" ~mode:"concurrent-metadata" ()
    in
    let exited_0 = match status with Unix.WEXITED 0 -> true | _ -> false in
    let says line = List.mem out line ~equal:String.equal in
    let no_deadline_diagnostic =
      not (List.exists err ~f:(String.is_prefix ~prefix:Utils.device_init_deadline_tag))
    in
    let healthy_single_read =
      exited_0 && says "reads_after_open=0" && says "reads_after_concurrent=1"
      && says "reads_after_scratch=1" && says "rendezvous=ok" && says "identity=present"
      && says "completed" && no_deadline_diagnostic
    in
    if healthy_single_read && says "stall_calls=3" then
      if says "phase_probe_expected=no" then (says "phase_probe_state=not-needed", None)
      else (says "phase_probe_expected=yes", Some (says "phase_probe_read=yes"))
    else if healthy_single_read && says "stall_calls=2" && n < 3 then (
      Stdio.eprintf
        "concurrent-metadata attempt %d missed cold-cache overlap; retrying (not part of the golden)\n\
         %!"
        n;
      attempt (n + 1))
    else (false, None)
  in
  attempt 1

let inline_test_init_interrupt () =
  let status, out, _err = run_child ~deadline:"10" ~mode:"inline-test-init-interrupt" () in
  let exited_0 = match status with Unix.WEXITED 0 -> true | _ -> false in
  let says line = List.mem out line ~equal:String.equal in
  exited_0 && says "absorbed_ordinary=yes" && says "break_escaped=yes" && says "uninjected_ok=yes"

let mapped_memory_release_interrupt () =
  let status, out, _err = run_child ~deadline:"10" ~mode:"mapped-memory-release-interrupt" () in
  let exited_0 = match status with Unix.WEXITED 0 -> true | _ -> false in
  let says line = List.mem out line ~equal:String.equal in
  exited_0 && says "uninjected_ok=yes"
  && says "ordinary_failure_released=yes"
  && says "break_escaped=yes"

let () =
  let args =
    Array.to_list Stdlib.Sys.argv |> List.tl_exn
    |> List.filter ~f:(fun a -> not (String.is_prefix a ~prefix:"--"))
  in
  match args with
  | [ "child"; "driver-init" ] -> child_driver_init ()
  | [ "child"; "concurrent-metadata" ] -> child_concurrent_metadata ()
  | [ "child"; "inline-test-init-interrupt" ] -> child_inline_test_init_interrupt ()
  | [ "child"; "mapped-memory-release-interrupt" ] -> child_mapped_memory_release_interrupt ()
  | _ ->
      Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
      let leg = Verdict.leg ~when_:(String.equal backend_name "hip") ~on:backend_name () in
      Hip_driver_init_deadline_claims.run ~leg ~hip_to_code_dies_by_deadline
        ~concurrent_metadata_single_read ~inline_test_init_interrupt
        ~mapped_memory_release_interrupt
