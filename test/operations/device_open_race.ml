(* gh-ocannl-2693: concurrent two-domain opens of one CUDA or HIP device ordinal must serialize
   device initialization so the printf FIFO limit is configured at most once and only one compute
   stream is created for the ordinal.

   Three fresh child processes exercise the paths under routine logging
   ([debug_log_from_routines=true], [log_level=2]): 1. [prewarmed-open-race]
   ([device_init_deadline=0]): pre-warms driver discovery so both domains race directly into
   [get_device ~ordinal:0], with a driver-hook rendezvous right before the printf FIFO check;
   asserts only one domain reaches cold device init, one stream creation, one live stream, and clean
   execution of a routine-logged kernel on both returned contexts (plus one [set_limit] call and the
   configured FIFO size in a CUDA-only leg). 2. [cold-open-race] ([device_init_deadline=0]): starts
   completely cold (no prior [num_devices]) with a rendezvous at both driver init
   ([cu_init]/[hip_init]) and pre-FIFO device init so both locks are exercised independently;
   asserts one driver init, only one domain reaching each cold-init hook, and one stream. 3.
   [deadline-open-race] ([device_init_deadline=10]): races a guarded [Context.cuda]/[Context.hip]
   call against an unwrapped [Impl.get_device] call under the active watchdog deadline to verify
   lock-order freedom from deadlock and single initialization.

   gh-ocannl-2747: every child sets the printf FIFO size. In a HIP-only leg each child makes one
   [set_limit] call, and the driver's status for it decides the rest: [HIP_SUCCESS] requires the
   configured FIFO size and no warning; [HIP_ERROR_UNSUPPORTED_LIMIT], AMD ROCm's answer, requires
   exactly one stderr warning and a device that still opens; any other status fails.

   gh-ocannl-2746: Metal races opens in fresh children with cold and prewarmed discovery. Device
   identity checks that both callers get the same command queue. gh-ocannl-2764: a rendezvous at
   queue creation ([Device_open_probe_metal]) holds the first opener there until its peer is seen
   waiting for the ordinal's lock or creating a queue of its own, so the verdict no longer depends
   on how the scheduler interleaves the two domains; the claims require one queue creation and a
   peer seen waiting. *)

open Base
open Verdict.Claims
module Backends = Context.Backends

let fifo_bytes = 2_097_152
let child_timeout_s = 60.0
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

module type Probe = sig
  val available : bool

  val with_open_hook :
    init_barrier:bool ->
    open_barrier:bool ->
    (unit -> 'a) ->
    'a * Device_open_probe_common.hook_counts

  val live_streams : unit -> int
  val printf_fifo_size : ordinal:int -> int
  val num_devices : unit -> int
  val get_device_id_unwrapped : ordinal:int -> int
end

let probe_for_backend () : ((module Probe) * (unit -> Context.t)) option =
  match backend_name with
  | "cuda" -> Some ((module Device_open_probe_cuda : Probe), fun () -> Context.cuda ~ordinal:0 ())
  | "hip" -> Some ((module Device_open_probe_hip : Probe), fun () -> Context.hip ~ordinal:0 ())
  | _ -> None

(* Two-party start gate so both domains enter [get_device] together rather than sequentially. *)
let run_two_domains f_a f_b =
  let lock = Stdlib.Mutex.create () in
  let cond = Stdlib.Condition.create () in
  let ready = ref 0 in
  let wait_both () =
    Stdlib.Mutex.protect lock (fun () ->
        Int.incr ready;
        if !ready >= 2 then Stdlib.Condition.broadcast cond
        else
          while !ready < 2 do
            Stdlib.Condition.wait cond lock
          done)
  in
  let dom_b =
    Stdlib.Domain.spawn (fun () ->
        wait_both ();
        try Ok (f_b ()) with exn -> Error (Exn.to_string exn))
  in
  wait_both ();
  let res_a = try Ok (f_a ()) with exn -> Error (Exn.to_string exn) in
  let res_b = Stdlib.Domain.join dom_b in
  (res_a, res_b)

let report_open_error tag = function
  | Ok _ -> ()
  | Error msg -> Stdio.eprintf "%s error=%s (not part of the golden)\n%!" tag msg

let run_logged_kernel ~ctx ~first_id ~name =
  let n = 4 in
  let mk = Ll_test.node_factory ~first_id ~dims:[| n |] () in
  let a = mk (name ^ "_src") and x = mk name in
  let i = Ll_test.sym () in
  let at = Ll_test.iter i in
  let llc =
    Ll_test.loop_n i n (Ll_test.set_at x at (Ll_test.add (Ll_test.get a [| at |]) (Ll_test.c 1.)))
  in
  let o =
    Ll_test.optimize
      ~requests:(Ll_test.stored a @ Ll_test.stored x)
      ~materialized:[ a; x ] ~name llc
  in
  let av = Array.init n ~f:Float.of_int in
  let expected = Array.init n ~f:(fun idx -> Float.of_int (idx + 1)) in
  let got =
    Utils.capture_stdout_logs (fun () ->
        let ctx, _routine =
          Ll_test.run_routine ~ctx ~name o ~seed:[ (a, av); (x, Ll_test.blank n) ]
        in
        Context.get_values ctx x)
  in
  Array.equal Float.equal got expected

let flag b = if b then "yes" else "no"

let summarize_messages msgs =
  let rec loop acc = function
    | [] -> List.rev acc
    | m :: rest ->
        let same, tail = List.split_while rest ~f:(String.equal m) in
        let item = match List.length same with 0 -> m | n -> Printf.sprintf "%s*%d" m (n + 1) in
        loop (item :: acc) tail
  in
  String.concat ~sep:"," (loop [] msgs)

let report_counts ~live_streams (counts : Device_open_probe_common.hook_counts) =
  Stdio.eprintf "hook_messages=%s (not part of the golden)\n%!" (summarize_messages counts.messages);
  Stdio.printf "RESULT init_calls=%d\n%!" counts.init_calls;
  Stdio.printf "RESULT both_domains_reached_driver_init=%s\n%!"
    (flag counts.both_domains_reached_driver_init);
  Stdio.printf "RESULT set_limit_calls=%d\n%!" counts.set_limit_calls;
  List.iter counts.set_limit_statuses ~f:(Stdio.printf "RESULT set_limit_status=%s\n%!");
  Stdio.printf "RESULT stream_create_calls=%d\n%!" counts.stream_create_calls;
  Stdio.printf "RESULT both_domains_reached_init=%s\n%!" (flag counts.both_domains_reached_init);
  Stdio.printf "RESULT live_streams=%d\n%!" live_streams

let report_fifo_size printf_fifo_size =
  match printf_fifo_size ~ordinal:0 with
  | fifo ->
      Stdio.eprintf "observed_fifo_size=%d (not part of the golden)\n%!" fifo;
      Stdio.printf "RESULT fifo_at_least_configured=%s\n%!" (flag (fifo >= fifo_bytes))
  | exception exn ->
      (* A runtime refusing to set the limit may refuse to read it as well; the HIP claim then rests
         on the refusal warning instead. *)
      Stdio.eprintf "printf FIFO size unreadable: %s (not part of the golden)\n%!"
        (String.substr_replace_all (Exn.to_string exn) ~pattern:"\n" ~with_:" ")

let child_open_race ~prewarm ~run_kernels () =
  match probe_for_backend () with
  | None -> failwith ("unexpected backend for child: " ^ backend_name)
  | Some ((module P), open_ctx) ->
      if not P.available then failwith ("probe library missing for backend: " ^ backend_name);
      if prewarm then ignore (P.num_devices () : int);
      let (res_a, res_b), counts =
        P.with_open_hook ~init_barrier:(not prewarm) ~open_barrier:true (fun () ->
            run_two_domains open_ctx open_ctx)
      in
      report_open_error "domain_a" res_a;
      report_open_error "domain_b" res_b;
      let both_ok = Result.is_ok res_a && Result.is_ok res_b in
      Stdio.printf "RESULT both_ok=%s\n%!" (flag both_ok);
      report_counts ~live_streams:(P.live_streams ()) counts;
      if both_ok then (
        report_fifo_size P.printf_fifo_size;
        if run_kernels then
          let ctx_a = Result.ok_or_failwith res_a and ctx_b = Result.ok_or_failwith res_b in
          let ok_a = run_logged_kernel ~ctx:ctx_a ~first_id:10 ~name:"dor_ctx_a" in
          let ok_b = run_logged_kernel ~ctx:ctx_b ~first_id:20 ~name:"dor_ctx_b" in
          Stdio.printf "RESULT kernels_ok=%s\n%!" (flag (ok_a && ok_b)))

let child_deadline_open_race () =
  match probe_for_backend () with
  | None -> failwith ("unexpected backend for child: " ^ backend_name)
  | Some ((module P), open_ctx) ->
      if not P.available then failwith ("probe library missing for backend: " ^ backend_name);
      let (res_a, res_b), counts =
        P.with_open_hook ~init_barrier:true ~open_barrier:true (fun () ->
            run_two_domains open_ctx (fun () -> P.get_device_id_unwrapped ~ordinal:0))
      in
      let both_ok = Result.is_ok res_a && Result.is_ok res_b in
      (match res_a with
      | Ok _ -> ()
      | Error msg -> Stdio.eprintf "guarded error=%s (not part of the golden)\n%!" msg);
      (match res_b with
      | Ok _ -> ()
      | Error msg -> Stdio.eprintf "unwrapped error=%s (not part of the golden)\n%!" msg);
      Stdio.printf "RESULT both_ok=%s\n%!" (flag both_ok);
      report_counts ~live_streams:(P.live_streams ()) counts;
      if both_ok then report_fifo_size P.printf_fifo_size;
      let same_device =
        match res_b with
        | Ok id_b -> Int.equal id_b (P.get_device_id_unwrapped ~ordinal:0)
        | Error _ -> false
      in
      Stdio.printf "RESULT same_device=%s\n%!" (flag same_device)

let child_metal_open_race ~prewarm () =
  if not Device_open_probe_metal.available then failwith "probe library missing for backend: metal";
  let (Backends.Packed_impl impl) = Backends.impl_of_backend Backends.Metal in
  let (module B) = impl.bi_module in
  if prewarm then ignore (B.num_devices () : int);
  let (res_a, res_b), counts =
    Device_open_probe_metal.with_open_rendezvous (fun racing ->
        let open_device () = racing (fun () -> B.get_device ~ordinal:0) in
        run_two_domains open_device open_device)
  in
  report_open_error "domain_a" res_a;
  report_open_error "domain_b" res_b;
  let same_device = match (res_a, res_b) with Ok a, Ok b -> phys_equal a b | _ -> false in
  Stdio.printf "RESULT same_device=%s\n%!" (flag same_device);
  Stdio.printf "RESULT queue_creation_calls=%d\n%!" counts.queue_creations;
  Stdio.printf "RESULT peer_at_queue_creation=%s\n%!"
    (Device_open_probe_metal.peer_name counts.peer)

(* Bounded child runner on POSIX so a deadlock or wedged driver under [device_init_deadline=0] fails
   the claim rather than hanging Dune indefinitely. Falls back to [Fresh_process.run] on Windows
   where [Unix.WNOHANG] is not implemented. *)
let run_process_capped ~cap_s args =
  if Stdlib.Sys.win32 then
    let status, out, err = Fresh_process.run args in
    (status, out, err, false)
  else
    let exe = Fresh_process.executable () in
    let paths = ref [] and fds = ref [] in
    Exn.protect
      ~finally:(fun () ->
        List.iter !fds ~f:(fun fd -> try Unix.close fd with _ -> ());
        List.iter !paths ~f:(fun p -> try Unix.unlink p with _ -> ()))
      ~f:(fun () ->
        let capture suffix =
          let path = Stdlib.Filename.temp_file "ocannl-dor-" suffix in
          paths := path :: !paths;
          let fd = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
          fds := fd :: !fds;
          Unix.set_close_on_exec fd;
          (path, fd)
        in
        let out_path, fd_out = capture ".out" in
        let err_path, fd_err = capture ".err" in
        let argv = Array.of_list (exe :: args) in
        let pid = Unix.create_process exe argv Unix.stdin fd_out fd_err in
        List.iter !fds ~f:Unix.close;
        fds := [];
        let started = Mtime_clock.counter () in
        let elapsed_s () = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
        let rec wait_blocking () =
          match Unix.waitpid [] pid with
          | _, status -> status
          | exception Unix.Unix_error (Unix.EINTR, _, _) -> wait_blocking ()
        in
        let rec reap () =
          match Unix.waitpid [ Unix.WNOHANG ] pid with
          | 0, _ when Float.(elapsed_s () >= cap_s) ->
              (try Unix.kill pid Stdlib.Sys.sigkill with Unix.Unix_error (Unix.ESRCH, _, _) -> ());
              (wait_blocking (), true)
          | 0, _ ->
              Unix.sleepf 0.05;
              reap ()
          | _, status -> (status, false)
          | exception Unix.Unix_error (Unix.EINTR, _, _) -> reap ()
        in
        let status, timed_out = reap () in
        (status, Stdio.In_channel.read_all out_path, Stdio.In_channel.read_all err_path, timed_out))

(* The HIP backend's one-time notice that the runtime refused [hip_printf_fifo_size]. *)
let fifo_refusal_marker = "hip: ignoring hip_printf_fifo_size="

let run_child ~deadline ~mode =
  let fifo_args =
    match backend_name with
    | "cuda" -> [ "--ocannl_cuda_printf_fifo_size=" ^ Int.to_string fifo_bytes ]
    | "hip" -> [ "--ocannl_hip_printf_fifo_size=" ^ Int.to_string fifo_bytes ]
    | "metal" -> []
    | other -> failwith ("unexpected backend: " ^ other)
  in
  let args =
    [
      "--ocannl_backend=" ^ backend_name;
      (* Metal shader logging requires macOS 15. The race only needs an ordinary queue. *)
      (if String.equal backend_name "metal" then "--ocannl_debug_log_from_routines=false"
       else "--ocannl_debug_log_from_routines=true");
      "--ocannl_log_level=2";
      "--ocannl_debug_log_to_stream_files=false";
      "--ocannl_device_init_deadline=" ^ deadline;
    ]
    @ fifo_args @ [ "child"; mode ]
  in
  let status, stdout, stderr, timed_out = run_process_capped ~cap_s:child_timeout_s args in
  let prefix_lines tag text =
    String.split_lines text
    |> List.iter ~f:(fun line ->
        if not (String.is_empty line) then
          Stdio.eprintf "child[%s %s]: %s (not part of the golden)\n%!" mode tag line)
  in
  Stdio.eprintf "child[%s] status=%s%s (not part of the golden)\n%!" mode
    (Fresh_process.describe_status status)
    (if timed_out then " (TIMED OUT, SIGKILLed)" else "");
  prefix_lines "out" stdout;
  prefix_lines "err" stderr;
  let exited_0 = (not timed_out) && match status with Unix.WEXITED 0 -> true | _ -> false in
  let lines = String.split_lines stdout in
  let has line = List.mem lines ("RESULT " ^ line) ~equal:String.equal in
  let fifo_refusals =
    List.count (String.split_lines stderr) ~f:(String.is_prefix ~prefix:fifo_refusal_marker)
  in
  (exited_0, has, fifo_refusals)

let () =
  let positional =
    Array.to_list Stdlib.Sys.argv |> List.tl_exn
    |> List.filter ~f:(fun a -> not (String.is_prefix a ~prefix:"--"))
  in
  match positional with
  | [ "child"; "prewarmed-open-race" ] -> child_open_race ~prewarm:true ~run_kernels:true ()
  | [ "child"; "cold-open-race" ] -> child_open_race ~prewarm:false ~run_kernels:false ()
  | [ "child"; "deadline-open-race" ] -> child_deadline_open_race ()
  | [ "child"; "metal-prewarmed-open-race" ] -> child_metal_open_race ~prewarm:true ()
  | [ "child"; "metal-cold-open-race" ] -> child_metal_open_race ~prewarm:false ()
  | _ ->
      Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
      let leg =
        Verdict.leg
          ~when_:(String.equal backend_name "cuda" || String.equal backend_name "hip")
          ~on:backend_name ()
      in
      let cuda_leg =
        Verdict.sub_leg leg ~when_:(lazy (String.equal backend_name "cuda")) ~on:backend_name
      in
      let hip_leg =
        Verdict.sub_leg leg ~when_:(lazy (String.equal backend_name "hip")) ~on:backend_name
      in
      let prewarmed = lazy (run_child ~deadline:"0" ~mode:"prewarmed-open-race") in
      let cold = lazy (run_child ~deadline:"0" ~mode:"cold-open-race") in
      let with_deadline = lazy (run_child ~deadline:"10" ~mode:"deadline-open-race") in
      in_leg ~leg
        "concurrent prewarmed two-domain open of ordinal 0 initializes once and creates one stream"
        (fun label ->
          let exited_0, has, _ = Lazy.force prewarmed in
          p label
            (exited_0 && has "both_ok=yes" && has "init_calls=0"
            && has "both_domains_reached_driver_init=no"
            && has "both_domains_reached_init=no"
            && has "stream_create_calls=1" && has "live_streams=1"));
      in_leg ~leg
        "both contexts from the concurrent open run a routine-logged kernel cleanly with exact \
         values" (fun label ->
          let exited_0, has, _ = Lazy.force prewarmed in
          p label (exited_0 && has "kernels_ok=yes"));
      in_leg ~leg
        "concurrent cold two-domain open of ordinal 0 initializes driver and device once with no \
         race" (fun label ->
          let exited_0, has, _ = Lazy.force cold in
          p label
            (exited_0 && has "both_ok=yes" && has "init_calls=1"
            && has "both_domains_reached_driver_init=no"
            && has "both_domains_reached_init=no"
            && has "stream_create_calls=1" && has "live_streams=1"));
      in_leg ~leg
        "concurrent guarded and unwrapped open of ordinal 0 under device_init_deadline completes \
         without deadlock and creates one stream" (fun label ->
          let exited_0, has, _ = Lazy.force with_deadline in
          p label
            (exited_0 && has "both_ok=yes" && has "init_calls=1"
            && has "both_domains_reached_driver_init=no"
            && has "both_domains_reached_init=no"
            && has "stream_create_calls=1" && has "live_streams=1" && has "same_device=yes"));
      in_leg ~leg:cuda_leg
        "concurrent CUDA opens configure printf FIFO once to at least the requested size"
        (fun label ->
          let ex_p, has_p, _ = Lazy.force prewarmed in
          let ex_c, has_c, _ = Lazy.force cold in
          let ex_d, has_d, _ = Lazy.force with_deadline in
          p label
            (ex_p && ex_c && ex_d && has_p "set_limit_calls=1"
            && has_p "fifo_at_least_configured=yes"
            && has_c "set_limit_calls=1"
            && has_c "fifo_at_least_configured=yes"
            && has_d "set_limit_calls=1"));
      in_leg ~leg:hip_leg
        "concurrent HIP opens with hip_printf_fifo_size set try the limit once and either \
         configure the FIFO or warn exactly once that the runtime refuses it" (fun label ->
          (* The driver's own answer selects the expectation, so a warning printed after a
             successful [set_limit] fails the claim, and so does any other status. *)
          let configured_or_warned (exited_0, has, refusals) =
            exited_0 && has "set_limit_calls=1"
            && (has "set_limit_status=HIP_SUCCESS"
                && refusals = 0
                && has "fifo_at_least_configured=yes"
               || (has "set_limit_status=HIP_ERROR_UNSUPPORTED_LIMIT" && refusals = 1))
          in
          p label
            (configured_or_warned (Lazy.force prewarmed)
            && configured_or_warned (Lazy.force cold)
            && configured_or_warned (Lazy.force with_deadline)));
      let metal_leg = Verdict.leg ~when_:(String.equal backend_name "metal") ~on:backend_name () in
      let one_queue_creation has =
        has "queue_creation_calls=1" && has "peer_at_queue_creation=waiting"
      in
      in_leg ~leg:metal_leg "concurrent cold Metal opens share one device and command queue"
        (fun label ->
          let exited_0, has, _ = run_child ~deadline:"0" ~mode:"metal-cold-open-race" in
          p label (exited_0 && has "same_device=yes" && one_queue_creation has));
      in_leg ~leg:metal_leg
        "concurrent Metal opens after discovery share one device and command queue" (fun label ->
          let exited_0, has, _ = run_child ~deadline:"0" ~mode:"metal-prewarmed-open-race" in
          p label (exited_0 && has "same_device=yes" && one_queue_creation has))
