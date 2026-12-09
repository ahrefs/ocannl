(* gh-ocannl-2693: concurrent two-domain opens of one CUDA or HIP device ordinal must serialize
   device initialization so the printf FIFO limit is configured at most once and only one compute
   stream is created for the ordinal.

   Three fresh child processes exercise the paths under routine logging
   ([debug_log_from_routines=true], [log_level=2]): 1. [prewarmed-open-race]
   ([device_init_deadline=0]): pre-warms driver discovery so both domains race directly into
   [get_device ~ordinal:0], with a driver-hook barrier right before the printf FIFO check; asserts
   no concurrent overlap inside device init, one [set_limit] call on CUDA (unset on HIP where ROCm
   returns [HIP_ERROR_UNSUPPORTED_LIMIT]), one stream creation, one live stream, the configured FIFO
   size in effect on CUDA, and clean execution of a routine-logged kernel on both returned contexts.
   2. [cold-open-race] ([device_init_deadline=0]): starts completely cold (no prior [num_devices])
   with a rendezvous at both driver init ([cu_init]/[hip_init]) and pre-FIFO device init so both
   locks are exercised independently; asserts one driver init, no overlap, and one stream. 3.
   [deadline-open-race] ([device_init_deadline=10]): races a guarded [Context.cuda]/[Context.hip]
   call against an unwrapped [Impl.get_device] call under the active watchdog deadline to verify
   lock-order freedom from deadlock and single initialization. *)

open Base
open Verdict.Claims

let fifo_bytes = 2_097_152
let child_timeout_s = 60.0
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

type counts_view = {
  init_calls : int;
  init_overlap : bool;
  set_limit_calls : int;
  stream_create_calls : int;
  barrier_overlap : bool;
  messages : string list;
}

module type Probe = sig
  val available : bool
  val with_open_hook : init_barrier:bool -> open_barrier:bool -> (unit -> 'a) -> 'a * counts_view
  val live_streams : unit -> int
  val printf_fifo_size : ordinal:int -> int
  val num_devices : unit -> int
  val get_device_id_unwrapped : ordinal:int -> int
end

let wrap_cuda () : (module Probe) =
  (module struct
    let available = Device_open_probe_cuda.available

    let with_open_hook ~init_barrier ~open_barrier f =
      let res, c = Device_open_probe_cuda.with_open_hook ~init_barrier ~open_barrier f in
      ( res,
        {
          init_calls = c.init_calls;
          init_overlap = c.init_overlap;
          set_limit_calls = c.set_limit_calls;
          stream_create_calls = c.stream_create_calls;
          barrier_overlap = c.barrier_overlap;
          messages = c.messages;
        } )

    let live_streams = Device_open_probe_cuda.live_streams
    let printf_fifo_size = Device_open_probe_cuda.printf_fifo_size
    let num_devices = Device_open_probe_cuda.num_devices
    let get_device_id_unwrapped = Device_open_probe_cuda.get_device_id_unwrapped
  end)

let wrap_hip () : (module Probe) =
  (module struct
    let available = Device_open_probe_hip.available

    let with_open_hook ~init_barrier ~open_barrier f =
      let res, c = Device_open_probe_hip.with_open_hook ~init_barrier ~open_barrier f in
      ( res,
        {
          init_calls = c.init_calls;
          init_overlap = c.init_overlap;
          set_limit_calls = c.set_limit_calls;
          stream_create_calls = c.stream_create_calls;
          barrier_overlap = c.barrier_overlap;
          messages = c.messages;
        } )

    let live_streams = Device_open_probe_hip.live_streams
    let printf_fifo_size = Device_open_probe_hip.printf_fifo_size
    let num_devices = Device_open_probe_hip.num_devices
    let get_device_id_unwrapped = Device_open_probe_hip.get_device_id_unwrapped
  end)

let probe_for_backend () : ((module Probe) * (unit -> Context.t)) option =
  match backend_name with
  | "cuda" -> Some (wrap_cuda (), fun () -> Context.cuda ~ordinal:0 ())
  | "hip" -> Some (wrap_hip (), fun () -> Context.hip ~ordinal:0 ())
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

let run_logged_kernel ~ctx ~first_id ~name =
  let n = 4 in
  let mk = Ll_test.node_factory ~first_id ~dims:[| n |] () in
  let a = mk (name ^ "_src") and x = mk name in
  List.iter [ a; x ] ~f:Ll_test.materialize;
  let i = Ll_test.sym () in
  let at = Ll_test.iter i in
  let llc =
    Ll_test.loop_n i n (Ll_test.set_at x at (Ll_test.add (Ll_test.get a [| at |]) (Ll_test.c 1.)))
  in
  let o = Ll_test.optimize ~materialized:[ a; x ] ~name llc in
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

let report_counts ~live_streams counts =
  Stdio.eprintf "hook_messages=%s (not part of the golden)\n%!" (summarize_messages counts.messages);
  Stdio.printf "RESULT init_calls=%d\n%!" counts.init_calls;
  Stdio.printf "RESULT init_overlap=%s\n%!" (flag counts.init_overlap);
  Stdio.printf "RESULT set_limit_calls=%d\n%!" counts.set_limit_calls;
  Stdio.printf "RESULT stream_create_calls=%d\n%!" counts.stream_create_calls;
  Stdio.printf "RESULT barrier_overlap=%s\n%!" (flag counts.barrier_overlap);
  Stdio.printf "RESULT live_streams=%d\n%!" live_streams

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
      let report_err tag = function
        | Ok _ -> ()
        | Error msg -> Stdio.eprintf "%s error=%s (not part of the golden)\n%!" tag msg
      in
      report_err "domain_a" res_a;
      report_err "domain_b" res_b;
      let both_ok = Result.is_ok res_a && Result.is_ok res_b in
      Stdio.printf "RESULT both_ok=%s\n%!" (flag both_ok);
      report_counts ~live_streams:(P.live_streams ()) counts;
      if both_ok then (
        if String.equal backend_name "cuda" then (
          let fifo = P.printf_fifo_size ~ordinal:0 in
          Stdio.eprintf "observed_fifo_size=%d (not part of the golden)\n%!" fifo;
          Stdio.printf "RESULT fifo_at_least_configured=%s\n%!" (flag (fifo >= fifo_bytes)));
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
      let same_device =
        match res_b with
        | Ok id_b -> Int.equal id_b (P.get_device_id_unwrapped ~ordinal:0)
        | Error _ -> false
      in
      Stdio.printf "RESULT same_device=%s\n%!" (flag same_device)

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

let run_child ~deadline ~mode =
  (* AMD ROCm rejects [hipDeviceSetLimit(hipLimitPrintfFifoSize, ...)] with
     [HIP_ERROR_UNSUPPORTED_LIMIT] (observed on minix-amd-linux), so the HIP leg explicitly clears
     [hip_printf_fifo_size] (overriding ambient env and config file) while still exercising the same
     [get_device] critical-section barrier right before the FIFO guard and stream creation. *)
  let fifo_args =
    match backend_name with
    | "cuda" -> [ "--ocannl_cuda_printf_fifo_size=" ^ Int.to_string fifo_bytes ]
    | "hip" -> [ "--ocannl_hip_printf_fifo_size=" ]
    | other -> failwith ("unexpected backend: " ^ other)
  in
  let args =
    [
      "--ocannl_backend=" ^ backend_name;
      "--ocannl_debug_log_from_routines=true";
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
  (exited_0, has)

let () =
  let positional =
    Array.to_list Stdlib.Sys.argv |> List.tl_exn
    |> List.filter ~f:(fun a -> not (String.is_prefix a ~prefix:"--"))
  in
  match positional with
  | [ "child"; "prewarmed-open-race" ] -> child_open_race ~prewarm:true ~run_kernels:true ()
  | [ "child"; "cold-open-race" ] -> child_open_race ~prewarm:false ~run_kernels:false ()
  | [ "child"; "deadline-open-race" ] -> child_deadline_open_race ()
  | _ ->
      Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
      let leg =
        Verdict.leg
          ~when_:(String.equal backend_name "cuda" || String.equal backend_name "hip")
          ~on:backend_name ()
      in
      let prewarmed = lazy (run_child ~deadline:"0" ~mode:"prewarmed-open-race") in
      let cold = lazy (run_child ~deadline:"0" ~mode:"cold-open-race") in
      let with_deadline = lazy (run_child ~deadline:"10" ~mode:"deadline-open-race") in
      let fifo_setup_ok has =
        if String.equal backend_name "cuda" then
          has "set_limit_calls=1" && has "fifo_at_least_configured=yes"
        else has "set_limit_calls=0"
      in
      let deadline_set_limit_ok has =
        if String.equal backend_name "cuda" then has "set_limit_calls=1"
        else has "set_limit_calls=0"
      in
      in_leg ~leg
        "concurrent prewarmed two-domain open of ordinal 0 configures printf FIFO once and creates \
         one stream" (fun label ->
          let exited_0, has = Lazy.force prewarmed in
          p label
            (exited_0 && has "both_ok=yes" && has "init_calls=0" && has "init_overlap=no"
           && has "barrier_overlap=no" && fifo_setup_ok has && has "stream_create_calls=1"
           && has "live_streams=1"));
      in_leg ~leg
        "both contexts from the concurrent open run a routine-logged kernel cleanly with exact \
         values" (fun label ->
          let exited_0, has = Lazy.force prewarmed in
          p label (exited_0 && has "kernels_ok=yes"));
      in_leg ~leg
        "concurrent cold two-domain open of ordinal 0 initializes driver and device once with no \
         race" (fun label ->
          let exited_0, has = Lazy.force cold in
          p label
            (exited_0 && has "both_ok=yes" && has "init_calls=1" && has "init_overlap=no"
           && has "barrier_overlap=no" && fifo_setup_ok has && has "stream_create_calls=1"
           && has "live_streams=1"));
      in_leg ~leg
        "concurrent guarded and unwrapped open of ordinal 0 under device_init_deadline completes \
         without deadlock and creates one stream" (fun label ->
          let exited_0, has = Lazy.force with_deadline in
          p label
            (exited_0 && has "both_ok=yes" && has "init_calls=1" && has "init_overlap=no"
           && has "barrier_overlap=no" && deadline_set_limit_ok has && has "stream_create_calls=1"
           && has "live_streams=1" && has "same_device=yes"))
