(* gh-ocannl-2693: concurrent two-domain opens of one CUDA or HIP device ordinal must serialize
   device initialization so the printf FIFO limit is configured at most once and only one compute
   stream is created for the ordinal.

   Three fresh child processes exercise the paths under routine logging
   ([debug_log_from_routines=true], [log_level=2]) with an explicit printf FIFO size: 1.
   [prewarmed-open-race] ([device_init_deadline=0]): pre-warms driver discovery so both domains race
   directly into [get_device ~ordinal:0], with a driver-hook barrier right before the printf FIFO
   check; asserts no concurrent overlap inside device init, one [set_limit] call, one stream
   creation, one live stream, the configured FIFO size in effect, and clean execution of a
   routine-logged kernel on both returned contexts. 2. [cold-open-race] ([device_init_deadline=0]):
   starts completely cold (no prior [num_devices]) so both domains also race through driver
   initialization and the device cache. 3. [deadline-open-race] ([device_init_deadline=10]): races a
   guarded [Context.cuda]/[Context.hip] call against an unwrapped [Impl.get_device] call under the
   active watchdog deadline to verify lock-order freedom from deadlock and single initialization. *)

open Base
open Verdict.Claims

let fifo_bytes = 2_097_152
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

module type Probe = sig
  val available : bool

  type hook_counts = {
    set_limit_calls : int;
    stream_create_calls : int;
    barrier_overlap : bool;
    messages : string list;
  }

  val with_open_hook : barrier:bool -> (unit -> 'a) -> 'a * hook_counts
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

let report_counts (module P : Probe) (counts : P.hook_counts) =
  Stdio.eprintf "hook_messages=%s (not part of the golden)\n%!" (summarize_messages counts.messages);
  Stdio.printf "RESULT set_limit_calls=%d\n%!" counts.set_limit_calls;
  Stdio.printf "RESULT stream_create_calls=%d\n%!" counts.stream_create_calls;
  Stdio.printf "RESULT barrier_overlap=%s\n%!" (flag counts.barrier_overlap);
  Stdio.printf "RESULT live_streams=%d\n%!" (P.live_streams ())

let child_open_race ~prewarm ~run_kernels () =
  match probe_for_backend () with
  | None -> failwith ("unexpected backend for child: " ^ backend_name)
  | Some ((module P), open_ctx) ->
      if not P.available then failwith ("probe library missing for backend: " ^ backend_name);
      if prewarm then ignore (P.num_devices () : int);
      let (res_a, res_b), counts =
        P.with_open_hook ~barrier:true (fun () -> run_two_domains open_ctx open_ctx)
      in
      let report_err tag = function
        | Ok _ -> ()
        | Error msg -> Stdio.eprintf "%s error=%s (not part of the golden)\n%!" tag msg
      in
      report_err "domain_a" res_a;
      report_err "domain_b" res_b;
      let both_ok = Result.is_ok res_a && Result.is_ok res_b in
      Stdio.printf "RESULT both_ok=%s\n%!" (flag both_ok);
      report_counts (module P) counts;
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
        P.with_open_hook ~barrier:true (fun () ->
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
      report_counts (module P) counts;
      let same_device =
        match res_b with
        | Ok id_b -> Int.equal id_b (P.get_device_id_unwrapped ~ordinal:0)
        | Error _ -> false
      in
      Stdio.printf "RESULT same_device=%s\n%!" (flag same_device)

let run_child ~deadline ~mode =
  (* AMD ROCm rejects [hipDeviceSetLimit(hipLimitPrintfFifoSize, ...)] with
     [HIP_ERROR_UNSUPPORTED_LIMIT] (observed on minix-amd-linux), so the HIP leg leaves
     [hip_printf_fifo_size] unset while still exercising the same [get_device] critical-section
     barrier right before the FIFO guard and stream creation. *)
  let fifo_args =
    match backend_name with
    | "cuda" -> [ "--ocannl_cuda_printf_fifo_size=" ^ Int.to_string fifo_bytes ]
    | "hip" -> []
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
  let status, stdout, stderr = Fresh_process.run args in
  let prefix_lines tag text =
    String.split_lines text
    |> List.iter ~f:(fun line ->
        if not (String.is_empty line) then
          Stdio.eprintf "child[%s %s]: %s (not part of the golden)\n%!" mode tag line)
  in
  Stdio.eprintf "child[%s] status=%s (not part of the golden)\n%!" mode
    (Fresh_process.describe_status status);
  prefix_lines "out" stdout;
  prefix_lines "err" stderr;
  let exited_0 = match status with Unix.WEXITED 0 -> true | _ -> false in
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
            (exited_0 && has "both_ok=yes" && has "barrier_overlap=no" && fifo_setup_ok has
           && has "stream_create_calls=1" && has "live_streams=1"));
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
            (exited_0 && has "both_ok=yes" && has "barrier_overlap=no" && fifo_setup_ok has
           && has "stream_create_calls=1" && has "live_streams=1"));
      in_leg ~leg
        "concurrent guarded and unwrapped open of ordinal 0 under device_init_deadline completes \
         without deadlock and creates one stream" (fun label ->
          let exited_0, has = Lazy.force with_deadline in
          p label
            (exited_0 && has "both_ok=yes" && has "barrier_overlap=no" && deadline_set_limit_ok has
           && has "stream_create_calls=1" && has "live_streams=1" && has "same_device=yes"))
