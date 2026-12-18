(* gh-ocannl-2209, gh-ocannl-2235: finite kernels only. The domain-local seam changes the host's
   status observations, never GPU execution. Children isolate the runner's permanent
   failure/abandonment latches. This tests bounded waits after event signalling, not the OS watchdog
   or real hangs. *)
open Base
open Verdict.Claims
module MF = Ir.Metal_failure

let scripted_error = "scripted bounded failure"
let transition_seconds = 0.1
let timeout_bound = 0.25

(* Derived from [Metal_backend.sync_until]'s buffer-poll backoff over [timeout_bound] (0.25 s): 64
   spin polls + 6 doubling ramp steps (0.25 ms..8 ms) + ceil(0.25 / 0.01) = 25 capped 10 ms sleeps +
   entry/signal/expiry reads (~105 expected). Allow headroom for scheduling jitter while rejecting a
   flat 1 ms poll (~315 reads) or bare [Domain.cpu_relax] (~10^6 reads). *)
let expected_spin_polls = 64
let expected_ramp_polls = 6
let expected_max_sleep_s = 0.01
let expected_capped_polls = Float.iround_up_exn (timeout_bound /. expected_max_sleep_s)
let min_timeout_reads = 4
let max_timeout_reads = expected_spin_polls + expected_ramp_polls + (2 * expected_capped_polls) + 10
let elapsed clock = Mtime.Span.to_float_ns (Mtime_clock.count clock) /. 1e9

let submit ctx =
  let mk = Ll_test.node_factory ~first_id:9_500 ~dims:[| 8 |] () in
  let x = mk "bounded_output" in
  Ll_test.materialize x;
  let i = Ll_test.sym () in
  let llc = Ll_test.loop_n i 8 (Ll_test.set_at x (Ll_test.iter i) (Ll_test.c 7.)) in
  let name = "bounded_finite" in
  let o = Ll_test.optimize ~materialized:[ x ] ~name llc in
  fst (Ll_test.run_routine ~ctx ~name o ~seed:[ (x, Ll_test.blank 8) ])

let child mode =
  let ctx = Context.auto () in
  if String.equal mode "healthy" then if Context.await_within (submit ctx) ~seconds:4. then 0 else 1
  else
    let waiting = ref None in
    let reads = ref 0 in
    let signal_seen = ref false in
    let signal_in_this_reap = ref false in
    let post_signal_reads = ref 0 in
    MF.For_testing.with_reap_status
      (fun ~what ->
        if String.is_substring what ~substring:"all-work signal" then (
          (* [runner.in_flight] is newest-first, so the signalling buffer is visited before the
             kernel buffer on every [reap] until it completes and is dropped. *)
          signal_seen := true;
          signal_in_this_reap := true;
          None)
        else if String.is_substring what ~substring:"kernel bounded_finite" then (
          Stdlib.incr reads;
          if !signal_seen && not !signal_in_this_reap then Stdlib.incr post_signal_reads;
          signal_in_this_reap := false;
          let fail =
            String.equal mode "failure"
            && Option.value_map !waiting ~default:false ~f:(fun clock ->
                !reads > 4 && Float.(elapsed clock >= transition_seconds))
          in
          Some (if fail then MF.For_testing.Error (Some scripted_error) else Pending))
        else None)
      ~f:(fun () ->
        let ctx = submit ctx in
        let clock = Mtime_clock.counter () in
        waiting := Some clock;
        let bound = if String.equal mode "failure" then 4. else timeout_bound in
        let result =
          try `Returned (Context.await_within ctx ~seconds:bound) with exn -> `Raised exn
        in
        let seconds = elapsed clock in
        let reads_during_wait = !reads in
        let post_signal_during_wait = !post_signal_reads in
        Stdio.eprintf
          "bounded %s: %.6f s, bound %.2f s, status reads %d (post-signal %d) (not part of the \
           golden)\n\
           %!"
          mode seconds bound reads_during_wait post_signal_during_wait;
        match (mode, result) with
        | ( "failure",
            `Raised
              (MF.Command_buffer_failed
                 { first_report = true; runs_kernels = true; error = Some error; _ }) ) ->
            if
              String.equal error scripted_error
              && Float.(seconds >= transition_seconds && seconds < bound /. 2.)
            then 0
            else 1
        | "timeout", `Returned false -> (
            let latched =
              try
                ignore (Context.await_within ctx ~seconds:4. : bool);
                false
              with Ir.Backend_intf.Device_wedged _ -> true
            in
            let abandoned_ok = latched && Float.(seconds >= bound && seconds < 2.) in
            let reads_ok =
              post_signal_during_wait >= min_timeout_reads && reads_during_wait <= max_timeout_reads
            in
            match (abandoned_ok, reads_ok) with
            | true, true -> 0
            | true, false -> 10
            | false, true -> 11
            | false, false -> 12)
        | _ -> 1)

let run_status mode =
  let exe = Stdlib.Sys.executable_name in
  let pid = Unix.create_process exe [| exe; mode |] Unix.stdin Unix.stdout Unix.stderr in
  match Unix.waitpid [] pid with _, Unix.WEXITED code -> code | _ -> 1

let run mode = Int.equal (run_status mode) 0

let run_timeout () =
  match run_status "timeout" with
  | 0 -> (true, true)
  | 10 -> (true, false)
  | 11 -> (false, true)
  | _ -> (false, false)

let () =
  match Stdlib.Sys.argv with
  | [| _; mode |] -> Stdlib.exit (child mode)
  | _ ->
      let ctx = Context.auto () in
      let backend = Context.backend_name ctx in
      let leg = Verdict.leg ~when_:(String.equal backend "metal") ~on:backend () in
      let timeout_result = lazy (run_timeout ()) in
      Verdict.in_leg ~leg
        "scripted failure raises first typed report before half the four-second bound" (fun label ->
          p label (run "failure"));
      Verdict.in_leg ~leg "pending buffer abandons at the bound and latches Device_wedged"
        (fun label -> p label (fst (Lazy.force timeout_result)));
      Verdict.in_leg ~leg "pending buffer wait backs off status reads within bounds" (fun label ->
          p label (snd (Lazy.force timeout_result)));
      Verdict.in_leg ~leg "healthy bounded wait returns true" (fun label -> p label (run "healthy"))
