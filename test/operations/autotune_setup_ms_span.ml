(* Pin that {!Autotune.Make.time_routine}'s [setup_ms] covers the entire wall-clock span from call
   entry through pre-dispatch validation ([D.check_launch_bindings]), warmup, [D.backend_facts]
   policy selection, and depth calibration without a gap (follow-up from
   lukstafi/ocannl-staging#2791, row G14 stage b). *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let sleep_measured seconds =
  let c0 = Mtime_clock.counter () in
  Unix.sleepf seconds;
  Mtime.Span.to_float_ns (Mtime_clock.count c0) /. 1e6

let () =
  let n = 4 in
  let av =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:1. ~stride:0.25)
  in
  let bv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:1. ~stride:0.5)
  in
  let a = TDSL.ndarray av ~label:[ "asms_a" ] ~output_dims:[ n; n ] () in
  let b = TDSL.ndarray bv ~label:[ "asms_b" ] ~output_dims:[ n; n ] () in
  let%op c = a + b in
  let comp = Train.forward c in

  let root = Context.cpu () in
  let ctx, routine = Context.compile root comp Ir.Indexing.Empty in

  let injecting = ref false in
  let preflight_count = ref 0 and dispatch_count = ref 0 and facts_count = ref 0 in
  let preflight_delay_ms = ref 0.
  and warmup_delay_ms = ref 0.
  and facts_delay_ms = ref 0.
  and window_delay_ms = ref 0. in
  let module Delayed_driver : module type of Autotune.Context_driver = struct
    include Autotune.Context_driver

    let check_launch_bindings routine =
      if !injecting then (
        Int.incr preflight_count;
        if !preflight_count = 1 then preflight_delay_ms := sleep_measured 0.02);
      Autotune.Context_driver.check_launch_bindings routine

    let dispatch ctx routine =
      if !injecting then (
        Int.incr dispatch_count;
        if !dispatch_count = 1 then warmup_delay_ms := sleep_measured 0.02
        else if !dispatch_count = 2 then window_delay_ms := sleep_measured 0.02);
      Autotune.Context_driver.dispatch ctx routine

    let backend_facts ctx =
      if !injecting then (
        Int.incr facts_count;
        if !facts_count = 1 then facts_delay_ms := sleep_measured 0.05);
      Autotune.Context_driver.backend_facts ctx
  end
  in
  let module Wrapped = Autotune.Make (Delayed_driver) in
  let call = ref None in
  injecting := true;
  Exn.protect
    ~finally:(fun () ->
      injecting := false;
      Context.release ctx;
      Context.release root)
    ~f:(fun () ->
      ignore
        (Wrapped.time_routine ~tag_failures:true
           ~on_call:(fun r -> call := Some r)
           ~timing:Autotune.Isolated ~repeats:1 ctx routine
          : Autotune.timing_result));

  let call = Option.value_exn ~here:[%here] !call in
  Stdio.eprintf
    "setup_ms span (not part of the golden): setup_ms=%.3f timed_ms=%.3f preflight_delay=%.3f \
     warmup_delay=%.3f facts_delay=%.3f window_delay=%.3f preflight_calls=%d facts_calls=%d \
     dispatch_calls=%d\n\
     %!"
    call.Autotune.setup_ms call.Autotune.timed_ms !preflight_delay_ms !warmup_delay_ms
    !facts_delay_ms !window_delay_ms !preflight_count !facts_count !dispatch_count;
  p "D.check_launch_bindings ran during tagged time_routine" (!preflight_count = 1);
  p "D.backend_facts was queried inside time_routine" (!facts_count >= 1);
  p "injected preflight, warmup, backend_facts, and window delays elapsed"
    Float.(
      !preflight_delay_ms >= 10. && !warmup_delay_ms >= 10. && !facts_delay_ms >= 25.
      && !window_delay_ms >= 10.);
  p "setup_ms is finite and positive"
    Float.(Float.is_finite call.Autotune.setup_ms && call.Autotune.setup_ms > 0.);
  p "setup_ms covers preflight, warmup, and backend_facts continuously without a gap"
    Float.(
      call.Autotune.setup_ms >= !preflight_delay_ms +. !warmup_delay_ms +. !facts_delay_ms -. 0.01);
  p "timed_ms is finite and covers the timed window dispatch"
    Float.(
      Float.is_finite call.Autotune.timed_ms && call.Autotune.timed_ms >= !window_delay_ms -. 0.01)
