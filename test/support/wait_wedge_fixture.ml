(* Finite work only: the zero-bound production wait is the sole writer of the device mark. Each
   client is a separate executable because the mark lasts for the process. A watchdog exits red even
   if a regressed wait blocks; it never abandons a deliberately hanging kernel. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module B = Context.Backends
module FI = Ir.Resource_fault_injection
module AC = Ir.Alloc_census

let n = 1024

let comp =
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.25)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "wd_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "wd_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let%op t = mc * mb * ma in
  ignore mc;
  Ll_test.unowned_copy (Train.forward t)

let wedged = function Ir.Backend_intf.Device_wedged _ -> true | _ -> false

let watchdog () =
  ignore
    (Domain.spawn (fun () ->
         Unix.sleepf 90.;
         Stdio.eprintf "wedge regression watchdog expired\n%!";
         Stdlib.exit 1)
      : unit Domain.t)

(* A synchronous CPU routine finishes inside [run], so only the worker-domain backend can exercise
   an expired wait there. GPU selections keep the selected physical device. Ownership: returns a
   single fresh root context the caller owns and must release; when probing [Context.auto ()]
   selects a host-pool backend, the probe root is released before creating the [multidev_cc]
   root. *)
let make_ctx () =
  let ctx = Context.auto () in
  let host_pool =
    Context_test.release_on_raise
      (fun () -> ctx)
      (fun () -> Ir.Backend_intf.renders_on_host_pool (Context.backend_facts ctx))
  in
  if host_pool then (
    Context.release ctx;
    Context.cpu ~threads:2 ())
  else ctx

let owning_until_wedged ~marked held f =
  let release_one ctx =
    if !marked then try Context.release ctx with Ir.Backend_intf.Device_wedged _ -> ()
    else Context.release ctx
  in
  match f () with
  | result ->
      release_one (held ());
      result
  | exception exn ->
      let bt = Stdlib.Printexc.get_raw_backtrace () in
      Context_test.release_quietly (held ());
      Stdlib.Printexc.raise_with_backtrace exn bt

let finalize_raw_until_wedged ~marked raw =
  let (B.Unwrapped (impl, raw_ctx)) = B.unwrap raw in
  if !marked then try B.finalize impl.bi_module raw_ctx with Ir.Backend_intf.Device_wedged _ -> ()
  else B.finalize impl.bi_module raw_ctx

let finalize_raw_quietly raw =
  let (B.Unwrapped (impl, raw_ctx)) = B.unwrap raw in
  try B.finalize impl.bi_module raw_ctx
  with exn when not (Ir.Schedule_outcome.must_propagate exn) ->
    Stdio.eprintf "Wait_wedge_fixture: releasing raw context failed: %s\n%!" (Exn.to_string exn)

(* Submission and event recording can reap completed buffers before the wait sees them. Keep the
   override around all three, then let production enforce the resulting wedge. *)
let with_pending_work ?(before_reap = fun ~what:_ -> ()) ctx ~f =
  if String.equal (Context.backend_name ctx) "metal" then
    Ir.Metal_failure.For_testing.with_reap_status
      (fun ~what ->
        before_reap ~what;
        Some Pending)
      ~f
  else f ()

let with_setup ?(make_context = make_ctx) ?(comp = comp) ?(with_watchdog = true) f =
  if with_watchdog then watchdog ();
  let marked = ref false in
  let root = make_context () in
  owning_until_wedged ~marked
    (fun () -> root)
    (fun () ->
      let compiled, routine = Context.compile root comp Ir.Indexing.Empty in
      let current = ref compiled in
      owning_until_wedged ~marked
        (fun () -> !current)
        (fun () ->
          Stdio.eprintf "wedge fixture backend: %s\n%!" (Context.backend_name !current);
          current := Context.run !current routine;
          p "the healthy wait completes" (Context.await_within !current ~seconds:60.);
          let mark ?(before_wait = fun () -> ()) () =
            marked := true;
            with_pending_work !current ~f:(fun () ->
                current := Context.run !current routine;
                before_wait ();
                p "a zero bound expires on finite work"
                  (not (Context.await_within !current ~seconds:0.)))
          in
          let raw =
            B.make_context (B.get_backend ~backend_name:(Context.backend_name !current) ())
          in
          match f !current raw mark with
          | result ->
              finalize_raw_until_wedged ~marked raw;
              result
          | exception exn ->
              let bt = Stdlib.Printexc.get_raw_backtrace () in
              finalize_raw_quietly raw;
              Stdlib.Printexc.raise_with_backtrace exn bt))

let small () =
  let x = TDSL.ndarray [| -2.; 1.; 3.; 4. |] ~output_dims:[ 4 ] () in
  let%op y = relu x in
  (y, Ll_test.unowned_copy (Train.forward y))

let refused f = match f () with _ -> false | exception exn -> wedged exn

let uncontainable_failures =
  [
    Stdlib.Sys.Break;
    Out_of_memory;
    Stack_overflow;
    Assert_failure ("wedge test", 1, 0);
    Utils.Invalid_config_value { key = "profile"; value = "invalid"; expected = "a profile" };
  ]

(* A backend may refuse before the injection point once it is marked. Metal does so when allocation
   zero-fill reaches its abandoned runner, before [Link_after_delta]. There is no pending injected
   exception in that case. Once the hook fires, require the exact original exception: a later wedge
   must never count as preserving it. *)
let preserves_failure_or_refuses_early point failure f =
  let fired = ref false in
  match
    FI.with_callback
      (fun seen ->
        if FI.equal_point seen point then (
          fired := true;
          raise failure))
      ~f
  with
  | _ -> false
  | exception exn ->
      if !fired then phys_equal exn failure
      else (
        Stdio.eprintf "%s: injection not reached; observed %s (not part of the golden)\n%!"
          (Sexp.to_string (FI.sexp_of_point point))
          (Exn.to_string exn);
        wedged exn)

let cleanup point =
  with_setup @@ fun _ _ mark ->
  let _, small_comp = small () in
  let compile_on_fresh_root () =
    Context_test.with_root ~make:make_ctx (fun root ->
        let ctx, _routine = Context.compile root small_comp Ir.Indexing.Empty in
        Context.release ctx)
  in
  let control_before = AC.snapshot () in
  let control_fired = ref false in
  let control_failed =
    match
      FI.with_callback
        (fun seen ->
          if FI.equal_point seen point && not !control_fired then (
            control_fired := true;
            failwith "healthy cleanup injection"))
        ~f:compile_on_fresh_root
    with
    | () -> false
    | exception Failure _ -> true
  in
  let control_after = AC.snapshot () in
  p "the healthy allocation cleanup preserves the original failure"
    (!control_fired && control_failed);
  let allocated =
    control_after.working_pools_allocated + control_after.constant_pools_allocated
    - control_before.working_pools_allocated - control_before.constant_pools_allocated
  in
  p "the healthy allocation cleanup frees every new pool"
    (allocated > 0 && control_after.pools_freed - control_before.pools_freed = allocated);
  let before = AC.snapshot () in
  let fired = ref false in
  let result =
    refused (fun () ->
        FI.with_callback
          (fun seen ->
            if FI.equal_point seen point && not !fired then (
              fired := true;
              mark ();
              failwith "wedge cleanup injection"))
          ~f:compile_on_fresh_root)
  in
  let after = AC.snapshot () in
  p "the allocation failure seam fired" !fired;
  p "the failed compile propagates Device_wedged" result;
  p "the failed compile allocated pools"
    (after.working_pools_allocated + after.constant_pools_allocated
    > before.working_pools_allocated + before.constant_pools_allocated);
  p "no pool is freed under outstanding work" (after.pools_freed = before.pools_freed);
  p_all "marked delta preserves injected uncontainable failures or refuses earlier"
    uncontainable_failures ~f:(fun failure ->
      preserves_failure_or_refuses_early point failure compile_on_fresh_root);
  p "these marked delta trials leave every pool allocated"
    ((AC.snapshot ()).pools_freed = after.pools_freed)

let event () =
  with_setup @@ fun _ raw mark ->
  let (B.Unwrapped (impl, ctx)) = B.unwrap raw in
  let module Backend = (val impl.bi_module) in
  let event = Backend.all_work ctx.device in
  Backend.sync event;
  p "the healthy event sync completes" (Backend.is_done event);
  let pending = ref event in
  mark ~before_wait:(fun () -> pending := Backend.all_work ctx.device) ();
  p "event sync on its marked owner raises Device_wedged"
    (refused (fun () -> Backend.sync !pending));
  p "another bounded wait on the mark raises Device_wedged"
    (refused (fun () -> Backend.await_within ctx.device ~seconds:60.))

let transfer_with ?(comp = comp) ?(with_watchdog = true) ~cleanup ~device_copy () =
  with_setup ~comp ~with_watchdog @@ fun _ raw mark ->
  let (B.Unwrapped (impl, setup_raw)) = B.unwrap raw in
  let module Backend = (val impl.bi_module) in
  let device = setup_raw.device in
  let wedged_now = ref false in
  let mark ?before_wait () =
    wedged_now := true;
    mark ?before_wait ()
  in
  let finalize_quietly ~tolerate_wedged ctx =
    try B.finalize (module Backend) ctx with
    | Ir.Backend_intf.Device_wedged _ when tolerate_wedged -> ()
    | exn when not (Ir.Schedule_outcome.must_propagate exn) ->
        Stdio.eprintf "Wait_wedge_fixture: releasing transfer context failed: %s\n%!"
          (Exn.to_string exn)
  in
  let owning_raw ~tolerate_wedged held f =
    match f () with
    | result ->
        if tolerate_wedged () then
          try B.finalize (module Backend) (held ()) with Ir.Backend_intf.Device_wedged _ -> ()
        else B.finalize (module Backend) (held ());
        result
    | exception exn ->
        let bt = Stdlib.Printexc.get_raw_backtrace () in
        finalize_quietly ~tolerate_wedged:(tolerate_wedged ()) (held ());
        Stdlib.Printexc.raise_with_backtrace exn bt
  in
  let tensor =
    Operation.init ~mutable_:true ~l:"wedge_upload" ~prec:Ir.Ops.single ~o:[ 4 ]
      ~f:(fun i -> Float.of_int (i.(0) + 1))
      ~grad_spec:Tensor.Prohibit_grad ()
  in
  let tn = tensor.Tensor.value in
  let host =
    Ir.Ndarray.init_array ~debug:"wedge upload" Ir.Ops.single ~dims:[| 4 |] ~padding:None
      ~f:(fun i -> Float.of_int (i.(0) + 1))
  in
  let src_latest = ref (Backend.make_context device) in
  owning_raw ~tolerate_wedged:(fun () -> !wedged_now) (fun () -> !src_latest) @@ fun () ->
  let src = Backend.init_from_host !src_latest tn host in
  src_latest := src;
  let control_before = AC.snapshot () in
  let () =
    let control_latest = ref (Backend.make_context device) in
    owning_raw ~tolerate_wedged:(fun () -> false) (fun () -> !control_latest) @@ fun () ->
    let control =
      if device_copy then Backend.init_from_device ~dst:!control_latest ~src tn
      else Backend.init_from_host !control_latest tn host
    in
    control_latest := control;
    Backend.await control.device
  in
  let control_after = AC.snapshot () in
  p "the healthy transfer allocates and frees its destination pool"
    (control_after.working_pools_allocated = control_before.working_pools_allocated + 1
    && control_after.pools_freed = control_before.pools_freed + 1);
  (* Use a fresh root for the marked trials, bracketed so pre-mark failures release cleanly while
     post-mark exit tolerates the deliberate [Device_wedged] refusal without freeing outstanding
     work. *)
  let marked_latest = ref (Backend.make_context device) in
  owning_raw ~tolerate_wedged:(fun () -> !wedged_now) (fun () -> !marked_latest) @@ fun () ->
  let before = AC.snapshot () in
  let fired = ref false and cleanup_seen = ref false in
  let point = if device_copy then FI.Init_from_device_before_await else FI.From_host_before_await in
  let result =
    refused (fun () ->
        FI.with_callback
          (fun seen ->
            if FI.equal_point seen FI.Transfer_cleanup_before_await then cleanup_seen := true;
            if FI.equal_point seen point && not !fired then (
              fired := true;
              mark ();
              if cleanup then failwith "wedge transfer injection"))
          ~f:(fun () ->
            if device_copy then Backend.init_from_device ~dst:!marked_latest ~src tn
            else Backend.init_from_host !marked_latest tn host))
  in
  let after = AC.snapshot () in
  p "the transfer seam expired the wait" !fired;
  p "the transfer cleanup was reached" !cleanup_seen;
  p "the transfer propagates Device_wedged" result;
  p "the transfer allocated a pool" (after.working_pools_allocated > before.working_pools_allocated);
  p "the transfer leaves its pool allocated" (after.pools_freed = before.pools_freed);
  (* Inject before the copy, so these additional checks submit no work to the marked device. *)
  p_all "marked transfer preserves injected uncontainable failures or refuses earlier"
    uncontainable_failures ~f:(fun failure ->
      preserves_failure_or_refuses_early FI.Transfer_pool_allocated failure (fun () ->
          Backend.init_from_host !marked_latest tn host));
  p "these marked transfer trials leave every pool allocated"
    ((AC.snapshot ()).pools_freed = after.pools_freed)

let transfer ~cleanup ~device_copy = transfer_with ~cleanup ~device_copy ()

(* The arm keeps its original failure; the caller's later release deliberately propagates the
   independent device-wide refusal. No handler reclassifies a failed release as an arm's cause. *)
let placements () =
  with_setup @@ fun _ _ mark ->
  let loss, small_comp = small () in
  let caller = make_ctx () in
  let fired = ref false in
  let reports = ref [] in
  let result =
    Autotune.Seam.with_value Autotune.on_candidate_preflight
      (fun _ ->
        if not !fired then (
          fired := true;
          mark ();
          raise
            (Ir.Schedule_outcome.Wait_bound_expired
               {
                 backend = Context.backend_name caller;
                 bound_s = 0.;
                 depth = 1;
                 reference_ms = None;
               })))
      (fun () ->
        match
          Train.tune_placements ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
            ~placement_store:false ~inline_flips:0 ~log:false ~progress:false
            ~report:(fun r -> reports := r :: !reports)
            caller loss small_comp Ir.Indexing.Empty
        with
        | _ -> None
        | exception exn -> Some exn)
  in
  p "the placement arm's injected failure fired after a real expiry" !fired;
  p "the placement search propagates the arm failure naming its bound"
    (Option.exists result ~f:(fun exn ->
         String.is_substring (Exn.to_string exn) ~substring:"host-side bound"));
  p_exists "the arm report retains the failed search" !reports ~f:(fun r ->
      match r.Autotune.outcome with
      | Autotune.Search_died f | Autotune.Pre_search_failure f ->
          String.is_substring f.detail ~substring:"host-side bound"
      | _ -> false);
  p "the caller's later release propagates Device_wedged"
    (refused (fun () -> Context.release caller))

(* Only multidev_cc: two real worker domains exercise the cross-device dependency path without
   requiring two physical GPUs. Each source expiry is finite work, never a hanging kernel. *)
let cross_device () =
  with_setup ~make_context:(fun () -> Context.cpu ~threads:2 ()) @@ fun _ _ mark ->
  let module Backend = B.Multidev_cc_b in
  let finalize_quietly ~tolerate_wedged ctx =
    try B.finalize (module Backend) ctx with
    | Ir.Backend_intf.Device_wedged _ when tolerate_wedged -> ()
    | exn when not (Ir.Schedule_outcome.must_propagate exn) ->
        Stdio.eprintf "Wait_wedge_fixture: releasing cross-device context failed: %s\n%!"
          (Exn.to_string exn)
  in
  let owning_raw ~tolerate_wedged held f =
    match f () with
    | result ->
        if tolerate_wedged then
          try B.finalize (module Backend) (held ()) with Ir.Backend_intf.Device_wedged _ -> ()
        else B.finalize (module Backend) (held ());
        result
    | exception exn ->
        let bt = Stdlib.Printexc.get_raw_backtrace () in
        finalize_quietly ~tolerate_wedged (held ());
        Stdlib.Printexc.raise_with_backtrace exn bt
  in
  let src_latest = ref (Backend.make_context (Backend.get_device ~ordinal:0)) in
  owning_raw ~tolerate_wedged:true (fun () -> !src_latest) @@ fun () ->
  let dst_latest = ref (Backend.make_context (Backend.get_device ~ordinal:1)) in
  owning_raw ~tolerate_wedged:false (fun () -> !dst_latest) @@ fun () ->
  let tensor =
    Operation.init ~mutable_:true ~l:"wedge_cross_device" ~prec:Ir.Ops.single ~o:[ 4 ]
      ~f:(fun i -> Float.of_int (i.(0) + 1))
      ~grad_spec:Tensor.Prohibit_grad ()
  in
  let tn = tensor.Tensor.value in
  let host value =
    Ir.Ndarray.init_array ~debug:"cross-device wedge" Ir.Ops.single ~dims:[| 4 |] ~padding:None
      ~f:value
  in
  let values = host (fun i -> Float.of_int (i.(0) + 1)) in
  let zeros = host (fun _ -> 0.) in
  let src = Backend.init_from_host !src_latest tn values in
  src_latest := src;
  let dst = Backend.init_from_host !dst_latest tn zeros in
  dst_latest := dst;
  let copy () =
    let routine = Option.value_exn (Backend.device_to_device tn ~into_merge_buffer:No ~dst ~src) in
    Ir.Task.run routine.schedule
  in
  copy ();
  Backend.await dst.device;
  let downloaded = host (fun _ -> -1.) in
  p "the healthy cross-device copy is available for readback" (Backend.to_host dst tn downloaded);
  Backend.await dst.device;
  p_all "the healthy cross-device copy computes the source values" [ 0; 1; 2; 3 ] ~f:(fun i ->
      Float.(Ir.Ndarray.get_as_float downloaded [| i |] = Float.of_int (Int.succ i)));
  let pending = ref (Backend.all_work src.device) in
  mark
    ~before_wait:(fun () ->
      let event = Backend.all_work src.device in
      pending := event;
      Hashtbl.set src.device.updating_for ~key:tn ~data:event)
    ();
  p "the marked source has a pending writer event" (not (Backend.is_done !pending));
  let before = AC.snapshot () in
  p "a cross-device copy of the marked source raises Device_wedged" (refused copy);
  p "the copy refusal frees no pools" ((AC.snapshot ()).pools_freed = before.pools_freed);
  p "a queued wait on the marked source event raises Device_wedged"
    (refused (fun () -> Backend.will_wait_for dst !pending));
  p "the destination still completes its bounded wait"
    (Backend.await_within dst.device ~seconds:60.);
  let healthy_event = Backend.all_work dst.device in
  Backend.sync healthy_event;
  p "an event from the other device remains usable" (Backend.is_done healthy_event);
  p "a marked destination refuses even a healthy source event"
    (refused (fun () -> Backend.will_wait_for src healthy_event))
