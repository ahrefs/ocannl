(* gh-ocannl-536 landing step 5 / gh-ocannl-2801: [Backends.get_backend] and [Context.auto] share
   one process-cached availability probe when the [backend] setting is unset. Only
   [Backend_unavailable] advances to the next candidate; any other failure (broken driver init,
   interrupt, assertion failure) propagates and is never cached. An explicit [backend] setting or
   [~backend_name] bypasses probing completely.

   In a [cc] batch (no GPU slot held), all checks stay device-free via [Backends.with_backend_probe]
   and [Cc]; the real-driver unset-backend leg runs only when the batch's configured backend is a
   GPU, where the test runner holds a GPU slot, health check, and width cap. *)

open Base
open Verdict.Claims
module Backends = Context.Backends

let probe_order = [ Backends.Metal; Backends.Cuda; Backends.Hip; Backends.Cc ]

(* Read the batch's configured backend (pinned to [cc] in [arrayjit/test/ocannl_config] unless
   [OCANNL_BACKEND] overrides it): this runs no probe and touches no GPU driver in a [cc] batch.
   Also gate out the real-driver unset-backend leg whenever an earlier candidate in [Metal; Cuda;
   Hip] is linked on this host (read via driver-free [Context.host_capabilities]), so e.g. a HIP
   batch on a mixed CUDA+HIP host never enters [Cu.init] or executes on CUDA outside its declared
   backend set. *)
let configured_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name configured_name)

let earlier_gpu_linked =
  let caps = Context.host_capabilities () in
  let linked prefix = List.exists caps ~f:(fun (k, _) -> String.is_prefix k ~prefix) in
  let earlier_prefixes =
    if String.equal configured_name "metal" then []
    else if String.equal configured_name "cuda" then [ "metal_" ]
    else if String.equal configured_name "hip" then [ "metal_"; "cuda_" ]
    else [ "metal_"; "cuda_"; "hip_" ]
  in
  List.exists earlier_prefixes ~f:linked

let gpu_leg = Verdict.leg ~when_:(on_gpu && not earlier_gpu_linked) ~on:configured_name ()
let configured = Backends.get_backend ~backend_name:configured_name ()

let prefix_up_to target =
  let rec go acc = function
    | [] -> List.rev acc
    | b :: rest ->
        let acc = b :: acc in
        if Backends.equal_backend b target then List.rev acc else go acc rest
  in
  go [] probe_order

let check_policy () =
  let unavailable =
    Ir.Backend_intf.Backend_unavailable { backend = "cuda"; detail = "no CUDA devices" }
  in
  p "Backend_unavailable advances to the next backend"
    (Context.advances_to_next_backend unavailable && Backends.advances_to_next_backend unavailable);
  let rendered = Exn.to_string unavailable in
  p "Backend_unavailable message names the backend and keeps the detail"
    (String.is_substring rendered ~substring:"cuda"
    && String.is_substring rendered ~substring:"no CUDA devices");
  p_none ~min:7 "non-availability failures do not advance to the next backend"
    [
      Out_of_memory;
      Stdlib.Sys.Break;
      Stack_overflow;
      Assert_failure ("cuda_backend.ml", 1, 2);
      Failure "cuInit failed: CUDA_ERROR_NO_DEVICE";
      Invalid_argument "Exec_as_cuda.get_device 3: not enough devices";
      Utils.User_error "set large_models=true";
    ]
    ~f:Context.advances_to_next_backend;
  let unknown_ok =
    match Backends.get_backend ~backend_name:"no_such_backend" () with
    | _ -> false
    | exception exn ->
        (not (Context.advances_to_next_backend exn))
        && String.is_substring (Exn.to_string exn) ~substring:"no_such_backend"
  in
  p "an unknown explicit backend name is rejected without advancing" unknown_ok;
  let empty_explicit_ok =
    match Backends.get_backend ~backend_name:"" () with
    | _ -> false
    | exception Invalid_argument _ -> true
  in
  p "an explicit empty ~backend_name:\"\" is rejected" empty_explicit_ok

let check_real_unset_on_gpu () =
  (* Real driver probe runs only under a GPU batch, where the harness holds a GPU slot and width
     cap. *)
  let real_unset =
    lazy
      (Utils.with_stated_config
         [ ("backend", "") ]
         (fun () ->
           let before = Ir.Alloc_census.snapshot () in
           let picked = Backends.get_backend () in
           let after = Ir.Alloc_census.snapshot () in
           let ctx = Context.auto () in
           let auto_name = Context.backend_name ctx in
           let picked_name = Backends.backend_name picked in
           Context.release ctx;
           Stdio.eprintf "real unset backend (not part of the golden): get_backend=%s auto=%s\n%!"
             picked_name auto_name;
           let no_alloc =
             after.contexts_created = before.contexts_created
             && after.working_pools_allocated = before.working_pools_allocated
             && after.constant_pools_allocated = before.constant_pools_allocated
           in
           (no_alloc, picked, picked_name, auto_name)))
  in
  Verdict.in_leg ~leg:gpu_leg
    "unset Backends.get_backend () on a GPU host creates no context and allocates no pool"
    (fun label ->
      let no_alloc, _, _, _ = Lazy.force real_unset in
      p label no_alloc);
  Verdict.in_leg ~leg:gpu_leg
    "with backend unset on a GPU host, get_backend () and Context.auto () name the same GPU backend"
    (fun label ->
      let _, picked, picked_name, auto_name = Lazy.force real_unset in
      p label
        (String.equal picked_name auto_name
        && Ir.Backend_intf.binds_hardware_grid (Backends.backend_facts picked)))

let check_scripted_availability () =
  Utils.with_stated_config
    [ ("backend", "") ]
    (fun () ->
      p_all ~min:4
        "for each candidate in probe order, scripted availability selects and caches it in \
         get_backend () without opening unrelated drivers"
        probe_order ~f:(fun target ->
          let probed = ref [] in
          let expected_prefix = prefix_up_to target in
          let probe candidate =
            probed := candidate :: !probed;
            if Backends.equal_backend candidate target then ()
            else
              raise
              @@ Ir.Backend_intf.Backend_unavailable
                   { backend = Backends.backend_name candidate; detail = "scripted unavailable" }
          in
          Backends.with_backend_probe probe (fun () ->
              let before = Ir.Alloc_census.snapshot () in
              let b1 = Backends.get_backend () in
              let after = Ir.Alloc_census.snapshot () in
              let calls_after_first = List.rev !probed in
              let b2 = Backends.get_backend () in
              let calls_after_second = List.length !probed in
              (* Only call [Context.auto ()] when [target] is [Cc] or the batch's already-selected
                 GPU backend, so we never open unrelated drivers (e.g. [hipInit] on a CUDA+hipjit
                 box or a GPU inside a [cc] batch). *)
              let auto_agrees =
                if
                  Backends.equal_backend target Backends.Cc
                  || (on_gpu && Backends.equal_backend target configured)
                then (
                  let ctx = Context.auto () in
                  let name = Context.backend_name ctx in
                  Context.release ctx;
                  String.equal name (Backends.backend_name target))
                else true
              in
              let calls_after_auto = List.length !probed in
              let no_alloc =
                after.contexts_created = before.contexts_created
                && after.working_pools_allocated = before.working_pools_allocated
                && after.constant_pools_allocated = before.constant_pools_allocated
              in
              no_alloc && Backends.equal_backend b1 target && Backends.equal_backend b2 target
              && List.equal Backends.equal_backend calls_after_first expected_prefix
              && calls_after_second = List.length expected_prefix
              && calls_after_auto = List.length expected_prefix
              && auto_agrees));
      (* Cold-cache order reversed: calling [Context.auto ()] first still probes once and seeds
         [Backends.get_backend ()]. *)
      let cold_probed = ref [] in
      let cold_ok =
        Backends.with_backend_probe
          (fun candidate ->
            cold_probed := candidate :: !cold_probed;
            match candidate with
            | Backends.Cc -> ()
            | _ ->
                raise
                @@ Ir.Backend_intf.Backend_unavailable
                     { backend = Backends.backend_name candidate; detail = "scripted unavailable" })
          (fun () ->
            let ctx = Context.auto () in
            let auto_name = Context.backend_name ctx in
            Context.release ctx;
            let count_after_auto = List.length !cold_probed in
            let b = Backends.get_backend () in
            let count_after_get = List.length !cold_probed in
            String.equal auto_name "cc"
            && Backends.equal_backend b Backends.Cc
            && List.equal Backends.equal_backend (List.rev !cold_probed) probe_order
            && count_after_auto = 4 && count_after_get = 4)
      in
      p "calling Context.auto () first probes once and shares the cached answer with get_backend ()"
        cold_ok;
      (* Non-availability failure propagates without advancing and is not cached. *)
      let broken = ref true in
      let err_probed = ref [] in
      let err_ok =
        Backends.with_backend_probe
          (fun candidate ->
            err_probed := candidate :: !err_probed;
            match candidate with
            | Backends.Metal ->
                raise
                @@ Ir.Backend_intf.Backend_unavailable
                     { backend = "metal"; detail = "scripted unavailable" }
            | Backends.Cuda ->
                if !broken then failwith "cuInit failed: scripted broken driver"
                else
                  raise
                  @@ Ir.Backend_intf.Backend_unavailable
                       { backend = "cuda"; detail = "scripted unavailable" }
            | Backends.Hip ->
                raise
                @@ Ir.Backend_intf.Backend_unavailable
                     { backend = "hip"; detail = "scripted unavailable" }
            | Backends.Cc | Backends.Multidev_cc -> ())
          (fun () ->
            let first_propagated =
              match Backends.get_backend () with
              | _ -> false
              | exception Failure msg -> String.is_substring msg ~substring:"scripted broken driver"
            in
            let probed_first = List.rev !err_probed in
            err_probed := [];
            let second_propagated =
              match Context.auto () with
              | ctx ->
                  Context.release ctx;
                  false
              | exception Failure msg -> String.is_substring msg ~substring:"scripted broken driver"
            in
            let probed_second = List.rev !err_probed in
            err_probed := [];
            broken := false;
            let recovered = Backends.get_backend () in
            let probed_recovered = List.rev !err_probed in
            let ctx = Context.auto () in
            let recovered_auto = Context.backend_name ctx in
            Context.release ctx;
            let cached_after_recovery = List.length !err_probed = 4 in
            first_propagated && second_propagated
            && List.equal Backends.equal_backend probed_first [ Backends.Metal; Backends.Cuda ]
            && List.equal Backends.equal_backend probed_second [ Backends.Metal; Backends.Cuda ]
            && Backends.equal_backend recovered Backends.Cc
            && String.equal recovered_auto "cc"
            && List.equal Backends.equal_backend probed_recovered probe_order
            && cached_after_recovery)
      in
      p "a non-Backend_unavailable probe failure propagates without advancing and is not cached"
        err_ok;
      (* Exhausting every candidate raises [Failure] naming them and is not cached. *)
      let allow_cc = ref false in
      let exhausted_ok =
        Backends.with_backend_probe
          (fun candidate ->
            if !allow_cc && Backends.equal_backend candidate Backends.Cc then ()
            else
              raise
              @@ Ir.Backend_intf.Backend_unavailable
                   { backend = Backends.backend_name candidate; detail = "scripted absent" })
          (fun () ->
            let failed_all =
              match Backends.get_backend () with
              | _ -> false
              | exception Failure msg ->
                  List.for_all [ "metal"; "cuda"; "hip"; "cc" ] ~f:(fun name ->
                      String.is_substring msg ~substring:name)
            in
            allow_cc := true;
            let recovered = Backends.equal_backend (Backends.get_backend ()) Backends.Cc in
            failed_all && recovered)
      in
      p "exhausting all probe candidates fails naming every candidate and is not cached"
        exhausted_ok)

let check_explicit_skips_probe () =
  let probe_calls = ref 0 in
  let counting_probe candidate =
    Int.incr probe_calls;
    match candidate with
    | Backends.Cc -> ()
    | _ ->
        raise
        @@ Ir.Backend_intf.Backend_unavailable
             { backend = Backends.backend_name candidate; detail = "scripted unavailable" }
  in
  Backends.with_backend_probe counting_probe (fun () ->
      let stated_cc_ok =
        Utils.with_stated_config
          [ ("backend", "cc") ]
          (fun () ->
            let b = Backends.get_backend () in
            let ctx = Context.auto () in
            let name = Context.backend_name ctx in
            Context.release ctx;
            Backends.equal_backend b Backends.Cc && String.equal name "cc" && !probe_calls = 0)
      in
      p "an explicit backend=cc runs no probe in get_backend () or Context.auto ()" stated_cc_ok;
      let explicit_arg_ok =
        Utils.with_stated_config
          [ ("backend", "") ]
          (fun () ->
            let b = Backends.get_backend ~backend_name:"cc" () in
            Backends.equal_backend b Backends.Cc && !probe_calls = 0)
      in
      p "an explicit ~backend_name:\"cc\" runs no probe even with backend unset" explicit_arg_ok)

let () =
  check_policy ();
  check_real_unset_on_gpu ();
  check_scripted_availability ();
  check_explicit_skips_probe ()
