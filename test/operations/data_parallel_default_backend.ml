(* gh-ocannl-2801: [Parallel.data_parallel] without [~backend_name] follows [Backends.get_backend],
   which runs the same process-cached probe as [Context.auto] when [backend] is unset. Verify: -
   [data_parallel] works on the configured backend (including multiple shards on a single GPU,
   mapping shard i to ordinal i mod num_devices, pinned to ordinal 0 on Metal); - with [backend]
   unset and a cold probe cache, [data_parallel] invokes the shared probe and shares its cached
   answer with [Context.auto] and [Backends.get_backend]; - under a GPU batch (where the test
   harness holds a GPU slot and width cap), [data_parallel] with [backend] unset runs on the probed
   GPU backend; - an explicitly selected unlinked backend surfaces [Backend_unavailable] rather than
   failing in [i % 0]. *)

open Base

(* Read the batch's configured backend before opening [Ocannl] so [Verdict.leg] is gated directly on
   the configuration without touching any GPU driver in a [cc] batch. Also gate out the real-driver
   unset-backend leg whenever an earlier GPU candidate in [Metal; Cuda; Hip] is linked on this host
   (via driver-free [Context.host_capabilities]), so a HIP batch on a mixed CUDA+HIP host never
   enters [Cu.init] or executes on CUDA outside its declared backend set. *)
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

open Ocannl
open Operation.DSL_modules
open Verdict.Claims
module IDX = Train.IDX
module Backends = Context.Backends

let probe_order = [ Backends.Metal; Backends.Cuda; Backends.Hip; Backends.Cc ]

let make_batch label rows =
  let open Bigarray in
  let n = List.length rows in
  let width = Array.length (List.hd_exn rows) in
  let ga = Genarray.create Float32 c_layout [| n; width |] in
  List.iteri rows ~f:(fun i row -> Array.iteri row ~f:(fun j v -> Genarray.set ga [| i; j |] v));
  let nd = Ir.Ndarray.as_array Ir.Ops.Single ga in
  TDSL.rebatch ~l:label nd ()

let inputs () = make_batch "inputs" [ [| 1. |]; [| 2. |]; [| 3. |]; [| 4. |] ]
let targets () = make_batch "targets" [ [| 2. |]; [| 4. |]; [| 6. |]; [| 8. |] ]

let run_step ?backend_name ~n_shards () =
  Tensor.unsafe_reinitialize ();
  Utils.settings.fixed_state_for_init <- Some 1;
  let learning_rate = NTDSL.param ~value:0.05 "lr" () in
  let loss_of x y =
    let w = TDSL.param ~values:[| 0.5 |] "w" ~output_dims:[ 1 ] () in
    [%op (((w *. x) - y) *. ((w *. x) - y)) ++ "...|... => |->0"]
  in
  Parallel.data_parallel ?backend_name ~reduction:Parallel.Sum ~n_shards ~bindings:IDX.empty
    ~learning_rate ~inputs:(inputs ()) ~targets:(targets ()) ~loss_of
    ~f:(fun h ->
      h.Parallel.step ();
      h.Parallel.sync_params_to_host ();
      Array.concat_map h.Parallel.owner_params ~f:(fun p -> h.Parallel.read_values p))
    ()

(* Pick a GPU backend whose library is not linked on this host using the driver-free
   [Context.host_capabilities] record, so this check never touches a real GPU driver during a [cc]
   batch. Metal is macOS-only while CUDA/HIP are absent on macOS, so at least one GPU backend is
   unlinked on every host. *)
let unlinked_gpu_backend () =
  let caps = Context.host_capabilities () in
  let has_prefix prefix = List.exists caps ~f:(fun (k, _) -> String.is_prefix k ~prefix) in
  List.find
    [ (Backends.Metal, "metal_"); (Backends.Cuda, "cuda_"); (Backends.Hip, "hip_") ]
    ~f:(fun (_, prefix) -> not (has_prefix prefix))
  |> Option.map ~f:fst

let pool_id_of (b : Backends.backend) : int =
  let (module B) = Backends.backend_module b in
  (B.get_device ~ordinal:0).Ir.Backend_intf.next_pool_id

let () =
  let configured = Backends.get_backend () in
  let (module B_cfg) = Backends.backend_module configured in
  let n_dev_cfg = B_cfg.num_devices () in
  let cfg_pools_before = pool_id_of configured in
  let p1 = run_step ~n_shards:1 () in
  let p2 = run_step ~n_shards:2 () in
  let cfg_pools_after = pool_id_of configured in
  let expected_w = 5.0 in
  Stdio.eprintf
    "configured data_parallel (not part of the golden): backend=%s num_devices=%d pools=%d->%d \
     w1=%g w2=%g\n\
     %!"
    configured_name n_dev_cfg cfg_pools_before cfg_pools_after p1.(0) p2.(0);
  p "configured data_parallel allocates and executes on the configured backend device"
    (cfg_pools_after > cfg_pools_before);
  p "configured data_parallel 1-shard step lands on closed-form 5.0 (within 1e-4)"
    (Array.length p1 = 1 && Float.(abs (p1.(0) - expected_w) < 1e-4));
  p "configured data_parallel 2-shard step lands on closed-form 5.0 (within 1e-4)"
    (Array.length p2 = 1 && Float.(abs (p2.(0) - expected_w) < 1e-4));
  p_close "configured data_parallel 2-shard parity with 1-shard baseline" p1 p2 ~tol:(fun _ -> 1e-4);
  (* Cold-cache scripted probe: prove [Parallel.data_parallel] itself invokes the shared probe and
     seeds the cache read by [Context.auto] and [Backends.get_backend], without opening any GPU
     driver in a [cc] batch. *)
  Utils.with_stated_config
    [ ("backend", "") ]
    (fun () ->
      let probed = ref [] in
      let cc_only_probe candidate =
        probed := candidate :: !probed;
        match candidate with
        | Backends.Cc -> ()
        | _ ->
            raise
            @@ Ir.Backend_intf.Backend_unavailable
                 { backend = Backends.backend_name candidate; detail = "scripted unavailable" }
      in
      let shared_probe_ok, w_scripted =
        Backends.with_backend_probe cc_only_probe (fun () ->
            let w = run_step ~n_shards:2 () in
            let after_dp = List.rev !probed in
            let ctx = Context.auto () in
            let auto_name = Context.backend_name ctx in
            Context.release ctx;
            let b = Backends.get_backend () in
            let count_after = List.length !probed in
            let ok =
              List.equal Backends.equal_backend after_dp probe_order
              && count_after = 4 && String.equal auto_name "cc"
              && Backends.equal_backend b Backends.Cc
            in
            (ok, w))
      in
      p "unset data_parallel invokes the shared probe and populates the cache for Context.auto"
        shared_probe_ok;
      p "unset data_parallel under scripted cc probe lands on closed-form 5.0 (within 1e-4)"
        (Array.length w_scripted = 1 && Float.(abs (w_scripted.(0) - expected_w) < 1e-4));
      let probe_failure_propagates =
        Backends.with_backend_probe
          (fun _ -> failwith "scripted probe failure")
          (fun () ->
            match run_step ~n_shards:2 () with
            | _ -> false
            | exception Failure msg -> String.is_substring msg ~substring:"scripted probe failure")
      in
      p "unset data_parallel propagates a non-Backend_unavailable probe failure"
        probe_failure_propagates);
  (* Real-GPU unset-key leg: only runs under a GPU batch where the harness holds a GPU slot and
     width cap and no earlier GPU candidate is linked outside the batch. Brackets [run_step] with
     ordinal-0 [next_pool_id] on both the probed GPU and [Cc] so a regression that consults
     [get_backend] but substitutes [Cc] fails loudly. *)
  let real_gpu_unset =
    lazy
      (Utils.with_stated_config
         [ ("backend", "") ]
         (fun () ->
           let probed = Backends.get_backend () in
           let ctx = Context.auto () in
           let auto_name = Context.backend_name ctx in
           Context.release ctx;
           let (module B_probed) = Backends.backend_module probed in
           let n_dev_probed = B_probed.num_devices () in
           let gpu_pools_before = pool_id_of probed in
           let cc_pools_before = pool_id_of Backends.Cc in
           let p_unset = run_step ~n_shards:2 () in
           let gpu_pools_after = pool_id_of probed in
           let cc_pools_after = pool_id_of Backends.Cc in
           Stdio.eprintf
             "unset data_parallel (not part of the golden): get_backend=%s auto=%s num_devices=%d \
              gpu_pools=%d->%d cc_pools=%d->%d w=%g\n\
              %!"
             (Backends.backend_name probed) auto_name n_dev_probed gpu_pools_before gpu_pools_after
             cc_pools_before cc_pools_after p_unset.(0);
           let ran_on_probed_gpu =
             gpu_pools_after > gpu_pools_before && cc_pools_after = cc_pools_before
           in
           (probed, auto_name, p_unset, ran_on_probed_gpu)))
  in
  Verdict.in_leg ~leg:gpu_leg
    "with backend unset on a GPU host, get_backend () and Context.auto () agree on a GPU backend"
    (fun label ->
      let probed, auto_name, _, _ = Lazy.force real_gpu_unset in
      p label
        (String.equal (Backends.backend_name probed) auto_name
        && Ir.Backend_intf.binds_hardware_grid (Backends.backend_facts probed)));
  Verdict.in_leg ~leg:gpu_leg
    "with backend unset on a GPU host, 2-shard data_parallel allocates and executes on the probed \
     GPU device" (fun label ->
      let _, _, _, ran_on_probed_gpu = Lazy.force real_gpu_unset in
      p label ran_on_probed_gpu);
  Verdict.in_leg ~leg:gpu_leg
    "with backend unset on a GPU host, 2-shard data_parallel lands on closed-form 5.0 (within 1e-4)"
    (fun label ->
      let _, _, p_unset, _ = Lazy.force real_gpu_unset in
      p label (Array.length p_unset = 1 && Float.(abs (p_unset.(0) - expected_w) < 1e-4)));
  let absent_ok =
    match unlinked_gpu_backend () with
    | None -> false
    | Some b -> (
        let name = Backends.backend_name b in
        match run_step ~backend_name:name ~n_shards:2 () with
        | _ -> false
        | exception Ir.Backend_intf.Backend_unavailable { backend; _ } -> String.equal backend name)
  in
  p "data_parallel on an unavailable explicit backend raises Backend_unavailable" absent_ok
