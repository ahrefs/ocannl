(* gh-ocannl-2801: [Parallel.data_parallel] without [~backend_name] follows [Backends.get_backend],
   which now runs the same process-cached probe as [Context.auto] when [backend] is unset. Verify
   that [data_parallel] works on the configured backend (including multiple shards on a single GPU,
   mapping shard i to ordinal i mod num_devices) and with [backend] stated unset, and that an
   explicitly selected unavailable backend surfaces [Backend_unavailable] rather than failing in [i
   % 0]. *)

open Base
open Ocannl
open Operation.DSL_modules
open Verdict.Claims
module IDX = Train.IDX
module Backends = Context.Backends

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

let () =
  let configured = Backends.get_backend () in
  let (module B_cfg) = Backends.backend_module configured in
  let n_dev_cfg = B_cfg.num_devices () in
  let p1 = run_step ~n_shards:1 () in
  let p2 = run_step ~n_shards:2 () in
  let expected_w = 5.0 in
  Stdio.eprintf
    "configured data_parallel (not part of the golden): backend=%s num_devices=%d w1=%g w2=%g\n%!"
    (Backends.backend_name configured)
    n_dev_cfg p1.(0) p2.(0);
  p "configured data_parallel 1-shard step lands on closed-form 5.0 (within 1e-4)"
    (Array.length p1 = 1 && Float.(abs (p1.(0) - expected_w) < 1e-4));
  p "configured data_parallel 2-shard step lands on closed-form 5.0 (within 1e-4)"
    (Array.length p2 = 1 && Float.(abs (p2.(0) - expected_w) < 1e-4));
  p_close "configured data_parallel 2-shard parity with 1-shard baseline" p1 p2 ~tol:(fun _ -> 1e-4);
  (* State [backend] unset: [data_parallel] without [~backend_name] uses the probed default backend,
     agreeing with [Context.auto ()], and runs multiple shards on a single GPU when one is
     available. *)
  Utils.with_stated_config
    [ ("backend", "") ]
    (fun () ->
      let probed = Backends.get_backend () in
      let ctx = Context.auto () in
      let auto_name = Context.backend_name ctx in
      Context.release ctx;
      let (module B_probed) = Backends.backend_module probed in
      let n_dev_probed = B_probed.num_devices () in
      let p_unset = run_step ~n_shards:2 () in
      Stdio.eprintf
        "unset data_parallel (not part of the golden): get_backend=%s auto=%s num_devices=%d w=%g\n\
         %!"
        (Backends.backend_name probed) auto_name n_dev_probed p_unset.(0);
      p "with backend unset, get_backend () and Context.auto () agree before data_parallel"
        (String.equal (Backends.backend_name probed) auto_name);
      p "with backend unset, 2-shard data_parallel lands on closed-form 5.0 (within 1e-4)"
        (Array.length p_unset = 1 && Float.(abs (p_unset.(0) - expected_w) < 1e-4)));
  (* An unavailable explicit backend must raise [Backend_unavailable], never [Division_by_zero].
     Metal is macOS-only and CUDA/HIP are absent on macOS, so at least one GPU backend reports 0
     devices on every host. *)
  let absent =
    List.find [ Backends.Metal; Backends.Cuda; Backends.Hip ] ~f:(fun b ->
        let (module B) = Backends.backend_module b in
        match B.num_devices () with 0 -> true | _ -> false | exception _ -> false)
  in
  let absent_ok =
    match absent with
    | None -> false
    | Some b -> (
        let name = Backends.backend_name b in
        match run_step ~backend_name:name ~n_shards:2 () with
        | _ -> false
        | exception Ir.Backend_intf.Backend_unavailable { backend; _ } -> String.equal backend name)
  in
  p "data_parallel on an unavailable explicit backend raises Backend_unavailable" absent_ok
