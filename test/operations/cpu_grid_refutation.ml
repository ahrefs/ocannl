(* The CPU matmul family refutes every Grid shape exactly when the configuration renders Grid loops
   serially ([Sketch_families.cpu_grid_rendering_disabled]), reading the setting through the
   renderer's own parse ([C_syntax.explicit_parallel_grid]): [cc_parallel_grid=false], which the
   renderer takes as [none], refutes them, and an explicit pool mode with several chunks leaves them
   in the tree. The family has two kinds of Grid shape, each guarded on its own: the whole-triple
   form's row blocks ([Row_block n], [n > 0]) and the packed form's Grid packing shapes. Each kind
   is judged separately, by its decision path.

   The refutation is a lazy, so each configuration runs in a fresh child of this executable, the
   setting on its command line (docs/agent-notes/build-and-test.md, process-lifetime settings), with
   the launch floor pinned off ([cc_grid_min_updates=0]) so no ambient floor refutes the fixture's
   Grid shapes for want of work. The host's pool mode is read in a fresh child under
   [cc_parallel_grid=auto], whatever the ambient setting. The fixture child lowers the 64x64x64 f32
   matmul of [sketch_family_tree] and prints, per kind, how many leaves remain and whether a
   [Refuted] branch of that kind carries the serial-rendering witness, for the parent to judge. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Sspace = Ir.Schedule_space
module FD = Autotune.Family_decision

let child_flag = "--grid-refutation-child"
let host_mode_flag = "--grid-refutation-host-mode"
let witness_prefix = "cc_parallel_grid=none:"

(* The Grid kind a decision path commits to, by its data. *)
let grid_kind (path : FD.path) =
  let has d = List.exists path ~f:(fun (_, d') -> FD.equal d d') in
  let row_block =
    List.exists path ~f:(fun (_, d) -> match d with FD.Row_block n -> n > 0 | _ -> false)
  in
  let grid_packing =
    List.exists path ~f:(fun (_, d) ->
        match d with
        | FD.Packing_shape (`Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid) ->
            true
        | _ -> false)
  in
  if has (FD.Tensorized_form `Whole_triple) && row_block then Some `Whole_triple
  else if has (FD.Tensorized_form `Packed) && grid_packing then Some `Packed
  else None

let cpu_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    simd_vector = { Ir.Vector_file.bytes = 32; registers = 16 };
  }

let child () =
  let nn = 64 in
  let av =
    NTDSL.init ~mutable_:true ~l:"av" ~prec:Ir.Ops.single ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:13 ~offset:(-6.) ~stride:0.25)
      ()
  in
  let bvv =
    Array.init (nn * nn)
      ~f:(Ll_test.cycle_flat ~dims:[| nn; nn |] ~modulus:17 ~offset:(-8.) ~stride:0.125)
  in
  let bv = TDSL.ndarray bvv ~label:[ "bv" ] ~output_dims:[ nn; nn ] () in
  let%op mm = av +* "ik;kj=>ij" bv in
  let captured = ref None in
  let _ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.cpu ()) (Train.forward mm) Ir.Indexing.Empty
  in
  let opt = Option.value_exn ~here:[%here] !captured in
  match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt with
  | None -> Stdio.printf "no site\n"
  | Some tree ->
      let paths = Sspace.enumerate tree and refuted = Sspace.refutations tree in
      let report kind =
        let leaves =
          List.count paths ~f:(fun (path, _) ->
              Option.equal Poly.equal (grid_kind path) (Some kind))
        in
        let witnessed =
          List.exists refuted ~f:(fun (path, w) ->
              Option.equal Poly.equal (grid_kind path) (Some kind)
              && String.is_prefix w ~prefix:witness_prefix)
        in
        Printf.sprintf "%d %s" leaves (if witnessed then "witnessed" else "unwitnessed")
      in
      Stdio.printf "%s %s\n" (report `Whole_triple) (report `Packed)

(* The child's readings per Grid kind, whole-triple then packed, or [None] when it printed something
   else. *)
let run_child settings =
  let ((_, out, _) as result) =
    Fresh_process.run (child_flag :: "--ocannl_cc_grid_min_updates=0" :: settings)
  in
  let reading leaves witness =
    match (Int.of_string_opt leaves, witness) with
    | Some n, "witnessed" -> Some (n, true)
    | Some n, "unwitnessed" -> Some (n, false)
    | _ -> None
  in
  match String.split (String.strip out) ~on:' ' with
  | [ wl; ww; pl; pw ] -> (
      match (reading wl ww, reading pl pw) with
      | Some whole, Some packed -> Some (whole, packed)
      | _ ->
          Fresh_process.report ~label:"cpu_grid_refutation child" result;
          None)
  | _ ->
      Fresh_process.report ~label:"cpu_grid_refutation child" result;
      None

(* The pool mode this host renders under [auto], read in a fresh child so no ambient setting answers
   for it; [None] unless the child exited 0 with a recognized mode. Only a probe that succeeded and
   answered [none] may close the pool-mode leg: a failed probe is a failure, not a host without a
   runtime. *)
let host_mode () =
  let result = Fresh_process.run [ host_mode_flag; "--ocannl_cc_parallel_grid=auto" ] in
  match result with
  | Unix.WEXITED 0, out, _ -> (
      match String.strip out with
      | ("openmp" | "dispatch" | "none") as mode -> Some mode
      | _ ->
          Fresh_process.report ~label:"cpu_grid_refutation host-mode child" result;
          None)
  | _ ->
      Fresh_process.report ~label:"cpu_grid_refutation host-mode child" result;
      None

let parent () =
  let disabled = run_child [ "--ocannl_cc_parallel_grid=false" ] in
  let refuted (n, witnessed) = n = 0 && witnessed in
  p "cc_parallel_grid=false refutes every whole-triple row block, with the serial-rendering witness"
    (Option.exists disabled ~f:(fun (whole, _) -> refuted whole));
  p "cc_parallel_grid=false refutes every packed Grid shape, with the serial-rendering witness"
    (Option.exists disabled ~f:(fun (_, packed) -> refuted packed));
  let probed = host_mode () in
  p "the host-mode probe exits 0 with a recognized parallel-Grid mode" (Option.is_some probed);
  (* A failed probe is that failure alone: no leg is built, so it records no skip. *)
  Option.iter probed ~f:(fun mode ->
      let leg =
        Verdict.leg ~aggregation:`Environment
          ~when_:(not (String.equal mode "none"))
          ~on:"a host with no parallel-Grid runtime" ()
      in
      let available (n, witnessed) = n > 0 && not witnessed in
      let pooled =
        lazy (run_child [ "--ocannl_cc_parallel_grid=" ^ mode; "--ocannl_cc_parallel_chunks=4" ])
      in
      in_leg ~leg "an explicit pool mode with 4 chunks keeps whole-triple row blocks, unwitnessed"
        (fun label ->
          p label (Option.exists (Lazy.force pooled) ~f:(fun (whole, _) -> available whole)));
      in_leg ~leg "an explicit pool mode with 4 chunks keeps packed Grid shapes, unwitnessed"
        (fun label ->
          p label (Option.exists (Lazy.force pooled) ~f:(fun (_, packed) -> available packed))))

let () =
  let argv = Sys.get_argv () in
  if Array.mem argv child_flag ~equal:String.equal then child ()
  else if Array.mem argv host_mode_flag ~equal:String.equal then
    Stdio.print_endline
      (Option.value ~default:"none"
         (List.Assoc.find
            (Context.Cc_backend.host_capabilities ())
            "parallel_grid" ~equal:String.equal))
  else parent ()
