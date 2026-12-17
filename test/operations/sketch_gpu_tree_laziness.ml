(* Pin that constructing a GPU matmul refinement tree without forcing its pipeline children keeps
   every pipeline lazy and evaluates no geometry menu (follow-up from lukstafi/ocannl-staging#2790,
   row G14 stage a).

   Verified both structurally ([Lazy.is_val]) and behaviourally by stating a malformed
   [autotune_pad_waste_max] around tree construction and fusion-level inspection (which must not
   evaluate [judge_pad_waste]), then forcing each pipeline's geometry level on a padded site to
   confirm that [autotune_pad_waste_max] IS evaluated once forced. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments
module Sspace = Ir.Schedule_space
module FD = Autotune.Family_decision
open Verdict.Claims

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let with_lowering ~name tensor =
  let captured = ref None in
  let root = Context.cpu () in
  let ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      root
      (named name (Train.forward tensor))
      Ir.Indexing.Empty
  in
  Context.release ctx;
  Context.release root;
  Option.value_exn ~here:[%here] !captured

let f32 = Ir.Backend_intf.Mma_f32

let gpu_full_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    mma =
      Some
        {
          Ir.Backend_intf.minimal_mma_capability with
          mma_tile = (8, 8, 8);
          mma_format_tiles = [ ((f32, f32, f32), (8, 8, 8)) ];
          mma_staged_layouts = [ ((f32, f32, f32), Ir.Backend_intf.Mma_swizzled_b128) ];
          mma_pipeline_depths = [ 2 ];
        };
  }

let find_child target children =
  List.find_map children ~f:(fun (d, child) -> if FD.equal d target then Some child else None)

let expect_unforced_child = function
  | Some (Sspace.Child sub) -> (true, not (Lazy.is_val sub), Some sub)
  | _ -> (false, false, None)

let raises_pad_waste_error f =
  match f () with
  | _ -> false
  | exception Utils.Invalid_config_value { key; _ } -> String.equal key "autotune_pad_waste_max"
  | exception _ -> false

(* Descend past an optional [batch] level to force the geometry-menu child underneath. *)
let force_to_geometry sub =
  match Lazy.force sub with
  | Sspace.Choice { level = "batch"; children } -> (
      match find_child (FD.Batch `Serial) children with
      | Some (Sspace.Child geom_sub) -> ignore (Lazy.force geom_sub : _)
      | _ -> failwith "expected live serial batch child")
  | _ -> ()

let check_tree ~tag opt =
  let with_bad_pad_waste f =
    Utils.with_stated_config [ ("autotune_pad_waste_max", "not-a-float") ] f
  in
  let tree =
    with_bad_pad_waste (fun () ->
        Option.value_exn ~here:[%here]
          (Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt))
  in
  let unfused_live, unfused_lazy, unfused_sub =
    match tree with
    | Sspace.Choice { level = "fusion"; children } ->
        expect_unforced_child (find_child (FD.Fusion `Unfused) children)
    | _ -> (false, false, None)
  in
  p
    (tag ^ ": fusion=unfused child is live and unforced at tree construction")
    (unfused_live && unfused_lazy);
  let bt_live, bt_lazy, bt_sub, mma_live, mma_lazy, mma_sub =
    with_bad_pad_waste (fun () ->
        match Lazy.force (Option.value_exn ~here:[%here] unfused_sub) with
        | Sspace.Choice { level = "pipeline"; children } ->
            let bt_live, bt_lazy, bt_sub =
              expect_unforced_child (find_child (FD.Pipeline `Blocktile) children)
            in
            let mma_live, mma_lazy, mma_sub =
              expect_unforced_child (find_child (FD.Pipeline `Tensorized) children)
            in
            (bt_live, bt_lazy, bt_sub, mma_live, mma_lazy, mma_sub)
        | _ -> (false, false, None, false, false, None))
  in
  p
    (tag ^ ": forcing fusion leaves Blocktile pipeline live and unforced without reading pad_waste")
    (bt_live && bt_lazy);
  p
    (tag ^ ": forcing fusion leaves Tensorized pipeline live and unforced without reading pad_waste")
    (mma_live && mma_lazy);
  p
    (tag ^ ": forcing Blocktile pipeline evaluates geometry menu (reads autotune_pad_waste_max)")
    (with_bad_pad_waste (fun () ->
         raises_pad_waste_error (fun () ->
             force_to_geometry (Option.value_exn ~here:[%here] bt_sub))));
  p
    (tag ^ ": forcing Tensorized pipeline evaluates geometry menu (reads autotune_pad_waste_max)")
    (with_bad_pad_waste (fun () ->
         raises_pad_waste_error (fun () ->
             force_to_geometry (Option.value_exn ~here:[%here] mma_sub))));

  (* Control under valid config: both pipelines produce live leaves when forced. *)
  let valid_tree =
    Option.value_exn ~here:[%here]
      (Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt)
  in
  let leaves = Sspace.leaves valid_tree in
  p_exists (tag ^ ": valid tree yields GPU blocktile leaves when forced") leaves ~f:(fun leaf ->
      leaf.Autotune.sk_gpu && not leaf.Autotune.sk_mma);
  p_exists (tag ^ ": valid tree yields GPU tensorized leaves when forced") leaves ~f:(fun leaf ->
      leaf.Autotune.sk_gpu && leaf.Autotune.sk_mma)

let () =
  (* Unbatched padded f32 matmul (24x24x32): [judge_pad_waste] runs on both pipelines when
     forced. *)
  let m = 24 and n = 24 and k = 32 in
  let av =
    Array.init (m * k) ~f:(Ll_test.cycle_flat ~dims:[| m; k |] ~modulus:7 ~offset:1. ~stride:0.25)
  in
  let bv =
    Array.init (k * n) ~f:(Ll_test.cycle_flat ~dims:[| k; n |] ~modulus:5 ~offset:1. ~stride:0.25)
  in
  let a = TDSL.ndarray av ~label:[ "sgtl_a" ] ~input_dims:[ k ] ~output_dims:[ m ] () in
  let b = TDSL.ndarray bv ~label:[ "sgtl_b" ] ~input_dims:[ n ] ~output_dims:[ k ] () in
  let%op c = a * b in
  check_tree ~tag:"unbatched GPU matmul" (with_lowering ~name:"sgtl_mm" c);

  (* Batched padded f32 matmul (batch=4, 24x24x32): exercises [with_batch_twins] above pipelines. *)
  let batch = 4 in
  let bav =
    Array.init
      (batch * m * k)
      ~f:(Ll_test.cycle_flat ~dims:[| batch; m; k |] ~modulus:7 ~offset:1. ~stride:0.25)
  in
  let bbv =
    Array.init
      (batch * k * n)
      ~f:(Ll_test.cycle_flat ~dims:[| batch; k; n |] ~modulus:5 ~offset:1. ~stride:0.25)
  in
  let ba =
    TDSL.ndarray bav ~label:[ "sgtl_ba" ] ~batch_dims:[ batch ] ~input_dims:[ k ] ~output_dims:[ m ]
      ()
  in
  let bb =
    TDSL.ndarray bbv ~label:[ "sgtl_bb" ] ~batch_dims:[ batch ] ~input_dims:[ n ] ~output_dims:[ k ]
      ()
  in
  let%op bc = ba * bb in
  check_tree ~tag:"batched GPU matmul" (with_lowering ~name:"sgtl_bmm" bc)
