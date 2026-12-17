(* Pin that lifting only {!Autotune.No_prefetch_iteration} on a padded single-K-block narrow-dtype
   GPU MMA matmul leaves the depth-2 twin excluded under {!Autotune.Async_element_width}, and that
   lifting both policies admits the depth-2 twin as a live leaf (follow-up from
   lukstafi/ocannl-staging#2790, row G14 stage a). *)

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

let f16 = Ir.Backend_intf.Mma_f16
let f32 = Ir.Backend_intf.Mma_f32

let gpu_fp16_pipelined_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    mma =
      Some
        {
          Ir.Backend_intf.minimal_mma_capability with
          mma_tile = (8, 8, 8);
          mma_format_tiles = [ ((f16, f16, f32), (8, 8, 8)); ((f16, f16, f16), (8, 8, 8)) ];
          (* Advertise both wide accumulation scopes so the synthetic capability remains valid under
             [OCANNL_FP16_ARITHMETIC=false] (uniform-f16 destination) regardless of the ambient fp16
             accumulation policy. *)
          mma_f16_wide_acc_scopes =
            [ Ir.Backend_intf.Mma_per_statement; Ir.Backend_intf.Mma_fragment_scope ];
          mma_pipeline_depths = [ 2 ];
        };
  }

let has_depth_2 path = List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Twin (`Depth 2)))
let path_equal a b = List.equal (fun (la, da) (lb, db) -> String.equal la lb && FD.equal da db) a b

let () =
  (* 24x24x16 fp16 matmul: - [a_prec = half] (2 bytes < 4) triggers [Async_element_width] on depth-2
     twins; - [bk = 16] has a single inner K block ([k = 16]) and [m = 24, n = 24] are padded under
     [bm = 16, bn = 16] / [bm = 32, bn = 16], triggering [No_prefetch_iteration] as the outer
     exclusion on the same depth-2 twins. *)
  let m = 24 and n = 24 and k = 16 in
  let av =
    Array.init (m * k) ~f:(Ll_test.cycle_flat ~dims:[| m; k |] ~modulus:7 ~offset:1. ~stride:0.25)
  in
  let bv =
    Array.init (k * n) ~f:(Ll_test.cycle_flat ~dims:[| k; n |] ~modulus:5 ~offset:1. ~stride:0.25)
  in
  let a =
    TDSL.ndarray ~prec:Ir.Ops.half av ~label:[ "sdtl_a" ] ~input_dims:[ k ] ~output_dims:[ m ] ()
  in
  let b =
    TDSL.ndarray ~prec:Ir.Ops.half bv ~label:[ "sdtl_b" ] ~input_dims:[ n ] ~output_dims:[ k ] ()
  in
  let%op c = a * b in
  let opt = with_lowering ~name:"sdtl_mm" c in
  let tree =
    Option.value_exn ~here:[%here]
      (Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_fp16_pipelined_limits opt)
  in

  let orig_exclusions = Sspace.exclusions_with_policy tree in
  let no_prefetch_depth2_paths =
    List.filter_map orig_exclusions ~f:(fun (path, policy, _) ->
        if Autotune.equal_exclusion_policy policy Autotune.No_prefetch_iteration && has_depth_2 path
        then Some path
        else None)
  in
  p "base tree excludes at least one depth-2 twin under No_prefetch_iteration"
    (not (List.is_empty no_prefetch_depth2_paths));
  p_none "base tree admits no depth-2 leaf" (Sspace.leaves tree) ~f:(fun leaf ->
      leaf.Autotune.sk_depth = 2);

  let lifted_no_prefetch =
    Sspace.lift_where ~f:(Autotune.equal_exclusion_policy Autotune.No_prefetch_iteration) tree
  in
  let after_lift_exclusions = Sspace.exclusions_with_policy lifted_no_prefetch in
  p_none "lifting No_prefetch_iteration removes all No_prefetch_iteration exclusions"
    after_lift_exclusions ~f:(fun (_, policy, _) ->
      Autotune.equal_exclusion_policy policy Autotune.No_prefetch_iteration);
  p_none "lifting only No_prefetch_iteration still admits no depth-2 leaf"
    (Sspace.leaves lifted_no_prefetch) ~f:(fun leaf -> leaf.Autotune.sk_depth = 2);
  let async_width_paths =
    List.filter_map after_lift_exclusions ~f:(fun (path, policy, _) ->
        if Autotune.equal_exclusion_policy policy Autotune.Async_element_width then Some path
        else None)
  in
  p_all "every lifted No_prefetch_iteration depth-2 twin remains excluded under Async_element_width"
    no_prefetch_depth2_paths ~f:(fun path -> List.mem async_width_paths path ~equal:path_equal);

  let lifted_both =
    Sspace.lift_where
      ~f:(fun policy ->
        Autotune.equal_exclusion_policy policy Autotune.No_prefetch_iteration
        || Autotune.equal_exclusion_policy policy Autotune.Async_element_width)
      tree
  in
  p_exists "lifting both No_prefetch_iteration and Async_element_width admits a depth-2 leaf"
    (Sspace.leaves lifted_both) ~f:(fun leaf -> leaf.Autotune.sk_depth = 2)
