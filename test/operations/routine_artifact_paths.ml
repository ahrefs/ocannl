(* gh-ocannl-1307, gh-ocannl-2549: the same long labels appear in the routine and its source, while
   all writers and readers of build_files/<exe>/ routine artifacts share one constructor that keeps
   the routine name, suffix and extension separate so split (.partN) artifacts near or past the
   64-byte stem limit match across every backend. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module CC = Ir.Compile_cost
module Generated = Test_utils.Generated
module Sched = Ir.Schedule

(* Pin kernel-code-cache settings before the first Context/backend call forces each backend's
   process-lifetime capacity lazy (build-and-test.md#process-lifetime-settings), so ambient
   OCANNL_*_KERNEL_CACHE_MIB=0, OCANNL_OUTPUT_DLLS_IN_BUILD_DIRECTORY=true or OCANNL_LOG_LEVEL>1
   cannot bypass kernel reuse and suppress the split (.part0) compile tested below. *)
let () =
  List.iter
    [
      ("cc_kernel_cache_mib", "256");
      ("cuda_kernel_cache_mib", "64");
      ("hip_kernel_cache_mib", "64");
      ("metal_kernel_cache_mib", "64");
      ("output_dlls_in_build_directory", "false");
    ]
    ~f:(fun (key, data) -> Utils.state_config ~key ~data);
  Utils.settings.log_level <- 0

let () =
  let ctx = Context.auto () in
  Generated.init ~backend_name:(Context.backend_name ctx);
  Utils.settings.output_debug_files_in_build_directory <- true;
  let first = "gh1307_" ^ String.make 300 'k' ^ "_first" in
  let second = "gh1307_" ^ String.make 700 'k' ^ "_second" in
  let names = [ first; second ] in
  let artifacts =
    [
      ("", Generated.extension ());
      ("", ".cd");
      ("", ".ll");
      ("-unoptimized", ".ll");
      ("-debug", ".cd");
    ]
  in
  p_all "long labels of different lengths have distinct artifact paths of equal length" artifacts
    ~f:(fun (suffix, ext) ->
      let first_path = Generated.path ~suffix ~ext first
      and second_path = Generated.path ~suffix ~ext second in
      let old_path =
        Stdlib.Filename.concat (Stdlib.Filename.dirname first_path) (first ^ suffix ^ ext)
      in
      let exceeds_max_path path =
        Option.is_some (Utils.Atomic_file.windows_path_length_note ~win32:true path)
      in
      exceeds_max_path old_path
      && String.length (Stdlib.Filename.basename first_path)
         <= Utils.library_kernel_name_limit + String.length suffix + String.length ext
      && String.length first_path = String.length second_path
      && not (String.equal first_path second_path));
  let copied_stem = Stdlib.Filename.basename (Generated.path ~ext:"" first) in
  p "a routine named after a shortened stem has its own lowering path"
    (not (String.equal (Generated.path ~ext:".ll" copied_stem) (Generated.path ~ext:".ll" first)));
  let ctx =
    List.foldi names ~init:ctx ~f:(fun i ctx name ->
        let scale = Float.of_int (i + 2) in
        let x = TDSL.range 16 in
        let multiplier = TDSL.number scale in
        let%op y = (multiplier *. x) + 1. in
        Train.set_materialized y.value;
        let comp = Train.forward y in
        let comp = { comp with Ir.Assignments.asgns = Block_comment (name, comp.asgns) } in
        let ctx, routine = Train.to_routine ctx ~output_cd_file:true Ir.Indexing.Empty comp in
        let ctx = Context.run ctx routine in
        p "the routine retains its full label" (String.equal routine.Context.name name);
        p_alli "the long-named routine computes its expected values"
          (Array.to_list (Context.get_values ctx y.value))
          ~min:16
          ~f:(fun i value -> Float.equal value ((scale *. Float.of_int i) +. 1.));
        ctx)
  in
  p_all "both generated sources retain their own full routine symbol" names ~f:(fun name ->
      String.is_substring (Generated.read name) ~substring:("void " ^ name ^ "("));
  p_all "both routines have all their lowering artifacts"
    (List.cartesian_product names [ ("", ".cd"); ("", ".ll"); ("-unoptimized", ".ll") ])
    ~f:(fun (name, (suffix, ext)) -> not (String.is_empty (Generated.read ~suffix ~ext name)));
  p_all "both optional training dumps retain their full labels" names ~f:(fun name ->
      String.is_substring (Generated.read ~suffix:"-debug" ~ext:".cd" name) ~substring:name);
  (* gh-ocannl-2549: split (.part0) artifacts for a batch label right at the 64-byte stem limit
     (unshortened as a stem, shortened if .part0 is attached before routine_artifact_stem) and one
     just past the limit (both shortened, to different digests if .part0 is attached too early). *)
  let seg_tag = "__seg" in
  let make_label ~target_batch_len ~tag =
    let target_routine_len = target_batch_len - String.length seg_tag in
    let pad = target_routine_len - String.length "gh2549_" - String.length tag in
    "gh2549_" ^ String.make pad 'k' ^ tag
  in
  let near_routine = make_label ~target_batch_len:Utils.library_kernel_name_limit ~tag:"_near" in
  let over_routine =
    make_label ~target_batch_len:(Utils.library_kernel_name_limit + 7) ~tag:"_over"
  in
  let split_routines = [ ("near-limit", near_routine); ("over-limit", over_routine) ] in
  let near_batch = near_routine ^ seg_tag and over_batch = over_routine ^ seg_tag in
  p "the near-limit batch label sits at the stem limit while .part0 crosses it"
    (String.length near_batch = Utils.library_kernel_name_limit
    && String.length (near_batch ^ ".part0") > Utils.library_kernel_name_limit
    && String.equal
         (Stdlib.Filename.basename (Generated.path ~suffix:".part0" near_batch))
         (near_batch ^ ".part0" ^ Generated.extension ()));
  p_all "separating .part0 from the routine name preserves the unsuffixed stem"
    [ near_batch; over_batch ] ~f:(fun batch ->
      let ext = Generated.extension () in
      let whole_basename = Stdlib.Filename.basename (Generated.path batch) in
      let split_path = Generated.path ~suffix:".part0" batch in
      let split_basename = Stdlib.Filename.basename split_path in
      let misordered_path = Generated.path (batch ^ ".part0") in
      let expected_from_whole =
        Option.map (String.chop_suffix whole_basename ~suffix:ext) ~f:(fun stem ->
            stem ^ ".part0" ^ ext)
      in
      Option.equal String.equal expected_from_whole (Some split_basename)
      && String.equal split_basename
           (Utils.routine_artifact_name ~suffix:".part0" ~extension:ext batch)
      && String.length split_basename
         <= Utils.library_kernel_name_limit + String.length ".part0" + String.length ext
      && not (String.equal split_path misordered_path));
  let n = 4 in
  let av =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:1. ~stride:1.)
  in
  let bv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:2. ~stride:1.)
  in
  let expected ~bias =
    let d idx = av.(idx) +. bv.(idx) in
    Array.init (n * n) ~f:(fun idx ->
        let i = idx / n and j = idx % n in
        (d ((i * n) + j) *. d ((j * n) + i)) +. bias)
  in
  let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts ctx) in
  let limits = Context.hardware_limits ctx in
  let fission_transform opt =
    let preset o =
      if is_gpu then Sched.default_gpu ~min_parallel:1 ~limits o
      else Sched.default_cpu ~min_work:0 o
    in
    let zero_sched tns = if is_gpu then Sched.zero_expansion ~limits tns else [] in
    List.map (Sched.fission_scheduled ~preset ~zero_sched ~static_indices:[] opt)
      ~f:(fun (_, _, _, post) -> post)
  in
  let compile_chain ctx ~routine_name ~bias =
    let a = TDSL.ndarray av ~label:[ "a" ] ~output_dims:[ n; n ] () in
    let b = TDSL.ndarray bv ~label:[ "b" ] ~output_dims:[ n; n ] () in
    let%op d = a + b in
    Train.set_materialized d.Tensor.value;
    let%op e = (d *. (d ++ "ij=>ji")) + !.bias in
    Train.set_materialized e.Tensor.value;
    let comp = Train.forward e in
    let comp = { comp with Ir.Assignments.asgns = Block_comment (routine_name, comp.asgns) } in
    let (ctx, routine), cost =
      CC.with_census (fun () ->
          Context.compile ~lowered_transform:fission_transform ctx comp Ir.Indexing.Empty)
    in
    let ctx = Context.run ctx routine in
    (ctx, Context.get_values ctx e.Tensor.value, cost)
  in
  let split_exts =
    match Generated.extension () with
    | ".cu" -> [ ".cu"; ".ptx"; ".cu_log" ]
    | ".hip" -> [ ".hip"; ".hsaco"; ".hip_log" ]
    | ext -> [ ext ]
  in
  ignore
    (List.fold split_routines ~init:ctx ~f:(fun ctx (tag, routine_name) ->
         let batch = routine_name ^ seg_tag in
         let seg0 = routine_name ^ "__seg0" and seg1 = routine_name ^ "__seg1" in
         let ctx, values1, c1 = compile_chain ctx ~routine_name ~bias:2. in
         Generated.arm batch;
         List.iter split_exts ~f:(fun ext -> Generated.arm ~suffix:".part0" ~ext batch);
         let ctx, values2, c2 = compile_chain ctx ~routine_name ~bias:5. in
         case tag (fun () ->
             p
               (tag ^ ": split routine compiles both segments first then only the missed segment")
               (c1.kernels = 2 && c1.kernels_compiled = 2 && c2.kernels = 2
              && c2.kernels_compiled = 1);
             p_alli
               (tag ^ ": split routine computes expected values on both compiles")
               (Array.to_list values1 @ Array.to_list values2)
               ~min:(2 * n * n)
               ~f:(fun idx value ->
                 let exp =
                   if idx < n * n then (expected ~bias:2.).(idx)
                   else (expected ~bias:5.).(idx - (n * n))
                 in
                 Float.equal value exp);
             let full_source = Generated.read batch in
             let part_source = Generated.read ~suffix:".part0" batch in
             p
               (tag ^ ": full batch source retains both segment symbols")
               (String.is_substring full_source ~substring:("void " ^ seg0 ^ "(")
               && String.is_substring full_source ~substring:("void " ^ seg1 ^ "("));
             p
               (tag ^ ": split .part0 artifact retains only the missed segment symbol")
               (String.is_substring part_source ~substring:("void " ^ seg1 ^ "(")
               && not (String.is_substring part_source ~substring:("void " ^ seg0 ^ "(")));
             p
               (tag ^ ": no artifact was written at the misordered pre-attached .part0 path")
               (not (Stdlib.Sys.file_exists (Generated.path (batch ^ ".part0"))));
             p_all
               (tag ^ ": every backend .part0 artifact is readable through the shared constructor")
               split_exts ~f:(fun ext ->
                 not (String.is_empty (Generated.read ~suffix:".part0" ~ext batch))));
         ctx))
