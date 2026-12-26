(* gh-ocannl-1661: a shared Stage partitions its copy across the workgroup axis its tile does not
   use, rather than restricting the copy to one representative thread of that axis.

   The staged matmul of schedule_smem_matmul ([mc = ma * mb], i and j split into Grid x Workgroup by
   [bm], k into Serial x Serial by [bk], both operands staged at k_o), at three geometries, one per
   way [Schedule.apply_stage] folds the unused axis (extent [w = bm]) into the copy's serial k loop
   (extent [e = bk]): - divide: [w] divides [e] (8 into 16): the loop runs [e / w] steps over [w * s
   + t], no guard; - drop: [e <= w] (8 against 16): the axis replaces the loop under [t < e]; -
   restrict: neither (24 against 16): one representative thread ([t == 0]) copies, as before.

   On GPU backends each kernel executes against the serial twin, its accumulator prefilled off the
   result so a dropped zero shows. Everywhere, the scheduled IR is read on the host
   ([Ll_test.captured_lowering]): which guards survive, and whether every tile store names both
   Workgroup loops -- each thread copying cells of its own. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Asgns = Ir.Assignments
open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let skipped = Verdict.skipped ~backend:backend_name
let has_shared = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)

let () =
  Utils.settings.output_debug_files_in_build_directory <- true;
  Test_utils.Generated.init ~backend_name

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let geometry ~tag ~n ~bm ~bk ~expect_guard ~partitioned =
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:17 ~offset:(-8.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ tag ^ "_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ tag ^ "_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  (* The serial twin: [i, j] sums [ma[i, k] * mb[k, j]] over k, on the host. *)
  let want =
    Array.init (n * n) ~f:(fun c ->
        let i = c / n and j = c % n in
        List.sum
          (module Float)
          (List.range 0 n)
          ~f:(fun k -> mav.((i * n) + k) *. mbv.((k * n) + j)))
  in
  p_exists (tag ^ ": the serial twin has a nonzero cell") (Array.to_list want) ~f:(fun x ->
      Float.(x <> 0.));
  let%op mc = ma * mb in
  let schedule (opt : LL.optimized) : Sched.schedule =
    let paths = Ll_test.nest_paths opt.LL.llc in
    let i, j, k =
      match List.find_exn paths ~f:(fun p -> List.length p = 3) with
      | [ i; j; k ] -> (i, j, k)
      | _ -> assert false
    in
    let ez, zsyms = Sched.expand_zero ~tn:mc.Tensor.value in
    let zi, zj = match zsyms with [ zi; zj ] -> (zi, zj) | _ -> assert false in
    let sp_zi, _, _ = Sched.split ~axis:zi ~factor:bm ~outer:LL.Grid ~inner:LL.Workgroup in
    let sp_zj, _, _ = Sched.split ~axis:zj ~factor:bm ~outer:LL.Grid ~inner:LL.Workgroup in
    let sp_i, _, i_i = Sched.split ~axis:i ~factor:bm ~outer:LL.Grid ~inner:LL.Workgroup in
    let sp_j, _, j_i = Sched.split ~axis:j ~factor:bm ~outer:LL.Grid ~inner:LL.Workgroup in
    let sp_k, _, k_i = Sched.split ~axis:k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
    let stage source tile_loops =
      Sched.Stage
        {
          source;
          tile_loops;
          shared = true;
          cooperative = None;
          hoisted = false;
          swizzle = None;
          pad_stride = None;
          pipeline_depth = 1;
          tile_prec = None;
        }
    in
    [
      ez;
      sp_zi;
      sp_zj;
      sp_i;
      sp_j;
      sp_k;
      stage ma.Tensor.value [ i_i; k_i ];
      stage mb.Tensor.value [ k_i; j_i ];
    ]
  in
  let comp = named ("scp_" ^ tag) (Train.forward mc) in
  let transform opt = Sched.apply (schedule opt) opt in
  let parity = tag ^ ": staged matmul matches the serial twin" in
  if has_shared then
    let ctx, routine =
      Context.compile
        ~lowered_transform:(fun o -> [ transform o ])
        (Context.auto ()) comp Ir.Indexing.Empty
    in
    let prefill = Array.init (n * n) ~f:(fun c -> Float.of_int (1000 + c)) in
    let ctx = Context.set_values ctx mc.Tensor.value prefill in
    let ctx = Context.run ctx routine in
    p_close parity (Context.get_values ctx mc.Tensor.value) want ~tol:(fun _ -> 1e-3)
  else skipped parity;
  let post = transform (Ll_test.captured_lowering ~name:("scp_capture_" ^ tag) comp) in
  let guards = ref [] in
  Ll_test.walk post.LL.llc ~on_if:(fun c -> guards := c :: !guards);
  let is_guard op = function LL.Binop (op', _, _) -> Ir.Ops.equal_binop op op' | _ -> false in
  let stores = Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc in
  (match expect_guard with
  | None -> p_empty (tag ^ ": no guard survives over the tile copies") ~over:stores !guards
  | Some (what, op) ->
      p (tag ^ ": exactly the two copies are guarded") (List.length !guards = 2);
      p_all (tag ^ ": each guard is " ^ what) !guards ~f:(is_guard op));
  p_all
    (tag
    ^
    if partitioned then ": every tile store is partitioned across both Workgroup loops"
    else ": every tile store sits under both Workgroup loops, indexed by one")
    stores
    ~f:(fun (n_wg, named_all) -> n_wg = 2 && Bool.equal named_all partitioned)

let () =
  geometry ~tag:"divide" ~n:32 ~bm:8 ~bk:16 ~expect_guard:None ~partitioned:true;
  geometry ~tag:"drop" ~n:32 ~bm:16 ~bk:8
    ~expect_guard:(Some ("the thread bound t < e", Ir.Ops.Cmplt))
    ~partitioned:true;
  geometry ~tag:"restrict" ~n:48 ~bm:16 ~bk:24
    ~expect_guard:(Some ("the representative t == 0", Ir.Ops.Cmpeq))
    ~partitioned:false

(* gh-ocannl-1842: helpers inspecting whether every read of a staged source maps hardware Workgroup
   slot 0 onto the source's minor axis with unit stride. *)
let unit_coeff_on sym = function
  | Ir.Indexing.Iterator s -> Ir.Indexing.equal_symbol sym s
  | Ir.Indexing.Affine { symbols; _ } ->
      List.exists symbols ~f:(fun (c, s) -> c = 1 && Ir.Indexing.equal_symbol sym s)
  | Ir.Indexing.Fixed_idx _ | Ir.Indexing.Sub_axis | Ir.Indexing.Concat _ -> false

let unit_on_src_minor_reads syms ~(source : Ir.Tnode.t) (post : LL.optimized) : bool list =
  LL.affine_accesses post.LL.llc
  |> List.filter_map ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) ->
      if (not a.a_write) && (not a.a_whole) && Ir.Tnode.equal a.a_tn source then
        let minor = Ir.Indexing.Index_vec.get a.a_map (Ir.Indexing.Index_vec.length a.a_map - 1) in
        Some (List.exists syms ~f:(fun s -> unit_coeff_on s minor))
      else None)

let wg_unit_on_src_minor_reads ?slot ~(source : Ir.Tnode.t) (post : LL.optimized) : bool list =
  let wg_syms =
    LL.hardware_axes post.LL.llc
    |> List.filter_map ~f:(fun a ->
        let slot_ok = match slot with None -> true | Some s -> Int.equal a.LL.ha_slot s in
        if Poly.equal a.LL.ha_kind `Workgroup && slot_ok then Some a.LL.ha_index else None)
  in
  unit_on_src_minor_reads wg_syms ~source post

let slot0_unit_on_src_minor_reads = wg_unit_on_src_minor_reads ~slot:0

let transposed_matmul_ref ~m ~n ~k mav mwv =
  Array.init (m * n) ~f:(fun c ->
      let i = c / n and j = c % n in
      List.sum
        (module Float)
        (List.range 0 k)
        ~f:(fun kk -> mav.((i * k) + kk) *. mwv.((j * k) + kk)))

(* Section 1 (gh-ocannl-1842): transposed-B matmul [d[i, j] += a[i, k] * w[j, k]]. Unpadded 32x32
   f32 shared tiles (128B row, multiple of 32B) must decline source-minor remapping on transposed
   [w] to avoid 8-way shared-store bank conflicts; 16-byte bank padding ([pad_stride = Some 36])
   unlocks it, keeps zero guards, emits [aligned(16)] on GPU, and matches the serial twin. *)
let () =
  let m = 64 and n = 64 and k = 32 in
  let mav =
    Array.init (m * k) ~f:(Ll_test.cycle_flat ~dims:[| m; k |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let mwv =
    Array.init (n * k) ~f:(Ll_test.cycle_flat ~dims:[| n; k |] ~modulus:17 ~offset:(-8.) ~stride:1.)
  in
  let want = transposed_matmul_ref ~m ~n ~k mav mwv in
  p_exists "trans: the serial twin has a nonzero cell" (Array.to_list want) ~f:(fun x ->
      Float.(x <> 0.));
  let run_trans ~tag ~pad_stride ~expect_w_slot0_minor ~check_gpu_align =
    let ma = TDSL.ndarray mav ~label:[ tag ^ "_a" ] ~output_dims:[ m; k ] () in
    let mw = TDSL.ndarray mwv ~label:[ tag ^ "_w" ] ~output_dims:[ n; k ] () in
    let%op md = ma +* "ik; jk => ij" mw in
    let schedule (opt : LL.optimized) : Sched.schedule =
      let paths = Ll_test.nest_paths opt.LL.llc in
      let i, j, kk =
        match List.find_exn paths ~f:(fun p -> List.length p = 3) with
        | [ i; j; kk ] -> (i, j, kk)
        | _ -> assert false
      in
      let ez, zsyms = Sched.expand_zero ~tn:md.Tensor.value in
      let zi, zj = match zsyms with [ zi; zj ] -> (zi, zj) | _ -> assert false in
      let sp_zi, _, zi_i = Sched.split ~axis:zi ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
      let sp_zi2, _, _ = Sched.split ~axis:zi_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
      let sp_zj, _, zj_i = Sched.split ~axis:zj ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
      let sp_zj2, _, _ = Sched.split ~axis:zj_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
      let sp_i, _, i_i = Sched.split ~axis:i ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
      let sp_i2, i_w, i_t = Sched.split ~axis:i_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
      let sp_j, j_o, j_i = Sched.split ~axis:j ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
      let sp_j2, j_w, j_t = Sched.split ~axis:j_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
      let sp_k, k_o, k_i = Sched.split ~axis:kk ~factor:32 ~outer:LL.Serial ~inner:LL.Serial in
      let sink s targets = List.map targets ~f:(fun t -> Sched.Swap { outer = s; inner = t }) in
      [ ez; sp_zi; sp_zi2; sp_zj; sp_zj2; sp_i; sp_i2; sp_j; sp_j2; sp_k ]
      @ sink i_t [ j_o; j_w; j_t; k_o; k_i ]
      @ sink j_t [ k_o; k_i ]
      @ [
          Sched.Stage
            {
              source = ma.Tensor.value;
              tile_loops = [ i_w; i_t; k_i ];
              shared = true;
              cooperative = None;
              hoisted = false;
              swizzle = None;
              pad_stride;
              pipeline_depth = 1;
              tile_prec = None;
            };
          Sched.Stage
            {
              source = mw.Tensor.value;
              tile_loops = [ k_i; j_w; j_t ];
              shared = true;
              cooperative = None;
              hoisted = false;
              swizzle = None;
              pad_stride;
              pipeline_depth = 1;
              tile_prec = None;
            };
          Sched.privatize ~accum_prec:Fn.id ~target:md.Tensor.value ~over:k_o;
        ]
    in
    let routine_name = "scp_" ^ tag in
    let comp = named routine_name (Train.forward md) in
    let transform opt = Sched.apply (schedule opt) opt in
    let post = transform (Ll_test.captured_lowering ~name:("scp_cap_" ^ tag) comp) in
    let stores = Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc in
    p_all ~min:2 (tag ^ ": every tile store is partitioned across both Workgroup loops") stores
      ~f:(fun (n_wg, named_all) -> n_wg = 2 && named_all);
    p_all ~min:1
      (tag ^ ": non-transposed A maps slot 0 with unit stride on its source minor axis")
      (slot0_unit_on_src_minor_reads ~source:ma.Tensor.value post)
      ~f:Fn.id;
    p_all ~min:1
      (tag
      ^
      if expect_w_slot0_minor then
        ": bank-padded transposed W maps slot 0 with unit stride on its source minor axis"
      else ": unpadded transposed W declines source-minor remapping")
      (slot0_unit_on_src_minor_reads ~source:mw.Tensor.value post)
      ~f:(fun unit_minor -> Bool.equal unit_minor expect_w_slot0_minor);
    let gpu_leg = Verdict.leg ~when_:has_shared ~on:backend_name () in
    let got =
      lazy
        (let ctx, routine =
           Context.compile ~name:routine_name
             ~lowered_transform:(fun o -> [ transform o ])
             (Context.auto ()) comp Ir.Indexing.Empty
         in
         let prefill = Array.init (m * n) ~f:(fun c -> Float.of_int (1000 + c)) in
         let ctx = Context.set_values ctx md.Tensor.value prefill in
         let ctx = Context.run ctx routine in
         Context.get_values ctx md.Tensor.value)
    in
    in_leg ~leg:gpu_leg (tag ^ ": executed output matches the serial twin") (fun label ->
        p_close label (Lazy.force got) want ~tol:(fun _ -> 1e-3));
    if check_gpu_align then
      in_leg ~leg:gpu_leg (tag ^ ": emitted padded shared tile carries aligned(16)") (fun label ->
          ignore (Lazy.force got : float array);
          Test_utils.Generated.assert_emits ~routine:routine_name
            ~contains:"__attribute__((aligned(16)))" label)
  in
  run_trans ~tag:"trans_unpadded" ~pad_stride:None ~expect_w_slot0_minor:false
    ~check_gpu_align:false;
  run_trans ~tag:"trans_padded" ~pad_stride:(Some 36) ~expect_w_slot0_minor:true
    ~check_gpu_align:true

(* Section 2 (gh-ocannl-1842): 64x64x8/4x4 scalar GPU sketch splits its 16x16 workgroup into a 3D
   (8, 2, 16) workgroup so slot 0 matches bk=8, eliminates idle-lane copy guards, pads both shared
   tiles by +16 bytes (12 and 68 f32), maps slot 0 with unit stride on k for both operands, and
   matches the serial twin on GPU. *)
let () =
  let m = 64 and n = 64 and k = 32 in
  let mav =
    Array.init (m * k) ~f:(Ll_test.cycle_flat ~dims:[| m; k |] ~modulus:11 ~offset:0. ~stride:0.25)
  in
  let mwv =
    Array.init (n * k)
      ~f:(Ll_test.cycle_flat ~dims:[| n; k |] ~modulus:13 ~offset:(-6.) ~stride:0.5)
  in
  let want = transposed_matmul_ref ~m ~n ~k mav mwv in
  let ma = TDSL.ndarray mav ~label:[ "wg3d_a" ] ~output_dims:[ m; k ] () in
  let mw = TDSL.ndarray mwv ~label:[ "wg3d_w" ] ~output_dims:[ n; k ] () in
  let%op md = ma +* "ik; jk => ij" mw in
  let routine_name = "scp_wg3d_64x64x8" in
  let comp = named routine_name (Train.forward md) in
  let base_opt = Ll_test.captured_lowering ~name:"scp_cap_wg3d" comp in
  let cuda_like =
    {
      Ir.Backend_intf.no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 49152;
      max_workgroup_dims = Some (1024, 1024, 64);
    }
  in
  let seeds = Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:cuda_like base_opt in
  let p_64 =
    List.find_exn seeds ~f:(fun (q : Autotune.sketch_params) ->
        q.sk_gpu && (not q.sk_mma) && (not q.sk_epilogue) && q.sk_bm = 64 && q.sk_bn = 64
        && q.sk_bk = 8 && q.sk_tm = 4 && q.sk_tn = 4)
  in
  let transform opt =
    let sched =
      Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:p_64 opt)
    in
    Sched.apply sched opt
  in
  let post = transform base_opt in
  let dims = LL.launch_dims post.LL.llc in
  p "wg3d: 64x64x8/4x4 launches a 3D (8, 2, 16) workgroup"
    (Array.equal Int.equal dims.LL.block [| 8; 2; 16 |]);
  let guards = ref [] in
  Ll_test.walk post.LL.llc ~on_if:(fun c -> guards := c :: !guards);
  let stores = Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc in
  p_empty "wg3d: no idle-lane guard survives over the tile copies" ~over:stores !guards;
  p_all ~min:2 "wg3d: every tile store is partitioned across all three Workgroup loops" stores
    ~f:(fun (n_wg, named_all) -> n_wg = 3 && named_all);
  p_all ~min:1 "wg3d: A maps slot 0 with unit stride on its source minor axis"
    (slot0_unit_on_src_minor_reads ~source:ma.Tensor.value post)
    ~f:Fn.id;
  p_all ~min:1 "wg3d: transposed W maps slot 0 with unit stride on its source minor axis"
    (slot0_unit_on_src_minor_reads ~source:mw.Tensor.value post)
    ~f:Fn.id;
  let tile_minors =
    Set.to_list post.LL.workgroup_shared
    |> List.map ~f:(fun tn ->
        let d = Ir.Tnode.dims_array tn in
        d.(Array.length d - 1))
    |> List.sort ~compare:Int.compare
  in
  p "wg3d: staged tiles carry +4 f32 bank-padded minor dims (12 and 68)"
    (List.equal Int.equal tile_minors [ 12; 68 ]);
  let gpu_leg = Verdict.leg ~when_:has_shared ~on:backend_name () in
  let got =
    lazy
      (let ctx, routine =
         Context.compile ~name:routine_name
           ~lowered_transform:(fun o -> [ transform o ])
           (Context.auto ()) comp Ir.Indexing.Empty
       in
       let prefill = Array.init (m * n) ~f:(fun c -> Float.of_int (1000 + c)) in
       let ctx = Context.set_values ctx md.Tensor.value prefill in
       let ctx = Context.run ctx routine in
       Context.get_values ctx md.Tensor.value)
  in
  in_leg ~leg:gpu_leg "wg3d: executed 64x64x8/4x4 matches the serial twin" (fun label ->
      p_close label (Lazy.force got) want ~tol:(fun _ -> 1e-3));
  in_leg ~leg:gpu_leg "wg3d: emitted padded shared tiles carry aligned(16)" (fun label ->
      ignore (Lazy.force got : float array);
      Test_utils.Generated.assert_emits ~routine:routine_name
        ~contains:"__attribute__((aligned(16)))" label)

(* Section 3 (gh-ocannl-1842): under a 32 KiB workgroup-memory cap, 64x64x64/4x4 f32 falls back to
   [sk_no_bank_pad = true] (32768 B, unpadded transposed W keeps base copy); under 48 KiB it keeps
   [sk_no_bank_pad = false] (34816 B, both operands map slot 0 with unit stride on K). *)
let () =
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let w = NTDSL.init ~l:"bp_wout" ~prec:Ir.Ops.single ~o:[ 64 ] ~i:[ 2; 32 ] ~f:cell () in
  let x = NTDSL.init ~l:"bp_xout" ~prec:Ir.Ops.single ~b:[ 2; 64 ] ~o:[ 2; 32 ] ~f:cell () in
  let%op d = w * x in
  Train.set_materialized d.Tensor.value;
  let base_opt = Ll_test.captured_lowering ~name:"scp_cap_bp_fallback" (Train.forward d) in
  let find_64 cap =
    let limits =
      {
        Ir.Backend_intf.no_hardware_limits with
        max_threads_per_workgroup = Some 1024;
        max_workgroup_memory_bytes = Some cap;
        max_workgroup_dims = Some (1024, 1024, 64);
      }
    in
    Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits base_opt
    |> List.find_exn ~f:(fun (q : Autotune.sketch_params) ->
        q.sk_gpu && (not q.sk_mma) && (not q.sk_epilogue) && q.sk_bm = 64 && q.sk_bn = 64
        && q.sk_bk = 64 && q.sk_tm = 4 && q.sk_tn = 4 && (not q.sk_batch_grid)
        && Poly.equal q.sk_coalesce (Some Autotune.Coalesce_contraction))
  in
  let p_32k = find_64 32768 and p_48k = find_64 49152 in
  p "fallback: 32 KiB cap sets sk_no_bank_pad on 64x64x64 f32" p_32k.sk_no_bank_pad;
  p "fallback: 48 KiB cap enables bank padding on 64x64x64 f32" (not p_48k.sk_no_bank_pad);
  let opt_32k =
    Sched.apply
      (Ir.Schedule.or_raise_transform
         (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:p_32k base_opt))
      base_opt
  and opt_48k =
    Sched.apply
      (Ir.Schedule.or_raise_transform
         (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:p_48k base_opt))
      base_opt
  in
  p "fallback: 32 KiB schedule fits in 32768 B"
    (Sched.workgroup_memory_bytes ~capabilities:Ir.Backend_intf.no_codegen_capabilities opt_32k
    = 32768);
  p "fallback: 48 KiB schedule allocates 34816 B padded tiles"
    (Sched.workgroup_memory_bytes ~capabilities:Ir.Backend_intf.no_codegen_capabilities opt_48k
    = 34816);
  p_none ~min:1 "fallback: 32 KiB unpadded transposed W declines source-minor remapping"
    (slot0_unit_on_src_minor_reads ~source:w.Tensor.value opt_32k)
    ~f:Fn.id;
  p_all ~min:1 "fallback: 48 KiB padded transposed W maps slot 0 with unit stride on K"
    (slot0_unit_on_src_minor_reads ~source:w.Tensor.value opt_48k)
    ~f:Fn.id

(* Section 4 (gh-ocannl-1842 local-review regression): when dense remapping is declined on an
   unpadded transposed tile and hardware slot 0 (width 16) is unused while the remaining serial copy
   loops are outer [k_i = 32] and inner [i_t = 4], slot 0 must divide the 32-element loop with zero
   idle-lane guards rather than dropping onto the 4-element loop under [t < 4]. *)
let () =
  let m = 64 and n = 64 and k = 32 in
  let mav =
    Array.init (m * k) ~f:(Ll_test.cycle_flat ~dims:[| m; k |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let mwv =
    Array.init (n * k) ~f:(Ll_test.cycle_flat ~dims:[| n; k |] ~modulus:17 ~offset:(-8.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "divfirst_a" ] ~output_dims:[ m; k ] () in
  let mw = TDSL.ndarray mwv ~label:[ "divfirst_w" ] ~output_dims:[ n; k ] () in
  let%op md = ma +* "ik; jk => ij" mw in
  let comp = named "scp_divfirst" (Train.forward md) in
  let base_opt = Ll_test.captured_lowering ~name:"scp_cap_divfirst" comp in
  let paths = Ll_test.nest_paths base_opt.LL.llc in
  let i, j, kk =
    match List.find_exn paths ~f:(fun p -> List.length p = 3) with
    | [ i; j; kk ] -> (i, j, kk)
    | _ -> assert false
  in
  let ez, zsyms = Sched.expand_zero ~tn:md.Tensor.value in
  let zi, zj = match zsyms with [ zi; zj ] -> (zi, zj) | _ -> assert false in
  let sp_zi, _, zi_i = Sched.split ~axis:zi ~factor:64 ~outer:LL.Grid ~inner:LL.Serial in
  let sp_zi2, _, _ = Sched.split ~axis:zi_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
  let sp_zj, _, zj_i = Sched.split ~axis:zj ~factor:64 ~outer:LL.Grid ~inner:LL.Serial in
  let sp_zj2, _, _ = Sched.split ~axis:zj_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
  let sp_i, _, i_i = Sched.split ~axis:i ~factor:64 ~outer:LL.Grid ~inner:LL.Serial in
  let sp_i2, i_w, i_t = Sched.split ~axis:i_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
  let sp_j, j_o, j_i = Sched.split ~axis:j ~factor:64 ~outer:LL.Grid ~inner:LL.Serial in
  let sp_j2, j_w, j_t = Sched.split ~axis:j_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
  let sp_k, k_o, k_i = Sched.split ~axis:kk ~factor:32 ~outer:LL.Serial ~inner:LL.Serial in
  let sink s targets = List.map targets ~f:(fun t -> Sched.Swap { outer = s; inner = t }) in
  let sched =
    [ ez; sp_zi; sp_zi2; sp_zj; sp_zj2; sp_i; sp_i2; sp_j; sp_j2; sp_k ]
    @ sink i_t [ j_o; j_w; j_t; k_o; k_i ]
    @ sink j_t [ k_o; k_i ]
    @ [
        (* Unpadded transposed tile of [ma]: [k_i=32] outer, [i_w=16; i_t=4] inner (minor dim 64 f32
           = 256B, multiple of 32B -> dense_copy declined). Unused slot 0 is [j_w=16]; serial copy
           loops are [k_i=32; i_t=4]. *)
        Sched.Stage
          {
            source = ma.Tensor.value;
            tile_loops = [ k_i; i_w; i_t ];
            shared = true;
            cooperative = None;
            hoisted = false;
            swizzle = None;
            pad_stride = None;
            pipeline_depth = 1;
            tile_prec = None;
          };
        Sched.privatize ~accum_prec:Fn.id ~target:md.Tensor.value ~over:k_o;
      ]
  in
  let post = Sched.apply sched base_opt in
  let guards = ref [] in
  Ll_test.walk post.LL.llc ~on_if:(fun c -> guards := c :: !guards);
  let stores = Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc in
  p_empty "divfirst: fallback slot 0 divides outer 32-trip loop with zero idle-lane guards"
    ~over:stores !guards;
  p_all ~min:1 "divfirst: tile store is partitioned across both Workgroup loops" stores
    ~f:(fun (n_wg, named_all) -> n_wg = 2 && named_all)

(* Section 5 (gh-ocannl-2518): occupancy-aware residency-floor sibling ([sk_no_bank_pad = true]
   beside the padded leaf) when +16 B bank padding drops an integer workgroups-per-MP tier on a
   saturated launch, subject to the narrow-tile gain floor (gh-ocannl-2576). Pins
   [bank_pad_drops_residency_tier] on boundary and thread-bound cases, seed enumeration on outproj
   b8 (unsaturated -> padded only) vs b256 (saturated -> padded + nopad sibling) under tuf-like HIP
   and rog-like CUDA limits, and GPU execution parity of both twins. *)
let () =
  let module BI = Ir.Backend_intf in
  let tuf_mp =
    {
      BI.mp_count = 16;
      mp_max_threads = 2048;
      mp_max_blocks = Some 32;
      mp_warp_size = Some 32;
      mp_workgroup_memory_bytes = 131072;
      mp_workgroup_memory_reserve_bytes = 0;
      mp_integrated = false;
    }
  in
  let rog_mp =
    {
      BI.mp_count = 46;
      mp_max_threads = 1536;
      mp_max_blocks = Some 24;
      mp_warp_size = Some 32;
      mp_workgroup_memory_bytes = 102400;
      mp_workgroup_memory_reserve_bytes = 1024;
      mp_integrated = false;
    }
  in
  let a100_mp =
    {
      BI.mp_count = 108;
      mp_max_threads = 2048;
      mp_max_blocks = Some 32;
      mp_warp_size = Some 32;
      mp_workgroup_memory_bytes = 167936;
      mp_workgroup_memory_reserve_bytes = 1024;
      mp_integrated = false;
    }
  in
  let tuf_limits =
    {
      BI.no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 65536;
      workgroup_residency = [ tuf_mp ];
      max_workgroup_dims = Some (1024, 1024, 1024);
      max_grid_yz = Some 65535;
      simdgroup_width = Some 32;
    }
  in
  let rog_limits =
    {
      BI.no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 49152;
      workgroup_residency = [ rog_mp ];
      max_workgroup_dims = Some (1024, 1024, 64);
      max_grid_yz = Some 65535;
      simdgroup_width = Some 32;
    }
  in
  let a100_limits = { rog_limits with workgroup_residency = [ a100_mp ] } in
  let mixed_cuda_limits = { rog_limits with workgroup_residency = [ rog_mp; a100_mp ] } in
  let drops = Autotune.bank_pad_drops_residency_tier ~min_gain:0. in
  (* tuf 64x64x32 (16384 -> 17920 B, wg=256): 8 -> 7 WGs/WGP; 16 * 7 = 112 blocks saturation. *)
  p "residency: tuf 64x64x32 unsaturated at b8 (64 blocks <= 112)"
    (not
       (drops ~limits:tuf_limits ~grid_blocks:64 ~wg_threads:256 ~unpadded_bytes:16384
          ~padded_bytes:17920));
  p "residency: tuf 64x64x32 exact boundary (112 blocks = 16 * 7) does not trigger"
    (not
       (drops ~limits:tuf_limits ~grid_blocks:112 ~wg_threads:256 ~unpadded_bytes:16384
          ~padded_bytes:17920));
  p "residency: tuf 64x64x32 triggers past boundary (113 blocks > 16 * 7)"
    (drops ~limits:tuf_limits ~grid_blocks:113 ~wg_threads:256 ~unpadded_bytes:16384
       ~padded_bytes:17920);
  p "residency: tuf 64x64x32 triggers at b256 (2048 blocks)"
    (drops ~limits:tuf_limits ~grid_blocks:2048 ~wg_threads:256 ~unpadded_bytes:16384
       ~padded_bytes:17920);
  (* rog deep-K 32x32x128 (32768 -> 35328 B + 1 KiB reserve, wg=64): 3 -> 2 WGs/SM; 46 * 2 = 92
     blocks saturation. With 1 KiB reserve, rog 64x64x32 (16384 -> 17920 B) stays 5 -> 5 WGs/SM and
     A100 (164 KiB/SM) 32x32x128 stays 4 -> 4 WGs/SM, so neither emits a false nopad sibling. *)
  p "residency: rog 32x32x128 exact boundary (92 blocks = 46 * 2) does not trigger"
    (not
       (drops ~limits:rog_limits ~grid_blocks:92 ~wg_threads:64 ~unpadded_bytes:32768
          ~padded_bytes:35328));
  p "residency: rog 32x32x128 triggers past boundary (93 blocks > 46 * 2)"
    (drops ~limits:rog_limits ~grid_blocks:93 ~wg_threads:64 ~unpadded_bytes:32768
       ~padded_bytes:35328);
  p "residency: rog 64x64x32 with 1 KiB reserve stays 5 -> 5 WGs/SM and does not trigger"
    (not
       (drops ~limits:rog_limits ~grid_blocks:2048 ~wg_threads:256 ~unpadded_bytes:16384
          ~padded_bytes:17920));
  p "residency: A100 32x32x128 with 1 KiB reserve stays 4 -> 4 WGs/SM and does not trigger"
    (not
       (drops ~limits:a100_limits ~grid_blocks:8192 ~wg_threads:64 ~unpadded_bytes:32768
          ~padded_bytes:35328));
  (* Mixed-device CUDA host (RTX + A100): 32x32x64 (16384 -> 17920 B + 1 KiB reserve, wg=64) stays 5
     -> 5 on RTX alone but drops 9 -> 8 on A100; keeping per-device tuples preserves the drop. *)
  p "residency: RTX alone on 32x32x64 stays 5 -> 5 and does not trigger"
    (not
       (drops ~limits:rog_limits ~grid_blocks:2048 ~wg_threads:64 ~unpadded_bytes:16384
          ~padded_bytes:17920));
  p "residency: A100 alone on 32x32x64 drops 9 -> 8 and triggers"
    (drops ~limits:a100_limits ~grid_blocks:2048 ~wg_threads:64 ~unpadded_bytes:16384
       ~padded_bytes:17920);
  p "residency: mixed RTX+A100 host on 32x32x64 preserves A100 9 -> 8 drop"
    (drops ~limits:mixed_cuda_limits ~grid_blocks:2048 ~wg_threads:64 ~unpadded_bytes:16384
       ~padded_bytes:17920);
  (* Thread-bound shallow-K tile: 64x64x8 (by_threads=6 <= 19). *)
  p "residency: rog thread-bound 64x64x8 (4096 -> 5248 B, wg=256) never triggers"
    (not
       (drops ~limits:rog_limits ~grid_blocks:2048 ~wg_threads:256 ~unpadded_bytes:4096
          ~padded_bytes:5248));
  (* Discriminating warp-rounding control (no block cap): 16-thread WG on 1024-thread, 64 KiB MP
     with 1024 -> 1408 B memory floors 64 -> 46. Rounding to 32 caps residency at 32 -> 32 (false),
     while unrounded (simdgroup_width=None) allows 64 -> 46 (true). *)
  let warp_only_mp =
    {
      BI.mp_count = 16;
      mp_max_threads = 1024;
      mp_max_blocks = None;
      mp_warp_size = None;
      mp_workgroup_memory_bytes = 65536;
      mp_workgroup_memory_reserve_bytes = 0;
      mp_integrated = false;
    }
  in
  let warp_rounded_limits =
    { BI.no_hardware_limits with workgroup_residency = [ warp_only_mp ]; simdgroup_width = Some 32 }
  in
  let warp_unrounded_limits = { warp_rounded_limits with simdgroup_width = None } in
  p "residency: warp-rounding caps 16-thread WG at 32 -> 32 (does not trigger)"
    (not
       (drops ~limits:warp_rounded_limits ~grid_blocks:2048 ~wg_threads:16 ~unpadded_bytes:1024
          ~padded_bytes:1408));
  p "residency: without warp-rounding the same 16-thread WG drops 64 -> 46 (triggers)"
    (drops ~limits:warp_unrounded_limits ~grid_blocks:2048 ~wg_threads:16 ~unpadded_bytes:1024
       ~padded_bytes:1408);
  (* Discriminating hardware block-cap control: on rog_limits (102400 B, 1 KiB reserve, warp=32),
     16x16x8/4x4 (wg=16 -> eff=32, by_threads=48, mem=50->42) stays 24 -> 24 under mp_max_blocks=24
     but drops 48 -> 42 when mp_max_blocks=None. *)
  let rog_without_block_cap =
    { rog_limits with workgroup_residency = [ { rog_mp with mp_max_blocks = None } ] }
  in
  p "residency: rog mp_max_blocks=24 caps 16x16x8/4x4 at 24 -> 24 (does not trigger)"
    (not
       (drops ~limits:rog_limits ~grid_blocks:32768 ~wg_threads:16 ~unpadded_bytes:1024
          ~padded_bytes:1408));
  p "residency: removing rog mp_max_blocks lets 16x16x8/4x4 drop 48 -> 42 (triggers)"
    (drops ~limits:rog_without_block_cap ~grid_blocks:32768 ~wg_threads:16 ~unpadded_bytes:1024
       ~padded_bytes:1408);
  (* Discriminating missing-descriptor control on the triggering rog 32x32x128 case. *)
  p "residency: rog 32x32x128 triggers when workgroup_residency is present"
    (drops ~limits:rog_limits ~grid_blocks:8192 ~wg_threads:64 ~unpadded_bytes:32768
       ~padded_bytes:35328);
  p "residency: missing workgroup_residency ([]) suppresses the same triggering 32x32x128 case"
    (not
       (drops
          ~limits:{ rog_limits with workgroup_residency = [] }
          ~grid_blocks:8192 ~wg_threads:64 ~unpadded_bytes:32768 ~padded_bytes:35328));
  p "residency: equal unpadded and padded bytes never trigger"
    (not
       (drops ~limits:tuf_limits ~grid_blocks:2048 ~wg_threads:256 ~unpadded_bytes:16384
          ~padded_bytes:16384));
  (* Synthetic HIP LDS accounting-unit classification (independent of MMA support): RDNA3/4 wave32
     maps to 128 KiB WGP, CDNA wave64 maps to per-CU shared_mem_per_multiprocessor, and unverified
     or unknown units (gfx1030, gfx803, mismatched warp size) return None. *)
  let hip_gfx1102 =
    {
      BI.hip_gcn_arch_name = "gfx1102";
      hip_warp_size = 32;
      hip_multiprocessor_count = 16;
      hip_max_threads_per_multiprocessor = 2048;
      hip_shared_mem_per_multiprocessor = 65536;
      hip_integrated = false;
    }
  in
  let hip_gfx90a =
    {
      BI.hip_gcn_arch_name = "gfx90a";
      hip_warp_size = 64;
      hip_multiprocessor_count = 104;
      hip_max_threads_per_multiprocessor = 2048;
      hip_shared_mem_per_multiprocessor = 65536;
      hip_integrated = false;
    }
  in
  let hip_gfx1030 =
    {
      BI.hip_gcn_arch_name = "gfx1030";
      hip_warp_size = 32;
      hip_multiprocessor_count = 36;
      hip_max_threads_per_multiprocessor = 2048;
      hip_shared_mem_per_multiprocessor = 65536;
      hip_integrated = false;
    }
  in
  let hip_unknown = { hip_gfx90a with hip_gcn_arch_name = "gfx803" } in
  let hip_wrong_wave = { hip_gfx1102 with hip_warp_size = 64 } in
  p "residency: HIP gfx1102 wave32 classifies as 128 KiB WGP with 32-block cap"
    (match BI.hip_device_workgroup_residency hip_gfx1102 with
    | Some m -> BI.compare_mp_residency_limits m tuf_mp = 0
    | None -> false);
  p "residency: HIP gfx90a wave64 classifies as 64 KiB CU with wave64 rounding"
    (match BI.hip_device_workgroup_residency hip_gfx90a with
    | Some m ->
        m.mp_count = 104 && m.mp_max_threads = 2048 && Option.is_none m.mp_max_blocks
        && Option.equal Int.equal m.mp_warp_size (Some 64)
        && m.mp_workgroup_memory_bytes = 65536
        && m.mp_workgroup_memory_reserve_bytes = 0
    | None -> false);
  p "residency: HIP gfx1030 (unverified RDNA2) fails closed to None"
    (Option.is_none (BI.hip_device_workgroup_residency hip_gfx1030));
  p_empty ~over:[ hip_gfx1030 ] "residency: HIP gfx1030-only host produces no residency entries"
    (BI.hip_workgroup_residency_of_devices [ hip_gfx1030 ]);
  p "residency: HIP unknown arch and mismatched warp size fail closed to None"
    (Option.is_none (BI.hip_device_workgroup_residency hip_unknown)
    && Option.is_none (BI.hip_device_workgroup_residency hip_wrong_wave));
  let hip_limits_of devices =
    {
      tuf_limits with
      workgroup_residency = BI.hip_workgroup_residency_of_devices devices;
      device_wavefronts = BI.hip_device_wavefronts_of_devices devices;
      simdgroup_width = Some 32;
    }
  in
  let hip_gfx10_cdna = BI.hip_workgroup_residency_of_devices [ hip_gfx1030; hip_gfx90a ] in
  let hip_gfx10_cdna_limits = hip_limits_of [ hip_gfx1030; hip_gfx90a ] in
  p "residency: mixed HIP gfx1030+gfx90a excludes gfx1030 and retains only gfx90a CU tuple"
    (match hip_gfx10_cdna with
    | [ m ] -> m.mp_count = 104 && m.mp_workgroup_memory_bytes = 65536
    | _ -> false);
  let hip_rdna_cdna = BI.hip_workgroup_residency_of_devices [ hip_gfx1102; hip_gfx90a ] in
  let hip_rdna_cdna_limits = hip_limits_of [ hip_gfx1102; hip_gfx90a ] in
  p "residency: mixed HIP gfx1102+gfx90a keeps two coherent WGP and CU tuples"
    (List.length hip_rdna_cdna = 2
    && List.exists hip_rdna_cdna ~f:(fun m ->
        m.mp_count = 16 && m.mp_workgroup_memory_bytes = 131072)
    && List.exists hip_rdna_cdna ~f:(fun m ->
        m.mp_count = 104 && m.mp_workgroup_memory_bytes = 65536));
  p "residency: mixed HIP gfx1102+gfx90a stays false when unsaturated on both (64 blocks)"
    (not
       (drops ~limits:hip_rdna_cdna_limits ~grid_blocks:64 ~wg_threads:256 ~unpadded_bytes:16384
          ~padded_bytes:17920));
  p "residency: mixed HIP gfx1102+gfx90a triggers when saturated on gfx1102 alone (200 blocks)"
    (drops ~limits:hip_rdna_cdna_limits ~grid_blocks:200 ~wg_threads:256 ~unpadded_bytes:16384
       ~padded_bytes:17920);
  (* Per-device wave64 rounding on CDNA even when backend simdgroup_width is 32. *)
  let cdna_limits = hip_limits_of [ hip_gfx90a ] in
  let hip_missing_wave_cdna_limits =
    hip_limits_of [ { hip_gfx1030 with hip_warp_size = 0 }; hip_gfx90a ]
  in
  let hip_unclassified_wave64_limits = hip_limits_of [ hip_unknown ] in
  let cdna_without_mp_warp =
    {
      cdna_limits with
      workgroup_residency =
        List.map cdna_limits.workgroup_residency ~f:(fun m -> { m with mp_warp_size = None });
    }
  in
  p "residency: CDNA mp_warp_size=64 overrides simdgroup_width=32 (32-thread WG stays 32 -> 32)"
    (not
       (drops ~limits:cdna_limits ~grid_blocks:8192 ~wg_threads:32 ~unpadded_bytes:1024
          ~padded_bytes:1408));
  p "residency: clearing CDNA mp_warp_size falls back to 32 and drops 64 -> 46"
    (drops ~limits:cdna_without_mp_warp ~grid_blocks:8192 ~wg_threads:32 ~unpadded_bytes:1024
       ~padded_bytes:1408);
  (* gh-ocannl-2567 / gh-ocannl-2864: the ranking score's memory-transaction count takes a block's
     lanes in the queried devices' common wavefront ([device_wavefronts]), not in the shuffle width
     and not filtered by residency classification. Each of 64 lanes sums its own row of [x] at
     stride 2 over a 64-step serial loop: a 64-lane group's footprint over that loop is 16 KiB, past
     the 8 KiB the count takes as one footprint (a 32-lane group's is 8 KiB), so read in 64-lane
     groups every step counts on its own and the excess grows. Nothing else in the score reads the
     wavefront here: the kernel declares no workgroup memory and the record no launch fill. *)
  let tx_x = Ll_test.node_factory ~first_id:973_600_000 ~dims:[||] () in
  let b = Ll_test.sym () and w = Ll_test.sym () and k = Ll_test.sym () in
  let d = tx_x ~dims:[| 4; 64 |] "scp_wave_d" and x = tx_x ~dims:[| 4; 64; 128 |] "scp_wave_x" in
  let strided =
    Ll_test.optimize ~materialized:[ d; x ] ~name:"scp_wave_strided"
      (Ll_test.loop_n ~axis:Ir.Low_level.Grid b 4
         (Ll_test.loop_n ~axis:Ir.Low_level.Workgroup w 64
            (Ll_test.loop_n k 64
               (Ll_test.set d
                  [| Ll_test.iter b; Ll_test.iter w |]
                  (Ll_test.add
                     (Ll_test.get d [| Ll_test.iter b; Ll_test.iter w |])
                     (Ll_test.get x [| Ll_test.iter b; Ll_test.iter w; Ll_test.aff [ (2, k) ] 0 |]))))))
  in
  let compute_leg ?(rate = Some 1e9) limits =
    let limits =
      { limits with BI.peak_flops = Some 1e12; issue_rate = Some 1e12; transaction_rate = rate }
    in
    match Autotune.ranking_legs_ms ~capabilities:BI.no_codegen_capabilities ~limits [ strided ] with
    | Some (Some c, _) -> Some c
    | _ -> None
  in
  (* Both legs present and equal: a missing compute leg fails rather than ties. *)
  let same_legs c1 c2 = match (c1, c2) with Some a, Some b -> Float.equal a b | _ -> false in
  let same l1 l2 = same_legs (compute_leg l1) (compute_leg l2) in
  (* Unambiguously 32-lane reference: empty [device_wavefronts] and empty [workgroup_residency] so
     it prices at [simdgroup_width = Some 32] regardless of which field a mutant reads. *)
  let shuffle_32_limits = { cdna_limits with workgroup_residency = []; device_wavefronts = [] } in
  p "transactions: CDNA prices its 64-lane wavefront, as with 64 stated as the shuffle width"
    (same cdna_limits { cdna_limits with simdgroup_width = Some 64 });
  p "transactions: the 64-lane count of the strided rows exceeds the same record's at 32 lanes"
    (match (compute_leg cdna_limits, compute_leg shuffle_32_limits) with
    | Some c64, Some c32 -> Float.(c64 > c32)
    | _ -> false);
  p "transactions: devices disagreeing on the wavefront (gfx1102 + gfx90a) keep the shuffle width"
    (same hip_rdna_cdna_limits shuffle_32_limits);
  p "transactions: unclassified wave32 beside CDNA (gfx1030 + gfx90a) keeps the shuffle width"
    (same hip_gfx10_cdna_limits shuffle_32_limits);
  p "transactions: a device missing its warp size beside CDNA keeps the shuffle width"
    (same hip_missing_wave_cdna_limits shuffle_32_limits);
  p "transactions: unclassified wave64 alone (gfx803) prices its 64-lane wavefront"
    (same hip_unclassified_wave64_limits cdna_limits);
  p "transactions: without a shuffle width nothing is counted, whatever the residency states"
    (same_legs
       (compute_leg { cdna_limits with simdgroup_width = None })
       (compute_leg ~rate:None cdna_limits));
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  (* gh-ocannl-2864: [Autotune.model_explain] counts [txn]/[txn64]/[txn128] through the same
     [pricing_wavefront] even when [transaction_rate = None]. A 63-step stride-2 serial reduction
     (fixed index 0 on the trailing 2-wide axis keeps [k] out of contiguous run-folding; 63 is not a
     multiple of [simdgroup_width] so [default_gpu] keeps [k] serial) over 64-lane workgroups gives
     64 * 63 * 4 B = 16128 B (> 8 KiB) at wave64 vs 32 * 63 * 4 B = 8064 B (<= 8 KiB) at wave32. *)
  let tx_ex_x =
    NTDSL.init ~l:"scp_ex_wave_x" ~prec:Ir.Ops.single ~b:[ 16 ] ~o:[ 64; 63; 2 ] ~f:cell ()
  in
  let%op tx_ex_d = tx_ex_x ++ "...|w, k, 0 => ...|w" in
  Train.set_materialized tx_ex_d.Tensor.value;
  let explain_txns ~tag limits =
    let limits =
      { limits with BI.peak_flops = Some 1e12; issue_rate = Some 1e12; transaction_rate = None }
    in
    let target =
      { (Ll_test.cuda_model_target ~limits ()) with mt_facts = Context.backend_facts_of_name "hip" }
    in
    let rows =
      (Autotune.model_explain ~name:("scp_ex_wave_" ^ tag) ~target (Context.cpu ())
         (Train.forward tx_ex_d) Ir.Indexing.Empty)
        .Autotune.x_routine
    in
    let sum_opt xs =
      List.fold xs ~init:(Some 0.) ~f:(fun acc x -> Option.map2 acc x ~f:Float.( + ))
    in
    List.find_map rows ~f:(fun (_, (ex : Autotune.explain)) ->
        match ex.ex_kernels with
        | Some (_ :: _ as ks) ->
            let txn = List.fold ks ~init:0. ~f:(fun acc k -> acc +. k.ek_transactions) in
            let txn_s s =
              sum_opt
                (List.map ks ~f:(fun k ->
                     List.Assoc.find k.ek_transactions_by_sector s ~equal:Int.equal))
            in
            Some (txn, txn_s 64, txn_s 128)
        | _ -> None)
  in
  let ex_cdna = explain_txns ~tag:"cdna" cdna_limits in
  let ex_32 = explain_txns ~tag:"w32" shuffle_32_limits in
  let ex_gfx10_cdna = explain_txns ~tag:"gfx10_cdna" hip_gfx10_cdna_limits in
  let ex_no_simd = explain_txns ~tag:"no_simd" { cdna_limits with simdgroup_width = None } in
  let same_explain a b =
    match (a, b) with
    | Some (t1, s64_1, s128_1), Some (t2, s64_2, s128_2) ->
        Float.equal t1 t2
        && Option.equal Float.equal s64_1 s64_2
        && Option.equal Float.equal s128_1 s128_2
    | _ -> false
  in
  p "model_explain: CDNA txn columns count 64-lane wavefront with transaction_rate=None"
    (match (ex_cdna, ex_32) with
    | Some (t64, Some t64_64, Some t64_128), Some (t32, Some t32_64, Some t32_128) ->
        Float.(t64 > t32 && t64_64 > t32_64 && t64_128 > t32_128)
    | _ -> false);
  p "model_explain: gfx1030 + gfx90a txn columns fall back to 32-lane shuffle width"
    (same_explain ex_gfx10_cdna ex_32);
  p "model_explain: without a shuffle width txn columns count nothing"
    (match ex_no_simd with Some (t, None, None) -> Float.equal t 0. | _ -> false);
  let outproj_opt ~name ~nb =
    let w = NTDSL.init ~l:(name ^ "_w") ~prec:Ir.Ops.single ~o:[ 256 ] ~i:[ 8; 32 ] ~f:cell () in
    let x =
      NTDSL.init ~l:(name ^ "_x") ~prec:Ir.Ops.single ~b:[ nb; 128 ] ~o:[ 8; 32 ] ~f:cell ()
    in
    let%op d = w * x in
    Train.set_materialized d.Tensor.value;
    Ll_test.captured_lowering ~name (Train.forward d)
  in
  let opt_b8 = outproj_opt ~name:"scp_res_outproj_b8" ~nb:8 in
  let opt_b256 = outproj_opt ~name:"scp_res_outproj_b256" ~nb:256 in
  let coal_matching ~limits ~bm ~bn ~bk ~tm ~tn opt =
    Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits opt
    |> List.filter ~f:(fun (q : Autotune.sketch_params) ->
        q.sk_gpu && (not q.sk_mma) && (not q.sk_epilogue) && q.sk_bm = bm && q.sk_bn = bn
        && q.sk_bk = bk && q.sk_tm = tm && q.sk_tn = tn && q.sk_batch_grid
        && Poly.equal q.sk_coalesce (Some Autotune.Coalesce_contraction))
  in
  let b8_tuf_64x32 = coal_matching ~limits:tuf_limits ~bm:64 ~bn:64 ~bk:32 ~tm:4 ~tn:4 opt_b8 in
  let b256_tuf_64x32 = coal_matching ~limits:tuf_limits ~bm:64 ~bn:64 ~bk:32 ~tm:4 ~tn:4 opt_b256 in
  let b256_rog_32x128 =
    coal_matching ~limits:rog_limits ~bm:32 ~bn:32 ~bk:128 ~tm:4 ~tn:4 opt_b256
  in
  let b256_rog_16x256 =
    coal_matching ~limits:rog_limits ~bm:16 ~bn:16 ~bk:256 ~tm:2 ~tn:2 opt_b256
  in
  let b256_rog_32x64 = coal_matching ~limits:rog_limits ~bm:32 ~bn:32 ~bk:64 ~tm:4 ~tn:4 opt_b256 in
  let b256_a100_32x64 =
    coal_matching ~limits:a100_limits ~bm:32 ~bn:32 ~bk:64 ~tm:4 ~tn:4 opt_b256
  in
  let b256_mixed_cuda_32x64 =
    coal_matching ~limits:mixed_cuda_limits ~bm:32 ~bn:32 ~bk:64 ~tm:4 ~tn:4 opt_b256
  in
  p "residency: tuf outproj b8 64x64x32 emits only the padded leaf"
    (List.equal Bool.equal (List.map b8_tuf_64x32 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]);
  p "residency: tuf outproj b256 64x64x32 emits padded then nopad sibling"
    (List.equal Bool.equal (List.map b256_tuf_64x32 ~f:(fun q -> q.sk_no_bank_pad)) [ false; true ]);
  p "residency: rog outproj b256 32x32x128 emits padded then nopad sibling"
    (List.equal Bool.equal
       (List.map b256_rog_32x128 ~f:(fun q -> q.sk_no_bank_pad))
       [ false; true ]);
  p "residency: rog outproj b256 16x16x256 emits padded then nopad sibling"
    (List.equal Bool.equal
       (List.map b256_rog_16x256 ~f:(fun q -> q.sk_no_bank_pad))
       [ false; true ]);
  p "residency: rog alone on outproj b256 32x32x64 emits only the padded leaf"
    (List.equal Bool.equal (List.map b256_rog_32x64 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]);
  p "residency: A100 32x32x64 gains only 1/8, alone or alongside RTX"
    (List.equal Bool.equal (List.map b256_a100_32x64 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]
    && List.equal Bool.equal
         (List.map b256_mixed_cuda_32x64 ~f:(fun q -> q.sk_no_bank_pad))
         [ false ]);
  (* Compare both sides of the choice so dropping a whole geometry cannot count as pruning its
     sibling. 64x64x128 on HIP is a forced fit, outside the twin decision. *)
  let twins ~limits opt (width, bk) =
    let t = if width = 16 then 2 else 4 in
    coal_matching ~limits ~bm:width ~bn:width ~bk ~tm:t ~tn:t opt
    |> List.map ~f:(fun (q : Autotune.sketch_params) -> q.sk_no_bank_pad)
  in
  let deep = [ (32, 128); (16, 256) ] in
  let narrow = [ (16, 32); (16, 64); (32, 32) ] in
  let hip_narrow = deep @ narrow @ [ (16, 128); (32, 64) ] in
  p_all "residency: rog b8 retains both deep-K winners" deep ~f:(fun tile ->
      List.equal Bool.equal (twins ~limits:rog_limits opt_b8 tile) [ false; true ]);
  p_all "residency: rog b256 prunes narrow low-gain siblings" narrow ~f:(fun tile ->
      List.equal Bool.equal (twins ~limits:rog_limits opt_b256 tile) [ false ]);
  p_all "residency: tuf b256 prunes all narrow siblings including the 1/3 gains" hip_narrow
    ~f:(fun tile -> List.equal Bool.equal (twins ~limits:tuf_limits opt_b256 tile) [ false ]);
  let integrated = { hip_gfx1102 with hip_integrated = true } in
  let unified_limits = hip_limits_of [ integrated ] in
  p_all "residency: integrated HIP b256 retains all narrow siblings" hip_narrow ~f:(fun tile ->
      List.equal Bool.equal (twins ~limits:unified_limits opt_b256 tile) [ false; true ]);
  p "residency: a mixed host cannot borrow saturation from a discrete device"
    (let mixed =
       hip_limits_of [ hip_gfx1102; { integrated with hip_multiprocessor_count = 100 } ]
     in
     List.equal Bool.equal (twins ~limits:mixed opt_b8 (32, 64)) [ false ]
     && List.equal Bool.equal (twins ~limits:mixed opt_b256 (32, 64)) [ false; true ]);
  p "residency: tuf b256 keeps both wide twins and the forced exact fit"
    (List.equal Bool.equal (twins ~limits:tuf_limits opt_b256 (64, 64)) [ false; true ]
    && List.equal Bool.equal (twins ~limits:tuf_limits opt_b256 (64, 128)) [ true ]);
  let w_qkv = NTDSL.init ~l:"scp_res_wqkv" ~prec:Ir.Ops.single ~o:[ 8; 32 ] ~i:[ 256 ] ~f:cell () in
  let x_qkv =
    NTDSL.init ~l:"scp_res_xqkv" ~prec:Ir.Ops.single ~b:[ 256; 128 ] ~o:[ 256 ] ~f:cell ()
  in
  let%op d_qkv = w_qkv * x_qkv in
  Train.set_materialized d_qkv.Tensor.value;
  let opt_qkv_b256 = Ll_test.captured_lowering ~name:"scp_res_qkv_b256" (Train.forward d_qkv) in
  let qkv_rog_64x8 =
    Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits:rog_limits opt_qkv_b256
    |> List.filter ~f:(fun (q : Autotune.sketch_params) ->
        q.sk_gpu && (not q.sk_mma) && (not q.sk_epilogue) && q.sk_bm = 64 && q.sk_bn = 64
        && q.sk_bk = 8 && q.sk_tm = 4 && q.sk_tn = 4 && q.sk_batch_grid
        && Poly.equal q.sk_coalesce (Some Autotune.Coalesce_columns))
  in
  p "residency: rog qkv b256 64x64x8 emits only the padded leaf"
    (List.equal Bool.equal (List.map qkv_rog_64x8 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]);
  let pad_p, nopad_p = match b256_tuf_64x32 with [ p0; p1 ] -> (p0, p1) | _ -> assert false in
  let pad_bytes =
    Sched.workgroup_memory_bytes ~capabilities:BI.no_codegen_capabilities
      (Sched.apply
         (Ir.Schedule.or_raise_transform
            (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:pad_p opt_b256))
         opt_b256)
  and nopad_bytes =
    Sched.workgroup_memory_bytes ~capabilities:BI.no_codegen_capabilities
      (Sched.apply
         (Ir.Schedule.or_raise_transform
            (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:nopad_p opt_b256))
         opt_b256)
  in
  p "residency: 64x64x32 padded sibling uses 17920 B and nopad sibling uses 16384 B"
    (pad_bytes = 17920 && nopad_bytes = 16384);
  (* GPU execution parity for both padded and nopad 64x64x32 bgrid coal-k siblings on a small
     discriminating outproj tensor [2, 64, 64] = w[64, 2, 32] * x[2, 64, 2, 32]. *)
  let nb = 2 and ns = 64 and nj = 64 and nh = 2 and ne = 32 in
  let nk = nh * ne in
  let wv =
    Array.init (nj * nk)
      ~f:(Ll_test.cycle_flat ~dims:[| nj; nk |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let xv =
    Array.init
      (nb * ns * nk)
      ~f:(Ll_test.cycle_flat ~dims:[| nb * ns; nk |] ~modulus:17 ~offset:(-8.) ~stride:0.5)
  in
  let want =
    Array.init
      (nb * ns * nj)
      ~f:(fun flat ->
        let row = flat / nj and j = flat % nj in
        List.sum
          (module Float)
          (List.range 0 nk)
          ~f:(fun k -> wv.((j * nk) + k) *. xv.((row * nk) + k)))
  in
  p_exists "residency: parity reference has a nonzero cell" (Array.to_list want) ~f:(fun v ->
      Float.(v <> 0.));
  let w_par = TDSL.ndarray wv ~label:[ "respar_w" ] ~output_dims:[ nj ] ~input_dims:[ nh; ne ] () in
  let x_par =
    TDSL.ndarray xv ~label:[ "respar_x" ] ~batch_dims:[ nb; ns ] ~output_dims:[ nh; ne ] ()
  in
  let%op d_par = w_par * x_par in
  Train.set_materialized d_par.Tensor.value;
  let comp_par = named "scp_res_parity" (Train.forward d_par) in
  let run_transform ~routine_name transform =
    let ctx, routine =
      Context.compile ~name:routine_name
        ~lowered_transform:(fun o -> [ transform o ])
        (Context.auto ()) comp_par Ir.Indexing.Empty
    in
    let prefill = Array.init (nb * ns * nj) ~f:(fun c -> Float.of_int (2000 + c)) in
    let ctx = Context.set_values ctx d_par.Tensor.value prefill in
    let ctx = Context.run ctx routine in
    Context.get_values ctx d_par.Tensor.value
  in
  let apply_sibling p o =
    Sched.apply (Sched.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p o)) o
  in
  let run_sibling ~routine_name p = run_transform ~routine_name (apply_sibling p) in
  let gpu_leg = Verdict.leg ~when_:has_shared ~on:backend_name () in
  in_leg ~leg:gpu_leg "residency: executed 64x64x32 padded matches serial reference" (fun label ->
      p_close label (run_sibling ~routine_name:"scp_res_par_pad" pad_p) want ~tol:(fun _ -> 1e-3));
  in_leg ~leg:gpu_leg "residency: executed 64x64x32 nopad sibling matches serial reference"
    (fun label ->
      p_close label (run_sibling ~routine_name:"scp_res_par_nopad" nopad_p) want ~tol:(fun _ ->
          1e-3));

  (* Section 6 (gh-ocannl-2552): gh-ocannl-1842 resolved the 16x16x8/4x4 outproj/qkv b256
     weight-tile copy gap via +16 B bank padding + dense_copy. Pin that shipped 16x16x8/4x4 bgrid
     keeps sk_no_bank_pad=false (1408 B), zero copy guards, and slot 0 unit-stride on the source
     minor axis for both w and x, that every unfused non-MMA whole-routine outproj_b256/qkv_b256
     seed under rog or tuf limits carries a workgroup axis with coefficient 1 on w's minor
     dimension, and that 16x16x8/4x4 bgrid matches the serial reference on GPU. *)
  let w_b256 =
    NTDSL.init ~l:"scp_2552_wout" ~prec:Ir.Ops.single ~o:[ 256 ] ~i:[ 8; 32 ] ~f:cell ()
  in
  let x_b256 =
    NTDSL.init ~l:"scp_2552_xout" ~prec:Ir.Ops.single ~b:[ 256; 128 ] ~o:[ 8; 32 ] ~f:cell ()
  in
  let%op d_b256 = w_b256 * x_b256 in
  Train.set_materialized d_b256.Tensor.value;
  let opt_out_2552 = Ll_test.captured_lowering ~name:"scp_2552_outproj" (Train.forward d_b256) in
  let find_16x16x8_bgrid ~limits opt =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits opt
    |> List.filter ~f:(fun (q : Autotune.sketch_params) ->
        q.sk_gpu && (not q.sk_mma) && (not q.sk_epilogue) && q.sk_bm = 16 && q.sk_bn = 16
        && q.sk_bk = 8 && q.sk_tm = 4 && q.sk_tn = 4 && q.sk_batch_grid && not q.sk_batch_inner)
  in
  let out_rog_16 = find_16x16x8_bgrid ~limits:rog_limits opt_out_2552 in
  let out_tuf_16 = find_16x16x8_bgrid ~limits:tuf_limits opt_out_2552 in
  p "gh2552: rog outproj b256 16x16x8/4x4 bgrid emits only the padded leaf"
    (List.equal Bool.equal (List.map out_rog_16 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]);
  p "gh2552: tuf outproj b256 16x16x8/4x4 bgrid emits only the padded leaf"
    (List.equal Bool.equal (List.map out_tuf_16 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]);
  let p_16_out = List.hd_exn out_rog_16 in
  let post_16_out =
    Sched.apply
      (Ir.Schedule.or_raise_transform
         (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:p_16_out opt_out_2552))
      opt_out_2552
  in
  let dims_16_out = LL.launch_dims post_16_out.LL.llc in
  p "gh2552: outproj b256 16x16x8/4x4 bgrid launches a (4, 4, 1) workgroup and allocates 1408 B"
    (Array.equal Int.equal dims_16_out.LL.block [| 4; 4; 1 |]
    && Sched.workgroup_memory_bytes ~capabilities:BI.no_codegen_capabilities post_16_out = 1408);
  let guards_16 = ref [] in
  Ll_test.walk post_16_out.LL.llc ~on_if:(fun c -> guards_16 := c :: !guards_16);
  let stores_16 =
    Ll_test.tile_store_partitions ~tiles:post_16_out.LL.workgroup_shared post_16_out.LL.llc
  in
  p_empty "gh2552: outproj b256 16x16x8/4x4 bgrid has zero copy guards" ~over:stores_16 !guards_16;
  p_all ~min:2
    "gh2552: outproj b256 16x16x8/4x4 bgrid partitions both tile stores across 2 WG loops" stores_16
    ~f:(fun (n_wg, named_all) -> n_wg = 2 && named_all);
  p_all ~min:1 "gh2552: outproj b256 16x16x8/4x4 bgrid maps slot 0 unit-stride on w minor axis"
    (slot0_unit_on_src_minor_reads ~source:w_b256.Tensor.value post_16_out)
    ~f:Fn.id;
  p_all ~min:1 "gh2552: outproj b256 16x16x8/4x4 bgrid maps slot 0 unit-stride on x minor axis"
    (slot0_unit_on_src_minor_reads ~source:x_b256.Tensor.value post_16_out)
    ~f:Fn.id;
  let qkv_rog_16 = find_16x16x8_bgrid ~limits:rog_limits opt_qkv_b256 in
  p "gh2552: rog qkv b256 16x16x8/4x4 bgrid emits only the padded leaf"
    (List.equal Bool.equal (List.map qkv_rog_16 ~f:(fun q -> q.sk_no_bank_pad)) [ false ]);
  let post_16_qkv =
    Sched.apply
      (Ir.Schedule.or_raise_transform
         (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:(List.hd_exn qkv_rog_16) opt_qkv_b256))
      opt_qkv_b256
  in
  p_all ~min:1 "gh2552: qkv b256 16x16x8/4x4 bgrid maps slot 0 unit-stride on w minor axis"
    (slot0_unit_on_src_minor_reads ~source:w_qkv.Tensor.value post_16_qkv)
    ~f:Fn.id;
  p_all ~min:1 "gh2552: qkv b256 16x16x8/4x4 bgrid maps slot 0 unit-stride on x minor axis"
    (slot0_unit_on_src_minor_reads ~source:x_qkv.Tensor.value post_16_qkv)
    ~f:Fn.id;
  let all_scalar_w_minor_reads_per_seed ~limits ~source opt =
    let seeds =
      Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits opt
      @ Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits opt
      |> List.filter ~f:(fun (q : Autotune.sketch_params) ->
          q.sk_gpu && (not q.sk_mma) && not q.sk_epilogue)
    in
    List.map seeds ~f:(fun q ->
        let post =
          Sched.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:q opt))
            opt
        in
        wg_unit_on_src_minor_reads ~source post)
  in
  let non_empty_all_true reads = (not (List.is_empty reads)) && List.for_all reads ~f:Fn.id in
  p_all ~min:20
    "gh2552: every shipped rog outproj b256 scalar leaf places a WG axis at unit stride on w minor"
    (all_scalar_w_minor_reads_per_seed ~limits:rog_limits ~source:w_b256.Tensor.value opt_out_2552)
    ~f:non_empty_all_true;
  p_all ~min:20
    "gh2552: every shipped tuf outproj b256 scalar leaf places a WG axis at unit stride on w minor"
    (all_scalar_w_minor_reads_per_seed ~limits:tuf_limits ~source:w_b256.Tensor.value opt_out_2552)
    ~f:non_empty_all_true;
  p_all ~min:10
    "gh2552: every shipped rog qkv b256 scalar leaf places a WG axis at unit stride on w minor"
    (all_scalar_w_minor_reads_per_seed ~limits:rog_limits ~source:w_qkv.Tensor.value opt_qkv_b256)
    ~f:non_empty_all_true;
  p_all ~min:10
    "gh2552: every shipped tuf qkv b256 scalar leaf places a WG axis at unit stride on w minor"
    (all_scalar_w_minor_reads_per_seed ~limits:tuf_limits ~source:w_qkv.Tensor.value opt_qkv_b256)
    ~f:non_empty_all_true;
  (* Verify the smaller parity fixture [comp_par] realizes the exact same padded, guard-free,
     slot-0-on-source-minor 16x16x8/4x4 bgrid copy layout before executing it on GPU. *)
  let opt_par_16 =
    let base = Ll_test.captured_lowering ~name:"scp_2552_par_cap" comp_par in
    Sched.apply
      (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:p_16_out base))
      base
  in
  let dims_par_16 = LL.launch_dims opt_par_16.LL.llc in
  let guards_par_16 = ref [] in
  Ll_test.walk opt_par_16.LL.llc ~on_if:(fun c -> guards_par_16 := c :: !guards_par_16);
  let stores_par_16 =
    Ll_test.tile_store_partitions ~tiles:opt_par_16.LL.workgroup_shared opt_par_16.LL.llc
  in
  p "gh2552: parity outproj fixture 16x16x8/4x4 bgrid launches (4, 4, 1) and allocates 1408 B"
    (Array.equal Int.equal dims_par_16.LL.block [| 4; 4; 1 |]
    && Sched.workgroup_memory_bytes ~capabilities:BI.no_codegen_capabilities opt_par_16 = 1408);
  p_empty "gh2552: parity outproj fixture 16x16x8/4x4 bgrid has zero copy guards"
    ~over:stores_par_16 !guards_par_16;
  p_all ~min:1 "gh2552: parity outproj fixture 16x16x8/4x4 bgrid maps slot 0 unit-stride on w minor"
    (slot0_unit_on_src_minor_reads ~source:w_par.Tensor.value opt_par_16)
    ~f:Fn.id;
  p_all ~min:1 "gh2552: parity outproj fixture 16x16x8/4x4 bgrid maps slot 0 unit-stride on x minor"
    (slot0_unit_on_src_minor_reads ~source:x_par.Tensor.value opt_par_16)
    ~f:Fn.id;
  in_leg ~leg:gpu_leg
    "gh2552: executed 16x16x8/4x4 bgrid parity outproj fixture matches serial reference"
    (fun label ->
      p_close label (run_sibling ~routine_name:"scp_2552_par_16x16" p_16_out) want ~tol:(fun _ ->
          1e-3));
  (* Forcing nopad declines dense remapping. W reuses slot 0, leaving slot 1 (width 4) to divide
     either k_i (8 steps, stride 1) or the inner j_t (4 steps, stride 64). *)
  let nopad = { p_16_out with sk_no_bank_pad = true } in
  let post = apply_sibling nopad (Ll_test.captured_lowering ~name:"scp_2578_cap" comp_par) in
  p_all "gh2578: nopad outproj divides the unit-stride K loop of W across slot 1"
    (wg_unit_on_src_minor_reads ~slot:1 ~source:w_par.Tensor.value post)
    ~f:Fn.id;
  in_leg ~leg:gpu_leg "gh2578: nopad outproj matches materialized unstaged execution" (fun label ->
      let serial = run_transform ~routine_name:"scp_2578_serial" Fn.id in
      p_close label (run_sibling ~routine_name:"scp_2578_nopad" nopad) serial ~tol:(fun _ -> 0.));
  (* Section 7 (gh-ocannl-2516): multi-axis contraction (outproj) 64x64x8/4x4 bgrid now takes the 3D
     (8, 2, 16) workgroup split with zero copy guards and matches the serial reference on GPU. *)
  let p_64x8_out =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:rog_limits opt_out_2552
    |> List.find_exn ~f:(fun (q : Autotune.sketch_params) ->
        q.sk_gpu && (not q.sk_mma) && (not q.sk_epilogue) && q.sk_bm = 64 && q.sk_bn = 64
        && q.sk_bk = 8 && q.sk_tm = 4 && q.sk_tn = 4 && q.sk_batch_grid && not q.sk_batch_inner)
  in
  let post_64x8_out =
    Sched.apply
      (Ir.Schedule.or_raise_transform
         (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:p_64x8_out opt_out_2552))
      opt_out_2552
  in
  let dims_64x8 = LL.launch_dims post_64x8_out.LL.llc in
  let guards_64x8 = ref [] in
  Ll_test.walk post_64x8_out.LL.llc ~on_if:(fun c -> guards_64x8 := c :: !guards_64x8);
  let stores_64x8 =
    Ll_test.tile_store_partitions ~tiles:post_64x8_out.LL.workgroup_shared post_64x8_out.LL.llc
  in
  p "gh2516: outproj b256 64x64x8/4x4 bgrid launches a 3D (8, 2, 16) workgroup"
    (Array.equal Int.equal dims_64x8.LL.block [| 8; 2; 16 |]);
  p_empty "gh2516: outproj b256 64x64x8/4x4 bgrid has zero copy guards" ~over:stores_64x8
    !guards_64x8;
  p_all ~min:2
    "gh2516: outproj b256 64x64x8/4x4 bgrid partitions both tile stores across 3 WG loops"
    stores_64x8 ~f:(fun (n_wg, named_all) -> n_wg = 3 && named_all);
  p_all ~min:1 "gh2516: outproj b256 64x64x8/4x4 bgrid maps slot 0 unit-stride on w minor axis"
    (slot0_unit_on_src_minor_reads ~source:w_b256.Tensor.value post_64x8_out)
    ~f:Fn.id;
  p_all ~min:1 "gh2516: outproj b256 64x64x8/4x4 bgrid maps slot 0 unit-stride on x minor axis"
    (slot0_unit_on_src_minor_reads ~source:x_b256.Tensor.value post_64x8_out)
    ~f:Fn.id;
  in_leg ~leg:gpu_leg
    "gh2516: executed 64x64x8/4x4 bgrid 3D-split parity outproj fixture matches serial reference"
    (fun label ->
      p_close label (run_sibling ~routine_name:"scp_2516_par_64x8" p_64x8_out) want ~tol:(fun _ ->
          1e-3))

(* gh-ocannl-2577: the greedy dense walk runs out of divisors at slot 2. Keep the guarded four-cell
   x load: both guard-free orders measured slower on discrete HIP. *)
let () =
  let k = 32 and n = 64 in
  let operand label modulus =
    let values =
      Array.init (k * n)
        ~f:(Ll_test.cycle_flat ~dims:[| k; n |] ~modulus ~offset:1. ~stride:(1. /. 1024.))
    in
    NTDSL.ndarray values ~label:[ label ] ~output_dims:[ k; n ] ()
  in
  (* Every k tile differs. The dyadic sums have numerators at most 32 * 251 * 2048 < 2^24, so exact
     comparison also works on f32. *)
  let dy = operand "scp_2577_dy" 251 and x = operand "scp_2577_x" 2048 in
  let%op dw = dy +* "ko; ki => oi" x in
  Train.set_materialized dw.Tensor.value;
  let comp = named "scp_2577_wgrad" (Train.forward dw) in
  let base = Ll_test.captured_lowering ~name:"scp_2577_capture" comp in
  let limits =
    {
      Ir.Backend_intf.no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 49152;
      max_workgroup_dims = Some (1024, 1024, 64);
    }
  in
  let leaf =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits base
    |> List.find_exn ~f:(fun p ->
        Autotune.scalar_blocktile p && p.sk_bm = 64 && p.sk_bn = 64 && p.sk_bk = 8 && p.sk_tm = 4
        && p.sk_tn = 4 && not p.sk_no_bank_pad)
  in
  let transform opt =
    Sched.apply
      (Sched.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:leaf opt))
      opt
  in
  let post = transform base in
  p "gh2577: wgrad 64x64x8/4x4 launches an (8, 2, 16) workgroup"
    (Array.equal Int.equal (LL.launch_dims post.llc).block [| 8; 2; 16 |]);
  let guards = ref [] in
  Ll_test.walk post.llc ~on_stmt:(function
    | LL.If { cond = c, _; body } -> guards := (c, body) :: !guards
    | _ -> ());
  let copy_steps = ref [] in
  p "gh2577: the only guard is slot 2 < 8 on x, leaving dy unguarded"
    (match !guards with
    | [ (LL.Binop (Cmplt, (Embed_index (Iterator t), _), (Constant 8., _)), body) ] ->
        let reads = ref [] in
        Ll_test.walk body
          ~on_get:(fun tn -> reads := tn :: !reads)
          ~on_stmt:(function
            | LL.For_loop { axis = Serial; index; from_ = 0; to_ = 3; _ } ->
                copy_steps := index :: !copy_steps
            | _ -> ());
        List.equal Ir.Tnode.equal !reads [ x.Tensor.value ]
        && List.exists (LL.hardware_axes post.llc) ~f:(fun a ->
            Poly.equal a.ha_kind `Workgroup && a.ha_slot = 2
            && Ir.Indexing.equal_symbol a.ha_index t)
    | _ -> false);
  p_all "gh2577: each active thread loads four adjacent spatial cells of x"
    (unit_on_src_minor_reads !copy_steps ~source:x.Tensor.value post)
    ~f:Fn.id;
  p_all "gh2577: slot 1 has unit stride on the spatial axis of dy"
    (wg_unit_on_src_minor_reads ~slot:1 ~source:dy.Tensor.value post)
    ~f:Fn.id;
  let stores = Ll_test.tile_store_partitions ~tiles:post.workgroup_shared post.llc in
  p_all ~min:2 "gh2577: both wgrad stores use all three workgroup axes" stores
    ~f:(fun (n_wg, named_all) -> n_wg = 3 && named_all);
  let gpu_leg = Verdict.leg ~when_:has_shared ~on:backend_name () in
  in_leg ~leg:gpu_leg "gh2577: staged wgrad matches materialized unstaged execution" (fun label ->
      let run name f =
        let ctx, routine =
          Context.compile ~name
            ~lowered_transform:(fun o -> [ f o ])
            (Context.auto ()) comp Ir.Indexing.Empty
        in
        let ctx =
          Context.set_values ctx dw.Tensor.value
            (Array.init (n * n) ~f:(fun i -> Float.of_int (1000 + i)))
        in
        Context.get_values (Context.run ctx routine) dw.Tensor.value
      in
      let want = run "scp_2577_serial" Fn.id in
      p_close label (run "scp_2577_staged" transform) want ~tol:(fun _ -> 0.))

(* With a width of four, only dividing the last (12-trip) loop leaves three copy steps. *)
let () =
  let open Ll_test in
  let node = node_factory ~first_id:257800 ~dims:[| 8; 8 |] () in
  let check name label source loops read =
    let t = sym () in
    let dims = Array.of_list (4 :: List.map loops ~f:snd) in
    let dst = node ~dims (name ^ "_out") in
    let tile_loops = List.map loops ~f:fst in
    let store = set dst (Array.of_list_map (t :: tile_loops) ~f:iter) read in
    let llc =
      loop_n ~axis:Workgroup t 4 (List.fold_right loops ~init:store ~f:(fun (s, n) -> loop_n s n))
    in
    let base = optimize ~materialized:[ source; dst ] ~name llc in
    let post = Sched.apply [ Sched.stage ~shared:true ~source ~tile_loops () ] base in
    p_exists label (loop_sites post.llc) ~f:(fun site -> site.ls_extent = 3)
  in
  (* The guarded fringe gives i and j equal flat strides of eight before compaction. *)
  let x = node "fringe" and i = sym () and j = sym () in
  check "scp_2578_equal" "gh2578: equal source strides keep the innermost divide" x
    [ (i, 8); (j, 12) ]
    (where_ (lt (embed j) (ic 1)) (get x [| iter i; aff [ (8, j) ] 0 |]) (ic 0));
  (* Adjacent windows overlap. Only splitting k keeps their shared writes on one lane. *)
  let x = node ~dims:[| 12; 15 |] "window" and i = sym () and j = sym () and k = sym () in
  check "scp_2578_overlap" "gh2578: overlapping windows keep the split on independent rows" x
    [ (i, 8); (j, 8); (k, 12) ]
    (get x [| iter k; aff [ (1, i); (1, j) ] 0 |])

(* gh-ocannl-3088: forced 4-then-8 fallback copy tie. Free workgroup slots have widths 4 (slot 0)
   and 8 (slot 1); w[j, k] (unpadded transposed [8; 32] = 128 B minor -> fallback) reuses slot 2
   (j_w = 8) with iterated loops k_i (extent 8, stride 1) and j_t (extent 4, stride K). The greedy
   smallest-stride rule stays after exclusive CUDA ABBA timing: slot 0 divides k_i in 2 steps and
   slot 1 drops onto j_t under slot1 < 4, leaving x unguarded. *)
let () =
  let b = 2 and m = 32 and n = 32 and k = 16 in
  let wv =
    Array.init (n * k)
      ~f:(Ll_test.cycle_flat ~dims:[| n; k |] ~modulus:13 ~offset:(-6.) ~stride:0.125)
  in
  let xv =
    Array.init
      (b * m * k)
      ~f:(Ll_test.cycle_flat ~dims:[| b; m; k |] ~modulus:17 ~offset:(-8.) ~stride:0.125)
  in
  let want =
    Array.init
      (b * m * n)
      ~f:(fun flat ->
        let row = flat / n and j = flat % n in
        List.sum
          (module Float)
          (List.range 0 k)
          ~f:(fun kk -> xv.((row * k) + kk) *. wv.((j * k) + kk)))
  in
  p_exists "gh3088: host serial reference has a nonzero cell" (Array.to_list want) ~f:(fun v ->
      Float.(v <> 0.));
  let w = NTDSL.ndarray wv ~label:[ "scp_3088_w" ] ~output_dims:[ n ] ~input_dims:[ k ] () in
  let x = NTDSL.ndarray xv ~label:[ "scp_3088_x" ] ~batch_dims:[ b; m ] ~output_dims:[ k ] () in
  let d = NTDSL.matmul w x () in
  Train.set_materialized d.Tensor.value;
  let comp = named "scp_3088_4then8" (Train.forward d) in
  let schedule (opt : LL.optimized) : Sched.schedule =
    let paths = Ll_test.nest_paths opt.LL.llc in
    let sb, si, sj, sk =
      match List.find_exn paths ~f:(fun p -> List.length p = 4) with
      | [ sb; si; sj; sk ] -> (sb, si, sj, sk)
      | _ -> assert false
    in
    let ez, zsyms = Sched.expand_zero ~tn:d.Tensor.value in
    let zb, zi, zj = match zsyms with [ zb; zi; zj ] -> (zb, zi, zj) | _ -> assert false in
    let rz_b = Sched.Retype { axis = zb; ty = LL.Grid } in
    let sp_zi, _, zi_i = Sched.split ~axis:zi ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
    let sp_zi2, zi_w_hi, zi_w_lo =
      Sched.split ~axis:zi_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Workgroup
    in
    let sp_zj, zj_o, zj_i = Sched.split ~axis:zj ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
    let sp_zj2, zj_w, _zj_t =
      Sched.split ~axis:zj_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial
    in
    let z_swaps =
      [
        Sched.Swap { outer = zi_w_lo; inner = zj_o };
        Sched.Swap { outer = zi_w_hi; inner = zj_o };
        Sched.Swap { outer = zi_w_lo; inner = zj_w };
        Sched.Swap { outer = zi_w_hi; inner = zj_w };
      ]
    in
    let r_b = Sched.Retype { axis = sb; ty = LL.Grid } in
    let sp_i, _, i_i = Sched.split ~axis:si ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
    let sp_i2, i_w_hi, i_w_lo =
      Sched.split ~axis:i_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Workgroup
    in
    let sp_j, j_o, j_i = Sched.split ~axis:sj ~factor:32 ~outer:LL.Grid ~inner:LL.Serial in
    let sp_j2, j_w, j_t = Sched.split ~axis:j_i ~factor:4 ~outer:LL.Workgroup ~inner:LL.Serial in
    let sp_k, k_o, k_i = Sched.split ~axis:sk ~factor:8 ~outer:LL.Serial ~inner:LL.Serial in
    let m_swaps =
      [
        Sched.Swap { outer = i_w_lo; inner = j_o };
        Sched.Swap { outer = i_w_hi; inner = j_o };
        Sched.Swap { outer = i_w_lo; inner = j_w };
        Sched.Swap { outer = i_w_hi; inner = j_w };
        Sched.Swap { outer = j_t; inner = k_o };
        Sched.Swap { outer = j_t; inner = k_i };
      ]
    in
    [ ez; rz_b; sp_zi; sp_zi2; sp_zj; sp_zj2 ]
    @ z_swaps
    @ [ r_b; sp_i; sp_i2; sp_j; sp_j2; sp_k ]
    @ m_swaps
    @ [
        Sched.stage ~source:x.Tensor.value ~tile_loops:[ i_w_hi; i_w_lo; k_i ] ~shared:true ();
        Sched.stage ~source:w.Tensor.value ~tile_loops:[ k_i; j_w; j_t ] ~shared:true ();
        Sched.privatize ~accum_prec:Fn.id ~target:d.Tensor.value ~over:k_o;
        Sched.Unroll { axis = j_t; materialize = true };
      ]
  in
  let transform opt = Sched.apply (schedule opt) opt in
  let post = transform (Ll_test.captured_lowering ~name:"scp_3088_cap" comp) in
  p "gh3088: 4-then-8 fixture launches a (4, 8, 8) workgroup"
    (Array.equal Int.equal (LL.launch_dims post.LL.llc).block [| 4; 8; 8 |]);
  let wg_syms_at slot =
    LL.hardware_axes post.LL.llc
    |> List.filter_map ~f:(fun a ->
        if Poly.equal a.LL.ha_kind `Workgroup && Int.equal a.LL.ha_slot slot then Some a.LL.ha_index
        else None)
  in
  let slot0_syms = wg_syms_at 0 and slot1_syms = wg_syms_at 1 in
  let w_reads =
    LL.affine_accesses post.LL.llc
    |> List.filter ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) ->
        (not a.a_write) && (not a.a_whole) && Ir.Tnode.equal a.a_tn w.Tensor.value)
  in
  let coeff_on sym coeff = function
    | Ir.Indexing.Iterator s -> coeff = 1 && Ir.Indexing.equal_symbol sym s
    | Ir.Indexing.Affine { symbols; _ } ->
        List.exists symbols ~f:(fun (c, s) -> c = coeff && Ir.Indexing.equal_symbol sym s)
    | Ir.Indexing.Fixed_idx _ | Ir.Indexing.Sub_axis | Ir.Indexing.Concat _ -> false
  in
  let guards = ref [] and step2_syms = ref [] in
  Ll_test.walk post.LL.llc ~on_stmt:(function
    | LL.If { cond = c, _; body } -> guards := (c, body) :: !guards
    | LL.For_loop { axis = Serial; index; from_ = 0; to_ = 1; _ } ->
        step2_syms := index :: !step2_syms
    | _ -> ());
  p_all ~min:1 "gh3088: slot 0 (width 4) divides w's unit-stride K loop in two steps" w_reads
    ~f:(fun a ->
      let minor = Ir.Indexing.Index_vec.get a.a_map 1 in
      List.exists slot0_syms ~f:(fun s -> coeff_on s 1 minor)
      && (not (List.exists slot1_syms ~f:(fun s -> coeff_on s 1 minor)))
      && List.exists !step2_syms ~f:(fun s -> coeff_on s 4 minor));
  p "gh3088: slot 1 (width 8) drops onto w's J loop under guard t < 4, leaving x unguarded"
    (match !guards with
    | [ (LL.Binop (Cmplt, (Embed_index (Iterator t), _), (Constant 4., _)), body) ] ->
        let reads = ref [] in
        Ll_test.walk body ~on_get:(fun tn -> reads := tn :: !reads);
        List.equal Ir.Tnode.equal !reads [ w.Tensor.value ]
        && List.exists slot1_syms ~f:(Ir.Indexing.equal_symbol t)
        && (not (List.is_empty w_reads))
        && List.for_all w_reads ~f:(fun a ->
            let major = Ir.Indexing.Index_vec.get a.a_map 0 in
            coeff_on t 1 major)
    | _ -> false);
  let stores = Ll_test.tile_store_partitions ~tiles:post.LL.workgroup_shared post.LL.llc in
  p_all ~min:2 "gh3088: both tile stores are partitioned across all three workgroup axes" stores
    ~f:(fun (n_wg, named_all) -> n_wg = 3 && named_all);
  let gpu_leg = Verdict.leg ~when_:has_shared ~on:backend_name () in
  in_leg ~leg:gpu_leg "gh3088: executed 4-then-8 fixture matches the serial reference" (fun label ->
      let ctx, routine =
        Context.compile ~name:"scp_3088_4then8"
          ~lowered_transform:(fun o -> [ transform o ])
          (Context.auto ()) comp Ir.Indexing.Empty
      in
      let prefill = Array.init (b * m * n) ~f:(fun c -> Float.of_int (1000 + c)) in
      let ctx = Context.set_values ctx d.Tensor.value prefill in
      let ctx = Context.run ctx routine in
      p_close label (Context.get_values ctx d.Tensor.value) want ~tol:(fun _ -> 0.))
