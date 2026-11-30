(* gh-ocannl-2535: HIP emits [#pragma nounroll] on multi-iteration barrier-carrying outer reduction
   loops behind [Ir.Backend_intf.backend_facts.disables_barrier_loop_unroll], preventing hiprtc from
   unrolling the outer [k_o] loop across [__syncthreads()] and spilling VGPRs on uncoalesced
   [64x64x8/4x4] contractions ([outproj] shape: [d[b,s,j] += w[j,h,e] * x[b,s,h,e]]).

   Three pins: - Executed parity on every backend (discriminating inputs varying with every
   coordinate): the staged [64x64x8/4x4] blocktile matches the unscheduled reference. - Emitted-code
   pin via [Test_utils.Generated]: [#pragma nounroll] appears immediately before both
   barrier-carrying outer reduction loops ([h] and [e_o]) and never on the inner barrier-free loops
   when [disables_barrier_loop_unroll] holds (HIP), and nowhere otherwise (CUDA, Metal, cc). - HIP
   HSACO disassembly leg via [Test_utils.Asm_census]: the compiled [64x64x8/4x4] kernel keeps its 2
   [s_barrier] instructions un-unrolled (not 8) with 0 scratch spill instructions. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Asgns = Ir.Assignments
module Generated = Test_utils.Generated
module Asm = Test_utils.Asm_census

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let facts = Context.backend_facts_of_name backend_name
let () = Generated.init ~backend_name
let accum_prec = Ll_test.backend_accum_prec
let approx_tol _ = 1e-2

let nonzero name (a : float array) =
  if not (Array.exists a ~f:(fun x -> Float.(x <> 0.))) then
    failwith (name ^ ": the reference is all zeros — parity checks against it are vacuous");
  a

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* [outproj]-shaped multi-axis contraction: M = 64 (s), N = 64 (j), K = 8 (h) * 32 (e). Tiled with
   64x64x8/4x4: 16x16 workgroup, h = 0..7, e_o = 0..3, e_i = 0..7, partition guards [if (ty < 8)] /
   [if (tx < 8)] on the staged copies -- the exact inner structure that caused hiprtc to 4x-unroll
   [e_o] and spill 110 VGPRs at [outproj:256]. *)
let nb, ns, nj, nh, ne = (2, 64, 64, 8, 32)
let bm, bn, bk, tm, tn = (64, 64, 8, 4, 4)

let cell idx =
  let acc = Array.foldi idx ~init:0 ~f:(fun pos acc v -> acc + (v * (pos + 3))) in
  Float.of_int (1 + (acc % 11) - 5) *. 0.125

let nounroll_stats src =
  let lines = Array.of_list (List.map (String.split_lines src) ~f:String.strip) in
  let nounroll_count = ref 0 in
  let all_before_for = ref true in
  let for_count = ref 0 in
  for idx = 0 to Array.length lines - 1 do
    let l = lines.(idx) in
    if String.is_prefix l ~prefix:"for (" then Int.incr for_count;
    if String.equal l "#pragma nounroll" then (
      Int.incr nounroll_count;
      if idx + 1 >= Array.length lines || not (String.is_prefix lines.(idx + 1) ~prefix:"for (")
      then all_before_for := false)
  done;
  (!nounroll_count, !all_before_for, !for_count)

let first_token line =
  let trimmed = String.strip line in
  match String.lfindi trimmed ~f:(fun _ c -> Char.is_whitespace c) with
  | None -> trimmed
  | Some idx -> String.prefix trimmed idx

let count_logical_barriers dump =
  (* GCN/CDNA/RDNA1-3.5 lower each [__syncthreads()] to one [s_barrier]; RDNA4 (gfx12) lowers it to
     an [s_barrier_signal]/[s_barrier_wait] pair. Counting [s_barrier] and [s_barrier_wait] counts
     one logical barrier per [__syncthreads()] on both. *)
  List.count (String.split_lines dump) ~f:(fun line ->
      match first_token line with "s_barrier" | "s_barrier_wait" -> true | _ -> false)

let count_scratch_spills dump =
  List.count (String.split_lines dump) ~f:(fun line ->
      String.is_prefix (first_token line) ~prefix:"scratch_")

let has_llvm_objdump () =
  let is_exec p =
    (not (String.is_empty p))
    && Stdlib.Sys.file_exists p
    && (not (Stdlib.Sys.is_directory p))
    &&
      try
        Unix.access p [ Unix.X_OK ];
        true
      with Unix.Unix_error _ -> false
  in
  let versioned =
    try
      Stdlib.Sys.readdir "/usr/lib" |> Array.to_list
      |> List.filter_map ~f:(fun d ->
          Option.bind (String.chop_prefix d ~prefix:"llvm-") ~f:Int.of_string_opt
          |> Option.map ~f:(fun _ -> "/usr/lib/" ^ d ^ "/bin/llvm-objdump"))
    with Sys_error _ -> []
  in
  let fixed =
    [ "/opt/rocm/llvm/bin/llvm-objdump"; "/opt/rocm/lib/llvm/bin/llvm-objdump" ] @ versioned
  in
  let names = [ "llvm-objdump"; "llvm-objdump-21"; "llvm-objdump-20"; "llvm-objdump-19" ] in
  let path_dirs =
    Option.value_map (Stdlib.Sys.getenv_opt "PATH") ~default:[]
      ~f:(String.split ~on:(if Stdlib.Sys.win32 then ';' else ':'))
  in
  let from_path =
    List.concat_map path_dirs ~f:(fun d ->
        List.concat_map names ~f:(fun n ->
            if Stdlib.Sys.win32 then
              [ Stdlib.Filename.concat d (n ^ ".exe"); Stdlib.Filename.concat d n ]
            else [ Stdlib.Filename.concat d n ]))
  in
  List.exists (fixed @ from_path) ~f:is_exec

let () =
  Stdio.eprintf "hip_barrier_loop_nounroll: on the %s backend (not part of the golden)\n%!"
    backend_name;
  let w = NTDSL.init ~l:"hbln_w" ~prec:Ir.Ops.single ~o:[ nj ] ~i:[ nh; ne ] ~f:cell () in
  let x = NTDSL.init ~l:"hbln_x" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ nh; ne ] ~f:cell () in

  (* --- Unscheduled reference --- *)
  let%op d_ref = w * x in
  Train.set_materialized d_ref.Tensor.value;
  let ref_comp = named "hbln_ref" (Train.forward d_ref) in
  let ctx_ref = Context.auto () in
  let ctx_ref, routine_ref =
    Context.compile ~lowered_transform:(fun opt -> [ opt ]) ctx_ref ref_comp Ir.Indexing.Empty
  in
  let ctx_ref = Context.run ctx_ref routine_ref in
  let got_ref = nonzero "hbln_ref" (Context.get_values ctx_ref d_ref.Tensor.value) in

  (* --- Staged 64x64x8/4x4 blocktile --- *)
  let%op d_tiled = w * x in
  Train.set_materialized d_tiled.Tensor.value;
  let tiled_name = "hbln_tiled_64x64x8" in
  let tiled_comp = named tiled_name (Train.forward d_tiled) in
  let build_schedule (opt : LL.optimized) : Sched.schedule =
    let paths = Ll_test.nest_paths opt.LL.llc in
    (* Accumulation nest: [b; s; j; h; e] (5 loops). *)
    let accum = List.find_exn paths ~f:(fun p -> List.length p = 5) in
    let b_sym, s_sym, j_sym, h_sym, e_sym =
      match accum with [ b; s; j; h; e ] -> (b, s, j, h, e) | _ -> assert false
    in
    let ez, zsyms = Sched.expand_zero ~tn:d_tiled.Tensor.value in
    let zb, zs, zj = match zsyms with [ b; s; j ] -> (b, s, j) | _ -> assert false in
    let sp_zs, _, zs_i = Sched.split ~axis:zs ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
    let sp_zs2, _, _ = Sched.split ~axis:zs_i ~factor:tm ~outer:LL.Workgroup ~inner:LL.Serial in
    let sp_zj, _, zj_i = Sched.split ~axis:zj ~factor:bn ~outer:LL.Grid ~inner:LL.Serial in
    let sp_zj2, _, _ = Sched.split ~axis:zj_i ~factor:tn ~outer:LL.Workgroup ~inner:LL.Serial in
    let sp_s, _, s_i = Sched.split ~axis:s_sym ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
    let sp_s2, s_w, s_t = Sched.split ~axis:s_i ~factor:tm ~outer:LL.Workgroup ~inner:LL.Serial in
    let sp_j, j_o, j_i = Sched.split ~axis:j_sym ~factor:bn ~outer:LL.Grid ~inner:LL.Serial in
    let sp_j2, j_w, j_t = Sched.split ~axis:j_i ~factor:tn ~outer:LL.Workgroup ~inner:LL.Serial in
    let sp_e, e_o, e_i = Sched.split ~axis:e_sym ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
    let sink sym below = List.map below ~f:(fun inner -> Sched.Swap { outer = sym; inner }) in
    let swaps = sink s_t [ j_o; j_w; j_t; h_sym; e_o; e_i ] @ sink j_t [ h_sym; e_o; e_i ] in
    [
      ez;
      Sched.Retype { axis = zb; ty = LL.Grid };
      sp_zs;
      sp_zs2;
      sp_zj;
      sp_zj2;
      Sched.Retype { axis = b_sym; ty = LL.Grid };
      sp_s;
      sp_s2;
      sp_j;
      sp_j2;
      sp_e;
    ]
    @ swaps
    @ [
        Sched.Stage
          {
            source = w.Tensor.value;
            tile_loops = [ e_i; j_w; j_t ];
            shared = true;
            cooperative = None;
            hoisted = false;
            swizzle = None;
            pad_stride = Some 4;
            pipeline_depth = 1;
            tile_prec = None;
          };
        Sched.Stage
          {
            source = x.Tensor.value;
            tile_loops = [ s_w; s_t; e_i ];
            shared = true;
            cooperative = None;
            hoisted = false;
            swizzle = None;
            pad_stride = Some 4;
            pipeline_depth = 1;
            tile_prec = None;
          };
        Sched.privatize ~accum_prec ~target:d_tiled.Tensor.value ~over:h_sym;
        Sched.Unroll { axis = s_t; materialize = true };
        Sched.Unroll { axis = j_t; materialize = true };
      ]
  in
  let prefill = Array.init (nb * ns * nj) ~f:(fun c -> Float.of_int (1000 + c)) in
  p_all2 "the prefill differs from the unscheduled reference in every cell" prefill got_ref
    ~f:(fun a b -> Float.(a <> b));
  let ctx_t = Context.auto () in
  let ctx_t, routine_t =
    Context.compile
      ~lowered_transform:(fun opt -> [ Sched.apply (build_schedule opt) opt ])
      ctx_t tiled_comp Ir.Indexing.Empty
  in
  let ctx_t = Context.set_values ctx_t d_tiled.Tensor.value prefill in
  let ctx_t = Context.run ctx_t routine_t in
  let got_tiled = Context.get_values ctx_t d_tiled.Tensor.value in
  p_close "64x64x8/4x4 staged contraction matches the unscheduled reference" got_tiled got_ref
    ~tol:approx_tol;

  (* --- Emitted codegen pin --- *)
  let src = Generated.read tiled_name in
  let nounroll_count, all_before_for, for_count = nounroll_stats src in
  Stdio.eprintf
    "hip_barrier_loop_nounroll: disables_barrier_loop_unroll=%b nounroll=%d all_before_for=%b \
     for_loops=%d (not part of the golden)\n\
     %!"
    facts.Ir.Backend_intf.disables_barrier_loop_unroll nounroll_count all_before_for for_count;
  let expects_nounroll = facts.Ir.Backend_intf.disables_barrier_loop_unroll in
  let on_hip = String.equal backend_name "hip" in
  p "disables_barrier_loop_unroll holds on HIP and not on other backends"
    (Bool.equal expects_nounroll on_hip);
  p "emitted #pragma nounroll count matches the backend's disables_barrier_loop_unroll fact"
    (if expects_nounroll then nounroll_count = 2 && all_before_for && for_count > 2
     else nounroll_count = 0);

  (* --- In-memory HIP vs CUDA rendering pins (nested loops, single-iter loop, Scan_loop) --- *)
  let module Cs = Ir.C_syntax in
  let module Input = struct
    let procs = [||]
  end in
  let module Cuda_cfg =
    Ir.Cuda_like_config.Make
      (struct
        include Ir.Cuda_like_config.Cuda

        let builtins = []
        let extra_blacklist = []
      end)
      (Input)
  in
  let module Hip_cfg =
    Ir.Cuda_like_config.Make
      (struct
        include Ir.Cuda_like_config.Hip

        let builtins = []
        let extra_blacklist = []
      end)
      (Input)
  in
  let module Cuda_syntax = Cs.C_syntax (Cuda_cfg) in
  let module Hip_syntax = Cs.C_syntax (Hip_cfg) in
  let render_doc doc =
    let buf = Buffer.create 256 in
    PPrint.ToBuffer.pretty 1.0 110 buf doc;
    Buffer.contents buf
  in
  let mk = Ll_test.node_factory ~first_id:980_000_000 ~dims:[| 16 |] () in
  let out_tn = mk "out" in
  Ll_test.materialize out_tn;
  let tile_tn = mk "tile" in
  let wg_i = Ll_test.sym () in
  let outer_k = Ll_test.sym () in
  let inner_k = Ll_test.sym () in
  let inner_no_bar = Ll_test.sym () in
  let one_iter_k = Ll_test.sym () in
  let scan_i = Ll_test.sym () in
  let barrier_body =
    LL.unflat_lines
      [
        Ll_test.set tile_tn [| Ll_test.iter wg_i |] (Ll_test.c 1.0);
        LL.Workgroup_barrier;
        Ll_test.loop ~upto:3 inner_no_bar
          (Ll_test.set out_tn [| Ll_test.iter wg_i |] (Ll_test.get tile_tn [| Ll_test.iter wg_i |]));
        LL.Workgroup_barrier;
      ]
  in
  let wrap_wg body = Ll_test.loop ~upto:15 ~axis:LL.Workgroup wg_i body in
  let make_opt name llc =
    let o = Ll_test.optimize ~materialized:[ out_tn ] ~name (wrap_wg llc) in
    { o with workgroup_shared = Set.singleton (module Tn) tile_tn }
  in
  let render_with compile_proc name llc =
    let _, doc, _ = compile_proc ~name [] (make_opt name llc) in
    render_doc doc
  in
  let nested_loops = Ll_test.loop ~upto:7 outer_k (Ll_test.loop ~upto:3 inner_k barrier_body) in
  let one_iter_loop = Ll_test.loop ~upto:0 one_iter_k barrier_body in
  let scan_loop =
    LL.Scan_loop
      {
        index = scan_i;
        from_ = 0;
        to_ = 3;
        direction = LL.Forward;
        carried = [];
        body = barrier_body;
      }
  in
  let hip_nested_n, hip_nested_ok, _ =
    nounroll_stats (render_with Hip_syntax.compile_proc "hip_nested_bar" nested_loops)
  in
  let cuda_nested_n, _, _ =
    nounroll_stats (render_with Cuda_syntax.compile_proc "cuda_nested_bar" nested_loops)
  in
  p
    "HIP emits #pragma nounroll before both multi-iteration barrier loops and not the inner \
     barrier-free loop"
    (hip_nested_n = 2 && hip_nested_ok);
  p "CUDA emits no #pragma nounroll on the same nested barrier loops" (cuda_nested_n = 0);
  let hip_one_n, _, _ =
    nounroll_stats (render_with Hip_syntax.compile_proc "hip_one_iter" one_iter_loop)
  in
  p "HIP omits #pragma nounroll on a single-iteration barrier loop" (hip_one_n = 0);
  let hip_scan_n, hip_scan_ok, _ =
    nounroll_stats (render_with Hip_syntax.compile_proc "hip_scan_bar" scan_loop)
  in
  let cuda_scan_n, _, _ =
    nounroll_stats (render_with Cuda_syntax.compile_proc "cuda_scan_bar" scan_loop)
  in
  p "HIP emits #pragma nounroll on a multi-iteration barrier-carrying Scan_loop and CUDA does not"
    (hip_scan_n = 1 && hip_scan_ok && cuda_scan_n = 0);
  p "logical barrier counter counts one per gfx11 s_barrier and one per gfx12 signal/wait pair"
    (count_logical_barriers "\ts_barrier\n\ts_barrier\n" = 2
    && count_logical_barriers
         "\ts_barrier_signal -1\n\ts_barrier_wait -1\n\ts_barrier_signal -1\n\ts_barrier_wait -1\n"
       = 2);

  (* --- HIP HSACO disassembly pin --- *)
  let hip_leg = Verdict.leg ~when_:on_hip ~on:backend_name () in
  let hip_objdump_leg =
    Verdict.sub_leg ~aggregation:`Environment hip_leg
      ~when_:(lazy (has_llvm_objdump ()))
      ~on:"a host without llvm-objdump"
  in
  Verdict.in_leg ~leg:hip_objdump_leg
    "on HIP, the compiled 64x64x8/4x4 HSACO keeps 2 logical barriers and 0 scratch spills"
    (fun label ->
      let artifact = Generated.path ~ext:".hsaco" tiled_name in
      let ok =
        match Asm.disassemble_gpu Asm.Amdgpu ~artifact with
        | Error why ->
            Stdio.eprintf
              "hip_barrier_loop_nounroll: HSACO disassembly failed: %s (not part of the golden)\n%!"
              why;
            false
        | Ok (dump, toolchain) ->
            let barriers = count_logical_barriers dump in
            let scratches = count_scratch_spills dump in
            Stdio.eprintf
              "hip_barrier_loop_nounroll: HSACO (%s): barriers=%d scratch_=%d (not part of the \
               golden)\n\
               %!"
              toolchain barriers scratches;
            barriers = 2 && scratches = 0
      in
      p label ok)
