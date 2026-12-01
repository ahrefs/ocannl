(* gh-ocannl-2535: HIP emits [#pragma nounroll] on multi-iteration guarded barrier-carrying outer
   reduction loops ([Low_level.contains_barrier] && [Low_level.contains_if]) behind
   [Ir.Backend_intf.backend_facts.disables_barrier_loop_unroll], preventing hiprtc from unrolling
   the outer [k_o] loop across guarded staging copies and [__syncthreads()] and spilling VGPRs on
   uncoalesced [64x64x8/4x4] contractions ([outproj] shape: [d[b,s,j] += w[j,h,e] * x[b,s,h,e]]).
   Branchless barrier-carrying loops (e.g. [32x32x8/4x4]) stay unannotated so hiprtc can fold
   offsets without raising VGPR count.

   Pins: - Executed parity on every backend (discriminating inputs varying with every coordinate):
   both the guarded [64x64x8/4x4] and branchless [32x32x8/4x4] blocktiles match the unscheduled
   reference. - Emitted-code pin via [Test_utils.Generated]: on HIP, [64x64x8/4x4] annotates the two
   outer guarded barrier loops ([h] = 0..7 and [e_o] = 0..3) and no inner loop, while [32x32x8/4x4]
   emits no [#pragma nounroll]; on non-HIP backends neither emits [#pragma nounroll]. - In-memory
   [Hip_syntax] vs [Cuda_syntax] rendering pins via [Ll_test]: exact annotated loop variable
   identities (with negative control moving a pragma onto the barrier-free inner loop), branchless
   barrier omission, single-iteration omission, and [Scan_loop] coverage. - HIP schedule-cache
   identity pin: flipping [disables_barrier_loop_unroll] changes [Cuda_like_config.Hip.codegen_tag]
   and [Schedule_cache.codegen_tag]. - HIP HSACO disassembly leg via [Test_utils.Asm_census]: the
   compiled [64x64x8/4x4] kernel keeps its 2 logical barriers un-unrolled (not 8) with 0 scratch
   spill instructions. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module BI = Ir.Backend_intf
module CLC = Ir.Cuda_like_config
module SC = Ir.Schedule_cache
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

(* [outproj]-shaped multi-axis contraction: M = 64 (s), N = 64 (j), K = 8 (h) * 32 (e). *)
let nb, ns, nj, nh, ne = (2, 64, 64, 8, 32)

let cell idx =
  let acc = Array.foldi idx ~init:0 ~f:(fun pos acc v -> acc + (v * (pos + 3))) in
  Float.of_int (1 + (acc % 11) - 5) *. 0.125

(* Parse [for (int <var> = <from>; <var> <= <to>; ...)] into [(var, to_)]. *)
let parse_for_header line =
  match String.chop_prefix line ~prefix:"for (int " with
  | None -> None
  | Some rest -> (
      match String.split rest ~on:';' with
      | init_part :: cond_part :: _ -> (
          let var_opt =
            match String.split (String.strip init_part) ~on:'=' with
            | [ lhs; _ ] -> Some (String.strip lhs)
            | _ -> None
          in
          let bound_opt =
            match String.lsplit2 (String.strip cond_part) ~on:'=' with
            | Some (lhs, rhs) when String.is_suffix (String.strip lhs) ~suffix:"<" ->
                Int.of_string_opt (String.strip rhs)
            | _ -> None
          in
          match (var_opt, bound_opt) with Some v, Some hi -> Some (v, hi) | _ -> None)
      | _ -> None)

(* Return [Some headers] where [headers] is the ordered list of [(loop_var, upper_bound)] for each
   [#pragma nounroll] line, or [None] if any pragma is not immediately followed by a parseable [for
   (int ...)] header. Also returns the total number of [for (] loops in [src]. *)
let annotated_for_headers src =
  let lines = Array.of_list (List.map (String.split_lines src) ~f:String.strip) in
  let for_count = ref 0 in
  let acc = ref [] in
  let malformed = ref false in
  for idx = 0 to Array.length lines - 1 do
    let l = lines.(idx) in
    if String.is_prefix l ~prefix:"for (" then Int.incr for_count;
    if String.equal l "#pragma nounroll" then
      if idx + 1 >= Array.length lines then malformed := true
      else
        match parse_for_header lines.(idx + 1) with
        | Some hdr -> acc := hdr :: !acc
        | None -> malformed := true
  done;
  let headers = if !malformed then None else Some (List.rev !acc) in
  (headers, !for_count)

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

let build_tiled_schedule ~bm ~bn ~bk ~tm ~tn ~w_tn ~x_tn ~d_tn (opt : LL.optimized) : Sched.schedule
    =
  let paths = Ll_test.nest_paths opt.LL.llc in
  (* Accumulation nest: [b; s; j; h; e] (5 loops). *)
  let accum = List.find_exn paths ~f:(fun p -> List.length p = 5) in
  let b_sym, s_sym, j_sym, h_sym, e_sym =
    match accum with [ b; s; j; h; e ] -> (b, s, j, h, e) | _ -> assert false
  in
  let ez, zsyms = Sched.expand_zero ~tn:d_tn in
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
          source = w_tn;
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
          source = x_tn;
          tile_loops = [ s_w; s_t; e_i ];
          shared = true;
          cooperative = None;
          hoisted = false;
          swizzle = None;
          pad_stride = Some 4;
          pipeline_depth = 1;
          tile_prec = None;
        };
      Sched.privatize ~accum_prec ~target:d_tn ~over:h_sym;
      Sched.Unroll { axis = s_t; materialize = true };
      Sched.Unroll { axis = j_t; materialize = true };
    ]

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
  let prefill = Array.init (nb * ns * nj) ~f:(fun c -> Float.of_int (1000 + c)) in
  p_all2 "the prefill differs from the unscheduled reference in every cell" prefill got_ref
    ~f:(fun a b -> Float.(a <> b));

  let run_tiled ~name ~bm ~bn ~bk ~tm ~tn =
    let%op d_tiled = w * x in
    Train.set_materialized d_tiled.Tensor.value;
    let tiled_comp = named name (Train.forward d_tiled) in
    let ctx_t = Context.auto () in
    let ctx_t, routine_t =
      Context.compile
        ~lowered_transform:(fun opt ->
          [
            Sched.apply
              (build_tiled_schedule ~bm ~bn ~bk ~tm ~tn ~w_tn:w.Tensor.value ~x_tn:x.Tensor.value
                 ~d_tn:d_tiled.Tensor.value opt)
              opt;
          ])
        ctx_t tiled_comp Ir.Indexing.Empty
    in
    let ctx_t = Context.set_values ctx_t d_tiled.Tensor.value prefill in
    let ctx_t = Context.run ctx_t routine_t in
    Context.get_values ctx_t d_tiled.Tensor.value
  in

  (* --- Guarded 64x64x8/4x4 blocktile (16x16 workgroup > bk=8 -> [if (ty < 8)] / [if (tx < 8)])
     --- *)
  let tiled_64_name = "hbln_tiled_64x64x8" in
  let got_64 = run_tiled ~name:tiled_64_name ~bm:64 ~bn:64 ~bk:8 ~tm:4 ~tn:4 in
  p_close "64x64x8/4x4 guarded staged contraction matches the unscheduled reference" got_64 got_ref
    ~tol:approx_tol;

  (* --- Branchless 32x32x8/4x4 blocktile (8x8 workgroup = bk=8 -> no [if] guards) --- *)
  let tiled_32_name = "hbln_tiled_32x32x8" in
  let got_32 = run_tiled ~name:tiled_32_name ~bm:32 ~bn:32 ~bk:8 ~tm:4 ~tn:4 in
  p_close "32x32x8/4x4 branchless staged contraction matches the unscheduled reference" got_32
    got_ref ~tol:approx_tol;

  (* --- Emitted codegen pins --- *)
  let src_64 = Generated.read tiled_64_name in
  let hdrs_64, for_64 = annotated_for_headers src_64 in
  let src_32 = Generated.read tiled_32_name in
  let hdrs_32, for_32 = annotated_for_headers src_32 in
  let expects_nounroll = facts.BI.disables_barrier_loop_unroll in
  let on_hip = String.equal backend_name "hip" in
  Stdio.eprintf
    "hip_barrier_loop_nounroll: disables_barrier_loop_unroll=%b 64x64_annotated=%d (for=%d) \
     32x32_annotated=%d (for=%d) (not part of the golden)\n\
     %!"
    expects_nounroll
    (Option.value_map hdrs_64 ~default:(-1) ~f:List.length)
    for_64
    (Option.value_map hdrs_32 ~default:(-1) ~f:List.length)
    for_32;
  p "disables_barrier_loop_unroll holds on HIP and not on other backends"
    (Bool.equal expects_nounroll on_hip);
  let bounds_64 = Option.map hdrs_64 ~f:(List.map ~f:snd) in
  p
    "emitted 64x64x8/4x4 guarded kernel annotates only the h (0..7) and e_o (0..3) loops on HIP \
     and none elsewhere"
    (if expects_nounroll then
       Option.equal (List.equal Int.equal) bounds_64 (Some [ 7; 3 ]) && for_64 > 2
     else Option.equal (List.equal Int.equal) bounds_64 (Some []));
  p "emitted 32x32x8/4x4 branchless barrier kernel emits no #pragma nounroll on any backend"
    (Option.equal (List.equal Int.equal) (Option.map hdrs_32 ~f:(List.map ~f:snd)) (Some [])
    && for_32 > 2);

  (* --- In-memory HIP vs CUDA rendering pins --- *)
  let module Cs = Ir.C_syntax in
  let module Input = struct
    let procs = [||]
  end in
  let module Cuda_cfg =
    CLC.Make
      (struct
        include CLC.Cuda

        let builtins = []
        let extra_blacklist = []
      end)
      (Input)
  in
  let module Hip_cfg =
    CLC.Make
      (struct
        include CLC.Hip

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
  let guarded_barrier_body =
    LL.unflat_lines
      [
        Ll_test.if_idx
          (Ll_test.lt (Ll_test.embed wg_i) (Ll_test.ic 8))
          (Ll_test.set tile_tn [| Ll_test.iter wg_i |] (Ll_test.c 1.0));
        LL.Workgroup_barrier;
        Ll_test.loop ~upto:3 inner_no_bar
          (Ll_test.set out_tn [| Ll_test.iter wg_i |] (Ll_test.get tile_tn [| Ll_test.iter wg_i |]));
        LL.Workgroup_barrier;
      ]
  in
  let branchless_barrier_body =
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
  let annotated_vars src =
    let hdrs, _ = annotated_for_headers src in
    Option.map hdrs ~f:(List.map ~f:fst)
  in
  let sym_name = Ir.Indexing.symbol_ident in
  let nested_guarded =
    Ll_test.loop ~upto:7 outer_k (Ll_test.loop ~upto:3 inner_k guarded_barrier_body)
  in
  let nested_branchless =
    Ll_test.loop ~upto:7 outer_k (Ll_test.loop ~upto:3 inner_k branchless_barrier_body)
  in
  let one_iter_guarded = Ll_test.loop ~upto:0 one_iter_k guarded_barrier_body in
  let scan_guarded = Ll_test.scan ~upto:3 scan_i ~carried:[] guarded_barrier_body in
  let scan_branchless = Ll_test.scan ~upto:3 scan_i ~carried:[] branchless_barrier_body in
  let hip_nested_src = render_with Hip_syntax.compile_proc "hip_nested_bar" nested_guarded in
  let expected_nested_vars = Some [ sym_name outer_k; sym_name inner_k ] in
  p
    "HIP annotates exact outer_k and inner_k loop headers on guarded nested barrier loops and not \
     inner_no_bar"
    (Option.equal (List.equal String.equal) (annotated_vars hip_nested_src) expected_nested_vars);
  (* Negative control: moving the pragma from [inner_k] onto the barrier-free [inner_no_bar] loop
     keeps pragma count = 2 before [for (] lines, yet fails the header-identity matcher. *)
  let misplaced_src =
    let lines = String.split_lines hip_nested_src in
    let inner_k_pat = "for (int " ^ sym_name inner_k ^ " = " in
    let inner_no_bar_pat = "for (int " ^ sym_name inner_no_bar ^ " = " in
    let rec rewrite = function
      | p_line :: f_line :: rest
        when String.equal (String.strip p_line) "#pragma nounroll"
             && String.is_prefix (String.strip f_line) ~prefix:inner_k_pat ->
          f_line :: rewrite rest
      | f_line :: rest when String.is_prefix (String.strip f_line) ~prefix:inner_no_bar_pat ->
          "#pragma nounroll" :: f_line :: rewrite rest
      | line :: rest -> line :: rewrite rest
      | [] -> []
    in
    String.concat ~sep:"\n" (rewrite lines)
  in
  let misplaced_vars = annotated_vars misplaced_src in
  p "misplaced-pragma negative control still counts 2 pragmas but fails header identity"
    (Option.equal (List.equal String.equal) misplaced_vars
       (Some [ sym_name outer_k; sym_name inner_no_bar ])
    && not (Option.equal (List.equal String.equal) misplaced_vars expected_nested_vars));
  p "CUDA emits no #pragma nounroll on the same guarded nested barrier loops"
    (Option.equal (List.equal String.equal)
       (annotated_vars (render_with Cuda_syntax.compile_proc "cuda_nested_bar" nested_guarded))
       (Some []));
  p "HIP omits #pragma nounroll on branchless nested barrier loops"
    (Option.equal (List.equal String.equal)
       (annotated_vars
          (render_with Hip_syntax.compile_proc "hip_nested_branchless" nested_branchless))
       (Some []));
  p "HIP omits #pragma nounroll on a single-iteration guarded barrier loop"
    (Option.equal (List.equal String.equal)
       (annotated_vars (render_with Hip_syntax.compile_proc "hip_one_iter" one_iter_guarded))
       (Some []));
  p "HIP annotates a multi-iteration guarded barrier Scan_loop and omits branchless and CUDA scans"
    (Option.equal (List.equal String.equal)
       (annotated_vars (render_with Hip_syntax.compile_proc "hip_scan_guarded" scan_guarded))
       (Some [ sym_name scan_i ])
    && Option.equal (List.equal String.equal)
         (annotated_vars
            (render_with Hip_syntax.compile_proc "hip_scan_branchless" scan_branchless))
         (Some [])
    && Option.equal (List.equal String.equal)
         (annotated_vars (render_with Cuda_syntax.compile_proc "cuda_scan_guarded" scan_guarded))
         (Some []));

  (* --- HIP schedule-cache identity pin --- *)
  let hip_facts_on = BI.hip_facts in
  let hip_facts_off = { BI.hip_facts with disables_barrier_loop_unroll = false } in
  let hip_tag_on = CLC.Hip.codegen_tag ~facts:hip_facts_on ~target_archs:[] () in
  let hip_tag_off = CLC.Hip.codegen_tag ~facts:hip_facts_off ~target_archs:[] () in
  let caps = BI.no_codegen_capabilities in
  let sc_tag_on =
    SC.codegen_tag ~facts:hip_facts_on
      ~limits:{ BI.no_hardware_limits with codegen_tag = Some hip_tag_on }
      ~capabilities:caps ()
  in
  let sc_tag_off =
    SC.codegen_tag ~facts:hip_facts_off
      ~limits:{ BI.no_hardware_limits with codegen_tag = Some hip_tag_off }
      ~capabilities:caps ()
  in
  p "HIP codegen_tag and Schedule_cache.codegen_tag distinguish guarded-barrier-nounroll regimes"
    (String.is_substring hip_tag_on ~substring:"/guarded-barrier-nounroll"
    && (not (String.is_substring hip_tag_off ~substring:"/guarded-barrier-nounroll"))
    && not (String.equal sc_tag_on sc_tag_off));

  p "logical barrier counter counts one per gfx11 s_barrier and one per gfx12 signal/wait pair"
    (count_logical_barriers "\ts_barrier\n\ts_barrier\n" = 2
    && count_logical_barriers
         "\ts_barrier_signal -1\n\ts_barrier_wait -1\n\ts_barrier_signal -1\n\ts_barrier_wait -1\n"
       = 2);

  (* --- HIP HSACO disassembly pin --- *)
  let hip_leg = Verdict.leg ~when_:on_hip ~on:backend_name () in
  let hip_objdump_leg =
    Verdict.sub_leg ~aggregation:`Environment hip_leg
      ~when_:(lazy (Option.is_some (Asm.find_amdgpu_objdump ())))
      ~on:"a host without llvm-objdump"
  in
  Verdict.in_leg ~leg:hip_objdump_leg
    "on HIP, the compiled 64x64x8/4x4 HSACO keeps 2 logical barriers and 0 scratch spills"
    (fun label ->
      let artifact = Generated.path ~ext:".hsaco" tiled_64_name in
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
