(* gh-ocannl-1205, gh-ocannl-1255: the schedule-level shared-memory estimate counts the workgroup
   memory a kernel's tile-MMA emission scopes declare beside the staged tiles. Metal's converted
   destination boundary (a float accumulator over half storage under [Fp16_wide], gh-ocannl-1075)
   reads a coordinate table in [threadgroup] memory. Before gh-ocannl-1205 the estimate summed the
   staged tiles alone, so a candidate that fit them but not the table reached backend compilation,
   where [newComputePipelineStateWithFunction] refused it (measured on an M4 Max) — then an untyped
   [Failure], a fatal to a search; since gh-ocannl-1226 a typed [Backend_link] decline, but the gate
   refuses before compiling anything. Since gh-ocannl-1255 the table (the same 0..63 everywhere) is
   declared once per kernel rather than once per scope, and the estimate charges it once per kernel.

   The legs work at the device's own limit [L], on a staged + tensorized uniform-half matmul whose
   accumulator is a resident fragment across two [k_o] blocks (one converted scope).

   R, the refusal: staged tiles of exactly [L] bytes. Under [Fp16_auto] the triple converts nothing,
   so the kernel compiles, links and runs at the limit, tensorized (the control: the tiles alone fit
   and the staged accounting is exact there). Under [Fp16_wide] the same schedule is refused at
   [Hardware_limits], before any backend compilation, requesting [L + scratch], where [scratch] is
   the backend's own [mma_kernel_workgroup_bytes] for the triple (positive on Metal).

   F, the fit at the limit, with TWO converted scopes: under [Fp16_wide], tiles of [L - scratch]
   bytes (an A-tile stride pad makes the sum land exactly), and the kernel's code run twice in
   sequence (each copy a scope of its own, the second recomputing the same product), so the estimate
   is exactly [L] only because the table is charged once. It compiles, links and runs, so the
   compiled kernel's own static allocation is not above the estimate (Metal's pipeline creation
   would refuse it otherwise), and its values are the product's. The emitted source declares one
   table for the two scopes.

   The scratch size is never restated here: it is read off the capability the emitter derives it
   from. Only Metal converts at a threadgroup-resident boundary; elsewhere the legs are skipped. *)

(* cc-fp-contract: not-cc -- every device bitwise claim is in a Metal-only leg; on cc it skips *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Sched = Ir.Schedule
module SO = Ir.Schedule_outcome
module Asgns = Ir.Assignments
module Numerics = Ir.Numerics
open Verdict.Claims

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_metal = String.is_substring backend_name ~substring:"metal"

module Generated = Test_utils.Generated

let () = Generated.init ~backend_name

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* The lane width, the row block and the column extent. The zeroing nest's column loop is the
   [Workgroup] axis, and barrier-strength uniformity requires it to equal the lane loop's extent
   once a [Tile_mma] is present, so the column extent is the width. *)
let simd_width = 32
let bm = 32
let n = simd_width
let m = 2 * bm
let half_bytes = Ir.Ops.prec_in_bytes Ir.Ops.half

(* Staged bytes of the two tiles: A is [bm x bk] (minor dim padded to [a_ld]), B is [bk x n]. *)
let staged_bytes ~bk ~a_ld = half_bytes * ((bm * a_ld) + (bk * n))

(* The staged + tensorized composition of schedule_mma_matmul (lane-aware [Stage] of both operands
   at [k_o], the [i_i x j x k_i] micro-kernel tensorized), with the k block [bk] and an optional
   stride pad on the A tile. *)
let staged_schedule ~bk ~a_pad ~out ~src_a ~src_b (opt : LL.optimized) : Sched.schedule =
  let paths = Ll_test.nest_paths opt.LL.llc in
  let i, j, k =
    match List.find_exn paths ~f:(fun p -> List.length p = 3) with
    | [ i; j; k ] -> (i, j, k)
    | _ -> assert false
  in
  let ez, zsyms = Sched.expand_zero ~tn:out in
  let zi, zj = match zsyms with [ zi; zj ] -> (zi, zj) | _ -> assert false in
  let sp_zi, _, _ = Sched.split ~axis:zi ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
  let rz = Sched.Retype { axis = zj; ty = LL.Workgroup } in
  let sp_i, _, i_i = Sched.split ~axis:i ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
  let sp_k, k_o, k_i = Sched.split ~axis:k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
  let tz, _lane = Sched.tensorize ~i:i_i ~j ~k:k_i ~simd_width () in
  let stage ?pad_stride source tile_loops =
    Sched.Stage
      {
        source;
        tile_loops;
        shared = true;
        cooperative = Some simd_width;
        hoisted = false;
        swizzle = None;
        pad_stride;
        pipeline_depth = 1;
        tile_prec = None;
      }
  in
  [
    ez;
    sp_zi;
    rz;
    sp_i;
    sp_k;
    Sched.Swap { outer = j; inner = k_o };
    Sched.Swap { outer = i_i; inner = k_o };
    stage ?pad_stride:(Option.map a_pad ~f:(fun pad -> bk + pad)) src_a [ i_i; k_i ];
    stage src_b [ k_i; j ];
    tz;
  ]

(* [c = a * b] over [k = 2 * bk]: [a] selects row [i]'s own [k = i] (an identity block, [m <= k]),
   so [c[i, j] = b[i, j]] — small integers, exact in half under either policy and varying with both
   output symbols, so a cell computed from the wrong row or column is caught. *)
let b_value ~row ~col = Float.of_int (((row + (2 * col)) % 17) + 1)
let expected = Array.init (m * n) ~f:(fun flat -> b_value ~row:(flat / n) ~col:(flat % n))

type leg = {
  routine : string;
  result : (Context.t * Context.routine) SO.outcome;
  estimate : int;  (** [Sched.workgroup_memory_bytes] of the transformed code, under its policy. *)
  out : Tensor.t;
}

let compile_leg ?(scopes = 1) ~name ~fp16 ~bk ~a_pad () =
  let k = 2 * bk in
  let a =
    NTDSL.init ~l:(name ^ "_a") ~prec:Ir.Ops.half ~i:[ k ] ~o:[ m ]
      ~f:(fun idcs -> if idcs.(0) = idcs.(1) then 1. else 0.)
      ()
  in
  let b =
    NTDSL.init ~l:(name ^ "_b") ~prec:Ir.Ops.half ~i:[ n ] ~o:[ k ]
      ~f:(fun idcs -> b_value ~row:idcs.(0) ~col:idcs.(1))
      ()
  in
  let saved = Numerics.get () in
  Numerics.set_policy { saved with fp16_arithmetic = fp16 };
  let%op c = a * b in
  Tn.update_prec c.Tensor.value Ir.Ops.half;
  let ctx = Context.auto () in
  let ctx_caps = Context.codegen_capabilities ctx in
  let estimate = ref (-1) in
  let transform opt =
    let o =
      Sched.apply
        (staged_schedule ~bk ~a_pad ~out:c.Tensor.value ~src_a:a.Tensor.value ~src_b:b.Tensor.value
           opt)
        opt
    in
    (* [scopes] copies of the kernel's code in sequence, each emitting its own scope. *)
    let o =
      {
        o with
        LL.llc =
          List.reduce_exn
            (List.init scopes ~f:(fun _ -> o.LL.llc))
            ~f:(fun c1 c2 -> LL.Seq (c1, c2));
      }
    in
    (* Read under the leg's policy: the triple converts only under [Fp16_wide]. *)
    estimate := Sched.workgroup_memory_bytes ~capabilities:ctx_caps o;
    o
  in
  let result =
    Exn.protect
      ~f:(fun () ->
        Context.compile_outcome
          ~lowered_transform:(fun o -> Ok (Ir.Low_level.Scheduled.whole (transform o)))
          ~provenance:SO.Candidate ~candidate:name ctx
          (named name (Train.forward c))
          Ir.Indexing.Empty)
      ~finally:(fun () -> Numerics.set_policy saved)
  in
  { routine = name; result; estimate = !estimate; out = c }

let run_values leg =
  match leg.result with
  | Ok (ctx, routine) -> Some (Context.get_values (Context.run ctx routine) leg.out.value)
  | _ -> None

let describe_failure leg =
  match leg.result with
  | Ok _ -> "compiled"
  | Error (SO.Classified c) -> Sexp.to_string_hum (SO.sexp_of_classified_cause c)
  | Error (SO.Fatal { exn; _ }) -> "fatal: " ^ Exn.to_string exn

(* The scopes the per-kernel term is handed, structurally and on every backend (Codex round 1 on
   staging#1010): a materializing loop transform that duplicates a fragment region keeps the same
   fragment node in each copy, and each copy renders its own scope, so the estimate hands the
   backend one triple per copy rather than per fragment node — what it charges for them is the
   backend's (Metal: one table per kernel, leg F). A probe capability charging one byte per
   uniform-half triple makes the number of triples readable off the estimate. *)
let claim_fragment_marked = "the staged composition marks its accumulator as a simdgroup fragment"
let claim_dup_counted = "a duplicated fragment region hands the per-kernel term one triple per copy"

(* The seeding's prediction of the gate (gh-ocannl-1255 item 3), on every backend, under a stand-in
   capability charging Metal-like scratch and rounding and a stand-in uniform-f16 tile
   advertisement: the matmul family refutes a staged tensorized seed on workgroup memory exactly
   where the gate would refuse its built schedule. Each staged tensorized leaf of the unconstrained
   family is rebuilt and read by the gate's own [Sched.workgroup_memory_bytes]; the family built
   against that reading as the limit keeps the leaf, and one byte below it refutes it. A tiles-only
   prediction (the family's default, no capabilities) keeps it one byte below, which is the compile
   a doomed seed used to cost. *)
let claim_seed_fit =
  "the matmul family keeps every staged tensorized seed at a limit of its gate estimate, scratch \
   included"

let claim_seed_refuted =
  "the matmul family refutes every staged tensorized seed one byte below its gate estimate, and a \
   tiles-only family does not"

(* Under the default fp16 mode, pinned (gh-ocannl-1104): the stand-in advertises uniform-f16 tiles,
   and only a mode that computes half in half seeds them -- under an exported
   [fp16_arithmetic=false] the family has no staged tensorized seed at all, and both seed claims
   would quantify over nothing. *)
let () =
  Test_utils.with_fp16_auto @@ fun () ->
  let bk = 16 in
  let a = NTDSL.init ~l:"dup_a" ~prec:Ir.Ops.half ~i:[ 2 * bk ] ~o:[ m ] ~f:(fun _ -> 1.) () in
  let b = NTDSL.init ~l:"dup_b" ~prec:Ir.Ops.half ~i:[ n ] ~o:[ 2 * bk ] ~f:(fun _ -> 1.) () in
  let%op c = a * b in
  Tn.update_prec c.Tensor.value Ir.Ops.half;
  let lowered =
    Context.lowered_for_decisions ~name:"scratch_dup" (Context.auto ())
      (named "scratch_dup" (Train.forward c))
      Ir.Indexing.Empty
  in
  let opt =
    Sched.apply
      (staged_schedule ~bk ~a_pad:None ~out:c.Tensor.value ~src_a:a.Tensor.value
         ~src_b:b.Tensor.value lowered)
      lowered
  in
  let probe =
    {
      Ir.Backend_intf.no_codegen_capabilities with
      mma_kernel_workgroup_bytes =
        (fun ~workgroup_threads:_ ~triples ->
          List.count triples ~f:(fun (d_prec, a_prec, b_prec) ->
              List.for_all [ d_prec; a_prec; b_prec ] ~f:(Ir.Ops.equal_prec Ir.Ops.half)));
    }
  in
  let scopes o =
    Sched.workgroup_memory_bytes ~capabilities:probe o
    - Sched.workgroup_memory_bytes ~capabilities:Ir.Backend_intf.no_codegen_capabilities o
  in
  p claim_fragment_marked (not (Set.is_empty opt.LL.simdgroup_fragments));
  p claim_dup_counted (scopes opt = 1 && scopes { opt with LL.llc = LL.Seq (opt.llc, opt.llc) } = 2);
  let charging =
    {
      Ir.Backend_intf.no_codegen_capabilities with
      mma_kernel_workgroup_bytes =
        (fun ~workgroup_threads:_ ~triples -> if List.is_empty triples then 0 else 256);
      workgroup_allocation_alignment = 4;
    }
  in
  let f16t = Ir.Backend_intf.Mma_f16 in
  let f16_limits cap =
    {
      Ir.Backend_intf.no_hardware_limits with
      max_workgroup_memory_bytes = cap;
      mma =
        Some
          {
            Ir.Backend_intf.minimal_mma_capability with
            mma_tile = (8, 8, 8);
            mma_simd_width = simd_width;
            mma_format_tiles = [ ((f16t, f16t, f16t), (8, 8, 8)) ];
          };
    }
  in
  let leaves ?capabilities cap =
    match
      Autotune.matmul_sketch_tree ?capabilities ~is_gpu:true ~is_cpu:false ~limits:(f16_limits cap)
        lowered
    with
    | Some tree -> List.map (Ir.Schedule_space.leaves tree) ~f:Autotune.sexp_of_sketch_params
    | None -> []
  in
  let staged =
    List.filter_map (leaves ~capabilities:charging None) ~f:(fun sexp ->
        let p = Autotune.sketch_params_of_sexp sexp in
        if p.Autotune.sk_mma && p.Autotune.sk_bk > 0 then Some (sexp, p) else None)
  in
  let accum_prec = (Context.codegen_capabilities (Context.auto ())).accum_prec in
  let estimate p =
    Sched.workgroup_memory_bytes ~capabilities:charging
      (Sched.apply
         (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p lowered))
         lowered)
  in
  let kept ?capabilities cap sexp =
    List.mem (leaves ?capabilities (Some cap)) sexp ~equal:Sexp.equal
  in
  let judged = List.map staged ~f:(fun (sexp, p) -> (sexp, estimate p)) in
  Stdio.eprintf
    "schedule_mma_scope_scratch: %d staged tensorized seeds judged (not part of the golden)\n%!"
    (List.length judged);
  p_all claim_seed_fit judged ~f:(fun (sexp, est) -> kept ~capabilities:charging est sexp);
  p_all claim_seed_refuted judged ~f:(fun (sexp, est) ->
      (not (kept ~capabilities:charging (est - 1) sexp)) && kept (est - 1) sexp)

(* Off a Metal device with tile MMA and a workgroup-memory limit every claim is skipped by name, and
   on a device where the near-limit shapes do not land every claim after the scratch's, in the order
   this one sequence makes them (gh-ocannl-1703). *)
let () =
  let limits = Context.hardware_limits (Context.auto ()) in
  let mma = Option.is_some limits.Ir.Backend_intf.mma in
  let leg =
    Verdict.leg
      ~when_:(on_metal && mma && Option.is_some limits.max_workgroup_memory_bytes)
      ~on:backend_name ()
  in
  let limit () = Option.value_exn limits.max_workgroup_memory_bytes in
  let scratches =
    lazy
      (let saved = Numerics.get () in
       Numerics.set_policy { saved with fp16_arithmetic = Numerics.Fp16_wide };
       Exn.protect
         ~f:(fun () ->
           let bytes =
             (Context.codegen_capabilities (Context.auto ())).mma_kernel_workgroup_bytes
           in
           let h = Ir.Ops.half in
           ( bytes ~workgroup_threads:simd_width ~triples:[ (h, h, h) ],
             bytes ~workgroup_threads:simd_width ~triples:[ (h, h, h); (h, h, h) ],
             bytes ~workgroup_threads:(2 * simd_width) ~triples:[ (h, h, h) ] ))
         ~finally:(fun () -> Numerics.set_policy saved))
  in
  let scratch () =
    let s, _, _ = Lazy.force scratches in
    s
  in
  in_leg ~leg
    "the converted half boundary charges a positive scratch, once per kernel however many scopes"
    (fun label ->
      let scratch, scratch_twice, _ = Lazy.force scratches in
      p label (scratch > 0 && scratch_twice = scratch));
  in_leg ~leg
    "the converted half boundary scales its per-kernel scratch with the threadgroup's simdgroup \
     count" (fun label ->
      let scratch, _, scratch_2sg = Lazy.force scratches in
      p label (scratch > 0 && scratch_2sg = 2 * scratch));
  (* R: [bk] so that the unpadded tiles total exactly [limit]. F: one k block narrower, the A tile's
     stride padded until the tiles total [limit - scratch]. *)
  let tile_row = half_bytes * (bm + n) in
  let bk_r () = limit () / tile_row in
  let bk_f () = bk_r () - 8 in
  let pad_bytes () = limit () - scratch () - staged_bytes ~bk:(bk_f ()) ~a_ld:(bk_f ()) in
  let a_pad () = pad_bytes () / (half_bytes * bm) in
  let shapes_leg =
    Verdict.sub_leg leg ~on:backend_name
      ~when_:
        (lazy
          (let limit = limit () and scratch = scratch () in
           let bk_r = bk_r () and bk_f = bk_f () and pad_bytes = pad_bytes () in
           let shapes_ok =
             limit % tile_row = 0
             && bk_r % 8 = 0
             && bk_f > 0 && pad_bytes > 0
             && pad_bytes % (half_bytes * bm) = 0
             && staged_bytes ~bk:bk_f ~a_ld:(bk_f + a_pad ()) = limit - scratch
             && m <= 2 * bk_f
           in
           (* The arithmetic above assumes the M-series limit (32 KiB) and a scratch that is a whole
              number of padded A-tile columns; a device where it does not land says so rather than
              testing a different boundary. *)
           if not shapes_ok then
             Stdio.eprintf
               "schedule_mma_scope_scratch: no exact near-limit shapes for limit %d, scratch %d\n%!"
               limit scratch;
           shapes_ok))
  in
  let r_auto =
    lazy (compile_leg ~name:"scratch_r_auto" ~fp16:Numerics.Fp16_auto ~bk:(bk_r ()) ~a_pad:None ())
  in
  let r_values =
    lazy
      (let r_auto = Lazy.force r_auto in
       let r_values = run_values r_auto in
       if Option.is_none r_values then
         Stdio.eprintf "schedule_mma_scope_scratch: R control: %s\n%!" (describe_failure r_auto);
       r_values)
  in
  in_leg ~leg:shapes_leg
    "R control: tiles of exactly the limit, no converted boundary, compile and run" (fun label ->
      let r_values = Lazy.force r_values in
      p label
        ((Lazy.force r_auto).estimate = limit ()
        && Option.value_map r_values ~default:false ~f:(fun got ->
            Array.equal Float.equal got expected)));
  in_leg ~leg:shapes_leg
    "R control: the unconverted kernel is tensorized and declares no conversion scratch"
    (fun label ->
      let r_auto = Lazy.force r_auto in
      (* Without the intrinsic census a scalar-fallback rendering would also lack the table. *)
      let tensorized =
        match r_auto.result with
        | Ok (_, routine) ->
            let census = List.map routine.Context.mma.Ir.C_syntax.renderings ~f:snd in
            (not (List.is_empty census))
            && List.for_all census ~f:(Ir.C_syntax.equal_mma_rendering Ir.C_syntax.Mma_intrinsics)
        | Error _ -> false
      in
      p label
        (Option.is_some (Lazy.force r_values)
        && tensorized
        && not (String.is_substring (Generated.read r_auto.routine) ~substring:"ocannl_mma_dscr")));
  in_leg ~leg:shapes_leg
    "R wide: the same tiles plus the scope scratch are refused at Hardware_limits, requesting \
     exactly tiles + scratch" (fun label ->
      let r_wide =
        compile_leg ~name:"scratch_r_wide" ~fp16:Numerics.Fp16_wide ~bk:(bk_r ()) ~a_pad:None ()
      in
      let refused =
        match r_wide.result with
        | Error
            (SO.Classified
               {
                 phase = SO.Hardware_limits;
                 cause =
                   SO.Resource_exceeded
                     { resource = SO.Workgroup_memory; requested; limit = Some l; _ };
                 _;
               }) ->
            requested = limit () + scratch () && l = limit () && r_wide.estimate = requested
        | _ ->
            Stdio.eprintf "schedule_mma_scope_scratch: R wide: %s\n%!" (describe_failure r_wide);
            false
      in
      p label refused);
  let f_wide =
    lazy
      (compile_leg ~scopes:2 ~name:"scratch_f_wide" ~fp16:Numerics.Fp16_wide ~bk:(bk_f ())
         ~a_pad:(Some (a_pad ()))
         ())
  in
  in_leg ~leg:shapes_leg
    "F wide: tiles of limit - scratch with two converted scopes make the estimate exactly the limit"
    (fun label -> p label ((Lazy.force f_wide).estimate = limit ()));
  let f_values =
    lazy
      (let f_wide = Lazy.force f_wide in
       let f_values = run_values f_wide in
       if Option.is_none f_values then
         Stdio.eprintf "schedule_mma_scope_scratch: F wide: %s\n%!" (describe_failure f_wide);
       f_values)
  in
  in_leg ~leg:shapes_leg
    "F wide: the at-limit estimate compiles, links and runs, computing the product" (fun label ->
      p label
        (Option.value_map (Lazy.force f_values) ~default:false ~f:(fun got ->
             Array.equal Float.equal got expected)));
  in_leg ~leg:shapes_leg "F wide: the source declares one scratch for its two converted scopes"
    (fun label ->
      let f_wide = Lazy.force f_wide in
      p label
        (Option.is_some (Lazy.force f_values)
        &&
        let src = Generated.read f_wide.routine in
        let count pattern = List.length (String.substr_index_all src ~may_overlap:false ~pattern) in
        count "threadgroup float ocannl_mma_dscr[" = 1
        && count "{ /* simdgroup fragment " = 2
        && scratch () = f_wide.estimate - staged_bytes ~bk:(bk_f ()) ~a_ld:(bk_f () + a_pad ())));
  (* gh-ocannl-2372: two simdgroups (64 threads: 32 x 2) in one threadgroup concurrently running a
     converted wide-bf16 [Tile_mma] on disjoint 16x32 row halves of a 32x32 output. Discriminating
     inputs (varying with both indices, exact in f32) catch any cross-simdgroup scratch clobbering,
     and the compiled kernel's [staticThreadgroupMemoryLength] must equal the 2-simdgroup charge
     (512 B). *)
  let multi_sg =
    lazy
      (let ms_n = 32 and ms_k = 32 and ms_bm = 16 in
       let fa =
         Ll_test.weighted ~weights:[| 37; 11 |] ~modulus:255 ~offset:(-127.) ~stride:(1. /. 32.)
       in
       let fb =
         Ll_test.weighted ~weights:[| 29; 53 |] ~modulus:251 ~offset:(-125.) ~stride:(1. /. 32.)
       in
       let make_mm tag =
         let a =
           NTDSL.init ~l:(tag ^ "_a") ~prec:Ir.Ops.bfloat16 ~i:[ ms_k ] ~o:[ ms_n ] ~f:fa ()
         in
         let b =
           NTDSL.init ~l:(tag ^ "_b") ~prec:Ir.Ops.bfloat16 ~i:[ ms_n ] ~o:[ ms_k ] ~f:fb ()
         in
         let%op c = a * b in
         Tn.update_prec c.Tensor.value Ir.Ops.bfloat16;
         c
       in
       let saved = Numerics.get () in
       Numerics.set_policy { saved with bf16_arithmetic = Numerics.Bf16_wide };
       Exn.protect
         ~finally:(fun () -> Numerics.set_policy saved)
         ~f:(fun () ->
           let c_ser = make_mm "msg_ser" in
           let ctx_s, rt_s =
             Context.compile (Context.auto ())
               (named "scratch_msg_ser" (Train.forward c_ser))
               Ir.Indexing.Empty
           in
           let ser_vals = Context.get_values (Context.run ctx_s rt_s) c_ser.Tensor.value in
           let c_mma = make_mm "msg_mma" in
           let ctx_m = Context.auto () in
           let caps = Context.codegen_capabilities ctx_m in
           let est = ref (-1) in
           let transform (opt : LL.optimized) =
             let i, j, k =
               match
                 List.find_exn (Ll_test.nest_paths opt.LL.llc) ~f:(fun p -> List.length p = 3)
               with
               | [ i; j; k ] -> (i, j, k)
               | _ -> assert false
             in
             let ez, zsyms = Sched.expand_zero ~tn:c_mma.Tensor.value in
             let zi, zj = match zsyms with [ zi; zj ] -> (zi, zj) | _ -> assert false in
             let sp_zi, _, _ =
               Sched.split ~axis:zi ~factor:ms_bm ~outer:LL.Workgroup ~inner:LL.Serial
             in
             let rz = Sched.Retype { axis = zj; ty = LL.Workgroup } in
             let sp_i, _, i_i =
               Sched.split ~axis:i ~factor:ms_bm ~outer:LL.Workgroup ~inner:LL.Serial
             in
             let tz, _lane = Sched.tensorize ~i:i_i ~j ~k ~simd_width () in
             let o = Sched.apply [ ez; sp_zi; rz; sp_i; tz ] opt in
             est := Sched.workgroup_memory_bytes ~capabilities:caps o;
             o
           in
           let ctx_m, rt_m =
             Context.compile
               ~lowered_transform:(fun o -> [ transform o ])
               ctx_m
               (named "scratch_msg_mma" (Train.forward c_mma))
               Ir.Indexing.Empty
           in
           let prefill = Array.init (ms_n * ms_n) ~f:(fun idx -> Float.of_int (-4096 - idx)) in
           let ctx_m = Context.run (Context.set_values ctx_m c_mma.Tensor.value prefill) rt_m in
           let mma_vals = Context.get_values ctx_m c_mma.Tensor.value in
           let census = List.map rt_m.Context.mma.Ir.C_syntax.renderings ~f:snd in
           let compiled_bytes =
             match rt_m.Context.compiled_kernels with
             | [ r ] -> r.Ir.Compiled_kernels.static_workgroup_bytes
             | _ -> -1
           in
           let src = Generated.read "scratch_msg_mma" in
           (ser_vals, mma_vals, census, !est, compiled_bytes, src)))
  in
  in_leg ~leg
    "two-simdgroup converted bf16 tile-MMA allocates 2x scratch, matches static bytes, and equals \
     the serial twin bitwise" (fun label ->
      let ser_vals, mma_vals, census, est, compiled_bytes, src = Lazy.force multi_sg in
      let want_bytes = 2 * scratch () in
      let want_elems = want_bytes / Ir.Ops.prec_in_bytes Ir.Ops.single in
      Stdio.eprintf
        "schedule_mma_scope_scratch: 2-simdgroup est=%d compiled=%d want=%d mismatches=%d (not \
         part of the golden)\n\
         %!"
        est compiled_bytes want_bytes
        (Array.foldi ser_vals ~init:0 ~f:(fun i acc x ->
             if Float.equal x mma_vals.(i) then acc else acc + 1));
      p label
        (Ll_test.all_rendered ~what:"2-simdgroup bf16" Ir.C_syntax.Mma_intrinsics census
        && est = want_bytes && compiled_bytes = want_bytes
        && String.is_substring src
             ~substring:(Printf.sprintf "threadgroup float ocannl_mma_dscr[%d];" want_elems)
        && Array.equal Float.equal ser_vals mma_vals))
