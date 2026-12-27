(* Pad-to-tile scheduling, gh-ocannl-485 (PADTO): masked edges so tensorized paths cover arbitrary
   extents. An awkward 33 x 65 x 70 matmul — every extent indivisible by every tile in play — runs
   the tensorized pipelines that previously required divisibility:

   - [Pad { axis; to_multiple_of }] extends each loop to the next tile multiple and guards each
   effectful leaf statement with [If (axis < N)], so the downstream [Split]s divide cleanly. -
   [Stage] tiles minted over the padded loops zero-fill their fringe (the [Where]-form edge guards),
   so the micro-kernel reads the add-reduce identity where the source ends. - [Tensorize] recognizes
   the guards: row/column masks move to the accumulator contraction's transfers (0-filled init-load,
   [If]-guarded store-back — the "padded scratch, only the valid region written out" discipline),
   and reduction-axis guards are discharged against the zero-fringe staged operands (padded
   contributions are exact zeros) — so the [Tile_mma] block covers the full padded extents
   guard-free and the intrinsic/register-tiled renderings fire.

   The CPU leg is the packed GEBP composition (pad i and k; the 65-wide column panel needs no pad —
   the register tiling peels columns natively): values must match the serial twin BITWISE (per
   output element the k-chain keeps serial order and fused rounding; padded k-chunks contribute
   exact FMA identities). The GPU leg is the shared cooperative composition with all three extents
   padded (j too: the [Tile_mma] n extent must be a tile multiple for the intrinsics); the masked
   contraction places the accumulator fragment in workgroup-shared memory — guarded transfers are
   not a fragment-resident scope, and thread-local arrays are not simdgroup-loadable — so the
   intrinsic path still fires, within f32 tolerance (the tile reduction reassociates).

   The negative pin: a pad guard over an operand read in place (no zero-fringe staged tile) must be
   rejected — the intrinsic path would read out of bounds. *)

(* cc-fp-contract: gated -- the non-dyadic serial-twin claim reads the kernel flags and the FMA ISA
   first *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Tn = Ir.Tnode
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Asgns = Ir.Assignments

(* The backend's accumulator residency, which a [Privatize] tile is minted at (gh-ocannl-1116). *)
let accum_prec = Ll_test.backend_accum_prec
let () = Utils.settings.output_debug_files_in_build_directory <- true

open Verdict.Claims

(* Zeros compare equal to zeros. A fragment mapping that reads outside the staged block, a kernel
   that never ran, or a reference whose own setup silently collapsed all yield all-zeros, and a
   parity check between two zero arrays passes while covering nothing (gh-ocannl-481 item 3). Every
   reference array is pinned nonzero where it is produced, so the parity claims below have
   content. *)
let nonzero name (a : float array) =
  if not (Array.exists a ~f:(fun x -> Float.(x <> 0.))) then
    failwith (name ^ ": the reference is all zeros — the parity checks against it are vacuous");
  a

let approx_tol _ = 1e-2
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let skipped = Verdict.skipped ~backend:backend_name
let on_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)
let on_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)

(* The GPU leg's claims are written once, in a leg open on a GPU backend and skipped by name
   elsewhere, keeping the printed transcript identical across backends (gh-ocannl-1703). *)
let gpu_leg = Verdict.leg ~when_:on_gpu ~on:backend_name ()

module Generated = Test_utils.Generated

let () = Generated.init ~backend_name

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let sink sym below = List.map below ~f:(fun inner -> Sched.Swap { outer = sym; inner })
let triple paths = List.find_exn paths ~f:(fun p -> List.length p = 3)

(* Awkward extents: indivisible by 8 and 16 (and by each other's tiles). *)
let m_ext, n_ext, k_ext = (33, 65, 70)
let bm, bk = (16, 16)
let simd_width = 32

let padded_gpu_shape_accepts_mma =
  match (Context.hardware_limits (Context.auto ())).Ir.Backend_intf.mma with
  | None -> false
  | Some mma ->
      let _, tile_n, _ = mma.Ir.Backend_intf.mma_tile in
      let padded_n = (n_ext + 7) / 8 * 8 in
      padded_n % tile_n = 0

let run_serial ~name (out : Tensor.t) =
  let ctx, routine =
    Context.compile
      ~lowered_transform:(fun opt -> [ opt ])
      (Context.auto ())
      (named name (Train.forward out))
      Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  nonzero name (Context.get_values ctx out.Tensor.value)

let mav =
  Array.init (m_ext * k_ext)
    ~f:(Ll_test.cycle_flat ~dims:[| m_ext; k_ext |] ~modulus:13 ~offset:0. ~stride:0.25)

let mbv =
  Array.init (k_ext * n_ext)
    ~f:(Ll_test.cycle_flat ~dims:[| k_ext; n_ext |] ~modulus:17 ~offset:(-8.) ~stride:1.)

let () =
  p_all "padded matmul operands have f32-exact partial sums"
    (Ll_test.matmul_products ~m:m_ext ~n:n_ext ~k:k_ext
       (fun idcs -> mav.(Ll_test.flat ~dims:[| m_ext; k_ext |] idcs))
       (fun idcs -> mbv.(Ll_test.flat ~dims:[| k_ext; n_ext |] idcs)))
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single))

(* === CPU leg: padded packed GEBP (mirrors autotune's [cpu_mma_pack_sketch_schedule] with [bn = 0],
   plus the pads). Pad i to [bm], k to [bk]; split; sink to [k_o { i_o { i_i { j { k_i }}}}]; pack
   B~ [bk x n] at [k_o] and A~ [bm x bk] at [i_o]; tensorize with a unit lane. The pad guards
   survive as a row mask (transfers) and a discharged reduction mask; the [Tile_mma] runs 16 x 65 x
   16 blocks through the register tiling. === *)
let () =
  let ma = TDSL.ndarray mav ~label:[ "ma" ] ~input_dims:[ k_ext ] ~output_dims:[ m_ext ] () in
  let mb = TDSL.ndarray mbv ~label:[ "mb" ] ~input_dims:[ n_ext ] ~output_dims:[ k_ext ] () in
  let%op pc0 = ma * mb in
  let want = run_serial ~name:"pad_serial" pc0 in
  let%op pc1 = ma * mb in
  let padded_schedule (opt : LL.optimized) : Sched.schedule =
    let i, j, k =
      match triple (Ll_test.nest_paths opt.LL.llc) with
      | [ i; j; k ] -> (i, j, k)
      | _ -> assert false
    in
    let sp_i, i_o, i_i = Sched.split ~axis:i ~factor:bm ~outer:LL.Serial ~inner:LL.Serial in
    let sp_k, k_o, k_i = Sched.split ~axis:k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
    let stage source tile_loops =
      Sched.Stage
        {
          source;
          tile_loops;
          shared = false;
          cooperative = None;
          hoisted = false;
          swizzle = None;
          pad_stride = None;
          pipeline_depth = 1;
          tile_prec = None;
        }
    in
    [ Sched.Pad { axis = i; to_multiple_of = bm }; Sched.Pad { axis = k; to_multiple_of = bk } ]
    @ [ sp_i; sp_k ] @ sink j [ k_o ] @ sink i_i [ k_o ] @ sink i_o [ k_o ]
    @ [ stage mb.Tensor.value [ k_i; j ]; stage ma.Tensor.value [ i_i; k_i ] ]
    @ if on_cpu then [ fst (Sched.tensorize ~i:i_i ~j ~k:k_i ~simd_width:1 ()) ] else []
  in
  let transform opt = Sched.apply (padded_schedule opt) opt in
  let ctx, routine =
    Context.compile
      ~lowered_transform:(fun o -> [ transform o ])
      (Context.auto ())
      (named "pad_packed" (Train.forward pc1))
      Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  let got = Context.get_values ctx pc1.Tensor.value in
  p_all2 "padded packed matmul matches the serial twin bitwise" got want ~f:Float.equal;
  let src = Generated.read "pad_packed" in
  let has s = String.is_substring src ~substring:s in
  (* Which way the [Tile_mma] went is the census's to say (gh-ocannl-1316): the register tiling on
     the C backends, every statement of it; on GPU backends the schedule stops short of [Tensorize],
     so no [Tile_mma] is emitted at all. (The decline text this used to rule out goes to stderr,
     never into the source.) *)
  let census = Ll_test.renderings routine.Context.mma in
  p "padded 33x65x70 runs the register-tiled micro-kernel"
    (if on_cpu then Ll_test.all_rendered ~what:"pad_packed" Ir.C_syntax.Mma_register_tiled census
     else Ll_test.none_emitted ~what:"pad_packed" census);
  (* The zero-filled fringe of the staged tiles: the load nests keep Where-form edge guards
     (rendered as conditional expressions storing 0 past the source extents), and the masked
     store-back writes only the valid rows. *)
  gated ~when_:on_cpu ~on:backend_name
    "staged tiles zero-fill their fringe and the store-back is masked"
    (* The bounds are float constants cast to the index type, so they carry the radix point every
       emitted float constant now does (gh-ocannl-623): [(int)(33.0)], same value. *)
    (has "!= 0.0 ? " && has "(float)(0.0)" && has (Printf.sprintf "< (int)(%d.0))) {" m_ext))

(* === Shared cooperative leg: padded shared cooperative composition (mirrors autotune's
   [gpu_mma_sketch_schedule], plus the pads — including the unsplit column panel, which the
   intrinsic n-extent needs). The masked contraction places the fragment in workgroup-shared memory
   and brackets the reduction loop with barriers; the store-back writes only the valid 33 x 65
   region. Runs on every backend (serially via barrier fission on cc); the GPU intrinsic census
   claim stays gated on GPU. === *)
let () =
  let pad_prefill = Array.init (m_ext * n_ext) ~f:(fun c -> Float.of_int (10_000 + c)) in
  let got, want, routine =
    let ma = TDSL.ndarray mav ~label:[ "gma" ] ~input_dims:[ k_ext ] ~output_dims:[ m_ext ] () in
    let mb = TDSL.ndarray mbv ~label:[ "gmb" ] ~input_dims:[ n_ext ] ~output_dims:[ k_ext ] () in
    let%op gc0 = ma * mb in
    let want = run_serial ~name:"pad_gpu_serial" gc0 in
    let%op gc1 = ma * mb in
    let staged_schedule (opt : LL.optimized) : Sched.schedule =
      let i, j, k =
        match triple (Ll_test.nest_paths opt.LL.llc) with
        | [ i; j; k ] -> (i, j, k)
        | _ -> assert false
      in
      let ez, zsyms = Sched.expand_zero ~tn:gc1.Tensor.value in
      let zi, zj = match zsyms with [ zi; zj ] -> (zi, zj) | _ -> assert false in
      (* Zeroing: Grid rows aligned with the accumulation's grid blocks (ceil(33/16) = 3 on both
         sides); the column loop splits into Serial x Workgroup(32) to satisfy barrier-strength
         extent uniformity with the lane loops. *)
      let sp_zi, _, _ = Sched.split ~axis:zi ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
      let sp_zj, _, _ =
        Sched.split ~axis:zj ~factor:simd_width ~outer:LL.Serial ~inner:LL.Workgroup
      in
      let sp_i, _, i_i = Sched.split ~axis:i ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
      let sp_k, k_o, k_i = Sched.split ~axis:k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
      let tz, _lane = Sched.tensorize ~i:i_i ~j ~k:k_i ~simd_width () in
      [
        Sched.Pad { axis = i; to_multiple_of = bm };
        Sched.Pad { axis = j; to_multiple_of = 8 };
        Sched.Pad { axis = k; to_multiple_of = bk };
        ez;
        sp_zi;
        sp_zj;
        sp_i;
        sp_k;
        Sched.Swap { outer = j; inner = k_o };
        Sched.Swap { outer = i_i; inner = k_o };
        Sched.Stage
          {
            source = ma.Tensor.value;
            tile_loops = [ i_i; k_i ];
            shared = true;
            cooperative = Some simd_width;
            hoisted = false;
            swizzle = None;
            pad_stride = None;
            pipeline_depth = 1;
            tile_prec = None;
          };
        Sched.Stage
          {
            source = mb.Tensor.value;
            tile_loops = [ k_i; j ];
            shared = true;
            cooperative = Some simd_width;
            hoisted = false;
            swizzle = None;
            pad_stride = None;
            pipeline_depth = 1;
            tile_prec = None;
          };
        tz;
      ]
    in
    let transform opt = Sched.apply (staged_schedule opt) opt in
    let ctx, routine =
      Context.compile
        ~lowered_transform:(fun o -> [ transform o ])
        (Context.auto ())
        (named "pad_gpu_mma" (Train.forward gc1))
        Ir.Indexing.Empty
    in
    (* The schedule expands [gc1]'s zero; fresh buffers are zero and would hide a dropped or short
       expansion (gh-ocannl-1625), so [gc1] starts off its every result (sums stay under 1680). *)
    let ctx = Context.set_values ctx gc1.Tensor.value pad_prefill in
    let ctx = Context.run ctx routine in
    let got = Context.get_values ctx gc1.Tensor.value in
    (got, want, routine)
  in
  p_close "padded staged+tensorized matmul parity" got want ~tol:approx_tol;
  p_all2 "the prefill of the padded target differs from the serial twin's result in every cell"
    pad_prefill want ~f:(fun a b -> Float.(a <> b));
  (* The schedule's tensorization pass pads n to 8 (72 here). Whether that shape reaches a real
     intrinsic is a tile-capability question; the routine census is the authoritative outcome. *)
  in_leg ~leg:gpu_leg "padded GPU intrinsics follow the advertised tile divisibility" (fun label ->
      p label
        (Ir.C_syntax.equal_tensorization routine.mma.Ir.C_syntax.tensorization
           (if padded_gpu_shape_accepts_mma then Ir.C_syntax.Tensorized
            else Ir.C_syntax.Scalar_fallback)))

(* === Autotune pad-composition seeding (issue task 3): the divisibility pre-filters are gone for
   fully staged tensorized pipelines — the awkward site seeds staged candidates on both the GPU MMA
   and the CPU packed families, and a seeded CPU packed candidate executes with bitwise parity.
   In-place pipelines keep their gates: the unstaged GPU flavor ([sk_bk = 0]) must not be seeded
   here. === *)
let () =
  let ma = TDSL.ndarray mav ~label:[ "sma" ] ~input_dims:[ k_ext ] ~output_dims:[ m_ext ] () in
  let mb = TDSL.ndarray mbv ~label:[ "smb" ] ~input_dims:[ n_ext ] ~output_dims:[ k_ext ] () in
  let%op sc0 = ma * mb in
  let want = run_serial ~name:"pad_seed_serial" sc0 in
  let%op sc1 = ma * mb in
  let gpu_limits =
    {
      Ir.Backend_intf.no_hardware_limits with
      mma =
        Some
          {
            Ir.Backend_intf.minimal_mma_capability with
            mma_tile = (8, 8, 8);
            mma_format_tiles =
              [
                ( (Ir.Backend_intf.Mma_f32, Ir.Backend_intf.Mma_f32, Ir.Backend_intf.Mma_f32),
                  (8, 8, 8) );
              ];
          };
    }
  in
  let cpu_limits =
    {
      Ir.Backend_intf.no_hardware_limits with
      simd_vector = { Ir.Vector_file.bytes = 32; registers = 16 };
    }
  in
  let seeded = ref None in
  let transform opt =
    let gpu_seeds = Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:gpu_limits opt in
    let cpu_seeds = Autotune.sketch_seed_params ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt in
    let staged_gpu =
      List.exists gpu_seeds ~f:(fun p -> p.Autotune.sk_mma && p.Autotune.sk_bk > 0)
    in
    let unstaged_gpu =
      List.exists gpu_seeds ~f:(fun p ->
          p.Autotune.sk_mma && p.Autotune.sk_gpu && p.Autotune.sk_bk = 0)
    in
    let packed_cpu =
      List.find cpu_seeds ~f:(fun p ->
          p.Autotune.sk_mma && p.Autotune.sk_bm = 16 && p.Autotune.sk_bk = 16
          && (not p.Autotune.sk_hoist) && (not p.Autotune.sk_grid) && (not p.Autotune.sk_pack_rest)
          && not p.Autotune.sk_epilogue)
    in
    seeded := Some (staged_gpu, unstaged_gpu, packed_cpu);
    match packed_cpu with
    | Some p when on_cpu ->
        Sched.apply
          (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p opt))
          opt
    | _ -> opt
  in
  let ctx, routine =
    Context.compile
      ~lowered_transform:(fun o -> [ transform o ])
      (Context.auto ())
      (named "pad_seeded" (Train.forward sc1))
      Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  let got = Context.get_values ctx sc1.Tensor.value in
  (match !seeded with
  | Some (staged_gpu, unstaged_gpu, packed_cpu) ->
      p "awkward site seeds staged GPU MMA pad-compositions" staged_gpu;
      p "awkward site does not seed the unstaged (in-place) GPU flavor" (not unstaged_gpu);
      p "awkward site seeds the CPU packed pad-composition" (Option.is_some packed_cpu)
  | None ->
      p "awkward site seeds staged GPU MMA pad-compositions" false;
      p "awkward site does not seed the unstaged (in-place) GPU flavor" false;
      p "awkward site seeds the CPU packed pad-composition" false);
  (let label = "seeded packed pad-composition matches the serial twin bitwise" in
   if on_cpu then p_all2 label got want ~f:Float.equal else skipped label);
  (* Parity holds for the scalar fallback too; the routine's census says which ran
     (gh-ocannl-1283). *)
  gated ~when_:on_cpu ~on:backend_name
    "seeded packed pad-composition's routine is labeled tensorized"
    (Ir.C_syntax.equal_tensorization routine.Context.mma.Ir.C_syntax.tensorization
       Ir.C_syntax.Tensorized)

(* === Every 16 x 16 CPU packed composition against the serial twin on NON-DYADIC operands, bitwise
   (gh-ocannl-1682). The leg above runs dyadic operands checked by the host premise claim, so it
   cannot tell one rounding per k step from two. Here every product and partial sum rounds (steps of
   a tenth and of a third, cycled over prime moduli). The register tile spells its update as an
   explicit FMA; the serial loop's [acc + a * b] is the C compiler's to contract, and gcc's x86
   tunings used to decline exactly this loop-carried chain while clang fused it, so the seeds agreed
   with the serial loop on a Mac and missed it by an ulp on Linux ([Cc_toolchain.fp_contract_flag]
   now turns that heuristic off). Under [cc_backend_fp_contract=off] the tile renders its update
   unfused, as the serial loop computes it (gh-ocannl-1457), so the claim holds there too; under
   [on] with a gcc before 14, or on a target without an FMA, nothing contracts the serial loop while
   the tile fuses, so the claim is skipped there: a bitwise claim there needs [fp_contract=true]
   (docs/agent-notes/backend-precision-and-simd.md). Each seed's distance from the serial loop, and
   the compile line, go to stderr.

   These compositions carry the k-block split (gh-ocannl-1670), including the Serial seed's Grid
   twin even when the launch floor prunes it from the timing menu: every one partitions its k-block
   loop at the last full block ([Sched.pad_edge_partition]: k = 70 gives 4 full blocks and an edge
   block), so the serial-twin claim above covers the split seeds. Each composition also runs with
   its [Partition] dropped (the unsplit composition the tuner seeded before), bitwise equal to the
   split run under every contraction mode: a reorder of the k-chain, or a multiply-add fused on one
   side only, would show on these operands. Structurally, the edge segment keeps every [Where] the
   unsplit k-block loop held and the full segment holds no more; where a composition packs in the
   kernel, the full segment holds fewer, having shed the k edge guards of the zero-fringe packing
   nests (a hoisted operand's fringe is filled at link time, outside every k loop). === *)
let () =
  let mav =
    Array.init (m_ext * k_ext)
      ~f:(Ll_test.cycle_flat ~dims:[| m_ext; k_ext |] ~modulus:97 ~offset:(-1.3) ~stride:0.1)
  in
  let mbv =
    Array.init (k_ext * n_ext)
      ~f:(Ll_test.cycle_flat ~dims:[| k_ext; n_ext |] ~modulus:89 ~offset:(-0.7) ~stride:(1. /. 3.))
  in
  let mk name =
    let ma =
      TDSL.ndarray mav ~label:[ name ^ "a" ] ~input_dims:[ k_ext ] ~output_dims:[ m_ext ] ()
    in
    let mb =
      TDSL.ndarray mbv ~label:[ name ^ "b" ] ~input_dims:[ n_ext ] ~output_dims:[ k_ext ] ()
    in
    let%op nc = ma * mb in
    nc
  in
  let cpu_limits =
    {
      Ir.Backend_intf.no_hardware_limits with
      simd_vector = { Ir.Vector_file.bytes = 32; registers = 16 };
    }
  in
  let seeds = ref [] in
  let want =
    let nc0 = mk "nd0" in
    let ctx, routine =
      Context.compile
        ~lowered_transform:(fun opt ->
          let proposed =
            List.filter
              (Autotune.sketch_seed_params ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt)
              ~f:(fun p ->
                p.Autotune.sk_mma && (not p.Autotune.sk_gpu) && p.Autotune.sk_bm = bm
                && p.Autotune.sk_bk = bk && (not p.Autotune.sk_epilogue)
                && Option.is_none p.Autotune.sk_tile)
          in
          (* This leg tests packing/partition composition, including its Grid variant, even when the
             launch floor removes that variant from the timing menu (gh-ocannl-1857). Derive it from
             the Serial seed and keep the two-shape population floor below. *)
          let grid_twins =
            List.filter_map proposed ~f:(fun p ->
                if not (p.Autotune.sk_hoist || p.sk_grid || p.sk_pack_rest) then
                  Some { p with sk_grid = true }
                else None)
            |> List.filter ~f:(fun twin ->
                not
                  (List.exists proposed ~f:(fun p ->
                       Sexp.equal
                         (Autotune.sexp_of_sketch_params p)
                         (Autotune.sexp_of_sketch_params twin))))
          in
          seeds := proposed @ grid_twins;
          [ opt ])
        (Context.auto ())
        (named "nondyadic_serial" (Train.forward nc0))
        Ir.Indexing.Empty
    in
    let ctx = Context.run ctx routine in
    nonzero "nondyadic_serial" (Context.get_values ctx nc0.Tensor.value)
  in
  (* The bitwise claim holds where the serial loop and the tile round alike. Two compiles give that:
     one that pins contraction off ([Cc_backend.contraction_off], gh-ocannl-1457), where the tile
     renders its plain-add update unfused, as the serial loop computes it; and one that leaves
     contraction at the compiler's default or asks for [fast] -- not [on], which gcc before 14
     treats as [off] in C -- on a target with a fused multiply-add (the ISA the cc backend probed
     under its kernel flags), where the compiler fuses the serial loop as the tile's FMA rounds.
     Elsewhere the serial loop rounds twice while the tile's FMA rounds once; a portable bitwise
     claim there needs [fp_contract=true], where both carry the IR's own [FMA]. *)
  let kernel_flags = Context.Cc_backend.kernel_compiler_flags () in
  let isa =
    Option.value ~default:"none-probed"
      (List.Assoc.find (Context.Cc_backend.host_capabilities ()) ~equal:String.equal "isa")
  in
  let contractible =
    Context.Cc_backend.contraction_off ()
    || (not (String.is_substring kernel_flags ~substring:"-ffp-contract=off"))
       && (not (String.is_substring kernel_flags ~substring:"-ffp-contract=on"))
       && List.exists [ "fma"; "avx512f"; "neon" ] ~f:(fun sub ->
           String.is_substring isa ~substring:sub)
  in
  if on_cpu then
    Stdio.eprintf "kernel compile: %s %s, isa %s (not part of the golden)\n%!"
      (Context.Cc_backend.compiler_command ())
      kernel_flags isa;
  (* [Where]s inside every loop binding [sym]. *)
  let wheres_under sym llc =
    List.sum
      (module Int)
      (Ll_test.loop_sites llc)
      ~f:(fun s ->
        if Ir.Indexing.equal_symbol s.Ll_test.ls_index sym then
          let _, w, _ = Ll_test.census s.Ll_test.ls_stmt in
          w
        else 0)
  in
  (* One compile of seed [p]: with [~split:false] the seed's [Partition] is dropped. Returns whether
     the routine is labeled tensorized, the readback, the [Partition] the seed's schedule carries
     (read before any dropping, so the unsplit run still names its k-block loop as the [Partition]'s
     axis), and the scheduled code. *)
  let run_seed i (p : Autotune.sketch_params) ~split =
    let nc = mk (Printf.sprintf "nd%d%c" (i + 1) (if split then 's' else 'u')) in
    let applied = ref None in
    let transform opt =
      let sched = Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p opt) in
      let partition =
        List.find_map sched ~f:(function
          | Sched.Partition { axis; breakpoints; segment_indices } ->
              Some (axis, breakpoints, segment_indices)
          | _ -> None)
      in
      let sched =
        if split then sched
        else List.filter sched ~f:(function Sched.Partition _ -> false | _ -> true)
      in
      let out = Sched.apply sched opt in
      applied := Some (partition, out.LL.llc);
      out
    in
    let ctx, routine =
      Context.compile
        ~lowered_transform:(fun o -> [ transform o ])
        (Context.auto ())
        (named
           (Printf.sprintf "nondyadic_%s_%d" (if split then "seed" else "unsplit") i)
           (Train.forward nc))
        Ir.Indexing.Empty
    in
    let tensorized =
      Ir.C_syntax.equal_tensorization routine.Context.mma.Ir.C_syntax.tensorization
        Ir.C_syntax.Tensorized
    in
    (* The grid seeds expand [nc]'s zero; fresh buffers are zero and would hide a dropped or short
       expansion (gh-ocannl-1625), so the split run starts [nc] off every result (the sums stay
       under 70 * 8.3 * 28.6) while the unsplit run, its bitwise reference, starts fresh. *)
    let ctx =
      if split then
        Context.set_values ctx nc.Tensor.value
          (Array.init (m_ext * n_ext) ~f:(fun c -> Float.of_int (100_000 + c)))
      else ctx
    in
    let ctx = Context.run ctx routine in
    let partition, llc = Option.value_exn !applied in
    (tensorized, Context.get_values ctx nc.Tensor.value, partition, llc)
  in
  let runs =
    if not on_cpu then []
    else
      List.mapi !seeds ~f:(fun i (p : Autotune.sketch_params) ->
          let tensorized, got, partition, llc = run_seed i p ~split:true in
          let _, unsplit, upartition, ullc = run_seed i p ~split:false in
          (* The full and edge segments' [Where]s, against the unsplit k-block loop's. *)
          let guards =
            match (partition, upartition) with
            | Some (_, _, [ seg_full; seg_edge ]), Some (k_o, _, _) ->
                Some (wheres_under seg_full llc, wheres_under seg_edge llc, wheres_under k_o ullc)
            | _ -> None
          in
          let max_diff =
            Array.foldi got ~init:0. ~f:(fun i acc g -> Float.max acc (Float.abs (g -. want.(i))))
          in
          Stdio.eprintf
            "non-dyadic packed composition %d hoist=%b grid=%b pack_rest=%b: max |packed - serial| \
             = %h (not part of the golden)\n\
             %!"
            i p.sk_hoist p.sk_grid p.sk_pack_rest max_diff;
          (p, tensorized, got, unsplit, partition, guards))
  in
  gated_all ~min:2 ~when_:on_cpu ~on:backend_name
    "every 16x16 packed composition's routine is labeled tensorized" runs
    ~f:(fun (_, tensorized, _, _, _, _) -> tensorized);
  gated_all
    ~aggregation:(if on_cpu then `Environment else `Backend)
    ~min:2 ~when_:(on_cpu && contractible)
    ~on:
      (if on_cpu then "a kernel compile whose serial loop and tile round differently"
       else backend_name)
    "every 16x16 packed composition matches the serial twin bitwise on non-dyadic operands" runs
    ~f:(fun (_, _, got, _, _, _) -> Array.equal Float.equal got want);
  let shapes =
    List.dedup_and_sort
      (List.map runs ~f:(fun ((p : Autotune.sketch_params), _, _, _, _, _) ->
           (p.sk_hoist, p.sk_grid, p.sk_pack_rest)))
      ~compare:Poly.compare
  in
  gated ~when_:on_cpu ~on:backend_name
    "the 16x16 packed compositions span at least two packing shapes"
    (List.length shapes >= 2);
  gated_all ~when_:on_cpu ~on:backend_name
    "every 16x16 packed composition partitions its k-block loop at the last full block" runs
    ~f:(fun (_, _, _, _, partition, _) ->
      match partition with Some (_, [ b ], [ _; _ ]) -> b = k_ext / bk | _ -> false);
  gated_all ~when_:on_cpu ~on:backend_name
    "every k-split packed composition matches its unsplit composition bitwise" runs
    ~f:(fun (_, _, got, unsplit, _, _) -> Array.equal Float.equal got unsplit);
  gated_all ~when_:on_cpu ~on:backend_name
    "every k-split packed composition's edge k segment keeps the unsplit k-block loop's Wheres, \
     its full segment no more"
    runs ~f:(fun (_, _, _, _, _, guards) ->
      match guards with
      | Some (full, edge, unsplit) -> edge = unsplit && full <= unsplit
      | None -> false);
  (* Both operands are constants here, so a hoisting shape packs neither in the kernel: its k loop
     holds no packing nest, only the row mask's guards. *)
  gated_all ~min:2 ~when_:on_cpu ~on:backend_name
    "every in-kernel-packing composition's full k segment sheds k edge guards"
    (List.filter runs ~f:(fun ((p : Autotune.sketch_params), _, _, _, _, _) -> not p.sk_hoist))
    ~f:(fun (_, _, _, _, _, guards) ->
      match guards with Some (full, _, unsplit) -> full < unsplit | None -> false)

(* === Negative pin: a pad guard over an in-place operand (no zero-fringe staged tile) must be
   rejected — the intrinsic path would read past the operand's extent. === *)
let () =
  let ma = TDSL.ndarray mav ~label:[ "nma" ] ~input_dims:[ k_ext ] ~output_dims:[ m_ext ] () in
  let mb = TDSL.ndarray mbv ~label:[ "nmb" ] ~input_dims:[ n_ext ] ~output_dims:[ k_ext ] () in
  let%op nc = ma * mb in
  let unstaged_padded (opt : LL.optimized) : Sched.schedule =
    let i, j, k =
      match triple (Ll_test.nest_paths opt.LL.llc) with
      | [ i; j; k ] -> (i, j, k)
      | _ -> assert false
    in
    [ Sched.Pad { axis = k; to_multiple_of = bk }; fst (Sched.tensorize ~i ~j ~k ~simd_width:1 ()) ]
  in
  let transform opt = Sched.apply (unstaged_padded opt) opt in
  let rejected =
    try
      let _ctx, _routine =
        Context.compile
          ~lowered_transform:(fun o -> [ transform o ])
          (Context.auto ())
          (named "pad_unstaged" (Train.forward nc))
          Ir.Indexing.Empty
      in
      false
    with Invalid_argument msg -> String.is_substring msg ~substring:"zero-fringe"
  in
  p "pad guard over an unstaged operand is rejected" rejected

(* Pad normally guards the leaf. Put the row guard between i and j instead, where contraction has to
   look through it to recover j from the fallback (gh-ocannl-3029). Keep a full physical target so a
   store from a zero-filled fringe slot overwrites an observable prefill. *)
let () =
  let open Ll_test in
  (* The batch loop anchors both shared copies outside i. Otherwise B's copy wraps j. *)
  let batches = 2 and n = 4 and rows = 3 and cols = 2 in
  let node = node_factory ~first_id:3029000 ~dims:[| batches; n; n |] () in
  let a = node ~dims:[| batches; rows; n |] "guard_a" in
  let b = node ~dims:[| batches; n; cols |] "guard_b" in
  let d = node "guard_d" in
  let batch = sym () and i = sym () and j = sym () and k = sym () in
  let at x y = [| iter batch; iter x; iter y |] in
  let update = set d (at i j) (add (get d (at i j)) (mul (get a (at i k)) (get b (at k j)))) in
  let nest body =
    loop_n batch batches
      (loop_n i n
         (if_idx
            (lt (embed i) (ic rows))
            (loop_n j n (if_idx (lt (embed j) (ic cols)) (loop_n k n body)))))
  in
  let width = if on_gpu then simd_width else 1 in
  let stage source tile_loops =
    Sched.stage ~source ~tile_loops ~shared:on_gpu ?cooperative:(Option.some_if on_gpu width) ()
  in
  let stages = [ stage a [ i; k ]; stage b [ k; j ] ] in
  let tz, _ = Sched.tensorize ~i ~j ~k ~simd_width:width () in
  let base =
    optimize
      ~requests:[ (a, Materialize); (b, Materialize); (d, Materialize); (d, Observe) ]
      ~name:"pad_between" (nest update)
  in
  (* Every input varies along both axes and every valid update increases its destination. *)
  let values tn start = Array.init (Tn.num_elems tn) ~f:(fun l -> Float.of_int (start + l)) in
  let prefill = values d 100 in
  let seed = [ (a, values a 1); (b, values b 20); (d, prefill) ] in
  let run name opt = List.hd_exn (execute ~name opt ~seed ~read:[ d ]) in
  let want = run "pad_between_serial" base in
  p_alli "only valid rows and columns change from prefill" (Array.to_list want) ~f:(fun l x ->
      Bool.equal Float.(x <> prefill.(l)) (l / n % n < rows && l % n < cols));
  let staged = Sched.apply stages base in
  let post = Sched.apply [ tz ] staged in
  (* An unguarded load followed by an unguarded store could round-trip the prefill unchanged. *)
  p "a guard between i and j contracts with both fragment load masks"
    (Set.length post.LL.masked_fragments = 1 && count_where post = count_where staged + 2);
  let got = run "pad_between_contracted" post in
  p_all2 "guarded row and column transfers match the materialized nest bitwise" got want
    ~f:(fun x y -> Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y));
  (* A pure k pad can be discharged against zero-fringe tiles. A mixed guard cannot. *)
  let mixed = if_idx (lt (embed_idx (aff [ (1, i); (1, k) ] 0)) (ic n)) update in
  let bad =
    optimize
      ~requests:[ (a, Materialize); (b, Materialize); (d, Materialize) ]
      ~name:"pad_between_mixed" (nest mixed)
  in
  p "a guard mixing the row and reduction indices is still refused"
    (match Sched.apply_classified (stages @ [ tz ]) bad with
    | Error (Ir.Schedule_outcome.Illegal_schedule { detail; _ }) ->
        String.is_substring detail ~substring:"unrecognized guard around the micro-kernel"
    | _ -> false)
