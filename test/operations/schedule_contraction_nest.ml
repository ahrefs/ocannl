(* gh-ocannl-683: a contraction over several axes is a matmul site.

   Attention's out projection [{ w_o } * attn] contracts over the weight's two input axes (head,
   head_dim), so its lowering is [d[b,s,j] += w[j,h,e] * x[b,s,h,e]] -- a reduction NEST of two
   loops. The matmul matcher took the single innermost loop as [k] and required every other loop to
   own an axis of [d], so the head loop refused the site: no matmul family was ever seeded there,
   and the kernel shipped as an untiled global-accumulator nest at 8 blocks (22% of the gpt2_mini
   step on gfx1151 at 9% of sgemm peak).

   Mechanism under test: the contraction nest is the maximal innermost suffix of loops absent from
   the accumulator ([classify_matmul]); its innermost loop is [m_k], the rest are [m_ko] -- k-loops
   lowering has already split. Every pipeline treats them as k-block loops above the one its own
   k-split mints ([Sketch_families.k_blocks]): sunk below the output roles, the staged tiles
   reloaded at, the accumulator privatized over the outermost. Single-axis sites have an empty
   [m_ko] and keep byte-identical schedules, which the existing sketch suites pin.

   Three lowered shapes: the out projection itself (the [*] operator on a weight with two input
   axes, the issue's form); a three-axis contraction whose materialized output feeds a bias+relu
   companion nest (companion coverage and epilogue twins on a multi-axis site); and the out
   projection at bf16, the one operand format every wmma backend and Metal advertise, so the
   tensorized pipelines execute through the real mma hook rather than only constructing.

   The odd-extent section (gh-ocannl-730) runs the same out projection at head_dim 12, which neither
   curated blocktile [bk] divides: the GPU family stages both operands through zero-fringe workgroup
   tiles, so the extent PADS to the block size and every geometry is seeded and executed there,
   where the k gate used to delete the family wholesale. The CPU blocktile pipeline could pad by the
   same argument, but it keeps the gate because padding it measured as no cc win (gh-ocannl-741), so
   it is where the gh-ocannl-683 extent label is read off.

   Executed assertions compare every candidate against a serial reference computed from the same
   discriminating inputs. For the f32 legs the values vary with every index and the host checks
   below derive their reduction premises, so bitwise equality is required regardless of the
   accumulation order a tiling imposes; every compared cell of the contraction's output is required
   nonzero, so a candidate that drops a write and leaves the zero-initialized destination in place
   cannot pass (the companion leg compares the materialized pre-relu result as well as the relu'd
   tail, which legitimately zeros cells). Every backend executes the GPU blocktile family
   (workgroup-shared staging, rendered serially by barrier fission on cc); GPU backends also check
   shared-address-space dialect spelling and, where the device advertises a uniform-bf16 tile, the
   tensorized family, bitwise against the serial twin on exact same-sign data (the leg below says
   why); cc also executes the CPU families (packed and register-tiled pipelines included). *)

(* cc-fp-contract: exact-operands -- half-integer times quarter-step cycles, Ll_test.exact_partials
   for bf16 *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Sspace = Ir.Schedule_space
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

(* The backend's accumulator residency, which a [Privatize] tile is minted at (gh-ocannl-1116). *)
let accum_prec = Ll_test.backend_accum_prec
let () = Utils.settings.output_debug_files_in_build_directory <- true

open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let skipped = Verdict.skipped ~backend:backend_name
let on_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)

(* The executed GPU families' claims and the executed CPU families': each family's claims are
   written once, in the leg open where it executes, and skipped by name on the other backends in the
   order the same code reaches them (gh-ocannl-1703). *)
let gpu_leg = Verdict.leg ~when_:on_gpu ~on:backend_name ()
let cpu_leg = Verdict.leg ~when_:(not on_gpu) ~on:backend_name ()

module Generated = Test_utils.Generated

let () = Generated.init ~backend_name

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* Every compared cell must differ from the zero sentinel: a candidate that drops a write leaves the
   zero-initialized destination in place, which a reference holding zeros there cannot see. *)
let nonzero name (a : float array) =
  if Array.exists a ~f:(fun x -> Float.(x = 0.)) then
    failwith (name ^ ": the reference holds a zero cell -- the parity check there is vacuous");
  a

let values ctx t = Context.get_values ctx t.Tensor.value

(* A serial compile of [fwd]; returns the values of every tensor in [outs]. *)
let run_serial ~name fwd outs =
  let ctx, routine =
    Context.compile
      ~lowered_transform:(fun opt -> [ opt ])
      (Context.auto ()) (named name fwd) Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  List.map outs ~f:(values ctx)

let capture fwd =
  let captured = ref None in
  let _ctx, _r =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.auto ()) fwd Ir.Indexing.Empty
  in
  Option.value_exn ~here:[%here] !captured

(* The unfused seeds of a family, via the public seeding API. Synthetic no-limits keep the
   enumeration machine-independent. *)
let unfused_seeds ~is_gpu ~is_cpu ~limits opt =
  Autotune.sketch_seed_params ~is_gpu ~is_cpu ~limits opt
  |> List.filter ~f:(fun q -> not q.Autotune.sk_epilogue)

(* A synthetic f32 mma capability makes the tensorized GPU branch seedable machine-independently (an
   f32 tile is not a hardware format on the wmma backends, so the real capability would refute it);
   one pipelined depth so the pipelined staged twins construct over a k-block nest too. *)
let mma_limits =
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
          mma_pipeline_depths = [ 2 ];
        };
  }

(* Every seed's schedule applied as the pure IR transform it is -- backend-independent. Returns the
   seeds whose schedule constructs and validates, and the ones that construct but fail
   [validate_parallel]; a construction failure is reported and counted against the claim. *)
let constructs_and_validates ~fork_join ~tag ~what seeds opt =
  let ok = ref true in
  let valid, invalid =
    List.partition_tf seeds ~f:(fun q ->
        match
          Sched.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt))
            opt
        with
        | o -> (
            match
              LL.validate_parallel ~fork_join (Ll_test.sealed o).LL.optimize_ctx.placements o.LL.llc
            with
            | () -> true
            | exception _ -> false)
        | exception exn ->
            Stdio.eprintf "%s/%s: construct FAILED: %s\n" tag what (Exn.to_string exn);
            ok := false;
            false)
  in
  p (Printf.sprintf "%s: %s seeds are proposed" tag what) (not (List.is_empty seeds));
  p (Printf.sprintf "%s: every %s seed's schedule constructs" tag what) !ok;
  (valid, invalid)

let binds_hardware q opt =
  let o =
    Sched.apply (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt)) opt
  in
  let dims = LL.launch_dims o.LL.llc in
  let product = Array.fold ~init:1 ~f:( * ) in
  (product dims.LL.grid, product dims.LL.block)

(* Execute every seed against the serial reference, each under its own armed artifact; [outs] and
   [wants] pair the compared tensors with their reference values, [close] is the per-cell agreement.
   Returns how many ran and how many matched on every compared tensor. *)
let execute_seeds ?(on_routine = fun (_ : Autotune.sketch_params) (_ : Context.routine) -> ()) ~tag
    ~routine ~fwd ~outs ~wants ~close seeds =
  let n_ran = ref 0 and n_match = ref 0 in
  List.iter seeds ~f:(fun q ->
      Generated.arm routine;
      match
        let ctx, r =
          Context.compile
            ~lowered_transform:(fun o ->
              [
                Sched.apply
                  (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q o))
                  o;
              ])
            (Context.auto ()) fwd Ir.Indexing.Empty
        in
        let ctx = Context.run ctx r in
        on_routine q r;
        List.map outs ~f:(values ctx)
      with
      | gots ->
          Int.incr n_ran;
          if List.for_all2_exn gots wants ~f:(fun got want -> Array.for_all2_exn got want ~f:close)
          then Int.incr n_match
      | exception exn -> Stdio.eprintf "%s: seed FAILED: %s\n" tag (Exn.to_string exn));
  (!n_ran, !n_match)

(* One f32 leg. [build ()] returns the tensor to forward and the contraction's own output (the same
   tensor unless a companion consumes it); both are compared, and the contraction's output is the
   one required nonzero everywhere. [ko_extents] are the expected extents of the outer contraction
   loops (nest order), [nk] the innermost contraction extent. *)
let leg ~tag ~ko_extents ~nk ?(companion = false) ~build () =
  let outs_of (y, z) = if phys_equal y z then [ y ] else [ y; z ] in
  let want =
    let ((y, _) as built) = build () in
    let vals = run_serial ~name:(tag ^ "_serial") (Train.forward y) (outs_of built) in
    ignore (nonzero (tag ^ "_serial") (List.last_exn vals));
    vals
  in
  let ((cand, _) as built) = build () in
  let outs = outs_of built in
  let fwd = named (tag ^ "_sched") (Train.forward cand) in
  let opt = capture fwd in
  let site = Autotune.detect_matmul opt.LL.llc in
  (match site with
  | None ->
      p (tag ^ ": the multi-axis contraction is detected as a matmul site") false;
      p (tag ^ ": the outer contraction loops carry the expected extents") false;
      p (tag ^ ": m_k is the innermost contraction loop") false;
      p (tag ^ ": the accumulation is in fused form") false
  | Some site ->
      p (tag ^ ": the multi-axis contraction is detected as a matmul site") true;
      p
        (tag ^ ": the outer contraction loops carry the expected extents")
        (List.equal Int.equal (List.map site.Autotune.m_ko ~f:snd) ko_extents);
      p (tag ^ ": m_k is the innermost contraction loop") (site.Autotune.m_nk = nk);
      p (tag ^ ": the accumulation is in fused form") site.Autotune.m_fma);
  (* --- GPU families: structure everywhere. --- *)
  let gpu_seeds =
    unfused_seeds ~is_gpu:true ~is_cpu:false ~limits:Ir.Backend_intf.no_hardware_limits opt
  in
  let _, gpu_invalid =
    constructs_and_validates ~fork_join:false ~tag ~what:"GPU blocktile" gpu_seeds opt
  in
  p_empty (tag ^ ": every GPU blocktile seed validates") ~over:gpu_seeds gpu_invalid;
  (* The geometry the untiled kernel never had: every seed tiles the output across a workgroup, and
     the batch-grid twins spread the batch across blocks (a 64x64 block tile of a 64x64 site is one
     block, legitimately). *)
  p_all (tag ^ ": every GPU blocktile seed binds a multi-thread workgroup") gpu_seeds ~f:(fun q ->
      snd (binds_hardware q opt) > 1);
  p
    (tag ^ ": every GPU batch-grid twin launches more than one block")
    (List.exists gpu_seeds ~f:(fun q -> q.Autotune.sk_batch_grid)
    && List.for_all gpu_seeds ~f:(fun q ->
        (not q.Autotune.sk_batch_grid) || fst (binds_hardware q opt) > 1));
  let mma_seeds =
    unfused_seeds ~is_gpu:true ~is_cpu:false ~limits:mma_limits opt
    |> List.filter ~f:(fun q -> q.Autotune.sk_mma)
  in
  let _, mma_invalid =
    constructs_and_validates ~fork_join:false ~tag ~what:"GPU tensorized" mma_seeds opt
  in
  p_empty (tag ^ ": every GPU tensorized seed validates") ~over:mma_seeds mma_invalid;
  p
    (tag ^ ": the tensorized seeds include unstaged, staged and pipelined-staged geometries")
    (List.exists mma_seeds ~f:(fun q -> q.Autotune.sk_bk = 0)
    && List.exists mma_seeds ~f:(fun q -> q.Autotune.sk_bk > 0 && q.Autotune.sk_depth = 1)
    && List.exists mma_seeds ~f:(fun q -> q.Autotune.sk_depth = 2));
  (* --- CPU families: structure everywhere, executed on cc. --- *)
  let cpu_limits =
    if on_gpu then Ir.Backend_intf.no_hardware_limits else Context.hardware_limits (Context.auto ())
  in
  let cpu_seeds = unfused_seeds ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt in
  let cpu_valid, cpu_invalid =
    constructs_and_validates ~fork_join:true ~tag ~what:"CPU" cpu_seeds opt
  in
  (* The shapes binding a hardware dimension -- the pool-parallel Grid shapes and the whole-triple
     form's Workgroup lane -- used to be seeded beside a companion and decline at validation (before
     the fork-join validator, gh-ocannl-1458); gh-ocannl-1561 refuted them at seeding, and since
     gh-ocannl-1609 the family tree excludes them as search economy (valid on the fork-join model),
     naming the companion. Every seeded CPU seed validates on every leg, and the companion leg finds
     the exclusion in the tree instead. *)
  (* Quantified over the whole CPU family (gh-ocannl-729). The membership test comes first so that
     [binds_hardware], which re-applies the schedule, runs only on the declines. *)
  p_none (tag ^ ": every CPU seed binding no hardware dimension validates") cpu_seeds ~f:(fun q ->
      List.mem cpu_invalid q ~equal:phys_equal && fst (binds_hardware q opt) = 1);
  p_empty (tag ^ ": every CPU seed validates") ~over:cpu_seeds cpu_invalid;
  (* Built under no-limits on a GPU backend, the CPU family has no tensorized shapes to refute. *)
  if companion then
    in_legf ~leg:cpu_leg
      "%s: the seeding excludes the hardware-binding CPU shapes beside the companion" tag
      (fun label ->
        p label
          (match
             fst (Autotune.family_seeding ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt)
           with
          | Autotune.Seeding_matmul { tree; _ } ->
              List.exists (Ir.Schedule_space.exclusions tree) ~f:(fun (_, w) ->
                  String.is_substring w ~substring:"gh-ocannl-1609")
          | Autotune.Seeding_conv _ | Autotune.Seeding_none -> false));
  (* Execute each seed of a family against [want], returning the run/match counts and the seeds
     whose routine rendered tensorized per its mma census (gh-ocannl-1283): a tensorized seed whose
     [Tile_mma] declined to the scalar fallback still matches bitwise. *)
  let run_seeds ~what seeds =
    let rendered = ref [] in
    let n_ran, n_match =
      execute_seeds
        ~on_routine:(fun q r ->
          if Ll_test.rendered_tensorized r.Context.mma then rendered := q :: !rendered
          else if q.Autotune.sk_mma then
            Stdio.eprintf "%s: a tensorized %s seed rendered %s\n" tag what
              (Ir.C_syntax.mma_summary_string r.Context.mma))
        ~tag ~routine:(tag ^ "_sched") ~fwd ~outs ~wants:want ~close:Float.equal seeds
    in
    (n_ran, n_match, !rendered)
  in
  let n_ran, n_match, _ = run_seeds ~what:"GPU blocktile" gpu_seeds in
  pf "%s: every GPU blocktile seed compiles and runs" tag
    (n_ran = List.length gpu_seeds && n_ran > 0);
  pf "%s: every GPU blocktile candidate matches the serial reference bitwise" tag (n_ran = n_match);
  (* The seed that shipped untiled before: its kernel now carries a workgroup-shared tile. *)
  in_legf ~leg:gpu_leg "%s: the blocktiled kernel stages operands through workgroup-shared tiles"
    tag (fun label ->
      (* This is intentionally dialect identity: [assert_emits] below searches for the language's
         literal shared-address-space qualifier; tensorization itself is read from the routine. *)
      let shared =
        if String.is_substring backend_name ~substring:"metal" then "threadgroup " else "__shared__"
      in
      Generated.arm (tag ^ "_sched");
      let q = List.hd_exn gpu_seeds in
      let _ctx, _r =
        Context.compile
          ~lowered_transform:(fun o ->
            [
              Sched.apply
                (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q o))
                o;
            ])
          (Context.auto ()) fwd Ir.Indexing.Empty
      in
      Generated.assert_emits ~routine:(tag ^ "_sched") ~contains:shared label);
  if on_gpu then
    Stdio.eprintf "%s: %s executes the GPU families; the CPU families are structural here\n" tag
      backend_name;
  (* The whole-triple form is refuted on the weight's transposed storage ([j, ..., k]), as on any
     [j,k]-stored weight; the packed forms normalize the layout and are seeded. *)
  in_legf ~leg:cpu_leg "%s: the CPU seeds include the register-tiled packed pipelines" tag
    (fun label ->
      p label (List.exists cpu_seeds ~f:(fun q -> q.Autotune.sk_mma && q.Autotune.sk_bk > 0)));
  let cpu_ran = lazy (run_seeds ~what:"CPU" cpu_valid) in
  in_legf ~leg:cpu_leg "%s: every CPU seed compiles and runs" tag (fun label ->
      let n_ran, _, _ = Lazy.force cpu_ran in
      p label (n_ran = List.length cpu_valid && n_ran > 0));
  in_legf ~leg:cpu_leg "%s: every CPU candidate matches the serial reference bitwise" tag
    (fun label ->
      let n_ran, n_match, _ = Lazy.force cpu_ran in
      p label (n_ran = n_match));
  let rendered =
    lazy
      (let _, _, rendered = Lazy.force cpu_ran in
       rendered)
  in
  (* The executed CPU family's tensorized members (the register-tiled packed pipelines) must render
     register-tiled, gated on the seeder's own capability judgment for the site's precisions under
     the CPU limits -- never on the seeds under test (gh-ocannl-1115). *)
  in_legf ~leg:cpu_leg "%s: every CPU tensorized candidate renders tensorized per its mma census"
    tag (fun label ->
      match site with
      | None -> p label false
      | Some site -> (
          match
            Ll_test.tensorized_matmul_capability ~is_gpu:false ~is_cpu:true ~limits:cpu_limits
              ~a:site.Autotune.m_a ~b:site.Autotune.m_b ~d:site.Autotune.m_d
          with
          | `Advertised ->
              let rendered = Lazy.force rendered in
              p_all label
                (List.filter cpu_valid ~f:(fun q -> q.Autotune.sk_mma))
                ~f:(fun q -> List.mem rendered q ~equal:phys_equal)
          | `Withheld aggregation -> skipped ~aggregation label))

(* The tensorized pipelines through the real mma hook: an out projection at bf16 -- the one operand
   format the wmma backends and Metal all advertise in the uniform combination -- seeded against
   [Context.hardware_limits], executing one candidate per tensorized shape this site seeds
   (unstaged, staged, batch-grid) and comparing it with the serial twin BITWISE -- the host claim in
   the bf16 fixture derives its reduction premise, which is what makes gfx11's WMMA exact
   (gh-ocannl-1420; on an inexact sum it is not correctly rounded, gh-ocannl-1509; the leg held a 5%
   tolerance until gh-ocannl-1432) -- and checking that the emitted source reaches the backend's
   intrinsic rather than the scalar fallback. Where the device advertises no such tile (cc; an
   f32-only capability) the leg is reported skipped; where it does, a shape the site fails to seed
   fails the shape's claims (gh-ocannl-1115) -- the gate is the capability, never the seeds under
   test.

   No pipelined-staged shape here: depth twins are seeded only for staged operands of at least 4
   bytes -- the async arms' element floor ([Autotune.sketch_params.sk_depth]) -- so a bf16 site
   never carries one on any backend, which the leg pins instead. [pipelined_leg] executes that shape
   on the f32 site. *)
let bf16_leg ~tag ~build =
  let real_limits = Context.hardware_limits (Context.auto ()) in
  (* The seeder's own capability judgment for the site's storage precisions (all bf16: the build
     below pins operands and destination), never the seeds under test (gh-ocannl-1115); a withheld
     capability carries its derived skip aggregation (routine logging is the run's choice). *)
  let capability =
    Ll_test.tensorized_capability ~is_gpu:on_gpu ~is_cpu:false ~limits:real_limits
      ~a_prec:Ir.Ops.bfloat16 ~b_prec:Ir.Ops.bfloat16 ~d_prec:Ir.Ops.bfloat16
  in
  let shapes =
    [
      ("unstaged", fun q -> q.Autotune.sk_bk = 0);
      ( "staged",
        fun q -> q.Autotune.sk_bk > 0 && q.Autotune.sk_depth = 1 && not q.Autotune.sk_batch_grid );
      ("batch-grid", fun q -> q.Autotune.sk_batch_grid && q.Autotune.sk_depth = 1);
    ]
  in
  let leg =
    match capability with
    | `Withheld aggregation ->
        Stdio.eprintf
          "%s: %s withholds the uniform-bf16 tensorized family -- the tensorized execution leg is \
           skipped\n"
          tag backend_name;
        Verdict.leg ~aggregation ~when_:false ~on:backend_name ()
    | `Advertised -> Verdict.leg ~when_:true ~on:backend_name ()
  in
  (* The structural leg (gh-ocannl-1626): per-PR CI runs cc, which withholds the family, so the
     seeding claims below are skipped there. Seeding is host-side, so the site is seeded here at a
     synthetic uniform-bf16 8x8x8 tile advertising pipeline depth 2 whatever the host: the depth
     floor, not a missing depth, is what keeps the pipelined twin away -- the f32 site above, at the
     same depths, seeds one. *)
  (* Under the default bf16 mode, pinned (gh-ocannl-1104): the synthetic tile is uniform bf16, which
     an exported [bf16_arithmetic=false] widens away from, leaving the site no tensorized seed to
     judge. *)
  ( Test_utils.with_bf16_auto @@ fun () ->
    let bf16_limits =
      {
        mma_limits with
        mma =
          Option.map mma_limits.Ir.Backend_intf.mma ~f:(fun m ->
              {
                m with
                Ir.Backend_intf.mma_format_tiles =
                  [
                    ( (Ir.Backend_intf.Mma_bf16, Ir.Backend_intf.Mma_bf16, Ir.Backend_intf.Mma_bf16),
                      (8, 8, 8) );
                  ];
              });
      }
    in
    let opt = capture (named (tag ^ "_bf16_structural") (Train.forward (build ()))) in
    let seeds =
      Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:bf16_limits opt
      |> List.filter ~f:(fun q -> q.Autotune.sk_mma && not q.Autotune.sk_epilogue)
    in
    p_none
      (tag
     ^ " bf16 (structural): at a synthetic tile advertising depth 2, no pipelined twin is seeded \
        below the async arms' 4-byte element floor") seeds ~f:(fun q -> q.Autotune.sk_depth > 1);
    List.iter shapes ~f:(fun (what, pick) ->
        p
          (tag ^ " bf16 (structural): the multi-axis site seeds the " ^ what ^ " shape")
          (List.exists seeds ~f:pick)) );
  let close = Float.equal in
  let routine = tag ^ "_bf16_mma" in
  let setup =
    lazy
      (let ref_t = build () in
       let want =
         List.hd_exn (run_serial ~name:(tag ^ "_bf16_serial") (Train.forward ref_t) [ ref_t ])
         |> nonzero (tag ^ "_bf16_serial")
       in
       let cand = build () in
       let fwd = named routine (Train.forward cand) in
       let opt = capture fwd in
       let seeds =
         Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:real_limits opt
         |> List.filter ~f:(fun q -> q.Autotune.sk_mma && not q.Autotune.sk_epilogue)
       in
       (want, cand, fwd, seeds))
  in
  let seeds () =
    let _, _, _, seeds = Lazy.force setup in
    seeds
  in
  in_legf ~leg "%s bf16: the multi-axis site seeds the backend's advertised tile" tag (fun label ->
      p label (not (List.is_empty (seeds ()))));
  in_legf ~leg "%s bf16: no pipelined twin is seeded below the async arms' 4-byte element floor" tag
    (fun label -> p_none label (seeds ()) ~f:(fun q -> q.Autotune.sk_depth > 1));
  List.iter shapes ~f:(fun (what, pick) ->
      (* [None] where the site seeds no candidate of this shape. *)
      let ran =
        lazy
          (let want, cand, fwd, seeds = Lazy.force setup in
           match List.find seeds ~f:pick with
           | None ->
               (* The gate above is the advertised capability, not this seed list (gh-ocannl-1115):
                  under it the site seeds every one of these shapes, so a missing one is a seeding
                  regression and fails its claims rather than skipping them. *)
               Stdio.eprintf
                 "%s: no %s tensorized seed for this site on %s, which advertises the tile\n" tag
                 what backend_name;
               None
           | Some q ->
               let tensorized = ref false in
               let n_ran, n_match =
                 execute_seeds
                   ~on_routine:(fun _ r ->
                     tensorized :=
                       Ir.C_syntax.equal_tensorization r.mma.Ir.C_syntax.tensorization
                         Ir.C_syntax.Tensorized)
                   ~tag ~routine ~fwd ~outs:[ cand ] ~wants:[ want ] ~close [ q ]
               in
               Some (n_ran, n_match, !tensorized))
      in
      let holds f = Option.value_map (Lazy.force ran) ~default:false ~f in
      in_legf ~leg "%s bf16: the %s candidate compiles and runs" tag what (fun label ->
          p label (holds (fun (n_ran, _, _) -> n_ran = 1)));
      in_legf ~leg "%s bf16: the %s candidate agrees with the serial twin bitwise" tag what
        (fun label -> p label (holds (fun (_, n_match, _) -> n_match = 1)));
      in_legf ~leg "%s bf16: the %s candidate renders the tensor-core intrinsic" tag what
        (fun label -> p label (holds (fun (n_ran, _, tensorized) -> n_ran = 1 && tensorized))))

(* The pipelined-staged tensorized shape (gh-ocannl-487) through the real mma hook, on the f32 out
   projection: its staged operands clear the async arms' 4-byte element floor the bf16 leg sits
   below. Metal advertises a uniform-f32 tile; CUDA sm_80+ tensorizes f32 operands only as tf32, so
   the leg runs under [tf32_matmuls] -- scoped to the leg, since the policy is process-wide. The
   candidate must match the serial twin bitwise, on the premise its caller derives from the
   operands' readers (the out projection's item below). The gate is the seeder's own format
   resolution against the device's advertised depths, never the seed list under test; HIP advertises
   no pipeline depth, so the leg is skipped there and on the CPU backends. *)
let pipelined_leg ~tag ~build =
  let saved = Ir.Numerics.get () in
  Ir.Numerics.set_policy { saved with tf32_matmuls = true };
  Exn.protect
    ~finally:(fun () -> Ir.Numerics.set_policy saved)
    ~f:(fun () ->
      let real_limits = Context.hardware_limits (Context.auto ()) in
      (* The seeder's capability judgment for the f32 site (under the leg's tf32 policy), plus the
         advertised depth: a withheld capability or a missing depth is a skip, with the aggregation
         the capability derives (routine logging is the run's choice; HIP's empty depth list and a
         CPU backend's lack of a GPU tile are the backend's). *)
      let withheld =
        match
          Ll_test.tensorized_capability ~is_gpu:on_gpu ~is_cpu:false ~limits:real_limits
            ~a_prec:Ir.Ops.single ~b_prec:Ir.Ops.single ~d_prec:Ir.Ops.single
        with
        | `Withheld aggregation -> Some aggregation
        | `Advertised ->
            Option.value_map real_limits.Ir.Backend_intf.mma ~default:(Some `Backend) ~f:(fun mma ->
                if List.mem mma.Ir.Backend_intf.mma_pipeline_depths 2 ~equal:Int.equal then None
                else Some `Backend)
      in
      let leg =
        match withheld with
        | Some aggregation ->
            Stdio.eprintf
              "%s: %s advertises no depth-2 pipeline over an f32 mma tile -- the pipelined leg is \
               skipped\n"
              tag backend_name;
            Verdict.leg ~aggregation ~when_:false ~on:backend_name ()
        | None -> Verdict.leg ~when_:true ~on:backend_name ()
      in
      let routine = tag ^ "_mma" in
      let setup =
        lazy
          (let ref_t = build () in
           let want =
             List.hd_exn (run_serial ~name:(tag ^ "_serial") (Train.forward ref_t) [ ref_t ])
             |> nonzero (tag ^ "_serial")
           in
           let cand = build () in
           let fwd = named routine (Train.forward cand) in
           let opt = capture fwd in
           let pipelined =
             Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits:real_limits opt
             |> List.filter ~f:(fun q ->
                 q.Autotune.sk_mma && (not q.Autotune.sk_epilogue) && q.Autotune.sk_depth = 2)
           in
           (want, cand, fwd, pipelined))
      in
      in_legf ~leg "%s: the multi-axis site seeds a pipelined-staged tensorized candidate" tag
        (fun label ->
          let _, _, _, pipelined = Lazy.force setup in
          p label (not (List.is_empty pipelined)));
      (* [None] where the site seeds no pipelined-staged candidate. *)
      let ran =
        lazy
          (match Lazy.force setup with
          | _, _, _, [] -> None
          | want, cand, fwd, q :: _ ->
              let tensorized = ref false in
              let n_ran, n_match =
                execute_seeds
                  ~on_routine:(fun _ r ->
                    tensorized :=
                      Ir.C_syntax.equal_tensorization r.mma.Ir.C_syntax.tensorization
                        Ir.C_syntax.Tensorized)
                  ~tag ~routine ~fwd ~outs:[ cand ] ~wants:[ want ] ~close:Float.equal [ q ]
              in
              Some (n_ran, n_match, !tensorized))
      in
      let holds f = Option.value_map (Lazy.force ran) ~default:false ~f in
      in_legf ~leg "%s: the pipelined-staged candidate compiles and runs" tag (fun label ->
          p label (holds (fun (n_ran, _, _) -> n_ran = 1)));
      in_legf ~leg "%s: the pipelined-staged candidate matches the serial twin bitwise" tag
        (fun label -> p label (holds (fun (_, n_match, _) -> n_match = 1)));
      in_legf ~leg "%s: the pipelined-staged candidate renders the tensor-core intrinsic" tag
        (fun label -> p label (holds (fun (n_ran, _, tensorized) -> n_ran = 1 && tensorized))))

(* What a tile-geometry refutation calls the extent it judged (gh-ocannl-683). The divisibility
   gates compare a tile's k-extent against the INNERMOST contraction loop's extent [m_nk] alone --
   the outer contraction loops are k-block loops every pipeline inherits already split -- so on a
   multi-axis site a bare "b=16 does not divide k=12" names a number that is not the site's K (48
   here), misleading whoever reads a refutation log or [Ir.Schedule_space.refutations]. The
   witnesses are collected off the real family tree, never from literals; single-axis sites must
   keep the bare "k=%d" text the sketch-family goldens quote, which the control leg pins.

   Read off the CPU blocktile pipeline: since gh-ocannl-730 the GPU blocktile family PADS its
   k-extent instead of gating on it (both operands are staged through zero-fringe workgroup tiles),
   so it no longer produces a k-divisibility witness at all -- which the padded leg below asserts.
   The CPU blocktile pipeline stages into stack scratch through the same zero-fringe [Stage], so it
   could pad as well, but it keeps the gate because padding it measured as no cc win
   (gh-ocannl-741). Its witnesses are therefore where the label is still rendered. *)
let k_refutations ~name ~is_gpu build =
  let opt = capture (named name (Train.forward (build ()))) in
  match
    Autotune.matmul_sketch_tree ~is_gpu ~is_cpu:(not is_gpu)
      ~limits:Ir.Backend_intf.no_hardware_limits opt
  with
  | None -> []
  | Some tree -> Sspace.refutations tree |> List.map ~f:snd

let k_witnesses ~name ~is_gpu ~prefix build =
  k_refutations ~name ~is_gpu build |> List.filter ~f:(String.is_prefix ~prefix)

(* The padded GPU blocktile family at an awkward contraction extent (gh-ocannl-730): head_dim 12,
   which neither curated [bk] (8, 16) divides. The pipeline stages BOTH operands through zero-fringe
   workgroup tiles, so the extent pads to the block size and the family is seeded where it used to
   refute wholesale; the leaf guards the pad leaves behind are what [Schedule.Privatize] classifies
   as an iteration mask. Structure and executed parity against the serial reference on every
   backend, where every compared cell must agree bitwise -- the padded k slots contribute exact
   zeros, so a padded candidate is not merely close to the serial twin, it is equal to it. *)
let padded_leg ~tag ~nk ~build () =
  let ref_t = build () in
  let want =
    List.hd_exn (run_serial ~name:(tag ^ "_serial") (Train.forward ref_t) [ ref_t ])
    |> nonzero (tag ^ "_serial")
  in
  let cand = build () in
  let fwd = named (tag ^ "_sched") (Train.forward cand) in
  let opt = capture fwd in
  (match Autotune.detect_matmul opt.LL.llc with
  | None ->
      p (tag ^ ": the awkward-extent site is detected with the expected innermost extent") false
  | Some site ->
      p
        (tag ^ ": the awkward-extent site is detected with the expected innermost extent")
        (site.Autotune.m_nk = nk));
  let seeds =
    unfused_seeds ~is_gpu:true ~is_cpu:false ~limits:Ir.Backend_intf.no_hardware_limits opt
    |> List.filter ~f:(fun q -> not q.Autotune.sk_mma)
  in
  p
    (tag ^ ": the GPU blocktile family is seeded at an extent no menu bk divides")
    (not (List.is_empty seeds));
  p_all (tag ^ ": every seeded geometry pads rather than gating on the contraction extent") seeds
    ~f:(fun q ->
      List.exists
        (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:q opt))
        ~f:(function Sched.Pad _ -> true | _ -> false));
  let _, invalid =
    constructs_and_validates ~fork_join:false ~tag ~what:"padded GPU blocktile" seeds opt
  in
  p_empty (tag ^ ": every padded GPU blocktile seed validates") ~over:seeds invalid;
  let n_ran, n_match =
    execute_seeds ~tag ~routine:(tag ^ "_sched") ~fwd ~outs:[ cand ] ~wants:[ want ]
      ~close:Float.equal seeds
  in
  pf "%s: every padded GPU blocktile seed compiles and runs" tag
    (n_ran = List.length seeds && n_ran > 0);
  pf "%s: every padded candidate matches the serial reference bitwise" tag (n_ran = n_match)

let () =
  (* --- The out projection: [{ w_o } * attn] with two input axes on the weight. --- *)
  (* Discriminating inputs: values vary with every index (the moduli are coprime with every axis
     extent), the weight is strictly negative and the activation strictly positive so no product
     and no sum is zero, and every product is a small multiple of 1/8 with partial sums far below
     2^24, so f32 addition is exact in any order -- derived below from the readers, and compared
     with a serial run. The operands are half-integers and quarter steps that tf32's 11 significant
     bits hold, so [pipelined_leg]'s tf32 rendering reads them unchanged -- derived below too. *)
  let bb = 2 and ss = 64 and jj = 64 and hh = 4 and ee = 16 in
  let w_f =
    Ll_test.operand ~b:[] ~o:[ jj ] ~i:[ hh; ee ]
      (Ll_test.cycle ~dims:[| jj; hh; ee |] ~modulus:11 ~offset:(-11.) ~stride:0.5)
  in
  let w () = NTDSL.init ~l:"cn_w" ~prec:Ir.Ops.single ~o:[ jj ] ~i:[ hh; ee ] ~f:w_f () in
  let att_f =
    Ll_test.operand ~b:[ bb; ss ] ~o:[ hh; ee ] ~i:[]
      (Ll_test.cycle ~dims:[| bb; ss; hh; ee |] ~modulus:13 ~offset:1. ~stride:0.25)
  in
  let att () = NTDSL.init ~l:"cn_att" ~prec:Ir.Ops.single ~b:[ bb; ss ] ~o:[ hh; ee ] ~f:att_f () in
  let products =
    Ll_test.reduction_cells ~out:[| bb; ss; jj |] ~over:[| hh; ee |] (fun o r ->
        w_f [| o.(2); r.(0); r.(1) |] *. att_f [| o.(0); o.(1); r.(0); r.(1) |])
  in
  p_all "out-projection operands have f32-exact partial sums" products
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  (* tf32 keeps f16's significand ([Ir.Ops] has no tf32 precision): a value is unchanged by it when
     its odd significand, [|v|] over its finest grain, is below [2^11]. *)
  let tf32_bits = Ir.Ops.significand_bits Ir.Ops.half in
  let held_by_tf32 v =
    match Ll_test.grain_exponent v with
    | None -> true
    | Some g -> Float.(abs v < ldexp 1. Int.(tf32_bits + g))
  in
  let values dims f =
    List.init (Array.fold dims ~init:1 ~f:( * )) ~f:(fun i -> f (Ll_test.unflat ~dims i))
  in
  p_all "out-projection operands are unchanged at tf32's significand"
    (values [| jj; hh; ee |] w_f @ values [| bb; ss; hh; ee |] att_f)
    ~f:held_by_tf32;
  let projection () =
    let wv = w () and av = att () in
    let%op out = wv * av in
    out
  in
  let reference = projection () in
  (* Serial, as [run_serial]: the identity transform keeps the default scheduler out of it. *)
  let ctx, routine =
    Context.compile
      ~requests:[ (reference.Tensor.value, Materialize); (reference.Tensor.value, Observe) ]
      ~lowered_transform:(fun opt -> [ opt ])
      (Context.auto ())
      (named "out_proj_premise" (Train.forward reference))
      Ir.Indexing.Empty
  in
  p_all2 "out-projection: the serial run computes the premise's host sums"
    (Context.get_values (Context.run ctx routine) reference.Tensor.value)
    (Array.of_list (List.map products ~f:(List.sum (module Float) ~f:Fn.id)))
    ~f:Float.equal;
  leg ~tag:"out_proj" ~ko_extents:[ hh ] ~nk:ee
    ~build:(fun () ->
      let wv = w () and av = att () in
      let%op out = wv * av in
      (out, out))
    ();
  pipelined_leg ~tag:"out_proj f32" ~build:(fun () ->
      let wv = w () and av = att () in
      let%op out = wv * av in
      out);

  (* The same out projection at a head_dim the blocktile menu's k-extents do not divide, so the [bk]
     gate actually refutes, plus a single-axis control contracting over the same 12. *)
  let ee_odd = 12 in
  let w_odd_f =
    Ll_test.operand ~b:[] ~o:[ jj ] ~i:[ hh; ee_odd ]
      (Ll_test.cycle ~dims:[| jj; hh; ee_odd |] ~modulus:11 ~offset:(-11.) ~stride:0.5)
  in
  let w_odd () =
    NTDSL.init ~l:"cn_w_odd" ~prec:Ir.Ops.single ~o:[ jj ] ~i:[ hh; ee_odd ] ~f:w_odd_f ()
  in
  let att_odd_f =
    Ll_test.operand ~b:[ bb; ss ] ~o:[ hh; ee_odd ] ~i:[]
      (Ll_test.cycle ~dims:[| bb; ss; hh; ee_odd |] ~modulus:13 ~offset:1. ~stride:0.25)
  in
  let att_odd () =
    NTDSL.init ~l:"cn_att_odd" ~prec:Ir.Ops.single ~b:[ bb; ss ] ~o:[ hh; ee_odd ] ~f:att_odd_f ()
  in
  p_all "awkward out-projection operands have f32-exact partial sums"
    (Ll_test.reduction_cells ~out:[| bb; ss; jj |] ~over:[| hh; ee_odd |] (fun o r ->
         w_odd_f [| o.(2); r.(0); r.(1) |] *. att_odd_f [| o.(0); o.(1); r.(0); r.(1) |]))
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let multi =
    k_witnesses ~name:"out_proj_witness" ~is_gpu:false ~prefix:"b=" (fun () ->
        let wv = w_odd () and av = att_odd () in
        let%op out = wv * av in
        out)
  in
  let gpu_refuted =
    k_refutations ~name:"out_proj_gpu_witness" ~is_gpu:true (fun () ->
        let wv = w_odd () and av = att_odd () in
        let%op out = wv * av in
        out)
  in
  let gpu_bk = List.filter gpu_refuted ~f:(String.is_prefix ~prefix:"bk=") in
  let single =
    k_witnesses ~name:"single_axis_witness" ~is_gpu:false ~prefix:"b=" (fun () ->
        let wv =
          NTDSL.init ~l:"cn_w1" ~prec:Ir.Ops.single ~o:[ jj ] ~i:[ ee_odd ]
            ~f:(Ll_test.cycle ~dims:[| jj; ee_odd |] ~modulus:11 ~offset:(-11.) ~stride:0.5)
            ()
        in
        let av =
          NTDSL.init ~l:"cn_att1" ~prec:Ir.Ops.single ~b:[ bb; ss ] ~o:[ ee_odd ]
            ~f:(Ll_test.cycle ~dims:[| bb; ss; ee_odd |] ~modulus:13 ~offset:1. ~stride:0.25)
            ()
        in
        let%op out = wv * av in
        out)
  in
  p "out_proj: the CPU k gate refutes on the site whose innermost extent it does not divide"
    (not (List.is_empty multi));
  p_all
    "out_proj: a refuted k-extent names the innermost contraction extent, not the site's whole K"
    multi ~f:(fun wit ->
      String.is_substring wit
        ~substring:"does not divide innermost contraction extent k=12 (of K=48 over 2 loops)");
  p_all "single-axis: the same refuted k-extent keeps the bare k= witness" single ~f:(fun wit ->
      String.is_suffix wit ~suffix:"does not divide k=12");
  (* gh-ocannl-730: the GPU blocktile family stages both operands, so its k-extent pads and the gate
     that used to delete the whole family here produces no witness at all. *)
  p_empty
    "out_proj: the GPU blocktile family raises no bk-divisibility refutation on the awkward extent"
    ~over:gpu_refuted gpu_bk;
  padded_leg ~tag:"out_proj_odd" ~nk:ee_odd
    ~build:(fun () ->
      let wv = w_odd () and av = att_odd () in
      let%op out = wv * av in
      out)
    ();

  (* --- A three-axis contraction with a materialized output feeding a bias+relu companion. --- *)
  let bb2 = 2 and ss2 = 32 and jj2 = 64 and gg = 2 and hh2 = 2 and ee2 = 16 in
  let x_f =
    Ll_test.operand ~b:[] ~o:[ bb2; ss2; gg; hh2; ee2 ] ~i:[]
      (Ll_test.cycle ~dims:[| bb2; ss2; gg; hh2; ee2 |] ~modulus:13 ~offset:1. ~stride:0.25)
  in
  let x () = NTDSL.init ~l:"cn_x" ~prec:Ir.Ops.single ~o:[ bb2; ss2; gg; hh2; ee2 ] ~f:x_f () in
  let w3_f =
    Ll_test.operand ~b:[] ~o:[ jj2; gg; hh2; ee2 ] ~i:[]
      (Ll_test.cycle ~dims:[| jj2; gg; hh2; ee2 |] ~modulus:11 ~offset:(-11.) ~stride:0.5)
  in
  let w3 () = NTDSL.init ~l:"cn_w3" ~prec:Ir.Ops.single ~o:[ jj2; gg; hh2; ee2 ] ~f:w3_f () in
  let bias () =
    NTDSL.init ~l:"cn_bias" ~prec:Ir.Ops.single ~o:[ jj2 ]
      ~f:(fun idcs -> (Float.of_int (idcs.(0) % 3) -. 1.) *. 0.5)
      ()
  in
  p_all "three-axis operands have f32-exact partial sums"
    (Ll_test.reduction_cells ~out:[| bb2; ss2; jj2 |] ~over:[| gg; hh2; ee2 |] (fun o r ->
         w3_f [| o.(2); r.(0); r.(1); r.(2) |] *. x_f [| o.(0); o.(1); r.(0); r.(1); r.(2) |]))
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  leg ~tag:"three_axis_companion" ~ko_extents:[ gg; hh2 ] ~nk:ee2 ~companion:true
    ~build:(fun () ->
      let xv = x () and wv = w3 () and bv = bias () in
      let%op z = xv +* "bsghe;jghe=>bsj" wv in
      let z =
        Tensor.with_forward_requests [ (z.Tensor.value, Materialize); (z.Tensor.value, Observe) ] z
      in
      let%op y = relu (z + bv) in
      (y, z))
    ();

  (* --- The out projection at bf16, through the real tensorized pipelines. --- Products are
     negative multiples of 1/16 (a strictly negative weight against a strictly positive activation,
     which also keeps every cell nonzero), and the 32-term sums stay within 256 sixteenths (12.625
     at most), so every partial sum is exact in bf16 (8 significant bits) whatever the association,
     and of one sign: the tensorized candidates match the serial twin bitwise on every backend,
     gfx11's WMMA included (gh-ocannl-1420). The premise is derived from the init functions below,
     not restated. *)
  let hb = 2 and eb = 16 in
  let wb_f = Ll_test.cycle ~dims:[| jj; hb; eb |] ~modulus:5 ~offset:(-5.) ~stride:0.5 in
  let attb_f = Ll_test.cycle ~dims:[| bb; ss; hb; eb |] ~modulus:3 ~offset:1. ~stride:0.125 in
  p_all
    "out_proj bf16 inputs: every cell's products share a sign and every partial sum is exact in \
     bf16"
    (List.concat_map (List.range 0 jj) ~f:(fun j ->
         List.init (bb * ss) ~f:(fun bs ->
             List.init (hb * eb) ~f:(fun t ->
                 let h = t / eb and e = t % eb in
                 wb_f [| j; h; e |] *. attb_f [| bs / ss; bs % ss; h; e |]))))
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.bfloat16));
  let wb () = NTDSL.init ~l:"cn_wb" ~prec:Ir.Ops.bfloat16 ~o:[ jj ] ~i:[ hb; eb ] ~f:wb_f () in
  let attb () =
    NTDSL.init ~l:"cn_attb" ~prec:Ir.Ops.bfloat16 ~b:[ bb; ss ] ~o:[ hb; eb ] ~f:attb_f ()
  in
  bf16_leg ~tag:"out_proj" ~build:(fun () ->
      let wv = wb () and av = attb () in
      let%op out = wv * av in
      Tn.update_prec out.Tensor.value Ir.Ops.bfloat16;
      out)
