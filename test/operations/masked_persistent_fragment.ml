(* gh-ocannl-1736: a pad-masked accumulator held in a persistent register fragment.

   A staged GPU pipeline whose block does not divide the row or column extent pad-masks the
   accumulator: [Schedule.contract_tensorized_accumulator] retargets it to a padded tile whose
   guarded transfers round-trip only the valid region. Until gh-ocannl-1736 that tile was the
   accumulator itself, in workgroup-shared memory, and every reduction step paid a load/store
   round-trip and a barrier pair. Now the loop-site contraction stages the masked transfers through
   that tile as a SCRATCH tile and wraps the reduction in an unmasked fragment over it, which the
   backend's fragment hook holds in registers across the whole reduction.

   Per graph — an f16 x f16 -> f32 matmul and conv whose extents no block divides — every GPU seed
   is applied, and split by what its contraction did: masked at the loop site (a recognized fragment
   region whose target is the masked scratch tile), masked at the statement site, or unmasked. The
   structural claims run everywhere, on a stand-in f16 matrix unit where the host has none:

   - some seed of each graph is masked at the loop site, and each such seed holds its fragment over
   a workgroup-shared scratch tile, with no fragment-scope violation; - a statement-site masked seed
   marks no persistent fragment; - the seeding's pad verdict ([Autotune.seeding_seed_pads], which
   the census prints) agrees with the applied schedule's [masked_fragments], seed by seed; - the
   predicate the traffic floor prices the scratch tile by (gh-ocannl-1856) holds exactly on the
   loop-site seeds.

   Every loop-site seed of the two f16 -> f32 graphs is compiled, run twice and compared with the
   unscheduled reference bitwise on every backend (including cc via serial barrier fission); on a
   GPU whose seeder advertises the f16 -> f32 tile and fragment scope, its routine renders
   persistent-fragment scopes, and its emitted source holds exactly that many resident regions
   ([Ll_test.resident_regions]). A third graph, f16 x f16 -> f16 under the wide policy, is the A/B
   against the non-persistent path: its k-block partial sums leave f16, so the per-step narrowing of
   the former shared round-trip and the once-per-tile narrowing of the persistent fragment give
   different values, and the output must be the once-narrowed one wherever the scope rendered. *)

(* cc-fp-contract: exact-operands -- both f16->f32 graphs derive Ll_test.exact_partials over their
   products, and the f16->f16 narrowing leg runs only on GPUs advertising a wide f16 fragment
   scope *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Asgns = Ir.Assignments
module BI = Ir.Backend_intf
module Generated = Test_utils.Generated

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let on_gpu = BI.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let () = Utils.settings.output_debug_files_in_build_directory <- true
let () = Generated.init ~backend_name
let accum_prec = Ll_test.backend_accum_prec
let half = Ir.Ops.half
let single = Ir.Ops.single
let host_limits = Context.hardware_limits (Context.auto ())

let standin_limits =
  Ll_test.mma_8x8x8_limits
    ~f16_wide_acc_scopes:[ BI.Mma_per_statement; BI.Mma_fragment_scope ]
    Ll_test.f16_mma_formats

(* The seeder's own judgment that this GPU seeds a tensorized site of these precisions. *)
let gpu_advertises ~d_prec =
  on_gpu
  &&
  match
    Ll_test.tensorized_capability ~is_gpu:true ~is_cpu:false ~limits:host_limits ~a_prec:half
      ~b_prec:half ~d_prec
  with
  | `Advertised -> true
  | `Withheld _ -> false

let seed_limits ~d_prec = if gpu_advertises ~d_prec then host_limits else standin_limits

(* Whether the fragment scope is advertised for the triple: the seeder's scope judgment. *)
let scope_advertised ~d_prec =
  match host_limits.BI.mma with
  | Some mma ->
      Option.is_some
        (Autotune.mma_tile_for_precisions_in_scope mma ~scope:BI.Mma_fragment_scope ~a_prec:half
           ~b_prec:half ~d_prec)
  | None -> false

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* Every persistent-fragment region of [opt]: [Low_level.fragment_region] at each statement
   sequence, its fragment marked in [simdgroup_fragments] (the renderer's own recognition). *)
let regions (opt : LL.optimized) =
  let acc = ref [] in
  let rec go (c : LL.t) =
    (match LL.fragment_region c with
    | Some r when Set.mem opt.LL.simdgroup_fragments r.LL.fr_fragment -> acc := r :: !acc
    | Some _ | None -> ());
    match c with
    | LL.Seq (a, b) ->
        go a;
        go b
    | For_loop { body; _ } | If { body; _ } | Scan_loop { body; _ } -> go body
    | _ -> ()
  in
  go opt.LL.llc;
  List.dedup_and_sort (List.rev !acc) ~compare:(fun a b ->
      Ir.Tnode.compare a.LL.fr_fragment b.LL.fr_fragment)

type contraction = Loop_site of LL.fragment_region | Statement_site | Unmasked

let classify (opt : LL.optimized) =
  if Set.is_empty opt.LL.masked_fragments then Unmasked
  else
    match List.find (regions opt) ~f:(fun r -> Set.mem opt.LL.masked_fragments r.LL.fr_target) with
    | Some r -> Loop_site r
    | None -> Statement_site

type seed = {
  label : string;
  sp : Autotune.sketch_params;
  pads : Autotune.seed_pad list option;
  applied : LL.optimized option;  (** [None]: the schedule did not apply. *)
}

let seeds_of ~limits (lowering : LL.optimized) =
  let family, sps = Autotune.family_seeding ~is_gpu:true ~is_cpu:false ~limits lowering in
  List.map sps ~f:(fun sp ->
      let label = Autotune.sketch_params_label sp in
      let applied =
        match
          Sched.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:sp lowering))
            lowering
        with
        | applied -> Some applied
        | exception exn ->
            Stdio.eprintf "%s: did not apply (not part of the golden): %s\n" label
              (Exn.to_string exn);
            None
      in
      { label; sp; pads = Autotune.seeding_seed_pads family sp; applied })

let loop_site s =
  match Option.map s.applied ~f:classify with Some (Loop_site _) -> true | _ -> false

let statement_site s =
  match Option.map s.applied ~f:classify with Some Statement_site -> true | _ -> false

let masks_accumulator pads =
  List.exists pads ~f:(fun (sp : Autotune.seed_pad) -> Autotune.pad_masks_accumulator sp.pad_role)

(* gh-ocannl-1856: the predicate the traffic floor prices the scratch tile by, on the seed's own
   parameters: [Autotune.matmul_pad_scratch_certain] on the matmul family,
   [Autotune.conv_pad_scratch_certain] over [Autotune.conv_acc_masked] on the conv family. *)
let scratch_predicate (lowering : LL.optimized) (sp : Autotune.sketch_params) =
  if sp.Autotune.sk_conv then
    Option.exists (Autotune.detect_conv lowering.LL.llc) ~f:(fun site ->
        Autotune.conv_pad_scratch_certain site ~gpu:sp.Autotune.sk_gpu
          ~masked:(Autotune.conv_acc_masked site sp))
  else Autotune.matmul_pad_scratch_certain lowering sp

(* The inner region ends with the ordinary lane-zero copy. Inspect the next transfer, without
   confusing it with that copy or with the output zeroing. *)
let store_claim ~fused (r : LL.fragment_region) =
  let open LL in
  match r.fr_rest with
  | Workgroup_barrier
    :: (For_loop
          {
            axis = Serial;
            body =
              For_loop
                { axis = Serial; body = For_loop { axis = Workgroup; index = lane; body; _ }; _ };
            _;
          } as store)
    :: Workgroup_barrier :: _ -> (
      let leaves = ref [] in
      Ll_test.walk store ~on_stmt:(function
        | Set { tn; idcs; llsc; _ } -> leaves := (tn, idcs, llsc) :: !leaves
        | _ -> ());
      let owns v =
        Ir.Indexing.Index_vec.exists v ~f:(Ir.Indexing.axis_index_mentions_symbol lane)
      in
      match List.rev !leaves with
      | (target, idcs, Get (scratch, src)) :: rest -> (
          Ir.Tnode.equal scratch r.fr_target
          && owns idcs && owns src
          &&
          match rest with
          | [] -> not fused
          | [ (_, out, tail) ] ->
              let pair = ref false in
              Ll_test.walk body ~on_stmt:(function Seq (Set _, Set _) -> pair := true | _ -> ());
              let reads = ref [] in
              Ll_test.walk_scalar tail ~on_scalar:(function
                | Get (tn, idx) when Ir.Tnode.equal tn target -> reads := idx :: !reads
                | _ -> ());
              fused && !pair
              && Ir.Indexing.Index_vec.equal idcs out
              && List.equal Ir.Indexing.Index_vec.equal !reads [ idcs ]
          | _ -> false)
      | _ -> false)
  | _ -> false

let distributed ~fused s =
  match Option.map s.applied ~f:classify with
  | Some (Loop_site r) -> store_claim ~fused r
  | _ -> false

let structural_claims tag lowering (seeds : seed list) =
  Stdio.eprintf
    "%s: %d seeds, %d loop-site masked, %d statement-site masked (not part of the golden)\n" tag
    (List.length seeds) (List.count seeds ~f:loop_site)
    (List.count seeds ~f:statement_site);
  p_all (tag ^ ": every seed's schedule applies") seeds ~f:(fun s -> Option.is_some s.applied);
  p_exists (tag ^ ": some seed's masked accumulator contracts at the loop site") seeds ~f:loop_site;
  p_all
    (tag ^ ": every loop-site masked seed holds an unshared fragment over a shared scratch tile")
    (List.filter seeds ~f:loop_site) ~f:(fun s ->
      match s.applied with
      | Some opt -> (
          match classify opt with
          | Loop_site r ->
              Set.mem opt.LL.workgroup_shared r.LL.fr_target
              && (not (Set.mem opt.LL.workgroup_shared r.LL.fr_fragment))
              && (not (Set.mem opt.LL.masked_fragments r.LL.fr_fragment))
              && List.is_empty (Sched.fragment_scope_violations opt)
          | Statement_site | Unmasked -> false)
      | None -> false);
  p_all (tag ^ ": every loop-site scratch init distributes its columns across workgroup lanes")
    (List.filter seeds ~f:loop_site) ~f:(fun s ->
      let opt = Option.value_exn s.applied in
      let stores = Ll_test.tile_store_partitions ~tiles:opt.LL.masked_fragments opt.LL.llc in
      (* The other write into scratch is the canonical whole-fragment store. *)
      List.exists stores ~f:(function
        | 1, true -> true
        | _ -> false));
  p_all
    (tag ^ ": every masked scratch store is lane-partitioned between workgroup barriers")
    (List.filter seeds ~f:loop_site) ~f:(distributed ~fused:false);
  (* A masked seed marks a persistent fragment exactly when its contraction landed at the loop site:
     the statement site keeps its single masked tile. *)
  p_all
    (tag ^ ": a masked seed marks a persistent fragment exactly at the loop site")
    (List.filter seeds ~f:(fun s -> loop_site s || statement_site s))
    ~f:(fun s ->
      Bool.equal (loop_site s)
        (Option.exists s.applied ~f:(fun o -> not (Set.is_empty o.LL.simdgroup_fragments))));
  p_all
    (tag ^ ": the traffic floor's pad-scratch predicate is the applied loop site, seed by seed")
    (List.filter seeds ~f:(fun s -> Option.is_some s.applied))
    ~f:(fun s -> Bool.equal (scratch_predicate lowering s.sp) (loop_site s));
  p_all
    (tag ^ ": the seeding's pad verdict is the applied schedule's mask, seed by seed")
    (List.filter seeds ~f:(fun s -> Option.is_some s.pads && Option.is_some s.applied))
    ~f:(fun s ->
      let census = masks_accumulator (Option.value_exn s.pads) in
      let applied = not (Set.is_empty (Option.value_exn s.applied).LL.masked_fragments) in
      if Bool.(census <> applied) then
        Stdio.eprintf
          "%s: census pad verdict %s against the applied mask %s (not part of the golden)\n" s.label
          (Bool.to_string census) (Bool.to_string applied);
      Bool.equal census applied)

(* Compile [t] under [transform], run twice, read [t] back with the routine's mma census. *)
let run_comp ?(prefill = false) ~name ~transform (t : Tensor.t) comp =
  let ctx, routine =
    Context.compile
      ~requests:[ (t.Tensor.value, Materialize); (t.Tensor.value, Observe) ]
      ~lowered_transform:transform (Context.auto ()) (named name comp) Ir.Indexing.Empty
  in
  let ctx =
    if prefill then
      Context.set_values ctx t.value (Array.create ~len:(Ir.Tnode.num_elems t.value) (-999.))
    else ctx
  in
  let ctx = Context.run ctx routine in
  let ctx = Context.run ctx routine in
  let node = t.Tensor.value in
  let got =
    match Context.observability ctx node with
    | Context.Stored -> Context.get_values ctx node
    | _ -> failwith "masked fragment output must be materialized"
  in
  Context.release ctx;
  (got, routine.Context.mma)

let run ~name ~transform t = run_comp ~prefill:true ~name ~transform t (Train.forward t)

type executed = {
  ex_seed : seed;
  got : float array;
  census : Ir.C_syntax.mma_summary;
  src : string;
}

let execute ?(select = loop_site) ~tag ~make (seeds : seed list) =
  List.filter_mapi seeds ~f:(fun i s ->
      if not (select s) then None
      else
        let name = Printf.sprintf "%s_s%d" tag i in
        Stdio.eprintf "%s = %s (not part of the golden)\n%!" name s.label;
        match
          run ~name
            ~transform:(fun opt ->
              [
                Sched.apply
                  (Ir.Schedule.or_raise_transform
                     (Autotune.sketch_schedule ~accum_prec ~p:s.sp opt))
                  opt;
              ])
            (make name)
        with
        | got, census -> Some { ex_seed = s; got; census; src = Generated.read name }
        | exception exn ->
            Stdio.eprintf "%s: failed (not part of the golden): %s\n" name (Exn.to_string exn);
            Some { ex_seed = s; got = [||]; census = Ir.C_syntax.summarize_census []; src = "" })

let markers = Ll_test.residency_markers ~backend_name ()

let executed_claims ~scope_leg ~tag ~want (runs : executed list Lazy.t) =
  let runs = Lazy.force runs in
  let want = Lazy.force want in
  p_all (tag ^ ": every loop-site seed matches the reference bitwise, run twice") runs ~f:(fun r ->
      let ok =
        Array.length r.got = Array.length want && Array.for_all2_exn r.got want ~f:Float.equal
      in
      if not ok then Stdio.eprintf "%s: values differ from the reference\n" r.ex_seed.label;
      ok);
  in_leg ~leg:scope_leg
    (tag ^ ": every loop-site seed renders persistent-fragment scopes, each resident in its source")
    (fun label ->
      p_all label runs ~f:(fun r ->
          let scopes = r.census.Ir.C_syntax.fragment_scopes in
          let resident = Ll_test.resident_regions r.src markers in
          let ok = scopes >= 1 && Option.equal Int.equal resident (Some scopes) in
          if not ok then
            Stdio.eprintf "%s: %d persistent-fragment scopes, %s resident regions in its source\n"
              r.ex_seed.label scopes
              (Option.value_map resident ~default:"no consistent" ~f:Int.to_string);
          ok))

(* --- The f16 x f16 -> f32 matmul: 40 x 40 x 40, which no 16- or 32-row block divides. The operands
   are small nonnegative integers, exact in f16. --- *)
let n = 40

let ma_f =
  Ll_test.operand ~b:[] ~o:[ n ] ~i:[ n ]
    (Ll_test.weighted ~weights:[| 7; 3 |] ~modulus:4 ~offset:1. ~stride:1.)

let mb_f =
  Ll_test.operand ~b:[] ~o:[ n ] ~i:[ n ]
    (Ll_test.weighted ~weights:[| 5; 11 |] ~modulus:7 ~offset:0. ~stride:1.)

let make_matmul ~prec ~d_prec tag =
  let a = NTDSL.init ~l:(tag ^ "a") ~prec ~i:[ n ] ~o:[ n ] ~f:ma_f () in
  let b = NTDSL.init ~l:(tag ^ "b") ~prec ~i:[ n ] ~o:[ n ] ~f:mb_f () in
  let%op c = a * b in
  Ir.Tnode.update_prec c.Tensor.value d_prec;
  c

(* Without the matmul's normal zeroing, a missing or permuted init load survives accumulation. The
   serial and scheduled routines both accumulate twice. *)
let accumulating_matmul tag =
  let a = NTDSL.init ~l:(tag ^ "a") ~prec:half ~i:[ n ] ~o:[ n ] ~f:ma_f () in
  let b = NTDSL.init ~l:(tag ^ "b") ~prec:half ~i:[ n ] ~o:[ n ] ~f:mb_f () in
  let d =
    NTDSL.init ~mutable_:true ~l:(tag ^ "d") ~prec:single ~i:[ n ] ~o:[ n ]
      ~f:(fun idx -> Float.of_int (1 + (n * idx.(0)) + idx.(1)))
      ()
  in
  (d, [%cd d =+ a * b ~logic:"@"])

let with_forced forced f =
  let saved = !Utils.force_tile_mma_decline in
  Utils.force_tile_mma_decline := Some forced;
  Exn.protect ~f ~finally:(fun () -> Utils.force_tile_mma_decline := saved)

let accumulating_claim ~scope_leg =
  let run_accum name transform =
    let d, comp = accumulating_matmul name in
    run_comp ~name ~transform d comp
  in
  let want, _ = run_accum "acc_ref" (fun o -> [ o ]) in
  let _, probe = accumulating_matmul "acc_probe" in
  let opt = Ll_test.captured_lowering ~name:"acc_probe" probe in
  let seed = List.find_exn (seeds_of ~limits:(seed_limits ~d_prec:single) opt) ~f:loop_site in
  let transform o =
    let applied =
      Sched.apply
        (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:seed.sp o))
        o
    in
    (match classify applied with
    | Loop_site _ -> ()
    | _ -> Verdict.fail "the accumulating matmul lost its masked persistent fragment");
    [ applied ]
  in
  let got, mma = with_forced false (fun () -> run_accum "acc_masked" transform) in
  p_all2 "masked scratch preserves every cell of a prefilled materialized accumulator" got want
    ~f:Float.equal;
  in_leg ~leg:scope_leg "the unforced accumulation renders a persistent fragment" (fun label ->
      p label (mma.Ir.C_syntax.fragment_scopes > 0));
  (* Forcing at scope entry bypasses both the register hook and per-statement intrinsics. The
     lane-zero copies must now transport every cell through the local fragment array. *)
  let got, mma = with_forced true (fun () -> run_accum "acc_declined" transform) in
  p "forced masked accumulation renders only scalar fallback statements and no fragment scopes"
    (Ll_test.all_declined ~what:"acc_declined" (Ll_test.renderings mma)
    && mma.Ir.C_syntax.fragment_scopes = 0);
  p_all2 "the both-decline fallback matches the prefilled materialized accumulator" got want
    ~f:Float.equal

(* --- The f16 x f16 -> f32 conv: 6 x 6 output over 8 in-channels, a 3x3 window, 20 out-channels,
   batch 2 -- neither the 6 rows nor the 20 out-channels a multiple of any backend's tile. --- *)
let rows = 6
let ic = 8
let oc = 20

let cx_f =
  Ll_test.operand ~b:[ 2 ]
    ~o:[ rows + 2; rows + 2; ic ]
    ~i:[]
    (Ll_test.weighted ~weights:[| 1; 1; 2; 3 |] ~modulus:5 ~offset:0. ~stride:1.)

let kernel ~oc =
  Ll_test.operand ~b:[] ~o:[ oc ] ~i:[ 3; 3; ic ]
    (Ll_test.weighted ~weights:[| 2; 1; 1; 3 |] ~modulus:4 ~offset:0. ~stride:1.)

let ck_f = kernel ~oc

let make_conv ~channels:oc ~prec tag =
  let x = NTDSL.init ~l:(tag ^ "x") ~prec ~b:[ 2 ] ~o:[ rows + 2; rows + 2; ic ] ~f:cx_f () in
  let kern = NTDSL.init ~l:(tag ^ "k") ~prec ~i:[ 3; 3; ic ] ~o:[ oc ] ~f:(kernel ~oc) () in
  let%op pr =
    x +* "...| 1*oh<+kh, 1*ow<+kw, ..ic..; |kh, kw, ..ic.. -> ..oc.. => ...| oh, ow, ..oc.." kern
  in
  Ir.Tnode.update_prec pr.Tensor.value single;
  pr

(* --- The narrowing A/B: f16 x f16 -> f16 under the wide policy, whose fragment scope accumulates
   in f32 on every tensor-core backend (CUDA's inline-PTX arm, HIP's and Metal's converted
   boundary). The products are integers whose k-block partial sums pass 2048, where f16 stops
   holding every integer: the former shared round-trip narrowed the accumulator to f16 after every k
   block, the persistent fragment narrows it once per tile. Both references are computed on the host
   for each seed's own k block, exactly (integers below 2^24 in the f64 chain, rounded to f16 by
   integer arithmetic). --- *)
let nb_f =
  Ll_test.operand ~b:[] ~o:[ n ] ~i:[ n ]
    (Ll_test.weighted ~weights:[| 13; 5 |] ~modulus:61 ~offset:40. ~stride:1.)

let make_narrow tag =
  let a = NTDSL.init ~l:(tag ^ "a") ~prec:half ~i:[ n ] ~o:[ n ] ~f:ma_f () in
  let b = NTDSL.init ~l:(tag ^ "b") ~prec:half ~i:[ n ] ~o:[ n ] ~f:nb_f () in
  let%op c = a * b in
  Ir.Tnode.update_prec c.Tensor.value half;
  c

(* Round a nonnegative integer below 65504 to the nearest f16, ties to even. *)
let round16 x =
  let xi = Float.to_int x in
  if xi < 2048 then xi
  else
    let _, ex = Float.frexp x in
    let ulp = 1 lsl (ex - 1 - 10) in
    let q = xi / ulp and r = xi % ulp in
    let q = if 2 * r > ulp || (2 * r = ulp && q land 1 = 1) then q + 1 else q in
    q * ulp

(* The two narrowings of cell [(i, j)] at k block [bk]: once, and after every k block. *)
let narrowings ~bk =
  Array.init (n * n) ~f:(fun t ->
      let i = t / n and j = t % n in
      let term kk = Float.to_int (ma_f [| i; kk |] *. nb_f [| kk; j |]) in
      let total = List.sum (module Int) (List.range 0 n) ~f:term in
      let per_step =
        List.fold (List.range ~stride:bk 0 n) ~init:0 ~f:(fun acc k0 ->
            let partial = List.sum (module Int) (List.range k0 (Int.min n (k0 + bk))) ~f:term in
            round16 (Float.of_int (acc + partial)))
      in
      (round16 (Float.of_int total), per_step))

let wide f =
  Test_utils.with_policy (fun p -> { p with Ir.Numerics.fp16_arithmetic = Ir.Numerics.Fp16_wide }) f

let narrow_claims () =
  let tag = "nw" in
  let lowering =
    wide (fun () ->
        Ll_test.captured_lowering ~name:(tag ^ "_probe") (Train.forward (make_narrow (tag ^ "p"))))
  in
  let seeds = wide (fun () -> seeds_of ~limits:(seed_limits ~d_prec:half) lowering) in
  structural_claims tag lowering seeds;
  p_all
    (tag
   ^ ": for every loop-site seed's k block the data tell per-step narrowing from once-per-tile")
    (List.filter seeds ~f:loop_site) ~f:(fun s ->
      s.sp.Autotune.sk_bk > 0
      && Array.exists (narrowings ~bk:s.sp.Autotune.sk_bk) ~f:(fun (once, step) -> once <> step));
  let leg =
    Verdict.sub_leg
      (Verdict.leg
         ~when_:(wide (fun () -> gpu_advertises ~d_prec:half))
         ~on:(backend_name ^ " (no f16 tile)") ())
      ~when_:(lazy (wide (fun () -> scope_advertised ~d_prec:half)))
      ~on:(backend_name ^ " (no wide f16 fragment scope)")
  in
  (* Every masked seed, whatever its contraction did: the claim is on the values, so the former
     per-step round-trip fails it by value, not by an empty population. *)
  let masked s = Option.exists s.applied ~f:(fun o -> not (Set.is_empty o.LL.masked_fragments)) in
  in_leg ~leg
    (tag ^ ": every masked seed narrows its f32 accumulator once per tile, not per k block")
    (fun label ->
      let runs = wide (fun () -> execute ~select:masked ~tag ~make:make_narrow seeds) in
      p_all label runs ~f:(fun r ->
          let once = Array.map (narrowings ~bk:r.ex_seed.sp.Autotune.sk_bk) ~f:fst in
          let ok =
            Array.length r.got = Array.length once
            && Array.for_all2_exn r.got once ~f:(fun g o -> Float.equal g (Float.of_int o))
          in
          (if not ok then
             let step = Array.map (narrowings ~bk:r.ex_seed.sp.Autotune.sk_bk) ~f:snd in
             let differ ref_ =
               if Array.length r.got <> Array.length ref_ then "all"
               else
                 Int.to_string
                   (Array.counti r.got ~f:(fun i g -> not (Float.equal g (Float.of_int ref_.(i)))))
             in
             Stdio.eprintf
               "%s: not the once-narrowed values (%s cells differ from them, %s from the per-step \
                narrowing; %d persistent-fragment scopes)\n"
               r.ex_seed.label (differ once) (differ step) r.census.Ir.C_syntax.fragment_scopes);
          ok))

let reference ~make tag =
  lazy (fst (run ~name:(tag ^ "_ref") ~transform:(fun o -> [ o ]) (make (tag ^ "r"))))

let check_handoff runs =
  let leg = Verdict.leg ~when_:on_gpu ~on:(backend_name ^ " (no device pointers)") () in
  in_leg ~leg "the materialized scratch destination and tail omit restrict, the input retains it"
    (fun label ->
      let ident = Generated.node_ident ~facts:(Context.backend_facts_of_name backend_name) in
      p_all label runs ~f:(fun r ->
          (* Per-parameter pointers and Metal's derived pool pointers differ in spacing. *)
          let has prefix label = String.is_substring r.src ~substring:(prefix ^ ident label) in
          let plain name = has "*" name || has "* " name in
          plain "pr" && plain "out"
          && (has "__restrict__ " "ep_partial_s0x" || has "__restrict " "ep_partial_s0x")))

(* Keep the valid prefix as a positive control. Omitting the step from the transfer must not let a
   malformed fragment copy through as a plain write, even on a one-trip step. *)
let refuses_missing_step probe s =
  let ops = Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec ~p:s.sp probe) in
  match List.rev ops with
  | Sched.Fuse_epilogue { target; _ } :: rest -> (
      let pre = Sched.apply (List.rev rest) probe in
      match classify pre with
      | Loop_site
          {
            fr_rest = Workgroup_barrier :: For_loop { body = For_loop { index = step; _ }; _ } :: _;
            _;
          } ->
          let llc =
            LL.map_indices ~fidx:(Ir.Indexing.subst_symbol step ~by:(Fixed_idx 0)) pre.llc
          in
          Sched.can_fuse_epilogue ~target pre
          && not (Sched.can_fuse_epilogue ~target { pre with llc })
      | _ -> false)
  | _ -> false

let fused_claim ~tag ~limits ~make ~geometry ~scope_leg =
  let make name =
    let product = make name in
    let%op out = product + 17.0 in
    Tensor.with_forward_requests [ (product.Tensor.value, Materialize) ] out
  in
  let probe = Ll_test.captured_lowering ~name:(tag ^ "_probe") (Train.forward (make (tag ^ "p"))) in
  let seeds = seeds_of ~limits probe in
  let proposed = List.filter seeds ~f:(fun s -> s.sp.sk_epilogue && scratch_predicate probe s.sp) in
  p_all (tag ^ ": every proposed padded scratch epilogue applies") proposed ~f:loop_site;
  let twins = List.filter proposed ~f:loop_site in
  Stdio.eprintf "%s: %d of %d seeds are fused masked twins (not part of the golden)\n%!" tag
    (List.length twins) (List.length seeds);
  p_exists (tag ^ ": the fused twin covers the intended column geometry") twins ~f:(fun s ->
      match classify (Option.value_exn s.applied) with
      | Loop_site r -> geometry (Ir.Tnode.dims_array r.fr_target).(1) s.sp.sk_simd
      | _ -> false);
  p_all
    (tag ^ ": each fused tail reads its own lane's store inside the masks")
    twins ~f:(distributed ~fused:true);
  p_all
    (tag ^ ": a missing scratch column step refuses fusion")
    twins ~f:(refuses_missing_step probe);
  let want = Lazy.force (reference ~make tag) in
  let runs = execute ~tag ~make twins in
  if String.equal tag "ep_partial" then check_handoff (List.take runs 1);
  in_leg ~leg:scope_leg (tag ^ ": fused twins render persistent fragment scopes") (fun label ->
      p_all label runs ~f:(fun r -> r.census.fragment_scopes > 0));
  p_all (tag ^ ": every fused twin matches the materialized reference") runs ~f:(fun r ->
      Array.equal Float.equal r.got want);
  let forced =
    with_forced true (fun () -> execute ~tag:(tag ^ "_declined") ~make (List.take twins 1))
  in
  p_all (tag ^ ": forced fused tail renders only scalar fallback statements") forced ~f:(fun r ->
      Ll_test.all_declined ~what:tag (Ll_test.renderings r.census) && r.census.fragment_scopes = 0);
  p_all (tag ^ ": forced fused tail matches the materialized reference") forced ~f:(fun r ->
      Array.equal Float.equal r.got want)

let fused_half ~scope_leg =
  let limits = seed_limits ~d_prec:single in
  fused_claim ~scope_leg ~tag:"ep_mm" ~limits
    ~make:(make_matmul ~prec:half ~d_prec:single)
    ~geometry:Int.equal;
  fused_claim ~scope_leg ~tag:"ep_narrow" ~limits ~make:(make_conv ~channels:12 ~prec:half)
    ~geometry:(fun n w -> n < w);
  fused_claim ~scope_leg ~tag:"ep_partial" ~limits ~make:(make_conv ~channels:44 ~prec:half)
    ~geometry:(fun n w -> n > w && n % w <> 0)

let () =
  let f32_leg =
    Verdict.leg ~when_:(gpu_advertises ~d_prec:single) ~on:(backend_name ^ " (no f16->f32 tile)") ()
  in

  let scope_leg =
    Verdict.sub_leg f32_leg
      ~when_:(lazy (scope_advertised ~d_prec:single))
      ~on:(backend_name ^ " (no fragment scope)")
  in
  accumulating_claim ~scope_leg;
  fused_half ~scope_leg;

  (* Every partial sum of both f32 reductions is exact whatever the association, so each correct
     rendering returns the reference's bits. *)
  let mm_products = Ll_test.matmul_products ~m:n ~n ~k:n ma_f mb_f in
  let cv_products =
    Ll_test.reduction_cells ~out:[| 2; rows; rows; oc |] ~over:[| 3; 3; ic |] (fun o r ->
        cx_f [| o.(0); o.(1) + r.(0); o.(2) + r.(1); r.(2) |]
        *. ck_f [| o.(3); r.(0); r.(1); r.(2) |])
  in
  List.iter
    [
      ("mm", make_matmul ~prec:half ~d_prec:single, mm_products);
      ("cv", make_conv ~channels:oc ~prec:half, cv_products);
    ]
    ~f:(fun (tag, make, products) ->
      p_all
        (tag ^ ": every partial sum is exact in f32")
        products
        ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits single));
      let lowering =
        Ll_test.captured_lowering ~name:(tag ^ "_probe") (Train.forward (make (tag ^ "p")))
      in
      let seeds = seeds_of ~limits:(seed_limits ~d_prec:single) lowering in
      structural_claims tag lowering seeds;
      let want = reference ~make tag in
      p_all2
        (tag ^ ": the executed reference equals the premise's host sums")
        (Lazy.force want)
        (Array.of_list (List.map products ~f:(List.sum (module Float) ~f:Fn.id)))
        ~f:Float.equal;
      executed_claims ~scope_leg ~tag ~want (lazy (execute ~tag ~make seeds)))

let () = narrow_claims ()

(* Half-precision operands cannot buy the four-byte async copy. The integer inputs here stay exact
   in tf32 as well as f32. *)
let () =
  Test_utils.with_policy
    (fun p -> { p with Ir.Numerics.tf32_matmuls = true })
    (fun () ->
      let can_run =
        on_gpu
        && Option.exists host_limits.BI.mma ~f:(fun mma ->
            List.mem mma.BI.mma_pipeline_depths 2 ~equal:Int.equal)
        && Poly.equal
             (Ll_test.tensorized_capability ~is_gpu:true ~is_cpu:false ~limits:host_limits
                ~a_prec:single ~b_prec:single ~d_prec:single)
             `Advertised
      in
      let limits =
        if can_run then host_limits
        else
          let limits = Ll_test.f32_mma_limits in
          {
            limits with
            mma = Option.map limits.mma ~f:(fun m -> { m with mma_pipeline_depths = [ 2 ] });
          }
      in
      let leg = Verdict.leg ~when_:can_run ~on:(backend_name ^ " (no f32 depth-2 tile)") () in
      fused_claim ~tag:"ep_f32" ~scope_leg:leg
        ~limits:(if can_run then host_limits else Ll_test.f32_mma_limits)
        ~make:(make_matmul ~prec:single ~d_prec:single)
        ~geometry:Int.equal;
      List.iter
        [
          ("pd_mm", make_matmul ~prec:single ~d_prec:single);
          ("pd_cv", make_conv ~channels:oc ~prec:single);
        ]
        ~f:(fun (tag, make) ->
          let opt =
            Ll_test.captured_lowering ~name:(tag ^ "_probe") (Train.forward (make (tag ^ "p")))
          in
          let seeds = seeds_of ~limits opt in
          let rotating_twin s =
            s.sp.Autotune.sk_depth = 2 && loop_site s
            && Option.exists s.applied ~f:(fun o ->
                Map.exists o.LL.pipelined ~f:(fun t -> t.LL.pt_depth = 2))
          in
          p_exists
            (tag ^ ": a proposed masked loop-site twin applies with rotating depth-2 tiles")
            seeds ~f:rotating_twin;
          let runs =
            lazy (execute ~tag ~make (Option.to_list (List.find seeds ~f:rotating_twin)))
          in
          in_leg ~leg (tag ^ ": the padded depth-2 twin renders a persistent fragment scope")
            (fun label ->
              p_all label (Lazy.force runs) ~f:(fun r -> r.census.Ir.C_syntax.fragment_scopes > 0));
          in_leg ~leg (tag ^ ": the padded depth-2 twin matches its materialized reference")
            (fun label ->
              let want = Lazy.force (reference ~make tag) in
              p_all label (Lazy.force runs) ~f:(fun r -> Array.equal Float.equal r.got want))))
