(* gh-ocannl-1164: a fissioned schedule-cache winner persists its segmentation and replays it.

   The entry records every segment of the winner's fission -- kind, length in units, pre-schedule
   digest, schedule (zero expansions included) -- and a replay cuts the routine there instead of
   re-deriving the cuts under the replaying process's policy. So the policy's inputs are not in the
   cache key, and a winner replays identically after they change.

   The workload is the lm_head shape (a materialized rank-3 GEMM and the row max that reads it),
   whose finer [arity_cuts] segmentation (gh-ocannl-574) is not what the default policy derives: the
   stored winner is that fine segmentation, so every replay below applies a segmentation the current
   policy would not produce.

   1. The policy change is real: the default segmentation differs from the stored one, and on GPU
   backends the changed configuration re-derives a different zero expansion than the stored one. 2.
   The cache key does not move with the segmentation policy. 3. The winner replays from the cache
   before and after the configuration change, computes the right values both times, and emits the
   same code byte for byte, up to the numbering of fresh names. 4. Validity: a segmentation that
   does not partition the routine is refused by [Schedule.fission_segmented]; one that partitions it
   at other boundaries applies, but its segments are not the ones the schedules were saved against,
   so the replay declines and the tuner re-searches. 5. Segments are matched by position: two
   segments with one structural digest (the digest leaves placements out, and placements decide a
   segment's kind and schedule) keep their own saved schedules through a replay. 6. A folded segment
   (gh-ocannl-1175: a reduction's zero expanded into its kernel) replays after the zero policy stops
   proposing that fold, with or without search: the recorded fold is rebuilt from its proven target,
   never re-asked of the current policy. Its structural leg (gh-ocannl-1275) derives the fold under
   a synthetic GPU policy, so it runs on every backend, cc included; the executed legs fold only on
   a GPU backend. 7. The unfissioned routine's single segment records whether its head zero stayed
   whole ([`Unfolded], gh-ocannl-1480), and a replay rebuilds exactly the segment it recorded; a
   [`Normal] record of it still replays folded. 8. Replay never re-coalesces adjacent unscheduled
   segments and restores every placement promotion (pre-promoted and crossing) when a replay raises.
   9. Replay skips [analyze_parallel_chains] on every unit (including folded zero expansions) while
   reproducing derived segmentations across zero runs, parallelizable nests, bare [Bail] writes and
   folded zeros. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module SC = Ir.Schedule_cache

let save_segments_exn segmentation tuples =
  Sched.or_raise_transform (SC.save_segments segmentation tuples)

module Generated = Test_utils.Generated
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Generated.init ~backend_name
let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let is_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)
let cache_dir = "autotune_cache_fission_replay"

(* The dune sandbox persists across runs: a previous run's entry would turn the first lookup into a
   replay of whatever that run stored. *)
let clean_cache dir =
  if Stdlib.Sys.file_exists dir && Stdlib.Sys.is_directory dir then
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f))

let replayed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

let completed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Searched -> true | _ -> false

let approx_tol _ = 1e-2

(* Emitted code up to the numbering of fresh names: loop symbols ([i40], [i40_lo]) and value
   temporaries ([v5_z]) carry process-wide counters, so two compiles of one schedule in one process
   differ in exactly those digits. Each stem -- the letter and its digits -- is renumbered by first
   occurrence; everything else must match byte for byte. *)
let alpha_normalize src =
  let is_ident c = Char.is_alphanum c || Char.equal c '_' in
  let stems = Hashtbl.create (module String) in
  let buf = Buffer.create (String.length src) in
  let len = String.length src in
  let rec go i =
    if i < len then
      if is_ident src.[i] && (i = 0 || not (is_ident src.[i - 1])) then (
        let j = ref (i + 1) in
        while !j < len && Char.is_digit src.[!j] do
          Int.incr j
        done;
        let stem = String.sub src ~pos:i ~len:(!j - i) in
        let fresh =
          (Char.equal src.[i] 'i' || Char.equal src.[i] 'v')
          && !j > i + 1
          && (!j = len || not (Char.is_alpha src.[!j]))
        in
        if fresh then
          Buffer.add_string buf
            (Printf.sprintf "%c#%d" src.[i]
               (Hashtbl.find_or_add stems stem ~default:(fun () -> Hashtbl.length stems)))
        else Buffer.add_string buf stem;
        go !j)
      else (
        Buffer.add_char buf src.[i];
        go (i + 1))
  in
  go 0;
  Buffer.contents buf

let pre_digests tuples =
  List.map tuples ~f:(fun (_, pre, _, _) -> SC.digest (SC.canonicalize ~with_placements:false pre))

(* A routine under test: its base lowering (what [Autotune.tune] replays against) and the context
   facts its cache key is made of. *)
type routine = {
  fresh : Context.t;  (** No routine is linked on it. *)
  comp : Ir.Assignments.comp;
  snap : Cache_plant_ctx.snapshot;
  limits : Ir.Backend_intf.hardware_limits;
  base_opt : LL.optimized;
  base_canon : SC.canonical;
}

let lower comp =
  let base_ctx = Context.auto () in
  let captured = ref None in
  let _ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.auto ()) comp Ir.Indexing.Empty
  in
  let base_opt = Option.value_exn ~here:[%here] !captured in
  {
    fresh = base_ctx;
    comp;
    snap = Cache_plant_ctx.snapshot base_ctx;
    limits = Context.hardware_limits base_ctx;
    base_opt;
    base_canon = SC.canonicalize base_opt;
  }

(* The autotuner's fissioned pipeline: its placements ([promote_locals] on GPU) and the search's
   aggressive presets. *)
let preset rut o =
  if is_gpu then Sched.default_gpu ~min_parallel:1 ~limits:rut.limits o
  else if is_cpu then Sched.default_cpu ~min_work:0 o
  else []

let zero_sched rut tns = if is_gpu then Sched.zero_expansion ~limits:rut.limits tns else []

let fission rut ?arity_cuts ?fold_zeros ?keep_mapping () =
  Sched.or_raise_transform
    (Sched.fission_segmented ~promote_locals:is_gpu ?arity_cuts ?fold_zeros ?keep_mapping
       ~preset:(fun o -> Ok (preset rut o))
       ~zero_sched:(zero_sched rut) ~static_indices:[] rut.base_opt)

(* A recorded segmentation is applied with empty schedules: these checks are about the cuts. *)
let replay_fission rut ~plan () =
  Sched.or_raise_transform
    (Sched.fission_replay ~promote_locals:is_gpu ~plan
       ~schedule:(fun _ _ -> Ok (Some []))
       ~preset:(fun o -> Ok (preset rut o))
       ~zero_sched:(zero_sched rut) ~static_indices:[] rut.base_opt)

module Observing = Autotune.Make (Scripted_search.Driver)

let cache_key rut = Cache_plant_ctx.key rut.snap rut.base_canon

(* A fissioned winner stored the way [Autotune.tune] stores one. *)
let store ~cache_dir rut segments =
  Cache_plant_ctx.plant ~segments ~compiled:(rut.fresh, rut.comp) ~cache_dir rut.snap rut.base_canon

let tune ?search ~name ~cache_dir comp ~read =
  let report = ref None in
  let ((ctx, routine), observed), ios =
    SC.recording_cache_io (fun () ->
        Scripted_search.with_observed_identity (fun () ->
            Observing.tune ?search ~name ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
              ~report:(fun rep -> report := Some rep)
              (Context.auto ()) comp Ir.Indexing.Empty))
  in
  let keyed = Option.value_exn ~here:[%here] observed in
  (* Run twice: the forward is idempotent, but fresh buffers are already zero, so a replayed zero
     that never runs shows only on the second run, as a doubled sum (gh-ocannl-1625). *)
  let ctx = Context.run (Context.run ctx routine) routine in
  let values = read ctx in
  Context.release ctx;
  (values, !report, { Cache_plant.keyed; ios })

let lookups_only (p : Cache_plant.producer) =
  {
    p with
    ios =
      List.filter p.ios ~f:(fun (io : SC.cache_io) ->
          match io.op with SC.Lookup -> true | SC.Store -> false);
  }

let can_read_generated producers =
  List.for_all producers ~f:(fun (p : Cache_plant.producer) ->
      p.keyed && List.for_all p.ios ~f:(Fn.non Cache_plant.refused))

let () =
  clean_cache cache_dir;
  let b = 4 and n = 32 and m = 64 and k = 16 in
  let xv =
    Array.init
      (b * n * k)
      ~f:(Ll_test.cycle_flat ~dims:[| b; n; k |] ~modulus:7 ~offset:0. ~stride:0.25)
  in
  let wv =
    Array.init (k * m) ~f:(Ll_test.cycle_flat ~dims:[| k; m |] ~modulus:5 ~offset:0. ~stride:0.125)
  in
  let z_expected =
    Array.init
      (b * n * m)
      ~f:(fun idx ->
        let bi = idx / (n * m) in
        let i = idx % (n * m) / m and j = idx % m in
        let acc = ref 0. in
        for kk = 0 to k - 1 do
          acc := !acc +. (xv.((bi * n * k) + (i * k) + kk) *. wv.((kk * m) + j))
        done;
        !acc)
  in
  let r_expected =
    Array.init (b * n) ~f:(fun row ->
        Array.fold
          (Array.sub z_expected ~pos:(row * m) ~len:m)
          ~init:Float.neg_infinity ~f:Float.max)
  in
  let x = TDSL.ndarray xv ~label:[ "x" ] ~batch_dims:[ b ] ~output_dims:[ n; k ] () in
  let w = TDSL.ndarray wv ~label:[ "w" ] ~output_dims:[ k; m ] () in
  let%op z = x +* "b|ik;kj=>b|ij" w in
  let%op r = z @^^ "b|ij => b|i" in
  let comp =
    Train.forward r
    |> Ir.Assignments.with_requests
         [ (z.Tensor.value, Ir.Tnode.Materialize); (z.Tensor.value, Ir.Tnode.Observe) ]
  in
  let name = "seg_replay" in
  let rut = lower comp in
  let limits = rut.limits in
  let zero_sched = zero_sched rut in
  let fission ?arity_cuts ?keep_mapping () = fission rut ?arity_cuts ?keep_mapping () in
  let replay_fission ~plan = replay_fission rut ~plan () in
  let fine_segmentation, fine_tuples = fission ~arity_cuts:true () in
  let saved = List.map (save_segments_exn fine_segmentation fine_tuples) ~f:fst in
  (* What a re-deriving replay would give a zeros segment: its zero expansion under [zero_sched],
     saved against the segment as the stored schedule is. *)
  let rederived_zeros_differ ~zero_sched (s, (_, pre, _, _)) =
    match s.SC.seg_kind with
    | `Normal | `Solo | `Unfolded -> false
    | `Zeros ->
        let tns =
          List.filter_map (LL.flat_lines [ pre.LL.llc ]) ~f:(function
            | LL.Zero_out tn -> Some tn
            | _ -> None)
        in
        let pre_canon = SC.canonicalize ~with_placements:false pre in
        let rederived, _ =
          Sched.or_raise_transform (SC.to_saved (SC.base_registry pre_canon) (zero_sched tns))
        in
        not (SC.equal_saved_schedule rederived s.SC.seg_saved)
  in
  (* The structural leg of the re-derivation claim in 2-3 (gh-ocannl-1626): per-PR CI runs cc, whose
     zero policy proposes nothing, so the stored zeros segment's schedule and its re-derived one are
     both empty there. The fine segmentation is saved here as well under the GPU pipeline at no
     hardware limits whatever the host -- promoted locals, the GPU preset and zero policy -- whose
     zero expansion reads the configured block size and threshold. The control: before the
     configuration changes, re-deriving it reproduces the stored expansion. *)
  let synthetic_limits = Ir.Backend_intf.no_hardware_limits in
  let synthetic_zero_sched = Sched.zero_expansion ~limits:synthetic_limits in
  let synthetic_saved, synthetic_tuples =
    let segmentation, tuples =
      Sched.or_raise_transform
        (Sched.fission_segmented ~promote_locals:true ~arity_cuts:true
           ~preset:(fun o -> Ok (Sched.default_gpu ~min_parallel:1 ~limits:synthetic_limits o))
           ~zero_sched:synthetic_zero_sched ~static_indices:[] rut.base_opt)
    in
    (List.map (save_segments_exn segmentation tuples) ~f:fst, tuples)
  in
  p
    "2 (structural): under the GPU pipeline the stored fine segmentation carries a zeros segment \
     with a non-empty zero expansion"
    (List.exists synthetic_saved ~f:(fun s ->
         Poly.equal s.SC.seg_kind `Zeros && not (List.is_empty s.SC.seg_saved)));
  p_none
    "2 (structural control): before the configuration changes, the GPU zero policy re-derives \
     every stored zeros segment's expansion"
    (List.filter (List.zip_exn synthetic_saved synthetic_tuples) ~f:(fun (s, _) ->
         Poly.equal s.SC.seg_kind `Zeros))
    ~f:(rederived_zeros_differ ~zero_sched:synthetic_zero_sched);
  let store = store ~cache_dir rut in
  let tune () =
    tune ~name ~cache_dir comp ~read:(fun ctx ->
        (Context.get_values ctx z.Tensor.value, Context.get_values ctx r.Tensor.value))
  in
  let expected = Array.append z_expected r_expected in
  let correct label (zv, rv) = p_close label (Array.append zv rv) expected ~tol:approx_tol in
  (* The emitted source of the fissioned routine: the batch of its segment kernels. *)
  let fissioned_source = name ^ "__seg" in

  (* --- 1. The stored segmentation is one the policy would not derive. --- *)
  p "the stored segmentation fissions the routine" (List.length saved >= 2);
  p_exists "the stored segmentation carries a zeros segment" saved ~f:(fun s ->
      match s.SC.seg_kind with `Zeros -> true | `Normal | `Solo | `Unfolded -> false);
  let ledger = Cache_plant.store_ledger () in
  let key_before = cache_key rut in
  let planted_a = store saved in
  Cache_plant.charge ledger ~dir:cache_dir ~bound:1 planted_a;

  (* --- 2-3. Replay under the configuration the entry was stored under. --- *)
  Generated.arm fissioned_source;
  let values_a, report_a, search_a = tune () in
  let search_a = lookups_only search_a in
  let source_a =
    if can_read_generated [ planted_a; search_a ] then Some (Generated.read fissioned_source)
    else None
  in
  Cache_plant.rests_on [ planted_a; search_a ] "the stored winner replays from the cache"
    (Option.value_map report_a ~default:false ~f:replayed);
  Cache_plant.rests_on [ planted_a; search_a ] "the replay is fissioned"
    (Option.value_map report_a ~default:false ~f:(fun r -> r.Autotune.fissioned));
  correct "the replay computes the right values" values_a;

  (* The segmentation policy changes: block size, minimum parallelism and workgroup fill feed the
     default GPU schedule, hence the schedule-aware merge decision and the zero expansion; the CPU
     minimum work feeds the default CPU schedule. *)
  List.iter
    [
      ("OCANNL_GPU_SCHEDULE_BLOCK_SIZE", "32");
      ("OCANNL_GPU_SCHEDULE_MIN_PARALLEL", "1000000");
      ("OCANNL_GPU_SCHEDULE_WORKGROUP_FILL", "1");
      ("OCANNL_CPU_SCHEDULE_MIN_WORK", "1000000");
    ]
    ~f:(fun (var, value) -> Unix.putenv var value);
  let policy_segmentation, _ =
    fission ?keep_mapping:(Sched.fission_keep_mapping ~is_gpu ~limits) ()
  in
  p "the current policy segments the routine differently from the stored segmentation"
    (not (Sched.equal_segmentation policy_segmentation (SC.segmentation_of saved)));
  (* What a re-deriving replay would give a zeros segment now: its zero expansion under the changed
     configuration. *)
  gated ~when_:is_gpu ~on:backend_name
    "the changed configuration re-derives a different zero expansion than the stored one"
    (List.exists (List.zip_exn saved fine_tuples) ~f:(rederived_zeros_differ ~zero_sched));
  p
    "2 (structural): under the GPU pipeline the changed configuration re-derives a different zero \
     expansion than the stored one"
    (List.exists
       (List.zip_exn synthetic_saved synthetic_tuples)
       ~f:(rederived_zeros_differ ~zero_sched:synthetic_zero_sched));
  p "the cache key does not move with the segmentation policy"
    (Option.equal String.equal key_before (cache_key rut));
  Generated.arm fissioned_source;
  let values_b, report_b, search_b = tune () in
  let search_b = lookups_only search_b in
  Cache_plant.rests_on [ planted_a; search_b ]
    "after the policy change the winner still replays from the cache"
    (Option.value_map report_b ~default:false ~f:replayed);
  correct "after the policy change the replay computes the right values" values_b;
  let source_b =
    if can_read_generated [ planted_a; search_a; search_b ] then
      Some (Generated.read fissioned_source)
    else None
  in
  Cache_plant.rests_on [ planted_a; search_a; search_b ]
    "after the policy change the replay emits identical code"
    (match (source_a, source_b) with
    | Some a, Some b -> String.equal (alpha_normalize a) (alpha_normalize b)
    | _ -> false);

  (* --- 4. Replay validity. --- *)
  let refused = function
    | Ir.Schedule_outcome.Cause_at (_, Ir.Schedule_outcome.Illegal_schedule { check; _ }) ->
        String.equal check "Schedule.fission_segmented"
    | _ -> false
  in
  let raises plan = match replay_fission ~plan with _ -> false | exception exn -> refused exn in
  p "a segmentation covering fewer statements than the routine is refused"
    (raises (List.drop_last_exn fine_segmentation));
  p "a segmentation with an empty segment is refused" (raises ((`Normal, 0) :: fine_segmentation));
  (* Other boundaries over the same statements: the first two segments as one. *)
  let merged =
    match saved with
    | s0 :: s1 :: rest -> { s0 with SC.seg_units = s0.SC.seg_units + s1.SC.seg_units } :: rest
    | _ -> saved
  in
  let applied =
    match replay_fission ~plan:(SC.segmentation_of merged) with
    | segmentation, tuples -> Some (List.map (save_segments_exn segmentation tuples) ~f:fst)
    | exception exn when refused exn -> None
  in
  p "a segmentation at other boundaries still partitions the routine" (Option.is_some applied);
  p "its segments are not the ones the schedules were saved against"
    (match applied with
    | Some segs ->
        not
          (List.equal String.equal
             (List.map segs ~f:(fun s -> s.SC.seg_digest))
             (List.map merged ~f:(fun s -> s.SC.seg_digest)))
    | None -> false);
  let planted_c = store merged in
  Cache_plant.charge ledger ~dir:cache_dir ~bound:1 planted_c;
  (* Legs 2-3 showed this store path hitting under this key, and the entry differs from that one
     only in its boundaries, so a search here is the replay declining, not a lookup miss. Scope the
     waiver to lookups so a store refusal from the fallback re-search cannot waive the claim. *)
  let values_c, report_c, search_c = tune () in
  let search_c = lookups_only search_c in
  Cache_plant.rests_on [ planted_c; search_c ]
    "a stored segmentation that no longer applies declines to a re-search"
    (Option.value_map report_c ~default:false ~f:completed);
  Cache_plant.judge_stores ledger ~dir:cache_dir
    "not every planted schedule-cache store was refused";
  correct "the re-searched routine computes the right values" values_c

(* --- 5. Segments are matched by position, not by digest. --- *)
let () =
  let cache_dir = "autotune_cache_fission_replay_positional" in
  clean_cache cache_dir;
  let b = 2 and n = 16 and m = 32 in
  let xv =
    Array.init
      (b * n * m)
      ~f:(Ll_test.cycle_flat ~dims:[| b; n; m |] ~modulus:7 ~offset:0. ~stride:0.25)
  in
  let wv =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:5 ~offset:0. ~stride:0.125)
  in
  let matmul a =
    Array.init
      (b * n * m)
      ~f:(fun idx ->
        let row = idx / m and j = idx % m in
        let acc = ref 0. in
        for kk = 0 to m - 1 do
          acc := !acc +. (a.((row * m) + kk) *. wv.((kk * m) + j))
        done;
        !acc)
  in
  let z2_expected = matmul (matmul (Array.map xv ~f:(fun v -> 2. *. v))) in
  let x0 = TDSL.ndarray xv ~label:[ "x0" ] ~batch_dims:[ b ] ~output_dims:[ n; m ] () in
  let w1 = TDSL.ndarray wv ~label:[ "w1" ] ~output_dims:[ m; m ] () in
  let w2 = TDSL.ndarray wv ~label:[ "w2" ] ~output_dims:[ m; m ] () in
  let%op x = x0 + x0 in
  let%op z1 = x +* "b|ik;kj=>b|ij" w1 in
  let%op z2 = z1 +* "b|ik;kj=>b|ij" w2 in
  let comp =
    Train.forward z2
    |> Ir.Assignments.with_requests
         [ (x.Tensor.value, Ir.Tnode.Materialize); (z1.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let rut = lower comp in
  let segmentation, tuples = fission rut () in
  let derived = List.map (save_segments_exn segmentation tuples) ~f:fst in
  (* Two segments with one digest: the zeroings of [z1] and [z2], one shape and precision. *)
  let twins =
    List.find_mapi derived ~f:(fun i s ->
        List.find_mapi derived ~f:(fun j s' ->
            Option.some_if (j > i && String.equal s.SC.seg_digest s'.SC.seg_digest) (i, j)))
  in
  p "the routine has two segments with one structural digest" (Option.is_some twins);
  let i, j = Option.value twins ~default:(0, 0) in
  (* The later twin gets a schedule of its own: its zeroing expanded into a plain serial nest, which
     no preset gives the earlier one. *)
  let own =
    let _, pre, _, _ = List.nth_exn tuples j in
    let expand =
      List.filter_map (LL.flat_lines [ pre.LL.llc ]) ~f:(function
        | LL.Zero_out tn -> Some (fst (Sched.expand_zero ~tn))
        | _ -> None)
    in
    fst
      (Sched.or_raise_transform
         (SC.to_saved (SC.base_registry (SC.canonicalize ~with_placements:false pre)) expand))
  in
  let stored =
    List.mapi derived ~f:(fun k s -> if k = j then { s with SC.seg_saved = own } else s)
  in
  p "the twins carry different schedules"
    (not
       (SC.equal_saved_schedule (List.nth_exn stored i).SC.seg_saved
          (List.nth_exn stored j).SC.seg_saved));
  let planted_twins = store ~cache_dir rut stored in
  let got, report, search_twins =
    tune ~name:"seg_twins" ~cache_dir comp ~read:(fun ctx -> Context.get_values ctx z2.Tensor.value)
  in
  let search_twins = lookups_only search_twins in
  Cache_plant.rests_on [ planted_twins; search_twins ] "the twins' entry replays from the cache"
    (Option.value_map report ~default:false ~f:replayed);
  Cache_plant.rests_on [ planted_twins; search_twins ] "each twin replays its own schedule"
    (Option.value_map report ~default:false ~f:(fun r ->
         SC.equal_saved_schedule r.Autotune.best_schedule
           (List.concat_map stored ~f:(fun s -> s.SC.seg_saved))));
  p_close "the twins' replay computes the right values" got z2_expected ~tol:approx_tol

(* --- 6. A folded segment replays under a zero policy that no longer proposes the fold. --- *)
let () =
  let cache_dir = "autotune_cache_fission_replay_folded" in
  clean_cache cache_dir;
  (* Sections 1-4 left the GPU threshold raised; the fold is derived under a permissive one. *)
  Unix.putenv "OCANNL_GPU_SCHEDULE_MIN_PARALLEL" "1";
  let b = 2 and s = 16 and h = 2 and j = 16 and k = 32 in
  let xv =
    Array.init
      (b * s * k)
      ~f:(Ll_test.cycle_flat ~dims:[| b; s; k |] ~modulus:7 ~offset:0. ~stride:0.25)
  in
  let wv =
    Array.init
      (h * j * k)
      ~f:(Ll_test.cycle_flat ~dims:[| h; j; k |] ~modulus:5 ~offset:0. ~stride:0.125)
  in
  let expected =
    Array.init
      (b * s * h * j)
      ~f:(fun idx ->
        let o = Ll_test.unflat ~dims:[| b; s; h; j |] idx in
        let acc = ref 0. in
        for kk = 0 to k - 1 do
          acc :=
            !acc
            +. 2.
               *. xv.(Ll_test.flat ~dims:[| b; s; k |] [| o.(0); o.(1); kk |])
               *. wv.(Ll_test.flat ~dims:[| h; j; k |] [| o.(2); o.(3); kk |])
        done;
        !acc)
  in
  let x0 = TDSL.ndarray xv ~label:[ "fx0" ] ~output_dims:[ b; s; k ] () in
  let w = TDSL.ndarray wv ~label:[ "fw" ] ~output_dims:[ h; j; k ] () in
  let%op x = x0 + x0 in
  let%op q = x +* "bsk;hjk=>bshj" w in
  let comp =
    Train.forward q |> Ir.Assignments.with_requests [ (x.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let rut = lower comp in
  (* The structural leg (gh-ocannl-1275), backend-independent. The fold is GPU zero policy, so the
     executed legs below fold only on a GPU backend, and per-PR CI runs cc. Here the plan is derived
     as the tuner derives it ([Ll_test.tuner_segments], gh-ocannl-1483) under a synthetic GPU target
     whatever the host -- promoted locals, the GPU presets and the GPU zero policy, at no hardware
     limits and the permissive threshold this section pins -- and then replayed under a zero policy
     that proposes nothing. The replay must cut the very segments the derivation cut, and every
     saved schedule must reconstruct against its segment unchanged. A policy gate on the replayed
     fold (#1018's round-2 form) leaves the folded segment's head zero whole, so its segment's
     digest moves and the schedule saved against it no longer applies. *)
  let synthetic_segmentation =
    let limits = Ir.Backend_intf.no_hardware_limits in
    let segmentation, tuples =
      Ll_test.tuner_segments ~target:(Ll_test.synthetic_gpu ~limits ()) rut.base_opt
    in
    let expanded_zero (pre : LL.optimized) =
      List.exists (LL.flat_lines [ pre.LL.llc ]) ~f:(function
        | LL.Zero_out _ -> false
        | stmt -> Option.exists (LL.zero_initializer_target stmt) ~f:(Ir.Tnode.equal q.Tensor.value))
    in
    (* Scheduled, so the reconstruction claim below compares a schedule, not two empty ones. *)
    p
      "6 (structural): the synthetic GPU policy folds the projection's zero into a scheduled \
       segment"
      (List.length tuples >= 2
      && List.exists tuples ~f:(fun (kind, pre, sched, _) ->
          Poly.equal kind `Normal && expanded_zero pre && not (List.is_empty sched)));
    let saved = List.map (save_segments_exn segmentation tuples) ~f:fst in
    (* As the autotuner's replay does ([Autotune.saved_fission_replay]): each segment cut is checked
       against the digest its schedule was saved with, and only then reconstructed from it. *)
    let schedule i pre =
      let canon = SC.canonicalize ~with_placements:false pre in
      match List.nth saved i with
      | Some s when String.equal (SC.digest canon) s.SC.seg_digest ->
          Result.map (SC.of_saved canon s.SC.seg_saved) ~f:(fun (sched, _) -> Some sched)
      | _ -> Ok (Some [])
    in
    let replayed =
      match
        Sched.fission_replay ~promote_locals:true ~plan:(SC.segmentation_of saved) ~schedule
          ~preset:(fun o -> Ok (Sched.default_gpu ~min_parallel:1 ~limits o))
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] rut.base_opt
      with
      | Ok result -> Some result
      | Error _ -> None
    in
    p "6 (structural): under a zero policy proposing nothing, the plan replays as recorded"
      (Option.exists replayed ~f:(fun (replayed, _) ->
           Sched.equal_segmentation replayed segmentation));
    p "6 (structural): every replayed segment has the canonical digest it was saved with"
      (Option.exists replayed ~f:(fun (_, rtuples) ->
           List.equal String.equal
             (List.map rtuples ~f:(fun (_, pre, _, _) ->
                  SC.digest (SC.canonicalize ~with_placements:false pre)))
             (List.map saved ~f:(fun s -> s.SC.seg_digest))));
    p "6 (structural): every replayed segment reconstructs the schedule saved for it"
      (Option.exists replayed ~f:(fun (replayed, rtuples) ->
           List.equal SC.equal_saved_schedule
             (List.map (save_segments_exn replayed rtuples) ~f:(fun (s, _) -> s.SC.seg_saved))
             (List.map saved ~f:(fun s -> s.SC.seg_saved))));
    segmentation
  in
  let folded_label = "the folded segmentation opens a segment with the projection's zero" in
  (* The tuner's own segmentation on the host ([Ll_test.tuner_segments]), stored as its winner. *)
  let segmentation, tuples = Ll_test.tuner_segments rut.base_opt in
  let folded =
    List.exists tuples ~f:(fun (kind, pre, _, _) ->
        Poly.equal kind `Normal
        && List.exists (LL.flat_lines [ pre.LL.llc ]) ~f:(fun stmt ->
            Option.exists (LL.zero_initializer_target stmt) ~f:(Ir.Tnode.equal q.Tensor.value)))
  in
  if not is_gpu then Verdict.skipped ~backend:backend_name folded_label
  else p folded_label (folded && List.length tuples >= 2);
  let stored = List.map (save_segments_exn segmentation tuples) ~f:fst in
  let planted_folded = store ~cache_dir rut stored in
  let name = "seg_folded" in
  let source = name ^ "__seg" in
  let tune ?search () =
    tune ?search ~name ~cache_dir comp ~read:(fun ctx -> Context.get_values ctx q.Tensor.value)
  in
  Generated.arm source;
  let got_a, report_a, search_a = tune () in
  let search_a = lookups_only search_a in
  let source_a =
    if can_read_generated [ planted_folded; search_a ] then Some (Generated.read source) else None
  in
  Cache_plant.rests_on [ planted_folded; search_a ] "the folded winner replays from the cache"
    (Option.value_map report_a ~default:false ~f:replayed);
  p_close "the folded replay computes the right values" got_a expected ~tol:approx_tol;
  Unix.putenv "OCANNL_GPU_SCHEDULE_MIN_PARALLEL" "1000000";
  let refolds, _ = Ll_test.tuner_segments rut.base_opt in
  gated ~when_:is_gpu ~on:backend_name "the raised threshold no longer proposes the fold"
    (not (Sched.equal_segmentation refolds segmentation));
  (* The structural leg's twin of the claim above (gh-ocannl-1626): the zero policy reads the
     configured threshold under the synthetic GPU target too, so the raised threshold must move the
     fold the structural leg derived -- the leg's premise is the threshold's, not the target's. *)
  p
    "6 (structural): under the synthetic GPU target the raised threshold no longer proposes the \
     fold"
    (not
       (Sched.equal_segmentation
          (fst
             (Ll_test.tuner_segments
                ~target:(Ll_test.synthetic_gpu ~limits:Ir.Backend_intf.no_hardware_limits ())
                rut.base_opt))
          synthetic_segmentation));
  List.iter [ None; Some false ] ~f:(fun search ->
      let leg = match search with None -> "with search" | Some _ -> "with search disabled" in
      Generated.arm source;
      let got, report, search_p = tune ?search () in
      let search_p = lookups_only search_p in
      Cache_plant.rests_on [ planted_folded; search_p ]
        ("under the raised threshold the folded winner replays from the cache, " ^ leg)
        (Option.value_map report ~default:false ~f:replayed);
      p_close
        ("under the raised threshold the folded replay computes the right values, " ^ leg)
        got expected ~tol:approx_tol;
      let source_p =
        if can_read_generated [ planted_folded; search_a; search_p ] then
          Some (Generated.read source)
        else None
      in
      Cache_plant.rests_on
        [ planted_folded; search_a; search_p ]
        ("under the raised threshold the folded replay emits identical code, " ^ leg)
        (match (source_a, source_p) with
        | Some a, Some b -> String.equal (alpha_normalize a) (alpha_normalize b)
        | _ -> false))

(* --- 7. The unfissioned routine's one segment replays with its head zero as recorded
   (gh-ocannl-1480). A reduction into a scalar is one kernel, opened by its target's whole-node
   zero, which a fold could expand. Recorded as a plain [`Normal] segment, a replay read that zero
   as folded and rebuilt it expanded -- code the recording compile never ran -- so the autotuner's
   digest guard refused every such winner. --- *)
let () =
  Unix.putenv "OCANNL_GPU_SCHEDULE_MIN_PARALLEL" "1";
  let n = 8 in
  let xv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:(-3.) ~stride:0.5)
  in
  let x7 = TDSL.ndarray xv ~label:[ "fx7" ] ~output_dims:[ n; n ] () in
  let%op r7 = relu (x7 *. x7) ++ "ij => 0" in
  let rut = lower (Train.forward r7) in
  let head (pre : LL.optimized) =
    List.find (LL.flat_lines [ pre.LL.llc ]) ~f:(function
      | LL.Comment _ | LL.Noop -> false
      | _ -> true)
  in
  let zero_headed pre = match head pre with Some (LL.Zero_out _) -> true | _ -> false in
  let derived =
    List.map [ false; true ] ~f:(fun fold_zeros -> (fold_zeros, fission rut ~fold_zeros ()))
  in
  (* One kernel arises where the zero's segment schedules nothing and coalesces with the
     reduction's: on the C backends, whose [zero_sched] is empty. A GPU expands the zero into its
     own kernel, so the shape claims are the C backends'; the replay claims hold everywhere. *)
  let single_kernel = not is_gpu in
  gated_all ~when_:single_kernel ~on:backend_name
    "7: the scalar reduction derives one segment, with or without the zero fold" derived
    ~f:(fun (_, (segmentation, _)) -> List.length segmentation = 1);
  gated_all ~when_:single_kernel ~on:backend_name
    "7: that segment records [`Unfolded] exactly when its head is the target's whole-node zero"
    derived ~f:(fun (_, (segmentation, tuples)) ->
      match (segmentation, tuples) with
      | [ (kind, _) ], [ (_, pre, _, _) ] ->
          Bool.equal (Sched.equal_segment_kind kind `Unfolded) (zero_headed pre)
      | _ -> false);
  gated_exists ~when_:single_kernel ~on:backend_name "7: some derivation leaves the head zero whole"
    derived ~f:(fun (_, (segmentation, _)) ->
      match segmentation with [ (`Unfolded, _) ] -> true | _ -> false);
  p_all "7: replaying the recorded segmentation rebuilds the very segment it recorded" derived
    ~f:(fun (_, (segmentation, tuples)) ->
      let replayed, rtuples = replay_fission rut ~plan:segmentation () in
      Sched.equal_segmentation replayed segmentation
      && List.equal String.equal (pre_digests rtuples) (pre_digests tuples));
  (* Entries written before [`Unfolded] keep their meaning: a [`Normal] single segment opening with
     a foldable zero replays folded, as it always did. *)
  p_all "7: a [`Normal] record of that segment still replays with the zero expanded" derived
    ~f:(fun (_, (segmentation, _)) ->
      match segmentation with
      | [ (`Unfolded, units) ] -> (
          match replay_fission rut ~plan:[ (`Normal, units) ] () with
          | _, [ (_, pre, _, _) ] -> not (zero_headed pre)
          | _ -> false)
      | _ -> true)

(* --- 8. Replay contract: no re-coalescing of adjacent unscheduled segments, and a replay that
   raises leaves the placements it was given. --- *)
let () =
  let n = 4 in
  let mk = Ll_test.node_factory ~first_id:9000 ~dims:[| n |] () in
  let src = mk "rc_src"
  and mid = mk ~kind:(Minted { role = Minted_local; by = Site "99:test-setup" }) "rc_mid"
  and mid2 = mk "rc_mid2"
  and dst = mk "rc_dst" in
  let i1 = Ll_test.sym () and i2 = Ll_test.sym () and i3 = Ll_test.sym () in
  let s1 =
    Ll_test.loop_n i1 n
      (Ll_test.set mid
         [| Ll_test.iter i1 |]
         (Ll_test.add (Ll_test.get src [| Ll_test.iter i1 |]) (Ll_test.c 1.)))
  in
  let s2 =
    Ll_test.loop_n i2 n
      (Ll_test.set mid2
         [| Ll_test.iter i2 |]
         (Ll_test.add (Ll_test.get src [| Ll_test.iter i2 |]) (Ll_test.c 2.)))
  in
  let s3 =
    Ll_test.loop_n i3 n
      (Ll_test.set dst
         [| Ll_test.iter i3 |]
         (Ll_test.add
            (Ll_test.get mid [| Ll_test.iter i3 |])
            (Ll_test.get mid2 [| Ll_test.iter i3 |])))
  in
  let ctx = Ll_test.place_all (LL.empty_optimize_ctx ()) [ mid; mid2 ] Ir.Tnode.Local in
  (* Optimize with [~dump:false] so Section 8 adds no build_files/ artifact to the codegen corpus.
     Two crossing locals: a promotion written where the caller could see it would leave the first
     one behind when the second is interrupted. *)
  let base_opt =
    Ll_test.optimize_in ~materialized:[ src; dst ] ~dump:false ctx ~name:"replay_contract"
      (Ll_test.seq s1 (Ll_test.seq s2 s3))
  in
  let is_on_device opt tn =
    match Ll_test.placement_entry opt.LL.optimize_ctx.LL.placements tn with
    | Some (Ir.Tnode.On_device, _) -> true
    | _ -> false
  in
  let placements_text opt =
    Sexp.to_string (Ir.Tnode.Placements.sexp_of_open_ opt.LL.optimize_ctx.LL.placements)
  in
  let two_solo = [ (`Solo, 2); (`Solo, 1) ] in
  let before_replays = placements_text base_opt in
  (* Read after each replay, so that each answers for its own. *)
  let placements_kept () =
    Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
    && String.equal before_replays (placements_text base_opt)
  in
  p "8 (premise): the statement-crossing intermediate starts Local"
    (Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2);
  (* Adjacent unscheduled segments (both returning [Some []]) must not coalesce on replay, and both
     promotion routes (pre-promotion and crossing promotion) promote [mid] and [mid2] when replay
     succeeds. *)
  let on_device_in_segments tuples tn =
    (not (List.is_empty tuples))
    && List.for_all tuples ~f:(fun (_kind, pre, _sched, post) ->
        is_on_device pre tn && is_on_device post tn)
  in
  let replayed_pre, tuples_pre =
    Sched.or_raise_transform
      (Sched.fission_replay ~promote_locals:true ~plan:two_solo
         ~schedule:(fun _ _ -> Ok (Some []))
         ~preset:(fun _ -> Ok [])
         ~zero_sched:(fun _ -> [])
         ~static_indices:[] base_opt)
  in
  let kept_pre = placements_kept () in
  p "8: replay preserves adjacent unscheduled segments without re-coalescing"
    (Sched.equal_segmentation replayed_pre two_solo && List.length tuples_pre = 2);
  p "8 (control): succeeding replay with promote_locals promotes the crossing minted Local"
    (on_device_in_segments tuples_pre mid && on_device_in_segments tuples_pre mid2);
  let _, tuples_cross =
    Sched.or_raise_transform
      (Sched.fission_replay ~promote_locals:false ~plan:two_solo
         ~schedule:(fun _ _ -> Ok (Some []))
         ~preset:(fun _ -> Ok [])
         ~zero_sched:(fun _ -> [])
         ~static_indices:[] base_opt)
  in
  let kept_cross = placements_kept () in
  p "8 (control): succeeding replay without promote_locals promotes the crossing Local"
    (on_device_in_segments tuples_cross mid && on_device_in_segments tuples_cross mid2);
  p_all "8: a succeeding replay leaves the placements it was given as they were"
    [ kept_pre; kept_cross ] ~f:Fn.id;
  (* A refusal: misfit plan after the statement-crossing promotions. *)
  let before_misfit = placements_text base_opt in
  let misfit_refused =
    match
      Sched.fission_replay ~promote_locals:true ~plan:[]
        ~schedule:(fun _ _ -> Ok None)
        ~preset:(fun _ -> Ok [])
        ~zero_sched:(fun _ -> [])
        ~static_indices:[] base_opt
    with
    | Error (Ir.Schedule_outcome.Illegal_schedule { check = "Schedule.fission_segmented"; _ }) ->
        true
    | Ok _ | Error _ -> false
  in
  p "8: a misfit replay restores pre-promoted Local placements on raise"
    (misfit_refused && Ll_test.known_local base_opt mid
    && String.equal before_misfit (placements_text base_opt));
  (* A callback Error and an exception: failing segment schedule after the crossing promotions. *)
  let before_fail = placements_text base_opt in
  let saw_promoted_err = ref false in
  let schedule_err_failed =
    match
      Sched.fission_replay ~promote_locals:false ~plan:two_solo
        ~schedule:(fun i pre ->
          if i = 1 then (
            saw_promoted_err := is_on_device pre mid && is_on_device pre mid2;
            Error
              (Ir.Schedule_outcome.Illegal_schedule
                 { check = "test.replay_fail"; detail = "injected segment schedule failure" }))
          else Ok (Some []))
        ~preset:(fun _ -> Ok [])
        ~zero_sched:(fun _ -> [])
        ~static_indices:[] base_opt
    with
    | Error (Ir.Schedule_outcome.Illegal_schedule { check = "test.replay_fail"; _ }) -> true
    | Ok _ | Error _ -> false
  in
  let before_fail_exn = placements_text base_opt in
  let saw_promoted_exn = ref false in
  let schedule_exn_failed =
    match
      Sched.fission_replay ~promote_locals:false ~plan:two_solo
        ~schedule:(fun i pre ->
          if i = 1 then (
            saw_promoted_exn := is_on_device pre mid && is_on_device pre mid2;
            invalid_arg "injected segment schedule exception")
          else Ok (Some []))
        ~preset:(fun _ -> Ok [])
        ~zero_sched:(fun _ -> [])
        ~static_indices:[] base_opt
    with
    | _ -> false
    | exception Invalid_argument msg -> String.equal msg "injected segment schedule exception"
  in
  p "8: a failing segment schedule restores crossing-promoted Local placements on raise"
    (schedule_err_failed && !saw_promoted_err && Ll_test.known_local base_opt mid
    && String.equal before_fail (placements_text base_opt)
    && schedule_exn_failed && !saw_promoted_exn && Ll_test.known_local base_opt mid
    && String.equal before_fail_exn (placements_text base_opt));
  (* Interrupt sweep across both promotion windows: an asynchronous [Sys.Break] at any allocation
     while either list of promotions is collected or applied must escape and leave placements
     identical to before the call. *)
  let sweep_promotion ~label ~promote_locals ~functions =
    let cur = ref base_opt in
    let before = ref (placements_text !cur) in
    let result =
      Interrupt_sweep.run ~functions:(Exact functions)
        ~after:(fun ~fired_at:_ ->
          Ll_test.known_local !cur mid && String.equal !before (placements_text !cur))
        (fun () ->
          cur := base_opt;
          before := placements_text base_opt;
          ignore
            (Sched.or_raise_transform
               (Sched.fission_replay ~promote_locals ~plan:two_solo
                  ~schedule:(fun _ _ -> Ok (Some []))
                  ~preset:(fun _ -> Ok [])
                  ~zero_sched:(fun _ -> [])
                  ~static_indices:[] base_opt)
              : Sched.segmentation * _))
    in
    Interrupt_sweep.report label result;
    p label
      (Interrupt_sweep.escapes result
      && result.Interrupt_sweep.unclean = 0
      && Result.is_ok result.Interrupt_sweep.uninterrupted)
  in
  sweep_promotion
    ~label:"8: interrupt while collecting the statement-crossing promotions leaves placements"
    ~promote_locals:true
    ~functions:
      [
        "Ir__Schedule_fission.statement_crossing_promotions";
        "Ir__Schedule_fission.promoted_placements";
      ];
  sweep_promotion ~label:"8: interrupt during the crossing promotions leaves placements"
    ~promote_locals:false
    ~functions:
      [
        "Ir__Schedule_fission.crossing_promotions";
        "Ir__Schedule_fission.promote_and_schedule";
        "Ir__Schedule_fission.promoted_placements";
      ]

(* --- 9. Replay skips [analyze_parallel_chains] on every unit, including folded zero expansions,
   and reads nothing the skipped analysis produces. --- *)
let () =
  let n = 8 in
  let mk = Ll_test.node_factory ~first_id:9100 ~dims:[| n |] () in
  let mk2 = Ll_test.node_factory ~first_id:9110 ~dims:[| n; n |] () in
  let mk_small = Ll_test.node_factory ~first_id:9120 ~dims:[| 4 |] () in
  let src = mk "r9_src"
  and dst = mk "r9_dst"
  and bare = mk "r9_bare"
  and z_big = mk "r9_z_big"
  and z_small = mk_small "r9_z_small"
  and mat = mk2 "r9_mat"
  and acc = mk "r9_acc" in
  let i1 = Ll_test.sym () and i2 = Ll_test.sym () and k2 = Ll_test.sym () in
  let loop_stmt =
    Ll_test.loop_n i1 n
      (Ll_test.set dst
         [| Ll_test.iter i1 |]
         (Ll_test.add (Ll_test.get src [| Ll_test.iter i1 |]) (Ll_test.c 1.)))
  in
  (* Bare materialized write: [analyze_parallel_chains] raises [Bail] on it and derivation isolates
     it as [`Solo]. *)
  let bare_stmt = Ll_test.set bare [| Ir.Indexing.Fixed_idx 0 |] (Ll_test.c 2.) in
  let red_stmt =
    Ll_test.loop_n i2 n
      (Ll_test.loop_n k2 n
         (Ll_test.set acc
            [| Ll_test.iter i2 |]
            (Ll_test.add
               (Ll_test.get acc [| Ll_test.iter i2 |])
               (Ll_test.get mat [| Ll_test.iter i2; Ll_test.iter k2 |]))))
  in
  let make_opt ~name llc =
    let ctx = LL.empty_optimize_ctx () in
    let ctx =
      LL.decide_materialized ~provenance:(Ir.Tnode.Site "589:test-ll-materialize") ctx
        [ src; dst; bare; z_big; z_small; mat; acc ]
    in
    LL.optimize ctx ~unoptim_ll_source:None ~ll_source:None ~name [] llc
  in
  let single_opt = make_opt ~name:"replay_no_chains_single" loop_stmt in
  let multi_opt =
    make_opt ~name:"replay_no_chains_multi"
      (LL.unflat_lines [ LL.Zero_out z_big; LL.Zero_out z_small; loop_stmt; bare_stmt ])
  in
  let fold_opt =
    make_opt ~name:"replay_no_chains_fold" (LL.unflat_lines [ LL.Zero_out acc; red_stmt ])
  in
  let in_chain_analysis =
    Interrupt_sweep.in_function "Ir__Parallel_chains.analyze_parallel_chains"
  in
  (* Positive control: on a single statement no merge runs, so [analyze_parallel_chains] is only
     called inside [collect_units] when deriving. *)
  let derive_allocs, derive_outcome =
    Interrupt_sweep.count ~within:in_chain_analysis (fun () ->
        Sched.fission_segmented
          ~preset:(fun _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] single_opt)
  in
  Stdio.eprintf
    "9 (control): derive single-unit analyze_parallel_chains allocs=%d (not part of the golden)\n%!"
    derive_allocs;
  p "9 (control): deriving a single-unit routine runs analyze_parallel_chains in collect_units"
    ((match derive_outcome with Ok (Ok _) -> true | _ -> false) && derive_allocs > 0);
  (* Multi-segment routine: zero run (out of shape order) + parallelizable nest + bare Bail
     write. *)
  let limits = Ir.Backend_intf.no_hardware_limits in
  let derived_seg, derived_tuples =
    Sched.or_raise_transform
      (Sched.fission_segmented
         ~preset:(fun o -> Ok (Sched.default_gpu ~min_parallel:1 ~limits o))
         ~zero_sched:(Sched.zero_expansion ~min_parallel:1 ~limits)
         ~static_indices:[] multi_opt)
  in
  p "9 (premise): multi-segment derivation produces zeros, normal and solo segments"
    (List.length derived_seg >= 3
    && List.exists derived_seg ~f:(fun (k, _) -> Sched.equal_segment_kind k `Zeros)
    && List.exists derived_seg ~f:(fun (k, _) -> Sched.equal_segment_kind k `Normal)
    && List.exists derived_seg ~f:(fun (k, _) -> Sched.equal_segment_kind k `Solo));
  let replay_multi_allocs, replay_multi_outcome =
    Interrupt_sweep.count ~within:in_chain_analysis (fun () ->
        Sched.fission_replay ~plan:derived_seg
          ~schedule:(fun _ _ -> Ok (Some []))
          ~preset:(fun _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] multi_opt)
  in
  let replay_fallback_allocs, replay_fallback_outcome =
    Interrupt_sweep.count ~within:in_chain_analysis (fun () ->
        Sched.fission_replay ~plan:derived_seg
          ~schedule:(fun _ _ -> Ok None)
          ~preset:(fun _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] multi_opt)
  in
  Stdio.eprintf "9: multi replay allocs=%d, fallback replay allocs=%d (not part of the golden)\n%!"
    replay_multi_allocs replay_fallback_allocs;
  p "9: multi-segment replay never calls analyze_parallel_chains"
    (replay_multi_allocs = 0 && replay_fallback_allocs = 0);
  p "9: multi-segment replay reproduces derived segmentation and segment digests"
    (match (replay_multi_outcome, replay_fallback_outcome) with
    | Ok (Ok (s1, t1)), Ok (Ok (s2, t2)) ->
        Sched.equal_segmentation s1 derived_seg
        && Sched.equal_segmentation s2 derived_seg
        && List.equal String.equal (pre_digests t1) (pre_digests derived_tuples)
        && List.equal String.equal (pre_digests t2) (pre_digests derived_tuples)
    | _ -> false);
  (* Folded-zero routine: [segments_of_plan] invokes [f_fold]'s [expand ()] on the head zero. *)
  let folded_seg, folded_tuples =
    Sched.or_raise_transform
      (Sched.fission_segmented ~fold_zeros:true
         ~preset:(fun o -> Ok (Sched.default_gpu ~min_parallel:1 ~limits o))
         ~zero_sched:(Sched.zero_expansion ~min_parallel:1 ~limits)
         ~static_indices:[] fold_opt)
  in
  let zero_expanded (pre : LL.optimized) =
    List.exists (LL.flat_lines [ pre.LL.llc ]) ~f:(function
      | LL.Zero_out _ -> false
      | stmt -> Option.exists (LL.zero_initializer_target stmt) ~f:(Ir.Tnode.equal acc))
  in
  p "9 (premise): derivation folds the reduction's zero into a single [`Normal] segment"
    (match (folded_seg, folded_tuples) with
    | [ (`Normal, 2) ], [ (_, pre, _, _) ] -> zero_expanded pre
    | _ -> false);
  let replay_fold_allocs, replay_fold_outcome =
    Interrupt_sweep.count ~within:in_chain_analysis (fun () ->
        Sched.fission_replay ~plan:folded_seg
          ~schedule:(fun _ _ -> Ok (Some []))
          ~preset:(fun _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] fold_opt)
  in
  Stdio.eprintf "9: folded-zero replay allocs=%d (not part of the golden)\n%!" replay_fold_allocs;
  p "9: folded-zero replay never calls analyze_parallel_chains" (replay_fold_allocs = 0);
  p "9: folded-zero replay expands the head zero and matches the derived segment digest"
    (match replay_fold_outcome with
    | Ok (Ok (seg, ([ (_, pre, _, _) ] as tuples))) ->
        Sched.equal_segmentation seg folded_seg
        && zero_expanded pre
        && List.equal String.equal (pre_digests tuples) (pre_digests folded_tuples)
    | _ -> false)
