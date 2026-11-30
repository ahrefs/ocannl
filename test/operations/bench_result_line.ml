(* The benchmark runners' JSON result line, on fabricated values (gh-ocannl-676).

   [orchestrate.py] reads a cell's measurement by taking the last '{'-prefixed line of its output
   and [json.loads]ing it; a line that does not parse is reported as `!!! <label> failed` and the
   cell is dropped, after its whole measurement has been paid for. The line is one ~300-character
   format with two optional pre-formatted fragments and a nested object, and until this test nothing
   anywhere parsed it.

   The values here are the ones a happy-path run never produces and a report needs most: a diverged
   loss trajectory (OCaml's [%g] spells a non-finite float [nan] / [inf] / [-inf], none of which is
   JSON), a time that was never measured ([infinity]), and a backend diagnostic carrying quotes and
   control characters. The parse oracle is Yojson, which rejects exactly those OCaml spellings — the
   negative control at the end shows it does — while accepting [null]. *)

open Base
open Verdict.Claims

let parses s = match Yojson.Safe.from_string s with _ -> true | exception _ -> false
let member k j = Yojson.Safe.Util.member k j

let () =
  Stdio.printf "=== scalars ===\n";
  List.iter
    [ ("nan", Float.nan); ("inf", Float.infinity); ("-inf", Float.neg_infinity) ]
    ~f:(fun (name, v) ->
      p (Printf.sprintf "num %s is null" name) (String.equal (Bench_json.num v) "null");
      p (Printf.sprintf "fixed %s is null" name) (String.equal (Bench_json.fixed v) "null"));
  p "num of a finite value is the number"
    (String.equal (Bench_json.num 1.25) "1.25" && String.equal (Bench_json.fixed 1.25) "1.250");
  Stdio.printf "nums of a diverged trajectory: [%s]\n"
    (Bench_json.nums ~prec:9 [| 1.5; Float.nan; Float.infinity; Float.neg_infinity |])

(* A tuned cell whose arm A timed nothing at all and terminated on a failure whose message carries
   the characters that would invalidate the record: a quote, a backslash, a NUL and an ESC.

   Arms A, B and C are the three provenance buckets the [tune] object totals (gh-ocannl-677): a
   search that died mid-way, a replayed cache entry, and an arm that neither searched nor replayed
   because the search was off. That last one is why [no_searches] exists — before it, a reader had
   to infer the case from [searches] and [replays] both being zero, which is exactly the derivation
   the outcome type replaced.

   Arm D ran one beam round and the others none, so [rounds_run] beside [beam_width] reads as the
   search's own record of how far it went, apart from the configuration (gh-ocannl-1137).

   Arms B, D and E carry the three [tensorization] labels (gh-ocannl-626), and A and C carry the
   [null] that says no census was consulted. B is the case the field exists for: [tensorized: true]
   — the crowned schedule carries a [Tensorize] — with every one of its [Tile_mma] statements
   rendered as the lane-0 scalar fallback, so its 0.75 ms is a scalar timing under a tensorized
   label.

   The arms' [grid] objects carry the same pairing for a Grid placement (gh-ocannl-1702): B's crown
   asked for a Grid loop the CPU pool kept serial, with two ranked rivals like it; D asked on a GPU,
   whose census records no pool rendering; E's default-pipeline Grid loop rendered on the pool,
   which no label promised; A and C consulted no census. *)
let pool_serial =
  {
    Bench_json.pool = true;
    loops = 2;
    pool_rendered = 1;
    serial = 1;
    rendered_serially = true;
    (* The census line names a local, which can carry the characters the line must scrub. *)
    summary =
      "grid: 1 of 2 on the pool; i0 serial: local \"acc\" fails the shared rule, and its first \
       access per iteration is not a standalone covering write (fails the privatization rule)";
  }

let no_pool =
  {
    Bench_json.pool = false;
    loops = 0;
    pool_rendered = 0;
    serial = 0;
    rendered_serially = false;
    summary = "grid: no pool-parallel rendering";
  }

let pool_rendered =
  {
    Bench_json.pool = true;
    loops = 1;
    pool_rendered = 1;
    serial = 0;
    rendered_serially = false;
    summary = "grid: 1 of 1 on the pool";
  }

let tune =
  (* [shipped_mma] is the shipped ARTIFACT's census, and it disagrees with arm B's on purpose: this
     cell shipped a flip refinement or a replay fallback, so the arm describes a schedule that was
     discarded and only this field describes what ran (gh-ocannl-626). *)
  (* gh-ocannl-1438: the shipped placement was replayed from the placement store, under the digest
     of the search that compiled it. gh-ocannl-1559: and what shipped was that search's measured
     schedule, not the untuned default substituted for it -- a replayed placement whose compile
     substitutes is treated as stale and re-searched, so the pair cannot both hold. *)
  Bench_json.tune_object ~shipped:"B" ~placement_replay:true ~shipped_digest:"0123abcd"
    ~ship_substituted:false ~searches:3 ~replays:1 ~no_searches:1
    ~shipped_mma:(Some ("tensorized", 4, 0))
    ~grid:pool_rendered
    ~arms:
      [
        Bench_json.tune_arm ~name:"A" ~state:"search-died" ~searched:true
          ~cache_hit:false
            (* An arm that timed nothing still names an objective: [tune] resolves it before it can
               construct any report, so every arm on the line carries one. *)
          ~timing:"queued" ~rounds_run:0 ~beam_width:4 ~budget_cut:false ~budget_s:None
          ~call_budget_s:None ~call_share_s:None ~timings_contended:0 ~timings_unbatched:0
          ~timings_unreadable:0 ~timing_decisions:[] ~best_ms:Float.infinity
          ~best_label:"tile 32x32" ~tensorized:false ~tensorization:None ~mma_statements:0
          ~mma_scalar_fallbacks:0 ~mma_seeded:4 ~mma_timed:0 ~mma_best_ms:Float.infinity
          ~grid_asked:false ~grid_census:None ~grid_serial_timed:0
          ~terminal_failure:
            (Some
               (Printf.sprintf "compile failed: \"kernel\" \\ path%c%c ESC" (Char.of_int_exn 0)
                  (Char.of_int_exn 27)));
        (* gh-ocannl-1409: a replayed crown whose storing search its budget cut. *)
        Bench_json.tune_arm ~name:"B" ~state:"cache-replay" ~searched:false ~cache_hit:true
          ~timing:"queued" ~rounds_run:0 ~beam_width:4 ~budget_cut:true ~budget_s:(Some 900.)
          ~call_budget_s:(Some 3600.) ~call_share_s:(Some 1200.) ~timings_contended:0
          ~timings_unbatched:0 ~timings_unreadable:0 ~timing_decisions:[] ~best_ms:0.75
          ~best_label:"grid 128" ~tensorized:true ~tensorization:(Some "scalar-fallback")
          ~mma_statements:2 ~mma_scalar_fallbacks:2 ~mma_seeded:6 ~mma_timed:3 ~mma_best_ms:0.8
          ~grid_asked:true ~grid_census:(Some pool_serial) ~grid_serial_timed:2
          ~terminal_failure:None;
        (* Neither searched nor replayed: every counter zero, no winner to name. *)
        Bench_json.tune_arm ~name:"C" ~state:"search-disabled" ~searched:false ~cache_hit:false
          ~timing:"queued" ~rounds_run:0 ~beam_width:2 ~budget_cut:false ~budget_s:None
          ~call_budget_s:None ~call_share_s:None ~timings_contended:0 ~timings_unbatched:0
          ~timings_unreadable:0 ~timing_decisions:[] ~best_ms:Float.infinity ~best_label:""
          ~tensorized:false ~tensorization:None ~mma_statements:0 ~mma_scalar_fallbacks:0
          ~mma_seeded:0 ~mma_timed:0 ~mma_best_ms:Float.infinity ~grid_asked:false ~grid_census:None
          ~grid_serial_timed:0 ~terminal_failure:None;
        (* An honestly tensorized winner, and an ordinary one that never asked. *)
        Bench_json.tune_arm ~name:"D" ~state:"searched" ~searched:true ~cache_hit:false
          ~timing:"queued" ~rounds_run:1 ~beam_width:4 ~budget_cut:false ~budget_s:None
          ~call_budget_s:None ~call_share_s:None ~timings_contended:2 ~timings_unbatched:1
          ~timings_unreadable:0
            (* gh-ocannl-1263: the settle-by-admission matrix behind those two refusals, in the
               order a report lists it -- one settle carrying two admissions. *)
          ~timing_decisions:
            [
              ("singles_reach_target", "admitted", 3);
              ("measured_batch", "admitted", 4);
              ("measured_batch", "refused_contended", 1);
              ("wall_scaled", "refused_unbatched", 1);
            ]
          ~best_ms:0.5 ~best_label:"mma-gpu 16x16x16" ~tensorized:true
          ~tensorization:(Some "tensorized") ~mma_statements:4 ~mma_scalar_fallbacks:0 ~mma_seeded:6
          ~mma_timed:5 ~mma_best_ms:0.5 ~grid_asked:true ~grid_census:(Some no_pool)
          ~grid_serial_timed:0 ~terminal_failure:None;
        Bench_json.tune_arm ~name:"E" ~state:"searched" ~searched:true
          ~cache_hit:false
            (* The other objective, so the golden shows both spellings on one line. *)
          ~timing:"isolated" ~rounds_run:0 ~beam_width:2 ~budget_cut:false ~budget_s:None
          ~call_budget_s:None ~call_share_s:None ~timings_contended:1
          ~timings_unbatched:0
            (* gh-ocannl-1517: its one refusal a degenerate clock reading, not contention. *)
          ~timings_unreadable:1
          ~timing_decisions:[ ("isolated", "admitted", 3); ("isolated", "refused_unreadable", 1) ]
          ~best_ms:1.25 ~best_label:"grid 64" ~tensorized:false
          ~tensorization:(Some "not-requested") ~mma_statements:0 ~mma_scalar_fallbacks:0
          ~mma_seeded:0 ~mma_timed:0 ~mma_best_ms:Float.infinity ~grid_asked:false
          ~grid_census:(Some pool_rendered) ~grid_serial_timed:0 ~terminal_failure:None;
      ]
    ()

(* gh-ocannl-1006: the dominant kernel's %-of-peak, one fabricated kernel per verdict. The constants
   are round so the arithmetic can be checked by eye: 1e9 bytes at 1e12 B/s is 1 ms, 1e9 ops at 5e12
   FLOP/s is 0.2 ms, so the memory leg binds and a 4 ms kernel attains 25%. *)
let class_legs = (Some (5e12, "fab class constant"), Some (1e12, "fab class constant"))

let ceiling ?mma_ceiling ?(gpu = true) ?(tensorization = "not-requested") ?(narrow_native = false)
    ?(legs = class_legs) () =
  Bench_json.choose_ceiling ~mma_ceiling ~gpu ~tensorization ~narrow_native ~peak_flops:(fst legs)
    ~peak_memory_bandwidth:(snd legs)

let default_geometry = { Bench_json.grid = [| 16; 1; 1 |]; block = [| 32; 1; 1 |] }

let kernel ?(segment = 3) ?(segments = 12) ?(declined = 0) ?(writes = "w1.grad \"b1\"")
    ?(written_tensors = [ "w1.grad"; "\"b1\""; "pool1.grad"; "aux.grad" ])
    ?(written_tensor_ids = [ 10; 11; 12; 13 ]) ?(launch_geometry = default_geometry)
    ?(flops = 1_000_000_000) ?(bytes = 1_000_000_000) ?(flops_exact = true) ?(bytes_exact = true)
    ?(opaque = false) ?(tensorization = "not-requested") ?(seg_ms = 4.)
    ?(seg_ms_lo = 0.875 *. seg_ms) ?(seg_ms_hi = 1.25 *. seg_ms) ?(timing = "queued") () =
  {
    Bench_json.segment;
    segments;
    declined;
    (* A label with the characters that would invalidate the record, as a node name can carry. *)
    writes;
    written_tensors;
    written_tensor_ids;
    launch_geometry;
    seg_ms;
    seg_ms_lo;
    seg_ms_hi;
    timing;
    segments_ms = 20.;
    tensorization;
    flops;
    bytes;
    flops_exact;
    bytes_exact;
    opaque;
  }

(* gh-ocannl-2538: fabricated isolated kernel table rows covering retimed, refused screened and
   declined stages, with untruncated written tensor lists (including scrubbed quotes), per-run node
   ids, explicit scratch/ambiguous annotations, admission verdict and launch geometry. *)
let sample_isolated_kernels =
  [
    {
      Bench_json.segment = 0;
      written_tensors = [ "conv2_b.grad"; "pool1.grad"; "stage_buf" ];
      written_tensor_ids = [ 100; 101; 102 ];
      scratch_tensors = [ "stage_buf" ];
      ambiguous_tensors = [];
      launch_geometry = { Bench_json.grid = [| 16; 1; 1 |]; block = [| 1; 1; 1 |] };
      seg_ms = 4.;
      seg_ms_lo = 3.5;
      seg_ms_hi = 5.;
      timing = Some "queued";
      stage = "retimed";
      admitted = true;
    };
    {
      Bench_json.segment = 1;
      written_tensors = [ "conv2_w.grad"; "\"b1\"" ];
      written_tensor_ids = [ 103; 104 ];
      scratch_tensors = [];
      ambiguous_tensors = [ "\"b1\"" ];
      launch_geometry = { Bench_json.grid = [| 16; 6; 1 |]; block = [| 25; 1; 1 |] };
      seg_ms = 0.375;
      seg_ms_lo = Float.nan;
      seg_ms_hi = Float.nan;
      timing = Some "isolated";
      stage = "screened";
      admitted = false;
    };
    {
      Bench_json.segment = 2;
      written_tensors = [ "declined.grad" ];
      written_tensor_ids = [ 105 ];
      scratch_tensors = [];
      ambiguous_tensors = [];
      launch_geometry = { Bench_json.grid = [| 1; 1; 1 |]; block = [| 1; 1; 1 |] };
      seg_ms = Float.nan;
      seg_ms_lo = Float.nan;
      seg_ms_hi = Float.nan;
      timing = None;
      stage = "declined";
      admitted = false;
    };
  ]

let dominant_kernels =
  [
    ("exact", Bench_json.dominant_kernel_object ~ceiling:(ceiling ()) (Some (kernel ())));
    ( "exact, census",
      (* gh-ocannl-2538: a complete, internally consistent 3-kernel census matching [segment = 0]
         and [segments = 3] with [sample_isolated_kernels]. *)
      Bench_json.dominant_kernel_object ~kernels:sample_isolated_kernels ~ceiling:(ceiling ())
        (Some
           (kernel ~segment:0 ~segments:3 ~declined:1 ~writes:"conv2_b.grad pool1.grad stage_buf"
              ~written_tensors:[ "conv2_b.grad"; "pool1.grad"; "stage_buf" ]
              ~written_tensor_ids:[ 100; 101; 102 ]
              ~launch_geometry:{ Bench_json.grid = [| 16; 1; 1 |]; block = [| 1; 1; 1 |] }
              ())) );
    ( "exact f16-native",
      (* 4e10 ops at twice 5e12 is 4 ms against 1 ms of bytes: compute binds, 8 ms is 50%. *)
      Bench_json.dominant_kernel_object
        ~ceiling:(ceiling ~gpu:false ~narrow_native:true ())
        (Some (kernel ~flops:40_000_000_000 ~seg_ms:8. ())) );
    ( "exact mma-f16",
      (* gh-ocannl-1092: GPU tensor-core kernel scored against its format's datasheet peak: 6e10 ops
         at 3e13 is 2 ms against 1 ms of bytes, so compute binds and 4 ms attains 50%. *)
      Bench_json.dominant_kernel_object
        ~ceiling:
          (ceiling ~tensorization:"tensorized"
             ~mma_ceiling:
               (Bench_json.Mma_peak
                  { format = "f16"; flops = 3e13; source = "fab datasheet (dense FP16 f32-accum)" })
             ())
        (Some (kernel ~tensorization:"tensorized" ~flops:60_000_000_000 ~seg_ms:4. ())) );
    ( "exact mma-f32 (scalar ALU)",
      (* gh-ocannl-1092: Apple Silicon Metal rule — simdgroup_matrix shares the shader ALUs, so 2e10
         ops at 5e12 is 4 ms against 1 ms of bytes and 8 ms attains 50%. *)
      Bench_json.dominant_kernel_object
        ~ceiling:
          (ceiling ~tensorization:"tensorized"
             ~mma_ceiling:
               (Bench_json.Mma_peak
                  {
                    format = "f32";
                    flops = 5e12;
                    source = "fab class constant (mma shares shader ALU)";
                  })
             ())
        (Some (kernel ~tensorization:"tensorized" ~flops:20_000_000_000 ~seg_ms:8. ())) );
    ( "exact, isolated",
      (* gh-ocannl-1860: the same kernel re-timed under [isolated]; a report refuses to put it in
         one column beside the [queued] one (benchmarks/test_orchestrate.py reads both). *)
      Bench_json.dominant_kernel_object ~ceiling:(ceiling ()) (Some (kernel ~timing:"isolated" ()))
    );
    ( "exact, range unstated",
      (* gh-ocannl-1694: fewer admitted timing calls than [Bench_retime.min_readings] state a median
         and no range; the attainment reads the median either way. *)
      Bench_json.dominant_kernel_object ~ceiling:(ceiling ())
        (Some (kernel ~seg_ms_lo:Float.nan ~seg_ms_hi:Float.nan ())) );
    ( "approximate",
      (* The memory leg binds, and its byte count is only an upper bound. *)
      Bench_json.dominant_kernel_object ~ceiling:(ceiling ()) (Some (kernel ~bytes_exact:false ()))
    );
    ( "exact over an inexact leg",
      (* 4e10 ops at 5e12 is 8 ms against at most 1 ms of bytes: the exact leg binds, so the
         upper-bound byte count cannot matter and 16 ms is exactly 50%. *)
      Bench_json.dominant_kernel_object ~ceiling:(ceiling ())
        (Some (kernel ~flops:40_000_000_000 ~bytes_exact:false ~seg_ms:16. ())) );
    ( "opaque",
      Bench_json.dominant_kernel_object ~ceiling:(ceiling ()) (Some (kernel ~opaque:true ())) );
    ( "no-ceiling (no constants)",
      Bench_json.dominant_kernel_object
        ~ceiling:(ceiling ~gpu:false ~legs:(None, Some (1e12, "fab config")) ())
        (Some (kernel ())) );
    ( "no-ceiling (gpu tensor cores)",
      Bench_json.dominant_kernel_object
        ~ceiling:(ceiling ~tensorization:"tensorized" ())
        (Some (kernel ~tensorization:"tensorized" ())) );
    ( "no-kernel",
      Bench_json.dominant_kernel_object ~note:"all 12 kernels declined to compile on their own"
        ~ceiling:(Error "no kernel") None );
  ]

let ordinary =
  Bench_json.result_line ~shipped_mma:("scalar-fallback", 3, 3) ~backend:"cc" ~variant:"default"
    ~precision:"f32" ~profile:None
    ~regime_knobs:[ ("tf32_matmuls", None); ("cc_backend_fast_math", None) ]
    ~ambient_resolved:
      [ ("OCANNL_NARROW_COMPUTE_F32", "narrow_compute_f32", Some ("false", "environment")) ]
    ~workload:"mlp3" ~compile_s:2.5 ~searched:false ~p10:0.5 ~p50:0.75 ~p90:1.25 ~queued_ms:0.625
    ~timed_steps:20
      (* A fabricated counter name, deliberately not the harness's own spelling: what this test pins
         is that the wire format carries the pair, not what any one runner calls its counter. *)
    ~peak_memory:(Some (2097152, "fab-hw", "fabricated \"high-water\" counter (requested bytes)"))
    ~dominant_kernel:(List.Assoc.find_exn dominant_kernels "exact, census" ~equal:String.equal)
    ~losses:[| 2.5; 1.75; 1.25 |] ()

(* Everything a diverged, half-measured, tuned cell reports at once. *)
let diverged =
  Bench_json.result_line ~backend:"metal" ~variant:"tuned" ~precision:"f16" ~storage_precision:"f16"
    ~profile:(Some "approximate")
    ~regime_knobs:
      [
        ("tf32_matmuls", Some ("true", "profile 'approximate' via the commandline"));
        (* An override beside the profile, and a quote to escape. *)
        ("tune_inline_flips", Some ("5", "environment \"OCANNL_TUNE_INLINE_FLIPS\""));
      ]
    ~ambient_resolved:
      [
        (* A path with a quote and a backslash to escape, a key blank to every source, and a
           variable the profile outranked. *)
        ("OCANNL_AUTOTUNE_CACHE_DIR", "autotune_cache_dir", Some ("/tmp/a \"b\"\\c", "environment"));
        ("OCANNL_CC_VECTOR_BYTES", "cc_vector_bytes", None);
        ( "OCANNL_TF32_MATMULS",
          "tf32_matmuls",
          Some ("true", "profile 'approximate' via the commandline") );
      ]
    ~workload:"gpt2_mini" ~compile_s:Float.nan ~searched:true ~tokens_per_step:4096 ~tune
    ~p10:Float.infinity ~p50:Float.nan ~p90:Float.neg_infinity ~queued_ms:Float.nan
    ~timed_steps:0
      (* The cell that measured no footprint at all: the column has to say so as a dash, and a
         missing counter must never reach the report as a zero-byte workload. *)
    ~peak_memory:None
    ~losses:[| 1.5; Float.nan; Float.infinity; Float.neg_infinity |]
    ()

let () =
  (* Not '{'-prefixed: [orchestrate.py] takes a cell's result from the last line that is, and
     [benchmarks/test_orchestrate.py] reads these by their prefix to render every verdict. *)
  Stdio.printf "=== dominant kernel objects ===\n";
  List.iter dominant_kernels ~f:(fun (name, o) -> Stdio.printf "dominant_kernel %s: %s\n" name o);
  Stdio.printf "\n=== ordinary cell ===\n%s\n" ordinary;
  Stdio.printf "\n=== diverged cell ===\n%s\n" diverged;
  Stdio.printf "\n=== verdicts ===\n";
  List.iter
    [ ("ordinary", ordinary); ("diverged", diverged) ]
    ~f:(fun (name, line) ->
      p (Printf.sprintf "%s line parses as JSON" name) (parses line);
      p
        (Printf.sprintf "%s line is one line" name)
        (not (String.exists line ~f:(fun c -> Char.equal c '\n' || Char.equal c '\r')));
      p
        (Printf.sprintf "%s line has no byte below U+0020" name)
        (not (String.exists line ~f:(fun c -> Char.to_int c < 0x20))))

let () =
  let j = Yojson.Safe.from_string diverged in
  let losses = member "losses" j in
  p "a diverged loss trajectory keeps its finite steps and nulls the rest"
    (Yojson.Safe.equal losses (`List [ `Float 1.5; `Null; `Null; `Null ]));
  p_all "an unmeasured time is null, not a number"
    (List.map [ "p10"; "p50"; "p90" ] ~f:(fun p -> member p (member "step_ms" j))
    @ [ member "queued_step_ms" j; member "compile_s" j ])
    ~f:(fun time -> Yojson.Safe.equal time `Null);
  let arm_a = List.hd_exn (Yojson.Safe.Util.to_list (member "arms" (member "tune" j))) in
  p "an arm that timed nothing reports null times"
    (Yojson.Safe.equal (member "best_ms" arm_a) `Null
    && Yojson.Safe.equal (member "mma_best_ms" arm_a) `Null);
  p "a diagnostic survives as a scrubbed string"
    (match member "terminal_failure" arm_a with
    | `String s -> String.is_prefix s ~prefix:"compile failed: 'kernel' / path"
    | _ -> false);
  (* gh-ocannl-626: the wire format has to distinguish "asked and got scalar code" from "asked and
     got tensor cores" from "never asked" from "no census to consult", or a reader cannot tell a
     tensorized timing from a scalar one. *)
  let arms = Yojson.Safe.Util.to_list (member "arms" (member "tune" j)) in
  let arm name =
    List.find_exn arms ~f:(fun a -> Yojson.Safe.equal (member "arm" a) (`String name))
  in
  (* Every millisecond on an arm's line was measured under an objective, and since [tune] resolves
     it before it constructs any report, there is no arm that can omit it -- not even one that timed
     nothing (arm A). A reader comparing a [best_ms] with another artifact's needs this field to be
     there, since the two objectives differ by up to 2x and not by a constant (gh-ocannl-755). *)
  p_all "every arm names the objective its times were measured under" arms ~f:(fun a ->
      match member "timing" a with
      | `String spelling -> List.mem [ "queued"; "isolated" ] spelling ~equal:String.equal
      | _ -> false);
  p "a contention-affected arm preserves its refusal count"
    (Yojson.Safe.equal (member "timings_contended" (arm "D")) (`Int 2));
  (* gh-ocannl-1098: of those, the ones refused because calibration measured no batch within the
     target, which a queue threshold repeats on every rerun and a stall does not. *)
  p "an arm's no-batch refusals reach the wire apart from its contention count"
    (Yojson.Safe.equal (member "timings_unbatched" (arm "D")) (`Int 1));
  (* gh-ocannl-1517: and the ones refused for a degenerate clock reading, which is not host load. *)
  p "an arm's degenerate-clock refusals reach the wire apart from its contention count"
    (Yojson.Safe.equal (member "timings_unreadable" (arm "E")) (`Int 1)
    && Yojson.Safe.equal (member "timings_unreadable" (arm "D")) (`Int 0));
  (* gh-ocannl-1263: per arm, how its timing calls settled and were admitted, keyed by settle and
     then by admission, so a sweep reads one cell without scraping the trace. *)
  let decisions name = member "timing_decisions" (arm name) in
  let cell name ~settle ~admission = member admission (member settle (decisions name)) in
  p "an arm's settle-by-admission counts reach the wire, one settle carrying two admissions"
    (Yojson.Safe.equal (cell "D" ~settle:"measured_batch" ~admission:"admitted") (`Int 4)
    && Yojson.Safe.equal (cell "D" ~settle:"measured_batch" ~admission:"refused_contended") (`Int 1)
    && Yojson.Safe.equal (cell "D" ~settle:"singles_reach_target" ~admission:"admitted") (`Int 3)
    && Yojson.Safe.equal (cell "D" ~settle:"wall_scaled" ~admission:"refused_unbatched") (`Int 1)
    && Yojson.Safe.equal (cell "E" ~settle:"isolated" ~admission:"admitted") (`Int 3));
  p_all "an arm that timed nothing carries an empty matrix, not null" [ "A"; "B"; "C" ] ~f:(fun n ->
      Yojson.Safe.equal (decisions n) (`Assoc []));
  p_all "an arm with no crowned candidate reports a null tensorization, not a label" [ "A"; "C" ]
    ~f:(fun n -> Yojson.Safe.equal (member "tensorization" (arm n)) `Null);
  p_all "the three tensorization labels reach the wire"
    [ ("B", "scalar-fallback"); ("D", "tensorized"); ("E", "not-requested") ]
    ~f:(fun (n, label) -> Yojson.Safe.equal (member "tensorization" (arm n)) (`String label));
  p "a tensorized label over a scalar-fallback emission is visible as the pair"
    (Yojson.Safe.equal (member "tensorized" (arm "B")) (`Bool true)
    && Yojson.Safe.equal (member "tensorization" (arm "B")) (`String "scalar-fallback")
    && Yojson.Safe.equal (member "mma_statements" (arm "B")) (`Int 2)
    && Yojson.Safe.equal (member "mma_scalar_fallbacks" (arm "B")) (`Int 2));
  let untuned = Yojson.Safe.from_string ordinary in
  let census = member "shipped_mma" untuned in
  p "an untuned result carries the compiled MMA census without a tune object"
    (Yojson.Safe.equal (member "tune" untuned) `Null
    && Yojson.Safe.equal (member "tensorization" census) (`String "scalar-fallback")
    && Yojson.Safe.equal (member "statements" census) (`Int 3)
    && Yojson.Safe.equal (member "scalar_fallbacks" census) (`Int 3));
  (* The shipped artifact's own census, which the arms cannot always speak for. *)
  let shipped_mma = member "shipped_mma" (member "tune" j) in
  p "the shipped artifact's census is carried apart from the arms'"
    (Yojson.Safe.equal (member "tensorization" shipped_mma) (`String "tensorized")
    && Yojson.Safe.equal (member "statements" shipped_mma) (`Int 4)
    && Yojson.Safe.equal (member "scalar_fallbacks" shipped_mma) (`Int 0)
    (* And it is free to disagree with the arm named as shipped: that is the case it exists for. *)
    && Yojson.Safe.equal (member "tensorization" (arm "B")) (`String "scalar-fallback"));
  (* gh-ocannl-1702: the Grid pairing -- what the crowned schedule asked, what the renderer did with
     it, and how many ranked rivals were timed serial under a Grid ask. *)
  let grid name = member "grid" (arm name) in
  let census name = member "census" (grid name) in
  p "a Grid ask the pool kept serial is visible as the pair, with its ranked rivals"
    (Yojson.Safe.equal (member "asked" (grid "B")) (`Bool true)
    && Yojson.Safe.equal (member "rendered_serially" (census "B")) (`Bool true)
    && Yojson.Safe.equal (member "serial" (census "B")) (`Int 1)
    && Yojson.Safe.equal (member "loops" (census "B")) (`Int 2)
    && Yojson.Safe.equal (member "serial_timed" (grid "B")) (`Int 2));
  p "the census line survives as a scrubbed string"
    (match member "summary" (census "B") with
    | `String s -> String.is_substring s ~substring:"local 'acc' fails the shared rule"
    | _ -> false);
  p "a Grid ask off a CPU pool records no pool and nothing serial"
    (Yojson.Safe.equal (member "asked" (grid "D")) (`Bool true)
    && Yojson.Safe.equal (member "pool" (census "D")) (`Bool false)
    && Yojson.Safe.equal (member "rendered_serially" (census "D")) (`Bool false));
  p_all "an arm with no crowned candidate reports a null Grid census" [ "A"; "C" ] ~f:(fun n ->
      Yojson.Safe.equal (census n) `Null);
  p "the shipped artifact's Grid census is carried apart from the arms'"
    (let g = member "grid" (member "tune" j) in
     Yojson.Safe.equal (member "pool_rendered" g) (`Int 1)
     && Yojson.Safe.equal (member "rendered_serially" g) (`Bool false)
     && Yojson.Safe.equal (member "asked" g) `Null);
  (* gh-ocannl-1006: a cell with no counter reports [null] for both halves of the memory column --
     the bytes AND the counter's name -- so the report can print a dash. A zero here would read as a
     workload with no footprint, which is the one wrong answer this pair exists to exclude. *)
  p "a cell that measured no footprint reports null bytes and null counter, not zero"
    (Yojson.Safe.equal (member "peak_memory_bytes" j) `Null
    && Yojson.Safe.equal (member "peak_memory_counter" j) `Null
    && Yojson.Safe.equal (member "peak_memory_source" j) `Null);
  p "a measured footprint carries its byte count and names the counter it came from"
    (let o = Yojson.Safe.from_string ordinary in
     Yojson.Safe.equal (member "peak_memory_bytes" o) (`Int 2097152)
     (* Both spellings: the short tag the report prints ON the row, so a row states its own counter,
        and the long one its legend expands that tag into (review round 1). *)
     && Yojson.Safe.equal (member "peak_memory_counter" o) (`String "fab-hw")
     &&
     match member "peak_memory_source" o with
     | `String s -> String.equal s "fabricated 'high-water' counter (requested bytes)"
     | _ -> false);
  (* gh-ocannl-1337: where each inherited OCANNL_* key resolved from, keyed by the variable, which
     is what the driver checks its [ambient_ocannl_shadowed] prediction against. *)
  let resolved var = member var (member "ambient_ocannl_resolved" j) in
  p "an inherited variable's resolution names its key, its value and its source"
    (Yojson.Safe.equal (resolved "OCANNL_TF32_MATMULS")
       (`Assoc
          [
            ("key", `String "tf32_matmuls");
            ("value", `String "true");
            ("source", `String "profile 'approximate' via the commandline");
          ]));
  p "one blank to every source reads as the default, with no value"
    (Yojson.Safe.equal
       (resolved "OCANNL_CC_VECTOR_BYTES")
       (`Assoc [ ("key", `String "cc_vector_bytes"); ("source", `String "default") ]));
  p "a value is scrubbed like every string on the line"
    (Yojson.Safe.equal
       (member "value" (resolved "OCANNL_AUTOTUNE_CACHE_DIR"))
       (`String "/tmp/a 'b'/c"));
  (* gh-ocannl-1559: a ship that substituted the untuned default for the crown it was asked for is
     on the line, with the crown it discarded -- the arms and [shipped_digest] still name that
     crown's search, so nothing else on the line says the step times are the untuned default's. *)
  let substituted ?substituted_from () =
    Yojson.Safe.from_string
      (Bench_json.tune_object ~shipped:"A" ~shipped_digest:"0123abcd" ~ship_substituted:true
         ?substituted_from ~searches:1 ~replays:0 ~no_searches:0 ~shipped_mma:None ~arms:[] ())
  in
  p "a substituted ship says so, and names the discarded crown"
    (let t = substituted ~substituted_from:"grid \"128\"" () in
     Yojson.Safe.equal (member "ship_substituted" t) (`Bool true)
     && Yojson.Safe.equal (member "substituted_from" t) (`String "grid '128'"));
  p "a last-resort substitution, which discarded no search's crown, names none"
    (let t = substituted () in
     Yojson.Safe.equal (member "ship_substituted" t) (`Bool true)
     && Yojson.Safe.equal (member "substituted_from" t) `Null);
  p "a measured ship says it was not substituted, and names no discarded crown"
    (Yojson.Safe.equal (member "ship_substituted" (member "tune" j)) (`Bool false)
    && Yojson.Safe.equal (member "substituted_from" (member "tune" j)) `Null);
  p "a tune object that recorded no ship says null for the substitution, not false"
    (let t =
       Yojson.Safe.from_string
         (Bench_json.tune_object ~shipped:"A" ~searches:1 ~replays:0 ~no_searches:0
            ~shipped_mma:None ~arms:[] ())
     in
     Yojson.Safe.equal (member "ship_substituted" t) `Null
     && Yojson.Safe.equal (member "substituted_from" t) `Null);
  p "a tune object that recorded no shipped Grid census says null"
    (Yojson.Safe.equal
       (member "grid"
          (Yojson.Safe.from_string
             (Bench_json.tune_object ~shipped:"A" ~searches:1 ~replays:0 ~no_searches:0
                ~shipped_mma:None ~arms:[] ())))
       `Null);
  p "a tune object that recorded no shipped census says null, not a label"
    (Yojson.Safe.equal
       (member "shipped_mma"
          (Yojson.Safe.from_string
             (Bench_json.tune_object ~shipped:"A" ~searches:1 ~replays:0 ~no_searches:0
                ~shipped_mma:None ~arms:[] ())))
       `Null)

let () =
  let dk name =
    Yojson.Safe.from_string (List.Assoc.find_exn dominant_kernels name ~equal:String.equal)
  in
  let verdict name = member "verdict" (dk name) in
  p_all "every dominant-kernel object parses as JSON" dominant_kernels ~f:(fun (_, o) -> parses o);
  p "an exact memory-bound kernel attains its roofline over its time: 1 ms of bytes in 4 ms is 25%"
    (Yojson.Safe.equal (verdict "exact") (`String "exact")
    && Yojson.Safe.equal (member "pct_of_peak" (dk "exact")) (`Int 25)
    && Yojson.Safe.equal (member "bound" (dk "exact")) (`String "memory")
    && Yojson.Safe.equal (member "ceiling" (dk "exact")) (`String "f32"));
  p "the f16-native ceiling doubles the flops constant, and compute binds at 50%"
    (let o = dk "exact f16-native" in
     Yojson.Safe.equal (member "ceiling" o) (`String "f16-native")
     && Yojson.Safe.equal (member "ceiling_flops" o) (`Float 1e13)
     && Yojson.Safe.equal (member "bound" o) (`String "compute")
     && Yojson.Safe.equal (member "pct_of_peak" o) (`Int 50));
  p_all "an inexact or opaque count prints no number, but keeps its counts on the line"
    [ ("approximate", "approximate"); ("opaque", "opaque") ]
    ~f:(fun (name, v) ->
      Yojson.Safe.equal (verdict name) (`String v)
      && Yojson.Safe.equal (member "pct_of_peak" (dk name)) `Null
      && Yojson.Safe.equal (member "bytes" (dk name)) (`Int 1_000_000_000));
  p "an inexact count on the leg that does not bind leaves the attainment exact"
    (let o = dk "exact over an inexact leg" in
     Yojson.Safe.equal (member "verdict" o) (`String "exact")
     && Yojson.Safe.equal (member "bound" o) (`String "compute")
     && Yojson.Safe.equal (member "pct_of_peak" o) (`Int 50)
     && Yojson.Safe.equal (member "bytes_exact" o) (`Bool false));
  p "one missing envelope leg is no ceiling, naming the missing leg"
    (Yojson.Safe.equal (verdict "no-ceiling (no constants)") (`String "no-ceiling")
    && Yojson.Safe.equal (member "pct_of_peak" (dk "no-ceiling (no constants)")) `Null
    &&
    match member "note" (dk "no-ceiling (no constants)") with
    | `String n -> String.is_substring n ~substring:"no peak_flops"
    | _ -> false);
  p "a GPU tensor-core kernel with no format peak is not scored against the scalar f32 constant"
    (Yojson.Safe.equal (verdict "no-ceiling (gpu tensor cores)") (`String "no-ceiling")
    && Yojson.Safe.equal (member "ceiling" (dk "no-ceiling (gpu tensor cores)")) `Null);
  p
    "a GPU tensor-core kernel with an mma-f16 ceiling scores against its format peak with \
     provenance"
    (let o = dk "exact mma-f16" in
     Yojson.Safe.equal (member "verdict" o) (`String "exact")
     && Yojson.Safe.equal (member "ceiling" o) (`String "mma-f16")
     && Yojson.Safe.equal (member "ceiling_flops" o) (`Float 3e13)
     && Yojson.Safe.equal (member "bound" o) (`String "compute")
     && Yojson.Safe.equal (member "pct_of_peak" o) (`Int 50)
     &&
     match member "ceiling_source" o with
     | `String s -> String.is_substring s ~substring:"fab datasheet (dense FP16 f32-accum)"
     | _ -> false);
  p "a GPU tensor-core kernel under the scalar-ALU rule scores as mma-f32 at the scalar peak"
    (let o = dk "exact mma-f32 (scalar ALU)" in
     Yojson.Safe.equal (member "verdict" o) (`String "exact")
     && Yojson.Safe.equal (member "ceiling" o) (`String "mma-f32")
     && Yojson.Safe.equal (member "ceiling_flops" o) (`Float 5e12)
     && Yojson.Safe.equal (member "bound" o) (`String "compute")
     && Yojson.Safe.equal (member "pct_of_peak" o) (`Int 50)
     &&
     match member "ceiling_source" o with
     | `String s -> String.is_substring s ~substring:"mma shares shader ALU"
     | _ -> false);
  p "a C backend's register tile keeps the scalar ceiling, since it runs on the SIMD units"
    (match ceiling ~gpu:false ~tensorization:"tensorized" () with
    | Ok c -> String.equal c.Bench_json.tag "f32"
    | Error _ -> false);
  p "the dominant kernel's range rides beside its median (gh-ocannl-1694)"
    (Yojson.Safe.equal (member "seg_ms" (dk "exact")) (`Int 4)
    && Yojson.Safe.equal (member "seg_ms_lo" (dk "exact")) (`Float 3.5)
    && Yojson.Safe.equal (member "seg_ms_hi" (dk "exact")) (`Int 5));
  p "the dominant kernel's time names the timing mode it was measured under (gh-ocannl-1860)"
    (Yojson.Safe.equal (member "timing" (dk "exact")) (`String "queued")
    && Yojson.Safe.equal (member "timing" (dk "exact, isolated")) (`String "isolated"));
  p "the no-kernel object carries the timing field too, as null"
    (match dk "no-kernel" with
    | `Assoc fields ->
        Yojson.Safe.equal (List.Assoc.find_exn fields "timing" ~equal:String.equal) `Null
    | _ -> false);
  p "an unstated range is null, not a number, and the attainment still reads the median"
    (Yojson.Safe.equal (member "seg_ms_lo" (dk "exact, range unstated")) `Null
    && Yojson.Safe.equal (member "seg_ms_hi" (dk "exact, range unstated")) `Null
    && Yojson.Safe.equal
         (member "pct_of_peak" (dk "exact, range unstated"))
         (member "pct_of_peak" (dk "exact")));
  p "a kernel that was never timed carries no counts and says why"
    (Yojson.Safe.equal (verdict "no-kernel") (`String "no-kernel")
    && Yojson.Safe.equal (member "seg_ms" (dk "no-kernel")) `Null
    && Yojson.Safe.equal (member "seg_ms_lo" (dk "no-kernel")) `Null
    && Yojson.Safe.equal
         (member "note" (dk "no-kernel"))
         (`String "all 12 kernels declined to compile on their own"));
  p "a cell that did not run the instrument says null on the result line"
    (Yojson.Safe.equal (member "dominant_kernel" (Yojson.Safe.from_string diverged)) `Null);
  p "a cell that ran it carries the object"
    (Yojson.Safe.equal
       (member "verdict" (member "dominant_kernel" (Yojson.Safe.from_string ordinary)))
       (`String "exact"));
  (* gh-ocannl-2538: untruncated written tensors, node ids, launch geometry, and per-kernel isolated
     records. *)
  p
    "the dominant kernel records its untruncated scrubbed written_tensors, written_tensor_ids and \
     launch_geometry"
    (let o = dk "exact" in
     Yojson.Safe.equal (member "written_tensors" o)
       (`List [ `String "w1.grad"; `String "'b1'"; `String "pool1.grad"; `String "aux.grad" ])
     && Yojson.Safe.equal (member "written_tensor_ids" o)
          (`List [ `Int 10; `Int 11; `Int 12; `Int 13 ])
     && Yojson.Safe.equal (member "launch_geometry" o)
          (`Assoc
             [
               ("grid", `List [ `Int 16; `Int 1; `Int 1 ]);
               ("block", `List [ `Int 32; `Int 1; `Int 1 ]);
             ]));
  p
    "the no-kernel object carries null written_tensors, written_tensor_ids, launch_geometry and \
     kernels when no census is attached, distinct from an empty step's []"
    (let o = dk "no-kernel" in
     let empty_step =
       Yojson.Safe.from_string
         (Bench_json.dominant_kernel_object ~note:"the step shipped no kernel segments" ~kernels:[]
            ~ceiling:(Error "no kernel") None)
     in
     Yojson.Safe.equal (member "written_tensors" o) `Null
     && Yojson.Safe.equal (member "written_tensor_ids" o) `Null
     && Yojson.Safe.equal (member "launch_geometry" o) `Null
     && Yojson.Safe.equal (member "kernels" o) `Null
     && Yojson.Safe.equal (member "kernels" empty_step) (`List []));
  p
    "isolated kernel entries carry written_tensors, written_tensor_ids, scratch_tensors, \
     ambiguous_tensors, launch_geometry, timing, stage and admitted"
    (let ks = Yojson.Safe.Util.to_list (member "kernels" (dk "exact, census")) in
     match ks with
     | [ k0; k1; k2 ] ->
         Yojson.Safe.equal (member "segment" k0) (`Int 0)
         && Yojson.Safe.equal (member "written_tensors" k0)
              (`List [ `String "conv2_b.grad"; `String "pool1.grad"; `String "stage_buf" ])
         && Yojson.Safe.equal (member "written_tensor_ids" k0)
              (`List [ `Int 100; `Int 101; `Int 102 ])
         && Yojson.Safe.equal (member "scratch_tensors" k0) (`List [ `String "stage_buf" ])
         && Yojson.Safe.equal (member "ambiguous_tensors" k0) (`List [])
         && Yojson.Safe.equal (member "launch_geometry" k0)
              (`Assoc
                 [
                   ("grid", `List [ `Int 16; `Int 1; `Int 1 ]);
                   ("block", `List [ `Int 1; `Int 1; `Int 1 ]);
                 ])
         && Yojson.Safe.equal (member "timing" k0) (`String "queued")
         && Yojson.Safe.equal (member "stage" k0) (`String "retimed")
         && Yojson.Safe.equal (member "admitted" k0) (`Bool true)
         && Yojson.Safe.equal (member "written_tensors" k1)
              (`List [ `String "conv2_w.grad"; `String "'b1'" ])
         && Yojson.Safe.equal (member "written_tensor_ids" k1) (`List [ `Int 103; `Int 104 ])
         && Yojson.Safe.equal (member "ambiguous_tensors" k1) (`List [ `String "'b1'" ])
         && Yojson.Safe.equal (member "stage" k1) (`String "screened")
         && Yojson.Safe.equal (member "admitted" k1) (`Bool false)
         && Yojson.Safe.equal (member "written_tensor_ids" k2) (`List [ `Int 105 ])
         && Yojson.Safe.equal (member "seg_ms" k2) `Null
         && Yojson.Safe.equal (member "timing" k2) `Null
         && Yojson.Safe.equal (member "stage" k2) (`String "declined")
         && Yojson.Safe.equal (member "admitted" k2) (`Bool false)
     | _ -> false)

(* gh-ocannl-1209: the checkpoints a cell writes before its later stages, which is what a cell
   killed in one of those stages leaves behind. Printed with their prefix, as a runner writes them:
   [benchmarks/test_orchestrate.py] feeds these very lines to the driver's salvage path, so the
   prefix and the fields it reads are pinned from both sides. One is taken mid-parity on a diverged
   trajectory under the approximate profile, the other after the timed steps, as the dominant-kernel
   instrument starts, under no profile. The last is an exact cell an ambient knob reached with no
   profile behind it (gh-ocannl-1297): its profile reads null like an honest exact cell's, and only
   its [regime_knobs] says otherwise -- which is what the driver's saved-loss diagnostic reads back.
   The source labels are {!Utils.config_source_label}'s spellings. *)
let exact_knobs = [ ("tf32_matmuls", None); ("cc_backend_fast_math", None) ]

let approximate_knobs =
  List.map exact_knobs ~f:(fun (key, _) ->
      (key, Some ("true", "profile 'approximate' via the commandline")))

let checkpoints =
  [
    ( "mid-parity",
      Bench_json.checkpoint_line ~backend:"hip" ~variant:"default" ~precision:"f16"
        ~profile:(Some "approximate") ~regime_knobs:approximate_knobs
        ~ambient_resolved:
          [
            ("OCANNL_BACKEND", "backend", Some ("hip", "commandline"));
            ( "OCANNL_TUNE_INLINE_FLIPS",
              "tune_inline_flips",
              Some ("2", "profile 'approximate' via the commandline") );
          ]
        ~workload:"gpt2_mini_train_s1024"
        ~fixture:(Some ("fixtures/gpt2_mini_train_s1024.safetensors", 14756136))
        ~executable:"bench_gpt.exe" ~parity_steps:6 ~dominant_kernel:true ~completed_steps:2
        ~at:(Bench_json.In_parity 2) ~losses:[| 10.375; Float.nan |] );
    ( "before diagnostics",
      Bench_json.checkpoint_line ~backend:"hip" ~variant:"default" ~precision:"f16" ~profile:None
        ~regime_knobs:exact_knobs ~ambient_resolved:[] ~workload:"gpt2_mini_train_s1024"
        ~fixture:(Some ("fixtures/gpt2_mini_train_s1024.safetensors", 14756136))
        ~executable:"bench_gpt.exe" ~parity_steps:6 ~dominant_kernel:true ~completed_steps:46
        ~at:Bench_json.Before_diagnostics
        ~losses:[| 10.375; 10.25; 10.125; 10.0; 9.875; 9.75 |] );
    ( "in memory, instrument off",
      Bench_json.checkpoint_line ~backend:"cc" ~variant:"self-test" ~precision:"f32" ~profile:None
        ~regime_knobs:exact_knobs ~ambient_resolved:[] ~workload:"selftest-tiny" ~fixture:None
        ~executable:"bench_self_test.exe" ~parity_steps:2 ~dominant_kernel:false ~completed_steps:13
        ~at:Bench_json.Before_diagnostics ~losses:[| 1.25; 1.125 |] );
    ( "ambient knob leak",
      Bench_json.checkpoint_line ~backend:"cuda" ~variant:"default" ~precision:"f32" ~profile:None
        ~regime_knobs:
          [ ("tf32_matmuls", Some ("true", "environment")); ("cc_backend_fast_math", None) ]
        ~ambient_resolved:[ ("OCANNL_TF32_MATMULS", "tf32_matmuls", Some ("true", "environment")) ]
        ~workload:"mlp_wide"
        ~fixture:(Some ("fixtures/mlp_wide.safetensors", 9650952))
        ~executable:"bench_mlp.exe" ~parity_steps:4 ~dominant_kernel:true ~completed_steps:3
        ~at:(Bench_json.In_parity 3) ~losses:[| 2.5; 1.75; 1.25 |] );
  ]

let () =
  Stdio.printf "\n=== checkpoint lines ===\n";
  List.iter checkpoints ~f:(fun (_, line) ->
      Stdio.printf "%s%s\n" Bench_json.checkpoint_prefix line);
  let parsed = List.map checkpoints ~f:(fun (name, line) -> (name, Yojson.Safe.from_string line)) in
  let stage name j = member name (member "stages" j) in
  p "the checkpoint prefix cannot be mistaken for a result line"
    (not (String.is_prefix Bench_json.checkpoint_prefix ~prefix:"{"));
  p_all "every checkpoint names itself a checkpoint, unaccepted, with its result still pending"
    parsed ~f:(fun (_, j) ->
      Yojson.Safe.equal (member "record" j) (`String "checkpoint")
      && Yojson.Safe.equal (member "accepted" j) (`Bool false)
      && Yojson.Safe.equal (stage "result" j) (`String "pending"));
  p_none "no checkpoint carries a timing" parsed ~f:(fun (_, j) ->
      List.exists [ "step_ms"; "queued_step_ms"; "compile_s"; "dominant_kernel" ] ~f:(fun k ->
          not (Yojson.Safe.equal (member k j) `Null)));
  let mid = List.Assoc.find_exn parsed ~equal:String.equal "mid-parity" in
  let late = List.Assoc.find_exn parsed ~equal:String.equal "before diagnostics" in
  p "a checkpoint names the profile its process resolved, and null for none"
    (Yojson.Safe.equal (member "profile" mid) (`String "approximate")
    && Yojson.Safe.equal (member "profile" late) `Null
    && List.Assoc.mem (Yojson.Safe.Util.to_assoc late) ~equal:String.equal "profile");
  p "a mid-parity checkpoint keeps its completed losses, a diverged one as null"
    (Yojson.Safe.equal (member "losses" mid) (`List [ `Float 10.375; `Null ])
    && Yojson.Safe.equal (stage "parity" mid) (`String "running")
    && Yojson.Safe.equal (stage "timing" mid) (`String "pending")
    && Yojson.Safe.equal (stage "dominant_kernel" mid) (`String "pending"));
  p "the checkpoint before the instrument says every measured stage is complete and it is running"
    (Yojson.Safe.equal (member "stages" late)
       (`Assoc
          [
            ("parity", `String "complete");
            ("warmup", `String "complete");
            ("timing", `String "complete");
            ("dominant_kernel", `String "running");
            ("result", `String "pending");
          ]));
  let leaked = List.Assoc.find_exn parsed ~equal:String.equal "ambient knob leak" in
  let knob key j = member key (member "regime_knobs" j) in
  let knobs (_, j) = match member "regime_knobs" j with `Assoc knobs -> knobs | _ -> [] in
  p_none "no checkpoint lacks the result line's per-setting record of its regime" parsed
    ~f:(fun c -> List.is_empty (knobs c));
  p_all "every recorded knob names where it resolved from" (List.concat_map parsed ~f:knobs)
    ~f:(fun (_, k) -> match member "source" k with `String _ -> true | _ -> false);
  p "a knob nothing set reads as the default, a profile-borne one names its profile"
    (Yojson.Safe.equal (knob "tf32_matmuls" late) (`Assoc [ ("source", `String "default") ])
    && Yojson.Safe.equal (knob "tf32_matmuls" mid)
         (`Assoc
            [
              ("value", `String "true");
              ("source", `String "profile 'approximate' via the commandline");
            ]));
  p "an ambient knob with no profile behind it shows on the checkpoint, though its profile is null"
    (Yojson.Safe.equal (member "profile" leaked) `Null
    && Yojson.Safe.equal (knob "tf32_matmuls" leaked)
         (`Assoc [ ("value", `String "true"); ("source", `String "environment") ]));
  let resolutions (_, j) = member "ambient_ocannl_resolved" j in
  p_all "every checkpoint carries the inherited variables' resolutions, as an object" parsed
    ~f:(fun c -> match resolutions c with `Assoc _ -> true | _ -> false);
  p "a variable the profile outranked is recorded with the profile as its source"
    (Yojson.Safe.equal
       (member "OCANNL_TUNE_INLINE_FLIPS" (resolutions ("", mid)))
       (`Assoc
          [
            ("key", `String "tune_inline_flips");
            ("value", `String "2");
            ("source", `String "profile 'approximate' via the commandline");
          ]));
  let off = List.Assoc.find_exn parsed ~equal:String.equal "in memory, instrument off" in
  p "an instrument switched off is skipped, and an in-memory model names no fixture"
    (Yojson.Safe.equal (stage "dominant_kernel" off) (`String "skipped")
    && Yojson.Safe.equal (member "fixture" off) `Null)

(* The negative control: without the mapping the line carries OCaml's own spellings, and this oracle
   rejects each of them — which is what makes the verdicts above evidence rather than ceremony. (A
   JSON parser that admits `NaN` as an extension still rejects `nan`.) *)
let () =
  p_all "the pre-fix spellings do not parse" [ "nan"; "inf"; "-inf" ] ~f:(fun spelling ->
      not (parses (Printf.sprintf {|{"losses":[%s]}|} spelling)));
  p_all "OCaml's own float conversion spells them the way this oracle rejects"
    [ Float.nan; Float.infinity; Float.neg_infinity ] ~f:(fun v ->
      not (parses (Printf.sprintf {|{"losses":[%.9g]}|} v)))
