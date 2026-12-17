(* The executable smoke test of the OCANNL benchmark measurement path (gh-ocannl-702).

   benchmarks/fixtures/ holds only DIGESTS.txt in a fresh checkout — the .safetensors files come
   from gen_fixtures.py, which imports numpy and safetensors.numpy, and the runners are dispatched
   through benchmarks/.venv — so without a provisioned Python ML environment no benchmark cell can
   be run at all, including the OCANNL ones, which need nothing from torch but the bytes. That left
   Bench_harness.measure_and_emit, the emitter every OCANNL benchmark cell's result flows through,
   with nothing executable standing behind it: the argument mapping into Bench_json.result_line
   (which percentile reaches p10) was held up by the type checker agreeing that eleven labelled
   arguments have the right types, and a break in it would first surface as a wrong number in a
   report from a GPU box, days later.

   So this runs one cell. Not a comparable one: Bench_harness.run_self_test fabricates its model in
   memory, deliberately NOT the byte-identical fixture the cross-framework parity gate is built on,
   and the emitted record says so in its workload and variant fields. The measurement path it drives
   is the real one, end to end — compile, parity window, warmup, per-step-synced percentiles, queued
   mean, and the emit.

   The claims below are about the SHAPE of the emitted record, which is backend-uniform; the record
   itself, timings and all, goes to stderr, so the golden stays portable. The percentile ordering is
   the claim that pins the argument mapping: the harness sorts before it reads percentiles, so p10 >
   p50 or p50 > p90 in the emitted line can only come from the three arguments being crossed. *)

open Base
module H = Bench_harness
module U = Yojson.Safe.Util
open Ocannl.Operation.DSL_modules

let field j k = try Some (U.member k j) with _ -> None

let number j k =
  match field j k with
  | Some (`Float f) -> Some f
  | Some (`Int i) -> Some (Float.of_int i)
  | _ -> None

let string_field j k = match field j k with Some (`String s) -> Some s | _ -> None

let is_str j k expected =
  Option.value_map (string_field j k) ~default:false ~f:(String.equal expected)

(* gh-ocannl-1209: the checkpoints a cell leaves before its later stages, read back the way a driver
   reads a cell's log -- every line behind the prefix, in order. *)
let checkpoints_in text =
  String.split_lines text
  |> List.filter_map ~f:(fun line ->
      Option.bind (String.chop_prefix line ~prefix:Bench_json.checkpoint_prefix) ~f:(fun obj ->
          try Some (Yojson.Safe.from_string obj) with _ -> None))

let capture_file suffix = Stdlib.Filename.temp_file "bench_self_test" suffix

let read_and_remove path =
  let text = Stdio.In_channel.read_all path in
  (try Unix.unlink path with Unix.Unix_error _ -> ());
  text

(* The control the checkpoints exist for: a cell killed in its LAST stage, after all its losses were
   observed, the way a driver's cap killed the TUF s1024 cell inside the dominant-kernel instrument.
   The child runs the real protocol with the instrument replaced by a probe that ends its process
   with [Unix._exit]: like the cap's SIGKILL, nothing unwinds and no OCaml channel is flushed -- so
   a checkpoint the harness left in [stderr]'s buffer is lost here exactly as it would be there, and
   its status is one the parent can tell from every other exit on every platform. The marker is
   written straight to the descriptor for the same reason: printing it through [Stdio.eprintf] would
   flush the very buffer under test. An argv marker rather than an environment variable, so nothing
   ambient can put a run into this mode (as in atomic_file_race). The kill is deterministic: no
   deadline races the compile. *)
(* gh-ocannl-1694: the real instrument's timing calls per kernel here. Two -- the fewest the mirrored
   design takes -- state a median and no range, which is all these protocol claims read. *)
let dominant_kernel_calls = 2

(* A [no-kernel] dominant kernel that says none declined: every kernel compiled and ran alone, and
   the admission gate refused every reading -- a loaded host, which these claims are not about
   (gh-ocannl-1694). *)
let all_readings_refused dk =
  is_str dk "verdict" "no-kernel"
  && Option.value_map (string_field dk "note") ~default:false ~f:(fun note ->
      String.is_substring note ~substring:": 0 declined to compile alone")

let killed_in_diagnostics_arg = "--killed-in-diagnostics"
let late_probe_marker = "bench_self_test: late probe reached; ending this process unflushed"

(* 128 + SIGKILL, as a shell reports a killed process; any other status is some other exit. *)
let killed_status = 137

(* gh-ocannl-1337: what the killed child inherits and is told, so its checkpoints show where each
   inherited key resolved from -- the observation [orchestrate.py] checks its
   [ambient_ocannl_shadowed] stamp against. One variable the commandline-picked profile outranks,
   one an explicit argument outranks, and one that applies; keys an untuned cell never reads (or
   only prints with), so the child's protocol is the one the claims above describe. *)
let child_ambient =
  [
    ("OCANNL_TUNE_INLINE_FLIPS", "5");
    ("OCANNL_PRINT_DECIMALS_PRECISION", "4");
    ("OCANNL_AUTOTUNE_BEAM_WIDTH", "3");
  ]

let child_args = [ "--ocannl_profile=reproducible"; "--ocannl_print_decimals_precision=3" ]

(* Variable, value and source each of [child_ambient] resolves to in the child: the profile's
   payload value, the argument's, and the environment's own. *)
let child_resolutions =
  [
    ("OCANNL_TUNE_INLINE_FLIPS", "0", "profile 'reproducible' via the commandline");
    ("OCANNL_PRINT_DECIMALS_PRECISION", "3", "commandline");
    ("OCANNL_AUTOTUNE_BEAM_WIDTH", "3", "environment");
  ]

let () =
  if Array.exists Stdlib.Sys.argv ~f:(String.equal killed_in_diagnostics_arg) then (
    ignore
      (H.run_self_test
         ~late_probe:(fun () ->
           let marker = late_probe_marker ^ "\n" in
           ignore (Unix.write_substring Unix.stderr marker 0 (String.length marker) : int);
           Unix._exit killed_status)
         ()
        : string);
    (* Reaching here means the late probe returned: a result line went to stdout, which the parent
       counts against the control. *)
    Stdlib.exit 0)

let () =
  let exe = Stdlib.Sys.executable_name in
  let out_path = capture_file ".out" and err_path = capture_file ".err" in
  let open_capture path = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let out = open_capture out_path and err = open_capture err_path in
  let env =
    Array.append
      (Array.filter (Unix.environment ()) ~f:(fun binding ->
           not
             (List.exists child_ambient ~f:(fun (var, _) ->
                  String.is_prefix binding ~prefix:(var ^ "=")))))
      (Array.of_list (List.map child_ambient ~f:(fun (var, value) -> var ^ "=" ^ value)))
  in
  let pid =
    Unix.create_process_env exe
      (Array.of_list ((exe :: child_args) @ [ killed_in_diagnostics_arg ]))
      env Unix.stdin out err
  in
  let _, status = Unix.waitpid [] pid in
  Unix.close out;
  Unix.close err;
  let stdout_text = read_and_remove out_path and stderr_text = read_and_remove err_path in
  Stdio.eprintf "bench_self_test: the killed child's stderr follows\n%s\n%!" stderr_text;
  let protocol = H.self_test_protocol in
  Verdict.p "the child ended unflushed in its late probe, with the kill's status"
    ((match status with Unix.WEXITED n -> n = killed_status | _ -> false)
    && String.is_substring stderr_text ~substring:late_probe_marker);
  (* Over the child's combined output, as [orchestrate.py] reads a cell's: its stdout is expected to
     be empty, so a claim over that alone would rest on an empty population. *)
  let output_lines = String.split_lines stdout_text @ String.split_lines stderr_text in
  Verdict.p_empty "no line of the killed child's output is a result line" ~over:output_lines
    (List.filter output_lines ~f:(String.is_prefix ~prefix:"{"));
  let kept = checkpoints_in stderr_text in
  Verdict.p "the killed child checkpointed every parity step, then the timed stages"
    (List.length kept = protocol.H.parity_steps + 1);
  match List.last kept with
  | None -> Verdict.fail "the killed child left no checkpoint"
  | Some last ->
      Verdict.p "its last checkpoint says every measured stage completed and the probe was running"
        (Option.equal Yojson.Safe.equal (field last "stages")
           (Some
              (`Assoc
                 [
                   ("parity", `String "complete");
                   ("warmup", `String "complete");
                   ("timing", `String "complete");
                   ("dominant_kernel", `String "running");
                   ("result", `String "pending");
                 ])));
      Verdict.p "and it is marked unaccepted"
        (match field last "accepted" with Some (`Bool false) -> true | _ -> false);
      let losses = match field last "losses" with Some (`List l) -> l | _ -> [] in
      Verdict.p "the kill kept one loss per parity step"
        (List.length losses = protocol.H.parity_steps);
      Verdict.p_all "every loss the kill kept is finite" losses ~f:(function
        | `Float _ | `Int _ -> true
        | _ -> false);
      let resolved = Option.value (field last "ambient_ocannl_resolved") ~default:`Null in
      Verdict.p_all
        "its checkpoint records where each inherited key resolved: profile, argument, environment"
        child_resolutions ~f:(fun (var, value, source) ->
          let entry = Option.value (field resolved var) ~default:`Null in
          is_str entry "value" value && is_str entry "source" source)

let () =
  (* Emitted to stderr rather than stdout: the line carries wall-clock digits, and the golden is
     diffed. It is echoed rather than dropped so a failing run is diagnosable from the log. *)
  let expected_mma = ref None in
  let expected_kernels = ref [] in
  let inspect_step ctx bindings loss routines =
    let kernels = H.shipped_kernels routines in
    let step_ambiguous = H.ambiguous_tensor_names kernels in
    expected_kernels :=
      List.mapi kernels ~f:(fun i (_, seg) ->
          let names = H.written_tensor_names seg in
          let ids = H.written_tensor_ids seg in
          let scratch = H.scratch_tensor_names seg in
          let ambiguous =
            List.dedup_and_sort ~compare:String.compare
              (List.filter names ~f:(Hash_set.mem step_ambiguous))
          in
          (i, names, ids, scratch, ambiguous, Ir.Low_level.launch_dims seg.Ir.Low_level.llc));
    let writes = List.concat_map kernels ~f:(fun (_, seg) -> H.writes_of seg.Ir.Low_level.llc) in
    let writes_node tn = List.mem writes tn ~equal:Ir.Tnode.equal in
    Verdict.p "training segment census includes the forward loss"
      (writes_node loss.Ocannl.Tensor.value);
    let params = Ocannl.Train.trainable_params loss |> Set.to_list in
    Verdict.p_all "training segment census includes every parameter gradient and optimizer write"
      params ~f:(fun p ->
        writes_node p.Ocannl.Tensor.value
        && Option.value_map p.Ocannl.Tensor.diff ~default:false ~f:(fun d ->
            writes_node d.Ocannl.Tensor.grad));
    H.print_shipped_census ~out:Stdio.stderr routines;
    let outcomes = H.time_shipped_segments ~out:Stdio.stderr ~calls:2 ~ctx ~bindings routines in
    (* gh-ocannl-1694: a segment whose timing calls the admission gate refused (a loaded host) still
       executed alone; it has no time to be positive, and is counted on stderr. *)
    Stdio.eprintf "bench_self_test: %d of %d segments untimed (not part of the golden)\n%!"
      (List.count outcomes ~f:(function Error (H.Untimed _) -> true | _ -> false))
      (List.length outcomes);
    Verdict.p_all "every tiny training segment executes alone, with a positive time where admitted"
      outcomes ~f:(fun result ->
        match result with
        | Ok s -> Float.(s.Bench_retime.ms > 0.)
        | Error (H.Untimed _) -> true
        | Error (H.Declined _) -> false)
  in
  let checkpoint_path = capture_file ".checkpoints" in
  let line =
    Stdio.Out_channel.with_file checkpoint_path ~f:(fun checkpoint_out ->
        H.run_self_test ~out:Stdio.stderr ~checkpoint_out ~inspect_step ~dominant_kernel_calls
          ~inspect_compiled:(fun _ routines -> expected_mma := Some (H.step_census routines))
          ())
  in
  let kept = checkpoints_in (read_and_remove checkpoint_path) in
  (* Before any host-gated step runs, its conditional SGD is nevertheless compiled work. *)
  ignore
    (H.run_self_test ~out:Stdio.stderr
       ~leg:{ H.self_test_leg with base = "f16" }
       ~inspect_compiled:(fun loss routines ->
         let shipped = H.compiled_step_routines routines in
         let writes =
           List.concat_map (H.shipped_kernels shipped) ~f:(fun (_, seg) ->
               H.writes_of seg.Ir.Low_level.llc)
         in
         Verdict.p "a host-gated census before execution includes its separately compiled optimizer"
           (match routines with
           | H.Host_gate (_, _, grad, sgd) ->
               (not (String.equal grad.Context.name sgd.Context.name))
               && List.exists shipped ~f:(fun r -> String.equal r.Context.name sgd.Context.name)
           | _ -> false);
         let m = H.step_census routines in
         Verdict.p "MMA census includes both compiled host-gated routines before execution"
           (List.length shipped = 2
           && m.statements = List.sum (module Int) shipped ~f:(fun r -> r.Context.mma.statements)
           && m.scalar_fallbacks
              = List.sum (module Int) shipped ~f:(fun r -> r.Context.mma.scalar_fallbacks));
         Verdict.p_all "that pre-execution census includes every optimizer parameter write"
           (Ocannl.Train.trainable_params loss |> Set.to_list)
           ~f:(fun p -> List.mem writes p.Ocannl.Tensor.value ~equal:Ir.Tnode.equal))
       ()
      : string);
  let protocol = H.self_test_protocol in
  let parsed =
    match try Some (Yojson.Safe.from_string line) with _ -> None with
    | Some (`Assoc _ as j) -> Some j
    | Some _ | None -> None
  in
  (* Claimed before the match, so the claim is decided by the parse rather than by which branch we
     are standing in: inside the successful branch it could only ever have been [true]. *)
  Verdict.p "the emitted result line parses as one JSON object" (Option.is_some parsed);
  match parsed with
  | Some j ->
      Verdict.p "untuned result census matches every compiled step routine"
        (Option.value_map !expected_mma ~default:false ~f:(fun m ->
             Yojson.Safe.equal (U.member "shipped_mma" j)
               (Yojson.Safe.from_string (Bench_json.mma_object (Some (H.mma_wire m))))));
      Verdict.p "framework is ocannl" (is_str j "framework" "ocannl");
      Verdict.p "backend names the backend the cell ran on"
        (Option.value_map (string_field j "backend") ~default:false ~f:(Fn.non String.is_empty));
      Verdict.p "workload names the self-test model, not a benchmark cell"
        (is_str j "workload" protocol.H.workload);
      Verdict.p "variant names the self-test" (is_str j "variant" "self-test");
      Verdict.p "precision is f32" (is_str j "precision" "f32");
      (* gh-ocannl-1262: read back off the compiled model, not echoed from the leg. *)
      Verdict.p "storage_precision reads the compiled logits back as f32"
        (is_str j "storage_precision" "f32");
      (* Two-sided: the read-back follows the node's precision rather than naming f32 whatever ran.
         A wrapped ndarray converted at wrap takes the requested precision as its storage. *)
      let probe prec =
        H.storage_precision
          (TDSL.wrap ~l:"storage_probe" ~prec ~b:[] ~o:[ 2 ]
             (Ir.Ndarray.init_array ~debug:"storage_probe" Ir.Ops.single ~dims:[| 2 |] ~padding:None
                ~f:(fun _ -> 1.))
             ())
      in
      Verdict.p "storage_precision reads a half node back as f16, a bfloat16 one as bf16"
        (String.equal (probe Ir.Ops.half) "f16" && String.equal (probe Ir.Ops.bfloat16) "bf16");
      let recorded_licences = Option.value (field j "fp_licences") ~default:`Null in
      Verdict.p_all "float licence metadata records each resolved licence and its source"
        (H.fp_licence_record ()) ~f:(fun (key, value, source) ->
          let recorded = Option.value (field recorded_licences key) ~default:`Null in
          (match field recorded "value" with Some (`Bool b) -> Bool.equal b value | _ -> false)
          && is_str recorded "source" source);
      Verdict.p "compile_s is a non-negative number"
        (Option.value_map (number j "compile_s") ~default:false ~f:(fun s -> Float.(s >= 0.)));
      Verdict.p "searched is false in an untuned cell"
        (match field j "searched" with Some (`Bool b) -> not b | _ -> false);
      let step_ms = Option.value (field j "step_ms") ~default:`Null in
      let p10 = number step_ms "p10"
      and p50 = number step_ms "p50"
      and p90 = number step_ms "p90" in
      Verdict.p "step_ms carries all three percentiles"
        (Option.is_some p10 && Option.is_some p50 && Option.is_some p90);
      let percentiles = List.filter_map [ p10; p50; p90 ] ~f:Fn.id in
      Verdict.p "every reported percentile is a positive time"
        (List.length percentiles = 3 && List.for_all percentiles ~f:(fun t -> Float.(t > 0.)));
      Verdict.p "the percentiles are emitted in order p10 <= p50 <= p90"
        (match (p10, p50, p90) with
        | Some a, Some b, Some c -> Float.(a <= b) && Float.(b <= c)
        | _ -> false);
      Verdict.p "queued_step_ms is a positive time"
        (Option.value_map (number j "queued_step_ms") ~default:false ~f:(fun t -> Float.(t > 0.)));
      (* gh-ocannl-1006: the memory column's bracket, which lives in [measure_and_emit] beside the
         timing loops and is reachable from nowhere else. A bracket placed after the read, or a
         backend the shared allocator seam does not reach, emits a zero here -- which the report
         would print as a workload with no footprint rather than as a cell that measured none. The
         bound is the model's own bytes: the self-test trains a real MLP, so its parameters,
         activations and gradients are on the device whatever the backend. *)
      Verdict.p "peak_memory_bytes is a positive byte count on every backend"
        (match field j "peak_memory_bytes" with Some (`Int b) -> b > 0 | _ -> false);
      (* Both spellings: the short tag the report prints ON the row, so a row states its own
         counter, and the long description its legend expands that tag into (review round 1). *)
      Verdict.p_all "and it names the counter it was read from, in both spellings"
        [ "peak_memory_counter"; "peak_memory_source" ] ~f:(fun k ->
          Option.value_map (string_field j k) ~default:false ~f:(Fn.non String.is_empty));
      (* gh-ocannl-1006: the %-of-peak column's instrument, which lives in [measure_and_emit] after
         the timed steps and compiles every kernel the step SHIPPED ([Context.routine.segments]) on
         its own. What is backend-uniform is that it ran and found a kernel: a routine whose
         segments the census failed to record reaches here as [no-kernel], which is the break this
         guards. Whether the number prints depends on the backend's envelope (the C backends carry
         none), so the verdict itself goes to stderr, and the claim is only that the verdict and the
         number agree. *)
      let dk = Option.value (field j "dominant_kernel") ~default:`Null in
      Stdio.eprintf "bench_self_test: dominant kernel %s\n%!" (Yojson.Safe.to_string dk);
      let all_untimed = all_readings_refused dk in
      Verdict.p
        "dominant_kernel names a kernel timed on its own, with a positive time (or every reading \
         was refused)"
        ((match field dk "segment" with Some (`Int i) -> i >= 0 | _ -> false)
         && Option.value_map (number dk "seg_ms") ~default:false ~f:(fun t -> Float.(t > 0.))
        || all_untimed);
      (* gh-ocannl-1860: the time is the re-timing's, under the configured objective, so its mode is
         that one -- not the first screen stage's [isolated], which differs from it by default. *)
      Verdict.p
        "a timed dominant kernel names the configured objective its re-timing ran under (or every \
         reading was refused)"
        (match field dk "segment" with
        | Some (`Int _) ->
            Option.equal String.equal (string_field dk "timing")
              (Some (Autotune.timing_string (Bench_retime.configured_timing ())))
        | _ -> all_untimed);
      Verdict.p "its verdict is one the report renders, and a number is printed exactly when exact"
        (match (string_field dk "verdict", field dk "pct_of_peak") with
        | Some "exact", Some (`Float _ | `Int _) -> true
        | Some ("approximate" | "opaque" | "no-ceiling"), Some `Null -> true
        | Some "no-kernel", Some `Null -> all_untimed
        | _ -> false);
      (* gh-ocannl-2538: each isolated kernel row carries its shipped written_tensors and
         launch_geometry, matching the compiled step's segments in launch order. *)
      let expected_geo (d : Ir.Low_level.launch_dims) =
        let ints a = `List (Array.to_list (Array.map a ~f:(fun n -> `Int n))) in
        `Assoc [ ("grid", ints d.grid); ("block", ints d.block) ]
      in
      let expected_names names =
        `List (List.map names ~f:(fun s -> `String (Bench_json.string s)))
      in
      let expected_ids ids = `List (List.map ids ~f:(fun id -> `Int id)) in
      let emitted_kernels = match field dk "kernels" with Some (`List ks) -> ks | _ -> [] in
      Verdict.p "dominant_kernel.kernels lists every shipped kernel in launch order"
        (List.length emitted_kernels = List.length !expected_kernels
        && not (List.is_empty emitted_kernels));
      Verdict.p_all
        "every isolated kernel entry matches its shipped segment's written_tensors, \
         written_tensor_ids, scratch_tensors, ambiguous_tensors, launch_geometry and admission"
        (match List.zip emitted_kernels !expected_kernels with
        | List.Or_unequal_lengths.Ok pairs -> pairs
        | Unequal_lengths -> [])
        ~f:(fun (entry, (i, names, ids, scratch, ambiguous, dims)) ->
          let admitted_ok =
            match (string_field entry "stage", field entry "admitted") with
            | Some "retimed", Some (`Bool true) -> true
            | Some ("screened" | "rescreened"), Some (`Bool _) -> true
            | Some ("declined" | "untimed"), Some (`Bool false) -> true
            | _ -> false
          in
          Option.equal Yojson.Safe.equal (field entry "segment") (Some (`Int i))
          && Option.equal Yojson.Safe.equal (field entry "written_tensors")
               (Some (expected_names names))
          && Option.equal Yojson.Safe.equal
               (field entry "written_tensor_ids")
               (Some (expected_ids ids))
          && Option.equal Yojson.Safe.equal (field entry "scratch_tensors")
               (Some (expected_names scratch))
          && Option.equal Yojson.Safe.equal (field entry "ambiguous_tensors")
               (Some (expected_names ambiguous))
          && Option.equal Yojson.Safe.equal (field entry "launch_geometry")
               (Some (expected_geo dims))
          && admitted_ok);
      Verdict.p
        "dominant_kernel's own written_tensors, written_tensor_ids and launch_geometry match its \
         selected segment (or every reading was refused)"
        (match field dk "segment" with
        | Some (`Int seg_i) ->
            Option.value_map
              (List.find !expected_kernels ~f:(fun (i, _, _, _, _, _) -> i = seg_i))
              ~default:false
              ~f:(fun (_, names, ids, _, _, dims) ->
                Option.equal Yojson.Safe.equal (field dk "written_tensors")
                  (Some (expected_names names))
                && Option.equal Yojson.Safe.equal (field dk "written_tensor_ids")
                     (Some (expected_ids ids))
                && Option.equal Yojson.Safe.equal (field dk "launch_geometry")
                     (Some (expected_geo dims)))
        | _ -> all_untimed);
      Verdict.p "timed_steps is the count the protocol asked for"
        (match field j "timed_steps" with
        | Some (`Int n) -> n = protocol.H.timed_steps
        | _ -> false);
      let losses = match field j "losses" with Some (`List l) -> l | _ -> [] in
      Verdict.p "losses carries one parity checksum per parity step"
        (List.length losses = protocol.H.parity_steps);
      Verdict.p_all "every parity checksum is a finite number" losses ~f:(function
        | `Float _ | `Int _ -> true
        | _ -> false);
      (* gh-ocannl-1209: what a kill would have kept is what the result line reports. *)
      Verdict.p "the last checkpoint before the instrument holds the result line's own losses"
        (Option.value_map (List.last kept) ~default:false ~f:(fun last ->
             Option.equal Yojson.Safe.equal (field last "losses") (field j "losses")))
  | None ->
      (* The claim above has already failed the run; naming the line is what makes it
         diagnosable. *)
      Verdict.fail ("the emitted result line is not a JSON object: " ^ line)

(* gh-ocannl-1260: the dominant-kernel instrument's wall-clock budget. The kernel timing is stood in
   by a stall far longer than the budget -- a kernel that would eat the cell's cap -- and the
   instrument must come back within its budget, not the stall: ["no-kernel"] naming the budget, and
   the cell's measured columns intact, so the cell completes rather than losing its result line to a
   diagnostic. The bound claimed is loose (a quarter of the stall, against a half-second budget), so
   it is decided by whether the stall was cut short, not by how fast this host is. The control runs
   the same counting hook under a budget nothing reaches: every kernel is started and the column
   names one. Where the platform cannot interrupt a kernel in progress ([H.instrument_preemptible]:
   no interval timer on Windows) the stalled leg is skipped -- it would only wait out the stall. *)
let () =
  let run ?before_instrument ~budget_s ~stall_s () =
    let started = ref [] and kernels = ref 0 in
    let time_kernel ~i timing =
      started := i :: !started;
      if Float.(stall_s > 0.) then Unix.sleepf stall_s;
      timing ()
    in
    let t0 = Unix.gettimeofday () in
    let line =
      H.run_self_test ~out:Stdio.stderr ~dominant_kernel_budget_s:budget_s ~dominant_kernel_calls
        ~time_kernel ?before_instrument
        ~inspect_compiled:(fun _ routines ->
          kernels := List.length (H.shipped_kernels (H.compiled_step_routines routines)))
        ()
    in
    let wall_s = Unix.gettimeofday () -. t0 in
    let j = try Yojson.Safe.from_string line with _ -> `Null in
    (j, List.rev !started, !kernels, wall_s)
  in
  let leg =
    Verdict.leg ~when_:H.instrument_preemptible ~aggregation:`Environment
      ~on:"windows (no interval timer)" ()
  in
  let stall_s = 120. in
  let stalled =
    lazy
      ((* Timed from the instrument's own start, as the inherited-alarm leg below is: the cell's
          wall time also holds the compile and the measured steps, which a loaded box stretches by
          seconds (the race staging#1287 fixed for that leg). An instrument never reached leaves the
          start at 0., an instrument time of decades, so the claim fails rather than passing
          vacuously. *)
       let instrument_t0 = ref 0. in
       let j, _, _, wall_s =
         run
           ~before_instrument:(fun () -> instrument_t0 := Unix.gettimeofday ())
           ~budget_s:0.5 ~stall_s ()
       in
       let instrument_s = Unix.gettimeofday () -. !instrument_t0 in
       let dk = Option.value (field j "dominant_kernel") ~default:`Null in
       Stdio.eprintf
         "bench_self_test: over-budget dominant kernel %s; instrument %.1f s, cell %.1f s\n%!"
         (Yojson.Safe.to_string dk) instrument_s wall_s;
       (j, dk, instrument_s))
  in
  Verdict.in_leg ~leg
    "a stalled kernel timing is cut short: the instrument returns in a fraction of the stall"
    (fun label ->
      let _, _, instrument_s = Lazy.force stalled in
      Verdict.p label Float.(instrument_s < stall_s /. 4.));
  Verdict.in_leg ~leg "and the instrument reports no-kernel, naming the budget it ran past"
    (fun label ->
      let _, dk, _ = Lazy.force stalled in
      Verdict.p label
        (is_str dk "verdict" "no-kernel"
        && Option.value_map (string_field dk "note") ~default:false ~f:(fun note ->
            String.is_substring note ~substring:"instrument over budget"
            && String.is_substring note ~substring:"BENCH_DOMINANT_KERNEL_BUDGET_S")));
  Verdict.in_leg ~leg "an over-budget instrument emits null kernels rather than an empty list"
    (fun label ->
      let _, dk, _ = Lazy.force stalled in
      Verdict.p label (Option.equal Yojson.Safe.equal (field dk "kernels") (Some `Null)));
  Verdict.in_leg ~leg "the over-budget cell still emits its result line with its timings"
    (fun label ->
      let j, _, _ = Lazy.force stalled in
      let step_ms = Option.value (field j "step_ms") ~default:`Null in
      Verdict.p label
        (Option.value_map (number step_ms "p50") ~default:false ~f:(fun t -> Float.(t > 0.))
        && Option.value_map (number j "queued_step_ms") ~default:false ~f:(fun t -> Float.(t > 0.))
        ));
  Verdict.in_leg ~leg "and with one loss per parity step" (fun label ->
      let j, _, _ = Lazy.force stalled in
      Verdict.p label
        (match field j "losses" with
        | Some (`List l) -> List.length l = H.self_test_protocol.H.parity_steps
        | _ -> false));
  let alarms =
    lazy
      ((* Review round 2: a driver's cap set with [alarm] before [exec] is an interval timer the
          runner inherits. Stood in by one whose handler only records that it fired. *)
       let fired = ref false in
       let previous =
         Stdlib.Sys.signal Stdlib.Sys.sigalrm (Stdlib.Sys.Signal_handle (fun _ -> fired := true))
       in
       let set value =
         ignore
           (Unix.setitimer Unix.ITIMER_REAL { Unix.it_interval = 0.; it_value = value }
             : Unix.interval_timer_status)
       in
       set 1000.;
       ignore (run ~budget_s:0.5 ~stall_s ());
       let left = (Unix.getitimer Unix.ITIMER_REAL).Unix.it_value in
       (* Whose handler is installed is read by firing it. *)
       set 0.01;
       Unix.sleepf 0.2;
       let remaining_ok = Float.(left > 900. && left <= 1000.) in
       let handler_ok = !fired in
       (* The alarm due before the budget is armed as the instrument starts, not before the run:
          armed ahead of compiling and the timed steps, a loaded box spends its second before the
          instrument is reached (tuf-amd-linux's full-suite run compiled this step in 1.8 s), the
          alarm fires there, and the instrument meets no alarm at all. *)
       fired := false;
       let instrument_t0 = ref 0. in
       let fired_early = ref true in
       let before_instrument () =
         fired_early := !fired;
         instrument_t0 := Unix.gettimeofday ();
         set 1.
       in
       let j, _, _, _ = run ~before_instrument ~budget_s:60. ~stall_s () in
       let instrument_s = Unix.gettimeofday () -. !instrument_t0 in
       Unix.sleepf 0.2;
       let dk = Option.value (field j "dominant_kernel") ~default:`Null in
       let early_ok =
         (not !fired_early) && !fired
         && Float.(instrument_s < stall_s /. 4.)
         && is_str dk "verdict" "no-kernel"
       in
       set 0.;
       Stdlib.Sys.set_signal Stdlib.Sys.sigalrm previous;
       (remaining_ok, handler_ok, early_ok))
  in
  Verdict.in_leg ~leg "an inherited alarm due after the instrument keeps the time it had left"
    (fun label ->
      let a, _, _ = Lazy.force alarms in
      Verdict.p label a);
  Verdict.in_leg ~leg "and its disposition: the inherited handler is the one that fires"
    (fun label ->
      let _, b, _ = Lazy.force alarms in
      Verdict.p label b);
  Verdict.in_leg ~leg
    "an inherited alarm due before the budget still fires, cutting the instrument at it"
    (fun label ->
      let _, _, c = Lazy.force alarms in
      Verdict.p label c);
  let j, started, kernels, _ = run ~budget_s:3600. ~stall_s:0. () in
  Verdict.p "under a budget nothing reaches, the instrument starts every kernel"
    (kernels >= 1 && List.equal Int.equal started (List.init kernels ~f:Fn.id));
  let dk = Option.value (field j "dominant_kernel") ~default:`Null in
  Verdict.p "and names a dominant kernel (or says every reading was refused)"
    (Option.value_map (field dk "segment") ~default:false ~f:(function
       | `Int i -> i >= 0
       | _ -> false)
    || all_readings_refused dk)

let () =
  let cases =
    [
      ("metal", Autotune.Isolated, true);
      ("metal", Autotune.Queued, false);
      ("cc", Autotune.Isolated, false);
      ("cuda", Autotune.Isolated, false);
      ("hip", Autotune.Isolated, false);
    ]
  in
  Verdict.p_all "the per-kernel legend marks isolated Metal timings as screening-grade" cases
    ~f:(fun (backend, timing, screening_grade) ->
      Bool.equal screening_grade
        (String.is_substring
           (H.kernel_timing_legend ~backend ~calls:4 timing)
           ~substring:"screening-grade on Metal"))

(* gh-ocannl-2846: Bench_harness.segment_writer_key matches shared graph writers by UID (so distinct
   tensors sharing a stable label do not collide), preserves compiler-minted global writers such as
   split-reduction partials across compilations by structural identity plus downstream target UIDs,
   and excludes non-global local staging buffers. *)
let () =
  let module Tn = Ir.Tnode in
  let module LL = Ir.Low_level in
  let mk_node ?namespace ~id ~label dims =
    Tn.create ?namespace (Tn.Specified Ir.Ops.single) ~id ~label
      ~unpadded_dims:(lazy dims)
      ~padding:(lazy None)
      ()
  in
  let mk_seg ~on_device ~local llc =
    List.iter on_device ~f:Ll_test.materialize;
    List.iter local ~f:(fun tn -> Tn.update_memory_mode tn Tn.Local (Tn.Site "99:test-setup"));
    let base = Ll_test.optimize ~name:"seg_writer_key" LL.Noop in
    { base with llc }
  in
  let idx0 = [| Ll_test.fixed 0 |] in
  let write_const tn = Ll_test.set tn idx0 (Ll_test.c 1.) in
  let write_from ~dst ~src = Ll_test.set dst idx0 (Ll_test.get src idx0) in
  (* Repeated-label shared graph writers get distinct non-empty keys, unaffected by per-compile
     Local staging writes. *)
  let relu_a = mk_node ~id:9001 ~label:(Tn.Label.of_string "relu") [| 4 |] in
  let relu_b = mk_node ~id:9002 ~label:(Tn.Label.of_string "relu") [| 4 |] in
  let scratch =
    mk_node ~namespace:"tile" ~id:1 ~label:(Tn.Label.of_list [ "stage"; "relu" ]) [| 4 |]
  in
  let seg_a = mk_seg ~on_device:[ relu_a ] ~local:[] (write_const relu_a) in
  let seg_b = mk_seg ~on_device:[ relu_b ] ~local:[] (write_const relu_b) in
  let seg_a_staged =
    mk_seg ~on_device:[ relu_a ] ~local:[ scratch ]
      (Ll_test.seq (write_const scratch) (write_const relu_a))
  in
  let seg_local_only = mk_seg ~on_device:[] ~local:[ scratch ] (write_const scratch) in
  let ka = H.segment_writer_key seg_a in
  let kb = H.segment_writer_key seg_b in
  Verdict.p "segment_writer_key separates distinct shared graph writers with the same label"
    ((not (String.is_empty ka)) && (not (String.is_empty kb)) && not (String.equal ka kb));
  Verdict.p "segment_writer_key ignores non-global local staging buffers"
    (List.mem (H.writes_of seg_a_staged.llc) scratch ~equal:Tn.equal
    && (not (Ir.Cost_model.global_in seg_a_staged scratch))
    && String.equal (H.segment_writer_key seg_a_staged) ka
    && String.is_empty (H.segment_writer_key seg_local_only));
  (* Partials-only split-reduction pass: On_device tile partials get fresh UIDs/IDs across
     compilations, yet match structurally and disambiguate same-label combine targets by UID. *)
  let bias_grad =
    mk_node ~id:9003 ~label:(Tn.Label.of_list [ "bias_sel_conv1"; "grad" ]) [| 32 |]
  in
  let mk_split_pair ~partials_id target =
    let partials =
      mk_node ~namespace:"tile" ~id:partials_id
        ~label:(Tn.Label.cons "partials" target.Tn.label)
        [| 32; 4 |]
    in
    let pass1 = mk_seg ~on_device:[ partials ] ~local:[] (write_const partials) in
    let combine =
      mk_seg ~on_device:[ partials; target ] ~local:[] (write_from ~dst:target ~src:partials)
    in
    (pass1, combine)
  in
  let p_bias_1, c_bias_1 = mk_split_pair ~partials_id:10 bias_grad in
  let p_bias_2, c_bias_2 = mk_split_pair ~partials_id:11 bias_grad in
  let k_bias_1 = H.segment_writer_key ~routine_segments:[ p_bias_1; c_bias_1 ] p_bias_1 in
  let k_bias_2 = H.segment_writer_key ~routine_segments:[ p_bias_2; c_bias_2 ] p_bias_2 in
  Verdict.p "segment_writer_key preserves partials-only global writers across compilations"
    ((not (String.is_empty k_bias_1)) && String.equal k_bias_1 k_bias_2);
  let p_ra_1, c_ra_1 = mk_split_pair ~partials_id:20 relu_a in
  let p_rb_1, c_rb_1 = mk_split_pair ~partials_id:21 relu_b in
  let p_ra_2, c_ra_2 = mk_split_pair ~partials_id:22 relu_a in
  let p_rb_2, c_rb_2 = mk_split_pair ~partials_id:23 relu_b in
  let segs_1 = [ p_ra_1; c_ra_1; p_rb_1; c_rb_1 ] in
  let segs_2 = [ p_ra_2; c_ra_2; p_rb_2; c_rb_2 ] in
  let k_ra_1 = H.segment_writer_key ~routine_segments:segs_1 p_ra_1 in
  let k_rb_1 = H.segment_writer_key ~routine_segments:segs_1 p_rb_1 in
  let k_ra_2 = H.segment_writer_key ~routine_segments:segs_2 p_ra_2 in
  let k_rb_2 = H.segment_writer_key ~routine_segments:segs_2 p_rb_2 in
  Verdict.p
    "segment_writer_key separates repeated-label partials by combine target UID across compilations"
    ((not (String.equal k_ra_1 k_rb_1)) && String.equal k_ra_1 k_ra_2 && String.equal k_rb_1 k_rb_2)
