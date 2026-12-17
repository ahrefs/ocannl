(* JSON scalars and the result line of the OCANNL benchmark runners (gh-ocannl-676).

   Separate from [Bench_harness] — which is a module of the runner executables and drags in the
   whole library — so that a test can feed the line fabricated values: a diverged loss vector, a
   time that was never measured, a backend diagnostic full of control characters. The line is one
   ~300-character format with optional pre-formatted fragments and a nested object, and
   [orchestrate.py] reads a cell's result by [json.loads]ing it; before this module nothing anywhere
   parsed it, and a cell whose line does not parse is reported as a broken runner after the whole
   measurement has been paid for. *)

open Base

(** A JSON number, or [null] when the value is not finite.

    Every non-finite float in this file becomes [null] rather than OCaml's [nan] / [inf] / [-inf],
    none of which JSON has: a diverged training run is exactly the run whose evidence the result
    line exists to carry, so it must not be the run whose result line fails to parse. The consumer
    side of the same rule is [orchestrate.py]'s DIVERGED verdict — [null] in a loss vector means the
    cell ran and diverged, which is a parity failure naming its cause, not a missing cell.

    The exponent is spelled as glibc spells it ([5e+12]): the Windows C runtime pads it to three
    digits ([5e+012]), and the result line is the same line on every platform. *)
let num ?(prec = 6) v =
  if Float.is_finite v then Utils.normalize_exponent (Printf.sprintf "%.*g" prec v) else "null"

(** As {!num}, with a fixed number of decimals ([%f] rather than [%g]). *)
let fixed ?(prec = 3) v = if Float.is_finite v then Printf.sprintf "%.*f" prec v else "null"

(** A JSON array of numbers, each by {!num}. *)
let nums ?prec arr = String.concat ~sep:"," (Array.to_list (Array.map arr ~f:(num ?prec)))

(** Quote-and-control-character scrubbing rather than escaping: these strings are diagnostics
    (schedule labels, an exception's message) and the result line has to stay one parseable JSON
    line. JSON forbids every unescaped byte below U+0020, not just the whitespace ones, so the test
    is the code point — a NUL or an ESC from a backend diagnostic would otherwise invalidate the
    record and cost the whole measurement. *)
let string s =
  String.map s ~f:(function
    | '"' -> '\''
    | '\\' -> '/'
    | c when Char.to_int c < 0x20 || Char.to_int c = 0x7f -> ' '
    | c -> c)

(** One arm of the [tune] object: the crowned candidate of one placement arm, its search provenance,
    and how its best timed tensorized candidate compared (gh-ocannl-546). [best_ms] and
    [mma_best_ms] are [infinity] when the arm timed nothing at all, which {!num} renders [null].

    [timing] is the {!Autotune.timing_mode} every millisecond on this line was measured under
    (gh-ocannl-755) — ["queued"] or ["isolated"], always one of the two: every report carries a
    resolved objective. It is here because [best_ms], [baseline_ms] and [mma_best_ms] mean different
    quantities under the two, differing by tens of percent to 2x and not by a constant, so an
    artifact that omitted it could not be compared with another after the process exited. Taken from
    the arm's own report rather than read from configuration at emit time, which a caller's explicit
    [?timing] need not agree with.

    [state] names what the arm did about searching — the {!Autotune.outcome_name} of its outcome
    (gh-ocannl-677), one of ["searched"], ["searched-untimed"] (a search that timed nothing and
    shipped the untuned default, gh-ocannl-2310), ["searched-budget-fallback"] (a cut search
    returned the unmeasured untuned default, gh-ocannl-2365), ["searched-replay-fallback"] (a direct
    search whose crowned winner failed to replay returned the unmeasured untuned default,
    gh-ocannl-2416), ["search-died"], ["cache-replay"], ["search-disabled"], ["pre-search-failure"],
    ["abandoned"], ["abandonment-replay"], ["lineage-refused"]. [searched] and [cache_hit] are that
    same fact projected onto the two booleans the wire format carried before, kept for readers that
    predate the field; they are NOT complements, and deriving the state from them is the mistake the
    outcome type exists to stop.

    [rounds_run] and [beam_width] are the search's own record of how far it went (gh-ocannl-1137):
    the result line's [regime_knobs] carries what the configuration ASKED for, and a runner passing
    [~rounds:0] — every OCANNL benchmark runner does — runs no beam round whatever [autotune_rounds]
    says. A replayed or disabled arm ran none either way. [budget_cut] says the wall-clock budget
    cut a search ([autotune_budget_seconds], gh-ocannl-1409): this arm's own search, or for a replay
    the search that stored the entry ({!Autotune.report}'s [budget_cut]). [budget_s] is the budget
    the arm's call resolved, [null] for none ({!Autotune.report}'s [budget_s], gh-ocannl-1438): a
    fact about the call, not the crown, so a replay that a budget admitted says so. [call_budget_s]
    and [call_share_s] are its siblings one level up (gh-ocannl-1440): the [Train.tune_placements]
    call's budget ([tune_call_budget_seconds]) and this arm's share of it, [null] without one; the
    arm's search is cut at the tighter of [budget_s] and [call_share_s].

    [timings_contended] is the number of timing windows refused because host contention dominated
    their samples (gh-ocannl-855). A nonzero count means the finite winner, if any, came from an
    incomplete candidate set and was deliberately not written to the schedule cache.
    [timings_unbatched] is the part of that count refused for a different reason (gh-ocannl-1098):
    queued calibration measured no batch within its target, even at its rescue probe. That is what
    was measured, not a diagnosis: a queue threshold and host load stalling every batched probe read
    the same, and either leaves the measurement set incomplete. A count that persists across idle
    reruns is the threshold's signature. [timings_unreadable] is another part, disjoint from it
    (gh-ocannl-1517): windows refused for a degenerate clock reading, a minimum that is not finite
    and positive -- a clock that resolved nothing, not host load. What is left of
    [timings_contended] after both ({!Autotune.contention_refusals}) is the contention.

    [timing_decisions] is the arm's settle-by-admission matrix (gh-ocannl-1263): one
    [(settle, admission, calls)] per pair its baseline and candidate timing calls produced, from
    each call's own record ({!Autotune.report}'s [timing_decisions], spelled by
    [Autotune.batch_settle_name] and [Autotune.batch_admission_name]). It is rendered as an object
    keyed by settle, each an object keyed by admission, e.g.
    [{"measured_batch":{"admitted":12,"refused_contended":1},"singles_reach_target":{"admitted":40}}]
    — [{}] for an arm that timed nothing — so a sweep compares how calibration settled across boxes
    without scraping the stderr trace. Its calls sum to every timing call of the arm's search,
    whereas [timings_contended] counts the refused windows of the baseline and candidates alike. Its
    position among the arm's fields carries no contract: consumers parse the line as JSON
    ([benchmarks/gh834_cells.sh] reads its arms through [benchmarks/gh834_session.py], whose harness
    [benchmarks/test-gh834-cells.sh] renders this module's own templates).

    [tensorized] and [tensorization] are the two halves of the honesty of a tensorized timing
    (gh-ocannl-626). [tensorized] says the crowned SCHEDULE carries a [Tensorize]; [tensorization]
    says what the EMISSION did, as the {!Ir.C_syntax.tensorization_name} of the compiled routine's
    census — ["tensorized"], ["scalar-fallback"] (every emitted [Tile_mma] declined to the lane-0
    scalar path) or ["not-requested"] (codegen emitted no [Tile_mma] at all) — and [null] when there
    was no crowned candidate to consult, so an arm that consulted no census cannot read as
    tensorized. [mma_statements] is the denominator [mma_scalar_fallbacks] is a count out of. An arm
    with [tensorized: true] and a [tensorization] other than ["tensorized"] measured scalar code
    under a tensorized label; [orchestrate.py] marks that cell rather than letting the number stand.

    [grid] is the same pairing for a [Grid] placement (gh-ocannl-1702), as
    [{"asked": b, "census": <census>|null, "serial_timed": N}]: [asked] says the crowned SCHEDULE
    places a loop on the [Grid] axis ({!Autotune.schedule_asks_grid}), [census] is what the renderer
    did with the crowned candidate's outermost [Grid] loops ({!grid_census_object}, [null] when
    there was no crowned candidate to consult), and [serial_timed] counts the RANKED candidates that
    asked for a [Grid] loop and were timed with one rendered serially on the CPU pool
    ({!Autotune.report}'s [grid_serial_timed]; [0] on a replay, which timed nothing). An arm with
    [asked] and a census whose [rendered_serially] holds was timed, at least in part, as a serial
    loop under a parallel label; [orchestrate.py] announces it (not a gate: the serial loop computes
    the same values). *)
let decision_counts_object counts =
  (* Grouped by settle in first-appearance order, so the caller's order is the rendering's. *)
  let settles =
    List.fold counts ~init:[] ~f:(fun acc (settle, _, _) ->
        if List.mem acc settle ~equal:String.equal then acc else settle :: acc)
    |> List.rev
  in
  let cells settle =
    List.filter_map counts ~f:(fun (s, admission, calls) ->
        if String.equal s settle then Some (Printf.sprintf {|"%s":%d|} (string admission) calls)
        else None)
  in
  "{"
  ^ String.concat ~sep:","
      (List.map settles ~f:(fun settle ->
           Printf.sprintf {|"%s":{%s}|} (string settle) (String.concat ~sep:"," (cells settle))))
  ^ "}"

type grid_census = {
  pool : bool;  (** Pool-parallel [Grid] rendering was available at all; [false] on a GPU. *)
  loops : int;  (** Outermost [Grid] loops the census recorded. *)
  pool_rendered : int;  (** Of those, rendered on the CPU pool. *)
  serial : int;  (** Of those, rendered serially. *)
  rendered_serially : bool;
      (** {!Autotune.grid_rendered_serially}'s verdict, carried rather than re-derived downstream.
      *)
  summary : string;  (** The one-line census, naming the rule that kept each serial loop serial. *)
}
(** A compiled routine's Grid census as the result line carries it (gh-ocannl-1702): the fields of
    {!Ir.C_syntax.grid_summary} this module can take without linking the compiler, the verdict
    {!Autotune.grid_rendered_serially} reached on it, and its {!Ir.C_syntax.grid_summary_string}. *)

let grid_census_object = function
  | None -> "null"
  | Some c ->
      Printf.sprintf
        {|{"pool":%b,"loops":%d,"pool_rendered":%d,"serial":%d,"rendered_serially":%b,"summary":"%s"}|}
        c.pool c.loops c.pool_rendered c.serial c.rendered_serially (string c.summary)

let tune_arm ~name ~state ~searched ~cache_hit ~timing ~rounds_run ~beam_width ~budget_cut ~budget_s
    ~call_budget_s ~call_share_s ~timings_contended ~timings_unbatched ~timings_unreadable
    ~timing_decisions ~best_ms ~best_label ~tensorized ~tensorization ~mma_statements
    ~mma_scalar_fallbacks ~mma_seeded ~mma_timed ~mma_best_ms ~grid_asked ~grid_census
    ~grid_serial_timed ~terminal_failure =
  Printf.sprintf
    {|{"arm":"%s","state":"%s","searched":%b,"cache_hit":%b,"timing":"%s","rounds_run":%d,"beam_width":%d,"budget_cut":%b,"budget_s":%s,"call_budget_s":%s,"call_share_s":%s,"timings_contended":%d,"timings_unbatched":%d,"timings_unreadable":%d,"best_ms":%s,"best_label":"%s","tensorized":%b,"tensorization":%s,"mma_statements":%d,"mma_scalar_fallbacks":%d,"mma_seeded":%d,"mma_timed":%d,"mma_best_ms":%s,"grid":{"asked":%b,"census":%s,"serial_timed":%d},"terminal_failure":%s,"timing_decisions":%s}|}
    (string name) (string state) searched cache_hit (string timing) rounds_run beam_width budget_cut
    (Option.value_map budget_s ~default:"null" ~f:(fun b -> num b))
    (Option.value_map call_budget_s ~default:"null" ~f:(fun b -> num b))
    (Option.value_map call_share_s ~default:"null" ~f:(fun b -> num b))
    timings_contended timings_unbatched timings_unreadable (num best_ms) (string best_label)
    tensorized
    (Option.value_map tensorization ~default:"null" ~f:(fun t -> Printf.sprintf {|"%s"|} (string t)))
    mma_statements mma_scalar_fallbacks mma_seeded mma_timed (num mma_best_ms) grid_asked
    (grid_census_object grid_census) grid_serial_timed
    (Option.value_map terminal_failure ~default:"null" ~f:(fun detail ->
         Printf.sprintf {|"%s"|} (string detail)))
    (decision_counts_object timing_decisions)

(** The [tune] object of the result line, over arms already rendered by {!tune_arm}.

    Three provenance totals, not two (gh-ocannl-677): [no_searches] counts the arms that neither
    searched nor replayed — [autotune_search=false] and every pre-search failure — so
    [orchestrate.py] reads that case instead of inferring it from [searches] and [replays] both
    being zero.

    [shipped_mma] is the census of the routine this cell's step times actually ran, as
    [{"tensorization": …, "statements": N, "scalar_fallbacks": N}] (gh-ocannl-626). It is a separate
    field from the arms', and authoritative over them, because a crowned ARM CANDIDATE is not always
    the shipped ARTIFACT: a gh-555 flip refinement that beats the A/B winner ships under
    [shipped: "flip"] and is deliberately not an arm at all, and on the [timing_ctx] path
    {!Autotune.tune} recompiles the winner in the production context and falls back to the untuned
    default when that replay is rejected or lands unparallelized. In both cases the arm describes a
    schedule that was discarded. [null] when the harness reported arms without recording it — which
    reads as UNKNOWN downstream, never as a tensorized cell.

    [placement_replay] and [shipped_digest] are the rest of the shipped artifact's identity
    ({!Train.shipped}, gh-ocannl-1438): whether the placement was the placement-decision store's
    recorded decision, replayed, and the [source_digest] of the search whose compile shipped -- the
    digest its schedule-cache entry is stored under, which a splice A/B (gh-ocannl-1277) matches
    entries against. [null] when the harness recorded no ship, and the digest also when the shipped
    search reported none.

    [ship_substituted] says no measured schedule shipped ({!Train.shipped}'s [ship_substituted],
    gh-ocannl-1559): the shipping compile substituted the untuned default for the crown it was asked
    for, with nothing left to fall back to, or the last resort shipped the caller's own untuned
    compile. The cell's step times are then the untuned default's under a tuned variant, and nothing
    else on the line says so -- the arms, [shipped] and [shipped_digest] all still name the search
    whose crown was discarded. [substituted_from] is that discarded crown's [best_label], [null]
    when nothing was substituted or on the last resort (which ships no search's crown). The
    substitute is always the untuned default, so it needs no field. Both [null] when the harness
    recorded no ship.

    [grid] is the shipped artifact's Grid census ({!grid_census_object}, gh-ocannl-1702), merged
    over the routine(s) this cell's step times ran, and authoritative over the arms' for the reason
    [shipped_mma] is. [null] when the harness recorded none. Unlike an arm's it carries no [asked]:
    a Grid loop the default pipeline placed is in it too, so a serial one here is a fact about the
    timed code, not a label it contradicts. *)
let mma_object = function
  | None -> "null"
  | Some (tensorization, statements, scalar_fallbacks) ->
      Printf.sprintf {|{"tensorization":"%s","statements":%d,"scalar_fallbacks":%d}|}
        (string tensorization) statements scalar_fallbacks

let tune_object ~shipped ?placement_replay ?shipped_digest ?ship_substituted ?substituted_from
    ~searches ~replays ~no_searches ~shipped_mma ?grid ~arms () =
  let quoted = Option.value_map ~default:"null" ~f:(fun d -> Printf.sprintf {|"%s"|} (string d)) in
  Printf.sprintf
    {|{"shipped":"%s","placement_replay":%s,"shipped_digest":%s,"ship_substituted":%s,"substituted_from":%s,"searches":%d,"replays":%d,"no_searches":%d,"shipped_mma":%s,"grid":%s,"arms":[%s]}|}
    (string shipped)
    (Option.value_map placement_replay ~default:"null" ~f:Bool.to_string)
    (quoted shipped_digest)
    (Option.value_map ship_substituted ~default:"null" ~f:Bool.to_string)
    (quoted substituted_from) searches replays no_searches (mma_object shipped_mma)
    (grid_census_object grid) (String.concat ~sep:"," arms)

(** The [regime_knobs] object: where each key of the approximate profile's payload resolved from in
    this process, keyed by the setting's name -- [{"source":"default"}] for a key nothing set,
    [{"value":…,"source":…}] otherwise, the source being {!Utils.config_source_label}'s spelling.
    The orchestrator's regime gate reads it (gh-ocannl-719): an exact cell owns only defaults, an
    approximate cell only the approximate profile. *)
let regime_knobs_object knobs =
  "{"
  ^ String.concat ~sep:","
      (List.map knobs ~f:(fun (key, resolution) ->
           match resolution with
           | None -> Printf.sprintf {|"%s":{"source":"default"}|} (string key)
           | Some (value, source) ->
               Printf.sprintf {|"%s":{"value":"%s","source":"%s"}|} (string key) (string value)
                 (string source)))
  ^ "}"

(** The [ambient_ocannl_resolved] object (gh-ocannl-1337): every configuration key this process
    inherited from its environment ({!Utils.inherited_env_key_sources}), keyed by the variable, with
    the key it spells and where that key resolved from -- [{"key":…,"source":"default"}] for one
    nothing set after all (a value that is blank to every source), [{"key":…,"value":…,"source":…}]
    otherwise, the source in {!Utils.config_source_label}'s spelling. A source other than
    ["environment"] is a variable the process inherited and did not apply. The orchestrator stamps
    each cell with the inherited variables it PREDICTS the cell's command line outranks
    ([ambient_ocannl_shadowed], from the argv and the profile payload's quoted key list); this is
    the observation it checks that prediction against. *)
let ambient_resolved_object entries =
  "{"
  ^ String.concat ~sep:","
      (List.map entries ~f:(fun (var, key, resolution) ->
           match resolution with
           | None ->
               Printf.sprintf {|"%s":{"key":"%s","source":"default"}|} (string var) (string key)
           | Some (value, source) ->
               Printf.sprintf {|"%s":{"key":"%s","value":"%s","source":"%s"}|} (string var)
                 (string key) (string value) (string source)))
  ^ "}"

(** {1 The dominant kernel's %-of-peak (gh-ocannl-1006, the report's second column)}

    One kernel per cell: the one that takes longest when every kernel the step SHIPPED is timed on
    its own ([Bench_harness.dominant_kernel] — the median of [Bench_retime]'s timing calls, with
    their range, gh-ocannl-1694). Chosen by measured time rather than by the model's own roofline
    bound, because checking the model is the point: ranking by its prediction would pick the kernel
    the model already agrees with. Its attainment is the roofline lower bound over the measured time
    — [max (flops / peak_flops, bytes / peak_memory_bandwidth)] over [seg_ms] — so a memory-bound
    kernel is scored against bandwidth and a compute-bound one against arithmetic, and [bound] names
    which leg decided.

    Everything that makes such a number mislead is a rule here, so that the rule is written once and
    pinned by [test/operations/bench_result_line] on fabricated values. *)

type ceiling = {
  tag : string;
      (** The short name a report row carries: ["f32"] for the backend's single-precision scalar
          constant, ["f16-native"] for twice it on a target whose 16-bit arithmetic is native
          (gh-ocannl-575), or ["mma-<fmt>"] (["mma-f16"], ["mma-bf16"], ["mma-tf32"], ["mma-fp8"],
          ["mma-f32"]) for a GPU tensor-core kernel scored against its format's matrix-unit peak
          (gh-ocannl-1092). *)
  ceiling_flops : float;  (** FLOP/s, FMA counted as two, as [Cost_model]'s op counts are. *)
  ceiling_bandwidth : float;  (** bytes/s. *)
  source : string;  (** Whose constants: the backend's class constants, or a config override. *)
}
(** The ceiling a kernel is scored against. *)

(** Resolution of a GPU tensor-core kernel's matrix-unit compute ceiling (gh-ocannl-1092). *)
type mma_ceiling =
  | Mma_peak of { format : string; flops : float; source : string }
      (** Advisory peak for the kernel's emitted MMA format (e.g. [format = "f16"]). *)
  | Mma_no_peak of string
      (** Why no MMA ceiling applies (e.g. mixed MMA formats in one kernel, or an unconfigured
          format). *)

(** The ceiling matched to the kernel, or why there is none.

    - Both legs or nothing. A roofline with one leg missing is still a lower bound on the time, so
      the attainment it gives is a lower bound too — a compute-bound kernel read against bandwidth
      alone would score near zero, which reads as "far from peak" rather than "unscored". The C
      backends carry no class constant at all ([model_peak_flops] / [model_peak_memory_bandwidth]
      supply one per machine).
    - A tensorized kernel on a GPU backend uses [mma_ceiling] when provided (gh-ocannl-1092): its
      emitted format's advisory matrix-unit peak (or the scalar ceiling on Apple Silicon Metal,
      where [simdgroup_matrix] runs on the shader ALUs), tagged ["mma-<fmt>"]. When no MMA peak
      applies — unconfigured format, mixed MMA formats in one kernel, or no [mma_ceiling] passed —
      it reports [no-ceiling] rather than silently scoring tensor cores against scalar f32. On the C
      backends the [Tile_mma] register tile runs on the SIMD units [peak_flops] describes, so it
      keeps the scalar ceiling.
    - A kernel whose arithmetic is all 16-bit on a target where that is native gets twice the scalar
      ceiling ([native_fp16_arithmetic], gh-ocannl-575). *)
let choose_ceiling ~mma_ceiling ~gpu ~tensorization ~narrow_native ~peak_flops
    ~peak_memory_bandwidth =
  let combine_sources flops_source bandwidth_source =
    if String.equal flops_source bandwidth_source then flops_source
    else Printf.sprintf "flops: %s; bandwidth: %s" flops_source bandwidth_source
  in
  if gpu && String.equal tensorization "tensorized" then
    match (mma_ceiling, peak_memory_bandwidth) with
    | Some (Mma_peak { format; flops; source = flops_source }), Some (bandwidth, bandwidth_source)
      ->
        if not (Float.is_finite flops && Float.(flops > 0.)) then
          Error (Printf.sprintf "tensor-core kernel: non-finite mma-%s peak (%g)" format flops)
        else if not (Float.is_finite bandwidth && Float.(bandwidth > 0.)) then
          Error
            (Printf.sprintf "tensor-core kernel: non-finite peak_memory_bandwidth (%g)" bandwidth)
        else
          Ok
            {
              tag = "mma-" ^ format;
              ceiling_flops = flops;
              ceiling_bandwidth = bandwidth;
              source = combine_sources flops_source bandwidth_source;
            }
    | Some (Mma_no_peak reason), Some _ -> Error reason
    | None, Some _ ->
        Error "tensor-core kernel: no mma peak for this format, and peak_flops is scalar f32"
    | _, None -> Error "no peak_memory_bandwidth for this backend (set model_peak_memory_bandwidth)"
  else
    match (peak_flops, peak_memory_bandwidth) with
    | None, _ | _, None ->
        let missing =
          String.concat ~sep:" and "
            (List.filter_map
               [ ("peak_flops", peak_flops); ("peak_memory_bandwidth", peak_memory_bandwidth) ]
               ~f:(fun (name, leg) -> if Option.is_none leg then Some name else None))
        in
        Error
          (Printf.sprintf
             "no %s for this backend (the C backends carry no class constant; set model_peak_flops \
              and model_peak_memory_bandwidth)"
             missing)
    | Some (flops, flops_source), Some (bandwidth, bandwidth_source) ->
        let source = combine_sources flops_source bandwidth_source in
        if narrow_native then
          Ok
            {
              tag = "f16-native";
              ceiling_flops = 2. *. flops;
              ceiling_bandwidth = bandwidth;
              source;
            }
        else Ok { tag = "f32"; ceiling_flops = flops; ceiling_bandwidth = bandwidth; source }

type launch_geometry = { grid : int array; block : int array }
(** IR launch dimensions of one compiled segment ({!Ir.Low_level.launch_dims}): 3-element arrays for
    [.x], [.y], [.z] — hardware grid and workgroup dimensions on GPU, or annotated
    [Grid]/[Workgroup] loop extents on CPU ([1;1;1] when all-[Serial]). *)

let ints arr = String.concat ~sep:"," (Array.to_list (Array.map arr ~f:Int.to_string))

let string_list xs =
  "[" ^ String.concat ~sep:"," (List.map xs ~f:(fun s -> Printf.sprintf {|"%s"|} (string s))) ^ "]"

let int_list xs = "[" ^ String.concat ~sep:"," (List.map xs ~f:Int.to_string) ^ "]"

let launch_geometry_object = function
  | None -> "null"
  | Some { grid; block } -> Printf.sprintf {|{"grid":[%s],"block":[%s]}|} (ints grid) (ints block)

type isolated_kernel = {
  segment : int;  (** Launch ordinal among the step's kernels ([0 .. segments - 1]). *)
  written_tensors : string list;
      (** Untruncated list of renderer-independent tensor identifiers this kernel writes
          ({!Ir.Tnode.pp_label_name} of {!Bench_harness.writes_of}), one entry per distinct
          {!Ir.Tnode.uid} so two same-labelled nodes written by one kernel are both preserved
          (gh-ocannl-2538). *)
  written_tensor_ids : int list;
      (** Per-run {!Ir.Tnode.uid} identifiers parallel 1-to-1 with [written_tensors]. *)
  scratch_tensors : string list;
      (** Subset of [written_tensors] whose nodes are non-global on-chip scratch or staging buffers
          ([not (Ir.Cost_model.global_in seg tn)]), carried explicitly so comparisons do not have to
          guess scratch provenance from labels alone. *)
  ambiguous_tensors : string list;
      (** Subset of [written_tensors] whose {!Ir.Tnode.pp_label_name} is shared by two or more
          distinct tensor nodes ([Tnode.uid]) across the step's compiled routines; comparisons
          refuse to sum or subtract across ambiguous labels. *)
  launch_geometry : launch_geometry;  (** Launch grid and block dimensions for this kernel. *)
  seg_ms : float;
      (** Isolated per-launch time in ms (median of admitted readings, or screen reading);
          [Float.nan] ([null]) for a declined or untimed kernel. *)
  seg_ms_lo : float;
      (** Least admitted reading in ms; [Float.nan] ([null]) below [Bench_retime.min_readings] or
          when declined/untimed. *)
  seg_ms_hi : float;  (** Greatest admitted reading in ms; likewise. *)
  timing : string option;
      (** The [autotune_timing] mode [seg_ms] was measured under (["queued"] or ["isolated"]), or
          [None] ([null]) when no reading was recorded. *)
  stage : string;
      (** How this row's reading was obtained: ["retimed"], ["rescreened"], ["screened"],
          ["declined"], or ["untimed"]. *)
  admitted : bool;
      (** Whether the admission gate admitted the reading(s) behind [seg_ms]. [true] for ["retimed"]
          rows and admitted screen/re-screen readings; [false] for refused screen/re-screen readings
          (which can carry a round-trip-inclusive [unbatched] time under ["queued"]) and for
          ["declined"]/["untimed"] rows. *)
}
(** One shipped kernel's isolated timing record, carrying the written tensor identifiers and launch
    geometry needed to join rows across arms without relying on launch ordinal (gh-ocannl-2538). *)

let isolated_kernel_object (k : isolated_kernel) =
  let timing_field =
    Option.value_map k.timing ~default:"null" ~f:(fun t -> Printf.sprintf {|"%s"|} (string t))
  in
  Printf.sprintf
    {|{"segment":%d,"written_tensors":%s,"written_tensor_ids":%s,"scratch_tensors":%s,"ambiguous_tensors":%s,"launch_geometry":%s,"seg_ms":%s,"seg_ms_lo":%s,"seg_ms_hi":%s,"timing":%s,"stage":"%s","admitted":%b}|}
    k.segment (string_list k.written_tensors) (int_list k.written_tensor_ids)
    (string_list k.scratch_tensors) (string_list k.ambiguous_tensors)
    (launch_geometry_object (Some k.launch_geometry))
    (num k.seg_ms) (num k.seg_ms_lo) (num k.seg_ms_hi) timing_field (string k.stage) k.admitted

type kernel = {
  segment : int;  (** Its position among the step's kernels, in launch order. *)
  segments : int;  (** How many kernels the step shipped. *)
  declined : int;
      (** Kernels that could not be timed on their own (a hermetic compile the backend refused, or a
          re-timed candidate none of whose timing calls was admitted): the dominant one is dominant
          among the others only. A kernel the screen dropped is not counted: its screen reading
          ruled it out whether or not the admission gate admitted that window, since a refused
          window's minimum only over-states the kernel (gh-ocannl-1818). *)
  writes : string;  (** The nodes it writes, the label a reader finds it by. *)
  written_tensors : string list;
      (** Untruncated list of tensor identifiers this kernel writes, one per distinct
          {!Ir.Tnode.uid} (gh-ocannl-2538). *)
  written_tensor_ids : int list;
      (** Per-run {!Ir.Tnode.uid} identifiers parallel 1-to-1 with [written_tensors]. *)
  launch_geometry : launch_geometry;  (** Launch grid and block dimensions (gh-ocannl-2538). *)
  seg_ms : float;
      (** Its per-launch time on its own: the median of its timing calls under the configured
          [autotune_timing] (gh-ocannl-1694; a min-of-20 of synchronized launches before), taken in
          the re-timing of the kernels the one-call screen left as candidates (gh-ocannl-1763). *)
  seg_ms_lo : float;
      (** The least of those readings; NaN ([null]) below [Bench_retime.min_readings] of them. *)
  seg_ms_hi : float;  (** The greatest, likewise. *)
  timing : string;
      (** The [autotune_timing] mode [seg_ms], [seg_ms_lo] and [seg_ms_hi] were measured under
          ([Autotune.timing_string]: ["queued"] or ["isolated"]), as the timing calls that produced
          them report it -- the mode the re-timing ([Bench_retime.retime]) returned -- never the
          configuration read again when the line is written (gh-ocannl-1860). A [queued] and an
          [isolated] time are different quantities: an isolated reading carries a launch-and-sync
          round trip the queued one amortizes, enough on HIP to name a different dominant kernel
          (k248 isolated against k198 queued on minix), so a report compares only rows whose mode
          agrees. It is not [segments_ms]'s mode: that sum mixes objectives, as its own doc says. *)
  segments_ms : float;
      (** The kernels' times, summed over those that were timed: a re-timed candidate's median, a
          screened kernel's one reading (gh-ocannl-1763) -- under the configured [autotune_timing]
          for a kernel the second screen stage read, under [isolated] for one only the first stage
          read, and its minimum even where the admission gate refused that window (gh-ocannl-1818).
          A sum of screening estimates in two objectives, not step latency. *)
  tensorization : string;  (** [Ir.C_syntax.tensorization_name] of its own compile. *)
  flops : int;
  bytes : int;
      (** Global-memory bytes read plus written: on-chip staging tiles and thread-private scratch
          are left out (gh-ocannl-1520), so the memory leg is the traffic [ceiling_bandwidth] moves
          -- the kernel table's [io:] count ([Bench_harness.global_counts]). *)
  flops_exact : bool;
  bytes_exact : bool;
  opaque : bool;
}
(** The dominant kernel, as measured and as counted by [Ir.Cost_model.analyze]. *)

(** The [dominant_kernel] object. [verdict] says whether [pct_of_peak] is a number and, when not,
    why — in the order the report needs to say it:

    - ["no-kernel"]: nothing was timed ([kernel] is [None]; [note] says why).
    - ["opaque"]: the kernel has code the cost model cannot see, so its counts may under-count.
    - ["no-ceiling"]: nothing to score the counts against ({!choose_ceiling}'s reason).
    - ["approximate"]: the roofline leg that binds has an upper-bound count rather than an exact one
      ([Cost_model]'s [flops_approx] / [footprint_approximate]) — the same per-leg exactness rule
      the calibration fit follows, so this column and the fit agree on what counts as evidence. An
      inexact count on the leg that does NOT bind is harmless: it can only shrink, so it cannot
      overtake the exact leg, and the attainment stays exact.
    - ["exact"]: [pct_of_peak] and [bound] are set.

    The counts ride on the line whatever the verdict, so a reader can redo the arithmetic under
    another ceiling. [kernels], when present ([Some ks]), carries the complete launch-ordered census
    of shipped kernels alongside each kernel's [written_tensors], [scratch_tensors],
    [ambiguous_tensors], [launch_geometry], [timing], [stage] and [admitted] verdict; [None] emits
    [null] so an unavailable or incomplete census (over-budget or failed instrument) is never
    mistaken for an empty step (gh-ocannl-2538). *)
let dominant_kernel_object ?note ?kernels ~ceiling (kernel : kernel option) =
  let str s = Printf.sprintf {|"%s"|} (string s) in
  let opt f = Option.value_map ~default:"null" ~f in
  let verdict, pct, bound, note =
    match kernel with
    | None -> ("no-kernel", None, None, Option.value note ~default:"no kernel was timed")
    | Some k when k.opaque -> ("opaque", None, None, "the cost model cannot see all of its code")
    | Some k -> (
        match ceiling with
        | Error reason -> ("no-ceiling", None, None, reason)
        | Ok c ->
            let compute_s = Float.of_int k.flops /. c.ceiling_flops
            and memory_s = Float.of_int k.bytes /. c.ceiling_bandwidth in
            let compute_binds = Float.(compute_s >= memory_s) in
            (* Per leg, as the calibration fit reads exactness: an inexact count is an upper bound,
               so its leg's time can only shrink. When the EXACT leg binds against that bound it
               binds against the truth too, and the attainment is exact; when the inexact leg binds,
               the number is only an upper bound on the attainment. *)
            if (compute_binds && k.flops_exact) || ((not compute_binds) && k.bytes_exact) then
              ( "exact",
                Some (100. *. Float.max compute_s memory_s /. (k.seg_ms /. 1000.)),
                Some (if compute_binds then "compute" else "memory"),
                "" )
            else
              ( "approximate",
                None,
                None,
                if compute_binds then "the binding op count is an upper bound"
                else "the binding byte count is an upper bound" ))
  in
  let ceiling_fields =
    match ceiling with
    | Ok c ->
        Printf.sprintf
          {|"ceiling":%s,"ceiling_flops":%s,"ceiling_bandwidth":%s,"ceiling_source":%s|} (str c.tag)
          (num c.ceiling_flops) (num c.ceiling_bandwidth) (str c.source)
    | Error _ ->
        {|"ceiling":null,"ceiling_flops":null,"ceiling_bandwidth":null,"ceiling_source":null|}
  in
  let kernel_fields =
    match kernel with
    | None ->
        {|"segment":null,"segments":null,"declined":null,"writes":null,"written_tensors":null,"written_tensor_ids":null,"launch_geometry":null,"seg_ms":null,"seg_ms_lo":null,"seg_ms_hi":null,"timing":null,"segments_ms":null,"tensorization":null,"flops":null,"bytes":null,"flops_exact":null,"bytes_exact":null,"opaque":null|}
    | Some k ->
        Printf.sprintf
          {|"segment":%d,"segments":%d,"declined":%d,"writes":%s,"written_tensors":%s,"written_tensor_ids":%s,"launch_geometry":%s,"seg_ms":%s,"seg_ms_lo":%s,"seg_ms_hi":%s,"timing":%s,"segments_ms":%s,"tensorization":%s,"flops":%d,"bytes":%d,"flops_exact":%b,"bytes_exact":%b,"opaque":%b|}
          k.segment k.segments k.declined (str k.writes) (string_list k.written_tensors)
          (int_list k.written_tensor_ids)
          (launch_geometry_object (Some k.launch_geometry))
          (num k.seg_ms) (num k.seg_ms_lo) (num k.seg_ms_hi) (str k.timing) (num k.segments_ms)
          (str k.tensorization) k.flops k.bytes k.flops_exact k.bytes_exact k.opaque
  in
  let kernels_field =
    match kernels with
    | None -> "null"
    | Some ks -> "[" ^ String.concat ~sep:"," (List.map ks ~f:isolated_kernel_object) ^ "]"
  in
  Printf.sprintf {|{%s,"verdict":"%s",%s,"bound":%s,"pct_of_peak":%s,"note":%s,"kernels":%s}|}
    kernel_fields verdict ceiling_fields (opt str bound)
    (opt (num ~prec:4) pct)
    (if String.is_empty note then "null" else str note)
    kernels_field

(** The [profile] value of a result or checkpoint line: the profile's name, or [null] for none. *)
let profile_value = function Some p -> Printf.sprintf {|"%s"|} (string p) | None -> "null"

(** The result line [orchestrate.py] parses, as a string without its trailing newline.

    [shipped_mma] inventories every compiled step routine, including conditional host-gated SGD,
    independently of tuning and without measuring kernels. [None] reaches the wire as [null].

    [tune] is the already-built [tune] object (see [Bench_harness.tune_json]) or [None] for an
    untuned cell; [tokens_per_step] is present only for workloads that have one. The percentiles and
    [queued_ms] are milliseconds. [profile] is the name of the configuration profile this process
    resolved ([Utils.active_profile]), or [None] for no profile: the orchestrator dispatches a
    cell's regime as [--ocannl_profile=...] and checks the row against what the runner reports, so a
    regime a row claims is the one the process actually ran under (gh-ocannl-719); [regime_knobs]
    (see {!regime_knobs_object}) is the same fact per setting, which is what catches an ambient
    numerics flag that no profile name shows. [ambient_resolved] ({!ambient_resolved_object},
    gh-ocannl-1337) is where every inherited [OCANNL_*] key resolved from, payload or not: what the
    driver's [ambient_ocannl_shadowed] stamp predicted, observed.

    [peak_memory] is the cell's peak device footprint over the timed steps, as
    [(bytes, counter, source)] -- or [None] for a cell that measured none, which reaches the report
    as a dash rather than a zero (gh-ocannl-1006). The counter is NAMED on the wire rather than left
    to be inferred from the framework and backend columns, because the available counters are not
    all the same quantity: an OCANNL row and a [torch.cuda.max_memory_allocated] row are both
    requested bytes off an allocator's high-water mark and compare honestly, whereas a current gauge
    sampled at step boundaries ([torch.mps], tinygrad) is a lower bound on the same window. A reader
    who cannot see which one a row carries would compare them as though they were one column.

    Two spellings of it, because a report needs the name in two places at two lengths (review round
    1): [counter] is the short tag that goes ON each table row, so a row states its own counter
    rather than leaving the reader to a section-wide list that says only which counters occur
    somewhere; [source] is the long description the legend expands that tag into.

    [dominant_kernel] is the already-built {!dominant_kernel_object}, or [None] — [null] on the wire
    — for a cell that did not run the instrument, which the report prints as a dash.

    [storage_precision] is the storage precision the cell's model actually ran at, read back from
    the compiled graph ([Bench_harness.storage_precision]), as against [precision], the leg the
    runner was asked for: the sweep fails a row whose read-back contradicts its label, so a
    [BENCH_PRECISION] the runner ignored is caught rather than quoted (gh-ocannl-1262). [None] is
    [null] on the wire: not read back. *)
let result_line ~backend ~variant ~precision ?storage_precision ~profile ~regime_knobs
    ~ambient_resolved ~workload ~compile_s ~searched ?tokens_per_step ?tune ?shipped_mma
    ?fp_licences ~p10 ~p50 ~p90 ~queued_ms ~timed_steps ~peak_memory ?dominant_kernel ~losses () =
  let tokens_field =
    match tokens_per_step with Some t -> Printf.sprintf {|"tokens_per_step":%d,|} t | None -> ""
  in
  let tune_field = match tune with Some j -> Printf.sprintf {|"tune":%s,|} j | None -> "" in
  let algebra_field =
    match fp_licences with
    | None -> ""
    | Some licences ->
        Printf.sprintf {|"fp_licences":{%s},|}
          (String.concat ~sep:","
             (List.map licences ~f:(fun (key, value, source) ->
                  Printf.sprintf {|"%s":{"value":%b,"source":"%s"}|} (string key) value
                    (string source))))
  in
  let peak_bytes_field, peak_counter_field, peak_source_field =
    match peak_memory with
    | None -> ("null", "null", "null")
    | Some (bytes, counter, source) ->
        ( Int.to_string bytes,
          Printf.sprintf {|"%s"|} (string counter),
          Printf.sprintf {|"%s"|} (string source) )
  in
  Printf.sprintf
    {|{"framework":"ocannl","backend":"%s","variant":"%s","precision":"%s","storage_precision":%s,"profile":%s,"regime_knobs":%s,"ambient_ocannl_resolved":%s,"workload":"%s","compile_s":%s,"searched":%b,%s%s%s"step_ms":{"p10":%s,"p50":%s,"p90":%s},"queued_step_ms":%s,"timed_steps":%d,"peak_memory_bytes":%s,"peak_memory_counter":%s,"peak_memory_source":%s,"dominant_kernel":%s,"shipped_mma":%s,"losses":[%s]}|}
    (string backend) (string variant) (string precision)
    (match storage_precision with Some p -> Printf.sprintf {|"%s"|} (string p) | None -> "null")
    (profile_value profile)
    (regime_knobs_object regime_knobs)
    (ambient_resolved_object ambient_resolved)
    (string workload) (fixed compile_s) searched tokens_field tune_field algebra_field (num p10)
    (num p50) (num p90) (num queued_ms) timed_steps peak_bytes_field peak_counter_field
    peak_source_field
    (Option.value dominant_kernel ~default:"null")
    (mma_object shipped_mma) (nums ~prec:9 losses)

(** {1 Checkpoints of a measurement still in progress (gh-ocannl-1209)}

    The result line is emitted once, at the very end, after every stage of the protocol — including
    the dominant-kernel instrument, which compiles and times each shipped kernel on its own and can
    cost more than the workload. A cell killed by its driver's cap during that instrument used to
    leave nothing structured behind: a TUF [gpt2_mini_train_s1024] cell produced six finite parity
    losses and then lost all of them to a 90 s cap expiring inside the instrument.

    So the protocol checkpoints what it has completed, as it completes it: one line per completed
    parity step, and one after the timed steps, before any diagnostic runs. A checkpoint carries the
    losses observed so far, the stages' statuses, the step count and the cell's identity — and NO
    timing. It is evidence that loss/parity work was done, never an accepted benchmark: its [record]
    is ["checkpoint"], its [accepted] is [false], its [result] stage is always ["pending"], and it
    is written behind {!checkpoint_prefix} so that no reader looking for a result line (a line
    starting with [{]) can pick it up. *)

(** The prefix every checkpoint line carries. [orchestrate.py] matches the same text
    ([CHECKPOINT_PREFIX]); the golden of [test/operations/bench_result_line] holds lines built here,
    which [test_orchestrate.py] reads back, so the two cannot drift apart unnoticed. *)
let checkpoint_prefix = "bench: checkpoint "

(** How far the protocol had got when the checkpoint was written. *)
type checkpoint_at =
  | In_parity of int  (** This many parity steps are complete. *)
  | Before_diagnostics  (** Every timed step is complete; the diagnostics come next. *)

(** One checkpoint, as the JSON object without its prefix. [dominant_kernel] says whether the cell
    runs the dominant-kernel instrument at all: its stage is ["skipped"] when not, and ["running"]
    from {!Before_diagnostics} when it does. [fixture] is the fixture's path and size in bytes, or
    [None] for a model fabricated in memory; the drivers stamp content digests and revisions, as
    they do on result lines. [losses] are the parity losses completed so far, in the result line's
    own spelling ([nums ~prec:9]), so a checkpoint and the result line of the same run carry the
    same bytes for the same step. [profile] is the profile this process resolved, as on the result
    line: the losses' numerics regime travels with them, so [orchestrate.py]'s saved-loss diagnostic
    reads the envelope off the checkpoint rather than off what the sweep remembered dispatching, and
    an offline reader of [partial-failures.jsonl] can recompute it. [regime_knobs] is the result
    line's own per-setting record of that regime ({!regime_knobs_object}, gh-ocannl-1297): a profile
    name cannot show an ambient knob with no profile behind it — [OCANNL_TF32_MATMULS] on an exact
    cell — so without it the saved-loss diagnostic read such a cell's losses as exact ones.
    [ambient_resolved] is the result line's record of where each inherited [OCANNL_*] key resolved
    from ({!ambient_resolved_object}), so a failed cell's record can check its stamp too. *)
let checkpoint_line ~backend ~variant ~precision ~profile ~regime_knobs ~ambient_resolved ~workload
    ~fixture ~executable ~parity_steps ~dominant_kernel ~completed_steps ~at ~losses =
  let parity, warmup, timing, instrument =
    match at with
    | In_parity k ->
        ((if k >= parity_steps then "complete" else "running"), "pending", "pending", "pending")
    | Before_diagnostics -> ("complete", "complete", "complete", "running")
  in
  let instrument = if dominant_kernel then instrument else "skipped" in
  let fixture_field =
    match fixture with
    | None -> "null"
    | Some (path, bytes) -> Printf.sprintf {|{"path":"%s","bytes":%d}|} (string path) bytes
  in
  Printf.sprintf
    {|{"record":"checkpoint","accepted":false,"framework":"ocannl","backend":"%s","variant":"%s","precision":"%s","profile":%s,"regime_knobs":%s,"ambient_ocannl_resolved":%s,"workload":"%s","fixture":%s,"executable":"%s","stages":{"parity":"%s","warmup":"%s","timing":"%s","dominant_kernel":"%s","result":"pending"},"parity_steps":%d,"completed_steps":%d,"losses":[%s]}|}
    (string backend) (string variant) (string precision) (profile_value profile)
    (regime_knobs_object regime_knobs)
    (ambient_resolved_object ambient_resolved)
    (string workload) fixture_field (string executable) parity warmup timing instrument parity_steps
    completed_steps (nums ~prec:9 losses)
