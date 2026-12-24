(* The registry and profile data must be available before any configuration source is read. *)
open Base

(** {2 Cache-identity classification of the configuration keys (gh-ocannl-572)} *)

(* The order is the cache key's: [Ir.Schedule_cache.key_components] is [all_of_key_component]. *)
type key_component = Digest | Backend | Numerics | Codegen | Pool | Device | Timing
[@@deriving equal, sexp_of, enumerate]

let key_component_name c = String.lowercase (Sexp.to_string (sexp_of_key_component c))

(** What a configuration key does to the identity a compilation cache keys on. A cache replays a
    schedule crowned by an earlier process onto freshly lowered code, and the only thing between
    "replay" and "replay from another regime" is that identity: gh-ocannl-568 measured a
    default-flags run replaying a tf32-tuned winner at 5.9x slower than not tuning at all, because
    the numerics policy was absent from the key. So every key is classified here, and
    [test/operations/digest_completeness] fails on one that is not — adding a knob forces the
    question "does this change what a cached schedule means?" while the answer is still fresh. *)
type config_key_class =
  | Aggregate
      (** Selects values for other keys rather than acting itself; those keys carry the
          classification. *)
  | Code_borne
      (** Changes the lowered code or its placements, hence the canonical digest
          ([Ir.Schedule_cache.digest], the ["digest"] key component) that every cache key starts
          with. Nothing to add: the code {e is} the identity. *)
  | Keyed of key_component
      (** Not fully captured by the lowered code, so it has to be carried explicitly — by this
          component of the cache key. This is the class gh-ocannl-568 was an omission from. *)
  | Search_shaping
      (** Shapes which schedule a search proposes, times or crowns, but not what a crowned one means
          or how fast it then runs: a saved schedule carries its own ops and replay re-derives
          nothing from these. Two processes differing only here may find different winners; each is
          a valid winner for the other. *)
  | Placement_shaping
      (** Steers [Train.tune_placements] above any single search: which placement programs it
          searches (each a different program, keyed on its own digest) and which of them ships. No
          single [Autotune.tune] call reads it, so it is neither in the cache key nor in the search
          trajectory's identity ({!config_class_fingerprint} of [Search_shaping]): a search's timed
          record is the same record whatever the level above it was told (gh-ocannl-1192). *)
  | Untimed_model
      (** Steers the untuned regime's untimed pick: [Autotune.model_default], the pick by the
          analytic cost model -- whether a recipe's untuned compile routes through it, and how
          widely it searches. It times nothing and neither replays nor stores a schedule-cache
          entry, and no [Autotune.tune] call reads these keys, so they are neither in the cache key
          nor in the search trajectory's identity ({!config_class_fingerprint} of [Search_shaping]):
          a search's timed record is the same record whatever the untuned regime beside it was told
          (gh-ocannl-1241). [Autotune.seeded_default]'s keys started here and are [Search_shaping]
          since the search seeds its plan first (gh-ocannl-1388). *)
  | Execution_neutral
      (** Host-side behavior only: logging, debug artifacts, directories, validation and error
          reporting, allocation layout, launch mechanics. Nothing a kernel does depends on it. *)

(** How a configuration key's value parses, for telling two spellings of one value apart from two
    values (gh-ocannl-1272) and a value from text that is none (gh-ocannl-1332). Each kind is THE
    parse of its keys: {!canonical_config_value} is both what the trajectory identity compares and
    what the typed getters ({!registered_int} and its siblings) read, so two spellings a kind calls
    equal are two the program cannot tell apart either, and text a kind does not parse is refused at
    every read. *)
type config_value_kind =
  | Flag  (** {!bool_of_config_string}: [true]/[1] and [false]/[0], any case, stripped *)
  | Integer  (** [Int.of_string] of the stripped text *)
  | Integer_or_unset
      (** an optional integer: empty after stripping means unset, otherwise [Int.of_string] of the
          stripped text *)
  | Exact_integer
      (** [Int.of_string] of the text as stated, unstripped: a key whose reader refuses surrounding
          whitespace rather than reading past it ([Assignments.limit_constant_fill_size]) *)
  | Float_number  (** [Float.of_string] of the stripped text, NaN excluded *)
  | Keyword
      (** a mode name, stripped and lowercased, such as [auto]; which names are modes is the read
          site's [~parse] ({!registered_keyword}), so the kind itself refuses nothing *)
  | Text  (** stripped text, such as a path *)
  | Positive_float_or_unset
      (** an override that only a positive float sets: empty and non-positive numbers mean "not
          overridden", as [Autotune.peak_override] reads it *)
  | Float_at_least of { floor : float }
      (** a float clamped up to [floor], NaN excluded: every spelling the read site cannot tell
          apart from another canonicalizes alike, so the read ([Sketch_families.pad_waste_max]) and
          the fingerprint share one owner of the clamp *)

type config_key = { key : string; default : (config_value_kind * string) option }
(** A registered key, with the built-in default its kind's typed getter reads ({!registered_int} and
    its siblings), if it has one. *)

(* Keys registered without a default: their read sites state their [~default:]. *)
let plain = List.map ~f:(fun key -> { key; default = None })

(* A key registered with its default, read through its kind's typed getter. *)
let with_default key kind default = { key; default = Some (kind, default) }

(** One group of the registry: keys of one class, for one reason. The constructor is the class, and
    each takes what its class needs: a [Keyed_keys] group names the cache-key component that carries
    it, and a [Search_shaping_keys] group gives every key's kind and default, which
    {!config_class_fingerprint} compares the key's resolved value against (gh-ocannl-1272). *)
type config_key_group =
  | Aggregate_keys of { why : string; keys : config_key list }
  | Code_borne_keys of { why : string; keys : config_key list }
  | Keyed_keys of { component : key_component; why : string; keys : config_key list }
  | Search_shaping_keys of { why : string; keys : (string * config_value_kind * string) list }
  | Placement_shaping_keys of { why : string; keys : config_key list }
  | Untimed_model_keys of { why : string; keys : config_key list }
  | Execution_neutral_keys of { why : string; keys : config_key list }

(** The registry of configuration keys: every key the library reads, once, grouped by its class and
    by the reason for it. The reason is the reviewable part: the class alone does not say why, and
    why is what a reviewer has to check when a key is added to a group or moved between two.
    {!known_config_keys}, {!config_key_classification} and {!config_key_defaults} are its views. *)
let config_key_registry : config_key_group list =
  [
    Aggregate_keys
      {
        why = "picks the values other keys take; each of those carries its own classification";
        keys = plain [ "profile"; "no_config_file" ];
      };
    Code_borne_keys
      {
        why = "an optimizer decision: it changes the code that comes out of lowering";
        keys =
          [
            with_default "virtualize_max_visits" Integer "1";
            with_default "virtualize_max_inline_reduction" Integer "16";
            with_default "virtualize_max_inline_fanin" Integer "8";
          ]
          @ plain
              [
                "virtualize_footprint_materialization";
                "inline_scalar_constexprs";
                "inline_simple_computations";
                "inline_complex_computations";
                "memory_budget";
                "online_softmax";
                "online_softmax_backward";
                "online_softmax_block";
                "winograd_conv";
                "prefix_scan";
              ];
      };
    Code_borne_keys
      {
        why =
          "a licence of the floating-point algebra, applied once by the rewrite tier on the raw \
           lowering (gh-ocannl-998): the rewritten code carries it, and the post-scheduling \
           simplification is exact, so no transform consults it";
        keys = plain [ "fp_contract"; "fp_reassociate"; "fp_finite_math" ];
      };
    Code_borne_keys
      {
        why = "it changes the assignments the front end builds, hence the code they lower to";
        keys =
          plain [ "default_prec"; "default_prng_variant" ]
          @ [ with_default "limit_constant_fill_size" Exact_integer "16" ]
          @ plain [ "debug_gc_backprop_roots" ];
      };
    Code_borne_keys
      {
        why =
          "it decides a tensor node's placement class, which the canonical digest carries: \
           identical code over [Local] scratch and over an [On_device] buffer generates different \
           kernels";
        keys = [ with_default "stack_threshold_in_bytes" Integer "16384" ];
      };
    Keyed_keys
      {
        component = Backend;
        why = "it decides which backend compiles, and the backend name is that component";
        keys = plain [ "backend" ];
      };
    Keyed_keys
      {
        component = Numerics;
        why =
          "the numerics policy is consulted at codegen and by the autotune tile-shape choice, \
           never in the lowered code (gh-ocannl-568)";
        keys = plain [ "tf32_matmuls"; "narrow_compute_f32"; "fp16_arithmetic"; "bf16_arithmetic" ];
      };
    Keyed_keys
      {
        component = Pool;
        why =
          "it decides the worker pool timings execute on, and CPU crowns do not transfer across \
           pools (gh-ocannl-530)";
        keys = plain [ "cc_pool_core_class" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a cc-backend codegen knob: rendering or compiling a kernel reads it, after the lowered \
           code the digest names";
        keys =
          [ with_default "cc_backend_optimization_level" Integer "3" ]
          @ plain
              [
                "cc_backend_compiler_command";
                "cc_backend_arch_flags";
                "cc_backend_simd_flags";
                "cc_backend_fp_contract";
                "cc_backend_fast_math";
              ]
          @ [
              with_default "cc_kernel_part_weight" Integer "256";
              with_default "cc_vector_bytes" Integer "-1";
              with_default "cc_vector_registers" Integer "-1";
            ]
          @ plain [ "cc_fp16_arithmetic" ]
          @ [
              with_default "cc_parallel_grid" Keyword "auto";
              with_default "cc_parallel_chunks" Integer "0";
              with_default "cc_grid_private_bytes_cap" Integer "262144";
              with_default "cc_grid_min_updates" Integer "16384";
            ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a codegen knob whose effect is not a property of the lowered code. The two debug gates \
           bite only at log_level > 1, so what the tag hashes is the effective predicates -- \
           [Utils.debug_log_from_routines], which rewrites the kernel and disables the \
           parallel-grid, vectorized and mma renderings, for every backend; \
           [Utils.with_runtime_debug], which switches the CUDA and HIP compilers to debug \
           compilation, in those two backends' own tags, since no other compiler reads it. That is \
           also why log_level belongs here, without an ordinary verbosity bump churning cache \
           keys. prefer_backend_uniformity does not pick a backend: it picks how the C-family \
           backends spell their logging expressions, so it is hashed here only once logging \
           actually reaches the kernel -- that is its only effect on emitted code, since \
           gh-ocannl-647 made HIP's guarded float-to-fp8 conversion unconditional rather than a \
           thing this flag chooses";
        keys =
          plain [ "large_models"; "big_models" ]
          @ [ with_default "log_level" Integer "0" ]
          @ plain
              [
                "debug_log_from_routines";
                "debug_log_to_stream_files";
                "output_debug_files_in_build_directory";
                "prefer_backend_uniformity";
              ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a cc-backend debug check rendered into the kernel (gh-ocannl-1867): the lane operand of \
           a packed-uniform lane extract is bound-checked at run time, aborting past the block, so \
           the kernel's text and its cost change after the lowered code the digest names; cc's tag \
           carries it as a component when on. The GPU backends render no check, and their compile \
           only says so once on stderr (gh-ocannl-1990), which changes no kernel and so moves no \
           GPU tag";
        keys = plain [ "debug_check_lane_bounds" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a GPU compile knob (gh-ocannl-1710, gh-ocannl-1779): it picks nvrtc's or hiprtc's math \
           switches -- and on CUDA the f32 tanh and half function spellings -- when a kernel is \
           rendered and compiled, after the lowered code the digest names; the backend's tag \
           carries the math regime as a component derived from those switches";
        keys = plain [ "cuda_fast_math"; "hip_fast_math" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a HIP diagnostic compile knob (gh-ocannl-2344): whitespace-separated flags appended to \
           every hiprtc compile after the backend's math, target and debug switches, so \
           compiler-flag A/B experiments need no source edit; the HIP tag carries the parsed \
           options (and any contraction pin they flip) as components";
        keys = plain [ "hip_extra_compile_options" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a Metal compile knob (gh-ocannl-2406): when off, the Metal kernel header emits [#pragma \
           STDC FP_CONTRACT OFF], pinning floating-point contraction off and rendering a \
           [Tile_mma] fallback unfused, after the lowered code the digest names; Metal's tag \
           carries the contraction regime and [mma-fallback-unfused] as components derived from \
           the pin";
        keys = plain [ "metal_fp_contract" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a CUDA compile knob (gh-ocannl-1705): it picks the nvrtc target arch, the floor that \
           ships or the device's own, when a kernel is compiled, after the lowered code the digest \
           names; the CUDA tag carries the native target as a component";
        keys = plain [ "cuda_ptx_target" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "it changes the emitted code or the mechanics a search measures in, without being a \
           property of the lowered code: an aliasing candidate's kernel parameter drops its \
           [restrict] qualifier (the liveness planner may overlap its bytes, gh-ocannl-489), and \
           GPU graph capture fires only for multi-segment routines, so it moves a fissioned \
           candidate's launch overhead relative to a whole-routine one";
        keys = plain [ "buffer_aliasing"; "gpu_graph_capture" ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "it rewrites a GPU routine's kernel list after the transform that produced it -- the \
           zeros it launches and the accumulations they fed (gh-ocannl-1257) -- so it is not a \
           property of the lowered code the digest names, and a search times every candidate in \
           the form it ships in";
        keys = plain [ "gpu_elide_covered_zeros" ];
      };
    Search_shaping_keys
      {
        why =
          "it defines the untuned default pipeline -- its schedules and, on GPU backends, its \
           fission segmentation (since gh-ocannl-1126 the merge decision compares the default GPU \
           schedule's per-statement mappings) -- which a search seeds from and reports against; a \
           cached winner carries its own ops, and a fissioned one its segmentation and every \
           segment's schedule, zero expansions included, so it replays without consulting these \
           (gh-ocannl-1164; [Schedule.default_schedule_fingerprint] records them for the \
           [default_ms] diagnostic)";
        keys =
          [
            ("automatic_gpu_schedule", Flag, "true");
            ("automatic_cpu_schedule", Flag, "true");
            ("cpu_schedule_min_work", Integer, "16384");
            ("cpu_schedule_channel_vectors", Flag, "true");
            ("schedule_fission", Flag, "true");
            ("gpu_fission_keep_mapping", Flag, "true");
            ("gpu_schedule_block_size", Integer, "256");
            ("gpu_schedule_min_parallel", Integer, "64");
            ("gpu_schedule_workgroup_fill", Integer, "256");
            ("gpu_lane_preamble_reduction", Keyword, "auto");
            ("gpu_lane_all_reduce_simdgroups", Keyword, "auto");
            ("gpu_serial_lanes", Keyword, "auto");
          ];
      };
    Search_shaping_keys
      {
        why =
          "they define the seeded untuned plan -- which large CUDA/HIP contractions the recipes' \
           untuned compile seeds with the matmul family's sketch (Autotune.seeded_default, \
           gh-ocannl-1324), which long reductions it splits before segmenting (gh-ocannl-1325), \
           whether it sinks the reduction loops of the segments it does not seed (gh-ocannl-1348) \
           -- which a search seeds as its FIRST candidate and floor (gh-ocannl-1388), so they \
           decide what it times first; a cached winner carries its own ops and segmentation and \
           replays without consulting them";
        keys =
          [
            ("gpu_default_sketch_min_reduction", Keyword, "auto");
            ("gpu_default_split_reduce_min_serial", Integer, "1024");
            ("gpu_default_reduction_sink", Flag, "true");
          ];
      };
    Keyed_keys
      {
        component = Codegen;
        why =
          "a numerics gate on seeded and model-ranked tensorized matmul candidates \
           (gh-ocannl-1663), whose reduction can round differently from the scalar seed. The \
           policy enters the CUDA/HIP cache identity when off, preserving existing keys at the \
           default";
        keys = [ with_default "model_default_tensorize" Flag "true" ];
      };
    Search_shaping_keys
      {
        why =
          "it steers the search: how wide, how long, what is proposed, what is pruned, how \
           candidates are ranked, and when a candidate's failure ends the search";
        keys =
          [
            ("autotune_search", Flag, "true");
            ("autotune_beam_width", Integer, "2");
            ("autotune_rounds", Integer, "2");
            ("autotune_repeats", Integer, "3");
            ("autotune_split_reduce_max_sites", Integer, "8");
            ("autotune_register_tile_rm_twin", Flag, "false");
            ("autotune_pad_waste_max", Float_at_least { floor = 1. }, "2.");
            ("autotune_composite_playoff_width", Integer, "2");
            ("autotune_composite_playoff_margin", Float_number, "0.005");
            ("autotune_finals_margin", Float_number, "0.1");
            ("autotune_staffed_singles", Flag, "false");
            ("autotune_seeded_singles", Flag, "true");
            ("autotune_round_expansion", Keyword, "differing");
            ("autotune_keep_fraction", Float_number, "1.");
            ("autotune_bound_pruning", Flag, "false");
            ("autotune_calibration_file", Text, "");
            ("model_peak_flops", Positive_float_or_unset, "");
            ("model_peak_memory_bandwidth", Positive_float_or_unset, "");
            ("strict_failure_classification", Flag, "true");
          ];
      };
    Search_shaping_keys
      {
        why =
          "a wall-clock budget on the search (gh-ocannl-1409): it decides how many candidates are \
           attempted before the search crowns its incumbent, never what a crowned schedule means \
           or how fast it runs. The crown of a search it cut is stored marked as cut \
           (Schedule_cache.entry's budget_cut), so only a call that also has a budget replays it \
           -- an incomplete measurement set must not become every later call's answer, the rule \
           that keeps a contended search out of the cache";
        keys = [ ("autotune_budget_seconds", Positive_float_or_unset, "") ];
      };
    Keyed_keys
      {
        component = Timing;
        why =
          "it picks the OBJECTIVE a candidate is timed against -- the latency of a lone dispatch, \
           or what the kernel sustains under queue depth -- and the two crown different \
           candidates, measured (gh-ocannl-755). Not Search_shaping, which is where it started and \
           where the neighbouring autotune_* knobs correctly sit: those change how carefully the \
           SAME quantity is measured, so either process's winner answers the other's question, \
           whereas an entry crowned under isolated timing is the answer to a question a queued \
           search did not ask -- and its stored best_ms, baseline_ms and mma_best_ms are readings \
           of a different quantity, which a replay copies into the reading process's report under \
           that process's label. Left unkeyed, a warm cache would also defeat the new default \
           outright, replaying isolated-crowned winners forever (Codex P1 on PR #512)";
        keys = [ with_default "autotune_timing" Keyword "queued" ];
      };
    Placement_shaping_keys
      {
        why =
          "it makes the tuner try alternative inlining decisions; each alternative is a different \
           program and keys on its own digest";
        keys =
          [
            with_default "tune_inline_flips" Integer "0";
            with_default "tune_flip_ordering" Keyword "profitable";
            with_default "tune_flip_profit_margin" Float_number "1.25";
          ];
      };
    Placement_shaping_keys
      {
        why =
          "a wall-clock budget on the whole Train.tune_placements call (gh-ocannl-1440), split \
           among its searches: no Autotune.tune reads the key -- a search receives only its share \
           (Autotune.call_budget), which cuts it by autotune_budget_seconds' rule and marks a cut \
           crown budget_cut, so only a budgeted call replays it. Out of the trajectory identity \
           because the share changes with the wall clock, and a cut trajectory is a prefix of the \
           same candidate order, which early stopping reads conservatively (a slower incumbent \
           abandons fewer flips)";
        keys = plain [ "tune_call_budget_seconds" ];
      };
    Placement_shaping_keys
      {
        why =
          "it decides which of the two searched placement arms ships, overriding the measured \
           comparison rather than changing either arm: each arm is a different program keyed on \
           its own digest, each arm's crown is cached under that digest either way, and a schedule \
           crowned under one setting is a valid crown under the other (gh-ocannl-638)";
        keys = plain [ "tune_ship_arm" ];
      };
    Placement_shaping_keys
      {
        why =
          "it decides whether the placement decision is replayed from the placement-decision store \
           or re-derived by comparing the two arms (gh-ocannl-1020): each arm and each flip is a \
           different program keyed on its own digest and cached either way, the store holds only \
           which of them shipped, and a decision re-derived from the arms is as valid a winner as \
           a replayed one";
        keys = plain [ "tune_placement_store" ];
      };
    Untimed_model_keys
      {
        why =
          "it steers Autotune.model_default -- whether the recipes' untuned compiles route through \
           it, how many placement levels it branch-and-bounds, whether its family search lifts the \
           tile-size lattice -- which picks by the analytic model without timing anything and \
           never reads or writes the schedule cache; Autotune.tune reads none of them. The \
           envelope keys (model_peak_flops, model_peak_memory_bandwidth) stay search-shaping: \
           tune's keep-fraction ranking and bound pruning read them too";
        keys =
          plain [ "model_default_schedule"; "model_default_geometry_lattice" ]
          @ [ with_default "model_default_placements" Integer "0" ];
      };
    Untimed_model_keys
      {
        why =
          "they are the cache capacity, cache bandwidth, scalar issue rate, DRAM rate, tile-MMA \
           rate, device-gather rate, launch-fill constants, memory-transaction rate, occupancy \
           capacity, staged-copy rate, staged-idle rate and shared-load rate of the analytic \
           model's ranking score (gh-ocannl-1253, gh-ocannl-1442, gh-ocannl-1479, gh-ocannl-1495, \
           gh-ocannl-1600, gh-ocannl-1821, gh-ocannl-1639, gh-ocannl-2262, gh-ocannl-2280), which \
           only the untimed choosers read (Autotune.model_default's pick and candidate set, and \
           the auto seeding gate of Autotune.seeded_default; the staged-idle rate, shared-load \
           rate and the fill's lane group by the leaf ranking only, gh-ocannl-2262, \
           gh-ocannl-2280) -- like the backends' advisory cache_capacity_bytes, cache_bandwidth, \
           issue_rate, dram_bandwidth, mma_rate, device_gather_rate, multiprocessors, \
           fill_threads, fill_chains, transaction_rate, workgroup_bytes_per_multiprocessor, \
           staged_copy_rate, staged_idle_rate, shared_load_rate and fill_lane_width they override, \
           Untimed fields of the device description and outside the cache key for the same reason: \
           a stored winner is a measured schedule, which they change neither the compilation nor \
           the speed of. Autotune.tune's bound pruning and keep-fraction ranking read the \
           distinct-cell roofline; the search reaches them only through the seeded plan it seeds \
           first, which joins the trajectory identity as its content digest and, for a staffed \
           start, as a gate tag naming these readings";
        keys =
          plain
            [
              "model_cache_capacity";
              "model_cache_bandwidth";
              "model_issue_rate";
              "model_dram_bandwidth";
              "model_mma_rate";
              "model_device_gather_rate";
              "model_multiprocessors";
              "model_fill_threads";
              "model_fill_chains";
              "model_transaction_rate";
              "model_workgroup_bytes_per_multiprocessor";
              "model_staged_copy_rate";
              "model_staged_idle_rate";
              "model_shared_load_rate";
              "model_fill_lane_width";
              "model_barrier_rate";
            ];
      };
    Execution_neutral_keys
      {
        why =
          "advisory reporting-only per-format matrix-unit peak ceilings for the benchmark report's \
           kernel %peak column (gh-ocannl-1092): never consulted by compilation, scheduling, \
           autotune ranking, bound pruning or the schedule cache";
        keys =
          plain
            [
              "model_peak_mma_f16";
              "model_peak_mma_bf16";
              "model_peak_mma_tf32";
              "model_peak_mma_fp8";
            ];
      };
    Execution_neutral_keys
      {
        why =
          "startup and configuration-sourcing chatter, which descriptor foreign C-library chatter \
           follows, and whether its known per-event noise is collapsed into a count";
        keys =
          plain
            [
              "suppress_welcome_message";
              "log_config_sourcing";
              "log_config_json";
              "never_capture_stdout";
              "detach_c_stderr";
              "collapse_foreign_stderr_noise";
            ];
      };
    Execution_neutral_keys
      {
        why =
          "debug artifacts and where they go: the files are written beside the run, the kernels \
           are what they would have been";
        keys =
          plain
            [
              "output_dlls_in_build_directory";
              "build_files_prefix";
              "clean_up_build_files_on_startup";
              "force_clean_up_artifacts_on_startup";
              "clean_up_log_files_on_startup";
              "output_prec_in_ll_files";
              "autotune_cache_dir";
              "autotune_log";
              "autotune_progress";
              "autotune_log_seeding";
              "autotune_log_host_load";
              "log_buffer_aliasing";
              "log_memory_budget";
              "schedule_log_launches";
              "schedule_log_declines";
            ];
      };
    Execution_neutral_keys
      {
        why =
          "which directory a call keeps its schedule-cache entries in (gh-ocannl-2797), as \
           autotune_cache_dir does: a pin directory holds ordinary entries under the ordinary key, \
           so it moves no key component and changes nothing a stored schedule means. It decides \
           which store a call reads and writes, that a search keeps its crown there even when some \
           of its windows were refused, and that a stored crown replays or fails the call, never \
           searched over";
        keys = plain [ "autotune_pin_dir" ];
      };
    Execution_neutral_keys
      {
        why = "ppx_minidebug logging of the library's own execution";
        keys =
          plain
            [
              "snapshot_every_sec";
              "time_tagged";
              "elapsed_times";
              "location_format";
              "debug_backend";
              "hyperlink_prefix";
              "logs_print_scope_ids";
              "logs_verbose_scope_ids";
              "log_main_domain_to_stdout";
              "log_file_stem";
              "prev_run_prefix";
            ]
          @ [
              with_default "toc_entry_minimal_depth" Integer_or_unset "";
              with_default "toc_entry_minimal_size" Integer_or_unset "";
              with_default "toc_entry_minimal_span" Keyword "";
            ]
          @ plain [ "debug_highlights"; "debug_highlight_pcre"; "diff_ignore_pattern_pcre" ]
          @ [ with_default "diff_max_distance_factor" Integer_or_unset "" ]
          @ plain [ "debug_scope_id_pairs" ]
          @ [
              with_default "debug_log_truncate_children" Integer_or_unset "";
              with_default "debug_log_prune_upto" Integer_or_unset "";
            ];
      };
    Execution_neutral_keys
      {
        why = "a check that can refuse or report, but never changes what is emitted";
        keys =
          [ with_default "check_half_prec_constants_cutoff" Float_number "16384.0" ]
          @ plain
              [
                "legality_crosscheck";
                "autotune_strict_replay";
                "debug_check_upload_arenas";
                "debug_check_forward_root_owners";
                "debug_check_retired_solver_vars";
                "hip_scratch_validation";
                "cc_backend_verify_codesign";
                "cc_backend_post_compile_timeout";
              ]
          @ [ with_default "max_shape_error_origins" Integer "20" ]
          @ plain
              [ "shape_error_full_sexp"; "shape_substitution_cross_check"; "device_init_deadline" ];
      };
    Execution_neutral_keys
      {
        why =
          "a host-side write ahead of a run, into buffers a correct routine overwrites before \
           reading them (gh-ocannl-1873): nothing it emits differs, and a routine's results depend \
           on it only where the routine is wrong";
        keys = plain [ "debug_fill_fresh_outputs" ];
      };
    Execution_neutral_keys
      {
        why =
          "shape-only checking at graph construction (gh-ocannl-1751): a scheme check is rewound \
           and its traces allocate no session id, so the graph, its tensor ids and the code it \
           lowers to are the same either way; only where a shape error is reported, and the \
           construction's cost, change";
        keys = plain [ "op_shape_schemes" ];
      };
    Execution_neutral_keys
      {
        why =
          "reuse of compiled kernel code within a process, keyed by the kernel's exact source and \
           compiler options, so a reused kernel was compiled from the same text under the same \
           options: only the compile's cost changes";
        keys =
          [
            with_default "hip_kernel_cache_mib" Integer "256";
            with_default "cuda_kernel_cache_mib" Integer "64";
            with_default "cc_kernel_cache_mib" Integer "256";
            with_default "metal_kernel_cache_mib" Integer "64";
          ];
      };
    Execution_neutral_keys
      {
        why =
          "how a cc batch is split into translation units and how many compiler processes build \
           them at once (gh-ocannl-1603): every function is compiled alone, never inlined across \
           units, so only the compile's cost changes";
        keys =
          [
            with_default "cc_compile_jobs" Keyword "auto";
            with_default "cc_compile_unit_min_bytes" Integer "65536";
          ];
      };
    Execution_neutral_keys
      {
        why =
          "how many nvrtc programs a CUDA batch's kernel cache misses are compiled as, at once \
           (gh-ocannl-1603): a kernel's code does not depend on the companions its program \
           compiles beside it, so only the compile's cost changes";
        keys =
          [
            with_default "cuda_compile_programs" Keyword "auto";
            with_default "cuda_compile_program_min_kernels" Integer "16";
          ];
      };
    Execution_neutral_keys
      {
        why = "identifier spelling in generated code and in printouts";
        keys =
          plain [ "ll_ident_style"; "cd_ident_style" ]
          @ [ with_default "print_decimals_precision" Integer "2" ];
      };
    Execution_neutral_keys
      {
        why =
          "host-side execution mechanics: where buffers sit, how many devices a scheduler opens, \
           how launches are issued, how initialization is seeded, how checkpoint payloads reach \
           host memory. The kernels are unchanged, and every candidate of a search meets the same \
           mechanics as every other";
        keys =
          [
            with_default "multidev_num_devices" Integer "0";
            with_default "cuda_printf_fifo_size" Integer_or_unset "";
            with_default "cuda_host_register_min_bytes" Integer "4194304";
            with_default "hip_printf_fifo_size" Integer_or_unset "";
          ]
          @ plain [ "exit_stream_teardown_timeout"; "fixed_state_for_init"; "checkpoint_load_mmap" ];
      };
    Execution_neutral_keys
      {
        why =
          "memoization of toolchain probes: it changes how long resolving a setting takes, not \
           what it resolves to -- and the resolved values are what the codegen tag records";
        keys = plain [ "cc_backend_probe_cache" ];
      };
  ]

let group_view = function
  | Aggregate_keys { why; keys } -> (Aggregate, why, keys)
  | Code_borne_keys { why; keys } -> (Code_borne, why, keys)
  | Keyed_keys { component; why; keys } -> (Keyed component, why, keys)
  | Search_shaping_keys { why; keys } ->
      ( Search_shaping,
        why,
        List.map keys ~f:(fun (key, kind, default) -> { key; default = Some (kind, default) }) )
  | Placement_shaping_keys { why; keys } -> (Placement_shaping, why, keys)
  | Untimed_model_keys { why; keys } -> (Untimed_model, why, keys)
  | Execution_neutral_keys { why; keys } -> (Execution_neutral, why, keys)

let registered_keys =
  List.concat_map config_key_registry ~f:(fun group ->
      let _, _, keys = group_view group in
      keys)

let known_config_keys =
  let names = List.map registered_keys ~f:(fun k -> k.key) in
  (* Once each: a second registration would give one key two classes, or two defaults. Every process
     initializes this module, so a duplicate fails the first run of anything. *)
  Option.iter (List.find_a_dup names ~compare:String.compare) ~f:(fun key ->
      failwith ("OCANNL: Utils.config_key_registry registers " ^ key ^ " twice"));
  Set.of_list (module String) names

(** The registry as [(class, reason, keys)] groups, in its order. *)
let config_key_classification : (config_key_class * string * string list) list =
  List.map config_key_registry ~f:(fun group ->
      let cls, why, keys = group_view group in
      (cls, why, List.map keys ~f:(fun k -> k.key)))

(** The class and the reason recorded for [key], or [None] when it is not registered. *)
let classify_config_key key =
  List.find_map config_key_classification ~f:(fun (cls, why, keys) ->
      if List.mem keys key ~equal:String.equal then Some (cls, why) else None)

(* The one boolean spelling: [true]/[1] and [false]/[0], any case, stripped. *)
let config_flag_of_string s =
  match String.lowercase @@ String.strip s with
  | "true" | "1" -> Some true
  | "false" | "0" -> Some false
  | _ -> None

let bool_of_config_string ~arg_name s =
  match config_flag_of_string s with
  | Some b -> b
  | None -> invalid_arg @@ "ocannl_" ^ arg_name ^ " setting should be a boolean; found: " ^ s

(** The value [s] has under [kind], spelled canonically, or [None] when [s] does not parse as one.
*)
let canonical_config_value kind stated =
  let s = String.strip stated in
  let number s = Option.filter (Float.of_string_opt s) ~f:(fun f -> not (Float.is_nan f)) in
  match kind with
  | Flag -> Option.map (config_flag_of_string s) ~f:Bool.to_string
  | Integer -> Option.map (Int.of_string_opt s) ~f:Int.to_string
  | Integer_or_unset ->
      if String.is_empty s then Some "" else Option.map (Int.of_string_opt s) ~f:Int.to_string
  | Exact_integer -> Option.map (Int.of_string_opt stated) ~f:Int.to_string
  | Float_number -> Option.map (number s) ~f:Float.to_string
  | Keyword -> Some (String.lowercase s)
  | Text -> Some s
  | Positive_float_or_unset -> (
      if String.is_empty s then Some ""
      else
        match number s with
        | Some f when Float.(f > 0.) -> Some (Float.to_string f)
        | Some _ -> Some ""
        | None -> None)
  | Float_at_least { floor } ->
      Option.map (number s) ~f:(fun f -> Float.to_string (Float.max floor f))

(** Every registered default, with the kind its value parses as: the default's only copy. A key with
    a row here is read through the typed getter of its kind ({!registered_int} and its siblings,
    gh-ocannl-1332), which takes no [~default:] and refuses a value its kind does not parse, and
    {!get_global_arg_with_source} refuses any other read of it. Every [Search_shaping] key has a row
    -- {!config_class_fingerprint} renders that class's RESOLVED values, so it has to know the
    default to leave out a key stated at it (gh-ocannl-1272) -- and a key of another class may have
    one. [test/operations/test_config_consistency] holds every read of a listed key to its kind's
    getter. *)
let config_key_defaults : (string * (config_value_kind * string)) list =
  List.filter_map registered_keys ~f:(fun k -> Option.map k.default ~f:(fun d -> (k.key, d)))

let registered_config_default key = List.Assoc.find config_key_defaults key ~equal:String.equal

(* The payloads are embedded rather than installed as files: the config search walks up from the
   working directory and would find the USER's config, so a shipped preset file would need
   share-directory machinery -- painful on Windows, and wrong under `dune runtest` where the working
   directory is _build/default/<test dir>. Embedded text costs no distribution machinery and stays
   inspectable: it is reproduced verbatim in ocannl_config.reference and its provenance is reported
   by the log_config_sourcing trace. *)

let reproducible_profile_payload =
  {|# Deterministic, and identical across machines wherever reasonable. Cross-BACKEND
# reproducibility is explicitly out of scope: this profile does not try to make the cc
# and the cuda backends agree bit for bit. Where a pin below brings two backends closer
# (CUDA keeping f32 subnormals, as cc and HIP do), that is a by-product, not the promise.

# The largest cross-machine determinism leak: schedule identity pins numerics (loop order,
# split reductions, tensorization), so two machines crowning two schedules compute two
# results. Replaying stays allowed -- a pinned schedule is deterministic -- but only from a
# CHOSEN autotune_cache_dir: with the search off the built-in default is treated as no cache,
# so an earlier local search's leftovers in ./autotune_cache cannot silently pin a schedule.
autotune_search=false
# The analytic cost model picks schedules from per-backend (and, once calibrated, per-machine)
# envelope constants -- the same leak without the timing runs.
model_default_schedule=false
# If the seeded model is explicitly enabled, keep tensorized leaves out of its ranking.
model_default_tensorize=false
# The greedy inlining refinement of Train.tune_placements accepts a flip when the timing
# improves, so which nodes end up inlined is machine-dependent -- and inlining is not
# numerics-neutral where storage precision is narrower than compute precision: a materialized
# node rounds to its storage precision, an inlined one does not.
tune_inline_flips=0

# `-mcpu=native` / `-march=native` changes which FMA and vector instructions the compiler may
# use, hence the results, per machine. "none" passes no architecture flag.
cc_backend_arch_flags=none
# Whether the SIMD probe fires depends on what the toolchain's DEFAULT target already exposes,
# which is itself a per-machine fact -- so pin the flags off rather than reason about which of
# them could have changed a result.
cc_backend_simd_flags=none
# Contraction the codegen did not ask for (the explicit `fmaf` selections stay): whether a*b+c
# becomes one fused op is compiler- and target-discretionary.
cc_backend_fp_contract=off
# The lowered code's own licences of the same kinds (gh-ocannl-998), pinned at their defaults: it
# contracts no a*b+c into an fma, reassociates no constant, sum or product, and folds no zero
# identity that infinities, NaNs or the sign of zero would contradict. What remains is the
# arithmetic the program wrote, rounded where it wrote it: explicit FMAs stay, and a tensorized
# accumulation keeps the serial loop's two roundings (gh-ocannl-1457).
fp_contract=false
fp_reassociate=false
fp_finite_math=false
cc_backend_fast_math=false
# CUDA's counterpart of the two cc pins above (gh-ocannl-1710): no --use_fast_math, whose f32
# library functions become hardware approximations specified only by an error bound, and
# whose --fmad=true leaves a*b+c contraction to each target's JIT. nvrtc instead gets
# --ftz=false --prec-div=true --prec-sqrt=true --fmad=false, and the f32 tanh is the
# library's. Unlike the cc pins this is not CUDA's default, so under this profile CUDA
# computes different (more precise) math than under the default one. That includes the half
# functions (hexp, hsin, hrcp, htanh_approx, ...), hardware approximations whatever nvrtc's
# switches say: they render as the precise f32 function of the widened operand, narrowed once
# (gh-ocannl-1779).
cuda_fast_math=false
# HIP's counterpart (gh-ocannl-1779): no -ffast-math, whose finite-math, reciprocal and
# approximate-function licences rewrite divisions, square roots and NaN tests, and whose
# -ffp-contract=fast loses the low part of ROCm's extended-precision f64 pow (204-206 ulps).
# hiprtc instead gets -ffp-contract=off and clang's IEEE switches spelled out. Not HIP's
# default either: under this profile HIP too computes different (more precise) math.
hip_fast_math=false
# Metal's contraction counterpart (gh-ocannl-2406): MTLCompileOptions exposes no contraction
# switch, so off emits `#pragma STDC FP_CONTRACT OFF` in the Metal kernel header (the C
# standard spelling, since macOS 14's legacy math path is unmeasured). Not Metal's default
# either (measured 1.02x on a naive 1024^3 f32 matmul and 1.69x on an ALU-bound multiply-add
# chain on mac-studio): under this profile Metal keeps two roundings for a*b+c and renders a
# Tile_mma scalar fallback unfused, matching cc, CUDA and HIP above.
metal_fp_contract=off
# Explicit SIMD rendering reassociates strict-FP reductions into per-lane accumulator chains,
# so the summation order would follow the probed vector width. 0 keeps the serial order.
cc_vector_bytes=0

# The numerics gates at their exact defaults, so that a profile switch never silently changes
# what math is being done (they are the orthogonal axis; see the issue). fp16_arithmetic=auto
# resolves deterministically per backend (gh-ocannl-680) -- wide on CUDA and HIP since
# gh-ocannl-2195, so a tensorized f16 schedule accumulates as its serial twin does -- so pinning
# the default keeps the principle: apart from the GPU fast-math keys above, this profile changes
# no math, and same-machine runs stay reproducible.
# bf16_arithmetic=auto likewise (gh-ocannl-838).
tf32_matmuls=false
fp16_arithmetic=auto
bf16_arithmetic=auto
narrow_compute_f32=true
# The algebraic-rewrite gates likewise at their defaults: no rewrite reassociates a reduction
# under this profile.
online_softmax=false
online_softmax_backward=false
online_softmax_block=0
winograd_conv=false
prefix_scan=false
# The untuned GPU default's split reductions (gh-ocannl-1325) likewise: deterministic and chosen
# from the routine alone, but they reassociate long sums into a tree over blocks, which this
# profile keeps serial.
gpu_default_split_reduce_min_serial=0
|}

let performance_profile_payload =
  {|# Throughput settings with two changes to floating-point results: fp16_arithmetic and the
# seeded model's admission of tensorized matmuls. The other numerics gates belong to
# the approximate profile.

# Empirical schedule search on, with a wider beam and more rounds than the everyday defaults.
# The benchmark runners (benchmarks/runners/ocannl) pass ~rounds:0, so their tuned cells get
# this beam width but not these rounds: in a partial gpt2_mini/CUDA probe, one round added 150%
# to the one arm that finished it, which kept its seed winner (gh-ocannl-1137).
autotune_search=true
autotune_beam_width=4
autotune_rounds=4
# Untuned compiles get the cost model's pick. On seeded CUDA/HIP it can rank tensorized matmuls
# (model_default_tensorize defaults to true), whose matrix instructions can reround the sum.
model_default_schedule=true

# Target the host CPU, and let the SIMD probe add what that target already supports.
cc_backend_arch_flags=auto
cc_backend_simd_flags=auto

# Native 16-bit arithmetic where the target has it; ignored on targets that promote fp16 to
# float. On CUDA and Metal it keeps the f16-accumulate tensor units and storage-width f16
# accumulators -- on CUDA the narrow side of the trade auto no longer takes (gh-ocannl-2195), and
# a result-changing setting of this payload. HIP floors it to auto, wide (gh-ocannl-2233): gfx11's
# f16-accumulate WMMA misses whole-output checksums by 7-82% and runs slower than the wide arm, so
# no profile selects it; an explicit fp16_arithmetic=true still does.
fp16_arithmetic=prefer_narrow

# The floating-point licences (fp_contract, fp_reassociate, fp_finite_math; gh-ocannl-998) stay
# at their defaults, off: they change results, which is the `approximate` profile's axis.
|}

let approximate_profile_payload =
  {|# The fastest configuration AT TOLERANCE-BOUNDED SEMANTICS (gh-ocannl-719): the `performance`
# payload plus every knob that changes numerics for throughput. Results differ from the exact
# profiles by the tolerance the benchmark parity envelope names (PARITY_TOL_APPROX in
# benchmarks/orchestrate.py), never in shape or in which operations run. Each key below
# defaults off for the right reason -- PyTorch-style opt-in -- and this profile is the one
# word that flips them together, so that a benchmark cell can name the regime in one flag
# and a report can say which regime a number came from. The policy gates of the algebraic
# rewrites (online-softmax attention, gh-ocannl-483; Winograd convolution, gh-ocannl-505)
# join this payload as they land, each in the PR that adds its key.

# The `performance` payload's keys, restated (test_config_consistency checks they agree).
# As there, the benchmark runners' tuned cells run none of the rounds (gh-ocannl-1137).
autotune_search=true
autotune_beam_width=4
autotune_rounds=4
model_default_schedule=true
cc_backend_arch_flags=auto
cc_backend_simd_flags=auto
fp16_arithmetic=prefer_narrow

# f32 matmul operands computed at tf32 (10-bit mantissa, f32 accumulation) on the backends with
# a tf32 tile shape (CUDA sm_80+); a no-op elsewhere.
tf32_matmuls=true
# Allow the seeded CUDA/HIP model to rank legal tensorized matmuls, the built-in default.
model_default_tensorize=true
# The narrow side of the bf16 accumulator trade (gh-ocannl-838), the twin of fp16_arithmetic
# above but with no backend floor: never the strict f32 residency `false` requests. It
# resolves as auto everywhere except HIP and Metal, where auto went wide (gh-ocannl-1051,
# gh-ocannl-2029) and this keeps their bf16-accumulate tensor-unit arms.
bf16_arithmetic=true
# The online-softmax attention rewrite (gh-ocannl-483): the softmax normalizer's summation is
# reassociated into a per-row scan, and the probabilities are never materialized.
online_softmax=true
# Its fused backward (gh-ocannl-1002): the attention's score gradient is recomputed per key from
# the forward's row state, so the [seq, seq] probability and score gradients are never stored.
online_softmax_backward=true
# Its single-pass block fold (gh-ocannl-1003): the scores are read once per key block into a tile
# and the value contraction is reassociated as `(sum p * v) / l`. Auto keeps block 16 on
# Metal and CPU, and the two-pass rewrite on CUDA, HIP and unmeasured targets: the block fold
# loses on the measured CUDA and HIP devices (gh-ocannl-1194 and gh-ocannl-1171).
online_softmax_block=auto
# The Winograd F(2x2, 3x3) convolution rewrite (gh-ocannl-505): a 3x3 stride-1 convolution is
# computed in a transformed domain, through 16 channel contractions per 4x4 input tile.
winograd_conv=true
# The prefix-scan rewrite (gh-ocannl-1758): a triangular-mask reduction (cumsum, cummax) runs as
# one scan per row; the cumsum's backward regroups its suffix sums.
prefix_scan=true
# The C compiler's licence to reassociate (fast-math) and to contract a*b+c into one rounding
# across statements (fp-contract=fast). Both change results per compiler and target, which is
# why `reproducible` pins them off and `performance` leaves them at their defaults.
cc_backend_fast_math=true
cc_backend_fp_contract=fast
# The lowered code's own licences of the same kinds (gh-ocannl-998), on every backend: contract
# a*b+c into an fma, reassociate constants, sums and products (and unroll known integer
# powers), and fold the zero identities x+0 and 0*x as if no operand were infinite, NaN or a
# negative zero. Each applies within one assignment of the raw lowering, never across an
# inlining boundary.
fp_contract=true
fp_reassociate=true
fp_finite_math=true
# The greedy inlining refinement of Train.tune_placements is not numerics-neutral where storage
# is narrower than compute (a materialized node rounds to its storage precision, an inlined one
# does not), so `performance` leaves it alone. Two flips: each costs a full search, so this
# bounds the extra cost at two searches per arm while still exercising the refinement.
tune_inline_flips=2
# The GPU compilers' fast math and Metal's contraction pin (gh-ocannl-1710, gh-ocannl-1779,
# gh-ocannl-2406), stated at the values they already default to: the `reproducible` profile
# turns them off, and stating them here makes an explicit `cuda_fast_math=false`,
# `hip_fast_math=false` or `metal_fp_contract=off` beside this profile a departure the regime
# report (`Utils.profile_payload_sources`) names, as for every other key of this payload.
cuda_fast_math=true
hip_fast_math=true
metal_fp_contract=auto
|}

(** The embedded profile payloads, by name. Each is literally a partial [ocannl_config] file: same
    syntax, same parser, setting only the keys where the profiles' goals disagree. *)
let profile_payloads =
  [
    ("reproducible", reproducible_profile_payload);
    ("performance", performance_profile_payload);
    ("approximate", approximate_profile_payload);
  ]
